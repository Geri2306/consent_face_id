"""Consent Face ID - local face recognition for Reachy Mini that only knows people who enrolled themselves.

What it does: looks at the camera about once per second, finds faces (YuNet) and compares them (SFace) with the
people who enrolled through the app page. Known people get a nod. Unknown faces are counted, never stored.
What it stores: one small JSON file with names and number vectors (embeddings). No images, no audio, no cloud.
What it downloads: two open models from the Hugging Face Hub (opencv/face_detection_yunet,
opencv/face_recognition_sface) on first start. After that it runs offline.
"""
import json
import threading
import time
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from reachy_mini import ReachyMini, ReachyMiniApp
from reachy_mini.utils import create_head_pose

DATA = Path.home() / ".consent_face_id"
FACES = DATA / "faces.json"
THRESHOLD = 0.42        # cosine similarity; OpenCV suggests 0.363, we are stricter to avoid mix-ups
MAX_VECTORS = 8         # per person
GREET_EVERY = 120       # seconds between two nods for the same person


class Enroll(BaseModel):
    name: str
    consent: bool = False


class Name(BaseModel):
    name: str = ""


class Engine:
    """Face detection and comparison with OpenCV. Everything runs on the machine the app runs on."""

    def __init__(self):
        import cv2
        from huggingface_hub import hf_hub_download

        self.cv2 = cv2
        det = hf_hub_download("opencv/face_detection_yunet", "face_detection_yunet_2023mar.onnx")
        rec = hf_hub_download("opencv/face_recognition_sface", "face_recognition_sface_2021dec.onnx")
        self.detector = cv2.FaceDetectorYN.create(det, "", (320, 320), 0.6, 0.3, 50)
        self.recognizer = cv2.FaceRecognizerSF.create(rec, "")

    def _brighten(self, img):
        cv2 = self.cv2
        curve = (np.power(np.arange(256) / 255.0, 0.45) * 255).astype(np.uint8)
        lab = cv2.cvtColor(cv2.LUT(img, curve), cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def vectors(self, img):
        """Embeddings of all faces in a BGR image, largest face first. Tries a brightened copy for backlit rooms."""
        h, w = img.shape[:2]
        if max(h, w) < 1000:
            img = self.cv2.resize(img, (w * 2, h * 2), interpolation=self.cv2.INTER_CUBIC)
        for attempt in (img, self._brighten(img)):
            h, w = attempt.shape[:2]
            self.detector.setInputSize((w, h))
            _, found = self.detector.detect(attempt)
            if found is not None and len(found):
                found = sorted(found, key=lambda f: -float(f[2] * f[3]))
                return [self.recognizer.feature(self.recognizer.alignCrop(attempt, f)).flatten() for f in found]
        return []


class Store:
    """Names and embeddings in one JSON file. Deleting a name deletes everything known about that person."""

    def __init__(self):
        self.lock = threading.Lock()
        self.people = {}
        try:
            self.people = json.loads(FACES.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass

    def save(self):
        DATA.mkdir(exist_ok=True)
        FACES.write_text(json.dumps(self.people), encoding="utf-8")

    def match(self, vector):
        best, score = None, 0.0
        for name, rows in self.people.items():
            for row in rows:
                row = np.asarray(row, dtype=np.float32)
                s = float(np.dot(vector, row) / ((np.linalg.norm(vector) * np.linalg.norm(row)) or 1.0))
                if s > score:
                    best, score = name, s
        return (best if score >= THRESHOLD else None), round(score, 2)


class ConsentFaceId(ReachyMiniApp):
    custom_app_url: str | None = "http://0.0.0.0:8042"

    def run(self, reachy_mini: ReachyMini, stop_event: threading.Event):
        store = Store()
        state = {"ready": False, "paused": False, "seen": [], "unknown": 0, "message": "Loading models ...",
                 "enroll": None, "greeted": {}}

        @self.settings_app.get("/api/state")
        def get_state():
            return {"ready": state["ready"], "paused": state["paused"], "people": sorted(store.people),
                    "seen": state["seen"], "unknown": state["unknown"], "message": state["message"]}

        @self.settings_app.post("/api/enroll")
        def enroll(body: Enroll):
            name = body.name.strip()[:40]
            if not body.consent:
                return {"ok": False, "message": "Consent is required. Only the person in front of the camera may enroll."}
            if not name:
                return {"ok": False, "message": "Please enter a name."}
            state["enroll"] = name
            state["message"] = f"Enrolling {name}: please look at Reachy ..."
            return {"ok": True}

        @self.settings_app.post("/api/forget")
        def forget(body: Name):
            with store.lock:
                gone = [n for n in list(store.people) if not body.name or n.lower() == body.name.strip().lower()]
                for n in gone:
                    del store.people[n]
                if gone:
                    store.save()
            state["message"] = ("Forgotten: " + ", ".join(gone)) if gone else "Nothing to forget."
            return {"ok": bool(gone), "forgotten": gone}

        @self.settings_app.post("/api/pause")
        def pause():
            state["paused"] = not state["paused"]
            state["message"] = "Paused. The camera image is not analysed." if state["paused"] else "Looking again."
            return {"paused": state["paused"]}

        try:
            engine = Engine()
        except Exception as e:  # no network on first start, or OpenCV missing
            state["message"] = f"Could not load the models: {e}"
            while not stop_event.is_set():
                time.sleep(0.5)
            return
        # Lift the head to a neutral pose: if Reachy was resting, the camera would only see the inside of its body.
        try:
            reachy_mini.goto_target(head=create_head_pose(), duration=1.0)
        except Exception:
            pass
        state["ready"], state["message"] = True, "Ready."

        def nod():
            for pitch in (12, -4, 0):
                reachy_mini.goto_target(head=create_head_pose(pitch=pitch, degrees=True), duration=0.3)

        while not stop_event.is_set():
            time.sleep(1.0)
            if state["paused"]:
                continue
            frame = reachy_mini.media.get_frame()
            if frame is None:
                continue
            if state["enroll"]:
                name, rows = state["enroll"], []
                for _ in range(4):
                    shot = reachy_mini.media.get_frame()
                    found = engine.vectors(shot) if shot is not None else []
                    if found:
                        rows.append([round(float(x), 5) for x in found[0]])
                    time.sleep(0.8)
                state["enroll"] = None
                if rows:
                    with store.lock:
                        store.people[name] = (store.people.get(name, []) + rows)[-MAX_VECTORS:]
                        store.save()
                    state["message"] = f"{name} is enrolled ({len(rows)} views). No image was stored."
                    nod()
                else:
                    state["message"] = "No face found. Come closer and make sure there is light on your face."
                continue
            seen, unknown = [], 0
            for vector in engine.vectors(frame):
                name, _ = store.match(vector)
                if name:
                    seen.append(name)
                else:
                    unknown += 1
            state["seen"], state["unknown"] = sorted(set(seen)), unknown
            for name in set(seen):
                if time.time() - state["greeted"].get(name, 0) > GREET_EVERY:
                    state["greeted"][name] = time.time()
                    state["message"] = f"Hello {name}."
                    nod()


if __name__ == "__main__":
    app = ConsentFaceId()
    try:
        app.wrapped_run()
    except KeyboardInterrupt:
        app.stop()
