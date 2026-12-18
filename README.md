# Consent Face ID

Local face recognition for Reachy Mini with one rule: **Reachy only recognises people who enrolled themselves.**

- Enrolling happens on the app page, by the person standing in front of the camera, with an explicit consent tick.
- Stored on the device: a name and a few number vectors per person. **No images, no audio, no cloud.**
- People who are not enrolled are counted on the page ("1 person not enrolled") and nothing about them is kept.
- Every person can be forgotten with one click. "Forget everyone" empties the file.
- "Pause" stops all analysis of the camera image.

Known people get a nod from Reachy, at most every two minutes.

## How it works

Face detection uses YuNet, comparison uses SFace, both through OpenCV. The two models are downloaded once from the
Hugging Face Hub (`opencv/face_detection_yunet`, `opencv/face_recognition_sface`); after that the app works offline.
Data lives in `~/.consent_face_id/faces.json` on the machine that runs the app.

## Limits

- Backlight and distance make recognition unreliable. Enroll with light on the face, about one metre away.
- This is a courtesy feature, not access control. Do not use it to make decisions about people.
- Check what your local data protection rules require before using it with groups. In classrooms, enroll adults only
  and only if they want to.

## Language

The app page is in English. Deutsch: Reachy erkennt nur Personen, die sich selbst angemeldet haben. Gespeichert
werden ein Name und Zahlenreihen, keine Bilder.

## Install

This is an app for the [Reachy Mini](https://huggingface.co/docs/reachy_mini) robot. The easiest way is the Reachy Mini
app store (the app is published as a Hugging Face Space named `consent_face_id`). To run it from source:

```bash
pip install -e .
python -m consent_face_id.main        # the Reachy Mini daemon must be running or reachable on your network
```

Then open `http://localhost:8042` (or `http://reachy-mini.local:8042` when the app runs on a Wireless robot).

## Status

Tested with Reachy Mini Wireless, SDK 1.16.0, running the app on a Mac in the same network. Feedback and bug
reports are welcome as GitHub issues.

## License

MIT, see [LICENSE](LICENSE). The face models are downloaded at first start from the Hugging Face Hub and keep their own licenses
(YuNet: MIT, SFace: Apache 2.0, both from the OpenCV Zoo).
