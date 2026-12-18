const $ = (id) => document.getElementById(id);
const post = (path, body) => fetch(path, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body || {})}).then((r) => r.json());

async function refresh() {
  try {
    const s = await (await fetch("api/state")).json();
    $("message").textContent = s.message;
    const parts = s.seen.slice();
    if (s.unknown) parts.push(s.unknown + " person(s) not enrolled");
    $("seen").textContent = s.paused ? "Paused" : (parts.join(", ") || "Nobody");
    const list = $("people");
    list.replaceChildren();
    for (const name of s.people) {
      const li = document.createElement("li");
      const span = document.createElement("span");
      span.textContent = name;
      const b = document.createElement("button");
      b.textContent = "Forget";
      b.className = "quiet";
      b.onclick = () => post("api/forget", {name}).then(refresh);
      li.append(span, b);
      list.append(li);
    }
    if (!s.people.length) list.textContent = "Nobody is enrolled.";
  } catch (e) {
    $("message").textContent = "Waiting for the app ...";
  }
}

$("enroll").onclick = async () => {
  const r = await post("api/enroll", {name: $("name").value, consent: $("consent").checked});
  if (!r.ok) $("message").textContent = r.message;
  $("consent").checked = false;
};
$("forgetAll").onclick = () => { if (confirm("Forget everyone?")) post("api/forget", {name: ""}).then(refresh); };
$("pause").onclick = () => post("api/pause").then(refresh);
setInterval(refresh, 1500);
refresh();
