// Passes requests from the page and the popup to the hidden page that holds the model, opening it when needed.
let up, opening;
async function engine() {
  if (await chrome.offscreen.hasDocument()) return up;
  return (opening ??= (async () => {
    up = new Promise((ok) => chrome.runtime.onMessage.addListener(function f(m) { if (m.to === "background" && m.type === "engine-up") { chrome.runtime.onMessage.removeListener(f); ok(); } }));
    await chrome.offscreen.createDocument({ url: "offscreen.html", reasons: ["WORKERS"], justification: "Runs the image model on this computer." });
    await up;
  })().finally(() => { opening = null; }));
}
chrome.runtime.onMessage.addListener((m, _from, reply) => {
  if (m.to !== "taste") return;
  engine().then(() => chrome.runtime.sendMessage({ ...m, to: "engine" })).then(reply, (e) => reply({ error: String(e?.message ?? e) })); return true;
});
