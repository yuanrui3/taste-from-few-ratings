import { handle } from "./engine.js";
// Closes itself after five quiet minutes: the model takes over a gigabyte of memory while loaded.
let timer; const idle = () => { clearTimeout(timer); timer = setTimeout(() => window.close(), 5 * 60e3); }; idle();
chrome.runtime.onMessage.addListener((m, _from, reply) => {
  if (m.to !== "engine") return;
  idle(); handle(m).then((r) => reply({ ok: r ?? null }), (e) => reply({ error: String(e?.message ?? e) })); return true;
});
chrome.runtime.sendMessage({ to: "background", type: "engine-up" }).catch(() => {});
