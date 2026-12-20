const $ = (id) => document.getElementById(id);
const ask = async (type, m = {}) => { const r = await chrome.runtime.sendMessage({ to: "taste", type, ...m }); if (!r || r.error) throw new Error(r?.error ?? "no answer"); return r.ok; };
const say = (t) => { $("note").textContent = t; };
async function show() {
  const s = await ask("stats");
  $("count").textContent = s.n ? `${s.n} post${s.n === 1 ? "" : "s"} rated, ${s.mean.toFixed(1)} on average.` : "No posts rated yet.";
  $("honest").textContent = s.model === null ? `Accuracy check: ${s.hidden} of 100 hidden-guess ratings so far.`
    : `Accuracy on ${s.hidden} hidden guesses: ${s.model.toFixed(2)} (your people ratings alone: ${s.guess.toFixed(2)}; 1 is perfect, 0 is chance).` + (s.top !== null && s.rest !== null ? ` Posts it would have highlighted got ${s.top.toFixed(1)}, the others ${s.rest.toFixed(1)}.` : "");
}
const run = (f) => () => f().catch((e) => say("That did not work: " + e.message));
for (const k of ["on", "marks"]) $(k).onchange = () => chrome.storage.local.set({ [k]: $(k).checked });
$("save").onclick = run(async () => {
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([JSON.stringify(await ask("export"))], { type: "application/json" }));
  a.download = `taste_feed_ratings_${new Date().toISOString().slice(0, 10)}.json`; a.click(); say("Saved to your Downloads.");
});
$("load").onclick = () => $("file").click();
$("file").onchange = run(async () => { const r = await ask("import", { data: JSON.parse(await $("file").files[0].text()) }); say(`${r.added} ratings added.`); await show(); });
$("clear").onclick = run(async () => { if (!confirm("Delete every post rating on this computer? This cannot be undone.")) return; await ask("clear"); say("Deleted."); await show(); });
chrome.storage.local.get({ on: true, marks: true }).then((v) => { for (const k in v) $(k).checked = v[k]; });
show().catch((e) => { $("count").textContent = "The model did not start: " + e.message; });
