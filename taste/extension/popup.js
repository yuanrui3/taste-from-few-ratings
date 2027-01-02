const $ = (id) => document.getElementById(id);
const ask = async (type, m = {}) => { const r = await chrome.runtime.sendMessage({ to: "taste", type, ...m }); if (!r || r.error) throw new Error(r?.error ?? "no answer"); return r.ok; };
const say = (t) => { $("note").textContent = t; };
let scores = [], checked = null; // guesses on the last 100 posts scored; hidden-guess ratings so far, or null once the check is read
function pass() { // how many recent posts reach the threshold
  const c = +$("cut").value, k = scores.filter((v) => Math.round(v * 10) / 10 >= c).length; // as the guesses are shown
  $("pass").textContent = !scores.length ? "No posts scored yet." : `${k} of your last ${scores.length} scored posts reach ${c.toFixed(1)}.`
    + ($("only").checked ? " The others fold to a thin bar; one post in ten stays open at random, guess hidden, to keep checking the model."
      + (checked !== null ? ` Not yet checked against your ratings (${checked} of 100), so some folded posts may be ones you like.` : "") : "");
}
async function show() {
  const s = await ask("stats");
  checked = s.model === null ? s.hidden : null; pass();
  $("count").textContent = s.n ? `${s.n} post${s.n === 1 ? "" : "s"} rated, ${s.mean.toFixed(1)} on average.` : "No posts rated yet.";
  $("honest").textContent = s.model === null ? `Accuracy check: ${s.hidden} of 100 hidden-guess ratings so far.` + (s.unknown ? ` ${s.unknown} from before version 0.3.4 are not counted: it is not known whether their guess had been shown.` : "") + (s.gap ? ` A backup from before version 0.3.5 was restored on ${new Date(s.gap).toLocaleDateString()}: guesses shown before it are not known, so some ratings counted since may not be blind.` : "")
    : `Accuracy on ${s.hidden} hidden guesses: ${s.model.toFixed(2)} (your people ratings alone: ${s.guess.toFixed(2)}; 1 is perfect, 0 is chance).` + (s.top !== null && s.rest !== null ? ` Posts it would have highlighted got ${s.top.toFixed(1)}, the others ${s.rest.toFixed(1)}.` : "");
}
const run = (f) => () => f().catch((e) => say("That did not work: " + e.message));
for (const k of ["on", "marks", "ads"]) $(k).onchange = () => chrome.storage.local.set({ [k]: $(k).checked });
$("only").onchange = $("cut").onchange = () => { const c = Math.min(10, Math.max(0, +$("cut").value || 0)); $("cut").value = c; chrome.storage.local.set({ only: $("only").checked, cut: c }); pass(); };
$("cut").oninput = pass;
$("save").onclick = run(async () => {
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([JSON.stringify(await ask("export"))], { type: "application/json" }));
  a.download = `taste_feed_ratings_${new Date().toISOString().slice(0, 10)}.json`; a.click(); say("Saved to your Downloads.");
});
$("load").onclick = () => $("file").click();
$("file").onchange = run(async () => { const r = await ask("import", { data: JSON.parse(await $("file").files[0].text()) }); say(`${r.added} ratings added.`); await show(); });
$("clear").onclick = run(async () => { if (!confirm("Delete every post rating on this computer? This cannot be undone.")) return; await ask("clear"); say("Deleted."); await show(); });
Promise.all([chrome.storage.local.get({ on: true, marks: true, ads: true, only: false, cut: null }), ask("scores").catch(() => [])]).then(([v, sc]) => {
  scores = sc; for (const k of ["on", "marks", "ads", "only"]) $(k).checked = v[k];
  // until the user picks one, the threshold starts where the highest fifth of recent guesses begins, to the nearest half point
  const q = [...sc].sort((a, b) => a - b)[Math.floor(0.8 * sc.length)];
  $("cut").value = v.cut ?? (sc.length >= 20 ? Math.round(q * 2) / 2 : 7); pass();
});
show().catch((e) => { $("count").textContent = "The model did not start: " + e.message; });
