// Runs the image model and the learner inside the extension's hidden page. Ratings live in this browser's
// IndexedDB: post id, account, rating, the guess made before it, and the picture's code. Never the picture.
// For the highlights it also keeps the codes of the last 100 posts scored, under scrambled names. For the accuracy check
// it keeps, under scrambled names, which hidden-guess posts had their guess drawn on the page, and for each rated post the
// first rating with the guess it was given beside: later changes and removals train the model but never touch these.
// Both only grow: a rating whose first response is not known (from before 0.3.4) gets a "not known" record that
// nothing turns into a blind one, and a backup carries both, merged into what is there on restore.
import * as ort from "./vendor/ort.webgpu.min.mjs";
import { Learner, spearman } from "./learner.js";

const at = (p) => new URL(p, import.meta.url).href;
const MEAN = [0.48145466, 0.4578275, 0.40821073], STD = [0.26862954, 0.26130258, 0.27577711], S = 224;
let T, screen, recent = [], net, learner, backend, ready, queue = Promise.resolve();

// ---- storage ----
const db = new Promise((ok, no) => { const r = indexedDB.open("taste", 4); r.onupgradeneeded = () => { for (const [name, keyPath] of [["ratings", "id"], ["adults", "acct"], ["recent", "k"], ["seen", "k"], ["first", "id"], ["meta", "k"]]) if (!r.result.objectStoreNames.contains(name)) r.result.createObjectStore(name, { keyPath }); }; // adds what is missing, keeps the rest
  r.onsuccess = () => ok(r.result); r.onerror = () => no(r.error); });
const store = async (mode, f, name = "ratings") => { const t = (await db).transaction(name, mode); const r = f(t.objectStore(name)); return new Promise((ok, no) => { t.oncomplete = () => ok(r?.result); t.onerror = () => no(t.error); }); };
const both = async (f) => { const t = (await db).transaction(["ratings", "first", "seen"], "readwrite"); await f(t); return new Promise((ok, no) => { t.oncomplete = ok; t.onerror = () => no(t.error); }); };
const got = (q) => new Promise((ok, no) => { q.onsuccess = () => ok(q.result); q.onerror = () => no(q.error); });
// Every rating without a first-rating record gets a "not known" one, so changing it or removing and rating it again
// later can never make a blind first rating of it. First records that 0.3.4 made when such a rating was changed
// (made seconds or more after the rating itself) are put back to "not known". Runs at start and after a restore.
const NOTKNOWN = (id, t) => ({ id, t, blind: false, unknown: true, hidden: hidden(id) });
async function unknowns() {
  const R = await all(), F = new Map((await store("readonly", (s) => s.getAll(), "first")).map((f) => [f.id, f]));
  const fix = R.filter((r) => !F.has(r.id)).map((r) => NOTKNOWN(r.id, Date.now()))
    .concat(R.filter((r) => { const f = F.get(r.id); return f && !f.unknown && f.t - r.t > 5000; }).map((r) => ({ ...NOTKNOWN(r.id, F.get(r.id).t), was: F.get(r.id) })));
  if (fix.length) await store("readwrite", (s) => { fix.forEach((f) => s.put(f)); }, "first");
}
const all = async () => (await store("readonly", (s) => s.getAll())).sort((a, b) => a.t - b.t);

// ---- model ----
async function load() {
  T = await (await fetch(at("assets/taste.json"))).json();
  ort.env.logLevel = "error"; ort.env.wasm.wasmPaths = at("vendor/");
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, Math.ceil(navigator.hardwareConcurrency / 2)) : 1;
  screen = await fetch(at("assets/screen.json")).then((r) => r.json()).catch(() => null);
  await unknowns(); learner = new Learner(T); learner.fit((await all()).map(row));
  recent = (await store("readonly", (s) => s.getAll(), "recent")).sort((a, b) => a.t - b.t); rescore();
}
async function loadNet() {
  const file = at("assets/clip_l14_fp16.onnx"), gpu = await navigator.gpu?.requestAdapter().catch(() => null);
  for (const ep of gpu?.features.has("shader-f16") ? ["webgpu", "wasm"] : ["wasm"]) {
    try { net = await ort.InferenceSession.create(file, { executionProviders: [ep], graphOptimizationLevel: "all" }); backend = ep; return; } catch (e) { console.warn("taste:", ep, e); if (ep === "wasm") throw e; }
  }
}
const start = () => (ready ??= load().catch((e) => { ready = null; throw e; }));
let netReady; const startNet = () => (netReady ??= loadNet().catch((e) => { netReady = null; throw e; }));

const within = (ms, p) => { let t; return Promise.race([p, new Promise((_, no) => { t = setTimeout(() => no(new Error(`no answer in ${ms / 1000} s`)), ms); })]).finally(() => clearTimeout(t)); };
async function encode(rgb) { // 224 x 224 x 3 bytes -> 768 numbers of length 1
  const x = new Float32Array(3 * S * S);
  for (let i = 0; i < S * S; i++) for (let c = 0; c < 3; c++) x[c * S * S + i] = (rgb[i * 3 + c] / 255 - MEAN[c]) / STD[c];
  const out = await within(30e3, net.run({ image: new ort.Tensor("float32", x, [1, 3, S, S]) })).catch((e) => { netReady = null; throw e; }); // stuck or broken: the next picture starts a new session
  return Float32Array.from(out.code.data);
}

// ---- what the picture shows, from text prompts ----
function share(z, a, b) { // softmax share of one group of prompts against another, by name or as codes
  a = T.text[a] ?? a; b = T.text[b] ?? b;
  const s = [...a, ...b].map((t) => 100 * t.reduce((m, v, i) => m + v * z[i], 0)), top = Math.max(...s), e = s.map((v) => Math.exp(v - top));
  return e.slice(0, a.length).reduce((m, v) => m + v, 0) / e.reduce((m, v) => m + v, 0);
}
function maybeYoung(z) { // the screen measured by experiments/feed_screen.py; without its file, the first one
  if (!screen?.use) return share(z, "young", "adult") >= 0.5;
  return youngness(z) >= screen.t;
}
function youngness(z) {
  const sig = (v) => 1 / (1 + Math.exp(-v)), p = {}; for (const k in screen.sides ?? {}) p[k] = share(z, screen.sides[k].young, screen.sides[k].adult);
  if (screen.w) p.R3 = sig(screen.w.reduce((m, v, i) => m + v * z[i], screen.b));
  if (!screen.mix) return p[screen.rule];
  const ks = Object.keys(screen.mix), lo = (v) => Math.log(Math.min(1 - 1e-9, Math.max(1e-9, v)) / Math.min(1, Math.max(1e-9, 1 - v)));
  return sig(ks.reduce((m, k) => m + (lo(p[k]) - screen.mix[k][0]) / screen.mix[k][1], 0) / ks.length);
}
function look(code) {
  const size = Math.hypot(...code), z = code.map((v) => v / size); // an average of frames is a little shorter than 1; the text screens need 1
  const person = share(z, "person", "noperson") >= 0.5, shown = (k) => person || share(z, k, "noperson") >= 0.5;
  return { person, young: maybeYoung(z) && shown("young"), kid: share(z, "kid", "adult") >= 0.5 && shown("kid"), guess: T.b + T.w.reduce((m, v, i) => m + v * code[i], 0) };
}
const hash = (t) => { let h = 2166136261; for (const c of t) h = Math.imul(h ^ c.charCodeAt(0), 16777619); return h >>> 0; };
const row = (r) => ({ z: r.z, h: r.person ? 1 : 0, g: r.guess, acct: hash(r.acct), y: r.y });
const hidden = (id) => hash(id) % 3 === 0;
const check = (id) => hidden(id) && hash(id + "/check") % 10 < 3; // with "only posts above": one post in ten stays open at random, guess hidden

// ---- highlights: a guess in the top fifth of the last 100 posts scored, and at least 5 ----
const rescore = () => recent.forEach((r) => { r.s = learner.predict({ z: r.z, h: r.person ? 1 : 0, g: r.guess, acct: r.a }); });
async function remember(id, acct, z, l, s) {
  const k = hash(id), r = { k, a: hash(acct), z, person: l.person, guess: l.guess, t: Date.now() }; recent = recent.filter((q) => q.k !== k); recent.push({ ...r, s });
  const out = recent.splice(0, Math.max(0, recent.length - 100)); await store("readwrite", (o) => { o.put(r); out.forEach((q) => o.delete(q.k)); }, "recent");
}
const top = (s) => recent.length >= 20 && s >= 5 && recent.filter((r) => r.s > s).length < recent.length / 5;
const z64 = { enc: (z) => b64.enc(new Uint8Array(z.buffer, z.byteOffset, z.byteLength)), dec: (t) => new Float32Array(b64.dec(t).buffer) };

async function pixels(m) {
  if (m.rgb) return b64.dec(m.rgb);
  const bmp = await createImageBitmap(await (await fetch(m.url)).blob()); const p = tastePixels(bmp); return tasteFit(p.px, p.w, p.h, T.fit);
}

const does = {
  fit: async () => T.fit,
  scores: async () => recent.map((r) => r.s), // guesses on the last 100 posts scored, for the popup
  async score({ id, acct, ...m }) {
    let z = m.z ? z64.dec(m.z) : null, k = z ? (m.k ?? 1) : 0; // a known picture keeps its code; frames of one video are averaged
    if (m.rgb || m.url) { await startNet(); const e = await encode(await pixels(m)); z = z ? z.map((v, i) => (v * k + e[i]) / (k + 1)) : e; k++; }
    const l = look(z);
    if (l.kid) return { skip: true }; // never scored, whatever the account
    if (l.young && !(await store("readonly", (s) => s.get(acct), "adults"))) return { id, z: z64.enc(z), k, ask: true };
    const n = learner.rows.length, show = l.person ? (T.show_from_start || n >= 20) : n >= 1;
    const s = learner.predict({ z, h: +l.person, g: l.guess, acct: hash(acct) }); if (show) await remember(id, acct, z, l, s);
    return { id, z: z64.enc(z), k, person: l.person, guess: l.guess, score: s, show, hidden: hidden(id), check: check(id), top: show && top(s), n };
  },
  async rated({ ids }) { const s = new Set(ids); return Object.fromEntries((await all()).filter((r) => s.has(r.id)).map((r) => [r.id, { y: r.y, score: r.score, show: r.shown || r.hidden }])); },
  async seen({ id }) { if (hidden(id)) await store("readwrite", (s) => s.put({ k: hash(id) }), "seen"); }, // a hidden-guess post whose guess was drawn
  async rate({ id, acct, y, post }) {
    await both(async (t) => {
      const R = t.objectStore("ratings"), F = t.objectStore("first"), old = await got(R.get(id));
      // a changed rating keeps the guess and the hidden flag of the first one
      R.put(old ? { ...old, y } : { id, acct, y, t: Date.now(), k: post.k ?? 1, z: Array.from(z64.dec(post.z)), person: post.person, guess: post.guess, score: post.score, hidden: post.hidden, shown: post.show && !post.hidden, top: post.top });
      // The first rating of a post is kept as it was, with the guess on record then. It is blind only if this post's guess
      // was never drawn before it, on any page or in any mode; later changes, and removing and rating again, are not.
      if (await got(F.getKey(id)) !== undefined) return;
      if (old) { F.put(NOTKNOWN(id, Date.now())); return; } // a rating from before, without a first record: not known
      const blind = hidden(id) && !post.exposed && (await got(t.objectStore("seen").getKey(hash(id)))) === undefined;
      F.put({ id, t: Date.now(), y, score: post.score, guess: post.guess, person: post.person, top: post.top, blind });
    });
    return refit();
  },
  async frames({ id, z, k }) { // more frames of a video already rated: the rating keeps its guess, its code gets better
    const r = await store("readonly", (s) => s.get(id)); if (!r || (r.k ?? 1) >= k) return; const code = z64.dec(z), l = look(code);
    await store("readwrite", (s) => s.put({ ...r, k, z: Array.from(code), person: l.person, guess: l.guess })); return refit();
  },
  async adult({ acct }) { await store("readwrite", (s) => s.put({ acct }), "adults"); },
  async unrate({ id }) { // the first record stays; a rating without one gets "not known" before it goes
    await both(async (t) => { const F = t.objectStore("first"); if (await got(F.getKey(id)) === undefined) F.put(NOTKNOWN(id, Date.now())); t.objectStore("ratings").delete(id); });
    return refit();
  },
  async stats() {
    // the check reads first ratings given blind; hidden-guess ratings from before 0.3.4 have no such record: not known, not counted
    const R = await all(), F = await store("readonly", (s) => s.getAll(), "first"), had = new Set(F.map((r) => r.id));
    const H = F.filter((r) => r.blind), y = H.map((r) => r.y), mean = (v) => (v.length >= 10 ? v.reduce((m, r) => m + r.y, 0) / v.length : null);
    const gap = (await store("readonly", (s) => s.get("gap"), "meta"))?.t ?? null; // a backup without the record of shown guesses was restored
    return { n: R.length, hidden: H.length, unknown: F.filter((r) => r.unknown && hidden(r.id)).length + R.filter((r) => r.hidden && !had.has(r.id)).length, gap, backend: backend ?? "not loaded yet", mean: R.length ? R.reduce((m, r) => m + r.y, 0) / R.length : null,
      model: H.length >= 100 ? spearman(H.map((r) => r.score), y) : null, guess: H.length >= 100 ? spearman(H.map((r) => (r.person ? r.guess : T.g0)), y) : null,
      top: H.length >= 100 ? mean(H.filter((r) => r.top === true)) : null, rest: H.length >= 100 ? mean(H.filter((r) => r.top === false)) : null }; // hidden posts that would have been highlighted, and the others
  },
  async export() { return { version: 3, fit: T.fit, ratings: await all(), first: await store("readonly", (s) => s.getAll(), "first"), seen: await store("readonly", (s) => s.getAllKeys(), "seen"),
    meta: await store("readonly", (s) => s.getAll(), "meta"), adults: (await store("readonly", (s) => s.getAll(), "adults")).map((a) => a.acct) }; },
  async import({ data }) {
    const have = new Set((await all()).map((r) => r.id)), add = data.ratings.filter((r) => !have.has(r.id) && r.z?.length === T.dim && r.y >= 0 && r.y <= 10);
    await store("readwrite", (s) => { add.forEach((r) => s.put(r)); });
    const hadF = new Set(await store("readonly", (s) => s.getAllKeys(), "first")); // first ratings come along unchanged; never made up
    await store("readwrite", (s) => { (data.first ?? []).filter((r) => r.id && !hadF.has(r.id)).forEach((r) => s.put(r)); }, "first");
    // shown guesses: merged in, never taken away. A backup from before 0.3.5 has no such record, and what it lacks cannot
    // be known; the popup says so from then on.
    await store("readwrite", (s) => { (data.seen ?? []).filter(Number.isInteger).forEach((k) => s.put({ k })); }, "seen");
    const gaps = [...(data.meta ?? []).filter((m) => m.k === "gap").map((m) => m.t), ...(Array.isArray(data.seen) ? [] : [Date.now()])];
    if (gaps.length) { const have = (await store("readonly", (s) => s.get("gap"), "meta"))?.t; await store("readwrite", (s) => s.put({ k: "gap", t: Math.max(have ?? 0, ...gaps) }), "meta"); }
    await unknowns();
    await store("readwrite", (s) => { (data.adults ?? []).forEach((acct) => s.put({ acct })); }, "adults"); await refit(); return { added: add.length };
  },
  async clear() { await store("readwrite", (s) => s.clear()); for (const k of ["adults", "recent", "seen", "first", "meta"]) await store("readwrite", (s) => s.clear(), k); recent = []; return refit(); },
};
async function refit() { const R = await all(), n = R.length; learner.fit(R.slice(-1500).map(row), n < 200 || n % 25 === 0); rescore(); return { n }; }

// One request at a time: the GPU gains nothing from more, and ratings must not cross a refit.
export const handle = (m) => (queue = queue.catch(() => {}).then(async () => { await start(); return does[m.type](m); }));
export const _test = { encode, startNet, youngness, start, get T() { return T; }, get backend() { return backend; } };
