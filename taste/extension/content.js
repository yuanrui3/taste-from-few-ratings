// Adds a small bar under each post in the feed: the guess, and 0-10 buttons to rate the post.
// It only reads pictures already on screen. It never scrolls, clicks, likes, follows or loads pages.
// With "only posts above" on, a post whose guess is under the threshold folds to its bar; one click shows it.
// With "fold ads" on, a post labelled "Ad" folds to a line the same way. Ads are never scored or rated.
// Instagram keeps only a few posts on the page and stands in for the others with padding of the height it measured last.
// So a post's height must not change on screen: a post gets its bar and its fold in the same frame it appears, it folds
// or unfolds by itself only while it is still below the window, and otherwise only when the user asks.
(() => {
  // Chrome does not replace this script in pages already open when the extension is reloaded or updated: the old copy
  // stays and can no longer reach the extension. It then says so on every bar instead of failing post by post.
  let dead = false;
  const die = () => { if (!dead) { dead = true; for (const b of bars.values()) if (!b.asked) b.draw(); } return new Error("the extension was reloaded: reload the page"); };
  const ask = async (type, m = {}) => { // gives up after a minute, so that one lost answer cannot hold up the rest
    if (!chrome.runtime?.id) throw die(); let t, r;
    try { r = await Promise.race([chrome.runtime.sendMessage({ to: "taste", type, ...m }), new Promise((ok) => { t = setTimeout(ok, 60e3); })]).finally(() => clearTimeout(t)); }
    catch (e) { throw /context invalidated/i.test(e.message) || !chrome.runtime?.id ? die() : e; }
    if (!r || r.error) throw new Error(r?.error ?? "no answer"); return r.ok; };
  const bars = new Map(), known = new Map(), state = new Map(); // article -> bar; post id -> {post, y, skip, asked}; post id -> folded as last shown
  const AHEAD = 700; // pixels: about one post ahead
  let on = true, marks = true, only = false, cut = 7, ads = true, how = null, forcing = false; const opened = new Set(); // posts unfolded or rated by the user
  // With "only posts above", pictures the page has already loaded further down are scored early, so they can fold before
  // they are reached, and only the random check posts keep their guess hidden.
  const reach = () => (only ? Math.max(AHEAD, 2.5 * innerHeight) : AHEAD), hid = (s) => s.hidden && (!only || s.check);
  const r1 = (v) => Math.round(v * 10) / 10; // a guess as shown
  // Posts whose guess was drawn on this page: a hidden-guess post is then no longer blind, even if the guess is hidden
  // again later (the switch turned off, the page reloaded, the rating removed). The engine keeps this across pages.
  const drawn = new Set(), saw = (id) => { if (!drawn.has(id)) { drawn.add(id); ask("seen", { id }).catch(() => {}); } };
  const below = (a) => a.getBoundingClientRect().top >= innerHeight; // nothing of it on screen yet
  const user = (f) => { forcing = true; try { f(); } finally { forcing = false; } }; // what the user asks for may move the page
  const setFold = (a, f) => { if (f !== a.hasAttribute("data-taste-fold")) a.toggleAttribute("data-taste-fold", f); }; // only real changes
  // The first rule folds a post to its bar. The second: with folded posts in the feed, Chrome's scroll anchoring pulled the page back by a post's height
  // whenever Instagram swapped posts at the top (seen 2026-12-28: steps of 500 px stuck near 2,200 px, the same posts
  // coming back again and again). Without anchoring in the feed the page stays where it is scrolled to.
  const sheet = document.createElement("style"); sheet.textContent = "article[data-taste-fold] > :not([data-taste]) { display: none !important; } *:has(> article[data-taste-fold]) { overflow-anchor: none; }"; document.documentElement.append(sheet);
  const adSeen = new WeakMap(), adOpen = new Set();
  // the label under the account name: "Ad" now, "Sponsored" before; the same words in a few other languages
  const SPONSORED = /^(Ad|Sponsored|Anzeige|Gesponsert|Publicité|Sponsorisé|Annuncio|Sponsorizzato|Anuncio|Patrocinado|Publicidade|Реклама|广告|廣告|赞助内容|広告|광고)$/;
  function isAd(a) { // Instagram labels ads near the top; an article not known as an ad is looked at again at most every 2 s
    const sig = a.querySelector('a[href^="/"]')?.getAttribute("href") ?? "", c = adSeen.get(a);
    if (c && c.sig === sig && (c.ad || Date.now() - c.t < 2000)) return c.ad;
    const w = document.createTreeWalker(a, NodeFilter.SHOW_TEXT); let ad = false;
    for (let n, i = 0; !ad && i < 80 && (n = w.nextNode()); i++) ad = SPONSORED.test(n.textContent.trim());
    adSeen.set(a, { sig, ad, t: Date.now() }); return ad;
  }
  function adFold(a) { // true for an ad: it gets no rating bar, and folds while "fold ads" is on until the user shows it
    const ad = on && isAd(a); let h = a.querySelector(':scope > [data-taste="ad"]');
    if (!ad) { if (h) { h.remove(); setFold(a, false); } return false; }
    const b = bars.get(a); if (b) drop(a, b);
    const sig = adSeen.get(a).sig, f = ads && !adOpen.has(sig);
    if (!h) {
      h = document.createElement("div"); h.dataset.taste = "ad"; h.style.cssText = `background: ${solid(a)}; --ink: ${getComputedStyle(a).color}`;
      const r = h.attachShadow({ mode: "open" }); r.innerHTML = `<style>${CSS}</style><div class="bar folded"><span class="guess">Folded: ad</span><button class="open">Show</button></div>`;
      r.querySelector(".open").addEventListener("click", (e) => { e.stopPropagation(); adOpen.add(sig); adFold(a); }); a.append(h);
    }
    const d = f ? "" : "none"; if (h.style.display !== d) h.style.display = d; setFold(a, f); return true;
  }
  function drop(a, b) { b.mark(false); b.host.remove(); setFold(a, false); bars.delete(a); }

  const CSS = `
    :host { all: initial; display: block; }
    .bar { display: flex; align-items: center; gap: 10px; padding: 8px; font: 13px/1.3 -apple-system, "Segoe UI", Roboto, sans-serif; color: var(--ink, #111); }
    .guess { min-width: 96px; opacity: .85; } .guess b { font-size: 16px; font-variant-numeric: tabular-nums; }
    .star { color: #f5a623; }
    .nums { display: flex; flex: 1; gap: 2px; } .ask .nums button { flex: none; padding: 5px 10px; } .quiet .nums { visibility: hidden; }
    button { all: unset; box-sizing: border-box; cursor: pointer; text-align: center; flex: 1; min-width: 20px; padding: 5px 0; border-radius: 6px; background: rgba(128,128,128,.16); font-variant-numeric: tabular-nums; }
    button:hover { background: rgba(128,128,128,.35); } button:disabled { opacity: .4; cursor: default; } button:focus-visible { outline: 2px solid #0095f6; }
    button[aria-pressed=true] { background: #0095f6; color: #fff; font-weight: 600; }
    .undo { display: none; flex: none; min-width: 0; padding: 5px 8px; } .rated .undo { display: block; }
    .open { display: none; } .folded { padding: 6px 8px; opacity: .75; } .folded .guess { flex: 1; } .folded .nums, .folded .undo { display: none; } .folded .open { display: block; flex: none; padding: 5px 12px; }`;

  function post(article) { // the post's id and account, from its own links
    const link = [...article.querySelectorAll('a[href*="/p/"], a[href*="/reel/"]')].map((a) => a.getAttribute("href").match(/\/(?:p|reel)\/([\w-]+)/)?.[1]).find(Boolean)
      ?? location.pathname.match(/\/(?:p|reel)\/([\w-]+)/)?.[1];
    // pathname, not href: with a language in the address (?hl=en) Instagram adds it to every link on the page
    const acct = [...article.querySelectorAll('a[href^="/"]')].map((a) => a.pathname.match(/^\/([\w.]+)\/?$/)?.[1]).find(Boolean);
    return link && acct ? { id: link, acct } : null; // no post link: no bar
  }
  function picture(article) { // the largest picture or video on screen; profile pictures are too small to count
    let best = null, area = 200 * 200, film = null, filmArea = 200 * 200;
    for (const el of article.querySelectorAll("img, video")) {
      const r = el.getBoundingClientRect(), seen = Math.min(r.right, innerWidth) - Math.max(r.left, 0), size = r.width * r.height;
      const loaded = el.tagName === "IMG" ? el.complete && el.naturalWidth > 150 : el.readyState >= 2;
      if (!loaded || seen <= r.width / 2) continue;
      if (size > area) { area = size; best = el; } if (el.tagName === "VIDEO" && size > filmArea) { filmArea = size; film = el; }
    }
    return film && filmArea > 0.6 * area ? film : best; // a video rather than its cover picture
  }
  async function read(el) {
    how ??= await ask("fit");
    try { const p = tastePixels(el); return { rgb: b64.enc(tasteFit(p.px, p.w, p.h, how)) }; }
    catch (e) { if (el.tagName === "IMG") return { url: el.currentSrc || el.src }; throw e; }
  }

  const solid = (e) => { for (; e; e = e.parentElement) { const c = getComputedStyle(e).backgroundColor; if (c !== "transparent" && !/, 0\)$/.test(c)) return c; } return "Canvas"; };
  // A post's bar is dimmed (and not clickable) until the post reaches into the upper part of the window, so that the bar
  // at the bottom of the window is never mistaken for the one of the post above it. Dimmed, not hidden: nothing pops.
  const near = new IntersectionObserver((es) => es.forEach((e) => { const b = bars.get(e.target); if (b) { b.up = e.isIntersecting; b.shade(); } }), { rootMargin: "0px 0px -35% 0px" });

  function makeBar(article, p) {
    const host = document.createElement("div"); host.dataset.taste = p.id;
    // Posts are often taller than the window, so the bar stays at the bottom of the window while its post is on screen.
    host.style.cssText = `position: sticky; bottom: 0; z-index: 2; opacity: .3; pointer-events: none; transition: opacity .15s; background: ${solid(article)}; --ink: ${getComputedStyle(article).color}`;
    const root = host.attachShadow({ mode: "open" });
    root.innerHTML = `<style>${CSS}</style><div class="bar"><span class="guess" aria-live="polite">…</span><div class="nums" role="group" aria-label="Rate this post from 0 to 10"></div><button class="undo" title="Remove my rating" aria-label="Remove my rating">×</button><button class="open">Show</button></div>`;
    const box = root.querySelector(".bar"), text = root.querySelector(".guess"), nums = root.querySelector(".nums");
    const bar = { host, p, post: null, y: null, skip: false, asked: false, folded: false, up: false, times: [], frames: [], tries: 0, again: 0 };
    bar.shade = () => { const dim = !bar.up && !bar.folded; host.style.opacity = dim ? ".3" : ""; host.style.pointerEvents = dim ? "none" : ""; };
    bar.mark = (show = true) => { // two coloured strips beside the post; never on a post whose guess is hidden, nor on a rated one
      const s = bar.post, yes = show && on && marks && !bar.folded && s?.top && s.show && !hid(s) && bar.y === null;
      const v = yes ? "-5px 0 0 0 #f5a623, 5px 0 0 0 #f5a623" : ""; if (article.style.boxShadow !== v) article.style.boxShadow = v; return yes;
    };
    bar.fold = () => { // under the threshold, or not scored by rule: the post folds to this bar
      // a rated post goes by the user's own rating; others by the guess as shown (one decimal); check posts stay open
      const s = bar.post, low = bar.y !== null ? bar.y < cut : !!s && s.show && !hid(s) && r1(s.score) < cut;
      const want = on && only && !opened.has(p.id) && (bar.asked || bar.skip || low);
      // A post on screen or above it keeps the shape it was shown with: a guess that arrives late does not fold it.
      const f = forcing || below(article) ? want : state.get(p.id) ?? false;
      bar.folded = f; state.set(p.id, f); setFold(article, f); box.classList.toggle("folded", f);
      const d = on ? "" : "none"; if (host.style.display !== d) host.style.display = d; bar.shade(); return f;
    };
    bar.redraw = () => (bar.asked ? bar.ask() : bar.draw());
    root.querySelector(".open").addEventListener("click", (e) => { e.stopPropagation(); user(() => { opened.add(p.id); bar.redraw(); }); });
    root.querySelector(".undo").addEventListener("click", (e) => { e.stopPropagation(); unrate(); });
    for (let i = 0; i <= 10; i++) {
      const b = document.createElement("button"); b.textContent = i; b.setAttribute("aria-pressed", "false"); b.disabled = true;
      b.addEventListener("click", (e) => { e.stopPropagation(); rate(i); }); nums.append(b);
    }
    bar.ask = () => { // the picture may show someone under 18: no score unless the user says the account is an adult's
      box.classList.add("ask"); box.classList.remove("quiet", "rated"); text.textContent = "Not scored: age unclear"; text.title = "Pictures that may show someone under 18 are not scored. The button clears this account for good.";
      const b = document.createElement("button"); b.textContent = "It's an adult"; nums.replaceChildren(b); if (bar.fold()) text.textContent = "Folded: age unclear";
      b.addEventListener("click", async (e) => {
        e.stopPropagation(); await ask("adult", { acct: p.acct }); known.clear(); opened.add(p.id);
        for (const [a, o] of [...bars]) if (o.asked && o.p.acct === p.acct) { drop(a, o); score(a); } // in one go: no frame without a bar
      });
    };
    bar.draw = (note) => {
      const s = bar.post; nums.childNodes.forEach((b, i) => { b.disabled = !s || dead; b.setAttribute("aria-pressed", String(bar.y === i)); });
      text.title = ""; box.classList.toggle("quiet", bar.skip); box.classList.toggle("rated", bar.y !== null);
      if (bar.fold()) {
        const g = !s || (hid(s) && bar.y === null) ? "" : bar.y !== null ? `rated ${bar.y}` : `guess ${s.score.toFixed(1)}`, under = bar.y !== null ? bar.y < cut : !!s && r1(s.score) < cut;
        if (g.startsWith("guess")) saw(p.id);
        text.textContent = bar.skip ? "Folded: not scored" : g ? `Folded: ${g}${under ? `, under ${cut}` : ""}` : "Folded"; bar.mark(false); return;
      }
      if (dead) { text.textContent = "Reload this page"; text.title = "The extension was reloaded or updated. This page still runs the old copy, which can no longer score or save ratings."; return; }
      const high = bar.mark();
      if (s?.k > 1) text.title = `From ${s.k} moments of the video.`;
      if (note) { text.textContent = note; return; }
      if (bar.skip) { text.textContent = "Not scored"; text.title = "Pictures that may show a child are never scored."; return; }
      if (!s) { text.textContent = "…"; return; }
      if (hid(s) && bar.y === null) { text.textContent = "Rate first"; text.title = "One post in three hides the guess, to check the model honestly."; return; }
      if (!s.show) { text.textContent = bar.y === null ? "No guess yet" : "Rated"; return; }
      if (bar.y === null) saw(p.id); text.innerHTML = (high ? '<span class="star">★</span> ' : "") + (bar.y === null ? "Guess" : "Guess was") + " <b></b>"; if (high) text.title = ("Among the highest fifth of the guesses on your last 100 posts. " + text.title).trim(); text.querySelector("b").textContent = s.score.toFixed(1);
    };
    async function rate(y) {
      if (bar.y === y) return; // a second click on the same number keeps the rating; × removes it
      const exposed = drawn.has(p.id); // before this click: the click itself shows the guess
      const before = bar.y; bar.y = y; opened.add(p.id); bar.draw();
      try { await ask("rate", { id: p.id, acct: p.acct, y, post: { ...bar.post, hidden: hid(bar.post), exposed } }); known.set(p.id, { post: bar.post, y: bar.y }); refresh(); }
      catch (e) { if (bar.post) saw(p.id); bar.y = before; bar.draw("Not saved"); console.warn("taste:", e); } // the guess was on screen a moment
    }
    async function unrate() {
      const before = bar.y; if (before === null) return; bar.y = null; bar.draw();
      try { await ask("unrate", { id: p.id }); known.set(p.id, { post: bar.post, y: null }); refresh(); }
      catch (e) { bar.y = before; bar.draw("Not removed"); console.warn("taste:", e); }
    }
    article.append(host); near.observe(article); return bar;
  }

  // After a rating, posts on the page that are not rated yet get their guess again from the updated model.
  let again; const refresh = () => { clearTimeout(again); again = setTimeout(() => { for (const [a, b] of bars) if (b.post && b.y === null && a.isConnected) { b.stale = true; watch.unobserve(a); watch.observe(a); } }, 400); };

  function attach(article) { // a post's bar, with what is already known about the post; synchronous, so in the frame it appears
    if (!on || adFold(article)) return null; const p = post(article); if (!p) return null;
    let bar = bars.get(article);
    if (bar && bar.p.id !== p.id) { drop(article, bar); bar = null; } // the page reuses elements
    if (!bar) {
      bar = makeBar(article, p); bars.set(article, bar);
      const k = known.get(p.id); if (k) Object.assign(bar, { post: k.post, y: k.y, skip: !!k.skip, asked: !!k.asked });
      bar.redraw();
    }
    return bar;
  }
  function score(article) {
    const bar = attach(article); if (!bar || bar.busy || bar.skip || (bar.post && !bar.stale)) return;
    if (bar.post) return look(article, bar); // its code is known: quick
    want.add(article); next();
  }
  // New pictures take a moment each, so they go one at a time: the post nearest the middle of the window first, or, with
  // "only posts above", the nearest post below the window first, since only those can still fold without moving the page.
  const want = new Set(); let busy = false;
  function next() {
    if (busy || !on) return; let best = null, least = Infinity;
    for (const a of want) {
      if (!a.isConnected || !bars.has(a)) { want.delete(a); continue; }
      const r = a.getBoundingClientRect(); if (r.bottom < -reach() - 50 || r.top > innerHeight + reach() + 50) continue; // scrolled past: later, if it comes back
      const mid = Math.max(0, r.top - innerHeight / 2, innerHeight / 2 - r.bottom), d = !only ? mid : r.top >= innerHeight ? r.top - innerHeight : 1e5 + mid;
      if (d < least) { least = d; best = a; }
    }
    if (best) want.delete(best);
    else for (const [a, b] of bars) if (b.frames.length && b.post && !b.busy && a.isConnected) { best = a; break; } // nothing new to score: further frames of a video
    if (!best) return; busy = true; look(best, bars.get(best), true).finally(() => { busy = false; next(); });
  }
  async function look(article, bar, fresh = false) { // fresh: from a new picture or frame; otherwise the known code under the updated model
    const p = bar.p; let m;
    if (bar.busy) return; bar.busy = true; bar.stale = false;
    try {
      if (bar.post) m = { z: bar.post.z, k: bar.post.k, ...(fresh && bar.frames.length ? { rgb: bar.frames.shift() } : {}) };
      else {
        const el = picture(article); if (!el) { setTimeout(() => article.isConnected && !bar.post && score(article), 700); return; }
        m = await read(el); if (el.tagName === "VIDEO") bar.times.push(el.currentTime);
      }
      const s = await ask("score", { ...p, ...m });
      if (s.skip) { bar.skip = true; known.set(p.id, { post: null, y: null, skip: true }); bar.draw(); return; } // never scored
      if (s.ask) { bar.skip = bar.asked = true; bar.post = null; known.set(p.id, { post: null, y: null, skip: true, asked: true }); bar.mark(false); bar.ask(); return; }
      const old = bar.post ? null : (await ask("rated", { ids: [p.id] }))[p.id];
      if (old) { bar.y = old.y; s.score = old.score; s.show = old.show; } // keep the guess made before the rating
      else if (bar.y !== null) { // frames seen after the rating: they improve what the model learns from it, not the guess on record
        s.score = bar.post.score; s.show = bar.post.show; s.top = bar.post.top; await ask("frames", { id: p.id, z: s.z, k: s.k });
      }
      bar.post = s; known.set(p.id, { post: s, y: bar.y }); bar.draw();
    } catch (e) { if (bar.post) bar.frames = []; else { bar.tries++; bar.again = Date.now() + 3000 * bar.tries; bar.draw(bar.tries < 4 ? "…" : "No guess"); } console.warn("taste:", e.message); }
    finally { bar.busy = false; if (bar.stale && bar.post && bar.y === null) look(article, bar); else if (!fresh) next(); }
  }

  // Videos: up to 8 frames, taken as the video plays in view, with growing gaps (about the first 18 seconds). Never seeks.
  const FRAMES = 8;
  setInterval(() => {
    if (!on || dead || document.hidden) return;
    for (const a of document.querySelectorAll("article")) { // a post in view that was missed or failed gets another try
      if (adFold(a)) continue;
      const b = bars.get(a), r = a.getBoundingClientRect();
      if (r.bottom > 0 && r.top < innerHeight + (only ? reach() : 0) && (!b || (!b.post && !b.skip && !b.busy && b.tries < 4 && Date.now() > b.again))) score(a);
    }
    for (const [a, b] of bars) {
      if (!b.post || b.skip || (b.post.k ?? 1) + b.frames.length >= FRAMES) continue;
      const r = a.getBoundingClientRect(); if (r.bottom < innerHeight * 0.3 || r.top > innerHeight * 0.7) continue;
      const el = picture(a); if (el?.tagName !== "VIDEO" || el.paused) continue;
      const t = el.currentTime, gap = 1 + 0.5 * Math.max(0, b.times.length - 1); if (b.times.some((u) => Math.abs(u - t) < gap)) continue;
      b.times.push(t); read(el).then((m) => { if (m.rgb) { b.frames.push(m.rgb); next(); } }, () => {});
    }
  }, 400);

  const watch = new IntersectionObserver((es) => es.forEach((e) => e.isIntersecting && score(e.target)), { rootMargin: `${AHEAD}px 0px` });
  const seen = new WeakSet();
  const meet = (a) => { if (!seen.has(a)) { seen.add(a); watch.observe(a); } score(a); };
  const scan = () => {
    if (!on) return;
    for (const a of document.querySelectorAll("article")) if (!seen.has(a)) { seen.add(a); watch.observe(a); }
    for (const a of bars.keys()) if (!a.isConnected) bars.delete(a);
  };
  // Posts are taken in as they are added, in the same task, before the browser draws them: Instagram measures the height
  // they have then. A post whose links come a little later is taken in when they do.
  let t; new MutationObserver((ms) => {
    if (!on) return; const add = new Set();
    for (const m of ms) {
      for (const n of m.addedNodes) {
        if (n.nodeType !== 1 || n.dataset?.taste) continue;
        if (n.tagName === "ARTICLE") add.add(n); else if (n.firstElementChild) for (const a of n.querySelectorAll("article")) add.add(a);
      }
      const a = m.target.closest?.("article"); if (a && !bars.has(a)) add.add(a);
    }
    for (const a of add) if (a.isConnected) meet(a);
    clearTimeout(t); t = setTimeout(scan, 250);
  }).observe(document.body, { childList: true, subtree: true });
  const set = (v) => { on = v; for (const b of bars.values()) b.redraw(); for (const a of document.querySelectorAll("article")) adFold(a); if (v) for (const a of document.querySelectorAll("article")) { seen.add(a); watch.unobserve(a); watch.observe(a); } };
  chrome.storage.local.get({ on: true, marks: true, only: false, cut: 7, ads: true }).then((v) => { marks = v.marks; only = v.only; cut = +v.cut; ads = v.ads; set(v.on); });
  chrome.storage.onChanged.addListener((c) => user(() => { // the user changed a switch: posts may move
    if (c.marks) { marks = c.marks.newValue; for (const b of bars.values()) if (b.post) b.draw(); }
    if (c.on) set(c.on.newValue);
    if (c.ads) { ads = c.ads.newValue; for (const a of document.querySelectorAll("article")) adFold(a); }
    if (c.only || c.cut) { if (c.only) only = c.only.newValue; if (c.cut) cut = +c.cut.newValue; for (const b of bars.values()) b.redraw(); next(); }
  }));
})();
