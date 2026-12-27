// Adds a small bar under each post in the feed: the guess, and 0-10 buttons to rate the post.
// It only reads pictures already on screen. It never scrolls, clicks, likes, follows or loads pages.
// With "only posts above" on, a post whose guess is under the threshold folds to its bar; one click shows it.
// With "fold ads" on, a post labelled "Ad" folds to a line the same way. Ads are never scored or rated.
(() => {
  const ask = async (type, m = {}) => { // gives up after a minute, so that one lost answer cannot hold up the rest
    let t; const r = await Promise.race([chrome.runtime.sendMessage({ to: "taste", type, ...m }), new Promise((ok) => { t = setTimeout(ok, 60e3); })]).finally(() => clearTimeout(t)); if (!r || r.error) throw new Error(r?.error ?? "no answer"); return r.ok; };
  const bars = new Map(), known = new Map(); // article -> bar; post id -> {post, y}
  const AHEAD = 700; // pixels: about one post ahead
  let on = true, marks = true, only = false, cut = 7, how = null; const opened = new Set(); // posts unfolded or rated by the user
  // With "only posts above", pictures the page has already loaded further down are scored early, so they can fold before
  // they are reached, and only the random check posts keep their guess hidden.
  const reach = () => (only ? Math.max(AHEAD, 2.5 * innerHeight) : AHEAD), hid = (s) => s.hidden && (!only || s.check);
  const fold = document.createElement("style"); fold.textContent = "article[data-taste-fold] > :not([data-taste]) { display: none !important; }"; document.documentElement.append(fold);
  let ads = true; const adSeen = new WeakMap(), adOpen = new Set();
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
    if (!ad) { if (h) { h.remove(); delete a.dataset.tasteFold; } return false; }
    const b = bars.get(a); if (b) { b.mark(false); b.host.remove(); bars.delete(a); }
    const sig = adSeen.get(a).sig, f = ads && !adOpen.has(sig);
    if (!h) {
      h = document.createElement("div"); h.dataset.taste = "ad"; h.style.cssText = `background: ${solid(a)}; --ink: ${getComputedStyle(a).color}`;
      const r = h.attachShadow({ mode: "open" }); r.innerHTML = `<style>${CSS}</style><div class="bar folded"><span class="guess">Folded: ad</span><button class="open">Show</button></div>`;
      r.querySelector(".open").addEventListener("click", (e) => { e.stopPropagation(); adOpen.add(sig); adFold(a); }); a.append(h);
    }
    h.style.display = f ? "" : "none"; if (f) a.dataset.tasteFold = ""; else delete a.dataset.tasteFold; return true;
  }

  const CSS = `
    :host { all: initial; display: block; }
    .bar { display: flex; align-items: center; gap: 10px; padding: 8px; font: 13px/1.3 -apple-system, "Segoe UI", Roboto, sans-serif; color: var(--ink, #111); }
    .guess { min-width: 96px; opacity: .85; } .guess b { font-size: 16px; font-variant-numeric: tabular-nums; }
    .star { color: #f5a623; }
    .nums { display: flex; flex: 1; gap: 2px; } .ask .nums button { flex: none; padding: 5px 10px; }
    button { all: unset; box-sizing: border-box; cursor: pointer; text-align: center; flex: 1; min-width: 20px; padding: 5px 0; border-radius: 6px; background: rgba(128,128,128,.16); font-variant-numeric: tabular-nums; }
    button:hover { background: rgba(128,128,128,.35); } button:disabled { opacity: .4; cursor: default; } button:focus-visible { outline: 2px solid #0095f6; }
    button[aria-pressed=true] { background: #0095f6; color: #fff; font-weight: 600; }
    .open { display: none; } .folded { padding: 6px 8px; opacity: .75; } .folded .guess { flex: 1; } .folded .nums { display: none; } .folded .open { display: block; flex: none; padding: 5px 12px; }`;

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
  // Shown once the post reaches into the upper part of the window, so that two bars never overlap.
  const near = new IntersectionObserver((es) => es.forEach((e) => { const b = bars.get(e.target); if (b) b.host.style.visibility = e.isIntersecting || b.folded ? "" : "hidden"; }), { rootMargin: "0px 0px -35% 0px" });

  function makeBar(article, p) {
    const host = document.createElement("div"); host.dataset.taste = p.id;
    // Posts are often taller than the window, so the bar stays at the bottom of the window while its post is on screen.
    host.style.cssText = `position: sticky; bottom: 0; z-index: 2; visibility: hidden; background: ${solid(article)}; --ink: ${getComputedStyle(article).color}`;
    const root = host.attachShadow({ mode: "open" });
    root.innerHTML = `<style>${CSS}</style><div class="bar"><span class="guess" aria-live="polite">…</span><div class="nums" role="group" aria-label="Rate this post from 0 to 10"></div><button class="open">Show</button></div>`;
    const text = root.querySelector(".guess"), nums = root.querySelector(".nums"), bar = { host, p, post: null, y: null, times: [], frames: [], tries: 0, again: 0 };
    bar.mark = (show = true) => { // two coloured strips beside the post; never on a post whose guess is hidden, nor on a rated one
      const s = bar.post, yes = show && on && marks && !bar.folded && s?.top && s.show && !hid(s) && bar.y === null;
      article.style.boxShadow = yes ? "-5px 0 0 0 #f5a623, 5px 0 0 0 #f5a623" : ""; return yes;
    };
    bar.fold = () => { // under the threshold, or not scored by rule: the post folds to this bar
      // a rated post goes by the user's own rating; others by the guess as shown (one decimal); check posts stay open
      const s = bar.post, was = bar.folded, low = bar.y !== null ? bar.y < cut : !!s && s.show && !hid(s) && Math.round(s.score * 10) / 10 < cut;
      const f = on && only && !opened.has(p.id) && (bar.asked || bar.skip || low);
      bar.folded = f; if (f) article.dataset.tasteFold = ""; else delete article.dataset.tasteFold;
      root.querySelector(".bar").classList.toggle("folded", f); host.style.display = !on || (bar.skip && !bar.asked && !f) ? "none" : "";
      if (f) host.style.visibility = ""; else if (was) { near.unobserve(article); near.observe(article); } return f;
    };
    bar.redraw = () => (bar.asked ? bar.ask() : bar.draw());
    root.querySelector(".open").addEventListener("click", (e) => { e.stopPropagation(); opened.add(p.id); bar.redraw(); });
    for (let i = 0; i <= 10; i++) {
      const b = document.createElement("button"); b.textContent = i; b.setAttribute("aria-pressed", "false"); b.disabled = true;
      b.addEventListener("click", (e) => { e.stopPropagation(); rate(i); }); nums.append(b);
    }
    bar.ask = () => { // the picture may show someone under 18: no score unless the user says the account is an adult's
      root.querySelector(".bar").classList.add("ask"); text.textContent = "Not scored: age unclear"; text.title = "Pictures that may show someone under 18 are not scored. The button clears this account for good.";
      const b = document.createElement("button"); b.textContent = "It's an adult"; nums.replaceChildren(b); if (bar.fold()) text.textContent = "Folded: age unclear";
      b.addEventListener("click", async (e) => {
        e.stopPropagation(); await ask("adult", { acct: p.acct }); known.clear();
        for (const [a, o] of [...bars]) if (o.asked && o.p.acct === p.acct) { o.host.remove(); bars.delete(a); score(a); }
      });
    };
    bar.draw = (note) => {
      const s = bar.post; nums.childNodes.forEach((b, i) => { b.disabled = !s; b.setAttribute("aria-pressed", String(bar.y === i)); });
      text.title = "";
      if (bar.fold()) { text.textContent = bar.skip ? "Folded: not scored" : bar.y !== null ? `Folded: rated ${bar.y}, under ${cut}` : `Folded: guess ${s.score.toFixed(1)}, under ${cut}`; return; }
      const high = bar.mark();
      if (s?.k > 1) text.title = `From ${s.k} moments of the video.`;
      if (note) { text.textContent = note; return; }
      if (!s) { text.textContent = "…"; return; }
      if (hid(s) && bar.y === null) { text.textContent = "Rate first"; text.title = "One post in three hides the guess, to check the model honestly."; return; }
      if (!s.show) { text.textContent = bar.y === null ? "No guess yet" : "Rated"; return; }
      text.innerHTML = (high ? '<span class="star">★</span> ' : "") + (bar.y === null ? "Guess" : "Guess was") + " <b></b>"; if (high) text.title = ("Among the highest fifth of the guesses on your last 100 posts. " + text.title).trim(); text.querySelector("b").textContent = s.score.toFixed(1);
    };
    async function rate(y) {
      const before = bar.y; bar.y = before === y ? null : y; opened.add(p.id); bar.draw();
      try { if (bar.y === null) await ask("unrate", { id: p.id }); else await ask("rate", { id: p.id, acct: p.acct, y, post: { ...bar.post, hidden: hid(bar.post) } }); known.set(p.id, { post: bar.post, y: bar.y }); refresh(); }
      catch (e) { bar.y = before; bar.draw("Not saved"); console.warn("taste:", e); }
    }
    article.append(host); near.unobserve(article); near.observe(article); return bar;
  }

  // After a rating, posts on the page that are not rated yet get their guess again from the updated model.
  let again; const refresh = () => { clearTimeout(again); again = setTimeout(() => { for (const [a, b] of bars) if (b.post && b.y === null && a.isConnected) { b.stale = true; watch.unobserve(a); watch.observe(a); } }, 400); };

  async function score(article) {
    if (!on || adFold(article)) return; const p = post(article); if (!p) return;
    let bar = bars.get(article);
    if (bar && bar.p.id !== p.id) { bar.mark(false); bar.host.remove(); delete article.dataset.tasteFold; bars.delete(article); bar = null; } // the page reuses elements
    if (bar?.busy || (bar && (bar.skip || (bar.post && !bar.stale)))) return;
    if (!bar) { bar = makeBar(article, p); bars.set(article, bar); }
    const k = known.get(p.id); if (k && !bar.stale) { bar.post = k.post; bar.y = k.y; bar.draw(); return; }
    if (bar.post) return look(article, bar); // its code is known: quick
    want.add(article); next();
  }
  // New pictures take a moment each, so they go one at a time, the post nearest the middle of the window first.
  const want = new Set(); let busy = false;
  function next() {
    if (busy || !on) return; let best = null, least = Infinity;
    for (const a of want) {
      if (!a.isConnected || !bars.has(a)) { want.delete(a); continue; }
      const r = a.getBoundingClientRect(); if (r.bottom < -reach() - 50 || r.top > innerHeight + reach() + 50) continue; // scrolled past: later, if it comes back
      const d = Math.max(0, r.top - innerHeight / 2, innerHeight / 2 - r.bottom); if (d < least) { least = d; best = a; }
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
      if (s.skip) { bar.skip = true; bar.mark(false); bar.draw(); return; } // never scored: no bar, or a folded one
      if (s.ask) { bar.skip = bar.asked = true; bar.post = null; bar.mark(false); bar.ask(); return; }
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
    if (!on || document.hidden) return;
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
  const scan = () => {
    if (!on) return;
    for (const a of document.querySelectorAll("article")) if (!seen.has(a)) { seen.add(a); watch.observe(a); }
    for (const a of bars.keys()) if (!a.isConnected) bars.delete(a);
  };
  let t; new MutationObserver(() => { clearTimeout(t); t = setTimeout(scan, 250); }).observe(document.body, { childList: true, subtree: true });
  const set = (v) => { on = v; for (const b of bars.values()) b.redraw(); for (const a of document.querySelectorAll("article")) adFold(a); if (v) { scan(); for (const x of document.querySelectorAll("article")) { watch.unobserve(x); watch.observe(x); } } };
  chrome.storage.local.get({ on: true, marks: true, only: false, cut: 7, ads: true }).then((v) => { marks = v.marks; only = v.only; cut = +v.cut; ads = v.ads; set(v.on); });
  chrome.storage.onChanged.addListener((c) => { if (c.marks) { marks = c.marks.newValue; for (const b of bars.values()) if (b.post) b.draw(); } if (c.on) set(c.on.newValue);
    if (c.ads) { ads = c.ads.newValue; for (const a of document.querySelectorAll("article")) adFold(a); }
    if (c.only || c.cut) { if (c.only) only = c.only.newValue; if (c.cut) cut = +c.cut.newValue; for (const b of bars.values()) b.redraw(); next(); } });
})();
