#!/usr/bin/env python3

(public copy: this script uses the discovery study's helper `discover.py`, which reads Instagram's similar-account
lists and is left out with the other Instagram tools, so it does not run from this repository as it stands)
"""Model versus Instagram: two blind batches a week apart (PROTOCOL.md, "Model versus Instagram: two blind
batches"; planned before picking).

  replicate_ig.py pick ROOT                         freeze both batches -> ROOT/site_igA/, ROOT/site_igB/,
                                                    results/ig2_pred.json (opaque ids; SHA-256 printed) and the
                                                    private map results/ig2_map.json
  replicate_ig.py eval ROOT RATINGS_A [RATINGS_B]   -> results/ig2_eval.json (the e-BH decision needs both batches)
  replicate_ig.py reveal ROOT RATINGS_A RATINGS_B   everyone rated 7+ with handles -> ROOT/site_ig_reveal/ (private)
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]

SEED = 20261201
N_UNI, N_TOP, N_REP = 45, 8, 10
BOOT = 10000
LEDGER = os.path.join(HERE, "test_ledger.csv")


def oid(tag, u):
    return "g" + hashlib.sha1(("%d|%s|%s" % (SEED, tag, u)).encode()).hexdigest()[:9]


def candidates(R, N1, N2):
    """The photo sets' candidate list: unrated, kept, age-screened round-1/2 discovery people."""
    from discover import AGE_MIN, YOUNG_PERSON, kept_people
    from photosets import rated_discovery
    done = rated_discovery(N1, N2)
    out = []
    for tag, folder in (("discover", N1), ("discover2", N2)):
        age = json.load(open(os.path.join(folder, "results/age.json")))
        for u in kept_people(folder):
            g = age.get(u, {})
            if u in done or not g.get("n") or g["age_median"] < AGE_MIN or g["young_median"] >= YOUNG_PERSON:
                continue
            out.append((tag, folder, u))
    return out


def pick(a):
    from discover import ig_rank, kept_people, same_share, thumbs
    from photosets import rated_discovery
    R = os.path.abspath(a.root)
    N1, N2, N3 = (os.path.join(R, d) for d in ("discover", "discover2", "discover3"))
    rng = np.random.default_rng(SEED)
    cands = candidates(R, N1, N2)
    psmap = json.load(open(os.path.join(R, "results/photosets_map.json")))
    ps_new = {(v["folder"], v["user"]) for v in psmap.values() if v["folder"] != "."}
    never = [c for c in cands if (c[0], c[2]) not in ps_new]
    shown = set(kept_people(R)) | rated_discovery(N1, N2) | {v["user"] for v in psmap.values()}
    shown |= set(json.load(open(os.path.join(N3, "results/r3_map.json")))["map"].values())
    E = {}
    for folder in (R, N1, N2, N3):
        for u in kept_people(folder):
            f = os.path.join(folder, "cut", u, "sface.npz")
            if os.path.exists(f):
                e = np.load(f)["emb"]
                if len(e) >= 2:
                    E[(folder, u)] = (e, same_share(e))
    kept, kept_keys, why = [], set(), {"same person as an account shown before": 0, "same person as another candidate": 0,
                                       "no face codes to check": 0}
    for j in rng.permutation(len(never)):
        tag, folder, u = never[j]
        key = (folder, u)
        if key not in E:
            why["no face codes to check"] += 1
        else:
            A, wa = E[key]
            hit = None
            for (g, v), (Bm, wb) in E.items():
                if (g, v) == key:
                    continue
                lim = 0.9 * min(wa, wb)
                if lim > 0 and same_share(A, Bm) >= lim:
                    if v in shown:
                        hit = "same person as an account shown before"; break
                    if (g, v) in kept_keys:
                        hit = "same person as another candidate"; break
            if hit:
                why[hit] += 1
                continue
        kept.append((tag, folder, u)); kept_keys.add(key)
    sc = {}
    for tag, folder in (("discover", N1), ("discover2", N2)):
        for p in json.load(open(os.path.join(folder, "results/discover_scores.json")))["people"]:
            sc[(tag, p["user"])] = p["score"]
    assert all((t, u) in sc for t, _, u in kept), "a candidate has no frozen model score"
    order, sig = ig_rank(R, [u for _, _, u in kept])
    grank = {u: i for i, u in enumerate(order)}
    half = {"A": kept[:len(kept) // 2], "B": kept[len(kept) // 2:]}
    pred = {"seed": SEED, "n_candidates": len(cands), "n_never_shown": len(never), "n_kept": len(kept), "passed_over": why,
            "batches": {}}
    idmap = {}
    shows = {}
    for X in ("A", "B"):
        H = half[X]
        uni = [H[i] for i in sorted(rng.choice(len(H), N_UNI, replace=False).tolist())]
        mtop = sorted(H, key=lambda c: -sc[(c[0], c[2])])[:N_TOP]
        itop = sorted(H, key=lambda c: grank[c[2]])[:N_TOP]
        arms = {}
        for arm, lst in (("uniform", uni), ("model", mtop), ("instagram", itop)):
            for c in lst:
                arms.setdefault(c, []).append(arm)
        hrank = {c: i + 1 for i, c in enumerate(sorted(H, key=lambda c: grank[c[2]]))}
        rows = []
        for c in H:
            i = oid(c[0], c[2]); idmap[i] = {"user": c[2], "folder": c[0]}
            rows.append({"id": i, "model": round(sc[(c[0], c[2])], 4), "ig_rank_in_half": hrank[c],
                         "ig_count": sig[c[2]][0], "arms": arms.get(c, [])})
        pred["batches"][X] = {"n_half": len(H), "people": rows}
        shows[X] = [c for c in H if c in arms]
    uniA =[r["id"] for r in pred["batches"]["A"]["people"] if "uniform" in r["arms"]]
    pred["repeats_B"] = sorted(rng.choice(uniA, N_REP, replace=False).tolist())
    path = os.path.join(R, "results/ig2_pred.json")
    json.dump(pred, open(path, "w"), indent=1)
    json.dump(idmap, open(os.path.join(R, "results/ig2_map.json"), "w"), indent=1)
    page = os.path.join(os.path.dirname(HERE), "photoset.html")
    for X in ("A", "B"):
        site = os.path.join(R, "site_ig" + X)
        shutil.rmtree(site, ignore_errors=True); os.makedirs(site)
        shutil.copyfile(page, os.path.join(site, "index.html"))
        items = []
        for c in shows[X]:
            i = oid(c[0], c[2])
            n = thumbs(c[1], c[2], os.path.join(site, "thumbs", i), 12)
            items.append({"id": i, "pass": 1, "kind": "rate", "n": n, "g": i})
        if X == "B":
            for i in pred["repeats_B"]:
                src = os.path.join(R, "site_igA", "thumbs", i)
                shutil.copytree(src, os.path.join(site, "thumbs", i))
                items.append({"id": i, "pass": 1, "kind": "rate", "n": len(os.listdir(src)), "g": i})
        items = [items[k] for k in rng.permutation(len(items))]
        json.dump(items, open(os.path.join(site, "items.json"), "w"))
        print("batch %s: half %d people; %d screens" % (X, len(half[X]), len(items)), flush=True)
    print("candidates %d; never shown %d; kept %d; passed over %s" % (len(cands), len(never), len(kept), why))
    for X in ("A", "B"):
        P = pred["batches"][X]["people"]
        print("batch %s arms: uniform %d, model top %d, instagram top %d, model&instagram %d, shown %d"
              % (X, sum("uniform" in p["arms"] for p in P), sum("model" in p["arms"] for p in P),
                 sum("instagram" in p["arms"] for p in P), sum({"model", "instagram"} <= set(p["arms"]) for p in P),
                 sum(bool(p["arms"]) for p in P)))
    print("ig2_pred.json sha256 %s" % hashlib.sha256(open(path, "rb").read()).hexdigest())


# ---------------------------------------------------------------- scoring

def answers(path):
    eff = {}
    for line in open(path):
        r = json.loads(line)
        if r.get("undo"):
            eff.pop(r["id"], None)
        else:
            eff[r["id"]] = r
    flagged = {k for k, v in eff.items() if v.get("reason") == "under18"}
    rated = {k: v["rating"] for k, v in eff.items() if not v.get("skip") and isinstance(v.get("rating"), int)}
    return rated, flagged


def boot_d(m, i, y, rng):
    from scipy.stats import spearmanr
    d0 = spearmanr(m, y)[0] - spearmanr(i, y)[0]
    n = len(y); le = 0; ok = 0; ds = []
    for _ in range(BOOT):
        b = rng.integers(0, n, n)
        d = spearmanr(m[b], y[b])[0] - spearmanr(i[b], y[b])[0]
        if d == d:
            ok += 1; le += d <= 0; ds.append(d)
    return float(d0), (le + 1) / (ok + 1), [float(x) for x in np.percentile(ds, [2.5, 97.5])]


def score_batch(P, rated, flagged, rng):
    from scipy.stats import mannwhitneyu, spearmanr
    from gap_checks import e_calibrate, reg_estimator, t_ci
    people = [p for p in P["people"] if p["id"] not in flagged]
    uni = [p for p in people if "uniform" in p["arms"] and p["id"] in rated]
    m = np.array([p["model"] for p in uni]); i = -np.array([p["ig_rank_in_half"] for p in uni], float)
    y = np.array([rated[p["id"]] for p in uni], float)
    d, p, ci = boot_d(m, i, y, rng)
    out = {"n_uniform_rated": len(uni), "spearman_model": round(float(spearmanr(m, y)[0]), 4),
           "spearman_instagram": round(float(spearmanr(i, y)[0]), 4), "D": round(d, 4), "D_ci95": [round(x, 4) for x in ci],
           "p_one_sided": p, "e": round(e_calibrate(p), 4), "mean_rating_uniform": round(float(y.mean()), 3)}
    tm = [rated[q["id"]] for q in people if "model" in q["arms"] and q["id"] in rated]
    ti = [rated[q["id"]] for q in people if "instagram" in q["arms"] and q["id"] in rated]
    out["H2"] = {"model_top_mean": round(float(np.mean(tm)), 3), "instagram_top_mean": round(float(np.mean(ti)), 3),
                 "p_one_sided": float(mannwhitneyu(tm, ti, alternative="greater").pvalue), "n": [len(tm), len(ti)]}
    fb = np.array([q["model"] for q in people])
    fl = np.array([q["model"] for q in uni])
    for thr in (7, 8):
        yl = (y >= thr).astype(float)
        est, var, cest, cvar, lam = reg_estimator(yl, fl, fb.mean(), len(people))
        out["share_%dplus" % thr] = {"ppi": round(est, 4), "ci95": t_ci(est, var, len(yl) - 1),
                                     "classical": round(cest, 4), "count_in_half": round(est * len(people), 1)}
    return out


def ebh_decision(new_p, new_e, alpha=0.10):
    import csv
    from gap_checks import e_calibrate
    rows = [r for r in csv.DictReader(open(LEDGER, encoding="utf-8")) if r["outcome"].strip().lower() != "not run"]
    ps = []
    for r in rows:
        try:
            ps.append(min(max(float(r["p_one_sided"]), 0.0), 1.0))
        except (TypeError, ValueError):
            ps.append(1.0)
    es = [e_calibrate(p) for p in ps] + [new_e]
    ps = ps + [new_p]
    K = len(es)
    eo = sorted(range(K), key=lambda j: -es[j])
    k = 0
    for r_, j in enumerate(eo, 1):
        if es[j] >= K / (alpha * r_):
            k = r_
    ebh = set(eo[:k])
    cK = sum(1.0 / i for i in range(1, K + 1))
    po = sorted(range(K), key=lambda j: ps[j])
    kb = 0
    for r_, j in enumerate(po, 1):
        if ps[j] <= alpha / cK * r_ / K:
            kb = r_
    by = set(po[:kb])
    return {"tests": K, "eBH_discoveries": len(ebh), "eBH_threshold": round(K / (alpha * max(k, 1)), 2),
            "new_row_eBH": (K - 1) in ebh, "BY_discoveries": len(by), "new_row_BY": (K - 1) in by}


def evaluate(a):
    from scipy.stats import chi2, spearmanr
    R = os.path.abspath(a.root)
    P = json.load(open(os.path.join(R, "results/ig2_pred.json")))
    rng = np.random.default_rng(SEED)
    out = {}
    rA, fA = answers(a.ratings_a)
    out["A"] = score_batch(P["batches"]["A"], rA, fA, rng)
    if a.ratings_b:
        rB, fB = answers(a.ratings_b)
        flagged = fA | fB
        out["B"] = score_batch(P["batches"]["B"], rB, flagged, rng)
        reps = [i for i in P["repeats_B"] if i in rA and i in rB and i not in flagged]
        x0 = np.array([rA[i] for i in reps], float); x1 = np.array([rB[i] for i in reps], float)
        out["repeats_week_apart"] = {"n": len(reps), "spearman": round(float(spearmanr(x0, x1)[0]), 4),
                                     "mean_change": round(float((x1 - x0).mean()), 3), "within_1": int((abs(x1 - x0) <= 1).sum())}
        e = out["A"]["e"] * out["B"]["e"]
        pf = float(chi2.sf(-2 * (math.log(out["A"]["p_one_sided"]) + math.log(out["B"]["p_one_sided"])), 4))
        out["H1"] = {"e_combined": round(e, 4), "fisher_p": pf}
        out["H1"].update(ebh_decision(pf, e))
        out["H1"]["decision"] = "established" if out["H1"]["new_row_eBH"] else "not established"
        h2 = [out[X]["H2"]["p_one_sided"] for X in ("A", "B")]
        out["H2_fisher_p"] = float(chi2.sf(-2 * sum(math.log(max(p, 1e-300)) for p in h2), 4))
    json.dump(out, open(os.path.join(R, "results/ig2_eval.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


def reveal(a):
    import html
    R = os.path.abspath(a.root)
    P = json.load(open(os.path.join(R, "results/ig2_pred.json")))
    idmap = json.load(open(os.path.join(R, "results/ig2_map.json")))
    rA, fA = answers(a.ratings_a)
    rB, fB = answers(a.ratings_b)
    flagged = fA | fB
    site = os.path.join(R, "site_ig_reveal"); shutil.rmtree(site, ignore_errors=True); os.makedirs(site)
    picks = []
    for X, rated in (("A", rA), ("B", rB)):
        for p in P["batches"][X]["people"]:
            if p["id"] in rated and p["id"] not in flagged and rated[p["id"]] >= 7:
                picks.append((rated[p["id"]], p["model"], X, p["id"]))
    picks.sort(key=lambda t: (-t[0], -t[1]))
    rows = []
    for n, (r, mscore, X, i) in enumerate(picks, 1):
        src = os.path.join(R, "site_ig" + X, "thumbs", i)
        dst = os.path.join(site, "t", i); shutil.copytree(src, dst)
        k = min(4, len(os.listdir(dst)))
        u = html.escape(idmap[i]["user"])
        ims = "".join('<img src="t/%s/%d.jpg" alt="">' % (i, j) for j in range(k))
        rows.append('<li%s><div class="h"><b>%d.</b> <a href="https://www.instagram.com/%s/" target="_blank" rel="noopener">@%s</a>'
                    '<span class="r">you: %d</span></div><div class="ims">%s</div></li>' % (' class="hi"' if r >= 8 else "", n, u, u, r, ims))
    page = ("<!doctype html><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            "<title>Rated 7 or more</title><style>:root{--bg:#f6f5f2;--ink:#141413;--ink2:#5d5c57;--card:#fff;--rule:#dedcd5;--a:#2a78d6;--hi:#e8f0fb}"
            "@media (prefers-color-scheme:dark){:root{--bg:#1a1a19;--ink:#f0efec;--ink2:#b5b4ad;--card:#262624;--rule:#3a3a37;--a:#6aa6ef;--hi:#20304a}}"
            "body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 -apple-system,Helvetica,Arial,sans-serif}"
            ".w{max-width:1000px;margin:0 auto;padding:20px 16px}ol{list-style:none;padding:0}li{background:var(--card);border:1px solid var(--rule);"
            "border-radius:12px;padding:12px;margin:0 0 12px}li.hi{background:var(--hi)}.h{display:flex;gap:10px;flex-wrap:wrap;align-items:baseline}"
            ".h .r{font-weight:600}a{color:var(--a)}.ims{display:grid;grid-template-columns:repeat(4,1fr);gap:6px;margin-top:8px}"
            ".ims img{width:100%%;border-radius:6px;background:#808080}p{color:var(--ink2)}</style>"
            "<div class='w'><h1>%d people you rated 7 or more</h1><p>From the two blind batches. Rated 8 or more are tinted. "
            "Private page served from the cluster.</p><ol>%s</ol></div>" % (len(picks), "".join(rows)))
    open(os.path.join(site, "index.html"), "w").write(page)
    print("reveal: %d people rated 7+" % len(picks))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pick"); p.add_argument("root")
    p = sub.add_parser("eval"); p.add_argument("root"); p.add_argument("ratings_a"); p.add_argument("ratings_b", nargs="?")
    p = sub.add_parser("reveal"); p.add_argument("root"); p.add_argument("ratings_a"); p.add_argument("ratings_b")
    a = ap.parse_args()
    {"pick": pick, "eval": evaluate, "reveal": reveal}[a.cmd](a)
