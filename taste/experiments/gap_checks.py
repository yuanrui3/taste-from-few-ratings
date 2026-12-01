#!/usr/bin/env python3

(public copy: this script uses the discovery study's helper `discover.py`, which reads Instagram's similar-account
lists and is left out with the other Instagram tools, so it does not run from this repository as it stands)
"""The gap among Instagram, the model and the rater: four checks, no new ratings
(PROTOCOL.md, "The gap among Instagram, the model and the rater"; planned before running).

  gap_checks.py run ROOT PHOTOSETS_RATINGS   Z1, Z3, Z8 -> ROOT/results/gap_checks.json (cluster; account names
                                             stay there, the json holds aggregates only)
  gap_checks.py ledger LEDGER_CSV OUT_JSON   Z5: BH, BY and e-BH over the test ledger (no private data)

ROOT is the pool folder with discover/, discover2/ and discover3/ inside it, as on the cluster.
"""
import csv
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]

SEED = 20261130
B = 2000
REL = {"week_apart": 0.694, "within_session": 0.869}


def r4(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), 4)


def q(v, ps):
    return [r4(x) for x in np.nanpercentile(np.asarray(v, float), ps)]


def sp(x, y):
    from scipy.stats import spearmanr
    return float(spearmanr(x, y)[0])


def zs(v):
    return (v - v.mean()) / (v.std() + 1e-12)


# ---------------------------------------------------------------- signals

def follow_classifier(F, idx, all_users, train_users, follows):
    """probe_search.py's follow-list prior: followed vs suggested, on standardised L-14 no-clothing + face means."""
    from probe_search import winner_features
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.preprocessing import StandardScaler
    W = winner_features(F, idx, all_users)
    sc = StandardScaler().fit(W)
    pos = {u: i for i, u in enumerate(all_users)}
    rows = [pos[u] for u in train_users]
    clf = LogisticRegressionCV(Cs=8, cv=5, max_iter=2000).fit(sc.transform(W)[rows], [u in follows for u in train_users])
    return lambda Fx, idxx, users: clf.decision_function(sc.transform(winner_features(Fx, idxx, users)))


def crowd_scores(R, Fx, idxx, users, cut_root):
    """The adopted crowd prior (taste_onboard.crowd_score: SCUT crowd on CLIP face + SFace codes) and the MEBeauty
    dating crowd (scorer_bank.bank), for people whose codes live in cut_root."""
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler
    from sface_input import sface_means
    from mebeauty_v2 import read_rows
    A = np.logspace(-1, 5, 25)
    S = dict(np.load(os.path.join(R, "datasets/scut/scut.npz"), allow_pickle=True))
    face = np.stack([Fx["clip_face"][idxx[u]].mean(0) for u in users])
    face /= np.linalg.norm(face, axis=1, keepdims=True)
    sc = StandardScaler().fit(S["emb"])
    z_clip = zs(RidgeCV(alphas=A).fit(sc.transform(S["emb"]), S["mean"]).predict(sc.transform(face)))
    E = np.load(os.path.join(R, "datasets/scut/scut_sface.npz"))["emb"]
    ok = ~np.isnan(E).any(1)
    SF = sface_means(cut_root, users)
    sc2 = StandardScaler().fit(E[ok])
    z_sf = zs(RidgeCV(alphas=A).fit(sc2.transform(E[ok]), S["mean"][ok]).predict(sc2.transform(SF)))
    rows = read_rows(R, ["image_id", "ratings"])
    C = np.load(os.path.join(R, "datasets/mebeauty/v2/codes.npz"), allow_pickle=True)
    pos = {str(k): i for i, k in enumerate(C["image_id"])}
    order = [pos[r["image_id"]] for r in rows]
    Cc, Es = C["clip"][order].astype(np.float64), C["sface"][order]
    nr = np.array([len(r["ratings"]) for r in rows])
    y_me = np.array([np.mean([x["score"] for x in r["ratings"]]) if r["ratings"] else np.nan for r in rows])
    has = nr >= 3
    ok2 = ~np.isnan(Es).any(1) & has
    s3 = StandardScaler().fit(Es[ok2])
    zm_s = zs(RidgeCV(alphas=A).fit(s3.transform(Es[ok2]), y_me[ok2]).predict(s3.transform(SF)))
    s4 = StandardScaler().fit(Cc[has])
    zm_c = zs(RidgeCV(alphas=A).fit(s4.transform(Cc[has]), y_me[has]).predict(s4.transform(face)))
    return dict(zip(users, zs(z_clip + z_sf))), dict(zip(users, zs(zm_c + zm_s)))


# ---------------------------------------------------------------- Z1 statistics

def boot_signals(sig, y, pairs, rng):
    names = list(sig)
    n = len(y)
    est = {k: sp(sig[k], y) for k in names}
    bs = {k: np.empty(B) for k in names}
    for t in range(B):
        b = rng.integers(0, n, n)
        for k in names:
            bs[k][t] = sp(sig[k][b], y[b])
    out = {"n": n, "spearman": {k: {"est": r4(est[k]), "ci95": q(bs[k], [2.5, 97.5])} for k in names}, "diff": {}}
    for a, c in pairs:
        d = bs[a] - bs[c]
        out["diff"]["%s-%s" % (a, c)] = {"est": r4(est[a] - est[c]), "ci95": q(d, [2.5, 97.5]),
                                         "lower95_one_sided": q(d, [5])[0], "share_boot_above_0": r4(np.nanmean(d > 0))}
    return out


def r2(X, y):
    X1 = np.c_[np.ones(len(y)), X]
    beta = np.linalg.lstsq(X1, y, rcond=None)[0]
    return 1.0 - (y - X1 @ beta).var() / y.var()


def shapley_r2(X, y):
    from itertools import combinations
    p = X.shape[1]
    cache = {(): 0.0}

    def R(S):
        if S not in cache:
            cache[S] = r2(X[:, list(S)], y)
        return cache[S]
    phi = np.zeros(p)
    for j in range(p):
        others = [k for k in range(p) if k != j]
        for s in range(p):
            w = math.factorial(s) * math.factorial(p - s - 1) / math.factorial(p)
            for S in combinations(others, s):
                phi[j] += w * (R(tuple(sorted(S + (j,)))) - R(S))
    return phi, R(tuple(range(p)))


def shapley_boot(sig, y, rng):
    from scipy.stats import rankdata
    names = list(sig)
    M = np.stack([sig[k] for k in names], 1)

    def one(b):
        X = np.stack([rankdata(M[b, j]) for j in range(M.shape[1])], 1)
        return shapley_r2(X, rankdata(y[b]))
    phi, tot = one(np.arange(len(y)))
    bp, bt = [], []
    for _ in range(B):
        p_, t_ = one(rng.integers(0, len(y), len(y)))
        bp.append(p_); bt.append(t_)
    bp = np.array(bp)
    out = {"r2_all_four": r4(tot), "r2_ci95": q(bt, [2.5, 97.5]), "shares": {}}
    for j, k in enumerate(names):
        out["shares"][k] = {"r2_share": r4(phi[j]), "ci95": q(bp[:, j], [2.5, 97.5]),
                            "of_reliable_week_apart": r4(phi[j] / REL["week_apart"]),
                            "of_reliable_within_session": r4(phi[j] / REL["within_session"])}
    return out


# ---------------------------------------------------------------- Z3 estimators

def t_ci(est, var, dof):
    from scipy.stats import t
    h = t.ppf(0.975, dof) * math.sqrt(max(var, 0.0))
    return [r4(est - h), r4(est + h)]


def reg_estimator(yl, fl, fbar, N):
    """Difference/regression estimator of a finite-population mean: PPI++ with the predictions' population mean
    known exactly (every unit of the stratum has a model score); power-tuned weight, finite-population correction."""
    n = len(yl)
    vf = np.var(fl, ddof=1)
    lam = float(np.cov(yl, fl, ddof=1)[0, 1] / vf) if vf > 0 else 0.0
    est = lam * fbar + float(np.mean(yl - lam * fl))
    var = float(np.var(yl - lam * fl, ddof=1)) / n * (1 - n / N)
    cvar = float(np.var(yl, ddof=1)) / n * (1 - n / N)
    return est, var, float(np.mean(yl)), cvar, lam


def ppi_mean(yl, fl, fu, clip=True):
    """PPI++ for a mean (Angelopoulos et al. 2024): power-tuned weight, labelled + unlabelled samples."""
    n, N = len(yl), len(fu)
    vf = np.var(fl, ddof=1)
    lam = float(np.cov(yl, fl, ddof=1)[0, 1] / ((1 + n / N) * vf)) if vf > 0 else 0.0
    if clip:
        lam = min(max(lam, 0.0), 1.0)
    est = lam * float(np.mean(fu)) + float(np.mean(yl - lam * fl))
    var = lam ** 2 * float(np.var(fu, ddof=1)) / N + float(np.var(yl - lam * fl, ddof=1)) / n
    return est, var, lam


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def wrank(v, w):
    o = np.argsort(v, kind="mergesort")
    vs, cw = v[o], np.cumsum(w[o])
    r = np.empty(len(v))
    i = 0
    while i < len(vs):
        j = i
        while j + 1 < len(vs) and vs[j + 1] == vs[i]:
            j += 1
        below = cw[i - 1] if i > 0 else 0.0
        r[o[i:j + 1]] = below + (cw[j] - below) / 2
        i = j + 1
    return r


def wspearman(x, y, w):
    a, b = wrank(x, w), wrank(y, w)
    ma, mb = np.average(a, weights=w), np.average(b, weights=w)
    return float(np.sum(w * (a - ma) * (b - mb)) / math.sqrt(np.sum(w * (a - ma) ** 2) * np.sum(w * (b - mb) ** 2)))


# ---------------------------------------------------------------- Z8

def followers(header):
    m = re.search(r"(\d[\d.,]*)\s*([KkMm]?)\s*followers", header or "")
    if not m:
        return float("nan")
    v = float(m.group(1).replace(",", ""))
    return v * {"": 1, "k": 1e3, "m": 1e6}[m.group(2).lower()]


def partial_spearman(x, y, z):
    from scipy.stats import pearsonr, rankdata
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    Z = np.c_[np.ones(len(rz)), rz]
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    return float(pearsonr(ex, ey)[0])


# ---------------------------------------------------------------- run

def run(a):
    from scipy.stats import spearmanr
    from discover import effective, ig_rank, kept_people, p8_model, AGE_MIN, YOUNG_PERSON
    from photosets import N_REP, SEED as PS_SEED, rated_discovery, shown_since
    from train_eval import load, photo_index
    R = os.path.abspath(a.root)
    N1, N2, N3 = (os.path.join(R, d) for d in ("discover", "discover2", "discover3"))
    rng = np.random.default_rng(SEED)
    out = {"seed": SEED, "bootstrap": B}

    F, train, test, first, _, _, split, _ = load(R)
    idx = photo_index(F)
    all_users = sorted(set(split["train"]) | set(split["test"]))
    follows = {l.split("\t")[0] for l in open(os.path.join(R, "links/following.tsv"))
               if l.strip() and not l.startswith(("#", "username"))}

    # ---- round 1: the 168 scored candidates and the blind batch of 56
    S1 = json.load(open(os.path.join(N1, "results/discover_scores.json")))["people"]
    u168 = [p["user"] for p in S1]
    m168 = {p["user"]: p["score"] for p in S1}
    order168, sig168 = ig_rank(R, u168)
    igr168 = {u: i + 1 for i, u in enumerate(order168)}
    Fn = np.load(os.path.join(N1, "features.npz"), allow_pickle=True)
    idxn = photo_index(Fn)
    fol_all = follow_classifier(F, idx, all_users, all_users, follows)
    f168 = dict(zip(u168, fol_all(Fn, idxn, u168)))
    c168, me168 = crowd_scores(R, Fn, idxn, u168, N1)
    pred = json.load(open(os.path.join(N1, "results/discover_check3_pred.json")))
    idmap = json.load(open(os.path.join(N1, "results/discover_check3_map.json")))
    got = effective(os.path.join(N1, "site_check3/ratings.jsonl"))
    rows = [(p, idmap[p["id"]]) for p in pred]
    assert all(igr168[u] == p["ig_rank"] for p, u in rows), "Instagram ranking does not reproduce the frozen one"
    assert all(abs(m168[u] - p["score"]) < 1e-6 for p, u in rows)
    y56 = np.array([got[p["id"]] for p, _ in rows], float)
    sig56 = {"M": np.array([p["score"] for p, _ in rows]), "F": np.array([f168[u] for _, u in rows]),
             "C": np.array([c168[u] for _, u in rows]), "I": -np.array([p["ig_rank"] for p, _ in rows], float)}
    z1a = boot_signals(dict(sig56, C_mebeauty=np.array([me168[u] for _, u in rows])), y56,
                       [("M", "C"), ("M", "I"), ("F", "C"), ("F", "I"), ("C", "I"), ("M", "F")], rng)
    z1a["spearman_instagram_count_only"] = r4(sp(np.array([p["ig_count"] for p, _ in rows]), y56))
    lb = [z1a["diff"][k]["lower95_one_sided"] for k in ("M-C", "M-I", "F-C", "F-I")]
    z1a["rule_whose_data"] = "shown" if all(x is not None and x > 0 for x in lb) else "not shown"
    z1a["shapley"] = shapley_boot(sig56, y56, rng)
    out["Z1a_round1_blind_56"] = z1a

    # ---- the 99 held-out test people
    T = json.load(open(os.path.join(R, "results/test.json")))["test_predictions"]
    tu = [u for u in test if u in T]
    fol_tr = follow_classifier(F, idx, all_users, train, follows)
    c412, me412 = crowd_scores(R, F, idx, all_users, R)
    ft = fol_tr(F, idx, tu)
    yt = np.array([first[u] for u in tu], float)
    sigt = {"M": np.array([T[u] for u in tu]), "F": ft, "C": np.array([c412[u] for u in tu]),
            "C_mebeauty": np.array([me412[u] for u in tu])}
    z1b = boot_signals(sigt, yt, [("M", "C"), ("F", "C"), ("M", "F")], rng)
    z1b["followed_share_in_test"] = r4(np.mean([u in follows for u in tu]))
    out["Z1b_test_99"] = z1b

    # ---- Z3a: round 1's 168, stratified (top lists known, the rest from the random arm)
    inA = {idmap[p["id"]] for p in pred if set(p["arms"]) & {"model", "instagram"}}
    lab = [idmap[p["id"]] for p in pred if p["arms"] == ["random"]]
    Bst = [u for u in u168 if u not in inA]
    rate = {idmap[p["id"]]: got[p["id"]] for p in pred}
    z3a = {"n_known": len(inA), "n_rest": len(Bst), "n_rest_rated": len(lab)}
    fb = np.array([m168[u] for u in Bst])
    fl = np.array([m168[u] for u in lab])
    for name, fn in (("mean_rating", lambda r: r), ("share_7plus", lambda r: float(r >= 7)), ("share_8plus", lambda r: float(r >= 8))):
        yl = np.array([fn(rate[u]) for u in lab])
        sA = sum(fn(rate[u]) for u in inA)
        est, var, cest, cvar, lam = reg_estimator(yl, fl, fb.mean(), len(Bst))
        k = len(Bst) / len(u168)
        z3a[name] = {"ppi": {"est": r4((sA + len(Bst) * est) / len(u168)), "ci95": t_ci((sA + len(Bst) * est) / len(u168), k * k * var, len(lab) - 1), "lambda": r4(lam)},
                     "classical": {"est": r4((sA + len(Bst) * cest) / len(u168)), "ci95": t_ci((sA + len(Bst) * cest) / len(u168), k * k * cvar, len(lab) - 1)}}
    unitsA, unitsB = sorted(inA), lab
    w = np.r_[np.ones(len(unitsA)), np.full(len(unitsB), len(Bst) / len(unitsB))]
    for name, xf in (("instagram", lambda u: -igr168[u]), ("instagram_count", lambda u: sig168[u][0]), ("model", lambda u: m168[u])):
        x = np.array([xf(u) for u in unitsA + unitsB], float)
        yv = np.array([rate[u] for u in unitsA + unitsB], float)
        est = wspearman(x, yv, w)
        bs = []
        for _ in range(B):
            ia = rng.integers(0, len(unitsA), len(unitsA))
            ib = len(unitsA) + rng.integers(0, len(unitsB), len(unitsB))
            ii = np.r_[ia, ib]
            bs.append(wspearman(x[ii], yv[ii], w[ii]))
        z3a["weighted_spearman_" + name] = {"est": r4(est), "ci95": q(bs, [2.5, 97.5])}
    out["Z3a_round1_168"] = z3a

    # ---- Z3b: the photo sets' uniform sample of eligible round-1/2 candidates
    P = json.load(open(os.path.join(R, "results/photosets_pred.json")))
    psmap = json.load(open(os.path.join(R, "results/photosets_map.json")))
    eff = {}  # first showings only (pass 1), undos applied, skips dropped
    for line in open(a.ratings):
        r = json.loads(line)
        if r.get("pass", 1) != 1:
            continue
        if r.get("undo"):
            eff.pop(r["id"], None)
        else:
            eff[r["id"]] = r
    eff = {k: v["rating"] for k, v in eff.items() if not v.get("skip") and isinstance(v.get("rating"), int)}
    rated = json.load(open(os.path.join(R, "split/ratings_effective.json")))["first"]
    prng = np.random.default_rng(PS_SEED)
    seen = shown_since(R, N2)
    rep_pool = sorted(u for u in kept_people(R) if u in rated and u not in seen)
    reps = set(prng.choice(rep_pool, N_REP, replace=False).tolist())
    done = rated_discovery(N1, N2)
    cands = []
    for tag, folder in (("discover", N1), ("discover2", N2)):
        age = json.load(open(os.path.join(folder, "results/age.json")))
        for u in kept_people(folder):
            g = age.get(u, {})
            if u in done or not g.get("n") or g["age_median"] < AGE_MIN or g["young_median"] >= YOUNG_PERSON:
                continue
            cands.append((tag, u))
    order = prng.permutation(len(cands))
    chosen = {(v["folder"], v["user"]) for v in psmap.values() if v["folder"] != "."}
    pos_ch = [k for k, j in enumerate(order) if cands[j] in chosen]
    reps_ok = reps == {v["user"] for v in psmap.values() if v["folder"] == "."}
    examined = max(pos_ch) + 1 if len(pos_ch) == len(chosen) else None
    valid = reps_ok and len(cands) == 309 and examined == 104
    sc12 = {}
    for tag, folder in (("discover", N1), ("discover2", N2)):
        for p in json.load(open(os.path.join(folder, "results/discover_scores.json")))["people"]:
            sc12[(tag, p["user"])] = p["score"]
    if valid:
        unl = [cands[j] for j in order[examined:]]
    else:  # fall back: every candidate never shown
        unl = [c for c in cands if c not in chosen]
    no_score = [c for c in unl if c not in sc12]
    unl = [c for c in unl if c in sc12]
    labs = [(psmap[p["id"]]["folder"], psmap[p["id"]]["user"], eff[p["id"]]) for p in P["sets"] if p["id"] in eff]
    sl = np.array([sc12[(t, u)] for t, u, _ in labs])
    su = np.array([sc12[c] for c in unl])
    z3b = {"order_reproduced": bool(valid), "n_candidates": len(cands), "n_examined": examined, "n_labelled": len(labs),
           "n_unlabelled": len(unl), "n_unlabelled_without_score": len(no_score), "spearman_score_rating_on_80": r4(sp(sl, np.array([r for _, _, r in labs], float)))}
    elo, ehi = wilson(len(chosen), examined or 104)
    nhat, nlo, nhi = len(unl) * len(chosen) / (examined or 104), len(unl) * elo, len(unl) * ehi
    z3b["eligible_never_shown"] = {"est": r4(nhat), "ci95": [r4(nlo), r4(nhi)]}
    from sklearn.linear_model import LogisticRegression
    for thr in (8, 7):
        yl = np.array([float(r >= thr) for _, _, r in labs])
        folds = np.random.default_rng(SEED).permutation(len(yl)) % 10
        fl = np.empty(len(yl)); fu = np.zeros(len(su))
        for k in range(10):
            tr_ = folds != k
            lr = LogisticRegression(C=1e6, max_iter=1000).fit(sl[tr_, None], yl[tr_])
            fl[~tr_] = lr.predict_proba(sl[~tr_, None])[:, 1]
            fu += lr.predict_proba(su[:, None])[:, 1] / 10
        est, var, lam = ppi_mean(yl, fl, fu)
        lo, hi = est - 1.959964 * math.sqrt(var), est + 1.959964 * math.sqrt(var)
        clo, chi = wilson(int(yl.sum()), len(yl))
        z3b["rated_%dplus" % thr] = {
            "labelled_count": int(yl.sum()),
            "share_ppi": {"est": r4(est), "ci95": [r4(max(lo, 0)), r4(hi)], "lambda": r4(lam)},
            "share_classical": {"est": r4(yl.mean()), "ci95": [r4(clo), r4(chi)]},
            "model_expected_share_unlabelled": r4(fu.mean()),
            "count_among_eligible_never_shown_ppi": {"est": r4(est * nhat), "ci95": [r4(max(lo, 0) * nlo), r4(hi * nhi)]},
            "count_among_eligible_never_shown_classical": {"est": r4(yl.mean() * nhat), "ci95": [r4(clo * nlo), r4(chi * nhi)]}}
    z3b["reading_8plus"] = ("probably not all found" if max(0.0, z3b["rated_8plus"]["share_ppi"]["ci95"][0]) * nlo >= 1
                            else "cannot say some remain")
    out["Z3b_photosets_uniform"] = z3b

    # ---- Z3c: round 3
    lr8, n8, k8 = p8_model(N1, N2)
    S3 = {p["user"]: p["score"] for p in json.load(open(os.path.join(N3, "results/discover_scores.json")))["people"]}
    m3 = json.load(open(os.path.join(N3, "results/r3_map.json")))
    drop = set(m3["dropped_same_person"])
    r3 = json.load(open(os.path.join(N3, "results/r3_pred.json")))
    got3 = effective(os.path.join(N3, "site_r3/ratings.jsonl"))
    shown3 = {m3["map"][p["id"]] for p in r3 if p["kind"] in ("pick", "random")}
    rnd3 = [(m3["map"][p["id"]], got3.get(p["id"])) for p in r3 if p["kind"] == "random"]
    never = [u for u in S3 if u not in drop and u not in shown3]
    p8 = lambda u: float(lr8.predict_proba([[S3[u]]])[0, 1])
    fu3 = np.array([p8(u) for u in never])
    yl3 = np.array([float(r >= 8) for _, r in rnd3 if r is not None])
    fl3 = np.array([p8(u) for u, r in rnd3 if r is not None])
    res = yl3 - fl3
    est3 = len(never) * (fu3.mean() + res.mean())
    var3 = len(never) ** 2 * (np.var(fu3, ddof=1) / len(fu3) + (np.var(res, ddof=1) / len(res) if len(res) > 1 else 0.0))
    out["Z3c_round3"] = {"n_scored_kept": len(S3) - len(drop), "n_never_shown": len(never), "n_random_rated": len(yl3),
                         "random_rated_8plus": int(yl3.sum()), "model_expected_8plus_never_shown": r4(fu3.sum()),
                         "ppi_count_8plus": {"est": r4(est3), "ci95": t_ci(est3, var3, max(len(yl3) - 1, 1))},
                         "calibration": {"n": n8, "rated_8plus": k8}}

    # ---- Z8: follower counts from the saved headers
    prof = {}
    for f in sorted(os.listdir(os.path.join(N1, "links"))):
        pr = json.load(open(os.path.join(N1, "links", f)))["profiles"]
        for u, p in (pr.items() if isinstance(pr, dict) else ((p.get("u") or p.get("user"), p) for p in pr)):
            prof[u] = p
    fo = {u: followers(str(prof.get(u, {}).get("header", ""))) for u in u168}
    have = [u for u in u168 if fo[u] == fo[u] and fo[u] > 0]
    lf = np.log10([fo[u] for u in have])
    cnt = np.array([sig168[u][0] for u in have], float)
    ig = -np.array([igr168[u] for u in have], float)
    z8 = {"n_with_followers": len(have), "median_followers": r4(float(np.median([fo[u] for u in have])))}
    r_, p_ = spearmanr(lf, cnt, alternative="greater")
    z8["spearman_logfollowers_instagram_count_168"] = {"est": r4(r_), "p_one_sided": r4(p_)}
    r_, p_ = spearmanr(lf, ig, alternative="greater")
    z8["spearman_logfollowers_instagram_rank_168"] = {"est": r4(r_), "p_one_sided": r4(p_)}
    z8["spearman_logfollowers_model_168"] = r4(sp(lf, np.array([m168[u] for u in have])))
    z8["rule_popularity"] = "supported" if z8["spearman_logfollowers_instagram_count_168"]["p_one_sided"] < 0.05 else "not supported"
    k56 = [(u, got[p["id"]], -p["ig_rank"]) for p, u in rows if u in have]
    l56 = np.log10([fo[u] for u, _, _ in k56])
    y_ = np.array([r for _, r, _ in k56], float)
    i_ = np.array([g for _, _, g in k56], float)
    z8["n_56_with_followers"] = len(k56)
    z8["spearman_logfollowers_rating_56"] = r4(sp(l56, y_))
    z8["spearman_instagram_rating_56"] = r4(sp(i_, y_))
    z8["partial_spearman_instagram_rating_given_followers_56"] = r4(partial_spearman(i_, y_, l56))
    out["Z8_popularity"] = z8

    path = os.path.join(R, "results/gap_checks.json")
    json.dump(out, open(path, "w"), indent=1)
    print(json.dumps(out, indent=1))


# ---------------------------------------------------------------- Z5

def e_calibrate(p):
    """Mixture p-to-e calibrator: integral over k of k p^(k-1) = (1 - p + p ln p) / (p (ln p)^2)."""
    if p >= 1:
        return 0.0
    p = max(p, 1e-300)
    lp = math.log(p)
    return (1 - p + p * lp) / (p * lp * lp)


def ledger(a, alpha=0.10):
    allrows = list(csv.DictReader(open(a.ledger, encoding="utf-8")))
    rows = [r for r in allrows if r["outcome"].strip().lower() != "not run"]  # only tests that ran form the family
    K = len(rows)
    ps = []
    for r in rows:
        try:
            ps.append(min(max(float(r["p_one_sided"]), 0.0), 1.0))
        except (TypeError, ValueError):
            ps.append(1.0)
    ps = np.array(ps)
    order = np.argsort(ps)

    def step_up(level):
        k = 0
        for i, j in enumerate(order, 1):
            if ps[j] <= level * i / K:
                k = i
        return set(order[:k].tolist())
    bh = step_up(alpha)
    cK = sum(1.0 / i for i in range(1, K + 1))
    by = step_up(alpha / cK)
    es = np.array([e_calibrate(p) for p in ps])
    eo = np.argsort(-es)
    kstar = 0
    for i, j in enumerate(eo, 1):
        if es[j] >= K / (alpha * i):
            kstar = i
    ebh = set(eo[:kstar].tolist())
    out = {"tests": K, "alpha": alpha, "passed_by_own_rule": sum(r["outcome"].strip().lower() == "pass" for r in rows),
           "BH": len(bh), "BY": len(by), "eBH": len(ebh), "BY_threshold_p_for_one": r4(alpha / cK / K),
           "eBH_threshold_e_for_one": K / alpha, "surviving": []}
    for j in sorted(bh | by | ebh):
        r = rows[j]
        out["surviving"].append({"idx": r["idx"], "claim": r["claim"], "p": float(ps[j]), "e": r4(es[j]),
                                 "BH": j in bh, "BY": j in by, "eBH": j in ebh})
    out["smallest_p"] = [{"idx": rows[j]["idx"], "claim": rows[j]["claim"], "p": float(ps[j]), "e": r4(es[j]),
                          "own_rule": rows[j]["outcome"]} for j in order[:12]]
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run"); p.add_argument("root"); p.add_argument("ratings")
    p = sub.add_parser("ledger"); p.add_argument("ledger"); p.add_argument("out")
    a = ap.parse_args()
    {"run": run, "ledger": ledger}[a.cmd](a)
