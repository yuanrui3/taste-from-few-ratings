#!/usr/bin/env python3
"""Is the latent space the limit? A learning curve (PROTOCOL.md, "Is the latent space the limit?"; planned before
running). No new ratings.

  learning_curve.py ROOT   -> ROOT/results/learning_curve.json

20 splits of the rated pool people (30% of same-person groups held out); the adopted full model (and L-14 alone)
fitted on the first n training people, ridge strength by 5-fold grouped CV on those n; Spearman on the held-out.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]

SEED = 20261203
SPLITS = 20
ALPHAS = [1e3, 3e3, 1e4, 3e4, 1e5]
SIZES = [25, 50, 71, 100, 142, 200]
CEIL = 0.83
BOOT = 2000


def fit_multi(X, y):
    """Ridge with intercept after standardising on the training rows, for every strength in ALPHAS at once."""
    mu, sd = X.mean(0), X.std(0) + 1e-9
    A = (X - mu) / sd
    ym = y.mean(); r = y - ym
    if A.shape[0] <= A.shape[1]:
        l, Q = np.linalg.eigh(A @ A.T); z = Q.T @ r
        W = {a: A.T @ (Q @ (z / (l + a))) for a in ALPHAS}
    else:
        l, V = np.linalg.eigh(A.T @ A); z = V.T @ (A.T @ r)
        W = {a: V @ (z / (l + a)) for a in ALPHAS}
    return lambda Xn, a: ym + ((Xn - mu) / sd) @ W[a]


def fit_people(X, S, rows, y):
    ri = np.concatenate([rows[p] for p in S])
    yy = np.concatenate([np.full(len(rows[p]), y[p]) for p in S])
    return fit_multi(X[ri], yy)


def pick_alpha(X, S, rows, y, group):
    from scipy.stats import spearmanr
    from train_eval import folds
    fo = folds(S, group, k=5, seed=0)
    pos = {p: i for i, p in enumerate(S)}
    pred = {a: np.full(len(S), np.nan) for a in ALPHAS}
    for k in range(5):
        trS = [p for p, f in zip(S, fo) if f != k]
        teS = [p for p, f in zip(S, fo) if f == k]
        if not teS or len(trS) < 5:
            continue
        f = fit_people(X, trS, rows, y)
        for p in teS:
            Xi = X[rows[p]]
            for a in ALPHAS:
                pred[a][pos[p]] = f(Xi, a).mean()
    ys = np.array([y[p] for p in S])
    ok = ~np.isnan(pred[ALPHAS[0]])
    return max(ALPHAS, key=lambda a: spearmanr(pred[a][ok], ys[ok])[0])


def curve_fit_inf(ns, rs):
    from scipy.optimize import curve_fit
    f = lambda n, r_inf, b, c: r_inf - b * np.power(n, -c)
    popt, _ = curve_fit(f, np.asarray(ns, float), np.asarray(rs, float), p0=[min(rs[-1] + 0.05, 0.99), 1.0, 0.5],
                        bounds=([-1.0, 0.0, 0.05], [1.0, 100.0, 2.0]), maxfev=20000)
    return [float(x) for x in popt]


def main(R):
    from scipy.stats import spearmanr
    from discover import design
    from train_eval import load
    R = os.path.abspath(R)
    P, users = design(R)
    F = np.load(os.path.join(R, "features.npz"), allow_pickle=True)
    O = np.load(os.path.join(R, "features_faceown.npz"), allow_pickle=True)
    l14 = F["clip_nocloth"].shape[1] + O["clip_face"].shape[1]
    _, _, _, first, _, group, _, _ = load(R)
    people = sorted(p for p in set(users) if p in first)
    rows = {p: np.where(users == p)[0] for p in people}
    y = {p: float(first[p]) for p in people}
    gids = sorted({group.get(p, p) for p in people})
    rng = np.random.default_rng(SEED)
    per = {"full": [], "l14": []}
    for s in range(SPLITS):
        g = [gids[i] for i in rng.permutation(len(gids))]
        ev_g = set(g[:int(0.3 * len(g))])
        ev = [p for p in people if group.get(p, p) in ev_g]
        tr = [p for p in people if group.get(p, p) not in ev_g]
        order = [tr[i] for i in rng.permutation(len(tr))]
        N = len(order)
        labels = sorted([(str(n), n) for n in SIZES if n < N and abs(n - N // 2) > 5] + [("half", N // 2), ("all", N)],
                        key=lambda t: t[1])
        ye = np.array([y[p] for p in ev])
        band = (ye >= 5) & (ye <= 7)
        for name, X in (("full", P), ("l14", P[:, :l14])):
            out = {"N": N, "n_eval": len(ev), "curve": {}, "alpha": {}}
            for lab, n in labels:
                S = order[:n]
                a = pick_alpha(X, S, rows, y, group)
                f = fit_people(X, S, rows, y)
                pe = np.array([f(X[rows[p]], a).mean() for p in ev])
                out["curve"][lab] = float(spearmanr(pe, ye)[0])
                out["alpha"][lab] = a
                if lab == "all":
                    out["band_5_7"] = float(spearmanr(pe[band], ye[band])[0])
                    out["n_band"] = int(band.sum())
            per[name].append(out)
            print("split %2d %-4s N %d: %s" % (s, name, N, " ".join("%s=%.3f" % (k, v) for k, v in out["curve"].items())), flush=True)

    res = {"seed": SEED, "splits": SPLITS, "ceiling_week_apart": CEIL}
    brng = np.random.default_rng(SEED + 1)
    for name in ("full", "l14"):
        L = per[name]
        labs = [str(n) for n in SIZES if all(str(n) in o["curve"] for o in L)] + ["half", "all"]
        ns = [float(l) if l not in ("half", "all") else float(np.mean([o["N"] // 2 if l == "half" else o["N"] for o in L])) for l in labs]
        M = np.array([[o["curve"][l] for l in labs] for o in L])
        mean = M.mean(0)
        G = M[:, labs.index("all")] - M[:, labs.index("half")]
        bG, binf = [], []
        for _ in range(BOOT):
            b = brng.integers(0, len(L), len(L))
            bG.append(G[b].mean())
            try:
                binf.append(curve_fit_inf(ns, M[b].mean(0))[0])
            except Exception:
                pass
        rinf, bb, cc = curve_fit_inf(ns, mean)
        r = {"n": dict(zip(labs, [round(x, 1) for x in ns])),
             "curve_mean": dict(zip(labs, [round(float(x), 4) for x in mean])),
             "curve_ci95": {l: [round(float(x), 4) for x in np.percentile(M[:, j], [2.5, 97.5])] for j, l in enumerate(labs)},
             "G_last_doubling": {"mean": round(float(G.mean()), 4), "ci95": [round(float(x), 4) for x in np.percentile(bG, [2.5, 97.5])],
                                 "splits_rising": int((G > 0).sum())},
             "asymptote": {"r_inf": round(rinf, 4), "b": round(bb, 4), "c": round(cc, 4),
                           "ci95": [round(float(x), 4) for x in np.percentile(binf, [2.5, 97.5])], "boot_fits": len(binf)},
             "band_5_7_at_all": {"mean": round(float(np.mean([o["band_5_7"] for o in L])), 4),
                                 "n_band_mean": round(float(np.mean([o["n_band"] for o in L])), 1),
                                 "share_of_band_ceiling": round(float(np.mean([o["band_5_7"] for o in L])) / CEIL, 4)},
             "alpha_counts": {l: {str(a): sum(o["alpha"][l] == a for o in L) for a in ALPHAS} for l in labs}}
        g_lo, g_hi = r["G_last_doubling"]["ci95"]
        if r["G_last_doubling"]["mean"] >= 0.02 and g_lo > 0:
            v = "more ratings would still help"
        elif g_hi < 0.02:
            v = "flattened" + ("; the limit is not the number of ratings" if r["asymptote"]["ci95"][1] < CEIL else "; asymptote not below the ceiling")
        else:
            v = "unclear"
        r["reading"] = v
        res[name] = r
    res["per_split"] = per
    json.dump(res, open(os.path.join(R, "results/learning_curve.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "per_split"}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
