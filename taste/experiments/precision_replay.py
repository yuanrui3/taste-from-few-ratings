#!/usr/bin/env python3
"""Does the onboarding export's four-decimal rounding change the page's shortlist?

Replays the page's model (onboard.html `predict`, ported line by line: centred kernel ridge, alpha
by leave-one-out over the same grid, Gauss-Jordan inverse, rank blend, stable sort) on the user's
earlier ratings of the first 20 and 40 herding probes, with the Gram matrix at full precision,
rounded to eight decimals and rounded to four. Crowd scores, ids and probe order are the saved
export's. Prints counts and numbers only. Plan and rule: PROTOCOL.md, "Does four-decimal rounding
in the onboarding export change the shortlist?".

Usage (project folder on the cluster): precision_replay.py [--root .] [--out results/precision_replay.json]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from taste_onboard import setup  # noqa: E402

ALPHAS = [10 ** (-1 + 6 * i / 24) for i in range(25)]


def solve_inv(A):
    """Gauss-Jordan with partial pivoting, as the page's solveInv."""
    n = len(A); M = np.hstack([np.array(A, float), np.eye(n)])
    for c in range(n):
        p = c + int(np.argmax(np.abs(M[c:, c])))
        if abs(M[p, c]) <= abs(M[c, c]):
            p = c  # the page only swaps on a strictly larger pivot
        M[[c, p]] = M[[p, c]]
        M[c] /= M[c, c]
        for r in range(n):
            if r != c and M[r, c]:
                M[r] -= M[r, c] * M[c]
    return M[:, n:]


def ranks(v):
    """Average ranks, 1-based, as the page's ranks (and scipy rankdata)."""
    v = np.asarray(v, float); o = sorted(range(len(v)), key=lambda i: v[i]); r = np.empty(len(v))
    i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
            j += 1
        for k in range(i, j + 1):
            r[o[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def predict(K, crowd, dim, k_blend, rated):
    S = list(rated); n = len(S); N = len(crowd)
    rest = [i for i in range(N) if i not in rated]
    pc = ranks([crowd[i] for i in rest]) / len(rest)
    y = np.array([rated[i] for i in S], float); ym = y.mean(); yc = y - ym
    KS = K[np.ix_(S, S)]; rS = KS.mean(1); m = rS.mean()
    Kc = KS - rS[:, None] - rS[None, :] + m
    best, mineig = None, []
    for al in ALPHAS:
        a = al / dim; A = Kc + a * np.eye(n)
        mineig.append(float(np.linalg.eigvalsh(A).min()))
        Ainv = solve_inv(A); c = Ainv @ yc
        g = np.diag(Ainv) - 1 / (n * a); err = float(np.sum((c / g) ** 2))
        if best is None or err < best[0] - 1e-12:
            best = (err, c, al)
    Kr = K[np.ix_(rest, S)]; re = Kr.mean(1)
    pred = ym + (Kr - re[:, None] - rS[None, :] + m) @ best[1]
    pr = ranks(pred) / len(rest); w = n / (n + k_blend)
    score = (1 - w) * pc + w * pr
    order = [rest[k] for k in sorted(range(len(rest)), key=lambda k: -score[k])]  # stable, as Array.sort
    eKc = np.linalg.eigvalsh(Kc)
    return {"alpha": best[2], "order": order, "score": dict(zip(rest, score)), "min_eig": min(mineig),
            "kc_eigs_low": [float(x) for x in eKc[:3]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="results/precision_replay.json")
    a = ap.parse_args()
    D = json.load(open(os.path.join(a.root, "results/onboard_data.json")))
    users, X, z, order = setup(a.root)
    ids = json.load(open(os.path.join(a.root, "split/rate_ids.json")))
    keep = [i for i, u in enumerate(users) if u in ids]
    X64 = np.asarray(X, np.float64)  # the codes are float32; "full precision" is the float64 product
    G = X64[keep] @ X64[keep].T / X.shape[1]
    G32 = (X[keep] @ X[keep].T / X.shape[1]).astype(np.float64)
    same_ids = [ids[users[i]] for i in keep] == D["ids"]
    G4 = np.round(G, 4); G8 = np.round(G, 8); Gs = np.array(D["gram"], float)
    out = {"people": len(keep), "dim": int(X.shape[1]), "same_ids_as_export": same_ids,
           "export_vs_recomputed_4dp_max_diff": float(np.abs(G4 - Gs).max()) if same_ids else None,
           "export_entries_off_by_one_unit": int((np.abs(np.round(G, 4) - Gs) > 5e-5).sum()) if same_ids else None,
           "float32_vs_float64_max_diff": float(np.abs(G32 - G).max()),
           "smallest_ridge": ALPHAS[0] / D["dim"], "arms": {}}
    pos = {pid: i for i, pid in enumerate(D["ids"])}
    probes = [p for p in D["probes"] if p in D["earlier"]]
    out["probes_without_earlier_rating"] = len(D["probes"]) - len(probes)
    crowd = D["crowd"]
    for n in (20, 40):
        rated = {pos[p]: D["earlier"][p] for p in probes[:n]}
        S = list(rated)
        res = {name: predict(M, crowd, D["dim"], D["k_blend"], rated)
               for name, M in (("full", G), ("8dp", G8), ("4dp", G4), ("export", Gs))}
        f = res["full"]; arm = {}
        for name, r in res.items():
            E = (M := {"full": G, "8dp": G8, "4dp": G4, "export": Gs}[name])[np.ix_(S, S)] - G[np.ix_(S, S)]
            H = np.eye(n) - 1 / n
            arm[name] = {
                "alpha": r["alpha"], "alpha_same_as_full": r["alpha"] == f["alpha"],
                "top24_same_order": r["order"][:24] == f["order"][:24],
                "top24_same_set": set(r["order"][:24]) == set(f["order"][:24]),
                "bottom12_same_order": r["order"][-12:] == f["order"][-12:],
                "bottom12_same_set": set(r["order"][-12:]) == set(f["order"][-12:]),
                "positions_moved": int(sum(x != y for x, y in zip(r["order"], f["order"]))),
                "max_score_diff": float(max(abs(r["score"][i] - f["score"][i]) for i in f["score"])),
                "min_eig_over_grid": r["min_eig"], "all_pd": r["min_eig"] > 0,
                "rounding_error_norm_centred": float(np.linalg.norm(H @ E @ H, 2)),
                "kc_lowest_eigs": r["kc_eigs_low"]}
        out["arms"][str(n)] = arm
    for n, arm in out["arms"].items():
        ok = {k: all(arm[k][x] for x in ("top24_same_order", "bottom12_same_order", "all_pd")) for k in ("8dp", "4dp", "export")}
        out["arms"][n]["rule_met"] = ok
    out["four_decimals_stay"] = all(out["arms"][n]["rule_met"]["4dp"] and out["arms"][n]["rule_met"]["export"]
                                    and out["arms"][n]["full"]["all_pd"] and out["arms"][n]["8dp"]["all_pd"] for n in ("20", "40"))
    json.dump(out, open(os.path.join(a.root, a.out), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
