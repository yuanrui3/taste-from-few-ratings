#!/usr/bin/env python3
"""Reading the feed ratings saved by the extension's "Save a copy" (PROTOCOL.md, "Reading the feed ratings").

  feed_read.py ROOT EXPORT.json   (GPU for the text codes) -> ROOT/results/feed_read.json

Prints numbers only: no post ids, account names or links.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
B, SEED, MIN_HIDDEN, MIN_SIDE = 2000, 0, 100, 10
ALPHAS = [1e2, 3e2, 1e3, 3e3, 1e4, 3e4, 1e5]
PHRASES = [
    # people
    "a selfie of a woman", "a selfie of a man", "a mirror selfie", "a close-up portrait of a face",
    "a full-body photo of a woman", "a full-body photo of a man", "a couple together", "a group of friends",
    "a woman in a swimsuit", "a man with no shirt", "a fitness or gym photo", "a professional fashion photo shoot",
    "a casual phone snapshot", "a woman in a dress", "a person dancing",
    # places
    "a beach", "a city street", "a mountain landscape", "a restaurant or cafe", "a room interior",
    "a party or nightclub", "a concert", "a car", "travel scenery",
    # things
    "food", "a cat", "a dog", "clothes or shoes for sale", "makeup or skincare products", "a phone or gadget",
    # media
    "a meme", "a screenshot of text", "a quote on a plain background", "a cartoon or illustration", "anime",
    "a video game", "a sports match", "news", "an advertisement", "a scene from a movie or TV show",
    # look
    "a black and white photo", "a dark low-light photo", "a bright colourful photo", "a blurry photo",
    "a photo with heavy filters",
]


def rho(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b)[0]) if len(a) > 2 else float("nan")


def r4(v):
    return None if v is None or not np.isfinite(v) else round(float(v), 4)


def boot(fs, n, seed=SEED):
    """fs: functions of an index array; returns [estimate, low, high] for each, resampling the same rows."""
    g = np.random.default_rng(seed); full = np.arange(n); out = []
    draws = [g.integers(0, n, n) for _ in range(B)]
    for f in fs:
        v = np.array([f(i) for i in draws]); v = v[np.isfinite(v)]
        out.append([r4(f(full)), r4(np.quantile(v, 0.025)), r4(np.quantile(v, 0.975))])
    return out


def text_codes(phrases):
    import torch
    from feed_light import clip
    m, tok = clip("cuda" if torch.cuda.is_available() else "cpu")
    dev = next(m.parameters()).device
    with torch.no_grad():
        t = m.encode_text(tok(phrases).to(dev)).float()
    return torch.nn.functional.normalize(t, dim=-1).cpu().numpy().astype(np.float64)


def by_account_folds(acct, k=5, seed=SEED):
    u = sorted(set(acct)); g = np.random.default_rng(seed); g.shuffle(u)
    f = {a: i % k for i, a in enumerate(u)}
    return np.array([f[a] for a in acct])


def main(root, path):
    from scipy.stats import mannwhitneyu
    from improve_r2 import kfit
    D = json.load(open(path)); R = D["ratings"]
    y = np.array([float(r["y"]) for r in R]); n = len(R)
    num = lambda k: np.array([float(r[k]) if isinstance(r.get(k), (int, float)) else np.nan for r in R])
    score, guess, t = num("score"), num("guess"), num("t")
    hidden = np.array([r.get("hidden") is True for r in R]); top = [r.get("top") for r in R]
    person = np.array([r.get("person") is True for r in R]); frames = np.array([int(r.get("k") or 1) for r in R])
    acct = [str(r.get("acct")) for r in R]
    Z = np.array([r["z"] for r in R], float); Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    out = {"export_version": D.get("version"), "fit": D.get("fit")}

    # ---- counts ----
    hist = np.bincount(np.clip(np.round(y), 0, 10).astype(int), minlength=11)
    day = 86400e3
    out["counts"] = {
        "ratings": n, "hidden": int(hidden.sum()), "shown": int((~hidden).sum()),
        "accounts": len(set(acct)), "adults_cleared": len(D.get("adults") or []),
        "with_person": int(person.sum()), "videos_2plus_frames": int((frames > 1).sum()),
        "with_highlight_flag": int(sum(v in (True, False) for v in top)),
        "first_day": __import__("datetime").datetime.utcfromtimestamp(np.nanmin(t) / 1e3).strftime("%Y-%m-%d"),
        "last_day": __import__("datetime").datetime.utcfromtimestamp(np.nanmax(t) / 1e3).strftime("%Y-%m-%d"),
        "days_with_ratings": int(len(set((t[np.isfinite(t)] // day).astype(int)))),
        "rating_mean": r4(y.mean()), "rating_sd": r4(y.std()), "rating_hist_0_to_10": hist.tolist(),
        "mean_with_person": r4(y[person].mean()) if person.any() else None,
        "mean_without_person": r4(y[~person].mean()) if (~person).any() else None,
        "mean_video": r4(y[frames > 1].mean()) if (frames > 1).any() else None,
    }
    # The checks read blind first ratings. From 0.3.4 (export version 2) the extension keeps each post's first rating with
    # the guess on record then, blind only if that guess was never drawn before it; changed or removed ratings do not
    # alter it (0.3.4 could still admit changed old ratings and restored posts; fixed in 0.3.5). Older exports only have the hidden flag, which a switch, a reload or a changed rating could get wrong.
    if "first" in D:
        Fb = [f for f in D["first"] if f.get("blind") is True and isinstance(f.get("score"), (int, float)) and isinstance(f.get("guess"), (int, float))]
        had = {f.get("id") for f in D["first"]}
        hy, hs, hg = (np.array([float(f[k]) for f in Fb]) for k in ("y", "score", "guess"))
        ht = np.array([float(f.get("t") or np.nan) for f in Fb]); htop = [f.get("top") for f in Fb]
        # 0.3.5 on: "not known" records for ratings without a first response on record; a restored backup that had
        # no record of shown guesses is noted as a gap (ratings counted after it may not all be blind)
        gap = [m.get("t") for m in D.get("meta") or [] if m.get("k") == "gap"]
        out["counts"].update(cohort="blind first ratings (0.3.4 on)", blind_first=len(Fb),
                             hidden_unknown=int(sum(r.get("hidden") is True and r.get("id") not in had for r in R))
                             + int(sum(f.get("unknown") is True and f.get("hidden") is True for f in D["first"])),
                             restored_backup_without_shown_record=bool(gap))
    else:
        H = np.where(hidden & np.isfinite(score) & np.isfinite(guess))[0]
        hy, hs, hg, ht, htop = y[H], score[H], guess[H], t[H], [top[i] for i in H]
        out["counts"].update(cohort="hidden flag (export from before 0.3.4)")
    print("counts", out["counts"], flush=True)

    # ---- check 1: honest score on hidden posts ----
    H = np.arange(len(hy))
    c1 = {"n_hidden_scored": len(H), "read": len(H) >= MIN_HIDDEN}
    if c1["read"]:
        ys, s, g = hy, hs, hg
        (c1["model"], c1["start_guess"], c1["difference"]) = boot(
            [lambda i: rho(s[i], ys[i]), lambda i: rho(g[i], ys[i]), lambda i: rho(s[i], ys[i]) - rho(g[i], ys[i])], len(H))
        thirds = np.array_split(H[np.argsort(ht)], 3)
        c1["by_time_thirds"] = [{"n": len(p), "model": r4(rho(hs[p], hy[p])), "start_guess": r4(rho(hg[p], hy[p]))}
                                for p in thirds]
    S = np.where(~hidden & np.isfinite(score))[0]
    c1["shown_posts_model_may_be_pulled_by_the_visible_guess"] = r4(rho(score[S], y[S]))
    out["check1"] = c1; print("check1", c1, flush=True)

    # ---- check 2: highlights ----
    Ht = np.array([i for i in H if htop[i] is True], int); Hf = np.array([i for i in H if htop[i] is False], int)
    c2 = {"n_top": len(Ht), "n_rest": len(Hf), "read": c1["read"] and len(Ht) >= MIN_SIDE and len(Hf) >= MIN_SIDE}
    if c2["read"]:
        c2["mean_top"], c2["mean_rest"] = r4(hy[Ht].mean()), r4(hy[Hf].mean())
        g = np.random.default_rng(SEED)
        d = [hy[g.choice(Ht, len(Ht))].mean() - hy[g.choice(Hf, len(Hf))].mean() for _ in range(B)]
        c2["difference"] = [r4(hy[Ht].mean() - hy[Hf].mean()), r4(np.quantile(d, 0.025)), r4(np.quantile(d, 0.975))]
        c2["p_one_sided"] = r4(mannwhitneyu(hy[Ht], hy[Hf], alternative="greater").pvalue)
        c2["highlights_stay"] = bool(hy[Ht].mean() > hy[Hf].mean())
        # what a fold-away mode would keep, among hidden posts with a flag
        F = np.concatenate([Ht, Hf]); flag = np.isin(F, Ht)
        c2["fold_preview"] = {
            "share_highlighted": r4(flag.mean()),
            **{f"rated_{c}plus": {"n": int((hy[F] >= c).sum()),
                                 "share_kept": r4(flag[hy[F] >= c].mean()) if (hy[F] >= c).any() else None}
               for c in (7, 8)},
            "share_of_highlighted_rated_7plus": r4((hy[Ht] >= 7).mean()),
            "share_of_rest_rated_7plus": r4((hy[Hf] >= 7).mean()),
        }
    out["check2"] = c2; print("check2", c2, flush=True)

    # ---- descriptive: codes alone, by account ----
    fo = by_account_folds(acct); P = np.zeros((len(ALPHAS), n))
    for k in range(5):
        fn = kfit(Z[fo != k], y[fo != k])
        for j, a in enumerate(ALPHAS):
            P[j, fo == k] = fn(Z[fo == k], a)
    cv = [r4(rho(p, y)) for p in P]; ja = int(np.nanargmax(cv))
    out["codes_alone_cv_by_account"] = {"by_alpha": dict(zip(map(str, ALPHAS), cv)), "best": cv[ja], "alpha": ALPHAS[ja],
                                        "start_guess_on_all_rated": r4(rho(guess[np.isfinite(guess)], y[np.isfinite(guess)]))}
    print("codes", out["codes_alone_cv_by_account"], flush=True)

    # ---- descriptive: what kinds of posts rate high ----
    from sklearn.cluster import KMeans
    T = text_codes(PHRASES); Sim = Z @ T.T; Sz = (Sim - Sim.mean(0)) / Sim.std(0)
    ph = sorted(({"phrase": p, "spearman": r4(rho(Sim[:, j], y))} for j, p in enumerate(PHRASES)),
                key=lambda d: -d["spearman"])
    out["phrases"] = ph
    # added after the first read (2026-12-27): almost every phrase came out positive, a shared part; so also each
    # phrase against the post's mean over all phrases, and that mean itself
    Sc = Sim - Sim.mean(1, keepdims=True)
    out["phrase_mean_spearman"] = r4(rho(Sim.mean(1), y))
    out["phrases_relative"] = sorted(({"phrase": p, "spearman": r4(rho(Sc[:, j], y))} for j, p in enumerate(PHRASES)),
                                     key=lambda d: -d["spearman"])
    print("phrase mean", out["phrase_mean_spearman"], "relative top", out["phrases_relative"][:8],
          "bottom", out["phrases_relative"][-8:], flush=True)
    lab = KMeans(8, n_init=10, random_state=SEED).fit_predict(Z); groups = []
    for c in range(8):
        m = lab == c; best = np.argsort(-Sz[m].mean(0))[:2]
        groups.append({"n": int(m.sum()), "mean_rating": r4(y[m].mean()), "sd": r4(y[m].std()),
                       "share_7plus": r4((y[m] >= 7).mean()), "named": [PHRASES[j] for j in best]})
    out["groups"] = sorted(groups, key=lambda d: -d["mean_rating"])
    print("phrases top", ph[:8], "bottom", ph[-8:], flush=True)
    print("groups", out["groups"], flush=True)

    # ---- descriptive: does the post taste carry back to people? ----
    W = np.load(os.path.join(root, "features_whole.npz"), allow_pickle=True)
    first = json.load(open(os.path.join(root, "split/ratings_effective.json")))["first"]
    users = np.array([str(u) for u in W["user"]]); P0 = W["crop"].astype(np.float64)
    keep = np.isin(users, list(first)); fn = kfit(Z, y)(P0[keep], ALPHAS[ja]); uu = users[keep]
    names = sorted(set(uu)); per = np.array([fn[uu == u].mean() for u in names]); yp = np.array([first[u] for u in names], float)
    out["carry_back_to_people"] = {"people": len(names), "spearman": r4(rho(per, yp)),
                                   "note": "ridge on all feed ratings, mean over each person's whole photos"}
    print("carry", out["carry_back_to_people"], flush=True)

    os.makedirs(os.path.join(root, "results"), exist_ok=True)
    json.dump(out, open(os.path.join(root, "results/feed_read.json"), "w"), indent=1)
    print("written results/feed_read.json", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
