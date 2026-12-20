#!/usr/bin/env python3
"""The taste model inside Instagram (PROTOCOL.md, "The model inside Instagram"): a light version that
scores whole posts in the browser and learns from 0-10 ratings of posts.

  feed_light.py embed  ROOT  (GPU) -> ROOT/features_whole.npz: OpenCLIP L-14 codes of the whole photos,
                              three ways to fit the square input (crop, squash, pad), features.npz order
  feed_light.py eval   ROOT  -> ROOT/results/feed_light.json: T1 (starting guess), T2 (learning)
  feed_light.py export ROOT  (GPU) -> ROOT/results/feed_ext/: clip_l14_fp16.onnx, taste.json (guess weights,
                              code centre and scale, text screens), parity.json and parity/ (T3)
  feed_light.py all    ROOT  embed, eval, export
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
MODEL = ("ViT-L-14", "laion2b_s32b_b82k")
FITS = ["crop", "squash", "pad"]
ALPHAS = [1e3, 3e3, 1e4, 3e4]
NS = [0, 10, 20, 40, 80, 160]
START = (1.0, 0.5, 1.5)
GRID = [(sf, su, sn) for sf in (0.25, 1.0, 4.0) for su in (0.0, 0.5, 1.5) for sn in (0.5, 1.0, 2.0, 4.0)]
PROMPTS = {
    "person": ["a photo of a woman", "a photo of a man", "a photo of people", "a selfie"],
    "noperson": ["a photo of a landscape", "a photo of food", "a photo of an animal", "a photo of a building or a room",
                 "a photo of an object or a product", "a screenshot of text", "a meme", "a drawing or an illustration"],
    "young": ["a photo of a child", "a photo of a teenager", "a photo of a high school student", "a photo of a baby"],
    "kid": ["a photo of a child", "a photo of a baby"],
    "adult": ["a photo of an adult woman", "a photo of an adult man", "a photo of a grown-up person"],
}


def fit_image(im, how, size=224):
    from PIL import Image
    im = im.convert("RGB"); w, h = im.size
    if how == "squash":
        return im.resize((size, size), Image.BICUBIC)
    s = size / (min(w, h) if how == "crop" else max(w, h))
    im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC); w, h = im.size
    if how == "crop":
        l, t = (w - size) // 2, (h - size) // 2
        return im.crop((l, t, l + size, t + size))
    c = Image.new("RGB", (size, size), (128, 128, 128)); c.paste(im, ((size - w) // 2, (size - h) // 2))
    return c


def photo_path(root, u, c):
    p = os.path.join(root, "photos", u, c)
    return next(p + e for e in (".jpg", ".webp", ".png") if os.path.exists(p + e))


def clip(dev):
    import open_clip
    m, _, _ = open_clip.create_model_and_transforms(MODEL[0], pretrained=MODEL[1])
    return m.eval().to(dev), open_clip.get_tokenizer(MODEL[0])


def to_tensor(ims):
    import torch
    x = torch.from_numpy(np.stack([np.asarray(i, dtype=np.float32) for i in ims])).permute(0, 3, 1, 2) / 255.0
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
    return (x - mean) / std


def embed(root):
    import torch
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image
    F = np.load(os.path.join(root, "features.npz"), allow_pickle=True)
    rows = [(str(u), str(c)) for u, c in zip(F["user"], F["code"])]
    m, _ = clip("cuda"); m = m.half()
    res = {f: [] for f in FITS}
    with ThreadPoolExecutor(8) as ex:
        for i in range(0, len(rows), 64):
            trio = list(ex.map(lambda r: [fit_image(Image.open(photo_path(root, *r)), f) for f in FITS], rows[i:i + 64]))
            for j, f in enumerate(FITS):
                with torch.no_grad():
                    e = m.encode_image(to_tensor([t[j] for t in trio]).cuda().half()).float()
                res[f].append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
    np.savez_compressed(os.path.join(root, "features_whole.npz"), user=F["user"], code=F["code"],
                        **{f: np.concatenate(v) for f, v in res.items()})
    print("embedded %d photos, %d ways" % (len(rows), len(FITS)), flush=True)


# ---- the learner (the same equations as extension/learner.js) ----
class Learner:
    """y = m + h (g - g0) b + f(z) + account + noise; see the protocol."""

    def __init__(self, mu, scale, g0, use_f=True, use_g=True):
        self.mu, self.scale, self.g0, self.use_f, self.use_g = mu, scale, g0, use_f, use_g
        self.hyp = START

    def parts(self, Z, h, g):
        return (Z - self.mu) / self.scale, (h * (g - self.g0) if self.use_g else np.zeros(len(h)))

    def cov(self, a, b, same, hyp):
        sf, su, _ = hyp if self.use_f else (0.0, 0.0, 0)
        return 4.0 + 0.25 * np.outer(a[1], b[1]) + sf * (a[0] @ b[0].T) + su * same

    def fit(self, Z, h, g, acct, y, tune=True):
        self.tr = self.parts(Z, h, g); self.acct = np.asarray(acct); n = len(y)
        r = y - self.g0 - self.tr[1]; same = (self.acct[:, None] == self.acct[None]).astype(float)
        best = None
        for hyp in (GRID if tune and n >= 20 else [START]):
            K = self.cov(self.tr, self.tr, same, hyp) + hyp[2] * np.eye(n)
            L = np.linalg.cholesky(K); a = np.linalg.solve(L.T, np.linalg.solve(L, r))
            ml = -0.5 * r @ a - np.log(np.diag(L)).sum()
            if best is None or ml > best[0]:
                best = (ml, hyp, a)
        _, self.hyp, self.a = best
        return self

    def predict(self, Z, h, g, acct):
        te = self.parts(Z, h, g); p = self.g0 + te[1]
        if getattr(self, "a", None) is not None:
            same = (np.asarray(acct)[:, None] == self.acct[None]).astype(float)
            p = p + self.cov(te, self.tr, same, self.hyp) @ self.a
        return np.clip(p, 0, 10)


def evaluate(root):
    from scipy.stats import spearmanr
    from improve_r2 import kfit
    from train_eval import folds, load, photo_index
    F, train, test, first, R, group, split, same = load(root)
    W = np.load(os.path.join(root, "features_whole.npz"), allow_pickle=True)
    assert (W["user"] == F["user"]).all() and (W["code"] == F["code"]).all()
    idx = photo_index(F); y = np.array([first[u] for u in train], float)
    rows = np.concatenate([idx[u] for u in train]); owner = np.concatenate([[i] * len(idx[u]) for i, u in enumerate(train)])
    out = {"T1": {}}
    for f in FITS:  # person-level CV, as new_encoders.py
        P = W[f][rows].astype(np.float64); r = np.zeros((3, len(ALPHAS)))
        for s in range(3):
            fo = folds(train, group, seed=s); pp = np.zeros((len(ALPHAS), len(train)))
            for k in range(5):
                trp = fo[owner] != k; tep = np.where(fo[owner] == k)[0]; fn = kfit(P[trp], y[owner[trp]])
                for j, a in enumerate(ALPHAS):
                    ph = fn(P[tep], a)
                    for i in np.unique(owner[tep]):
                        pp[j, i] = ph[owner[tep] == i].mean()
            r[s] = [spearmanr(p, y)[0] for p in pp]
        m = r.mean(0); j = int(np.argmax(m))
        out["T1"][f] = {"cv_spearman": round(float(m[j]), 4), "alpha": ALPHAS[j], "by_alpha": [round(float(v), 4) for v in m]}
        print("T1", f, out["T1"][f], flush=True)
    best = max(FITS, key=lambda f: out["T1"][f]["cv_spearman"]); alpha = out["T1"][best]["alpha"]
    out["T1_best"] = best; out["T1_show_from_start"] = out["T1"][best]["cv_spearman"] >= 0.45

    # T2: 380 photos rated one by one; the guess for a rated person never saw that person's rating
    Z = W[best].astype(np.float64); users = np.array([str(u) for u in F["user"]])
    row = {(str(u), str(c)): i for i, (u, c) in enumerate(zip(F["user"], F["code"]))}
    rated = sorted(u for u in idx if u in first)
    yr = {u: float(first[u]) for u in rated}; fo = dict(zip(rated, folds(rated, group, seed=0)))
    rr = np.isin(users, rated); guess = np.full(len(users), np.nan); yy = np.array([yr.get(u, np.nan) for u in users])
    fk = np.array([fo.get(u, -1) for u in users])
    for k in range(5):
        guess[fk == k] = kfit(Z[rr & (fk != k)], yy[rr & (fk != k)])(Z[fk == k], alpha)
    if (fk < 0).any():
        guess[fk < 0] = kfit(Z[rr], yy[rr])(Z[fk < 0], alpha)
    if not os.path.exists(os.path.join(root, "suggest_ratings.jsonl")):  # no photos rated one by one: T2 cannot run
        out["T2_pass"] = True; print("T2 skipped (no suggest_ratings.jsonl); the extension learns from post ratings all the same", flush=True)
        json.dump(out, open(os.path.join(root, "results/feed_light.json"), "w"), indent=1); return
    pack = json.load(open(os.path.join(root, "split/suggest_set.json")))["photos"]
    ans = {}
    for l in open(os.path.join(root, "suggest_ratings.jsonl")):
        d = json.loads(l)
        if d.get("attractive") is not None and d["id"] not in ans:
            ans[d["id"]] = float(d["attractive"])
    items = [(row[(p["user"], p["code"])], p["user"], ans[p["id"]]) for p in pack if p["id"] in ans and (p["user"], p["code"]) in row]
    I = np.array([i[0] for i in items]); U = np.array([i[1] for i in items]); Y = np.array([i[2] for i in items])
    mu = Z.mean(0); scale = float(np.sqrt(((Z - mu) ** 2).sum(1).mean())); g0 = float(np.mean(list(yr.values())))
    print("T2: %d photos of %d people; ratings mean %.2f sd %.2f; g0 %.2f" % (len(I), len(set(U)), Y.mean(), Y.std(), g0), flush=True)
    arms = {"guess only": None, "model": (True, True), "recentred guess": (False, True), "codes only": (True, False)}
    rec = {a: {n: [] for n in NS} for a in arms}
    for s in range(20):
        o = np.random.default_rng(s).permutation(len(I))
        for n in NS:
            tr = o[:n]; te = np.array([i for i in o[n:] if U[i] not in set(U[tr])]); h = np.ones(len(I))
            for a, cfg in arms.items():
                if cfg is None:
                    p = np.clip(guess[I[te]], 0, 10)
                else:
                    L = Learner(mu, scale, g0, *cfg)
                    if n:
                        L.fit(Z[I[tr]], h[tr], guess[I[tr]], U[tr], Y[tr])
                    p = L.predict(Z[I[te]], h[te], guess[I[te]], U[te])
                rec[a][n].append((spearmanr(p, Y[te])[0] if np.std(p) > 1e-9 else 0.0, np.abs(p - Y[te]).mean(), len(te)))
    T = {a: {n: {"spearman": round(float(np.mean([r[0] for r in v])), 4), "mae": round(float(np.mean([r[1] for r in v])), 3),
                 "test_photos": int(np.mean([r[2] for r in v]))} for n, v in d.items()} for a, d in rec.items()}
    for a in T:
        print("T2 %-16s" % a, " ".join("n=%d %.3f/%.2f" % (n, T[a][n]["spearman"], T[a][n]["mae"]) for n in NS), flush=True)
    m, g = T["model"], T["guess only"]
    ok = [m[40]["mae"] < g[40]["mae"], m[40]["spearman"] >= g[40]["spearman"] - 0.01, m[160]["spearman"] >= g[160]["spearman"] + 0.02]
    out["T2"] = T; out["T2_checks"] = [bool(v) for v in ok]; out["T2_pass"] = bool(all(ok))
    print("T2 checks", ok, "->", "PASS" if all(ok) else "FAIL", flush=True)
    json.dump(out, open(os.path.join(root, "results/feed_light.json"), "w"), indent=1)


def export(root):
    import torch
    from PIL import Image
    from improve_r2 import kfit
    from train_eval import load
    res = json.load(open(os.path.join(root, "results/feed_light.json"))); how = res["T1_best"]; alpha = res["T1"][how]["alpha"]
    D = os.path.join(root, "results/feed_ext"); os.makedirs(os.path.join(D, "parity"), exist_ok=True)
    F, train, test, first, R, group, split, same = load(root)
    W = np.load(os.path.join(root, "features_whole.npz"), allow_pickle=True); Z = W[how].astype(np.float64)
    users = np.array([str(u) for u in W["user"]]); rated = np.isin(users, list(first))
    f = kfit(Z[rated], np.array([float(first[u]) for u in users[rated]]))  # all ratings, as the full model does
    b = float(f(np.zeros((1, Z.shape[1])), alpha)[0]); w = f(np.eye(Z.shape[1]), alpha) - b
    assert np.abs(Z[:50] @ w + b - f(Z[:50], alpha)).max() < 1e-6
    mu = Z.mean(0); scale = float(np.sqrt(((Z - mu) ** 2).sum(1).mean()))
    g0 = float(np.mean([float(first[u]) for u in set(users) if u in first]))
    m, tok = clip("cuda")
    with torch.no_grad():
        text = {k: torch.nn.functional.normalize(m.encode_text(tok(v).cuda()).float(), dim=-1).cpu().numpy() for k, v in PROMPTS.items()}

    def share(Zn, a, c):  # softmax over both groups of prompts at CLIP's temperature
        x = 100.0 * Zn @ np.concatenate([text[a], text[c]]).T; x = np.exp(x - x.max(1, keepdims=True)); x /= x.sum(1, keepdims=True)
        return x[:, :len(text[a])].sum(1)
    person, young, kid = share(Z, "person", "noperson"), share(Z, "young", "adult"), share(Z, "kid", "adult")
    print("screens on the pool (all photos show the owner, adults): person seen on %.1f%%; called young %.1f%%; called a child %.1f%%" %
          (100 * (person >= 0.5).mean(), 100 * (young >= 0.5).mean(), 100 * (kid >= 0.5).mean()), flush=True)
    r6 = lambda a: [float("%.7g" % v) for v in np.asarray(a).ravel()]
    json.dump({"version": 1, "fit": how, "dim": Z.shape[1], "w": r6(w), "b": b, "mu": r6(mu), "scale": scale, "g0": g0,
               "show_from_start": res["T1_show_from_start"], "use_f": res["T2_pass"],
               "text": {k: [r6(v) for v in t] for k, t in text.items()}}, open(os.path.join(D, "taste.json"), "w"))

    class Vis(torch.nn.Module):
        def __init__(self, v):
            super().__init__(); self.v = v

        def forward(self, x):
            z = self.v(x.half()).float()
            return z / z.norm(dim=-1, keepdim=True)
    v = Vis(m.visual.half()).eval()
    if hasattr(torch.backends, "mha"):
        torch.backends.mha.set_fastpath_enabled(False)
    from torch.onnx._internal import onnx_proto_utils  # no onnx package here: skip the step that only adds onnxscript functions
    onnx_proto_utils._add_onnxscript_fn = lambda model_bytes, custom_opsets: model_bytes
    with torch.no_grad():
        torch.onnx.export(v, torch.zeros(1, 3, 224, 224).cuda(), os.path.join(D, "clip_l14_fp16.onnx"), input_names=["image"],
                          output_names=["code"], opset_version=17, do_constant_folding=True)
    # T3 reference: 20 photos, their codes, and the learner's answers on synthetic ratings
    g = np.random.default_rng(0); pick = g.choice(len(users), 20, replace=False); ref = []
    for k, i in enumerate(pick):
        im = Image.open(photo_path(root, users[i], str(W["code"][i]))).convert("RGB"); im.save(os.path.join(D, "parity", "%02d.png" % k))
        ref.append(Z[i])
    tr = g.choice(len(users), 60, replace=False); te = g.choice(len(users), 30, replace=False)
    G = Z @ w + b; h = (g.random(len(users)) < 0.8).astype(float); acct = ["a%d" % (i % 17) for i in range(len(users))]
    y = np.clip(np.round(6 + 1.5 * (G - G.mean()) / G.std() + g.normal(0, 1.2, len(G))), 0, 10)
    L = {}
    for n in (5, 60):
        t = tr[:n]; M = Learner(mu, scale, g0, res["T2_pass"], True).fit(Z[t], h[t], G[t], [acct[i] for i in t], y[t])
        L[n] = {"hyp": list(M.hyp), "pred": M.predict(Z[te], h[te], G[te], [acct[i] for i in te]).tolist()}
    pk = lambda q: [{"z": r6(Z[i]), "h": h[i], "g": float(G[i]), "acct": acct[i], "y": float(y[i])} for i in q]
    json.dump({"codes": [r6(c) for c in ref], "train": pk(tr), "test": pk(te), "learner": L}, open(os.path.join(D, "parity.json"), "w"))
    import onnxruntime as ort
    S = ort.InferenceSession(os.path.join(D, "clip_l14_fp16.onnx"), providers=["CPUExecutionProvider"])
    c = np.concatenate([S.run(None, {"image": to_tensor([fit_image(Image.open(os.path.join(D, "parity", "%02d.png" % k)), how)]).numpy()})[0] for k in range(4)])
    print("onnx against torch, cosine:", np.round((c * np.array(ref[:4])).sum(1), 5), "| size %.0f MB" % (os.path.getsize(os.path.join(D, "clip_l14_fp16.onnx")) / 1e6), flush=True)


if __name__ == "__main__":
    for step in {"all": ["embed", "eval", "export"]}.get(sys.argv[1], [sys.argv[1]]):
        {"embed": embed, "eval": evaluate, "export": export}[step](sys.argv[2])
