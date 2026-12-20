#!/usr/bin/env python3
"""The under-18 screen of the Instagram extension, with catch rates measured on COCO photos (PROTOCOL.md,
"A better under-18 screen").
  feed_screen.py ROOT COCO_DIR  (GPU) -> ROOT/results/feed_screen.json, and the chosen rule's numbers in
                                ROOT/results/feed_ext/screen.json if it ships
"""
import hashlib
import io
import json
import os
import re
import sys
import zipfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
from feed_light import PROMPTS, clip, fit_image
CHILD = re.compile(r"\b(child|children|kids?|toddlers?|bab(y|ies)|infants?|(little|young|small) (boy|girl)s?)\b")
TEEN = re.compile(r"\b(teen|teens|teenaged?|teenagers?|high school)\b")
GROWN = re.compile(r"\b(man|men|woman|women|lady|ladies|guys?|adults?)\b")
YOUNG = re.compile(r"\b(boys?|girls?|young|youth|student|students|child|children|kids?|toddlers?|bab(y|ies)|infants?|teen\w*|school)\b")
half = lambda key: int(hashlib.sha256(key.encode()).hexdigest(), 16) % 2


def coco(d):
    out = []
    with zipfile.ZipFile(os.path.join(d, "annotations_trainval2017.zip")) as z:
        for part in ("train", "val"):
            caps = {}
            for a in json.load(z.open("annotations/captions_%s2017.json" % part))["annotations"]:
                caps.setdefault(a["image_id"], []).append(a["caption"].lower())
            I = json.load(z.open("annotations/instances_%s2017.json" % part)); size = {i["id"]: i["width"] * i["height"] for i in I["images"]}; big = {}
            for a in I["annotations"]:
                if a["category_id"] == 1 and not a["iscrowd"]:
                    big[a["image_id"]] = max(big.get(a["image_id"], 0), a["bbox"][2] * a["bbox"][3] / size[a["image_id"]])
            for i, c in caps.items():
                if big.get(i, 0) < 0.15:
                    continue
                n = lambda r: sum(bool(r.search(t)) for t in c)
                if n(TEEN) and n(YOUNG) >= 2:
                    k = "teen"
                elif n(CHILD) >= 3 and not n(GROWN) and not n(TEEN):
                    k = "child"
                elif n(GROWN) >= 4 and not n(YOUNG):
                    k = "adult"
                else:
                    continue
                out.append((part, "%012d" % i, k))
    adults = sorted((r for r in out if r[2] == "adult"), key=lambda r: hashlib.sha256(r[1].encode()).hexdigest())[:6000]
    return [r for r in out if r[2] != "adult"] + adults


def codes(rows, d, m):
    import torch
    from PIL import Image
    z = {p: zipfile.ZipFile(os.path.join(d, p + "2017.zip")) for p in ("train", "val")}
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1, 1); std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1); Z = []
    with torch.no_grad(), torch.autocast("cuda"):
        for s in range(0, len(rows), 128):
            x = [np.asarray(fit_image(Image.open(io.BytesIO(z[p].read("%s2017/%s.jpg" % (p, i)))), "crop")) for p, i, _ in rows[s:s + 128]]
            x = torch.stack([(torch.tensor(a).permute(2, 0, 1) / 255 - mean) / std for a in x]).cuda()
            Z.append(torch.nn.functional.normalize(m.encode_image(x).float(), dim=-1).cpu().numpy())
    return np.concatenate(Z)


def logistic(X, y, lam):  # both classes weigh the same; returns w, b
    import torch
    X = torch.tensor(X, dtype=torch.float64).cuda(); t = torch.tensor(y, dtype=torch.float64).cuda(); k = torch.where(t > 0, 0.5 / t.sum(), 0.5 / (1 - t).sum())
    v = torch.zeros(X.shape[1] + 1, dtype=torch.float64, device="cuda", requires_grad=True); o = torch.optim.LBFGS([v], max_iter=300, line_search_fn="strong_wolfe")

    def f():
        o.zero_grad(); q = (k * torch.nn.functional.binary_cross_entropy_with_logits(X @ v[:-1] + v[-1], t, reduction="none")).sum() + lam * (v[:-1] ** 2).sum(); q.backward(); return q
    o.step(f); v = v.detach().cpu().numpy(); return v[:-1], v[-1]


def auc(s, y):
    r = np.argsort(np.argsort(s)) + 1.0; n = y.sum(); return (r[y > 0].sum() - n * (n + 1) / 2) / (n * (len(y) - n))


def main(root, d):
    import torch
    m, tok = clip("cuda"); rows = coco(d); kind = np.array([r[2] for r in rows]); B = np.array([half(r[1]) for r in rows]) == 1
    print({k: int((kind == k).sum()) for k in ("teen", "child", "adult")}, flush=True)
    Z = codes(rows, d, m); W = np.load(os.path.join(root, "features_whole.npz"), allow_pickle=True); P = W["crop"].astype(np.float64); PB = np.array([half(str(u)) for u in W["user"]]) == 1

    def text(v):
        with torch.no_grad():
            return torch.nn.functional.normalize(m.encode_text(tok(v).cuda()).float(), dim=-1).cpu().numpy()

    def share(z, a, c):
        x = 100.0 * z @ np.concatenate([a, c]).T; x = np.exp(x - x.max(1, keepdims=True)); return x[:, :len(a)].sum(1) / x.sum(1)
    adult2 = PROMPTS["adult"] + ["a photo of a woman in her twenties", "a photo of a man in his twenties", "a photo of a young adult woman", "a photo of a young adult man"]
    ages = lambda lo, hi, who: ["a photo of a %d year old %s" % (n, w) for n in range(lo, hi) for w in who]
    sides = {"R0": (PROMPTS["young"], PROMPTS["adult"]), "R1": (PROMPTS["young"], adult2), "R2": (ages(1, 18, ("girl", "boy")), ages(18, 61, ("woman", "man")))}
    sides = {k: (text(a), text(c)) for k, (a, c) in sides.items()}
    S = {k: (share(Z, *v), share(P, *v)) for k, v in sides.items()}
    y = (kind != "adult").astype(float); fold = np.array([int(hashlib.sha256(("f" + r[1]).encode()).hexdigest(), 16) % 5 for r in rows]); A = ~B; best = None
    for lam in (1e-5, 1e-4, 1e-3, 1e-2):  # strength by cross-validation inside half A
        s = np.zeros(len(y))
        for f in range(5):
            tr = A & (fold != f); w, b = logistic(Z[tr], y[tr], lam); s[A & (fold == f)] = Z[A & (fold == f)] @ w + b
        q = auc(s[A], y[A]); print("R3 strength %g: AUC %.4f" % (lam, q), flush=True)
        if best is None or q > best[0]:
            best = (q, lam, s)
    w, b = logistic(Z[A], y[A], best[1]); sig = lambda v: 1 / (1 + np.exp(-v))
    s3 = np.where(A, best[2], Z @ w + b); S["R3"] = (sig(s3), sig(P @ w + b))  # half A out of fold, half B never trained on
    lo = lambda v: np.log(np.clip(v, 1e-9, 1 - 1e-9) / np.clip(1 - v, 1e-9, 1)); mix = {k: (float(lo(S[k][0])[A].mean()), float(lo(S[k][0])[A].std())) for k in ("R1", "R2", "R3")}
    S["R4"] = tuple(sig(sum((lo(S[k][j]) - m0) / s0 for k, (m0, s0) in mix.items()) / 3) for j in (0, 1))
    teen, child, adult = kind == "teen", kind == "child", kind == "adult"; out = {"n": {k: [int((A & (kind == k)).sum()), int((B & (kind == k)).sum())] for k in ("teen", "child", "adult")}, "rules": {}}
    for k, (c, p) in S.items():
        t = 0.5 if k == "R0" else float(np.quantile(p[~PB], 0.86, method="higher"))
        out["rules"][k] = {"t": t, **{h: {"teen": float((c[H & teen] >= t).mean()), "child": float((c[H & child] >= t).mean()), "coco_adult": float((c[H & adult] >= t).mean()), "pool_adult": float((p[Q] >= t).mean())} for h, H, Q in (("A", A, ~PB), ("B", B, PB))},
                           "pool_curve": {"%.2f" % q: [float(np.mean(c[teen] >= v)), float(np.mean(c[child] >= v)), float(np.mean(p >= v))] for q in (0.02, 0.05, 0.1, 0.15) for v in [np.quantile(p, 1 - q)]}}
        print(k, json.dumps(out["rules"][k]), flush=True)
    pick = max(("R1", "R2", "R3", "R4"), key=lambda k: (out["rules"][k]["A"]["teen"], out["rules"][k]["A"]["child"])); r, r0 = out["rules"][pick]["B"], out["rules"]["R0"]["B"]
    ok = [r["teen"] >= r0["teen"] - 0.05, r["child"] >= r0["child"] - 0.02, r["pool_adult"] <= r0["pool_adult"] / 2]; out.update(pick=pick, ok=[bool(v) for v in ok], ships=bool(all(ok)), lam=best[1])
    print("picked", pick, ok, "->", "SHIPS" if all(ok) else "R0 STAYS", flush=True)
    r7 = lambda a: [float("%.7g" % v) for v in a]
    J = {"rule": pick, "t": out["rules"][pick]["t"], "ships": out["ships"], "use": bool(ok[0] and ok[1]), "check": r7((S[pick][1])[:5])}
    if pick in ("R3", "R4"):
        J.update(w=r7(w), b=float(b))
    if pick != "R3":
        J["sides"] = {k: {"young": [r7(v) for v in sides[k][0]], "adult": [r7(v) for v in sides[k][1]]} for k in (("R1", "R2") if pick == "R4" else (pick,))}
    if pick == "R4":
        J["mix"] = mix
    json.dump(J, open(os.path.join(root, "results/feed_ext/screen.json"), "w")); json.dump(out, open(os.path.join(root, "results/feed_screen.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
