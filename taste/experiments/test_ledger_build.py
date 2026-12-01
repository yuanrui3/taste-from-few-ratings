import csv, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_ledger_pfuncs import binom_sf, norm_sf, ci_p, f4

OUT = sys.argv[1]
SPLIT = "sign test on wins; splits dependent, p too small"
RATERS = "sign test on wins over raters; raters share images and splits, so not independent; p too small"

def sign(k, n, units=SPLIT):
    p = binom_sf(k, n)
    return p, f"rule 2: P(Binomial({n}, 0.5) >= {k}) for {k}/{n} wins; {units}"

def ci(est, lo, hi, v=0.0, what=""):
    p, z = ci_p(est, lo, hi, v)
    return p, f"rule 3: normal approx from CI; est {est:+.3f}, CI [{lo}, {hi}], v = {v}, z = {z:.3f}{('; ' + what) if what else ''}"

def binom(k, n, p0, label):
    p = binom_sf(k, n, p0)
    return p, f"rule 4: exact one-sided binomial P(X >= {k} | n = {n}, p0 = {label}){''}"

def rep(pstr, how):
    return pstr, f"rule 1: {how}"

def one(reason):
    return 1.0, f"rule 5: {reason}"

def iut(parts, label):
    # parts: list of (p, src)
    p = max(x[0] for x in parts)
    return p, f"{label}, larger p reported since all must hold: " + " | ".join(s for _, s in parts)

R = []
def row(section, date, claim, n, rule, outcome, pp, effect, upper="", notes=""):
    if pp is None:
        p, src = "", "not run"
    else:
        p, src = pp
        if isinstance(p, float):
            p = f4(p)
    R.append(dict(section=section, date=date, claim=claim, n=n, rule=rule, outcome=outcome,
                  p_one_sided=p, p_source=src, effect=effect, effect_upper95=upper, notes=notes))

CV5 = "rule 5: mean-gain (CV) threshold only, no spread reported"
WNR = "rule 5: win count not reported; rule is a mean-gain threshold plus wins"
FEW = "mean over n = 5, 10, 20, 40 >= +0.02 and wins at n = 20 in >= 15 of 20 splits"

# ---------------- 2026-11-12 ----------------
row("Model: explicit features", "2026-11-12", "explicit features add to the embedding model", 305,
    "explicit features (hair colour, leanness, skin tone, etc.) kept in the embedding model only if training CV says they help",
    "fail", one("CV comparison only, no spread or win count reported"),
    "did not add (features alone CV 0.24; chosen model 0.595)",
    notes="model choice by 5-fold CV on training accounts (job 12344994), before the test")
row("Pass rule (1)", "2026-11-12", "model predicts held-out ratings", 99,
    "Spearman >= 0.50 and lower end of 95% bootstrap CI >= 0.30", "pass",
    ci(0.668, 0.530, 0.773, 0.30, "v = 0.30 is the value the rule's CI must clear"),
    "0.668 [0.530, 0.773]", notes="clean test, scored once (job 12345049)")
row("Pass rule (2)", "2026-11-12", "full model beats crowd aesthetic score (LAION) on test", 99,
    "95% bootstrap CI of (model - LAION aesthetic) Spearman lies above 0", "pass",
    ci(0.722, 0.511, 0.917, 0.0, "est = 0.668 - (-0.054)"),
    "+0.722 (0.668 vs -0.054)", notes="clean test; CI midpoint 0.714")
pa = ci(0.332, 0.126, 0.537, 0.0, "scene-only: est = 0.668 - 0.336")
pb = ci(0.403, 0.235, 0.571, 0.0, "clothing-only: est = 0.668 - 0.265")
row("Pass rule (3)", "2026-11-12", "full model beats scene-only and clothing-only controls on test", 99,
    "both 95% bootstrap CIs of (model - control) lie above 0 (scene-only; clothing-only)", "pass",
    iut([pa, pb], "rule 3 on two contrasts"), "+0.332 (scene) / +0.403 (clothing)",
    notes="one rule with two contrasts, one row; p is the scene-only contrast (clothing-only p = " + f4(pb[0]) + ")")
row("Probe-set search", "2026-11-12", "rating-free probe set (herding + follow-list prior) beats random at n = 20", 20,
    "best method = highest mean evaluation Spearman over n = 10, 20, 40; better than random only if it beats random in >= 15 of 20 splits at n = 20",
    "pass", sign(20, 20), "20/20 wins vs plain random (0.48 vs 0.31 at n = 20)",
    notes="judgement call: 'random' read as the plain-random reference; vs random selection with the same model + prior only 12/20 (sign p = "
          + f4(binom_sf(12, 20)) + ", would fail); protocol gives no verdict; most of the gain is the follow-list prior (later dropped by the scope decision); a second look at the used test set followed")
row("Combining prior with few ratings", "2026-11-12", "combining follow-list prior with few ratings beats the prior alone", 20,
    "best (mean over n = 5, 10, 20, 40) fixes the problem only if it beats the prior alone at n = 20 in >= 15 of 20 splits",
    "fail", sign(9, 20), "9/20 wins (rank blend k = 40: 0.505 vs prior 0.498 at n = 20)",
    notes="a second look at the used test set followed")
row("Vision-only attribute basis", "2026-11-12", "describable-attribute basis improves the few-rating model", 20,
    "best (mean over n = 5-40) improves on herding + ratings-only full codes only if it wins at n = 20 in >= 15 of 20 splits",
    "fail", one("the rule's pick was the reference itself; no challenger win count reported"),
    "pick = reference (attributes alone 0.23 vs 0.37 at n = 20)")

# ---------------- 2026-11-13 ----------------
row("Fitness score: sheet check", "2026-11-13", "fitness score ranks people from fit to not fit (visual check)", 24,
    "score used further only if sheets of the 12 highest and 12 lowest plainly run from fit to not fit", "pass",
    one("qualitative visual check, no statistic"),
    "top 12 plainly muscular (2 errors); bottom 12 slim women in everyday clothes, babies, close-ups",
    notes="judgement call: treated as passed because the score was used further; the protocol reads it as visible muscularity, not leanness")
row("Fitness score: added to model", "2026-11-13", "fitness score raises main-model CV", 305,
    "added to the main model only if it raises 5-fold x 3 CV Spearman (training accounts)", "fail",
    one("CV comparison, no spread reported"), "+0.0002 (0.5946 -> 0.5948)",
    notes="judgement call: no margin was set; +0.0002 was judged 'no change' and not added (strictly read, 'raises' was met)")
row("Body shape (Multi-HMR)", "2026-11-13", "body shape from Multi-HMR improves CV", "",
    "added only if it improves cross-validated accuracy on the training accounts", "not run", None, "",
    notes="planned 2026-11-12 (Model step 2); skipped by user decision 2026-11-13")
row("Photo-style confound", "2026-11-13", "photo-style confound is material", 305,
    "material if de-styled model loses >= 0.05 CV or within-person leak >= 0.20 (then de-styled model adopted if it loses < 0.03)",
    "fail", one("thresholds on a CV loss and a mean within-person correlation; no spread reported"),
    "CV loss 0.000 (0.595 vs 0.595); leak 0.09 (264 people)",
    notes="'fail' = confound not shown (the hoped-for result); conditional adoption step not reached")
row("SCUT-FBP5500, A (herding)", "2026-11-13", "herding beats random picks across 60 SCUT raters", 60,
    "herding better than random if it wins at n = 20 for >= 45 of 60 raters", "pass", sign(58, 60, RATERS),
    "58/60 (0.58 vs 0.53 at n = 20)", notes="public raters, not the user")
row("SCUT-FBP5500, A (crowd prior), rank blend", "2026-11-13", "crowd prior + ratings (rank blend) beats ratings only", 60,
    "crowd prior helps if prior + ratings beats ratings only at n = 20 for >= 45 of 60 raters", "pass", sign(60, 60, RATERS),
    "60/60", notes="public raters, not the user")
row("SCUT-FBP5500, A (crowd prior), transfer ridge", "2026-11-13", "crowd prior + ratings (transfer ridge) beats ratings only", 60,
    "crowd prior helps if prior + ratings beats ratings only at n = 20 for >= 45 of 60 raters", "pass", sign(60, 60, RATERS),
    "60/60", notes="public raters, not the user")
row("SCUT-FBP5500, B (gate)", "2026-11-13", "SCUT crowd model transfers to the user (zero-rating Spearman >= 0.20)", 305,
    "crowd face-beauty Spearman with the user's training ratings >= 0.20 (gate for the few-rating test)", "pass",
    one("threshold on a correlation; no interval or p reported"), "0.350 (strangers 0.336)")
row("SCUT-FBP5500, B (few ratings)", "2026-11-13", "SCUT prior + few ratings beats ratings only on the user's splits", 20,
    "prior + ratings beats ratings only at n = 20 in >= 15 of 20 splits", "pass", sign(16, 20),
    "16/20 (0.44 vs 0.37 at n = 20)")
row("Crowd prior refinements: SCUT subset", "2026-11-13", "a SCUT subset (women / Caucasian women / Asian women) beats all faces as prior", 305,
    "variant chosen by zero-rating Spearman with the user's training ratings", "fail",
    one("pick-the-highest rule, no spread reported"), "best subset (Caucasian women) 0.312 vs all 0.350 (-0.038)",
    notes="pick-best rule counted as adopt/not adopt against the current prior (judgement call)")
row("Crowd prior refinements: crowd score in full model", "2026-11-13", "crowd score as an extra input raises full-model CV", 305,
    "adopted into the main model only if CV rises by >= 0.02", "fail", one(CV5.split(': ',1)[1]), "+0.001 (0.595 -> 0.596)")
row("Second crowd: MEBeauty", "2026-11-13", "MEBeauty (or its average with SCUT) beats SCUT as crowd prior", 305,
    "priors compared by zero-rating Spearman on training accounts; the best is used", "fail",
    one("pick-the-highest rule, no spread reported"), "best challenger (average) 0.262 vs SCUT 0.350 (-0.088)",
    notes="pick-best rule counted as adopt/not adopt (judgement call)")
for name, cv in [("ViT-H-14", 0.603), ("SigLIP SO400M", 0.635), ("L-14 + ViT-H", 0.611), ("L-14 + SigLIP", 0.636),
                 ("ViT-H + SigLIP", 0.631), ("L-14 + ViT-H + SigLIP", 0.628)]:
    g = cv - 0.595
    row(f"Larger image models, full data: {name}", "2026-11-13", f"{name} beats OpenCLIP L-14 by >= 0.02 CV", 305,
        "a model replaces the current one only if its CV Spearman is >= 0.02 higher (current 0.595)",
        "pass" if g >= 0.02 - 1e-9 else "fail", one(CV5.split(': ',1)[1]), f"{g:+.3f} ({cv} vs 0.595)",
        notes=("adopted (highest CV)" if name == "L-14 + SigLIP" else ("passed the rule; not adopted (not the highest)" if g >= 0.02 else "")))
row("Larger image models, few ratings", "2026-11-13", "a larger image model beats L-14 with few ratings", 20,
    "best = highest mean over n = 5-40; better only if it beats L-14 at n = 20 in >= 15 of 20 splits", "fail",
    sign(0, 20), "0/20 (SigLIP 0.32 vs 0.37 at n = 20)",
    notes="'0/20' read as the best challenger's wins; L-14 itself stayed best by mean; run after the SCUT, refinement and MEBeauty jobs (job 12350798)")
row("Crowd prior with other embeddings", "2026-11-13", "crowd prior on ViT-H / SigLIP / combined codes beats the L-14 crowd prior", 305,
    "compared by zero-rating Spearman on training accounts; the best feeds the k = 20 blend", "fail",
    one("pick-the-highest rule, no spread reported"), "best challenger (all three) 0.337 vs L-14 0.350",
    notes="planned in the larger-models section before running (job 12350881); pick-best rule (judgement call)")
for name, sc, us in [("random", 13, 7), ("crowd-stratified", 14, 4), ("crowd extremes", 37, 6)]:
    a = sign(sc, 60, RATERS); b = sign(us, 20)
    nn = 60 if a[0] >= b[0] else 20
    row(f"Which people to rate first: {name}", "2026-11-13", f"{name} picks beat herding when a crowd prior exists", nn,
        "replaces herding only if it beats herding at n = 20 for >= 45 of 60 SCUT raters and in >= 12 of the user's 20 splits",
        "fail", iut([a, b], "rule 2 on two win counts"), f"SCUT {sc}/60, user {us}/20",
        notes="two win counts (60 SCUT raters, 20 user splits); n is the count whose p is shown")
row("Per-person crowd weight", "2026-11-13", "adaptive per-person crowd weight beats fixed k = 20", 60,
    "replaces k = 20 if at n = 20 it beats it for >= 45 of 60 SCUT raters and the user's mean is no more than 0.01 below", "fail",
    sign(52, 60, RATERS), "52/60 SCUT raters; user -0.056", notes="the user-mean part failed; p from the SCUT win count")
row("Half-way weight", "2026-11-13", "half-way crowd weight beats fixed k = 20", 60,
    "same rule: >= 45 of 60 SCUT raters at n = 20 and the user's mean no more than 0.01 below", "fail",
    sign(60, 60, RATERS), "60/60 SCUT raters; user -0.021", notes="the user-mean part failed; p from the SCUT win count")
row("Stock faces as the probe set", "2026-11-13", "40 stock-face ratings improve on the crowd prior", 407,
    "best of (b)-(d) beats the crowd prior (a) by >= 0.05 and its paired bootstrap 95% CI excludes 0", "fail",
    ci(0.000, -0.001, 0.001, 0.0, "best = (d) crowd + own deviation"), "+0.000 ((d) 0.312 vs (a) 0.312)", "0.001",
    notes="n not stated (all rated accounts, training + test; 407 assumed); (b) alone gain CI [-0.28, -0.11]; uses test accounts (no fitting on them)")
for name, cv in [("F1 ensemble", 0.631), ("F2 photo-level", 0.652), ("F3 robust account mean", 0.621), ("F4 kernel ridge", 0.632)]:
    row(f"Round 1, full data: {name}", "2026-11-13", f"{name} beats the full model by >= 0.02 CV", 305,
        "replaces the full model if CV is >= 0.02 higher (baseline 0.636)", "fail", one(CV5.split(': ',1)[1]),
        f"{cv - 0.636:+.3f} ({cv} vs 0.636)")
row("Round 1, zero-shot attractiveness prior (Z)", "2026-11-13", "zero-shot attractiveness prompts improve the crowd prior", 305,
    "adopted if zero-rating Spearman rises >= 0.03 over SCUT (0.350) and the k = 20 blend with it wins at n = 20 in >= 15 of 20 splits",
    "fail", one("blend win count not reported; zero-rating gain negative"),
    "combined prior 0.233 vs 0.350 (-0.117); blend mean gain -0.072")
for name, g, extra in [("R2 transfer ridge", "-0.061", ""), ("R3 low-dimensional (PCA-k)", "-0.027", ""),
                       ("R4 large-model switch at n >= 40", "+0.002", "R4 equals the baseline below n = 40 by design, so this rule could not detect it (protocol)")]:
    row(f"Round 1, few ratings: {name}", "2026-11-13", f"{name} beats the few-rating baseline", 20,
        f"replaces the baseline if {FEW}", "fail", one("win count not reported"), f"{g} mean gain", notes=extra)
row("Large-model switch at 40+ ratings", "2026-11-13", "L-14 + SigLIP ratings model beats L-14 from 40 ratings", 20,
    "adopted for n >= 40 if it wins in >= 15 of 20 splits at both n = 40 and n = 80", "fail",
    iut([sign(10, 20), sign(15, 20)], "rule 2 on two win counts"), "10/20 at n = 40, 15/20 at n = 80 (0.537 vs 0.528; 0.586 vs 0.567)",
    notes="post-hoc: the means at 40 and 80 were seen before the rule was written")
row("Identity space, few ratings", "2026-11-13", "identity-space codes beat the ratings model with few ratings", 20,
    f"replaces the ratings model if {FEW}", "fail", sign(4, 20), "-0.064 mean gain, 4/20")
row("Identity space, full data", "2026-11-13", "identity-space codes beat L-14 by >= 0.02 CV", 305,
    "+0.02 CV over the same codes without the projection (L-14 0.595)", "fail", one(CV5.split(': ',1)[1]), "-0.101 (0.493 vs 0.595)")
for name, a40, a60 in [("random", 0.487, 0.511), ("uncertainty", 0.485, 0.502), ("disagreement", 0.496, 0.529), ("top-predicted", 0.492, 0.533)]:
    p, s = sign(10, 20)
    row(f"Who to rate next: {name}", "2026-11-13", f"{name} strategy beats herding continuation after 20 ratings", 20,
        "replaces herding continuation if it wins at both 40 and 60 ratings in >= 15 of 20 splits", "fail",
        (p, s + "; only 'at most 10/20' reported, so this is a lower bound on p"),
        f"{a40} / {a60} vs 0.528 / 0.557 at 40 / 60; wins <= 10/20")
row("Few-rating model on single photos", "2026-11-13", "photo-level ratings model beats the person-level one with few ratings", 20,
    f"replaces the ratings model if {FEW}", "fail", sign(9, 20), "-0.002 mean gain, 9/20")
row("Typicality as a free prior", "2026-11-13", "face typicality added to the SCUT prior improves it", 20,
    "best of three added only if zero-rating Spearman rises >= 0.03 over 0.350 and the k = 20 blend wins at n = 20 in >= 15 of 20 splits",
    "fail", sign(10, 20), "+0.002 zero-rating (0.352 vs 0.350); blend 10/20")
row("SCUT raters as stand-in members", "2026-11-13", "rater-weighted SCUT prior beats the mean prior", 20,
    f"replaces the mean prior if {FEW}", "fail", sign(17, 20), "+0.003 mean gain, 17/20", notes="gain part failed")
for name, g in [("top-5", "-0.004"), ("softmax", "-0.008")]:
    row(f"Sharper rater weights: {name}", "2026-11-13", f"{name} rater weighting beats the mean prior", 20,
        f"same rule: {FEW}", "fail", one("win count not reported; mean gain negative"), f"{g} mean gain",
        notes="post-hoc follow-up, labelled; planned after seeing the weighted-prior result")
row("Face / body weighting", "2026-11-13", "a face/body block weighting beats equal weighting", 20,
    f"the best variant replaces equal weighting if {FEW}", "fail", one("win count not reported; best gain +0.000"),
    "+0.000 (best: face x2)")
p, s = sign(8, 20)
row("Mirror averaging", "2026-11-13", "mirror-averaged codes improve full CV or the few-rating curve", 20,
    "adopted if full-data CV rises >= 0.02 over 0.595, or the few-rating curve passes the usual rule (mean +0.02 and >= 15 of 20 wins at n = 20)",
    "fail", (p, s + "; full-data arm (0.595 -> 0.595) has no spread"), "full +0.000; few-rating identical, 8/20",
    notes="one OR rule with two arms, one row")
row("Coarser answers: low / mid / high", "2026-11-13", "three-level answers are within 0.02 of 0-10 ratings", 20,
    "a coarse format is 'good enough' if its mean over n = 5-40 is within 0.02 of the 0-10 baseline", "pass",
    one("non-inferiority margin on a mean; no spread reported"), "-0.019 gap",
    notes="passes by 0.001; falls behind from 40 ratings; simulated by coarsening real ratings")
row("Coarser answers: like / pass", "2026-11-13", "binary answers are within 0.02 of 0-10 ratings", 20,
    "a coarse format is 'good enough' if its mean over n = 5-40 is within 0.02 of the 0-10 baseline", "fail",
    one("non-inferiority margin on a mean; no spread reported"), "-0.031 gap", notes="simulated by coarsening real ratings")
row("Aligning the crowd model to Instagram faces", "2026-11-13", "a domain-aligned crowd model improves the prior", 20,
    "the best is adopted if zero-rating Spearman rises >= 0.03 over 0.350 and the k = 20 blend wins at n = 20 in >= 15 of 20 splits",
    "fail", sign(16, 20), "zero-rating +0.008 (kernel ridge 0.358); blend 16/20", notes="zero-rating gain part failed")
row("Kernel-ridge crowd model, per-domain standardized", "2026-11-13", "per-domain kernel-ridge crowd model improves the few-rating blend", 20,
    f"adopted if {FEW}", "fail", sign(14, 20), "+0.028 mean gain, 14/20",
    notes="post-hoc follow-up, labelled; planned after seeing (b) and (d)")
row("Confirming the aligned crowd model on held-out accounts", "2026-11-13", "aligned kernel-ridge crowd model beats the current one on held-out accounts", 99,
    "confirmed and adopted if the gain is >= 0.03 and its 95% paired bootstrap CI excludes 0", "fail",
    ci(0.023, -0.062, 0.113), "+0.023 (0.212 vs 0.189)", "0.113",
    notes="another look at the test set (crowd prior only); follows the post-hoc lead above")
row("Semi-supervised graph (LapRLS)", "2026-11-13", "Laplacian-regularised ratings model beats ridge with few ratings", 20,
    f"replaces the ratings model if {FEW}", "fail", sign(11, 20), "-0.000 mean gain, 11/20")
row("Alignment on an independent face set (MEBeauty)", "2026-11-13", "crowd-model alignment improves transfer to MEBeauty faces", 2365,
    "alignment supported if the gain is >= 0.03 with a 95% bootstrap CI excluding 0", "fail",
    ci(-0.025, -0.034, -0.016), "-0.025 (0.586 vs 0.611)", "-0.016", notes="units are faces; evidence about the method, not the rater")
for name, cv in [("G1 photo-level + ViT-H", 0.654), ("G2 account + photo-level mean", 0.653)]:
    row(f"Full model, round 2: {name}", "2026-11-13", f"{name} reaches CV 0.656", 305,
        "replaces the full model if CV reaches 0.656 (0.636 + 0.02)", "fail", one(CV5.split(': ',1)[1]),
        f"{cv - 0.636:+.3f} ({cv} vs 0.636)", notes="post-hoc follow-up to round 1's F2, labelled")
row("Shared taste dimensions (SCUT)", "2026-11-13", "other raters' shared taste dimensions help a new rater", 60,
    "shared-dimension model is better if it wins at n = 20 for >= 45 of 60 raters", "fail", sign(33, 60, RATERS),
    "33/60 (0.689 vs 0.689 at n = 20)", notes="public raters, not the user")
row("Anchored shared dimensions (SCUT)", "2026-11-13", "crowd-anchored shared-dimension model helps a new rater", 60,
    "same rule: wins at n = 20 for >= 45 of 60 raters", "pass", sign(46, 60, RATERS), "46/60 (0.706 vs 0.689 at n = 20)",
    notes="post-hoc follow-up, labelled; later corrected (afternoon D): the gain came from anchoring on the crowd, not from other raters' directions")
row("SCUT shared directions on this rater", "2026-11-13", "SCUT's shared directions carry over to the user", 20,
    f"carries over if {FEW}", "fail", sign(5, 20), "-0.092 mean gain, 5/20")
row("Crowd-anchored residual model", "2026-11-13", "crowd-anchored residual model beats the rank blend on the user's splits", 20,
    f"replaces the rank blend if, on the user's splits, {FEW}", "fail", sign(8, 20),
    "8/20 (0.431 vs 0.459 at n = 20; mean gain -0.038 computed from the reported curve)",
    notes="SCUT reference (58/60) reported, not part of the rule")
row("Face-recognition codes as input, full data", "2026-11-13", "adding SFace codes raises full-model CV by >= 0.02", 305,
    "L-14 + SigLIP + SFace vs L-14 + SigLIP (0.636), rule +0.02", "fail", one(CV5.split(': ',1)[1]), "+0.010 (0.645 vs 0.636)")
row("Face-recognition codes as input, few ratings", "2026-11-13", "L-14 + SFace beats L-14 in the few-rating model", 20,
    f"usual rule: {FEW}", "fail", sign(17, 20), "+0.006 mean gain, 17/20", notes="gain part failed")
row("Crowd model on face-recognition codes", "2026-11-13", "SFace crowd score added to the CLIP crowd improves the prior", 20,
    "better variant adopted if zero-rating Spearman rises >= 0.03 over 0.350, the k = 20 blend wins at n = 20 in >= 15 of 20 splits, and its zero-rating gain on the 99 test accounts is positive",
    "pass", sign(18, 20), "training +0.035 (0.386 vs 0.350); blend 18/20; test +0.110 (0.298 vs 0.189)",
    notes="adopted; uses the 99 test accounts (another look at the test set, crowd prior only)")
for name, eff in [("T1 blend weight k = 10", "n* 60 vs 40 (curve not reported)"),
                  ("T1 blend weight k = 40", "-0.007 mean gain (computed from the reported curve); n* 38 vs 40"),
                  ("T1 blend weight k = 80", "n* 56 vs 40 (curve not reported)")]:
    row(f"Pushing onboarding down: {name}", "2026-11-13", f"{name} beats k = 20 with the new prior", 20,
        f"adopted if {FEW}", "fail", one("win count not reported"), eff)
row("Pushing onboarding down: T2 L-14 + SFace ratings model", "2026-11-13", "L-14 + SFace ratings model beats the baseline", 20,
    f"adopted if {FEW}", "fail", sign(18, 20), "+0.006 mean gain, 18/20 (17/20 in an earlier run)",
    notes="gain part failed; user kept the rule (2026-11-13)")
row("Pushing onboarding down: T3 FaceNet (unaligned) crowd", "2026-11-13", "FaceNet crowd code improves the prior", 305,
    "adopted if zero-rating Spearman rises >= 0.03, the blend wins at n = 20 in >= 15 of 20 splits, and the zero-rating gain on the 99 test accounts is positive",
    "fail", one("blend win count not reported; zero-rating gain negative"),
    "training 0.298 vs 0.386 (-0.088); test 0.251 vs 0.298", notes="uses the 99 test accounts")
row("Afternoon A: photo-level + SFace full model", "2026-11-13", "photo-level L-14 + SigLIP + SFace model reaches CV 0.656", 305,
    "replaces the full model if CV reaches 0.656 (0.636 + 0.02)", "pass", one(CV5.split(': ',1)[1]), "+0.033 (0.669 vs 0.636)",
    notes="adopted; builds on post-hoc leads (photo-level +0.016, SFace +0.010)")
row("Afternoon B: picks covering face-recognition space", "2026-11-13", "herding on L-14 + SFace codes beats L-14 picks", 20,
    f"replaces the picks if {FEW}", "fail", sign(11, 20), "-0.014 mean gain, 11/20")
row("Afternoon C: FaceNet on aligned faces", "2026-11-13", "aligned FaceNet crowd code improves the prior", 20,
    "adopted if zero-rating Spearman rises >= 0.03 over 0.386, the k = 20 blend wins at n = 20 in >= 15 of 20 splits, and the test zero-rating gain is positive",
    "fail", sign(7, 20), "training 0.318 vs 0.386 (-0.068); test 0.350 vs 0.298 (+0.052); 7/20",
    notes="uses the 99 test accounts")
row("Afternoon D: how many members (SCUT)", "2026-11-13", "members' ratings help a new rater (anchored members model beats blend)", 60,
    "smallest M x R at which the anchored model beats the current blend at n = 20 for >= 45 of 60 raters (M = 5, 10, 20; R = 40, 80, 160)",
    "pass", (binom_sf(51, 60), f"rule 2: P(Binomial(60, 0.5) >= 51) at the smallest reported count (51-55/60 across configs, so an upper bound); {RATERS}"),
    "51-55/60 for every M x R; smallest 5 members x 40 ratings (0.717 vs 0.689 at n = 20)",
    notes="9 configurations, one row (pick-the-smallest planning rule); protocol's own correction: wrong comparison, crowd anchoring alone does as well")
row("Afternoon E: MEBeauty on SFace", "2026-11-13", "MEBeauty crowd on SFace codes improves the prior", 20,
    "adopted if zero-rating Spearman rises >= 0.03 over 0.386, the k = 20 blend wins at n = 20 in >= 15 of 20 splits, and the test zero-rating gain is positive",
    "fail", sign(0, 20), "training 0.317 vs 0.386; test 0.200 vs 0.298; 0/20", notes="uses the 99 test accounts")
G1R = "method worth building if mixed Spearman rises >= 0.02 over current for >= two thirds of raters and within-familiar Spearman drops <= 0.01"
row("G1 MEBeauty raters: E (erase group directions)", "2026-11-13", "erasing group directions improves ranking of rarely rated groups", 27,
    G1R, "fail", sign(0, 27, RATERS), "-0.090 (0.326 vs 0.416), 0/27",
    notes="public raters; the later user-CV gate (<= 0.01 drop) was never reached")
row("G1 MEBeauty raters: U (lean on crowd)", "2026-11-13", "leaning on the crowd where ratings say little improves ranking of rarely rated groups", 27,
    G1R, "fail", sign(19, 27, RATERS), "+0.011 (0.428 vs 0.416), 19/27; familiar +0.002", notes="gain part failed")
row("G1 MEBeauty raters: E + U", "2026-11-13", "E + U improves ranking of rarely rated groups", 27,
    G1R, "fail", one("win count not reported; mean gain negative"), "-0.067 (0.349 vs 0.416)")
row("G2 SCUT raters, women to men: E", "2026-11-13", "erasing group directions improves ranking of men", 300,
    G1R, "fail", one("win count not reported; mean gain negative"), "-0.024 (0.641 vs 0.665)", notes="60 raters x 5 splits")
row("G2 SCUT raters, women to men: U", "2026-11-13", "leaning on the crowd improves ranking of men", 300,
    G1R, "fail", sign(300, 300, "sign test on wins over 300 rater-splits (60 raters x 5 splits); not independent, p far too small"),
    "+0.0198 (0.685 vs 0.665), 300/300; familiar +0.003", notes="gain part failed by 0.0002")
row("G2 SCUT raters, women to men: E + U", "2026-11-13", "E + U improves ranking of men", 300,
    G1R, "fail", one("win count not reported; mean gain negative"), "-0.003 (0.662 vs 0.665)")
row("Owner identity: ArcFace", "2026-11-13", "ArcFace rejections are mostly someone else (owner step should switch)", 20,
    "ArcFace adopted for the owner step if at least 15 of 20 randomly chosen rejected photos are clearly someone else", "fail",
    one("count against a fixed 15/20 threshold, no chance level defined"), "about 3/20",
    notes="planned 2026-11-13 18:40; run order placed by plan time")

# ---------------- 2026-11-14 ----------------
for name, eff, oc, pp, note in [
        ("E", "-0.070 (0.176 vs 0.246)", "fail", one("win count not reported; mean gain negative"), ""),
        ("U", "+0.001 (0.247 vs 0.246), 31/61", "fail", sign(31, 61, RATERS), ""),
        ("E + U", "-0.052 (0.194 vs 0.246)", "fail", one("win count not reported; mean gain negative"), ""),
        ("M (crowd with Black faces)", "+0.033 (0.278 vs 0.246), 50/61; familiar +0.008", "pass", sign(50, 61, RATERS),
         "passes the simulation rule; gain partly that crowd's agreement with its own raters (protocol caveat)"),
        ("M + U", "+0.069 (0.314 vs 0.246), 51/61; familiar +0.021", "pass", sign(51, 61, RATERS),
         "passes the simulation rule; same caveat")]:
    row(f"G3 MEBeauty v2.1 dating raters: {name}", "2026-11-14", f"{name} improves ranking of rarely rated groups (dating raters)", 61,
        G1R + " (as in G1)", oc, pp, eff, notes=("public raters; " + note).strip("; "))
row("G3 user check for crowd M", "2026-11-14", "crowd M does not lower the user's zero-rating start", 305,
    "M reaches the pool only if the zero-rating Spearman on training accounts drops by no more than 0.01", "fail",
    one("non-inferiority threshold on a correlation; no spread reported"), "-0.077 (0.309 vs 0.386); test 0.214 vs 0.298; loses 20/20 splits at n = 20",
    notes="M not adopted")
row("Photo conditions", "2026-11-14", "photo conditions move the full model's person scores enough to adjust", 407,
    "adjustment goes into the full model if conditions explain >= 5% of within-person score variance and Spearman drops <= 0.005", "fail",
    one("thresholds only, no spread reported"), "1.5% of within-person variance; Spearman change -0.002", notes="3,494 photos")
row("Owner-only face crops", "2026-11-14", "owner-only face crops do not hurt (correctness fix)", 305,
    "adopted unless full-model CV drops by > 0.005 or the few-rating mean over n = 5-40 drops by > 0.005", "fail",
    one("non-inferiority thresholds, no spread reported"), "full CV +0.007 (0.6762 vs 0.6695); few-rating -0.028 (9/20)",
    notes="post-hoc observation: full-model-only gain, confirmed separately below")
row("MEBeauty batch 1: face model / blend near pool level", "2026-11-14", "the taste model carries over to Black people and men (Spearman near pool level, about 0.6)", 60,
    "reading fixed before the page: (3) face model and (4) blend near their pool level (about 0.6) would mean the taste carries over", "fail",
    one("'near 0.6' reading has no null value; CI [0.05, 0.52] excludes 0.6"), "face model 0.30 [0.05, 0.52]; blend 0.31 (all 60)", "0.52",
    notes="judgement call: a pre-fixed reading, counted as a rule; predictions frozen (SHA-256) before rating")
row("MEBeauty batch 1: crowd M vs SCUT within Black faces", "2026-11-14", "crowd M ranks Black faces better than the SCUT crowd", 30,
    "(2) clearly above (1) within Black faces (intervals not overlapping) is the condition for a later label-free use of M", "fail",
    one("no intervals reported for the crowd scores; estimate in the wrong direction"), "-0.03 (M -0.05 vs SCUT -0.02)",
    notes="no label-free use of M pursued")
row("MEBeauty batch 2: does batch 1 carry over", "2026-11-14", "batch 1 ratings improve within-Black ranking on new faces", 70,
    "clean test: pool + batch 1 model above pool-only model within Black faces", "fail",
    one("no interval for the difference reported; estimate in the wrong direction"), "-0.09 (0.25 vs 0.34)",
    notes="pool-only 0.34 [0.12, 0.53]; predictions frozen (SHA-256) before rating")
for w, b12 in [("0.5", 0.306), ("1", 0.287), ("2", 0.261), ("5", 0.248)]:
    row(f"MEBeauty batch weights: weight {w}", "2026-11-14", f"portrait ratings at weight {w} improve within-Black ranking in both directions", 70,
        "portrait ratings join the face model only at a weight that beats the pool-only model within Black faces in both directions", "fail",
        one("no spread reported; estimates in the wrong direction"),
        f"batch 1 -> 2: {b12} vs 0.339; batch 2 -> 1: -0.026 to -0.079 vs 0.061",
        notes="n = 70 Black faces in batch 2 (30 in batch 1); rule applied per weight")
row("Face codes for rarely rated groups", "2026-11-14", "the batch-1-chosen face codes (C6 SigLIP + SFace) improve within-Black ranking on batch 2", 70,
    "goes into the full model only if on batch 2 within-Black rises >= 0.05 over C0, all and men drop <= 0.02, and full-model pool CV stays within 0.005 of 0.669",
    "fail", one("thresholds only, no spread reported"), "+0.014 within Black; all -0.001; men +0.021",
    notes="choice made on batch 1 (validation), tested once on batch 2")
row("Owner-only face crops: confirmation", "2026-11-14", "owner-only face crops raise full-model CV on fresh fold seeds", 10,
    "adopted for the full model if the mean gain is >= +0.005 and owner-only crops are better on >= 7 of 10 seeds", "pass",
    sign(10, 10, "sign test on wins over 10 fold seeds; same data, seeds dependent, p too small"), "+0.0095 (0.6934 vs 0.6839), 10/10",
    notes="confirms a post-hoc observation; adopted")
for name, cv in [("T1 max", 0.643), ("T1 mean of top 3", 0.660), ("T1 median", 0.664),
                 ("T2 with-clothing codes", 0.665), ("T2 clothing-only codes", 0.671),
                 ("T3a kNN", 0.515), ("T3b full model + kNN", 0.627), ("T3c full model + per-cluster ridge", 0.643)]:
    row(f"What the latent space may miss: {name}", "2026-11-14", f"{name} beats the full model by >= 0.02 CV", 305,
        "replaces the full model if CV reaches 0.689 (0.669 + 0.02)", "fail", one(CV5.split(': ',1)[1]),
        f"{cv:.3f} vs base 0.6695 (rule needs 0.689)" + (" (+0.001 as reported)" if cv == 0.671 else ""))
row("What the latent space may miss: T4 measurements", "2026-11-14", "a measured face/body property relates to the full model's residuals", 305,
    "a measurement is 'missed by the latent space' if its Holm-adjusted p < 0.05 (Spearman with out-of-fold residuals)", "fail",
    rep("0.2", "reported Holm-adjusted p (about 0.2, smallest in the family; two-sided); not halved: the claim has no direction"),
    "largest |rho|: shoulder/hip -0.133, face typicality +0.127; face geometry |rho| <= 0.02",
    notes="family of about 9 measurements, one row (Holm already corrects within it)")
row("What the latent space may miss: T4 second stage", "2026-11-14", "measurements in a second stage raise CV by >= 0.02", 305,
    "measurements join the model only if a cross-fitted second stage raises CV by >= 0.02", "fail", one(CV5.split(': ',1)[1]),
    "0.646 vs base 0.6695 (lower)")

# ---------------- 2026-11-15 ----------------
row("Within-person photo variation: ICC", "2026-11-15", "the model treats a person's photos as near-identical (ICC >= 0.8)", 305,
    "reading fixed now: model ICC of 0.8 or more means it cannot express within-person differences", "fail",
    one("threshold on an ICC; no spread reported"), "ICC 0.725",
    notes="'fail' = model does separate a person's photos; judgement call: a pre-fixed reading counted as a rule")
row("Within-person photo variation: ordering reliability", "2026-11-15", "two model families agree on the order of a person's photos (>= 0.5)", 305,
    "reading fixed now: within-person ordering reliability >= 0.5 across model families means a consistent photo-level signal", "pass",
    one("threshold on a mean correlation; no spread reported"), "0.544 (CLIP-only vs SigLIP-only)",
    notes="judgement call: a pre-fixed reading counted as a rule")
row("Photo pairs", "2026-11-15", "the model picks the photo the rater prefers", 40,
    "overall agreement above 50% with one-sided binomial p < 0.05", "fail",
    rep("0.077", "reported one-sided binomial p for 25/40 (exact 0.07693)"), "25/40 (62%)",
    notes="20 of 60 pairs skipped; best-vs-worst subtype 21/27 (p = 0.003) reported, not the rule")

# ---------------- 2026-11-16 ----------------
SN = "58 test people (116 photos; bootstrap over people)"
row("Sexual implication, rule 1", "2026-11-16", "photo model predicts sexual-implication ratings", 58,
    "Spearman >= 0.50 and lower end of 95% CI >= 0.30 (test people, first showing)", "pass",
    ci(0.835, 0.790, 0.867, 0.30, "v = 0.30 is the value the rule's CI must clear"), "0.835 [0.790, 0.867]", notes=SN)
row("Sexual implication, rule 2", "2026-11-16", "photo model beats the stand-in exposure score (implication)", 58,
    "95% CI of (model - stand-in) Spearman lies above 0", "pass", ci(0.019, 0.003, 0.035), "+0.019 (0.835 vs 0.817)", notes=SN)
p = binom_sf(40, 41)
row("Sexual implication, rule 3", "2026-11-16", "model orders a person's two photos correctly more often than chance (implication)", 41,
    "one-sided binomial test vs 50%, p < 0.05, over test people whose two photos were rated differently", "pass",
    (p, "rule 4: exact one-sided binomial P(X >= 40 | 41, 0.5); protocol reports only p < 1e-10"), "40/41 pairs")
row("Sexual attractiveness, rule 1", "2026-11-16", "photo model predicts sexual-attractiveness ratings", 58,
    "Spearman >= 0.50 and lower end of 95% CI >= 0.30 (test people, first showing)", "fail",
    ci(0.488, 0.335, 0.624, 0.30, "v = 0.30 is the value the rule's CI must clear"), "0.488 [0.335, 0.624]", "0.624",
    notes=SN + "; failed on the 0.50 point threshold, the CI part was met")
row("Sexual attractiveness, rule 2", "2026-11-16", "photo model beats the stand-in exposure score (attractiveness)", 58,
    "95% CI of (model - stand-in) Spearman lies above 0", "pass", ci(0.173, 0.014, 0.340), "+0.173 (0.488 vs 0.316)", notes=SN)
row("Sexual attractiveness, rule 3", "2026-11-16", "model orders a person's two photos correctly more often than chance (attractiveness)", 40,
    "one-sided binomial test vs 50%, p < 0.05", "pass",
    rep("0.0003", "reported one-sided binomial p for 31/40 (exact 0.0003398)"), "31/40 pairs")
SN2 = "41 fresh people (122 photos; bootstrap over people)"
row("Sexual attractiveness round 2, rule 1", "2026-11-16", "appearance + photo model predicts sexual attractiveness on fresh people", 41,
    "Spearman >= 0.50 and lower end of 95% CI >= 0.30 (fresh people, first showings)", "pass",
    ci(0.708, 0.568, 0.812, 0.30, "v = 0.30 is the value the rule's CI must clear"), "0.708 [0.568, 0.812]", notes=SN2)
row("Sexual attractiveness round 2, rule 2", "2026-11-16", "appearance + photo model beats the appearance rating alone", 41,
    "95% CI of (model - appearance rating) Spearman lies above 0", "fail", ci(0.056, -0.024, 0.145), "+0.056 (0.708 vs 0.652)", "0.145", notes=SN2)
row("Sexual attractiveness round 2, rule 3", "2026-11-16", "model orders one person's photos correctly (people right vs wrong)", 25,
    "one-sided sign test over people (right vs wrong, ties left out), p < 0.05", "pass",
    rep("0.002", "reported one-sided sign-test p for 20 right / 5 wrong (exact 0.002039)"), "20 right / 5 wrong")

# ---------------- 2026-11-17 ----------------
row("Finding new people: rule (1)", "2026-11-17", "model's top 20 rated above a random 20", 40,
    "model top 20 above the random 20, one-sided Mann-Whitney p < 0.05", "pass",
    rep("0.00005", "reported one-sided Mann-Whitney p"), "mean 5.95 vs 5.00",
    notes="blind batch, arms frozen (SHA-256) before rating; one-arm-only people p = 0.0003 (reported)")
row("Finding new people: rule (2), amended", "2026-11-17", "model's top 20 rated above Instagram's similar-accounts top 20", 40,
    "model top 20 above Instagram's similar-accounts-ranking top 20 of the same 168 people, one-sided Mann-Whitney p < 0.05", "pass",
    rep("0.0054", "reported one-sided Mann-Whitney p"), "mean 5.95 vs 5.40",
    notes="rule amended before it ran (original arm, Instagram's 'Suggested for you', had 0 eligible < 10, so not run); 3 people in both arms; one-arm-only p = 0.0033 (reported)")

# ---------------- 2026-11-18 ----------------
row("Round 2 recommendations: rule (A)", "2026-11-18", "more of the 17 picks rated 8+ than the 1.5% base rate", 17,
    "one-sided binomial vs 4/275 (1.5%), p < 0.05 (2 or more of 17)", "pass",
    rep("0.0001", "reported one-sided binomial p for 4/17 vs 4/275 (exact 9.154e-05)"), "4/17 at 8+",
    notes="rated 2026-11-19; after rating, 2 picks found to be same person as earlier accounts (without them 3/15, p = 0.0013); anchors moved +0.8, so 0 of 15 new people reach 8 if adjusted (plan adjusted only for a drop)")
p = binom_sf(15, 17, 40 / 275)
row("Round 2 recommendations: rule (B)", "2026-11-18", "more of the 17 picks rated 7+ than the 14.5% base rate", 17,
    "one-sided binomial vs 40/275 (14.5%), p < 0.05 (6 or more of 17)", "pass",
    (p, "rule 4: exact one-sided binomial P(X >= 15 | 17, 40/275); protocol reports only p < 1e-10"), "15/17 at 7+",
    notes="rated 2026-11-19; with the +0.8 anchor shift removed, 4/17 at 7+ (p = 0.23, reported)")
row("Bottleneck check 1: photo-level rho = 0", "2026-11-18", "per-person-average loss (rho = 0) orders a person's photos better", 3,
    "photo scores switch to rho = 0 if (a) photo-pair agreement is higher, one-sided p < 0.05 on discordant pairs, and (b) person-level CV is at most 0.01 below rho = 1",
    "fail", rep("0.125", "reported exact one-sided p on 3 discordant pairs (3/3 to rho = 0)"),
    "28/40 vs 25/40 (3 discordant, all to rho = 0); CV -0.020", notes="40 answered pairs reused from the photo-pairs study; (b) also failed")
for rho, cv in [("0.5", 0.675), ("0.25", 0.674), ("0", 0.656)]:
    row(f"Bottleneck check 1: person scores, rho = {rho}", "2026-11-18", f"rho = {rho} beats rho = 1 in person-level CV by >= 0.02", 305,
        "person scores change only if some rho beats rho = 1 by +0.02 CV", "fail", one(CV5.split(': ',1)[1]), f"{cv - 0.676:+.3f} ({cv} vs 0.676)")
for name, g in [("S1 bank only", "-0.089"), ("S2 codes + bank", "-0.037")]:
    row(f"Bottleneck check 2: {name}", "2026-11-18", f"{name} (personal weights over crowd scorers) beats the few-rating baseline", 20,
        f"adopt if {FEW}", "fail", sign(3, 20), f"{g} mean gain, 3/20")
for name, g in [("PE-Core-L14", "-0.003"), ("SigLIP 2", "-0.005"), ("Sapiens 0.6B", "-0.005")]:
    row(f"Bottleneck check 3 (A) full model: {name}", "2026-11-18", f"adding {name} codes raises full-model CV by >= 0.02", 305,
        "adopt if >= +0.02 over the current full model on the same folds", "fail", one(CV5.split(': ',1)[1]), f"{g} (vs 0.676)")
for name, g, w in [("PE-Core-L14", "-0.025", 1), ("SigLIP 2", "-0.015", 6), ("Sapiens 0.6B", "-0.145", 1)]:
    row(f"Bottleneck check 3 (B) few ratings: {name}", "2026-11-18", f"{name} codes beat L-14 in the few-rating model", 20,
        f"adopt if {FEW}", "fail", sign(w, 20), f"{g} mean gain, {w}/20")

# ---------------- 2026-11-19 ----------------
row("Photo sets: P1", "2026-11-19", "adopted model scores the most-liked photo above the least-liked", 80,
    "one-sided binomial vs 50%, p < 0.05 (48 or more of 80)", "pass",
    rep("0.0092", "reported one-sided binomial p for 51/80 (exact 0.009158)"), "51/80 (63.8%)",
    notes="new people outside the pool; predictions frozen (SHA-256) before rating; some sets forced picks")
row("Photo sets: P2", "2026-11-19", "rho = 0 beats rho = 1 on people where they disagree (and passes P1)", 5,
    "one-sided sign test p < 0.05 among people where the two disagree, and rho = 0 passes P1", "fail",
    rep("0.97", "reported one-sided sign-test p for 1 of 5 (exact 0.9688)"), "1/5 right for rho = 0",
    notes="rho = 0 alone passes P1 (48/80, p = 0.046); second chance for bottleneck check 1")

fields = ["idx", "section", "date", "claim", "n", "rule", "outcome", "p_one_sided", "p_source", "effect", "effect_upper95", "notes"]
with open(OUT, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=fields, quoting=csv.QUOTE_MINIMAL)
    w.writeheader()
    for i, r in enumerate(R, 1):
        r["idx"] = i
        w.writerow(r)
print(len(R), "rows written to", OUT)
