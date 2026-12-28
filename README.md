# Taste from few ratings

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24447447.svg)](https://doi.org/10.5281/zenodo.24447447)

**Learn one person's taste in other people's appearance from about 40 ratings, using open image models.**

Standard facial-beauty prediction learns a *crowd's average* score for a cropped studio face.
This project learns *one rater's* 0–10 judgement of whole people from ordinary photos, starts
from a crowd model so that a few ratings already work, and tests every step with a decision rule
written before the test ran. Photos, ratings and the people in them never leave the rater's
machines; this repository holds only code, the protocol and aggregate results.

![Poster](poster/poster.png)

[Poster (PDF)](poster/poster.pdf) · [Protocol: every rule and result](docs/PROTOCOL.md) · [All experiments](docs/EXPERIMENTS.md) · [Addendum: sexual implication and attractiveness, per photo](docs/ADDENDUM-sexual-attractiveness.md)

## Results (one rater, 407 rated people)

| Ratings from the rater | Agreement with their held-back ratings (Spearman) |
| --- | --- |
| 0 (crowd face model only) | 0.39 |
| 10 | 0.46 |
| 20 | 0.48 (live check: 0.46) |
| 40 | 0.55 (live check: 0.54) |
| ~300, full model, cross-validated | 0.68 (held-out accounts, previous version: 0.72) |
| Held-out test set, 99 people, scored once | 0.668 |
| The rater against their own repeat ratings, same session | 0.87 |
| The rater against their own ratings a week later | 0.69 (all 40 within 1 point) |

The 0–40 rows are means over 20 random splits; the live checks are the rater re-rating the
chosen people in the browser. Forty ratings (about four minutes) is the sweet spot: each rating
up to 40 adds about the same, after that each adds a quarter as much.

**Does the latent space miss something?** The rater agrees with their own repeats at 0.87, so about half of
what is predictable is still missed (within one session; a week apart the rater agrees with themself at 0.69,
and the model reaches 80% of that lower ceiling). Five probes found no visual cause: best-photo aggregation, style, several
"types", and face and body measurements on the errors all came out no better. People the rater follows are
predicted worse (0.43 vs 0.58), a hint that outside knowledge enters the ratings (not significant).

**Which photo of a person?** Trained only on ratings of whole people, the model can still tell a person's
photos apart. In a frozen-prediction test the rater picked the model's best over its worst photo of the same
person in 21 of 27 pairs (78%); across all pairs, including near-ties, 62% (not significant by the rule).
In a second test on 80 new people, 4 photos each, the rater picked the photo they liked most and least; the
model scored the most-liked above the least-liked for 51 (64%, p = 0.009, passes its rule). When 8 sets came
back, the rater repeated their most-liked pick 5 times and least-liked 6 times, so the ceiling is well below 100%.

**Newer models, a better loss, other people's scorers.** Three checks from a review of the bottlenecks, with no
new ratings: codes from Perception Encoder, SigLIP 2 and Sapiens; training on per-person averages; and personal
weights over a bank of crowd scorers. None improved the full model or the few-rating curve. A learning curve agrees
that the image codes are not yet the limit: trained on 25, 100 and 285 people the model reaches 0.41, 0.62 and 0.72 on
held-out people, and the last doubling still adds +0.06 [0.04, 0.08], so more ratings would still help.

**A platform's suggestions against the rater.** Candidates came from Instagram's "similar accounts" lists of the
rater's follows. Over all 168 scored candidates of the first round (estimated from a blind batch with a random arm),
Instagram's similar-accounts ranking runs against the rater's taste (Spearman -0.31 [-0.51, -0.05]) while the model
tracks it (0.55); a model of whom the rater follows and a crowd beauty model sit between (0.29 each on strangers).
Instagram's ranking favours accounts with more followers. In a replication of two blind batches a week apart,
frozen in advance (45 random strangers each): model 0.62 and 0.50, Instagram 0.10 and 0.07. Read across all 145
tests of the record, "the model ranks the rater's taste better than Instagram's similar-accounts ranking" is
established; the model's own top picks are not shown to beat Instagram's.

**Groups the rater rarely rated.** On 160 research portraits rated afterwards (predictions frozen
before rating), the face model ranked men at about 0.41 and Black people at about 0.26, against
0.64 on the rater's own photo pool. Public crowd models did not close that gap, and nor did
portrait ratings added as training data (details in the poster and [the protocol](docs/PROTOCOL.md)).

## What is new

1. **One person's taste, for whole people, from ordinary photos**, not a crowd's score for a
   studio face. The crowd is only the starting point.
2. **Appearance separated from everything else, and tested.** Each photo is reduced to its
   owner (found without labels as the face that recurs across the photos), cut out on grey with
   clothing greyed. Control models show the taste is not scenery (0.34 vs 0.67), clothing (0.27)
   or photo style; photo conditions move a person's score by 1.5% of its variation.
3. **Useful from about 20–40 ratings, chosen before any rating exists.** Kernel herding in the
   image models' latent space picks whom to rate first; a crowd model on face-recognition codes
   (which ignore lighting and make-up) carries over from studio faces to everyday photos.
4. **Private by design.** The onboarding page fits the model inside the browser from a
   similarity matrix; ratings never leave the device. No social-media metadata is used. (The browser
   extension also learns a per-account effect, inside the browser.)
5. **Pre-registered, with the negative results kept**: around fifty tests, most of which did not
   pass their rule, are listed with their numbers.

## How it works

```
photos/<person>/*.jpg
   │  owner_cutouts.py   face that recurs across a person's photos → that person, cut out on grey,
   │                     clothing greyed (Mask R-CNN, SegFormer clothes parser, YuNet + SFace)
   ▼
cut/<person>/*_{nocloth,face}.jpg
   │  features.py, embed_more.py   OpenCLIP ViT-L-14 and SigLIP codes of each cut-out and face
   ▼
features.npz ──► taste_onboard.py   crowd score (SCUT-FBP5500 ridge on CLIP + SFace face codes)
             │                      + kernel-herding picks + ridge on n ratings, blended n/(n+20)
             └─► taste_full.py      once many ratings exist: photo-level ridge on all codes
```

## Use it

You need a GPU (one per job; written as Slurm jobs, any GPU machine works) and Python 3.9+.

```bash
git clone https://github.com/yuanrui3/taste-from-few-ratings code
python3 -m venv venv && venv/bin/pip install -r code/requirements.txt
```

Work from the folder that holds `code/` (the scripts expect `code/taste`, `code/idscore`, and
data folders next to `code/`):

| Step | Command | Output |
| --- | --- | --- |
| 1. Photos | your own folders: `photos/<person>/*.jpg`, at least 4 photos per person | |
| 2. Cut out each person | `sbatch code/taste/gpu_job.sh code/taste/owner_cutouts.py --photos photos --out cut --models models` | `cut/` |
| 3. Embed | `… features.py --cut cut --out features.npz --models models`, then `… embed_more.py --root .` | `features*.npz` |
| 4. Split and rating order | `venv/bin/python code/taste/freeze_split.py cut/owners.json - split` | `split/` |
| 5. Rate | `pack_rating.py cut split site`, then `rate_server.py site` and open the page | `site/ratings.jsonl` |
| 6. Ratings file | `ratings_effective.py site/ratings.jsonl split` | `split/ratings_effective.json` |
| 7. Crowd model | download SCUT-FBP5500 from its authors to `datasets/scut/scut.zip`, then `scut_prep.py .` and `experiments/sface_crowd.py` | `datasets/scut/*.npz` |
| 8a. New rater, 40 ratings | `taste_onboard.py probes --n 40`, then `export site/onboard_data.json` and serve `onboard.html` | ranking in the browser |
| 8b. Many ratings | `train_eval.py --stage cv` (decide), `--stage test` (once), `taste_full.py` | `results/` |

Run every `--prefetch` step (model downloads) where there is internet before submitting GPU
jobs; compute nodes often have none. `gpu_job.sh` takes your allocation and partition from
`sbatch -A … -p …`.

## In your own feed: a browser extension

[`taste/extension/`](taste/extension) puts a light version of the model under each post on instagram.com (Chrome on a
computer, not the phone app). It shows a guess, takes your 0–10 rating **of the post**, not of the person, and learns
after every rating. The highest fifth of recent guesses get coloured edges. Everything runs inside the browser: no
server, no API, and no ratings or pictures leave the computer.

| What was measured | Result |
| --- | --- |
| Starting guess on new people (one image model, whole picture) | 0.515 (full model: 0.68) |
| On 380 photos rated one by one: starting guess alone → after 160 ratings | 0.354 → 0.427 |
| Adults' photos wrongly held back by the under-18 check | 16% |
| Photos described as teens / children that the check catches (COCO) | 94% / 99.9% |

**How well it does on real posts is not known yet.** One post in three hides its guess until you rate it, and the popup
reports accuracy on those after 100 ratings. Videos are judged from up to 8 frames; captions and sound are ignored.

Two switches in the popup fold posts down to a one-line bar with a Show button: **Only show posts guessed at least N**
(untested until that accuracy check is in: one post in ten stays open at random, guess hidden, so the check keeps a
random sample) and **Fold ads** (posts labelled "Ad" or "Sponsored"). Instagram still loads every post; the extension
only hides what is already on the page. "Save a copy" in the popup exports your ratings, and
`experiments/feed_read.py ROOT FILE` reads them.
After reloading the extension in `chrome://extensions`, reload any Instagram tab that was open: Chrome leaves the
old page script there, and its bars then say "Reload this page".

The repository holds the code only. The weights come from your own ratings, so build them first (steps 1–6 above):

1. `sbatch … code/taste/gpu_job.sh code/taste/experiments/feed_light.py all .`, then copy `clip_l14_fp16.onnx` (about
   600 MB) and `taste.json` from `results/feed_ext/` to `taste/extension/assets/`.
2. Better under-18 check (recommended): put the COCO 2017 zip files (train, val, annotations) in a folder, run
   `experiments/feed_screen.py . <that folder>` the same way, and copy `screen.json` to `assets/` too. Without it the
   extension falls back to a simpler check that held back 29% of adults' photos.
3. From the npm package `onnxruntime-web` (1.22), copy `ort.webgpu.min.mjs`, `ort-wasm-simd-threaded.jsep.mjs` and
   `ort-wasm-simd-threaded.jsep.wasm` from `dist/` to `taste/extension/vendor/`.
4. In `chrome://extensions`, turn on Developer mode, choose "Load unpacked" and pick `taste/extension`.

It reads only posts you scroll to (and about one ahead; with the threshold switch on, pictures already loaded up to
2.5 window heights ahead), and never scrolls, clicks, likes, follows or opens pages for
you. Instagram restricts automated use of its site, so using it is your own decision and risk. Not affiliated with
Instagram or Meta. Keep `assets/taste.json` private: it is a model of your taste.

## Use it responsibly

- **Only photos you may use, of people who would not object.** The first study used public
  profiles and kept everything private; that is the minimum. Better: people who agreed.
- **Never publish rankings, scores or pictures of real people**, and never use the scores to
  make decisions about anyone (hiring, admission, moderation, matching without consent).
- **It learns one person's taste, including its biases.** A rater who rarely saw a group will be
  modelled poorly for that group (measured above). It is not a measure of anyone's worth.
- **Never score minors.** The extension holds back posts that may show someone under 18. The check is not perfect
  (it missed about 1 in 17 photos described as teens), so do not loosen it or lean on it alone.
- Keep data folders outside the repository (`.gitignore` excludes the usual ones).

## Models and data

Open models: OpenCLIP ViT-L-14 / ViT-H-14 (MIT), SigLIP SO400M-384 (Apache-2.0), DINOv2-L
(Apache-2.0), OpenCV YuNet and SFace (Apache-2.0), torchvision Mask R-CNN and Keypoint R-CNN
(BSD), SegFormer clothes parser (`mattmdjaga/segformer_b2_clothes`). Optional: InsightFace
`buffalo_l` (ArcFace, non-commercial research only).
Datasets are not included; get them from their authors: SCUT-FBP5500 (non-commercial research),
MEBeauty (research only; used for the group tests).

## Repository layout

```
taste/                pipeline scripts, rating and onboarding pages (rate.html, onboard.html)
taste/experiments/    one-off studies; each has a section in docs/PROTOCOL.md
taste/extension/      Chrome extension: guesses, highlights and 0–10 ratings on feed posts
idscore/              face detection / recognition and clothes-parsing helpers used by the pipeline
docs/PROTOCOL.md      lab notebook: rules written before each test, then the result
docs/EXPERIMENTS.md   every experiment, its question and its outcome
docs/ADDENDUM-*.md    addendum: per-photo sexual implication and sexual attractiveness
poster/               the poster (PDF, PNG and HTML source)
```

## Cite and license

See [`CITATION.cff`](CITATION.cff). Code under the [MIT License](LICENSE); the datasets and models keep their own licenses.
