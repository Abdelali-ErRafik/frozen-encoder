# Stage 3: learning from long clips, and from more speakers

**Status: written 2026-11-22, before any Stage 3 result exists.** The success rule in section 5 is fixed
now so it cannot be bent afterwards. It is the same rule that `scripts/aggregate_stage3.py` applies.

---

## 1. Why a Stage 3

Stage 2 tested the gated archive and the answer is **not supported**
([`results/stage2/STAGE2_RESULTS.md`](../../results/stage2/STAGE2_RESULTS.md)): the gate switched the archive
off, and the model with no archive was the best one. Our best model so far is **mixed 1-3 s clips, no archive**:

| EER % | 3 s | 2 s | 1 s |
|---|---:|---:|---:|
| `mixed_novam` (the control) | 2.15 | 3.05 | 7.85 |

Then we tried something free. We averaged the scores of models we had already trained
([`results/fusion/FUSION_RESULTS.md`](../../results/fusion/FUSION_RESULTS.md), section 14 of the
[review](../report/PHASE_A_REVIEW.md)). The average of the three mixed-length models gives
**1.78 / 2.22 / 5.97 %**, and every interval excludes zero. A quarter of the 1 s error disappears just by
averaging. So **much of a single model's error is random variation between training runs**, not something the
data cannot teach. That is the kind of error that other methods can reduce *inside one model*.

Stage 3 goes after it with two ideas that have worked on small training sets in the literature.

## 2. The two ideas

**1. Long-to-short consistency** (`CONSISTENCY`). A short clip carries less of the speaker, so its embedding is
noisier. While training, the same network also embeds the **whole 3 s clip** that the short window was cut
from (no gradient: this is the teacher), and the short embedding is pulled towards it:

    loss = AAM(short clip)  +  CONSISTENCY x (1 - cosine(short embedding, long embedding))

It costs nothing at test time. Batches that are already 3 s have no shorter view and train as usual. The weight
is ramped in over the first epoch. We use `CONSISTENCY = 5.0`; that number is a starting guess, not a tuned value.

Evidence it helps, from other datasets: Jung et al. 2019 trained a student on short crops to match a teacher on
long crops of the same utterance (cosine plus KL) and went from 12.08 % to 10.08 % EER at 2.05 s on VoxCeleb1
([paper](https://arxiv.org/pdf/1810.10884)). A 2024 multi-level distillation paper reports 3.59 % to 3.02 % (-16 %
relative) with about 1,200 training speakers ([paper](https://arxiv.org/html/2409.09389)).
**Difference from those papers:** their teacher is a separate, fully trained network. Ours is the same network, still
learning, so the teacher is weaker. That is a real risk.

**2. Speed perturbation** (`SPEED_PERTURB`). Every training clip is randomly played at 0.9x, 1.0x or 1.1x speed,
and the 0.9x and 1.1x versions count as **new speakers**: 211 speakers become 633 classes. The paper's baseline
and a 2025 WavLM short-segment paper both use it ([paper](https://arxiv.org/html/2509.19721v1)), and a study of
limited-data training argues that the number of speakers matters most
([paper](https://arxiv.org/pdf/2203.14688)). We found no clean published ablation of its size on its own.
Our training uses **no augmentation at all** today.

## 3. The four runs

All four use the best model so far (mixed clips, no archive) and the same exam. **Abdelali runs all four**: the
notebooks are in `notebooks/stage3/abdelali/`, and the teammates are working on their own contributions. To spread
the runs over the team again, change the first column of `ASSIGNMENTS` in
`scripts/build/build_stage3_notebooks.py` and rebuild.

| Start together | Notebook (in `notebooks/stage3/abdelali/`) | What it is | Time (T4) | Result file (goes in `results/stage3/`) |
|---:|---|---|---|---|
| 1 | `stage3_mixed_novam_seed4321.ipynb` | **the control again**, training seed 4321 | about 2 h | `results_mixed_novam_seed4321.json` |
| 1 | `stage3_mixed_novam_dist_sp.ipynb` | both ideas together (the package) | about 3 h | `results_mixed_novam_dist_sp.json` |
| 2 | `stage3_mixed_novam_dist.ipynb` | consistency only | about 3 h | `results_mixed_novam_dist.json` |
| 2 | `stage3_mixed_novam_sp.ipynb` | speed perturbation only | about 2 h | `results_mixed_novam_sp.json` |

**The control again is not optional.** It is the Stage 2 control retrained with another seed on the same exam.
The gap between it and the first control is how much **luck alone** moves a number. A new recipe only counts if it
beats **both** controls. The speaker split and the 8,000 test trials always use `SEED = 1234`; only the weights and
the batch order change with `TRAIN_SEED`.

**Order.** Start the two notebooks marked 1 together, and the two marked 2 when they finish. The first two are the
minimum that answers the question (is the package better than the control, and how much does luck move a number?);
the last two explain the answer. I could not confirm how many GPU sessions Kaggle lets one account run at once, so
if a third does not start, wait for a free slot.

**Time.** About **2 hours** for the speed-only run and the control again (the same as the Stage 2 control, 103
minutes of training), and about **3 hours** for the two runs with consistency, on a Kaggle T4: **about 10 GPU hours
in total**. Kaggle's weekly GPU quota is commonly about 30 hours but can vary, so check your quota page first.
Abdelali's Phase A rerun (run 5, about 2.5 hours) comes on top of this. The consistency runs add one forward pass of
the 3 s clip to two thirds of the batches. I timed it on CPU with the real WavLM: a mixed-length training step is
about 1.56 times slower with the teacher (the GPU ratio should be a bit smaller, because data loading does not scale
with it, so 3 hours is a safe figure).

**If GPU time is short**, run only the two marked 1. If the package wins, the other two explain why.

## 4. How to run

1. Use the notebooks in `notebooks/stage3/abdelali/`. Do not edit anything in them.
2. Kaggle: GPU **T4**, Internet **On**, attach `bacnguyenne/librispeech-train-clean-100`.
3. Click **Save Version, Save & Run All (Commit)**. Plain Run All loses the results file when the page closes.
4. Check the two fingerprints printed early: `5d7e7a109892` and `d3cf7dfe856e`.
5. Watch the epoch lines. A consistency run also prints `cons 0.xxx`, the average distance between the short and
   the long embedding. It should go **down** over the epochs.
6. When it finishes, download `results_<run name>.json` from the version's **Output** tab and put it in
   `Implementation/results/stage3/`.
7. Then, from `Implementation/`: `python scripts/aggregate_stage3.py results/stage3`.

## 5. The success rule (fixed now)

The Stage 2 control (`results/stage2/results_mixed_novam.json`) is control 1; the rerun is control 2. For a recipe
V and each control C, at each test length, a paired bootstrap over the test trials gives the difference
EER(V) - EER(C) with a 95 % interval.

- **V wins at 1 s against C**: the whole interval is below zero **and** V is at least **0.5 points** better.
- **V loses at a length against C**: the whole interval is above zero.

| Verdict | Rule |
|---|---|
| **SUPPORTED** | V wins at 1 s against **both** controls, and loses nowhere (any length, either control) |
| **NOT SUPPORTED** | V loses somewhere, against either control |
| **INCONCLUSIVE** | anything else |
| **PENDING** | the control rerun is missing, so SUPPORTED cannot be declared yet |

Three recipes are tried. If only one is SUPPORTED, and only just, repeat it with another training seed before
believing it: with three tries, one lucky pass is possible.

The intervals cover the finite sample of test trials. They do **not** cover training luck (the two controls
measure it for the control recipe only) or which speakers were held out.

## 6. The honest odds

These are my judgment, not computed numbers. The 1 s noise (interval half-width) is about 0.65 points, so
only a gain of roughly 0.7 points or more shows up as significant. The two papers above reported about -16 %
relative, which would be about -1.2 points for us.

- About **50 to 60 %** that at least one of the three recipes is SUPPORTED.
- About **30 to 40 %** for any one recipe.
- About **90 %** that nothing gets significantly worse.

Why it might fail: the teacher is the same, still-learning network; `CONSISTENCY = 5` is a guess; speed
perturbation changes the pitch that a speaker model may use; and we have 211 speakers, not thousands.
**If nothing is SUPPORTED, that is a result too** (a clean negative on a problem the paper's authors name), and the
fallback is already in hand: averaging models (section 14 of the review) gives a significant improvement without
any new training.

## 7. Files

| File | What |
|---|---|
| `scripts/build/build_stage3_notebooks.py` | builds the Stage 3 master and the four copies from the Grid master |
| `notebooks/VAM_ECAPA_Stage3_Kaggle.ipynb` | the Stage 3 master notebook |
| `notebooks/stage3/<person>/*.ipynb` | the four ready-to-run copies |
| `scripts/aggregate_stage3.py` | applies the rule above, writes `STAGE3_RESULTS.md`, `stage3_summary.json`, `stage3_results.png` |
| `tests/smoke_test_stage3.py` | runs the real notebook cells on CPU, proves the new notebook with every option off reproduces the Stage 2 control exactly, and tests the aggregator and the rule |
| `scripts/fuse_scores.py` | the model-averaging test (`results/fusion/`) |

What the smoke test cannot catch: anything that happens only on a real GPU or with the real dataset. The first
epoch on Kaggle is the test for that, and the notebook prints enough to tell (`cons` should fall; `classes: 633`
for the speed-perturbation runs).

---

## 8. Results so far

**2026-11-23, the control again (`results_mixed_novam_seed4321.json`) is back and valid** (same exam, 12 epochs,
0 skipped batches, T4, 101 minutes). Output of `python scripts/aggregate_stage3.py results/stage3`:

| EER % | 1 s | 2 s | 3 s |
|---|---:|---:|---:|
| control (Stage 2, seed 1234) | 7.85 | 3.05 | 2.15 |
| control again (seed 4321) | 7.51 | 2.65 | 1.92 |
| difference from the seed alone | -0.34 [-0.93, +0.38] | -0.40 [-0.84, +0.00] | -0.22 [-0.53, +0.13] |

- **Luck moved a single run by 0.2 to 0.4 points.** None of the three differences is significant on its own.
- **The bar is now the better control:** a recipe needs about 7.0 or lower at 1 s (at least 0.5 points under 7.51, with
  its interval below zero against both controls).
- **Averaging the two seeds** gives 1.65 / 2.22 / 6.20 % at 3 / 2 / 1 s (every interval excludes zero), so most of the
  gain from averaging models is training randomness. That is the headroom Stage 3 is trying to capture inside one model
  ([`results/fusion_seeds/FUSION_RESULTS.md`](../../results/fusion_seeds/FUSION_RESULTS.md)).

The three recipes are reported below.

**2026-11-25, all four runs are back. Verdict from `aggregate_stage3.py`: no recipe is SUPPORTED.**

| EER % | 1 s | 2 s | 3 s | verdict |
|---|---:|---:|---:|---|
| control (seed 1234) | 7.85 | 3.05 | 2.15 | |
| control again (seed 4321) | 7.51 | 2.65 | 1.92 | |
| consistency only | 10.11 | 4.61 | 3.21 | **NOT SUPPORTED** (worse than both controls at every length) |
| speed perturbation only | 7.44 | 3.15 | 2.41 | **NOT SUPPORTED** (worse than the better control at 2 s and 3 s, no 1 s gain) |
| consistency + speed perturbation | 7.64 | 2.45 | 1.70 | **INCONCLUSIVE** (no 1 s gain; best at 2 s and 3 s, not significant against the better control) |

The 1 s target was about 7.0 or lower; nothing came close. The odds in section 6 (50 to 60 % that at least one recipe is
supported) did not come true. The full analysis, including a correction of my first explanation of why consistency alone
hurts (the embeddings did not collapse; the score spread widened and d' fell from 3.04 to 2.68), is in section 15 of
[`PHASE_A_REVIEW.md`](../report/PHASE_A_REVIEW.md). Both recipes with speed perturbation were still improving at epoch 12
(final training accuracy 0.89 against 0.97), so a longer run is untested.
