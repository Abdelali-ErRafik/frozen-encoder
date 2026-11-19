# Phase A and Stage 2 review: the runs that came back

**Status: 2026-11-19.** Phase A: five of six runs are complete (runs 2 to 6), run 1 is only a mid-training
snapshot. Stage 2: all three models are back. Everything is an executed notebook. The result files
(`results_*.json`) are **not** in the repo, so there are no confidence intervals yet. Treat every difference
below as a first look, not a finding.

The plan is [`GRID_PLAN.md`](../plan/GRID_PLAN.md). The charts are made by
[`figures/phase_a/make_figures.py`](figures/phase_a/make_figures.py), which reads every number from the
returned notebooks (the one exception is run 1, see section 1).

---

## In one minute

1. **Nine runs are back, one of them incomplete.** Run 4 (2 s, no archive) is now back and complete. Run 1's
   notebook is still the snapshot saved in the middle of training. All three Stage 2 notebooks are complete.
2. **A file is misnamed.** `abdellah/result/novam/run1_train1s_vam.ipynb` is **run 2** (1 s, no archive), not
   run 1. Its config cell, its output and its hash all match the file that was called
   `notebook58b996fb20.ipynb` yesterday.
3. **It was a fair test.** All nine runs print the same two fingerprints, ran on a Tesla T4, trained for 12
   epochs, and skipped no batches (run 1 cannot be confirmed). Eight of nine notebooks are cell-for-cell
   identical to their presets. Ahmed's run 3 has an edited data step.
4. **Error rises as the test clip gets shorter, in every run.** At 3 s the EER is 2.15 to 3.39 %. At 1 s it is
   7.74 to 11.51 %.
5. **Training on short clips matters far more than the archive.** Of the 1 s error drop from run 6 to run 1
   (3.46 points), 3.20 come from retraining and 0.26 from the archive. The 2 s recipe gives the same picture
   (1.25 and 0.20).
6. **The archive's effect is small and its sign is not stable.** Across four recipe pairs and three test
   lengths, 8 of 12 differences say the archive hurts and 4 say it helps. All but one are 0.31 points or less.
   With no confidence intervals we cannot say whether any of them is real.
7. **Our gated archive did not beat the model with no archive at any test length** (+0.45, +0.18, +0.20 points
   at 3, 2 and 1 s). The gate closed itself: its average value is about 0.014, not the 0.5 it started at, and
   it is no higher at 1 s than at 3 s. The pre-registered check needs the JSON files to be called, but
   "supported" is already out of reach.
8. **The simplest model did best.** Mixed-length training with no archive has the lowest EER at 3 s and 2 s of
   all nine models (2.15 and 3.05 %), and 7.85 % at 1 s.
9. **A correction to my last version:** I wrote that the archive's sign does not change with test length
   inside a pair. Run 4 shows an exception (section 5).

---

## Words used

| Word | Meaning |
|---|---|
| **EER** | Equal error rate: the share of wrong decisions when the system is tuned to wrongly accept and wrongly reject equally often. **Lower is better.** |
| **points** | Percentage points of EER. Going from 3.15 % to 2.91 % is −0.24 points. |
| **minDCF** | A second error score that counts missed matches and false alarms with different costs (P_target 0.05). Lower is better. |
| **archive** | The paper's Vector Archive: a learned bank of reference vectors that the model consults. "Archive on" is the paper's model, "archive off" is the same model without it, trained separately. |
| **recipe** | How a model was trained: clip length (1, 2 or 3 s) and archive on or off. |
| **mixed training** | Stage 2 recipe: every batch is 1, 2 or 3 s clips, chosen at random. |
| **gate** | Our Stage 2 idea: a number between 0 and 1, computed from the clip, that scales how much the archive adds. 1 = the paper's full archive, 0 = archive off. |
| **dial** | A test-time knob that scales how much the archive adds, on a model trained with it. 0 = switched off, 1 = the paper's setting, 1.5 = 50 % stronger. No retraining. |
| **fingerprint** | A short code of the speaker split or the trial list. Same code means the runs took the same exam. |

---

## 1. What came back

| Run | Who | What it is | File | Complete? | Edited? | Problem |
|---|---|---|---|---|---|---|
| 1 | Abdellah | train 1 s, archive | `abdellah/result/vam/notebook8defb122b5.ipynb` + 2 plots | ⚠️ saved in epoch 10 of 12 | no | The notebook has no results. The plots show the run finished, so its EERs are read off the bar chart. No JSON, minDCF, end-of-run summary or dial. |
| 2 | Abdellah | train 1 s, no archive | `abdellah/result/novam/run1_train1s_vam.ipynb` | ✅ | no | **misnamed** (it is run 2). No JSON. |
| 3 | Ahmed | train 2 s, archive | `ahmed/result/run3-train2s-vam.ipynb` | ✅ | ⚠️ data step | spent about 44 min on a 6 GB download that failed (section 2) |
| 4 | Ahmed | train 2 s, no archive | `ahmed/result/run4_train2s_novam.ipynb` | ✅ | no | new since the last version. The first copy of this file was the unrun preset; the one on disk now is executed. No JSON. |
| 5 | Abdelali | train 3 s, archive | `abdelali/result/run5-train3s-vam.ipynb` | ✅ | no | no JSON in the repo |
| 6 | Mohamed | train 3 s, no archive | `mohamed/result/run3-train2s-vam.ipynb` | ✅ | no | **misnamed** (it is run 6) |
| S2 | Abdellah | mixed, no archive (control) | `abdellah/result/novam/stage2-mixed-novam.ipynb` | ✅ | no | no JSON |
| S2 | Abdelali | mixed, archive (the paper) | `abdelali/result/stage2_mixed_vam.ipynb` | ✅ | no | no JSON |
| S2 | Mohamed | mixed, gated archive (ours) | `mohamed/result/stage2-mixed-gate.ipynb` | ✅ | no | no JSON |

The figure script identifies each notebook by the run name it prints itself (`RUN train2s_novam ...`), not
by its file name, so the misnamed files cannot send a number to the wrong run. None of the folders contains a
`results_*.json`, and `results/grid/` and `results/stage2/` hold only their READMEs.

---

## 2. Was it a fair test?

| Check | Result |
|---|---|
| Same exam (split `5d7e7a109892`, trials `d3cf7dfe856e`) | ✅ identical in all nine. Run 1's come from its setup cell, which ran before the snapshot was saved. |
| GPU | ✅ Tesla T4 in all nine |
| Epochs, seed, trials | ✅ 12 epochs, seed 1234, 8,000 trials in the config of all nine |
| Skipped batches | ✅ 0 in the eight complete runs. Run 1 cannot be confirmed: the summary that prints it never ran. |
| Notebook unedited | ✅ runs 1, 2, 4, 5, 6 and the three Stage 2 notebooks: all 28 cells identical to the preset. ⚠️ run 3: 27 of 28 cells identical, see below. |
| Right preset in each notebook | ✅ the config cell of each says what its run should be (for example run 4: `TRAIN_SECONDS = 2.0`, `USE_ARCHIVE = False`; Stage 2 gate: `GATE = True`). |

**What Ahmed changed in run 3.** He replaced the data-finding cell with three cells. They start a 6 GB
`wget` of LibriSpeech (43 min 45 s), try to unpack it into `/kaggle/input` (read-only, so it fails), and then
point to his own dataset `ahmedfoudi/librispeech`. The code after that is unchanged and his fingerprints match
the others, so the split and trials are the same. Two limits: the fingerprints compare **file lists**, not audio
bytes, and the 44 minutes were wasted session time. His run 4 notebook is unedited.

---

## 3. Results at a glance

![EER by test length for the six Phase A runs](figures/phase_a/fig1_eer_by_test_length.png)

| Run | Trained on | Archive | EER 3 s | EER 2 s | EER 1 s | minDCF 3 s | minDCF 2 s | minDCF 1 s | Training |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 s | on | 3.15 | 3.86 | 7.74 | n/a | n/a | n/a | n/a |
| 2 | 1 s | off | 3.39 | 4.17 | 8.00 | 0.1623 | 0.2075 | 0.4220 | 80 min |
| 3 | 2 s | on | 2.58 | 3.55 | 9.75 | 0.1377 | 0.2145 | 0.5020 | 100 min |
| 4 | 2 s | off | 2.40 | 3.33 | 9.95 | 0.1357 | 0.2165 | 0.4502 | 99 min |
| 5 | 3 s | on | 2.65 | 3.76 | 11.51 | 0.1457 | 0.2130 | 0.5590 | 132 min |
| 6 | 3 s | off | 2.41 | 3.70 | 11.20 | 0.1335 | 0.2030 | 0.4872 | 127 min |
| S2 control | mixed | off | **2.15** | **3.05** | **7.85** | 0.1307 | **0.1885** | 0.4175 | 103 min |
| S2 paper | mixed | on | 2.45 | 3.09 | 8.35 | **0.1170** | 0.2087 | 0.4685 | 100 min |
| S2 gated (ours) | mixed | on, gated | 2.60 | 3.23 | 8.05 | 0.1432 | 0.2060 | **0.4122** | 104 min |

Run 1's EERs are read off its bar chart (two decimals). Training time excludes evaluation; the dial in runs 3
and 5 took another 16 minutes each. Bold = best in that column among the complete runs (run 1's EERs
are excluded because they are read off a plot; its 7.74 at 1 s would be 0.11 lower than the bold value).

**What to take from it:** every curve rises towards short audio. At 3 s the models are close (2.15 to 3.39),
at 1 s they are far apart (7.74 to 11.51). The models trained on short or mixed clips are much better at 1 s,
and the mixed no-archive model is the best or level at every length.

---

## 4. The short-audio penalty

![1 s error divided by 3 s error, per run](figures/phase_a/fig6_short_audio_penalty.png)

| Run | Trained on | Archive | 1 s ÷ 3 s |
|---|---|---|---:|
| 1 | 1 s | on | 2.46× |
| 2 | 1 s | off | 2.36× |
| 3 | 2 s | on | 3.78× |
| 4 | 2 s | off | 4.15× |
| 5 | 3 s | on | 4.34× |
| 6 | 3 s | off | 4.65× |
| S2 control | mixed | off | 3.65× |
| S2 paper | mixed | on | 3.41× |
| S2 gated (ours) | mixed | on, gated | 3.10× |
| paper, VAM-ECAPA | | on | 2.62× |
| paper, baseline | | off | 7.70× |

The chart shows the six Phase A runs; the Stage 2 rows are table-only. Both 1 s-trained models, with and
without the archive, land near the paper's 2.6×. The ratio then grows with the training length (2 s: 3.8 to
4.2, 3 s: 4.3 to 4.7). The archive-on model has the lower ratio in the 2 s, 3 s and mixed recipes, and a
slightly higher one in the 1 s recipe (2.46 against 2.36). In our data the small penalty comes from
**training on short clips**, not from the archive.

---

## 5. Does the archive help?

![Archive effect, per recipe and test length](figures/phase_a/fig2_archive_effect_pairs.png)

The change in EER when the archive is added, with everything else the same (negative means the archive helps):

| Recipe | Pair | 3 s test | 2 s test | 1 s test |
|---|---|---:|---:|---:|
| trained on 1 s | run 1 minus run 2 | −0.24 | −0.31 | −0.26 |
| trained on 2 s | run 3 minus run 4 | +0.18 | +0.22 | −0.20 |
| trained on 3 s | run 5 minus run 6 | +0.24 | +0.06 | +0.31 |
| mixed (Stage 2) | S2 paper minus S2 control | +0.30 | +0.04 | +0.50 |

(The mixed row is in the table only; the chart shows the three Phase A pairs.)

What the table shows:

- **1 s test:** the archive helps when the model was trained on 1 s or 2 s clips (−0.26, −0.20) and hurts when
  it was trained on 3 s or mixed clips (+0.31, +0.50).
- **3 s test:** the archive helps only for the 1 s recipe (−0.24). In the other three it hurts by 0.18 to 0.30.
- **Inside a pair:** the sign is the same at all three test lengths for the 1 s and 3 s recipes. The 2 s recipe
  is the exception: it helps at 1 s (−0.20) and hurts at 2 s and 3 s (+0.22, +0.18). That is the pattern the
  plan's hypothesis assumed, but it shows in one pair out of four and at the size of the noise.
- **Counting:** 8 of the 12 differences say "hurts", 4 say "helps". Eleven of 12 are 0.31 points or less.

**How big is the noise?** (COMPUTED by simulation, [`make_figures.py`](figures/phase_a/make_figures.py).) If a
model's true EER were 2.5 %, measuring it on 4,000 same-speaker and 4,000 different-speaker trials would
scatter by about **0.17 points** from trial sampling alone. At 8 % it is about **0.30**, at 11.5 % about
**0.35**. These are lower bounds: they treat the trials as independent, but ours share 40 speakers. Comparing
two models on the same trials is less noisy than comparing two single numbers, and training luck is not in
these numbers at all (section 9 shows two identical-seed runs drifting apart). So this is not a confidence
interval. It only gives a sense of scale: **our differences (0.04 to 0.50) are mostly about the same size as
the noise.** The largest, +0.50 at 1 s in the mixed pair, is about 1.7 times the 0.30 scale at that error level
and still needs its interval.

---

## 6. Retraining or the archive?

![Share of the 1 s improvement from retraining and from the archive](figures/phase_a/fig3_where_the_gain_comes_from.png)

| | EER at 1 s test, step by step | From retraining | From the archive | Split |
|---|---|---:|---:|---|
| Paper (Table 3 rows 1, 3, 4) | 18.437 → 10.346 → 8.342 | 8.09 | 2.00 | 80 % / 20 % |
| This project, 1 s recipe (runs 6, 2, 1) | 11.20 → 8.00 → 7.74 | 3.20 | 0.26 | 92 % / 8 % |
| This project, 2 s recipe (runs 6, 4, 3) | 11.20 → 9.95 → 9.75 | 1.25 | 0.20 | 86 % / 14 % |

Same story as the paper: most of the gain is retraining on shorter clips. Cautions: the paper's row 1 also used
extra training stages that we skip, so its first step is not the same recipe as our run 6. Our archive shares
(0.26 and 0.20 points) are inside the noise estimate above. The two project rows share their starting point
(run 6) and the 1 s row uses run 1's plot-read value.

---

## 7. The test-time dial

![Dial: EER change versus archive strength, three models](figures/phase_a/fig4_archive_dial.png)

EER (%) at each archive strength, on the **same trained weights** (the dial changes only the test):

| Strength | Run 5 (3 s): 1 s | 2 s | 3 s | Run 3 (2 s): 1 s | 2 s | 3 s | Stage 2 paper (mixed): 1 s | 2 s | 3 s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 (off) | 12.04 | 4.09 | 2.74 | 9.81 | 3.46 | **2.09** | 8.55 | 3.11 | 2.50 |
| 0.25 | 11.94 | 4.01 | 2.75 | **9.77** | 3.45 | 2.22 | 8.47 | 2.99 | 2.48 |
| 0.5 | 11.98 | 3.95 | 2.72 | 9.80 | **3.40** | 2.29 | 8.40 | **2.94** | **2.40** |
| 0.75 | 11.78 | 3.90 | 2.71 | 9.82 | 3.45 | 2.38 | 8.40 | 3.02 | 2.44 |
| 1.0 (paper) | 11.54 | 3.75 | 2.69 | 9.80 | 3.55 | 2.54 | 8.41 | 3.09 | 2.50 |
| 1.5 | **11.40** | **3.74** | **2.52** | 10.26 | 3.67 | 2.72 | **8.35** | 3.33 | 2.60 |

- **Run 5:** more archive is better at every length. Switching it off costs +0.50 at 1 s and +0.05 at 3 s.
- **Run 3:** at 3 s, switching the archive off *helps* by 0.45 (2.54 → 2.09). At 1 s and 2 s the changes are 0.01 and 0.09.
- **Stage 2 paper model:** best strength is 1.5 at 1 s and 0.5 at 2 s and 3 s. Switching the archive off costs +0.14 at 1 s, +0.02 at 2 s and 0.00 at 3 s. This looks like run 5 with smaller numbers.
- The models do not agree, so there is no consistent pattern with clip length. The two that prefer a stronger archive at 1 s (run 5, Stage 2) are the 3 s and mixed models; run 3 prefers none at 3 s.
- Observation worth keeping in view: at test time the Stage 2 archive gives −0.14 at 1 s, yet the model trained with it is 0.50 worse at 1 s than the control trained without it. So the difference between those two models is made in training, not by the archive at test time. Single seed, so the training part may be luck.
- Curiosity, unexplained: run 3 with the archive off at test time reaches 2.09 % at 3 s, lower than every retrained Phase A model. It is one seed and a test-time change only, so do not build on it.
- The notebooks check that strength 1.0 matches their main results (within 0.04, 0.05 and 0.06 points).

---

## 8. Run 5 is not a copy of your first run

![Training loss, first run versus run 5](figures/phase_a/fig5_run5_vs_first_run.png)

I had said run 5 might be the same model as your first run. Epochs 0 to 2 match to four digits, so I expected
more. They do not stay equal:

| Epoch | First run loss | Run 5 loss | Difference |
|---:|---:|---:|---:|
| 0 | 6.0255 | 6.0255 | 0.0 % |
| 1 | 0.9275 | 0.9275 | 0.0 % |
| 2 | 0.3674 | 0.3674 | 0.0 % |
| 3 | 0.1821 | 0.1705 | −6.4 % |
| 4 | 0.0926 | 0.0947 | +2.3 % |
| 5 | 0.0499 | 0.0484 | −3.1 % |
| 6 | 0.0260 | 0.0278 | +7.1 % |
| 7 | 0.0202 | 0.0230 | +13.8 % |
| 8 | 0.0110 | 0.0114 | +4.1 % |
| 9 | 0.0100 | 0.0089 | −11.1 % |
| 10 | 0.0026 | 0.0064 | +141.7 % |
| 11 | 0.0039 | 0.0063 | +59.6 % |

Training accuracy differs by at most 0.0013 (run 5's is printed to three decimals). The large percentages at
epochs 10 and 11 are small numbers moving a little. The split starts right where the epoch-2 EER check runs,
but the two notebooks are different code versions and the check uses different trials in each. **I have not
tested what causes the split.** What it does mean: run 5 is an independent training run, and a rerun with the
same seed does not repeat the first run exactly.

---

## 9. Stage 2: the gated archive

![Stage 2: the three mixed-length models](figures/phase_a/fig7_stage2_gated_archive.png)

The hypothesis, written before testing ([`GRID_PLAN.md`](../plan/GRID_PLAN.md), section 6): *a gated archive
keeps the 1 s gain and removes the 3 s loss.* The three models are trained on mixed 1, 2 and 3 s clips and
differ only in the archive: none, always on, or scaled by the gate
`g = sigmoid(w · [mean(O1); std(O1)] + b)`.

| Model | EER 3 s | EER 2 s | EER 1 s | final train loss / acc |
|---|---:|---:|---:|---|
| no archive (control) | 2.15 | 3.05 | 7.85 | 0.1671 / 0.969 |
| archive always on (the paper) | 2.45 | 3.09 | 8.35 | 0.1583 / 0.970 |
| gated archive (ours) | 2.60 | 3.23 | 8.05 | 0.1515 / 0.972 |

**The pre-registered check** (compare the gated model with the better of the other two, at each test length).
The better of the other two is the control at every length:

| Test length | Better of the other two | Gated minus that (points) | Point estimate says |
|---|---|---:|---|
| 3 s | no archive, 2.15 | +0.45 | gated worse |
| 2 s | no archive, 3.05 | +0.18 | gated worse |
| 1 s | no archive, 7.85 | +0.20 | gated worse |

[`aggregate_stage2.py`](../../scripts/aggregate_stage2.py) calls a length "gated worse" only if the 95 %
paired-bootstrap interval is entirely above zero, and "same" otherwise. Without the JSON files I cannot
produce those intervals. So the verdict is **not supported** if at least one interval excludes zero, and
**inconclusive** if none does. **Supported is not possible**: the gated model is not better at any length. My
reading (INFERENCE): 3 s, at +0.45, is the likeliest to be called "worse".

**What the gate did.** The mechanism check was that the average gate at 1 s should be higher than at 3 s.

| Test length | mean gate | min | max |
|---|---:|---:|---:|
| 1 s | 0.012 | 0.003 | 0.094 |
| 2 s | 0.014 | 0.005 | 0.074 |
| 3 s | 0.016 | 0.006 | 0.082 |

The gate started near 0.5 and ended near 0.014 for every clip: the model almost shut the archive. The gap
(1 s minus 3 s) is −0.004, the wrong sign and tiny, so it behaves like a constant. This is the risk
[`GRID_PLAN.md`](../plan/GRID_PLAN.md) named ("the gate may collapse to a constant"). It happened.

**Other things in the numbers.**

- **minDCF disagrees with EER.** The gated model has the best minDCF at 1 s (0.4122, against 0.4175 for the
  control and 0.4685 for the paper), the paper model the best at 3 s (0.1170), the control the best at 2 s.
  EER is the metric the plan fixes, and none of these minDCF gaps has an interval.
- **Mixed training without the archive is the strongest model we have.** Its 3 s and 2 s EERs (2.15, 3.05) are
  lower than every fixed-length run (best of those: 2.40 and 3.33) by 0.25 and 0.28 points, and its 1 s EER
  (7.85) is between run 1 (7.74, read off a plot) and run 2 (8.00). That is suggestive, not shown: the
  differences are about 1.5 times the single-measurement noise at 2.5 %, and the aggregator itself warns that
  mixed models are compared with each other, not with the fixed-length grid.
- **The archive models fit the training set slightly better** (lower final loss) **and did not test better.**
  One seed, so this may be luck.

**What it means (INFERENCE, not a result).** When the model is free to choose, it chose to switch the archive
off, and the model that never had one was the best. That fits Phase A, where the archive's effect was small and
its sign unstable. The problem the gate was built for (a 3 s cost that a gate could win back) is not visible in
our data.

---

## 10. What we can and cannot say

| Statement | Verdict | Evidence |
|---|---|---|
| Error rises as the test clip gets shorter | **Supported** | all nine runs (section 3) |
| Training on short clips shrinks the short-audio penalty | **Supported** | 1 s ÷ 3 s is 2.4× to 2.5× for the 1 s recipe, 3.8× to 4.2× for 2 s, 4.3× to 4.7× for 3 s (section 4) |
| Most of the 1 s gain comes from retraining, not the archive | **Supported in direction**, size uncertain | 3.20 of 3.46 points (1 s recipe), 1.25 of 1.45 (2 s recipe) (section 6) |
| The archive helps at 1 s | **Not shown yet** | −0.26 and −0.20 with the 1 s and 2 s recipes, but +0.31 and +0.50 with the 3 s and mixed recipes; no interval |
| The archive costs accuracy at 3 s | **Not shown yet, leans yes** | +0.18, +0.24, +0.30 in three recipes, −0.24 in the 1 s recipe; all at the noise scale; no interval |
| The archive's effect reverses with test duration (the README preview from the first run) | **Not reproduced** in three of four recipes | helps at 1 s and hurts at 2 s and 3 s only in the 2 s recipe, at ±0.2. At 3 s run 5's dial gives 2.74 off against 2.69 on, while the first run's switch-off test gave 2.17 off against 2.92 on, on 1,200 trials. |
| A gated archive keeps the 1 s gain and removes the 3 s loss (our hypothesis) | **Not supported by the point estimates**; call pending the intervals | gated is worse than the control at all three lengths; gate shut at about 0.014 and no higher at 1 s than at 3 s (section 9) |
| Mixed-length training without the archive is at least as good as any fixed-length run | **Suggestive** | 2.15 and 3.05 % at 3 s and 2 s, about 0.25 lower than the best fixed run; 1 s is level (section 9) |
| A fixed run reproduces the first run exactly | **No** | section 8 |

---

## 11. Go / no-go, and what Stage 2 changed

The rule was written before any result existed ([`GRID_PLAN.md`](../plan/GRID_PLAN.md), section 6): if the
archive's 3 s cost is inside the noise in every pair, **and** the dial shows no pattern, there is no problem
for a gate to solve, and we build the noise-robustness alternative instead. The Stage 2 notebooks were run
before this check could be made, so the rule did not gate them. Their result is now the stronger evidence.

| Check | What we see | Settled? |
|---|---|---|
| Pairs: does the effect change sign with test length? | Only in the 2 s recipe, at ±0.2 (section 5) | partly |
| Pairs: is the 3 s cost outside the noise? | +0.18, +0.24, +0.30 in three recipes, −0.24 in one: the same size as the noise estimate | **no, needs the intervals** |
| Dial: does the best strength depend on clip length? | Run 3: best 0.25, 0.5 and 0 for 1, 2 and 3 s. Run 5: best is 1.5 at every length. Stage 2: 1.5, 0.5, 0.5. No common pattern. | **no pattern** |
| Stage 2: did the gate beat the better alternative? | No, at no length (+0.20, +0.18, +0.45) | **intervals pending** |
| Stage 2: does the gate open wider for short clips? | No: 0.012 at 1 s, 0.016 at 3 s | **no** |

**Verdict: the evidence leans no-go for the gate, but it is not final.** Every observable the plan listed
points the same way (small archive effect, no length pattern in the dial, a collapsed gate). The paper's
weakness may be smaller than its Table 1 suggests. The decision rule needs the intervals, so decide from the
output of `python scripts/aggregate_grid.py results/grid` and
`python scripts/aggregate_stage2.py results/stage2` once the files are in. If it holds, the plan's fallback is
the noise-robustness alternative (the paper's other stated future work); that needs a go-ahead from you
before anyone builds it.

---

## 12. What each person needs to do

- [ ] **Everyone:** download your `results_<run>.json` from the Kaggle **Output** panel and upload it to
  `Implementation/results/grid/` (Phase A) or `results/stage2/` (Stage 2). Steps in
  [`TEAM_WORKFLOW.md`](../plan/TEAM_WORKFLOW.md), section 4. The aggregators need them for confidence intervals.
- [ ] **Abdelali:** upload `results_train3s_vam.json` (run 5) and `results_mixed_vam.json`. When all are in, run
  both aggregators.
- [ ] **Abdellah:** rename `abdellah/result/novam/run1_train1s_vam.ipynb` to `run2-train1s-novam.ipynb` (it is
  run 2). Upload `results_train1s_novam.json` (run 2) and `results_mixed_novam.json`. For **run 1**, the saved
  notebook stopped in epoch 10, so get `results_train1s_vam.json` from the **finished** Kaggle session; if the
  session is gone, run 1 has to be repeated.
- [ ] **Ahmed:** run 4 is done. Upload `results_train2s_vam.json` and `results_train2s_novam.json`. Attach the
  dataset next time, do not download it.
- [ ] **Mohamed:** rename `mohamed/result/run3-train2s-vam.ipynb` to `run6-train3s-novam.ipynb`. Upload
  `results_train3s_novam.json` and `results_mixed_gate.json`.
- [ ] **Later, not before the intervals:** the README and RESULTS claims from the first run ("the archive hurts at
  3 s", "the effect reverses with duration") should be rewritten with the 8,000-trial numbers.

---

## 13. How this was made, and what I did not verify

- Every number comes from the returned notebooks and `results/first_run/results.json`. Regenerate the charts
  with `python docs/report/figures/phase_a/make_figures.py` from the `Implementation` folder.
- **Run 1's EERs** (3.15, 3.86, 7.74) are read off a bar chart, to two decimals.
- **Not verified:** that the audio bytes match across the three dataset copies (only file lists are compared)
  and the cause of the run 5 divergence. For run 4 I checked the preset diff, config, fingerprints and
  skipped batches, and read its summary.
- **Single seed and 40 test speakers.** Run-to-run variation is unmeasured, and the trial-noise estimate
  ignores that trials share speakers.
- **Verdicts in sections 9 to 11 use point estimates.** The pre-registered rule uses paired-bootstrap
  intervals that I cannot compute without the JSON files.
- When the JSON files arrive, this page's tables and charts should be redone from them, with intervals.
