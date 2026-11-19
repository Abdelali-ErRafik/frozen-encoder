# Phase A review: the first runs that came back

**Status: 2026-11-18.** Five of the six Phase A runs are back, as executed notebooks. The result
files (`results_*.json`) are **not** back, so there are no confidence intervals yet. Treat every
difference below as a first look, not a finding.

The plan is [`GRID_PLAN.md`](../plan/GRID_PLAN.md). The charts are made by
[`figures/phase_a/make_figures.py`](figures/phase_a/make_figures.py), which reads every number from the
returned notebooks (the one exception is run 1, see section 1).

---

## In one minute

1. **Five of six runs came back, one is missing, one is incomplete.** Run 4 was never returned. Run 1's
   notebook was saved in the middle of training.
2. **It was a fair test.** All five runs print the same two fingerprints, ran on a Tesla T4, trained for
   12 epochs, and skipped no batches (run 1 cannot be confirmed). Four of five notebooks are cell-for-cell
   identical to their presets. Ahmed's has an edited data step.
3. **Error rises as the test clip gets shorter, in every run.** At 3 s the EER is 2.41 to 3.39 %. At 1 s it is
   7.74 to 11.51 %.
4. **Training on 1 s clips matters far more than the archive.** Of the 3.46-point drop in 1 s error, 3.20 points
   come from retraining and 0.26 from the archive.
5. **The archive's effect is small and its sign follows the training recipe.** It helped the 1 s-trained model
   (−0.24 to −0.31 points) and hurt the 3 s-trained one (+0.06 to +0.31). With no confidence intervals we cannot
   say whether either is real.
6. **The test-time dial disagrees between the two models that have one.** Run 5 prefers a stronger archive,
   run 3 prefers none at 3 s.
7. **The go/no-go for our contribution (the gated archive) is undecided.** It needs the JSON files.
8. **A correction:** run 5 is not a copy of your first run. Training matches for 3 epochs, then splits.

---

## Words used

| Word | Meaning |
|---|---|
| **EER** | Equal error rate: the share of wrong decisions when the system is tuned to wrongly accept and wrongly reject equally often. **Lower is better.** |
| **points** | Percentage points of EER. Going from 3.15 % to 2.91 % is −0.24 points. |
| **minDCF** | A second error score that counts missed matches and false alarms with different costs (P_target 0.05). Lower is better. |
| **archive** | The paper's Vector Archive: a learned bank of reference vectors that the model consults. "Archive on" is the paper's model, "archive off" is the same model without it, trained separately. |
| **recipe** | How a model was trained: clip length (1, 2 or 3 s) and archive on or off. |
| **dial** | A test-time knob that scales how much the archive adds, on a model trained with it. 0 = switched off, 1 = the paper's setting, 1.5 = 50 % stronger. No retraining. |
| **fingerprint** | A short code of the speaker split or the trial list. Same code means the runs took the same exam. |

---

## 1. What came back

| Run | Who | What it is | Returned | Complete? | Edited? | Problem |
|---|---|---|---|---|---|---|
| 1 | Abdellah | train 1 s, archive | notebook + 2 plots | ⚠️ saved in epoch 10 of 12 | no | The notebook has no results. The plots show the run finished, so its EERs are read off the bar chart. No JSON, minDCF, end-of-run summary or dial. |
| 2 | Abdellah | train 1 s, no archive | notebook | ✅ | no | no JSON |
| 3 | Ahmed | train 2 s, archive | notebook | ✅ | ⚠️ data step | spent about 44 min on a 6 GB download that failed (section 2) |
| 4 | Ahmed | train 2 s, no archive | nothing | ❌ | | **not returned** |
| 5 | Abdelali | train 3 s, archive | notebook | ✅ | no | no JSON in the repo |
| 6 | Mohamed | train 3 s, no archive | notebook | ✅ | no | file is misnamed `run3-train2s-vam.ipynb` |

None of the folders contains a `results_*.json`, and `results/grid/` holds only its README.

---

## 2. Was it a fair test?

| Check | Result |
|---|---|
| Same exam (split `5d7e7a109892`, trials `d3cf7dfe856e`) | ✅ identical in all five. Run 1's come from its setup cell, which ran before the snapshot was saved. |
| GPU | ✅ Tesla T4 in all five |
| Epochs, seed, trials | ✅ 12 epochs, seed 1234, 8,000 trials in the config of all five |
| Skipped batches | ✅ 0 in runs 2, 3, 5 and 6. Run 1 cannot be confirmed: the summary that prints it never ran. |
| Notebook unedited | ✅ runs 1, 2, 5 and 6: all 28 cells identical to the preset. ⚠️ run 3: 27 of 28 cells identical, see below. |

**What Ahmed changed.** He replaced the data-finding cell with three cells. They start a 6 GB `wget` of
LibriSpeech (43 min 45 s), try to unpack it into `/kaggle/input` (read-only, so it fails), and then point to his
own dataset `ahmedfoudi/librispeech`. The code after that is unchanged and his fingerprints match the others,
so the split and trials are the same. Two limits: the fingerprints compare **file lists**, not audio bytes, and
the 44 minutes were wasted session time.

---

## 3. Results at a glance

![EER by test length for the five runs](figures/phase_a/fig1_eer_by_test_length.png)

| Run | Trained on | Archive | EER 3 s | EER 2 s | EER 1 s | minDCF 3 s | minDCF 2 s | minDCF 1 s | Training |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 s | on | 3.15 | 3.86 | 7.74 | n/a | n/a | n/a | n/a |
| 2 | 1 s | off | 3.39 | 4.17 | 8.00 | 0.1623 | 0.2075 | 0.4220 | 80 min |
| 3 | 2 s | on | 2.58 | 3.55 | 9.75 | 0.1377 | 0.2145 | 0.5020 | 100 min |
| 4 | 2 s | off | missing | missing | missing | | | | |
| 5 | 3 s | on | 2.65 | 3.76 | 11.51 | 0.1457 | 0.2130 | 0.5590 | 132 min |
| 6 | 3 s | off | 2.41 | 3.70 | 11.20 | 0.1335 | 0.2030 | 0.4872 | 127 min |

Run 1's EERs are read off its bar chart (two decimals). Training time excludes evaluation, and the dial in
runs 3 and 5 took another 16 minutes each.

**What to take from it:** every curve rises towards short audio. At 3 s the models are close (2.41 to 3.39),
at 1 s they are far apart (7.74 to 11.51). The models trained on short clips are worse at 3 s and much better
at 1 s.

---

## 4. The short-audio penalty

![1 s error divided by 3 s error, per run](figures/phase_a/fig6_short_audio_penalty.png)

| Run | Trained on | Archive | 1 s ÷ 3 s |
|---|---|---|---:|
| 1 | 1 s | on | 2.46× |
| 2 | 1 s | off | 2.36× |
| 3 | 2 s | on | 3.78× |
| 5 | 3 s | on | 4.34× |
| 6 | 3 s | off | 4.65× |
| paper, VAM-ECAPA | | on | 2.62× |
| paper, baseline | | off | 7.70× |

Both 1 s-trained models, with and without the archive, land near the paper's 2.6×. So in our data the small
penalty comes from **training on short clips**, not from the archive.

---

## 5. Does the archive help?

![Archive effect, per recipe and test length](figures/phase_a/fig2_archive_effect_pairs.png)

The change in EER when the archive is added, with everything else the same (negative means the archive helps):

| Recipe | Pair | 3 s test | 2 s test | 1 s test |
|---|---|---:|---:|---:|
| trained on 1 s | run 1 minus run 2 | −0.24 | −0.31 | −0.26 |
| trained on 3 s | run 5 minus run 6 | +0.24 | +0.06 | +0.31 |

Within each pair the sign **does not change with the test length**. It changes with the **training recipe**.
That is not the pattern the plan's hypothesis assumed (a 3 s cost and a 1 s gain in the same model).

**How big is the noise?** (COMPUTED by simulation, [`make_figures.py`](figures/phase_a/make_figures.py).) If a
model's true EER were 2.5 %, measuring it on 4,000 same-speaker and 4,000 different-speaker trials would
scatter by about **0.17 points** from trial sampling alone. At 8 % it is about **0.30**, at 11.5 % about
**0.35**. These are lower bounds: they treat the trials as independent, but ours share 40 speakers. Comparing
two models on the same trials is less noisy than comparing two single numbers, so this is not a confidence
interval. It only gives a sense of scale: **our differences (0.06 to 0.31) are about the same size as the noise.**

---

## 6. Retraining or the archive?

![Share of the 1 s improvement from retraining and from the archive](figures/phase_a/fig3_where_the_gain_comes_from.png)

| | EER at 1 s test, step by step | From retraining | From the archive | Split |
|---|---|---:|---:|---|
| Paper (Table 3 rows 1, 3, 4) | 18.437 → 10.346 → 8.342 | 8.09 | 2.00 | 80 % / 20 % |
| This project (runs 6, 2, 1) | 11.20 → 8.00 → 7.74 | 3.20 | 0.26 | 92 % / 8 % |

Same story as the paper: most of the gain is retraining on 1 s clips. Two cautions. The paper's row 1 also
used extra training stages that we skip, so its first step is not the same recipe as our run 6. And our 8 % is
0.26 points, inside the noise estimate above.

---

## 7. The test-time dial

![Dial: EER change versus archive strength, two models](figures/phase_a/fig4_archive_dial.png)

EER (%) at each archive strength, on the **same trained weights** (the dial changes only the test):

| Strength | Run 5 (trained 3 s): 1 s | 2 s | 3 s | Run 3 (trained 2 s): 1 s | 2 s | 3 s |
|---:|---:|---:|---:|---:|---:|---:|
| 0 (off) | 12.04 | 4.09 | 2.74 | 9.81 | 3.46 | **2.09** |
| 0.25 | 11.94 | 4.01 | 2.75 | **9.77** | 3.45 | 2.22 |
| 0.5 | 11.98 | 3.95 | 2.72 | 9.80 | **3.40** | 2.29 |
| 0.75 | 11.78 | 3.90 | 2.71 | 9.82 | 3.45 | 2.38 |
| 1.0 (paper) | 11.54 | 3.75 | 2.69 | 9.80 | 3.55 | 2.54 |
| 1.5 | **11.40** | **3.74** | **2.52** | 10.26 | 3.67 | 2.72 |

- **Run 5:** more archive is better at every length. Switching it off costs +0.50 at 1 s and +0.05 at 3 s.
- **Run 3:** at 3 s, switching the archive off *helps* by 0.45 (2.54 → 2.09). At 1 s and 2 s the changes are 0.01 and 0.09.
- The two models point in **opposite directions** at 3 s, so there is no consistent pattern with clip length.
- Curiosity, unexplained: run 3 with the archive off at test time reaches 2.09 % at 3 s, lower than every retrained model. It is one seed and a test-time change only, so do not build on it.
- The notebooks check that strength 1.0 matches their main results (within 0.04 and 0.05 points).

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

## 9. What we can and cannot say

| Statement | Verdict | Evidence |
|---|---|---|
| Error rises as the test clip gets shorter | **Supported** | all five runs (section 3) |
| Training on short clips shrinks the short-audio penalty | **Supported** | 1 s ÷ 3 s is 2.4× to 2.5× against 4.3× to 4.7× (section 4) |
| Most of the 1 s gain comes from retraining, not the archive | **Supported in direction**, size uncertain | 3.20 of 3.46 points (section 6) |
| The archive helps at 1 s | **Not shown yet** | −0.26 points with the 1 s recipe, but +0.31 with the 3 s recipe; no interval |
| The archive costs accuracy at 3 s | **Not shown yet** | +0.24 with the 3 s recipe, −0.24 with the 1 s recipe; no interval |
| The README preview from the first run: the archive helps at 1 s and hurts at 3 s, so its effect reverses with duration | **Not reproduced** | within each pair the sign does not change with test length. At 3 s run 5's dial gives 2.74 off against 2.69 on, while the first run's switch-off test gave 2.17 off against 2.92 on, on 1,200 trials. |
| A fixed run reproduces the first run exactly | **No** | section 8 |

---

## 10. Go / no-go for our contribution

The rule was written before any result existed ([`GRID_PLAN.md`](../plan/GRID_PLAN.md), section 6): if the
archive's 3 s cost is inside the noise in every pair, **and** the dial shows no pattern, there is no problem
for a gate to solve, and we build the noise-robustness alternative instead.

| Check | What we see | Settled? |
|---|---|---|
| Pairs: does the effect change sign with test length? | No, in either pair (section 5) | partly |
| Pairs: is the 3 s cost outside the noise? | +0.24 with the 3 s recipe, same size as the noise estimate | **no, needs the intervals** |
| Dial: does the best strength depend on clip length? | Run 3: best strength 0.25, 0.5 and 0 for 1, 2 and 3 s (the direction a gate needs), but the 1 s and 2 s gaps are 0.09 or less. Run 5: best is 1.5 at every length. | **no, mixed** |

**Verdict: undecided.** My reading (INFERENCE, not a result) is that the effects are small and the
"problem" may be smaller than the paper's Table 1 suggests. Do not decide from this page. Decide from the
output of `python scripts/aggregate_grid.py results/grid` once the files are in.

---

## 11. What each person needs to do

- [ ] **Everyone:** download your `results_<run>.json` from the Kaggle **Output** panel and upload it to
  `Implementation/results/grid/` (steps in [`TEAM_WORKFLOW.md`](../plan/TEAM_WORKFLOW.md), section 4). The
  aggregator needs them for confidence intervals.
- [ ] **Abdelali:** upload `results_train3s_vam.json` (run 5). When all six are in, run the aggregator.
- [ ] **Abdellah:** get `results_train1s_vam.json` from the **finished** session of run 1 (the saved notebook
  stopped in epoch 10), and upload it with `results_train1s_novam.json`.
- [ ] **Ahmed:** run **run 4** (2 s, no archive) from the **unedited** preset notebook, and upload
  `results_train2s_vam.json` and the new `results_train2s_novam.json`. Attach the dataset, do not download it.
- [ ] **Mohamed:** upload `results_train3s_novam.json` and rename the notebook to `run6-train3s-novam.ipynb`.

---

## 12. How this was made, and what I did not verify

- Every number comes from the returned notebooks and `results/first_run/results.json`. Regenerate the charts
  with `python docs/report/figures/phase_a/make_figures.py` from the `Implementation` folder.
- **Run 1's EERs** (3.15, 3.86, 7.74) are read off a bar chart, to two decimals.
- **Not verified:** that the audio bytes match across the three dataset copies (only file lists are compared),
  anything about run 4, and the cause of the run 5 divergence.
- **Single seed and 40 test speakers.** Run-to-run variation is unmeasured, and the trial-noise estimate
  ignores that trials share speakers.
- When the JSON files arrive, this page's tables and charts should be redone from them, with intervals.
