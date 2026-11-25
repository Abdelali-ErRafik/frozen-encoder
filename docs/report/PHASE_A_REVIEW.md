# Phase A and Stage 2 review: the runs that came back

**Status: 2026-11-25.** All nine Phase A runs have complete results. Seven of the nine result files
(`results_*.json`) are in the repo and validated; runs 3 and 5 were not saved on Kaggle and must be rerun. **All four
Stage 3 runs are back** (section 15): no recipe is SUPPORTED. Confidence intervals exist for Stage 2, Stage 3 and one
Phase A pair (run 1 against run 2). Everything about the 2 s and 3 s archive pairs is still a first look, not a finding.
Section 14 is a free test (averaging models); [`STAGE3_PLAN.md`](../plan/STAGE3_PLAN.md) holds the plan and the rule
that section 15 applies.

The plan is [`GRID_PLAN.md`](../plan/GRID_PLAN.md). The charts are made by
[`figures/phase_a/make_figures.py`](figures/phase_a/make_figures.py), which reads every number from the
returned notebooks (the one exception is run 1: its EERs are typed in from its plot, and its JSON confirms them).

---

## In one minute

1. **All nine runs are back.** Run 4 (2 s, no archive) is complete. Run 1's notebook is still a mid-training
   snapshot, but its JSON shows a complete run. All three Stage 2 notebooks are complete. Result files: 7 of 9
   in hand; runs 3 and 5 need a rerun (not saved).
2. **A file is misnamed.** `abdellah/result/novam/run1_train1s_vam.ipynb` is **run 2** (1 s, no archive), not
   run 1. Its config cell, its output and its hash all match the file that was called
   `notebook58b996fb20.ipynb` yesterday.
3. **It was a fair test.** All nine runs print the same two fingerprints, ran on a Tesla T4, trained for 12
   epochs, and skipped no batches (run 1's JSON confirms it). Eight of nine notebooks are cell-for-cell
   identical to their presets. Ahmed's run 3 has an edited data step.
4. **Error rises as the test clip gets shorter, in every run.** At 3 s the EER is 2.15 to 3.39 %. At 1 s it is
   7.74 to 11.51 %.
5. **Training on short clips matters far more than the archive.** Of the 1 s error drop from run 6 to run 1
   (3.46 points), 3.20 come from retraining and 0.26 from the archive. The 2 s recipe gives the same picture
   (1.25 and 0.20).
6. **The archive's effect is small and its sign is not stable.** Across four recipe pairs and three test
   lengths, 8 of 12 differences say the archive hurts and 4 say it helps. All but one are 0.31 points or less.
   Only two pairs have intervals so far: in the 1 s recipe all three include zero, and in the mixed recipe only
   the 3 s difference (+0.30, interval +0.02 to +0.76) excludes zero.
7. **Our gated archive is NOT SUPPORTED, by the pre-registered check.** It is worse than the model with no
   archive at 3 s (+0.45 points, interval +0.18 to +0.84) and indistinguishable at 2 s and 1 s (+0.18 and
   +0.20, intervals include zero). The gate closed itself: its average value is about 0.014, not the 0.5 it
   started at, and it is no higher at 1 s than at 3 s.
8. **The simplest model did best.** Mixed-length training with no archive has the lowest EER at 3 s and 2 s of
   all nine models (2.15 and 3.05 %), and 7.85 % at 1 s.
9. **Averaging models we already trained cuts the 1 s error by about a quarter.** The three mixed-length
   models averaged give 5.97 % at 1 s, against 7.85 % for the best one
   (−24 %), and the intervals exclude zero. Much of a single model's error is random variation between
   training runs (section 14). This is what Stage 3 goes after.
10. **Stage 3 found no winner.** Against the better control (7.51 % at 1 s): consistency only is clearly worse
    (10.11 %), speed perturbation only is level (7.44 %), and both together are level at 1 s (7.64 %) and best at 2 s and 3 s
    (2.45 and 1.70 %) without a significant win. None reaches the 7.0 % the rule asks for (section 15).
11. **A correction to my last version:** I wrote that the archive's sign does not change with test length
    inside a pair. Run 4 shows an exception (section 5).

---

## What we conclude

**The paper's problem is real, but in our experiment its archive is not what fixes it, and our gate did not
work.**

1. **Short audio hurts every model.** The EER rises as the test clip gets shorter, in all nine runs. At 3 s it
   is about 2 to 3.4 %. At 1 s it is 7.7 to 11.5 %. These gaps are far larger than the noise.
2. **Training on short clips is what fixes it.** Of the 1 s improvement, retraining gives 92 % (1 s recipe)
   and 86 % (2 s recipe), and the archive gives 8 % and 14 %. The paper itself says about 80 % and 20 %, so we
   agree in direction. The retraining gain (3.20 points) is far above the noise at 1 s (about ±0.6, from the
   aggregator); the archive's share (0.26 points) is inside it.
3. **The archive is a small effect and not stable.** It helped a little in some pairs and hurt a little in
   others (8 of 12 comparisons hurt, 4 help). With intervals so far: in the 1 s recipe it helps by 0.24 to
   0.31 points but every interval includes zero. In the mixed recipe it hurts at 3 s (+0.30, interval +0.02 to
   +0.76) and is inside the noise at 1 s and 2 s. The 2 s and 3 s recipe pairs wait for the reruns of runs 3
   and 5.
4. **Our gate idea is not supported.** The gate learned to switch the archive almost off (about 0.014 out of
   1) and did not open wider for short clips, which was the whole point. It was worse than the model with no
   archive at 3 s, with an interval that excludes zero, and level with it at 1 s and 2 s.
5. **A surprise: the best model is mixed-length training with no archive**, at 2.15 / 3.05 / 7.85 % for 3 / 2
   / 1 s. Its 1 s advantage over the 3 s-trained model (3.35 points) is large. Its small edge over the best
   fixed-length runs at 3 s and 2 s (about 0.25 points) is suggestive, not proven.

6. **Averaging models is a free, large gain.** Averaging the scores of the three mixed-length models gives
   1.78 / 2.22 / 5.97 % at 3 / 2 / 1 s, against
   2.15 / 3.05 / 7.85 % for the best single model
   (−17 %, −27 %, −24 %), and all seven models give 5.70 % at 1 s
   (−27 %). Even two seeds of the same recipe, averaged, give 6.20 % at 1 s (section 14), so most of the gain is training
   randomness, not the archive. My reading (INFERENCE): much of one model's error is random variation between training runs, so a
   single-run difference of 0.5 points at 1 s could be luck. That is why Stage 3 includes a control rerun.

7. **Stage 3 found no winner at 1 s.** Long-to-short consistency made the model clearly worse on its own (+2.60 points
   at 1 s against the better control, interval [+1.88, +3.30]). Speed perturbation alone did not help, and the two
   together did not reach the 0.5-point gain the rule asks for. What did work is the dull one: averaging two seeds of the
   same recipe gives 6.20 % at 1 s (section 14). Details and the corrected explanation in section 15.

**What we cannot say.** We have one training run per model, and the intervals cover only which trials were
drawn, not how lucky the training was. The data is 251 LibriSpeech speakers, not VoxCeleb2, so this does not
prove the paper is wrong. Runs 3 and 5 still need their result files.

**A sentence that matches the evidence:**
> Short audio degrades verification, and most of the improvement comes from training on short or mixed-length
> clips. At our scale the archive gave no reliable benefit, and a length-adaptive gate learned to switch it
> off and was worse than no archive at 3 s.

This is a valid negative result on a problem the paper's authors name as future work.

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
| **average of models** | The cosine scores of several models for the same trial, averaged. No training needed; it costs one pass per model at test time. |

---

## 1. What came back

| Run | Who | What it is | File | Complete? | Edited? | Problem |
|---|---|---|---|---|---|---|
| 1 | Abdellah | train 1 s, archive | `abdellah/result/vam/notebook8defb122b5.ipynb` + 2 plots | ⚠️ notebook saved in epoch 10 of 12 | no | The notebook has no results. Its JSON (received) shows a complete run, with EER 3.15 / 3.86 / 7.74, minDCF and a dial. |
| 2 | Abdellah | train 1 s, no archive | `abdellah/result/novam/run1_train1s_vam.ipynb` | ✅ | no | **misnamed** (it is run 2). JSON received. |
| 3 | Ahmed | train 2 s, archive | `ahmed/result/run3-train2s-vam.ipynb` | ✅ | ⚠️ data step | spent about 44 min on a 6 GB download that failed (section 2). JSON not saved: rerun. |
| 4 | Ahmed | train 2 s, no archive | `ahmed/result/run4_train2s_novam.ipynb` | ✅ | no | new since the last version. The first copy of this file was the unrun preset; the one on disk now is executed. JSON received. |
| 5 | Abdelali | train 3 s, archive | `abdelali/result/run5-train3s-vam.ipynb` | ✅ | no | JSON not saved: rerun |
| 6 | Mohamed | train 3 s, no archive | `mohamed/result/run3-train2s-vam.ipynb` | ✅ | no | **misnamed** (it is run 6). JSON received (his commit). |
| S2 | Abdellah | mixed, no archive (control) | `abdellah/result/novam/stage2-mixed-novam.ipynb` | ✅ | no | JSON received |
| S2 | Abdelali | mixed, archive (the paper) | `abdelali/result/stage2_mixed_vam.ipynb` | ✅ | no | JSON received |
| S2 | Mohamed | mixed, gated archive (ours) | `mohamed/result/stage2-mixed-gate.ipynb` | ✅ | no | JSON received |

The figure script identifies each notebook by the run name it prints itself (`RUN train2s_novam ...`), not
by its file name, so the misnamed files cannot send a number to the wrong run.

**Result files** (`results_*.json`), checked on 2026-11-19 and copied into the repo on 2026-11-22 (renamed from
`.txt` to `.json`). They are in `results/grid/` and `results/stage2/`, and are not committed yet.

| File | Run | In the repo | Status |
|---|---|---|---|
| `results_train1s_vam` | 1 | `results/grid/` | ✅ complete run (81 min), EER 3.15 / 3.86 / 7.74, has a dial |
| `results_train1s_novam` | 2 | `results/grid/` | ✅ |
| `results_train2s_vam` | 3 | no | ❌ not saved on Kaggle: rerun |
| `results_train2s_novam` | 4 | `results/grid/` | ✅ |
| `results_train3s_vam` | 5 | no | ❌ not saved on Kaggle: rerun |
| `results_train3s_novam` | 6 | `results/grid/` | ✅ |
| `results_mixed_novam` | S2 | `results/stage2/` | ✅ |
| `results_mixed_vam` | S2 | `results/stage2/` | ✅ |
| `results_mixed_gate` | S2 | `results/stage2/` | ✅ |

✅ means: valid JSON; run name, config and fingerprints as expected; 12 epochs; 0 skipped batches; Tesla T4;
8,000 labels (4,000 positive); and the EER recomputed from the raw scores agrees with the reported EER to
within 0.04 points and with the notebook's EER.

---

## 2. Was it a fair test?

| Check | Result |
|---|---|
| Same exam (split `5d7e7a109892`, trials `d3cf7dfe856e`) | ✅ identical in all nine. Run 1's come from its setup cell, which ran before the snapshot was saved. |
| GPU | ✅ Tesla T4 in all nine |
| Epochs, seed, trials | ✅ 12 epochs, seed 1234, 8,000 trials in the config of all nine |
| Skipped batches | ✅ 0 in all nine: the eight complete notebooks print it, and run 1's JSON confirms it. |
| Notebook unedited | ✅ runs 1, 2, 4, 5, 6 and the three Stage 2 notebooks: all 28 cells identical to the preset. ⚠️ run 3: 27 of 28 cells identical, see below. |
| Right preset in each notebook | ✅ the config cell of each says what its run should be (for example run 4: `TRAIN_SECONDS = 2.0`, `USE_ARCHIVE = False`; Stage 2 gate: `GATE = True`). |
| Result files | ✅ seven validated (section 1). Runs 3 and 5: not saved, rerun needed. |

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
| 1 | 1 s | on | 3.15 | 3.86 | **7.74** | 0.1642 | 0.2385 | 0.4270 | 81 min |
| 2 | 1 s | off | 3.39 | 4.17 | 8.00 | 0.1623 | 0.2075 | 0.4220 | 80 min |
| 3 | 2 s | on | 2.58 | 3.55 | 9.75 | 0.1377 | 0.2145 | 0.5020 | 100 min |
| 4 | 2 s | off | 2.40 | 3.33 | 9.95 | 0.1357 | 0.2165 | 0.4502 | 99 min |
| 5 | 3 s | on | 2.65 | 3.76 | 11.51 | 0.1457 | 0.2130 | 0.5590 | 132 min |
| 6 | 3 s | off | 2.41 | 3.70 | 11.20 | 0.1335 | 0.2030 | 0.4872 | 127 min |
| S2 control | mixed | off | **2.15** | **3.05** | 7.85 | 0.1307 | **0.1885** | 0.4175 | 103 min |
| S2 paper | mixed | on | 2.45 | 3.09 | 8.35 | **0.1170** | 0.2087 | 0.4685 | 100 min |
| S2 gated (ours) | mixed | on, gated | 2.60 | 3.23 | 8.05 | 0.1432 | 0.2060 | **0.4122** | 104 min |

Run 1's EERs were first read off its bar chart and are now confirmed by its JSON, which also supplies its
minDCF and training time. Training time excludes evaluation; the dial in runs 3 and 5 took another 16 minutes
each. Bold = best in that column among the complete runs.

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


**First confidence intervals (7 of 9 files).** Paired bootstrap over the 8,000 trials, 95 %, from
`scripts/aggregate_grid.py` and `scripts/aggregate_stage2.py`, run on copies of the files. Archive minus no
archive (negative means the archive helps). A `*` means the interval excludes zero.

| Recipe | Pair | 3 s test | 2 s test | 1 s test |
|---|---|---|---|---|
| 1 s recipe | run 1 minus run 2 | −0.24 [−0.64, +0.13] | −0.31 [−0.71, +0.13] | −0.26 [−0.90, +0.39] |
| mixed recipe | S2 paper minus S2 control | +0.30* [+0.02, +0.76] | +0.04 [−0.40, +0.40] | +0.50 [−0.15, +1.14] |
| 2 s recipe | run 3 minus run 4 | pending | pending | pending (run 3 must be rerun) |
| 3 s recipe | run 5 minus run 6 | pending | pending | pending (run 5 must be rerun) |

Of the six differences with intervals, only one excludes zero: the mixed recipe at 3 s, where the archive
hurts by 0.30 and the interval starts at +0.02. The other five are inside the noise. The aggregator's own noise
estimate for the 1 s-trained model is about ±0.60 at a 1 s test and ±0.41 at 2 s and 3 s, which is the same
size as my simulation above. These intervals cover which trials were drawn, not training luck.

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
- **Run 1 (trained on 1 s, from its JSON):** best strength 0.5 at 1 s, 0.25 at 2 s, 0.75 at 3 s. EER at strength 0 / 1.0 / 1.5: 7.77 / 7.76 / 7.94 at 1 s, 3.85 / 3.85 / 3.94 at 2 s, 3.21 / 3.17 / 3.23 at 3 s. Every difference from strength 1.0 is 0.18 or less, inside the aggregator's noise (about ±0.4 to ±0.6), so it is not a pattern a gate could use.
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

**The pre-registered check**, from `aggregate_stage2.py` (95 % paired-bootstrap interval over the 8,000 trials).
The better of the other two is the control at every length:

| Test length | Better of the other two | Gated minus that (points) | 95 % interval | Verdict |
|---|---|---:|---|---|
| 3 s | no archive, 2.15 | +0.45 | [+0.18, +0.84] | **gated worse** |
| 2 s | no archive, 3.05 | +0.18 | [−0.29, +0.54] | same (inside the noise) |
| 1 s | no archive, 7.85 | +0.20 | [−0.53, +0.80] | same (inside the noise) |

**Verdict: the hypothesis is NOT SUPPORTED.** The gated archive is worse than the better alternative at 3 s.
The other comparisons from the aggregator: gated minus the plain archive is −0.30 [−0.93, +0.30] at 1 s,
+0.14 [−0.30, +0.55] at 2 s and +0.15 [−0.28, +0.50] at 3 s (all inside the noise). Plain archive minus no
archive is +0.30 [+0.02, +0.76] at 3 s (excludes zero, barely), +0.04 [−0.40, +0.40] at 2 s and +0.50
[−0.15, +1.14] at 1 s. The intervals do not cover training luck (one seed) or the 40-speaker sample.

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
  (7.85) is between run 1 (7.74, confirmed by its JSON) and run 2 (8.00). That is suggestive, not shown: the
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
| The archive helps at 1 s | **Not shown** | 1 s recipe: −0.26 [−0.90, +0.39], inside the noise. Mixed recipe: +0.50 [−0.15, +1.14], inside the noise. The 2 s and 3 s recipes wait for the reruns of runs 3 and 5 |
| The archive costs accuracy at 3 s | **Shown once, and small** | mixed recipe: +0.30 [+0.02, +0.76], excludes zero barely. 1 s recipe: −0.24 [−0.64, +0.13], inside the noise. The 2 s and 3 s recipes are pending |
| The archive's effect reverses with test duration (the README preview from the first run) | **Not reproduced** in three of four recipes | helps at 1 s and hurts at 2 s and 3 s only in the 2 s recipe, at ±0.2. At 3 s run 5's dial gives 2.74 off against 2.69 on, while the first run's switch-off test gave 2.17 off against 2.92 on, on 1,200 trials. |
| A gated archive keeps the 1 s gain and removes the 3 s loss (our hypothesis) | **Not supported** (official, `aggregate_stage2.py`) | gated is worse than the control at 3 s (+0.45 [+0.18, +0.84]) and level at 1 s and 2 s; gate shut at about 0.014 and no higher at 1 s than at 3 s (section 9) |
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
| Pairs: is the 3 s cost outside the noise? | 1 s recipe: no (−0.24, interval includes zero). Mixed recipe: yes, barely (+0.30 [+0.02, +0.76]). 2 s and 3 s recipes: not tested yet | **partly, needs runs 3 and 5** |
| Dial: does the best strength depend on clip length? | Run 3: best 0.25, 0.5 and 0 for 1, 2 and 3 s. Run 5: best is 1.5 at every length. Run 1: 0.5, 0.25, 0.75. Stage 2: 1.5, 0.5, 0.5. No common pattern. | **no pattern** |
| Stage 2: did the gate beat the better alternative? | No: worse at 3 s (+0.45 [+0.18, +0.84]), same at 1 s and 2 s | **settled: not supported** |
| Stage 2: does the gate open wider for short clips? | No: 0.012 at 1 s, 0.016 at 3 s | **no** |

**Verdict: the gate hypothesis is NOT SUPPORTED (official), and the evidence points to no-go for the gate.**
Every observable the plan listed points the same way: a small archive effect, no length pattern in the dial
(four models now: runs 1, 3, 5 and Stage 2), and a collapsed gate. The Phase A part of the rule is still
partly open, because the 2 s and 3 s pairs need runs 3 and 5. The plan's fallback was the noise-robustness
alternative (the paper's other stated future work). We chose a different next step, because section 14 shows that a
large part of the error is random variation between training runs:
[`STAGE3_PLAN.md`](../plan/STAGE3_PLAN.md) tests long-to-short consistency and speed perturbation, with a control
rerun to measure luck.

---

## 12. What each person needs to do

- [ ] **Abdelali:** rerun **run 5** (3 s, archive) from the unedited preset with the standard dataset, using
  **Save & Run All (Commit)** (about 2.5 h). Then download `results_train3s_vam.json` from the version's Output.
  `results_mixed_vam.json` is received.
- [ ] **Ahmed:** rerun **run 3** (2 s, archive) the same way (about 2 h): unedited preset, attach
  `bacnguyenne/librispeech-train-clean-100`, do not download it. Then download `results_train2s_vam.json`.
  Run 4's JSON is received.
- [ ] **Abdellah:** rename `abdellah/result/novam/run1_train1s_vam.ipynb` to `run2-train1s-novam.ipynb` (it is
  run 2). His JSONs for runs 1 and 2 are received.
- [ ] **Mohamed:** rename `mohamed/result/run3-train2s-vam.ipynb` to `run6-train3s-novam.ipynb`. His JSONs
  arrived with his commit.
- [x] **Result files in the repo (done 2026-11-22):** the seven JSON files are in `Implementation/results/grid/`
  (runs 1, 2, 4, 6) and `results/stage2/` (Stage 2). `STAGE2_RESULTS.md` was written there. Not committed yet. The grid
  aggregator waits for runs 3 and 5.
- [ ] **Merge the two reviews:** Mohamed's [`STAGE_RESULTS_REVIEW.md`](STAGE_RESULTS_REVIEW.md) overlaps this
  page and is out of date on run 4 and on the intervals. Merge them, or make one point to the other.
- [x] **Stage 3 (done 2026-11-25):** all four runs are back and `STAGE3_RESULTS.md` is in `results/stage3/`. Verdict: no
  recipe SUPPORTED (section 15). Open: a second training seed of the package, and a lower consistency weight, if you want a
  second attempt (section 15).
- [ ] **Later, not before the intervals:** the README and RESULTS claims from the first run ("the archive hurts at
  3 s", "the effect reverses with duration") should be rewritten with the 8,000-trial numbers.


---

## 13. How this was made, and what I did not verify

- Every number comes from the returned notebooks and `results/first_run/results.json`. Regenerate the charts
  with `python docs/report/figures/phase_a/make_figures.py` from the `Implementation` folder.
- **Run 1's EERs** (3.15, 3.86, 7.74) were first read off a bar chart. Its JSON now confirms them, and the figure script reads them from `results/grid/results_train1s_vam.json`.
- **Not verified:** that the audio bytes match across the three dataset copies (only file lists are compared)
  and the cause of the run 5 divergence. For run 4 I checked the preset diff, config, fingerprints and
  skipped batches, and read its summary.
- **Single seed and 40 test speakers.** Run-to-run variation is unmeasured, and the trial-noise estimate
  ignores that trials share speakers.
- **Intervals** in sections 5, 9 and 11 come from the two aggregators run on copies of the seven files in
  hand. They cover Stage 2 and the run 1 / run 2 pair only. The 2 s and 3 s pairs wait for runs 3 and 5.
- **Mohamed's review notes, and I confirmed in the code,** that the frozen WavLM is put into training mode by
  `model.train()` (the frontend sets `eval()` only once, at construction). It affects every run equally, but it
  should be fixed in reruns.
- When runs 3 and 5 are rerun, redo this page's tables and charts from all nine JSON files. The first-execution numbers of runs 3 and 5 (from the notebooks) stay as "first execution".


---

## 14. A free test: averaging models

![EER of one model against the average of 2, 3 and 7 models](figures/phase_a/fig8_averaging_models.png)

We have the score of every test trial for seven models that took the same exam, so their scores can be averaged
trial by trial. That needs no training, so it is a free test. The combinations were fixed before any result
([`scripts/fuse_scores.py`](../../scripts/fuse_scores.py)): equal weights, raw cosine scores. The reference is the
control (mixed training, no archive). EER %, then the change against the control with a 95 % paired-bootstrap
interval (negative is better; a `*` means the interval excludes zero):

| System | Members | 3 s | 2 s | 1 s |
|---|---:|---|---|---|
| control (mixed, no archive) | 1 | 2.15 | 3.05 | 7.85 |
| control + archive model | 2 | 1.70 (−0.45* [−0.64, −0.18]) | 2.45 (−0.60* [−0.96, −0.34]) | 6.37 (−1.48* [−1.93, −1.06]) |
| control + gated model | 2 | 2.00 (−0.15 [−0.34, +0.19]) | 2.60 (−0.45* [−0.79, −0.20]) | 6.70 (−1.15* [−1.70, −0.70]) |
| archive model + gated model | 2 | 1.98 (−0.17 [−0.44, +0.18]) | 2.58 (−0.47* [−0.90, −0.13]) | 6.80 (−1.05* [−1.64, −0.49]) |
| the 3 mixed-length models | 3 | 1.78 (−0.37* [−0.58, −0.08]) | 2.22 (−0.82* [−1.18, −0.55]) | 5.97 (−1.88* [−2.36, −1.40]) |
| control + the fixed-length no-archive models | 4 | 1.92 (−0.22 [−0.44, +0.10]) | 2.35 (−0.70* [−1.05, −0.44]) | 6.23 (−1.62* [−2.09, −1.05]) |
| control + the 1 s no-archive specialist | 2 | 2.45 (+0.30* [+0.08, +0.59]) | 3.02 (−0.02 [−0.35, +0.25]) | 6.60 (−1.25* [−1.75, −0.85]) |
| all models found | 7 | 1.82 (−0.32* [−0.51, −0.03]) | 2.20 (−0.85* [−1.18, −0.55]) | 5.70 (−2.15* [−2.64, −1.64]) |

- **The size of the gain.** At 1 s the three mixed-length models give 5.97 % averaged against
  7.85 % for the best one (−24 %); two models already give −1.05 to −1.48 points. At 2 s the
  trio is −27 %, at 3 s −17 %.
- **Where it is not significant:** control + gated model at 3 s, archive model + gated model at 3 s, control + the fixed-length no-archive models at 3 s, control + the 1 s no-archive specialist at 2 s. Everywhere else the interval excludes zero.
- **Naive mixing can hurt.** The control plus the 1 s specialist is better at 1 s but **worse at 3 s** (+0.30*): a
  model that is weak at a length drags the average down there.
- **What it means (INFERENCE, now backed by the seed test below).** A large part of a single model's error is random
  variation between training runs, not something the data cannot teach. That is the kind of error that distillation,
  augmentation and averaging can reduce, and it means a single-run difference of 0.5 points at 1 s may be luck.
  Stage 3 therefore includes a **control rerun** ([`STAGE3_PLAN.md`](../plan/STAGE3_PLAN.md)).
- **What it is not.** An ensemble costs one pass per member at test time (the frozen WavLM pass can be shared, only
  the heads repeat). It is a system-level gain, not a new model.
- Full output: [`results/fusion/FUSION_RESULTS.md`](../../results/fusion/FUSION_RESULTS.md).

**Two seeds of the same recipe (measured 2026-11-23).** The members above differ in archive and clip length, so part
of their diversity was by design. Stage 3's control again is the **same recipe** as the control, retrained with
another training seed on the same exam ([`results/stage3/`](../../results/stage3/), output in
[`results/fusion_seeds/`](../../results/fusion_seeds/FUSION_RESULTS.md)):

| EER % | 3 s | 2 s | 1 s |
|---|---:|---:|---:|
| control, seed 1234 | 2.15 | 3.05 | 7.85 |
| control again, seed 4321 | 1.92 | 2.65 | 7.51 |
| difference from the seed alone | −0.22 [−0.53, +0.13] | −0.40 [−0.84, +0.00] | −0.34 [−0.93, +0.38] |
| **average of the two seeds** | **1.65** (−0.50* [−0.75, −0.28]) | **2.22** (−0.82* [−1.20, −0.58]) | **6.20** (−1.65* [−2.09, −1.15]) |

- **Luck moves a single run by 0.2 to 0.4 points**, but none of the three differences is significant on its own
  (one interval just touches zero), so the seed gap is the size of the trial noise.
- **Averaging the two seeds is a much bigger step than either single gap:** 6.20 % at 1 s, against 7.85 % and 7.51 %.
  The two score vectors correlate at 0.90 at 1 s, so the models make different errors even when their EERs are alike.
- **The archive was not the source of the diversity.** Two seeds of one recipe (6.20 / 2.22 / 1.65) do about as well as
  the three models that differ in archive setting (5.97 / 2.22 / 1.78). Most of the gain is training randomness.
- **What it means (INFERENCE).** A single trained model carries a large random component at 1 s. A recipe that
  reduces it inside one model (Stage 3), or averaging seeds, is where the headroom is.


---

## 15. Stage 3: consistency and speed perturbation

![Stage 3: EER by test length for the five models](../../results/stage3/stage3_results.png)

The rule was written before any result ([`STAGE3_PLAN.md`](../plan/STAGE3_PLAN.md), section 5): a recipe is SUPPORTED if it
is at least 0.5 points better at 1 s than **both** controls, with the interval below zero, and significantly worse nowhere.
All five models trained on mixed 1-3 s clips with no archive, took the same exam, 12 epochs, 0 skipped batches, T4.

| EER % | 3 s | 2 s | 1 s | training |
|---|---:|---:|---:|---:|
| control, seed 1234 (Stage 2) | 2.15 | 3.05 | 7.85 | 103 min |
| control again, seed 4321 | **1.92** | 2.65 | 7.51 | 101 min |
| consistency only | 3.21 | 4.61 | 10.11 | 183 min |
| speed perturbation only | 2.41 | 3.15 | **7.44** | 102 min |
| consistency + speed perturbation (the package) | **1.70** | **2.45** | 7.64 | 178 min |

Each recipe minus each control (negative is better; `*` = the interval excludes zero), from `aggregate_stage3.py`:

| Recipe | Against | 1 s | 2 s | 3 s |
|---|---|---|---|---|
| consistency only | seed 1234 | +2.26* [+1.55, +3.01] | +1.56* [+1.00, +1.94] | +1.06* [+0.70, +1.44] |
| consistency only | seed 4321 | +2.60* [+1.88, +3.30] | +1.96* [+1.45, +2.35] | +1.29* [+0.95, +1.64] |
| speed only | seed 1234 | −0.41 [−1.01, +0.28] | +0.10 [−0.35, +0.48] | +0.26 [−0.08, +0.63] |
| speed only | seed 4321 | −0.08 [−0.76, +0.51] | +0.50* [+0.05, +0.92] | +0.49* [+0.13, +0.83] |
| package | seed 1234 | −0.21 [−0.88, +0.48] | −0.60* [−1.00, −0.20] | −0.45* [−0.71, −0.08] |
| package | seed 4321 | +0.12 [−0.55, +0.73] | −0.20 [−0.60, +0.23] | −0.22 [−0.53, +0.10] |

| Recipe | Verdict | Why |
|---|---|---|
| consistency only | **NOT SUPPORTED** | significantly worse than both controls at every length |
| speed perturbation only | **NOT SUPPORTED** | significantly worse than the better control at 2 s (+0.50) and 3 s (+0.49); no gain at 1 s |
| package | **INCONCLUSIVE** | no 1 s gain against either control; no significant loss |

**What the numbers say**
- **Consistency alone hurts.** It fits the training set best of all (final accuracy 0.977, and its consistency distance fell
  from 0.248 to 0.063), yet it is the worst model on the test trials at every length.
- **Speed perturbation alone does not help at 1 s** (7.44 against 7.51) and costs about 0.5 points at 2 s and 3 s against
  the better control. Against the first control it is not significantly different anywhere, so part of that cost is the
  better luck of the seed-4321 control.
- **The package is the best model at 2 s and 3 s** (2.45 and 1.70) but beats only the first control there, not the second,
  and does nothing at 1 s, which was the point.
- **Luck alone moved a single run by 0.2 to 0.4 points** (section 14), so the 1 s differences of 0.1 to 0.4 between the
  controls and the speed-only and package models are all inside that.
- **Both recipes with speed perturbation were undertrained.** With 633 classes in 12 epochs their final training accuracy
  is 0.894 (speed only) and 0.884 (package), against 0.97 for the controls, and their loss was still falling. A longer run
  is untested, so this is a reason the result may be too pessimistic, not a finding.

**A correction to what I said when the consistency-only result arrived.** I wrote that it "collapsed the embedding space",
so that all embeddings came closer together. The scores do not show that. At 1 s the mean cosine of different-speaker pairs
for consistency only is 0.033, **lower** than the control's 0.054, not higher. What changed is the spread: both score
distributions widened (same-speaker sd 0.210 against 0.168, different-speaker sd 0.155 against 0.128), so the separation
between same and different speakers (d′) fell from 3.04 to 2.68. The package (3.15) and speed only (3.08) are at or above
the controls (3.04 and 3.02). **Why consistency alone hurts is untested.** One guess worth testing is that the weight of 5.0
is too high, since I chose it without tuning.

| 1 s test, cosine scores | same-speaker mean | different-speaker mean | same sd | different sd | d′ |
|---|---:|---:|---:|---:|---:|
| control, seed 1234 | 0.506 | 0.054 | 0.168 | 0.128 | 3.04 |
| control again, seed 4321 | 0.507 | 0.039 | 0.178 | 0.127 | 3.02 |
| consistency only | 0.527 | 0.033 | 0.210 | 0.155 | 2.68 |
| speed only | 0.539 | 0.052 | 0.185 | 0.127 | 3.08 |
| package | 0.573 | 0.051 | 0.191 | 0.136 | 3.15 |

**Averaging, with everything we now have.** The average of all 11 models found gives 1.55 / 1.90 / 5.47 % at 3 / 2 / 1 s
(−0.60*, −1.15*, −2.38* against the first control), the best numbers so far
([`results/fusion_stage3/FUSION_RESULTS.md`](../../results/fusion_stage3/FUSION_RESULTS.md)). That is a system-level gain
from running eleven models, not a recipe.

**What this means (INFERENCE).** Within the budget of 12 epochs on 211 speakers, neither idea gives a reliable gain over a
well-trained control, and the consistency loss at weight 5 does harm. The honest Stage 3 result is negative, in the same
way Stage 2 was. The odds I gave before running (50 to 60 % that at least one recipe is supported) did not come true.

**What a second attempt could test** (not run; each needs your go-ahead and should keep the same rule):
- the package with a second training seed, to see whether its 2 s and 3 s edge is real (about 3 h);
- consistency with a much lower weight, for example 0.5, on its own (about 3 h);
- speed perturbation with more epochs (about 3 h for 18 epochs).

These are choices made after seeing the results, so a win there would need its own fresh control comparison.
