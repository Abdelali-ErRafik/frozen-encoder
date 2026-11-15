# Plan for four people: the grid, then our contribution

Written for the four team members. Read sections 1 to 4, then follow section 5. How we
share the work on GitHub is in [`TEAM_WORKFLOW.md`](TEAM_WORKFLOW.md).

---

## 1. What the teacher asked, and what answers each point

| Teacher's request | What answers it | Status |
|---|---|---|
| Test all stages | `tests/test_shapes.py` (35 checks on every module, including that the paper's behaviour is unchanged), `tests/smoke_test_grid.py` (the whole notebook, both aggregators and the nine per-person notebooks) | done |
| Train on 1 s, 2 s, 3 s and test each at 1 s, 2 s, 3 s | The grid: `notebooks/VAM_ECAPA_Grid_Kaggle.ipynb`, and one preset copy per run in `notebooks/runs/` (section 2) | notebooks ready, runs not started |
| Train and test with and without the Vector Archive | The same grid, with `USE_ARCHIVE = False`: a separately **trained** model | notebook ready, runs not started |
| Check the results | Fingerprints prove every run took the same exam. A paired bootstrap says whether an effect is bigger than noise | ready |
| Find your contribution and get a result | Stage 2, a gated archive (section 6), confirmed only after Phase A | built and tested, runs not started |
| Problem and solution | Section 6: a problem to confirm in Phase A, a hypothesis, a test, and a success criterion fixed in advance | ready |
| Use AI assistants as a researcher, control them, prompt engineering, brainstorm Q&A on the article | [AI_RESEARCH_PROTOCOL.md](AI_RESEARCH_PROTOCOL.md) | written; the record needs your own entries |

One request is unclear to me: *"check Result (bon retrebutuion)"*. I read it as
"check that the results are trustworthy". If your teacher meant something else, say so.

---

## 2. The experiment

### The order: first the paper, then our contribution

Yes: first follow the article, then find our contribution. There are two phases, and
the second depends on what the first one measures.

**Phase A: follow the article.** Rebuild the paper's own comparison, then extend it the
way the teacher asked.

| Our run | What it is | Where it sits in the paper |
|---|---|---|
| 1: train 1 s, archive | the paper's VAM-ECAPA training length | Table 3, row 4: EER 3.271 / 4.261 / 8.342 at 3 s / 2 s / 1 s |
| 2: train 1 s, no archive | the paper's controlled baseline | Table 3, row 3: 3.169 / 4.648 / 10.346 |
| 6: train 3 s, no archive | the paper's baseline training length, but one stage only. The paper's baseline (row 1: 2.393 / 5.242 / 18.437) also used fine-tuning and large-margin stages that we skip | Table 3, row 1 (not the same recipe) |
| 3, 4, 5: train 2 s (both), train 3 s with archive | not in the paper: the teacher's extension | none |

The paper's one controlled test of the archive is rows 3 and 4 (same recipe, archive on
or off). The difference it makes at each test length, computed from the table, is
+0.102 at 3 s, -0.387 at 2 s and -2.004 at 1 s (negative means the archive helps). Runs 1
and 2 are our version of that test. They match the paper's training length (Section 4.4:
"The module is trained on 1s segments") and its one-stage recipe, but not its data: the
paper trains on VoxCeleb2, we use 251 LibriSpeech speakers. Compare the *direction and
rough size* of the gaps, not the absolute EERs.

Our first model was trained on 3 s clips, not 1 s, so it was not the paper's recipe.
That is one more reason the grid replaces it.

**Phase B: our contribution.** Only after Phase A, and only if Phase A shows a problem
worth solving (the go / no-go in section 6).

### The grid

**The grid.** Train on clips of one length, then test on three lengths. Do it for
three training lengths, with and without the archive.

| run | trained on | archive | `TRAIN_SECONDS` | `USE_ARCHIVE` | file it produces |
|---|---|---|---|---|---|
| 1 | 1 s | with | `1.0` | `True` | `results_train1s_vam.json` |
| 2 | 1 s | without | `1.0` | `False` | `results_train1s_novam.json` |
| 3 | 2 s | with | `2.0` | `True` | `results_train2s_vam.json` |
| 4 | 2 s | without | `2.0` | `False` | `results_train2s_novam.json` |
| 5 | 3 s | with | `3.0` | `True` | `results_train3s_vam.json` |
| 6 | 3 s | without | `3.0` | `False` | `results_train3s_novam.json` |

Six runs, three test lengths each: **18 EER numbers**, as two 3 x 3 tables
(with archive, without archive) plus a table of the difference.

**Do not reuse the old 3 s result.** It was measured on a smaller test set (1,200
trials). Run 5 replaces it, on the same exam as the other five.

**The archive dial (free, built into runs 1, 3 and 5).** After testing, the notebook
turns the archive's strength up and down at test time (0 = off, 1 = the paper,
1.5 = stronger) and measures every test length again. It costs no training and
about 10 minutes (my estimate). It answers the question that decides whether stage
2 is worth doing: *does the best strength depend on how long the clip is?*

**Stage 2: three more runs** with `TRAIN_SECONDS = "mixed"` (section 6).

---

## 3. Who does what

Your class presentation already split the project four ways, and the follow-up work
lines up with it. I followed that, and balanced the GPU time. Swap names freely: the
structure matters more than who holds which box.

| | Abdelali | Abdellah | Ahmed | Mohamed |
|---|---|---|---|---|
| **Presented** | choosing the paper | the problem: one second breaks the system | the architecture and the Vector Archive | the experiments, "worse on longer audio", "where we would take it next" |
| **Grid run(s)** | run 5 (3 s, with) | run 1 (1 s, with), then run 2 (1 s, without) | runs 3 and 4 (2 s, with and without) | run 6 (3 s, without) |
| **Stage-2 run** | `mixed_vam` (plain archive) | `mixed_novam` (no archive) | none (longest grid load) | `mixed_gate` (the gated archive) |
| **Owns** | collecting the six files, running the aggregators, GitHub, the AI-protocol record, the **intro and conclusion** | the **problem** section: the 1 s results and the problem-to-solution framing | the **method** section: explaining the gate and the dial against the paper's equations | the **results** and **contribution** sections |
| **GPU time (estimate)** | about 4 h | about 3.7 h | about 3.2 h | about 3.8 h |

**Why it is split this way.**
- Mohamed already presented "worse on longer audio" and "where we would take it
  next", which is exactly the problem and future work our contribution answers. He runs
  the gated model and writes it up.
- Ahmed presented how the archive works, so he is the right person to check that
  our gate really is "Equation 4 with one extra factor". That is ten lines of code in
  `TVAMSP.forward`, and he should be able to explain them in the defense.
- Abdellah presented the problem. His runs 1 and 2 are the paper's own controlled
  comparison (Table 3, rows 3 and 4). Run 1 finishes first (about an hour), so he
  also posts the first dial result.
- Abdelali coordinates, because the six small files have to end up in one place.

**What is measured and what is guessed.** A 3 s run was measured: 11.0 minutes per
epoch, 2 h 12 min in total. Every other time here is my estimate (shorter clips make
each step cheaper). The notebook prints the real time after epoch 0. If epoch 0 of a
1 s or 2 s run takes longer than 9 minutes, tell me.

**Timeline.**

    Hour 0         everyone starts a grid run (Ahmed's two runs take longest, about 3 h)
    Hour ~1        Abdellah's run 1 ends, so the first dial table exists. He posts it.
    Hour ~2.5      runs 1, 2, 5, 6 are done. Phase A check (section 6): is there a problem?
                   If yes, the stage-2 runs start as each person frees up.
    Hour ~3        Ahmed's runs 3 and 4 end. The six grid files go to Abdelali.
    Hour ~4        the three stage-2 files are in. Abdelali runs both aggregators.
    After          each owner writes their section; I update the guide, README and
                   docx from the real numbers; everyone rehearses their part.

Each person needs a Kaggle account with phone verification (Kaggle asks for it before
it allows GPU and internet). Each account has 30 GPU hours a week, so nobody comes close.

---

## 4. Rules that keep the runs comparable

Four people on four accounts will only produce comparable numbers if they follow
these. The notebook checks the first three for you.

1. **Use your own preset notebook and edit nothing** (`notebooks/runs/<your name>/`). Its
   three settings (`TRAIN_SECONDS`, `USE_ARCHIVE`, `GATE`) are already filled in.
2. **Attach the same dataset as everyone else:** `bacnguyenne/librispeech-train-clean-100`.
3. **Compare the two fingerprints with your teammates** after the data cells run. The
   notebook prints `split fingerprint` and `trial fingerprint`. They must be identical
   in every run. If yours differ, you attached a different dataset.
4. **Choose the GPU "T4", for everyone.** Different GPU models can use different numeric
   precision, which would make runs differ for a reason unrelated to the archive. The
   notebook prints `mixed precision: ...`, and it should say the same in every run.
5. **A run must end with `skipped batches: 0`.** Anything else means training was
   unstable and the run should be repeated.

---

## 5. Steps for each person

About ten minutes of clicking, then wait.

1. Go to **kaggle.com/code**, **New Notebook**, **File, Import Notebook**, and upload
   **your own notebook** from `Implementation/notebooks/runs/<your name>/` (the table is
   in [`notebooks/runs/README.md`](../../notebooks/runs/README.md)). Nothing else needs
   uploading. Take it from this repository, not from an older copy: earlier copies lack
   the dial and the stage-2 options.
2. Settings (right sidebar): **Accelerator GPU T4**, **Internet On**.
3. **Add Data**, search `librispeech train-clean-100`, add
   `bacnguyenne/librispeech-train-clean-100`.
4. Look at the cell titled **0. Configuration**. Its header says `PRESET for <your name>`
   and it shows your run's settings (section 3). Do not change anything.
5. **Run All** and watch the first cells. Check the two fingerprints (rule 3). About
   5 minutes later epoch 0 starts and prints a progress line every 25 batches.
6. After epoch 2 the notebook prints `[check] EER ... below chance level`. If it
   says `WARNING: close to chance`, stop and send the whole log.
7. To walk away: **Save Version, Save & Run All (Commit)**, then close the laptop.
8. At the end, download **`results_<run name>.json`** from the Output panel (under
   1 MB) and upload it to `results/grid/` (or `results/stage2/`) on GitHub as a pull
   request, or send it to Abdelali ([`TEAM_WORKFLOW.md`](TEAM_WORKFLOW.md), section 4).
   Anyone with a second run opens the next notebook and repeats steps 1 to 8.

If anything fails, paste the **whole** log. Every real bug in this project was found
from a complete log.

---

## 6. Stage 2: our contribution, the gated archive

A contribution is something the paper does not have. This one is built from the
paper's own words.

**The problem, as far as we know it today.** The authors name it themselves: on 3 s
clips their system does not beat a conventionally trained baseline (Table 1: 3.185%
against 2.393%), and their conclusion says the archive "may interfere with naturally rich
features". They list as future work "an adaptive architecture that adjusts the
contribution of the TVAMSP module based on input length". Today the archive applies the
same strength to every clip.

**Be careful: that gap is mostly not the archive.** The two rows of Table 1 differ in
training length (3 s against 1 s) and in training stages. The paper's controlled
comparison (Table 3, rows 3 and 4, same recipe) puts the archive's cost at 3 s at only
0.102 points (3.169 to 3.271), against a 2.004-point gain at 1 s. The rest of the 3 s
gap comes from the training recipe (rows 1 and 3 differ by 0.776). That limits what a
gate could win back at 3 s. Our own "0.75 points at 3 s" is not evidence either: it
came from switching the archive off at test time in a model trained with it, and it is
inside the sampling noise of the 1,200-trial test. The grid measures it properly (run 1
against 2, and run 5 against 6).

**The proposed solution.** Scale what the archive adds by a number between 0 and 1 that
the model computes from the clip itself:

    O2 = O1 + g x (what the archive adds)       g = sigmoid(w . [mean(O1); std(O1)] + b)

This is the paper's Equation 4 with one extra factor and 1,537 new parameters. It is
implemented in `TVAMSP` (`gate=True`) and starts near 0.5.

**Hypothesis, written before testing so it can fail:** a gated archive keeps the 1 s
gain and removes the 3 s loss. The loss may turn out to be too small to remove.

**How it is tested.** A gate can only learn about clip length if it sees clips of
different lengths, so all three models are trained on **mixed-length clips** (each
batch is 1 s, 2 s or 3 s at random) and tested at 1 s, 2 s and 3 s:

| model | `USE_ARCHIVE` | `GATE` | file |
|---|---|---|---|
| no archive (control) | `False` | `False` | `results_mixed_novam.json` |
| plain archive (the paper) | `True` | `False` | `results_mixed_vam.json` |
| **gated archive (ours)** | `True` | `True` | `results_mixed_gate.json` |

**The success criterion, fixed now.** At each test length, compare the gated model with
the better of the other two. A paired bootstrap gives a 95% interval for the difference.
`aggregate_stage2.py` applies this rule mechanically:

- **supported**: never worse at any length, and better at one or more;
- **not supported**: worse at one or more lengths;
- **inconclusive**: the same at every length.

It also reports the gate values the model chose. The mechanism check is that the average
gate at 1 s should be higher than at 3 s.

**Honest risks.** The gate may collapse to a constant, or the gain may be smaller than
the noise. Either result is reportable: it would be a negative finding on a problem
the authors name themselves.

**Go / no-go, before spending the GPU time.** Phase A gives two free checks:

1. The grid pairs (run 1 against 2, run 5 against 6): does the archive's effect change
   sign with test length, and does its 3 s cost have a confidence interval that excludes
   zero? `GRID_RESULTS.md` says "helps", "hurts" or "inside the noise" for each cell.
2. The dial (section 2): does the best strength depend on clip length?

If the 3 s cost is inside the noise in every pair and the dial shows no pattern, there is
no problem for a gate to solve. Tell me, and I will build the alternative instead
(robustness to noise, which is the paper's other stated future work). That outcome is a
finding too: the paper's weakness would be smaller than its Table 1 suggests.

**Cost.** Three runs of about 1.5 h each (my estimate), in parallel.

---

## 7. Using the AI assistant as a researcher

See [AI_RESEARCH_PROTOCOL.md](AI_RESEARCH_PROTOCOL.md): the researcher-role prompt, the
article-context and brainstorming prompts, the problem-to-solution template, the
checklist for controlling the answers, and the record of what the AI got wrong in this
project and how each error was caught. Add your own entries as you go. The record is the
evidence that you controlled the AI.

---

## 8. When the files are back

Put the six grid files in `Implementation/results/grid/`, then, from the Implementation
folder:

    python scripts/aggregate_grid.py results/grid

It refuses to combine files whose fingerprints differ. It writes `GRID_RESULTS.md` (the
tables, and for each cell whether the archive helps, hurts or is inside the noise),
`grid_lines.png`, `grid_heatmaps.png`, and `grid_dial.png`, and it says in how many of the
dial runs the pattern the gate relies on appears. It also works with fewer than six files.

For stage 2, put the three `results_mixed_*.json` files in `results/stage2/` and run:

    python scripts/aggregate_stage2.py results/stage2

It writes `STAGE2_RESULTS.md` with the verdict, the gate values, and `stage2_results.png`.
