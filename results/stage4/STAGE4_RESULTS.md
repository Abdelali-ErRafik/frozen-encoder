# Stage 4: removing the luck of one training run

Tested on 8000 trials from 40 unseen speakers. Fingerprints: split `5d7e7a109892`, trials `d3cf7dfe856e`.

### Main results against the controls (EER %, 95 % interval over the test trials)

| model | 1 s | 2 s | 3 s |
|---|---:|---:|---:|
| control (Stage 2, seed 1234) | 7.85 [7.25, 8.44] | 3.05 [2.71, 3.44] | 2.15 [1.79, 2.45] |
| control again (seed 4321) | 7.51 [6.95, 8.25] | 2.65 [2.31, 3.03] | 1.92 [1.63, 2.20] |
| contribution 1: EMA of the weights | 7.89 [7.26, 8.45] | 2.99 [2.62, 3.33] | 2.02 [1.73, 2.36] |
| contribution 2: four-head ensemble | 7.25 [6.69, 7.88] | 2.74 [2.45, 3.12] | 1.84 [1.55, 2.15] |
| contribution 3: distilled student | 7.40 [6.86, 8.07] | 2.85 [2.46, 3.24] | 2.10 [1.78, 2.46] |

### Each run's main system minus each control (negative is better; * = interval excludes zero)

| run | against | 1 s | 2 s | 3 s |
|---|---|---:|---:|---:|
| contribution 1: EMA of the weights | control (Stage 2, seed 1234) | +0.04 [-0.25, +0.28] | -0.06 [-0.28, +0.10] | -0.12 [-0.23, +0.08] |
| contribution 1: EMA of the weights | control again (seed 4321) | +0.37 [-0.35, +0.96] | +0.34 [-0.10, +0.73] | +0.10 [-0.23, +0.45] |
| contribution 2: four-head ensemble | control (Stage 2, seed 1234) | -0.60 [-1.21, +0.05] | -0.31 [-0.69, +0.08] | -0.31 [-0.56, +0.03] |
| contribution 2: four-head ensemble | control again (seed 4321) | -0.26 [-0.96, +0.28] | +0.09 [-0.25, +0.50] | -0.09 [-0.39, +0.23] |
| contribution 3: distilled student | control (Stage 2, seed 1234) | -0.45 [-1.08, +0.16] | -0.20 [-0.63, +0.16] | -0.05 [-0.34, +0.33] |
| contribution 3: distilled student | control again (seed 4321) | -0.11 [-0.74, +0.45] | +0.20 [-0.25, +0.60] | +0.18 [-0.13, +0.53] |

### The pre-registered check

| run | verdict | why |
|---|---|---|
| contribution 1: EMA of the weights | **INCONCLUSIVE** | no win at 1 s that beats both controls, and no significant loss |
| contribution 2: four-head ensemble | **INCONCLUSIVE** | no win at 1 s that beats both controls, and no significant loss |
| contribution 3: distilled student | **INCONCLUSIVE** | no win at 1 s that beats both controls, and no significant loss |

### Inside each run (batched scores, paired, no control needed)

| run | comparison | 1 s | 2 s | 3 s |
|---|---|---:|---:|---:|
| contribution 1: EMA of the weights | averaged weights minus raw weights | +0.04 [-0.28, +0.26] | -0.09 [-0.28, +0.10] | -0.14 [-0.23, +0.08] |

contribution 1: EMA of the weights, every system (EER %, batched): ema 7.87/2.99/2.02; raw 7.84/3.08/2.16

| contribution 2: four-head ensemble | ensemble minus head 0 | -0.56* [-1.20, -0.02] | -0.98* [-1.34, -0.55] | -0.69* [-0.96, -0.34] |
| contribution 2: four-head ensemble | ensemble minus head 1 | -1.29* [-1.88, -0.76] | -0.92* [-1.30, -0.51] | -0.90* [-1.20, -0.54] |
| contribution 2: four-head ensemble | ensemble minus head 2 | -0.59* [-1.13, -0.03] | -0.42* [-0.78, -0.05] | -0.56* [-0.85, -0.25] |
| contribution 2: four-head ensemble | ensemble minus head 3 | -1.33* [-1.87, -0.75] | -0.98* [-1.26, -0.54] | -0.75* [-1.09, -0.44] |

contribution 2: four-head ensemble, every system (EER %, batched): head0 7.85/3.71/2.54; head1 8.57/3.66/2.75; head2 7.87/3.16/2.41; head3 8.61/3.71/2.60; ensemble 7.29/2.74/1.85

Measured cost in contribution 2: four-head ensemble: embedding every test clip took 161 s with one head and 347 s with the four-head ensemble (x2.15); WavLM runs once in both.

| contribution 3: distilled student | student minus head 0 | -0.46 [-0.99, +0.23] | -0.41 [-0.70, +0.08] | -0.15 [-0.50, +0.18] |
| contribution 3: distilled student | student minus ensemble | -0.41 [-0.85, +0.23] | +0.18 [-0.10, +0.56] | +0.28 [-0.03, +0.56] |
| contribution 3: distilled student | ensemble minus head 0 | -0.05 [-0.69, +0.55] | -0.59* [-0.90, -0.20] | -0.43* [-0.73, -0.15] |

contribution 3: distilled student, every system (EER %, batched): head0 7.85/3.24/2.28; head1 8.63/3.55/2.44; head2 8.29/3.16/2.15; head3 8.89/2.70/1.99; ensemble 7.80/2.65/1.85; student 7.39/2.82/2.12

Measured cost in contribution 3: distilled student: embedding every test clip took 158 s with one head and 334 s with the four-head ensemble (x2.11); WavLM runs once in both.

### What this does not cover

- **Training luck.** Each Stage 4 recipe is one run; the two controls measure luck for the control only.
- **Speaker luck.** Every trial comes from the same 40 held-out speakers.
- **Batched against one-by-one.** The within-run comparisons use batched scores; the notebook prints how far they are from the main results (a few hundredths of a point in earlier runs).
