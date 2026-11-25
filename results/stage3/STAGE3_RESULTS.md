# Stage 3: long-to-short consistency and speed perturbation

5 of 5 models, all trained on mixed 1-3 s clips with no archive and tested on 8000 trials from 40 unseen speakers. Fingerprints: split `5d7e7a109892`, trials `d3cf7dfe856e`.

### EER (%), with a 95% interval over the test trials

| model | 1 s | 2 s | 3 s |
|---|---:|---:|---:|
| control (Stage 2, seed 1234) | 7.85 [7.25, 8.44] | 3.05 [2.71, 3.44] | 2.15 [1.79, 2.45] |
| control again (seed 4321) | 7.51 [6.95, 8.25] | 2.65 [2.31, 3.03] | 1.92 [1.63, 2.20] |
| consistency only | 10.11 [9.45, 10.88] | 4.61 [4.07, 5.03] | 3.21 [2.79, 3.60] |
| speed perturbation only | 7.44 [6.91, 8.06] | 3.15 [2.79, 3.56] | 2.41 [2.04, 2.74] |
| consistency + speed perturbation | 7.64 [7.05, 8.25] | 2.45 [2.12, 2.83] | 1.70 [1.44, 2.03] |

### How much does luck alone move a number?

The same recipe, retrained with another seed, minus the first control (a `*` means the whole interval is on one side of zero):

| | 1 s | 2 s | 3 s |
|---|---:|---:|---:|
| control again minus control | -0.34 [-0.93, +0.38] | -0.40 [-0.84, +0.00] | -0.22 [-0.53, +0.13] |

Luck alone moved the EER by 0.34 points at 1 s, 0.40 at 2 s and 0.22 at 3 s. That is smaller than the gain asked for.

### Each recipe against each control

Difference in EER, recipe minus control; negative means the recipe is better. A `*` means the whole 95% interval is on one side of zero.

| recipe | against | 1 s | 2 s | 3 s |
|---|---|---:|---:|---:|
| consistency only | control (Stage 2, seed 1234) | +2.26* [+1.55, +3.01] | +1.56* [+1.00, +1.94] | +1.06* [+0.70, +1.44] |
| consistency only | control again (seed 4321) | +2.60* [+1.88, +3.30] | +1.96* [+1.45, +2.35] | +1.29* [+0.95, +1.64] |
| speed perturbation only | control (Stage 2, seed 1234) | -0.41 [-1.01, +0.28] | +0.10 [-0.35, +0.48] | +0.26 [-0.08, +0.63] |
| speed perturbation only | control again (seed 4321) | -0.08 [-0.76, +0.51] | +0.50* [+0.05, +0.92] | +0.49* [+0.13, +0.83] |
| consistency + speed perturbation | control (Stage 2, seed 1234) | -0.21 [-0.88, +0.48] | -0.60* [-1.00, -0.20] | -0.45* [-0.71, -0.08] |
| consistency + speed perturbation | control again (seed 4321) | +0.12 [-0.55, +0.73] | -0.20 [-0.60, +0.23] | -0.22 [-0.53, +0.10] |

### The pre-registered check

A recipe is SUPPORTED if it is at least 0.5 points better at 1 s than both controls (interval below zero) and significantly worse nowhere.

| recipe | verdict | why |
|---|---|---|
| consistency only | **NOT SUPPORTED** | worse than the control (Stage 2, seed 1234) at 1 s; worse than the control (Stage 2, seed 1234) at 2 s; worse than the control (Stage 2, seed 1234) at 3 s; worse than the control again (seed 4321) at 1 s; worse than the control again (seed 4321) at 2 s; worse than the control again (seed 4321) at 3 s |
| speed perturbation only | **NOT SUPPORTED** | worse than the control again (seed 4321) at 2 s; worse than the control again (seed 4321) at 3 s |
| consistency + speed perturbation | **INCONCLUSIVE** | no win at 1 s that beats both controls, and no significant loss |

**No recipe is SUPPORTED** (consistency only: NOT SUPPORTED, speed perturbation only: NOT SUPPORTED, consistency + speed perturbation: INCONCLUSIVE).

Three recipes were tried. If only one is SUPPORTED, and only just, repeat it with another training seed before believing it.

### What this does not cover

- **Training luck.** The two controls measure it for the control recipe only; every other recipe is a single run.
- **Speaker luck.** Every trial comes from the same 40 held-out speakers.
- **Domain.** LibriSpeech is clean read speech, with far fewer speakers than the paper.
