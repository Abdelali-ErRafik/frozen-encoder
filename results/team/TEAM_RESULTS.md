# The team's contributions

Tested on 8000 trials from 40 unseen speakers. Fingerprints: split `5d7e7a109892`, trials `d3cf7dfe856e`.

### EER (%), with a 95 % interval over the test trials

| model | 1 s | 2 s | 3 s |
|---|---:|---:|---:|
| control (Stage 2, seed 1234) | 7.85 [7.25, 8.44] | 3.05 [2.71, 3.44] | 2.15 [1.79, 2.45] |
| control again (seed 4321) | 7.51 [6.95, 8.25] | 2.65 [2.31, 3.03] | 1.92 [1.63, 2.20] |
| Mohamed 1: large-margin fine-tuning | 7.17 [6.64, 7.75] | 2.80 [2.46, 3.20] | 1.99 [1.64, 2.30] |
| Mohamed 2: AS-norm | 7.73 [7.09, 8.30] | 2.70 [2.37, 3.06] | 1.82 [1.53, 2.13] |
| Abdellah 1: WavLM in eval mode | 6.05 [5.46, 6.58] | 2.50 [2.19, 2.89] | 1.72 [1.42, 2.02] |
| Abdellah 2: augmentation | 11.08 [10.46, 11.80] | 4.34 [3.95, 4.83] | 2.92 [2.54, 3.29] |
| Ahmed 1: 24 epochs | 7.16 [6.65, 7.76] | 3.19 [2.82, 3.61] | 2.55 [2.22, 2.93] |
| Ahmed 2: LoRA rank 8 | 7.63 [7.06, 8.28] | 2.99 [2.55, 3.34] | 2.15 [1.83, 2.48] |

### Each run minus each control (negative is better; * = interval excludes zero)

| run | against | 1 s | 2 s | 3 s |
|---|---|---:|---:|---:|
| Mohamed 1: large-margin fine-tuning | control (Stage 2, seed 1234) | -0.68* [-1.13, -0.23] | -0.25 [-0.55, +0.03] | -0.16 [-0.40, +0.13] |
| Mohamed 1: large-margin fine-tuning | control again (seed 4321) | -0.34 [-1.03, +0.25] | +0.15 [-0.25, +0.59] | +0.06 [-0.28, +0.38] |
| Mohamed 2: AS-norm | control (Stage 2, seed 1234) | -0.12 [-0.43, +0.18] | -0.35* [-0.59, -0.15] | -0.32* [-0.49, -0.10] |
| Mohamed 2: AS-norm | control again (seed 4321) | +0.21 [-0.50, +0.76] | +0.05 [-0.38, +0.45] | -0.10 [-0.40, +0.20] |
| Abdellah 1: WavLM in eval mode | control (Stage 2, seed 1234) | -1.80* [-2.44, -1.21] | -0.55* [-0.91, -0.15] | -0.43* [-0.73, -0.05] |
| Abdellah 1: WavLM in eval mode | control again (seed 4321) | -1.46* [-2.26, -0.94] | -0.15 [-0.53, +0.28] | -0.20 [-0.49, +0.13] |
| Abdellah 2: augmentation | control (Stage 2, seed 1234) | +3.22* [+2.56, +4.06] | +1.29* [+0.79, +1.81] | +0.78* [+0.39, +1.23] |
| Abdellah 2: augmentation | control again (seed 4321) | +3.56* [+2.80, +4.31] | +1.69* [+1.25, +2.21] | +1.00* [+0.56, +1.46] |
| Ahmed 1: 24 epochs | control (Stage 2, seed 1234) | -0.69* [-1.29, -0.07] | +0.14 [-0.28, +0.53] | +0.40* [+0.13, +0.76] |
| Ahmed 1: 24 epochs | control again (seed 4321) | -0.35 [-1.05, +0.25] | +0.54* [+0.13, +0.96] | +0.62* [+0.30, +0.96] |
| Ahmed 2: LoRA rank 8 | control (Stage 2, seed 1234) | -0.23 [-0.84, +0.45] | -0.06 [-0.54, +0.28] | +0.00 [-0.28, +0.34] |
| Ahmed 2: LoRA rank 8 | control again (seed 4321) | +0.11 [-0.59, +0.76] | +0.34 [-0.13, +0.66] | +0.22 [-0.10, +0.55] |

### The pre-registered check

| run | verdict | why |
|---|---|---|
| Mohamed 1: large-margin fine-tuning | **INCONCLUSIVE** | no win at 1 s that beats both controls, and no significant loss |
| Mohamed 2: AS-norm | **INCONCLUSIVE** | no win at 1 s that beats both controls, and no significant loss |
| Abdellah 1: WavLM in eval mode | **SUPPORTED** | at least 0.5 points better at 1 s than both controls, with intervals below zero, and worse nowhere |
| Abdellah 2: augmentation | **NOT SUPPORTED** | worse than the control (Stage 2, seed 1234) at 1 s; worse than the control (Stage 2, seed 1234) at 2 s; worse than the control (Stage 2, seed 1234) at 3 s; worse than the control again (seed 4321) at 1 s; worse than the control again (seed 4321) at 2 s; worse than the control again (seed 4321) at 3 s |
| Ahmed 1: 24 epochs | **NOT SUPPORTED** | worse than the control (Stage 2, seed 1234) at 3 s; worse than the control again (seed 4321) at 2 s; worse than the control again (seed 4321) at 3 s |
| Ahmed 2: LoRA rank 8 | **INCONCLUSIVE** | no win at 1 s that beats both controls, and no significant loss |

### Inside a run: before against after, same embeddings (batched)

| run | comparison | 1 s | 2 s | 3 s |
|---|---|---:|---:|---:|
| Mohamed 1: large-margin fine-tuning | after LMFT minus before | -0.60* [-1.13, -0.23] | -0.25 [-0.58, +0.03] | -0.18 [-0.40, +0.13] |
| Mohamed 2: AS-norm | AS-norm minus raw scores | -0.11 [-0.43, +0.18] | -0.38* [-0.59, -0.15] | -0.34* [-0.49, -0.10] |

### What this does not cover

- **Training luck.** Each recipe is one run; the two controls measure luck for the control only.
- **Speaker luck.** Every trial comes from the same 40 held-out speakers.
- **Six recipes were tried.** If only one is SUPPORTED, and only just, repeat it with another seed.
