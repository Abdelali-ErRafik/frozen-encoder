# The team's contributions

Tested on 8000 trials from 40 unseen speakers. Fingerprints: split `5d7e7a109892`, trials `d3cf7dfe856e`.

### EER (%), with a 95 % interval over the test trials

| model | 1 s | 2 s | 3 s |
|---|---:|---:|---:|
| control (Stage 2, seed 1234) | 7.85 [7.25, 8.44] | 3.05 [2.71, 3.44] | 2.15 [1.79, 2.45] |
| control again (seed 4321) | 7.51 [6.95, 8.25] | 2.65 [2.31, 3.03] | 1.92 [1.63, 2.20] |
| Mohamed 1: large-margin fine-tuning | 7.17 [6.64, 7.75] | 2.80 [2.46, 3.20] | 1.99 [1.64, 2.30] |

### Each run minus each control (negative is better; * = interval excludes zero)

| run | against | 1 s | 2 s | 3 s |
|---|---|---:|---:|---:|
| Mohamed 1: large-margin fine-tuning | control (Stage 2, seed 1234) | -0.68* [-1.13, -0.23] | -0.25 [-0.55, +0.03] | -0.16 [-0.40, +0.13] |
| Mohamed 1: large-margin fine-tuning | control again (seed 4321) | -0.34 [-1.03, +0.25] | +0.15 [-0.25, +0.59] | +0.06 [-0.28, +0.38] |

### The pre-registered check

| run | verdict | why |
|---|---|---|
| Mohamed 1: large-margin fine-tuning | **INCONCLUSIVE** | no win at 1 s that beats both controls, and no significant loss |

### Inside a run: before against after, same embeddings (batched)

| run | comparison | 1 s | 2 s | 3 s |
|---|---|---:|---:|---:|
| Mohamed 1: large-margin fine-tuning | after LMFT minus before | -0.60* [-1.13, -0.23] | -0.25 [-0.58, +0.03] | -0.18 [-0.40, +0.13] |

### What this does not cover

- **Training luck.** Each recipe is one run; the two controls measure luck for the control only.
- **Speaker luck.** Every trial comes from the same 40 held-out speakers.
- **Six recipes were tried.** If only one is SUPPORTED, and only just, repeat it with another seed.
