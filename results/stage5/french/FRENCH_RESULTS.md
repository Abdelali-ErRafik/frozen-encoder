# Second corpus: French (MLS), WavLM eval mode vs train mode

Rule F1/F2: this script's docstring, fixed 2026-12-01 before any French eval-mode result existed. `*` = 95 % interval of the difference excludes zero. One training seed, one matched pair per model.

| model | train mode 1 s | eval mode 1 s | difference 1 s | difference 2 s | difference 3 s | minDCF 1 s (train -> eval) | F1 |
|---|---:|---:|---:|---:|---:|---:|---|
| VAM-ECAPA (archive on) | 12.76 | 10.60 | -2.16* [-2.89, -1.38] | -0.82* [-1.36, -0.33] | -0.07 [-0.53, +0.28] | 0.643 -> 0.532 | **REPEATS** |
| WavLM + ECAPA (direct) | 13.32 | 9.41 | -3.91* [-4.59, -3.22] | -1.54* [-1.98, -1.14] | -1.11* [-1.46, -0.75] | 0.646 -> 0.481 | **REPEATS** |

**F2: REPLICATES ON FRENCH**

Descriptive only (the two models differ in more than the archive): archive-model minus direct-model at 1 s.

| WavLM mode | archive minus direct, 1 s |
|---|---:|
| train | -0.56 [-1.32, +0.25] |
| eval | +1.19* [+0.53, +1.89] |
