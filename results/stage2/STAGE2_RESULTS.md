# Stage 2: the gated archive

3 of 3 models, all trained on mixed 1-3 s clips and tested on 8000 trials from 40 unseen speakers. Fingerprints: split `5d7e7a109892`, trials `d3cf7dfe856e`.

### EER (%), with a 95% interval over the test trials

| model | 1 s | 2 s | 3 s |
|---|---:|---:|---:|
| no archive | 7.85 [7.25, 8.44] | 3.05 [2.71, 3.44] | 2.15 [1.79, 2.45] |
| plain archive (the paper) | 8.35 [7.74, 9.00] | 3.09 [2.70, 3.46] | 2.45 [2.15, 2.86] |
| gated archive (ours) | 8.05 [7.40, 8.61] | 3.23 [2.85, 3.61] | 2.60 [2.26, 2.96] |

### Differences in EER (negative means the first model is better)

A `*` means the whole 95% interval is on one side of zero.

| comparison | 1 s | 2 s | 3 s |
|---|---:|---:|---:|
| gated minus plain archive | -0.30 [-0.93, +0.30] | +0.14 [-0.30, +0.55] | +0.15 [-0.28, +0.50] |
| gated minus no archive | +0.20 [-0.53, +0.80] | +0.18 [-0.29, +0.54] | +0.45* [+0.18, +0.84] |
| plain archive minus no archive | +0.50 [-0.15, +1.14] | +0.04 [-0.40, +0.40] | +0.30* [+0.02, +0.76] |

### The pre-registered check: gated against the better of the other two

| test length | better of the other two | gated minus that | 95% interval | verdict |
|---|---|---:|---|---|
| 1 s | no archive | +0.20 | [-0.53, +0.80] | same (inside the noise) |
| 2 s | no archive | +0.18 | [-0.29, +0.54] | same (inside the noise) |
| 3 s | no archive | +0.45 | [+0.18, +0.84] | gated worse |

**Hypothesis NOT SUPPORTED: the gated archive is worse than the better alternative at 3 s.**

### What the gate chose (1.0 would be the paper's full strength)

| test length | mean | min | max |
|---|---:|---:|---:|
| 1 s | 0.012 | 0.003 | 0.094 |
| 2 s | 0.014 | 0.005 | 0.074 |
| 3 s | 0.016 | 0.006 | 0.082 |

Mean gate at 1 s minus mean gate at 3 s: **-0.004**. A positive number means the gate opens wider for short clips, as the hypothesis expects. A number near zero means it behaves like a constant.

### What this does not cover

- **Training luck.** One training run per model, one seed.
- **Speaker luck.** Every trial comes from the same 40 held-out speakers.
- **Mixed-length training changes every model.** These three are compared with each other, not with the fixed-length grid.
