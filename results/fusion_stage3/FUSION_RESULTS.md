# Averaging models: a free test

11 models that took the same exam (8000 trials, 40 unseen speakers; fingerprints `5d7e7a109892` / `d3cf7dfe856e`). Scores are averaged trial by trial, equal weights, raw cosine.

### EER (%), and the change against the control with a 95% paired-bootstrap interval

A `*` means the whole interval is on one side of zero. Negative means the average is better.

| system | members | 1 s | 2 s | 3 s |
|---|---:|---|---|---|
| control (mixed, no archive) | 1 | 7.85 | 3.05 | 2.15 |
| control + archive model | 2 | 6.37  (-1.48* [-1.93, -1.06]) | 2.45  (-0.60* [-0.96, -0.34]) | 1.70  (-0.45* [-0.64, -0.18]) |
| control + gated model | 2 | 6.70  (-1.15* [-1.70, -0.70]) | 2.60  (-0.45* [-0.79, -0.20]) | 2.00  (-0.15 [-0.34, +0.19]) |
| archive model + gated model | 2 | 6.80  (-1.05* [-1.64, -0.49]) | 2.58  (-0.47* [-0.90, -0.13]) | 1.98  (-0.17 [-0.44, +0.18]) |
| the 3 mixed-length models | 3 | 5.97  (-1.88* [-2.36, -1.40]) | 2.22  (-0.82* [-1.18, -0.55]) | 1.78  (-0.37* [-0.58, -0.08]) |
| control + the fixed-length no-archive models | 4 | 6.23  (-1.62* [-2.09, -1.05]) | 2.35  (-0.70* [-1.05, -0.44]) | 1.92  (-0.22 [-0.44, +0.10]) |
| control + the 1 s no-archive specialist | 2 | 6.60  (-1.25* [-1.75, -0.85]) | 3.02  (-0.02 [-0.35, +0.25]) | 2.45  (+0.30* [+0.08, +0.59]) |
| the control twice (training seeds 1234 and 4321) | 2 | 6.20  (-1.65* [-2.09, -1.15]) | 2.22  (-0.82* [-1.20, -0.58]) | 1.65  (-0.50* [-0.75, -0.28]) |
| all models found | 11 | 5.47  (-2.38* [-2.91, -1.89]) | 1.90  (-1.15* [-1.49, -0.81]) | 1.55  (-0.60* [-0.79, -0.28]) |

### The members

- **control (mixed, no archive)**: mixed_novam
- **control + archive model**: mixed_novam, mixed_vam
- **control + gated model**: mixed_novam, mixed_gate
- **archive model + gated model**: mixed_vam, mixed_gate
- **the 3 mixed-length models**: mixed_novam, mixed_vam, mixed_gate
- **control + the fixed-length no-archive models**: mixed_novam, train1s_novam, train2s_novam, train3s_novam
- **control + the 1 s no-archive specialist**: mixed_novam, train1s_novam
- **the control twice (training seeds 1234 and 4321)**: mixed_novam, mixed_novam_seed4321
- **all models found**: mixed_gate, mixed_novam, mixed_novam_dist, mixed_novam_dist_sp, mixed_novam_seed4321, mixed_novam_sp, mixed_vam, train1s_novam, train1s_vam, train2s_novam, train3s_novam

### Single models, for reference

| model | 1 s | 2 s | 3 s |
|---|---:|---:|---:|
| mixed_gate | 8.05 | 3.23 | 2.60 |
| mixed_novam | 7.85 | 3.05 | 2.15 |
| mixed_novam_dist | 10.11 | 4.61 | 3.21 |
| mixed_novam_dist_sp | 7.64 | 2.45 | 1.70 |
| mixed_novam_seed4321 | 7.51 | 2.65 | 1.92 |
| mixed_novam_sp | 7.44 | 3.15 | 2.41 |
| mixed_vam | 8.35 | 3.09 | 2.45 |
| train1s_novam | 8.00 | 4.17 | 3.39 |
| train1s_vam | 7.74 | 3.86 | 3.15 |
| train2s_novam | 9.95 | 3.33 | 2.40 |
| train3s_novam | 11.20 | 3.70 | 2.41 |

### What this does not cover

- The members differ in more than training luck (archive on or off, clip length), so part of their diversity is by design.
- The intervals cover which trials were drawn, not which of the 40 speakers were held out.
- An ensemble costs one pass per member at test time. It is a system-level gain, not a new model.
