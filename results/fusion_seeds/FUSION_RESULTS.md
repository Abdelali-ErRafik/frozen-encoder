# Averaging models: a free test

4 models that took the same exam (8000 trials, 40 unseen speakers; fingerprints `5d7e7a109892` / `d3cf7dfe856e`). Scores are averaged trial by trial, equal weights, raw cosine.

### EER (%), and the change against the control with a 95% paired-bootstrap interval

A `*` means the whole interval is on one side of zero. Negative means the average is better.

| system | members | 1 s | 2 s | 3 s |
|---|---:|---|---|---|
| control (mixed, no archive) | 1 | 7.85 | 3.05 | 2.15 |
| control + archive model | 2 | 6.37  (-1.48* [-1.93, -1.06]) | 2.45  (-0.60* [-0.96, -0.34]) | 1.70  (-0.45* [-0.64, -0.18]) |
| control + gated model | 2 | 6.70  (-1.15* [-1.70, -0.70]) | 2.60  (-0.45* [-0.79, -0.20]) | 2.00  (-0.15 [-0.34, +0.19]) |
| archive model + gated model | 2 | 6.80  (-1.05* [-1.64, -0.49]) | 2.58  (-0.47* [-0.90, -0.13]) | 1.98  (-0.17 [-0.44, +0.18]) |
| the 3 mixed-length models | 3 | 5.97  (-1.88* [-2.36, -1.40]) | 2.22  (-0.82* [-1.18, -0.55]) | 1.78  (-0.37* [-0.58, -0.08]) |
| the control twice (training seeds 1234 and 4321) | 2 | 6.20  (-1.65* [-2.09, -1.15]) | 2.22  (-0.82* [-1.20, -0.58]) | 1.65  (-0.50* [-0.75, -0.28]) |
| all models found | 4 | 6.00  (-1.85* [-2.38, -1.36]) | 2.00  (-1.05* [-1.40, -0.76]) | 1.55  (-0.60* [-0.83, -0.33]) |

### The members

- **control (mixed, no archive)**: mixed_novam
- **control + archive model**: mixed_novam, mixed_vam
- **control + gated model**: mixed_novam, mixed_gate
- **archive model + gated model**: mixed_vam, mixed_gate
- **the 3 mixed-length models**: mixed_novam, mixed_vam, mixed_gate
- **the control twice (training seeds 1234 and 4321)**: mixed_novam, mixed_novam_seed4321
- **all models found**: mixed_gate, mixed_novam, mixed_novam_seed4321, mixed_vam

### Single models, for reference

| model | 1 s | 2 s | 3 s |
|---|---:|---:|---:|
| mixed_gate | 8.05 | 3.23 | 2.60 |
| mixed_novam | 7.85 | 3.05 | 2.15 |
| mixed_novam_seed4321 | 7.51 | 2.65 | 1.92 |
| mixed_vam | 8.35 | 3.09 | 2.45 |

### What this does not cover

- The members differ in more than training luck (archive on or off, clip length), so part of their diversity is by design.
- The intervals cover which trials were drawn, not which of the 40 speakers were held out.
- An ensemble costs one pass per member at test time. It is a system-level gain, not a new model.
