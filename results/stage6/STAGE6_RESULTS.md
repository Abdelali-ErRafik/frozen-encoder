# Stage 6: feature completion with a fair baseline, and which part of train mode hurts

Exam fingerprints: split `5d7e7a109892`, trials `d3cf7dfe856e`. `*` = 95 % interval of the difference excludes zero. Rules: this script's docstring, fixed before any Stage 6 result.

## R1: feature completion with a baseline trained in eval mode (run 1)

| system | 1 s | 2 s | 3 s |
|---|---:|---:|---:|
| baseline, WavLM train mode (old) | 7.63 | 2.58 | 1.55 |
| completion on it (old) | 5.92 | 2.58 | 1.55 |
| baseline, WavLM eval mode (new) | 4.66 | 1.45 | 0.84 |
| completion on it (new) | 4.47 | 1.45 | 0.84 |

| difference | 1 s | 2 s | 3 s |
|---|---:|---:|---:|
| completion minus its baseline (new, the R1 test) | -0.19 [-0.38, +0.05] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| completion minus its baseline (old) | -1.70* [-2.14, -1.29] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| eval-mode baseline minus train-mode baseline (the fix alone) | -2.96* [-3.55, -2.46] | -1.13* [-1.41, -0.79] | -0.71* [-0.91, -0.39] |
| new completion minus old completion | -1.45* [-1.93, -0.97] | -1.13* [-1.41, -0.79] | -0.71* [-0.91, -0.39] |

**R1: GONE** (completion minus its eval-mode baseline at 1 s: -0.19 [-0.38, +0.05])

Baseline WavLM eval mode recorded: `None`. The 2-3 s rows of the completion system equal its baseline by construction (the module is bypassed at 2 s and above).

## R2: which part of WavLM's train mode hurts? (runs 2-4, seed 1234, archive off)

| WavLM noise while training | 1 s | 2 s | 3 s | 1 s vs all off | 1 s vs all on | share of the gap |
|---|---:|---:|---:|---:|---:|---:|
| all on (old setting) | 7.85 | 3.05 | 2.15 | | | 100 % |
| only dropout | 6.17 | 2.31 | 1.62 | +0.12 [-0.35, +0.78] | -1.68* [-2.31, -1.01] | 7 % |
| only layerdrop | 6.84 | 2.58 | 2.15 | +0.79* [+0.19, +1.29] | -1.01* [-1.77, -0.48] | 44 % |
| only mask | 8.59 | 3.73 | 2.65 | +2.54* [+1.93, +3.25] | +0.74* [+0.15, +1.39] | 141 % |
| all off (the fix) | 6.05 | 2.50 | 1.72 | | | 0 % |

- **dropout: NOT A CAUSE**
- **layerdrop: PART CAUSE**
- **mask: UNCLEAR**

One seed per part. Shares are point estimates and do not have to add up to 100 % (the parts can interact).

## R3: does the time-masking result replicate? (run 6, training seed 4321)

| seed 4321 | 1 s | 2 s | 3 s |
|---|---:|---:|---:|
| all on (WavLM train mode) | 7.51 | 2.65 | 1.92 |
| only time masking | 7.14 | 2.85 | 2.11 |
| all off (the fix) | 6.29 | 2.36 | 1.70 |

- masking only minus all off (1 s): +0.85* [+0.35, +1.59]
- masking only minus all on (1 s): -0.38 [-1.08, +0.25]
- share of the seed-4321 gap (1.23 points): 69 %

**R3 damage vs all off: REPLICATES.  R3 worse than all on: NOT REPLICATED.  R2 verdict at seed 4321: MAIN CAUSE.**
