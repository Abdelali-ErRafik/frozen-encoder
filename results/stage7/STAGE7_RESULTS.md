# Stage 7: three seeds, and why time masking hurts

Rules: this script's docstring, fixed 2026-12-02 before any Stage 7 result existed. `*` = 95 % interval of the difference excludes zero. All at one second.

## S1: is the repair's effect robust across three training seeds?

### English, mixed recipe (archive off)

| training seed | train mode 1 s | eval mode 1 s | difference (eval - train) |
|---|---:|---:|---|
| 1234 | 7.85 | 6.05 | -1.80* [-2.44, -1.21] |
| 4321 | 7.51 | 6.29 | -1.23* [-1.96, -0.70] |
| 2026 | 7.76 | 6.17 | -1.59* [-2.14, -0.98] |

**S1: ROBUST** (3 of 3 seeds meet the rule). Mean d = -1.54, standard deviation over seeds = 0.29, range -1.80 to -1.23.

### English, direct recipe (1-s crops)

| training seed | train mode 1 s | eval mode 1 s | difference (eval - train) |
|---|---:|---:|---|
| 1234 | 7.63 | 4.66 | -2.96* [-3.55, -2.46] |
| 4321 | 7.23 | 4.45 | -2.78* [-3.35, -2.23] |
| 2026 | 7.47 | 4.30 | -3.17* [-3.66, -2.55] |

**S1: ROBUST** (3 of 3 seeds meet the rule). Mean d = -2.97, standard deviation over seeds = 0.20, range -3.17 to -2.78.

### French, plain WavLM + ECAPA

| training seed | train mode 1 s | eval mode 1 s | difference (eval - train) |
|---|---:|---:|---|
| 1234 | 13.32 | 9.41 | -3.91* [-4.59, -3.22] |
| 4321 | 12.14 | 10.28 | -1.86* [-2.58, -1.22] |
| 2026 | 13.06 | 9.05 | -4.01* [-4.61, -3.28] |

**S1: ROBUST** (3 of 3 seeds meet the rule). Mean d = -3.26, standard deviation over seeds = 1.21, range -4.01 to -1.86.

**S2: HEADLINE ROBUST**

## M1: does the forced minimum of two masked spans explain the cost of time masking?

| seed | masking only, 2 spans (default) | masking only, 0 spans | difference (0 minus 2) | 0 spans vs all off | share of the all-on/all-off gap | M1 |
|---|---:|---:|---|---|---:|---|
| 1234 | 8.59 | 6.59 | -2.00* [-2.68, -1.41] | +0.54 [-0.00, +1.15] | 30 % | **SUPPORTED** |
| 4321 | 7.14 | 6.17 | -0.96* [-1.56, -0.38] | -0.11 [-0.60, +0.55] | -9 % | **PARTLY** |

**M1 overall: PARTLY**
