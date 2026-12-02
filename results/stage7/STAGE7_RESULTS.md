# Stage 7: three seeds, and why time masking hurts

Rules: this script's docstring, fixed 2026-12-02 before any Stage 7 result existed. `*` = 95 % interval of the difference excludes zero. All at one second.

## S1: is the repair's effect robust across three training seeds?

### English, mixed recipe (archive off)

| training seed | train mode 1 s | eval mode 1 s | difference (eval - train) |
|---|---:|---:|---|
| 1234 | 7.85 | 6.05 | -1.80* [-2.44, -1.21] |
| 4321 | 7.51 | 6.29 | -1.23* [-1.96, -0.70] |
| 2026 | PENDING | PENDING | PENDING |

**S1: PENDING** (2 of 3 seeds have both files)

### English, direct recipe (1-s crops)

| training seed | train mode 1 s | eval mode 1 s | difference (eval - train) |
|---|---:|---:|---|
| 1234 | 7.63 | 4.66 | -2.96* [-3.55, -2.46] |
| 4321 | PENDING | PENDING | PENDING |
| 2026 | PENDING | PENDING | PENDING |

**S1: PENDING** (1 of 3 seeds have both files)

### French, plain WavLM + ECAPA

| training seed | train mode 1 s | eval mode 1 s | difference (eval - train) |
|---|---:|---:|---|
| 1234 | 13.32 | 9.41 | -3.91* [-4.59, -3.22] |
| 4321 | PENDING | PENDING | PENDING |
| 2026 | PENDING | PENDING | PENDING |

**S1: PENDING** (1 of 3 seeds have both files)

**S2: PENDING**

## M1: does the forced minimum of two masked spans explain the cost of time masking?

| seed | masking only, 2 spans (default) | masking only, 0 spans | difference (0 minus 2) | 0 spans vs all off | share of the all-on/all-off gap | M1 |
|---|---:|---:|---|---|---:|---|
| 1234 | 8.59 | 8.59 | +0.00 [+0.00, +0.00] | +2.54* [+1.93, +3.25] | 141 % | **NOT SUPPORTED** |
| 4321 | | PENDING | | | | PENDING |

**M1 overall: NOT SUPPORTED**
