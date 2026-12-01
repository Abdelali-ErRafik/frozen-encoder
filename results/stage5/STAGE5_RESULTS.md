# Stage 5: archive x WavLM mode x seed

8 of 8 cells present. Fingerprints: split `5d7e7a109892`, trials `d3cf7dfe856e`. `*` = 95 % interval of the difference excludes zero.

### Every cell (EER %, 1 s / 2 s / 3 s)

| archive | WavLM mode | seed | 1 s | 2 s | 3 s | source |
|---|---|---|---:|---:|---:|---|
| off | train | 1234 | 7.85 | 3.05 | 2.15 | earlier |
| off | train | 4321 | 7.51 | 2.65 | 1.92 | earlier |
| on | train | 1234 | 8.35 | 3.09 | 2.45 | earlier |
| off | eval | 1234 | 6.05 | 2.50 | 1.72 | earlier |
| off | eval | 4321 | 6.29 | 2.36 | 1.70 | run A |
| on | train | 4321 | 8.25 | 3.50 | 2.90 | run B |
| on | eval | 1234 | 6.71 | 2.30 | 1.61 | run C |
| on | eval | 4321 | 7.31 | 2.69 | 1.75 | run D |

### Q1: does the eval-mode gain repeat? (run A minus the seed-4321 control)

| 1 s | 2 s | 3 s |
|---:|---:|---:|
| -1.23* [-1.96, -0.70] | -0.29 [-0.69, +0.13] | -0.22 [-0.55, +0.10] |

**Q1: REPEATS**

### WavLM eval mode minus train mode, same archive and seed

| archive | seed | 1 s | 2 s | 3 s |
|---|---|---:|---:|---:|
| off | 1234 | -1.80* [-2.44, -1.21] | -0.55* [-0.95, -0.13] | -0.43* [-0.69, -0.03] |
| off | 4321 | -1.23* [-1.96, -0.70] | -0.29 [-0.69, +0.13] | -0.22 [-0.55, +0.10] |
| on | 1234 | -1.64* [-2.30, -1.03] | -0.79* [-1.15, -0.40] | -0.84* [-1.21, -0.60] |
| on | 4321 | -0.94* [-1.61, -0.35] | -0.81* [-1.18, -0.38] | -1.15* [-1.44, -0.75] |

### Q2: archive on minus off, WavLM in eval mode

| | 1 s | 2 s | 3 s |
|---|---:|---:|---:|
| seed 1234 | +0.66* [+0.15, +1.25] | -0.20 [-0.59, +0.10] | -0.11 [-0.41, +0.18] |
| seed 4321 | +1.03* [+0.45, +1.66] | +0.32 [-0.05, +0.63] | +0.05 [-0.23, +0.38] |

**Q2: HURTS**

### Q3: archive on minus off, WavLM in train mode

| | 1 s | 2 s | 3 s |
|---|---:|---:|---:|
| seed 1234 | +0.50 [-0.15, +1.14] | +0.04 [-0.43, +0.40] | +0.30* [+0.07, +0.74] |
| seed 4321 | +0.74* [+0.02, +1.31] | +0.85* [+0.43, +1.23] | +0.98* [+0.64, +1.28] |

**Q3: HURTS**

### Q4: archive effect in eval mode minus archive effect in train mode, at 1 s

| seed | double difference |
|---|---:|
| 1234 | +0.16 [-0.65, +1.00] |
| 4321 | +0.29 [-0.45, +1.26] |

**Q4: NO**

### Verdicts (rules fixed in this script's docstring before any Stage 5 result)

- **Q1: REPEATS**
- **Q2: HURTS**
- **Q3: HURTS**
- **Q4: NO**

