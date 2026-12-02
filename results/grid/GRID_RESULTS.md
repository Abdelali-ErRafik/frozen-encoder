# Grid results: train length x test length, with and without the archive

4 of 6 runs. Every run: 211 training speakers, 40 unseen test speakers, 8000 trials, 12 epochs. Fingerprints: split `5d7e7a109892`, trials `d3cf7dfe856e` (identical across runs).

EER in percent, lower is better. **Bold** = tested at the length it was trained on.

### With the Vector Archive

| trained on \ tested at | 1 s | 2 s | 3 s |
|---|---:|---:|---:|
| **1 s** | **7.74** | 3.86 | 3.15 |
| **2 s** | - | - | - |
| **3 s** | - | - | - |

### Without the Vector Archive (trained without it)

| trained on \ tested at | 1 s | 2 s | 3 s |
|---|---:|---:|---:|
| **1 s** | **8.00** | 4.17 | 3.39 |
| **2 s** | 9.95 | **3.33** | 2.40 |
| **3 s** | 11.20 | 3.70 | **2.41** |

### What the archive does (EER without minus EER with)

Positive means the archive helps. The interval is a paired bootstrap over the 8000 test trials (1000 resamples).

| trained on | tested at | without | with | effect | 95% interval | verdict |
|---|---|---:|---:|---:|---|---|
| 1 s | 1 s | 8.00 | 7.74 | +0.26 | [-0.39, +0.90] | inside the noise |
| 1 s | 2 s | 4.17 | 3.86 | +0.31 | [-0.13, +0.71] | inside the noise |
| 1 s | 3 s | 3.39 | 3.15 | +0.24 | [-0.13, +0.64] | inside the noise |

Across the cells compared: the archive helps in **0**, hurts in **0**, and is inside the noise in **3**.

### The archive dial

A model trained **with** the archive, tested with the archive's strength turned up or down at test time (1.0 is the paper, 0 is archive off). EER in percent; **bold** is the best strength for that test length. If the best strength differs between 1 s and 3 s, no single strength suits every clip, which is the case for a gated archive.

**Trained on 1 s clips.** Trial noise is about +/-0.60 at 1 s, +/-0.41 at 2 s, +/-0.41 at 3 s.

| strength | 1 s | 2 s | 3 s |
|---:|---:|---:|---:|
| 0 | 7.77 | 3.85 | 3.21 |
| 0.25 | 7.74 | **3.81** | 3.17 |
| 0.5 | **7.65** | 3.86 | 3.16 |
| 0.75 | 7.67 | 3.90 | **3.10** |
| 1 (paper) | 7.76 | 3.85 | 3.17 |
| 1.5 | 7.94 | 3.94 | 3.23 |

Best strength: 0.5 at 1 s, 0.25 at 2 s, 0.75 at 3 s. Turning the archive down at 3 s gains 0.07 points over the paper's 1.0 (noise about +/-0.41). This is not the pattern a gate would exploit.

Pattern the gate relies on (a lower strength beats the paper's at 3 s by more than the noise, while full or higher strength is best at 1 s): **found in 0 of 1 runs.**

### What these intervals do not cover

- **Training luck.** One training run per cell, one seed. A second run could move each number.
- **Speaker luck.** All trials come from the same 40 held-out speakers.
- **Domain.** LibriSpeech is clean read speech; the paper uses VoxCeleb. Compare the *pattern*, not the absolute values.
