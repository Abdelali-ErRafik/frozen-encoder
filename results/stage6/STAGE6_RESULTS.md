# Stage 6: feature completion with a fair baseline, and which part of train mode hurts

Exam fingerprints: split `5d7e7a109892`, trials `d3cf7dfe856e`. `*` = 95 % interval of the difference excludes zero. Rules: this script's docstring, fixed before any Stage 6 result.

## R1: feature completion with a baseline trained in eval mode (run 1)

Run 1 result not here yet (`results/stage6/results_frozen_direct_completion_short_1s_wavlmeval.json`).

## R2: which part of WavLM's train mode hurts? (runs 2-4, seed 1234, archive off)

| WavLM noise while training | 1 s | 2 s | 3 s | 1 s vs all off | 1 s vs all on | share of the gap |
|---|---:|---:|---:|---:|---:|---:|
| all on (old setting) | 7.85 | 3.05 | 2.15 | | | 100 % |
| only dropout | PENDING | PENDING | PENDING | | | |
| only layerdrop | PENDING | PENDING | PENDING | | | |
| only mask | PENDING | PENDING | PENDING | | | |
| all off (the fix) | 6.05 | 2.50 | 1.72 | | | 0 % |

- **dropout: PENDING**
- **layerdrop: PENDING**
- **mask: PENDING**

One seed per part. Shares are point estimates and do not have to add up to 100 % (the parts can interact).
