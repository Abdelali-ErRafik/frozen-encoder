# Stage 8: other frozen encoders, French (MLS), eval mode vs train mode

Rules E1/E2: this script's docstring, fixed 2026-12-02 before any Stage 8 result existed. `*` = 95 % interval of the difference excludes zero. One training seed and one matched pair per encoder, French direct recipe (seed 1234).

| encoder | active in training mode | train mode 1 s | eval mode 1 s | difference 1 s | difference 2 s | difference 3 s | minDCF 1 s (train -> eval) | E1 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| WavLM-Base+ (existing, reference) | dropout 0.1, LayerDrop 0.05, time masking p 0.05 | 13.32 | 9.41 | -3.91* [-4.59, -3.22] | -1.54* [-1.98, -1.14] | -1.11* [-1.46, -0.75] | 0.646 -> 0.481 | REPEATS (reference) |
| HuBERT-Base | dropout 0.1, LayerDrop 0.1, time masking p 0.05 | 15.05 | 13.10 | -1.95* [-2.60, -1.30] | -0.60* [-1.08, -0.20] | +0.26 [-0.05, +0.59] | 0.577 -> 0.570 | **REPEATS** |
| wav2vec 2.0-Base | dropout 0.1, LayerDrop 0.0 (off), time masking p 0.05 | | | PENDING | | | | PENDING |
| WavLM-Large | dropout 0.1, LayerDrop 0.1, time masking p 0.075 | 10.92 | 9.29 | -1.64* [-2.09, -0.94] | -0.14 [-0.60, +0.20] | -0.26 [-0.69, +0.00] | 0.445 -> 0.387 | **REPEATS** |

**E2: PENDING (2 of 3 encoders have both files)**

Still missing: wav2vec 2.0-Base (expected files: results/stage8/french/results_mls_french_train1s_wav2vec2_ecapa.json, results/stage8/french/results_mls_french_train1s_wav2vec2_ecapa_frozeneval.json).
