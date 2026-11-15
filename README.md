# VAM-ECAPA — Implementation

Reproduction of **Kang, H., Cho, M. & Kim, C. (2026)**,
*"Beyond Short Segments: Expanding Speaker Embeddings with Vector Archives"*,
Interspeech 2026, Sydney.

---

## Layout

Run every command below from this folder (`Implementation/`).

| Folder | What is in it |
|---|---|
| `src/` | `vam_ecapa_impl.py`, the model code |
| `notebooks/` | `VAM_ECAPA_Grid_Kaggle.ipynb` (the master notebook for the teacher's experiment), `VAM_ECAPA_Presentation.ipynb` (read first), `runs/` (one preset notebook per person per run), `first_run/` (the original single-run notebooks: Kaggle, Colab and their `_READY` versions) |
| `scripts/` | `demo.py`, `get_demo_audio.py`, `aggregate_grid.py`, `aggregate_stage2.py`. `build/` regenerates the notebooks. `kaggle_helpers/` holds old paste-in cells |
| `tests/` | `test_shapes.py` (35 checks), `test_overfit.py`, `test_demo_setup.py`, `smoke_test_grid.py` (end to end, on CPU, no data) |
| `results/` | `first_run/`: our first model's numbers and figures (the 441 MB checkpoint goes here too, git-ignored). `grid/` and `stage2/`: where the team's result files go |
| `docs/` | `plan/` (the team plan, how we work on GitHub, the AI-use protocol, each person's AI log), `report/` (RESULTS.md and the four report sections), `howto/` (run guides, reusable prompt), `guide.html` |

## How to run

**The team experiment** (train on 1, 2, 3 s, with and without the archive): each person
opens their own notebook in `notebooks/runs/<name>/`. Read `docs/plan/GRID_PLAN.md` first.

**Our first model** (one run): follow `docs/howto/HOW_TO_RUN_KAGGLE.md` (or
`docs/howto/HOW_TO_RUN.md` for Colab), with the notebooks in `notebooks/first_run/`.

**Kaggle is recommended**, for two concrete reasons:

- **LibriSpeech is pre-hosted** — attach it in one click instead of
  re-downloading 6 GB every time the runtime resets. That download is the
  slowest and least reliable step in the pipeline.
- **Sessions run headless for 9–12 h** via *Save & Run All*, so you can close
  the laptop during the ~2 h of training. Colab needs the tab open and alive.

The two first-run notebooks are generated from `scripts/build/build_notebook.py`, so
the model, training and evaluation code is **identical**. Only three cells differ: the
checkpoint directory, the data source, and how `vam_ecapa_impl.py` is imported.

The grid notebook is built from the Kaggle one, and the per-person notebooks from the
grid one, so rebuild in this order after changing anything:

```bash
python scripts/build/build_notebook.py          # first_run/ (both)
python scripts/build/build_notebook.py kaggle   # just one
python scripts/build/build_grid_notebook.py     # the master grid notebook
python scripts/build/build_run_notebooks.py     # the nine per-person notebooks
```

---

## The architecture

```
raw audio
   ↓
WavLM-Base+  (frozen, learned weighted sum over layers)
   ↓  per-frame features, 768-d
┌───────────── TVAMSP ─────────────┐   ← the paper's contribution
│  1. Transformer layer   → O₁      │
│  2. Vector Archive Map  → O₂      │
│  3. ASP broadcast       → O₃      │
└───────────────────────────────────┘
   ↓
ECAPA-TDNN  →  192-d embedding  →  cosine scoring  →  EER
```

**The Vector Archive** (`VectorArchiveMapping` in `vam_ecapa_impl.py`) is the
mechanism the paper is about. A learnable Library of shape `(G, l₂, D)` stores
canonical patterns of information-rich speech. Short, sparse frames query it,
and what comes back is **added** to them:

```
K_agg = Σ_g K_g ,  V_agg = Σ_g V_g          (Eq. 1)
Â = softmax(Q·K_aggᵀ / τ)                    (Eq. 2)
O₂ = Â·V_agg + O₁                            (Eq. 4)
```

The `+ O₁` matters: the archive only ever adds evidence, it never replaces the
original frame.

It is **not** cross-attention. Keys and Values come from a learned parameter,
not from a second input sequence — which is why the reference is always
complete even when only one second of audio arrived.

### Hyperparameters taken directly from the paper (§4.2)

| | Value | Why |
|---|---|---|
| `G` (archives) | **4** | "set empirically to G = 4 for the best trade-off" |
| `l₂` (vectors per archive) | **149** | = 3 s at WavLM's 50 Hz frame rate — the duration at which the backbone is most stable |
| Embedding | **192-d** | §3.3 |
| Loss | **AAM-Softmax** (m=0.2, s=30) | §4.2 |

---

## What is faithful, and what is not

### Reproduced faithfully
- TVAMSP architecture and all three sub-components
- The Vector Archive mechanism, including the residual add and the G-summation
- The paper's own `G = 4`, `l₂ = 149`
- Frozen WavLM with learned layer weighting (SUPERB recipe, §3.1)
- AAM-Softmax, 192-d embeddings, cosine scoring, EER + minDCF
- **The headline experiment**: one model, evaluated at 1 s / 2 s / 3 s

### Deliberately scaled down

| | Paper | Here | Why |
|---|---|---|---|
| Training data | VoxCeleb2 — 5,994 speakers, ~2,000 h | LibriSpeech train-clean-100 — 211 train speakers, ~100 h | VoxCeleb needs a registration-gated download; LibriSpeech fetches directly in Colab |
| Test data | VoxCeleb1 (O / E / H) | 40 held-out LibriSpeech speakers, unseen in training | Same disjoint-speaker protocol, smaller scale |
| Training recipe | 3 stages (pre-train → fine-tune → large-margin) | 1 stage, ~12 epochs | Colab session limits |
| Audio domain | in-the-wild interviews | clean read audiobooks | consequence of the dataset swap |

---

## How to read the results — important

**The absolute EER will be worse than the paper's 8.33%, and that is expected.**
Far less data, far fewer speakers, a fraction of the training. The numbers are
**not comparable** to the paper and should not be presented as if they were.

LibriSpeech is also *clean read speech*, which is an easier verification task
than VoxCeleb's noisy in-the-wild audio — another reason a direct comparison
would be meaningless in either direction.

**What this reproduction can legitimately show is the trend**: EER rises sharply
as test audio gets shorter. That trend is the paper's actual claim, and it is
what the duration experiment measures.

---

## Verification

The notebook follows a deliberate order — cheap checks before expensive ones.

| Step | Checks | Status |
|---|---|---|
| 1. Shapes | 35 checks: module outputs, 192-d embedding, gradient reaches the archive, the paper's behaviour unchanged, the gate | **passing** (`tests/test_shapes.py`) |
| 2. Can it learn? | overfit 6 synthetic speakers | **passing** — loss 4.90 → 0.0000, acc 1.00 (`tests/test_overfit.py`) |
| 3. Sanity | EER on full audio must beat 50% (chance) | run in notebook |
| 4. The claim | EER rises as duration shrinks | run in notebook |
| 5. Ablation | bypass the archive, check it degrades | run in notebook |

Run the first two locally before touching Colab:

```bash
python tests/test_shapes.py
python tests/test_overfit.py
python tests/smoke_test_grid.py     # the whole grid notebook and aggregators, ~minutes, CPU
```

Step 1 catches wiring errors for free. Step 2 catches a model that is
structurally fine but cannot learn — which no amount of GPU time would fix.

### One caveat on the ablation

The paper does not say whether it retrained for its Table 4 variants (the numbers
suggest it did). The notebook bypasses the archive **at inference** instead, which
is much cheaper but not the same experiment. If you report it, say which one you did.

---

## Citation

> Kang, H., Cho, M., & Kim, C. (2026). *Beyond Short Segments: Expanding
> Speaker Embeddings with Vector Archives.* Interspeech 2026, Sydney.
