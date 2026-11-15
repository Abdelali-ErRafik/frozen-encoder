# What to do — step by step

One file to upload. Nothing to paste.

---

## Step 1 — Upload

1. Go to **kaggle.com/code**
2. Click **+ New Notebook**
3. Menu: **File → Import Notebook**
4. Upload **`Implementation/notebooks/first_run/VAM_ECAPA_Kaggle_READY.ipynb`**

> The model code is inside this notebook. Do **not** upload
> `vam_ecapa_impl.py` or paste anything.

## Step 2 — Settings (right sidebar)

| Setting | Value |
|---|---|
| Accelerator | **GPU T4 x2** |
| Internet | **On** |
| Persistence | **Variables and files** |

Then **Add Data** → search `librispeech` → **Add**.

## Step 3 — Run

**Run → Run all**

---

## Step 4 — Check three things, then you can leave

### ① After ~2 minutes — the data

```
splits present: ['dev-clean', 'test-clean', 'train-clean-100', 'train-clean-360']
using train-clean-100
found 28539 audio files, 251 speaker folders
train speakers: 211   test speakers: 40 (unseen)
```
✅ **251 speakers** and **train speakers: 211**

### ② After ~4 minutes — the model

```
wrote vam_ecapa_impl.py (381 lines)
[WavLMFrontend] this transformers build returns 12 hidden states (expected 13); using 12.
total params      110.3 M
trainable params   15.9 M   (WavLM is frozen)
3 s input  -> (2, 192)
1 s input  -> (2, 192)
OK
```
✅ **381 lines** and the `[WavLMFrontend]` line — these prove the fix is loaded.
If you see **361** instead, the wrong file was uploaded.

### ③ From ~5 minutes — live progress

A line every ~20 seconds:

```
789 batches per epoch, 12 epochs

  epoch 0 | batch  101/789 | loss 5.740 | acc 0.230 |  3.2 min elapsed, ~10.8 min left
epoch  0  loss 6.1216  acc 0.204  lr 2.00e-04  11.3 min
```

Watch for: **loss going down**, **acc going up**, and **no `(skipped NNN)`**.

> The ETA on the very first line is nonsense (computed from one batch).
> It settles by batch 26.

---

## Step 5 — The checkpoint at epoch 2 ⭐

This is the important one. After epoch 2 the notebook runs a quick EER test:

```
  [check] EER on 200 trials after epoch 2: 34.2%
  [check] below chance level -- training is working.
```

| Result | Meaning | Do |
|---|---|---|
| **below chance** | The embeddings carry speaker information | ✅ Leave it running |
| **WARNING: close to chance (50%)** | Learning nothing useful | ❌ Stop. Send me the log |

This takes about a minute and tells you at **~25 minutes** whether the
remaining 1.5 hours is worth spending.

---

## Step 6 — Walk away

Once epoch 2 passes the check:

1. **Save Version** (top right)
2. **Save & Run All (Commit)**
3. **Save**

It now runs on Kaggle's servers. Close the laptop. Come back in ~2 hours.

---

## Step 7 — Collect the results

When it finishes you get:

```
3 s   EER  12.40 %   minDCF 0.6133
2 s   EER  15.82 %   minDCF 0.7001
1 s   EER  23.17 %   minDCF 0.8450
```

**EER must rise as the audio gets shorter.** That is the paper's claim,
reproduced. (Your numbers will differ from the example — only the direction
matters.)

Download from the **Output** panel (right sidebar):

| File | What it is |
|---|---|
| `eer_by_duration.png` | The headline chart |
| `training_curve.png` | Loss and accuracy per epoch |
| `results.json` | Every number, for your report |
| `vam_ecapa_last.pt` | The trained model |

---

## If the session disconnects

Your checkpoint is saved every epoch, so **you do not retrain**.

1. Reopen the notebook
2. Run the cells down to the model cell
3. Run the cell titled **"OPTIONAL -- only after a disconnect"**
   ```
   resumed from epoch 11 (12 epochs trained)
   ```
4. Skip the training cell, go straight to evaluation

---

## If something fails

**Paste the whole log**, like you did before. Those logs are what located every
real bug — the layer-count mismatch, the wrong data split, the fp16 overflow.
Do not worry about interpreting the error; just copy it.

---

## For your report — three honest points

**1. The architecture is faithful.** TVAMSP, the Vector Archive with the
paper's own `G = 4` and `l₂ = 149`, the residual add, frozen WavLM with
learned layer weights, AAM-Softmax, 192-d embeddings.

**2. The scale is not, deliberately.** The paper uses VoxCeleb2: 5,994
speakers, ~2,000 hours, three training stages. This uses LibriSpeech: 211
speakers, ~100 hours, one stage. **The absolute EER is worse than the paper's
8.33%, and that is expected.** What this reproduces is the **trend**, which is
the paper's actual claim.

**3. The ablation is a cheaper variant.** The paper does not say whether it
retrained for Table 4 (the numbers suggest it did); here the archive is bypassed
at inference. Say which one you ran.
