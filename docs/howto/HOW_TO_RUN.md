# How to run VAM-ECAPA on Google Colab

A step-by-step guide. Total time: **about 2–3 hours**, mostly waiting.

You need: a Google account, and the two files
`VAM_ECAPA_Colab.ipynb` + `vam_ecapa_impl.py`.

---

## Step 1 — Open Colab

Go to **https://colab.research.google.com**

Sign in with your Google account.

---

## Step 2 — Upload the notebook

1. In the popup window, click the **Upload** tab.
2. Click **Browse** and choose:
   `Implementation/notebooks/first_run/VAM_ECAPA_Colab.ipynb`
3. The notebook opens.

If no popup appears: **File → Upload notebook**.

---

## Step 3 — Turn on the GPU ⚠️ DO THIS BEFORE RUNNING ANYTHING

This is the most important step. Without a GPU, training takes
**days instead of an hour**.

1. Menu: **Runtime → Change runtime type**
2. Under *Hardware accelerator*, choose **T4 GPU**
3. Click **Save**

The runtime restarts. That is normal.

**How to be sure it worked:** when you run Step 5, the output must say
`CUDA: True Tesla T4`. If it says `CUDA: False`, the GPU is not on — come
back and redo this step. The notebook also prints a loud warning.

---

## Step 4 — Upload the model code

The notebook imports `vam_ecapa_impl.py`, so that file must sit next to it.

1. Click the **folder icon** 📁 in the left sidebar.
2. Click the **upload icon** (page with an up-arrow).
3. Choose `Implementation/src/vam_ecapa_impl.py`.
4. It appears in the file list.

> ⚠️ **Colab deletes these files every time the runtime restarts.**
> If you reconnect later and get `ModuleNotFoundError: No module named
> 'vam_ecapa_impl'`, just upload it again. Nothing is broken.

---

## Step 5 — Run the cells, in order

Click a cell and press **Shift + Enter** to run it and move to the next one.
Go top to bottom. Do not skip.

Below is what each section does and what you should see.

### Section 1 — Setup (2 cells, ~2 min)

**Cell: installs + GPU check**

Expected output:
```
torch 2.x.x | torchaudio 2.x.x
CUDA: True Tesla T4
```
→ `CUDA: True` is what you are checking. If `False`, go back to Step 3.

**Cell: mount Drive**

A popup asks permission to access Google Drive. Click through and
**allow everything**. This is how checkpoints survive a disconnect.

Expected output:
```
Mounted at /content/drive
checkpoints -> /content/drive/MyDrive/vam_ecapa
```

### Section 2 — Data (4 cells, ~15 min)

**Cell: download LibriSpeech** ← the slow one

~6 GB. It will look frozen. It is not. Leave it alone.

Expected: `utterances: 28539`

**Cell: index speakers**
```
251 speakers, 28539 utterances
train speakers: 211   test speakers: 40 (unseen)
```
The 40 test speakers are **never trained on** — same disjoint-speaker
protocol as the paper.

**Cell: dataset** → `training samples: 12660  classes: 211`

**Cell: trial pairs** → `1200 trials  (600 same-speaker)`

### Section 3 — The model (2 cells, ~3 min)

**Cell: build model** — downloads WavLM from HuggingFace.
```
total params      106.2 M
trainable params   12.2 M   (WavLM is frozen)
```
→ Note trainable ≪ total. WavLM is frozen, exactly as in the paper.

**Cell: shape check**
```
3 s input  -> (2, 192)
1 s input  -> (2, 192)  (short audio path works)
OK
```
→ Both durations give a 192-d embedding. This runs **before** training on
purpose: it catches wiring errors in seconds instead of after an hour.

### Section 4 — Training (1 cell, ~1–2 hours)

This is the long one.

Output, one line per epoch:
```
epoch  0  loss 5.8241  acc 0.082   7.3 min
epoch  1  loss 4.1033  acc 0.241   7.1 min
epoch  2  loss 3.0122  acc 0.408   7.2 min
...
```

**What to check:** `loss` goes **down**, `acc` goes **up**. That is all.

The exact numbers will differ from the example above — that is fine.
What matters is the direction.

> **Budgeting your time:** look at the minutes on epoch 0 and multiply by 12.
> At ~7 min/epoch that is ~85 minutes. If one epoch takes much longer, lower
> `EPOCHS = 12` to `EPOCHS = 6` and rerun the cell. Fewer epochs means worse
> EER, but a finished run beats a run that dies at 90%.

**Keep the browser tab open and visible.** Colab disconnects idle sessions.

### Section 5 — Evaluation (2 cells, ~10 min) ← THE RESULT

**Cell: evaluate at 3 durations**
```
3 s   EER  12.40 %   minDCF 0.6133
2 s   EER  15.82 %   minDCF 0.7001
1 s   EER  23.17 %   minDCF 0.8450
```

**This is your headline result.** One model, three test durations.
EER must **rise as the audio gets shorter** — that is the paper's claim,
reproduced.

(Your numbers will not match the example. Only the *direction* matters.)

**Cell: bar chart** — saves to Drive as `eer_by_duration.png`.
Use this figure in your report.

### Section 6 — Ablation (1 cell, ~7 min)

Re-runs evaluation with the Vector Archive switched off:
```
3 s  no archive   EER  13.10 %   (with archive: 12.40 %)
1 s  no archive   EER  26.05 %   (with archive: 23.17 %)
```
→ The gap should be **bigger at 1 s than at 3 s**. That is the whole point of
the paper: the archive helps most when audio is short.

### Section 7 — Summary (1 cell, instant)

Prints the final table. **Screenshot this** — it is your result.

---

## If something goes wrong

| Message | What it means | Fix |
|---|---|---|
| `CUDA: False` | No GPU | Step 3, then **Runtime → Restart and run all** |
| `ModuleNotFoundError: vam_ecapa_impl` | Runtime restarted, file gone | Re-upload it (Step 4) |
| `CUDA out of memory` | Batch too big | In the dataset cell change `batch_size=16` → `8`. Then **Runtime → Restart**, rerun from the top |
| `NameError: name 'train_dl' is not defined` | A cell was skipped | Rerun from Section 2 downward |
| Disconnected mid-training | Colab timed out | Reconnect, rerun Sections 1–3, then load the checkpoint (below) |
| Download stuck at 0% | Normal — no progress bar | Wait. It really is ~6 GB |

### Resuming after a disconnect

Your checkpoints are safe in Drive. Rerun Sections 1, 2 and 3, then run this
in a new cell **instead of** the training cell:

```python
ck = torch.load(f"{CKPT_DIR}/vam_ecapa_last.pt", map_location=DEVICE)
model.load_state_dict(ck['model'])
loss_fn.load_state_dict(ck['loss_fn'])
history = ck['history']
print("resumed from epoch", ck['epoch'])
```

Then go straight to Section 5 (Evaluation). You do not need to retrain.

---

## What to tell your teacher

Three honest points. Say them before you are asked — it is much stronger
coming from you.

**1. The architecture is faithful.** TVAMSP, the Vector Archive with the
paper's own `G = 4` and `l₂ = 149`, the residual add, frozen WavLM with
learned layer weights, AAM-Softmax, 192-d embeddings. All implemented from
the paper's §3.

**2. The training scale is not, and deliberately so.** The paper uses
VoxCeleb2: 5,994 speakers, ~2,000 hours, three training stages. This uses
LibriSpeech: 211 speakers, ~100 hours, one stage. So **the absolute EER is
worse than the paper's 8.33%, and that is expected, not a bug.** What is
reproducible at this scale is the **trend**, and the trend is the paper's
actual claim.

LibriSpeech is also clean read audiobook speech, while VoxCeleb is noisy
in-the-wild interviews — a different difficulty altogether. The numbers are
not comparable in either direction.

**3. The ablation is a cheaper variant.** The paper does not say whether it
retrained for Table 4 (the numbers suggest it did). Here the archive is bypassed
*at inference*. It costs
minutes instead of hours, but it is a different experiment — so say which one
you ran.

---

## Checklist

- [ ] GPU enabled, `CUDA: True` confirmed
- [ ] `vam_ecapa_impl.py` uploaded
- [ ] Drive mounted
- [ ] Shape check printed `OK`
- [ ] Loss went down, accuracy went up
- [ ] EER rises from 3 s → 2 s → 1 s
- [ ] Chart saved
- [ ] Summary screenshotted
