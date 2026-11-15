# How to run VAM-ECAPA on Kaggle

**Use this instead of the Colab guide.** Kaggle is the better option for this
run — see why at the bottom.

Use `VAM_ECAPA_Kaggle.ipynb` (not the Colab one — the data and checkpoint
paths are different).

Total time: **about 1.5–2 hours**, and you can close your laptop during
training.

---

## Step 1 — Account + phone verification ⚠️ REQUIRED

1. Go to **https://www.kaggle.com** and sign up / log in.
2. Click your avatar (top right) → **Settings**.
3. Scroll to **Phone Verification** and verify your number.

**You cannot use the GPU without this.** The GPU option stays greyed out
until the phone is verified. Do this first — it is the single most common
reason people get stuck.

---

## Step 2 — Upload the notebook

1. Left sidebar: **Create → Notebook**.
2. In the new notebook: **File → Import Notebook**.
3. Upload `Implementation/notebooks/first_run/VAM_ECAPA_Kaggle.ipynb`.

---

## Step 3 — Turn on the GPU

Right sidebar → **Session options** (or the ⋮ menu → *Accelerator*):

- Set **Accelerator** to **GPU T4 ×2** *or* **GPU P100**. Either works.
- Set **Internet** to **On** ⚠️

**Internet must be on.** The notebook downloads WavLM from HuggingFace.
With internet off you get a confusing connection error at the model cell,
after you have already waited through data indexing.

> Your quota: **30 GPU-hours per week**. This run uses ~2. Plenty.

---

## Step 4 — Attach the LibriSpeech dataset (no download!)

This is Kaggle's big advantage: the data is already on their servers.

1. Right sidebar → **Add Data** (or **+ Add Input**).
2. Search: `librispeech train-clean-100`
3. Pick a dataset that contains the **train-clean-100** folder, e.g.
   [bacnguyenne/librispeech-train-clean-100](https://www.kaggle.com/datasets/bacnguyenne/librispeech-train-clean-100)
   or [ujjvalpatel1003/librispeech-100h](https://www.kaggle.com/datasets/ujjvalpatel1003/librispeech-100h)
4. Click **Add**.

It mounts under `/kaggle/input/...` in seconds. **No 6 GB download.**

> **You do not need to know the exact path.** Uploaders name the top folder
> differently, so the notebook searches `/kaggle/input` for a
> `train-clean-100` directory containing numbered speaker folders. If it
> cannot find one, it tells you exactly what to do instead of failing with a
> cryptic error.

---

## Step 5 — Add the model code

`vam_ecapa_impl.py` has to be importable. Easiest way:

1. Right sidebar → **Add Data → Upload → New Dataset**.
2. Drag in `vam_ecapa_impl.py`, name it `vam-ecapa-code`, click **Create**.
3. It mounts at `/kaggle/input/vam-ecapa-code/`.

The notebook scans `/kaggle/working` and every `/kaggle/input/*` folder for
the file and adds whichever one has it to `sys.path`, printing
`module found in ...`. Unlike Colab, **this survives restarts** — you upload
it once, not every session.

---

## Step 6 — Run it

**Run → Run all**, then watch the first few cells.

### What you should see

**Setup**
```
torch 2.x.x | torchaudio 2.x.x
CUDA: True Tesla T4
checkpoints -> /kaggle/working
```
→ `CUDA: True` is the thing to check. If `False`, redo Step 3.

**Data**
```
data root: /kaggle/input/.../train-clean-100
251 speakers, 28539 utterances
train speakers: 211   test speakers: 40 (unseen)
training samples: 12660  classes: 211
1200 trials  (600 same-speaker)
```
→ 251 speakers and 28,539 utterances confirm the dataset is complete.
The 40 test speakers are **never trained on**, matching the paper's
unseen-identity protocol.

**Model**
```
total params      106.2 M
trainable params   12.2 M   (WavLM is frozen)
3 s input  -> (2, 192)
1 s input  -> (2, 192)  (short audio path works)
OK
```
→ Trainable ≪ total because WavLM is frozen, as in the paper. The shape
check runs *before* training so wiring errors cost seconds, not an hour.

**Training** (~1–2 h, one line per epoch)
```
epoch  0  loss 5.8241  acc 0.082   7.3 min
epoch  1  loss 4.1033  acc 0.241   7.1 min
...
```
→ Only one thing matters: **loss going down, accuracy going up.** Your exact
numbers will differ from these; that is fine.

### Now close your laptop 💤

Click **Save Version → Save & Run All (Commit)**.

The notebook runs **on Kaggle's servers, headless**. You can shut the lid.
Come back later and open the completed version to see all outputs.
This is the thing Colab cannot do.

---

## Step 7 — Your result

**Evaluation** — the headline:
```
3 s   EER  12.40 %   minDCF 0.6133
2 s   EER  15.82 %   minDCF 0.7001
1 s   EER  23.17 %   minDCF 0.8450
```
One model, three test durations. **EER must rise as audio gets shorter** —
that is the paper's claim, reproduced. (Numbers will differ from the example;
only the direction matters.)

**Ablation** — archive switched off:
```
3 s  no archive   EER  13.10 %   (with archive: 12.40 %)
1 s  no archive   EER  26.05 %   (with archive: 23.17 %)
```
The gap should be **bigger at 1 s than 3 s**. That is the paper's whole point:
the archive helps most when audio is short.

**Download your outputs:** right sidebar → **Output** → grab
`eer_by_duration.png` and `vam_ecapa_last.pt`. Screenshot the Summary cell.

---

## If something goes wrong

| Message | Meaning | Fix |
|---|---|---|
| GPU option greyed out | Phone not verified | Step 1 |
| `CUDA: False` | Accelerator off | Step 3, then **Run all** |
| `train-clean-100 not found` | Dataset not attached | Step 4 |
| `vam_ecapa_impl.py not found` | Code not attached | Step 5 |
| HuggingFace connection error | Internet off | Step 3 — switch **Internet → On** |
| `CUDA out of memory` | Batch too big | `batch_size=16` → `8`, then **Run all** |
| Session ended at 9/12 h | Hit session cap | Shouldn't happen (~2 h run). Resume below |

### Resuming

Checkpoints are in `/kaggle/working/vam_ecapa_last.pt`, saved every epoch.
Rerun Sections 1–3, then **instead of** the training cell:

```python
ck = torch.load(f"{CKPT_DIR}/vam_ecapa_last.pt", map_location=DEVICE)
model.load_state_dict(ck['model'])
loss_fn.load_state_dict(ck['loss_fn'])
history = ck['history']
print("resumed from epoch", ck['epoch'])
```

Then jump to Section 5. No retraining needed.

> ⚠️ `/kaggle/working` is cleared when you start a **fresh** session. To keep
> a checkpoint across sessions, download it from the **Output** panel, or
> commit the notebook (Save & Run All), which stores outputs permanently.

---

## Kaggle vs Colab — why Kaggle here

| | Colab (free) | Kaggle |
|---|---|---|
| Session | disconnects when idle; tab must stay open | **9–12 h; runs headless** |
| GPU | T4 *if available* | T4 ×2 or P100, **30 h/week guaranteed** |
| LibriSpeech | 6 GB download **every session** | **pre-hosted, attach instantly** |
| Your code file | **re-upload after every restart** | attach once, persists |
| Can you close the laptop? | No | **Yes** |

The decisive one is the data. On Colab you re-download 6 GB whenever the
runtime resets — the slowest and least reliable step in the whole pipeline.
On Kaggle it is already there.

---

## What to tell your teacher

Three honest points — say them before you are asked.

**1. The architecture is faithful.** TVAMSP, the Vector Archive with the
paper's own `G = 4` and `l₂ = 149`, the residual add, frozen WavLM with
learned layer weights, AAM-Softmax, 192-d embeddings. Implemented from §3.

**2. The training scale is not, deliberately.** The paper uses VoxCeleb2:
5,994 speakers, ~2,000 hours, three training stages. This uses LibriSpeech:
211 speakers, ~100 hours, one stage. So **the absolute EER is worse than the
paper's 8.33%, and that is expected, not a bug.** What is reproducible at
this scale is the **trend** — which is the paper's actual claim.

LibriSpeech is clean read audiobook speech; VoxCeleb is noisy in-the-wild
interviews. Different difficulty, so the numbers aren't comparable in either
direction.

**3. The ablation is a cheaper variant.** The paper does not say whether it
retrained for Table 4 (the numbers suggest it did). Here the archive is bypassed *at inference* — minutes
instead of hours, but a different experiment. Say which one you ran.

---

## Checklist

- [ ] Phone verified
- [ ] GPU on, `CUDA: True`
- [ ] **Internet: On**
- [ ] LibriSpeech attached, `data root:` printed
- [ ] `vam_ecapa_impl.py` attached, `module found in` printed
- [ ] Shape check printed `OK`
- [ ] Loss down, accuracy up
- [ ] EER rises 3 s → 2 s → 1 s
- [ ] Outputs downloaded, summary screenshotted
