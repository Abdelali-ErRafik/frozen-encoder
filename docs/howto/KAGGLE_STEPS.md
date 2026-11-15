# Exactly what to click on Kaggle

Plain click-by-click. No icon hunting.

---

## Step 1 — Replace the notebook

Your current Kaggle notebook has the old buggy code. Two options:

### Option A — start fresh (easiest, recommended)

1. Go to **https://www.kaggle.com/code**
2. Click the blue **+ New Notebook** button (top right)
3. In the new notebook: menu bar → **File** → **Import Notebook**
4. Drag in `VAM_ECAPA_Kaggle.ipynb`, or click to browse for it
5. Click **Import**

### Option B — update the one you have

1. Open your existing notebook
2. **File → Import Notebook** → upload the new file
   *(this replaces the cells)*

Either way, your attached LibriSpeech dataset stays — you do **not** need to
re-attach it.

---

## Step 2 — The model code: paste it, don't upload it

> **Skip the file upload entirely.** This is more reliable and survives
> session restarts. Kaggle moves its upload button between UI versions,
> which is why "click the folder icon" is unhelpful advice.

1. Open `Implementation/scripts/kaggle_helpers/PASTE_THIS_FIRST.py` in VS Code (or Notepad)
2. Select **everything**: `Ctrl + A`, then `Ctrl + C`
3. In your Kaggle notebook, scroll to the cell that starts with:
   ```
   # Find vam_ecapa_impl.py wherever it was attached...
   ```
4. Hover **just above** that cell → click **+ Code**
5. Click into the new empty cell and press `Ctrl + V`

You now have a cell that writes the module to disk itself. Nothing to upload.

**When you run it you should see:**
```
wrote vam_ecapa_impl.py  (328 lines)
```

### Where the cell has to go

```
  ...
  cell:  1200 trials  (600 same-speaker)
  ───────────────────────────────────────
  cell:  ← PASTE THE NEW CELL HERE
  ───────────────────────────────────────
  cell:  # Find vam_ecapa_impl.py ...
         from vam_ecapa_impl import VAMECAPA, ...
  ...
```

Order matters: the file has to exist **before** the import runs.

---

## Step 3 — Confirm your settings

Right sidebar:

- **Accelerator**: `GPU T4 x2` or `GPU P100`
- **Internet**: `On` ← needed for WavLM (378 MB)
- **Input**: LibriSpeech should already be listed

---

## Step 4 — Run

Menu: **Run** → **Run all**

### What you should see

```
torch 2.11.0+cu128 | torchaudio 2.11.0+cu128
CUDA: True Tesla T4
checkpoints -> /kaggle/working

using train-clean-100                          ← split fix working
data root: /kaggle/input/.../train-clean-100
found 28539 audio files, 251 speaker folders
251 speakers, 28539 utterances
train speakers: 211   test speakers: 40 (unseen)
training samples: 12660  classes: 211
1200 trials  (600 same-speaker)

wrote vam_ecapa_impl.py  (328 lines)          ← paste cell working

total params      106.2 M
trainable params   12.2 M   (WavLM is frozen)
3 s input  -> (2, 192)
1 s input  -> (2, 192)  (short audio path works)
OK
```

### Three lines to check before letting it train

| Line | Why it matters |
|---|---|
| `using train-clean-100` | Confirms you're **not** on the 360 split. Without this you'd get 881 speakers and a ~5.6 h run that dies at the session cap |
| `train speakers: 211` | Should be 211, not 881 |
| `OK` after the shape check | Model wiring is sound — safe to spend GPU time |

If all three look right, training starts and takes ~1.5 h.

---

## Step 5 — Close your laptop (optional)

Once training has clearly started (you see `epoch 0 ... loss ...`):

1. **Save Version** (top right)
2. Choose **Save & Run All (Commit)**
3. Click **Save**

It now runs on Kaggle's servers. Close the tab, shut the laptop. Come back
later and open the finished version from the **Output** tab.

---

## If it still fails

Paste this into a new cell at the very top and run it — read-only, instant:

```python
from pathlib import Path
print("=== /kaggle/input ===")
for p in sorted(Path('/kaggle/input').rglob('*')):
    d = len(p.relative_to('/kaggle/input').parts)
    if d <= 3 and p.is_dir():
        print("  " * d, p.name + "/")
print("\n=== /kaggle/working ===")
for p in sorted(Path('/kaggle/working').iterdir()):
    print(" ", p.name)
print("\nflac count:", len(list(Path('/kaggle/input').rglob('*.flac'))))
```

Send me what it prints and I'll tell you the exact fix.
