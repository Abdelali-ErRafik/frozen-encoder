"""Generates the VAM-ECAPA notebooks from the cell definitions below.

Keeping the notebook in a generator script means the code is reviewable as
plain Python and the .ipynb is always valid JSON.

Builds two variants from one source, so a fix lands in both:
    python scripts/build/build_notebook.py            -> both
    python scripts/build/build_notebook.py colab      -> Colab only
    python scripts/build/build_notebook.py kaggle     -> Kaggle only
    (run from the Implementation folder; writes into notebooks/first_run/)

Only three cells differ (checkpoint dir, data source, module import).
Everything else -- the model, training and evaluation -- is shared.
"""
import json
import os
import pathlib
import sys

MD = "markdown"
CODE = "code"

_args = [a.lower() for a in sys.argv[1:]]
_want = [p for p in ("colab", "kaggle") if p in _args] or ["colab", "kaggle"]

# This module builds ONE notebook per run. To build both, it re-executes
# itself once per platform (simpler and less error-prone than threading a
# platform argument through 40 cell definitions).
PLATFORM = os.environ.get("VAM_PLATFORM") or _want[0]

if len(_want) > 1 and "VAM_PLATFORM" not in os.environ:
    import subprocess
    for p in _want:
        subprocess.run([sys.executable, __file__, p],
                       check=True, env={**os.environ, "VAM_PLATFORM": p})
    sys.exit(0)

cells = []


def md(text):
    cells.append((MD, text))


def code(text):
    cells.append((CODE, text))


# ----------------------------------------------------------------- intro
md("""# VAM-ECAPA — Implementation

Reproduction of **Kang, Cho & Kim (2026)**, *"Beyond Short Segments: Expanding
Speaker Embeddings with Vector Archives"*, Interspeech 2026.

**Pipeline (paper Fig. 1a):**

```
raw audio -> WavLM-Base+ (frozen) -> TVAMSP -> ECAPA-TDNN -> 192-d embedding
                                      ^^^^^^
                            the paper's contribution
```

### What is reproduced faithfully
- The exact TVAMSP architecture: Transformer -> Vector Archive Mapping -> ASP
- The paper's hyperparameters: **G = 4** archives, **l2 = 149** vectors
  (149 frames = 3 s at WavLM's 50 Hz rate -- the paper's deliberate choice)
- Frozen WavLM with a learned weighted sum over layers (SUPERB recipe)
- AAM-Softmax loss, 192-d embeddings, cosine scoring, EER
- The headline experiment: **one model, evaluated at 1 s / 2 s / 3 s**

### What is scaled down, and why
| Paper | Here | Reason |
|---|---|---|
| VoxCeleb2, 5,994 speakers, ~2,000 h | LibriSpeech train-clean-100, 251 speakers, 100 h | VoxCeleb is registration-gated; LibriSpeech downloads directly. Full-scale training takes days on a single GPU. |
| 3-stage training recipe | single stage, few epochs | Colab session limits |

**Absolute EER here will be worse than the paper's 8.33%** and is *not*
comparable to it. What we can legitimately reproduce is the **trend**: error
rises sharply as test audio gets shorter. That trend is the paper's actual
claim.

> Runtime -> Change runtime type -> **GPU** before running.""")

# ----------------------------------------------------------------- setup
md("## 1. Setup")

code("""!pip -q install transformers==4.46.3 torchaudio soundfile scikit-learn matplotlib

import torch, torchaudio, numpy as np, random, os
from torch.amp import autocast, GradScaler
print("torch", torch.__version__, "| torchaudio", torchaudio.__version__)
print("CUDA:", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-- enable GPU!")

SEED = 1234
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Mixed precision: bf16 only. fp16 needs a GradScaler, and its narrow
# exponent range overflows on this model's gradients, which silently
# corrupts the weights. bf16 has fp32's range, so it cannot.
# The T4 has no bf16 acceleration, so there we train in plain fp32:
# slower per step, but it actually converges.
AMP = DEVICE == "cuda" and torch.cuda.is_bf16_supported()
AMP_DTYPE = torch.bfloat16

if DEVICE == "cpu":
    print("\\nWARNING: no GPU. Enable a GPU accelerator, then rerun.")
print("mixed precision:", "bf16" if AMP else "off (fp32)")""")

if PLATFORM == "colab":
    code("""# Mount Drive for checkpoints -- Colab disconnects and will lose progress otherwise.
from google.colab import drive
drive.mount('/content/drive')

CKPT_DIR = '/content/drive/MyDrive/vam_ecapa'
os.makedirs(CKPT_DIR, exist_ok=True)
print("checkpoints ->", CKPT_DIR)""")
else:
    code("""# Kaggle auto-saves /kaggle/working as notebook output -- no Drive needed.
CKPT_DIR = '/kaggle/working'
os.makedirs(CKPT_DIR, exist_ok=True)
print("checkpoints ->", CKPT_DIR)""")

# ----------------------------------------------------------------- data
md("""## 2. Data — LibriSpeech train-clean-100

251 speakers. We split them **disjointly**: speakers seen in training are never
seen at test time. This mirrors the paper's VoxCeleb2 -> VoxCeleb1 protocol,
where the test speakers are unseen identities.""")

if PLATFORM == "colab":
    code("""from torchaudio.datasets import LIBRISPEECH
from collections import defaultdict
from pathlib import Path

DATA_ROOT = '/content/data'
os.makedirs(DATA_ROOT, exist_ok=True)

# ~6 GB download, several minutes
ds = LIBRISPEECH(DATA_ROOT, url="train-clean-100", download=True)
print("utterances:", len(ds))

ROOT = Path(DATA_ROOT) / 'LibriSpeech' / 'train-clean-100'""")
else:
    code("""from collections import defaultdict
from pathlib import Path

# The dataset is already attached -- nothing to download.
# Find the data by STRUCTURE, not by folder name: uploaders rename or flatten
# the 'train-clean-100' folder, so look for the parent of the .flac files.
INP = Path('/kaggle/input')

if not INP.exists() or not any(INP.iterdir()):
    raise SystemExit(
        "Nothing attached. Right sidebar -> Add Data -> search "
        "'librispeech train-clean-100' -> Add.")

flacs = list(INP.rglob('*.flac'))
if not flacs:                                  # some uploads are .wav
    flacs = list(INP.rglob('*.wav'))

if not flacs:
    print("Attached, but no .flac/.wav found. What IS there:\\n")
    for d in sorted(INP.iterdir()):
        print(" ", d.name)
        for sub in sorted(d.iterdir())[:8] if d.is_dir() else []:
            print("    ", sub.name + ('/' if sub.is_dir() else ''))
    raise SystemExit(
        "\\nPick a dataset containing LibriSpeech audio "
        "(speaker folders of .flac files).")

# Many uploads bundle several splits (train-clean-100 AND train-clean-360).
# Prefer train-clean-100: the paper-scale subset, and ~4x faster per epoch.
# Match a path COMPONENT, not a substring: the dataset folder itself is often
# called 'librispeech-train-clean-100' while holding train-clean-360 inside.
_pref = [f for f in flacs if 'train-clean-100' in f.parts]
_splits = sorted({part for f in flacs for part in f.parts
                  if part.startswith(('train-', 'dev-', 'test-'))})
print("splits present:", _splits or "(none named)")

if _pref:
    flacs = _pref
    print("using train-clean-100")
else:
    print("NOTE: no train-clean-100 split; using", _splits or "what is available")

# LibriSpeech layout is <root>/<speaker>/<chapter>/<utt>.flac -> go up 2 levels.
ROOT = flacs[0].parent.parent.parent
spk_dirs = [p for p in ROOT.iterdir() if p.is_dir() and p.name.isdigit()]

if len(spk_dirs) < 2:                          # flattened differently; search up
    for cand in [flacs[0].parent.parent, flacs[0].parent]:
        s = [p for p in cand.iterdir() if p.is_dir() and p.name.isdigit()]
        if len(s) >= 2:
            ROOT, spk_dirs = cand, s
            break

print("data root:", ROOT)
print(f"found {len(flacs)} audio files, {len(spk_dirs)} speaker folders")
if len(spk_dirs) < 50:
    print("\\nWARNING: expected ~251 speakers. This may be a subset -- "
          "results will be weaker but the pipeline still runs.")""")

code("""# Index utterances by speaker without decoding audio (walk the file tree).
# Speaker = the first path part under ROOT, so this works whether the layout
# is <spk>/<chapter>/<utt>.flac or a flattened <spk>/<utt>.flac.
root = ROOT
by_spk = defaultdict(list)
for ext in ('*.flac', '*.wav'):
    for f in root.rglob(ext):
        rel = f.relative_to(root)
        if len(rel.parts) < 2:
            continue                      # loose file, no speaker folder
        by_spk[rel.parts[0]].append(str(f))

speakers = sorted(by_spk)
print(f"{len(speakers)} speakers, {sum(len(v) for v in by_spk.values())} utterances")

# Cap the speaker count so one epoch stays affordable on a free session.
# More speakers is a harder classification task but a much longer epoch;
# ~250 matches the paper-scale train-clean-100 subset.
MAX_SPK = 251
rng = random.Random(SEED)
if len(speakers) > MAX_SPK:
    speakers = sorted(rng.sample(speakers, MAX_SPK))
    print(f"capped to {MAX_SPK} speakers (keeps epochs ~{MAX_SPK/len(by_spk):.0%} "
          f"of full size; raise MAX_SPK if you have session time)")

# disjoint split -- test speakers are never seen in training
shuffled = speakers[:]; rng.shuffle(shuffled)
N_TEST_SPK = min(40, max(2, len(speakers) // 5))

if len(speakers) < 10:
    raise SystemExit(
        f"Only {len(speakers)} speakers found under {root}.\\n"
        "The layout is not <speaker>/<...>/audio. Check the 'data root' "
        "printed above, or try a different LibriSpeech dataset.")

test_spk  = sorted(shuffled[:N_TEST_SPK])
train_spk = sorted(shuffled[N_TEST_SPK:])
print(f"train speakers: {len(train_spk)}   test speakers: {len(test_spk)} (unseen)")""")

code("""import soundfile as sf

SR = 16000
TRAIN_CROP = 3.0          # seconds of audio per training sample

class SpeakerDataset(torch.utils.data.Dataset):
    \"\"\"Random fixed-length crops, labelled by speaker.\"\"\"

    def __init__(self, by_spk, speakers, crop_s=TRAIN_CROP, max_per_spk=60):
        self.items, self.spk2id = [], {s: i for i, s in enumerate(speakers)}
        self.crop = int(crop_s * SR)
        for s in speakers:
            for p in by_spk[s][:max_per_spk]:
                self.items.append((p, self.spk2id[s]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        wav, sr = sf.read(path, dtype='float32')
        assert sr == SR
        if len(wav) < self.crop:                      # pad short files
            wav = np.pad(wav, (0, self.crop - len(wav)))
        start = random.randint(0, len(wav) - self.crop)
        return torch.from_numpy(wav[start:start + self.crop]), label

train_ds = SpeakerDataset(by_spk, train_spk)
print(f"training samples: {len(train_ds)}  classes: {len(train_spk)}")

train_dl = torch.utils.data.DataLoader(
    train_ds, batch_size=16, shuffle=True, num_workers=2,
    drop_last=True, pin_memory=True)""")

code("""# Verification trial pairs from the UNSEEN test speakers.
# Balanced: half same-speaker, half different-speaker.
N_TRIALS = 1200
test_pool = {s: by_spk[s][:20] for s in test_spk}

trials = []
for _ in range(N_TRIALS // 2):                     # same speaker
    s = rng.choice(test_spk)
    a, b = rng.sample(test_pool[s], 2)
    trials.append((a, b, 1))
for _ in range(N_TRIALS // 2):                     # different speakers
    s1, s2 = rng.sample(test_spk, 2)
    trials.append((rng.choice(test_pool[s1]), rng.choice(test_pool[s2]), 0))
rng.shuffle(trials)
print(f"{len(trials)} trials  ({sum(t[2] for t in trials)} same-speaker)")""")

# ----------------------------------------------------------------- model
md("""## 3. The model

`TVAMSP` is the paper's contribution and is implemented directly from its
equations. Read the comments in `VectorArchiveMapping` — that class *is* the
paper.""")

_import_note = ("""# Upload vam_ecapa_impl.py via the file pane (folder icon, left sidebar).
# Colab wipes it on restart -- if this cell raises ModuleNotFoundError,
# just upload it again.
""" if PLATFORM == "colab" else """# Find vam_ecapa_impl.py wherever it was attached, and make it importable.
# Datasets can mount several levels deep, so search recursively.
import sys

_hits = [Path('/kaggle/working/vam_ecapa_impl.py')]
_hits = [p for p in _hits if p.exists()]
_hits += sorted(Path('/kaggle/input').rglob('vam_ecapa_impl.py'))

if not _hits:
    print("vam_ecapa_impl.py not found. Attached inputs:\\n")
    for d in sorted(Path('/kaggle/input').iterdir()):
        print(" ", d.name)
    print("\\n/kaggle/working:",
          [p.name for p in Path('/kaggle/working').iterdir()])
    raise SystemExit(
        "\\nFix: open the file-browser pane (folder icon, LEFT sidebar), click the\\n"
        "upload button, and upload vam_ecapa_impl.py. It lands in /kaggle/working.\\n"
        "(Alternative: attach it as a dataset via Add Data.)")

sys.path.insert(0, str(_hits[0].parent))
print("module found in", _hits[0].parent)
""")

code(_import_note + """from vam_ecapa_impl import VAMECAPA, AAMSoftmax, compute_eer, compute_min_dcf

model = VAMECAPA(n_archives=4, archive_len=149, emb_dim=192,
                 use_archive=True).to(DEVICE)
loss_fn = AAMSoftmax(192, len(train_spk), margin=0.2, scale=30.0).to(DEVICE)

trainable = [p for p in model.parameters() if p.requires_grad] + list(loss_fn.parameters())
total = sum(p.numel() for p in model.parameters())
train_n = sum(p.numel() for p in trainable)
print(f"total params     {total/1e6:7.1f} M")
print(f"trainable params {train_n/1e6:7.1f} M   (WavLM is frozen)")""")

code("""# Shape check before spending GPU time on training.
model.eval()
with torch.no_grad():
    dummy = torch.randn(2, int(3 * SR)).to(DEVICE)
    emb = model(dummy)
print("3 s input  ->", tuple(emb.shape))
with torch.no_grad():
    emb1 = model(torch.randn(2, int(1 * SR)).to(DEVICE))
print("1 s input  ->", tuple(emb1.shape), " (short audio path works)")
assert emb.shape == (2, 192) and emb1.shape == (2, 192)
print("OK")""")

# ----------------------------------------------------------------- train
md("""## 4. Training

Time one epoch first, then decide how many you can afford. Checkpoints go to
Drive after every epoch so a disconnect does not lose the run.""")

code("""import time
import math

EPOCHS = 12
PEAK_LR = 2e-4      # 1e-3 diverged: gradnorm hit 356 in the first steps
WARMUP = 300        # steps of linear ramp, when the model is most fragile

opt = torch.optim.AdamW(trainable, lr=PEAK_LR, weight_decay=1e-5)

steps_per_epoch = max(1, len(train_dl))
total_steps = EPOCHS * steps_per_epoch


def lr_at(step):
    if step < WARMUP:
        return step / max(1, WARMUP)
    prog = (step - WARMUP) / max(1, total_steps - WARMUP)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
global_step = 0
# No GradScaler: bf16 does not need one, and fp32 does not either.

print(f"{steps_per_epoch} batches per epoch, {EPOCHS} epochs")
print("a progress line appears every 25 batches\\n")

history = []
for epoch in range(EPOCHS):
    model.train(); t0 = time.time(); tot = n = correct = seen = skipped = 0

    for bi, (wav, lab) in enumerate(train_dl):
        wav, lab = wav.to(DEVICE, non_blocking=True), lab.to(DEVICE, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with autocast(DEVICE, dtype=AMP_DTYPE, enabled=AMP):
            emb = model(wav)
        # The loss is computed OUTSIDE autocast: AAM-Softmax needs fp32.
        loss, logits = loss_fn(emb.float(), lab)

        if not torch.isfinite(loss):
            skipped += 1
            continue                      # drop the batch, keep the weights

        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        if torch.isfinite(gnorm):
            opt.step()
        else:
            skipped += 1                  # inf/NaN gradient -> skip the step
        sched.step()                      # per-batch: warmup needs it
        global_step += 1

        tot += loss.item(); n += 1
        correct += (logits.argmax(1) == lab).sum().item(); seen += lab.numel()

        # Live progress: without this the first output is a whole epoch away,
        # and a long silence is indistinguishable from a hang.
        if bi % 25 == 0:
            done = bi + 1
            el = time.time() - t0
            eta = el / done * (steps_per_epoch - done) / 60
            print(f"\\r  epoch {epoch} | batch {done:>4}/{steps_per_epoch} "
                  f"| loss {tot/max(n,1):6.3f} | acc {correct/max(seen,1):.3f} "
                  f"| {el/60:4.1f} min elapsed, ~{eta:4.1f} min left   ",
                  end="", flush=True)

    print()          # end the in-epoch progress line
    rec = dict(epoch=epoch, loss=tot/max(n, 1), acc=correct/max(seen, 1),
               mins=(time.time()-t0)/60, skipped=skipped)
    history.append(rec)
    print(f"epoch {epoch:>2}  loss {rec['loss']:.4f}  acc {rec['acc']:.3f}  "
          f"lr {opt.param_groups[0]['lr']:.2e}  "
          f"{rec['mins']:.1f} min" + (f"  (skipped {skipped})" if skipped else ""))
    if skipped > 0.2 * steps_per_epoch:
        raise SystemExit(
            f"{skipped}/{steps_per_epoch} batches skipped: training is diverging."
            " Lower PEAK_LR to 1e-4 and rerun.")

    # Catch divergence HERE, not 90 minutes later during evaluation.
    nf = [nm for nm, prm in model.named_parameters() if not torch.isfinite(prm).all()]
    if nf:
        raise SystemExit(
            f"Weights went non-finite at epoch {epoch}: {nf[:3]}\\n"
            "Training diverged. Lower the learning rate (lr=3e-4) and rerun.")

    torch.save({'model': model.state_dict(), 'loss_fn': loss_fn.state_dict(),
                'epoch': epoch, 'history': history},
               f"{CKPT_DIR}/vam_ecapa_last.pt")

    # Early reality check. Embeddings that carry no speaker information score
    # ~50% EER (chance). Finding that out at epoch 2 costs a minute; finding
    # it out after all 12 epochs costs the whole session.
    if epoch == 2:
        import numpy as _np
        model.eval()
        _c, _s, _l = {}, [], []
        for _a, _b, _lab in trials[:200]:
            for _pth in (_a, _b):
                if _pth not in _c:
                    _w, _ = sf.read(_pth, dtype='float32')
                    _want = int(3.0 * SR)
                    if len(_w) < _want:
                        _w = _np.pad(_w, (0, _want - len(_w)))
                    _st = (len(_w) - _want) // 2
                    _w = _w[_st:_st + _want]
                    with torch.no_grad(), autocast(DEVICE, dtype=AMP_DTYPE,
                                                   enabled=AMP):
                        _e = model(torch.from_numpy(_w).unsqueeze(0).to(DEVICE))
                    _c[_pth] = torch.nn.functional.normalize(
                        _e.float(), dim=1).cpu()
            _s.append(float((_c[_a] * _c[_b]).sum())); _l.append(_lab)
        if _np.isfinite(_s).all():
            _eer, _ = compute_eer(_np.array(_s), _np.array(_l))
            print(f"  [check] EER on 200 trials after epoch 2: {_eer*100:.1f}%")
            if _eer > 0.45:
                print("  [check] WARNING: close to chance (50%). The embeddings")
                print("          may not be learning. Consider stopping.")
            else:
                print("  [check] below chance level -- training is working.")
        else:
            print("  [check] non-finite scores already; something is wrong.")
        model.train()

print("done")""")

# ----------------------------------------------------------------- eval
md("""### Resuming after a disconnect

The cell below is **optional**. Run it *instead of* the training cell if the
session dropped: it restores the last saved epoch so you can go straight to
evaluation. Skip it on a normal run.""")

code("""# OPTIONAL -- only after a disconnect. Skip on a normal run.
import os
_ck = f"{CKPT_DIR}/vam_ecapa_last.pt"
if os.path.exists(_ck):
    _state = torch.load(_ck, map_location=DEVICE)
    model.load_state_dict(_state['model'])
    loss_fn.load_state_dict(_state['loss_fn'])
    history = _state['history']
    print(f"resumed from epoch {_state['epoch']} "
          f"({len(history)} epochs trained)")
    print("go straight to the evaluation cell below")
else:
    print("no checkpoint found -- run the training cell")""")

md("""## 5. Evaluation — the paper's headline experiment

**One trained model, evaluated at three durations.** Test audio is trimmed to
1 s, 2 s and 3 s. This is the structure of the paper's Table 1 and the claim
the whole paper rests on: error should rise sharply as audio gets shorter.""")

code("""@torch.no_grad()
def embed_file(path, seconds=None):
    wav, sr = sf.read(path, dtype='float32')
    if seconds is not None:
        want = int(seconds * SR)
        if len(wav) < want:
            wav = np.pad(wav, (0, want - len(wav)))
        start = (len(wav) - want) // 2          # centre crop: deterministic
        wav = wav[start:start + want]
    else:
        wav = wav[:int(10 * SR)]   # safety cap: WavLM attention is quadratic in length
    t = torch.from_numpy(wav).unsqueeze(0).to(DEVICE)
    with autocast(DEVICE, dtype=AMP_DTYPE, enabled=AMP):
        e = model(t)
    return torch.nn.functional.normalize(e.float(), dim=1).cpu()


def evaluate(seconds, trials):
    model.eval()
    cache, scores, labels = {}, [], []
    for a, b, lab in trials:
        for p in (a, b):
            if p not in cache:
                cache[p] = embed_file(p, seconds)
        scores.append(float((cache[a] * cache[b]).sum()))   # cosine
        labels.append(lab)
    scores = np.array(scores)
    labels = np.array(labels)

    bad = ~np.isfinite(scores)
    if bad.any():
        raise SystemExit(
            f"{bad.sum()}/{len(scores)} scores are NaN or inf.\\n"
            "The embeddings overflowed. Rerun the model cell to pick up"
            " the fp32-statistics fix in AttentiveStatsPooling,"
            " or set AMP = False.")

    eer, _ = compute_eer(scores, labels)
    dcf = compute_min_dcf(scores, labels)
    return eer * 100, dcf


results = {}
for sec in (3.0, 2.0, 1.0):
    eer, dcf = evaluate(sec, trials)
    results[sec] = (eer, dcf)
    print(f"{sec:.0f} s   EER {eer:6.2f} %   minDCF {dcf:.4f}")""")

code("""import matplotlib.pyplot as plt

secs = [3.0, 2.0, 1.0]
eers = [results[s][0] for s in secs]

fig, ax = plt.subplots(figsize=(7, 4.5))
bars = ax.bar([f"{s:.0f} s" for s in secs], eers,
              color=['#5EB5AB', '#FFA78F', '#FF6B4A'])
for b, v in zip(bars, eers):
    ax.text(b.get_x() + b.get_width()/2, v + max(eers)*0.02,
            f"{v:.2f}%", ha='center', fontsize=12, fontweight='bold')
ax.set_ylabel("EER (%)   lower is better")
ax.set_title("VAM-ECAPA: error rises as test audio gets shorter")
ax.spines[['top', 'right']].set_visible(False)
plt.tight_layout(); plt.savefig(f"{CKPT_DIR}/eer_by_duration.png", dpi=150)
plt.show()

print(f"\\n1 s is {eers[-1]/eers[0]:.1f}x worse than 3 s "
      f"(paper, VoxCeleb1-O: baseline 7.7x, VAM-ECAPA 2.6x)")""")

# ----------------------------------------------------------------- ablation
md("""## 6. Ablation — does the Vector Archive actually matter?

The paper's Table 4 removes each component to show the archive is the engine.
Here we bypass the archive at inference and re-measure. A genuine contribution
should get **worse** without it.

> The paper does not say whether it retrained for its ablation (its numbers
> suggest it did). Bypassing at inference is a cheaper experiment, not the
> same one — say which you ran.""")

code("""model.tvamsp.use_archive = False
abl = {}
for sec in (3.0, 1.0):
    eer, _ = evaluate(sec, trials)
    abl[sec] = eer
    print(f"{sec:.0f} s  no archive   EER {eer:6.2f} %   "
          f"(with archive: {results[sec][0]:.2f} %)")
model.tvamsp.use_archive = True""")

# ----------------------------------------------------------------- summary
md("""## 7. Summary

Fill these numbers into your report.""")

code("""print("VAM-ECAPA reproduction -- LibriSpeech train-clean-100")
print(f"  train speakers : {len(train_spk)}   test speakers (unseen): {len(test_spk)}")
print(f"  trials         : {len(trials)}")
print(f"  epochs         : {len(history)}")
print()
print("  duration |    EER |  minDCF")
for s in (3.0, 2.0, 1.0):
    e, d = results[s]
    print(f"  {s:>6.0f} s | {e:5.2f}% |  {d:.4f}")
print()
print("  Paper (VoxCeleb1-O, full training): 3 s 3.19% | 2 s 4.18% | 1 s 8.33%")
print("  Not directly comparable: different corpus, far less training.")
print("  What IS comparable is the trend -- error rises as audio shortens.")""")

md("""### Save everything

The numbers above live only in this cell's output. Writing them to disk means
they survive the tab closing, and the loss curve is a figure for the report.""")

code("""import json

summary = {
    'train_speakers': len(train_spk),
    'test_speakers': len(test_spk),
    'trials': len(trials),
    'epochs': len(history),
    'history': history,
    'eer_by_duration': {str(k): {'eer': v[0], 'minDCF': v[1]}
                        for k, v in results.items()},
    'ablation_no_archive': {str(k): v for k, v in abl.items()} if 'abl' in dir() else None,
    'paper_reference': {'3s': 3.19, '2s': 4.18, '1s': 8.33},
}
with open(f"{CKPT_DIR}/results.json", 'w') as f:
    json.dump(summary, f, indent=2)
print("saved ->", f"{CKPT_DIR}/results.json")

# training curve
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
ep = [h['epoch'] for h in history]
ax1.plot(ep, [h['loss'] for h in history], marker='o', color='#0F766E')
ax1.set_xlabel('epoch'); ax1.set_ylabel('training loss'); ax1.set_title('Loss')
ax2.plot(ep, [h['acc'] for h in history], marker='o', color='#FF6B4A')
ax2.set_xlabel('epoch'); ax2.set_ylabel('training accuracy'); ax2.set_title('Accuracy')
for a in (ax1, ax2):
    a.spines[['top', 'right']].set_visible(False); a.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(f"{CKPT_DIR}/training_curve.png", dpi=150)
plt.show()
print("saved ->", f"{CKPT_DIR}/training_curve.png")""")

md("""---

### Reporting honestly

When you write this up, state plainly:

1. **What was reproduced** — the TVAMSP architecture, the Vector Archive
   mechanism with the paper's own G = 4 / l2 = 149, the training objective,
   the evaluation protocol, and the duration experiment.
2. **What was substituted** — LibriSpeech instead of VoxCeleb2/1, fewer
   speakers, a single short training stage instead of the paper's three.
3. **What the numbers mean** — the *trend* supports the paper's claim; the
   *absolute* EER does not match and was never going to, for the reasons above.

That framing is stronger than quietly presenting mismatched numbers.""")

# ----------------------------------------------------------------- write
nb = {
    "cells": [
        {
            "cell_type": kind,
            "metadata": {},
            "source": body.splitlines(keepends=True),
            **({"outputs": [], "execution_count": None} if kind == CODE else {}),
        }
        for kind, body in cells
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python",
                       "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
        **({"colab": {"provenance": [], "gpuType": "T4"}}
           if PLATFORM == "colab" else {}),
        "accelerator": "GPU",
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

name = "VAM_ECAPA_Colab.ipynb" if PLATFORM == "colab" else "VAM_ECAPA_Kaggle.ipynb"
out = pathlib.Path(__file__).resolve().parents[2] / "notebooks" / "first_run" / name
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"wrote {out.name}  ({len(cells)} cells)")
