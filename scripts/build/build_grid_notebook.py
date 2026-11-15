"""Build VAM_ECAPA_Grid_Kaggle.ipynb: the notebook for the teacher's experiment.

The teacher's design is a grid. Train a model on 1 s clips, then on 2 s, then on
3 s, and test each at 1 s, 2 s and 3 s. Do all of it with the Vector Archive and
again without it (a separately TRAINED model, not a bypass at test time).

    train length  x  archive on/off   =  6 runs
    each run is tested at 3 lengths   =  18 numbers

One notebook serves all six runs: the only cell anyone edits is the config cell.

This script patches the existing VAM_ECAPA_Kaggle.ipynb rather than copying its
700-line generator. Every patch asserts that its anchor text exists exactly
once, so if the base notebook changes this fails loudly instead of building a
notebook that silently differs from what was tested.

    python scripts/build/build_grid_notebook.py     (from the Implementation folder)
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]      # the Implementation folder
OUT = ROOT / "notebooks" / "VAM_ECAPA_Grid_Kaggle.ipynb"

nb = json.loads((ROOT / "notebooks" / "first_run" / "VAM_ECAPA_Kaggle.ipynb")
                .read_text(encoding="utf-8"))
impl = (ROOT / "src" / "vam_ecapa_impl.py").read_text(encoding="utf-8")
cells = nb["cells"]

assert "'''" not in impl, "the embedded-module delimiter collides with the source"
assert "len(probe.hidden_states)" in impl, "impl lacks the hidden-state probe"
assert "if use_archive else None" in impl, "impl lacks the no-archive build"


# ------------------------------------------------------------------ helpers
def text(c):
    return "".join(c["source"])


def put(c, s):
    c["source"] = s.strip("\n").splitlines(keepends=True)


def find(kind, needle):
    hits = [c for c in cells if c["cell_type"] == kind and needle in text(c)]
    assert len(hits) == 1, f"{kind} cell with {needle!r}: found {len(hits)}"
    return hits[0]


def sub(cell, old, new):
    s = text(cell)
    assert s.count(old) == 1, f"anchor not found exactly once: {old[:70]!r}"
    put(cell, s.replace(old, new))


def new_md(s):
    return {"cell_type": "markdown", "metadata": {},
            "source": s.strip("\n").splitlines(keepends=True)}


def new_code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": s.strip("\n").splitlines(keepends=True)}


# ------------------------------------------------------------------ 0. intro
intro = cells[0]
assert intro["cell_type"] == "markdown"
put(intro, r'''
# VAM-ECAPA: the teacher's experiment

Reproduction of **Kang, Cho & Kim (2026)**, *"Beyond Short Segments: Expanding
Speaker Embeddings with Vector Archives"*, Interspeech 2026.

## What this notebook does

It trains **one model** and tests it at **1 s, 2 s and 3 s**. Run it six times
to fill the grid your teacher asked for:

| run | trained on | Vector Archive | `TRAIN_SECONDS` | `USE_ARCHIVE` |
|---|---|---|---|---|
| 1 | 1 s clips | with | `1.0` | `True` |
| 2 | 1 s clips | without | `1.0` | `False` |
| 3 | 2 s clips | with | `2.0` | `True` |
| 4 | 2 s clips | without | `2.0` | `False` |
| 5 | 3 s clips | with | `3.0` | `True` |
| 6 | 3 s clips | without | `3.0` | `False` |

Each run gives three numbers (EER at 1 s, 2 s, 3 s), so the six runs fill
**two 3 x 3 tables**: train length against test length, with and without the
archive.

## How to run it

1. Edit **only the next cell** (`TRAIN_SECONDS`, `USE_ARCHIVE`).
2. Settings: Accelerator **GPU**, Internet **On**. Add Data: the same
   LibriSpeech `train-clean-100` dataset for every run.
3. **Run All**, or *Save Version -> Save & Run All (Commit)* to leave it running.
4. At the end, download **`results_<run name>.json`** from the Output panel.
   That one small file is all that is needed to build the final tables.

> **Every run must print the same two fingerprints** (split and trials) in
> section 2. If yours differ from a teammate's, you attached a different
> dataset and the runs cannot be compared.

**"Without the archive" means a different model.** It is built without the
archive and *trained* without it. This is not the same as switching the archive
off at test time.

## Two extras, already built in

**The archive dial (every run with the archive).** After testing, section 6 turns
the archive's strength up and down at test time (0 = off, 1 = the paper, 1.5 =
stronger) and measures every test length again. If the best strength is
different for 1 s and 3 s, that is the case for a *gated* archive. It costs no
extra training and takes about 10 minutes.

**Stage 2 (our contribution, a gated archive).** Set `TRAIN_SECONDS = "mixed"`
(every batch is randomly 1 s, 2 s or 3 s) and run the three models:

| run | `USE_ARCHIVE` | `GATE` | file |
|---|---|---|---|
| no archive | `False` | `False` | `results_mixed_novam.json` |
| plain archive (the paper) | `True` | `False` | `results_mixed_vam.json` |
| **gated archive (ours)** | `True` | `True` | `results_mixed_gate.json` |

Leave these alone until the team has decided to run stage 2.
''')

# ------------------------------------------------------------------ config
config_md = new_md(r'''
## 0. Configuration

This is the only cell you edit.''')

config_cell = new_code(r'''
# ======================================================================
#  THE ONLY CELL YOU EDIT.     One run = one (train length, archive) pair.
# ======================================================================
TRAIN_SECONDS = 3.0     # length of each TRAINING clip:   1.0, 2.0 or 3.0
USE_ARCHIVE   = True    # True  = with the Vector Archive
                        # False = trained WITHOUT it (a different model)
GATE          = False   # STAGE 2 ONLY. Leave False for the grid.
                        # True = our gated archive (needs TRAIN_SECONDS = "mixed")
# ======================================================================

# Everything below is identical in every run, so the results are comparable.
EPOCHS       = 12
SEED         = 1234     # same seed -> same speaker split, same test trials
N_TRIALS     = 8000     # test pairs: half same-speaker, half different-speaker
POOL_PER_SPK = 40       # test utterances taken from each unseen speaker

MIXED = TRAIN_SECONDS == "mixed"
assert MIXED or TRAIN_SECONDS in (1.0, 2.0, 3.0), \
    'TRAIN_SECONDS must be 1.0, 2.0, 3.0 (or "mixed" for stage 2)'
assert not GATE or USE_ARCHIVE, "GATE needs USE_ARCHIVE = True"
assert not GATE or MIXED, 'GATE is a stage-2 option: set TRAIN_SECONDS = "mixed"'

ARCHIVE_KIND = "gate" if GATE else ("vam" if USE_ARCHIVE else "novam")
RUN_NAME = (f"mixed_{ARCHIVE_KIND}" if MIXED
            else f"train{TRAIN_SECONDS:g}s_{ARCHIVE_KIND}")
TRAIN_DESC = "mixed 1-3 s" if MIXED else f"{TRAIN_SECONDS:g} s"
ARCHIVE_DESC = {"gate": "ON, GATED (ours)", "vam": "ON (the paper)",
                "novam": "OFF"}[ARCHIVE_KIND]
CONFIG = dict(run_name=RUN_NAME, train_seconds=TRAIN_SECONDS,
              use_archive=USE_ARCHIVE, gate=GATE, epochs=EPOCHS, seed=SEED,
              n_trials=N_TRIALS, pool_per_spk=POOL_PER_SPK)

print("=" * 62)
print(f"  RUN  {RUN_NAME}")
print(f"  train on {TRAIN_DESC} clips   |   Vector Archive {ARCHIVE_DESC}")
print("  then test at 1 s, 2 s and 3 s")
print("=" * 62)
''')

cells.insert(1, config_md)
cells.insert(2, config_cell)

# ------------------------------------------------------------------ 1. setup
setup = find("code", "!pip -q install transformers==4.46.3")
sub(setup, "SEED = 1234\n", "# SEED comes from the configuration cell above\n")

# ------------------------------------------------------------------ 2. data
idx = find("code", "Index utterances by speaker without decoding audio")
sub(idx,
    'speakers = sorted(by_spk)\n',
    "# Sorted file lists: the order of rglob() depends on the disk, and four\n"
    "# people running on four machines must build the SAME train set and the\n"
    "# SAME test pool. Without this, runs would not be comparable.\n"
    "for _k in by_spk:\n"
    "    by_spk[_k].sort()\n"
    "\n"
    "speakers = sorted(by_spk)\n")

ds = find("code", "class SpeakerDataset")
sub(ds, "TRAIN_CROP = 3.0          # seconds of audio per training sample",
    "TRAIN_CROP = 3.0 if MIXED else TRAIN_SECONDS   # seconds per training clip")
sub(ds, "train_ds = SpeakerDataset(by_spk, train_spk)\n",
    "def mixed_collate(batch):\n"
    "    # Stage 2: ONE clip length per batch, chosen at random (1, 2 or 3 s), so\n"
    "    # that the model, and the gate, see clips of every length while training.\n"
    "    secs = random.choice((1, 2, 3))\n"
    "    n = int(secs * SR)\n"
    "    wavs = []\n"
    "    for w, _ in batch:\n"
    "        s = random.randint(0, w.shape[0] - n)\n"
    "        wavs.append(w[s:s + n])\n"
    "    return torch.stack(wavs), torch.tensor([lab for _, lab in batch])\n"
    "\n\n"
    "train_ds = SpeakerDataset(by_spk, train_spk)\n")
sub(ds, "drop_last=True, pin_memory=True)",
    "drop_last=True, pin_memory=True,\n"
    "    collate_fn=(mixed_collate if MIXED else None))")

trials_cell = find("code", "N_TRIALS = 1200")
put(trials_cell, r'''
# Verification trials from the UNSEEN test speakers.
#
# Built to be IDENTICAL in every run and on every machine:
#   * file lists are sorted (section 2), so the pool does not depend on disk order
#   * every pair is unique, so no trial is counted twice
#   * the two fingerprints printed below must match across all six runs
import hashlib
import itertools

test_pool = {s: by_spk[s][:POOL_PER_SPK] for s in test_spk}

same_pairs = [(a, b) for s in test_spk
              for a, b in itertools.combinations(test_pool[s], 2)]
rng.shuffle(same_pairs)

n_each = min(N_TRIALS // 2, len(same_pairs))
diff, tries = set(), 0
while len(diff) < n_each and tries < 50 * n_each:     # unique, unordered pairs
    tries += 1
    s1, s2 = rng.sample(test_spk, 2)
    diff.add(tuple(sorted((rng.choice(test_pool[s1]), rng.choice(test_pool[s2])))))
diff = sorted(diff)

n_each = min(n_each, len(diff))                       # keep the halves balanced
trials = ([(a, b, 1) for a, b in same_pairs[:n_each]]
          + [(a, b, 0) for a, b in diff[:n_each]])
rng.shuffle(trials)


def _rel(p):
    return str(Path(p).relative_to(ROOT)).replace("\\", "/")


TRIALS_HASH = hashlib.md5("|".join(f"{_rel(a)},{_rel(b)},{l}" for a, b, l in trials)
                          .encode()).hexdigest()[:12]
SPLIT_HASH = hashlib.md5(("|".join(train_spk) + "#" + "|".join(test_spk))
                         .encode()).hexdigest()[:12]

print(f"{len(trials)} trials  ({sum(t[2] for t in trials)} same-speaker) "
      f"from {len(test_spk)} unseen speakers")
print(f"split fingerprint  {SPLIT_HASH}     trial fingerprint  {TRIALS_HASH}")
print("-> every run in the grid must print these SAME two values.")
''')

# ------------------------------------------------------------------ 3. model
model_cell = find("code", "from vam_ecapa_impl import VAMECAPA")
put(model_cell,
    "# ==================================================================\n"
    "# MODEL -- the module is embedded below, so there is nothing to\n"
    "# upload or attach. Run this cell as-is.\n"
    "# ==================================================================\n"
    "_code = r'''\n"
    + impl +
    "'''[1:]\n"
    "\n"
    "from pathlib import Path\n"
    "import sys\n"
    "\n"
    "Path('/kaggle/working/vam_ecapa_impl.py').write_text(_code, encoding='utf-8')\n"
    "if '/kaggle/working' not in sys.path:\n"
    "    sys.path.insert(0, '/kaggle/working')\n"
    "print('wrote vam_ecapa_impl.py (%d lines)' % len(_code.splitlines()))\n"
    "\n"
    "sys.modules.pop('vam_ecapa_impl', None)   # drop any stale copy\n"
    "from vam_ecapa_impl import VAMECAPA, AAMSoftmax, compute_eer, compute_min_dcf\n"
    "\n"
    "model = VAMECAPA(n_archives=4, archive_len=149, emb_dim=192,\n"
    "                 use_archive=USE_ARCHIVE, gate=GATE).to(DEVICE)\n"
    "assert (model.tvamsp.vam is not None) == USE_ARCHIVE, 'archive build mismatch'\n"
    "assert (model.tvamsp.gate_net is not None) == GATE, 'gate build mismatch'\n"
    "loss_fn = AAMSoftmax(192, len(train_spk), margin=0.2, scale=30.0).to(DEVICE)\n"
    "\n"
    "trainable = ([p for p in model.parameters() if p.requires_grad]\n"
    "             + list(loss_fn.parameters()))\n"
    "total = sum(p.numel() for p in model.parameters())\n"
    "train_n = sum(p.numel() for p in trainable)\n"
    'print(f"archive          {ARCHIVE_DESC}")\n'
    'print(f"total params     {total/1e6:7.1f} M")\n'
    'print(f"trainable params {train_n/1e6:7.1f} M   (WavLM is frozen)")\n')

# ------------------------------------------------------------------ 4. train
train = find("code", "EPOCHS = 12")
sub(train, "EPOCHS = 12\n", "# EPOCHS comes from the configuration cell\n")
sub(train, 'print(f"{steps_per_epoch} batches per epoch, {EPOCHS} epochs")',
    'print(f"[{RUN_NAME}] {steps_per_epoch} batches per epoch, {EPOCHS} epochs, "\n'
    '      f"{TRAIN_DESC} clips, archive {ARCHIVE_DESC}")')
sub(train, "history = []\nfor epoch in range(EPOCHS):",
    "history = []\nfor epoch in range(EPOCHS):")          # anchor check only
sub(train, 'f"{CKPT_DIR}/vam_ecapa_last.pt")', 'f"{CKPT_DIR}/{RUN_NAME}.pt")')
sub(train, "'epoch': epoch, 'history': history},",
    "'epoch': epoch, 'history': history, 'config': CONFIG},")
sub(train, "_want = int(3.0 * SR)",
    "_want = int((3.0 if MIXED else TRAIN_SECONDS) * SR)   # probe the length we trained on")
sub(train, "[check] EER on 200 trials after epoch 2:",
    "[check] EER on 200 trials after epoch 2 (test length = train length):")

# ------------------------------------------------------------------ resume
resume = find("code", "OPTIONAL -- only after a disconnect")
sub(resume, '_ck = f"{CKPT_DIR}/vam_ecapa_last.pt"', '_ck = f"{CKPT_DIR}/{RUN_NAME}.pt"')

# ------------------------------------------------------------------ 5. eval
ev = find("code", "def embed_file")
sub(ev, "def evaluate(seconds, trials):\n",
    "LAST = {}      # evaluate() leaves its raw scores here\nSCORES = {}    # the main results' scores, kept for the JSON\n\n\n"
    "def evaluate(seconds, trials):\n")
sub(ev, "    dcf = compute_min_dcf(scores, labels)\n    return eer * 100, dcf",
    "    dcf = compute_min_dcf(scores, labels)\n"
    "    LAST[seconds] = (scores.tolist(), labels.tolist())\n"
    "    return eer * 100, dcf")
sub(ev, "    results[sec] = (eer, dcf)\n",
    "    results[sec] = (eer, dcf)\n    SCORES[sec] = LAST[sec]\n")
sub(ev, 'print(f"{sec:.0f} s   EER {eer:6.2f} %   minDCF {dcf:.4f}")',
    'print(f"test {sec:.0f} s   EER {eer:6.2f} %   minDCF {dcf:.4f}"\n'
    '      + ("   <- same length as training" if sec == TRAIN_SECONDS else ""))')

plot = find("code", "eer_by_duration.png")
sub(plot, 'f"{CKPT_DIR}/eer_by_duration.png"', 'f"{CKPT_DIR}/eer_{RUN_NAME}.png"')
sub(plot, 'ax.set_title("VAM-ECAPA: error rises as test audio gets shorter")',
    'ax.set_title(f"{RUN_NAME}: error by test length")')
assert '(paper, VoxCeleb1-O: baseline 7.7x, VAM-ECAPA 2.6x)' in text(plot), \
    "the base notebook should already carry the corrected paper ratios"
# This print sits before the results are saved. A division by a zero EER must
# never be able to stop the notebook before the one file everyone needs exists.
sub(plot, '{eers[-1]/eers[0]:.1f}x worse', '{eers[-1]/max(eers[0], 1e-9):.1f}x worse')

# ------------------------------------------------------------------ 6. dial / gate
abl_md = find("markdown", "## 6. Ablation")
put(abl_md, r'''
## 6. The archive dial (and, for the gated model, the gate)

The real ablation in this experiment is the pair of runs **with** and
**without** the archive, each *trained* that way.

This section asks a different question. A model trained with the archive adds

    frame + strength x (what the archive retrieves)

to every frame. Training used strength **1.0**, which is the paper. Here the
strength is turned up and down **at test time** (0 = archive off, 1 = the paper,
1.5 = stronger) and every test length is measured again.

**What to look for:** if the best strength is different at 1 s and at 3 s, then no
single fixed strength suits every clip. That is the case for a *gated* archive,
which picks its own strength for each clip.

For the gated model this section instead reports the gate values it chose.
Skipped for the model trained without the archive.''')

abl_code = find("code", "model.tvamsp.use_archive = False")
put(abl_code, r'''
import time as _time

# Every unique test file once, so the sweep below does not re-read audio.
uniq = sorted({p for a, b, _ in trials for p in (a, b)})
_idx = {p: i for i, p in enumerate(uniq)}
pair_a = np.array([_idx[a] for a, b, _ in trials])
pair_b = np.array([_idx[b] for a, b, _ in trials])
pair_y = np.array([lab for _, _, lab in trials])


def load_crops(seconds):
    """Centre crops of every test file, cut exactly as embed_file() cuts them."""
    want = int(seconds * SR)
    out = np.zeros((len(uniq), want), dtype=np.float32)
    for i, p in enumerate(uniq):
        w, _ = sf.read(p, dtype='float32')
        if len(w) < want:
            w = np.pad(w, (0, want - len(w)))
        s0 = (len(w) - want) // 2
        out[i] = w[s0:s0 + want]
    return out


@torch.no_grad()
def embed_all(crops, bs=64):
    """Embeddings of many equal-length clips at once: much faster than one by one."""
    model.eval()
    embs, gates = [], []
    for i in range(0, len(crops), bs):
        t = torch.from_numpy(crops[i:i + bs]).to(DEVICE)
        with autocast(DEVICE, dtype=AMP_DTYPE, enabled=AMP):
            e = model(t)
        embs.append(torch.nn.functional.normalize(e.float(), dim=1).cpu())
        if model.tvamsp.last_gate is not None:
            gates.append(model.tvamsp.last_gate.float().cpu().flatten())
    return torch.cat(embs), (torch.cat(gates) if gates else None)


def eer_of(E):
    scores = (E[pair_a] * E[pair_b]).sum(1).numpy()
    return compute_eer(scores, pair_y)[0] * 100


STRENGTHS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5)
DIAL = None          # {strength: {test length: EER}}   plain-archive models
GATE_STATS = None    # {test length: gate mean/std/min/max}   the gated model
DIAL_CHECK = None    # gap between this batched path and the main results above

if USE_ARCHIVE:
    t_start = _time.time()
    if GATE:
        GATE_STATS = {}
    else:
        DIAL = {str(s): {} for s in STRENGTHS}

    for sec in (1.0, 2.0, 3.0):
        crops = load_crops(sec)
        if GATE:
            _, g = embed_all(crops)
            GATE_STATS[str(sec)] = dict(mean=float(g.mean()), std=float(g.std()),
                                        min=float(g.min()), max=float(g.max()))
            print(f"test {sec:.0f} s   gate  mean {g.mean():.3f}   "
                  f"(min {g.min():.3f}, max {g.max():.3f})")
        else:
            for s in STRENGTHS:
                model.tvamsp.archive_scale = s
                E, _ = embed_all(crops)
                DIAL[str(s)][str(sec)] = eer_of(E)
            model.tvamsp.archive_scale = 1.0
        del crops

    if DIAL is not None:
        print("\nEER (%) by archive strength and test length   (1.0 = the paper)")
        print("  strength |    1 s |    2 s |    3 s")
        for s in STRENGTHS:
            row = " | ".join(f"{DIAL[str(s)][str(t)]:6.2f}" for t in (1.0, 2.0, 3.0))
            print(f"  {s:>8.2f} | {row}" + ("   <- the paper" if s == 1.0 else ""))
        print()
        for t in (1.0, 2.0, 3.0):
            best = min(STRENGTHS, key=lambda s: DIAL[str(s)][str(t)])
            print(f"  best strength at test {t:.0f} s:  {best:g}")
        DIAL_CHECK = max(abs(DIAL["1.0"][str(t)] - results[t][0]) for t in (1.0, 2.0, 3.0))
        print(f"\ncheck: strength 1.0 here against the main results above differ by "
              f"at most {DIAL_CHECK:.2f} points")
        if DIAL_CHECK > 0.5:
            print("WARNING: the batched and one-by-one evaluations disagree by more "
                  "than 0.5 points. Do not trust the dial; tell the team.")
    print(f"({_time.time() - t_start:.0f} s)")
else:
    print("trained without the archive: there is no dial and no gate.")
''')

# ------------------------------------------------------------------ 7. summary
sum_code = find("code", 'print("VAM-ECAPA reproduction')
put(sum_code, r'''
train_minutes = sum(h["mins"] for h in history)
print(f"RUN {RUN_NAME}   (trained on {TRAIN_DESC} clips, archive {ARCHIVE_DESC})")
print(f"  train speakers : {len(train_spk)}   test speakers (unseen): {len(test_spk)}")
print(f"  trials         : {len(trials)}")
print(f"  fingerprints   : split {SPLIT_HASH}   trials {TRIALS_HASH}")
print(f"  epochs         : {len(history)}   ({train_minutes:.0f} min of training)")
print(f"  skipped batches: {sum(h['skipped'] for h in history)}")
print()
print("  test length |    EER |  minDCF")
for s in (1.0, 2.0, 3.0):
    e, d = results[s]
    mark = "   <- same length as training" if s == TRAIN_SECONDS else ""
    print(f"  {s:>8.0f} s  | {e:5.2f}% |  {d:.4f}{mark}")
''')

save_md = find("markdown", "### Save everything")
put(save_md, r'''
### Save everything

**Download `results_<run name>.json` from the Output panel.** It holds every
number and every trial score for this run. The six small files from the six
runs are all that is needed to build the final tables.''')

save_code = find("code", "summary = {")
put(save_code, r'''
import json

summary = dict(
    run_name=RUN_NAME, train_seconds=TRAIN_SECONDS, use_archive=USE_ARCHIVE,
    config=CONFIG,
    split_hash=SPLIT_HASH, trials_hash=TRIALS_HASH,
    train_speakers=len(train_spk), test_speakers=len(test_spk),
    n_trials=len(trials),
    epochs=len(history), train_minutes=train_minutes,
    skipped_batches=sum(h["skipped"] for h in history),
    params_total=total, params_trainable=train_n,
    eer={str(k): {"eer": v[0], "minDCF": v[1]} for k, v in results.items()},
    gate=GATE, mixed=MIXED,
    dial=DIAL, dial_check=DIAL_CHECK, gate_stats=GATE_STATS,
    labels=SCORES[3.0][1],                       # same for all three lengths
    scores={str(k): v[0] for k, v in SCORES.items()},
    history=history,
    torch=torch.__version__, device=DEVICE, amp=AMP,
    gpu=(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"),
)
out_json = f"{CKPT_DIR}/results_{RUN_NAME}.json"
with open(out_json, "w") as f:
    json.dump(summary, f)
print("saved ->", out_json, f"({os.path.getsize(out_json)/1024:.0f} KB)")

# training curve
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
ep = [h["epoch"] for h in history]
ax1.plot(ep, [h["loss"] for h in history], marker="o", color="#0F766E")
ax1.set_xlabel("epoch"); ax1.set_ylabel("training loss")
ax1.set_title(f"{RUN_NAME}: loss")
ax2.plot(ep, [h["acc"] for h in history], marker="o", color="#FF6B4A")
ax2.set_xlabel("epoch"); ax2.set_ylabel("training accuracy")
ax2.set_title(f"{RUN_NAME}: accuracy")
for a in (ax1, ax2):
    a.spines[["top", "right"]].set_visible(False); a.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(f"{CKPT_DIR}/curve_{RUN_NAME}.png", dpi=150)
plt.show()

print()
print("=" * 62)
print(f"  DONE.  Download this file from the Output panel:")
print(f"         results_{RUN_NAME}.json")
print("=" * 62)
''')

# ------------------------------------------------------------------ write
# nbformat 4.5 wants a unique id on every cell
for _i, _c in enumerate(cells):
    _c["id"] = f"cell{_i:02d}"
nb["cells"] = cells
OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
n_code = sum(1 for c in cells if c["cell_type"] == "code")
print(f"wrote {OUT.name}: {len(cells)} cells ({n_code} code), "
      f"{OUT.stat().st_size/1024:.0f} KB")
