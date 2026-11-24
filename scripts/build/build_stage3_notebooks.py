"""Build the Stage 3 notebook (our second contribution) and the four per-person copies.

Why a Stage 3. Stage 2 (the gated archive) was not supported: the gate switched the archive
off, and the model with no archive was the best. Averaging three of our own models cut the
1 s error by about a quarter (docs/report/PHASE_A_REVIEW.md), so much of the error is random
variation between training runs. Stage 3 attacks that with two things the literature has used
on small data, plus the control that tells us how much luck alone moves a number:

  * CONSISTENCY   long-to-short consistency: the short clip's embedding is pulled towards the
                  embedding of the longer clip it was cut from (same utterance, same voice)
  * SPEED_PERTURB every clip is also played at 0.9x and 1.1x speed, each version counted as a
                  new speaker (211 -> 633 classes)
  * TRAIN_SEED    a training seed apart from SEED, so a control can be rerun on the SAME exam

The plan, the success rule fixed before any result, and the honest odds are in
docs/plan/STAGE3_PLAN.md.

This script patches the Grid master notebook (VAM_ECAPA_Grid_Kaggle.ipynb), so the Phase A
notebooks and their tests are untouched. Every patch asserts that its anchor text exists
exactly once, so if the Grid master changes this fails loudly instead of building a notebook
that silently differs from what was tested.

    python scripts/build/build_stage3_notebooks.py      (from the Implementation folder)

Run it again after rebuilding the Grid master. tests/smoke_test_stage3.py fails if the copies
on disk are out of date.
"""
import copy
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]      # the Implementation folder
GRID_MASTER = ROOT / "notebooks" / "VAM_ECAPA_Grid_Kaggle.ipynb"
MASTER = ROOT / "notebooks" / "VAM_ECAPA_Stage3_Kaggle.ipynb"
OUT = ROOT / "notebooks" / "stage3"

PEOPLE = {"abdelali": "Abdelali", "abdellah": "Abdellah", "ahmed": "Ahmed",
          "mohamed": "Mohamed"}

BASE_SEED = 1234        # SEED in the configuration cell: the split and the test trials

# (person, label, TRAIN_SEED, CONSISTENCY, SPEED_PERTURB, what it is)
# Abdelali runs all four (the teammates are working on their own contributions), in this order:
# the first two are the minimum that answers the question, the last two explain the answer.
# To spread the runs over the team again, change the first column and rebuild.
ASSIGNMENTS = [
    ("abdelali", "control2", 4321, 0.0, False,
     "the control again, with a different training seed (how much luck alone moves a number)"),
    ("abdelali", "dist_sp", BASE_SEED, 5.0, True,
     "consistency and speed perturbation together (the package)"),
    ("abdelali", "dist", BASE_SEED, 5.0, False,
     "long-to-short consistency only"),
    ("abdelali", "sp", BASE_SEED, 0.0, True,
     "speed perturbation only"),
]
HOURS = {"control2": 2, "dist_sp": 3, "dist": 3, "sp": 2}      # about, on a Kaggle T4

HEADER_OLD = "#  THE ONLY CELL YOU EDIT.     One run = one Stage 3 recipe."


def run_name(seed, cons, sp):
    """Same formula as the notebook's configuration cell (archive off, mixed clips)."""
    name = "mixed_novam"
    if cons > 0:
        name += "_dist"
    if sp:
        name += "_sp"
    if seed != BASE_SEED:
        name += f"_seed{seed}"
    return name


def file_name(label, seed, cons, sp):
    return f"stage3_{run_name(seed, cons, sp)}.ipynb"


# ------------------------------------------------------------------ helpers
def text(c):
    return "".join(c["source"])


def put(c, s):
    c["source"] = s.strip("\n").splitlines(keepends=True)


def find(cells, kind, needle):
    hits = [c for c in cells if c["cell_type"] == kind and needle in text(c)]
    assert len(hits) == 1, f"{kind} cell with {needle!r}: found {len(hits)}"
    return hits[0]


def sub(cell, old, new):
    s = text(cell)
    assert s.count(old) == 1, f"anchor not found exactly once: {old[:70]!r}"
    c_new = s.replace(old, new)
    cell["source"] = c_new.splitlines(keepends=True)


# ------------------------------------------------------------------ the texts
INTRO = r'''
# VAM-ECAPA, Stage 3: learning from long clips, and more speakers

Stage 2 (the gated archive) was **not supported**: the gate switched the archive off and the
model with no archive was the best. Averaging three of our own models cut the 1 s error by
about a quarter, so much of the error is **random variation between training runs**. Stage 3
goes after that, on the best model so far: **mixed 1-3 s clips, no archive**.

## The two ideas

**1. Long-to-short consistency** (`CONSISTENCY`). A short clip carries less of the speaker, so
its embedding is noisier. While training, the same network also embeds the **whole 3 s clip**
the short window was cut from (no gradient: this is the teacher) and the short embedding is
pulled towards it:

    loss = AAM(short clip)  +  CONSISTENCY x (1 - cosine(short embedding, long embedding))

It costs nothing at test time. Batches that are already 3 s have no shorter view and train as
usual. The weight is ramped in over the first epoch.

**2. Speed perturbation** (`SPEED_PERTURB`). Every training clip is randomly played at 0.9x,
1.0x or 1.1x speed, and the 0.9x and 1.1x versions are counted as **new speakers**: 211 speakers
become 633 classes. We train on very few speakers, and more speakers is the most reliable lever
in the literature.

## The four runs

| run | `TRAIN_SEED` | `CONSISTENCY` | `SPEED_PERTURB` | file |
|---|---|---|---|---|
| consistency only | 1234 | 5.0 | `False` | `results_mixed_novam_dist.json` |
| speed perturbation only | 1234 | 0.0 | `True` | `results_mixed_novam_sp.json` |
| both (the package) | 1234 | 5.0 | `True` | `results_mixed_novam_dist_sp.json` |
| **control again** | **4321** | 0.0 | `False` | `results_mixed_novam_seed4321.json` |

The **control again** is as important as the others. It is the plain Stage 2 control retrained
with a different seed, on the same exam. The gap between it and the first control (`mixed_novam`,
Stage 2) is how much **luck alone** moves a number. A new recipe only counts if it beats **both**
controls.

## How to run it

1. Use your **preset copy** (`notebooks/stage3/<your name>/`). Do not edit anything.
2. Settings: Accelerator **GPU T4**, Internet **On**. Add Data:
   `bacnguyenne/librispeech-train-clean-100`.
3. Click **Save Version -> Save & Run All (Commit)**, not just Run All. **Only a committed run
   keeps its results file** when you close the page. A run takes about 2 hours, or about 3 hours
   when it uses the consistency loss (the teacher is one more pass over the 3 s clip).
4. Check the first cells: the two fingerprints must be `5d7e7a109892` and `d3cf7dfe856e`.
5. When it finishes, download **`results_<run name>.json`** from the version's Output tab and put
   it in `Implementation/results/stage3/`.

> **The exam never changes.** The speaker split and the 8,000 test trials use `SEED`, so every
> run, including the control with another training seed, prints the same two fingerprints.
'''

CONFIG = r'''
# ======================================================================
#  THE ONLY CELL YOU EDIT.     One run = one Stage 3 recipe.
# ======================================================================
TRAIN_SECONDS = "mixed" # Stage 3 trains on mixed 1-3 s clips: keep "mixed"
USE_ARCHIVE   = False   # Stage 3 builds on the best model so far: NO archive
GATE          = False   # keep False
TRAIN_SEED    = 1234    # seed for the weights and the batch order ONLY. The speaker
                        # split and the test trials use SEED below, so every run
                        # takes the same exam. 1234 = the same as the earlier runs.
CONSISTENCY   = 0.0     # weight of the long-to-short consistency loss. 0.0 = off
SPEED_PERTURB = False   # True = training clips are also played at 0.9x and 1.1x
                        # speed, and each version counts as a new speaker
# ======================================================================

# Everything below is identical in every run, so the results are comparable.
EPOCHS       = 12
SEED         = 1234     # same seed -> same speaker split, same test trials
N_TRIALS     = 8000     # test pairs: half same-speaker, half different-speaker
POOL_PER_SPK = 40       # test utterances taken from each unseen speaker

MIXED = TRAIN_SECONDS == "mixed"
assert MIXED or TRAIN_SECONDS in (1.0, 2.0, 3.0), \
    'TRAIN_SECONDS must be 1.0, 2.0, 3.0 (or "mixed")'
assert not GATE or USE_ARCHIVE, "GATE needs USE_ARCHIVE = True"
assert not GATE or MIXED, 'GATE needs TRAIN_SECONDS = "mixed"'
assert CONSISTENCY >= 0, "CONSISTENCY is a weight, it cannot be negative"
assert CONSISTENCY == 0 or MIXED, \
    'the consistency loss needs TRAIN_SECONDS = "mixed" (a short window inside a 3 s clip)'

ARCHIVE_KIND = "gate" if GATE else ("vam" if USE_ARCHIVE else "novam")
RUN_NAME = (f"mixed_{ARCHIVE_KIND}" if MIXED
            else f"train{TRAIN_SECONDS:g}s_{ARCHIVE_KIND}")
if CONSISTENCY > 0:
    RUN_NAME += "_dist"
if SPEED_PERTURB:
    RUN_NAME += "_sp"
if TRAIN_SEED != SEED:
    RUN_NAME += f"_seed{TRAIN_SEED}"
TRAIN_DESC = "mixed 1-3 s" if MIXED else f"{TRAIN_SECONDS:g} s"
ARCHIVE_DESC = {"gate": "ON, GATED (ours)", "vam": "ON (the paper)",
                "novam": "OFF"}[ARCHIVE_KIND]
_extras = []
if CONSISTENCY > 0:
    _extras.append(f"long-to-short consistency (weight {CONSISTENCY:g})")
if SPEED_PERTURB:
    _extras.append("speed perturbation 0.9x / 1.1x (3x the speakers)")
if TRAIN_SEED != SEED:
    _extras.append(f"training seed {TRAIN_SEED}")
EXTRAS_DESC = ", ".join(_extras) or "none (the plain control recipe)"
CONFIG = dict(run_name=RUN_NAME, train_seconds=TRAIN_SECONDS,
              use_archive=USE_ARCHIVE, gate=GATE, epochs=EPOCHS, seed=SEED,
              n_trials=N_TRIALS, pool_per_spk=POOL_PER_SPK,
              train_seed=TRAIN_SEED, consistency=CONSISTENCY,
              speed_perturb=SPEED_PERTURB)

print("=" * 62)
print(f"  RUN  {RUN_NAME}")
print(f"  train on {TRAIN_DESC} clips   |   Vector Archive {ARCHIVE_DESC}")
print(f"  recipe: {EXTRAS_DESC}")
print("  then test at 1 s, 2 s and 3 s")
print("=" * 62)
'''

DATA = r'''
import soundfile as sf

SR = 16000
TRAIN_CROP = 3.0 if MIXED else TRAIN_SECONDS   # seconds per training clip
SPEEDS = (0.9, 1.0, 1.1)                       # speed perturbation factors (SPEED_PERTURB)


def change_speed(x, factor):
    """Play x at `factor` times the speed: 0.9 is slower and lower, 1.1 faster and higher.
    The duration becomes len(x) / factor. To a speaker model this is a different voice,
    which is why speed perturbation is a standard way to get more training speakers."""
    if factor == 1.0:
        return x
    up, down = 10, int(round(10 * factor))     # 0.9 -> 10/9 as long, 1.1 -> 10/11 as long
    try:
        from scipy.signal import resample_poly
        return resample_poly(x, up, down).astype('float32')
    except ImportError:                        # no scipy: plain linear interpolation
        n = int(round(len(x) * up / down))
        return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype('float32')


class SpeakerDataset(torch.utils.data.Dataset):
    """Random fixed-length crops, labelled by speaker.

    With SPEED_PERTURB each item is randomly played at 0.9x, 1.0x or 1.1x speed and labelled
    as a different speaker: the model trains on 3x as many speakers. Without it this is
    exactly the Stage 2 dataset (same random numbers, same crops)."""

    def __init__(self, by_spk, speakers, crop_s=TRAIN_CROP, max_per_spk=60):
        self.items, self.spk2id = [], {s: i for i, s in enumerate(speakers)}
        self.n_spk = len(speakers)
        self.crop = int(crop_s * SR)
        # source samples needed so that even the fastest version (1.1x) fills the crop
        self.need = int(self.crop * max(SPEEDS)) + 2 if SPEED_PERTURB else self.crop
        for s in speakers:
            for p in by_spk[s][:max_per_spk]:
                self.items.append((p, self.spk2id[s]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        wav, sr = sf.read(path, dtype='float32')
        assert sr == SR
        if len(wav) < self.need:                      # pad short files
            wav = np.pad(wav, (0, self.need - len(wav)))
        start = random.randint(0, len(wav) - self.need)
        seg = wav[start:start + self.need]
        if SPEED_PERTURB:
            k = random.randrange(len(SPEEDS))
            seg = change_speed(seg, SPEEDS[k])
            label = label + k * self.n_spk            # the 0.9x and 1.1x versions are new speakers
        return torch.from_numpy(np.ascontiguousarray(seg[:self.crop])), label


def mixed_collate(batch):
    # Stage 2: ONE clip length per batch, chosen at random (1, 2 or 3 s), so
    # that the model sees clips of every length while training.
    secs = random.choice((1, 2, 3))
    n = int(secs * SR)
    wavs = []
    for w, _ in batch:
        s = random.randint(0, w.shape[0] - n)
        wavs.append(w[s:s + n])
    return torch.stack(wavs), torch.tensor([lab for _, lab in batch])


def mixed_collate_views(batch):
    # Stage 3: like mixed_collate (same random numbers), but ALSO returns the whole 3 s clip
    # each short window was cut from: same utterance, same voice, more audio.
    secs = random.choice((1, 2, 3))
    n = int(secs * SR)
    short, long_ = [], []
    for w, _ in batch:
        s = random.randint(0, w.shape[0] - n)
        short.append(w[s:s + n])
        long_.append(w)
    return (torch.stack(short), torch.stack(long_),
            torch.tensor([lab for _, lab in batch]))


train_ds = SpeakerDataset(by_spk, train_spk)
N_CLASSES = len(train_spk) * (len(SPEEDS) if SPEED_PERTURB else 1)
print(f"training samples: {len(train_ds)}  classes: {N_CLASSES}"
      + (f"  ({len(train_spk)} speakers x {len(SPEEDS)} speeds)" if SPEED_PERTURB else ""))

train_dl = torch.utils.data.DataLoader(
    train_ds, batch_size=16, shuffle=True, num_workers=2,
    drop_last=True, pin_memory=True,
    collate_fn=((mixed_collate_views if CONSISTENCY > 0 else mixed_collate)
                if MIXED else None))
'''

UNPACK_OLD = ("    for bi, (wav, lab) in enumerate(train_dl):\n"
              "        wav, lab = wav.to(DEVICE, non_blocking=True), "
              "lab.to(DEVICE, non_blocking=True)\n")
UNPACK_NEW = '''    for bi, batch in enumerate(train_dl):
        if CONSISTENCY > 0:
            wav, wav_long, lab = batch      # the short window, and the 3 s clip it came from
        else:
            (wav, lab), wav_long = batch, None
        wav, lab = wav.to(DEVICE, non_blocking=True), lab.to(DEVICE, non_blocking=True)
'''

LOSS_OLD = "        loss, logits = loss_fn(emb.float(), lab)\n"
LOSS_NEW = '''        loss, logits = loss_fn(emb.float(), lab)
        aam = loss                        # the classification loss, kept apart for the printout

        # STAGE 3, long-to-short consistency (CONSISTENCY > 0). The SAME network embeds the
        # whole 3 s clip (the teacher: no gradient) and the short window cut from it, and the
        # short embedding is pulled towards the long one. A batch that is already 3 s has no
        # shorter view and trains as usual. The weight is ramped in over the first epoch.
        has_teacher = wav_long is not None and wav_long.shape[1] > wav.shape[1]
        if has_teacher:
            with torch.no_grad(), autocast(DEVICE, dtype=AMP_DTYPE, enabled=AMP):
                emb_t = model(wav_long.to(DEVICE, non_blocking=True))
            cons = (1.0 - torch.nn.functional.cosine_similarity(
                emb.float(), emb_t.float(), dim=1)).mean()
            loss = loss + CONSISTENCY * min(1.0, global_step / steps_per_epoch) * cons
'''

TOT_OLD = "        tot += loss.item(); n += 1\n"
TOT_NEW = '''        tot += aam.item(); n += 1
        if has_teacher:
            cons_tot += cons.item(); cons_n += 1
'''

REC_OLD = "               mins=(time.time()-t0)/60, skipped=skipped)\n"
REC_NEW = ("               mins=(time.time()-t0)/60, skipped=skipped,\n"
           "               cons=cons_tot / max(cons_n, 1))\n")

PRINT_OLD = ("          f\"{rec['mins']:.1f} min\" + "
             "(f\"  (skipped {skipped})\" if skipped else \"\"))\n")
PRINT_NEW = ("          f\"{rec['mins']:.1f} min\"\n"
             "          + (f\"  cons {rec['cons']:.3f}\" if CONSISTENCY > 0 else \"\")\n"
             "          + (f\"  (skipped {skipped})\" if skipped else \"\"))\n")


def build_master():
    nb = json.loads(GRID_MASTER.read_text(encoding="utf-8"))
    cells = nb["cells"]

    put(cells[0], INTRO)
    put(find(cells, "code", "THE ONLY CELL YOU EDIT"), CONFIG)

    setup = find(cells, "code", "!pip -q install transformers==4.46.3")
    sub(setup, "# SEED comes from the configuration cell above\n"
               "random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)\n"
               "torch.cuda.manual_seed_all(SEED)\n",
        "# SEED (the split and the trials) and TRAIN_SEED (weights, batch order) come from\n"
        "# the configuration cell above. The data cell builds its split from SEED alone.\n"
        "random.seed(TRAIN_SEED); np.random.seed(TRAIN_SEED); torch.manual_seed(TRAIN_SEED)\n"
        "torch.cuda.manual_seed_all(TRAIN_SEED)\n")

    put(find(cells, "code", "class SpeakerDataset"), DATA)

    model_cell = find(cells, "code", "from vam_ecapa_impl import VAMECAPA")
    sub(model_cell, "loss_fn = AAMSoftmax(192, len(train_spk), margin=0.2, scale=30.0).to(DEVICE)",
        "loss_fn = AAMSoftmax(192, N_CLASSES, margin=0.2, scale=30.0).to(DEVICE)")

    train = find(cells, "code", "PEAK_LR = 2e-4")
    sub(train, "tot = n = correct = seen = skipped = 0\n",
        "tot = n = correct = seen = skipped = 0\n    cons_tot = cons_n = 0\n")
    sub(train, UNPACK_OLD, UNPACK_NEW)
    sub(train, LOSS_OLD, LOSS_NEW)
    sub(train, TOT_OLD, TOT_NEW)
    sub(train, REC_OLD, REC_NEW)
    sub(train, PRINT_OLD, PRINT_NEW)
    sub(train, "f\"{TRAIN_DESC} clips, archive {ARCHIVE_DESC}\")\n",
        "f\"{TRAIN_DESC} clips, archive {ARCHIVE_DESC}\")\n"
        "print(f\"  recipe: {EXTRAS_DESC}\")\n")

    summ = find(cells, "code", "train_minutes = sum(h[")
    sub(summ, "print(f\"  skipped batches: {sum(h['skipped'] for h in history)}\")\n",
        "print(f\"  skipped batches: {sum(h['skipped'] for h in history)}\")\n"
        "print(f\"  recipe         : {EXTRAS_DESC}\")\n")

    save = find(cells, "code", "summary = dict(")
    sub(save, "    gate=GATE, mixed=MIXED,\n",
        "    gate=GATE, mixed=MIXED,\n"
        "    train_seed=TRAIN_SEED, consistency=CONSISTENCY, speed_perturb=SPEED_PERTURB,\n")

    return nb


# ------------------------------------------------------------------ per-person copies
def _sub(s, pattern, repl):
    new, n = re.subn(pattern, repl, s, flags=re.M)
    assert n == 1, f"expected exactly one match for {pattern!r}, found {n}"
    return new


def make(master, person, label, seed, cons, sp, what):
    """Return a copy of the Stage 3 master preset for one run."""
    nb = copy.deepcopy(master)
    name = PEOPLE[person]
    cells = nb["cells"]

    cfg = find(cells, "code", "THE ONLY CELL YOU EDIT")
    s = text(cfg)
    assert HEADER_OLD in s, "the configuration cell header changed"
    s = s.replace(HEADER_OLD, f"#  PRESET for {name} (stage 3, {label}). Do not edit anything.   "
                              "One run = one Stage 3 recipe.")
    s = _sub(s, r"^(TRAIN_SEED\s*=\s*)\d+(\s+#)", lambda m: m.group(1) + str(seed) + m.group(2))
    s = _sub(s, r"^(CONSISTENCY\s*=\s*)[0-9.]+(\s+#)",
             lambda m: m.group(1) + repr(float(cons)) + m.group(2))
    s = _sub(s, r"^(SPEED_PERTURB\s*=\s*)(True|False)(\s+#)",
             lambda m: m.group(1) + str(sp) + m.group(3))
    cfg["source"] = s.splitlines(keepends=True)

    intro = cells[0]
    assert intro["cell_type"] == "markdown"
    rn = run_name(seed, cons, sp)
    banner = [
        f"> **This copy is preset for {name}: stage 3, {label}** ({what}).",
        "> Do not edit anything. GPU **T4**, Internet **On**, attach the dataset",
        "> `bacnguyenne/librispeech-train-clean-100`.",
        "> **Click Save Version -> Save & Run All (Commit).** Plain Run All does not keep your",
        "> results file once the page is closed. Expect about "
        + ("3 hours (the consistency teacher adds a pass over the 3 s clip)." if cons > 0
           else "2 hours."),
        f"> When it finishes, download **`results_{rn}.json`** from the version's Output tab and put "
        "it in `Implementation/results/stage3/` (steps: docs/plan/TEAM_WORKFLOW.md, section 4).",
    ]
    intro["source"] = ("\n".join(banner) + "\n\n" + text(intro)).splitlines(keepends=True)
    return nb


def readme():
    rows = []
    for i, (person, label, seed, cons, sp, what) in enumerate(ASSIGNMENTS):
        rows.append(f"| {1 if i < 2 else 2} | `{person}/{file_name(label, seed, cons, sp)}` | {what} | "
                    f"about {HOURS[label]} h | `results_{run_name(seed, cons, sp)}.json` |")
    total = sum(HOURS[a[1]] for a in ASSIGNMENTS)
    return "\n".join([
        "# Stage 3: the four notebooks",
        "",
        "Each notebook is the Stage 3 master "
        "([`../VAM_ECAPA_Stage3_Kaggle.ipynb`](../VAM_ECAPA_Stage3_Kaggle.ipynb)) with its three",
        "settings already filled in. **Do not edit anything in it.** The files are generated by",
        "`scripts/build/build_stage3_notebooks.py`; do not edit them by hand either.",
        "",
        "| Start together | Notebook | What it is | Time (T4) | Result file (goes in `results/stage3/`) |",
        "|---:|---|---|---|---|",
        *rows,
        "",
        f"**Suggested order.** Start the two notebooks marked 1 together (the control again and the package: "
        f"the minimum that answers the question), and the two marked 2 when they finish. About {total} GPU "
        "hours in total. Kaggle may limit how many GPU sessions one account can run at once, and its weekly "
        "GPU quota is about 30 hours and can vary: check your quota page first, and stop the editor "
        "session after you click Commit so an idle session does not use up quota.",
        "",
        "The plan, the success rule fixed before any result, and the odds are in",
        "[`docs/plan/STAGE3_PLAN.md`](../../docs/plan/STAGE3_PLAN.md).",
        "",
        "To run one: Kaggle, **New Notebook**, **File, Import Notebook**, upload your file. Settings: "
        "GPU **T4**, Internet **On**. **Add Data**, attach `bacnguyenne/librispeech-train-clean-100`.",
        "Then **Save Version, Save & Run All (Commit)**. Plain Run All does not keep the results file "
        "once you close the page. Compare the two fingerprints the notebook prints with "
        "`5d7e7a109892` and `d3cf7dfe856e`.",
        "",
        "Put each returned `results_*.json` in `results/stage3/` and run "
        "`python scripts/aggregate_stage3.py results/stage3`.",
        "",
    ])


def main():
    master = build_master()
    MASTER.write_text(json.dumps(master, indent=1, ensure_ascii=False), encoding="utf-8")
    n_code = sum(1 for c in master["cells"] if c["cell_type"] == "code")
    print(f"wrote {MASTER.relative_to(ROOT).as_posix()}: {len(master['cells'])} cells "
          f"({n_code} code), {MASTER.stat().st_size / 1024:.0f} KB")
    wanted = set()
    for person, label, seed, cons, sp, what in ASSIGNMENTS:
        nb = make(master, person, label, seed, cons, sp, what)
        path = OUT / person / file_name(label, seed, cons, sp)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
        wanted.add(path.resolve())
        print(f"wrote {path.relative_to(ROOT).as_posix()}")
    for stale in OUT.glob("*/*.ipynb"):                   # generated files only
        if stale.resolve() not in wanted:
            stale.unlink()
            print(f"removed stale {stale.relative_to(ROOT).as_posix()}")
    for d in sorted(OUT.iterdir()):                       # folders left empty by a reassignment
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()
            print(f"removed empty folder {d.relative_to(ROOT).as_posix()}")
    (OUT / "README.md").write_text(readme(), encoding="utf-8")
    print(f"wrote {(OUT / 'README.md').relative_to(ROOT).as_posix()}  "
          f"({len(ASSIGNMENTS)} notebooks)")


if __name__ == "__main__":
    main()
