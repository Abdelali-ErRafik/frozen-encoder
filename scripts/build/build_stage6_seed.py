"""Stage 6 run 5: the 1-second eval-mode recipe again, with a SECOND TRAINING SEED.

Why this run exists
-------------------
Stage 6 run 1 showed that in Mohamed's 1-second recipe the WavLM eval-mode fix is worth
-2.96 EER points at 1 s (7.625 -> 4.662), far more than the -1.80 / -1.23 we measured in the
mixed 1-3 s recipe. That is the strongest single number in the project, and it rests on ONE matched pair (a train-mode and an eval-mode run).
This run repeats the eval-mode baseline and the completion test with TRAIN_SEED = 4321. It does NOT give a
second matched pair: no seed-4321 TRAIN-mode baseline of this recipe exists (see paper/main.tex, Sec. 5.2).

The one thing that must not change: the exam
--------------------------------------------
The original notebook uses a single SEED for everything. Here it is split in two:

    SEED       = 1234   speaker split + trial list + the protocol assertion. NEVER CHANGES.
    TRAIN_SEED = 4321   weight initialisation, batch order, completion-module init.

Only the cells that seed the MODEL get TRAIN_SEED; the cell that builds the split keeps SEED.
If the split were reseeded the run would take a different exam and could not be compared, so the
notebook's own fingerprint assertion (5d7e7a109892 / d3cf7dfe856e) still guards this: it fails
loudly if the split ever moves.

    python scripts/build/build_stage6_seed.py      (from the Implementation folder)
"""
import copy
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_stage6_notebooks as b6  # noqa: E402
import build_stage5_colab as bc      # noqa: E402

ROOT = b6.ROOT
SRC = b6.OUT / "mohamed" / b6.COMPLETION_FILE
OUT_DIR = b6.OUT / "abdelali"
TRAIN_SEED = 4321
RUN_NAME = f"frozen_direct_completion_short_1s_wavlmeval_seed{TRAIN_SEED}"
FILE = f"stage6_frozen_completion_wavlmeval_seed{TRAIN_SEED}.ipynb"
HOURS = 4

# Cells that seed the MODEL (weights, batch order, module init) -> TRAIN_SEED.
# The split cell (`rng = random.Random(SEED)`) is deliberately NOT in this list.
MODEL_SEED_LINES = (
    "random.seed(SEED)",
    "np.random.seed(SEED)",
    "torch.manual_seed(SEED)",
    "torch.cuda.manual_seed_all(SEED)",
    "rng = torch.Generator().manual_seed(SEED)",
)


def _src(c):
    return "".join(c["source"])


def _set(c, s):
    c["source"] = s.splitlines(keepends=True)


def make(src_nb):
    nb = copy.deepcopy(src_nb)
    cells = nb["cells"]

    # 1. settings cell: add TRAIN_SEED and extend the run name
    c1 = next(c for c in cells if c["cell_type"] == "code" and _src(c).startswith("MODE ="))
    s = _src(c1)
    assert s.count("SEED = 1234") == 1
    s = s.replace(
        "SEED = 1234",
        "SEED = 1234        # speaker split + trials. NEVER CHANGE: it is the shared exam.\n"
        f"TRAIN_SEED = {TRAIN_SEED}  # STAGE 6 run 5: weights and batch order only")
    old_rn = 'RUN_NAME = "frozen_direct_completion_" + MODE + ("_wavlmeval" if WAVLM_EVAL else "")'
    assert s.count(old_rn) == 1
    s = s.replace(old_rn, old_rn + '\nif TRAIN_SEED != SEED:\n    RUN_NAME += f"_seed{TRAIN_SEED}"')
    _set(c1, s)

    # 2. every MODEL seeding line -> TRAIN_SEED (the split cell is untouched)
    n = 0
    for c in cells:
        if c["cell_type"] != "code" or c is c1:
            continue
        s = _src(c)
        if "random.Random(SEED)" in s:          # the split cell: must keep SEED
            continue
        # Rewrite line by line: substring replace would mangle overlapping names
        # (`torch.manual_seed(SEED)` is contained in `torch.cuda.manual_seed_all(SEED)`).
        out = []
        for raw in s.splitlines():
            if raw.strip() in MODEL_SEED_LINES:
                out.append(raw.replace("SEED", "TRAIN_SEED"))
                n += 1
            else:
                out.append(raw)
        new = "\n".join(out) + ("\n" if s.endswith("\n") else "")
        if new != s:
            _set(c, new)
    assert n >= 9, f"expected at least 9 model-seed lines rewritten, got {n}"

    # 3. record the training seed in both config dicts
    k = 0
    for c in cells:
        if c["cell_type"] == "code" and "config = dict(" in _src(c) and "seed=SEED" in _src(c):
            _set(c, _src(c).replace("seed=SEED,", "seed=SEED, train_seed=TRAIN_SEED,"))
            k += 1
    assert k == 2, f"expected 2 config dicts, patched {k}"

    banner = [
        f"> **Stage 6, run 5, preset for {b6.PEOPLE['abdelali']}:** the 1-second eval-mode recipe again with a",
        f"> **second training seed ({TRAIN_SEED})**. Run 1 found the WavLM fix is worth about 3 EER points at 1\\,s here,",
        "> which is our strongest number and rests on one matched pair. This run repeats the eval-mode baseline and the completion test on a second seed; it is not a matched train-mode pair.",
        "> **The exam does not change:** the speaker split and the 8,000 trials still use seed 1234. Only the weights",
        "> and the batch order change. The notebook asserts the fingerprints `5d7e7a109892` and `d3cf7dfe856e`, so it",
        "> stops immediately if the split ever moves.",
        "> Kaggle, GPU **T4**, Internet **On**, attach `bacnguyenne/librispeech-train-clean-100`, then",
        f"> **Save Version -> Save & Run All (Commit)**. About {HOURS} hours (an estimate).",
        f"> Download **`results_{RUN_NAME}.json`** (in the `{RUN_NAME}` output folder) and put it in",
        "> `Implementation/results/stage6/`.",
    ]
    cells[0]["source"] = ("\n".join(banner) + "\n\n" + _src(cells[0])).splitlines(keepends=True)
    return nb


def make_colab(kaggle_nb):
    nb = copy.deepcopy(kaggle_nb)
    cells = nb["cells"]
    for c in cells:
        if c["cell_type"] == "code":
            _set(c, _src(c).replace("/kaggle/input", bc.IN_DIR).replace("/kaggle/working", b6.COMPLETION_DRIVE))
    lines = _src(cells[0]).splitlines()
    k = 0
    while k < len(lines) and (lines[k].startswith(">") or not lines[k].strip()):
        k += 1
    banner = [
        f"> **Stage 6, run 5, Google Colab copy, for {b6.PEOPLE['abdelali']}:** the 1-second eval-mode recipe with a",
        f"> second training seed ({TRAIN_SEED}). The exam (split and trials) still uses seed 1234.",
        "> **Runtime -> Change runtime type -> T4 GPU**, then **Runtime -> Run all**, and keep this tab open.",
        f"> About {HOURS} hours after a 15-minute download. Checkpoints go to Google Drive in",
        f"> `MyDrive/vam_stage6/{RUN_NAME}/` after every epoch, so **if Colab disconnects, just Run all again**.",
        "> Check the log for the fingerprints `5d7e7a109892` and `d3cf7dfe856e`.",
        "",
    ]
    _set(cells[0], "\n".join(banner) + "\n" + "\n".join(lines[k:]))
    cells.insert(1, bc.code_cell(bc.SETUP))
    cells.append(bc.code_cell(b6.COMPLETION_FINISH))
    return nb


def main():
    src = json.loads(SRC.read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    kag = make(src)
    (OUT_DIR / FILE).write_text(json.dumps(kag, indent=1, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / ("colab_" + FILE)).write_text(json.dumps(make_colab(kag), indent=1, ensure_ascii=False),
                                             encoding="utf-8")
    print("wrote", (OUT_DIR / FILE).relative_to(ROOT))
    print("wrote", (OUT_DIR / ("colab_" + FILE)).relative_to(ROOT))


if __name__ == "__main__":
    main()
