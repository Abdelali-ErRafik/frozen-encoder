"""Stage 7: more seeds for the headline contrast, and one run that tests WHY time masking hurts.

Two questions a referee asked (paper/REVIEW_SELF.md, M2 and M3):

  M2  The repair's effect rests on two seeds (mixed recipe), one matched pair (direct recipe) and one pair per French
      model. Give each headline contrast THREE seeds (1234, 4321, 2026), so the spread between seeds is a measured
      number and not a guess.
  M3  The paper's explanation for why short clips pay more is WavLM-Base+'s `mask_time_min_masks = 2`: at least two
      10-frame spans are masked however short the clip (about 37 % of a 1-s clip, 13 % of a 3-s clip). Test it directly:
      the time-masking-only arm again, with `mask_time_min_masks = 0` (about 5 % of a 1-s clip is then masked).

Runs written here (the rules that judge them are fixed in scripts/aggregate_stage7.py BEFORE any result exists):

  1  mixed recipe, archive off, WavLM train mode, seed 2026        Team master preset (Abdelali)
  2  mixed recipe, archive off, WavLM eval mode,  seed 2026        Team master preset (Abdellah)
  3  direct recipe, 1-s crops, WavLM train mode, seed 4321         Mohamed's baseline notebook + TRAIN_SEED
  4  direct recipe, 1-s crops, WavLM train mode, seed 2026
  5  direct recipe, 1-s crops, WavLM eval mode,  seed 2026
  6  time masking only, mask_time_min_masks = 0, seed 1234         ablation notebook + MASK_MIN_SPANS (Ahmed)
  7  time masking only, mask_time_min_masks = 0, seed 4321         (second seed; run 6 first)
  8-11  French, plain WavLM+ECAPA, train / eval mode, seeds 4321 and 2026   (optional, about 30 minutes each)

TRAIN_SEED is the weights and the batch order. SEED = 1234 still builds the speaker split and the 8,000 trials in every
notebook, so every run takes the SAME exam; the notebooks' fingerprint checks (5d7e7a109892 / d3cf7dfe856e for English)
stop a run that does not.

    python scripts/build/build_stage7_notebooks.py        (from the Implementation folder)
"""
import copy
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_stage5_colab as bc  # noqa: E402
import build_stage5_notebooks as b5  # noqa: E402
import build_stage6_notebooks as b6  # noqa: E402

ROOT = b6.ROOT
OUT = ROOT / "notebooks" / "stage7"
PEOPLE = b6.PEOPLE
DIRECT_TRAIN = ROOT / "notebooks" / "stage4" / "mohamed" / "train1s_wavlm_ecapa_direct.ipynb"
DIRECT_EVAL = ROOT / "notebooks" / "stage4" / "mohamed" / "tests" / "train1s_wavlm_ecapa_direct_wavlmeval.ipynb"
FRENCH_TRAIN = ROOT / "notebooks" / "runs" / "mohamed" / "Frernch" / "french-training_WavLM_ECAPA.ipynb"
FRENCH_EVAL = ROOT / "notebooks" / "stage5" / "mohamed" / "stage5_french_wavlm_ecapa_wavlmeval.ipynb"

# (id, person, kind, settings, one line, hours (estimate))
RUNS = [
    ("1", "abdelali", "mixed", dict(USE_ARCHIVE=False, WAVLM_EVAL=False, TRAIN_SEED=2026),
     "mixed recipe, WavLM TRAIN mode (the mismatched recipe), third seed", 2),
    ("2", "abdellah", "mixed", dict(USE_ARCHIVE=False, WAVLM_EVAL=True, TRAIN_SEED=2026),
     "mixed recipe, WavLM EVAL mode (the repair), third seed", 2),
    ("3", "mohamed", "direct", dict(MODE="train", TRAIN_SEED=4321),
     "direct recipe, 1-s crops, WavLM TRAIN mode, seed 4321 (the missing half of a matched pair)", 2),
    ("4", "mohamed", "direct", dict(MODE="train", TRAIN_SEED=2026), "direct recipe, WavLM TRAIN mode, seed 2026", 2),
    ("5", "mohamed", "direct", dict(MODE="eval", TRAIN_SEED=2026), "direct recipe, WavLM EVAL mode, seed 2026", 2),
    ("6", "ahmed", "maskmin", dict(TRAIN_SEED=1234, MASK_MIN_SPANS=0),
     "time masking ONLY, mask_time_min_masks = 0, seed 1234: RUN THIS FIRST (it tests the explanation)", 2),
    ("7", "ahmed", "maskmin", dict(TRAIN_SEED=4321, MASK_MIN_SPANS=0),
     "time masking ONLY, mask_time_min_masks = 0, seed 4321 (second seed of run 6)", 2),
    ("8", "mohamed", "french", dict(MODE="train", TRAIN_SEED=4321), "French, WavLM+ECAPA, TRAIN mode, seed 4321", 1),
    ("9", "mohamed", "french", dict(MODE="eval", TRAIN_SEED=4321), "French, WavLM+ECAPA, EVAL mode, seed 4321", 1),
    ("10", "mohamed", "french", dict(MODE="train", TRAIN_SEED=2026), "French, WavLM+ECAPA, TRAIN mode, seed 2026", 1),
    ("11", "mohamed", "french", dict(MODE="eval", TRAIN_SEED=2026), "French, WavLM+ECAPA, EVAL mode, seed 2026", 1),
]


def _src(c):
    return "".join(c["source"])


def _set(c, s):
    c["source"] = s.splitlines(keepends=True)


def _clear(nb):
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None


def run_name(kind, o):
    if kind == "mixed":
        return b5.run_name(o)
    if kind == "direct":
        return "train1s_wavlm_ecapa_direct" + ("_wavlmeval" if o["MODE"] == "eval" else "") + f"_seed{o['TRAIN_SEED']}"
    if kind == "french":
        return ("mls_french_train1s_wavlm_ecapa" + ("_wavlmeval" if o["MODE"] == "eval" else "")
                + f"_seed{o['TRAIN_SEED']}")
    seed = "" if o["TRAIN_SEED"] == 1234 else f"_seed{o['TRAIN_SEED']}"
    return f"mixed_novam_onlymask_min{o['MASK_MIN_SPANS']}{seed}"


def file_name(rid, kind, o):
    return f"stage7_run{rid}_{run_name(kind, o)}.ipynb"


def banner(rid, person, kind, o, what, hours, drive=False):
    rn = run_name(kind, o)
    folder = "Implementation/results/stage7/" + ("french/" if kind == "french" else "")
    where = "Kaggle, GPU **T4**, Internet **On**" + (
        "" if kind == "french" else ", attach `bacnguyenne/librispeech-train-clean-100`")
    return [
        f"> **Stage 7, run {rid}, preset for {PEOPLE[person]}:** {what}.",
        f"> Training seed **{o['TRAIN_SEED']}** (weights and batch order only). **The exam does not change:** the speaker split "
        "and the trials still use seed 1234, and the notebook stops if the fingerprints differ.",
        f"> {where}. **Save Version -> Save & Run All (Commit).** Plain Run All loses the results file. About {hours} "
        "hours (an estimate).",
        f"> Download **`results_{rn}.json`** (keep the `.json` name) and put it in `{folder}`.",
    ]


def prepend(nb, lines):
    _set(nb["cells"][0], "\n".join(lines) + "\n\n" + _src(nb["cells"][0]))


# ---- mixed recipe: a Team master preset, exactly as Stage 5 ----------------------------------------------------------
def make_mixed(master, rid, person, o, what, hours):
    nb = b5.make(master, rid, person, o, what, hours)
    c0 = _src(nb["cells"][0]).replace("Stage 5", "Stage 7").replace("results/stage5/", "results/stage7/")
    _set(nb["cells"][0], c0)
    return nb


# ---- Mohamed's direct recipe and the French notebooks: a separate TRAIN_SEED ---------------------------------------
MODEL_SEED_LINES = ("random.seed(SEED)", "np.random.seed(SEED)", "torch.manual_seed(SEED)",
                    "torch.cuda.manual_seed_all(SEED)")


def with_train_seed_direct(nb, seed, rn_old, rn_var):
    """Mohamed's direct notebooks: SEED feeds both the split (cell with random.Random(SEED)) and the model. Only the four
    model-seeding lines move to TRAIN_SEED; the split cell, the trials and the fingerprint checks keep SEED."""
    cells = nb["cells"]
    cfg = next(c for c in cells if c["cell_type"] == "code" and re.search(r"^SEED = 1234\s*$", _src(c), re.M))
    s = _src(cfg)
    assert s.count("SEED = 1234") == 1
    s = s.replace("SEED = 1234", f"SEED = 1234        # speaker split + trials. NEVER CHANGE: the shared exam.\n"
                                 f"TRAIN_SEED = {seed}  # STAGE 7: weights and batch order only")
    assert s.count(f'{rn_var} = "{rn_old}"') == 1, rn_var
    s = s.replace(f'{rn_var} = "{rn_old}"', f'{rn_var} = "{rn_old}_seed{seed}"')
    _set(cfg, s)
    n = 0
    for c in cells:
        if c["cell_type"] != "code" or c is cfg or "random.Random(SEED)" in _src(c):
            continue
        out, changed = [], False
        for raw in _src(c).splitlines():
            if raw.strip() in MODEL_SEED_LINES:
                out.append(raw.replace("SEED", "TRAIN_SEED"))
                n += 1
                changed = True
            else:
                out.append(raw)
        if changed:
            _set(c, "\n".join(out) + "\n")
    assert n == 4, f"expected the four model-seeding lines, rewrote {n}"
    k = 0
    for c in cells:
        if c["cell_type"] == "code" and re.search(r"config = dict\(run_name=\w+, mode=\"direct_1s\", seed=SEED,", _src(c)):
            _set(c, _src(c).replace("seed=SEED,", "seed=SEED, train_seed=TRAIN_SEED,", 1))
            k += 1
    assert k == 1, f"expected one config dict, patched {k}"
    _clear(nb)
    return nb


def make_direct(rid, person, o, what, hours):
    src, rn_old, rn_var = ((DIRECT_EVAL, "train1s_wavlm_ecapa_direct_wavlmeval", "BASELINE_RUN_NAME")
                           if o["MODE"] == "eval" else (DIRECT_TRAIN, "train1s_wavlm_ecapa_direct", "RUN_NAME"))
    nb = with_train_seed_direct(copy.deepcopy(json.loads(src.read_text(encoding="utf-8"))), o["TRAIN_SEED"], rn_old, rn_var)
    prepend(nb, banner(rid, person, "direct", o, what, hours))
    return nb


def make_french(rid, person, o, what, hours):
    src = FRENCH_EVAL if o["MODE"] == "eval" else FRENCH_TRAIN
    nb = copy.deepcopy(json.loads(src.read_text(encoding="utf-8")))
    seed = o["TRAIN_SEED"]
    cells = nb["cells"]
    cfg = next(c for c in cells if c["cell_type"] == "code" and re.search(r"^SEED = 1234\s*$", _src(c), re.M))
    s = _src(cfg)
    assert s.count("SEED = 1234") == 1
    s = s.replace("SEED = 1234", f"SEED = 1234        # speaker split + trials. NEVER CHANGE: the shared exam.\n"
                                 f"TRAIN_SEED = {seed}  # STAGE 7: weights, crops and batch order only")
    lines, out = s.splitlines(), []
    k = 0
    for ln in lines:
        out.append(ln)
        if ln.startswith('RUN_NAME = "mls_french_train1s_wavlm_ecapa"'):
            out.append('RUN_NAME += f"_seed{TRAIN_SEED}"')
            k += 1
    assert k == 1, "RUN_NAME line"
    s = "\n".join(out) + "\n"
    assert s.count("epochs=EPOCHS, seed=SEED,") == 1
    s = s.replace("epochs=EPOCHS, seed=SEED,", "epochs=EPOCHS, seed=SEED, train_seed=TRAIN_SEED,")
    _set(cfg, s)
    edits = {"reseed(SEED)": ("reseed(TRAIN_SEED)", 2),
             "generator = random.Random(SEED + 1000003*self.epoch + index)":
                 ("generator = random.Random(TRAIN_SEED + 1000003*self.epoch + index)", 1),
             "torch.Generator().manual_seed(SEED + epoch)": ("torch.Generator().manual_seed(TRAIN_SEED + epoch)", 1)}
    for old, (new, want) in edits.items():
        got = 0
        for c in cells:
            if c["cell_type"] == "code" and c is not cfg and old in _src(c):
                got += _src(c).count(old)
                _set(c, _src(c).replace(old, new))
        assert got == want, f"{old!r}: expected {want}, found {got}"
    _clear(nb)
    prepend(nb, banner(rid, person, "french", o, what, hours))
    return nb


# ---- the time-masking arm with a different mask_time_min_masks ---------------------------------------------------------
MASK_MODE_OLD = ("    elif WAVLM_ONLY == \"mask\":         # only WavLMModel's own flag\n"
                 "        w.eval()\n"
                 "        w.training = True\n")
MASK_MODE_NEW = (MASK_MODE_OLD.replace("        w.training = True\n",
                                       "        if MASK_MIN_SPANS is not None:\n"
                                       "            w.config.mask_time_min_masks = MASK_MIN_SPANS   # STAGE 7: the explanation under test\n"
                                       "        w.training = True\n"))
MASK_CHECK = '''

# STAGE 7: how much of a 1-s clip does time masking cover with THIS configuration? (a log check, not a result)
if WAVLM_ONLY == "mask" and type(_wavlm_module()).__module__.startswith("transformers"):
    from transformers.models.wavlm.modeling_wavlm import _compute_mask_indices as _cmi
    _c = _wavlm_module().config
    if MASK_MIN_SPANS is not None:
        _c.mask_time_min_masks = MASK_MIN_SPANS
    _fr = [float(_cmi((1, 49), mask_prob=_c.mask_time_prob, mask_length=_c.mask_time_length,
                      min_masks=_c.mask_time_min_masks).mean()) for _ in range(300)]
    print(f"STAGE 7: mask_time_min_masks = {_c.mask_time_min_masks}; on average {100 * sum(_fr) / len(_fr):.1f} % of the "
          f"49 frames of a 1-s clip are masked (the default of 2 gives about 37 %)")
    if MASK_MIN_SPANS == 0:
        assert sum(_fr) / len(_fr) < 0.15, "min_masks = 0 should mask far less than the default: tell Abdelali"
'''


def make_maskmin(master, rid, person, o, what, hours):
    nb = b6.make_ablation(master, rid, person, "mask", hours)
    cells = nb["cells"]
    cfg = next(c for c in cells if c["cell_type"] == "code" and re.search(r"^WAVLM_ONLY\s*=", _src(c), re.M))
    s = _src(cfg)
    s = re.sub(r"^(WAVLM_ONLY\s*=[^\n]*\n)",
               lambda m: m.group(1) + f"MASK_MIN_SPANS = {o['MASK_MIN_SPANS']}   # STAGE 7: WavLM's mask_time_min_masks while "
                                      "training (the default is 2); None = leave as configured\n", s, count=1, flags=re.M)
    assert "MASK_MIN_SPANS =" in s
    old = 'if WAVLM_ONLY:\n    RUN_NAME += f"_only{WAVLM_ONLY}"\n'
    assert s.count(old) == 1
    s = s.replace(old, old + 'if WAVLM_ONLY == "mask" and MASK_MIN_SPANS is not None:\n    RUN_NAME += f"_min{MASK_MIN_SPANS}"\n')
    assert s.count("wavlm_only=WAVLM_ONLY)") == 1
    s = s.replace("wavlm_only=WAVLM_ONLY)", "wavlm_only=WAVLM_ONLY, mask_min_spans=MASK_MIN_SPANS)")
    if o["TRAIN_SEED"] != 1234:
        assert re.search(r"^TRAIN_SEED\s*=\s*1234", s, re.M)
        s = re.sub(r"^(TRAIN_SEED\s*=\s*)1234", lambda m: m.group(1) + str(o["TRAIN_SEED"]), s, count=1, flags=re.M)
    _set(cfg, s)
    team = next(c for c in cells if c["cell_type"] == "code" and MASK_MODE_OLD in _src(c))
    assert _src(team).count(MASK_MODE_OLD) == 1
    _set(team, _src(team).replace(MASK_MODE_OLD, MASK_MODE_NEW).rstrip("\n") + "\n" + MASK_CHECK)
    # the generic ablation banner talks about run 'rid', seed 1234 and the Stage 6 references: replace it
    lines = _src(cells[0]).splitlines()
    k = 0
    while k < len(lines) and (lines[k].startswith(">") or not lines[k].strip()):
        k += 1
    ref = {1234: ("8.59", "7.85", "6.05"), 4321: ("7.14", "7.51", "6.29")}[o["TRAIN_SEED"]]
    b = banner(rid, person, "maskmin", o, what, hours)
    b.insert(2, f"> Compare with: masking only, default 2 spans = {ref[0]} %, all noise on = {ref[1]} %, all noise off = "
                f"{ref[2]} % at 1 s (this seed). The log must print `STAGE 7: mask_time_min_masks = 0`.")
    _set(cells[0], "\n".join(b) + "\n\n" + "\n".join(lines[k:]))
    return nb


# ---- Colab copies for the Team-master based runs (mixed, mask-min) ----------------------------------------------------
def make_colab(kaggle_nb, rid, person, kind, o, what, hours):
    nb = copy.deepcopy(kaggle_nb)
    cells = nb["cells"]
    for c in cells:
        if c["cell_type"] == "code":
            _set(c, _src(c).replace("/kaggle/input", bc.IN_DIR).replace("/kaggle/working", bc.WORK_DIR))
    lines = _src(cells[0]).splitlines()
    k = 0
    while k < len(lines) and (lines[k].startswith(">") or not lines[k].strip()):
        k += 1
    rn = run_name(kind, o)
    b = [f"> **Stage 7, run {rid}, Google Colab copy, preset for {PEOPLE[person]}:** {what}.",
         f"> Training seed **{o['TRAIN_SEED']}**; the exam (split and trials) still uses seed 1234.",
         "> **Runtime -> Change runtime type -> T4 GPU.** Then **Runtime -> Run all**, and keep this tab open.",
         f"> About {hours} hours after a 15-minute download. `results_{rn}.json` is copied to Google Drive and downloaded at the end.",
         "> Check the log: fingerprints `5d7e7a109892` and `d3cf7dfe856e`.", ""]
    _set(cells[0], "\n".join(b) + "\n" + "\n".join(lines[k:]))
    cells.insert(1, bc.code_cell(bc.SETUP))
    cells.append(bc.code_cell(bc.FINISH))
    return nb


def readme():
    rows = []
    for rid, person, kind, o, what, hours in RUNS:
        res = f"results_{run_name(kind, o)}.json"
        sub = "french/" if kind == "french" else ""
        rows.append(f"| {rid} | {PEOPLE[person]} | `{person}/{file_name(rid, kind, o)}` | {what} | about {hours} h | "
                    f"`results/stage7/{sub}{res}` |")
    return "\n".join([
        "# Stage 7: three seeds for the headline contrast, and a test of why time masking hurts", "",
        "Generated by `scripts/build/build_stage7_notebooks.py`. Do not edit the notebooks by hand.", "",
        "The rules that judge these runs are fixed in `scripts/aggregate_stage7.py`. **Commit that file BEFORE running anything**, "
        "so the git history shows the rules came first.", "",
        "| run | person | notebook | what it is | time (T4, estimate) | result file |",
        "|---|---|---|---|---|---|", *rows, "",
        "**Priority:** run 6 first (it tests the masking explanation), then 1, 2, 3, 4, 5. Run 7 and the French runs 8 to 11 are optional.", "",
        "Every run: **Save Version -> Save & Run All (Commit)**. English runs: GPU T4, Internet On, attach "
        "`bacnguyenne/librispeech-train-clean-100`; check the fingerprints `5d7e7a109892` and `d3cf7dfe856e` in the log. "
        "French runs download Multilingual LibriSpeech themselves; check `40dfe87c`, `57f3e851`, `2e910b41`, `78209069`. "
        "Put each `.json` in `results/stage7/` (French in `results/stage7/french/`) and run "
        "`python scripts/aggregate_stage7.py`.", "",
        "Runs 1, 2, 6 and 7 have a Google Colab copy (`colab_...`). The direct and French notebooks are Kaggle only.", ""])


def main():
    master = json.loads(b6.MASTER.read_text(encoding="utf-8"))
    for rid, person, kind, o, what, hours in RUNS:
        d = OUT / person
        d.mkdir(parents=True, exist_ok=True)
        if kind == "mixed":
            nb = make_mixed(master, rid, person, o, what, hours)
        elif kind == "direct":
            nb = make_direct(rid, person, o, what, hours)
        elif kind == "french":
            nb = make_french(rid, person, o, what, hours)
        else:
            nb = make_maskmin(master, rid, person, o, what, hours)
        name = file_name(rid, kind, o)
        (d / name).write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
        print("wrote", (d / name).relative_to(ROOT))
        if kind in ("mixed", "maskmin"):
            col = make_colab(nb, rid, person, kind, o, what, hours)
            (d / ("colab_" + name)).write_text(json.dumps(col, indent=1, ensure_ascii=False), encoding="utf-8")
    (OUT / "README.md").write_text(readme(), encoding="utf-8")
    print("wrote", (OUT / "README.md").relative_to(ROOT))


if __name__ == "__main__":
    main()
