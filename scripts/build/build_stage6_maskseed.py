"""Stage 6, run 6: the time-masking-only arm again, with a SECOND TRAINING SEED (4321).

Why: in run 4 (seed 1234) masking alone gave 8.59 % at 1 s, worse than every noise source on at once (7.85 %).
The pre-registered rule returned UNCLEAR. That is the arm the mechanism claim rests on, and it has one seed.
This run gives it two. Seed 4321 already has its own references, so the same R2 rule applies unchanged:
    all on  (WavLM train mode)  results/stage3/results_mixed_novam_seed4321.json            7.51 % at 1 s
    all off (WavLM eval mode)   results/stage5/results_mixed_novam_wavlmeval_seed4321.json  6.29 % at 1 s

The exam does NOT change: SEED = 1234 still builds the speaker split and the 8,000 trials; only TRAIN_SEED
(weights, batch order) becomes 4321. The notebook asserts the fingerprints 5d7e7a109892 / d3cf7dfe856e.

    python scripts/build/build_stage6_maskseed.py        (from the Implementation folder)
"""
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_stage6_notebooks as b6  # noqa: E402

ROOT = b6.ROOT
PART, PERSON, RUN, HOURS, SEED = "mask", "abdelali", "6", 2, 4321
RUN_NAME = f"{b6.ablation_run_name(PART)}_seed{SEED}"
FILE = f"stage6_{RUN_NAME}.ipynb"


def _src(c):
    return "".join(c["source"])


def make():
    master = json.loads(b6.MASTER.read_text(encoding="utf-8"))
    nb = b6.make_ablation(master, RUN, PERSON, PART, HOURS)
    cells = nb["cells"]
    # the settings cell: the one holding TRAIN_SEED
    cfg = next(c for c in cells if c["cell_type"] == "code" and re.search(r"^TRAIN_SEED\s*=\s*1234", _src(c), re.M))
    s = re.sub(r"^(TRAIN_SEED\s*=\s*)1234", lambda m: m.group(1) + str(SEED), _src(cfg), count=1, flags=re.M)
    assert f"TRAIN_SEED    = {SEED}" in s or f"TRAIN_SEED = {SEED}" in s.replace("  ", " ")
    cfg["source"] = s.splitlines(keepends=True)
    # banner: the generic ablation banner says seed 1234 and quotes the seed-1234 references
    b = _src(cells[0])
    old = ("> Archive **off**, seed **1234**, everything else as the control. Compare with all noise on = 7.85 % and "
           "all noise off = 6.05 % at 1 s.")
    assert old in b
    b = b.replace(old, f"> Archive **off**, **training seed {SEED}** (the speaker split and trials still use 1234), "
                       "everything else as the control. Compare with all noise on = 7.51 % and all noise off = "
                       "6.29 % at 1 s (both at seed 4321).")
    b = b.replace(f"Stage 6, run {RUN},", f"Stage 6, run {RUN} (second seed of the masking arm),")
    b = b.replace(f"results_{b6.ablation_run_name(PART)}.json", f"results_{RUN_NAME}.json")
    cells[0]["source"] = b.splitlines(keepends=True)
    return nb


def main():
    d = b6.OUT / PERSON
    d.mkdir(parents=True, exist_ok=True)
    kag = make()
    (d / FILE).write_text(json.dumps(kag, indent=1, ensure_ascii=False), encoding="utf-8")
    col = b6.make_ablation_colab(kag, RUN, PERSON, PART, HOURS)
    c0 = _src(col["cells"][0])
    c0 = c0.replace(f"results_{b6.ablation_run_name(PART)}.json", f"results_{RUN_NAME}.json")
    col["cells"][0]["source"] = c0.splitlines(keepends=True)
    (d / ("colab_" + FILE)).write_text(json.dumps(col, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", (d / FILE).relative_to(ROOT))
    print("wrote", (d / ("colab_" + FILE)).relative_to(ROOT))


if __name__ == "__main__":
    main()
