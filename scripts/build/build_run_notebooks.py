"""Write one ready-to-run notebook per person per run.

The master notebook (notebooks/VAM_ECAPA_Grid_Kaggle.ipynb) is configured by three
values in one cell. Asking four people to edit those by hand invites exactly the
mistake that would make their runs incomparable, so every run gets its own copy
with the values already set. Everything in a copy is the master's, except:

  * the configuration cell, where only the three values (and its header) change;
  * the intro cell, which gains a banner saying whose run it is and which file
    to send back.

    python scripts/build/build_run_notebooks.py       (from the Implementation folder)

Run it again after changing the master (build_grid_notebook.py). The smoke test
fails if the copies on disk are out of date.
"""
import copy
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]      # the Implementation folder
MASTER = ROOT / "notebooks" / "VAM_ECAPA_Grid_Kaggle.ipynb"
OUT = ROOT / "notebooks" / "runs"

PEOPLE = {"abdelali": "Abdelali", "abdellah": "Abdellah", "ahmed": "Ahmed",
          "mohamed": "Mohamed"}

# (person, label, TRAIN_SECONDS, USE_ARCHIVE, GATE)
# Phase A (the paper, then the teacher's extension) is "run1" to "run6".
# Stage 2 (our contribution) starts only after the go/no-go check in
# docs/plan/GRID_PLAN.md, section 6.
ASSIGNMENTS = [
    ("abdellah", "run1", 1.0, True, False),
    ("abdellah", "run2", 1.0, False, False),
    ("ahmed", "run3", 2.0, True, False),
    ("ahmed", "run4", 2.0, False, False),
    ("abdelali", "run5", 3.0, True, False),
    ("mohamed", "run6", 3.0, False, False),
    ("abdellah", "stage2", "mixed", False, False),
    ("abdelali", "stage2", "mixed", True, False),
    ("mohamed", "stage2", "mixed", True, True),
]

HEADER_OLD = "#  THE ONLY CELL YOU EDIT.     One run = one (train length, archive) pair."


def kind(use, gate):
    return "gate" if gate else ("vam" if use else "novam")


def run_name(tr, use, gate):
    """Same formula as the notebook's configuration cell."""
    return f"mixed_{kind(use, gate)}" if tr == "mixed" else f"train{tr:g}s_{kind(use, gate)}"


def file_name(label, tr, use, gate):
    return f"{label}_{run_name(tr, use, gate)}.ipynb"


def describe(tr, use, gate):
    train = "mixed 1-3 s" if tr == "mixed" else f"{tr:g} s"
    arch = {"gate": "ON, gated (our contribution)", "vam": "ON (the paper's)",
            "novam": "OFF"}[kind(use, gate)]
    return train, arch


def _text(cell):
    return "".join(cell["source"])


def _set(cell, s):
    parts = s.split("\n")
    lines = [p + "\n" for p in parts[:-1]]
    if parts[-1] != "":
        lines.append(parts[-1])
    cell["source"] = lines


def _sub(text, pattern, repl):
    new, n = re.subn(pattern, repl, text, flags=re.M)
    assert n == 1, f"expected exactly one match for {pattern!r}, found {n}"
    return new


def make(master, person, label, tr, use, gate):
    """Return a copy of the master notebook preset for one run."""
    nb = copy.deepcopy(master)
    name = PEOPLE[person]
    cells = nb["cells"]

    cfg = [c for c in cells if c["cell_type"] == "code" and "THE ONLY CELL YOU EDIT" in _text(c)]
    assert len(cfg) == 1, "could not find the configuration cell"
    s = _text(cfg[0])
    assert HEADER_OLD in s, "the configuration cell header changed"
    s = s.replace(HEADER_OLD, f"#  PRESET for {name} ({label}). Do not edit anything.   "
                              "One run = one (train length, archive) pair.")
    tr_txt = '"mixed"' if tr == "mixed" else repr(float(tr))
    s = _sub(s, r"^(TRAIN_SECONDS = )\S+( +#)", lambda m: m.group(1) + tr_txt + m.group(2))
    s = _sub(s, r"^(USE_ARCHIVE   = )(True|False)( +#)",
             lambda m: m.group(1) + str(use) + m.group(3))
    s = _sub(s, r"^(GATE          = )(True|False)( +#)",
             lambda m: m.group(1) + str(gate) + m.group(3))
    _set(cfg[0], s)

    intro = cells[0]
    assert intro["cell_type"] == "markdown"
    train, arch = describe(tr, use, gate)
    folder = "stage2" if label == "stage2" else "grid"
    banner = [
        f"> **This copy is preset for {name}: {label}.** Train on **{train}** clips, "
        f"Vector Archive **{arch}**.",
        "> Do not edit anything. Set the GPU to **T4**, Internet **On**, attach the dataset",
        "> `bacnguyenne/librispeech-train-clean-100`, then **Run All**.",
        f"> When it finishes, download **`results_{run_name(tr, use, gate)}.json`** from "
        f"the Output panel and upload it to `Implementation/results/{folder}/` on GitHub "
        "(steps: docs/plan/TEAM_WORKFLOW.md, section 4). If that is hard, send it to Abdelali.",
    ]
    if label == "stage2":
        banner.append("> **Stage 2: start this only after the go / no-go check** "
                      "(docs/plan/GRID_PLAN.md, section 6).")
    _set(intro, "\n".join(banner) + "\n\n" + _text(intro))
    return nb


def readme():
    rows = []
    for person, label, tr, use, gate in ASSIGNMENTS:
        train, arch = describe(tr, use, gate)
        folder = "stage2" if label == "stage2" else "grid"
        rows.append(f"| {PEOPLE[person]} | `{person}/{file_name(label, tr, use, gate)}` | "
                    f"{train} | {arch} | `results_{run_name(tr, use, gate)}.json` "
                    f"to `results/{folder}/` |")
    return "\n".join([
        "# One notebook per person per run",
        "",
        "Each notebook is the master grid notebook "
        "([`../VAM_ECAPA_Grid_Kaggle.ipynb`](../VAM_ECAPA_Grid_Kaggle.ipynb)) with its three",
        "settings already filled in. **Do not edit anything in it.** The files are generated",
        "by `scripts/build/build_run_notebooks.py`; do not edit them by hand either.",
        "",
        "| Person | Notebook | Trains on | Vector Archive | Result file, and where to upload it |",
        "|---|---|---|---|---|",
        *rows,
        "",
        "`run1` to `run6` are Phase A (the paper's own comparison, then the teacher's "
        "extension). The `stage2` notebooks are our contribution: start them only after the",
        "go / no-go check in [`docs/plan/GRID_PLAN.md`](../../docs/plan/GRID_PLAN.md), "
        "section 6.",
        "",
        "To run one: Kaggle, **New Notebook**, **File, Import Notebook**, upload your file. "
        "Settings: GPU **T4**, Internet **On**. **Add Data**, attach",
        "`bacnguyenne/librispeech-train-clean-100`. **Run All**. Compare the two fingerprints "
        "the notebook prints with your teammates'. Full steps and the rules that keep the "
        "runs comparable are in [`GRID_PLAN.md`](../../docs/plan/GRID_PLAN.md), sections 4 "
        "and 5. How we share the work on GitHub, and how to upload your result, is in "
        "[`TEAM_WORKFLOW.md`](../../docs/plan/TEAM_WORKFLOW.md).",
        "",
    ])


def main():
    master = json.loads(MASTER.read_text(encoding="utf-8"))
    wanted = set()
    for person, label, tr, use, gate in ASSIGNMENTS:
        nb = make(master, person, label, tr, use, gate)
        path = OUT / person / file_name(label, tr, use, gate)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
        wanted.add(path.resolve())
        print(f"wrote {path.relative_to(ROOT).as_posix()}")
    for stale in OUT.glob("*/*.ipynb"):                  # generated files only
        if stale.resolve() not in wanted:
            stale.unlink()
            print(f"removed stale {stale.relative_to(ROOT).as_posix()}")
    (OUT / "README.md").write_text(readme(), encoding="utf-8")
    print(f"wrote {(OUT / 'README.md').relative_to(ROOT).as_posix()}  "
          f"({len(ASSIGNMENTS)} notebooks)")


if __name__ == "__main__":
    main()
