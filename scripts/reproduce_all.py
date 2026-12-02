"""Regenerate every table, summary and figure of the project from the raw result files. No GPU, no data download.

    python scripts/reproduce_all.py                 (from the Implementation folder; a few minutes, mostly bootstrapping)
    python scripts/reproduce_all.py --no-figures    skip the figure (the slowest step)
    python scripts/reproduce_all.py --check         first verify results/MANIFEST.sha256 (the raw files are the ones we used)

It runs, in order: the aggregation script of every stage (each applies the decision rules written in its own docstring to the
raw `results_*.json` files), then the paper's tables, number macros and Figures 2-5. After it finishes, `git status` should show
no change under results/ or paper/: the committed summaries ARE what this script produces.

What it cannot do: retrain a model. The training runs are the Kaggle notebooks under notebooks/ (see REPRODUCE.md).
"""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEPS = [
    ("Phase A grid (train length x archive)", ["scripts/aggregate_grid.py", "results/grid"]),
    ("Stage 2 (mixed lengths, gate)", ["scripts/aggregate_stage2.py", "results/stage2"]),
    ("Team runs (WavLM eval mode, first sight)", ["scripts/aggregate_team.py", "results/team"]),
    ("Stage 3", ["scripts/aggregate_stage3.py", "results/stage3"]),
    ("Stage 4", ["scripts/aggregate_stage4.py", "results/stage4"]),
    ("Stage 5 (archive x WavLM mode x seed)", ["scripts/aggregate_stage5.py"]),
    ("Stage 6 (feature completion, which part of train mode)", ["scripts/aggregate_stage6.py"]),
    ("French (second corpus)", ["scripts/aggregate_french.py"]),
    ("Stage 7 (three seeds, masking minimum)", ["scripts/aggregate_stage7.py"]),
    ("Stage 8 (other frozen encoders, French)", ["scripts/aggregate_stage8.py"]),
    ("Paper: tables and number macros", ["paper/make_tables.py"]),
    ("Paper: Figures 2-5", ["paper/make_figures.py"]),
]


def main():
    if "--check" in sys.argv:
        r = subprocess.run([sys.executable, "scripts/make_manifest.py", "--check"], cwd=ROOT)
        if r.returncode:
            sys.exit("the raw result files differ from results/MANIFEST.sha256: stop and find out why")
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    failed = []
    for name, cmd in STEPS:
        if "--no-figures" in sys.argv and "make_figures" in cmd[0]:
            print(f"  skip  {name}")
            continue
        t = time.time()
        r = subprocess.run([sys.executable, *cmd], cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8")
        ok = r.returncode == 0
        print(f"  {'ok  ' if ok else 'FAIL'}  {name}  ({time.time() - t:.0f} s)")
        if not ok:
            failed.append(name)
            print("        " + "\n        ".join((r.stdout + r.stderr).strip().splitlines()[-6:]))
    print()
    if failed:
        sys.exit("failed: " + "; ".join(failed))
    print("Everything regenerated. `git status` should show no change under results/ or paper/.")


if __name__ == "__main__":
    main()
