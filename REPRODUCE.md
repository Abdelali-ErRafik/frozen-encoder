# Reproducing the work

Two levels, with very different cost.

## Level 1: every number, table and figure, no GPU

```bash
pip install -r requirements.txt
python scripts/reproduce_all.py --no-figures --check     # --no-figures skips the slowest step (the figures)
git status                                               # should show no change under results/ or paper/
```

`--check` first compares every raw `results_*.json` with `results/MANIFEST.sha256`. Then each stage's `aggregate_*.py` re-applies
its decision rules (written in the script's docstring) and rewrites its summary, and `paper/make_tables.py` rebuilds the paper's
tables and number macros. Nothing is typed by hand: the paper's prose uses the macros in `paper/numbers.tex`.

Tests that need no data and no GPU (they exercise the notebooks' code on a small random-weight WavLM and the aggregators on
stand-in files): `pip install -r requirements-tests.txt`, then `python tests/smoke_test_stage7.py` (also `smoke_test_stage6.py`,
`smoke_test_stage5.py`, ...).

The mismatch itself, in a minute on a CPU (uses the real WavLM-Base+, which it downloads from Hugging Face on first use):
`python docs/report/audit/repro_train_mode.py`. Its output from our run is in `docs/report/audit/repro_train_mode_output.txt`.

## Level 2: retrain the models (GPU)

Every result file was produced by one Kaggle notebook (GPU **T4**, Internet **on**). `notebooks/<stage>/README.md` lists, for each
run, the notebook, the person, the time and the result file it writes. Colab copies (`colab_*.ipynb`) exist for some runs of the
earlier stages that were assigned to people without Kaggle hours, and **for every run of Stages 7 and 8 in `notebooks/colab/`**
(`notebooks/colab/README.md`; the Kaggle notebooks stay the reference).

1. **Data.** English runs attach the Kaggle dataset `bacnguyenne/librispeech-train-clean-100`, a third-party mirror of
   LibriSpeech `train-clean-100`; the Colab copies download it from OpenSLR themselves. French runs download
   Multilingual LibriSpeech from Hugging Face (`facebook/multilingual_librispeech`, config `french`).
2. **Run.** Open the notebook on Kaggle, **Save Version → Save & Run All (Commit)**. Plain *Run All* does not keep the
   results file. A 12-epoch English run takes about 2 hours on a T4 (an estimate from our runs).
3. **Check the exam.** The log must print the protocol fingerprints. English: `5d7e7a109892` (split) and `d3cf7dfe856e` (trials).
   French: `40dfe87c…`, `57f3e851…`, `2e910b41…`, `78209069…`. A different fingerprint means a different exam: the aggregators
   refuse such a file.
4. **Add the result.** Copy `results_<run_name>.json` into the folder the stage README names (`results/stage7/` for Stage 7),
   run that stage's aggregator (`python scripts/aggregate_stage7.py`), and regenerate the manifest
   (`python scripts/make_manifest.py`).

### Seeds

`SEED = 1234` builds the speaker split and the 8,000 trials in every notebook and must never change. `TRAIN_SEED` sets the weights
and the batch order; the repeated runs use 4321 and 2026. A run with the same `TRAIN_SEED` reproduces its scores exactly: an
independent re-run of one of ours matched all 8,000 trial scores, and two separate notebooks produced bit-identical baselines.

### Stage 7: do this before running anything

`scripts/aggregate_stage7.py` states, in its docstring, what counts as "the effect is robust over three seeds" and "the masking
explanation is supported". **Commit that file before running any Stage 7 notebook**, so the history shows the rules came first.
Then run in the order in `notebooks/stage7/README.md` (run 6 first).

## Regenerating the notebooks

The notebooks are generated, not hand-edited: `python scripts/build/build_stage7_notebooks.py` (and the sibling
`build_stage*.py`) rewrite them from the master notebooks. The smoke tests assert that the notebooks on disk are exactly what the
builders write today.
