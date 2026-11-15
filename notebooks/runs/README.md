# One notebook per person per run

Each notebook is the master grid notebook ([`../VAM_ECAPA_Grid_Kaggle.ipynb`](../VAM_ECAPA_Grid_Kaggle.ipynb)) with its three
settings already filled in. **Do not edit anything in it.** The files are generated
by `scripts/build/build_run_notebooks.py`; do not edit them by hand either.

| Person | Notebook | Trains on | Vector Archive | Result file, and where to upload it |
|---|---|---|---|---|
| Abdellah | `abdellah/run1_train1s_vam.ipynb` | 1 s | ON (the paper's) | `results_train1s_vam.json` to `results/grid/` |
| Abdellah | `abdellah/run2_train1s_novam.ipynb` | 1 s | OFF | `results_train1s_novam.json` to `results/grid/` |
| Ahmed | `ahmed/run3_train2s_vam.ipynb` | 2 s | ON (the paper's) | `results_train2s_vam.json` to `results/grid/` |
| Ahmed | `ahmed/run4_train2s_novam.ipynb` | 2 s | OFF | `results_train2s_novam.json` to `results/grid/` |
| Abdelali | `abdelali/run5_train3s_vam.ipynb` | 3 s | ON (the paper's) | `results_train3s_vam.json` to `results/grid/` |
| Mohamed | `mohamed/run6_train3s_novam.ipynb` | 3 s | OFF | `results_train3s_novam.json` to `results/grid/` |
| Abdellah | `abdellah/stage2_mixed_novam.ipynb` | mixed 1-3 s | OFF | `results_mixed_novam.json` to `results/stage2/` |
| Abdelali | `abdelali/stage2_mixed_vam.ipynb` | mixed 1-3 s | ON (the paper's) | `results_mixed_vam.json` to `results/stage2/` |
| Mohamed | `mohamed/stage2_mixed_gate.ipynb` | mixed 1-3 s | ON, gated (our contribution) | `results_mixed_gate.json` to `results/stage2/` |

`run1` to `run6` are Phase A (the paper's own comparison, then the teacher's extension). The `stage2` notebooks are our contribution: start them only after the
go / no-go check in [`docs/plan/GRID_PLAN.md`](../../docs/plan/GRID_PLAN.md), section 6.

To run one: Kaggle, **New Notebook**, **File, Import Notebook**, upload your file. Settings: GPU **T4**, Internet **On**. **Add Data**, attach
`bacnguyenne/librispeech-train-clean-100`. **Run All**. Compare the two fingerprints the notebook prints with your teammates'. Full steps and the rules that keep the runs comparable are in [`GRID_PLAN.md`](../../docs/plan/GRID_PLAN.md), sections 4 and 5. How we share the work on GitHub, and how to upload your result, is in [`TEAM_WORKFLOW.md`](../../docs/plan/TEAM_WORKFLOW.md).
