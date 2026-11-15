# Grid results go here

Put the six `results_train*.json` files that the four of us produce in this folder:

| File | Run |
|---|---|
| `results_train1s_vam.json` | run 1 |
| `results_train1s_novam.json` | run 2 |
| `results_train2s_vam.json` | run 3 |
| `results_train2s_novam.json` | run 4 |
| `results_train3s_vam.json` | run 5 |
| `results_train3s_novam.json` | run 6 |

Then, from the `Implementation/` folder:

```bash
python scripts/aggregate_grid.py results/grid
```

It refuses to combine files that were not tested on the same exam, and writes
`GRID_RESULTS.md`, `grid_summary.json`, `grid_lines.png`, `grid_heatmaps.png` and
`grid_dial.png` next to them. It also works with fewer than six files.

Plan and rules: [`docs/plan/GRID_PLAN.md`](../../docs/plan/GRID_PLAN.md).
