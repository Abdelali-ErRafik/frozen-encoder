# Stage-2 results go here

Put the three `results_mixed_*.json` files in this folder, but only after the go / no-go
check in [`docs/plan/GRID_PLAN.md`](../../docs/plan/GRID_PLAN.md), section 6:

| File | Model |
|---|---|
| `results_mixed_novam.json` | no archive (control) |
| `results_mixed_vam.json` | the paper's archive |
| `results_mixed_gate.json` | our gated archive |

Then, from the `Implementation/` folder:

```bash
python scripts/aggregate_stage2.py results/stage2
```

It applies the success criterion that was fixed before any result existed and writes
`STAGE2_RESULTS.md`, `stage2_summary.json` and `stage2_results.png` next to the files.
