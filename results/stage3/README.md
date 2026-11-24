# Stage-3 results go here

Put the `results_mixed_novam_*.json` files that the four of us produce in this folder
(plan: [`docs/plan/STAGE3_PLAN.md`](../../docs/plan/STAGE3_PLAN.md)):

| File | Run |
|---|---|
| `results_mixed_novam_dist.json` | consistency only |
| `results_mixed_novam_sp.json` | speed perturbation only |
| `results_mixed_novam_dist_sp.json` | both together |
| `results_mixed_novam_seed4321.json` | the control again (another training seed) |

The first control, `results_mixed_novam.json`, stays in [`../stage2/`](../stage2/); the aggregator finds it there.

Then, from the `Implementation/` folder:

```bash
python scripts/aggregate_stage3.py results/stage3
```

It applies the success rule that was fixed before any result existed and writes `STAGE3_RESULTS.md`,
`stage3_summary.json` and `stage3_results.png` next to the files. It refuses to combine files that were
not tested on the same exam, and it works with fewer than five files.
