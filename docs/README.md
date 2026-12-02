# Documentation index

Which documents describe the work as it ended, and which describe how we got there. Where a historical document disagrees with
the paper (`../paper/main.tex`) or with the summaries in `../results/`, **the paper and the summaries win**.

## Current

| Document | What it is |
|---|---|
| `report/audit/TOOLKIT_AUDIT.md` | Static audit of four toolkits for the frozen-encoder mismatch, with pinned commits and exact file/line references; `repro_train_mode.py` reproduces the mismatch on the real WavLM-Base+ |
| `../paper/REVIEW_SELF.md` | Our own referee report of the draft, with what would change the verdict |
| `../paper/REFERENCES_CHECK.md` | What each cited work says, checked against its text (page pointers, limits of the check) |
| `../paper/VENUE.md` | An honest assessment of where the work fits (journal vs. workshop), with the journal-metrics caveats |
| `../results/stage*/STAGE*_RESULTS.md`, `../results/stage5/french/FRENCH_RESULTS.md` | The summaries produced by the aggregation scripts: tables, intervals and the verdicts of the pre-set decision rules |
| `plan/TEAM_WORKFLOW.md`, `plan/AI_RESEARCH_PROTOCOL.md`, `plan/ai_log/` | How the team worked on GitHub, the rules for AI assistance and each person's log of it |

## Written during the work (a snapshot of what we believed on that date)

| Document | Date | Note |
|---|---|---|
| `report/SUIVI_2026-11-26.md` | 26-27 Nov | Progress report written before Stage 6 and the toolkit audit |
| `report/MOHAMED_EXPERIMENTS.md` | 29 Nov | One team member's experiment report. It predates the Stage 6 mechanism ablation and the second seeds; its French section used the original (train-mode) recipe |
| `report/PHASE_A_REVIEW.md`, `report/STAGE_RESULTS_REVIEW.md` | 19-25 Nov | Reviews of the first grid of runs and of the first stages |
| `report/RESULTS.md`, `plan/GRID_PLAN.md`, `plan/STAGE3_PLAN.md`, `plan/STAGE4_PLAN.md` | Nov | The first run and the plans for the later stages |
| `howto/`, `guide.html` | Nov | Run guides for the first Kaggle/Colab runs; `../REPRODUCE.md` is the current guide |

Statements in these snapshots that the later evidence overturned are not edited away, because the history of what we believed
and when is part of the record. One example: before run B, an early draft said the vector archive's effect "reverses" with the
encoder's mode; Stage 5 shows it does not.
