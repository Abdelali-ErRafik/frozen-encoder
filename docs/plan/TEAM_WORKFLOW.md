# How the four of us work on this repository

Written for the four team members. It takes ten minutes to read. You do not need to know
git: every step below can be done on the GitHub website.

The plan itself (what we are testing and why) is in [`GRID_PLAN.md`](GRID_PLAN.md). This
page is only about **how we share the work**.

---

## 1. One-time setup

**Abdelali (the owner), before inviting anyone**

1. Push the project to GitHub, so everyone starts from the same folder layout.
2. On GitHub: **Settings, Collaborators, Add people**. Add the other three by GitHub
   username. The repository is private, so each person gets an email and must **accept the
   invitation** before they can see anything.
3. Create the five issues in section 3. Optional: **Projects, New project, Board**, then add
   the issues. You see To do, Running and Done at a glance.

**Everyone**

1. Accept the GitHub invitation.
2. Have a Kaggle account **with phone verification**. Kaggle asks for it before it allows a
   GPU and internet. Each account has 30 GPU hours a week, which is more than we need.
3. Kaggle cannot read a private repository, so you download your notebook from GitHub and
   upload it to Kaggle by hand (section 4). Nothing to install.

---

## 2. Who does what

| | Runs | Report section (in `docs/report/sections/`) | Also |
|---|---|---|---|
| **Abdelali** | run 5, then `stage2_mixed_vam` | `00_intro_and_conclusion.md` | merges the result files, runs the aggregators, posts the go / no-go |
| **Abdellah** | runs 1 and 2, then `stage2_mixed_novam` | `01_problem.md` | posts the first dial result |
| **Ahmed** | runs 3 and 4 | `02_method.md` | checks that our gate is the paper's Equation 4 with one extra factor |
| **Mohamed** | run 6, then `stage2_mixed_gate` | `03_results_and_contribution.md` | |

Everyone keeps their own AI log in `docs/plan/ai_log/<your name>.md`. The reasons for this
split are in [`GRID_PLAN.md`](GRID_PLAN.md), section 3. The `stage2_*` runs wait for the go /
no-go (issue 5).

Your notebooks are in `Implementation/notebooks/runs/<your name>/`. They are already set up.

---

## 3. The five issues

Create them on GitHub (**Issues, New issue**), assign each person to their own, and paste the
checklist as the description. GitHub shows a progress bar from the ticked boxes.

**Issue 1: Abdelali's tasks**

```
- [ ] Run 5: notebooks/runs/abdelali/run5_train3s_vam.ipynb -> results_train3s_vam.json
- [ ] Merge the result pull requests as they arrive
- [ ] Run python scripts/aggregate_grid.py results/grid and commit the outputs
- [ ] Post the go / no-go on issue 5
- [ ] Stage 2, after the go: stage2_mixed_vam.ipynb -> results_mixed_vam.json
- [ ] Write docs/report/sections/00_intro_and_conclusion.md
- [ ] Merge the four AI logs into the report section "AI-assisted research under human control"
- [ ] Keep my own AI log: docs/plan/ai_log/abdelali.md
```

**Issue 2: Abdellah's tasks**

```
- [ ] Run 1: notebooks/runs/abdellah/run1_train1s_vam.ipynb -> results_train1s_vam.json
- [ ] Post the dial table from run 1 (notebook section 6) as a comment on issue 5
- [ ] Run 2: run2_train1s_novam.ipynb -> results_train1s_novam.json
- [ ] Stage 2, after the go: stage2_mixed_novam.ipynb -> results_mixed_novam.json
- [ ] Write docs/report/sections/01_problem.md
- [ ] Keep my own AI log: docs/plan/ai_log/abdellah.md
```

**Issue 3: Ahmed's tasks**

```
- [ ] Run 3: notebooks/runs/ahmed/run3_train2s_vam.ipynb -> results_train2s_vam.json
- [ ] Run 4: run4_train2s_novam.ipynb -> results_train2s_novam.json
- [ ] Read TVAMSP.forward in src/vam_ecapa_impl.py and confirm, in a comment here, that
      the gate is Equation 4 with one extra factor (or say what does not match)
- [ ] Write docs/report/sections/02_method.md
- [ ] Keep my own AI log: docs/plan/ai_log/ahmed.md
```

**Issue 4: Mohamed's tasks**

```
- [ ] Run 6: notebooks/runs/mohamed/run6_train3s_novam.ipynb -> results_train3s_novam.json
- [ ] Stage 2, after the go: stage2_mixed_gate.ipynb -> results_mixed_gate.json
- [ ] Write docs/report/sections/03_results_and_contribution.md (once the results are in)
- [ ] Keep my own AI log: docs/plan/ai_log/mohamed.md
```

**Issue 5: Go / no-go for stage 2** (shared, Abdelali posts the verdict)

```
Stage 2 (the gated archive) only makes sense if Phase A shows a problem to solve.
Decide when runs 1, 2, 5 and 6 are in, using GRID_RESULTS.md and the dial:
- [ ] Does the archive's effect change sign with test length (run 1 against 2, run 5 against 6)?
- [ ] Is the archive's cost at 3 s outside the noise (the confidence interval excludes zero)?
- [ ] Does the best archive strength depend on clip length (the dial)?
Verdict, as a comment: GO (start the stage2_* notebooks) or NO-GO (we switch to the
noise-robustness alternative; see GRID_PLAN.md section 6).
```

---

## 4. Doing one run, step by step

1. On GitHub, open `Implementation/notebooks/runs/<your name>/`, click your file, then the
   **Download raw file** icon at the top right of the file view.
2. On Kaggle: **New Notebook, File, Import Notebook**, upload that file. Settings: GPU
   **T4**, Internet **On**. **Add Data**, attach `bacnguyenne/librispeech-train-clean-100`.
3. **Run All**. Check the lines the notebook prints (see the rules in section 5), and compare
   the two fingerprints with your teammates in the group chat.
4. At the end it must say `skipped batches: 0`. Download `results_<run name>.json` from the
   Output panel. It is under 1 MB.
5. Upload it to GitHub. Open `Implementation/results/grid/` (or `results/stage2/` for a
   `stage2_*` run), **Add file, Upload files**, choose the file. Under "Commit changes" pick
   **Create a new branch for this commit and start a pull request**, then **Propose changes**
   and **Create pull request**. Fill in the checklist that appears.
6. Tick your box in your issue. Abdelali merges the pull request.

If any of this is hard, send the file to Abdelali and he uploads it for you. Never rename it:
the aggregator finds files by their names.

---

## 5. Rules

**To keep the runs comparable** (the full reasons are in `GRID_PLAN.md`, section 4)

1. Edit nothing in your notebook. The settings are already filled in.
2. Same dataset as everyone: `bacnguyenne/librispeech-train-clean-100`.
3. The two fingerprints (`split fingerprint`, `trial fingerprint`) must be identical in
   every run. If yours differ, you attached a different dataset. Stop and tell the group.
4. GPU **T4** for everyone. The line `mixed precision:` must say the same as in the others.
5. A run ends with `skipped batches: 0`. Anything else: repeat the run.

**To keep the repository clean**

6. Never push straight to `main`. Use a pull request, as in step 5 above. The website does
   this for you when you pick "Create a new branch".
7. Each file has one writer. You edit your own report section and your own AI log, and
   nobody else's. That is what stops two of us overwriting each other.
8. Only Abdelali writes the combined results (`GRID_RESULTS.md` and the figures), after all
   files are in.
9. Do not change shared code (`src/`, `scripts/`, `tests/`, the master notebooks in
   `notebooks/`) without telling the group first. A changed model would make runs that were
   already done incomparable. Found a bug? Open an issue and paste the **whole** log, not
   the last line. Code changes go in a pull request that another person reads.
10. Never commit a password, a Kaggle token or a model checkpoint (`.pt`). The checkpoints
    are ignored on purpose: they are 441 MB each.

GitHub may offer to protect `main` (Settings, Branches). On a free private repository it
often does not, so do not rely on it: rule 6 is a promise between us.

---

## 6. Writing your report section

Open your file in `docs/report/sections/`, click the pencil icon, write, and propose the
change as a pull request, the same way as in section 4. Each file starts with a short list of
what the section must answer. Write only the part that belongs to you.

## 7. Your AI log

The teacher asked us to use AI assistants as researchers and to control them. The evidence is
a record of what we asked, what the AI answered, what we **checked**, and what we did about
it. Add a line to your own file whenever an AI answer changes something in the project. The
method, the checks and the real mistakes found so far are in
[`AI_RESEARCH_PROTOCOL.md`](AI_RESEARCH_PROTOCOL.md).

## 8. If something goes wrong

Comment on your issue with the **whole** log. Every real bug in this project was found from a
complete log, never from a description.
