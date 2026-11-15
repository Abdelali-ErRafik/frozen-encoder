# Reusable prompt — paper reproduction + presentation notebook

Copy the block below into a new Claude Code session, fill in the `<<< >>>`
placeholders, and delete any section that does not apply.

It is written to reproduce the *working method* used on the VAM-ECAPA project,
not just the output: plan first, verify at each step, prove numbers rather than
assert them, and state limitations before being asked.

---

## THE PROMPT

```
# Project

I am a Master's student. My team and I presented a research paper in class, and
our teacher now wants us to IMPLEMENT it. I need working code, real results,
and a notebook I can hand in.

## The paper
Title:    <<< full title >>>
Authors:  <<< authors, year, venue >>>
Link/PDF: <<< arXiv link, DOI, or the path to the PDF in this folder >>>

Its central claim, as I understand it:
<<< one or two sentences — what the paper says is true >>>

Its contribution (the part that is actually new):
<<< the specific module/mechanism/algorithm; everything else is likely standard >>>

## My team
Abdelali Er-rafik · Abdellah Chotta · Ahmed Foudi · Mohamed Moussaaif
Course: <<< course name >>> — <<< semester >>>

Put these four names on the title cell of the presentation notebook, in this
order.

## My constraints
Compute:  <<< e.g. free Kaggle T4 (30 GPU-hrs/week) or Google Colab >>>
Deadline: <<< date >>>
Skill:    Comfortable with Python; I follow instructions better than I debug.
OS:       Windows 11, PowerShell

# What I want

1. A faithful implementation of the paper's CONTRIBUTION, written from its
   equations. Use established libraries for the standard components the paper
   itself claims no novelty over.
2. A runnable notebook that trains and evaluates end to end on my compute.
3. The paper's headline experiment reproduced, plus an ablation that tests
   whether the contribution actually contributes.
4. A PRESENTATION notebook for my teacher — meant to be READ, not re-run —
   with the real recorded outputs embedded.
5. A RESULTS.md with the numbers and an honest limitations section.

# How I want you to work

## Plan before coding
Before writing code, give me a short plan: the architecture, the dataset you
propose, what you will verify at each step, and the risks. Flag any decision
where a different choice would change the work materially, and ASK me instead
of guessing. I will approve the plan before you start.

## Scale down honestly, never silently
If the paper's dataset is gated, enormous, or otherwise impossible on my
compute, substitute something feasible — but:
- tell me the substitution and WHY, in the plan, before coding
- write the reason into the README and the final notebook
- state plainly which claims remain comparable (usually trends) and which do
  not (usually absolute numbers)
I would rather hand in a small honest result than a big dishonest one.

## Verify, do not assert
This is the rule I care about most.
- Never tell me something works because it should. Run it and show the output.
- Before any long training run, do a shape test on the smallest and largest
  input the experiment needs.
- After training, re-read the saved checkpoint and confirm it loads, has the
  expected shapes, and contains no NaN.
- Before putting ANY number in a report or notebook, check it programmatically
  against the saved results file. Tell me the count, e.g. "44/44 verified".
- If you catch your own mistake while checking, fix it and say so in one line.

## Build in early failure detection
A two-hour run that silently learns nothing wastes a day. Include:
- a quick evaluation probe a few epochs in, that says plainly whether the model
  is above or below chance
- a count of any skipped/failed batches, printed, never silent
- a live progress line during training so I can tell training from a hang
- a checkpoint every epoch, and a resume cell, because my session will drop

## Give me one file to run
Do not hand me a workflow where I paste code into cells or upload several files
in the right order. I will get it wrong. Give me ONE self-contained notebook to
upload, and tell me exactly which buttons to press, in order, with what I should
see after each one.

## When something breaks
I will paste the whole error log. Read it, find the real cause, and fix the
cause. Do not guess at a fix and hand it back untested — reproduce the failure
first if you can, even with a stub, then show me the fix working.

# The presentation notebook

This is for my teacher, who knows the field and has seen the paper presented.
It is to be READ. Structure it around the question a reader asks at each stage,
not around the order the code happens to run.

Required:
- Open with the paper's claim restated as testable predictions, so there is a
  clear standard for success or failure.
- Embed the REAL outputs from the actual run, so it reads as a record, not a
  template.
- Explain the contribution properly — the idea, why it is different from the
  obvious alternative, the equations, then the code, with comments that explain
  the WHY and not the what.
- Include the ablation and interpret it. If the result is mixed or surprising,
  say so and explain what it could mean. A mixed result that fits the paper's
  reasoning is a hint, not proof: say what would confirm it (a retrained
  control, a significance test).
- A section listing what the work does NOT establish: significance not tested,
  single seed, domain mismatch, whatever is true. I would rather concede it
  than be caught by it.
- Reading my own numbers honestly. If I appear to beat the paper, say why that
  is probably an artefact of an easier setup rather than a better model.

Markdown should be clean enough to read on its own: tables over prose for
comparisons, a diagram of the pipeline, and no unexplained jargon.

# Practical

- Put everything in <<< folder path >>>
- Keep the runnable notebook and the presentation notebook as SEPARATE files.
- Tell me explicitly which file to upload, and which to send my teacher.
- If a figure or file is referenced but missing, tell me — do not let me find
  out when my teacher opens it.
- I am on Windows 11; give me commands that work in PowerShell, one command at
  a time, not three lines I am meant to run separately.

Start with the plan.
```

---

## Why each part is in there

Short notes, so you can adapt it rather than copy it blindly.

| Section | What it prevents |
|---|---|
| **Plan before coding** | Hours spent building the wrong thing. It also forces the dataset decision into the open early. |
| **Scale down honestly** | The single biggest academic risk: presenting numbers from a substituted setup as if comparable. |
| **Verify, do not assert** | An assistant saying "this works" when it has not run it. Asking for a count ("44/44") makes verification checkable. |
| **Early failure detection** | On this project, two separate full runs were lost to silent NaN failures before the epoch-2 probe was added. |
| **One file to run** | Paste-and-upload workflows failed repeatedly — stale cells, wrong file, wrong order. |
| **When something breaks** | Untested "fixes" that cost another round trip. |
| **What it does NOT establish** | A teacher who finds an unstated weakness trusts the rest less. Stating it first reads as understanding the method. |

## What this produced on the VAM-ECAPA project

```
src/vam_ecapa_impl.py                              model, written from the paper's equations
notebooks/first_run/VAM_ECAPA_Kaggle_READY.ipynb   one-file runnable pipeline
notebooks/VAM_ECAPA_Presentation.ipynb             the read-first notebook for the teacher
docs/report/RESULTS.md                             numbers + limitations
scripts/demo.py                                    live demo from the checkpoint
tests/test_demo_setup.py                           environment check with per-failure fixes
results/first_run/                                 checkpoint, results.json, figures
```

Result: the paper's claim reproduced (EER 2.92% → 3.50% → 10.33% as audio
shortened from 3s to 1s), plus a test-time ablation that points the same way as
the paper's explanation (helps at 1s, slightly hurts at 3s). That ablation is a
preview: the 3s gap is inside the noise and a retrained comparison is still needed.

## Three adjustments worth making

1. **If the paper's data IS available**, delete the "scale down honestly"
   section and say so — otherwise you will be offered a substitution you do
   not need.

2. **If it is not an ML paper**, replace "training/epochs/checkpoint" with the
   equivalent long-running step. The principle — verify early, fail loudly,
   checkpoint often — carries over.

3. **Paste real error logs in full.** Every genuine bug on this project was
   found from a complete pasted log. Truncated logs led to guesses.
