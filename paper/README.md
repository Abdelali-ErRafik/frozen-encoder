# The article

LaTeX source for the journal submission.

> ## PARTLY UNBLOCKED (2026-11-30): first draft written, three claims still held
>
> **Drafted in `main.tex`:** abstract, introduction, the mismatch, setup, results (mixed recipe, direct
> recipe, mechanism ablation, feature completion, archive), the toolkit audit, discussion, limitations.
> Every number in the prose is a macro from `numbers.tex`, generated from the result JSONs.
>
> **Deliberately NOT claimed yet** (each has a `TODO` in `main.tex` saying where it goes):
>
> | Held claim | Waits for |
> |---|---|
> | "time masking is the mechanism" | run 6: masking-only arm, training seed 4321 (`notebooks/stage6/abdelali/stage6_mixed_novam_onlymask_seed4321.ipynb`) |
> | anything about whether the archive's effect depends on the encoder mode | run B: `notebooks/stage5/ahmed/stage5_mixed_vam_seed4321.ipynb` |
> | "holds beyond LibriSpeech" | the two French eval-mode runs (`notebooks/stage5/mohamed/stage5_french_*_wavlmeval.ipynb`) |
>
> **Not drafted:** Related work (every citation must be verified against the PDF first) and the Conclusion
> (written last, no new numbers).
>
> **Corrections to earlier notes:** the archive effect does NOT "reverse" with the encoder mode in our data
> (train mode +0.50 n.s., eval mode +0.66* / +1.03*, interaction +0.16 [-0.65, +1.00]); the one-second
> direct-recipe fix (-2.96*) is ONE matched pair, because no seed-4321 train-mode baseline exists.

## Build

```bash
cd paper
python make_tables.py      # regenerate tables AND numbers.tex from the result JSONs
latexmk -pdf main.tex      # -> main.pdf
```

MiKTeX already has everything needed (`cas-dc.cls`, `cas-model2-names.bst`). Nothing to download.

## Files

| File | What it is | Edit by hand? |
|---|---|---|
| `main.tex` | The article. Each section has a `% TODO(owner):` block saying exactly what it must contain. | **Yes** |
| `refs.bib` | Bibliography. Entries marked TODO are unverified. | **Yes** |
| `make_tables.py` | Reads the result JSONs, writes the two tables. | **Yes** |
| `tab_*.tex`, `numbers.tex` | **Generated** by `make_tables.py` / `paper_numbers.py`. Overwritten on every run. | **No** |
| `paper_numbers.py` | Defines every prose number as a macro, and the Stage 6 tables. | **Yes** |

**Never type a result into `main.tex`.** Use a macro from `numbers.tex` (e.g. `\FixMixOneA`) or a generated table. If a number
looks wrong, fix the result file or the generator, then rebuild. The generator refuses to run if any
result file used a different evaluation protocol, so a table cannot silently mix incompatible runs.

## Section owners

Same split as the suivi, so everyone writes what they ran:

| Section | Owner |
|---|---|
| Introduction, Results, Conclusion | Abdelali |
| Related work | Abdellah |
| The train/test mismatch | Ahmed |
| Experimental setup | Mohamed |
| Discussion, Limitations | Everyone + supervisor |

## Before submitting

- [ ] Run B finished, so Table 1 has no dashes
- [ ] Stage 6 finished (the mechanism ablation the paper promises in Section 3)
- [ ] Real affiliation, emails, ORCIDs; author order agreed with the supervisor
- [ ] Every `TODO` gone from `main.tex` and `refs.bib`
- [ ] Every reference checked against the actual PDF
- [ ] Repository URL in the data availability statement
- [ ] AI-use statement agreed with the supervisor and accurate
- [ ] Guide for Authors re-read on the journal site (we could not load it; it is behind a block)

## Venue

The target in the meeting notes was **Computer Speech & Language** (Elsevier, Q1, ISCA's journal).
Read `VENUE.md` before committing to it — the honest assessment of fit is there.
