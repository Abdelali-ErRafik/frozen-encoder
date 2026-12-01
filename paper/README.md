# The article

LaTeX source for the journal submission.

> ## PARTLY UNBLOCKED (2026-11-30): first draft written, one claim still held
>
> **Drafted in `main.tex`:** abstract, introduction, the mismatch, setup, results (mixed recipe, direct
> recipe, mechanism ablation, feature completion, archive), the toolkit audit, discussion, limitations.
> Every number in the prose is a macro from `numbers.tex`, generated from the result JSONs.
>
> **Deliberately NOT claimed yet** (each has a `TODO` in `main.tex` saying where it goes). Run B and run 6 are IN (Stage 5 complete; masking arm repeated):
>
> | Held claim | Waits for |
> |---|---|
> | "holds beyond LibriSpeech" | the two French eval-mode runs (`notebooks/stage5/mohamed/stage5_french_*_wavlmeval.ipynb`); aggregator ready: `scripts/aggregate_french.py` (rule F1/F2 fixed 2026-12-01) |
>
> **Related work is drafted (2026-12-01).** Citations checked: the reproduced paper was read in full; every other entry was
> checked against its arXiv record (title, authors, year, venue as the record states it), NOT read in full. See the header of
> `refs.bib`. Only the Conclusion is not drafted (written last, no new numbers).
>
> **Settled by run B (2026-12-01):** the archive HURTS at 1 s in both encoder modes (Q3), and we find NO EVIDENCE
> that its effect depends on the mode (Q4: +0.16 [-0.65, +1.00] and +0.29 [-0.45, +1.26]; wide intervals). So the
> archive comparison shows no mismatch-driven change; the feature-completion comparison does.
>
> **Settled by run 6 (2026-12-01):** time masking alone costs accuracy on BOTH seeds (+2.54*, +0.85* vs all-off), so
> the damage replicates; the seed-1234 excess over all-on (+0.74*) did NOT replicate (seed 4321: -0.38 [-1.08, +0.25]).
> Its size varies a lot between seeds, so quote no share of the gap. Dropout and LayerDrop have one seed only.
>
> **Corrections to earlier notes:** the archive effect does NOT "reverse" with the encoder mode; the one-second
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
