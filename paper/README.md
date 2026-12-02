# The article

LaTeX source for the journal submission.

> ## FULL FIRST DRAFT (2026-12-02): every planned run is in
>
> All sections are drafted, including Related work and the Conclusion, and Figure 1 (`make_figures.py`, same numbers as the tables;
> `--cached` redraws it in seconds). Every number in the prose is a macro from
> `numbers.tex`, generated from the result JSONs. **Nothing is held for a pending run any more.**
> Still open before submission: supervisor, affiliation, ORCIDs, emails, author order; a tagged release archived on Zenodo (the repository is public:
> github.com/Abdelali-ErRafik/frozen-encoder); the AI-use wording agreed with the supervisor; a full read of
> every non-Kang reference; and the points in `REVIEW_SELF.md`. The decision-rule commit hashes are filled in.
>
> **What the evidence supports (and what it does not):** the fix repeats on 2 English seeds (mixed recipe), 1 matched pair
> (direct recipe) and 1 matched pair per French model; time masking costs accuracy on both seeds tested (one seed per other
> arm); feature completion's gain disappears; the archive effect does not depend on the mode on English; the audit finds the
> pattern but the two frozen-WavLM speaker-verification toolkits disable the costly mechanisms upstream.
> **A Q1 referee's main objections are significance and thin evidence** (`REVIEW_SELF.md`).

## Build

```bash
cd paper
python make_tables.py      # regenerate tables AND numbers.tex from the result JSONs
python make_figures.py     # redraw Figure 1 (add --cached to reuse the last bootstrap results)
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
