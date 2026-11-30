# The article

LaTeX source for the journal submission.

> ## ⛔ ON HOLD — do not write prose yet
>
> **The contribution is not validated.** Writing the paper now would mean deciding the story
> before the experiments answer it, which is how results get bent to fit a narrative.
>
> This folder is infrastructure only: the template builds, and the tables regenerate from whatever
> results exist. Both will be ready the moment the evidence is.
>
> **Unblocks when:** Stage 6 run 1 answers whether feature completion survives a fair baseline,
> and run B closes the 2x2. See `../notebooks/stage6/README.md`.
>
> Until then the only safe work here is `make_tables.py` (numbers follow the data automatically)
> and `REVIEW_SELF.md` (what the evidence must survive).

## Build

```bash
cd paper
python make_tables.py      # regenerate tables from the result JSONs
latexmk -pdf main.tex      # -> main.pdf
```

MiKTeX already has everything needed (`cas-dc.cls`, `cas-model2-names.bst`). Nothing to download.

## Files

| File | What it is | Edit by hand? |
|---|---|---|
| `main.tex` | The article. Each section has a `% TODO(owner):` block saying exactly what it must contain. | **Yes** |
| `refs.bib` | Bibliography. Entries marked TODO are unverified. | **Yes** |
| `make_tables.py` | Reads the result JSONs, writes the two tables. | **Yes** |
| `tab_main.tex`, `tab_effects.tex` | **Generated.** Overwritten on every run. | **No** |

**Never type a number into `main.tex`.** All results come from the generated tables. If a number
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
