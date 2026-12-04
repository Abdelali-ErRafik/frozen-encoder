# The article

LaTeX source for the journal submission (Elsevier `cas-dc`, *Computer Speech & Language* style).

> ## DRAFT 3 (2026-12-04): Stage 7 and Stage 8 results are in
>
> Draft 2 (2026-12-02) made the presentation pass (mechanism schematic, masking-exposure curve, EER-versus-duration and DET curves,
> training curves, graphical abstract, highlights, published references, no Type 3 fonts). **Draft 3 adds the 17 runs of Stages 7 and 8**,
> judged by rules that were committed before any of their result files (`scripts/aggregate_stage7.py`, commit `1c23824`;
> `scripts/aggregate_stage8.py`, commit `9841292`):
>
> * **A third training seed in three settings** (rule S1): the repair lowers the one-second EER on every seed of the mixed recipe, the
>   direct recipe and the French direct model, by 1.23 to 4.01 points (S1 ROBUST in all three, S2 HEADLINE ROBUST). The seed-to-seed
>   standard deviation is 0.29, 0.20 and 1.21 points. New Section 5.4 and Table 3.
> * **The masking minimum** (rule M1): removing the forced minimum of two masked spans removes most of time masking's own cost on two
>   seeds. Verdict PARTLY (SUPPORTED on seed 1234, PARTLY on seed 4321, whose improvement of 0.96 points falls just short of the 1.0
>   threshold). The masking explanation is therefore *partly shown*, no longer a bare hypothesis; the paper still does not claim that the
>   minimum is why short crops are more exposed (crop length was not varied at a fixed architecture). Section 5.5, Table 4.
> * **Other frozen encoders** (rules E1, E2): HuBERT-Base, wav2vec 2.0-Base and WavLM-Large all repeat the effect on French (E2 GENERAL),
>   one seed and one matched pair each; wav2vec 2.0 has LayerDrop 0.0 and still shows it. New Section 5.8 and Table 7.
> * Figure 3 now shows all 13 matched pairs and the no-minimum arm. Figures 4 and 5 still show the five original pairs.
>
> Every number in the prose is still a macro generated from the result JSONs (`paper_stage78.py` is new: it calls the two aggregation
> scripts, so a file they refuse is refused here too). If a verdict changes after a new result, `make_tables.py` prints a warning that
> the sentences stating it must be re-read.
>
> Still open before submission: supervisor, affiliation, ORCIDs, emails, author order; confirmation of the CRediT roles and the
> funding line; a tagged release archived on Zenodo (the public repository github.com/Abdelali-ErRafik/frozen-encoder now holds everything,
> including the Stage 7 and 8 results); the AI-use wording agreed with the supervisor; a human read of every non-Kang reference; and the points
> in `REVIEW_SELF.md` (M2 and M3 are now partly answered, M1 and M4 to M7 are not).
>
> **What the evidence supports (and what it does not):** the fix repeats on three seeds in each of three settings and for three other
> encoders on French; time masking costs accuracy on both seeds tested and most of that cost goes with its forced minimum; feature
> completion's gain disappears; the archive effect does not depend on the mode on English; the audit finds the pattern but the two
> frozen-WavLM speaker-verification toolkits disable the costly mechanisms upstream. **A Q1 referee's main objections are significance and
> scale** (`REVIEW_SELF.md`); no layout work changes that.

## Build

```bash
cd paper
python make_tables.py        # regenerate the tables AND numbers.tex from the result JSONs
python make_figures.py       # redraw Figures 2-5 and figures/fig_numbers.tex (add --cached to reuse the last bootstrap results)
latexmk -pdf main.tex        # -> main.pdf (16 pages: graphical abstract, highlights, then the 14-page article)
pdflatex graphical_abstract.tex   # only if the numbers changed; then export the PNG for the submission system:
pdftoppm -r 300 -png -singlefile graphical_abstract.pdf graphical_abstract
```

MiKTeX already has everything needed (`cas-dc.cls`, `cas-model2-names.bst`, `tgheros`, `microtype`, `listings`, `tikz`). Nothing to download.
After a build, check that no Type 3 font crept in: `python -c "import pymupdf; d=pymupdf.open('main.pdf'); print({f[2] for p in d for f in p.get_fonts()})"`
should not print `Type3`.

## Files

| File | What it is | Edit by hand? |
|---|---|---|
| `main.tex` | The article. | **Yes** |
| `refs.bib` | Bibliography; the header says what "checked" means. Published versions (venue, pages, DOI) are from Crossref or the publisher. | **Yes** |
| `make_tables.py`, `paper_numbers.py`, `paper_stage78.py` | Read the result JSONs; write the tables and every prose number as a macro. `paper_stage78.py` covers Stage 7 (seeds, no-minimum masking) and Stage 8 (other encoders) and calls `scripts/aggregate_stage7.py` and `aggregate_stage8.py`. | **Yes** |
| `make_figures.py` | Draws Figures 2-5 from the raw per-trial scores and per-epoch histories, and writes `figures/fig_numbers.tex`. | **Yes** |
| `figures/fig_schematic.tex` | Figure 1 (TikZ, vector). | **Yes** |
| `graphical_abstract.tex` | Standalone graphical abstract (130 x 52 mm, 2.5:1; the PNG export is 1542 x 616 px, above Elsevier's 1328 x 531 minimum). Numbers are macros from `numbers.tex`. | **Yes** |
| `tab_*.tex` (incl. `tab_seeds.tex`, `tab_encoders.tex`), `numbers.tex`, `figures/fig_numbers.tex`, `figures/fig_*.pdf/png` | **Generated.** Overwritten on every run. | **No** |
| `emails.tex` | Author e-mail addresses. **Local only, git-ignored.** | local |

**Never type a result into `main.tex`.** Use a macro (e.g. `\FixMixOneA`) or a generated table. If a number looks wrong, fix the
result file or the generator, then rebuild. The generator refuses to run if any result file used a different evaluation
protocol, so a table cannot silently mix incompatible runs.

## Figures

| # | What | Source |
|---|---|---|
| 1 | Mechanism: what `model.train()` does to a frozen encoder, and the repair | `figures/fig_schematic.tex` |
| 2 | Share of encoder frames masked against crop length (simulation of the masking rule) | `make_figures.py: fig_mask` |
| 3 | Paired change in one-second EER in all 13 matched pairs, and per stochastic mechanism (incl. the no-minimum masking arm) | `make_figures.py: fig_effects` (bootstraps) |
| 4 | EER against test duration, and DET curves at one second, for every matched pair | `make_figures.py: fig_curves` (raw scores) |
| 5 | Training loss per epoch for every matched pair | `make_figures.py: fig_training` (histories) |

Encoding is the same everywhere: blue / solid / circle = frozen encoder in evaluation mode (repaired), vermillion / dashed / square =
encoder left in training mode (mismatched). The two colours pass the dataviz palette validator for colour-blind separation and
contrast, and the line style and marker repeat the meaning, so the figures survive greyscale printing.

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

- [x] Run B finished, so Table 1 has no dashes
- [x] Stage 6 finished (the mechanism ablation)
- [x] Figures beyond one forest plot: schematic, DET, duration curves, training curves, masking curve
- [x] Scalable fonts only (no Type 3); references cite published versions
- [ ] Real affiliation, emails, ORCIDs; author order agreed with the supervisor
- [ ] CRediT roles and funding line confirmed by every author
- [ ] Every `TODO` gone from `main.tex` and `refs.bib`
- [ ] Every reference read by a human, not only checked against its PDF by script
- [ ] AI-use statement agreed with the supervisor and accurate
- [ ] Guide for Authors re-read on the journal site (we could not load it: ScienceDirect returns HTTP 403 to scripts); confirm there
      whether highlights and a graphical abstract are required, and the reference style

## Venue

The target in the meeting notes was **Computer Speech & Language** (Elsevier, Q1, ISCA's journal).
Read `VENUE.md` before committing to it: the honest assessment of fit is there.
