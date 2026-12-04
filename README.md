# The frozen encoder is not frozen

Code, raw results and paper source for **"The frozen encoder is not frozen: a train/test mismatch that can confound
short-utterance speaker verification"** (manuscript in preparation).

**Authors:** Abdelali Er-rafik · Mohamed Moussaaif · Abdellah Chotta · Ahmed Foudi.
**Supervisor:** Dr. Soufiane Hourri.

This work began as an independent, reduced-scale reproduction of *Kang, Cho & Kim (2026), "Beyond Short Segments: Expanding
Speaker Embeddings with Vector Archives"* (Interspeech 2026) on a free GPU. While reproducing it we found a train/test mismatch
that has nothing to do with that paper's idea: **calling `model.train()` on a model that contains a frozen WavLM puts the frozen
encoder back into training mode**, so its dropout, LayerDrop and time masking stay active while the downstream network learns and
are switched off at test time. Freezing the weights (`requires_grad_(False)`) does not prevent this.

This repository is the evidence. Everything the paper states is traceable to a file here.

## What we found

| Finding | Result (one-second EER, %) | Where the evidence is |
|---|---|---|
| The mismatch exists: after `model.train()` a frozen encoder reports training mode and gives different outputs for identical input | 5 distinct outputs over 5 identical calls; 1 with the repair | `docs/report/audit/repro_train_mode.py` (runs on the real WavLM-Base+) |
| Repairing it lowers the error, English (LibriSpeech), two seeds | 7.85 → 6.05 and 7.51 → 6.29 | `results/stage5/STAGE5_RESULTS.md` |
| ... in a direct WavLM–ECAPA recipe (one matched pair) | 7.63 → 4.66 | `results/stage6/STAGE6_RESULTS.md` |
| ... on a second corpus, French (MLS), two models | 12.76 → 10.60 and 13.32 → 9.41 | `results/stage5/french/FRENCH_RESULTS.md` |
| ... on three training seeds in each of three settings (mixed recipe, direct recipe, French; rule S1) | the one-second EER falls on every seed, by 1.23 to 4.01 points; mean change -1.54, -2.97 and -3.26; S1 ROBUST in all three | `results/stage7/STAGE7_RESULTS.md` |
| ... for three other frozen encoders, French, one seed each (rules E1, E2) | HuBERT-Base -1.95, wav2vec 2.0-Base -1.04, WavLM-Large -1.64 points; E2 GENERAL | `results/stage8/STAGE8_RESULTS.md` |
| Which part costs accuracy | dropout alone: no measurable cost; LayerDrop alone and time masking alone: both cost | `results/stage6/STAGE6_RESULTS.md` |
| Why time masking costs (rule M1) | removing its forced minimum of two masked spans lowers its cost by 2.00 and 0.96 points on two seeds; verdict PARTLY (the second seed falls just short of the 1.0-point threshold) | `results/stage7/STAGE7_RESULTS.md` |
| It changes a method comparison | a feature-completion module's gain is large against a train-mode baseline and not distinguishable from zero against a correctly trained one | `results/stage6/STAGE6_RESULTS.md` |
| The vector-archive comparison does not depend on the mode | archive hurts at 1 s in both modes (English reproduction) | `results/stage5/STAGE5_RESULTS.md` |
| Toolkits | the pattern is in 3 of 4 audited toolkits; the two with frozen-WavLM speaker-verification recipes (WeSpeaker, ESPnet) disable the costly mechanisms upstream, so we do not claim they pay our measured cost | `docs/report/audit/TOOLKIT_AUDIT.md` (commits pinned) |

The numbers above are for orientation; the linked files hold the exact values, the paired bootstrap intervals and the verdicts of
the decision rules.

### What this does **not** show

Two corpora of read audiobook speech at reduced scale (about 100 hours, 12 epochs, one GPU), three training seeds in three settings but one for each other encoder, intervals that
cover trials but not training variance, a static (read-the-source) audit, and no result on in-the-wild speech or at VoxCeleb
scale. The reproduced paper's own code was not public when we looked (`README` only), so we could not check it. The limitations
section of the paper (`paper/main.tex`) is the authoritative list, and `paper/REVIEW_SELF.md` is our own referee report of the
draft.

**Stages 7 and 8 (done, 3 December 2026):** 17 further runs (a third training seed of each headline contrast, the no-minimum
masking arm, and three other frozen encoders on French) are in `results/stage7/` and `results/stage8/`. Their decision rules were
fixed in `scripts/aggregate_stage7.py` and `scripts/aggregate_stage8.py` before any of the new result files was committed
(`PROVENANCE.md` has the commits; the older seed pairs and default masking arms they are combined with were already here). Verdicts:
S1 ROBUST in all three settings, S2 HEADLINE ROBUST, M1 PARTLY, E2 GENERAL. What they do not show: the masking explanation is
partly shown, not settled, and crop length was never varied at a fixed architecture, so they do not say why short crops are more
exposed.

## Reproduce every number without a GPU

```bash
pip install -r requirements.txt
python scripts/reproduce_all.py --no-figures --check     # a few minutes
```

This verifies the raw result files against `results/MANIFEST.sha256`, then re-applies every decision rule and regenerates all
summaries, the paper's tables and its number macros. `git status` afterwards should show no change. To rebuild the paper:
`cd paper && python make_tables.py && latexmk -pdf main.tex` (needs a LaTeX distribution with the Elsevier `cas-dc` class).

Retraining the models needs a GPU: see [REPRODUCE.md](REPRODUCE.md).

## Layout

| Folder | What is in it |
|---|---|
| `src/` | `vam_ecapa_impl.py`: the model code (WavLM → TVAMSP / vector archive → ECAPA-TDNN, AAM-Softmax) |
| `notebooks/` | The Kaggle notebooks that produced every result, one folder per stage (`stage3` … `stage8`, `colab/` with Google Colab copies of every Stage 7 and 8 run, `runs/`, `first_run/`); each stage has a README saying which notebook gives which result file. Executed copies sit in `result/` folders |
| `results/` | The raw `results_*.json` files (scores for all 8,000 trials of every run), the per-stage summaries (`STAGE*_RESULTS.md`, `*_summary.json`) and `MANIFEST.sha256` |
| `scripts/` | `aggregate_*.py`: one per stage, each holds that stage's **decision rules in its docstring**. `reproduce_all.py`, `make_manifest.py`. `build/` regenerates the notebooks |
| `paper/` | LaTeX source of the manuscript, generated tables and number macros, Figures 1-5 and the graphical abstract, `REVIEW_SELF.md` (our referee report), `VENUE.md` |
| `tests/` | `smoke_test_*.py`: CPU tests with no data and no GPU (the notebooks, the WavLM mode code on a real small WavLM, the aggregators) |
| `docs/` | `report/` (results reviews, the toolkit audit with a runnable repro), `plan/` (how the team worked, the AI-use protocol), `howto/` (run guides) |

`docs/README.md` says which documents are current and which are historical.

## How we worked

* **Decision rules before results.** Each stage's rules were written into its aggregation script and committed before the result
  files they judge; the git history is the timestamp. `scripts/aggregate_stage6.py`, `aggregate_french.py`,
  `aggregate_stage7.py` and `aggregate_stage8.py` state theirs at the top.
* **One exam for every run.** The speaker split and the 8,000 trials are fixed by seed 1234 and fingerprinted
  (`5d7e7a109892`, `d3cf7dfe856e` for English); every notebook asserts the fingerprints and every aggregator refuses files that
  carry different ones. Training seeds change only the weights and the batch order.
* **Paired statistics.** Every comparison scores the same trials and the same 1,000 bootstrap resamples; we report the interval
  of the *difference*.
* **AI assistance.** An AI coding assistant (Claude Code, Anthropic) was used to write and test notebooks and analysis scripts, to
  run the toolkit audit, and to draft and edit the manuscript. The team reviewed the work; the protocol and per-person logs are in
  `docs/plan/`.
* **History.** This repository's history was filtered from the project's private working repository to remove third-party
  papers that must not be redistributed; `PROVENANCE.md` maps each commit here to the original one.

## Data and third-party material

No audio is included. LibriSpeech `train-clean-100` and Multilingual LibriSpeech (French) are downloaded by the notebooks; check
the dataset pages for their licences. WavLM-Base+ is downloaded from Hugging Face. The reproduced paper and the other papers we
read are not redistributed here.

## Cite and licence

See [CITATION.cff](CITATION.cff). Code and our own material are released under the MIT licence ([LICENSE](LICENSE)).
