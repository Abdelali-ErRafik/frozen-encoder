# Review of the draft as a Q1-journal referee (2026-12-02)

Written for the team and the supervisor. This is our own prediction of what a *Computer Speech & Language*
referee would write about the draft **as it stands today** (every planned run is in). It is not a real review.
It replaces the 2026-11-27 version, which was written before the audit, the ablation, run 6, run B and the French runs.

> **Update 2026-12-04 (Draft 3).** Stages 7 and 8 answer parts of two objections below. **M2 (thin evidence):** every headline pair now has three
> training seeds in three settings (rule S1: ROBUST each time; seed-to-seed standard deviation 0.29, 0.20 and 1.21 points) and the
> direct recipe has three matched pairs instead of one. The training-seed spread is reported next to the bootstrap intervals. Still
> thin: the ablation (one run per arm, the masking arm on two seeds), the French archive model (one pair), the other encoders (one seed
> each), and the corpora (read speech, at most about 100 h). **M3 (mechanism):** the minimum number of masked spans was varied, as
> suggested: removing it removes most of masking's own cost on two seeds (rule M1: PARTLY). Crop length at a fixed architecture was not
> varied, so the length dependence itself is still a hypothesis. Also new: three other frozen encoders repeat the effect on French (E2 GENERAL),
> which addresses part of "is this just WavLM-Base+". **M1 (significance in a configuration people use), M4 to M7 are unchanged.**

## Summary of the submission (as a referee would put it)

The paper reports that a common implementation pattern leaves a frozen self-supervised encoder (WavLM) in
training mode while a downstream speaker-verification network learns, so dropout, LayerDrop and time masking are
active in training and off at test. Repairing it lowers one-second EER in two recipes on LibriSpeech and for two models
on French; an ablation points to time masking and LayerDrop rather than dropout; a feature-completion module's apparent
gain disappears against a correctly trained baseline; a static audit finds the pattern in three of four toolkits.

## Strengths a referee would credit

- A cheap, clearly stated, reproducible defect with a two-line remedy.
- Decision rules written into scripts before the results existed (Stage 6, French), paired bootstrap with shared
  resamples, protocol fingerprints that make every run verifiably the same exam.
- Negative and awkward results are reported: the archive does not help, masking-only exceeded the all-on setting on one
  seed and not on the other, dropout alone costs nothing.
- The audit is pinned to commits, states its limits, and refrains from claiming that the toolkits pay our measured cost.
- A candid limitations section.

## Major concerns (decision-relevant)

**M1. Significance: does this matter in practice?** The paper's own audit says the two toolkits that ship frozen-WavLM
speaker-verification recipes (WeSpeaker, ESPnet) disable LayerDrop and masking upstream, and dropout alone cost nothing.
So the measured cost is shown only for a setting (Hugging Face WavLM-Base+ with default configuration) that we did not
find in a published recipe. *"The authors have found a bug in their own code and a structural pattern in toolkits where
it appears to be harmless."* **Fix:** show the cost in a configuration people actually use. Cheapest: a static read of the
reproduced paper's public code (does it leave a Hugging Face WavLM in train mode during head training?) and, if so,
a measured effect there; otherwise a small-scale run of the WeSpeaker frozen recipe.

**M2. Evidence base is thin for a Q1 claim.** Two read-speech corpora of at most ~100 h, 12 epochs, one GPU. Two seeds
for the mixed recipe; one run per ablation arm (the masking arm twice); one matched pair for the direct recipe and for
each French model. The bootstrap resamples trials, not training runs, and the masking arm's cost varies much more
between seeds (+2.54 and +0.85) than the controls do, so the intervals understate the uncertainty.
**Fix:** at least three training seeds for the headline contrasts, report the training variance (mean and spread over
seeds), and a matched second seed for the direct recipe.

**M3. The mechanism claim is not established.** Flags isolate each mechanism, but the parts do not add up (masking alone
exceeded the all-on setting on one seed), and the explanation offered for why short clips are more exposed (a minimum
number of masked spans) is not tested. **Fix:** vary `mask_time_min_masks` or the training-crop length at fixed
architecture; one run each would test the hypothesis directly.

**M4. The baseline is an unintended condition.** "Train mode" is a bug, not a competing method, so "the repair lowers EER"
is a statement about correcting an error; the paper should say so and avoid the phrasing "regularisation artefact".
No comparison is made with the usual strong alternative (fine-tuning the encoder), so relevance to state-of-the-art
speaker verification is not shown.

**M5. Reproduction fidelity.** The reproduced architecture is trained at a small fraction of the original scale without its
augmentation or three-stage recipe. "The archive does not help here" cannot be read as a statement about the original; the
paper says so, but a referee will still ask for an external anchor (a published number reproduced under our protocol).

**M6. The headline method example is in-house.** The feature-completion module is the team's own variant, not a published
method. The argument that the mismatch confounds *method* comparisons would be stronger with a published method. The
French archive-versus-direct reversal is post hoc and compares two different architectures.

**M7. The audit is static.** No runtime check that the encoder's flag is on during a real recipe, one upstream path
checked, `s3prl` unpinned in WeSpeaker, dropout rates in the checkpoint not inspected. It supports "the pattern exists in
the source", not "published results are affected".

## Minor points

- The title says the mismatch "confounds" short-utterance speaker verification; the evidence supports "can confound a method
  comparison". Consider softening it.
- The abstract is dense; the first sentence of the results should carry the single most important number.
- Citations other than the reproduced paper were checked against arXiv records, not read in full (see `refs.bib`).
- Placeholders still in the manuscript: affiliation, ORCIDs, supervisor, repository URL, commit hashes for the decision-rule
  scripts. The AI-use statement must be agreed and truthful.
- Pre-registration here means rules written into version-controlled scripts, not a public registry; say exactly that.

## Predicted decision

| Venue | Prediction today |
|---|---|
| *Computer Speech & Language* | **Reject, or major revision at best.** The editor's likely objection is significance and scope (an implementation pitfall at small scale, in toolkits where it appears harmless), not correctness. |
| Odyssey, Interspeech (short), ICASSP | **Realistic.** An analysis and reproducibility finding fits; four pages suit it. |
| Reproducibility or negative-results tracks | **Good fit.** |

## What would move a Q1 submission toward "minor revision", in order of value per effort

1. **M1:** evidence in a configuration people use (public code of the reproduced paper, or a small WeSpeaker run). *Biggest
   change in significance.*
2. **M2:** three seeds for the headline contrasts and a second matched seed for the direct recipe.
3. **M3:** one run varying the minimum number of masked spans (or crop length).
4. A published method in place of, or beside, the in-house module (M6).
5. A different-domain corpus (in-the-wild speech). Highest cost; decisive only if 1-4 are done.
