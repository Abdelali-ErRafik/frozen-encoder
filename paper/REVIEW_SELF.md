# Adversarial self-review

Written for the team: the review a Q1 referee would plausibly write about this work **as the
evidence stands today**. The point is to fix these before a referee says them. Nothing here is a
real reviewer's opinion — it is our own prediction of the objections.

Verdict if submitted to a Q1 journal today: **Reject (scope)** — with the caveat that the core
finding is sound and salvageable.

---

## Objections we cannot currently answer

**R1. Single corpus, reduced scale.** *"The claim concerns the standard frozen-SSL recipe for
speaker verification, but evidence comes from one 100-hour read-speech corpus with 211 training
speakers and 12 epochs. Speaker verification results are known not to transfer cleanly from
LibriSpeech to in-the-wild data. The paper does not establish that the effect exists at the scale
where the recipe is actually used."*

- **Severity: fatal for Q1 as it stands.**
- **Fix:** a second corpus. The planned French/MLS runs are the cheapest path; VoxCeleb1 test
  trials would be decisive. Even a partial replication substantially blunts this.

**R2. No evidence the community actually makes this mistake.** *"The paper frames the mismatch as
widespread, but cites one GitHub issue. If well-maintained toolkits handle this correctly, the
finding is a bug report about the authors' own code, not a community-level methodological result."*

- **Severity: high. This one is cheap to fix and we should fix it.**
- **Fix:** audit public code. Check SpeechBrain, WeSpeaker, ESPnet, s3prl and a sample of recent
  short-utterance papers' released code for whether the frozen encoder is held in eval mode. A
  small table of "N of M public implementations exhibit the mismatch" converts the weakest part of
  the paper into one of its strongest. **This is the highest-value remaining work and costs no GPU
  time.**

**R3. The architectural claim overreaches.** *"Section 1 claims the mismatch 'confounds a published
comparison', but the authors reproduce that method at a scale the original did not target, and the
original's conclusions may hold at full scale. The comparison results shown (feature completion, vector archive) are statements about this
reproduction, not about the original paper."*

- **Severity: medium — this is a framing problem, not a data problem.**
- **Fix:** state the scope limit in the abstract itself, not only in Limitations. Say "in our
  reduced-scale reproduction" where the reversal is claimed. Do not let the abstract imply we have
  refuted the original work. We have not.

## Objections about rigour

**R4. Seed count.** Two seeds for the headline effect, one for the mechanism ablation. The seed
spread we observe (0.24–0.6 points) is an appreciable fraction of some reported effects.
**Fix:** report the seed spread explicitly next to every effect, and avoid any claim whose size is
comparable to it. The mechanism ablation in particular must be presented as indicative.

**R5. Bootstrap over trials only.** Our intervals capture trial-sampling noise, not training noise.
Two sources of variance, one quantified.
**Fix:** say so plainly in Section 4, and treat the seed-to-seed difference as the estimate of
training variance. Do not let the starred intervals imply more certainty than they carry.

**R6. minDCF operating point.** `P_target = 0.05` is unusual; 0.01 and 0.05 are both used but the
choice should be justified, and the EER-minDCF agreement commented on where they diverge.

**R7. Determinism as a result.** The exact re-run is good practice but is not evidence about the
effect — it uses the same seed. Report it as a reproducibility statement, never as a replication.
*(This is already handled correctly in our notes; keep it that way in the paper.)*

## What a referee would credit

- Decision rules fixed before results, in version-controlled scripts. This is better than standard
  practice and should be stated prominently — it is a genuine strength.
- Paired bootstrap with shared resample indices across systems.
- Protocol fingerprints making every run verifiably the same evaluation.
- Willingness to report a negative architectural result.
- A clearly stated mechanism with an ablation isolating it (once Stage 6 lands).

## Priority order to address this

1. **R2 — audit public implementations.** No GPU needed. Largest gain per hour of work.
2. **Finish Stage 6.** The paper currently promises a mechanism ablation it does not yet have.
3. **R3 — soften the abstract's framing.** Costs nothing; removes an avoidable objection.
4. **A second corpus (R1).** The only remaining blocker for a Q1 journal.
5. R4–R6 — wording and reporting fixes during writing.

Items 1–3 are achievable now and would make this a solid conference submission. Item 4 is what
separates a conference paper from a Q1 journal paper.
