# Where to send this, and an honest assessment

Written for the team and the supervisor, before effort is spent on the wrong target.

## What we actually have

A **reproducibility and methodology finding**, measured carefully:

- A train/test mismatch in the standard frozen-encoder recipe costs **1.2–4.0 EER points at 1 s** (updated 4 December 2026 with
  the Stage 7 and 8 results): three training seeds in each of three settings, with bootstrap intervals excluding zero, and three other
  frozen encoders on French, one matched pair each.
- Fixing it **changes a method comparison**: a feature-completion module appears to lower the 1 s EER by 1.70
  points against a baseline trained under the mismatch, but the difference is -0.19 and +0.09 (intervals include zero)
  against baselines trained correctly, on two seeds. This is the part with real scientific value: the bug is not merely
  untidy, it changes what you would conclude about a method.
- **Archive, settled by run B:** the vector archive hurts at 1 s in both encoder modes (+0.66*, +1.03* repaired; +0.50 n.s.,
  +0.74* mismatched) and there is NO EVIDENCE its effect depends on the mode (interaction +0.16 [-0.65, +1.00], +0.29 [-0.45, +1.26];
  wide intervals). So the mismatch visibly confounds the feature-completion comparison but not the archive one. Do not claim a "reversal".
- A mechanism ablation (one seed): dropout alone costs nothing measurable, LayerDrop alone +0.79*, time masking
  alone +2.54* at 1 s (worse than everything on; the pre-registered verdict is UNCLEAR). Repeated on seed 4321: +0.85*
  vs all-off, NOT worse than everything on (-0.38 n.s.) -> the damage replicates, the excess does not; the size is seed-dependent.

What we do **not** have: VoxCeleb-scale experiments, a new method, or results outside read audiobook speech.
We now have a second language (French MLS): the fix repeats there on both models (2026-12-02).

## The hard truth about Computer Speech & Language

CSL is Q1, Elsevier, ISCA's journal, impact factor ~3.4 (publisher's figure; verify in JCR).

**A paper with one 100-hour corpus and 211 training speakers is very likely to be rejected there**,
most probably without review. The expected reviewer objection is not about correctness — our
statistics are better than many published papers — it is scope: *"the claim is plausible but
demonstrated in a single reduced-scale setting; does it hold on VoxCeleb?"* That objection is fair,
and we cannot answer it with a T4 and free GPU hours.

I am saying this now because the notes say "Q1" and "impact factor", and the gap between that target
and the current evidence is the single biggest risk to this work.

## Options, honestly ranked

### 1. Strengthen first, then aim high (best science)
Add a second corpus and a second architecture. If the effect holds on VoxCeleb1 test trials, the
paper becomes genuinely strong and CSL is realistic. Cost: significant GPU time we do not currently
have. The French MLS runs already in the plan are a cheap first step in this direction.

### 2. Aim at a venue that fits the contribution now (most likely to succeed)
Reproducibility and analysis findings are welcome at:

| Venue | Why it fits | Note |
|---|---|---|
| **Interspeech** (short paper) | The field's main conference; analysis papers are accepted; we already reproduce an Interspeech paper | Deadline-driven; 4 pages suits this result |
| **ICASSP** | Same field, accepts focused empirical findings | 4 pages |
| **Odyssey** (Speaker and Language Recognition Workshop) | **Exactly our topic.** A speaker-verification methodology finding is squarely in scope | Strongest fit for this specific result |
| CSL / TASLP | Q1 journals | Only after option 1 |

**Odyssey is the best fit** for what we have today.

### 3. Submit to CSL anyway
Legitimate if the supervisor wants the experience of a Q1 submission and accepts a likely rejection.
Reviews, if we get them, would be useful. But note the **$3,530 open-access fee** applies only if we
choose open access; the subscription route is free to authors. Confirm before submitting.

## My recommendation

Write the paper once, properly. The LaTeX skeleton is venue-neutral in substance — only the
`\documentclass` and length change. Then:

1. Finish **Stage 6** (the mechanism ablation), because "which part of train mode causes it" is what
   lifts this from "we found a bug" to "we explain a phenomenon."
2. Run the **French/MLS second-language** check already planned. A second corpus, even a small one,
   answers the main reviewer objection.
3. **Then** decide the venue with the supervisor, with the full evidence in hand.

Do not let the venue choice drive the science. The finding is real either way.

## Things to verify with the supervisor

- Author order and who is corresponding author.
- Our exact affiliation string.
- The AI-use declaration — Elsevier requires it, and it must be truthful.
- Whether the department has funds for an open-access fee, if that route is chosen.

## Journal facts for the supervisor (checked 2026-12-02)

**The official pages could not be read by us** (SCImago and ScienceDirect return HTTP 403 to automated access, and Clarivate's
JCR and Scopus need a login). The figures below are from aggregator sites found by web search, and **they disagree with each
other**, so none should be quoted without checking an official source in a browser.

| Metric | What aggregators report | Official source to check |
|---|---|---|
| Impact factor (JCR) | one site: 3.0 (released June 2026, previous 3.4); another: 4.030 (2025, source unclear) | Clarivate JCR |
| JCR quartile | one site: Q3 (Computer Science, Artificial Intelligence); another labels Q2 | Clarivate JCR (category-specific) |
| CiteScore (Scopus) | 6.7 on one site; 12 on another | Scopus / the journal's ScienceDirect page |
| SJR (SCImago) | 0.702 (2025) and 0.778 (2024) on one site; 1.67 on another | scimagojr.com |

Read before quoting: the "Q1" in the meeting notes may refer to SCImago's quartile (SJR) rather than JCR's; they can differ.
Aggregator quartile labels conflicted, so confirm which quartile the supervisor means and in which subject category.

## Template and other items from the supervisor's notes

- *Computer Speech & Language* is an **Elsevier** journal, so its LaTeX route is Elsevier's (`elsarticle` or the CAS classes;
  `main.tex` uses `cas-dc`, which MiKTeX already has). The notes say "Springer / LC Verlag": if the target is a Springer
  publication (for example LNCS for a conference), the class and bibliography style change and the sections port over.
  **Confirm with the supervisor which publisher is meant.**
- "Generation article" is read here as the generative-AI declaration; `main.tex` has the statement, which must be agreed
  with the supervisor and be truthful. Tell us if something else was meant.
- Reviewer / supervisor / affiliation: the supervisor's name, the exact affiliation string, ORCIDs, author order and the
  corresponding author are still placeholders in `main.tex`. We cannot fill them.
- The journal's Guide for Authors could not be loaded either (web search did not return it): re-read it in a browser for page
  limits, highlights and graphical-abstract requirements before submitting.
