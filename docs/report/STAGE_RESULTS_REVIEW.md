# Results across the completed experiments

Review date: **19 November 2026**. This report reads the saved outputs in
`notebooks/runs/<person>/result/`, the original `results/first_run/results.json`, and
the result JSON inside Mohamed's `results.zip`. It updates the coverage of the
18 November [Phase A review](PHASE_A_REVIEW.md), which predates the stage-2 returns.

**Main finding:** short test recordings consistently increase verification error.
Training on short or mixed-duration clips improves short-speech performance.
Among the three mixed-duration models, the model **without the archive has the
lowest observed EER at every test duration**. The proposed gate does not show the
intended benefit in these runs and largely suppresses the archive.

EER is reported in percent; lower is better. Differences in EER are **percentage
points**, not relative percentages. minDCF uses target prior 0.05; lower is better.
Comparisons below describe the observed runs, without claiming statistical significance.

## Evidence and comparability

There are nine returned configuration notebooks: **seven have complete summaries,
one is an incomplete snapshot, and one has no execution outputs**.

All eight notebooks with setup outputs print the same speaker-split fingerprint
`5d7e7a109892` and trial fingerprint `d3cf7dfe856e`. The seven completed summaries
report 211 training speakers, 40 unseen test speakers, 8,000 trials, 12 epochs,
and zero skipped batches. The trial list contains 4,000 same-speaker and 4,000
different-speaker pairs. The executed notebooks report Tesla T4 and bf16 enabled;
these are the recorded settings, without an independent audit of hardware precision.

The embedded model source matches the current implementation in all nine returned
notebooks. Configuration flags select the archive and gate variants. Ahmed's run 3
changes the data-loading step and uses another LibriSpeech dataset attachment; its
split and trial fingerprints match. Those fingerprints verify identities and file
lists, rather than the audio bytes themselves.

The extraction and source paths are saved in
[evidence/stage_results_summary.json](evidence/stage_results_summary.json) and
[evidence/stage_results_metrics.csv](evidence/stage_results_metrics.csv).
Notebook-derived metrics are rounded as printed. Run 1's EERs are read from its
saved, labeled chart; they are not present in its notebook outputs.

## Stage 0 — initial reproduction

Source: [original result JSON](../../results/first_run/results.json). One model was
trained with the archive on 3-second clips and evaluated on 1,200 verification pairs.
This is a different test set from the later 8,000-pair experiment.

| Test duration | EER (%) | minDCF |
|---|---:|---:|
| 1 s | 10.33 | 0.5583 |
| 2 s | 3.50 | 0.2033 |
| 3 s | 2.92 | 0.1467 |

The 1-second EER is approximately **3.54 times** the 3-second EER, demonstrating
the sensitivity to available speech duration in this initial run.

An inference-only archive bypass produced:

| Test duration | Archive enabled EER | Archive bypassed EER | Enabled minus bypassed |
|---|---:|---:|---:|
| 1 s | 10.33 | 11.67 | −1.33 |
| 3 s | 2.92 | 2.17 | +0.75 |

This motivated the idea that archive strength should adapt to the input. It is
exploratory evidence: both columns use the same trained weights. It does not
measure how a separately trained model without an archive would perform.

## Stage 1 / Phase A — fixed-duration training grid

Each model trains on one duration and is evaluated at all three durations. All
reported main results below use the matched 8,000-pair protocol.

| Run | Person | Training clips | Archive | EER 1 s | EER 2 s | EER 3 s | Training minutes |
|---|---|---|---|---:|---:|---:|---:|
| 1 | Abdellah | 1 s | On | 7.74* | 3.86* | 3.15* | Unavailable |
| 2 | Abdellah | 1 s | Off | 8.00 | 4.17 | 3.39 | 80 |
| 3 | Ahmed | 2 s | On | 9.75 | 3.55 | 2.58 | 100 |
| 4 | Ahmed | 2 s | Off | Unavailable | Unavailable | Unavailable | Unavailable |
| 5 | Abdelali | 3 s | On | 11.51 | 3.76 | 2.65 | 132 |
| 6 | Mohamed | 3 s | Off | 11.20 | 3.70 | 2.41 | 127 |

\* Run 1 values come from
[its saved EER chart](../../notebooks/runs/abdellah/result/vam/eer_train1s_vam.png).
The returned notebook stops during epoch 10 of the planned 12 epochs and has no
final evaluation outputs, so its final checkpoint, epoch count, minDCF and skipped
batch count cannot be confirmed. Run 4 is present as a notebook but contains no
execution outputs. Mohamed's run 6 notebook is named `run3-train2s-vam.ipynb`;
its configuration and outputs establish that it is actually `train3s_novam`.

| Run | minDCF 1 s | minDCF 2 s | minDCF 3 s |
|---|---:|---:|---:|
| 2 | 0.4220 | 0.2075 | 0.1623 |
| 3 | 0.5020 | 0.2145 | 0.1377 |
| 5 | 0.5590 | 0.2130 | 0.1457 |
| 6 | 0.4872 | 0.2030 | 0.1335 |

**Training duration is a strong factor.** Without the archive, changing training
clips from 3 s to 1 s changes 1-second test EER from 11.20 to 8.00, a **3.20-point
improvement** (28.6% relative). It also worsens 3-second test EER from 2.41 to 3.39.
Short-duration training trades some long-speech performance for short-speech performance.

The archive comparison is smaller and depends on training duration:

| Training duration | With archive minus without: 1 s test | 2 s test | 3 s test |
|---|---:|---:|---:|
| 1 s | −0.26* | −0.31* | −0.24* |
| 2 s | Unavailable | Unavailable | Unavailable |
| 3 s | +0.31 | +0.06 | +0.24 |

Negative values favor the archive. The 1-second recipe favors it slightly; the
3-second recipe favors omitting it slightly. **The sign does not reverse with test
duration within either available pair.** Thus the initial inference-bypass pattern
has not been reproduced as a general benefit in separately trained comparisons.
The 1-second pair also inherits the chart-only evidence limitation.

Among available Phase-A measurements, run 1 has the lowest observed 1-second EER
(7.74%, chart only), run 3 the lowest 2-second EER (3.55%), and run 6 the lowest
3-second EER (2.41%). Run 4 remains unassessed.

## Stage 2 — mixed-duration training and the proposed gate

All three models train with one randomly selected duration (1, 2 or 3 seconds) per
batch. Each is one model trained across durations. The models differ in archive use.

| Model | Returned by | EER 1 s | EER 2 s | EER 3 s | minDCF 1 s | minDCF 2 s | minDCF 3 s |
|---|---|---:|---:|---:|---:|---:|---:|
| No archive | Abdellah | **7.85** | **3.05** | **2.15** | 0.4175 | **0.1885** | 0.1307 |
| Plain archive | Abdelali | 8.35 | 3.09 | 2.45 | 0.4685 | 0.2087 | **0.1170** |
| Gated archive | Mohamed | 8.05 | 3.23 | 2.60 | **0.4122** | 0.2060 | 0.1432 |

The plain mixed-archive notebook is now saved under
`abdelali/result/stage2_mixed_vam.ipynb`. These three notebooks all have completed
12-epoch summaries and report zero skipped batches.

**Mixed-duration training improves the balance across durations.** Comparing the
mixed no-archive model with Mohamed's fixed 3-second no-archive model gives:

| Test duration | Fixed 3-second training | Mixed training | Mixed minus fixed |
|---|---:|---:|---:|
| 1 s | 11.20 | 7.85 | −3.35 |
| 2 s | 3.70 | 3.05 | −0.65 |
| 3 s | 2.41 | 2.15 | −0.26 |

Compared with fixed 1-second no-archive training, mixed training also lowers the
observed EER at all three durations: 8.00 → 7.85, 4.17 → 3.05 and 3.39 → 2.15.
This is the strongest observed practical result: the mixed no-archive model improves
the duration balance without selecting a different model for each duration.

**The gate improves only part of the comparison with the plain archive.** It changes
EER by −0.30 points at 1 s, +0.14 at 2 s and +0.15 at 3 s. Against the no-archive
control it is worse at every duration: +0.20, +0.18 and +0.45 points respectively.

The other metric does not produce the same ranking everywhere. The gate has the
lowest observed 1-second minDCF, while the plain archive has the lowest 3-second
minDCF. Therefore the no-archive model is the **EER winner**, rather than a winner
on every metric and operating point.

The recorded gate behavior is particularly informative:

| Test duration | Mean gate | Minimum | Maximum |
|---|---:|---:|---:|
| 1 s | 0.012 | 0.003 | 0.094 |
| 2 s | 0.014 | 0.005 | 0.074 |
| 3 s | 0.016 | 0.006 | 0.082 |

The gate retains about **1.2–1.6%** of the archive addition on average. This
suggests near-shutoff of the archive across durations, rather than useful
duration-dependent compensation. The planned mechanism check expected a larger
mean gate at 1 s than at 3 s; the recorded means go in the opposite direction.
These values scale the residual archive contribution, not a percentage of the
entire embedding or model.

The predeclared criterion requires paired bootstrap intervals against the better
control at every duration. Those intervals cannot be computed for stage 2 from the
available summary-only notebooks. **The contribution is not demonstrated by the
observed EERs; the formal statistical verdict remains pending.** A useful negative
finding is that this unconstrained gate mainly learned to suppress the archive.

| Mixed model | Training minutes | Final training loss | Final training accuracy |
|---|---:|---:|---:|
| No archive | 103 | 0.1671 | 96.9% |
| Plain archive | 100 | 0.1583 | 97.0% |
| Gated archive | 104 | 0.1515 | 97.2% |

The gate's best training loss/accuracy does not translate into the best verification
EER on unseen speakers. Training classification accuracy is not a substitute for
verification evaluation. Times exclude evaluation and archive-strength sweeps;
small timing differences should not be treated as a measured efficiency ranking.

## Auxiliary analysis — archive-strength sweeps

These sweeps reuse trained weights and change only the archive multiplier at test
time. Their best settings are selected using the test set and are exploratory,
rather than independently validated improvements.

| Trained model | Best tested strength: 1 s | 2 s | 3 s |
|---|---:|---:|---:|
| Fixed 2 s, archive | 0.25 | 0.50 | 0.00 |
| Fixed 3 s, archive | 1.50 | 1.50 | 1.50 |
| Mixed, plain archive | 1.50 | 0.50 | 0.50 |

The mixed model's sweep favors stronger archive use at 1 s than at 2–3 s. This is
compatible with the motivation for adaptation, but the gains are small and it is
not what the trained gate learned. In addition, the sigmoid gate is restricted to
0–1, so it cannot select the sweep's 1.5 setting. That is a possible design
limitation, not an established cause of the result.

The batched sweep at strength 1 differs from the main evaluation by up to 0.04,
0.05 and 0.06 EER points for fixed 3 s, fixed 2 s and mixed respectively. Use the
main evaluation tables for comparisons across trained models, and the sweep table
for comparisons within each sweep.

## Limits and the remaining evidence needed

Only Mohamed's run-6 per-trial JSON is available locally, inside `results.zip`.
Its 8,000 labels and all three score arrays were checked; EER and minDCF recomputed
from the scores match the stored metrics. The other completed notebooks print
that their JSON files were saved, but do not embed those files or their raw scores.

To complete the analysis, obtain the missing result JSONs, the finished run-1
outputs, and execution results for run 4. Then use the existing grid and stage-2
aggregators for paired confidence intervals. One run per configuration does not
measure training-seed variation; trial-level intervals also do not fully account
for dependence among trials sharing speakers or utterances.

The epoch-2 sanity check consults test speakers. There is no recorded formal
checkpoint selection using it, but future tuning should use a separate validation
set. The common frontend also returns to training mode through `model.train()`
despite frozen WavLM weights, as noted in the source review; its evaluation-mode
handling should be controlled in future reruns. Neither observation changes the
printed results, but both matter to the interpretation of a tightly controlled
reproduction.

Absolute scores should not be compared directly with the paper's VoxCeleb scores:
this project uses clean LibriSpeech speech and a different training/evaluation scale.

The defensible result is: **short speech remains difficult; training-duration
coverage matters substantially; mixed training without an archive is the strongest
observed EER baseline; and the proposed gate has not demonstrated its intended
advantage in the returned experiments.**
