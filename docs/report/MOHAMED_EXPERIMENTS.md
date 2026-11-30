# Mohamed’s speaker verification experiments

**Experiment report · 29 November 2026**

On English 1-second trials, the largest improvement in Mohamed’s matched direct-encoder experiments came from keeping frozen WavLM in evaluation mode while training ECAPA. With seed 1234, EER fell from **7.625% to 4.6625%**, and minDCF fell from **0.39650 to 0.24900**. Adding feature completion to that stronger baseline gave a smaller gain at the same seed. At seed 4321 it slightly increased EER and slightly reduced minDCF. On French read speech, the preferred architecture depended on both duration and metric.

## How to read the experiments

Each duration cell gives **EER (%) / normalized minDCF**. Lower values are better. EER measures the operating point where false accepts and false rejects are approximately equal. The notebooks compute minDCF with target prior 0.05 and equal unit costs, which gives more weight to false accepts. A dash means that run has no reported score at that duration. Model names in the tables link to the evidence.

The standard English protocol uses LibriSpeech train-clean-100 with 211 training speakers and 40 unseen test speakers. The standard training manifest has 12,622 recordings. Evaluation uses the same 8,000 ordered pairs, balanced between same-speaker and different-speaker trials, with split fingerprint `5d7e7a109892` and trial fingerprint `d3cf7dfe856e`. Test crops are centered and short files are right-padded. The phonetic and French sections identify their different protocols.

## How the architectures differ

All main speaker encoders here start with pretrained WavLM Base Plus. A trainable weighted sum combines its hidden representations. ECAPA converts frame features into a 192-dimensional speaker embedding using its own attentive statistics pooling. The AAM-Softmax classifier supplies the training objective. At test time the basic verifier compares two embeddings by cosine similarity.

| Model or intervention | Where it acts | What changes |
|---|---|---|
| Full TVAMSP | Between WavLM and ECAPA | A Transformer processes frames, VAM retrieves from four learned archives, and attentive pooling provides a summary that is added back to the frames. |
| TVAMSP without archives (`novam`) | Same intermediate block | Removes archive retrieval. The Transformer and the pooled residual still process the frames. |
| Gated VAM | Archive retrieval | A learned scalar for each utterance scales the retrieved information before it is added. |
| Direct WavLM–ECAPA | Input to ECAPA | The mixed WavLM frames go straight to ECAPA. Removes the whole TVAMSP block and retains ECAPA’s own pooling. |
| Phonetic partial matching | Pair scoring | Combines global cosine similarity with a local score that aligns phonetic descriptors across two recordings. |
| Conditional feature completion | ECAPA’s pooled statistics | Predicts 16 virtual feature vectors from the observed statistics and preliminary speaker embedding. They contribute 10% of the pooled mean and variance for short clips. The model learns these vectors from speaker labels. |
| LMFT and AS-norm | Training and scoring, respectively | LMFT further trains the speaker model with a larger angular margin. AS-norm adjusts cosine scores using a cohort of training speakers. |

**WavLM mode** refers to its behavior during head training. WavLM weights are frozen in both modes. Train mode permits training-time randomness such as configured dropout and masking. Eval mode disables those operations inside WavLM while the layer mixture, ECAPA and classifier continue learning. Both modes use evaluation behavior when scoring trials.

## 1. English archive and gate experiments

The 3-second model trains exclusively on 3-second crops. The gated model chooses among 1, 2 and 3 seconds during training. Both use seed 1234 and 12 epochs.

| Model or scoring condition | 1 s | 2 s | 3 s |
|---|---:|---:|---:|
| [TVAMSP without archives, 3 s training](../../notebooks/runs/mohamed/logs/results_train3s_novam.txt) | 11.2 / 0.48725 | 3.7 / 0.203 | 2.4125 / 0.1335 |
| [Gated VAM, mixed 1–3 s training](../../notebooks/runs/mohamed/logs/results_mixed_gate.txt) | 8.05 / 0.41225 | 3.225 / 0.206 | 2.6 / 0.14325 |

The gated run had lower EER at 1 s and 2 s and higher EER at 3 s than the fixed-duration run. Both the training duration and archive architecture changed, so this comparison cannot isolate the gate’s effect. The learned mean gate was 0.0120, 0.0143 and 0.0162 at 1, 2 and 3 s respectively. The gate gave archive retrieval little weight on average. The executed notebook named `run3-train2s-vam.ipynb` identifies itself internally as the 3-second no-archive run. [Executed run configuration](../../notebooks/runs/mohamed/result/run3-train2s-vam.ipynb)

## 2. English large-margin fine-tuning and score normalization

Both experiments start with the mixed 1–3 s, no-archive TVAMSP architecture. LMFT adds two epochs using 3-second crops and changes the angular margin from 0.2 to 0.5. AS-norm keeps the trained encoder fixed and normalizes each trial against the most similar 200 cohort embeddings.

| Model or scoring condition | 1 s | 2 s | 3 s |
|---|---:|---:|---:|
| [After LMFT](../../notebooks/stage4/mohamed/result/results_mixed_novam_lmft.json) | 7.175 / 0.40225 | 2.8 / 0.192 | 1.9875 / 0.1265 |
| [After AS-norm](../../notebooks/stage4/mohamed/result/results_mixed_novam_asnorm.json) | 7.725 / 0.417 | 2.7 / 0.1785 | 1.825 / 0.12875 |

The notebooks also scored before and after each intervention with the same batched evaluation routine. In 1 / 2 / 3 s order, LMFT reduced EER from **7.8375 / 3.075 / 2.1625** to **7.2375 / 2.825 / 1.9875**. AS-norm changed the same raw EER values to **7.725 / 2.700 / 1.825**. LMFT gave the larger 1-second improvement in these comparisons, while AS-norm gave the larger 2- and 3-second improvements. The LMFT table above uses the main evaluation field. Its small differences from the paired batched results reflect the two evaluation paths.

## 3. English phonetic partial matching

This experiment trained the direct encoder with frozen WavLM in eval mode on mixed 1–6 s crops. It used 10,736 training recordings after duration filtering and validation selection, with microbatches of four and four accumulation steps. It retained the original 8,000 test pairs for its primary result. The scorer uses a pretrained phonetic recognizer to group frame evidence by phone, then uses optimal transport to compare the two recordings. The local score receives up to 25% weight depending on matched phonetic mass. Both rows score the same trained speaker encoder.

| Model or scoring condition | 1 s | 2 s | 3 s |
|---|---:|---:|---:|
| [Global cosine only](../../notebooks/stage4/mohamed/result/results_duration_phonetic_matching_matched_pairs.json) | 6.6625 / 0.3645 | 2.25 / 0.15675 | 1.1375 / 0.0855 |
| Cosine plus phonetic matching | 6.9 / 0.36575 | 2.3 / 0.1575 | 1.15 / 0.08725 |

Cosine alone achieved lower EER and minDCF at every primary duration. The paired comparison directly tests the scoring rule. Comparisons against 1-second training also change the training recordings, crop lengths and batching.

**Supplementary evaluation.** A balanced subset of 6,528 pairs uses recordings long enough to supply a genuine six-second crop without padding. Fingerprint `1089cd4d90e1` identifies these trials.

| Model or scoring condition | 1 s | 2 s | 3 s | 4 s | 5 s | 6 s |
|---|---:|---:|---:|---:|---:|---:|
| Global cosine only | 6.8627 / 0.356 | 2.3591 / 0.16146 | 1.1642 / 0.08824 | 0.7812 / 0.06771 | 0.5515 / 0.05239 | 0.5668 / 0.03493 |
| Cosine plus phonetic matching | 7.0466 / 0.35876 | 2.5276 / 0.15901 | 1.1336 / 0.08732 | 0.7353 / 0.0671 | 0.5362 / 0.05086 | 0.5668 / 0.03462 |

On this subset phonetic matching gave smaller EERs at 3–5 s and tied cosine at 6 s. The small differences are descriptive. Comparing the 1-second supplementary score with the primary 1-second score would also change the test population.

## 4. English feature completion and the direct baseline

These runs use 1-second training crops, batch size 16, AdamW at peak learning rate 0.0002, 300 warmup updates, cosine decay and AAM margin 0.2 with scale 30. The direct encoder has 101,941,373 model parameters and 7,599,949 trainable parameters including the English classifier. Completion adds 1,311,104 parameters.

**Joint training** updates the generator, layer mixture, ECAPA and classifier together for 12 epochs. Switching completion off at test time keeps those jointly learned weights and sets the contribution of virtual features to zero.

**Frozen-baseline adaptation** first trains the direct baseline for 12 epochs. It then freezes the layer mixture, ECAPA and classifier and trains only the generator for another 12 epochs. Adaptation runs the baseline in eval mode. At durations of 2 seconds and above, the short-only generator is bypassed. With frozen adaptation this preserves the baseline’s scores exactly. With joint training the encoder itself can change, including its performance on longer clips.

**Seed 1234, WavLM in train mode during initial encoder training**

| Model or scoring condition | 1 s | 2 s | 3 s | 4 s | 5 s | 6 s |
|---|---:|---:|---:|---:|---:|---:|
| [Direct baseline](../../notebooks/stage4/mohamed/result/results_train1s_wavlm_ecapa_direct.json) | 7.625 / 0.3965 | 2.575 / 0.1575 | 1.55 / 0.12275 | 1.15 / 0.0915 | 1.25 / 0.09275 | 1.475 / 0.08825 |
| [Joint training, completion on](../../notebooks/stage4/mohamed/result/results_train1s_feature_completion_1s.json) | 6.4625 / 0.3565 | 2.525 / 0.13525 | 1.8125 / 0.095 | 1.4 / 0.075 | 1.45 / 0.06525 | 1.575 / 0.082 |
| Joint training, switched off at 1 s | 6.725 / 0.3585 | — | — | — | — | — |
| [Frozen baseline plus completion](../../notebooks/stage4/mohamed/result/results_frozen_direct_completion_short_1s.json) | 5.925 / 0.36675 | 2.575 / 0.1575 | 1.55 / 0.12275 | 1.15 / 0.0915 | 1.25 / 0.09275 | 1.475 / 0.08825 |

At 1 s, joint training lowered EER by **1.1625 percentage points** relative to the direct baseline. With the jointly trained weights fixed, activating the generator lowered EER by **0.2625 points**, from 6.725 to 6.4625. The remaining difference was already present in the encoder trained with completion. In the frozen experiment the baseline was fixed, so the reduction from **7.625 to 5.925** directly measures the effect of applying the trained module to that particular baseline.

**WavLM kept in eval mode during initial encoder training**

| Model or scoring condition | 1 s | 2 s | 3 s | 4 s | 5 s | 6 s |
|---|---:|---:|---:|---:|---:|---:|
| [Direct baseline, 1234](../../notebooks/stage4/mohamed/tests/results/results_train1s_wavlm_ecapa_direct_wavlmeval.json) | 4.6625 / 0.249 | 1.45 / 0.0845 | 0.8375 / 0.057 | 0.6875 / 0.0555 | 0.9375 / 0.051 | 1.15 / 0.052 |
| [Frozen baseline plus completion, 1234](../../notebooks/stage4/mohamed/tests/results/results_frozen_direct_completion_short_1s_wavlmeval.json) | 4.475 / 0.24325 | 1.45 / 0.0845 | 0.8375 / 0.057 | 0.6875 / 0.0555 | 0.9375 / 0.051 | 1.15 / 0.052 |
| [Direct baseline, 4321](../../notebooks/stage4/mohamed/tests/results/results_02_seed4321.json) | 4.45 / 0.25025 | 1.45 / 0.108 | 0.9 / 0.073 | 0.8625 / 0.052 | 1.0125 / 0.0485 | 1.35 / 0.054 |
| Frozen baseline plus completion, 4321 | 4.5 / 0.2465 | 1.45 / 0.108 | 0.9 / 0.073 | 0.8625 / 0.052 | 1.0125 / 0.0485 | 1.35 / 0.054 |
| [Direct rerun, 1234, reported console values](../../notebooks/runs/mohamed/contribution/run1_train1s_direct_wavlmeval.ipynb) | 4.24 / 0.2655 | 1.29 / 0.097 | 0.65 / 0.0505 | — | — | — |

The last row comes from Mohamed’s posted Kaggle console output. The notebook is available locally, but its result JSON and per-trial scores were unavailable for verification. This is another run of the **same direct architecture**. Both seed-1234 notebooks initialize the encoder before the relevant differences. The earlier notebook consumes random draws for three temporary layers before initializing the classifier, to align with the completion experiment. The rerun initializes the classifier immediately and uses different random input probes before training. This changes the training random state and can change minibatch order and crops. The rerun achieved lower EER at all three durations and higher minDCF at 1 and 2 s than the earlier direct run. Use each completion model’s own baseline to measure its incremental gain.

## 5. WavLM training mode versus evaluation mode

Mohamed trained the same direct WavLM–ECAPA architecture twice on English 1-second crops. In the **train-mode experiment**, calling `model.train()` put frozen WavLM into training mode each epoch. In the **eval-mode experiment**, the frontend called `wavlm.eval()` after the outer training-mode switch. Consequently, ECAPA learned from features with WavLM’s configured training-time randomness in the first run and with that randomness disabled in the second. Both runs updated the layer mixture, ECAPA and AAM classifier for 12 epochs. Both used eval mode for verification. [Train-mode notebook](../../notebooks/stage4/mohamed/train1s_wavlm_ecapa_direct.ipynb) · [Eval-mode notebook](../../notebooks/stage4/mohamed/tests/train1s_wavlm_ecapa_direct_wavlmeval.ipynb)

**Matched baseline comparison, seed 1234.** The result files have identical initial encoder and classifier fingerprints, training manifest, speaker split and ordered trial labels and pairs. The changes below are eval mode minus train mode. Negative values indicate lower error or cost with eval mode. [Train-mode results](../../notebooks/stage4/mohamed/result/results_train1s_wavlm_ecapa_direct.json) · [Eval-mode results](../../notebooks/stage4/mohamed/tests/results/results_train1s_wavlm_ecapa_direct_wavlmeval.json)

| Test duration | Train mode EER (%) | Eval mode EER (%) | EER change (points) | Train mode minDCF | Eval mode minDCF | minDCF change |
|---|---:|---:|---:|---:|---:|---:|
| 1 s | 7.6250 | 4.6625 | -2.9625 | 0.39650 | 0.24900 | -0.14750 |
| 2 s | 2.5750 | 1.4500 | -1.1250 | 0.15750 | 0.08450 | -0.07300 |
| 3 s | 1.5500 | 0.8375 | -0.7125 | 0.12275 | 0.05700 | -0.06575 |
| 4 s | 1.1500 | 0.6875 | -0.4625 | 0.09150 | 0.05550 | -0.03600 |
| 5 s | 1.2500 | 0.9375 | -0.3125 | 0.09275 | 0.05100 | -0.04175 |
| 6 s | 1.4750 | 1.1500 | -0.3250 | 0.08825 | 0.05200 | -0.03625 |

Eval mode lowered both metrics at every tested duration. The largest absolute EER reduction was at 1 s, where it fell by **2.9625 percentage points** (38.9% relative). The experiment measures the combined effect of the mode switch. Determining how much came from dropout, masking or another stochastic operation would require changing each one separately.

**How the mode changed the measured benefit of feature completion.** Each row below compares a frozen encoder before and after adding its trained completion module. The mode column describes the initial 12 epochs of baseline training. During the subsequent 12 epochs of completion training, the frozen baseline ran in evaluation mode in every row.

| Initial WavLM mode | Training seed | 1 s EER before → after (%) | EER change (points) | 1 s minDCF before → after | minDCF change |
|---|---:|---:|---:|---:|---:|
| [Train](../../notebooks/stage4/mohamed/result/results_frozen_direct_completion_short_1s.json) | 1234 | 7.6250 → 5.9250 | -1.7000 | 0.39650 → 0.36675 | -0.02975 |
| [Eval](../../notebooks/stage4/mohamed/tests/results/results_frozen_direct_completion_short_1s_wavlmeval.json) | 1234 | 4.6625 → 4.4750 | -0.1875 | 0.24900 → 0.24325 | -0.00575 |
| [Eval](../../notebooks/stage4/mohamed/tests/results/results_02_seed4321.json) | 4321 | 4.4500 → 4.5000 | +0.0500 | 0.25025 → 0.24650 | -0.00375 |

At seed 1234, completion’s 1-second EER gain shrank from **1.7000 points** to **0.1875 points** on the stronger eval-mode baseline. At seed 4321, completion increased EER by 0.0500 points and reduced minDCF by 0.00375. At 2–6 s the module was bypassed and each run reproduced its own baseline’s per-trial scores exactly. Seed 4321 repeats the completion test under eval mode. Only seed 1234 has a matched train-mode versus eval-mode baseline comparison. The separate 4.24% console rerun in section 4 uses a different classifier initialization and random draws, so the paired estimate above uses the 4.6625% run.

## 6. French architecture comparison

All three experiments train on French speech and test on held-out French speakers using the French training split of Multilingual LibriSpeech. They use 113 training speakers, 28 test speakers, 4,592 training recordings and 8,000 balanced verification pairs. They share seed 1234, 1-second training crops, 12 epochs and the original WavLM mode policy. This measures architecture performance within French. The English scores use different speakers, recordings and corpus conditions.

| Model or scoring condition | 1 s | 2 s | 3 s |
|---|---:|---:|---:|
| [Full TVAMSP with VAM](../../notebooks/runs/mohamed/Frernch/results/results_mls_french_train1s_vam.json) | 12.7625 / 0.6425 | 5.625 / 0.32625 | 3.9375 / 0.23575 |
| [TVAMSP without archives, notebook precision](../../notebooks/runs/mohamed/Frernch/french-training_WavLM_ECAPA_TAM.ipynb) | 13.237 / 0.61375 | 6.75 / 0.34375 | 4.525 / 0.21025 |
| [Direct WavLM–ECAPA](../../notebooks/runs/mohamed/Frernch/results/results_mls_french_train1s_wavlm_ecapa.json) | 13.325 / 0.646 | 5.475 / 0.315 | 3.3375 / 0.1815 |

Full TVAMSP achieved the lowest 1-second EER (**12.7625%**), while the version without archives achieved the lowest 1-second minDCF (**0.61375**). Direct ECAPA achieved the lowest EER and minDCF at both 2 and 3 s. Within TVAMSP, adding archives lowered EER at all three durations, but minDCF improved only at 2 s. The no-archive figures come from the executed notebook’s printed output.

## Evidence boundaries and outstanding experiments

- The four-archive independent-attention experiment was reported by Mohamed as unsuccessful. The design computes attention separately for each archive and sums the four retrieved outputs. No numerical output for it was located, so its effect size and the change in retrieval magnitude remain unknown.
- The earlier phonetic run named `results_duration_phonetic_matching_04.json` was discussed, but its original output was unavailable. Section 3 reports the recoverable matched-pairs rerun.
- The ideas folder contains a shared baseline, phonetic statistics completion, directional residual correction and conditional reconstruction scoring. No completed results were located for those specific notebooks. Phonetic statistics completion and the evaluated phonetic *scorer* are separate ideas.
- Among the six additional test notebooks, only the 4321 seed has a saved result. Subsecond evaluation, seed 2026, the statistics MLP, mechanism ablations and French **completion** replication have no observed scores here. The separate Stage 5 mixed-VAM eval-mode run at seed 4321 and the two French eval-mode notebooks likewise have no located Mohamed result.
- A shared mixed no-archive control log appears in Mohamed’s folder. The project’s attribution assigns that run elsewhere. The LMFT and AS-norm controls above come from Mohamed’s own within-run evaluations. Source copies, executed copies and duplicated JSON exports count as one experiment.

## What Mohamed’s experiments support

The strongest result is a **training comparison**. In the matched English 1-second experiment, a frozen frontend’s mode changed how well the downstream speaker encoder learned and how much apparent benefit remained for feature completion. Frozen completion improved both 1-second metrics on the train-mode baseline. On the stronger eval-mode baselines, both seeds showed a small minDCF improvement, while the EER change reversed direction. The evidence supports reporting this dependence on baseline configuration. It leaves a general short-speech benefit for completion unresolved.

For long clips the frozen module preserves scores through an explicit bypass. The phonetic scorer and the French architecture comparison instead test active alternatives and give duration-dependent results. These are observations on the specified trials. Repeated trials involving the same speakers and recordings and the limited number of training seeds constrain broader claims.
