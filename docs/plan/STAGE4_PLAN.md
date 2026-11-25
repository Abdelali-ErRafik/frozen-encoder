# Stage 4 and the team's contributions

**Written 2026-11-25, before any Stage 4 result.** The success rule (section 3) is fixed now and is applied
mechanically by `scripts/aggregate_stage4.py`.

## 1. Why

Stages 2 and 3 found no recipe that beats a well-trained control. What our own data shows is that **one trained
model carries a large random component at 1 s**: two seeds of the same recipe give 7.85 and 7.51 % at 1 s, and their
average gives 6.20 % (every interval excludes zero; review, section 14). I found no published study that measures
seed-to-seed variance for short-utterance speaker verification. That is the gap a paper can fill:

> Reproducing VAM-ECAPA at small scale, its archive gives no reliable gain; the 1 s error is dominated by training
> variance; and when the SSL backbone is frozen, that variance can be removed cheaply.

## 2. Abdelali's three contributions (built and tested)

All three use the best recipe so far (mixed 1-3 s clips, no archive), training seed 1234 and the same exam. Notebooks:
`notebooks/stage4/abdelali/`. Results go in `results/stage4/`.

| # | Notebook | Idea | Time (T4, estimate) |
|---|---|---|---|
| 1 | `stage4_mixed_novam_ema.ipynb` | **Weight averaging (EMA, decay 0.999)** of one model, tested as the main result; the raw weights are tested too | about 2 h |
| 2 | `stage4_mixed_novam_heads4.ipynb` | **Four heads on one frozen WavLM pass**, tested as the average of their embeddings; each head is tested too, and the time of each system is measured | about 3.5 h |
| 3 | `stage4_mixed_novam_heads4_student.ipynb` | **Online ensemble distillation:** the four heads plus a student head with its own AAM loss and `1.0 x (1 - cos(student, heads' average))`, the average held fixed | about 4 h |

The time estimate is measured, not guessed: on CPU with the real WavLM, four heads cost 1.6 to 1.9 times one head per
training step (WavLM runs once), and four heads plus a student 1.8 to 2.2 times.

**What each could claim.**
- EMA and the student are **single models**: a SUPPORTED verdict is a single-model gain at no test-time cost.
- The ensemble is four heads. Averaging is known to help, so its claim is the **measured cost**: an ensemble on a
  frozen backbone costs a fraction of four models. Its verdict against the controls is expected to be positive and
  is not, by itself, the contribution.

**Honest odds (my judgment).** Ensemble beats both controls at 1 s by 0.5 points: likely (about 75 %), because two
separately trained seeds already gave -1.32 and -1.65; heads that share batches and WavLM noise may be less diverse.
Student SUPPORTED: about 30 to 40 %. EMA SUPPORTED: about 20 to 30 % (EMA mostly helps late in training, and our runs
are short).

## 3. The success rule (fixed now)

The same as Stage 3. Controls: `results/stage2/results_mixed_novam.json` (seed 1234) and
`results/stage3/results_mixed_novam_seed4321.json` (seed 4321). A run's main system is **SUPPORTED** if it is at
least 0.5 points better at 1 s than **both** controls, with the 95 % paired-bootstrap interval below zero, and
significantly worse nowhere; **NOT SUPPORTED** if significantly worse anywhere; **INCONCLUSIVE** otherwise.
The aggregator also reports, inside each run: averaged against raw weights, the ensemble against each head, and the
student against head 0 and against the ensemble.

## 4. The teammates' contributions (built and tested)

One team notebook (`notebooks/VAM_ECAPA_Team_Kaggle.ipynb`, built by `scripts/build/build_team_notebooks.py` on top of
the Stage 4 notebook). Each contribution is one switch, off by default; with every switch off the notebook reproduces
the control exactly. Copies in `notebooks/stage4/<name>/` (next to Abdelali's, each folder with its own README), results in `results/team/`, verdicts by
`python scripts/aggregate_team.py results/team` with the same rule as section 3.

| Who | Notebook | Contribution | Why it is worth testing | Time (T4, estimate) |
|---|---|---|---|---|
| Mohamed | `team_mixed_novam_lmft.ipynb` | **Large-margin fine-tuning:** 2 more epochs on 3 s clips, AAM margin 0.5, learning rate 2e-5. The model before it is tested too. | The paper's baseline has a large-margin stage and we skipped it; IDLAB introduced it to reduce overfitting to the training speakers. | about 2.5 h |
| Mohamed | `team_mixed_novam_asnorm.ipynb` | **AS-norm:** adaptive symmetric score normalisation, cohort = 2 clips of each training speaker cut to the test length, top 200. Raw scores are tested too. | Standard in VoxCeleb challenge systems; it changes per-trial ranking, so unlike duration calibration it can move the EER. | about 2 h |
| Abdellah | `team_mixed_novam_wavlmeval.ipynb` | **WavLM truly frozen:** kept in eval mode while the heads train. | Today `model.train()` switches on WavLM's dropout (0.1), layer-drop (5 %) and time masking (5 %) in every run. Found by Mohamed; its effect is unknown. | about 2 h |
| Abdellah | `team_mixed_novam_aug.ipynb` | **Augmentation:** additive white or pink noise (p 0.6, 5-20 dB SNR) and simulated reverberation (p 0.3, RT60 0.2-0.6 s). | The paper's baseline uses standard augmentation and we use none; noise is the paper's stated future work. No external noise dataset needed. | about 2 h |
| Ahmed | `team_mixed_novam_ep24.ipynb` | **24 epochs** instead of 12. | The speed-perturbation runs were still improving at epoch 12. | about 4 h |
| Ahmed | `team_mixed_novam_lora8.ipynb` | **LoRA rank 8** on the q and v projections of WavLM's top 4 layers (98,304 new parameters). | Published: LoRA slightly beats the frozen weighted sum (2.41 to 2.35 % on VoxCeleb1-O). Tests whether a little backbone adaptation helps at 1 s. | about 2.5 h |

**Two implementation facts that matter.** WavLM's attention reads `q_proj.weight` directly
(`F.multi_head_attention_forward`), so a LoRA that wraps the layer in a module would silently do nothing; ours is a
weight parametrization. Checked on the real WavLM: with B = 0 it reproduces the frozen model exactly; once trained it
changes only the top 4 layers; gradients reach every LoRA matrix and no frozen weight; a training step costs 1.17
times a frozen one. And the AS-norm run's main scores are the normalised ones, so its verdict against the controls is
the normalised system.

**Honest odds (my judgment).** These are standard techniques, so their value for the paper is a careful, controlled
measurement on short utterances, not novelty. Most likely to help at 1 s: AS-norm and LMFT (about 35 % each to be
SUPPORTED), 24 epochs (about 30 %); augmentation and LoRA about 25 %; WavLM eval mode is a fix whose sign is unknown.
With six recipes tried, one marginal pass could be luck: repeat any winner with another seed.
