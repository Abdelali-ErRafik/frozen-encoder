# Does the frozen-encoder mismatch exist in public toolkits?

**Finding: 3 of 4 major speech toolkits do not keep a frozen SSL encoder in evaluation mode during
downstream training.** Two of them ship frozen-WavLM speaker-verification recipes with this
structural defect. **How much it costs depends on which noise sources the upstream leaves enabled**
(see "How much does the leak cost?" below): in our ablation the cost came from time masking and
LayerDrop, not from dropout, and the audited toolkits mostly neutralise those two.

Done 2026-11-28 by static source analysis of cloned repositories. No GPU, no training runs.

## Summary

| Toolkit | Verdict | Frozen-SSL **speaker-verification** recipe affected? |
|---|---|---|
| **WeSpeaker** | **BUGGY** | **Yes** — `examples/voxceleb/v2/conf/ecapa_tdnn_WavLM_frozen.yaml` |
| **ESPnet** | **BUGGY** | **Yes** — `egs2/voxceleb/spk1/conf/tuning/train_ecapa_Vox12_emb192_torchmelspec_subcentertopk_wavlm.yaml` |
| **SpeechBrain** | **BUGGY** (frozen-SSL path) | No — ships no frozen-SSL VoxCeleb SV recipe; affects its ASR/emotion recipes |
| **s3prl** | **CORRECT** | n/a — handles it properly |

The pattern is identical in all three affected toolkits: `.eval()` is called **once in the
constructor**, freezing is implemented as `requires_grad = False` (and often `torch.no_grad()` in
the forward pass), and then a per-epoch `model.train()` higher up recurses into the frozen encoder
and silently re-enables its internal dropout.

**Freezing weights and setting evaluation mode are independent in PyTorch.** Every affected toolkit
does the first correctly and omits the second.

## WeSpeaker — the most directly relevant case

This is frozen WavLM + ECAPA-TDNN on VoxCeleb: the same architecture family as our own experiments,
at the scale we cannot run.

| Step | Location |
|---|---|
| `.eval()` called once | `wespeaker/frontend/s3prl.py:56` |
| Freezing is weights-only | `wespeaker/frontend/s3prl.py:69-75` (`requires_grad_(False)`) |
| Forward guards gradients only | `wespeaker/frontend/s3prl.py:80-82` (`torch.no_grad()`) |
| Encoder attached to trained model | `wespeaker/bin/train.py:116-124` (`model.add_module("frontend", frontend)`) |
| Mode overwritten every epoch | `wespeaker/utils/executor.py:23-25` (`model.train()`) |
| No `train()` override anywhere on the path | verified by repo-wide grep |

Affected config: `examples/voxceleb/v2/conf/ecapa_tdnn_WavLM_frozen.yaml` — `frozen: True`,
`wavlm_large`, `ECAPA_TDNN_GLOB_c512`, 150 epochs.

## ESPnet

| Step | Location |
|---|---|
| `.eval()` called once | `espnet2/asr/frontend/s3prl.py:56` |
| Freezing is weights-only | `espnet2/tasks/abs_task.py:1566-1570` (`freeze_param` → `requires_grad = False`) |
| Mode overwritten every epoch | `espnet2/train/trainer.py:577` (`model.train()`) |
| SV trainer does not fix it | `espnet2/train/spk_trainer.py` overrides only `validate_one_epoch` |

**The sharpest point for the paper:** ESPnet already implements the correct idiom elsewhere in its
own codebase, at `espnet2/rst/rst_model.py:191-194`:

```python
def train(self, mode: bool = True):
    super().train(mode)
    self.teacher.eval()
    return self
```

The omission in the SSL frontend is therefore an oversight, not a deliberate design choice.

## SpeechBrain

| Step | Location |
|---|---|
| `.eval()` called once | `speechbrain/integrations/huggingface/huggingface.py:375-387` (`freeze_model`) |
| Forward guards gradients only | `speechbrain/integrations/huggingface/wav2vec2.py:153-158` |
| Mode overwritten every epoch | `speechbrain/core.py:1012-1015` (`self.modules.train()`) |

`WavLM` and `HuBERT` inherit this path from `Wav2Vec2`; `WeightedSSLModel` repeats it.

**Path note:** these files live at `speechbrain/lobes/models/huggingface_transformers/` in released
v1.0.2 and were relocated to `speechbrain/integrations/huggingface/` on `develop`. The logic is
identical in both, so the finding is not an artefact of version drift.

**Scope limit:** SpeechBrain ships **no** frozen-SSL VoxCeleb speaker-verification recipe. Its
`recipes/VoxCeleb/SpeakerRec/` hparams all use Fbank features. Do **not** cite SpeechBrain as a
speaker-verification instance — the bug surfaces in its ASR and emotion recipes instead.

## s3prl — the counter-example

s3prl handles this correctly, through three independent mechanisms:

1. **Per-component mode tracking** — `s3prl/downstream/runner.py:227-237` puts a non-trainable
   upstream in `.eval()` and only calls `.train()` on trainable components.
2. **Per-forward re-assertion** — `s3prl/nn/upstream.py:378-381` re-applies `.eval()` on every
   forward call, which is immune to any external `.train()`.
3. **Config neutralisation** — `s3prl/upstream/wavlm/expert.py:42-43` sets `layerdrop = 0.0` and
   line 86 hardcodes `mask=False`.

This matters for the paper: it shows the bug is avoidable, and what a correct implementation looks
like.

## Which mechanisms actually leak — state this precisely

The full mismatch has three components (dropout, LayerDrop, time masking), but **not all three fire
in every toolkit**, because some upstreams pre-neutralise some of them. Overstating this is the
easiest way to lose credibility with a reviewer who checks the source.

| Toolkit | Dropout | LayerDrop | Time masking |
|---|---|---|---|
| ESPnet (with s3prl `wavlm_large`) | **leaks** (0.1 hidden, 0.1 attention) | inert (s3prl zeroes it) | inert (`mask=False`) |
| SpeechBrain | **leaks** | **leaks** | usually inert (`apply_spec_augment=False` by default) |
| WeSpeaker (`wavlm_large` via the s3prl upstream) | **leaks** (rate from the checkpoint config; not inspected) | inert (s3prl WavLM expert sets `encoder.layerdrop = 0.0`) | inert (`mask=False`) |

**The safe claim:** *"the frozen encoder runs with internal dropout active during training and
disabled at inference — a genuine train/test mismatch."* Not *"all three mechanisms fire."*

## Empirical confirmation

The audit reproduced the exact wrapper pattern in a minimal PyTorch script (saved and re-run on 2026-12-02 as
`docs/report/audit/repro_train_mode.py`, output in `repro_train_mode_output.txt`, on a stand-in encoder AND on the real
WavLM-Base+: after `model.train()` the encoder reports `training=True` with frozen parameters and 5 distinct outputs over 5
identical calls; with the `train()` override, 1) — `.eval()` in
`__init__`, `requires_grad_(False)`, `no_grad()` in forward, attached via `add_module` — and
observed:

```
after __init__      : upstream.training = False
after model.train() : upstream.training = True
dropout active?           : True
requires_grad still False?: True
distinct outputs over 5 identical calls: 5
```

Weights stay frozen; the "frozen" features become non-deterministic.

## How much does the leak cost? (Stage 6 ablation, our setup)

Each noise source was switched on alone while the others stayed off (mixed 1-3 s recipe, archive
off, seed 1234, EER at 1 s; all-off = 6.05, all-on = 7.85). `*` = paired 95 % interval excludes zero.

| Mechanism left on | 1 s EER | vs all-off | Leaked by (from this audit) |
|---|---:|---:|---|
| Dropout only | 6.17 | +0.12 [-0.35, +0.78] (not significant) | ESPnet, SpeechBrain, WeSpeaker |
| LayerDrop only | 6.84 | +0.79* [+0.19, +1.29] | SpeechBrain; **not** ESPnet (s3prl zeroes it); WeSpeaker unverified |
| Time masking only | 8.59 | +2.54* [+1.93, +3.25] | **None of the audited paths confirmed**: ESPnet `mask=False`; SpeechBrain `apply_spec_augment=False`; WeSpeaker unverified |

What this means for the claims above:

- **Dropout, the one mechanism every audited toolkit leaks, showed no measurable cost here.** So the
  audit proves a structural defect, not a proven large loss, in ESPnet's frozen-WavLM recipe.
- **The expensive mechanisms are the ones the audited paths mostly switch off.** The damage we
  measured is largest for a pipeline that uses a HuggingFace WavLM with its default config
  (`apply_spec_augment=True`, `layerdrop=0.05`, `mask_time_prob=0.05`, `mask_time_min_masks=2`),
  which is how our own code was built. Do not extend our measured cost to ESPnet or WeSpeaker.
- **Why masking hurts short clips most.** `mask_time_min_masks=2` with 10-frame spans forces at
  least two masked spans however short the clip: about 37 % of frames at 1 s, 19 % at 2 s and
  13 % at 3 s (computed with transformers 5.22.1 `_compute_mask_indices`, 300 draws each). This
  is consistent with the larger cost we saw in the 1-s-only recipe, but that recipe also differs in architecture, so this is a hypothesis and not a controlled dose-response.
- **The parts are not additive, and the masking size is seed-dependent.** Masking alone (8.59) was worse than everything on
  (7.85) on seed 1234 (rule: UNCLEAR). Repeated on seed 4321 it gave 7.14 vs all-off 6.29 (+0.85* [+0.35, +1.59]) and was NOT
  worse than everything on (7.51; -0.38 [-1.08, +0.25]; rule: MAIN CAUSE on that seed). The damage replicates; the excess over
  all-on does not, and the size varies (+2.54 vs +0.85). Quote no share of the gap for masking.
- One seed per ablation arm. Seed-to-seed gaps in this project are 0.2-0.6 EER, so the dropout and
  LayerDrop rows are indicative and the masking row is the only large effect.

## Pinned versions (2026-12-01)

Every file and line number in this document refers to these commits. WeSpeaker and SpeechBrain were re-cloned on
2026-12-01 and every cited line re-checked at the commit shown; s3prl and ESPnet are the commits originally read.

| Toolkit | Repository | Commit | Commit date |
|---|---|---|---|
| WeSpeaker | github.com/wenet-e2e/wespeaker | `9fecd6cb4f47475d01761d87c826298dff4ef18c` | 2026-09-22 |
| SpeechBrain | github.com/speechbrain/speechbrain | `c672b6607d195b1fd2bf6e66c4b1eb281798bc02` | 2026-11-25 |
| ESPnet | github.com/espnet/espnet | `e7998a89b7c2af97c9fd87d355f742eb7e36d15a` | 2026-11-28 |
| s3prl | github.com/s3prl/s3prl | `ec8064b5889f81ca460fbe2c094ce576a6f120b7` | 2025-06-13 |

Re-check at the pinned commits (all line numbers still hold):

- **WeSpeaker:** `wespeaker/frontend/s3prl.py:56` (`self.upstream.eval()`, once, in `__init__`); `:71` and `:75`
  (`requires_grad_(False)`); `:81` (`torch.no_grad()` in forward); `wespeaker/utils/executor.py:25` (`model.train()`);
  `wespeaker/bin/train.py:124` (`model.add_module("frontend", frontend)`).
- **SpeechBrain:** `speechbrain/integrations/huggingface/huggingface.py:375-387` (`freeze_model`: `model.eval()` at 385,
  `requires_grad = False` at 387); `.../wav2vec2.py:154-155` (`torch.no_grad()` if frozen) and `:85,93`
  (`apply_spec_augment=False` default); `speechbrain/core.py:1015` (`self.modules.train()`). No VoxCeleb recipe uses an SSL
  encoder (`grep -rli "wavlm\|wav2vec\|hubert" recipes/VoxCeleb` finds nothing); frozen SSL encoders appear in other tasks'
  recipes (e.g. `recipes/CoVoST/AST/hparams/w2v2_llama3.yaml`, `recipes/LibriSpeech/ASR/transformer/hparams/speechllm_e2e.yaml`).

### New findings at the pinned commits

1. **WeSpeaker already contains the repair for another front-end.** `wespeaker/frontend/w2vbert.py:343` overrides
   `train()`; for a frozen encoder without LoRA it calls `self.encoder.eval()` ("Frozen mode without LoRA: everything in
   eval"). The s3prl front-end (`wespeaker/frontend/s3prl.py`) has no such override. The omission is therefore inconsistent
   inside one toolkit, like ESPnet's `rst_model.py`.
2. **WeSpeaker's frozen WavLM goes through s3prl's WavLM upstream, so LayerDrop and masking are inert there.**
   `examples/voxceleb/v2/conf/ecapa_tdnn_WavLM_frozen.yaml` sets `frontend: "s3prl"`, `name: "wavlm_large"`, `frozen: True`;
   `wespeaker/frontend/s3prl.py` wraps `s3prl.nn.S3PRLUpstream`. In s3prl, `upstream/wavlm/expert.py:42-43` sets
   `self.model.encoder.layerdrop = 0.0` and `:86` passes `mask=False`. So only dropout leaks, as in ESPnet. **Caveat:**
   `requirements.txt:26` and `setup.py:38` list `s3prl` unpinned, so an installed version may differ from `ec8064b`.
3. **Where the per-forward eval re-assertion lives.** It is in `s3prl/nn/upstream.py:378-381`, inside
   `UpstreamDownstreamModel.forward`, not inside `S3PRLUpstream` (class at line 38), which is the class WeSpeaker wraps.
   `S3PRLUpstream.__init__` itself leaves its upstream in train mode after a shape probe (lines 124-127: `eval()`, probe,
   `train()`). So wrapping `S3PRLUpstream` does NOT inherit s3prl's protection; the WeSpeaker verdict stands.
4. **Dropout rates were not inspected.** The WavLM library default is 0.1 for hidden and attention dropout
   (`s3prl/upstream/wavlm/WavLM.py:184-185`), but the rates in use come from the checkpoint's own `cfg`
   (`expert.py` builds `WavLMConfig(checkpoint["cfg"])`), which we did not download. If the checkpoint's rates are zero the
   dropout leak has no effect.

### What this does to the impact claim

Both toolkits that ship a frozen-WavLM speaker-verification recipe (WeSpeaker, ESPnet) reach WavLM through the s3prl
upstream, which disables LayerDrop and masking. By our Stage 6 ablation (dropout alone: 6.17 vs all-off 6.05 at 1 s,
not significant) their expected cost is small. SpeechBrain's Hugging Face path additionally leaks LayerDrop (0.05 for
WavLM-Base+). The large measured cost applies to a Hugging Face WavLM-Base+ with its default configuration, as in our code.
Do not claim the toolkits pay it.

## The reproduced paper's own code (checked 2026-12-02): not available

`github.com/slp-lab-research/vam_ecapa` (the code of the paper we reproduce) contained only a `README.md` when read:
"Full code coming soon", commit `44ab7bc2b87cbae049b3068f1a9a5f06a468df43` (2026-06-18), single branch `main`. There is no
training code to inspect, so we cannot say whether it leaves the WavLM encoder in train mode during head training. The paper
itself does not state the mode. Re-check when the code is released.

## Limits of this audit

- **Static source analysis only.** No toolkit was installed and instrumented during a real training
  run. A runtime assertion on `self.training` at the encoder layers would be the gold standard if a
  reviewer pushes back.
- **Commits are pinned** (section above). Cite the full hashes; the branches move.
- **GitHub's code-search API required authentication**, so repo-wide negative claims ("no `train()`
  override exists") come from `grep -rn` over full clones. That is stronger evidence than code
  search, but a user-level override inside an unexamined individual recipe cannot be fully excluded.
  The **library default** is buggy either way.
- **Only `wavlm_large` was audited** for mechanism neutralisation. HuBERT and wav2vec2 upstreams may
  not zero LayerDrop, in which case the impact would be **larger** than reported here.
- WeSpeaker's inherited LayerDrop and masking values are now verified through the s3prl WavLM expert (section above),
  with the unpinned-`s3prl` caveat. The checkpoint's dropout rates are still not inspected.

## What this changes

Before the audit, the finding was *"we found a bug in our own code."* The honest objection was that
well-maintained toolkits presumably handle it, making the result a local curiosity.

After the audit and the ablation, the finding is *"three of four major toolkits leave a frozen SSL
encoder in train mode, two of them in published frozen-WavLM speaker-verification recipes. In our
reduced-scale setup the cost is large (up to about 3 EER points at 1 s) when time masking and
LayerDrop are active, and negligible when only dropout leaks. Which toolkits pay the large cost
depends on the upstream's default config and is not yet established for WeSpeaker."*

The remaining gap is unchanged: our **measurements** are still single-corpus (LibriSpeech, 100 h).
The audit establishes that the bug is widespread; it does not establish that our EER numbers
transfer to VoxCeleb scale.
