# Does the frozen-encoder mismatch exist in public toolkits?

**Finding: 3 of 4 major speech toolkits do not keep a frozen SSL encoder in evaluation mode during
downstream training.** Two of them ship frozen-WavLM speaker-verification recipes that are affected.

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
| WeSpeaker | **leaks** | unverified — do not assert | unverified |

**The safe claim:** *"the frozen encoder runs with internal dropout active during training and
disabled at inference — a genuine train/test mismatch."* Not *"all three mechanisms fire."*

## Empirical confirmation

The audit reproduced the exact wrapper pattern in a minimal PyTorch script — `.eval()` in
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

## Limits of this audit

- **Static source analysis only.** No toolkit was installed and instrumented during a real training
  run. A runtime assertion on `self.training` at the encoder layers would be the gold standard if a
  reviewer pushes back.
- **Commits must be pinned.** ESPnet was read at HEAD `e7998a8` (master, which moves); s3prl at
  `ec8064b`. Pin these in any citation.
- **GitHub's code-search API required authentication**, so repo-wide negative claims ("no `train()`
  override exists") come from `grep -rn` over full clones. That is stronger evidence than code
  search, but a user-level override inside an unexamined individual recipe cannot be fully excluded.
  The **library default** is buggy either way.
- **Only `wavlm_large` was audited** for mechanism neutralisation. HuBERT and wav2vec2 upstreams may
  not zero LayerDrop, in which case the impact would be **larger** than reported here.
- s3prl's internal `wavlm_large` LayerDrop and masking values **as inherited by WeSpeaker** were not
  verified. Do not assert them.

## What this changes

Before the audit, the finding was *"we found a bug in our own code."* The honest objection was that
well-maintained toolkits presumably handle it, making the result a local curiosity.

After the audit, the finding is *"three of four major toolkits have this bug, two in published
frozen-WavLM speaker-verification recipes, and we measured what it costs."*

The remaining gap is unchanged: our **measurements** are still single-corpus (LibriSpeech, 100 h).
The audit establishes that the bug is widespread; it does not establish that our EER numbers
transfer to VoxCeleb scale.
