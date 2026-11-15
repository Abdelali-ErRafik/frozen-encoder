# Results — VAM-ECAPA reproduction

Reproduction of Kang, Cho & Kim (2026), *"Beyond Short Segments: Expanding
Speaker Embeddings with Vector Archives"*, Interspeech 2026.

---

## 1. Experimental setup

| | This work | Paper |
|---|---|---|
| Training corpus | LibriSpeech `train-clean-100` | VoxCeleb2 |
| Training speakers | 211 | 5,994 |
| Training audio | ~100 h (12,622 segments) | ~2,000 h |
| Test speakers | 40, **disjoint from training** | VoxCeleb1-O |
| Trials | 1,200 (600 same-speaker) | 37,611 |
| Training stages | 1 | 3 |
| Epochs | 12 | — |
| Backbone | WavLM-Base+, frozen | WavLM-Base+, frozen |
| Embedding | 192-d | 192-d |
| Loss | AAM-Softmax (m=0.2, s=30) | AAM-Softmax |
| Archive | G=4, l₂=149 | G=4, l₂=149 |
| Hardware | 1× Tesla T4 (Kaggle), 2.2 h | not stated |

Total parameters 110.3 M, of which **15.9 M trainable** — WavLM is frozen, so
training updates only TVAMSP, the ECAPA-TDNN head, and the layer-mixing weights.

Test speakers never appear in training, mirroring the paper's
VoxCeleb2 → VoxCeleb1 protocol.

---

## 2. Main result — EER by test-segment duration

| Duration | EER | minDCF (p=0.05) |
|---:|---:|---:|
| 3 s | **2.92 %** | 0.1467 |
| 2 s | **3.50 %** | 0.2033 |
| 1 s | **10.33 %** | 0.5583 |

![EER by duration](../../results/first_run/eer_by_duration.png)

**The paper's central claim is reproduced.** Verification error rises
monotonically as test audio shortens, and collapses sharply at 1 s: a
**3.5× increase** in EER between 3 s and 1 s, for the same model and the
same speakers. The only variable is how much audio the system is given.

minDCF degrades faster than EER (0.147 → 0.558, a 3.8× rise). Because minDCF
weights misses more heavily at a low target prior, this says short-segment
failures are concentrated in exactly the operating region a deployed
verification system would use.

---

## 3. Ablation — does the Vector Archive do anything?

The archive was bypassed at inference (`use_archive = False`), leaving the
transformer, pooling, and ECAPA head untouched.

| Duration | With archive | Without archive | Δ |
|---:|---:|---:|---:|
| 3 s | 2.92 % | **2.17 %** | +0.75 (worse) |
| 1 s | **10.33 %** | 11.67 % | −1.33 (better) |

> **Caveat, added after re-reading the paper.** This switches the archive off at test
> time in a model that was trained with it. That is not the same as training a model
> without the archive, which is what the paper's Table 3 (rows 3 and 4) does, and the
> 3 s gap here is inside the noise of 1,200 trials (see the limitations below). Our model
> was also trained on 3 s clips, while the paper trains VAM-ECAPA on 1 s clips. The
> retrained grid in `GRID_PLAN.md` replaces this comparison.

**This is the most interesting result in the reproduction, but read it as a
preview.** The archive is not uniformly helpful — it *costs* 0.75 points at 3 s
and *gains* 1.33 points at 1 s. That sign flip is in the direction the paper's
argument predicts:

- With 3 s of audio the utterance already carries enough speaker evidence.
  The archive adds parameters and a mapping step that may only introduce noise
  (the authors' explanation, which we did not test).
- With 1 s the utterance is impoverished, and the archive's learned
  vectors supply context the audio itself does not contain.

If the pattern survives a retrained comparison, it would fit a **short-segment
compensator** rather than a general-purpose improvement. It is not established
yet: the 3 s gap is inside the noise, and the paper's own same-recipe comparison
(its Table 3, rows 3 and 4) puts the archive's cost at 3 s at only 0.102 points.

> **Caveat.** The paper does not say how it built its Table 4 variants (the
> numbers suggest retraining); here the archive is disabled only at inference.
> Our number therefore measures
> "how much does the trained model rely on the archive at test time", not
> "how well would an archive-free model train". These are related but not
> identical questions, and ours is the cheaper one.

---

## 4. Training behaviour

![Training curves](../../results/first_run/training_curve.png)

| Epoch | Loss | Accuracy |
|---:|---:|---:|
| 0 | 6.026 | 21.3 % |
| 1 | 0.928 | 77.9 % |
| 2 | 0.367 | 91.1 % |
| 5 | 0.050 | 98.9 % |
| 11 | 0.004 | 99.9 % |

Training was stable: **zero skipped batches across all 12 epochs**, ~11.0
minutes per epoch, cosine learning-rate decay from 2e-4 to zero with 300
warm-up steps, bf16 mixed precision, gradient clipping at 1.0.

An EER probe at epoch 2 already measured 3.0 % on held-out speakers,
confirming the embeddings carried speaker identity long before the loss
converged.

**Final training accuracy of 99.9 % means the model has essentially memorised
the 211 training speakers.** This does not invalidate the test results — the
40 test speakers are disjoint — but it does mean the model is operating well
past the point of fitting its training distribution, which is expected at this
data scale and is one reason absolute error rates should not be read as a
measure of the architecture's ceiling.

---

## 5. Comparison with the published results

| | 3 s | 2 s | 1 s | 1s ÷ 3s |
|---|---:|---:|---:|---:|
| **This work** (LibriSpeech, 12 ep) | 2.92 % | 3.50 % | 10.33 % | **3.5×** |
| Paper (VoxCeleb1-O, full training) | 3.19 % | 4.18 % | 8.33 % | 2.6× |

**These numbers are not directly comparable, and the apparent advantage at 3 s
is not a real one.** LibriSpeech is studio-recorded read audiobook speech;
VoxCeleb is in-the-wild interview audio with background noise, music,
overlapping speech, and varying recording channels. Speaker verification on
LibriSpeech is a substantially easier problem. Matching the paper's 3 s figure
on a markedly easier corpus, with 4 % of the training data, indicates an easier
task — not a better model.

What *is* meaningful is the **shape** of the degradation. Both systems lose
most of their accuracy between 2 s and 1 s. Our steeper ratio (3.5× vs 2.6×)
is consistent with the paper's own explanation of the mechanism: the archive
is trained to supply missing context, and 100 hours across 211 speakers gives
it far less to learn that context from than 2,000 hours across 5,994.

---

## 6. What was reproduced, and what was not

**Reproduced faithfully — the architecture.**
TVAMSP exactly as specified: a transformer layer for temporal context, Vector
Archive Mapping with the paper's own G = 4 archives of l₂ = 149 vectors
(149 frames = 3 s at WavLM's 50 Hz frame rate), keys and values summed over the
archive dimension, residual addition `O₂ = Â·V_agg + O₁`, then attentive
statistics pooling broadcast back per frame. Frozen WavLM-Base+ with learned
layer weights, ECAPA-TDNN head, 192-d embeddings, AAM-Softmax, cosine scoring.

**Substituted deliberately — the training scale.**
VoxCeleb2 requires registration with the Oxford VGG group and cannot be
downloaded programmatically, which rules it out for a notebook-based
reproduction. Its scale (~2,000 h, three training stages) would also require
days of GPU time against the ~2 hours available on a free T4. LibriSpeech
`train-clean-100` is openly available and trains in one session.

**Consequence.** Absolute EER figures are not comparable to the paper's in
either direction. The reproducible claim — and the one this work tests — is
the **relationship between segment duration and verification error**, together
with a first sign (from a test-time ablation) of the archive's duration-dependent
contribution.

---

## 7. Limitations

1. **Small trial set.** 1,200 trials from 40 speakers. EER differences below
   roughly 1 point are within sampling noise, so the 3 s ablation gap (0.75)
   should be treated as suggestive rather than established.
2. **Single run.** No seed averaging; run-to-run variance is unmeasured.
3. **Inference-time ablation only**, as noted in §3.
4. **Domain mismatch** with the paper, as noted in §5.
5. **Clean audio only.** No noise or reverberation augmentation, so robustness
   is untested.
6. **Heavy overfitting** at 99.9 % training accuracy, as noted in §4.

---

## 8. Reproducing these numbers

```bash
# Full pipeline (Kaggle, GPU T4, ~2.2 h)
#   upload notebooks/first_run/VAM_ECAPA_Kaggle_READY.ipynb, attach the LibriSpeech
#   dataset, Run All

# Live demo from the trained checkpoint (run from the Implementation folder)
python scripts/demo.py speaker_a.wav speaker_b.wav
python scripts/demo.py speaker_a.wav speaker_b.wav --seconds 1     # short-audio case
python scripts/demo.py speaker_a.wav speaker_b.wav --no-archive    # the ablation
```

| File (inside `Implementation/`) | Contents |
|---|---|
| `results/first_run/results.json` | Every number above, machine-readable |
| `results/first_run/vam_ecapa_last.pt` | Trained weights (441 MB, epoch 11) |
| `results/first_run/eer_by_duration.png` | Figure, §2 |
| `results/first_run/training_curve.png` | Figure, §4 |
| `src/vam_ecapa_impl.py` | Model implementation |
| `demo.py` | Verification demo |
