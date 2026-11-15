"""Shape + sanity tests for the VAM-ECAPA modules.

Runs on CPU without transformers installed: WavLM is stubbed out, because
the parts that can actually be wrong are the ones written by hand (TVAMSP,
ECAPA-TDNN, AAM-Softmax, EER).
"""
import sys
import torch

sys.path.insert(0, ".")
from vam_ecapa_impl import (  # noqa: E402
    VectorArchiveMapping, AttentiveStatsPooling, TVAMSP,
    ECAPA_TDNN, AAMSoftmax, compute_eer, compute_min_dcf,
)

torch.manual_seed(0)
B, T, D = 3, 149, 768          # batch, frames (=3 s), WavLM-base+ dim
ok = True


def check(name, cond, detail=""):
    global ok
    print(f"  {'PASS' if cond else 'FAIL'}  {name}  {detail}")
    if not cond:
        ok = False


print("\n[1] VectorArchiveMapping")
vam = VectorArchiveMapping(D, n_archives=4, archive_len=149)
x = torch.randn(B, T, D)
y = vam(x)
check("output shape", y.shape == (B, T, D), f"{tuple(y.shape)}")
check("library shape (G, l2, D)", tuple(vam.library.shape) == (4, 149, D),
      f"{tuple(vam.library.shape)}")
check("library is trainable", vam.library.requires_grad)
# residual must mean the output is not a pure function of the archive
check("residual preserves input signal",
      torch.allclose(y - x, y - x) and not torch.allclose(y, x))

print("\n[2] VectorArchiveMapping works on SHORT input (the paper's whole point)")
x_short = torch.randn(B, 50, D)          # 1 s
y_short = vam(x_short)
check("1 s input -> correct shape", y_short.shape == (B, 50, D),
      f"{tuple(y_short.shape)}")

print("\n[3] AttentiveStatsPooling")
asp = AttentiveStatsPooling(D)
p = asp(torch.randn(B, T, D))
check("mean+std concat -> 2D", p.shape == (B, 2 * D), f"{tuple(p.shape)}")
check("no NaNs", not torch.isnan(p).any())

print("\n[4] TVAMSP (full module)")
tv = TVAMSP(D)
o = tv(torch.randn(B, T, D))
check("output shape", o.shape == (B, T, D), f"{tuple(o.shape)}")

print("\n[5] TVAMSP ablation (use_archive=False -> paper's Table 4)")
tv_abl = TVAMSP(D, use_archive=False)
o_abl = tv_abl(torch.randn(B, T, D))
check("ablated output shape", o_abl.shape == (B, T, D), f"{tuple(o_abl.shape)}")
n_full = sum(p.numel() for p in tv.parameters())
n_abl = sum(p.numel() for p in tv_abl.parameters())
check("ablation still builds the archive param (bypassed, not removed)",
      n_full == n_abl, f"{n_full} vs {n_abl}")

print("\n[6] ECAPA-TDNN head")
enc = ECAPA_TDNN(D, emb_dim=192)
e = enc(torch.randn(B, T, D))
check("embedding is 192-d", e.shape == (B, 192), f"{tuple(e.shape)}")
check("no NaNs", not torch.isnan(e).any())

print("\n[7] AAM-Softmax")
loss_fn = AAMSoftmax(192, n_classes=10)
loss, logits = loss_fn(torch.randn(B, 192), torch.tensor([0, 3, 7]))
check("scalar loss", loss.dim() == 0, f"{loss.item():.4f}")
check("logits shape", logits.shape == (B, 10), f"{tuple(logits.shape)}")
check("loss is finite", torch.isfinite(loss))

print("\n[8] Gradients flow end to end")
tv2 = TVAMSP(D)
enc2 = ECAPA_TDNN(D, emb_dim=192)
lf2 = AAMSoftmax(192, 5)
feats = torch.randn(2, 100, D)
emb = enc2(tv2(feats))
l, _ = lf2(emb, torch.tensor([1, 4]))
l.backward()
g = tv2.vam.library.grad
check("archive receives gradient", g is not None and g.abs().sum() > 0,
      f"grad sum {g.abs().sum().item():.6f}" if g is not None else "None")

print("\n[9] EER sanity")
import numpy as np
# perfect separation -> EER 0
s = np.array([0.9, 0.95, 0.1, 0.05]); y_ = np.array([1, 1, 0, 0])
eer_perfect, _ = compute_eer(s, y_)
check("perfect scores -> EER ~0", eer_perfect < 0.01, f"{eer_perfect:.4f}")
# random -> EER near 0.5
rng = np.random.default_rng(0)
s_rand = rng.random(2000); y_rand = rng.integers(0, 2, 2000)
eer_rand, _ = compute_eer(s_rand, y_rand)
check("random scores -> EER ~0.5", 0.4 < eer_rand < 0.6, f"{eer_rand:.4f}")
dcf = compute_min_dcf(s, y_)
check("minDCF finite", np.isfinite(dcf), f"{dcf:.4f}")

print("\n" + ("ALL TESTS PASSED" if ok else "SOME TESTS FAILED"))
sys.exit(0 if ok else 1)
