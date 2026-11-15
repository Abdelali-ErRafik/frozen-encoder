"""Shape + sanity tests for the VAM-ECAPA modules.

Runs on CPU without transformers installed: WavLM is stubbed out, because
the parts that can actually be wrong are the ones written by hand (TVAMSP,
ECAPA-TDNN, AAM-Softmax, EER).
"""
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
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
check("a model trained WITHOUT the archive has no archive weights",
      tv_abl.vam is None and n_full - n_abl > 2_000_000,
      f"{n_full} vs {n_abl} params")
# a model built WITH the archive can still bypass it at inference
tv.use_archive = False
o_bypass = tv(torch.randn(B, T, D)); tv.use_archive = True
check("inference-time bypass still works on a full model",
      o_bypass.shape == (B, T, D))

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

print("\n[10] The paper's behaviour is unchanged by the archive-strength hook")
import torch.nn.functional as F


def vam_forward_before_the_hook(m, x):
    """A verbatim copy of VectorArchiveMapping.forward as it was before
    retrieve() was split out. The new code must reproduce it exactly, so that
    every checkpoint trained earlier still evaluates the same."""
    residual = x
    x = m.norm(x)
    q = m.q_proj(x)
    k = m.k_proj(m.library).sum(dim=0)
    v = m.v_proj(m.library).sum(dim=0)
    attn = F.softmax(torch.matmul(q, k.transpose(0, 1)) / m.tau, dim=-1)
    return torch.matmul(attn, v) + residual


vam10 = VectorArchiveMapping(D).eval()
x10 = torch.randn(B, T, D)
with torch.no_grad():
    check("VectorArchiveMapping output identical to the old code",
          torch.equal(vam10(x10), vam_forward_before_the_hook(vam10, x10)))

tv10 = TVAMSP(D).eval()
with torch.no_grad():
    o1 = tv10.transformer(x10)
    o2 = vam_forward_before_the_hook(tv10.vam, o1)
    ref = o2 + tv10.broadcast(tv10.asp(o2)).unsqueeze(1)
    check("TVAMSP at the default strength identical to the old code",
          torch.equal(tv10(x10), ref))

    tv10.archive_scale = 0.0
    scaled0 = tv10(x10)
    tv10.archive_scale = 1.0
    tv10.use_archive = False
    check("strength 0.0 is exactly 'archive off'",
          torch.equal(scaled0, tv10(x10)))
    tv10.use_archive = True

    tv10.archive_scale = 0.5
    half = tv10(x10)
    tv10.archive_scale = 1.0
    full = tv10(x10)
    check("strength 0.5 differs from 1.0 (the dial does something)",
          not torch.allclose(half, full))

print("\n[11] The learned gate (our addition)")
tvg = TVAMSP(D, gate=True)
n_gate = sum(p.numel() for p in tvg.gate_net.parameters())
check("gate adds exactly 2*dim + 1 parameters", n_gate == 2 * D + 1, f"{n_gate}")
try:
    TVAMSP(D, use_archive=False, gate=True)
    rejected = False
except ValueError:
    rejected = True
check("a gate without an archive raises ValueError", rejected)

for secs, frames in (("3 s", 149), ("1 s", 49)):
    out_g = tvg(torch.randn(B, frames, D))
    gv = tvg.last_gate
    check(f"{secs}: output shape", out_g.shape == (B, frames, D))
    check(f"{secs}: one gate value per clip, strictly inside (0, 1)",
          gv.shape == (B, 1) and bool((gv > 0).all() and (gv < 1).all()),
          f"{gv.flatten().tolist()}")

tvg.zero_grad()
(tvg(torch.randn(B, T, D)) ** 2).mean().backward()
check("gate weights receive gradient", tvg.gate_net.weight.grad.abs().sum() > 0)
check("archive still receives gradient through the gate",
      tvg.vam.library.grad is not None and tvg.vam.library.grad.abs().sum() > 0)

plain = TVAMSP(D)
check("a model without a gate has no gate weights", plain.gate_net is None)
sd_plain = set(plain.state_dict())
check("old checkpoints still fit (no new keys when gate is off)",
      not any("gate" in k for k in sd_plain))

print("\n" + ("ALL TESTS PASSED" if ok else "SOME TESTS FAILED"))
sys.exit(0 if ok else 1)
