"""Overfit test — can the model learn at all?

Shapes can be perfect while the model is still incapable of learning.
This trains TVAMSP + ECAPA-TDNN on a tiny fixed set of fake "speakers".
If the loss does not collapse toward zero, something is wired wrong and
no amount of real training on Colab will fix it.

WavLM is stubbed (random but FIXED per speaker), so this tests exactly the
components written by hand.
"""
import sys
from pathlib import Path
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vam_ecapa_impl import TVAMSP, ECAPA_TDNN, AAMSoftmax  # noqa: E402

torch.manual_seed(0)
D, N_SPK, N_PER, T = 768, 6, 4, 60      # 6 speakers x 4 clips, 60 frames
STEPS = 150

# fixed per-speaker signature + small per-clip noise = a learnable pattern
sig = torch.randn(N_SPK, D) * 2.0
feats, labels = [], []
for s in range(N_SPK):
    for _ in range(N_PER):
        base = sig[s].unsqueeze(0).expand(T, D)
        feats.append(base + torch.randn(T, D) * 0.3)
        labels.append(s)
X = torch.stack(feats)
y = torch.tensor(labels)
print(f"data: {tuple(X.shape)}  labels: {tuple(y.shape)}  speakers: {N_SPK}")


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.tvamsp = TVAMSP(D, n_archives=4, archive_len=149)
        self.enc = ECAPA_TDNN(D, channels=256, emb_dim=192)

    def forward(self, x):
        return self.enc(self.tvamsp(x))


model = Head()
loss_fn = AAMSoftmax(192, N_SPK, margin=0.1, scale=20.0)
params = list(model.parameters()) + list(loss_fn.parameters())
opt = torch.optim.AdamW(params, lr=1e-3)

print(f"trainable params: {sum(p.numel() for p in params):,}\n")

first = None
for step in range(STEPS):
    opt.zero_grad()
    emb = model(X)
    loss, logits = loss_fn(emb, y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 5.0)
    opt.step()

    if first is None:
        first = loss.item()
    if step % 25 == 0 or step == STEPS - 1:
        acc = (logits.argmax(1) == y).float().mean().item()
        print(f"  step {step:>3}   loss {loss.item():7.4f}   train-acc {acc:.2f}")

final = loss.item()
final_acc = (logits.argmax(1) == y).float().mean().item()

print(f"\nloss: {first:.4f} -> {final:.4f}")
learned = final < first * 0.5 and final_acc > 0.8
print("PASS - the model can learn" if learned else
      "FAIL - loss did not collapse; something is wired wrong")
sys.exit(0 if learned else 1)
