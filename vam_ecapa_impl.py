"""
VAM-ECAPA — reproduction of Kang, Cho & Kim (2026), Interspeech 2026
"Beyond Short Segments: Expanding Speaker Embeddings with Vector Archives"

This file holds the model code. The Colab notebook imports/pastes these cells.

Pipeline (paper Figure 1a):
    raw audio -> WavLM (frozen) -> TVAMSP -> ECAPA-TDNN -> 192-d embedding

TVAMSP is the paper's contribution and is implemented here from the equations:
    Transformer layer  ->  Vector Archive Mapping  ->  Attentive Statistics Pooling
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# =====================================================================
# 1. WavLM front end — frozen, with a learned weighted sum over layers
# =====================================================================

class WavLMFrontend(nn.Module):
    """Frozen WavLM + trainable softmax-weighted sum over its hidden layers.

    The paper keeps the backbone frozen and learns only how to mix its
    layers (the SUPERB-style recipe). Freezing is also what makes this
    trainable on a single Colab GPU.
    """

    def __init__(self, model_name: str = "microsoft/wavlm-base-plus"):
        super().__init__()
        from transformers import WavLMModel

        self.wavlm = WavLMModel.from_pretrained(model_name)
        self.wavlm.eval()
        for p in self.wavlm.parameters():
            p.requires_grad = False

        self.out_dim = self.wavlm.config.hidden_size  # 768 for base+

        # How many hidden states does this build actually return? Usually
        # num_hidden_layers + 1 (transformer layers plus the CNN feature
        # projection), but that depends on the transformers version, so ask
        # the model instead of assuming. This must happen HERE, in __init__:
        # the optimizer is built from model.parameters() before training, so
        # a parameter created later would never be registered or trained.
        with torch.no_grad():
            probe = self.wavlm(torch.zeros(1, 16000), output_hidden_states=True)
            n_layers = len(probe.hidden_states)
        expected = self.wavlm.config.num_hidden_layers + 1
        if n_layers != expected:
            print(f"[WavLMFrontend] this transformers build returns {n_layers} "
                  f"hidden states (expected {expected}); using {n_layers}.")

        self.layer_weights = nn.Parameter(torch.zeros(n_layers))
        self.n_layers = n_layers

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """wav: (B, T_samples) at 16 kHz  ->  (B, T_frames, 768)"""
        with torch.no_grad():
            out = self.wavlm(wav, output_hidden_states=True)
        # (n_layers, B, T, D)
        stacked = torch.stack(out.hidden_states, dim=0)
        if stacked.shape[0] != self.layer_weights.numel():
            raise RuntimeError(
                f"WavLM returned {stacked.shape[0]} hidden states but "
                f"layer_weights has {self.layer_weights.numel()}. Rebuild the "
                "model so the probe in __init__ runs again.")
        w = F.softmax(self.layer_weights.to(stacked.dtype), dim=0)
        return (stacked * w.view(-1, 1, 1, 1)).sum(dim=0)


# =====================================================================
# 2. TVAMSP — the paper's contribution
# =====================================================================

class VectorArchiveMapping(nn.Module):
    """The core mechanism of the paper.

    A learnable Library of shape (G, l2, D) holds canonical patterns of what
    information-rich speech looks like. Short, sparse frames query it and the
    retrieved evidence is ADDED to them (residual), never replacing them.

    Crucially this is NOT cross-attention: K and V come from a learned
    parameter, not from a second input sequence. That is why the reference is
    always complete even when only one second of audio arrived.

    Defaults follow the paper: G=4 archives, l2=149 vectors
    (149 frames = 3 s at WavLM's 50 Hz frame rate, the duration at which the
    backbone is most stable).
    """

    def __init__(self, dim: int, n_archives: int = 4, archive_len: int = 149,
                 temperature: float | None = None):
        super().__init__()
        self.G = n_archives
        self.l2 = archive_len
        self.dim = dim
        self.tau = temperature if temperature is not None else math.sqrt(dim)

        # the Library: L in R^(G x l2 x D)
        self.library = nn.Parameter(torch.randn(n_archives, archive_len, dim) * 0.02)

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def retrieve(self, x: torch.Tensor) -> torch.Tensor:
        """What the archive ADDS to x: Eq. 4 without the residual term.

        Split out of forward() so the size of the addition can be scaled
        (turned down at test time, or by a learned gate) without touching
        the mechanism itself.
        """
        x = self.norm(x)

        q = self.q_proj(x)                                  # (B, T, D)
        k = self.k_proj(self.library).sum(dim=0)            # (l2, D)  -- summed over G
        v = self.v_proj(self.library).sum(dim=0)            # (l2, D)

        # attention of each frame against the archive
        attn = torch.matmul(q, k.transpose(0, 1)) / self.tau   # (B, T, l2)
        attn = F.softmax(attn, dim=-1)
        return torch.matmul(attn, v)                           # (B, T, D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, D)  ->  (B, T, D), enriched."""
        # residual: the archive only adds, it never deletes
        return self.retrieve(x) + x


class AttentiveStatsPooling(nn.Module):
    """Attention-weighted mean + standard deviation over time.

    The paper broadcasts an utterance-level summary back into every frame
    before the final pooling, so each frame carries both its own enriched
    detail and the global character of the utterance.
    """

    def __init__(self, dim: int, bottleneck: int = 128):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Conv1d(dim, bottleneck, kernel_size=1),
            nn.ReLU(),
            nn.BatchNorm1d(bottleneck),
            nn.Tanh(),
            nn.Conv1d(bottleneck, dim, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, D) -> (B, 2D)  [mean ; std]

        The statistics are computed in fp32 even under autocast. Squaring an
        activation above ~256 overflows fp16 (max 65504), and the resulting
        inf - inf makes the variance NaN. Short utterances produce the largest
        activations, so this would otherwise fail exactly where the paper's
        experiment matters most.
        """
        xt = x.transpose(1, 2)                      # (B, D, T)
        alpha = F.softmax(self.attention(xt), dim=2)

        xt32 = xt.float()
        a32 = alpha.float()
        mean = torch.sum(a32 * xt32, dim=2)
        # E[(x - mean)^2] rather than E[x^2] - mean^2: one fewer large
        # intermediate, and it cannot go negative through cancellation.
        centred = xt32 - mean.unsqueeze(-1)
        var = torch.sum(a32 * centred.pow(2), dim=2)
        std = var.clamp(min=1e-6).sqrt()
        return torch.cat([mean, std], dim=1).to(x.dtype)


class TVAMSP(nn.Module):
    """Transformer-based Vector Archive Mapping with Statistical Pooling.

    The purple box in the paper's Figure 1a: the whole of the contribution.
        Transformer layer -> Vector Archive Mapping -> ASP broadcast
    """

    def __init__(self, dim: int, n_heads: int = 8, n_archives: int = 4,
                 archive_len: int = 149, use_archive: bool = True,
                 gate: bool = False):
        super().__init__()
        if gate and not use_archive:
            raise ValueError("a gate scales the archive, so it needs use_archive=True")
        self.use_archive = use_archive   # False => ablation (paper's Table 4)

        # How strongly the archive is applied: O2 = O1 + scale * (what it adds).
        #   1.0           the paper (Eq. 4). The default; results are unchanged.
        #   0.0 .. 1.5    a dial, set by hand at test time (never trained)
        #   learned gate  `gate=True`: the scale is computed per clip, see below
        self.archive_scale = 1.0
        self.last_gate = None            # the gate values of the latest forward pass

        self.transformer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=n_heads, dim_feedforward=dim * 2,
            dropout=0.1, batch_first=True, norm_first=True,
        )
        # A model TRAINED without the archive must not carry one: building it
        # anyway would leave ~2.2M unused parameters in the count and in the
        # checkpoint, and the "without" system would not really be without.
        # (A model built WITH the archive can still bypass it at test time.)
        self.vam = (VectorArchiveMapping(dim, n_archives, archive_len)
                    if use_archive else None)
        # OUR ADDITION (not in the paper): a learned gate. It looks at the
        # clip's own statistics (mean and spread of the frame features) and
        # outputs one number in (0, 1) that scales what the archive adds.
        # Only 2*dim + 1 parameters. Starts near 0.5 (weights ~0, bias 0).
        self.gate_net = nn.Linear(dim * 2, 1) if gate else None
        if self.gate_net is not None:
            nn.init.normal_(self.gate_net.weight, std=0.01)
            nn.init.zeros_(self.gate_net.bias)

        self.asp = AttentiveStatsPooling(dim)
        self.broadcast = nn.Linear(dim * 2, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, D) -> (B, T, D)"""
        # step 1 — temporal context (residual is inside TransformerEncoderLayer)
        o1 = self.transformer(x)

        # step 2 — the Vector Archive (skipped in the ablation)
        if self.use_archive and self.vam is None:
            raise RuntimeError("This TVAMSP was built with use_archive=False, "
                               "so it has no archive to switch on.")
        if not self.use_archive:
            o2 = o1
        else:
            added = self.vam.retrieve(o1)                       # (B, T, D)
            if self.gate_net is not None:
                # statistics in fp32, for the same overflow reason as in ASP
                o1f = o1.float()
                stats = torch.cat([o1f.mean(dim=1),
                                   o1f.std(dim=1, unbiased=False)], dim=-1)
                g = torch.sigmoid(self.gate_net(stats).float())     # (B, 1)
                self.last_gate = g.detach()
                o2 = o1 + g.unsqueeze(1).to(added.dtype) * added
            else:
                # archive_scale == 1.0 is exactly the paper's Eq. 4
                o2 = o1 + self.archive_scale * added

        # step 3 — pool to an utterance summary, then broadcast it back per frame
        summary = self.broadcast(self.asp(o2))          # (B, D)
        return o2 + summary.unsqueeze(1)                # (B, T, D)


# =====================================================================
# 3. ECAPA-TDNN head  (standard; the paper claims no novelty here)
# =====================================================================

class SERes2Block(nn.Module):
    """Res2Net dilated block with squeeze-excitation, as used in ECAPA-TDNN."""

    def __init__(self, channels: int, kernel_size: int, dilation: int, scale: int = 8):
        super().__init__()
        assert channels % scale == 0
        self.scale = scale
        self.width = channels // scale

        self.conv1 = nn.Conv1d(channels, channels, kernel_size=1)
        self.bn1 = nn.BatchNorm1d(channels)
        self.convs = nn.ModuleList([
            nn.Conv1d(self.width, self.width, kernel_size,
                      dilation=dilation, padding=dilation * (kernel_size - 1) // 2)
            for _ in range(scale - 1)
        ])
        self.bns = nn.ModuleList([nn.BatchNorm1d(self.width) for _ in range(scale - 1)])
        self.conv3 = nn.Conv1d(channels, channels, kernel_size=1)
        self.bn3 = nn.BatchNorm1d(channels)

        self.se = nn.Sequential(
            nn.Conv1d(channels, 128, kernel_size=1), nn.ReLU(),
            nn.Conv1d(128, channels, kernel_size=1), nn.Sigmoid(),
        )

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))

        chunks = torch.split(out, self.width, dim=1)
        pieces = []
        for i, chunk in enumerate(chunks):
            if i == 0:
                pieces.append(chunk)
            else:
                cur = chunk if i == 1 else chunk + pieces[-1]
                pieces.append(F.relu(self.bns[i - 1](self.convs[i - 1](cur))))
        out = torch.cat(pieces, dim=1)

        out = F.relu(self.bn3(self.conv3(out)))
        out = out * self.se(out.mean(dim=2, keepdim=True))
        return out + residual


class ECAPA_TDNN(nn.Module):
    """Produces the final 192-d speaker embedding."""

    def __init__(self, in_dim: int, channels: int = 512, emb_dim: int = 192):
        super().__init__()
        self.conv1 = nn.Conv1d(in_dim, channels, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(channels)

        self.block1 = SERes2Block(channels, 3, dilation=2)
        self.block2 = SERes2Block(channels, 3, dilation=3)
        self.block3 = SERes2Block(channels, 3, dilation=4)

        self.mfa = nn.Conv1d(channels * 3, 1536, kernel_size=1)
        self.asp = AttentiveStatsPooling(1536)
        self.bn_pool = nn.BatchNorm1d(3072)
        self.fc = nn.Linear(3072, emb_dim)
        self.bn_emb = nn.BatchNorm1d(emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, D) -> (B, 192)"""
        x = x.transpose(1, 2)                       # (B, D, T)
        x = F.relu(self.bn1(self.conv1(x)))

        x1 = self.block1(x)
        x2 = self.block2(x1)
        x3 = self.block3(x2)

        x = F.relu(self.mfa(torch.cat([x1, x2, x3], dim=1)))
        x = self.asp(x.transpose(1, 2))             # ASP expects (B, T, D)
        x = self.bn_pool(x)
        return self.bn_emb(self.fc(x))


# =====================================================================
# 4. Full model
# =====================================================================

class VAMECAPA(nn.Module):
    """WavLM (frozen) -> TVAMSP -> ECAPA-TDNN -> 192-d embedding."""

    def __init__(self, n_archives: int = 4, archive_len: int = 149,
                 emb_dim: int = 192, use_archive: bool = True,
                 gate: bool = False,
                 wavlm_name: str = "microsoft/wavlm-base-plus"):
        super().__init__()
        self.frontend = WavLMFrontend(wavlm_name)
        d = self.frontend.out_dim
        self.tvamsp = TVAMSP(d, n_archives=n_archives, archive_len=archive_len,
                             use_archive=use_archive, gate=gate)
        self.encoder = ECAPA_TDNN(d, emb_dim=emb_dim)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        feats = self.frontend(wav)        # (B, T, 768)
        enriched = self.tvamsp(feats)     # (B, T, 768)
        return self.encoder(enriched)     # (B, 192)


# =====================================================================
# 5. AAM-Softmax loss  (the paper's classification objective)
# =====================================================================

class AAMSoftmax(nn.Module):
    """Additive Angular Margin softmax (ArcFace), as used in the paper."""

    def __init__(self, emb_dim: int, n_classes: int, margin: float = 0.2,
                 scale: float = 30.0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_classes, emb_dim) * 0.01)
        nn.init.xavier_normal_(self.weight)
        self.margin = margin
        self.scale = scale
        self.ce = nn.CrossEntropyLoss()
        # cos(t + m) = cos t cos m - sin t sin m, precomputed
        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        # Beyond theta = pi - m, cos(theta + m) starts increasing again, which
        # would reward a worse angle. Past that point fall back to a linear
        # penalty (the standard ArcFace "easy_margin=False" branch).
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def forward(self, emb: torch.Tensor, labels: torch.Tensor):
        """Stable AAM-Softmax.

        Computed in fp32 and WITHOUT acos: d/dx acos(x) = -1/sqrt(1-x^2),
        which explodes near |x| = 1 (~2236 at the usual clamp). Under an
        fp16 GradScaler that intermediate overflows and drives every weight
        to NaN. The trig identity below is mathematically identical and has
        a bounded gradient everywhere.
        """
        emb = emb.float()
        w = self.weight.float()
        cosine = F.linear(F.normalize(emb), F.normalize(w)).clamp(-1.0, 1.0)
        sine = (1.0 - cosine.pow(2)).clamp(min=1e-9).sqrt()
        phi = cosine * self.cos_m - sine * self.sin_m          # cos(theta + m)
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        one_hot = torch.zeros_like(cosine).scatter_(1, labels.view(-1, 1), 1.0)
        logits = self.scale * (one_hot * phi + (1.0 - one_hot) * cosine)
        return self.ce(logits, labels), logits


# =====================================================================
# 6. EER
# =====================================================================

def compute_eer(scores, labels):
    """Equal Error Rate: the point where false-accept == false-reject.

    scores: similarity (higher = more likely same speaker)
    labels: 1 = same speaker, 0 = different
    """
    from sklearn.metrics import roc_curve
    import numpy as np

    fpr, tpr, thresholds = roc_curve(labels, scores)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fnr - fpr))
    eer = (fpr[idx] + fnr[idx]) / 2
    return float(eer), float(thresholds[idx])


def compute_min_dcf(scores, labels, p_target=0.05, c_miss=1.0, c_fa=1.0):
    """Minimum Detection Cost Function, as the paper also reports."""
    from sklearn.metrics import roc_curve
    import numpy as np

    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1 - tpr
    costs = c_miss * fnr * p_target + c_fa * fpr * (1 - p_target)
    c_def = min(c_miss * p_target, c_fa * (1 - p_target))
    return float(np.min(costs) / c_def)
