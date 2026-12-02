"""Minimal reproduction of the frozen-encoder train/test mismatch (Section 3 of the paper, Section 1 of TOOLKIT_AUDIT.md).

    python docs/report/audit/repro_train_mode.py            (from the Implementation folder; CPU is enough)

It builds the wrapper pattern used by the audited toolkits: the encoder is put in eval mode ONCE in __init__, frozen
with requires_grad_(False), run under torch.no_grad(), and attached to the model that is later switched with
model.train(). Part A uses a tiny stand-in encoder; part B uses the real WavLM-Base+ (needs the Hugging Face cache; it is
skipped with a message otherwise). Part C applies the repair (an override of train()).

Expected: after model.train() the encoder reports training=True and gives DIFFERENT outputs on identical input, while its
parameters still report requires_grad=False; with the repair the outputs are IDENTICAL.
"""
import torch
import torch.nn as nn


def distinct(fn, n=5):
    """How many different outputs do n identical calls give?"""
    outs = [fn().detach().clone() for _ in range(n)]
    return len({o.numpy().tobytes() for o in outs})


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(16, 16), nn.Dropout(0.1), nn.Linear(16, 16))

    def forward(self, x):
        return self.net(x)


class Frontend(nn.Module):
    """The pattern: eval once in __init__, freeze weights only, no_grad in forward."""

    def __init__(self, encoder, call):
        super().__init__()
        self.encoder = encoder
        self.call = call
        self.encoder.eval()                              # (1) eval mode, once
        for p in self.encoder.parameters():              # (2) freeze = weights only
            p.requires_grad_(False)

    def forward(self, x):
        with torch.no_grad():                            # (3) gradients off, mode untouched
            return self.call(self.encoder, x)


class Model(nn.Module):
    def __init__(self, encoder, call, repaired=False):
        super().__init__()
        self.add_module("frontend", Frontend(encoder, call))   # (4) attached to the trained model
        self.head = nn.Linear(16 if isinstance(encoder, TinyEncoder) else 768, 4)
        self.repaired = repaired

    def train(self, mode=True):                          # the repair: keep the frozen encoder in eval mode
        super().train(mode)
        if self.repaired:
            self.frontend.encoder.eval()
        return self

    def forward(self, x):
        return self.head(self.frontend(x).mean(dim=-2))


def report(title, model, x, call_features):
    enc = model.frontend.encoder
    frozen = all(not p.requires_grad for p in enc.parameters())
    print(f"  {title:34s} encoder.training={enc.training!s:5}  params frozen={frozen!s:5}  "
          f"distinct outputs over 5 identical calls = {distinct(lambda: call_features(model, x))}")


def run(name, make_encoder, call, x):
    print(name)
    for repaired in (False, True):
        torch.manual_seed(0)
        m = Model(make_encoder(), call, repaired=repaired)
        features = lambda model, inp: model.frontend(inp)
        report(f"{'repaired' if repaired else 'pattern'}, after __init__", m, x, features)
        m.train()                                        # what every training loop does at the start of an epoch
        report(f"{'repaired' if repaired else 'pattern'}, after model.train()", m, x, features)


def main():
    torch.manual_seed(0)
    print("A. tiny stand-in encoder (Linear-Dropout-Linear)")
    run("", TinyEncoder, lambda enc, x: enc(x), torch.randn(1, 8, 16))

    print("\nB. real WavLM-Base+ (microsoft/wavlm-base-plus), 1 s of random audio")
    try:
        from transformers import WavLMModel
        load = lambda: WavLMModel.from_pretrained("microsoft/wavlm-base-plus", local_files_only=True)
        probe = load()
    except Exception as e:                               # no cache, no transformers: say so, do not fake it
        print(f"  skipped ({type(e).__name__}: {str(e)[:90]})")
        return
    cfg = probe.config
    print(f"  config: hidden_dropout={cfg.hidden_dropout} attention_dropout={cfg.attention_dropout} "
          f"layerdrop={cfg.layerdrop} mask_time_prob={cfg.mask_time_prob} apply_spec_augment={cfg.apply_spec_augment}")
    del probe
    x = torch.randn(1, 16000)
    run("", load, lambda enc, inp: enc(inp).last_hidden_state, x)


if __name__ == "__main__":
    main()
