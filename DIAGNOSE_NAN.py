# ==================================================================
# PASTE THIS AS A NEW CELL after the model cell, then run it.
# It walks the model layer by layer and reports the FIRST place a
# NaN or inf appears, under the exact autocast settings used in
# evaluation. Takes a few seconds; changes nothing.
# ==================================================================
import torch
import numpy as np
import soundfile as sf

print("AMP =", AMP, "| DEVICE =", DEVICE)
print("checkpoint epoch:", history[-1]['epoch'] if 'history' in dir() and history else "?")
print()

# --- 0. are the trained WEIGHTS themselves finite? --------------------
bad_params = [(n, tuple(p.shape)) for n, p in model.named_parameters()
              if not torch.isfinite(p).all()]
bad_bufs = [(n, tuple(b.shape)) for n, b in model.named_buffers()
            if b.dtype.is_floating_point and not torch.isfinite(b).all()]
print("=== 0. weights / buffers ===")
print("  non-finite parameters:", len(bad_params))
for n, s in bad_params[:10]:
    print("     ", n, s)
print("  non-finite buffers   :", len(bad_bufs))
for n, s in bad_bufs[:10]:
    print("     ", n, s)
if bad_params or bad_bufs:
    print("\n  >>> The CHECKPOINT is corrupted: training diverged to NaN.")
    print("  >>> No inference fix can repair this -- the model must be retrained.")

# --- 1. walk the forward pass -----------------------------------------
path = trials[0][0]
wav, sr = sf.read(path, dtype='float32')
want = int(1.0 * SR)                      # 1 s: the worst case
if len(wav) < want:
    wav = np.pad(wav, (0, want - len(wav)))
start = (len(wav) - want) // 2
wav = wav[start:start + want]
t = torch.from_numpy(wav).unsqueeze(0).to(DEVICE)

model.eval()


def report(name, x):
    x = x.float()
    nan = torch.isnan(x).any().item()
    inf = torch.isinf(x).any().item()
    finite = x[torch.isfinite(x)]
    mx = finite.abs().max().item() if finite.numel() else float('nan')
    flag = "  <-- FIRST BAD" if (nan or inf) else ""
    print(f"  {name:<34} absmax {mx:12.3f}  NaN={str(nan):<5} inf={str(inf):<5}{flag}")
    return nan or inf


print("\n=== 1. forward pass, 1 s input, autocast as in evaluation ===")
with torch.no_grad(), torch.autocast(DEVICE, dtype=torch.float16, enabled=AMP):
    raw = model.frontend.wavlm(t, output_hidden_states=True)
    hs = torch.stack(raw.hidden_states, dim=0)
    if report("wavlm hidden_states (stacked)", hs):
        print("\n  >>> WavLM itself is producing NaN -- check the audio input.")
    w = torch.softmax(model.frontend.layer_weights.float(), dim=0)
    report("layer_weights (softmax)", w)
    feats = model.frontend(t)
    report("frontend output", feats)

    o1 = model.tvamsp.transformer(feats)
    report("tvamsp.transformer", o1)
    o2 = model.tvamsp.vam(o1)
    report("tvamsp.vam (archive)", o2)
    report("  vam.library (param)", model.tvamsp.vam.library)
    o3 = model.tvamsp(feats)
    report("tvamsp full (with ASP)", o3)

    x = o3.transpose(1, 2)
    x = torch.nn.functional.relu(model.encoder.bn1(model.encoder.conv1(x)))
    report("encoder.bn1+conv1", x)
    x1 = model.encoder.block1(x); report("encoder.block1", x1)
    x2 = model.encoder.block2(x1); report("encoder.block2", x2)
    x3 = model.encoder.block3(x2); report("encoder.block3", x3)
    mfa = torch.nn.functional.relu(
        model.encoder.mfa(torch.cat([x1, x2, x3], dim=1)))
    report("encoder.mfa", mfa)
    pooled = model.encoder.asp(mfa.transpose(1, 2))
    report("encoder.asp", pooled)
    bnp = model.encoder.bn_pool(pooled)
    report("encoder.bn_pool", bnp)
    emb = model.encoder.bn_emb(model.encoder.fc(bnp))
    report("encoder.fc+bn_emb (final)", emb)

# --- 2. same input without autocast ----------------------------------
print("\n=== 2. identical input in pure fp32 (autocast OFF) ===")
with torch.no_grad():
    emb32 = model(t)
nan32 = report("final embedding (fp32)", emb32)

print()
if nan32:
    print(">>> NaN in fp32 too: the problem is the WEIGHTS, not precision.")
    print(">>> Training diverged. Retraining with a lower LR is the fix.")
else:
    print(">>> fp32 is clean, fp16 is not: pure precision issue.")
    print(">>> Fix: set AMP = False and re-run evaluation.")
