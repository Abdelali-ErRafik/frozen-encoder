"""Check that the demo will run on this machine, before you need it to.

Runs seven checks and tells you exactly what to fix for any that fail.
Nothing here needs audio files or a GPU.

    python tests/test_demo_setup.py        (from the Implementation folder)
"""

import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                      # the Implementation folder
CKPT = ROOT / "results" / "first_run" / "vam_ecapa_last.pt"

results = []


def check(name):
    """Decorator: run a check, record pass/fail, never crash the script."""
    def wrap(fn):
        print(f"[ .. ] {name}", end="\r", flush=True)
        try:
            detail = fn()
            results.append((True, name, detail))
            print(f"[ OK ] {name:38s} {detail}".ljust(78))
        except Exception as exc:
            msg = str(exc).split("\n")[0][:70]
            results.append((False, name, msg))
            print(f"[FAIL] {name:38s} {msg}".ljust(78))
        return fn
    return wrap


print("=" * 72)
print("VAM-ECAPA demo - setup check")
print("=" * 72)
print()

# --------------------------------------------------------------------
@check("python version")
def _():
    v = sys.version_info
    if v < (3, 9):
        raise RuntimeError(f"need 3.9+, have {v.major}.{v.minor}")
    return f"{v.major}.{v.minor}.{v.micro}"


@check("torch")
def _():
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return f"{torch.__version__}  ({dev})"


@check("transformers")
def _():
    import transformers
    from transformers import WavLMModel          # noqa: F401
    return transformers.__version__


@check("soundfile")
def _():
    import soundfile
    return soundfile.__version__


@check("model code imports")
def _():
    sys.path.insert(0, str(ROOT / "src"))
    from vam_ecapa_impl import VAMECAPA          # noqa: F401
    return "src/vam_ecapa_impl.py"


@check("checkpoint file")
def _():
    if not CKPT.exists():
        raise FileNotFoundError("results/first_run/vam_ecapa_last.pt missing")
    mb = CKPT.stat().st_size / 1e6
    if mb < 400:
        raise RuntimeError(f"only {mb:.0f} MB - download incomplete?")
    return f"{mb:.0f} MB"


@check("checkpoint contents")
def _():
    import torch
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    for k in ("model", "loss_fn", "epoch", "history"):
        if k not in ck:
            raise KeyError(f"missing key: {k}")
    sd = ck["model"]
    nlw = sd["frontend.layer_weights"].shape[0]
    arch = tuple(sd["tvamsp.vam.library"].shape)
    if arch != (4, 149, 768):
        raise RuntimeError(f"archive shape {arch}, expected (4, 149, 768)")
    bad = [k for k, v in sd.items()
           if v.is_floating_point() and not torch.isfinite(v).all()]
    if bad:
        raise RuntimeError(f"non-finite weights in {len(bad)} tensors")
    globals()["_CKPT_LAYERS"] = nlw
    return f"epoch {ck['epoch']}, layer_weights={nlw}, no NaN"


# The one that actually matters: this transformers build must return the
# same number of WavLM hidden states the checkpoint was trained with, or
# the saved layer_weights vector will not fit.
@check("WavLM hidden-state count")
def _():
    import torch
    from transformers import WavLMModel
    m = WavLMModel.from_pretrained("microsoft/wavlm-base-plus")
    m.eval()
    with torch.no_grad():
        out = m(torch.zeros(1, 16000), output_hidden_states=True)
    n = len(out.hidden_states)
    want = globals().get("_CKPT_LAYERS")
    globals()["_LOCAL_LAYERS"] = n
    if want is not None and n != want:
        raise RuntimeError(f"this build returns {n}, checkpoint has {want}")
    return f"{n} states, matches checkpoint"


# --------------------------------------------------------------------
print()
failed = [r for r in results if not r[0]]

if not failed:
    print("=" * 72)
    print("All checks passed. The demo will run.")
    print("=" * 72)
    print()
    print("Next: you need two audio files. Then:")
    print("  python scripts/demo.py clip1.wav clip2.wav")
    print("  python scripts/demo.py clip1.wav clip2.wav --seconds 1")
    print("  python scripts/demo.py clip1.wav clip2.wav --no-archive")
    sys.exit(0)

print("=" * 72)
print(f"{len(failed)} check(s) failed. How to fix:")
print("=" * 72)
print()

for ok, name, detail in failed:
    if name in ("transformers", "soundfile"):
        print(f"  {name}: pip install transformers soundfile")
    elif name == "torch":
        print("  torch: pip install torch")
    elif name == "model code imports":
        print("  Expected src/vam_ecapa_impl.py inside the Implementation")
        print("  folder (one level above tests/).")
    elif name == "checkpoint file":
        print("  Download vam_ecapa_last.pt from your Kaggle notebook's")
        print("  Output panel into Implementation/results/first_run/")
    elif name == "checkpoint contents":
        print(f"  The checkpoint looks damaged ({detail}).")
        print("  Re-download it from Kaggle.")
    elif name == "WavLM hidden-state count":
        a = globals().get("_LOCAL_LAYERS")
        b = globals().get("_CKPT_LAYERS")
        print(f"  Version mismatch: this transformers returns {a} hidden")
        print(f"  states, but the model was trained where it returned {b}.")
        print("  The saved layer_weights vector will not fit.")
        print()
        print("  Fix:  pip install \"transformers==4.46.3\"")
        print("  (or re-run evaluation on Kaggle instead of locally)")
    else:
        print(f"  {name}: {detail}")
    print()

sys.exit(1)
