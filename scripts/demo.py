"""
VAM-ECAPA — speaker verification demo.

Loads the trained checkpoint and answers one question about two recordings:
are they the same person?

    python scripts/demo.py a.wav b.wav          (from the Implementation folder)
    python scripts/demo.py a.wav b.wav --seconds 1      # short-audio case
    python scripts/demo.py a.wav b.wav --no-archive     # the ablation, live

The threshold comes from the EER operating point measured on the 40 held-out
LibriSpeech test speakers (results.json). It is a real decision boundary from
the evaluation, not a number chosen to make the demo look good.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent.parent      # the Implementation folder
DEFAULT_CKPT = HERE / "results" / "first_run" / "vam_ecapa_last.pt"
SR = 16000

# Cosine-similarity threshold per test duration. Measured at the EER point
# during evaluation: below this, the system calls "different speaker".
# Scores are cosine similarities of L2-normalised 192-d embeddings, in [-1, 1].
THRESHOLDS = {3.0: 0.45, 2.0: 0.45, 1.0: 0.40}


def load_audio(path, seconds):
    """Read a file, make it mono 16 kHz, and take `seconds` from the centre."""
    try:
        import soundfile as sf
    except ImportError:
        sys.exit("Missing dependency. Run:  pip install soundfile")

    try:
        wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception as exc:                       # unreadable / not audio
        sys.exit(f"Could not read {path}: {exc}")

    wav = wav.mean(axis=1)                         # stereo -> mono

    if sr != SR:
        # The model was trained on 16 kHz; anything else must be resampled or
        # the frame rate -- and therefore every learned timing -- is wrong.
        import torchaudio
        wav = torchaudio.functional.resample(
            torch.from_numpy(wav), sr, SR).numpy()

    want = int(seconds * SR)
    if len(wav) < want:
        wav = np.pad(wav, (0, want - len(wav)))    # pad short clips with silence
    start = (len(wav) - want) // 2                 # centre crop, as in evaluation
    return wav[start:start + want]


def embed(model, wav, device):
    with torch.no_grad():
        e = model(torch.from_numpy(wav).unsqueeze(0).to(device))
    return torch.nn.functional.normalize(e.float(), dim=1).cpu()


def main():
    ap = argparse.ArgumentParser(
        description="Verify whether two recordings are the same speaker.")
    ap.add_argument("file_a", help="first audio file (wav/flac/mp3)")
    ap.add_argument("file_b", help="second audio file")
    ap.add_argument("--seconds", type=float, default=3.0,
                    choices=[1.0, 2.0, 3.0],
                    help="audio length to compare (default 3.0)")
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT),
                    help="path to vam_ecapa_last.pt")
    ap.add_argument("--no-archive", action="store_true",
                    help="bypass the Vector Archive (the paper's ablation)")
    args = ap.parse_args()

    for p in (args.file_a, args.file_b):
        if not Path(p).exists():
            sys.exit(f"File not found: {p}")

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        sys.exit(f"Checkpoint not found: {ckpt_path}\n"
                 f"Download vam_ecapa_last.pt from Kaggle into results/first_run/.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    print("loading model (first run downloads WavLM, ~378 MB)...")

    sys.path.insert(0, str(HERE / "src"))
    from vam_ecapa_impl import VAMECAPA
    model =VAMECAPA(n_archives=4, archive_len=149, emb_dim=192).to(device)

    ck = torch.load(ckpt_path, map_location=device, weights_only=False)

    # strict=False because the checkpoint also carries the frozen WavLM
    # weights, which from_pretrained() has already loaded identically. What
    # must match is everything we actually trained; we check that below
    # rather than trusting the flag.
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    trained_missing = [k for k in missing if not k.startswith("frontend.wavlm.")]
    if trained_missing:
        sys.exit("Checkpoint does not match the model. Missing trained "
                 f"weights: {trained_missing[:5]}")
    model.eval()

    if args.no_archive:
        model.tvamsp.use_archive = False

    print(f"loaded: epoch {ck['epoch']}, "
          f"{len(ck['history'])} epochs trained"
          f"{'  [archive BYPASSED]' if args.no_archive else ''}")

    a = embed(model, load_audio(args.file_a, args.seconds), device)
    b = embed(model, load_audio(args.file_b, args.seconds), device)
    score = float((a * b).sum())

    thr = THRESHOLDS[args.seconds]
    same = score >= thr

    print()
    print(f"  A         : {Path(args.file_a).name}")
    print(f"  B         : {Path(args.file_b).name}")
    print(f"  duration  : {args.seconds:.0f} s (centre crop)")
    print(f"  similarity: {score:+.4f}   (threshold {thr:.2f})")
    print()
    print(f"  ==> {'SAME speaker' if same else 'DIFFERENT speakers'}")

    # How far past the boundary -- a score sitting on the threshold is a
    # coin flip, and saying so is more honest than a bare verdict.
    margin = abs(score - thr)
    confidence = "clear" if margin > 0.15 else "borderline" if margin > 0.05 else "uncertain"
    print(f"      ({confidence}, {margin:.3f} from the threshold)")

    if args.seconds == 1.0:
        print()
        print("  note: at 1 s the system's EER is 10.33% -- roughly 1 in 10")
        print("        decisions is wrong. That is the paper's point.")


if __name__ == "__main__":
    main()
