"""Fetch four short clips from LibriSpeech dev-clean for the demo.

Two speakers, two clips each, so both demo cases can be shown:
    same speaker      -> p1a.wav vs p1b.wav
    different speakers -> p1a.wav vs p2a.wav

These come from dev-clean, which was never used for training, so the demo
is an honest test rather than a replay of memorised data.

    python scripts/get_demo_audio.py       (from the Implementation folder)
"""

import sys
import tarfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent      # the Implementation folder
OUT = HERE / "demo_audio"
URL = "https://www.openslr.org/resources/12/dev-clean.tar.gz"   # 337 MB


def main():
    OUT.mkdir(exist_ok=True)
    tgz = OUT / "dev-clean.tar.gz"

    if not tgz.exists():
        print(f"downloading dev-clean (337 MB) from openslr.org ...")
        print("this takes a few minutes on a normal connection")

        def hook(blocks, bs, total):
            if total > 0:
                pct = min(100, blocks * bs * 100 // total)
                mb = blocks * bs / 1e6
                print(f"\r  {pct:3d}%  {mb:6.1f} MB", end="", flush=True)

        try:
            urllib.request.urlretrieve(URL, tgz, reporthook=hook)
            print()
        except Exception as exc:
            sys.exit(f"\ndownload failed: {exc}\n"
                     f"You can instead record two clips yourself with the "
                     f"Windows Voice Recorder app.")
    else:
        print("archive already downloaded")

    # Pull a few .flac files out without unpacking the whole 337 MB archive.
    print("extracting a few clips ...")
    picked = {}
    with tarfile.open(tgz) as tf:
        for m in tf:
            if not m.name.endswith(".flac"):
                continue
            # LibriSpeech/dev-clean/<speaker>/<chapter>/<file>.flac
            parts = Path(m.name).parts
            if len(parts) < 4:
                continue
            spk = parts[2]
            picked.setdefault(spk, [])
            if len(picked[spk]) < 2:
                picked[spk].append(m)
            if len(picked) >= 2 and all(len(v) >= 2 for v in picked.values()):
                break

        speakers = [s for s, v in picked.items() if len(v) >= 2][:2]
        if len(speakers) < 2:
            sys.exit("could not find two speakers in the archive")

        names = {}
        for i, spk in enumerate(speakers, start=1):
            for j, m in enumerate(picked[spk][:2]):
                tag = f"p{i}{'ab'[j]}"
                src = tf.extractfile(m)
                dst = OUT / f"{tag}.flac"
                dst.write_bytes(src.read())
                names[tag] = (spk, dst)

    print()
    print("ready:")
    for tag, (spk, path) in sorted(names.items()):
        print(f"  {path.name:10s}  speaker {spk}")
    print()
    print("Try these:")
    print(f"  python scripts/demo.py demo_audio/p1a.flac demo_audio/p1b.flac")
    print(f"      -> expect SAME speaker")
    print(f"  python scripts/demo.py demo_audio/p1a.flac demo_audio/p2a.flac")
    print(f"      -> expect DIFFERENT speakers")
    print(f"  python scripts/demo.py demo_audio/p1a.flac demo_audio/p2a.flac --seconds 1")
    print(f"      -> the short-audio case, less confident")


if __name__ == "__main__":
    main()
