"""Integrity manifest of the raw result files: a SHA-256 for every `results_*.json` under results/.

    python scripts/make_manifest.py            write results/MANIFEST.sha256       (from the Implementation folder)
    python scripts/make_manifest.py --check    verify the files against it; exit code 1 on any difference

Why: every number in the paper comes from these files. The manifest lets anyone see that the files they hold are the files
the paper was built from, and, committed to git, it timestamps them. It covers only the RAW result files (what the training
notebooks wrote); the summaries and tables are regenerated from them by `scripts/reproduce_all.py`.
"""
import hashlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(ROOT, "results", "MANIFEST.sha256")


def files():
    out = []
    for dirpath, _, names in os.walk(os.path.join(ROOT, "results")):
        for n in names:
            if n.startswith("results_") and n.endswith(".json"):
                out.append(os.path.join(dirpath, n))
    return sorted(out, key=lambda p: os.path.relpath(p, ROOT).replace(os.sep, "/"))


def sha(path):
    """SHA-256 of the file with Windows line endings turned into LF first, so a Windows checkout (git autocrlf) and a Linux
    checkout of the same commit give the same hash. The result files are JSON with no raw carriage returns inside strings."""
    with open(path, "rb") as f:
        data = f.read().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def rel(path):
    return os.path.relpath(path, ROOT).replace(os.sep, "/")


def write():
    lines = [f"{sha(p)}  {rel(p)}" for p in files()]
    with open(MANIFEST, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {rel(MANIFEST)}: {len(lines)} files")


def check():
    if not os.path.exists(MANIFEST):
        print("no manifest: run `python scripts/make_manifest.py` first")
        return 1
    want = {}
    for ln in open(MANIFEST, encoding="utf-8").read().splitlines():
        if ln.strip():
            h, p = ln.split("  ", 1)
            want[p] = h
    have = {rel(p): p for p in files()}
    bad = [f"MISSING   {p}" for p in want if p not in have]
    bad += [f"NOT IN MANIFEST   {p}" for p in have if p not in want]
    bad += [f"CHANGED   {p}" for p in want if p in have and sha(have[p]) != want[p]]
    if bad:
        print("\n".join(bad))
        print(f"{len(bad)} difference(s) against {rel(MANIFEST)}")
        return 1
    print(f"all {len(want)} result files match {rel(MANIFEST)}")
    return 0


if __name__ == "__main__":
    if "--check" in sys.argv:
        sys.exit(check())
    write()
