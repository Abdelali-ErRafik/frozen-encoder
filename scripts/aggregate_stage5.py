"""Stage 5: archive (off, on) x WavLM mode while training (train, eval), two seeds each.

    python scripts/aggregate_stage5.py                 (from the Implementation folder)

THE RULES ARE FIXED HERE, ON 2026-11-26, BEFORE ANY STAGE 5 RESULT EXISTS. All comparisons are paired
(same 8,000 trials, the same 1,000 bootstrap resamples for every model); "significant" = the 95 % interval
of the difference excludes zero.

  Q1  Does the eval-mode gain repeat?    run A minus the seed-4321 control, at 1 s
        REPEATS     at least 0.5 points better and significant
        FAILS       otherwise (then Q2-Q4 are reported but must not be written up as a finding)

  Q2  Does the archive help with WavLM in eval mode?   per seed: (archive on) minus (archive off), eval mode
        HELPS       better at 1 s and significant, for BOTH seeds
        HURTS       significantly worse at the same length for BOTH seeds
        NO CLEAR EFFECT   anything else

  Q3  The same question with WavLM in train mode (the old setting), same three outcomes.

  Q4  Does the WavLM mode change the archive's effect?  per seed, at 1 s:
        (archive effect in eval mode) minus (archive effect in train mode), a paired double difference
        YES         significant, with the same sign, for BOTH seeds
        NO          anything else

Cells and where they come from:
    off / train / 1234   results/stage2/results_mixed_novam.json
    off / train / 4321   results/stage3/results_mixed_novam_seed4321.json
    on  / train / 1234   results/stage2/results_mixed_vam.json
    off / eval  / 1234   results/team/results_mixed_novam_wavlmeval.json
    off / eval  / 4321   results/stage5/results_mixed_novam_wavlmeval_seed4321.json   run A
    on  / train / 4321   results/stage5/results_mixed_vam_seed4321.json               run B
    on  / eval  / 1234   results/stage5/results_mixed_vam_wavlmeval.json              run C
    on  / eval  / 4321   results/stage5/results_mixed_vam_wavlmeval_seed4321.json     run D
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aggregate_grid import eer_fast  # noqa: E402  (the one EER definition)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DURS = ("1.0", "2.0", "3.0")
SEEDS = (1234, 4321)
CELLS = {
    ("off", "train", 1234): "results/stage2/results_mixed_novam.json",
    ("off", "train", 4321): "results/stage3/results_mixed_novam_seed4321.json",
    ("on", "train", 1234): "results/stage2/results_mixed_vam.json",
    ("off", "eval", 1234): "results/team/results_mixed_novam_wavlmeval.json",
    ("off", "eval", 4321): "results/stage5/results_mixed_novam_wavlmeval_seed4321.json",
    ("on", "train", 4321): "results/stage5/results_mixed_vam_seed4321.json",
    ("on", "eval", 1234): "results/stage5/results_mixed_vam_wavlmeval.json",
    ("on", "eval", 4321): "results/stage5/results_mixed_vam_wavlmeval_seed4321.json",
}
RUN_OF = {("off", "eval", 4321): "A", ("on", "train", 4321): "B", ("on", "eval", 1234): "C", ("on", "eval", 4321): "D"}


def load():
    found = {}
    for cell, rel in CELLS.items():
        p = os.path.join(ROOT, rel)
        if os.path.exists(p):
            found[cell] = json.load(open(p, encoding="utf-8"))
    return found


def check(found):
    """Refuse files from another exam or whose settings do not match their cell."""
    bad = []
    ref = found.get(("off", "train", 1234))
    for (arch, mode, seed), d in found.items():
        cfg = d.get("config", {})
        name = f"{arch}/{mode}/{seed}"
        if (d.get("split_hash"), d.get("trials_hash")) != ("5d7e7a109892", "d3cf7dfe856e"):
            bad.append(f"{name}: different exam")
        if ref is not None and d["labels"] != ref["labels"]:
            bad.append(f"{name}: different trial order")
        if bool(cfg.get("use_archive", d.get("use_archive"))) != (arch == "on"):
            bad.append(f"{name}: archive setting does not match")
        if bool(cfg.get("wavlm_eval", d.get("wavlm_eval", False))) != (mode == "eval"):
            bad.append(f"{name}: WavLM mode does not match")
        if int(cfg.get("train_seed", d.get("train_seed", 1234))) != seed:
            bad.append(f"{name}: seed does not match")
        if d.get("epochs") != 12 or d.get("skipped_batches", 0) != 0 or cfg.get("train_seconds", "mixed") != "mixed":
            bad.append(f"{name}: not the 12-epoch mixed-length recipe, or skipped batches")
    if bad:
        sys.exit("Refusing to aggregate:\n  - " + "\n  - ".join(bad))


def bootstrap(found, n_boot):
    lab = np.asarray(next(iter(found.values()))["labels"])
    rng = np.random.default_rng(0)
    idx = [i for i in (rng.integers(0, len(lab), len(lab)) for _ in range(n_boot)) if lab[i].min() != lab[i].max()]
    return {(c, te): np.array([eer_fast(np.asarray(d["scores"][te])[i], lab[i]) for i in idx])
            for c, d in found.items() for te in DURS}


def eer(found, c, te):
    return found[c]["eer"][te]["eer"]


def diff(found, boots, a, b, te):
    d = boots[a, te] - boots[b, te]
    lo, hi = np.percentile(d, [2.5, 97.5])
    return eer(found, a, te) - eer(found, b, te), lo, hi


def fmt(t):
    pt, lo, hi = t
    return f"{pt:+.2f}{'*' if hi < 0 or lo > 0 else ''} [{lo:+.2f}, {hi:+.2f}]"


def archive_question(found, boots, mode):
    rows, per_seed = [], {}
    for s in SEEDS:
        on, off = ("on", mode, s), ("off", mode, s)
        if on in found and off in found:
            per_seed[s] = {te: diff(found, boots, on, off, te) for te in DURS}
            rows.append(f"| seed {s} | " + " | ".join(fmt(per_seed[s][te]) for te in DURS) + " |")
        else:
            rows.append(f"| seed {s} | PENDING | PENDING | PENDING |")
    if len(per_seed) < 2:
        return rows, "PENDING"
    helps = all(per_seed[s]["1.0"][0] < 0 and per_seed[s]["1.0"][2] < 0 for s in SEEDS)
    hurts = any(all(per_seed[s][te][1] > 0 for s in SEEDS) for te in DURS)
    return rows, "HELPS" if helps else ("HURTS" if hurts else "NO CLEAR EFFECT")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()
    found = load()
    check(found)
    boots = bootstrap(found, args.boot)
    out = ["# Stage 5: archive x WavLM mode x seed", "",
           f"{len(found)} of 8 cells present. Fingerprints: split `5d7e7a109892`, trials `d3cf7dfe856e`. "
           "`*` = 95 % interval of the difference excludes zero.", "",
           "### Every cell (EER %, 1 s / 2 s / 3 s)", "", "| archive | WavLM mode | seed | 1 s | 2 s | 3 s | source |",
           "|---|---|---|---:|---:|---:|---|"]
    for c in CELLS:
        vals = " | ".join(f"{eer(found, c, te):.2f}" for te in DURS) if c in found else "PENDING | PENDING | PENDING"
        out.append(f"| {c[0]} | {c[1]} | {c[2]} | {vals} | {'run ' + RUN_OF[c] if c in RUN_OF else 'earlier'} |")
    # Q1
    a, ctrl = ("off", "eval", 4321), ("off", "train", 4321)
    out += ["", "### Q1: does the eval-mode gain repeat? (run A minus the seed-4321 control)", ""]
    if a in found:
        q1 = {te: diff(found, boots, a, ctrl, te) for te in DURS}
        out += ["| 1 s | 2 s | 3 s |", "|---:|---:|---:|", "| " + " | ".join(fmt(q1[te]) for te in DURS) + " |"]
        v1 = "REPEATS" if q1["1.0"][0] <= -0.5 and q1["1.0"][2] < 0 else "FAILS"
    else:
        v1 = "PENDING"
    out.append(f"\n**Q1: {v1}**")
    # mode effect, every pair available
    out += ["", "### WavLM eval mode minus train mode, same archive and seed", "", "| archive | seed | 1 s | 2 s | 3 s |",
            "|---|---|---:|---:|---:|"]
    for arch in ("off", "on"):
        for s in SEEDS:
            e, t = (arch, "eval", s), (arch, "train", s)
            row = " | ".join(fmt(diff(found, boots, e, t, te)) for te in DURS) if e in found and t in found \
                else "PENDING | PENDING | PENDING"
            out.append(f"| {arch} | {s} | {row} |")
    # Q2, Q3
    verdicts = {"Q1": v1}
    for q, mode in (("Q2", "eval"), ("Q3", "train")):
        rows, v = archive_question(found, boots, mode)
        verdicts[q] = v
        out += ["", f"### {q}: archive on minus off, WavLM in {mode} mode", "", "| | 1 s | 2 s | 3 s |",
                "|---|---:|---:|---:|", *rows, f"\n**{q}: {v}**"]
    # Q4
    out += ["", "### Q4: archive effect in eval mode minus archive effect in train mode, at 1 s", "",
            "| seed | double difference |", "|---|---:|"]
    q4 = {}
    for s in SEEDS:
        need = [(x, m, s) for x in ("on", "off") for m in ("eval", "train")]
        if all(c in found for c in need):
            b = boots
            dd = (b[("on", "eval", s), "1.0"] - b[("off", "eval", s), "1.0"]) - \
                 (b[("on", "train", s), "1.0"] - b[("off", "train", s), "1.0"])
            pt = (eer(found, ("on", "eval", s), "1.0") - eer(found, ("off", "eval", s), "1.0")) - \
                 (eer(found, ("on", "train", s), "1.0") - eer(found, ("off", "train", s), "1.0"))
            lo, hi = np.percentile(dd, [2.5, 97.5])
            q4[s] = (pt, lo, hi)
            out.append(f"| {s} | {fmt(q4[s])} |")
        else:
            out.append(f"| {s} | PENDING |")
    if len(q4) < 2:
        v4 = "PENDING"
    else:
        sig = [hi < 0 or lo > 0 for _, lo, hi in q4.values()]
        same = len({np.sign(pt) for pt, _, _ in q4.values()}) == 1
        v4 = "YES" if all(sig) and same else "NO"
    verdicts["Q4"] = v4
    out += [f"\n**Q4: {v4}**", "", "### Verdicts (rules fixed in this script's docstring before any Stage 5 result)", "",
            *[f"- **{k}: {v}**" for k, v in verdicts.items()], ""]
    if v1 == "FAILS":
        out.append("Q1 FAILED: the eval-mode gain did not repeat, so Q2 to Q4 must not be written up as findings.")
    text = "\n".join(out)
    print(text)
    od = os.path.join(ROOT, "results", "stage5")
    os.makedirs(od, exist_ok=True)
    open(os.path.join(od, "STAGE5_RESULTS.md"), "w", encoding="utf-8").write(text + "\n")
    json.dump(verdicts, open(os.path.join(od, "stage5_summary.json"), "w"), indent=1)
    print(f"\nwrote STAGE5_RESULTS.md and stage5_summary.json in {od}")


if __name__ == "__main__":
    main()
