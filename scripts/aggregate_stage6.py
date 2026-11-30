"""Stage 6: feature completion with a fair baseline, and which part of WavLM's train mode hurts 1-s clips.

    python scripts/aggregate_stage6.py                 (from the Implementation folder)

THE RULES ARE FIXED HERE, ON 2026-11-27, BEFORE ANY STAGE 6 RESULT EXISTS. All comparisons are paired (same 8,000
trials, the same 1,000 bootstrap resamples); "significant" = the 95 % interval of the difference excludes zero.

  R1  Feature completion, baseline trained with WavLM in eval mode (run 1). At 1 s: completion minus ITS OWN baseline.
        SURVIVES     at least 0.5 points better AND significant  -> method candidate: next a second seed and a plain
                     same-size (non-conditional) module as a control
        SMALLER      significant but less than 0.5 points better -> the earlier gain was mostly the WavLM mode
        GONE         not significant, or worse                    -> the earlier gain was the WavLM mode
      Also reported, no verdict: the same difference in the old run (train-mode baseline, 7.625 -> 5.925), and the
      eval-mode baseline against the old train-mode baseline (what the fix alone does in Mohamed's recipe).

  R2  Which part of train mode hurts? (runs 2-4, one seed, archive off, seed 1234). For each part, at 1 s:
        vs OFF = (only this part on) minus (all off, 6.05),  vs ON = (only this part on) minus (all on, 7.85)
        MAIN CAUSE   vs OFF at least 0.5 worse and significant, AND vs ON not significant
        PART CAUSE   vs OFF significant (worse), AND vs ON significantly better
        NOT A CAUSE  vs OFF not significant
        (anything else: UNCLEAR)
      share of the gap = (only this part - all off) / (all on - all off), point estimates, reported for reading only.
      One seed: the seed gap we measured is 0.2 to 0.6 points, so a share is a pointer, not a measurement.

Files:
    results/stage6/results_frozen_direct_completion_short_1s_wavlmeval.json   run 1 (Mohamed)
    results/stage6/reference/results_frozen_direct_completion_short_1s.json  the earlier train-mode-baseline run
    results/stage6/results_mixed_novam_only{dropout,layerdrop,mask}.json     runs 2-4
    results/stage2/results_mixed_novam.json                                   all on  (7.85)
    results/team/results_mixed_novam_wavlmeval.json                           all off (6.05)
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aggregate_grid import eer_fast  # noqa: E402  (the one EER definition)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAM = ("5d7e7a109892", "d3cf7dfe856e")
DURS = ("1.0", "2.0", "3.0")
NEW_COMP = "results/stage6/results_frozen_direct_completion_short_1s_wavlmeval.json"
OLD_COMP = "results/stage6/reference/results_frozen_direct_completion_short_1s.json"
ALL_ON = "results/stage2/results_mixed_novam.json"
ALL_OFF = "results/team/results_mixed_novam_wavlmeval.json"
PARTS = ("dropout", "layerdrop", "mask")
ABL = {p: f"results/stage6/results_mixed_novam_only{p}.json" for p in PARTS}


def load(rel):
    p = os.path.join(ROOT, rel)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


class Boot:
    """Paired bootstrap on one label vector; the same resamples for every score vector."""

    def __init__(self, labels, n=1000):
        self.lab = np.asarray(labels)
        rng = np.random.default_rng(0)
        self.idx = [i for i in (rng.integers(0, len(self.lab), len(self.lab)) for _ in range(n))
                    if self.lab[i].min() != self.lab[i].max()]
        self.cache = {}

    def eers(self, key, scores):
        if key not in self.cache:
            s = np.asarray(scores)
            self.cache[key] = np.array([eer_fast(s[i], self.lab[i]) for i in self.idx])
        return self.cache[key]

    def diff(self, a, b):
        """a, b = (key, scores, point EER). Returns (point difference, low, high)."""
        d = self.eers(a[0], a[1]) - self.eers(b[0], b[1])
        lo, hi = np.percentile(d, [2.5, 97.5])
        return a[2] - b[2], lo, hi


def sig(t):
    return t[1] > 0 or t[2] < 0


def fmt(t):
    return f"{t[0]:+.2f}{'*' if sig(t) else ''} [{t[1]:+.2f}, {t[2]:+.2f}]"


def check_exam(name, d, bad, want_labels=None):
    if (d.get("split_hash"), d.get("trials_hash")) != EXAM:
        bad.append(f"{name}: different exam")
    if want_labels is not None and d["labels"] != want_labels:
        bad.append(f"{name}: different trial order")


def completion_part(out, bad):
    new, old = load(NEW_COMP), load(OLD_COMP)
    out.append("## R1: feature completion with a baseline trained in eval mode (run 1)\n")
    if new is None:
        out.append("Run 1 result not here yet (`" + NEW_COMP + "`).\n")
        return "PENDING"
    check_exam("run 1", new, bad)
    cfg = new.get("config", {})
    if new.get("run_name") != "frozen_direct_completion_short_1s_wavlmeval":
        bad.append("run 1: unexpected run_name " + str(new.get("run_name")))
    if not (new.get("baseline_unchanged") and new.get("classifier_unchanged")):
        bad.append("run 1: the baseline or classifier changed during completion training")
    hist = new.get("source_history", [])
    if len(hist) != 12:
        bad.append(f"run 1: baseline trained {len(hist)} epochs, expected 12")
    if old is not None:
        check_exam("old completion run", old, bad, new["labels"])
    if bad:
        return None
    B = Boot(new["labels"])
    rows = ["| system | 1 s | 2 s | 3 s |", "|---|---:|---:|---:|"]
    sysd = [("baseline, WavLM eval mode (new)", new, "baseline"), ("completion on it (new)", new, "comp")]
    if old is not None:
        sysd = [("baseline, WavLM train mode (old)", old, "baseline"), ("completion on it (old)", old, "comp")] + sysd
    for lab, d, kind in sysd:
        e = d["baseline_eer"] if kind == "baseline" else d["eer"]
        rows.append(f"| {lab} | " + " | ".join(f"{e[t]['eer']:.2f}" for t in DURS) + " |")
    out += rows + [""]

    def S(d, tag, kind, te):
        sc = d["baseline_scores"][te] if kind == "baseline" else d["scores"][te]
        e = (d["baseline_eer"] if kind == "baseline" else d["eer"])[te]["eer"]
        return (f"{tag}/{kind}/{te}", sc, e)

    out.append("| difference | 1 s | 2 s | 3 s |")
    out.append("|---|---:|---:|---:|")
    r1 = B.diff(S(new, "new", "comp", "1.0"), S(new, "new", "baseline", "1.0"))
    out.append("| completion minus its baseline (new, the R1 test) | " + " | ".join(
        fmt(B.diff(S(new, "new", "comp", t), S(new, "new", "baseline", t))) for t in DURS) + " |")
    if old is not None:
        out.append("| completion minus its baseline (old) | " + " | ".join(
            fmt(B.diff(S(old, "old", "comp", t), S(old, "old", "baseline", t))) for t in DURS) + " |")
        out.append("| eval-mode baseline minus train-mode baseline (the fix alone) | " + " | ".join(
            fmt(B.diff(S(new, "new", "baseline", t), S(old, "old", "baseline", t))) for t in DURS) + " |")
        out.append("| new completion minus old completion | " + " | ".join(
            fmt(B.diff(S(new, "new", "comp", t), S(old, "old", "comp", t))) for t in DURS) + " |")
    out.append("")
    if r1[0] <= -0.5 and r1[2] < 0:
        v = "SURVIVES"
    elif r1[2] < 0:
        v = "SMALLER"
    else:
        v = "GONE"
    out.append(f"**R1: {v}** (completion minus its eval-mode baseline at 1 s: {fmt(r1)})\n")
    out.append(f"Baseline WavLM eval mode recorded: `{cfg.get('wavlm_eval_during_training')}`. The 2-3 s rows of "
               "the completion system equal its baseline by construction (the module is bypassed at 2 s and above).\n")
    return v


def ablation_part(out, bad):
    on, off = load(ALL_ON), load(ALL_OFF)
    out.append("## R2: which part of WavLM's train mode hurts? (runs 2-4, seed 1234, archive off)\n")
    found = {p: load(f) for p, f in ABL.items()}
    for p, d in found.items():
        if d is None:
            continue
        cfg = d.get("config", {})
        check_exam(p, d, bad, on["labels"])
        if cfg.get("wavlm_only") != p:
            bad.append(f"{p}: the file says wavlm_only = {cfg.get('wavlm_only')}")
        if cfg.get("wavlm_eval") or cfg.get("use_archive") or int(cfg.get("train_seed", 1234)) != 1234:
            bad.append(f"{p}: not archive off / train mode / seed 1234")
        if d.get("epochs") != 12 or d.get("skipped_batches", 0) != 0 or cfg.get("train_seconds") != "mixed":
            bad.append(f"{p}: not the 12-epoch mixed-length recipe, or skipped batches")
    if bad:
        return None
    B = Boot(on["labels"])
    S = lambda tag, d, te: (f"{tag}/{te}", d["scores"][te], d["eer"][te]["eer"])
    out.append("| WavLM noise while training | 1 s | 2 s | 3 s | 1 s vs all off | 1 s vs all on | share of the gap |")
    out.append("|---|---:|---:|---:|---:|---:|---:|")
    gap = on["eer"]["1.0"]["eer"] - off["eer"]["1.0"]["eer"]
    out.append("| all on (old setting) | " + " | ".join(f"{on['eer'][t]['eer']:.2f}" for t in DURS) + " | | | 100 % |")
    verdicts = {}
    for p in PARTS:
        d = found[p]
        if d is None:
            out.append(f"| only {p} | PENDING | PENDING | PENDING | | | |")
            verdicts[p] = "PENDING"
            continue
        vo = B.diff(S(p, d, "1.0"), S("off", off, "1.0"))
        vn = B.diff(S(p, d, "1.0"), S("on", on, "1.0"))
        share = (d["eer"]["1.0"]["eer"] - off["eer"]["1.0"]["eer"]) / gap
        out.append(f"| only {p} | " + " | ".join(f"{d['eer'][t]['eer']:.2f}" for t in DURS)
                   + f" | {fmt(vo)} | {fmt(vn)} | {100 * share:.0f} % |")
        if not sig(vo):
            v = "NOT A CAUSE"
        elif vo[1] > 0 and vo[0] >= 0.5 and not sig(vn):
            v = "MAIN CAUSE"
        elif vo[1] > 0 and vn[2] < 0:
            v = "PART CAUSE"
        else:
            v = "UNCLEAR"
        verdicts[p] = v
    out.append("| all off (the fix) | " + " | ".join(f"{off['eer'][t]['eer']:.2f}" for t in DURS) + " | | | 0 % |")
    out.append("")
    for p in PARTS:
        out.append(f"- **{p}: {verdicts[p]}**")
    out.append("\nOne seed per part. Shares are point estimates and do not have to add up to 100 % (the parts can "
               "interact).\n")
    return verdicts


def main():
    bad, out = [], ["# Stage 6: feature completion with a fair baseline, and which part of train mode hurts\n",
                    f"Exam fingerprints: split `{EXAM[0]}`, trials `{EXAM[1]}`. `*` = 95 % interval of the "
                    "difference excludes zero. Rules: this script's docstring, fixed before any Stage 6 result.\n"]
    r1 = completion_part(out, bad)
    r2 = ablation_part(out, bad)
    if bad:
        sys.exit("Refusing to aggregate:\n  - " + "\n  - ".join(bad))
    text = "\n".join(out)
    print(text)
    d = os.path.join(ROOT, "results", "stage6")
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "STAGE6_RESULTS.md"), "w", encoding="utf-8", newline="\n").write(text)
    json.dump({"R1": r1, "R2": r2}, open(os.path.join(d, "stage6_summary.json"), "w"), indent=1)
    print(f"\nwrote STAGE6_RESULTS.md and stage6_summary.json in {d}")


if __name__ == "__main__":
    main()
