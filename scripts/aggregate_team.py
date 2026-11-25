"""The team's contributions (Mohamed, Abdellah, Ahmed) against the two controls.

    results_mixed_novam_lmft.json        Mohamed 1   large-margin fine-tuning
    results_mixed_novam_asnorm.json      Mohamed 2   AS-norm
    results_mixed_novam_wavlmeval.json   Abdellah 1  WavLM in eval mode while training
    results_mixed_novam_aug.json         Abdellah 2  noise and reverberation augmentation
    results_mixed_novam_ep24.json        Ahmed 1     24 epochs
    results_mixed_novam_lora8.json       Ahmed 2     LoRA on the top WavLM layers

Controls are found next door: results/stage2/results_mixed_novam.json and
results/stage3/results_mixed_novam_seed4321.json.

    python scripts/aggregate_team.py  results/team        (from the Implementation folder)

THE RULE IS FIXED HERE, BEFORE ANY RESULT, and is the Stage 3 and Stage 4 rule: SUPPORTED if at least
0.5 points better at 1 s than BOTH controls (95 % paired-bootstrap interval below zero) and
significantly worse nowhere; NOT SUPPORTED if significantly worse anywhere; INCONCLUSIVE otherwise.

Two runs also test their own "before" on the same embeddings, which needs no control: LMFT against
the model before fine-tuning, AS-norm against the raw scores.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aggregate_stage2 as s2  # noqa: E402
import aggregate_stage3 as a3  # noqa: E402
import aggregate_stage4 as a4  # noqa: E402

DURS = s2.DURS
# run name -> (label, what the file must say, within-run comparison or None)
RUNS = {
    "mixed_novam_lmft": ("Mohamed 1: large-margin fine-tuning", lambda c: (c.get("lmft_epochs") or 0) > 0,
                         ("lmft", "before_lmft", "after LMFT minus before")),
    "mixed_novam_asnorm": ("Mohamed 2: AS-norm", lambda c: bool(c.get("asnorm")),
                           ("asnorm", "raw", "AS-norm minus raw scores")),
    "mixed_novam_wavlmeval": ("Abdellah 1: WavLM in eval mode", lambda c: bool(c.get("wavlm_eval")), None),
    "mixed_novam_aug": ("Abdellah 2: augmentation", lambda c: bool(c.get("augment")), None),
    "mixed_novam_ep24": ("Ahmed 1: 24 epochs", lambda c: c.get("epochs", 12) != 12, None),
    "mixed_novam_lora8": ("Ahmed 2: LoRA rank 8", lambda c: c.get("lora_rank") == 8, None),
}
CONTROLS = a3.CONTROLS


def load(folder):
    here = os.path.abspath(folder)
    up = os.path.dirname(here)
    runs = {}
    for key, places in (("mixed_novam", [here, os.path.join(up, "stage2")]),
                        ("mixed_novam_seed4321", [here, os.path.join(up, "stage3")])):
        for d in places:
            p = os.path.join(d, f"results_{key}.json")
            if os.path.exists(p):
                runs[key] = json.load(open(p))
                break
    for key in RUNS:
        p = os.path.join(here, f"results_{key}.json")
        if os.path.exists(p):
            runs[key] = json.load(open(p))
    return runs


def check(runs, force):
    fatal = []
    for field in ("split_hash", "trials_hash", "n_trials", "train_speakers", "test_speakers"):
        vals = {}
        for m, r in runs.items():
            vals.setdefault(r[field], []).append(m)
        if len(vals) > 1:
            fatal.append(f"{field} differs -> " + "; ".join(f"{v}: {', '.join(k)}" for v, k in vals.items()))
    ref = next((runs[c]["epochs"] for c in CONTROLS if c in runs), 12)
    for m, r in runs.items():
        if not r.get("mixed") or r.get("use_archive"):
            fatal.append(f"{m} is not the mixed-clip, no-archive recipe")
        want_epochs = 2 * ref if m == "mixed_novam_ep24" else ref
        if r["epochs"] != want_epochs:
            fatal.append(f"{m} trained {r['epochs']} epochs, expected {want_epochs}")
        if m in RUNS and not RUNS[m][1](r.get("config", {})):
            fatal.append(f"{m}: the file's settings are not what its name promises")
    if fatal and not force:
        print("\nREFUSING TO COMBINE:\n")
        for f in fatal:
            print("  -", f)
        sys.exit(2)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    runs = load(args.folder)
    got = [k for k in RUNS if k in runs]
    if not got:
        sys.exit(f"No team results_*.json files in {args.folder}")
    print(f"found {len(got)}/{len(RUNS)} team runs: {', '.join(got)}; controls: "
          f"{', '.join(c for c in CONTROLS if c in runs) or 'none'}")
    check(runs, args.force)
    one = runs[got[0]]
    boots = s2.bootstrap(runs, args.boot)
    label = lambda k: a3.LABEL.get(k) or RUNS[k][0]
    out = ["# The team's contributions", "",
           f"Tested on {one['n_trials']} trials from {one['test_speakers']} unseen speakers. "
           f"Fingerprints: split `{one['split_hash']}`, trials `{one['trials_hash']}`.", "",
           "### EER (%), with a 95 % interval over the test trials", "",
           "| model | 1 s | 2 s | 3 s |", "|---|---:|---:|---:|"]
    for k in runs:
        out.append(f"| {label(k)} | " + " | ".join(
            f"{a3.eer(runs, k, te):.2f} [{s2.ci(boots[te][k])[0]:.2f}, {s2.ci(boots[te][k])[1]:.2f}]"
            for te in DURS) + " |")
    out += ["", "### Each run minus each control (negative is better; * = interval excludes zero)", "",
            "| run | against | 1 s | 2 s | 3 s |", "|---|---|---:|---:|---:|"]
    summary = {"verdicts": {}, "within": {}}
    for v in got:
        for c in CONTROLS:
            if c in runs:
                d = a3.compare(runs, boots, v, c)
                out.append(f"| {label(v)} | {label(c)} | " + " | ".join(a4.cell(*d[te]) for te in DURS) + " |")
    out += ["", "### The pre-registered check", "", "| run | verdict | why |", "|---|---|---|"]
    for v in got:
        name, why = a3.verdict(runs, boots, v)
        summary["verdicts"][v] = dict(verdict=name, why=why)
        out.append(f"| {label(v)} | **{name}** | {why} |")
    rows = []
    for v in got:
        w = RUNS[v][2]
        r = runs[v]
        if w is None or not r.get("systems"):
            continue
        a_, b_, lab = w
        sysr = {n: a4.pseudo(r, n) for n in (a_, b_)}
        b = s2.bootstrap(sysr, args.boot)
        cells = []
        for te in DURS:
            lo, hi = s2.ci(b[te][a_] - b[te][b_])
            pt = a3.eer(sysr, a_, te) - a3.eer(sysr, b_, te)
            cells.append(a4.cell(pt, lo, hi))
            summary["within"][f"{v}:{a_}-{b_}@{te:g}s"] = dict(diff=pt, ci95=[lo, hi])
        rows.append(f"| {label(v)} | {lab} | " + " | ".join(cells) + " |")
    if rows:
        out += ["", "### Inside a run: before against after, same embeddings (batched)", "",
                "| run | comparison | 1 s | 2 s | 3 s |", "|---|---|---:|---:|---:|", *rows]
    out += ["", "### What this does not cover", "",
            "- **Training luck.** Each recipe is one run; the two controls measure luck for the control only.",
            f"- **Speaker luck.** Every trial comes from the same {one['test_speakers']} held-out speakers.",
            "- **Six recipes were tried.** If only one is SUPPORTED, and only just, repeat it with another seed."]
    with open(os.path.join(args.folder, "TEAM_RESULTS.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    with open(os.path.join(args.folder, "team_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n".join(out))
    print(f"\nwrote TEAM_RESULTS.md and team_summary.json in {args.folder}")


if __name__ == "__main__":
    main()
