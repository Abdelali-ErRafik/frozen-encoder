"""Does averaging the scores of several trained models beat one model?  (No training needed.)

Every results_*.json holds the cosine score of every test trial. Models that took the same exam
(same two fingerprints) can therefore be averaged trial by trial, and the average scored with the
same EER and the same paired bootstrap as everything else.

    python scripts/fuse_scores.py  results/grid  results/stage2        (from the Implementation folder)

It writes FUSION_RESULTS.md and fusion_summary.json into results/fusion/ (change it with --out).

Why this is worth knowing. If the average of a few models is much better than any one of them,
a good part of a single model's error is random variation between training runs, not something the
data cannot teach. That is the kind of error that distillation, augmentation and averaging can
reduce, and it tells us how much a single-run difference can be trusted.

THE SYSTEMS ARE FIXED HERE, BEFORE ANY RESULT. Equal weights, raw cosine scores, nothing tuned on
the test trials. The reference is the Stage 2 control (mixed-length training, no archive).

    pairs        control + archive model, control + gated model, archive model + gated model
    trio         the three mixed-length models (no archive, archive, gated)
    no-archive   the control and every fixed-length model trained without the archive
    control + 1 s specialist
    all          every model found in the folders

Honest limits. The members differ in more than training luck (archive on or off, clip length), so
part of their diversity is by design. The intervals cover which trials were drawn, not which
speakers were held out. An ensemble costs one pass per member at test time (the frozen WavLM pass
can be shared, only the heads repeat), and is a system-level gain, not a new model.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aggregate_grid import eer_fast  # noqa: E402  (one definition of EER)

DURS = (1.0, 2.0, 3.0)
CONTROL = "mixed_novam"
NAMES = {
    "control": "control (mixed, no archive)",
    "pair_archive": "control + archive model",
    "pair_gate": "control + gated model",
    "pair_archive_gate": "archive model + gated model",
    "trio": "the 3 mixed-length models",
    "no_archive": "control + the fixed-length no-archive models",
    "control_1s": "control + the 1 s no-archive specialist",
    "seed_pair": "the control twice (training seeds 1234 and 4321)",
    "all": "all models found",
}


def load_runs(folders):
    runs = {}
    for folder in folders:
        for path in sorted(glob.glob(os.path.join(folder, "results_*.json"))):
            with open(path) as f:
                r = json.load(f)
            runs[r["run_name"]] = r
    return runs


def check_same_exam(runs):
    for field in ("split_hash", "trials_hash", "n_trials"):
        vals = {}
        for k, r in runs.items():
            vals.setdefault(r[field], []).append(k)
        if len(vals) > 1:
            sys.exit(f"REFUSING: {field} differs -> "
                     + "; ".join(f"{v}: {', '.join(k)}" for v, k in vals.items()))
    lab = np.asarray(next(iter(runs.values()))["labels"])
    for k, r in runs.items():
        if not np.array_equal(lab, np.asarray(r["labels"])):
            sys.exit(f"REFUSING: the trial order of {k} differs")


def systems_for(runs):
    """{name: [member run names]} for the systems whose members are all present."""
    fixed_no = sorted(k for k in runs if k.startswith("train") and k.endswith("_novam"))
    candidates = {
        "control": [CONTROL],
        "pair_archive": [CONTROL, "mixed_vam"],
        "pair_gate": [CONTROL, "mixed_gate"],
        "pair_archive_gate": ["mixed_vam", "mixed_gate"],
        "trio": [CONTROL, "mixed_vam", "mixed_gate"],
        "no_archive": [CONTROL] + fixed_no,
        "control_1s": [CONTROL, "train1s_novam"],
        "seed_pair": [CONTROL, "mixed_novam_seed4321"],      # Stage 3's control again: ONLY the seed differs
        "all": sorted(runs),
    }
    out = {}
    for name, members in candidates.items():
        if all(m in runs for m in members) and (name == "control" or len(members) >= 2):
            out[name] = members
    return out


def fuse(runs, members, te):
    return np.mean([np.asarray(runs[m]["scores"][str(te)], float) for m in members], axis=0)


def evaluate(runs, n_boot=1000, seed=0):
    """{system: dict(members, eer{te}, diff{te: (point, lo, hi)})}, same resamples for every system."""
    systems = systems_for(runs)
    if "control" not in systems:
        sys.exit(f"the reference run {CONTROL} is missing")
    lab = np.asarray(runs[CONTROL]["labels"], dtype=np.int64)
    rng = np.random.default_rng(seed)
    n = len(lab)
    idx = [i for i in (rng.integers(0, n, n) for _ in range(n_boot))
           if lab[i].min() != lab[i].max()]
    res = {name: dict(members=m, eer={}, diff={}) for name, m in systems.items()}
    for te in DURS:
        ctrl = fuse(runs, systems["control"], te)
        c_boot = np.array([eer_fast(ctrl[i], lab[i]) for i in idx])
        c_pt = eer_fast(ctrl, lab)
        for name, members in systems.items():
            sc = fuse(runs, members, te)
            pt = eer_fast(sc, lab)
            res[name]["eer"][te] = pt
            if name != "control":
                b = np.array([eer_fast(sc[i], lab[i]) for i in idx])
                lo, hi = np.percentile(b - c_boot, [2.5, 97.5])
                res[name]["diff"][te] = (pt - c_pt, float(lo), float(hi))
    return res


def signed(v):
    return f"{v:+.2f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--out", default=os.path.join("results", "fusion"))
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()

    runs = load_runs(args.folders)
    if not runs:
        sys.exit("No results_*.json files found")
    check_same_exam(runs)
    res = evaluate(runs, args.boot)
    one = next(iter(runs.values()))
    print(f"found {len(runs)} models: {', '.join(sorted(runs))}")

    out = ["# Averaging models: a free test", "",
           f"{len(runs)} models that took the same exam ({one['n_trials']} trials, "
           f"{one['test_speakers']} unseen speakers; fingerprints `{one['split_hash']}` / "
           f"`{one['trials_hash']}`). Scores are averaged trial by trial, equal weights, raw cosine.", "",
           "### EER (%), and the change against the control with a 95% paired-bootstrap interval", "",
           "A `*` means the whole interval is on one side of zero. Negative means the average is better.", "",
           "| system | members | 1 s | 2 s | 3 s |", "|---|---:|---|---|---|"]
    for name, r in res.items():
        cells = []
        for te in DURS:
            if name == "control":
                cells.append(f"{r['eer'][te]:.2f}")
            else:
                pt, lo, hi = r["diff"][te]
                star = "*" if (hi < 0 or lo > 0) else ""
                cells.append(f"{r['eer'][te]:.2f}  ({signed(pt)}{star} [{signed(lo)}, {signed(hi)}])")
        out.append(f"| {NAMES[name]} | {len(r['members'])} | " + " | ".join(cells) + " |")
    out += ["", "### The members", ""]
    for name, r in res.items():
        out.append(f"- **{NAMES[name]}**: {', '.join(r['members'])}")
    out += ["", "### Single models, for reference", "", "| model | 1 s | 2 s | 3 s |", "|---|---:|---:|---:|"]
    for k in sorted(runs):
        out.append(f"| {k} | " + " | ".join(f"{runs[k]['eer'][str(te)]['eer']:.2f}" for te in DURS) + " |")
    out += ["", "### What this does not cover", "",
            "- The members differ in more than training luck (archive on or off, clip length), "
            "so part of their diversity is by design.",
            f"- The intervals cover which trials were drawn, not which of the {one['test_speakers']} "
            "speakers were held out.",
            "- An ensemble costs one pass per member at test time. It is a system-level gain, "
            "not a new model."]

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "FUSION_RESULTS.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    summary = {name: dict(members=r["members"],
                          eer={f"{te:g}": v for te, v in r["eer"].items()},
                          diff_vs_control={f"{te:g}": list(v) for te, v in r["diff"].items()})
               for name, r in res.items()}
    with open(os.path.join(args.out, "fusion_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n".join(out))
    print(f"\nwrote FUSION_RESULTS.md and fusion_summary.json in {args.out}")


if __name__ == "__main__":
    main()
