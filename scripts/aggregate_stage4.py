"""Stage 4: weight averaging, shared-WavLM head ensembles, and a distilled student.

    results_mixed_novam_ema.json              contribution 1: EMA of one model's weights
    results_mixed_novam_heads4.json           contribution 2: four heads on one WavLM, averaged
    results_mixed_novam_heads4_student.json   contribution 3: a student head taught by the four

The two controls are found next door: results/stage2/results_mixed_novam.json (seed 1234) and
results/stage3/results_mixed_novam_seed4321.json (seed 4321).

    python scripts/aggregate_stage4.py  results/stage4        (from the Implementation folder)

THE RULE IS FIXED HERE, BEFORE ANY RESULT, and is the Stage 3 rule: a run's main system is
SUPPORTED if it is at least 0.5 points better at 1 s than BOTH controls (95 % paired-bootstrap
interval below zero) and significantly worse nowhere. NOT SUPPORTED if it is significantly worse
anywhere; INCONCLUSIVE otherwise.

Read the verdicts with their cost:
  * EMA and the student are single models: a SUPPORTED verdict is a single-model gain.
  * The ensemble is four heads. Averaging models is known to help, so for contribution 2 the claim
    is the measured COST (time to embed every test clip, against one head), not the win itself.

Inside each run every system was also scored on the same trials (batched evaluation), so the
within-run comparisons below (EMA against raw, ensemble against each head, student against a
head) are paired and need no control.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aggregate_stage2 as s2  # noqa: E402
import aggregate_stage3 as a3  # noqa: E402

DURS = s2.DURS
RUNS = {"mixed_novam_ema": "contribution 1: EMA of the weights",
        "mixed_novam_heads4": "contribution 2: four-head ensemble",
        "mixed_novam_heads4_student": "contribution 3: distilled student"}
CONTROLS = a3.CONTROLS


def load(folder):
    here = os.path.abspath(folder)
    up = os.path.dirname(here)
    found = {}
    for key, places in (("mixed_novam", [here, os.path.join(up, "stage2")]),
                        ("mixed_novam_seed4321", [here, os.path.join(up, "stage3")])):
        for d in places:
            p = os.path.join(d, f"results_{key}.json")
            if os.path.exists(p):
                found[key] = json.load(open(p))
                break
    for key in RUNS:
        p = os.path.join(here, f"results_{key}.json")
        if os.path.exists(p):
            found[key] = json.load(open(p))
    return found


def check_same_exam(runs, force):
    fatal = []
    for field in ("split_hash", "trials_hash", "n_trials", "train_speakers", "test_speakers", "epochs"):
        vals = {}
        for m, r in runs.items():
            vals.setdefault(r[field], []).append(m)
        if len(vals) > 1:
            fatal.append(f"{field} differs -> " + "; ".join(f"{v}: {', '.join(k)}" for v, k in vals.items()))
    for m, r in runs.items():
        if not r.get("mixed") or r.get("use_archive"):
            fatal.append(f"{m} is not the mixed-clip, no-archive recipe")
        if m in RUNS:
            c = r.get("config", {})
            want = {"mixed_novam_ema": (1, True, False), "mixed_novam_heads4": (4, False, False),
                    "mixed_novam_heads4_student": (4, False, True)}[m]
            got = (c.get("n_heads"), (c.get("ema_decay") or 0) > 0, (c.get("student") or 0) > 0)
            if got != want:
                fatal.append(f"{m}: the file says heads/EMA/student = {got}, not what its name promises")
    if fatal and not force:
        print("\nREFUSING TO COMBINE:\n")
        for m in fatal:
            print("  -", m)
        sys.exit(2)
    return fatal


def pseudo(run, name):
    """One system inside a run, shaped like a results file (batched scores)."""
    return {"eer": {L: {"eer": run["system_eer"][name][L]} for L in run["system_eer"][name]},
            "scores": run["systems"][name], "labels": run["labels"]}


def signed(v):
    return f"{v:+.2f}"


def cell(pt, lo, hi):
    return f"{signed(pt)}{'*' if (hi < 0 or lo > 0) else ''} [{signed(lo)}, {signed(hi)}]"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    runs = load(args.folder)
    got = [k for k in RUNS if k in runs]
    if not got:
        sys.exit(f"No Stage 4 results_*.json files in {args.folder}")
    print(f"found {len(got)}/3 Stage 4 runs: {', '.join(got)}; controls: "
          f"{', '.join(c for c in CONTROLS if c in runs) or 'none'}")
    check_same_exam(runs, args.force)
    one = runs[got[0]]

    main_runs = {k: runs[k] for k in list(CONTROLS) + got if k in runs}
    boots = s2.bootstrap(main_runs, args.boot)
    out = ["# Stage 4: removing the luck of one training run", "",
           f"Tested on {one['n_trials']} trials from {one['test_speakers']} unseen speakers. "
           f"Fingerprints: split `{one['split_hash']}`, trials `{one['trials_hash']}`.", "",
           "### Main results against the controls (EER %, 95 % interval over the test trials)", "",
           "| model | 1 s | 2 s | 3 s |", "|---|---:|---:|---:|"]
    for k in main_runs:
        lab = a3.LABEL.get(k, RUNS.get(k, k))
        out.append(f"| {lab} | " + " | ".join(
            f"{a3.eer(main_runs, k, te):.2f} [{s2.ci(boots[te][k])[0]:.2f}, {s2.ci(boots[te][k])[1]:.2f}]"
            for te in DURS) + " |")

    summary = {"verdicts": {}, "within": {}, "cost": {}}
    out += ["", "### Each run's main system minus each control (negative is better; * = interval excludes zero)", "",
            "| run | against | 1 s | 2 s | 3 s |", "|---|---|---:|---:|---:|"]
    for v in got:
        for c in CONTROLS:
            if c in main_runs:
                d = a3.compare(main_runs, boots, v, c)
                out.append(f"| {RUNS[v]} | {a3.LABEL[c]} | " + " | ".join(cell(*d[te]) for te in DURS) + " |")
    out += ["", "### The pre-registered check", "", "| run | verdict | why |", "|---|---|---|"]
    for v in got:
        name, why = a3.verdict(main_runs, boots, v)
        summary["verdicts"][v] = dict(verdict=name, why=why)
        out.append(f"| {RUNS[v]} | **{name}** | {why} |")

    out += ["", "### Inside each run (batched scores, paired, no control needed)", "",
            "| run | comparison | 1 s | 2 s | 3 s |", "|---|---|---:|---:|---:|"]
    pairs = {"mixed_novam_ema": [("ema", "raw", "averaged weights minus raw weights")],
             "mixed_novam_heads4": [("ensemble", f"head{k}", f"ensemble minus head {k}") for k in range(4)],
             "mixed_novam_heads4_student": [("student", "head0", "student minus head 0"),
                                            ("student", "ensemble", "student minus ensemble"),
                                            ("ensemble", "head0", "ensemble minus head 0")]}
    for v in got:
        r = runs[v]
        sysr = {n: pseudo(r, n) for n in r.get("systems", {})}
        if not sysr:
            continue
        b = s2.bootstrap(sysr, args.boot)
        for a_, c_, label in pairs[v]:
            if a_ in sysr and c_ in sysr:
                cells = []
                for te in DURS:
                    lo, hi = s2.ci(b[te][a_] - b[te][c_])
                    pt = a3.eer(sysr, a_, te) - a3.eer(sysr, c_, te)
                    cells.append(cell(pt, lo, hi))
                    summary["within"][f"{v}:{a_}-{c_}@{te:g}s"] = dict(diff=pt, ci95=[lo, hi])
                out.append(f"| {RUNS[v]} | {label} | " + " | ".join(cells) + " |")
        out += ["", f"{RUNS[v]}, every system (EER %, batched): " + "; ".join(
            f"{n} " + "/".join(f"{r['system_eer'][n][str(te)]:.2f}" for te in DURS) for n in r["system_eer"]),
            ""]
        secs = r.get("system_seconds", {})
        if "ensemble" in secs and "head0" in secs:
            ratio = secs["ensemble"] / max(secs["head0"], 1e-9)
            summary["cost"][v] = dict(ensemble_over_one_head=ratio, seconds=secs)
            out.append(f"Measured cost in {RUNS[v]}: embedding every test clip took {secs['head0']:.0f} s with one "
                       f"head and {secs['ensemble']:.0f} s with the four-head ensemble (x{ratio:.2f}); "
                       "WavLM runs once in both.")
            out.append("")

    out += ["### What this does not cover", "",
            "- **Training luck.** Each Stage 4 recipe is one run; the two controls measure luck for the control only.",
            f"- **Speaker luck.** Every trial comes from the same {one['test_speakers']} held-out speakers.",
            "- **Batched against one-by-one.** The within-run comparisons use batched scores; the notebook prints "
            "how far they are from the main results (a few hundredths of a point in earlier runs)."]
    with open(os.path.join(args.folder, "STAGE4_RESULTS.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    with open(os.path.join(args.folder, "stage4_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n".join(out))
    print(f"\nwrote STAGE4_RESULTS.md and stage4_summary.json in {args.folder}")


if __name__ == "__main__":
    main()
