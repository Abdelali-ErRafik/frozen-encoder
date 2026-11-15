"""Stage 2: does the gated archive beat the plain archive and no archive?

Three models, all trained on mixed-length clips (every batch 1 s, 2 s or 3 s),
all tested at 1 s, 2 s and 3 s on the same trials:

    results_mixed_novam.json    no archive              (the control)
    results_mixed_vam.json      plain archive           (the paper)
    results_mixed_gate.json     gated archive           (our contribution)

Put the three files in one folder, then:

    python scripts/aggregate_stage2.py  results/stage2   (from the Implementation folder)

THE CRITERION IS FIXED HERE, BEFORE ANY RESULT EXISTS, so it cannot be bent
afterwards. At each test length, compare the gated model with the better of the
other two (the one with the lower EER). A paired bootstrap over the test trials
gives a 95% interval for the difference.

    gated better     the whole interval is below zero
    gated worse      the whole interval is above zero
    same             the interval contains zero (inside the noise)

    Hypothesis SUPPORTED     never worse at any length, and better at one or more
    Hypothesis NOT SUPPORTED worse at one or more lengths
    INCONCLUSIVE             the same at every length

The interval covers the finite sample of test trials only. It does not cover the
luck of one training run, or of which speakers were held out.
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
MODELS = ("novam", "vam", "gate")
LABEL = {"novam": "no archive", "vam": "plain archive (the paper)",
         "gate": "gated archive (ours)"}
COLOR = {"novam": "#C2410C", "vam": "#0F766E", "gate": "#6D28D9"}  # colour-blind-safe


def load(folder):
    runs = {}
    for m in MODELS:
        path = os.path.join(folder, f"results_mixed_{m}.json")
        if os.path.exists(path):
            with open(path) as f:
                runs[m] = json.load(f)
    return runs


def check_same_exam(runs, folder, force):
    fatal, warn = [], []
    for field in ("split_hash", "trials_hash", "n_trials", "train_speakers",
                  "test_speakers"):
        vals = {}
        for m, r in runs.items():
            vals.setdefault(r[field], []).append(m)
        if len(vals) > 1:
            fatal.append(f"{field} differs -> "
                         + "; ".join(f"{v}: {', '.join(k)}" for v, k in vals.items()))
    for m, r in runs.items():
        if not r.get("mixed"):
            fatal.append(f"{m} was not trained on mixed-length clips")
        if r.get("skipped_batches", 0):
            warn.append(f"{m} skipped {r['skipped_batches']} training batches")
    for field, label in (("amp", "numeric precision"), ("gpu", "GPU model")):
        vals = {str(r[field]) for r in runs.values() if field in r}
        if len(vals) > 1:
            warn.append(f"{label} differs between the three runs: {sorted(vals)}")

    # the grid runs, if present, must have taken the same exam too. In real use they sit
    # in the sibling results/grid/ folder; the smoke test also puts them in the same one.
    here = os.path.abspath(folder)
    grid = sorted(glob.glob(os.path.join(here, "results_train*_*.json")))
    grid += sorted(glob.glob(os.path.join(os.path.dirname(here), "grid",
                                          "results_train*_*.json")))
    if grid:
        one = next(iter(runs.values()))
        for g in grid:
            with open(g) as f:
                gr = json.load(f)
            if gr["trials_hash"] != one["trials_hash"]:
                warn.append(f"{os.path.basename(g)} used different trials from stage 2")
                break

    if fatal and not force:
        print("\nREFUSING TO COMBINE:\n")
        for m in fatal + warn:
            print("  -", m)
        print("\nRe-run the odd one out, or pass --force (not recommended).")
        sys.exit(2)
    return fatal + warn


def bootstrap(runs, n_boot, seed=0):
    """Per test length: aligned bootstrap EERs for every model."""
    rng = np.random.default_rng(seed)
    lab = np.asarray(next(iter(runs.values()))["labels"], dtype=np.int64)
    for r in runs.values():
        if not np.array_equal(lab, np.asarray(r["labels"])):
            sys.exit("label order differs between runs: the trials do not match")
    n = len(lab)
    out = {}
    for te in DURS:
        sc = {m: np.asarray(runs[m]["scores"][str(te)]) for m in runs}
        e = {m: [] for m in runs}
        for _ in range(n_boot):
            idx = rng.integers(0, n, n)          # the SAME resample for every model
            if lab[idx].min() == lab[idx].max():
                continue
            for m in runs:
                e[m].append(eer_fast(sc[m][idx], lab[idx]))
        out[te] = {m: np.asarray(v) for m, v in e.items()}
    return out


def ci(arr):
    return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


def signed(v):
    return f"{v:+.2f}"


def draw(runs, boots, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, soft = "#1A1D21", "#585F68"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2),
                                   gridspec_kw={"width_ratios": [1.5, 1]})
    for m in MODELS:
        if m not in runs:
            continue
        y = [runs[m]["eer"][str(te)]["eer"] for te in DURS]
        lo = [y[i] - ci(boots[te][m])[0] for i, te in enumerate(DURS)]
        hi = [ci(boots[te][m])[1] - y[i] for i, te in enumerate(DURS)]
        ax1.errorbar(DURS, y, yerr=[np.clip(lo, 0, None), np.clip(hi, 0, None)],
                     color=COLOR[m], lw=2.4 if m == "gate" else 2.0, marker="o", ms=6,
                     capsize=3, ls="--" if m == "novam" else "-", label=LABEL[m])
    ax1.set_xticks(DURS)
    ax1.set_xticklabels([f"{d:g} s" for d in DURS])
    ax1.set_xlabel("test length")
    ax1.set_ylabel("EER (%)   lower is better")
    ax1.set_title("Trained on mixed 1-3 s clips (bars: 95% interval over test trials)",
                  loc="left", fontsize=10.5, color=ink)
    ax1.grid(axis="y", alpha=.25)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(frameon=False, fontsize=9)

    if "gate" in runs and runs["gate"].get("gate_stats"):
        st = runs["gate"]["gate_stats"]
        mean = [st[str(te)]["mean"] for te in DURS]
        lo = [mean[i] - st[str(te)]["min"] for i, te in enumerate(DURS)]
        hi = [st[str(te)]["max"] - mean[i] for i, te in enumerate(DURS)]
        ax2.errorbar(DURS, mean, yerr=[lo, hi], color=COLOR["gate"], lw=2.4, marker="o",
                     ms=7, capsize=4)
        ax2.axhline(1.0, color=soft, lw=1, ls=":")
        ax2.text(DURS[0], 1.0, " the paper's strength", color=soft, fontsize=8, va="bottom")
        ax2.set_ylim(0, 1.08)
        ax2.set_xticks(DURS)
        ax2.set_xticklabels([f"{d:g} s" for d in DURS])
        ax2.set_xlabel("test length")
        ax2.set_ylabel("gate value (archive strength)")
        ax2.set_title("What the gate chose (mean; bars: min to max)",
                      loc="left", fontsize=10.5, color=ink)
        ax2.grid(axis="y", alpha=.25)
        ax2.spines[["top", "right"]].set_visible(False)
    else:
        ax2.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "stage2_results.png"), dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    runs = load(args.folder)
    if not runs:
        sys.exit(f"No results_mixed_*.json files in {args.folder}")
    missing = [m for m in MODELS if m not in runs]
    print(f"found {len(runs)}/3 stage-2 runs: {', '.join(runs)}"
          + (f"   missing: {', '.join(missing)}" if missing else ""))

    problems = check_same_exam(runs, args.folder, args.force)
    boots = bootstrap(runs, args.boot)
    one = next(iter(runs.values()))

    out = ["# Stage 2: the gated archive", "",
           f"{len(runs)} of 3 models, all trained on mixed 1-3 s clips and tested on "
           f"{one['n_trials']} trials from {one['test_speakers']} unseen speakers. "
           f"Fingerprints: split `{one['split_hash']}`, trials `{one['trials_hash']}`.", "",
           "### EER (%), with a 95% interval over the test trials", "",
           "| model | 1 s | 2 s | 3 s |", "|---|---:|---:|---:|"]
    for m in MODELS:
        if m in runs:
            cells = []
            for te in DURS:
                lo, hi = ci(boots[te][m])
                cells.append(f"{runs[m]['eer'][str(te)]['eer']:.2f} [{lo:.2f}, {hi:.2f}]")
            out.append(f"| {LABEL[m]} | " + " | ".join(cells) + " |")
        else:
            out.append(f"| {LABEL[m]} | - | - | - |")

    pairs = [("gate", "vam", "gated minus plain archive"),
             ("gate", "novam", "gated minus no archive"),
             ("vam", "novam", "plain archive minus no archive")]
    out += ["", "### Differences in EER (negative means the first model is better)", "",
            "A `*` means the whole 95% interval is on one side of zero.", "",
            "| comparison | 1 s | 2 s | 3 s |", "|---|---:|---:|---:|"]
    summary = {"differences": {}}
    for a, b, label in pairs:
        if a not in runs or b not in runs:
            continue
        cells = []
        for te in DURS:
            d = boots[te][a] - boots[te][b]
            lo, hi = ci(d)
            pt = runs[a]["eer"][str(te)]["eer"] - runs[b]["eer"][str(te)]["eer"]
            star = "*" if (hi < 0 or lo > 0) else ""
            cells.append(f"{signed(pt)}{star} [{signed(lo)}, {signed(hi)}]")
            summary["differences"][f"{a}-{b}@{te:g}s"] = dict(diff=pt, ci95=[lo, hi])
        out.append(f"| {label} | " + " | ".join(cells) + " |")

    verdicts = {}
    if all(m in runs for m in MODELS):
        out += ["", "### The pre-registered check: gated against the better of the other two", "",
                "| test length | better of the other two | gated minus that | 95% interval | verdict |",
                "|---|---|---:|---|---|"]
        for te in DURS:
            other = min(("novam", "vam"), key=lambda m: runs[m]["eer"][str(te)]["eer"])
            d = boots[te]["gate"] - boots[te][other]
            lo, hi = ci(d)
            pt = runs["gate"]["eer"][str(te)]["eer"] - runs[other]["eer"][str(te)]["eer"]
            v = "gated better" if hi < 0 else ("gated worse" if lo > 0 else "same (inside the noise)")
            verdicts[te] = v
            out.append(f"| {te:g} s | {LABEL[other]} | {signed(pt)} | "
                       f"[{signed(lo)}, {signed(hi)}] | {v} |")
        worse = [te for te, v in verdicts.items() if v == "gated worse"]
        better = [te for te, v in verdicts.items() if v == "gated better"]
        if worse:
            overall = ("NOT SUPPORTED: the gated archive is worse than the better "
                       "alternative at " + ", ".join(f"{t:g} s" for t in worse) + ".")
        elif better:
            overall = ("SUPPORTED: the gated archive is never worse than the better "
                       "alternative, and is better at "
                       + ", ".join(f"{t:g} s" for t in better) + ".")
        else:
            overall = ("INCONCLUSIVE: the gated archive is indistinguishable from the "
                       "better alternative at every test length.")
        out += ["", f"**Hypothesis {overall}**"]
        summary["verdict"] = overall
        summary["per_length"] = {f"{te:g}": v for te, v in verdicts.items()}

    if "gate" in runs and runs["gate"].get("gate_stats"):
        st = runs["gate"]["gate_stats"]
        out += ["", "### What the gate chose (1.0 would be the paper's full strength)", "",
                "| test length | mean | min | max |", "|---|---:|---:|---:|"]
        for te in DURS:
            s = st[str(te)]
            out.append(f"| {te:g} s | {s['mean']:.3f} | {s['min']:.3f} | {s['max']:.3f} |")
        gap = st["1.0"]["mean"] - st["3.0"]["mean"]
        out += ["", f"Mean gate at 1 s minus mean gate at 3 s: **{gap:+.3f}**. A positive "
                "number means the gate opens wider for short clips, as the hypothesis "
                "expects. A number near zero means it behaves like a constant."]
        summary["gate_gap_1s_minus_3s"] = gap

    out += ["", "### What this does not cover", "",
            "- **Training luck.** One training run per model, one seed.",
            f"- **Speaker luck.** Every trial comes from the same {one['test_speakers']} "
            "held-out speakers.",
            "- **Mixed-length training changes every model.** These three are compared "
            "with each other, not with the fixed-length grid."]
    if problems:
        out += ["", "### Warnings", ""] + [f"- {p}" for p in problems]

    with open(os.path.join(args.folder, "STAGE2_RESULTS.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    with open(os.path.join(args.folder, "stage2_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    draw(runs, boots, args.folder)

    print("\n".join(out))
    print(f"\nwrote STAGE2_RESULTS.md, stage2_summary.json, stage2_results.png "
          f"in {args.folder}")


if __name__ == "__main__":
    main()
