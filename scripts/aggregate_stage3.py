"""Stage 3: does learning from long clips and from more speakers beat the Stage 2 control?

Five models, all trained on mixed-length clips with NO archive, all tested at 1 s, 2 s and 3 s
on the same 8,000 trials:

    results_mixed_novam.json              control            (Stage 2, training seed 1234)
    results_mixed_novam_seed4321.json     control again      (same recipe, training seed 4321)
    results_mixed_novam_dist.json         consistency only
    results_mixed_novam_sp.json           speed perturbation only
    results_mixed_novam_dist_sp.json      consistency + speed perturbation

Put the files in one folder (the first control may stay in results/stage2/), then:

    python scripts/aggregate_stage3.py  results/stage3     (from the Implementation folder)

THE CRITERION IS FIXED HERE, BEFORE ANY RESULT EXISTS, so it cannot be bent afterwards.

Why two controls. One training run is one draw of luck. Averaging three of our own models cut the
1 s error by about a quarter, so a single run moves by a lot. The control retrained with another
seed shows how much luck alone moves a number, and a new recipe has to beat BOTH controls.

For a recipe V, a control C and a test length L, a paired bootstrap over the test trials gives the
difference EER(V) - EER(C) with a 95% interval.

    V wins at 1 s against C      the whole interval is below zero AND the difference is at
                                 least 0.5 points better (MIN_GAIN)
    V loses at L against C       the whole interval is above zero (significantly worse)

    SUPPORTED       V wins at 1 s against BOTH controls and loses nowhere, at any length,
                    against either control
    NOT SUPPORTED   V loses somewhere against either control
    INCONCLUSIVE    anything else
    PENDING         the control rerun is missing, so SUPPORTED cannot be declared yet

Three recipes are tried. If only one of them is SUPPORTED and only just, repeat it with another
training seed before believing it: with three tries, one lucky pass is not impossible.

The intervals cover the finite sample of test trials only. They do not cover the luck of one
training run (the two controls are the measure of that) or which speakers were held out.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aggregate_stage2 as s2  # noqa: E402  (one bootstrap, one EER, one interval)

DURS = s2.DURS
CONTROLS = ("mixed_novam", "mixed_novam_seed4321")
VARIANTS = ("mixed_novam_dist", "mixed_novam_sp", "mixed_novam_dist_sp")
KEYS = CONTROLS + VARIANTS
LABEL = {"mixed_novam": "control (Stage 2, seed 1234)",
         "mixed_novam_seed4321": "control again (seed 4321)",
         "mixed_novam_dist": "consistency only",
         "mixed_novam_sp": "speed perturbation only",
         "mixed_novam_dist_sp": "consistency + speed perturbation"}
COLOR = {"mixed_novam": "#585F68", "mixed_novam_seed4321": "#9AA1A9",
         "mixed_novam_dist": "#0F766E", "mixed_novam_sp": "#C2410C",
         "mixed_novam_dist_sp": "#6D28D9"}               # colour-blind-safe
MIN_GAIN = 0.5            # points of EER at 1 s
BASE_SEED = 1234


def load(folder):
    runs = {}
    sibling = os.path.join(os.path.dirname(os.path.abspath(folder)), "stage2")
    for key in KEYS:
        paths = [os.path.join(folder, f"results_{key}.json")]
        if key == "mixed_novam":                      # the Stage 2 control lives next door
            paths.append(os.path.join(sibling, f"results_{key}.json"))
        for path in paths:
            if os.path.exists(path):
                with open(path) as f:
                    runs[key] = json.load(f)
                break
    return runs


def recipe_of(r):
    """(training seed, consistency weight, speed perturbation) a results file says it used.
    Files from before Stage 3 do not carry these fields: they used the defaults."""
    c = r.get("config", {})
    return (c.get("train_seed", c.get("seed", BASE_SEED)),
            float(c.get("consistency", r.get("consistency", 0.0)) or 0.0),
            bool(c.get("speed_perturb", r.get("speed_perturb", False))))


def expected_recipe(key):
    return (4321 if key.endswith("seed4321") else BASE_SEED,
            "dist" in key.replace("seed4321", ""), key.endswith("_sp") or "_sp_" in key + "_")


def check_same_exam(runs, force):
    fatal, warn = [], []
    for field in ("split_hash", "trials_hash", "n_trials", "train_speakers", "test_speakers",
                  "epochs"):
        vals = {}
        for m, r in runs.items():
            vals.setdefault(r[field], []).append(m)
        if len(vals) > 1:
            fatal.append(f"{field} differs -> "
                         + "; ".join(f"{v}: {', '.join(k)}" for v, k in vals.items()))
    for m, r in runs.items():
        if not r.get("mixed"):
            fatal.append(f"{m} was not trained on mixed-length clips")
        if r.get("use_archive") or r.get("gate"):
            fatal.append(f"{m} was trained WITH the archive; Stage 3 is the no-archive recipe")
        if r.get("skipped_batches", 0):
            warn.append(f"{m} skipped {r['skipped_batches']} training batches")
        seed, cons, sp = recipe_of(r)
        e_seed, e_dist, e_sp = expected_recipe(m)
        if (seed != e_seed) or ((cons > 0) != e_dist) or (sp != e_sp):
            fatal.append(f"{m}: the file says seed {seed}, consistency {cons:g}, speed "
                         f"perturbation {sp}, which is not the recipe its name promises")
    for field, label in (("amp", "numeric precision"), ("gpu", "GPU model")):
        vals = {str(r[field]) for r in runs.values() if field in r}
        if len(vals) > 1:
            warn.append(f"{label} differs between the runs: {sorted(vals)}")
    if fatal and not force:
        print("\nREFUSING TO COMBINE:\n")
        for m in fatal + warn:
            print("  -", m)
        print("\nRe-run the odd one out, or pass --force (not recommended).")
        sys.exit(2)
    return fatal + warn


def eer(runs, k, te):
    return runs[k]["eer"][str(te)]["eer"]


def compare(runs, boots, v, c):
    """{te: (point difference, lo, hi)} for EER(v) - EER(c)."""
    out = {}
    for te in DURS:
        lo, hi = s2.ci(boots[te][v] - boots[te][c])
        out[te] = (eer(runs, v, te) - eer(runs, c, te), lo, hi)
    return out


def verdict(runs, boots, v):
    ctrls = [c for c in CONTROLS if c in runs]
    wins1, loses = [], []
    for c in ctrls:
        for te, (pt, lo, hi) in compare(runs, boots, v, c).items():
            if te == 1.0 and hi < 0 and pt <= -MIN_GAIN:
                wins1.append(c)
            if lo > 0:
                loses.append((te, c))
    if loses:
        why = "; ".join(f"worse than the {LABEL[c]} at {te:g} s" for te, c in loses)
        return "NOT SUPPORTED", why
    if len(ctrls) < len(CONTROLS):
        if wins1 == ctrls and ctrls:
            return "PENDING", "wins at 1 s so far, but the control rerun is missing"
        return "PENDING", "the control rerun is missing"
    if len(wins1) == len(ctrls):
        return "SUPPORTED", (f"at least {MIN_GAIN:g} points better at 1 s than both controls, "
                             "with intervals below zero, and worse nowhere")
    return "INCONCLUSIVE", "no win at 1 s that beats both controls, and no significant loss"


def draw(runs, boots, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink = "#1A1D21"
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ctrls = [c for c in CONTROLS if c in runs]
    if len(ctrls) == 2:                               # the band luck alone makes
        lo = [min(eer(runs, c, te) for c in ctrls) for te in DURS]
        hi = [max(eer(runs, c, te) for c in ctrls) for te in DURS]
        ax.fill_between(DURS, lo, hi, color="#9AA1A9", alpha=.25, lw=0,
                        label="between the two controls (luck alone)")
    for k in KEYS:
        if k not in runs:
            continue
        y = [eer(runs, k, te) for te in DURS]
        err = [[max(0.0, y[i] - s2.ci(boots[te][k])[0]) for i, te in enumerate(DURS)],
               [max(0.0, s2.ci(boots[te][k])[1] - y[i]) for i, te in enumerate(DURS)]]
        ax.errorbar(DURS, y, yerr=err, color=COLOR[k], marker="o", ms=6, capsize=3,
                    lw=2.2 if k in VARIANTS else 1.8,
                    ls="--" if k in CONTROLS else "-", label=LABEL[k])
    ax.set_xticks(DURS)
    ax.set_xticklabels([f"{d:g} s" for d in DURS])
    ax.set_xlabel("test length")
    ax.set_ylabel("EER (%)   lower is better")
    ax.set_title("Stage 3: all models trained on mixed 1-3 s clips, no archive "
                 "(bars: 95% interval over test trials)", loc="left", fontsize=10, color=ink)
    ax.grid(axis="y", alpha=.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "stage3_results.png"), dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    runs = load(args.folder)
    if not any(v in runs for v in VARIANTS) and "mixed_novam_seed4321" not in runs:
        sys.exit(f"No Stage 3 results_*.json files in {args.folder}")
    missing = [k for k in KEYS if k not in runs]
    print(f"found {len(runs)}/{len(KEYS)} runs: {', '.join(runs)}"
          + (f"   missing: {', '.join(missing)}" if missing else ""))

    problems = check_same_exam(runs, args.force)
    boots = s2.bootstrap(runs, args.boot)
    one = next(iter(runs.values()))
    signed, ci = s2.signed, s2.ci

    out = ["# Stage 3: long-to-short consistency and speed perturbation", "",
           f"{len(runs)} of {len(KEYS)} models, all trained on mixed 1-3 s clips with no archive and "
           f"tested on {one['n_trials']} trials from {one['test_speakers']} unseen speakers. "
           f"Fingerprints: split `{one['split_hash']}`, trials `{one['trials_hash']}`.", "",
           "### EER (%), with a 95% interval over the test trials", "",
           "| model | 1 s | 2 s | 3 s |", "|---|---:|---:|---:|"]
    for k in KEYS:
        if k in runs:
            cells = [f"{eer(runs, k, te):.2f} [{ci(boots[te][k])[0]:.2f}, {ci(boots[te][k])[1]:.2f}]"
                     for te in DURS]
            out.append(f"| {LABEL[k]} | " + " | ".join(cells) + " |")
        else:
            out.append(f"| {LABEL[k]} | - | - | - |")

    summary = {"min_gain": MIN_GAIN, "luck": None, "verdicts": {}, "differences": {}}
    out += ["", "### How much does luck alone move a number?", ""]
    if all(c in runs for c in CONTROLS):
        d = compare(runs, boots, CONTROLS[1], CONTROLS[0])
        out += ["The same recipe, retrained with another seed, minus the first control "
                "(a `*` means the whole interval is on one side of zero):", "",
                "| | 1 s | 2 s | 3 s |", "|---|---:|---:|---:|",
                "| control again minus control | " + " | ".join(
                    f"{signed(d[te][0])}{'*' if (d[te][2] < 0 or d[te][1] > 0) else ''} "
                    f"[{signed(d[te][1])}, {signed(d[te][2])}]" for te in DURS) + " |"]
        gap = {f"{te:g}": abs(d[te][0]) for te in DURS}
        summary["luck"] = gap
        out += ["", f"Luck alone moved the EER by {gap['1']:.2f} points at 1 s, {gap['2']:.2f} at 2 s "
                    f"and {gap['3']:.2f} at 3 s. "
                + ("That is as large as the gain asked for, so a single run could not be trusted "
                   "and both controls are needed." if gap["1"] >= MIN_GAIN else
                   "That is smaller than the gain asked for.")]
    else:
        out += ["The control rerun (`results_mixed_novam_seed4321.json`) or the first control "
                "(`results_mixed_novam.json`) is missing, so this cannot be measured yet."]

    out += ["", "### Each recipe against each control", "",
            "Difference in EER, recipe minus control; negative means the recipe is better. "
            "A `*` means the whole 95% interval is on one side of zero.", "",
            "| recipe | against | 1 s | 2 s | 3 s |", "|---|---|---:|---:|---:|"]
    for v in VARIANTS:
        if v not in runs:
            continue
        for c in CONTROLS:
            if c not in runs:
                continue
            d = compare(runs, boots, v, c)
            cells = []
            for te in DURS:
                pt, lo, hi = d[te]
                star = "*" if (hi < 0 or lo > 0) else ""
                cells.append(f"{signed(pt)}{star} [{signed(lo)}, {signed(hi)}]")
                summary["differences"][f"{v}-{c}@{te:g}s"] = dict(diff=pt, ci95=[lo, hi])
            out.append(f"| {LABEL[v]} | {LABEL[c]} | " + " | ".join(cells) + " |")

    out += ["", "### The pre-registered check", "",
            f"A recipe is SUPPORTED if it is at least {MIN_GAIN:g} points better at 1 s than "
            "both controls (interval below zero) and significantly worse nowhere.", "",
            "| recipe | verdict | why |", "|---|---|---|"]
    for v in VARIANTS:
        if v not in runs:
            continue
        name, why = verdict(runs, boots, v)
        summary["verdicts"][v] = dict(verdict=name, why=why)
        out.append(f"| {LABEL[v]} | **{name}** | {why} |")
    supported = [v for v, x in summary["verdicts"].items() if x["verdict"] == "SUPPORTED"]
    if supported:
        best = min(supported, key=lambda v: eer(runs, v, 1.0))
        headline = (f"**{len(supported)} of {len(summary['verdicts'])} recipes SUPPORTED. "
                    f"Best at 1 s: {LABEL[best]}, {eer(runs, best, 1.0):.2f}%.**")
    elif summary["verdicts"]:
        headline = "**No recipe is SUPPORTED** (" + ", ".join(
            f"{LABEL[v]}: {x['verdict']}" for v, x in summary["verdicts"].items()) + ")."
    else:
        headline = "**No recipe has been returned yet.**"
    out += ["", headline, "",
            "Three recipes were tried. If only one is SUPPORTED, and only just, repeat it with "
            "another training seed before believing it."]
    summary["headline"] = headline

    out += ["", "### What this does not cover", "",
            "- **Training luck.** The two controls measure it for the control recipe only; every "
            "other recipe is a single run.",
            f"- **Speaker luck.** Every trial comes from the same {one['test_speakers']} "
            "held-out speakers.",
            "- **Domain.** LibriSpeech is clean read speech, with far fewer speakers than the paper."]
    if problems:
        out += ["", "### Warnings", ""] + [f"- {p}" for p in problems]

    with open(os.path.join(args.folder, "STAGE3_RESULTS.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    with open(os.path.join(args.folder, "stage3_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    draw(runs, boots, args.folder)

    print("\n".join(out))
    print(f"\nwrote STAGE3_RESULTS.md, stage3_summary.json, stage3_results.png in {args.folder}")


if __name__ == "__main__":
    main()
