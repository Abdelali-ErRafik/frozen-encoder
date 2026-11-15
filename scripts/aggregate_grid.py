"""Combine the six grid runs into the teacher's tables and figures.

Put every results_train*_{vam,novam}.json (one per run, downloaded from Kaggle)
in one folder, then:

    python scripts/aggregate_grid.py  results/grid       (from the Implementation folder)

Writes, next to the JSON files:
    GRID_RESULTS.md      the two 3x3 tables, the archive effect, the checks
    grid_summary.json    the same numbers, machine-readable
    grid_lines.png       EER against test length, with vs without the archive
    grid_heatmaps.png    the 3x3 tables as heatmaps, plus the archive effect

Two safeguards, because four people produce the six files:
  * every run must have used the SAME speaker split and the SAME test trials
    (the fingerprints printed by the notebook). If not, the files are refused:
    comparing them would compare different exams.
  * the archive effect comes with a 95% interval from a PAIRED bootstrap over
    the test trials, so a gap that is inside the noise is not reported as a win.
    The interval covers the finite trial sample only. It does NOT cover the
    luck of one training seed or of which 40 speakers were held out.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

DURS = (1.0, 2.0, 3.0)


# ---------------------------------------------------------------- EER (fast)
def eer_fast(scores, labels):
    """EER in percent. Same definition as compute_eer in vam_ecapa_impl.py
    (the point where false-accept and false-reject rates cross), written for
    speed because the bootstrap calls it thousands of times."""
    order = np.argsort(-scores, kind="stable")
    lab = labels[order]
    tps = np.cumsum(lab)
    fps = np.cumsum(1 - lab)
    fnr = 1.0 - tps / tps[-1]
    fpr = fps / fps[-1]
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return 100.0 * (fpr[i] + fnr[i]) / 2.0


# ---------------------------------------------------------------- loading
def load_runs(folder):
    paths = sorted(glob.glob(os.path.join(folder, "results_train*_*.json")))
    runs = {}
    for p in paths:
        with open(p) as f:
            r = json.load(f)
        key = (float(r["train_seconds"]), bool(r["use_archive"]))
        if key in runs:
            sys.exit(f"Two files describe the same run {key}: "
                     f"{runs[key]['_path']} and {p}")
        r["_path"] = p
        runs[key] = r
    return runs


def check_comparable(runs, force):
    """All runs must share the exact exam. Mismatches are fatal; differences in
    hardware or numeric precision are warnings. Returns all messages."""
    fatal, warn = [], []
    for field in ("split_hash", "trials_hash", "n_trials",
                  "train_speakers", "test_speakers"):
        vals = {}
        for key, r in runs.items():
            vals.setdefault(r[field], []).append(name(key))
        if len(vals) > 1:
            detail = "; ".join(f"{v}: {', '.join(k)}" for v, k in vals.items())
            fatal.append(f"{field} differs between runs -> {detail}")
    for field, label in (("amp", "numeric precision (bf16 vs fp32)"),
                         ("gpu", "GPU model")):
        vals = {}
        for key, r in runs.items():
            if field in r:
                vals.setdefault(str(r[field]), []).append(name(key))
        if len(vals) > 1:
            detail = "; ".join(f"{v}: {', '.join(k)}" for v, k in vals.items())
            warn.append(f"{label} differs between runs -> {detail}. A difference "
                        "between two cells may then come from the hardware, "
                        "not from the archive or the training length.")
    for key, r in runs.items():
        if r.get("skipped_batches", 0):
            warn.append(f"{name(key)} skipped {r['skipped_batches']} "
                        "training batches (numerically unstable run)")
    if fatal and not force:
        print("\nREFUSING TO COMBINE: these runs were not tested on the same exam.\n")
        for m in fatal + warn:
            print("  -", m)
        print("\nEvery run must attach the SAME LibriSpeech dataset. Re-run the "
              "odd one out, or pass --force to combine anyway (not recommended).")
        sys.exit(2)
    return fatal + warn


def name(key):
    return f"train{key[0]:g}s_{'vam' if key[1] else 'novam'}"


# ---------------------------------------------------------------- statistics
def bootstrap(runs, n_boot, seed=0):
    """Per cell: 95% interval for each EER, and for (no-archive - archive)."""
    rng = np.random.default_rng(seed)
    out = {}
    for tr in DURS:
        a, b = runs.get((tr, True)), runs.get((tr, False))
        for te in DURS:
            if not a and not b:                    # run not back yet
                out[(tr, te)] = dict(vam_ci=None, novam_ci=None, delta_ci=None)
                continue
            sa = np.asarray(a["scores"][str(te)]) if a else None
            sb = np.asarray(b["scores"][str(te)]) if b else None
            lab = np.asarray((a or b)["labels"], dtype=np.int64)
            if a and b and not np.array_equal(a["labels"], b["labels"]):
                sys.exit("label order differs between runs: trials do not match")
            n = len(lab)
            ea, eb, de = [], [], []
            for _ in range(n_boot):
                idx = rng.integers(0, n, n)       # the SAME resample for both
                if lab[idx].min() == lab[idx].max():
                    continue
                x = eer_fast(sa[idx], lab[idx]) if a else None
                y = eer_fast(sb[idx], lab[idx]) if b else None
                if a:
                    ea.append(x)
                if b:
                    eb.append(y)
                if a and b:
                    de.append(y - x)
            pct = lambda v: [float(np.percentile(v, 2.5)),
                             float(np.percentile(v, 97.5))] if v else None
            out[(tr, te)] = dict(vam_ci=pct(ea), novam_ci=pct(eb), delta_ci=pct(de))
    return out


# ---------------------------------------------------------------- tables
def matrix(runs, use_archive):
    m = np.full((3, 3), np.nan)
    for i, tr in enumerate(DURS):
        r = runs.get((tr, use_archive))
        if r:
            for j, te in enumerate(DURS):
                m[i, j] = r["eer"][str(te)]["eer"]
    return m


def fmt(v, bold=False):
    s = "-" if np.isnan(v) else f"{v:.2f}"
    return f"**{s}**" if bold and s != "-" else s


def md_matrix(title, m, note=""):
    lines = [f"### {title}", "",
             "| trained on \\ tested at | 1 s | 2 s | 3 s |", "|---|---:|---:|---:|"]
    for i, tr in enumerate(DURS):
        cells = " | ".join(fmt(m[i, j], bold=(i == j)) for j in range(3))
        lines.append(f"| **{tr:g} s** | {cells} |")
    if note:
        lines += ["", note]
    return "\n".join(lines)


# ---------------------------------------------------------------- figures
def draw(runs, mv, mn, ci, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    teal, orange = "#0F766E", "#C2410C"          # colour-blind-safe pair
    ink, soft = "#1A1D21", "#585F68"

    # --- lines: one panel per training length ---------------------------
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.1), sharey=True)
    ymax = (float(np.nanmax([mv, mn])) * 1.18
            if not np.isnan([mv, mn]).all() else 1.0)
    ymax = max(ymax, 1.0)                  # never a zero-height axis
    for k, (ax, tr) in enumerate(zip(axes, DURS)):
        for m, color, lab, ls, mk, which in ((mv, teal, "with archive", "-", "o", "vam_ci"),
                                              (mn, orange, "without archive", "--", "s", "novam_ci")):
            y = m[k]
            if np.isnan(y).all():
                continue
            ax.plot(DURS, y, color=color, ls=ls, marker=mk, lw=2.2, ms=6, label=lab)
            lo = [y[j] - ci[(tr, te)][which][0] if ci[(tr, te)][which] else 0
                  for j, te in enumerate(DURS)]
            hi = [ci[(tr, te)][which][1] - y[j] if ci[(tr, te)][which] else 0
                  for j, te in enumerate(DURS)]
            ax.errorbar(DURS, y, yerr=[np.clip(lo, 0, None), np.clip(hi, 0, None)],
                        fmt="none", ecolor=color, elinewidth=1.2, capsize=3, alpha=.7)
        ax.axvline(tr, color=soft, lw=1, ls=":", alpha=.8)
        ax.text(tr + {1.0: 0.04, 2.0: 0.0, 3.0: -0.04}[tr], ymax * 0.985,
                "trained here", color=soft, fontsize=8, va="top",
                ha={1.0: "left", 2.0: "center", 3.0: "right"}[tr])
        ax.set_title(f"trained on {tr:g} s clips", color=ink, fontsize=11, loc="left")
        ax.set_xticks(DURS)
        ax.set_xticklabels([f"{d:g} s" for d in DURS])
        ax.set_xlabel("test length")
        ax.set_ylim(0, ymax)
        ax.grid(axis="y", alpha=.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("EER (%)   lower is better")
    axes[0].legend(frameon=False, loc="upper right", fontsize=9)
    fig.suptitle("Error against test length, with and without the Vector Archive "
                 "(bars: 95% interval over test trials)", x=0.01, ha="left",
                 fontsize=11, color=ink)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(outdir, "grid_lines.png"), dpi=160)
    plt.close(fig)

    # --- heatmaps -------------------------------------------------------
    delta = mn - mv
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0))
    vmax = np.nanmax([mv, mn]) if not np.isnan([mv, mn]).all() else 1
    def on(im, v):
        """white text on a dark cell, ink on a light one (by luminance)."""
        r, g, b = im.cmap(im.norm(v))[:3]
        return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.5 else ink

    spans = [("EER (%)  with archive", mv, "YlGnBu", 0, vmax),
             ("EER (%)  without archive", mn, "YlGnBu", 0, vmax)]
    for ax, (title, m, cmap, lo_, hi_) in zip(axes[:2], spans):
        im = ax.imshow(m, cmap=cmap, vmin=lo_, vmax=hi_)
        for i in range(3):
            for j in range(3):
                if not np.isnan(m[i, j]):
                    ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center",
                            fontsize=11, fontweight="bold" if i == j else "normal",
                            color=on(im, m[i, j]))
        ax.set_title(title, loc="left", fontsize=11, color=ink)
    dv = np.nanmax(np.abs(delta)) if not np.isnan(delta).all() else 1
    ax = axes[2]
    dim = ax.imshow(delta, cmap="PuOr", vmin=-dv, vmax=dv)
    for i in range(3):
        for j in range(3):
            if np.isnan(delta[i, j]):
                continue
            c = ci[(DURS[i], DURS[j])]["delta_ci"]
            sig = c is not None and (c[0] > 0 or c[1] < 0)
            ax.text(j, i, f"{delta[i, j]:+.2f}" + ("*" if sig else ""),
                    ha="center", va="center", fontsize=11,
                    color=on(dim, delta[i, j]),
                    fontweight="bold" if sig else "normal")
    ax.set_title("archive effect: without - with\n(+ = archive helps,  * = outside noise)",
                 loc="left", fontsize=10, color=ink)
    for ax in axes:
        ax.set_xticks(range(3))
        ax.set_xticklabels([f"{d:g} s" for d in DURS])
        ax.set_yticks(range(3))
        ax.set_yticklabels([f"{d:g} s" for d in DURS])
        ax.set_xlabel("tested at")
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("trained on")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "grid_heatmaps.png"), dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- the dial
def dial_section(runs, ci):
    """The archive dial: EER against archive strength, for every model that was
    trained with a plain archive. Returns (markdown lines, summary dict)."""
    have = [tr for tr in DURS if runs.get((tr, True)) and runs[(tr, True)].get("dial")]
    if not have:
        return [], {}

    lines = ["### The archive dial", "",
             "A model trained **with** the archive, tested with the archive's strength "
             "turned up or down at test time (1.0 is the paper, 0 is archive off). "
             "EER in percent; **bold** is the best strength for that test length. "
             "If the best strength differs between 1 s and 3 s, no single strength "
             "suits every clip, which is the case for a gated archive.", ""]
    summary, found = {}, 0
    for tr in have:
        dial = runs[(tr, True)]["dial"]
        keys = sorted(dial, key=float)
        best = {te: min(keys, key=lambda k: dial[k][str(te)]) for te in DURS}
        half = {te: (ci[(tr, te)]["vam_ci"][1] - ci[(tr, te)]["vam_ci"][0]) / 2
                for te in DURS}
        lines += [f"**Trained on {tr:g} s clips.** Trial noise is about "
                  + ", ".join(f"+/-{half[te]:.2f} at {te:g} s" for te in DURS) + ".", "",
                  "| strength | 1 s | 2 s | 3 s |", "|---:|---:|---:|---:|"]
        for k in keys:
            cells = [(f"**{dial[k][str(te)]:.2f}**" if k == best[te]
                      else f"{dial[k][str(te)]:.2f}") for te in DURS]
            tag = " (paper)" if float(k) == 1.0 else ""
            lines.append(f"| {float(k):g}{tag} | " + " | ".join(cells) + " |")
        gain3 = dial["1.0"]["3.0"] - dial[best[3.0]]["3.0"]
        pattern = (float(best[3.0]) < 1.0 and gain3 > half[3.0]
                   and float(best[1.0]) >= 1.0)
        found += int(pattern)
        lines += ["", "Best strength: "
                  + ", ".join(f"{float(best[te]):g} at {te:g} s" for te in DURS)
                  + f". Turning the archive down at 3 s gains {gain3:.2f} points over "
                  f"the paper's 1.0 (noise about +/-{half[3.0]:.2f}). "
                  + ("This is the pattern a gate would exploit."
                     if pattern else "This is not the pattern a gate would exploit."),
                  ""]
        summary[f"train{tr:g}s"] = dict(
            best={f"{te:g}": float(best[te]) for te in DURS},
            gain_at_3s=float(gain3), noise_3s=float(half[3.0]),
            gate_pattern=bool(pattern))

    lines += ["Pattern the gate relies on (a lower strength beats the paper's at 3 s by "
              "more than the noise, while full or higher strength is best at 1 s): "
              f"**found in {found} of {len(have)} runs.**", ""]
    return lines, summary


def draw_dial(runs, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    have = [tr for tr in DURS if runs.get((tr, True)) and runs[(tr, True)].get("dial")]
    if not have:
        return
    colors = {1.0: "#C2410C", 2.0: "#6D28D9", 3.0: "#0F766E"}   # colour-blind-safe
    ink, soft = "#1A1D21", "#585F68"
    fig, axes = plt.subplots(1, len(have), figsize=(4.4 * len(have) + 1, 4.0),
                             sharey=True, squeeze=False)
    for ax, tr in zip(axes[0], have):
        dial = runs[(tr, True)]["dial"]
        keys = sorted(dial, key=float)
        xs = [float(k) for k in keys]
        for te in DURS:
            ys = [dial[k][str(te)] for k in keys]
            ax.plot(xs, ys, color=colors[te], lw=2.2, marker="o", ms=5,
                    label=f"tested at {te:g} s")
            j = int(np.argmin(ys))
            ax.plot(xs[j], ys[j], "o", ms=13, mfc="none", mec=colors[te], mew=2)
        ax.axvline(1.0, color=soft, lw=1, ls=":")
        ax.text(1.0, ax.get_ylim()[1], " paper", color=soft, fontsize=8, va="top")
        ax.set_title(f"trained on {tr:g} s clips", loc="left", color=ink, fontsize=11)
        ax.set_xlabel("archive strength at test time")
        ax.grid(alpha=.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("EER (%)   lower is better")
    axes[0][0].legend(frameon=False, fontsize=9)
    fig.suptitle("The archive dial: does the best strength depend on clip length? "
                 "(ring = best strength)", x=0.01, ha="left", fontsize=11, color=ink)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(outdir, "grid_dial.png"), dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder", help="folder holding the results_*.json files")
    ap.add_argument("--boot", type=int, default=1000, help="bootstrap resamples")
    ap.add_argument("--force", action="store_true",
                    help="combine runs even if their fingerprints differ")
    args = ap.parse_args()

    runs = load_runs(args.folder)
    if not runs:
        sys.exit(f"No results_train*_*.json files in {args.folder}")

    have = sorted(name(k) for k in runs)
    want = [f"train{d:g}s_{v}" for d in DURS for v in ("vam", "novam")]
    missing = [w for w in want if w not in have]
    print(f"found {len(have)}/6 runs: {', '.join(have)}")
    if missing:
        print(f"missing: {', '.join(missing)}  (their cells will show '-')")

    problems = check_comparable(runs, args.force)
    for key, r in runs.items():
        if (r.get("dial_check") or 0) > 0.5:
            problems.append(f"{name(key)}: the dial's batched evaluation differs from "
                            f"its main results by {r['dial_check']:.2f} points, so its "
                            "dial should not be trusted")
    ci = bootstrap(runs, args.boot)
    mv, mn = matrix(runs, True), matrix(runs, False)
    delta = mn - mv

    one = next(iter(runs.values()))
    out = [
        "# Grid results: train length x test length, with and without the archive",
        "",
        f"{len(have)} of 6 runs. Every run: {one['train_speakers']} training speakers, "
        f"{one['test_speakers']} unseen test speakers, {one['n_trials']} trials, "
        f"{one['epochs']} epochs. Fingerprints: split `{one['split_hash']}`, "
        f"trials `{one['trials_hash']}` (identical across runs).",
        "",
        "EER in percent, lower is better. **Bold** = tested at the length it was "
        "trained on.", "",
        md_matrix("With the Vector Archive", mv), "",
        md_matrix("Without the Vector Archive (trained without it)", mn), "",
    ]

    # archive effect with intervals
    out += ["### What the archive does (EER without minus EER with)", "",
            "Positive means the archive helps. The interval is a paired bootstrap "
            f"over the {one['n_trials']} test trials ({args.boot} resamples).", "",
            "| trained on | tested at | without | with | effect | 95% interval | verdict |",
            "|---|---|---:|---:|---:|---|---|"]
    helps = hurts = unclear = 0
    cells = {}
    for i, tr in enumerate(DURS):
        for j, te in enumerate(DURS):
            if np.isnan(delta[i, j]):
                continue
            lo, hi = ci[(tr, te)]["delta_ci"]
            if lo > 0:
                verdict, helps = "archive helps", helps + 1
            elif hi < 0:
                verdict, hurts = "archive hurts", hurts + 1
            else:
                verdict, unclear = "inside the noise", unclear + 1
            out.append(f"| {tr:g} s | {te:g} s | {mn[i, j]:.2f} | {mv[i, j]:.2f} | "
                       f"{delta[i, j]:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {verdict} |")
            cells[f"{tr:g}->{te:g}"] = dict(
                eer_with=float(mv[i, j]), eer_without=float(mn[i, j]),
                effect=float(delta[i, j]), ci95=[lo, hi], verdict=verdict)
    if helps + hurts + unclear:
        out += ["", f"Across the cells compared: the archive helps in **{helps}**, "
                f"hurts in **{hurts}**, and is inside the noise in **{unclear}**.", ""]

    dial_md, dial_summary = dial_section(runs, ci)
    out += dial_md

    out += ["### What these intervals do not cover", "",
            "- **Training luck.** One training run per cell, one seed. A second run "
            "could move each number.",
            f"- **Speaker luck.** All trials come from the same {one['test_speakers']} "
            "held-out speakers.",
            "- **Domain.** LibriSpeech is clean read speech; the paper uses VoxCeleb. "
            "Compare the *pattern*, not the absolute values.", ""]
    if problems:
        out += ["### Warnings", ""] + [f"- {p}" for p in problems] + [""]

    with open(os.path.join(args.folder, "GRID_RESULTS.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    with open(os.path.join(args.folder, "grid_summary.json"), "w") as f:
        json.dump(dict(runs=have, missing=missing, cells=cells,
                       eer_with=mv.tolist(), eer_without=mn.tolist(),
                       split_hash=one["split_hash"], trials_hash=one["trials_hash"],
                       dial=dial_summary,
                       bootstrap_resamples=args.boot), f, indent=2)
    draw(runs, mv, mn, ci, args.folder)
    draw_dial(runs, args.folder)

    print("\n".join(out))
    print(f"\nwrote GRID_RESULTS.md, grid_summary.json, grid_lines.png, "
          f"grid_heatmaps.png" + (", grid_dial.png" if dial_summary else "")
          + f" in {args.folder}")


if __name__ == "__main__":
    main()
