"""All figures of the article, drawn from the raw result files (per-trial scores, labels, per-epoch training history), so no
plotted number is typed by hand.

    python paper/make_figures.py            (from the Implementation folder; needs matplotlib and scipy; ~1 min because it
                                             recomputes the paired bootstraps of Figure 3)
    python paper/make_figures.py --cached   (reuse figures/fig_data.json written by the last full run; layout work only)

Figures written to paper/figures/ (PDF for the manuscript, PNG for quick viewing):
    fig_effects    Figure 3  paired change in one-second EER in every matched pair (A) and per stochastic mechanism (B)
    fig_curves     Figure 4  EER against test duration (A) and DET curves at one second (B), every matched pair
    fig_training   Figure 5  training loss per epoch, every matched pair
    fig_mask       Figure 2  share of encoder frames covered by time masking against crop length (simulation)
and the macro file figures/fig_numbers.tex (numbers quoted in the prose that come from these figures).

Encoding rules (same in every figure): blue + solid line + circle = the repaired recipe (frozen encoder kept in evaluation
mode); vermillion + dashed line + square = the mismatched recipe (encoder in training mode). The two colours pass the
dataviz palette validator for colour-blind separation and contrast; the line style and marker repeat the meaning, so the
figures survive greyscale printing. A filled marker in the forest plots means the 95 % interval excludes zero.
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.stats import norm  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "figures")
CACHE = os.path.join(OUT, "fig_data.json")
INK, INK2, GRID, REF = "#0b0b0b", "#52514e", "#e4e3df", "#8a8985"
BLUE, RED = "#2a78d6", "#c2410c"        # repaired (eval mode) / mismatched (train mode)
MINUS = "−"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.7,
                     "xtick.major.width": 0.7, "ytick.major.width": 0.7, "legend.frameon": False})

# (panel title, group, train-mode file, eval-mode file, kind). 'direct' files keep the baseline under baseline_* keys.
S2, S3, S5, S6 = "results/stage2/", "results/stage3/", "results/stage5/", "results/stage6/"
FR = S5 + "french/"
PAIRS = [
    ("Mixed recipe\nseed 1234", "English", S2 + "results_mixed_novam.json", "results/team/results_mixed_novam_wavlmeval.json", "mixed"),
    ("Mixed recipe\nseed 4321", "English", S3 + "results_mixed_novam_seed4321.json", S5 + "results_mixed_novam_wavlmeval_seed4321.json", "mixed"),
    ("Direct recipe\n(1-s crops)", "English", S6 + "reference/results_frozen_direct_completion_short_1s.json",
     S6 + "results_frozen_direct_completion_short_1s_wavlmeval.json", "direct"),
    ("Archive model", "French", FR + "reference/results_mls_french_train1s_vam.json", FR + "results_mls_french_train1s_vam_wavlmeval.json", "french"),
    ("Direct model", "French", FR + "reference/results_mls_french_train1s_wavlm_ecapa.json",
     FR + "results_mls_french_train1s_wavlm_ecapa_wavlmeval.json", "french"),
]


def load(rel):
    return json.load(open(os.path.join(ROOT, rel), encoding="utf-8"))


def view(d, kind):
    """Uniform view of one result file: EER per duration, 1-s scores, labels and the per-epoch training loss."""
    if kind == "direct":
        eer, sc, hist = d["baseline_eer"], d["baseline_scores"], d["source_history"]
    else:
        eer, sc, hist = d["eer"], d["scores"], d["history"]
    key = lambda s: next(k for k in eer if float(k) == s)          # '1.0' in the English files, '1' in the French ones
    return {"eer": [eer[key(s)]["eer"] for s in (1.0, 2.0, 3.0)], "scores1": np.asarray(sc[key(1.0)]),
            "labels": np.asarray(d["labels"]), "loss": [h["loss"] for h in hist], "acc": [h["acc"] for h in hist]}


def pairs():
    out = []
    for title, grp, ftr, fev, kind in PAIRS:
        tr, ev = view(load(ftr), kind), view(load(fev), kind)
        if not (tr["labels"] == ev["labels"]).all() or len(tr["loss"]) != len(ev["loss"]):
            raise SystemExit(f"{title!r}: the two runs do not share the trial list or the number of epochs")
        out.append({"title": title, "group": grp, "tr": tr, "ev": ev})
    return out


def det(scores, labels):
    """False-alarm and miss rates over every threshold (scores sorted high to low)."""
    y = labels[np.argsort(-scores, kind="stable")]
    tp, fp = np.cumsum(y), np.cumsum(1 - y)
    return fp / (len(y) - y.sum()), 1 - tp / y.sum()


def tidy(ax, grid_axis="y"):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5, pad=2)


def legend_row(fig, y):
    h = [Line2D([0], [0], color=RED, ls=(0, (4, 2)), marker="s", ms=4, lw=1.3),
         Line2D([0], [0], color=BLUE, ls="-", marker="o", ms=4.2, lw=1.3)]
    fig.legend(h, ["frozen encoder left in training mode (mismatched recipe)",
                   "frozen encoder kept in evaluation mode (repaired recipe)"],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, y), fontsize=7, handlelength=2.6, columnspacing=2.4)


def group_brackets(fig, axes_row, y, pr):
    """'English' / 'French' captions with a thin rule above the panel titles."""
    for grp in ("English", "French"):
        ax = [a for a, p in zip(axes_row, pr) if p["group"] == grp]
        x0, x1 = ax[0].get_position().x0, ax[-1].get_position().x1
        fig.add_artist(Line2D([x0, x1], [y, y], color=INK2, lw=0.8, transform=fig.transFigure))
        fig.text((x0 + x1) / 2, y + 0.012, {"English": "English (LibriSpeech)", "French": "French (MLS)"}[grp],
                 ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=INK)


# ------------------------------------------------------------------------------------------------------------------
def fig_curves(pr):
    fig = plt.figure(figsize=(7.2, 3.95))
    gs = fig.add_gridspec(2, 5, left=0.065, right=0.995, top=0.835, bottom=0.215, wspace=0.34, hspace=0.62)
    top = [fig.add_subplot(gs[0, i]) for i in range(5)]
    bot = [fig.add_subplot(gs[1, i]) for i in range(5)]
    for i, (p, a, b) in enumerate(zip(pr, top, bot)):
        tr, ev = p["tr"]["eer"], p["ev"]["eer"]
        a.plot([1, 2, 3], tr, color=RED, ls=(0, (4, 2)), marker="s", ms=3.8, lw=1.3, zorder=3)
        a.plot([1, 2, 3], ev, color=BLUE, ls="-", marker="o", ms=4.0, lw=1.3, zorder=3)
        a.set_xlim(0.7, 3.3)
        a.set_ylim(0, max(tr) * 1.22)
        a.set_xticks([1, 2, 3])
        a.set_xticklabels(["1 s", "2 s", "3 s"])
        a.set_title(p["title"], fontsize=7.4, pad=3, linespacing=1.15)
        a.text(0.97, 0.95, "1 s: " + f"{ev[0] - tr[0]:+.2f}".replace("-", MINUS), color=BLUE, fontsize=7,
               fontweight="bold", va="top", ha="right", transform=a.transAxes)
        tidy(a)
        if i == 0:
            a.set_ylabel("EER (%)")
        # DET at one second, probit axes (a straight line = Gaussian scores)
        lo, hi = norm.ppf(0.004), norm.ppf(0.45)
        b.plot([lo, hi], [lo, hi], color=GRID, lw=0.9, zorder=1)
        for key, col, ls in (("tr", RED, (0, (4, 2))), ("ev", BLUE, "-")):
            fpr, fnr = det(p[key]["scores1"], p[key]["labels"])
            b.plot(norm.ppf(np.clip(fpr, 1e-4, 1 - 1e-4)), norm.ppf(np.clip(fnr, 1e-4, 1 - 1e-4)), color=col, ls=ls,
                   lw=1.2, zorder=3)
        ticks = [1, 2, 5, 10, 20, 40]
        b.set_xlim(lo, hi)
        b.set_ylim(lo, hi)
        b.set_xticks(norm.ppf(np.array(ticks) / 100))
        b.set_xticklabels([str(t) for t in ticks], fontsize=7)
        b.set_yticks(norm.ppf(np.array(ticks) / 100))
        b.set_yticklabels([str(t) if i == 0 else "" for t in ticks], fontsize=7)
        b.set_xlabel("False alarm (%)", fontsize=7, labelpad=2)
        if i == 0:
            b.set_ylabel("Miss (%)", fontsize=7, labelpad=2)
        b.set_aspect("equal", adjustable="box")
        tidy(b, "both")
    group_brackets(fig, top, 0.915, pr)
    fig.text(0.004, 0.955, "A", fontsize=9, fontweight="bold", color=INK)
    fig.text(0.004, 0.485, "B", fontsize=9, fontweight="bold", color=INK)
    legend_row(fig, 0.005)
    save(fig, "fig_curves")


def fig_training(pr):
    fig = plt.figure(figsize=(7.2, 2.4))
    gs = fig.add_gridspec(1, 5, left=0.065, right=0.995, top=0.665, bottom=0.30, wspace=0.14)
    axes = [fig.add_subplot(gs[0, i]) for i in range(5)]
    lower = 0
    for i, (p, a) in enumerate(zip(pr, axes)):
        ep = np.arange(1, len(p["tr"]["loss"]) + 1)
        a.plot(ep, p["tr"]["loss"], color=RED, ls=(0, (4, 2)), marker="s", ms=2.6, lw=1.2, zorder=3)
        a.plot(ep, p["ev"]["loss"], color=BLUE, ls="-", marker="o", ms=2.8, lw=1.2, zorder=3)
        a.set_yscale("log")
        a.set_ylim(0.05, 14)
        a.set_xlim(0.4, ep[-1] + 0.6)
        a.set_xticks([1, 4, 8, 12])
        a.set_title(p["title"], fontsize=7.4, pad=3, linespacing=1.15)
        a.set_xlabel("Epoch", fontsize=7, labelpad=2)
        a.set_yticks([0.1, 1, 10])
        a.set_yticklabels(["0.1", "1", "10"] if i == 0 else ["", "", ""])
        a.minorticks_off()
        if i == 0:
            a.set_ylabel("Training loss")
        tidy(a, "y")
        last_tr, last_ev = p["tr"]["loss"][-1], p["ev"]["loss"][-1]
        lower += last_ev < last_tr
        a.annotate(f"{last_tr:.2f}", (ep[-1], last_tr), xytext=(0, 4), textcoords="offset points", ha="right", fontsize=7,
                   color=RED, bbox=dict(fc="white", ec="none", pad=0.8))
        a.annotate(f"{last_ev:.2f}", (ep[-1], last_ev), xytext=(0, -9), textcoords="offset points", ha="right", fontsize=7,
                   color=BLUE, bbox=dict(fc="white", ec="none", pad=0.8))
    group_brackets(fig, axes, 0.855, pr)
    legend_row(fig, 0.005)
    save(fig, "fig_training")
    return lower, [(p["tr"]["loss"][-1], p["ev"]["loss"][-1]) for p in pr]


def fig_mask(secs=None):
    """Share of the encoder frames that WavLM-Base+ time masking covers, against crop length. Same procedure as
    paper_numbers.mask_fractions (transformers' _compute_mask_indices: spans of 10 frames, mask_time_prob 0.05,
    min_masks 2, spans may overlap), run on a denser grid of lengths. The nominal 5 % is what the setting asks for."""
    rng = np.random.default_rng(0)
    secs = secs or [0.8, 1, 1.5, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12]
    mean, p10, p90 = [], [], []
    for sec in secs:
        T = int((sec * 16000 - 400) // 320 + 1)
        fr = []
        for _ in range(1000):
            spans = max(2, int(0.05 * T / 10 + rng.random()))
            m = np.zeros(T, bool)
            for s in rng.choice(T - 9, spans, replace=False):
                m[s:s + 10] = True
            fr.append(100 * m.mean())
        mean.append(np.mean(fr)), p10.append(np.percentile(fr, 10)), p90.append(np.percentile(fr, 90))
    fig, ax = plt.subplots(figsize=(3.45, 2.3))
    fig.subplots_adjust(left=0.15, right=0.98, top=0.95, bottom=0.17)
    ax.fill_between(secs, p10, p90, color=RED, alpha=0.14, lw=0)
    ax.plot(secs, mean, color=RED, lw=1.4, zorder=3)
    ax.axhline(5, color=REF, lw=1.0, ls=(0, (5, 2.5)))
    ax.text(12.0, 5.8, "nominal 5 %", color=INK2, fontsize=7, ha="right", va="bottom")
    sys.path.insert(0, HERE)
    import paper_numbers as pn
    exact = {1: pn.mask_fractions()["One"][1], 2: pn.mask_fractions()["Two"][1], 3: pn.mask_fractions()["Three"][1]}
    for sec, dx in ((1, 0.35), (2, 0.35), (3, 0.35)):
        v = float(exact[sec])          # the same 2,000-draw simulation that produces the percentages quoted in the text
        ax.plot([sec], [v], marker="o", ms=4, color=RED, mec="white", mew=0.6, zorder=4)
        ax.text(sec + dx, v + 1.0, f"{v:.0f} %", color=INK, fontsize=7, fontweight="bold", va="bottom")
    ax.annotate("at least two spans\nin every crop", xy=(5.0, float(np.interp(5, secs, mean))), xytext=(6.2, 24),
                fontsize=7, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6), ha="left", va="center")
    ax.set_xlim(0.6, 12.2)
    ax.set_ylim(0, 56)
    ax.set_xlabel("Crop length (s)")
    ax.set_ylabel("Encoder frames masked (%)")
    ax.set_xticks([1, 2, 3, 4, 6, 8, 10, 12])
    tidy(ax, "y")
    save(fig, "fig_mask")


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    # no creation date in the PDF, so regenerating a figure from the same data gives the same bytes
    fig.savefig(os.path.join(OUT, name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=170)
    plt.close(fig)
    print("wrote paper/figures/" + name + ".pdf and .png")


# ------------------------------------------------------------------------------------------------------------------
def panel(ax, items, colors, groups, xlim, xlabel, cap_left=False):
    """Forest plot. items: (label, pt, lo, hi); groups: {first_row_index: caption}; y runs top to bottom."""
    ys, y = [], 0.0
    for i in range(len(items)):
        if i in groups and i > 0:
            y += 0.7
        ys.append(y)
        y += 1.0
    for yy, it, col in zip(ys, items, colors):
        _, pt, lo, hi = it[:4]
        sig = hi < 0 or lo > 0
        ax.plot([lo, hi], [yy, yy], color=col, lw=1.5, solid_capstyle="round", zorder=2)
        ax.plot([pt], [yy], marker="o", ms=5.6, mfc=col if sig else "white", mec=col, mew=1.4, zorder=3, ls="none")
    ax.axvline(0, color=REF, lw=0.9, ls=(0, (3, 3)), zorder=1)
    ax.set_yticks(ys)
    ax.set_yticklabels([it[0] for it in items])
    ax.set_ylim(max(ys) + 0.7, min(ys) - 0.95)
    ax.set_xlim(*xlim)
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(xlabel, fontsize=7.2)
    for i, cap in groups.items():
        ax.text(xlim[0] + 0.06 if cap_left else xlim[1], ys[i] - 0.62, cap, fontsize=7, color=INK2,
                ha="left" if cap_left else "right", va="center", style="italic")


def forest_data(cached):
    if cached and os.path.exists(CACHE):
        d = json.load(open(CACHE, encoding="utf-8"))
        return d["fix"], d["abl"]
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    sys.path.insert(0, HERE)
    import make_tables as mt
    import paper_numbers as pn
    found = mt.load()
    pn.build(found, mt.Boot(next(iter(found.values()))["labels"]))
    fix, abl = [list(x) for x in pn.FIG["fix"]], [list(x) for x in pn.FIG["abl"]]
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    json.dump({"fix": fix, "abl": abl}, open(CACHE, "w", encoding="utf-8"))
    return fix, abl


def fig_effects(cached):
    fix, abl = forest_data(cached)
    fig = plt.figure(figsize=(7.2, 3.95))
    a = fig.add_axes([0.235, 0.255, 0.255, 0.615])
    b = fig.add_axes([0.725, 0.255, 0.265, 0.615])
    cap = {"English": "English (LibriSpeech)", "French": "French (MLS)", "Other encoders": "Other encoders (French)"}
    groups_a = {i: cap[f[4]] for i, f in enumerate(fix) if i == 0 or f[4] != fix[i - 1][4]}
    panel(a, [list(f[:4]) for f in fix], [BLUE] * len(fix), groups_a, (-5.2, 0.8),
          "Δ one-second EER (points)\n← repair lowers EER", cap_left=True)
    items = [[("All active" if r[0].startswith("All active") else r[0])] + r[1:4] for r in abl]
    cols = [REF if r[0].startswith("All active") else RED for r in abl]
    seeds = [r[4] for r in abl]
    groups = {k: f"seed {seeds[k]}" for k in range(len(abl)) if k == 0 or seeds[k] != seeds[k - 1]}
    panel(b, items, cols, groups, (-0.8, 3.5), "Δ one-second EER (points)\n→ costs accuracy")
    fig.text(0.012, 0.935, "A   Repairing the encoder's mode (eval minus train)", fontsize=8, fontweight="bold", color=INK)
    fig.text(0.545, 0.935, "B   One mechanism left active, minus all off", fontsize=8, fontweight="bold", color=INK)
    fig.text(0.5, 0.02, "●  95 % interval excludes zero        ○  interval includes zero        "
             "(paired bootstrap on one-second trials; grey = all three mechanisms active)", ha="center", fontsize=7,
             color=INK2)
    save(fig, "fig_effects")
    return fix, abl


def det_share(p):
    """Share (%) of the false-alarm range 1-40 % (log grid) on which the repaired run's miss rate is below the mismatched
    run's, from the point-estimate DET curves of Figure 4B (no interval; a description of the curves, not a test)."""
    grid = np.geomspace(0.01, 0.40, 80)
    miss = {}
    for k in ("tr", "ev"):
        fpr, fnr = det(p[k]["scores1"], p[k]["labels"])
        miss[k] = np.interp(grid, fpr, fnr)
    return 100 * float((miss["ev"] < miss["tr"]).mean())


def main():
    cached = "--cached" in sys.argv
    pr = pairs()
    lower, finals = fig_training(pr)
    fig_curves(pr)
    fig_mask()
    fix, abl = fig_effects(cached)
    shares = [det_share(p) for p in pr]
    sig = sum(1 for r in fix if r[3] < 0 or r[2] > 0)               # repair rows whose 95 % interval excludes zero
    total = len(fix)                                                # every matched pair of Figure 3A
    words = {5: "all five", 4: "four of the five", 3: "three of the five", 2: "two of the five", 1: "one of the five"}
    names = ["MixA", "MixB", "Dir", "FrVam", "FrDir"]
    with open(os.path.join(OUT, "fig_numbers.tex"), "w", encoding="utf-8", newline="\n") as f:
        f.write("%% GENERATED by paper/make_figures.py. DO NOT EDIT. Numbers the prose quotes from Figures 3-5.\n"
                f"\\newcommand{{\\LossLowerPairs}}{{{words.get(int(lower), str(int(lower)) + ' of the five')}}}\n"
                f"\\newcommand{{\\LossLowerCount}}{{{int(lower)}}}\n"
                f"\\newcommand{{\\RepairSigPairs}}{{{'all ' + str(total) if sig == total else str(sig) + ' of the ' + str(total)}}}\n"
                f"\\newcommand{{\\RepairPairsTotal}}{{{total}}}\n"
                f"\\newcommand{{\\DetShareMin}}{{{int(np.floor(min(shares)))}}}\n")
        for n, (t, e) in zip(names, finals):
            f.write(f"\\newcommand{{\\Loss{n}Train}}{{{t:.2f}}}\n\\newcommand{{\\Loss{n}Eval}}{{{e:.2f}}}\n")
    print(f"final-epoch training loss lower in the repaired run in {int(lower)} of {len(pr)} pairs; {sig} of {len(fix)} repair "
          f"intervals exclude zero; repaired DET curve lower on {min(shares):.1f}-{max(shares):.1f} % of the 1-40 % false-alarm range;",
          len(abl), "mechanism rows")


if __name__ == "__main__":
    main()
