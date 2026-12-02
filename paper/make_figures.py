"""Figure 1 of the article, drawn from the SAME numbers as the tables (paper_numbers.FIG), so it can never disagree.

    python paper/make_figures.py            (from the Implementation folder; needs matplotlib; ~1 min, it recomputes the bootstraps)
    python paper/make_figures.py --cached   (reuse figures/fig_data.json written by the last full run; for layout work only)

Form: paired difference in one-second EER with its 95 % bootstrap interval, one row per comparison (dot-and-interval,
a.k.a. forest plot), one axis per panel, zero line. One accent hue; a FILLED marker means the interval excludes zero, a
HOLLOW one means it includes zero (a second encoding, so the meaning never rests on colour alone). The accent is slot 1 of
the dataviz reference palette (#2a78d6); the palette validator passes it for contrast and lightness on a light surface.
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CACHE = os.path.join(HERE, "figures", "fig_data.json")
INK, INK2, GRID, ACCENT, REF = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6", "#8a8985"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "pdf.fonttype": 42, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK})


def data(cached):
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


def panel(ax, items, colors, groups, xlim, xlabel, cap_left=False):
    """items: (label, pt, lo, hi); groups: {first_row_index: caption}; y runs top to bottom."""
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
    ax.set_xlabel(xlabel, fontsize=7.5)
    for i, cap in groups.items():
        ax.text(xlim[0] + 0.06 if cap_left else xlim[1], ys[i] - 0.62, cap, fontsize=6.8, color=INK2,
                ha="left" if cap_left else "right", va="center", style="italic")


def main():
    fix, abl = data("--cached" in sys.argv)
    fig = plt.figure(figsize=(7.2, 3.0))
    a = fig.add_axes([0.205, 0.31, 0.285, 0.54])
    b = fig.add_axes([0.725, 0.31, 0.265, 0.54])

    # Panel A: the repair (eval minus train mode); negative = the repair lowers EER
    names = ["Mixed, seed 1234", "Mixed, seed 4321", "Direct (one pair)", "Archive model", "Direct model"]
    panel(a, [[n] + f[1:4] for n, f in zip(names, fix)], [ACCENT] * len(fix), {0: "English", 3: "French"},
          (-5.2, 0.8), "Δ one-second EER (points)\n← repair lowers EER", cap_left=True)

    # Panel B: one mechanism left active, minus all disabled; positive = that mechanism costs accuracy
    items = [[("All active" if r[0].startswith("All active") else r[0])] + r[1:4] for r in abl]
    cols = [REF if r[0].startswith("All active") else ACCENT for r in abl]
    seeds = [r[4] for r in abl]
    groups = {k: f"seed {seeds[k]}" for k in range(len(abl)) if k == 0 or seeds[k] != seeds[k - 1]}
    panel(b, items, cols, groups, (-0.8, 3.5), "Δ one-second EER (points)\n→ costs accuracy")

    fig.text(0.012, 0.93, "A   Repairing the encoder's mode (eval minus train)", fontsize=8, fontweight="bold", color=INK)
    fig.text(0.545, 0.93, "B   One mechanism left active, minus all off", fontsize=8, fontweight="bold", color=INK)
    fig.text(0.5, 0.025, "●  95 % interval excludes zero        ○  interval includes zero        "
             "(paired bootstrap on one-second trials; grey = all three mechanisms active)",
             ha="center", fontsize=6.8, color=INK2)
    out = os.path.join(HERE, "figures")
    fig.savefig(os.path.join(out, "fig_effects.pdf"))
    fig.savefig(os.path.join(out, "fig_effects.png"), dpi=170)
    print("wrote paper/figures/fig_effects.pdf and .png;", len(fix), "repair rows,", len(abl), "mechanism rows")


if __name__ == "__main__":
    main()
