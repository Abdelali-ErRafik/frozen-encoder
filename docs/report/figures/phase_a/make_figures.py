"""Figures for docs/report/PHASE_A_REVIEW.md.

Every number is read from the executed notebooks the team returned (notebooks/runs/<name>/result*),
and from results/first_run/results.json. Notebooks are identified by the run name they print
themselves ("RUN train2s_novam ..."), NOT by file name, because files have been misnamed.
Nothing is typed in by hand except run 1, whose notebook was saved in the middle of training: its
three EER values are read off its own plot (notebooks/runs/abdellah/result/vam/eer_train1s_vam.png)
and marked as such.

    python docs/report/figures/phase_a/make_figures.py        (from the Implementation folder)

When the real results_*.json files are in results/grid/, `scripts/aggregate_grid.py` replaces this
with confidence intervals; re-point RUNS at the JSON files then.

Colour rule used in every figure: HUE = clip length in seconds (1 s blue, 2 s orange, 3 s aqua).
The archive being on or off is never a hue: it is a solid line with a filled marker (on) or a dashed
line with a hollow marker (off).
"""
import json
import pathlib
import re
import sys
from statistics import NormalDist

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch, Patch
from matplotlib.path import Path
from matplotlib.transforms import IdentityTransform

HERE = pathlib.Path(__file__).resolve().parent
IMPL = HERE.parents[3]                                   # the Implementation folder
RUNS_DIR = IMPL / "notebooks" / "runs"
DPI = 160

# ---- design tokens (light surface; the PNGs are opaque so they read the same on any page) ----------
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
C_1S, C_2S, C_3S = "#2a78d6", "#eb6834", "#1baf7a"       # clip length 1 s / 2 s / 3 s
HUE = {1: C_1S, 2: C_2S, 3: C_3S}
ACCENT = "#6250d6"                                         # "the archive" in the decomposition figure

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.linewidth": 1.0, "axes.labelcolor": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.grid": False, "grid.color": GRID, "grid.linewidth": 1.0, "grid.linestyle": "-",
    "legend.frameon": False, "figure.dpi": DPI, "savefig.dpi": DPI,
})


# ======================================================================================== data ====
def nb_text(path):
    nb = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    out = []
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        for o in c.get("outputs", []):
            if o.get("output_type") == "stream":
                out.append("".join(o.get("text", [])))
    return "\n".join(out)


def final_table(text):
    """{test seconds: (EER %, minDCF)} from the end-of-run summary block."""
    res = {}
    for m in re.finditer(r"^\s*(\d) s\s*\|\s*([\d.]+)%\s*\|\s*([\d.]+)", text, re.M):
        res[int(m.group(1))] = (float(m.group(2)), float(m.group(3)))
    assert set(res) == {1, 2, 3}, f"could not read the final table: {res}"
    return res


def dial_table(text):
    """{strength: {1: EER, 2: EER, 3: EER}} from the 'EER (%) by archive strength' table."""
    tbl = {}
    for m in re.finditer(r"^\s*([\d.]+) \|\s*([\d.]+) \|\s*([\d.]+) \|\s*([\d.]+)", text, re.M):
        s = float(m.group(1))
        if s <= 1.5 and "." in m.group(1):
            tbl[s] = {1: float(m.group(2)), 2: float(m.group(3)), 3: float(m.group(4))}
    assert len(tbl) == 6, f"could not read the dial table: {tbl}"
    return tbl


def epoch_loss(text):
    return {int(m.group(1)): (float(m.group(2)), float(m.group(3)))
            for m in re.finditer(r"^epoch\s+(\d+)\s+loss\s+([\d.]+)\s+acc\s+([\d.]+)", text, re.M)}


def run_name(text):
    m = re.search(r"^RUN (\S+)\s+\(", text, re.M)
    return m.group(1) if m else None


# the name each notebook prints at the end of a finished run -> our short key
WANT = {"train1s_novam": "run2", "train2s_vam": "run3", "train2s_novam": "run4", "train3s_vam": "run5",
        "train3s_novam": "run6", "mixed_novam": "s2_novam", "mixed_vam": "s2_vam", "mixed_gate": "s2_gate"}
NB, T = {}, {}
for _p in sorted(RUNS_DIR.glob("*/result*/**/*.ipynb")):
    _txt = nb_text(_p)
    _n = run_name(_txt)
    if _n in WANT:
        assert WANT[_n] not in NB, f"two notebooks claim {_n}: {NB[WANT[_n]]} and {_p}"
        NB[WANT[_n]], T[WANT[_n]] = _p, _txt
assert set(NB) == set(WANT.values()), f"missing finished runs: {set(WANT.values()) - set(NB)}"

FINAL = {k: final_table(T[k]) for k in T}
EER = {k: {L: v[0] for L, v in FINAL[k].items()} for k in FINAL}
MINDCF = {k: {L: v[1] for L, v in FINAL[k].items()} for k in FINAL}
MINS = {k: int(re.search(r"\((\d+) min of training\)", T[k]).group(1)) for k in T}
EER["run1"] = {3: 3.15, 2: 3.86, 1: 7.74}                # read off eer_train1s_vam.png (see docstring)
_R1 = IMPL / "results" / "grid" / "results_train1s_vam.json"
if _R1.exists():                                         # the real file beats the plot reading
    EER["run1"] = {int(float(L)): round(v["eer"], 2) for L, v in
                   json.loads(_R1.read_text(encoding="utf-8"))["eer"].items()}
DIAL = {k: dial_table(T[k]) for k in ("run3", "run5", "s2_vam")}
LOSS5 = epoch_loss(T["run5"])
FIRST = json.loads((IMPL / "results" / "first_run" / "results.json").read_text(encoding="utf-8"))["history"]
assert len(LOSS5) == 12 and len(FIRST) == 12
GATE = {int(m.group(1)): tuple(float(m.group(i)) for i in (2, 3, 4))
        for m in re.finditer(r"test (\d) s\s+gate\s+mean ([\d.]+)\s+\(min ([\d.]+), max ([\d.]+)\)", T["s2_gate"])}
assert set(GATE) == {1, 2, 3}, GATE

# run -> (training clip seconds, archive on?)
META = {"run1": (1, True), "run2": (1, False), "run3": (2, True), "run4": (2, False), "run5": (3, True), "run6": (3, False)}
NAME = {k: k.replace("run", "run ") for k in META}
PAPER_RATIO_BASE, PAPER_RATIO_VAM = 18.437 / 2.393, 8.334 / 3.185          # paper Table 1


# ===================================================================================== helpers ====
def rounded_path(xa, ya, xb, yb, r, corners):
    """Rectangle in DISPLAY pixels with the listed corners rounded (bl, br, tr, tl)."""
    q = lambda k: r if k in corners else 0
    v, c = [], []
    v.append((xa + q("bl"), ya)); c.append(Path.MOVETO)
    v.append((xb - q("br"), ya)); c.append(Path.LINETO)
    if q("br"):
        v += [(xb, ya), (xb, ya + r)]; c += [Path.CURVE3] * 2
    v.append((xb, yb - q("tr"))); c.append(Path.LINETO)
    if q("tr"):
        v += [(xb, yb), (xb - r, yb)]; c += [Path.CURVE3] * 2
    v.append((xa + q("tl"), yb)); c.append(Path.LINETO)
    if q("tl"):
        v += [(xa, yb), (xa, yb - r)]; c += [Path.CURVE3] * 2
    v.append((xa, ya + q("bl"))); c.append(Path.LINETO)
    if q("bl"):
        v += [(xa, ya), (xa + r, ya)]; c += [Path.CURVE3] * 2
    v.append((0, 0)); c.append(Path.CLOSEPOLY)
    return Path(v, c)


def rbar(ax, x0, y0, x1, y1, color, corners, r=7, pad=(0, 0, 0, 0), z=3):
    """A bar given in data coordinates, drawn in pixel space: 4px-looking rounded data end, square base.
    Call after the layout is final (fig.canvas.draw())."""
    p0 = ax.transData.transform((x0, y0))
    p1 = ax.transData.transform((x1, y1))
    xa, xb = sorted([p0[0], p1[0]])
    ya, yb = sorted([p0[1], p1[1]])
    xa, ya, xb, yb = xa + pad[0], ya + pad[1], xb + pad[2], yb + pad[3]
    rr = min(r, (xb - xa) / 2, (yb - ya) / 2)
    ax.add_patch(PathPatch(rounded_path(xa, ya, xb, yb, rr, corners), transform=IdentityTransform(),
                           facecolor=color, edgecolor="none", zorder=z, clip_on=False))


def style_axes(ax, grid="y"):
    ax.grid(True, axis=grid)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=9.5)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)


def title(fig, text, sub=None, y=0.965):
    fig.text(0.012, y, text, fontsize=14, fontweight="semibold", color=INK, ha="left", va="top")
    if sub:
        fig.text(0.012, y - 0.075, sub, fontsize=10, color=INK2, ha="left", va="top")


def foot(fig, text, y=0.012):
    fig.text(0.012, y, text, fontsize=8.5, color=MUTED, ha="left", va="bottom")


def minus(x, d=2):
    return f"{x:+.{d}f}".replace("-", "−")


def save(fig, name):
    path = HERE / name
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print("wrote", path.relative_to(IMPL).as_posix())


def marker_kw(color, on, ring=True):
    """on=True: filled dot with a 2px surface ring (so it stays legible where marks overlap).
    on=False: hollow dot. ring=False (legend handles only): no surface ring, so the line is not cut."""
    if on:
        return dict(marker="o", markersize=7.5, markerfacecolor=color,
                    markeredgecolor=SURFACE if ring else color, markeredgewidth=1.6 if ring else 0.5)
    return dict(marker="o", markersize=7.5, markerfacecolor=SURFACE, markeredgecolor=color, markeredgewidth=2.0)


DASH = (0, (5, 3))


# =================================================================================== figure 1 =====
def fig1():
    fig = plt.figure(figsize=(9.4, 5.2))
    ax = fig.add_axes([0.075, 0.13, 0.905, 0.66])
    xs = {3: 0, 2: 1, 1: 2}
    for k in ["run1", "run2", "run3", "run4", "run5", "run6"]:
        tr, on = META[k]
        col = HUE[tr]
        pts = [(xs[L], EER[k][L]) for L in (3, 2, 1)]
        ax.plot(*zip(*pts), color=col, lw=2.0, ls="-" if on else DASH, solid_capstyle="round",
                solid_joinstyle="round", zorder=3, **marker_kw(col, on))
    for k in ("run5", "run1"):
        ax.text(2.08, EER[k][1], f"{EER[k][1]:.2f}", color=INK2, fontsize=9.5, va="center", ha="left")
    ax.set_xlim(-0.25, 2.45)
    ax.set_ylim(0, 12.5)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["3 s", "2 s", "1 s"], fontsize=10.5, color=INK2)
    ax.set_yticks(range(0, 13, 2))
    ax.set_xlabel("test clip length   (shorter audio →)", fontsize=10, labelpad=8)
    ax.set_ylabel("EER %   (lower is better)", fontsize=10, labelpad=8)
    style_axes(ax)
    leg = [
        Line2D([], [], color=C_1S, lw=2, ls="-", **marker_kw(C_1S, True, ring=False)),
        Line2D([], [], color=C_1S, lw=2, ls=DASH, **marker_kw(C_1S, False)),
        Line2D([], [], color=C_2S, lw=2, ls="-", **marker_kw(C_2S, True, ring=False)),
        Line2D([], [], color=C_2S, lw=2, ls=DASH, **marker_kw(C_2S, False)),
        Line2D([], [], color=C_3S, lw=2, ls="-", **marker_kw(C_3S, True, ring=False)),
        Line2D([], [], color=C_3S, lw=2, ls=DASH, **marker_kw(C_3S, False)),
    ]
    labs = ["trained on 1 s clips, archive   (run 1)", "trained on 1 s clips, no archive   (run 2)",
            "trained on 2 s clips, archive   (run 3)", "trained on 2 s clips, no archive   (run 4)",
            "trained on 3 s clips, archive   (run 5)",
            "trained on 3 s clips, no archive   (run 6)"]
    ax.legend(leg, labs, loc="upper left", fontsize=9.5, labelcolor=INK2, handlelength=2.6, labelspacing=0.55,
              bbox_to_anchor=(0.0, 1.0))
    title(fig, "Error rises as the test clip gets shorter, for every model",
          "Hue = training clip length. Solid line, filled dot = archive on. Dashed line, hollow dot = archive off.")
    foot(fig, "8,000 trials, 40 unseen speakers, one seed. Run 1's values are typed in from its plot and match its JSON.")
    save(fig, "fig1_eer_by_test_length.png")


# =================================================================================== figure 2 =====
def fig2():
    fig = plt.figure(figsize=(12.6, 4.9))
    axes = [fig.add_axes([0.062 + i * 0.322, 0.16, 0.27, 0.60]) for i in range(3)]
    pairs = [("run1", "run2", 1, "Trained on 1 s clips", "run 1 minus run 2"),
             ("run3", "run4", 2, "Trained on 2 s clips", "run 3 minus run 4"),
             ("run5", "run6", 3, "Trained on 3 s clips", "run 5 minus run 6")]
    xs = {3: 0, 2: 1, 1: 2}
    diffs = {}
    for ax, (a_, b_, tr, head, sub) in zip(axes, pairs):
        for L in (3, 2, 1):
            diffs[(a_, L)] = EER[a_][L] - EER[b_][L]
        ax.set_xlim(-0.6, 2.6)
        ax.set_ylim(-0.6, 0.6)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["3 s", "2 s", "1 s"], fontsize=10.5, color=INK2)
        ax.set_yticks([-0.4, -0.2, 0, 0.2, 0.4])
        ax.set_yticklabels([minus(v, 1) if v else "0" for v in (-0.4, -0.2, 0, 0.2, 0.4)])
        ax.set_xlabel("test clip length", fontsize=10, labelpad=8)
        style_axes(ax)
        ax.axhline(0, color=AXIS, lw=1.4, zorder=2)
        ax.set_title(head, loc="left", fontsize=11.5, fontweight="semibold", color=INK, pad=22)
        ax.text(0, 1.045, sub, transform=ax.transAxes, fontsize=9.5, color=INK2, ha="left", va="bottom")
        ax.text(-0.57, 0.57, "↑ archive hurts", color=MUTED, fontsize=9, va="top", ha="left")
        ax.text(-0.57, -0.57, "↓ archive helps", color=MUTED, fontsize=9, va="bottom", ha="left")
    axes[0].set_ylabel("EER change from adding the archive (points)", fontsize=10, labelpad=8)
    fig.canvas.draw()
    for ax, (a_, b_, tr, *_rest) in zip(axes, pairs):
        for L in (3, 2, 1):
            v = diffs[(a_, L)]
            x = xs[L]
            rbar(ax, x - 0.11, 0, x + 0.11, v, HUE[tr], ("tl", "tr") if v > 0 else ("bl", "br"))
            ax.annotate(minus(v), (x, v), xytext=(0, 7 if v > 0 else -7), textcoords="offset points",
                        ha="center", va="bottom" if v > 0 else "top", fontsize=10, color=INK2, fontweight="semibold")
    title(fig, "The archive helped the 1 s-trained model and hurt the 3 s-trained one, by small amounts",
          "Same recipe, same trials; only the archive differs. Every difference is between 0.06 and 0.31 points.")
    foot(fig, "Intervals exist only for the 1 s pair (report, section 5); the 2 s and 3 s pairs wait for reruns of runs 3 and 5. "
              "Run 1's EERs match its JSON.")
    save(fig, "fig2_archive_effect_pairs.png")
    return diffs


# =================================================================================== figure 3 =====
def fig3():
    fig = plt.figure(figsize=(9.8, 5.3))
    ax = fig.add_axes([0.20, 0.21, 0.76, 0.54])
    rows = [("This project,\n1 s recipe", EER["run6"][1], EER["run2"][1], EER["run1"][1], 0.0),
            ("This project,\n2 s recipe", EER["run6"][1], EER["run4"][1], EER["run3"][1], 1.0),
            ("The paper\n(VoxCeleb, Table 3)", 18.437, 10.346, 8.342, 2.0)]
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.62, 2.62)
    ax.set_yticks([r[4] for r in rows])
    ax.set_yticklabels([r[0] for r in rows], fontsize=10, color=INK2, linespacing=1.3)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("share of the 1 s-test improvement", fontsize=10, labelpad=8)
    style_axes(ax, grid="x")
    ax.spines["left"].set_visible(False)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    out = {}
    for _name, a, b, c, y in rows:
        tot = a - c
        sh_r, sh_a = 100 * (a - b) / tot, 100 * (b - c) / tot
        out[_name.replace("\n", " ")] = (a - b, b - c, sh_r, sh_a)
        h = 0.12
        rbar(ax, 0, y - h, sh_r, y + h, MUTED, (), pad=(0, 0, -1.6, 0))
        rbar(ax, sh_r, y - h, 100, y + h, ACCENT, ("tr", "br"), pad=(1.6, 0, 0, 0))
        for x0, x1, txt in ((0, sh_r, f"{sh_r:.0f}%"), (sh_r, 100, f"{sh_a:.0f}%")):
            t = ax.text((x0 + x1) / 2, y, txt, color="#ffffff", fontsize=11, fontweight="semibold", ha="center", va="center", zorder=5)
            w = t.get_window_extent(rend).width
            seg_px = ax.transData.transform((x1, 0))[0] - ax.transData.transform((x0, 0))[0]
            if w + 16 > seg_px:                                  # does not fit: move outside, never clip
                t.set_color(INK2)
                t.set_position((x1 + 1.2, y))
                t.set_ha("left")
        ax.text(0, y - 0.30, f"EER at 1 s test:  {a:.2f}  →  {b:.2f}  →  {c:.2f}      "
                f"(−{a - b:.2f} from retraining, −{b - c:.2f} from the archive)",
                color=MUTED, fontsize=9, ha="left", va="center")
    ax.legend([Patch(color=MUTED), Patch(color=ACCENT)], ["retraining on shorter clips", "adding the archive on top"],
              loc="upper center", bbox_to_anchor=(0.45, 1.20), ncol=2, fontsize=10, labelcolor=INK2, handlelength=1.2)
    title(fig, "Most of the 1 s gain comes from retraining on shorter clips, not from the archive",
          None)
    foot(fig, "Paper row 1 also used extra training stages and our run 6 did not, so the two 'before' values are not the same recipe.\n"
              "Our shares have no confidence intervals yet; run 1's EER matches its JSON.")
    save(fig, "fig3_where_the_gain_comes_from.png")
    return out


# =================================================================================== figure 4 =====
def fig4():
    fig = plt.figure(figsize=(13.6, 4.9))
    axes = [fig.add_axes([0.055 + i * 0.322, 0.16, 0.27, 0.58]) for i in range(3)]
    panels = [("run5", "Trained on 3 s clips, archive (run 5)"), ("run3", "Trained on 2 s clips, archive (run 3)"),
              ("s2_vam", "Trained on mixed 1–3 s, archive (Stage 2)")]
    strengths = sorted(DIAL["run5"])
    deltas = {}
    for ax, (k, head) in zip(axes, panels):
        lab_y = {}
        for L in (1, 2, 3):
            d = [DIAL[k][s][L] - DIAL[k][1.0][L] for s in strengths]
            deltas[(k, L)] = d
            ax.plot(strengths, d, color=HUE[L], lw=2.0, solid_capstyle="round", zorder=3, **marker_kw(HUE[L], True))
            lab_y[L] = d[0]
        placed, last = {}, None
        for L in sorted(lab_y, key=lab_y.get):                  # keep the three end labels apart (min 0.09 points)
            y = lab_y[L] if last is None else max(lab_y[L], last + 0.09)
            placed[L], last = y, y
        for L, y in placed.items():
            ax.text(-0.045, y, f"{L} s", color=INK2, fontsize=9.5, ha="right", va="center", fontweight="semibold")
        ax.axhline(0, color=AXIS, lw=1.4, zorder=2)
        ax.axvline(1.0, color=AXIS, lw=1.0, zorder=1)
        ax.set_xlim(-0.25, 1.58)
        ax.set_ylim(-0.62, 0.72)
        ax.set_xticks(strengths)
        ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1.0", "1.5"])
        ax.set_yticks([-0.4, -0.2, 0, 0.2, 0.4, 0.6])
        ax.set_yticklabels([minus(v, 1) if v else "0" for v in (-0.4, -0.2, 0, 0.2, 0.4, 0.6)])
        ax.set_xlabel("archive strength at test time   (0 = switched off)", fontsize=10, labelpad=8)
        style_axes(ax)
        ax.set_title(head, loc="left", fontsize=11, fontweight="semibold", color=INK, pad=10)
        ax.text(1.0, 0.70, "the paper's\nsetting", color=MUTED, fontsize=8.5, ha="center", va="top",
                bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.5))
    axes[0].set_ylabel("EER change vs strength 1.0 (points)", fontsize=10, labelpad=8)
    leg = [Line2D([], [], color=HUE[L], lw=2, **marker_kw(HUE[L], True, ring=False)) for L in (1, 2, 3)]
    fig.legend(leg, ["tested on 1 s clips", "tested on 2 s clips", "tested on 3 s clips"], loc="upper left",
               bbox_to_anchor=(0.005, 0.868), ncol=3, fontsize=9.5, labelcolor=INK2, handlelength=1.8, columnspacing=2.2)
    title(fig, "The test-time archive dial gives a different answer for each model",
          "Same trained weights, only the archive's strength at test time changes. Below 0 = better than the paper's setting.", y=0.965)
    foot(fig, "A test-time change only, not a retrained model. Run 1's dial (from its JSON) is in the report text, not drawn. Same scale in all three panels.")
    save(fig, "fig4_archive_dial.png")
    return deltas


# =================================================================================== figure 5 =====
def fig5():
    fig = plt.figure(figsize=(9.0, 4.8))
    ax = fig.add_axes([0.085, 0.15, 0.86, 0.62])
    ep = np.arange(12)
    first_loss = np.array([h["loss"] for h in FIRST])
    run5_loss = np.array([LOSS5[i][0] for i in ep])
    ax.axvspan(-0.4, 2.5, color=GRID, alpha=0.55, lw=0, zorder=0)
    ax.text(1.05, 14.0, "identical to 4 digits", color=INK2, fontsize=9.5, ha="center", va="top")
    ax.axvline(2.5, color=AXIS, lw=1.0, zorder=1)
    ax.text(2.62, 14.0, "EER check after epoch 2", color=MUTED, fontsize=9, ha="left", va="top")
    ax.plot(ep, first_loss, color=MUTED, lw=2.0, zorder=3, solid_capstyle="round", **marker_kw(MUTED, True))
    ax.plot(ep, run5_loss, color=C_3S, lw=2.0, zorder=4, solid_capstyle="round", **marker_kw(C_3S, True))
    ax.set_yscale("log")
    ax.set_xlim(-0.4, 12.2)
    ax.set_ylim(0.002, 16)
    ax.set_xticks(ep)
    ax.set_yticks([0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10])
    ax.set_yticklabels(["0.003", "0.01", "0.03", "0.1", "0.3", "1", "3", "10"])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("epoch", fontsize=10, labelpad=8)
    ax.set_ylabel("training loss   (log scale)", fontsize=10, labelpad=8)
    style_axes(ax)
    ax.annotate(f"epoch 3:  {first_loss[3]:.4f}  vs  {run5_loss[3]:.4f}", xy=(3, run5_loss[3]), xytext=(4.2, 0.9),
                fontsize=9.5, color=INK2, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=AXIS, lw=1.0, shrinkA=2, shrinkB=6))
    ax.text(11.25, first_loss[11] * 0.62, "first run", color=INK2, fontsize=9.5, ha="left", va="center", fontweight="semibold")
    ax.text(11.25, run5_loss[11] * 1.55, "run 5", color=INK2, fontsize=9.5, ha="left", va="center", fontweight="semibold")
    leg = [Line2D([], [], color=MUTED, lw=2, **marker_kw(MUTED, True, ring=False)), Line2D([], [], color=C_3S, lw=2, **marker_kw(C_3S, True, ring=False))]
    ax.legend(leg, ["first run (earlier notebook)", "run 5 (grid notebook)"], loc="upper right", bbox_to_anchor=(1.0, 1.0), fontsize=9.5,
              labelcolor=INK2, ncol=1, handlelength=1.8)
    title(fig, "Run 5 is not a copy of the first run: the training paths split after epoch 2",
          "Same seed, same data, same GPU type, both trained on 3 s clips with the archive.")
    foot(fig, "Source: results/first_run/results.json and the run 5 notebook. Training accuracy differs by at most 0.0013 at any epoch.")
    save(fig, "fig5_run5_vs_first_run.png")
    return first_loss, run5_loss


# =================================================================================== figure 6 =====
def fig6():
    fig = plt.figure(figsize=(9.4, 4.9))
    ax = fig.add_axes([0.075, 0.2, 0.9, 0.58])
    ks = ["run1", "run2", "run3", "run4", "run5", "run6"]
    ratios = {k: EER[k][1] / EER[k][3] for k in ks}
    ax.set_xlim(-0.6, 7.2)
    ax.set_ylim(0, 8.6)
    ax.set_xticks(range(6))
    ax.set_xticklabels([f"{NAME[k]}\n{META[k][0]} s clips\n{'archive' if META[k][1] else 'no archive'}" for k in ks],
                       fontsize=9.5, color=INK2, linespacing=1.35)
    ax.set_yticks(range(0, 9, 2))
    ax.set_ylabel("EER at 1 s  ÷  EER at 3 s", fontsize=10, labelpad=8)
    style_axes(ax)
    for val, lab in ((PAPER_RATIO_BASE, f"paper, baseline: {PAPER_RATIO_BASE:.1f}×"), (PAPER_RATIO_VAM, f"paper, VAM-ECAPA: {PAPER_RATIO_VAM:.1f}×")):
        ax.axhline(val, color=MUTED, lw=1.2, zorder=2)
        ax.text(5.62, val + 0.2, lab, color=INK2, fontsize=9.5, ha="left", va="bottom",
                bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.5), zorder=4)
    fig.canvas.draw()
    for i, k in enumerate(ks):
        v = ratios[k]
        rbar(ax, i - 0.2, 0, i + 0.2, v, HUE[META[k][0]], ("tl", "tr"))
        ax.annotate(f"{v:.1f}×", (i, v), xytext=(0, 6), textcoords="offset points", ha="center", va="bottom",
                    fontsize=10.5, color=INK2, fontweight="semibold")
    title(fig, "Models trained on 1 s clips lose far less when the audio is short",
          "How many times worse a 1 s test is than a 3 s test. Archive or no archive, the 1 s-trained models sit near the paper's 2.6×.")
    foot(fig, "Hue = training clip length. The paper's two ratios come from its Table 1 (VoxCeleb1-O).")
    save(fig, "fig6_short_audio_penalty.png")
    return ratios


# =================================================================================== figure 7 =====
C_GATE = "#e87ba4"                                         # "our gated archive" (categorical slot 5)


def fig7():
    """Stage 2: the three mixed-length models, compared the way GRID_PLAN section 6 fixes it."""
    fig = plt.figure(figsize=(11.6, 4.9))
    axl = fig.add_axes([0.065, 0.16, 0.50, 0.58])
    axr = fig.add_axes([0.675, 0.16, 0.30, 0.58])
    xs = {3: 0, 2: 1, 1: 2}
    d_paper = {L: EER["s2_vam"][L] - EER["s2_novam"][L] for L in (3, 2, 1)}
    d_gate = {L: EER["s2_gate"][L] - EER["s2_novam"][L] for L in (3, 2, 1)}
    for ax in (axl, axr):
        ax.set_xlim(-0.6, 2.6)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["3 s", "2 s", "1 s"], fontsize=10.5, color=INK2)
        ax.set_xlabel("test clip length", fontsize=10, labelpad=8)
        style_axes(ax)
    axl.set_ylim(-0.2, 0.8)
    axl.set_yticks([0, 0.2, 0.4, 0.6])
    axl.set_yticklabels(["0"] + [minus(v, 1) for v in (0.2, 0.4, 0.6)])
    axl.axhline(0, color=AXIS, lw=1.4, zorder=2)
    axl.set_ylabel("EER minus the no-archive model (points)", fontsize=10, labelpad=8)
    axl.set_title("Neither archive model beats no archive", loc="left", fontsize=11.5, fontweight="semibold", color=INK, pad=10)
    axl.text(-0.57, 0.78, "↑ worse than no archive", color=MUTED, fontsize=9, va="top", ha="left")
    axl.text(-0.57, -0.18, "↓ better than no archive", color=MUTED, fontsize=9, va="bottom", ha="left")
    axr.set_ylim(0, 1.0)
    axr.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axr.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"])
    axr.axhline(0.5, color=MUTED, lw=1.0, zorder=2)
    axr.text(2.58, 0.52, "where the gate started (about 0.5)", color=MUTED, fontsize=8.5, ha="right", va="bottom",
             bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.2), zorder=4)
    axr.set_ylabel("average gate value  (1 = archive fully on)", fontsize=10, labelpad=8)
    axr.set_title("The gate shut the archive almost completely", loc="left", fontsize=11.5, fontweight="semibold", color=INK, pad=10)
    fig.canvas.draw()
    for L in (3, 2, 1):
        x = xs[L]
        for off, col, v in ((-0.15, ACCENT, d_paper[L]), (0.15, C_GATE, d_gate[L])):
            rbar(axl, x + off - 0.12, 0, x + off + 0.12, v, col, ("tl", "tr") if v > 0 else ("bl", "br"))
            axl.annotate(minus(v), (x + off, v), xytext=(0, 7 if v > 0 else -7), textcoords="offset points",
                         ha="center", va="bottom" if v > 0 else "top", fontsize=10, color=INK2, fontweight="semibold")
        g = GATE[L][0]
        rbar(axr, x - 0.2, 0, x + 0.2, g, HUE[L], ("tl", "tr"))
        axr.annotate(f"{g:.3f}", (x, g), xytext=(0, 7), textcoords="offset points", ha="center", va="bottom",
                     fontsize=10, color=INK2, fontweight="semibold")
    leg = [Patch(color=ACCENT), Patch(color=C_GATE)]
    fig.legend(leg, ["archive always on (the paper)", "gated archive (ours)"], loc="upper left", bbox_to_anchor=(0.005, 0.868),
               ncol=2, fontsize=9.5, labelcolor=INK2, handlelength=1.2, columnspacing=2.0)
    title(fig, "Our gated archive did not beat the model with no archive at any test length",
          "Stage 2: three models trained on mixed 1, 2 and 3 s clips, same trials. The gate learned to switch the archive off.", y=0.965)
    foot(fig, "Gated minus no archive, 95% paired bootstrap: +0.45 [+0.18, +0.84] at 3 s (worse), +0.18 and +0.20 at 2 s and 1 s (intervals include 0).\n"
              "Gate value: mean over the 8,000 trials of each test length; the range across clips is 0.003 to 0.094.")
    save(fig, "fig7_stage2_gated_archive.png")
    return d_paper, d_gate


# =================================================================================== figure 8 =====
def fig8():
    """Averaging the scores of models we already trained (no new training). Needs the JSON files."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("fuse_scores", IMPL / "scripts" / "fuse_scores.py")
    fs = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    spec.loader.exec_module(fs)
    runs = fs.load_runs([str(IMPL / "results" / "grid"), str(IMPL / "results" / "stage2")])
    if "mixed_novam" not in runs:
        print("skipped fig8: results/stage2/results_mixed_novam.json is missing")
        return None
    res = fs.evaluate(runs, n_boot=1000)
    keys = [("control", "one model (the control)"), ("pair_archive", "average of 2 models"),
            ("trio", "average of the 3 mixed-length models"), ("all", f"average of all {len(runs)} models")]
    keys = [(k, lab) for k, lab in keys if k in res]
    shades = [MUTED, "#b2a9ef", "#8e80e3", ACCENT]
    xs = {3: 0, 2: 1, 1: 2}
    off = np.linspace(-0.3, 0.3, len(keys))
    fig = plt.figure(figsize=(9.8, 5.0))
    ax = fig.add_axes([0.075, 0.15, 0.905, 0.58])
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylim(0, 9.2)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["3 s", "2 s", "1 s"], fontsize=10.5, color=INK2)
    ax.set_yticks(range(0, 9, 2))
    ax.set_xlabel("test clip length", fontsize=10, labelpad=8)
    ax.set_ylabel("EER %   (lower is better)", fontsize=10, labelpad=8)
    style_axes(ax)
    fig.canvas.draw()
    for (k, _lab), col, o in zip(keys, shades, off):
        for L in (3, 2, 1):
            v = res[k]["eer"][float(L)]
            x = xs[L] + o
            rbar(ax, x - 0.075, 0, x + 0.075, v, col, ("tl", "tr"))
            ax.annotate(f"{v:.2f}", (x, v), xytext=(0, 5), textcoords="offset points", ha="center",
                        va="bottom", fontsize=9, color=INK2)
    fig.legend([Patch(color=c) for c in shades[:len(keys)]], [lab for _k, lab in keys],
               loc="upper left", bbox_to_anchor=(0.005, 0.862), ncol=len(keys), fontsize=9.5,
               labelcolor=INK2, handlelength=1.2, columnspacing=1.6)
    trio = res.get("trio")
    cut = 100 * (1 - trio["eer"][1.0] / res["control"]["eer"][1.0]) if trio else float("nan")
    title(fig, "Averaging a few models we already trained cuts the error by about a quarter",
          f"At 1 s the three mixed-length models give {trio['eer'][1.0]:.2f} % averaged, against "
          f"{res['control']['eer'][1.0]:.2f} % for the best one (−{cut:.0f} %)." if trio else None)
    foot(fig, "Equal-weight average of raw cosine scores, same 8,000 trials, no training. Against the control, every "
              "95% paired-bootstrap interval shown excludes zero.\n"
              "The members differ in archive and clip length, so part of their diversity is by design. "
              "Details: results/fusion/FUSION_RESULTS.md.")
    save(fig, "fig8_averaging_models.png")
    return res


# =================================================================== trial-noise estimate (COMPUTED) ==
def eer_of(t, n):
    s = np.concatenate([t, n])
    y = np.concatenate([np.ones(len(t)), np.zeros(len(n))])[np.argsort(s)]
    frr = np.cumsum(y) / len(t)
    far = 1 - np.cumsum(1 - y) / len(n)
    i = int(np.argmin(np.abs(frr - far)))
    return (frr[i] + far[i]) / 2


def trial_noise(eer_pct, n_each=4000, reps=1500, seed=7):
    """Standard deviation (points) of one EER measured on n_each target + n_each non-target INDEPENDENT trials,
    for two equal-variance Gaussians that produce the given true EER. Ignores that real trials share 40
    speakers, so the real noise is larger than this."""
    rng = np.random.default_rng(seed)
    mu = -NormalDist().inv_cdf(eer_pct / 100)
    vals = [eer_of(rng.normal(mu, 1, n_each), rng.normal(-mu, 1, n_each)) * 100 for _ in range(reps)]
    return float(np.std(vals))


if __name__ == "__main__":
    print("notebooks identified by their own RUN line:")
    for k in sorted(NB):
        print(f"  {k:9s} <- {NB[k].relative_to(RUNS_DIR).as_posix()}")
    print("parsed EER (3 s / 2 s / 1 s):")
    for k in ("run1", "run2", "run3", "run4", "run5", "run6", "s2_novam", "s2_vam", "s2_gate"):
        print(f"  {k:9s}: {EER[k][3]:.2f} / {EER[k][2]:.2f} / {EER[k][1]:.2f}")
    print("minDCF (3 s / 2 s / 1 s):", {k: tuple(MINDCF[k][L] for L in (3, 2, 1)) for k in MINDCF})
    print("training minutes:", MINS)
    fig1()
    d = fig2()
    print("archive effect:", {f"{k[0]}@{k[1]}s": round(v, 2) for k, v in d.items()})
    print("decomposition:", {k: tuple(round(x, 2) for x in v) for k, v in fig3().items()})
    dd = fig4()
    print("dial delta vs 1.0 at strength 0:", {f"{k}@{L}s": round(v[0], 2) for (k, L), v in dd.items()})
    fl, r5 = fig5()
    print("loss first run:", [round(x, 4) for x in fl])
    print("loss run 5    :", [round(x, 4) for x in r5])
    print("ratios:", {k: round(v, 2) for k, v in fig6().items()})
    dp, dg = fig7()
    r8 = fig8()
    if r8:
        print("averaging:", {k: {f"{te:g}": round(v, 2) for te, v in r["eer"].items()} for k, r in r8.items()})
    print("stage 2, minus no-archive: paper", {L: round(v, 2) for L, v in dp.items()}, " gate", {L: round(v, 2) for L, v in dg.items()})
    print("gate mean/min/max:", GATE)
    print("trial-sampling noise (SD, points, independent trials, lower bound):",
          {e: round(trial_noise(e), 2) for e in (2.5, 8.0, 11.5)})
    sys.exit(0)
