"""Figures for SUIVI_2026-11-26.md. Every number is read from the result JSONs.

    python docs/report/figures/suivi/make_suivi_figures.py      (from Implementation/)
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from aggregate_grid import eer_fast  # noqa: E402

R = lambda p: json.load(open(os.path.join(ROOT, p), encoding="utf-8"))
RUNS = [  # label, file, verdict
    ("control, seed 1234", "results/stage2/results_mixed_novam.json", "control"),
    ("control, seed 4321", "results/stage3/results_mixed_novam_seed4321.json", "control"),
    ("EMA (Abdelali)", "results/stage4/results_mixed_novam_ema.json", "INCONCLUSIVE"),
    ("4-head ensemble (Abdelali)", "results/stage4/results_mixed_novam_heads4.json", "INCONCLUSIVE"),
    ("student (Abdelali)", "results/stage4/results_mixed_novam_heads4_student.json", "INCONCLUSIVE"),
    ("LMFT (Mohamed)", "results/team/results_mixed_novam_lmft.json", "INCONCLUSIVE"),
    ("24 epochs (Ahmed)", "results/team/results_mixed_novam_ep24.json", "NOT SUPPORTED"),
    ("AS-norm (Mohamed)", "results/team/results_mixed_novam_asnorm.json", "INCONCLUSIVE"),
    ("LoRA (Ahmed)", "results/team/results_mixed_novam_lora8.json", "INCONCLUSIVE"),
    ("augmentation (Abdellah)", "results/team/results_mixed_novam_aug.json", "NOT SUPPORTED"),
    ("WavLM eval mode (Abdellah)", "results/team/results_mixed_novam_wavlmeval.json", "SUPPORTED"),
]
COL = {"control": "#8a8f98", "INCONCLUSIVE": "#c9a227", "NOT SUPPORTED": "#c0504d", "SUPPORTED": "#2e8b57"}
DURS = ("1.0", "2.0", "3.0")
data = {lab: R(f) for lab, f, _ in RUNS}
lab0 = np.asarray(data["control, seed 1234"]["labels"])
rng = np.random.default_rng(0)
IDX = [i for i in (rng.integers(0, len(lab0), len(lab0)) for _ in range(1000)) if lab0[i].min() != lab0[i].max()]
boot = {}  # (label, dur) -> array of bootstrap EERs, same resamples for every model
for lab, _, _ in RUNS:
    assert np.array_equal(np.asarray(data[lab]["labels"]), lab0)
    for te in DURS:
        s = np.asarray(data[lab]["scores"][te])
        boot[lab, te] = np.array([eer_fast(s[i], lab0[i]) for i in IDX])
eer = lambda lab, te: data[lab]["eer"][te]["eer"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

# ---- figure 1: every run at 1 s, with its interval
order = sorted(RUNS, key=lambda r: -eer(r[0], "1.0"))
fig, ax = plt.subplots(figsize=(9.5, 4.6))
for y, (lab, _, v) in enumerate(order):
    lo, hi = np.percentile(boot[lab, "1.0"], [2.5, 97.5])
    e = eer(lab, "1.0")
    ax.barh(y, e, color=COL[v], height=0.62)
    ax.plot([lo, hi], [y, y], color="#333", lw=1.2)
    ax.text(hi + 0.15, y, f"{e:.2f}", va="center", fontsize=9)
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
ax.axvline(7.51, color="#555", ls="--", lw=1)
ax.axvline(7.01, color="#2e8b57", ls=":", lw=1.2)
ax.set_yticks(range(len(order)), [r[0] for r in order])
ax.set_xlabel("EER % at 1 s (lower is better), black line = 95 % interval")
ax.set_xlim(0, 13)
ax.set_title("1-second test: every run so far")
handles = [Patch(color=c, label=v.lower()) for v, c in COL.items()]
handles += [Line2D([], [], color="#555", ls="--", label="better control (7.51)"),
            Line2D([], [], color="#2e8b57", ls=":", label="bar to clear (7.01)")]
ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig1_eer_1s.png"), dpi=150); plt.close(fig)

# ---- figure 2: each run minus the harder control (seed 4321), at 1, 2, 3 s
ref = "control, seed 4321"
runs2 = [r for r in RUNS if r[2] != "control"]
fig, axes = plt.subplots(1, 3, figsize=(10, 3.8), sharey=True)
for ax, te in zip(axes, DURS):
    for y, (lab, _, v) in enumerate(runs2):
        d = boot[lab, te] - boot[ref, te]
        lo, hi = np.percentile(d, [2.5, 97.5])
        pt = eer(lab, te) - eer(ref, te)
        ax.plot([lo, hi], [y, y], color=COL[v], lw=2)
        ax.plot(pt, y, "o", color=COL[v], ms=7, mec="white", mew=1.5)
    ax.axvline(0, color="#555", lw=1)
    ax.set_title(f"test {te[0]} s")
    ax.set_xlabel("minus control 4321 (pts)")
axes[0].set_yticks(range(len(runs2)), [r[0] for r in runs2])
axes[0].invert_yaxis()
fig.suptitle("Left of zero = better than the control. A line crossing zero = could be luck.", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig2_vs_control.png"), dpi=150); plt.close(fig)

# ---- figure 3: the ensemble against its own heads, and what it costs
h = data["4-head ensemble (Abdelali)"]
se = h["system_eer"]
names = ["head0", "head1", "head2", "head3", "ensemble"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4), gridspec_kw={"width_ratios": [2, 1]})
a1.bar(range(5), [se[n]["1.0"] for n in names], color=["#b8bcc4"] * 4 + ["#c9a227"], width=0.62)
for i, n in enumerate(names):
    a1.text(i, se[n]["1.0"] + 0.08, f"{se[n]['1.0']:.2f}", ha="center", fontsize=9)
a1.set_xticks(range(5), ["head 1", "head 2", "head 3", "head 4", "average\nof the 4"])
a1.set_ylabel("EER % at 1 s"); a1.set_ylim(6, 9.2)
a1.set_title("Averaging beats every single head (batched scores)")
ts = h["system_seconds"]
one = ts["head0"]                      # same reference as aggregate_stage4.py
a2.bar([0, 1, 2], [one, ts["ensemble"], 4 * one], color=["#b8bcc4", "#c9a227", "#e3e5e8"], width=0.62)
for i, v in enumerate([one, ts["ensemble"], 4 * one]):
    a2.text(i, v + 8, f"{v:.0f} s", ha="center", fontsize=9)
a2.set_xticks([0, 1, 2], ["1 head", "4 heads\n(ours)", "4 separate\nmodels"])
a2.set_ylabel("seconds to embed the test set")
a2.set_title(f"Cost x{ts['ensemble'] / one:.2f}, not x4")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig3_ensemble.png"), dpi=150); plt.close(fig)

# ---- figure 4: Mohamed's French experiment (separate exam)
F = "notebooks/runs/mohamed/Frernch/results/"
fv, fe = R(F + "results_mls_french_train1s_vam.json"), R(F + "results_mls_french_train1s_wavlm_ecapa.json")
off = {"1": 13.237, "2": 6.750, "3": 4.525}       # archive off: notebook log only, no JSON saved
fig, ax = plt.subplots(figsize=(7, 3.6))
x = np.arange(3); w = 0.26
ax.bar(x - w, [fv["eer"][k]["eer"] for k in "123"], w, color="#4a7ab8", label="VAM-ECAPA (archive on)")
ax.bar(x, [off[k] for k in "123"], w, color="#a9c1e0", hatch="//", edgecolor="white", label="archive off (log only)")
ax.bar(x + w, [fe["eer"][k]["eer"] for k in "123"], w, color="#8a8f98", label="plain WavLM + ECAPA")
ax.set_xticks(x, ["test 1 s", "test 2 s", "test 3 s"]); ax.set_ylabel("EER %")
ax.set_title("French (MLS), trained on 1 s clips: archive helps a little at 1 s, hurts at 3 s")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig4_french.png"), dpi=150); plt.close(fig)
print("wrote 4 figures in", HERE)


# ---- figures 5 and 6: every run at 1, 2 and 3 s, EER (with interval) and minDCF
from matplotlib.patches import Patch as _Patch


def three_panels(metric, fname, title, xlabel):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    order = sorted(RUNS, key=lambda r: -eer(r[0], "1.0"))      # same row order in every panel
    for ax, te in zip(axes, DURS):
        for y, (lab, _, v) in enumerate(order):
            val = data[lab]["eer"][te][metric]
            ax.barh(y, val, color=COL[v], height=0.62)
            right = val
            if metric == "eer":
                lo, hi = np.percentile(boot[lab, te], [2.5, 97.5])
                ax.plot([lo, hi], [y, y], color="#333", lw=1.1)
                right = hi
            ax.text(right + (0.02 * ax.get_xlim()[1] if False else 0), y, "", va="center")
            fmt = f"{val:.2f}" if metric == "eer" else f"{val:.3f}"
            ax.text(right, y, "  " + fmt, va="center", fontsize=8)
        ref = data["control, seed 4321"]["eer"][te][metric]
        ax.axvline(ref, color="#555", ls="--", lw=1)
        ax.set_title(f"test {te[0]} s")
        ax.set_xlabel(xlabel)
        ax.set_xlim(0, max(data[l]["eer"][te][metric] for l, _, _ in RUNS) * 1.3)
    axes[0].set_yticks(range(len(order)), [r[0] for r in order])
    handles = [_Patch(color=c, label=v.lower()) for v, c in COL.items()]
    handles.append(plt.Line2D([], [], color="#555", ls="--", label="better control (seed 4321)"))
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(HERE, fname), dpi=150)
    plt.close(fig)


three_panels("eer", "fig5_eer_all_lengths.png", "EER at every test length (lower is better, black line = 95 % range)", "EER %")
three_panels("minDCF", "fig6_mindcf_all_lengths.png", "minDCF at every test length (lower is better)", "minDCF")
print("wrote figures 5 and 6")

# ---- figure 7: the 2 x 2 at 1 s (archive off/on x WavLM noise on/fix), one dot per seed
CELLS = {  # (archive, mode, seed) -> file
    ("no Archive", "noise on (old)", 1234): "results/stage2/results_mixed_novam.json",
    ("no Archive", "noise on (old)", 4321): "results/stage3/results_mixed_novam_seed4321.json",
    ("no Archive", "fix", 1234): "results/team/results_mixed_novam_wavlmeval.json",
    ("no Archive", "fix", 4321): "results/stage5/results_mixed_novam_wavlmeval_seed4321.json",
    ("Archive", "noise on (old)", 1234): "results/stage2/results_mixed_vam.json",
    ("Archive", "fix", 1234): "results/stage5/results_mixed_vam_wavlmeval.json",
    ("Archive", "fix", 4321): "results/stage5/results_mixed_vam_wavlmeval_seed4321.json",
}
if os.path.exists(os.path.join(ROOT, "results/stage5/results_mixed_vam_seed4321.json")):
    CELLS[("Archive", "noise on (old)", 4321)] = "results/stage5/results_mixed_vam_seed4321.json"
groups = [("no Archive", "noise on (old)"), ("no Archive", "fix"), ("Archive", "noise on (old)"), ("Archive", "fix")]
GC = {"noise on (old)": "#c0504d", "fix": "#2e8b57"}
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for x, (arch, mode) in enumerate(groups):
    vals = []
    for seed, dx in ((1234, -0.08), (4321, 0.08)):
        f = CELLS.get((arch, mode, seed))
        if f is None:
            ax.text(x + dx, 6.0, "not run yet", rotation=90, ha="center", va="bottom", fontsize=8, color="#777")
            continue
        e = R(f)["eer"]["1.0"]["eer"]
        vals.append(e)
        ax.plot(x + dx, e, "o" if seed == 1234 else "s", color=GC[mode], ms=9, mec="white", mew=1.5)
        ax.text(x + dx + 0.13, e, f"{e:.2f}", va="center", fontsize=8.5)
    if vals:
        ax.plot([x - 0.2, x + 0.2], [np.mean(vals)] * 2, color="#333", lw=1.2)
ax.set_xticks(range(4), [f"{a}\n{m}" for a, m in groups], fontsize=9)
ax.set_ylabel("EER % at 1 s (lower is better)")
ax.set_ylim(5.5, 9)
ax.set_title("Stage 5: the fix helps, the Archive does not")
ax.legend(handles=[Line2D([], [], marker="o", color="#777", ls="", label="seed 1234"),
                   Line2D([], [], marker="s", color="#777", ls="", label="seed 4321"),
                   Line2D([], [], color="#333", lw=1.2, label="mean of the two seeds")],
          loc="upper right", fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig7_stage5.png"), dpi=150); plt.close(fig)
