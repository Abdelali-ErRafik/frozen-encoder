"""Generate the paper's result tables as LaTeX, straight from the result JSONs.

Every number in the article comes from here, so a table can never disagree with the data.
Run it again after any new result lands; the .tex files it writes are \\input{} by main.tex.

    python paper/make_tables.py        (from the Implementation folder)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, HERE)
from aggregate_grid import eer_fast  # noqa: E402

DURS = ("1.0", "2.0", "3.0")
CELLS = {
    ("off", "train", 1234): "results/stage2/results_mixed_novam.json",
    ("off", "train", 4321): "results/stage3/results_mixed_novam_seed4321.json",
    ("on", "train", 1234): "results/stage2/results_mixed_vam.json",
    ("on", "train", 4321): "results/stage5/results_mixed_vam_seed4321.json",
    ("off", "eval", 1234): "results/team/results_mixed_novam_wavlmeval.json",
    ("off", "eval", 4321): "results/stage5/results_mixed_novam_wavlmeval_seed4321.json",
    ("on", "eval", 1234): "results/stage5/results_mixed_vam_wavlmeval.json",
    ("on", "eval", 4321): "results/stage5/results_mixed_vam_wavlmeval_seed4321.json",
}


def load():
    out = {}
    for cell, rel in CELLS.items():
        p = os.path.join(ROOT, rel)
        if os.path.exists(p):
            out[cell] = json.load(open(p, encoding="utf-8"))
    if not out:
        sys.exit("No result files found.")
    return out


class Boot:
    """Paired bootstrap: the same 1000 resamples for every system."""

    def __init__(self, labels, n=1000):
        self.lab = np.asarray(labels)
        rng = np.random.default_rng(0)
        self.idx = [i for i in (rng.integers(0, len(self.lab), len(self.lab)) for _ in range(n))
                    if self.lab[i].min() != self.lab[i].max()]
        self.cache = {}

    def eers(self, key, scores):
        if key not in self.cache:
            s = np.asarray(scores)
            self.cache[key] = np.array([eer_fast(s[i], self.lab[i]) for i in self.idx])
        return self.cache[key]

    def diff(self, a, b, te, found):
        da, db = found[a], found[b]
        d = self.eers((a, te), da["scores"][te]) - self.eers((b, te), db["scores"][te])
        lo, hi = np.percentile(d, [2.5, 97.5])
        pt = da["eer"][te]["eer"] - db["eer"][te]["eer"]
        return pt, lo, hi


def fmt_diff(t):
    import paper_numbers
    return paper_numbers.cell(*t)


def table_main(found):
    """The 2x2x2 grid: EER and minDCF at every test length."""
    rows = []
    for mode in ("train", "eval"):
        for arch in ("off", "on"):
            for seed in (1234, 4321):
                c = (arch, mode, seed)
                name = ("with archive" if arch == "on" else "no archive")
                modename = "train" if mode == "train" else "eval"
                tint = r"\rowcolor{misbg}" if mode == "train" else r"\rowcolor{fixbg}"
                if c not in found:
                    rows.append(f"{tint}{name} & {modename} & {seed} & " + " & ".join(["---"] * 6) + r" \\")
                    continue
                e = found[c]["eer"]
                vals = [f"{e[t]['eer']:.2f}" for t in DURS] + [f"{e[t]['minDCF']:.3f}" for t in DURS]
                rows.append(f"{tint}{name} & {modename} & {seed} & " + " & ".join(vals) + r" \\")
        if mode == "train":
            rows.append(r"\midrule")
    body = "\n".join(rows)
    return rf"""\begin{{table*}}[t]
\centering
\caption{{Speaker verification results on our LibriSpeech \texttt{{train-clean-100}} protocol
(211 training speakers, 40 unseen test speakers, 8{{,}}000 trials). ``WavLM mode'' is the mode of the
\emph{{frozen}} WavLM encoder during downstream training: red rows, training mode (the mismatched recipe); blue rows,
evaluation mode (the repaired recipe). EER in \%, minDCF with $P_\mathrm{{tar}}=0.05$. Lower is better throughout.}}
\label{{tab:main}}
\small\renewcommand{{\arraystretch}}{{1.12}}
\begin{{tabular}}{{llc rrr rrr}}
\toprule
& WavLM & & \multicolumn{{3}}{{c}}{{EER (\%)}} & \multicolumn{{3}}{{c}}{{minDCF}} \\
\cmidrule(lr){{4-6}} \cmidrule(lr){{7-9}}
Archive & mode & Seed & 1\,s & 2\,s & 3\,s & 1\,s & 2\,s & 3\,s \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table*}}
"""


def table_effects(found, B):
    """The two contrasts that carry the paper: the encoder mode, and the archive. The direct-recipe repair (one matched pair)
    is added from paper_numbers.FIG so that every value plotted in Figures 3 and 4 is also in a table."""
    import paper_numbers
    rows = []
    for seed in (1234, 4321):
        a, b = ("off", "eval", seed), ("off", "train", seed)
        if a in found and b in found:
            d = [fmt_diff(B.diff(a, b, t, found)) for t in DURS]
            rows.append(rf"Eval vs.\ train mode, mixed recipe & {seed} & " + " & ".join(d) + r" \\")
    if all(t in paper_numbers.FIG["dir"] for t in DURS):
        d = [fmt_diff(paper_numbers.FIG["dir"][t]) for t in DURS]
        rows.append(r"Eval vs.\ train mode, direct recipe & 1234 & " + " & ".join(d) + r" \\")
    rows.append(r"\midrule")
    for mode in ("eval", "train"):
        for seed in (1234, 4321):
            a, b = ("on", mode, seed), ("off", mode, seed)
            if a in found and b in found:
                d = [fmt_diff(B.diff(a, b, t, found)) for t in DURS]
                lbl = rf"Archive on vs.\ off, {mode} mode"
                rows.append(rf"{lbl} & {seed} & " + " & ".join(d) + r" \\")
    body = "\n".join(rows)
    return rf"""\begin{{table*}}[t]
\centering
\caption{{Paired differences in EER (percentage points) with 95\,\% bootstrap confidence intervals
(1{{,}}000 resamples, identical resamples across systems). Negative favours the first system. Mixed 1--3\,s recipe; the encoder-mode rows use no archive, the archive rows are within one mode.
\textsuperscript{{*}} marks intervals excluding zero. The direct-recipe row is seed 1234; the third seed of the mixed recipe and the
further seeds of the direct recipe are in Table~\ref{{tab:seeds}}. Differences are computed from unrounded EERs, so they can differ by 0.01 from the difference of the rounded
values in Table~\ref{{tab:main}}.}}
\label{{tab:effects}}
\small\renewcommand{{\arraystretch}}{{1.12}}
\begin{{tabular}}{{llccc}}
\toprule
Contrast & Seed & 1\,s & 2\,s & 3\,s \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table*}}
"""


def main():
    found = load()
    ref = next(iter(found.values()))
    for c, d in found.items():
        if d["labels"] != ref["labels"]:
            sys.exit(f"{c}: different trial order; refusing to build tables.")
        if (d.get("split_hash"), d.get("trials_hash")) != ("5d7e7a109892", "d3cf7dfe856e"):
            sys.exit(f"{c}: different evaluation protocol; refusing to build tables.")
    B = Boot(ref["labels"])
    import paper_numbers
    macros, tab_abl, tab_comp, tab_fr, tab_seeds, tab_enc = paper_numbers.build(found, B)
    for name, text in (("tab_main.tex", table_main(found)),
                       ("tab_effects.tex", table_effects(found, B)),
                       ("tab_ablation.tex", tab_abl),
                       ("tab_completion.tex", tab_comp),
                       ("tab_french.tex", tab_fr if tab_fr else "% French results not found: run scripts/aggregate_french.py\n"),
                       ("tab_seeds.tex", tab_seeds if tab_seeds else "% Stage 7 results not complete: run scripts/aggregate_stage7.py\n"),
                       ("tab_encoders.tex", tab_enc if tab_enc else "% Stage 8 results not complete: run scripts/aggregate_stage8.py\n"),
                       ("numbers.tex", macros.text())):
        p = os.path.join(HERE, name)
        open(p, "w", encoding="utf-8", newline="\n").write(text)
        print("wrote", os.path.relpath(p, ROOT))
    missing = [c for c in CELLS if c not in found]
    if missing:
        print("\nStill missing (shown as --- in the table):")
        for c in missing:
            print("  ", c, "->", CELLS[c])


if __name__ == "__main__":
    main()
