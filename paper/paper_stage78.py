"""Stage 7 and Stage 8 results as LaTeX macros and tables for the paper (called by paper_numbers.build()).

Stage 7 (scripts/aggregate_stage7.py): the repair at three training seeds in three settings (rules S1, S2) and the time-masking arm
without the forced minimum of two masked spans (rule M1).  Stage 8 (scripts/aggregate_stage8.py): the same repair for three
other frozen encoders on French (rules E1, E2).

The decision rules and every pair check live in those two aggregation scripts; this module CALLS them (so a file the aggregator
refuses is refused here too) and only adds the numbers and the LaTeX around them. Nothing here is typed by hand.
"""
import re

import numpy as np

import paper_numbers as pn
from paper_numbers import DNAME, ab, ci, cell, sg

# aggregate_stage7 family name -> (macro tag, label in Figure 3, label in Table seeds)
FAM = {
    "English, mixed recipe (archive off)": ("Mix", "Mixed recipe", "English, mixed recipe, no archive"),
    "English, direct recipe (1-s crops)": ("Dir", "Direct recipe", "English, direct recipe"),
    "French, plain WavLM + ECAPA": ("Fr", "Direct model", "French, direct model"),
}
LET = {1234: "A", 4321: "B", 2026: "C"}
ENCTAG = {"hubert": "Hub", "wav2vec2": "Wav", "wavlmlarge": "Lrg"}


def _count_words(k, n):
    return f"all {pn.NUMW[n]}" if k == n else ("none" if k == 0 else f"{pn.NUMW[k]} of the {pn.NUMW[n]}")


def stage7(M):
    """Returns (LaTeX table of the seeds, {seed: (ablation-table row, (point, low, high))} for the 0-span arm), or (None, {})."""
    import aggregate_stage7 as a7
    from aggregate_stage6 import Boot

    bad, sink = [], []
    verdict = {fam: a7.s1_family(fam, files, sink, bad) for fam, files in a7.FAMILIES.items()}
    if bad:
        raise SystemExit("Stage 7 pair refused: " + "; ".join(bad))
    if any(v == "PENDING" for v in verdict.values()):
        for tag, _, _ in FAM.values():
            M.put(f"SeedOk{tag}", pn.PEND)
        return None, {}
    for fam, v in verdict.items():
        pn.VERDICTS["S1 " + {"Mix": "mixed", "Dir": "direct", "Fr": "French"}[FAM[fam][0]]] = v
    pn.VERDICTS["S2"] = a7.s2(verdict)

    rows, allabs, nfam_ok = [], [], 0
    for fam, files in a7.FAMILIES.items():
        tag, flab, tlab = FAM[fam]
        ds, trs, evs, B = [], [], [], None
        for seed in a7.SEEDS:
            (tf, tb), (ef, eb) = files[seed]
            tr, ev = a7.view(a7.load(tf), tb), a7.view(a7.load(ef), eb)
            B = B or Boot(tr["labels"])
            if tr["labels"] != B.lab.tolist() or ev["labels"] != B.lab.tolist():
                raise SystemExit(f"{fam} seed {seed}: the trial list differs inside the family")
            let = LET[seed]
            cells = []
            for te, dn in DNAME.items():
                t = B.diff((f"{tag}{seed}ev{te}", ev["scores"][te], ev["eer"][te]),
                           (f"{tag}{seed}tr{te}", tr["scores"][te], tr["eer"][te]))
                M.put(f"SeedFix{tag}{let}{dn}", sg(t[0]))
                if te == "1.0":
                    M.put(f"SeedFix{tag}{let}Abs", ab(t[0]))
                    M.put(f"SeedFix{tag}{let}ci", ci(t[1], t[2]))
                    ds.append(t[0])
                    pn._FIX[(tag, seed)] = t
                cells.append(cell(*t))
            e_tr, e_ev = tr["eer"]["1.0"], ev["eer"]["1.0"]
            trs.append(e_tr)
            evs.append(e_ev)
            M.put(f"SeedEer{tag}{let}Train", f"{e_tr:.2f}")
            M.put(f"SeedEer{tag}{let}Eval", f"{e_ev:.2f}")
            rows.append((tlab if seed == a7.SEEDS[0] else "", seed, f"{e_tr:.2f}", f"{e_ev:.2f}", cells))
        # cross-check against the older code paths (the same pairs computed in paper_numbers.build and french())
        for seed in (1234, 4321):
            old = pn._OLD.get((tag, seed))
            if old and sg(old[0]) != sg(pn._FIX[(tag, seed)][0]):
                raise SystemExit(f"{fam} seed {seed}: Stage 7 and the older code disagree ({old[0]} vs {pn._FIX[(tag, seed)][0]})")
        n_ok = sum(d <= -0.5 for d in ds)      # the interval part of the rule is checked by the aggregator (verdict above)
        nfam_ok += verdict[fam] == "ROBUST"
        M.put(f"SeedMean{tag}Abs", ab(np.mean(ds)))
        M.put(f"SeedSd{tag}", f"{np.std(ds, ddof=1):.2f}")
        M.put(f"SeedMin{tag}Abs", ab(max(ds)))      # the smallest effect (closest to zero)
        M.put(f"SeedMax{tag}Abs", ab(min(ds)))      # the largest effect
        M.put(f"SeedOk{tag}", _count_words(n_ok, len(ds)))
        allabs += [abs(d) for d in ds]
        rows.append(("mean over seeds (SD)", "", f"{np.mean(trs):.2f}", f"{np.mean(evs):.2f}",
                     [f"\\ensuremath{{{np.mean(ds):+.2f}}}\\,({np.std(ds, ddof=1):.2f})", "", ""], True))
    M.put("SeedAbsMin", f"{min(allabs):.2f}")
    M.put("SeedAbsMax", f"{max(allabs):.2f}")
    M.put("SeedFamRobust", _count_words(nfam_ok, len(verdict)))
    M.put("SeedPairs", pn.NUMW[len(allabs)])

    # ---- the 0-span arm ------------------------------------------------------------------------------------------------
    bad2 = []
    mm = a7.m1(sink, bad2)
    if bad2:
        raise SystemExit("Stage 7 masking arm refused: " + "; ".join(bad2))
    for seed, v in mm["per_seed"].items():
        pn.VERDICTS[f"M1 {seed}"] = v
    pn.VERDICTS["M1"] = mm["overall"]
    min0 = {}
    for seed, (f0, f2, foff, fon) in a7.MASKMIN.items():
        z, d2, off, on = (a7.load(x) for x in (f0, f2, foff, fon))
        if z is None:
            M.put(f"MaskMinEer{LET[seed]}", pn.PEND)
            continue
        B = Boot(z["labels"])
        S = lambda t_, d: (f"m1/{seed}/{t_}", d["scores"]["1.0"], d["eer"]["1.0"]["eer"])
        dm, vo = B.diff(S("z", z), S("d2", d2)), B.diff(S("z", z), S("off", off))
        gap = on["eer"]["1.0"]["eer"] - off["eer"]["1.0"]["eer"]
        share = 100 * (z["eer"]["1.0"]["eer"] - off["eer"]["1.0"]["eer"]) / gap
        let = LET[seed]
        M.put(f"MaskMinEer{let}", f"{z['eer']['1.0']['eer']:.2f}")
        M.put(f"MaskMinDefault{let}", f"{d2['eer']['1.0']['eer']:.2f}")
        M.put(f"MaskMinVsDefault{let}", sg(dm[0]))
        M.put(f"MaskMinVsDefault{let}Abs", ab(dm[0]))
        M.put(f"MaskMinVsDefault{let}ci", ci(dm[1], dm[2]))
        M.put(f"MaskMinVsOff{let}", sg(vo[0]))
        M.put(f"MaskMinVsOff{let}ci", ci(vo[1], vo[2]))
        M.put(f"MaskMinShare{let}", f"{share:.0f}")
        e3 = " & ".join(f"{z['eer'][t_]['eer']:.2f}" for t_ in pn.DURS)
        sh = f"{share:.0f}".replace("-", "$-$")        # a true minus sign for the share of the gap
        lab = "no-minimum masking only (0 spans)" + ("" if seed == 1234 else f", seed {seed}")
        min0[seed] = (f"{lab} & {e3} & {cell(*vo)} & {sh}\\,\\% \\\\", vo)
    M.put("MaskMinOverall", {"SUPPORTED": "supported", "PARTLY": "partly supported", "NOT SUPPORTED": "not supported"}
          .get(mm["overall"].split(" (")[0], mm["overall"]))
    return table_seeds(rows), min0


def table_seeds(rows):
    body = []
    for r in rows:
        if len(r) == 6:        # the mean (SD) row of a family
            lab, _, e_tr, e_ev, cells, _ = r
            body.append(rf"\emph{{{lab}}} & & {e_tr} & {e_ev} & " + " & ".join(cells) + r" \\")
            body.append(r"\midrule")
            continue
        lab, seed, e_tr, e_ev, cells = r
        body.append(rf"{lab} & {seed} & {e_tr} & {e_ev} & " + " & ".join(cells) + r" \\")
    body[-1] = r"\bottomrule"
    body = "\n".join(body)
    return rf"""\begin{{table*}}[t]
\centering
\caption{{Three training seeds in three settings. EER (\%) at one second with the frozen encoder left in training mode and kept
in evaluation mode, and the paired difference (eval minus train mode, percentage points; 95\,\% bootstrap interval of 1{{,}}000
resamples of the trials; \textsuperscript{{*}} marks intervals excluding zero). Every pair differs only in the encoder's mode and
shares its seed, data and trial list. The seeds 1234 and 4321 of the mixed recipe and seed 1234 of the other two settings repeat
Tables~\ref{{tab:effects}} and \ref{{tab:french}}; the other rows are new runs. The last row of each block
gives the mean of the three differences and, in brackets, their standard deviation over the seeds, the measured training-seed
spread.}}
\label{{tab:seeds}}
\small\renewcommand{{\arraystretch}}{{1.12}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{l c rr rrr}}
\toprule
 & & \multicolumn{{2}}{{c}}{{1\,s EER (\%)}} & \multicolumn{{3}}{{c}}{{Eval minus train mode}} \\
\cmidrule(lr){{3-4}} \cmidrule(lr){{5-7}}
Setting & Seed & train mode & eval mode & 1\,s & 2\,s & 3\,s \\
\midrule
{body}
\end{{tabular}}}}
\end{{table*}}
"""


def stage8(M):
    """The three other encoders on French. Returns the LaTeX table, or None when a file is missing."""
    import aggregate_french as agf
    import aggregate_stage8 as a8
    from aggregate_stage6 import Boot

    ref_tr, ref_ev = agf.load(a8.REF_TRAIN), agf.load(a8.REF_EVAL)
    if ref_tr is None or ref_ev is None:
        return None
    pairs, bad = {}, []
    for tag in a8.ENC:
        f_tr, f_ev = a8.files(tag)
        tr, ev = agf.load(f_tr), agf.load(f_ev)
        if tr is None or ev is None:
            M.put("EncOk", pn.PEND)
            return None
        a8.check_pair(tag, tr, ev, ref_tr, bad)
        pairs[tag] = (tr, ev)
    if bad:
        raise SystemExit("Stage 8 pair refused: " + "; ".join(bad))
    B = Boot(ref_tr["labels"])
    S = lambda t_, d, te: (f"{t_}/{te}", d["scores"][te], d["eer"][te]["eer"])
    rows, verdicts = [], []
    # the existing WavLM-Base+ pair (the paper's French direct model, seed 1234) is the reference row, not one of the verdicts
    ref_d = {te: B.diff(S("rev", ref_ev, te), S("rtr", ref_tr, te)) for te in pn.DURS}
    rows.append(("WavLM-Base+", "0.05", "0.05", ref_tr["eer"]["1.0"]["eer"], ref_ev["eer"]["1.0"]["eer"],
                 [cell(*ref_d[te]) for te in pn.DURS], True))
    for tag, (disp, hf, active) in a8.ENC.items():
        tr, ev = pairs[tag]
        d = {te: B.diff(S(tag + "ev", ev, te), S(tag + "tr", tr, te)) for te in pn.DURS}
        v = a8.verdict_e1(d["1.0"])
        verdicts.append(v)
        pn.VERDICTS[f"E1 {tag}"] = v
        ld = re.search(r"LayerDrop ([0-9.]+)", active).group(1)
        mp = re.search(r"time masking p ([0-9.]+)", active).group(1)
        et = ENCTAG[tag]
        M.put(f"Enc{et}Train", f"{tr['eer']['1.0']['eer']:.2f}")
        M.put(f"Enc{et}Eval", f"{ev['eer']['1.0']['eer']:.2f}")
        for te, dn in DNAME.items():
            M.put(f"EncFix{et}{dn}", sg(d[te][0]))
        M.put(f"EncFix{et}Abs", ab(d["1.0"][0]))
        M.put(f"EncFix{et}ci", ci(d["1.0"][1], d["1.0"][2]))
        M.put(f"Enc{et}LayerDrop", ld)
        pn._FIX[(f"Enc{et}", 1234)] = d["1.0"]
        rows.append((disp, ld, mp, tr["eer"]["1.0"]["eer"], ev["eer"]["1.0"]["eer"], [cell(*d[te]) for te in pn.DURS], False))
    e2 = a8.overall(verdicts)
    pn.VERDICTS["E2"] = e2
    M.put("EncOk", _count_words(verdicts.count("REPEATS"), len(verdicts)))
    ab_ = [abs(pn._FIX[(f"Enc{t}", 1234)][0]) for t in ENCTAG.values()]
    M.put("EncAbsMin", f"{min(ab_):.2f}")
    M.put("EncAbsMax", f"{max(ab_):.2f}")
    M.put("EncRefAbs", ab(ref_d["1.0"][0]))
    return table_encoders(rows)


def table_encoders(rows):
    body = []
    for disp, ld, mp, e_tr, e_ev, cells, ref in rows:
        body.append(rf"{disp} & {ld} & {mp} & {e_tr:.2f} & {e_ev:.2f} & " + " & ".join(cells) + r" \\")
        if ref:
            body.append(r"\midrule")
    body = "\n".join(body)
    return rf"""\begin{{table*}}[t]
\centering
\caption{{Other frozen encoders, same French protocol, seed and trial list as the WavLM--ECAPA model of Table~\ref{{tab:french}}
(direct model, one-second training crops, 12 epochs). One matched pair per encoder; the only difference inside a pair is whether
\texttt{{model.train()}} reaches the frozen encoder. ``LayerDrop'' and ``mask $p$'' are the checkpoint configuration's layer-drop
probability and time-mask probability, the rates that apply in training mode. EER (\%) at one second, then the paired difference
(eval minus train mode, points; 95\,\% bootstrap interval; \textsuperscript{{*}} marks intervals excluding zero). The WavLM-Base+ row
is the reference pair, not one of the three tested encoders. EER only: the minDCF values are in the repository's Stage 8 report.}}
\label{{tab:encoders}}
\small\renewcommand{{\arraystretch}}{{1.12}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{l cc rr rrr}}
\toprule
 & \multicolumn{{2}}{{c}}{{Training mode}} & \multicolumn{{2}}{{c}}{{1\,s EER (\%)}} & \multicolumn{{3}}{{c}}{{Eval minus train mode}} \\
\cmidrule(lr){{2-3}} \cmidrule(lr){{4-5}} \cmidrule(lr){{6-8}}
Encoder & LayerDrop & mask $p$ & train mode & eval mode & 1\,s & 2\,s & 3\,s \\
\midrule
{body}
\bottomrule
\end{{tabular}}}}
\end{{table*}}
"""
