"""Stage 7: three seeds for the headline contrast, and a test of WHY time masking hurts.

    python scripts/aggregate_stage7.py                 (from the Implementation folder)

THE RULES ARE FIXED HERE, ON 2026-12-02, BEFORE ANY STAGE 7 RESULT EXISTS (commit this file first; the git history is
the timestamp). All comparisons are paired (same trials, same 1,000 bootstrap resamples); "significant" = the 95 %
interval of the difference excludes zero. All at one second.

  S1  Is the repair's effect robust across training seeds?  One verdict per family, using three seeds (1234, 4321, 2026):
        d_seed = EER(WavLM eval mode) - EER(WavLM train mode), same recipe, same seed.
        ROBUST       all 3 seeds have d <= -0.5 points AND a significant interval
        MOSTLY       exactly 2 of the 3 do
        NOT ROBUST   at most 1 does
        PENDING      fewer than 3 seeds have both files yet
      Families: English mixed recipe (archive off), English direct recipe (1-s crops), French plain WavLM+ECAPA.
      Also reported, no verdict: mean and standard deviation of d over the seeds. The standard deviation is the measured
      training-seed spread, to be read against the width of the bootstrap interval (which covers trials, not training).

  S2  Overall (the headline):
        HEADLINE ROBUST         all three families ROBUST
        HEADLINE HOLDS          every family is ROBUST or MOSTLY, and not all three are ROBUST
        HEADLINE NOT ROBUST     anything else
        PENDING                 any family PENDING

  M1  Does the forced minimum of two masked spans explain the cost of time masking?  Time-masking-only arm with
      mask_time_min_masks = 0, against the same seed's time-masking-only arm with the default of 2 (Stage 6):
        d_min = EER(min_masks 0) - EER(min_masks 2, default)
        SUPPORTED       d_min <= -1.0 points AND significant
        PARTLY          d_min < 0 and significant, but d_min > -1.0
        NOT SUPPORTED   anything else
      Reported, no verdict: the arm against the same seed's all-off run, and its share of the all-on / all-off gap.
      Overall, over the seeds that have been run: SUPPORTED if every run is SUPPORTED, otherwise the weakest verdict.
      One seed is a pointer, not a proof: the time-masking arm itself varied between seeds (+2.54 and +0.85 vs all off).

Files:
    results/stage7/results_mixed_novam_seed2026.json, results_mixed_novam_wavlmeval_seed2026.json
    results/stage7/results_train1s_wavlm_ecapa_direct_seed{4321,2026}.json, ..._direct_wavlmeval_seed2026.json
    results/stage7/results_mixed_novam_onlymask_min0.json, ..._min0_seed4321.json
    results/stage7/french/results_mls_french_train1s_wavlm_ecapa[_wavlmeval]_seed{4321,2026}.json
    and the earlier seeds from results/stage2, stage3, stage5, stage6, team and stage5/french (see FAMILIES below).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aggregate_stage6 import Boot, fmt, sig  # noqa: E402  (the one bootstrap + the one EER definition)

import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAM = ("5d7e7a109892", "d3cf7dfe856e")
S7, FR = "results/stage7/", "results/stage7/french/"
SEEDS = (1234, 4321, 2026)

# family -> seed -> ((train-mode file, use baseline_* keys?), (eval-mode file, use baseline_* keys?))
FAMILIES = {
    "English, mixed recipe (archive off)": {
        1234: (("results/stage2/results_mixed_novam.json", False), ("results/team/results_mixed_novam_wavlmeval.json", False)),
        4321: (("results/stage3/results_mixed_novam_seed4321.json", False),
               ("results/stage5/results_mixed_novam_wavlmeval_seed4321.json", False)),
        2026: ((S7 + "results_mixed_novam_seed2026.json", False), (S7 + "results_mixed_novam_wavlmeval_seed2026.json", False)),
    },
    "English, direct recipe (1-s crops)": {
        1234: (("results/stage6/reference/results_frozen_direct_completion_short_1s.json", True),
               ("results/stage6/results_frozen_direct_completion_short_1s_wavlmeval.json", True)),
        4321: ((S7 + "results_train1s_wavlm_ecapa_direct_seed4321.json", False),
               ("results/stage6/results_frozen_direct_completion_short_1s_wavlmeval_seed4321.json", True)),
        2026: ((S7 + "results_train1s_wavlm_ecapa_direct_seed2026.json", False),
               (S7 + "results_train1s_wavlm_ecapa_direct_wavlmeval_seed2026.json", False)),
    },
    "French, plain WavLM + ECAPA": {
        1234: (("results/stage5/french/reference/results_mls_french_train1s_wavlm_ecapa.json", False),
               ("results/stage5/french/results_mls_french_train1s_wavlm_ecapa_wavlmeval.json", False)),
        4321: ((FR + "results_mls_french_train1s_wavlm_ecapa_seed4321.json", False),
               (FR + "results_mls_french_train1s_wavlm_ecapa_wavlmeval_seed4321.json", False)),
        2026: ((FR + "results_mls_french_train1s_wavlm_ecapa_seed2026.json", False),
               (FR + "results_mls_french_train1s_wavlm_ecapa_wavlmeval_seed2026.json", False)),
    },
}
MASKMIN = {  # seed -> (min0 file, default mask-only file, all-off file, all-on file)
    1234: (S7 + "results_mixed_novam_onlymask_min0.json", "results/stage6/results_mixed_novam_onlymask.json",
           "results/team/results_mixed_novam_wavlmeval.json", "results/stage2/results_mixed_novam.json"),
    4321: (S7 + "results_mixed_novam_onlymask_min0_seed4321.json", "results/stage6/results_mixed_novam_onlymask_seed4321.json",
           "results/stage5/results_mixed_novam_wavlmeval_seed4321.json", "results/stage3/results_mixed_novam_seed4321.json"),
}


def load(rel):
    p = os.path.join(ROOT, rel)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def view(d, baseline=False):
    """One uniform view of a result file: EER and scores at '1.0', '2.0', '3.0' (the French files key '1', '2', '3')."""
    eer = d["baseline_eer"] if baseline else d["eer"]
    sc = d["baseline_scores"] if baseline else d["scores"]
    key = lambda k: f"{float(k):.1f}"
    return {"eer": {key(k): v["eer"] for k, v in eer.items()}, "scores": {key(k): v for k, v in sc.items()},
            "labels": d["labels"], "cfg": d.get("config", {}), "raw": d}


def check_pair(fam, seed, tr, ev, bad):
    a, b = tr["raw"], ev["raw"]
    for k in ("split_hash", "trials_hash"):
        if a.get(k) != b.get(k):
            bad.append(f"{fam} seed {seed}: {k} differs between the train-mode and eval-mode file")
    if fam.startswith("English") and (a.get("split_hash"), a.get("trials_hash")) != EXAM:
        bad.append(f"{fam} seed {seed}: not the shared English exam")
    if tr["labels"] != ev["labels"]:
        bad.append(f"{fam} seed {seed}: different trial order")
    for nm, v, want_eval in (("train-mode", tr, False), ("eval-mode", ev, True)):
        c = v["cfg"]
        got = c.get("train_seed")
        if not ((got in (None, 1234)) if seed == 1234 else (got == seed)):
            bad.append(f"{fam} seed {seed}: the {nm} file says train_seed = {got}")
        if v["raw"].get("epochs") not in (None, 12):
            bad.append(f"{fam} seed {seed}: the {nm} file is not a 12-epoch run")
        flag = c.get("wavlm_eval", c.get("wavlm_eval_during_training"))
        if flag is not None and bool(flag) != want_eval:
            bad.append(f"{fam} seed {seed}: the {nm} file has wavlm eval flag {flag}")
    if fam.startswith("French"):
        pol_tr, pol_ev = str(a.get("frontend_mode_policy", "")), str(b.get("frontend_mode_policy", ""))
        if "propagates" not in pol_tr or "kept in eval mode" not in pol_ev:
            bad.append(f"{fam} seed {seed}: the mode policy strings do not say train / eval ({pol_tr!r} / {pol_ev!r})")


def s1_family(fam, files, out, bad):
    rows, ds, n_ok, have = [], [], 0, 0
    B = None
    for seed in SEEDS:
        (tf, tb), (ef, eb) = files[seed]
        t, e = load(tf), load(ef)
        if t is None or e is None:
            rows.append(f"| {seed} | PENDING | PENDING | PENDING |")
            continue
        tr, ev = view(t, tb), view(e, eb)
        check_pair(fam, seed, tr, ev, bad)
        if bad:
            return "REFUSED"
        B = B or Boot(tr["labels"])
        diff = B.diff((f"{fam}/{seed}/ev", ev["scores"]["1.0"], ev["eer"]["1.0"]),
                      (f"{fam}/{seed}/tr", tr["scores"]["1.0"], tr["eer"]["1.0"]))
        have += 1
        ds.append(diff[0])
        ok = diff[0] <= -0.5 and diff[2] < 0
        n_ok += ok
        rows.append(f"| {seed} | {tr['eer']['1.0']:.2f} | {ev['eer']['1.0']:.2f} | {fmt(diff)} |")
    out += [f"### {fam}", "", "| training seed | train mode 1 s | eval mode 1 s | difference (eval - train) |",
            "|---|---:|---:|---|", *rows, ""]
    if have < 3:
        out.append(f"**S1: PENDING** ({have} of 3 seeds have both files)\n")
        return "PENDING"
    v = "ROBUST" if n_ok == 3 else "MOSTLY" if n_ok == 2 else "NOT ROBUST"
    out.append(f"**S1: {v}** ({n_ok} of 3 seeds meet the rule). Mean d = {np.mean(ds):+.2f}, standard deviation over seeds = "
               f"{np.std(ds, ddof=1):.2f}, range {min(ds):+.2f} to {max(ds):+.2f}.\n")
    return v


def s2(vs):
    if any(v in ("PENDING", "REFUSED") for v in vs.values()):
        return "PENDING"
    vals = list(vs.values())
    if all(v == "ROBUST" for v in vals):
        return "HEADLINE ROBUST"
    if all(v in ("ROBUST", "MOSTLY") for v in vals):
        return "HEADLINE HOLDS"
    return "HEADLINE NOT ROBUST"


def verdict_m1(t):
    if t[0] <= -1.0 and t[2] < 0:
        return "SUPPORTED"
    if t[0] < 0 and t[2] < 0:
        return "PARTLY"
    return "NOT SUPPORTED"


def m1(out, bad):
    out += ["## M1: does the forced minimum of two masked spans explain the cost of time masking?", ""]
    verdicts = {}
    rows = ["| seed | masking only, 2 spans (default) | masking only, 0 spans | difference (0 minus 2) | 0 spans vs all off | share of the all-on/all-off gap | M1 |",
            "|---|---:|---:|---|---|---:|---|"]
    for seed, (f0, f2, foff, fon) in MASKMIN.items():
        z, d2, off, on = (load(x) for x in (f0, f2, foff, fon))
        if z is None:
            rows.append(f"| {seed} | | PENDING | | | | PENDING |")
            verdicts[seed] = "PENDING"
            continue
        if d2 is None or off is None or on is None:
            bad.append(f"M1 seed {seed}: a Stage 6 / reference file is missing")
            continue
        c = z.get("config", {})
        if (z.get("split_hash"), z.get("trials_hash")) != EXAM or z["labels"] != d2["labels"]:
            bad.append(f"M1 seed {seed}: not the shared exam")
        if c.get("wavlm_only") != "mask" or c.get("mask_min_spans") != 0:
            bad.append(f"M1 seed {seed}: the file says wavlm_only={c.get('wavlm_only')}, mask_min_spans={c.get('mask_min_spans')}")
        if c.get("wavlm_eval") or c.get("use_archive") or int(c.get("train_seed", 1234)) != seed:
            bad.append(f"M1 seed {seed}: not archive off / train mode / training seed {seed}")
        if z.get("epochs") != 12 or z.get("skipped_batches", 0) != 0 or c.get("train_seconds") != "mixed":
            bad.append(f"M1 seed {seed}: not the 12-epoch mixed recipe, or skipped batches")
        if bad:
            return {}
        B = Boot(z["labels"])
        S = lambda tag, d: (f"m1/{seed}/{tag}", d["scores"]["1.0"], d["eer"]["1.0"]["eer"])
        dm, vo = B.diff(S("z", z), S("d2", d2)), B.diff(S("z", z), S("off", off))
        gap = on["eer"]["1.0"]["eer"] - off["eer"]["1.0"]["eer"]
        share = 100 * (z["eer"]["1.0"]["eer"] - off["eer"]["1.0"]["eer"]) / gap
        verdicts[seed] = verdict_m1(dm)
        rows.append(f"| {seed} | {d2['eer']['1.0']['eer']:.2f} | {z['eer']['1.0']['eer']:.2f} | {fmt(dm)} | {fmt(vo)} | "
                    f"{share:.0f} % | **{verdicts[seed]}** |")
    out += rows + [""]
    done = [v for v in verdicts.values() if v != "PENDING"]
    if not done:
        overall = "PENDING"
    elif all(v == "SUPPORTED" for v in done):
        overall = "SUPPORTED" + (" (one seed only)" if len(done) == 1 else "")
    elif all(v == "NOT SUPPORTED" for v in done):
        overall = "NOT SUPPORTED"
    else:
        overall = "PARTLY"
    out.append(f"**M1 overall: {overall}**\n")
    return {"per_seed": verdicts, "overall": overall}


def main():
    bad, out = [], ["# Stage 7: three seeds, and why time masking hurts\n",
                    "Rules: this script's docstring, fixed 2026-12-02 before any Stage 7 result existed. "
                    "`*` = 95 % interval of the difference excludes zero. All at one second.\n",
                    "## S1: is the repair's effect robust across three training seeds?\n"]
    vs = {fam: s1_family(fam, files, out, bad) for fam, files in FAMILIES.items()}
    if bad:
        sys.exit("Refusing to aggregate:\n  - " + "\n  - ".join(bad))
    overall = s2(vs)
    out.append(f"**S2: {overall}**\n")
    mm = m1(out, bad)
    if bad:
        sys.exit("Refusing to aggregate:\n  - " + "\n  - ".join(bad))
    text = "\n".join(out)
    print(text)
    d = os.path.join(ROOT, "results", "stage7")
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "STAGE7_RESULTS.md"), "w", encoding="utf-8", newline="\n").write(text)
    json.dump({"S1": vs, "S2": overall, "M1": mm}, open(os.path.join(d, "stage7_summary.json"), "w"), indent=1)
    print(f"\nwrote STAGE7_RESULTS.md and stage7_summary.json in {d}")


if __name__ == "__main__":
    main()
