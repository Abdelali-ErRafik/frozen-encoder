"""Stage 8: is the frozen-encoder mismatch a WavLM peculiarity?  Three other frozen encoders, same French protocol.

    python scripts/aggregate_stage8.py                 (from the Implementation folder)

THE RULES ARE FIXED HERE, ON 2026-12-02, BEFORE ANY STAGE 8 RESULT EXISTS. All comparisons are paired (the same 8,000 French
trials, the same 1,000 bootstrap resamples); "significant" = the 95 % interval of the difference excludes zero. For each encoder
there is ONE matched pair (training seed 1234, same data, same trials, same recipe); the ONLY change between its two runs is
whether model.train() reaches the frozen encoder. The protocol is the French MLS direct recipe that already gave a matched pair
for WavLM-Base+ (scripts/aggregate_french.py, rule F1).

  E1  For each encoder (HuBERT-Base, wav2vec 2.0-Base, WavLM-Large), at 1 s:
        d = EER(eval-mode run) - EER(train-mode run)
        REPEATS   d <= -0.5 points AND significant
        SMALLER   d < 0 and significant, but d > -0.5
        ABSENT    anything else (not significant, or worse in eval mode)
  E2  Over the three encoders:
        GENERAL      all three REPEAT
        PARTLY       at least one REPEATS, or all three are SMALLER
        NOT GENERAL  otherwise (the cost would then be a WavLM-Base+ peculiarity as far as this test can say)

  Reported, NO verdict: the same difference at 2 s and 3 s, minDCF, and the existing WavLM-Base+ pair for reference.
  One descriptive reading, NOT a verdict and decided only after the result: wav2vec 2.0-Base has LayerDrop = 0.0 in its config
  (HuBERT-Base and WavLM-Large have 0.1), so its result says whether the effect can appear with LayerDrop off. wav2vec 2.0
  differs from WavLM in more than that, so this is a pointer, not an attribution.

What this can and cannot say: three more encoders, one corpus (French read audiobook speech), one seed each, one matched pair
each. It tests whether the pattern is specific to WavLM-Base+. It does not test in-the-wild speech, and one seed per encoder
means a REPEATS is a strong single observation, not a robust one.

An encoder's feature extractor (do_normalize = true for all three) normalises every utterance; the patched notebooks do the same
in both modes. A result file that says otherwise is refused.

Files (to be run, see notebooks/stage8/README.md):
    results/stage8/french/results_mls_french_train1s_{hubert,wav2vec2,wavlmlarge}_ecapa.json            train mode
    results/stage8/french/results_mls_french_train1s_{hubert,wav2vec2,wavlmlarge}_ecapa_frozeneval.json eval mode
Reference (existing): results/stage5/french/reference/results_mls_french_train1s_wavlm_ecapa.json and
    results/stage5/french/results_mls_french_train1s_wavlm_ecapa_wavlmeval.json
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aggregate_stage6 import Boot, fmt  # noqa: E402  (the one bootstrap + the one EER definition)
import aggregate_french as agf  # noqa: E402  (the loader and the list of fields that must match)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DURS = ("1.0", "2.0", "3.0")
S8 = "results/stage8/french/"
ENC = {
    "hubert": ("HuBERT-Base", "facebook/hubert-base-ls960", "dropout 0.1, LayerDrop 0.1, time masking p 0.05"),
    "wav2vec2": ("wav2vec 2.0-Base", "facebook/wav2vec2-base", "dropout 0.1, LayerDrop 0.0 (off), time masking p 0.05"),
    "wavlmlarge": ("WavLM-Large", "microsoft/wavlm-large", "dropout 0.1, LayerDrop 0.1, time masking p 0.075"),
}
REF_TRAIN = agf.FR + "reference/results_mls_french_train1s_wavlm_ecapa.json"
REF_EVAL = agf.FR + "results_mls_french_train1s_wavlm_ecapa_wavlmeval.json"


def files(tag):
    return S8 + f"results_mls_french_train1s_{tag}_ecapa.json", S8 + f"results_mls_french_train1s_{tag}_ecapa_frozeneval.json"


def verdict_e1(t):
    """t = (point, low, high) of EER(eval) - EER(train) at 1 s."""
    if t[0] <= -0.5 and t[2] < 0:
        return "REPEATS"
    if t[0] < 0 and t[2] < 0:
        return "SMALLER"
    return "ABSENT"


def overall(vs):
    n_rep, n_small = vs.count("REPEATS"), vs.count("SMALLER")
    if n_rep == len(vs):
        return "GENERAL"
    if n_rep >= 1 or n_small == len(vs):
        return "PARTLY"
    return "NOT GENERAL"


def check_pair(tag, tr, ev, ref, bad):
    disp, hf, _ = ENC[tag]
    for k in agf.SAME:
        if tr.get(k) != ev.get(k):
            bad.append(f"{disp}: {k} differs between its train-mode and eval-mode run ({tr.get(k)!r} vs {ev.get(k)!r})")
        if tr.get(k) != ref.get(k):
            bad.append(f"{disp}: {k} differs from the WavLM-Base+ French reference, so it is not the same exam "
                       f"({tr.get(k)!r} vs {ref.get(k)!r})")
    if tr["labels"] != ev["labels"] or tr["trials"] != ev["trials"] or tr["trials"] != ref["trials"]:
        bad.append(f"{disp}: different trial list or order from its pair or from the reference")
    for lab, d, mode in (("train-mode", tr, "train"), ("eval-mode", ev, "eval")):
        want = f"mls_french_train1s_{tag}_ecapa" + ("_frozeneval" if mode == "eval" else "")
        if d.get("run_name") != want:
            bad.append(f"{disp}: the {lab} file's run_name is {d.get('run_name')!r}, expected {want!r}")
        if d.get("encoder_tag") != tag or d.get("encoder_hf_id") != hf:
            bad.append(f"{disp}: the {lab} file does not record encoder {hf} ({d.get('encoder_tag')!r}, {d.get('encoder_hf_id')!r})")
        if d.get("encoder_do_normalize") is not True:
            bad.append(f"{disp}: the {lab} file does not record per-utterance input normalisation (do_normalize = true)")
        if d.get("use_archive"):
            bad.append(f"{disp}: the {lab} file used the archive; Stage 8 is the direct model")
        if d.get("config", {}).get("seed") != ref.get("config", {}).get("seed"):
            bad.append(f"{disp}: the {lab} file used a different seed from the reference")
    if "propagates" not in str(tr.get("frontend_mode_policy", "")):
        bad.append(f"{disp}: the 'train-mode' file does not say model.train() propagated to the encoder")
    if "kept in eval mode" not in str(ev.get("frontend_mode_policy", "")):
        bad.append(f"{disp}: the 'eval-mode' file does not say the encoder was kept in eval mode")


def main():
    bad, missing, pairs = [], [], {}
    ref_tr, ref_ev = agf.load(REF_TRAIN), agf.load(REF_EVAL)
    if ref_tr is None or ref_ev is None:
        sys.exit("Refusing to aggregate: the WavLM-Base+ French reference pair is missing "
                 f"({REF_TRAIN} / {REF_EVAL}); run scripts/aggregate_french.py first.")
    for tag in ENC:
        f_tr, f_ev = files(tag)
        tr, ev = agf.load(f_tr), agf.load(f_ev)
        if tr is None or ev is None:
            missing.append(tag)
            continue
        check_pair(tag, tr, ev, ref_tr, bad)
        pairs[tag] = (tr, ev)
    if bad:
        sys.exit("Refusing to aggregate:\n  - " + "\n  - ".join(bad))

    out = ["# Stage 8: other frozen encoders, French (MLS), eval mode vs train mode\n",
           "Rules E1/E2: this script's docstring, fixed 2026-12-02 before any Stage 8 result existed. `*` = 95 % interval of the "
           "difference excludes zero. One training seed and one matched pair per encoder, French direct recipe (seed 1234).\n"]
    B = Boot(ref_tr["labels"])
    S = lambda tag, d, te: (f"{tag}/{te}", d["scores"][te], d["eer"][te]["eer"])
    head = ["| encoder | active in training mode | train mode 1 s | eval mode 1 s | difference 1 s | difference 2 s | difference 3 s "
            "| minDCF 1 s (train -> eval) | E1 |", "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    rows, verdicts = [], {}
    # the existing WavLM-Base+ pair, for reference (it is NOT one of the three verdicts)
    d_ref = {te: B.diff(S("wref_ev", ref_ev, te), S("wref_tr", ref_tr, te)) for te in DURS}
    rows.append("| WavLM-Base+ (existing, reference) | dropout 0.1, LayerDrop 0.05, time masking p 0.05 | "
                f"{ref_tr['eer']['1.0']['eer']:.2f} | {ref_ev['eer']['1.0']['eer']:.2f} | " + " | ".join(fmt(d_ref[te]) for te in DURS)
                + f" | {ref_tr['eer']['1.0']['minDCF']:.3f} -> {ref_ev['eer']['1.0']['minDCF']:.3f} | {verdict_e1(d_ref['1.0'])} (reference) |")
    for tag, (disp, hf, active) in ENC.items():
        if tag not in pairs:
            verdicts[tag] = "PENDING"
            rows.append(f"| {disp} | {active} | | | PENDING | | | | PENDING |")
            continue
        tr, ev = pairs[tag]
        diffs = {te: B.diff(S(tag + "_ev", ev, te), S(tag + "_tr", tr, te)) for te in DURS}
        verdicts[tag] = verdict_e1(diffs["1.0"])
        rows.append(f"| {disp} | {active} | {tr['eer']['1.0']['eer']:.2f} | {ev['eer']['1.0']['eer']:.2f} | "
                    + " | ".join(fmt(diffs[te]) for te in DURS)
                    + f" | {tr['eer']['1.0']['minDCF']:.3f} -> {ev['eer']['1.0']['minDCF']:.3f} | **{verdicts[tag]}** |")
    out += head + rows + [""]
    done = [v for v in verdicts.values() if v != "PENDING"]
    e2 = overall(done) if len(done) == len(ENC) else f"PENDING ({len(done)} of {len(ENC)} encoders have both files)"
    out.append(f"**E2: {e2}**\n")
    if verdicts.get("wav2vec2") in ("REPEATS", "SMALLER", "ABSENT"):
        reading = {"REPEATS": "the effect appears although LayerDrop is off, so LayerDrop is not needed for it",
                   "SMALLER": "a smaller effect appears although LayerDrop is off",
                   "ABSENT": "no effect appears with LayerDrop off"}[verdicts["wav2vec2"]]
        out.append("Descriptive reading, not a verdict (wav2vec 2.0-Base has LayerDrop = 0.0 in its config): " + reading
                   + ". wav2vec 2.0 differs from WavLM in more than LayerDrop, so this points at the mechanism, it does not attribute it.\n")
    if missing:
        out.append("Still missing: " + ", ".join(ENC[t][0] for t in missing) + " (expected files: "
                   + ", ".join(f for t in missing for f in files(t)) + ").\n")
    text = "\n".join(out)
    print(text)
    d = os.path.join(ROOT, "results", "stage8")
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "STAGE8_RESULTS.md"), "w", encoding="utf-8", newline="\n").write(text)
    json.dump({"E1": verdicts, "E2": e2}, open(os.path.join(d, "stage8_summary.json"), "w"), indent=1)
    print(f"\nwrote STAGE8_RESULTS.md and stage8_summary.json in {d}")


if __name__ == "__main__":
    main()
