"""Second corpus: does the WavLM eval-mode fix repeat on French (MLS)?

    python scripts/aggregate_french.py                 (from the Implementation folder)

THE RULE IS FIXED HERE, ON 2026-12-01, BEFORE ANY FRENCH EVAL-MODE RESULT EXISTS.
Paired comparison on the same 8,000 French trials and the same 1,000 bootstrap resamples; "significant" = the 95 %
interval of the difference excludes zero. One matched pair per model (training seed 1234, same data, same trials,
same recipe; the ONLY change is the frozen WavLM's mode during training).

  F1  For each model (VAM-ECAPA = archive on; plain WavLM+ECAPA = direct), at 1 s:
        d = EER(eval-mode run) - EER(train-mode run)
        REPEATS   d <= -0.5 points AND significant
        SMALLER   d < 0 and significant, but d > -0.5
        ABSENT    anything else (not significant, or worse in eval mode)
  F2  Overall, over the two models:
        REPLICATES ON FRENCH    both REPEATS
        PARTLY                  exactly one REPEATS, or both SMALLER, or one REPEATS and one SMALLER
        NOT REPLICATED          otherwise
      Reported, NO verdict: the same difference at 2 s and 3 s, minDCF, and the archive-vs-direct contrast in each
      mode (those two models differ in more than the archive, so that contrast is descriptive only).

What this can and cannot say: it is a second CORPUS (and language) of read audiobook speech, small (a few dozen test
speakers), one training seed. It tests whether the fix is an English/LibriSpeech peculiarity. It does not test
VoxCeleb-style in-the-wild speech.

Files:
    train mode (Mohamed, existing): results/stage5/french/reference/results_mls_french_train1s_{vam,wavlm_ecapa}.json
        (copies of notebooks/runs/mohamed/Frernch/results/...)
    eval mode (to be run):          results/stage5/french/results_mls_french_train1s_{vam,wavlm_ecapa}_wavlmeval.json
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aggregate_stage6 import Boot, fmt, sig  # noqa: E402  (the one bootstrap + the one EER definition)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DURS = ("1.0", "2.0", "3.0")
FR = "results/stage5/french/"
MODELS = {
    "VAM-ECAPA (archive on)": ("reference/results_mls_french_train1s_vam.json",
                               "results_mls_french_train1s_vam_wavlmeval.json", True),
    "WavLM + ECAPA (direct)": ("reference/results_mls_french_train1s_wavlm_ecapa.json",
                               "results_mls_french_train1s_wavlm_ecapa_wavlmeval.json", False),
}
SAME = ("split_hash", "train_hash", "data_hash", "trials_hash", "dataset_revision", "n_trials", "epochs",
        "train_seconds", "n_train_utterances")


def load(rel):
    p = os.path.join(ROOT, rel)
    if not os.path.exists(p):
        return None
    d = json.load(open(p, encoding="utf-8"))
    for f in ("eer", "scores"):                 # the French files key durations "1","2","3"; use "1.0" like the English ones
        d[f] = {f"{float(k):.1f}": v for k, v in d[f].items()}
    return d


def check_pair(name, tr, ev, archive, bad):
    for k in SAME:
        if tr.get(k) != ev.get(k):
            bad.append(f"{name}: {k} differs between the train-mode and eval-mode run ({tr.get(k)!r} vs {ev.get(k)!r})")
    if tr["labels"] != ev["labels"] or tr["trials"] != ev["trials"]:
        bad.append(f"{name}: different trial list or order")
    if bool(tr.get("use_archive")) != archive or bool(ev.get("use_archive")) != archive:
        bad.append(f"{name}: use_archive does not match the model ({archive})")
    if tr.get("config", {}).get("seed") != ev.get("config", {}).get("seed"):
        bad.append(f"{name}: different seed")
    pol_tr, pol_ev = str(tr.get("frontend_mode_policy", "")), str(ev.get("frontend_mode_policy", ""))
    if "propagates" not in pol_tr:
        bad.append(f"{name}: the 'train-mode' file does not say model.train() propagated to WavLM ({pol_tr!r})")
    if "kept in eval mode" not in pol_ev:
        bad.append(f"{name}: the 'eval-mode' file does not say WavLM was kept in eval mode ({pol_ev!r})")


def verdict_f1(t):
    if t[0] <= -0.5 and t[2] < 0:
        return "REPEATS"
    if t[0] < 0 and t[2] < 0:
        return "SMALLER"
    return "ABSENT"


def overall(vs):
    n_rep, n_small = vs.count("REPEATS"), vs.count("SMALLER")
    if n_rep == len(vs):
        return "REPLICATES ON FRENCH"
    if n_rep >= 1 or n_small == len(vs):
        return "PARTLY"
    return "NOT REPLICATED"


def main():
    bad, out = [], ["# Second corpus: French (MLS), WavLM eval mode vs train mode\n",
                    "Rule F1/F2: this script's docstring, fixed 2026-12-01 before any French eval-mode result existed. "
                    "`*` = 95 % interval of the difference excludes zero. One training seed, one matched pair per model.\n"]
    pairs, missing = {}, []
    for name, (tr_f, ev_f, archive) in MODELS.items():
        tr, ev = load(FR + tr_f), load(FR + ev_f)
        if tr is None:
            bad.append(f"{name}: the train-mode reference is missing ({FR + tr_f}); copy it from "
                       "notebooks/runs/mohamed/Frernch/results/")
            continue
        if ev is None:
            missing.append(name)
            continue
        check_pair(name, tr, ev, archive, bad)
        pairs[name] = (tr, ev)
    if bad:
        sys.exit("Refusing to aggregate:\n  - " + "\n  - ".join(bad))
    if not pairs:
        out.append("No French eval-mode result here yet (expected: " + ", ".join(FR + m[1] for m in MODELS.values()) + ").\n")
        verdicts = {n: "PENDING" for n in MODELS}
        ov = "PENDING"
    else:
        any_pair = next(iter(pairs.values()))[0]
        B = Boot(any_pair["labels"])
        out += ["| model | train mode 1 s | eval mode 1 s | difference 1 s | difference 2 s | difference 3 s | minDCF 1 s (train -> eval) | F1 |",
                "|---|---:|---:|---:|---:|---:|---:|---|"]
        verdicts = {}
        for name in MODELS:
            if name not in pairs:
                verdicts[name] = "PENDING"
                out.append(f"| {name} | | | PENDING | | | | PENDING |")
                continue
            tr, ev = pairs[name]
            S = lambda tag, d, te: (f"{name}/{tag}/{te}", d["scores"][te], d["eer"][te]["eer"])
            diffs = {te: B.diff(S("ev", ev, te), S("tr", tr, te)) for te in DURS}
            verdicts[name] = verdict_f1(diffs["1.0"])
            out.append(f"| {name} | {tr['eer']['1.0']['eer']:.2f} | {ev['eer']['1.0']['eer']:.2f} | "
                       + " | ".join(fmt(diffs[te]) for te in DURS)
                       + f" | {tr['eer']['1.0']['minDCF']:.3f} -> {ev['eer']['1.0']['minDCF']:.3f} | **{verdicts[name]}** |")
        out.append("")
        done = [v for v in verdicts.values() if v != "PENDING"]
        ov = overall(done) if len(done) == len(MODELS) else "PENDING (one model missing)"
        out.append(f"**F2: {ov}**\n")
        if len(pairs) == len(MODELS):
            (tv, ev_v), (td, ev_d) = pairs[list(MODELS)[0]], pairs[list(MODELS)[1]]
            out += ["Descriptive only (the two models differ in more than the archive): archive-model minus direct-model at 1 s.\n",
                    "| WavLM mode | archive minus direct, 1 s |", "|---|---:|"]
            for lab, a, b in (("train", tv, td), ("eval", ev_v, ev_d)):
                t = B.diff((f"v{lab}", a["scores"]["1.0"], a["eer"]["1.0"]["eer"]),
                           (f"d{lab}", b["scores"]["1.0"], b["eer"]["1.0"]["eer"]))
                out.append(f"| {lab} | {fmt(t)} |")
            out.append("")
        if missing:
            out.append("Still missing: " + ", ".join(missing) + ".\n")
    text = "\n".join(out)
    print(text)
    d = os.path.join(ROOT, "results", "stage5", "french")
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "FRENCH_RESULTS.md"), "w", encoding="utf-8", newline="\n").write(text)
    json.dump({"F1": verdicts, "F2": ov}, open(os.path.join(d, "french_summary.json"), "w"), indent=1)
    print(f"\nwrote FRENCH_RESULTS.md and french_summary.json in {d}")


if __name__ == "__main__":
    main()
