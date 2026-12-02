"""Smoke test for Stage 7 (three seeds, and the masking-minimum arm). CPU, no data, no GPU.

  [1] all 11 notebooks build, parse as Python, and the files on disk are exactly what the builder writes today
  [2] Mohamed's direct and French notebooks differ from the originals ONLY in the intended places: a separate TRAIN_SEED
      (weights, crops, batch order); the speaker split, the trials and the fingerprint checks keep SEED = 1234
  [3] the run names and result file names the notebooks will produce are the ones aggregate_stage7.py and the README expect
  [4] the masking-minimum arm, on a small REAL transformers WavLM: it switches on time masking and nothing else, sets
      mask_time_min_masks, and the log check reports about 37 % of a 1-s clip masked at the default of 2 and under 15 % at 0
  [5] the aggregator: verdict rules, the three-seed pipeline on stand-in files, and refusal of a mislabelled file

    python tests/smoke_test_stage7.py        (from the Implementation folder)
"""
import contextlib
import copy
import difflib
import io
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "scripts" / "build"), str(ROOT / "src"), str(ROOT / "scripts")]

import smoke_test_stage6 as s6          # noqa: E402  (tiny_wavlm, observe, parses, src)
import build_stage7_notebooks as b7     # noqa: E402
import build_stage6_notebooks as b6     # noqa: E402

src = s6.src
FAILS = []


def chk(name, ok, extra=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  {extra}" if extra and not ok else ""))
    if not ok:
        FAILS.append(name)


def build_all():
    master = json.loads(b6.MASTER.read_text(encoding="utf-8"))
    out = {}
    for rid, person, kind, o, what, hours in b7.RUNS:
        if kind == "mixed":
            nb = b7.make_mixed(master, rid, person, o, what, hours)
        elif kind == "direct":
            nb = b7.make_direct(rid, person, o, what, hours)
        elif kind == "french":
            nb = b7.make_french(rid, person, o, what, hours)
        else:
            nb = b7.make_maskmin(master, rid, person, o, what, hours)
        out[rid] = (person, kind, o, what, hours, nb)
    return master, out


def changed_cells(old_nb, new_nb):
    """Indices of cells whose source differs, and the changed/added lines of each."""
    res = {}
    assert len(old_nb["cells"]) == len(new_nb["cells"]), "cell count changed"
    for i, (a, b) in enumerate(zip(old_nb["cells"], new_nb["cells"])):
        if src(a) != src(b):
            la, lb = src(a).splitlines(), src(b).splitlines()
            res[i] = [l[2:] for l in difflib.ndiff(la, lb) if l.startswith("+ ")]      # only what was ADDED
    return res


def exec_config(cell_text):
    ns = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(cell_text, "<config cell>", "exec"), ns)
    return ns


def builder_checks(built):
    chk("all 11 notebooks built", len(built) == 11)
    chk("every code cell of every notebook parses", all(s6.parses(v[5]) for v in built.values()))
    for rid, (person, kind, o, what, hours, nb) in built.items():
        path = b7.OUT / person / b7.file_name(rid, kind, o)
        ok = path.exists() and path.read_text(encoding="utf-8") == json.dumps(nb, indent=1, ensure_ascii=False)
        chk(f"run {rid}: the notebook on disk is what the builder writes today", ok)
        if kind in ("mixed", "maskmin"):
            cp = b7.OUT / person / ("colab_" + b7.file_name(rid, kind, o))
            col = b7.make_colab(nb, rid, person, kind, o, what, hours)
            chk(f"run {rid}: the Colab copy on disk is what the builder writes today",
                cp.exists() and cp.read_text(encoding="utf-8") == json.dumps(col, indent=1, ensure_ascii=False))
            chk(f"run {rid}: no /kaggle path left in the Colab copy",
                all("/kaggle" not in src(c) for c in col["cells"] if c["cell_type"] == "code"))


def direct_french_checks(built):
    allowed_direct = re.compile(r"TRAIN_SEED|train_seed|_seed\d+|SEED = 1234|^>|^$")   # added lines must be about the seed
    for rid, (person, kind, o, what, hours, nb) in built.items():
        if kind not in ("direct", "french"):
            continue
        if kind == "direct":
            src_path = b7.DIRECT_EVAL if o["MODE"] == "eval" else b7.DIRECT_TRAIN
        else:
            src_path = b7.FRENCH_EVAL if o["MODE"] == "eval" else b7.FRENCH_TRAIN
        old = json.loads(src_path.read_text(encoding="utf-8"))
        diff = changed_cells(old, nb)
        odd = [(i, l) for i, ls in diff.items() for l in ls if not allowed_direct.search(l.strip())]
        chk(f"run {rid} ({kind}, {o['MODE']}, seed {o['TRAIN_SEED']}): only seed/name/banner lines differ from the original",
            not odd, str(odd[:4]))
        text = "\n".join(src(c) for c in nb["cells"] if c["cell_type"] == "code")
        chk(f"run {rid}: the split still uses SEED, the trials too, and TRAIN_SEED = {o['TRAIN_SEED']} is set",
            "random.Random(SEED)" in text and f"TRAIN_SEED = {o['TRAIN_SEED']}" in text and "SEED = 1234" in text)
        chk(f"run {rid}: outputs are cleared", all(not c.get("outputs") for c in nb["cells"] if c["cell_type"] == "code"))
        if kind == "direct":
            exact = {"random.seed(TRAIN_SEED)", "np.random.seed(TRAIN_SEED)", "torch.manual_seed(TRAIN_SEED)",
                     "torch.cuda.manual_seed_all(TRAIN_SEED)"}
            chk(f"run {rid}: the four model-seeding lines now use TRAIN_SEED, none still uses SEED",
                sum(1 for l in text.splitlines() if l.strip() in exact) == 4
                and not any(l.strip() in {x.replace("TRAIN_SEED", "SEED") for x in exact} for l in text.splitlines()))
        else:
            chk(f"run {rid}: crops, reseed and batch order use TRAIN_SEED, the split generator does not",
                "random.Random(TRAIN_SEED + 1000003*self.epoch + index)" in text and text.count("reseed(TRAIN_SEED)") == 2
                and "split_rng = random.Random(SEED)" in text)


def name_checks(built, master):
    for rid, (person, kind, o, what, hours, nb) in built.items():
        rn = b7.run_name(kind, o)
        text = "\n".join(src(c) for c in nb["cells"] if c["cell_type"] == "code")
        if kind in ("mixed", "maskmin"):
            cell = next(c for c in nb["cells"] if c["cell_type"] == "code" and 'RUN_NAME = (f"mixed_{ARCHIVE_KIND}"' in src(c))
            try:
                ns = exec_config(src(cell))
                got = ns["RUN_NAME"]
            except Exception as e:                                   # the config cell needs something we do not stub
                got = f"exec failed: {type(e).__name__}: {e}"
            chk(f"run {rid}: the notebook's RUN_NAME is {rn!r}", got == rn, got)
            if kind == "maskmin":
                chk(f"run {rid}: the results file records mask_min_spans and wavlm_only",
                    "mask_min_spans=MASK_MIN_SPANS" in text and "wavlm_only=WAVLM_ONLY" in text)
        elif kind == "direct":
            want = f'"{rn}"'
            chk(f"run {rid}: the notebook's run name is {rn!r}", want in text, want)
        else:   # French: RUN_NAME = "<base>" [+ "_wavlmeval"], then RUN_NAME += f"_seed{TRAIN_SEED}"
            ok = ('RUN_NAME = "mls_french_train1s_wavlm_ecapa"' in text and 'RUN_NAME += f"_seed{TRAIN_SEED}"' in text
                  and (o["MODE"] != "eval" or '"_wavlmeval"' in text) and f"TRAIN_SEED = {o['TRAIN_SEED']}" in text)
            chk(f"run {rid}: the notebook builds the run name {rn!r}", ok)


def maskmin_checks(master):
    nb = b7.make_maskmin(master, "6", "ahmed", dict(TRAIN_SEED=1234, MASK_MIN_SPANS=0), "x", 2)
    cell = next(c for c in nb["cells"] if "def _wavlm_mode" in src(c))
    code = src(cell)
    code = code[code.index("# STAGE 6: put the frozen WavLM"):]
    mode_part, check_part = code.split("# STAGE 7: how much of a 1-s clip")
    check_part = "# STAGE 7: how much of a 1-s clip" + check_part
    for min_spans, want_min in ((0, 0), (None, 1)):
        w = s6.tiny_wavlm()
        ns = {"WAVLM_EVAL": False, "WAVLM_ONLY": "mask", "MASK_MIN_SPANS": min_spans, "_wavlm_module": lambda w=w: w}
        exec(compile(mode_part, "<mode code>", "exec"), ns)
        w.train()
        ns["_wavlm_mode"]()
        got = s6.observe(w)
        chk(f"mask-min arm, MASK_MIN_SPANS={min_spans}: only time masking is active",
            got == {"dropout": False, "masks": True, "skips": False}, str(got))
        chk(f"mask-min arm, MASK_MIN_SPANS={min_spans}: mask_time_min_masks becomes {want_min}",
            w.config.mask_time_min_masks == want_min, str(w.config.mask_time_min_masks))
    # the log check, on a config with the REAL masking values (prob 0.05, 10-frame spans, default minimum 2)
    import torch
    from transformers import WavLMConfig, WavLMModel
    for min_spans, lo, hi in ((None, 30.0, 45.0), (0, 0.0, 15.0)):
        cfg = WavLMConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                          conv_dim=(32, 32), conv_kernel=(10, 3), conv_stride=(5, 2), num_conv_pos_embeddings=16,
                          num_conv_pos_embedding_groups=2, mask_time_prob=0.05, mask_time_length=10, mask_time_min_masks=2,
                          num_buckets=32, max_bucket_distance=100)
        torch.manual_seed(0)
        w = WavLMModel(cfg)
        ns = {"WAVLM_ONLY": "mask", "MASK_MIN_SPANS": min_spans, "_wavlm_module": lambda w=w: w}
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(compile(check_part, "<check>", "exec"), ns)
        m = re.search(r"on average ([\d.]+) %", buf.getvalue())
        pct = float(m.group(1)) if m else -1
        chk(f"log check, mask_time_min_masks {'default (2)' if min_spans is None else min_spans}: "
            f"{pct:.1f} % of a 1-s clip masked is in [{lo}, {hi}]", lo <= pct <= hi, buf.getvalue()[:120])


def aggregator_checks():
    import numpy as np
    import aggregate_grid
    import aggregate_stage7 as ag
    # verdict rules on tuples (point, low, high)
    chk("S1/M1 rule: -1.5 [-2, -1] is SUPPORTED", ag.verdict_m1((-1.5, -2.0, -1.0)) == "SUPPORTED")
    chk("M1 rule: -0.5 [-0.9, -0.1] is PARTLY", ag.verdict_m1((-0.5, -0.9, -0.1)) == "PARTLY")
    chk("M1 rule: -1.5 [-2.5, +0.2] (not significant) is NOT SUPPORTED", ag.verdict_m1((-1.5, -2.5, 0.2)) == "NOT SUPPORTED")
    chk("M1 rule: +0.3 is NOT SUPPORTED", ag.verdict_m1((0.3, -0.2, 0.8)) == "NOT SUPPORTED")
    chk("S2 rule: three ROBUST -> HEADLINE ROBUST", ag.s2({"a": "ROBUST", "b": "ROBUST", "c": "ROBUST"}) == "HEADLINE ROBUST")
    chk("S2 rule: ROBUST, MOSTLY, ROBUST -> HEADLINE HOLDS", ag.s2({"a": "ROBUST", "b": "MOSTLY", "c": "ROBUST"}) == "HEADLINE HOLDS")
    chk("S2 rule: one NOT ROBUST -> HEADLINE NOT ROBUST", ag.s2({"a": "ROBUST", "b": "NOT ROBUST", "c": "ROBUST"}) == "HEADLINE NOT ROBUST")
    chk("S2 rule: one PENDING -> PENDING", ag.s2({"a": "ROBUST", "b": "PENDING", "c": "ROBUST"}) == "PENDING")

    real = ag.load

    def stand_in(rel, base_rel, seed, improve=0.0, flag=None, extra_cfg=None):
        d = copy.deepcopy(real(base_rel))
        d["config"]["train_seed"] = seed
        if flag is not None:
            d["config"]["wavlm_eval"] = flag
        d["config"].update(extra_cfg or {})
        if improve:
            lab = np.array(d["labels"])
            for te in d["scores"]:
                d["scores"][te] = list(np.array(d["scores"][te]) + improve * (2 * lab - 1))
                d["eer"][te]["eer"] = float(aggregate_grid.eer_fast(np.array(d["scores"][te]), lab))
        return d

    def run(seed2026_eval_improves):
        table = {
            ag.S7 + "results_mixed_novam_seed2026.json": lambda: stand_in("", "results/stage3/results_mixed_novam_seed4321.json", 2026),
            ag.S7 + "results_mixed_novam_wavlmeval_seed2026.json": lambda: stand_in(
                "", "results/stage5/results_mixed_novam_wavlmeval_seed4321.json", 2026,
                improve=0.0 if seed2026_eval_improves else -1.0, flag=True),
        }
        if not seed2026_eval_improves:     # eval-mode file = the train-mode file: no effect at all on this seed
            table[ag.S7 + "results_mixed_novam_wavlmeval_seed2026.json"] = lambda: stand_in(
                "", "results/stage3/results_mixed_novam_seed4321.json", 2026, flag=True)
        ag.load = lambda rel: table[rel]() if rel in table else real(rel)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            try:
                ag.main()
            except SystemExit as e:
                print("EXIT", str(e))
        ag.load = real
        return buf.getvalue()

    txt = run(True)
    chk("pipeline: English mixed family with a third seed that repeats the effect -> S1 ROBUST",
        "**S1: ROBUST**" in txt.split("### English, direct")[0], txt.split("### English, direct")[0][-260:])
    txt = run(False)
    chk("pipeline: a third seed with NO effect -> S1 MOSTLY (2 of 3)", "**S1: MOSTLY**" in txt.split("### English, direct")[0],
        txt.split("### English, direct")[0][-260:])
    # a file whose train_seed does not match its slot must be refused
    def wrong_seed(rel):
        if rel.endswith("results_mixed_novam_seed2026.json"):           # train-mode file of the 2026 slot says seed 4321
            return stand_in("", "results/stage3/results_mixed_novam_seed4321.json", 4321)
        if rel.endswith("results_mixed_novam_wavlmeval_seed2026.json"):
            return stand_in("", "results/stage5/results_mixed_novam_wavlmeval_seed4321.json", 2026, flag=True)
        return real(rel)
    ag.load = wrong_seed
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.suppress(SystemExit):
        try:
            ag.main()
        except SystemExit as e:
            print("EXIT", str(e))
    ag.load = real
    chk("pipeline: a file whose train_seed does not match its seed slot is refused", "Refusing" in buf.getvalue()
        or "train_seed" in buf.getvalue(), buf.getvalue()[:200])

    # M1 on a stand-in: improve the time-masking-only arm a lot -> SUPPORTED
    def m1_run(improve):
        f0 = ag.MASKMIN[1234][0]
        ag.load = lambda rel: (stand_in("", "results/stage6/results_mixed_novam_onlymask.json", 1234, improve=improve,
                                        extra_cfg={"mask_min_spans": 0}) if rel == f0 else real(rel))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            try:
                ag.main()
            except SystemExit as e:
                print("EXIT", str(e))
        ag.load = real
        return buf.getvalue()

    t = m1_run(0.12)
    chk("pipeline: min-masks-0 arm much better than the default arm -> M1 SUPPORTED (seed 1234 row)",
        "**SUPPORTED**" in t, t[t.find("## M1"):][:500])
    t = m1_run(0.0)
    chk("pipeline: min-masks-0 arm identical to the default arm -> M1 NOT SUPPORTED", "**NOT SUPPORTED**" in t,
        t[t.find("## M1"):][:500])


def main():
    master, built = build_all()
    print("[1] builder")
    builder_checks(built)
    print("[2] direct and French notebooks differ only where intended")
    direct_french_checks(built)
    print("[3] run names")
    name_checks(built, master)
    print("[4] the masking-minimum arm on a real (small) WavLM")
    maskmin_checks(master)
    print("[5] the aggregator")
    aggregator_checks()
    n_fail = len(FAILS)
    print(f"\n{'ALL CHECKS PASS' if not n_fail else str(n_fail) + ' CHECKS FAILED'}")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
