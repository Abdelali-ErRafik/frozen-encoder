"""Smoke test for Stage 6. CPU, no data.

  [1] the WavLM mode code of the ablation notebooks, run on a small REAL transformers WavLM (random weights): each
      mode switches on exactly its one part (dropout / LayerDrop / time masking) and nothing else; full train mode
      switches on all three (so the test can see each part); eval mode none
  [2] each ablation notebook runs end to end (stand-in WavLM, 3 epochs, 80 trials) and records its setting
  [3] the Colab copies are the Kaggle presets with only the folders, the banner and the two Colab cells changed
  [4] Mohamed's notebook copy differs from the original ONLY in the intended lines; its training-mode function
      keeps a real WavLM fully in eval mode while the rest trains
  [5] the notebooks on disk are what the builder writes today
  [6] the aggregator gives the expected verdicts on stand-in result files, and refuses a mislabelled one

    python tests/smoke_test_stage6.py        (from the Implementation folder)
"""
import ast
import copy
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "scripts" / "build"), str(ROOT / "src"), str(ROOT / "scripts")]

import smoke_test_grid as grid              # noqa: E402
import build_stage6_notebooks as b6         # noqa: E402
import build_stage5_colab as bc             # noqa: E402


def src(c):
    return "".join(c["source"])


def tiny_wavlm():
    import torch
    from transformers import WavLMConfig, WavLMModel
    cfg = WavLMConfig(hidden_size=32, num_hidden_layers=4, num_attention_heads=2, intermediate_size=64,
                      conv_dim=(32, 32), conv_kernel=(10, 3), conv_stride=(5, 2), num_conv_pos_embeddings=16,
                      num_conv_pos_embedding_groups=2, hidden_dropout=0.1, attention_dropout=0.1,
                      activation_dropout=0.1, feat_proj_dropout=0.1, layerdrop=0.5, mask_time_prob=0.5,
                      mask_time_length=2, mask_time_min_masks=1, num_buckets=32, max_bucket_distance=100)
    torch.manual_seed(0)
    return WavLMModel(cfg)


def observe(w, passes=30):
    """Run w forward `passes` times; report which train-mode parts were actually active."""
    import torch
    import transformers.models.wavlm.modeling_wavlm as mw
    seen = {"dropout": 0, "masks": 0, "skips": 0}
    orig = mw._compute_mask_indices

    def counting(*a, **k):
        seen["masks"] += 1
        return orig(*a, **k)

    mw._compute_mask_indices = counting
    hooks = []
    for m in w.modules():
        if isinstance(m, torch.nn.Dropout) or type(m).__name__ == "WavLMAttention":
            hooks.append(m.register_forward_hook(lambda mod, i, o: seen.__setitem__("dropout", seen["dropout"] + int(mod.training))))
    calls = [0] * len(w.encoder.layers)
    for k, layer in enumerate(w.encoder.layers):
        hooks.append(layer.register_forward_hook(lambda mod, i, o, k=k: calls.__setitem__(k, calls[k] + 1)))
    try:
        with torch.no_grad():
            for _ in range(passes):
                w(torch.randn(2, 4000))
    finally:
        mw._compute_mask_indices = orig
        for h in hooks:
            h.remove()
    seen["skips"] = sum(passes - c for c in calls)
    return {k: v > 0 for k, v in seen.items()}


def mode_code():
    team = b6.make_ablation(json.loads(b6.MASTER.read_text(encoding="utf-8")), *b6.ABLATIONS[0])["cells"]
    cell = next(c for c in team if "def _wavlm_mode" in src(c))
    s = src(cell)
    return s[s.index("# STAGE 6: put the frozen WavLM"):]


def unit_modes(chk):
    code = mode_code()
    want = {  # (WAVLM_EVAL, WAVLM_ONLY) -> parts that must be active
        "full train mode": (False, None, {"dropout": True, "masks": True, "skips": True}),
        "eval mode": (True, None, {"dropout": False, "masks": False, "skips": False}),
        "only dropout": (False, "dropout", {"dropout": True, "masks": False, "skips": False}),
        "only layerdrop": (False, "layerdrop", {"dropout": False, "masks": False, "skips": True}),
        "only mask": (False, "mask", {"dropout": False, "masks": True, "skips": False}),
    }
    for name, (ev, only, exp) in want.items():
        w = tiny_wavlm()
        ns = {"WAVLM_EVAL": ev, "WAVLM_ONLY": only, "_wavlm_module": lambda w=w: w}
        exec(compile(code, "<mode code>", "exec"), ns)
        w.train()                        # what model.train() does to the frozen WavLM
        if ev or only:
            ns["_wavlm_mode"]()
        got = observe(w)
        chk(f"{name}: dropout {exp['dropout']}, masking {exp['masks']}, LayerDrop {exp['skips']}", got == exp, str(got))


def to_kaggle(nb):
    out = json.loads(json.dumps(nb))
    out["cells"] = [c for c in out["cells"] if "COLAB ONLY" not in src(c)]
    for c in out["cells"]:
        if c["cell_type"] == "code":
            c["source"] = src(c).replace(bc.IN_DIR, "/kaggle/input").replace(bc.WORK_DIR, "/kaggle/working").splitlines(keepends=True)
    return out


def parses(nb):
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            try:
                ast.parse("\n".join(l for l in src(c).splitlines() if not l.lstrip().startswith(("!", "%"))))
            except SyntaxError:
                return False
    return True


def colab_completion_checks(chk):
    kag_path = b6.OUT / "mohamed" / b6.COMPLETION_FILE
    col_path = b6.OUT / "mohamed" / ("colab_" + b6.COMPLETION_FILE)
    kag = json.loads(kag_path.read_text(encoding="utf-8"))
    col = json.loads(col_path.read_text(encoding="utf-8"))
    chk("run 1 Colab: two cells added, no /kaggle path left in code", len(col["cells"]) == len(kag["cells"]) + 2
        and all("/kaggle" not in src(c) for c in col["cells"] if c["cell_type"] == "code"))
    body = [json.loads(json.dumps(c)) for c in col["cells"] if "COLAB ONLY" not in src(c)][1:]
    for c in body:
        if c["cell_type"] == "code":
            c["source"] = src(c).replace(bc.IN_DIR, "/kaggle/input").replace(b6.COMPLETION_DRIVE, "/kaggle/working")
    want = kag["cells"][1:]
    chk("run 1 Colab: every other cell identical to the Kaggle copy", len(body) == len(want)
        and all(src(a) == src(b) for a, b in zip(body, want)))
    chk("run 1 Colab: output folder is on Google Drive (resumes after a disconnect)",
        any(f'OUT = Path("{b6.COMPLETION_DRIVE}") / RUN_NAME' in src(c) for c in col["cells"]))
    chk("run 1 Colab: Drive is mounted before the output folder is made",
        "drive.mount" in src(col["cells"][1]) and all("OUT = Path(" not in src(c) for c in col["cells"][:2]))
    chk("run 1 Colab: every code cell parses", parses(col))
    chk("run 1 Colab: on disk = what the builder writes today", col_path.read_text(encoding="utf-8")
        == json.dumps(b6.make_completion_colab(kag), indent=1, ensure_ascii=False))


def aggregator_checks(chk):
    import aggregate_stage6 as ag
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="vam_stage6_agg_"))
    for rel in (ag.ALL_ON, ag.ALL_OFF, ag.OLD_COMP):
        (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, tmp / rel)
    on, off, old = (json.loads((ROOT / r).read_text(encoding="utf-8")) for r in (ag.ALL_ON, ag.ALL_OFF, ag.OLD_COMP))
    new = copy.deepcopy(old)                                   # stand-in run 1: same gain as the old run
    new["run_name"] = "frozen_direct_completion_short_1s_wavlmeval"
    new["config"]["wavlm_eval_during_training"] = True
    (tmp / ag.NEW_COMP).write_text(json.dumps(new))

    def fake(base, part):
        d = copy.deepcopy(base)
        d["config"].update(wavlm_only=part, wavlm_eval=False, use_archive=False, train_seed=1234)
        (tmp / ag.ABL[part]).write_text(json.dumps(d))

    fake(on, "dropout")        # = all on   -> MAIN CAUSE
    fake(off, "mask")          # = all off  -> NOT A CAUSE
    ag.ROOT = str(tmp)
    bad, out = [], []
    r1 = ag.completion_part(out, bad)
    r2 = ag.ablation_part(out, bad)
    chk("aggregator: no refusal on valid stand-ins", not bad, "; ".join(bad))
    chk("aggregator: R1 = SURVIVES when completion keeps the old -1.7 gain", r1 == "SURVIVES", str(r1))
    chk("aggregator: R2 dropout = MAIN CAUSE when it equals all-on", r2 and r2["dropout"] == "MAIN CAUSE", str(r2))
    chk("aggregator: R2 mask = NOT A CAUSE when it equals all-off", r2 and r2["mask"] == "NOT A CAUSE", str(r2))
    chk("aggregator: R2 layerdrop = PENDING when missing", r2 and r2["layerdrop"] == "PENDING", str(r2))
    new2 = copy.deepcopy(old)                                  # the baseline itself as the "completion": no gain
    new2["run_name"] = new["run_name"]
    new2["eer"], new2["scores"] = new2["baseline_eer"], new2["baseline_scores"]
    (tmp / ag.NEW_COMP).write_text(json.dumps(new2))
    bad, out = [], []
    chk("aggregator: R1 = GONE when completion equals its baseline", ag.completion_part(out, bad) == "GONE")
    d = copy.deepcopy(on); d["config"].update(wavlm_only="mask")
    (tmp / ag.ABL["dropout"]).write_text(json.dumps(d))
    bad, out = [], []
    ag.ablation_part(out, bad)
    chk("aggregator: refuses a file whose setting does not match its name", any("wavlm_only" in b for b in bad))
    ag.ROOT = str(ROOT)
    shutil.rmtree(tmp, ignore_errors=True)


def orchestrate():
    chk = grid.Checks()
    print("[1] the mode code on a small real WavLM")
    unit_modes(chk)

    print("\n[2] each ablation notebook runs end to end (3 epochs, 80 trials)")
    base = pathlib.Path(tempfile.mkdtemp(prefix="vam_stage6_smoke_"))
    grid.make_dataset(base / "data")
    R = {}
    for run, person, part, hours in b6.ABLATIONS:
        nb = b6.OUT / person / b6.ablation_file(part)
        r = base / part
        shutil.copytree(base / "data", r)
        p = subprocess.run([sys.executable, str(HERE / "smoke_test_stage5.py"), "--worker", part, str(nb), "{}",
                            str(r), "stage6"], capture_output=True, text=True)
        ok = p.returncode == 0 and "WORKER OK" in p.stdout
        chk(f"run {run} ({part}): every cell ran", ok)
        chk(f"run {run} ({part}): printed its mode line", f"ONLY {part} on while training" in p.stdout)
        if not ok:
            print(p.stdout[-3000:], p.stderr[-3000:])
            sys.exit(1)
        f = r / "working" / f"results_mixed_novam_only{part}_ep3.json"
        R[part] = json.loads(f.read_text())
        cfg = R[part]["config"]
        chk(f"run {run} ({part}): setting recorded", cfg["wavlm_only"] == part and cfg["wavlm_eval"] is False
            and cfg["use_archive"] is False and cfg["train_seed"] == 1234)
    chk("same exam in every run", len({(d["split_hash"], d["trials_hash"]) for d in R.values()}) == 1)
    shutil.rmtree(base, ignore_errors=True)

    print("\n[3] Colab copies")
    for run, person, part, hours in b6.ABLATIONS:
        kag = json.loads((b6.OUT / person / b6.ablation_file(part)).read_text(encoding="utf-8"))
        col = json.loads((b6.OUT / person / ("colab_" + b6.ablation_file(part))).read_text(encoding="utf-8"))
        chk(f"run {run}: two cells added, no /kaggle left", len(col["cells"]) == len(kag["cells"]) + 2
            and all("/kaggle" not in src(c) for c in col["cells"]))
        body, want = to_kaggle(col)["cells"][1:], kag["cells"][1:]
        chk(f"run {run}: every other cell identical", len(body) == len(want)
            and all(src(a) == src(b) for a, b in zip(body, want)))
        chk(f"run {run}: every code cell parses", parses(col) and parses(kag))

    colab_completion_checks(chk)

    print("\n[4] Mohamed's notebook copy")
    orig = json.loads(b6.MOHAMED_NB.read_text(encoding="utf-8"))
    new = json.loads((b6.OUT / "mohamed" / b6.COMPLETION_FILE).read_text(encoding="utf-8"))
    changed = [i for i, (a, b) in enumerate(zip(orig["cells"], new["cells"])) if src(a) != src(b)]
    chk("same number of cells", len(orig["cells"]) == len(new["cells"]))
    chk("only the banner, the settings cell and the baseline-training cell changed",
        len(changed) == 3 and changed[0] == 0, str(changed))
    chk("every code cell parses", parses(new))
    for i in changed[1:]:
        removed = set(src(orig["cells"][i]).splitlines()) - set(src(new["cells"][i]).splitlines())
        chk(f"cell {i}: only intended lines replaced", all(
            any(k in l for k in ('RUN_NAME = "frozen_direct_completion_"', "config = dict(run_name=",
                                 "wavlm_eval_during_training=False", "source_history = fit_baseline(", "margin=0.2"))
            for l in removed), str(removed))
    cell = src(new["cells"][changed[2]])
    fn = cell[cell.index("def baseline_training_mode"):cell.index("source_history = fit_baseline(")]
    import torch
    w = tiny_wavlm()

    class _M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.frontend = torch.nn.Module()
            self.frontend.wavlm = w
            self.encoder = torch.nn.Linear(2, 2)

    m = _M()
    ns = {"model": m, "WAVLM_EVAL": True}
    exec(fn, ns)
    m.eval()
    ns["baseline_training_mode"]()
    chk("training mode function: the rest trains, WavLM fully in eval mode",
        m.training and m.encoder.training and not any(x.training for x in w.modules()))
    chk("with WavLM eval mode, a real WavLM shows no train-mode part", observe(w) == {"dropout": False, "masks": False, "skips": False})

    print("\n[5] notebooks on disk are what the builder writes today")
    master = json.loads(b6.MASTER.read_text(encoding="utf-8"))
    for run, person, part, hours in b6.ABLATIONS:
        kag = b6.make_ablation(master, run, person, part, hours)
        chk(f"run {run}: Kaggle preset up to date", (b6.OUT / person / b6.ablation_file(part)).read_text(encoding="utf-8")
            == json.dumps(kag, indent=1, ensure_ascii=False))
        chk(f"run {run}: Colab copy up to date", (b6.OUT / person / ("colab_" + b6.ablation_file(part))).read_text(encoding="utf-8")
            == json.dumps(b6.make_ablation_colab(kag, run, person, part, hours), indent=1, ensure_ascii=False))
    chk("run 1: Mohamed's copy up to date", (b6.OUT / "mohamed" / b6.COMPLETION_FILE).read_text(encoding="utf-8")
        == json.dumps(b6.make_completion(orig), indent=1, ensure_ascii=False))

    print("\n[6] aggregator")
    aggregator_checks(chk)

    n = len(chk.rows); bad = sum(not r[0] for r in chk.rows)
    print(f"\n{n - bad}/{n} checks pass")
    sys.exit(0 if chk.ok else 1)


if __name__ == "__main__":
    orchestrate()
