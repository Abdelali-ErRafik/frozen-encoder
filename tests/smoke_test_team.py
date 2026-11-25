"""End-to-end smoke test for VAM_ECAPA_Team_Kaggle.ipynb (Mohamed's, Abdellah's, Ahmed's runs). CPU, no data.

The stand-in WavLM here has 12 attention layers whose q_proj and v_proj weights are read directly
(as in the real WavLM, whose attention calls F.multi_head_attention_forward with q_proj.weight),
and dropout that obeys train / eval mode. So the test can check that:

  * every option off reproduces the Stage 4 notebook EXACTLY (which smoke_test_stage4 proves equal
    to the Stage 2 control), with the same stand-in
  * WAVLM_EVAL really keeps WavLM out of train mode while the heads train
  * AUGMENT keeps the length, stays finite and changes the audio
  * LoRA sits on the top layers only, starts as a no-op, trains, and leaves the frozen weights alone
  * LMFT raises the margin, keeps the "before" model, and logs its epochs
  * AS-norm replaces the main scores and is symmetric in the two sides of a trial
  * every results file says what it is; the team aggregator runs and refuses bad files
  * the six per-person notebooks are up to date

    python tests/smoke_test_team.py        (from the Implementation folder)
"""
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import types

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
SRC, SCRIPTS = ROOT / "src", ROOT / "scripts"
TEAM_NB = ROOT / "notebooks" / "VAM_ECAPA_Team_Kaggle.ipynb"
S4_NB = ROOT / "notebooks" / "VAM_ECAPA_Stage4_Kaggle.ipynb"
sys.path[:0] = [str(HERE), str(SCRIPTS / "build"), str(SRC), str(SCRIPTS)]

import smoke_test_grid as grid          # noqa: E402
import build_team_notebooks as bt       # noqa: E402

# (name, notebook, overrides)
RUNS = [("s4_default", "s4", {}), ("default", "team", {}),
        ("lmft", "team", {"LMFT_EPOCHS": "2"}), ("asnorm", "team", {"ASNORM": "True"}),
        ("wavlmeval", "team", {"WAVLM_EVAL": "True"}), ("aug", "team", {"AUGMENT": "True"}),
        ("ep", "team", {"EPOCHS": "6"}), ("lora", "team", {"LORA_RANK": "8", "LORA_LAYERS": "4"})]


def unit_checks(ns, name):
    import numpy as np
    import torch
    fake = sys.modules["transformers"].WavLMModel
    if name in ("default", "s4_default", "wavlmeval"):
        n_train = fake.TRAIN_CALLS
        if name == "wavlmeval":
            assert n_train == 0, f"WavLM ran in train mode {n_train} times"
        else:
            assert n_train > 0, "the plain run never put WavLM in train mode (the stand-in is wrong)"
    if name == "aug":
        x = np.sin(np.arange(16000) / 7.0).astype("float32")
        outs = [ns["augment_wave"](x) for _ in range(30)]
        assert all(len(o) == len(x) and np.isfinite(o).all() for o in outs)
        assert sum(not np.allclose(o, x) for o in outs) >= 15, "augmentation rarely changes the audio"
    if name == "lora":
        wav = ns["model"].frontend.wavlm
        top = list(range(12 - 4, 12))
        for i, layer in enumerate(wav.encoder.layers):
            has = hasattr(layer.attention.q_proj, "parametrizations")
            assert has == (i in top), f"layer {i} LoRA = {has}"
        lp = ns["LORA_PARAMS"]
        ids = {id(p) for p in ns["trainable"]}
        assert lp and all(id(p) in ids for p in lp), "LoRA parameters are not being trained"
        Bs = [p for p in lp if p.shape[1] == 8]
        assert any(p.abs().sum() > 0 for p in Bs), "LoRA B stayed at zero: no gradient reached it"
        orig = wav.encoder.layers[-1].attention.q_proj.parametrizations.weight.original
        assert not orig.requires_grad, "the frozen weight became trainable"
    if name == "lmft":
        assert abs(ns["loss_fn"].margin - ns["LMFT_MARGIN"]) < 1e-12
        assert len(ns["LMFT_HISTORY"]) == 2 and ns["PRE_LMFT"] is not None
        now = ns["model"].state_dict()
        assert any(not torch.equal(now[k], v) for k, v in ns["PRE_LMFT"].items() if v.dtype.is_floating_point), \
            "fine-tuning changed nothing"
    if name == "asnorm":
        assert ns["SCORES"][1.0][0] == ns["SYSTEMS"]["asnorm"]["1.0"], "the main scores are not AS-norm"
        E = torch.nn.functional.normalize(torch.randn(10, 192), dim=1)
        C = torch.nn.functional.normalize(torch.randn(30, 192), dim=1)
        pa, pb = ns["pair_a"], ns["pair_b"]
        ns["pair_a"], ns["pair_b"] = np.array([0, 1]), np.array([1, 0])
        s, _ = ns["as_norm"](E, C, top_k=5)
        ns["pair_a"], ns["pair_b"] = pa, pb
        assert torch.allclose(s[0], s[1]), "AS-norm is not symmetric"
    print("UNIT OK")


def worker(nbkind, overrides, root, name):
    import matplotlib
    matplotlib.use("Agg")
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _Cfg:
        num_hidden_layers = 12
        hidden_size = 768

    class _Att(nn.Module):
        def __init__(self, g):
            super().__init__()
            self.q_proj, self.v_proj = nn.Linear(768, 768), nn.Linear(768, 768)
            with torch.no_grad():
                for lin in (self.q_proj, self.v_proj):
                    lin.weight.copy_(torch.randn(768, 768, generator=g) * 0.02)
                    lin.bias.zero_()

    class _Layer(nn.Module):
        def __init__(self, g):
            super().__init__()
            self.attention = _Att(g)

    class _Enc(nn.Module):
        def __init__(self, g):
            super().__init__()
            self.layers = nn.ModuleList([_Layer(g) for _ in range(12)])

    class _FakeWavLM(nn.Module):
        """Spectral features, then 12 layers that read q_proj.weight directly, with mode-aware dropout."""
        config = _Cfg()
        TRAIN_CALLS = 0

        def __init__(self):
            super().__init__()
            g = torch.Generator().manual_seed(7)
            self.register_buffer("proj", torch.randn(161, 768, generator=g) / 161 ** 0.5)
            self.encoder = _Enc(g)

        @classmethod
        def from_pretrained(cls, *a, **k):
            return cls()

        def forward(self, wav, output_hidden_states=False):
            if self.training and torch.is_grad_enabled() is not None and wav.shape[0] > 2:
                type(self).TRAIN_CALLS += int(self.training)
            b, n = wav.shape
            t = max(1, n // 320)
            fr = wav[:, : t * 320].reshape(b, t, 320) * torch.hann_window(320)
            feat = torch.log1p(torch.fft.rfft(fr, dim=-1).abs()) @ self.proj
            hs = [feat]
            for layer in self.encoder.layers:
                a = layer.attention
                q = F.linear(feat, a.q_proj.weight, a.q_proj.bias)
                feat = feat + 0.1 * F.linear(torch.tanh(q), a.v_proj.weight, a.v_proj.bias)
                feat = F.dropout(feat, 0.1, self.training)
                hs.append(feat)
            return types.SimpleNamespace(hidden_states=tuple(hs), last_hidden_state=hs[-1])

    tf = types.ModuleType("transformers")
    tf.WavLMModel = _FakeWavLM
    sys.modules["transformers"] = tf
    ta = types.ModuleType("torchaudio")
    ta.__version__ = "stub"
    sys.modules["torchaudio"] = ta

    nb = json.loads((TEAM_NB if nbkind == "team" else S4_NB).read_text(encoding="utf-8"))
    rootp = pathlib.Path(root).as_posix()
    ns = {"__name__": "__main__"}
    over = {"EPOCHS": "3", "N_TRIALS": "80", "POOL_PER_SPK": "10", **overrides}
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        src = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith(("!", "%")))
        src = src.replace("/kaggle/input", f"{rootp}/input").replace("/kaggle/working", f"{rootp}/working")
        if "THE ONLY CELL YOU EDIT" in src:
            for k, v in over.items():
                src, n = re.subn(rf"^{k}\s*=\s*[^\s#]+", f"{k} = {v}", src, flags=re.M)
                assert n == 1, f"config line not found: {k}"
        if "WARMUP = 300" in src:
            src = src.replace("WARMUP = 300", "WARMUP = 2").replace("PEAK_LR = 2e-4", "PEAK_LR = 1e-3")
        src = src.replace("num_workers=2", "num_workers=0").replace("pin_memory=True", "pin_memory=False")
        if "def embed_file" in src:          # count WavLM train-mode calls during TRAINING only
            _FakeWavLM.FROZEN_COUNT = _FakeWavLM.TRAIN_CALLS
        try:
            exec(compile(src, f"<notebook cell {i}>", "exec"), ns)
        except SystemExit as e:
            raise RuntimeError(f"cell {i} exited: {e}")
    print("WORKER OK", ns["RUN_NAME"])
    unit_checks(ns, name)


def orchestrate():
    import numpy as np
    chk = grid.Checks()
    base = pathlib.Path(tempfile.mkdtemp(prefix="vam_team_smoke_"))
    print(f"scratch: {base}\n")
    grid.make_dataset(base / "data")

    print("[1] the Stage 4 default and every team recipe, one process each")
    roots = {}
    for name, kind, over in RUNS:
        r = roots[name] = base / name
        shutil.copytree(base / "data", r)
        p = subprocess.run([sys.executable, str(pathlib.Path(__file__).resolve()), "--worker", kind,
                            json.dumps(over), str(r), name], capture_output=True, text=True)
        ok = p.returncode == 0 and "WORKER OK" in p.stdout
        chk(f"{name}: every notebook cell ran", ok)
        chk(f"{name}: unit checks passed", ok and "UNIT OK" in p.stdout)
        if not ok:
            print("\n--- stdout ---\n" + p.stdout[-2500:] + "\n--- stderr ---\n" + p.stderr[-2500:])
            sys.exit(1)

    def res(name, rn):
        return json.loads((roots[name] / "working" / f"results_{rn}.json").read_text())
    # the test trains 3 epochs instead of 12, and the notebook names a non-12-epoch run "_ep<N>"
    names = {"s4_default": "mixed_novam", "default": "mixed_novam_ep3", "lmft": "mixed_novam_lmft_ep3",
             "asnorm": "mixed_novam_asnorm_ep3", "wavlmeval": "mixed_novam_wavlmeval_ep3",
             "aug": "mixed_novam_aug_ep3", "ep": "mixed_novam_ep6", "lora": "mixed_novam_lora8_ep3"}
    R = {}
    print("\n[2] results files")
    for name, rn in names.items():
        f = roots[name] / "working" / f"results_{rn}.json"
        chk(f"{name}: wrote results_{rn}.json", f.exists())
        R[name] = res(name, rn)
    chk("lmft: settings and history recorded", R["lmft"]["lmft_epochs"] == 2 and len(R["lmft"]["lmft_history"]) == 2
        and R["lmft"]["epochs"] == 3)
    chk("lmft: systems lmft and before_lmft", list(R["lmft"]["systems"]) == ["lmft", "before_lmft"])
    chk("lmft: the model changed", R["lmft"]["systems"]["lmft"]["1.0"] != R["lmft"]["systems"]["before_lmft"]["1.0"])
    chk("asnorm: main scores are the AS-norm system", R["asnorm"]["scores"]["1.0"] == R["asnorm"]["systems"]["asnorm"]["1.0"])
    chk("asnorm: raw and normalised differ", R["asnorm"]["systems"]["raw"]["1.0"] != R["asnorm"]["systems"]["asnorm"]["1.0"])
    from vam_ecapa_impl import compute_eer
    for nm in ("lmft", "asnorm"):
        labs = np.array(R[nm]["labels"])
        worst = max(abs(compute_eer(np.array(R[nm]["systems"][s][L]), labs)[0] * 100 - R[nm]["system_eer"][s][L])
                    for s in R[nm]["systems"] for L in R[nm]["systems"][s])
        chk(f"{nm}: system scores reproduce their EERs", worst < 1e-9)
    labs = np.array(R["asnorm"]["labels"])
    chk("asnorm: stored main scores reproduce the reported main EER",
        max(abs(compute_eer(np.array(R["asnorm"]["scores"][L]), labs)[0] * 100 - R["asnorm"]["eer"][L]["eer"])
            for L in R["asnorm"]["eer"]) < 1e-9)
    chk("ep: 6 epochs, the others 3", R["ep"]["epochs"] == 6 and R["default"]["epochs"] == 3)
    chk("lora: 98,304 LoRA parameters added (2 x 4 layers x rank 8 x (768 + 768))",
        R["lora"]["params_trainable"] - R["default"]["params_trainable"] == 98304,
        f"{R['lora']['params_trainable'] - R['default']['params_trainable']:,}")
    for nm in ("wavlmeval", "aug", "ep", "lora", "lmft"):
        chk(f"{nm}: a different model from the default", R[nm]["scores"]["1.0"] != R["default"]["scores"]["1.0"])

    print("\n[3] every option off IS the Stage 4 notebook (and so the control)")
    a, b = R["default"], R["s4_default"]
    chk("identical trial scores at 1, 2 and 3 s", all(a["scores"][k] == b["scores"][k] for k in a["scores"]))
    chk("identical loss curve", [h["loss"] for h in a["history"]] == [h["loss"] for h in b["history"]])
    chk("same exam in every process", len({(r["split_hash"], r["trials_hash"]) for r in R.values()}) == 1)

    print("\n[4] the team aggregator")
    agg = [sys.executable, str(SCRIPTS / "aggregate_team.py")]
    t = base / "agg"
    for d in ("team", "stage2", "stage3"):
        (t / d).mkdir(parents=True)
    shutil.copy(roots["s4_default"] / "working" / "results_mixed_novam.json", t / "stage2")
    c2 = dict(R["default"], run_name="mixed_novam_seed4321", config=dict(R["default"]["config"], train_seed=4321))
    (t / "stage3" / "results_mixed_novam_seed4321.json").write_text(json.dumps(c2))
    for nm, dest in (("lmft", "mixed_novam_lmft"), ("asnorm", "mixed_novam_asnorm"),
                     ("wavlmeval", "mixed_novam_wavlmeval"), ("aug", "mixed_novam_aug"), ("lora", "mixed_novam_lora8")):
        shutil.copy(roots[nm] / "working" / f"results_{names[nm]}.json", t / "team" / f"results_{dest}.json")
    shutil.copy(roots["ep"] / "working" / "results_mixed_novam_ep6.json", t / "team" / "results_mixed_novam_ep24.json")
    p = subprocess.run(agg + [str(t / "team"), "--boot", "100"], capture_output=True, text=True)
    chk("aggregator runs on six recipes and two controls", p.returncode == 0, p.stderr[-400:] + p.stdout[-400:])
    md = (t / "team" / "TEAM_RESULTS.md").read_text(encoding="utf-8") if p.returncode == 0 else ""
    chk("found 6/6", "found 6/6" in p.stdout)
    chk("a verdict for each recipe", md.count("| **") >= 6)
    chk("before-and-after rows for LMFT and AS-norm", "after LMFT minus before" in md and "AS-norm minus raw scores" in md)
    bad = base / "bad"
    shutil.copytree(t, bad)
    f = bad / "team" / "results_mixed_novam_aug.json"
    r = json.loads(f.read_text())
    r["trials_hash"] = "deadbeef0000"
    f.write_text(json.dumps(r))
    p = subprocess.run(agg + [str(bad / "team"), "--boot", "20"], capture_output=True, text=True)
    chk("refuses a run from a different exam", p.returncode == 2 and "REFUSING" in p.stdout)
    wrong = base / "wrong"
    shutil.copytree(t, wrong)
    shutil.copy(wrong / "team" / "results_mixed_novam_aug.json", wrong / "team" / "results_mixed_novam_lora8.json")
    p = subprocess.run(agg + [str(wrong / "team"), "--boot", "20"], capture_output=True, text=True)
    chk("refuses a file that is not the recipe its name promises", p.returncode == 2 and "not what its name promises" in p.stdout)

    print("\n[5] the six per-person notebooks")
    import contextlib
    import io
    try:
        import nbformat
    except ImportError:
        nbformat = None
    master = json.loads(TEAM_NB.read_text(encoding="utf-8"))
    chk("the master is up to date", master == bt.build_master(), "run scripts/build/build_team_notebooks.py")
    for a in bt.ASSIGNMENTS:
        path = bt.OUT / a[0] / bt.file_name(a[2])
        n = f"{a[0]}/{path.name}"
        chk(f"{n} exists", path.exists())
        nb = json.loads(path.read_text(encoding="utf-8"))
        chk(f"{n} is up to date", nb == bt.make(master, *a))
        diff = [i for i, (x, y) in enumerate(zip(master["cells"], nb["cells"])) if x != y]
        chk(f"{n}: only the intro and the configuration cell differ", diff == [0, 2], f"{diff}")
        cfg = next(c for c in nb["cells"] if c["cell_type"] == "code" and "PRESET for" in "".join(c["source"]))
        ns = {}
        with contextlib.redirect_stdout(io.StringIO()):
            exec("".join(cfg["source"]), ns)
        want = {**bt.DEFAULTS, **a[2]}
        chk(f"{n}: its settings say {bt.run_name(a[2])}",
            ns["RUN_NAME"] == bt.run_name(a[2]) and all(ns[k] == v for k, v in want.items())
            and ns["N_HEADS"] == 1 and ns["EMA_DECAY"] == 0 and ns["STUDENT"] == 0 and ns["SEED"] == 1234
            and ns["TRAIN_SEED"] == 1234 and ns["USE_ARCHIVE"] is False and ns["TRAIN_SECONDS"] == "mixed")
        if nbformat is not None:
            nbformat.validate(nbformat.reads(json.dumps(nb), as_version=4))
            chk(f"{n} is a valid notebook", True)

    shutil.rmtree(base, ignore_errors=True)
    n_ok = sum(1 for r in chk.rows if r[0])
    print(f"\n{n_ok}/{len(chk.rows)} checks passed")
    print("RESULT:", "PASS" if chk.ok else "FAIL")
    sys.exit(0 if chk.ok else 1)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(sys.argv[2], json.loads(sys.argv[3]), sys.argv[4], sys.argv[5])
    else:
        orchestrate()
