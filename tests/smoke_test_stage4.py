"""End-to-end smoke test for VAM_ECAPA_Stage4_Kaggle.ipynb. Runs on CPU, no data.

Executes the Stage 4 notebook's REAL code cells on a tiny synthetic LibriSpeech-shaped dataset for
the default (every Stage 4 option off) and Abdelali's three recipes, then checks:

  * inside each process: one WavLM pass feeds every head; the ensemble is the mean of the heads'
    normalised embeddings; the student's distillation loss sends no gradient into the heads; the
    parameters are not double counted; an EMA swap is exact and reversible; EMA weights differ
    from the raw ones after training
  * the Stage 4 notebook with every option off reproduces the Stage 2 control EXACTLY
  * every results file holds every system, and the stored system scores reproduce their EERs
  * the Stage 4 aggregator runs, refuses files from a different exam or with the wrong recipe
  * the three per-person notebooks are up to date

Nothing is mocked except the WavLM download (a stand-in that turns audio into spectral features)
and the GPU. A real GPU and the real dataset are the test the first Kaggle epoch gives.

    python tests/smoke_test_stage4.py [--reuse <scratch folder>]   (from the Implementation folder)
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
NOTEBOOK = ROOT / "notebooks" / "VAM_ECAPA_Stage4_Kaggle.ipynb"
sys.path[:0] = [str(HERE), str(SCRIPTS / "build"), str(SRC), str(SCRIPTS)]

import smoke_test_grid as grid            # noqa: E402
import build_stage4_notebooks as b4       # noqa: E402

# (name, N_HEADS, EMA_DECAY, STUDENT)
RUNS = [("default", 1, 0.0, 0.0), ("ema", 1, 0.99, 0.0), ("heads4", 4, 0.0, 0.0),
        ("student", 4, 0.0, 1.0)]


def unit_checks(ns, cfg):
    import torch
    import torch.nn.functional as F
    model = ns["model"]
    trainable = ns["trainable"]
    assert len({id(p) for p in trainable}) == len(trainable), "a parameter is counted twice"
    if ns["MULTI"]:
        assert len(model.heads) == cfg["heads"]
        assert (model.student is not None) == (cfg["student"] > 0)
        calls = {"n": 0}
        real = model.wavlm.forward

        def counting(*a, **k):
            calls["n"] += 1
            return real(*a, **k)
        model.wavlm.forward = counting
        x = torch.randn(3, 16000)
        model.eval()
        with torch.no_grad():
            embs, st = model.all_embs(x)
        assert calls["n"] == 1, f"all_embs ran WavLM {calls['n']} times"
        assert len(embs) == cfg["heads"] and all(e.shape == (3, 192) for e in embs)
        with torch.no_grad():
            model.mode = "ensemble"
            ens = model(x)
            want = torch.stack([F.normalize(e.float(), dim=1) for e in embs]).mean(0)
            assert torch.allclose(ens, want, atol=1e-5), "ensemble is not the mean of normalised heads"
            for k in range(cfg["heads"]):
                model.mode = k
                assert torch.allclose(model(x), embs[k], atol=1e-5), f"head {k} mode is wrong"
        model.wavlm.forward = real
        if model.student is not None:
            model.train()
            for p in trainable:
                p.grad = None
            embs, st = model.all_embs(x)
            teach = F.normalize(torch.stack([F.normalize(e.float(), dim=1) for e in embs]).mean(0), dim=1)
            (1 - F.cosine_similarity(st.float(), teach.detach(), dim=1)).mean().backward()
            leak = [n for n, p in model.heads.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0]
            assert not leak, f"the student's loss reached the heads: {leak[:3]}"
            got = [p for p in model.student.parameters() if p.grad is not None and p.grad.abs().sum() > 0]
            assert got, "the student's loss reached nothing"
            for p in trainable:
                p.grad = None
        model.mode = ns["MAIN_MODE"]
    ema = ns["ema"]
    if cfg["ema"] > 0:
        # at this point the main evaluation has swapped the EMA weights in: swap twice, nothing moves
        sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        ema.swap(model)
        moved = sum(int(not torch.equal(sd[k], model.state_dict()[k])) for k in ema.shadow)
        ema.swap(model)
        back = all(torch.equal(sd[k], v) for k, v in model.state_dict().items())
        assert moved > 0, "the EMA weights equal the raw weights after training"
        assert back, "two swaps did not restore the weights exactly"
    else:
        assert ema is None
    print("UNIT OK")


def worker(cfg, root):
    import matplotlib
    matplotlib.use("Agg")
    import torch

    class _Cfg:
        num_hidden_layers = 12
        hidden_size = 768

    class _FakeWavLM(torch.nn.Module):
        config = _Cfg()

        def __init__(self):
            super().__init__()
            g = torch.Generator().manual_seed(7)
            self.register_buffer("proj", torch.randn(161, 768, generator=g) / 161 ** 0.5)

        @classmethod
        def from_pretrained(cls, *a, **k):
            return cls()

        def forward(self, wav, output_hidden_states=False):
            b, n = wav.shape
            t = max(1, n // 320)
            fr = wav[:, : t * 320].reshape(b, t, 320) * torch.hann_window(320)
            feat = torch.log1p(torch.fft.rfft(fr, dim=-1).abs()) @ self.proj
            hs = tuple(feat * (1 + 0.05 * k) for k in range(13))
            return types.SimpleNamespace(hidden_states=hs, last_hidden_state=hs[-1])

    tf = types.ModuleType("transformers")
    tf.WavLMModel = _FakeWavLM
    sys.modules["transformers"] = tf
    ta = types.ModuleType("torchaudio")
    ta.__version__ = "stub"
    sys.modules["torchaudio"] = ta

    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    rootp = pathlib.Path(root).as_posix()
    ns = {"__name__": "__main__"}
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        src = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith(("!", "%")))
        src = src.replace("/kaggle/input", f"{rootp}/input").replace("/kaggle/working", f"{rootp}/working")
        if "THE ONLY CELL YOU EDIT" in src:
            for pat, rep in [(r"^N_HEADS\s*=\s*\d+", f"N_HEADS = {cfg['heads']}"),
                             (r"^EMA_DECAY\s*=\s*[0-9.]+", f"EMA_DECAY = {cfg['ema']}"),
                             (r"^STUDENT\s*=\s*[0-9.]+", f"STUDENT = {cfg['student']}"),
                             (r"^EPOCHS\s*=\s*\d+", "EPOCHS = 3"),
                             (r"^N_TRIALS\s*=\s*\d+", "N_TRIALS = 80"),
                             (r"^POOL_PER_SPK\s*=\s*\d+", "POOL_PER_SPK = 10")]:
                src, n = re.subn(pat, rep, src, flags=re.M)
                assert n == 1, f"config line not found: {pat}"
        if "WARMUP = 300" in src:
            src = src.replace("WARMUP = 300", "WARMUP = 2").replace("PEAK_LR = 2e-4", "PEAK_LR = 1e-3")
        src = src.replace("num_workers=2", "num_workers=0").replace("pin_memory=True", "pin_memory=False")
        try:
            exec(compile(src, f"<notebook cell {i}>", "exec"), ns)
        except SystemExit as e:
            raise RuntimeError(f"cell {i} exited: {e}")
    print("WORKER OK", ns["RUN_NAME"])
    unit_checks(ns, cfg)


def orchestrate():
    import numpy as np
    chk = grid.Checks()
    reuse = pathlib.Path(sys.argv[sys.argv.index("--reuse") + 1]) if "--reuse" in sys.argv else None
    base = reuse or pathlib.Path(tempfile.mkdtemp(prefix="vam_s4_smoke_"))
    print(f"scratch: {base}" + ("   (REUSED)" if reuse else "") + "\n")
    if not reuse:
        grid.make_dataset(base / "data")
    for d in ("s4", "bad", "wrong"):
        shutil.rmtree(base / d, ignore_errors=True)

    def fresh(name):
        r = base / name
        if not reuse:
            shutil.copytree(base / "data", r)
        return r

    def run(cmd):
        p = subprocess.run(cmd, capture_output=True, text=True)
        ok = p.returncode == 0 and "WORKER OK" in p.stdout
        if not ok:
            print("\n--- stdout ---\n" + p.stdout[-2500:] + "\n--- stderr ---\n" + p.stderr[-2500:])
        return ok, p.stdout

    print("[1] the Stage 2 control and every Stage 4 recipe, one process each")
    roots = {"grid_control": fresh("grid_control")}
    if not reuse:
        ok, _ = run([sys.executable, str(HERE / "smoke_test_grid.py"), "--worker", "mixed", "False", "False",
                     str(roots["grid_control"])])
        chk("Stage 2 control (Grid notebook) ran", ok)
        if not ok:
            sys.exit(1)
    for name, h, e, s in RUNS:
        roots[name] = fresh(name)
        if reuse:
            continue
        ok, out = run([sys.executable, str(pathlib.Path(__file__).resolve()), "--worker",
                       json.dumps(dict(heads=h, ema=e, student=s)), str(roots[name])])
        chk(f"{name}: every notebook cell ran", ok)
        chk(f"{name}: unit checks passed (one WavLM pass, ensemble mean, no gradient leak, exact EMA swap)",
            ok and "UNIT OK" in out)
        if not ok:
            sys.exit(1)

    print("\n[2] results files")
    from vam_ecapa_impl import compute_eer
    runs = {}
    for name, h, e, s in RUNS:
        rn = b4.run_name(h, e, s)
        f = roots[name] / "working" / f"results_{rn}.json"
        chk(f"{name}: wrote results_{rn}.json", f.exists())
        r = runs[name] = json.loads(f.read_text())
        chk(f"{name}: settings recorded", r["n_heads"] == h and r["ema_decay"] == e and r["student"] == s
            and r["config"]["n_heads"] == h)
        want = ([f"head{k}" for k in range(h)] + ["ensemble"] + (["student"] if s > 0 else [])) if (h > 1 or s > 0) \
            else (["ema", "raw"] if e > 0 else [])
        chk(f"{name}: systems {want}", list(r["systems"]) == want, f"{list(r['systems'])}")
        labs = np.array(r["labels"])
        worst = max([abs(compute_eer(np.array(r["systems"][n][L]), labs)[0] * 100 - r["system_eer"][n][L])
                     for n in r["systems"] for L in r["systems"][n]] or [0.0])
        chk(f"{name}: system scores reproduce their EERs", worst < 1e-9, f"{worst:.1e}")
        if want:
            main = "ema" if e > 0 else ("student" if s > 0 else "ensemble")
            gap = max(abs(r["system_eer"][main][L] - r["eer"][L]["eer"]) for L in r["eer"])
            chk(f"{name}: batched '{main}' matches the main result", gap < 2.0, f"gap {gap:.2f} points (tiny data)")
            chk(f"{name}: embedding times recorded", all(r["system_seconds"][n] > 0 for n in want))
    h4 = runs["heads4"]
    chk("the four heads are different models", len({tuple(h4["systems"][f"head{k}"]["1.0"][:20]) for k in range(4)}) == 4)
    chk("the ensemble differs from every head",
        all(h4["systems"]["ensemble"]["1.0"] != h4["systems"][f"head{k}"]["1.0"] for k in range(4)))
    one_head = runs["default"]["params_trainable"] - runs["default"]["train_speakers"] * 192
    extra = h4["params_trainable"] - runs["default"]["params_trainable"]
    chk("four heads add three heads' parameters (and three classifiers)",
        extra == 3 * (one_head + runs["default"]["train_speakers"] * 192), f"{extra:,}")
    chk("total params grow by three heads, not by three WavLMs",
        h4["params_total"] - runs["default"]["params_total"] == 3 * one_head,
        f"{h4['params_total'] - runs['default']['params_total']:,} vs {3 * one_head:,}")
    st = runs["student"]
    chk("the student distance was logged every epoch", all(0 < x["student"] < 2 for x in st["history"]))
    chk("the EMA run's raw and averaged weights give different scores",
        runs["ema"]["systems"]["ema"]["1.0"] != runs["ema"]["systems"]["raw"]["1.0"])

    print("\n[3] every option off IS the Stage 2 control")
    ctrl = json.loads((roots["grid_control"] / "working" / "results_mixed_novam.json").read_text())
    d = runs["default"]
    chk("identical trial scores at 1, 2 and 3 s", all(d["scores"][k] == ctrl["scores"][k] for k in d["scores"]))
    chk("identical loss curve", [x["loss"] for x in d["history"]] == [x["loss"] for x in ctrl["history"]])
    for field in ("split_hash", "trials_hash"):
        chk(f"{field} identical in every process", len({r[field] for r in list(runs.values()) + [ctrl]}) == 1)

    print("\n[4] the Stage 4 aggregator")
    agg = [sys.executable, str(SCRIPTS / "aggregate_stage4.py")]
    s4 = base / "s4"
    (s4 / "stage4").mkdir(parents=True)
    (s4 / "stage2").mkdir()
    (s4 / "stage3").mkdir()
    shutil.copy(roots["grid_control"] / "working" / "results_mixed_novam.json", s4 / "stage2")
    c2 = dict(ctrl)
    c2["run_name"] = "mixed_novam_seed4321"
    c2["config"] = dict(ctrl["config"], train_seed=4321)
    (s4 / "stage3" / "results_mixed_novam_seed4321.json").write_text(json.dumps(c2))
    for name, h, e, s in RUNS[1:]:
        rn = b4.run_name(h, e, s)
        shutil.copy(roots[name] / "working" / f"results_{rn}.json", s4 / "stage4")
    p = subprocess.run(agg + [str(s4 / "stage4"), "--boot", "100"], capture_output=True, text=True)
    chk("aggregator runs on the three runs and two controls", p.returncode == 0, p.stderr[-400:])
    md = (s4 / "stage4" / "STAGE4_RESULTS.md").read_text(encoding="utf-8") if p.returncode == 0 else ""
    chk("found 3/3 runs", "found 3/3" in p.stdout)
    chk("a verdict for each run", all(f"| {v} | **" in md for v in b4_runs_labels()))
    chk("within-run comparisons present", "averaged weights minus raw weights" in md
        and "ensemble minus head 0" in md and "student minus ensemble" in md)
    chk("the ensemble's measured cost is reported", "Measured cost" in md)
    bad = base / "bad"
    shutil.copytree(s4, bad)
    f = bad / "stage4" / "results_mixed_novam_ema.json"
    r = json.loads(f.read_text())
    r["trials_hash"] = "deadbeef0000"
    f.write_text(json.dumps(r))
    p = subprocess.run(agg + [str(bad / "stage4"), "--boot", "20"], capture_output=True, text=True)
    chk("refuses a run from a different exam", p.returncode == 2 and "REFUSING" in p.stdout)
    wrong = base / "wrong"
    shutil.copytree(s4, wrong)
    shutil.copy(wrong / "stage4" / "results_mixed_novam_heads4.json", wrong / "stage4" / "results_mixed_novam_ema.json")
    p = subprocess.run(agg + [str(wrong / "stage4"), "--boot", "20"], capture_output=True, text=True)
    chk("refuses a file that is not the recipe its name promises",
        p.returncode == 2 and "not what its name promises" in p.stdout)

    print("\n[5] the per-person notebooks")
    try:
        import nbformat
    except ImportError:
        nbformat = None
    master = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    chk("the master is up to date", master == b4.build_master(), "run scripts/build/build_stage4_notebooks.py")
    import contextlib
    import io
    for a in b4.ASSIGNMENTS:
        path = b4.OUT / a[0] / b4.file_name(a[1], a[2], a[3], a[4])
        n = path.name
        chk(f"{n} exists", path.exists())
        nb = json.loads(path.read_text(encoding="utf-8"))
        chk(f"{n} is up to date", nb == b4.make(master, *a))
        diff = [i for i, (x, y) in enumerate(zip(master["cells"], nb["cells"])) if x != y]
        chk(f"{n}: only the intro and the configuration cell differ", diff == [0, 2], f"{diff}")
        cfg = next(c for c in nb["cells"] if c["cell_type"] == "code" and "PRESET for" in "".join(c["source"]))
        ns = {}
        with contextlib.redirect_stdout(io.StringIO()):
            exec("".join(cfg["source"]), ns)
        chk(f"{n}: its settings say {b4.run_name(a[2], a[3], a[4])}",
            ns["RUN_NAME"] == b4.run_name(a[2], a[3], a[4]) and ns["N_HEADS"] == a[2]
            and ns["EMA_DECAY"] == a[3] and ns["STUDENT"] == a[4] and ns["SEED"] == 1234
            and ns["TRAIN_SEED"] == 1234 and ns["CONSISTENCY"] == 0 and ns["SPEED_PERTURB"] is False
            and ns["USE_ARCHIVE"] is False and ns["TRAIN_SECONDS"] == "mixed")
        if nbformat is not None:
            nbformat.validate(nbformat.reads(json.dumps(nb), as_version=4))
            chk(f"{n} is a valid notebook", True)

    if not reuse:
        shutil.rmtree(base, ignore_errors=True)
    n_ok = sum(1 for r in chk.rows if r[0])
    print(f"\n{n_ok}/{len(chk.rows)} checks passed")
    print("RESULT:", "PASS" if chk.ok else "FAIL")
    sys.exit(0 if chk.ok else 1)


def b4_runs_labels():
    import aggregate_stage4 as a4
    return list(a4.RUNS.values())


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(json.loads(sys.argv[2]), sys.argv[3])
    else:
        orchestrate()
