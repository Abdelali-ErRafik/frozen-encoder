"""End-to-end smoke test for VAM_ECAPA_Stage3_Kaggle.ipynb. Runs on CPU, no data.

It executes the Stage 3 notebook's REAL code cells, in order, against a tiny synthetic dataset laid
out like LibriSpeech, for the four Stage 3 recipes plus the plain default, then:

  * runs a few unit checks inside each process (speed change direction, short window really
    inside the long clip, no gradient through the teacher, class count)
  * proves the Stage 3 notebook with every option OFF reproduces the Stage 2 control exactly
    (same scores, same loss), so a Stage 3 result is comparable with the Stage 2 numbers
  * proves a different TRAIN_SEED changes the model but never the exam (same fingerprints)
  * runs the Stage 3 aggregator on what the runs produce, and tests its pre-registered rule
  * checks the four per-person notebooks are up to date

Nothing is mocked except the pretrained WavLM download (replaced by a stand-in that still turns
audio into spectral features) and the GPU. What it cannot catch: anything that only happens on a
real GPU or with the real dataset. The first epoch on Kaggle is the test for that.

    python tests/smoke_test_stage3.py        (from the Implementation folder)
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
ROOT = HERE.parent                        # the Implementation folder
SRC, SCRIPTS = ROOT / "src", ROOT / "scripts"
NOTEBOOK = ROOT / "notebooks" / "VAM_ECAPA_Stage3_Kaggle.ipynb"
sys.path[:0] = [str(HERE), str(SCRIPTS / "build"), str(SRC), str(SCRIPTS)]

import smoke_test_grid as grid            # the synthetic dataset and the Checks helper  # noqa: E402
import build_stage3_notebooks as bsn      # noqa: E402

# (name, TRAIN_SEED, CONSISTENCY, SPEED_PERTURB)
RUNS = [("default", 1234, 0.0, False), ("dist", 1234, 5.0, False), ("sp", 1234, 0.0, True),
        ("dist_sp", 1234, 5.0, True), ("control2", 4321, 0.0, False)]


# ===================================================================== worker
def unit_checks(ns, cfg):
    """Checks that need the notebook's own objects, run inside the worker process."""
    import random
    import numpy as np
    import torch

    SR = ns["SR"]
    n_spk = len(ns["train_spk"])
    assert ns["N_CLASSES"] == n_spk * (3 if cfg["sp"] else 1), "class count"

    # speed change: right length, and the right direction (faster means higher)
    f0 = 440.0
    x = np.sin(2 * np.pi * f0 * np.arange(2 * SR) / SR).astype("float32")
    for f in (0.9, 1.1):
        y = ns["change_speed"](x, f)
        assert abs(len(y) - len(x) / f) <= 1, f"length at {f}x: {len(y)}"
        spec = np.abs(np.fft.rfft(y * np.hanning(len(y))))
        peak = int(np.argmax(spec)) * SR / len(y)
        assert abs(peak - f0 * f) < 3.0, f"pitch at {f}x: {peak:.1f} Hz, wanted {f0 * f:.1f}"
    assert ns["change_speed"](x, 1.0) is x

    # the consistency collate uses the SAME random numbers as the Stage 2 collate, and the
    # short window really lies inside the long clip
    batch = [(torch.arange(3 * SR, dtype=torch.float32) + 1000 * i, i) for i in range(4)]
    for seed in (11, 12, 13, 14, 15, 16):
        random.seed(seed)
        a = ns["mixed_collate"](batch)
        random.seed(seed)
        short, long_, lab = ns["mixed_collate_views"](batch)
        assert torch.equal(a[0], short) and torch.equal(a[1], lab), "collate random numbers differ"
        assert long_.shape == (4, 3 * SR)
        n = short.shape[1]
        for i in range(4):
            s = int(round(short[i, 0].item() - 1000 * i))
            assert torch.equal(long_[i, s:s + n], short[i]), "short window is not inside the clip"

    # the dataset: right length, finite, and labels offset by speed only when asked
    ds = ns["train_ds"]
    base = ds.items[0][1]
    seen = set()
    for _ in range(40):
        w, lab = ds[0]
        assert w.shape[0] == ds.crop and bool(torch.isfinite(w).all())
        seen.add(lab)
    if cfg["sp"]:
        assert seen == {base, base + n_spk, base + 2 * n_spk}, f"speed labels {seen}"
    else:
        assert seen == {base}, f"labels without speed perturbation {seen}"

    # the teacher branch carries no gradient
    ns["model"].train()
    with torch.no_grad():
        e = ns["model"](torch.randn(2, 3 * SR))
    assert not e.requires_grad
    print("UNIT OK")


def worker(cfg, root):
    """Run every code cell of the Stage 3 notebook for ONE configuration."""
    import matplotlib
    matplotlib.use("Agg")
    import torch

    class _Cfg:
        num_hidden_layers = 12
        hidden_size = 768

    class _FakeWavLM(torch.nn.Module):
        """Frame-wise log spectrum, projected to 768-d: carries pitch, like WavLM."""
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
        src = src.replace("/kaggle/input", f"{rootp}/input")
        src = src.replace("/kaggle/working", f"{rootp}/working")
        if "THE ONLY CELL YOU EDIT" in src:
            subs = [(r"^TRAIN_SEED\s*=\s*\d+", f"TRAIN_SEED = {cfg['seed']}"),
                    (r"^CONSISTENCY\s*=\s*[0-9.]+", f"CONSISTENCY = {cfg['cons']}"),
                    (r"^SPEED_PERTURB\s*=\s*\w+", f"SPEED_PERTURB = {cfg['sp']}"),
                    (r"^EPOCHS\s*=\s*\d+", "EPOCHS = 3"),
                    (r"^N_TRIALS\s*=\s*\d+", "N_TRIALS = 80"),
                    (r"^POOL_PER_SPK\s*=\s*\d+", "POOL_PER_SPK = 10")]
            for pat, rep in subs:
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


# ===================================================================== orchestrator
def orchestrate():
    import numpy as np
    chk = grid.Checks()
    # --reuse <folder> skips the slow part (the six training processes) and reads what they left
    # in <folder>: for developing the checks below, never for the real run.
    reuse = pathlib.Path(sys.argv[sys.argv.index("--reuse") + 1]) if "--reuse" in sys.argv else None
    base = reuse or pathlib.Path(tempfile.mkdtemp(prefix="vam_s3_smoke_"))
    print(f"scratch: {base}" + ("   (REUSED: the workers are not run again)" if reuse else "") + "\n")

    print("[1] synthetic LibriSpeech-shaped dataset")
    if not reuse:
        grid.make_dataset(base / "data")
    chk("dataset written", len(list((base / "data" / "input").rglob("*.flac"))) == 140)

    def fresh_root(name):
        r = base / name
        shutil.copytree(base / "data", r)
        return r

    def run(cmd, label):
        p = subprocess.run(cmd, capture_output=True, text=True)
        ok = p.returncode == 0 and "WORKER OK" in p.stdout
        if not ok:
            print("\n--- stdout (tail) ---\n" + p.stdout[-2200:])
            print("--- stderr (tail) ---\n" + p.stderr[-2200:])
        return ok, p.stdout

    print("\n[2] the Stage 2 control, and every Stage 3 recipe, one process each")
    roots = {}
    if reuse:
        for name in ["grid_control"] + [r[0] for r in RUNS]:
            roots[name] = base / name
        for derived in ("stage3", "bad", "mislabelled", "partial", "layout"):   # left by an earlier pass
            shutil.rmtree(base / derived, ignore_errors=True)
    else:
        roots["grid_control"] = fresh_root("grid_control")
        ok, _ = run([sys.executable, str(HERE / "smoke_test_grid.py"), "--worker", "mixed", "False",
                     "False", str(roots["grid_control"])], "grid control")
        chk("Stage 2 control (mixed_novam, Grid notebook) ran", ok)
        if not ok:
            sys.exit(1)
        for name, seed, cons, sp in RUNS:
            roots[name] = fresh_root(name)
            cfg = dict(seed=seed, cons=cons, sp=sp)
            ok, out = run([sys.executable, str(pathlib.Path(__file__).resolve()), "--worker",
                           json.dumps(cfg), str(roots[name])], name)
            chk(f"{name}: every notebook cell ran", ok)
            chk(f"{name}: unit checks passed", ok and "UNIT OK" in out)
            if not ok:
                print("\nStopping: the notebook does not run.")
                sys.exit(1)

    runs, ckpts = {}, {}
    for name, seed, cons, sp in RUNS:
        rn = bsn.run_name(seed, cons, sp)
        f = roots[name] / "working" / f"results_{rn}.json"
        chk(f"{name}: wrote results_{rn}.json", f.exists())
        runs[name] = json.loads(f.read_text())
        ckpts[name] = roots[name] / "working" / f"{rn}.pt"
    control = json.loads((roots["grid_control"] / "working" / "results_mixed_novam.json").read_text())

    print("\n[3] each results file is complete and says what it is")
    need = {"run_name", "train_seconds", "use_archive", "gate", "mixed", "split_hash", "trials_hash",
            "n_trials", "eer", "labels", "scores", "history", "params_total", "params_trainable",
            "skipped_batches", "dial", "dial_check", "gate_stats", "amp", "gpu", "train_seed",
            "consistency", "speed_perturb", "epochs", "train_speakers", "test_speakers"}
    from vam_ecapa_impl import compute_eer
    import torch
    for name, seed, cons, sp in RUNS:
        r = runs[name]
        rn = bsn.run_name(seed, cons, sp)
        chk(f"{name}: all fields present", need <= set(r), f"missing {need - set(r)}")
        chk(f"{name}: the run name is {rn}", r["run_name"] == rn)
        chk(f"{name}: settings recorded", r["train_seed"] == seed and r["consistency"] == cons
            and r["speed_perturb"] == sp and r["config"]["train_seed"] == seed
            and r["config"]["consistency"] == cons and r["config"]["speed_perturb"] == sp)
        chk(f"{name}: mixed clips, no archive, no gate",
            r["mixed"] and not r["use_archive"] and not r["gate"])
        chk(f"{name}: no skipped batches", r["skipped_batches"] == 0)
        chk(f"{name}: no dial and no gate readout", r["dial"] is None and r["gate_stats"] is None)
        labs = np.array(r["labels"])
        worst = max(abs(compute_eer(np.array(r["scores"][k]), labs)[0] * 100 - r["eer"][k]["eer"])
                    for k in r["eer"])
        chk(f"{name}: stored scores reproduce the reported EER", worst < 1e-9, f"{worst:.1e}")
        cons_hist = [h["cons"] for h in r["history"]]
        if cons > 0:
            chk(f"{name}: the consistency distance was measured every epoch",
                len(cons_hist) == 3 and all(0 < c < 2 for c in cons_hist),
                " ".join(f"{c:.3f}" for c in cons_hist))
        else:
            chk(f"{name}: no consistency distance when it is off", all(c == 0 for c in cons_hist))
        ck = torch.load(ckpts[name], map_location="cpu")
        head = next(v for v in ck["loss_fn"].values() if v.ndim == 2)
        want = r["train_speakers"] * (3 if sp else 1)
        chk(f"{name}: the AAM head has {want} classes", head.shape[0] == want, f"{head.shape[0]}")
        chk(f"{name}: the checkpoint carries its settings",
            ck["config"]["consistency"] == cons and ck["config"]["speed_perturb"] == sp
            and ck["config"]["train_seed"] == seed)
    extra = runs["sp"]["params_trainable"] - runs["default"]["params_trainable"]
    chk("speed perturbation adds only the 2x larger classifier head",
        extra == 2 * runs["default"]["train_speakers"] * 192, f"{extra:,} parameters")
    chk("consistency adds no parameters",
        runs["dist"]["params_total"] == runs["default"]["params_total"]
        and runs["dist"]["params_trainable"] == runs["default"]["params_trainable"])

    print("\n[4] the new notebook with every option off IS the Stage 2 control")
    d = runs["default"]
    same_scores = all(d["scores"][k] == control["scores"][k] for k in d["scores"])
    chk("identical trial scores at 1 s, 2 s and 3 s", same_scores)
    chk("identical loss curve", [h["loss"] for h in d["history"]]
        == [h["loss"] for h in control["history"]])
    chk("identical accuracy curve", [h["acc"] for h in d["history"]]
        == [h["acc"] for h in control["history"]])
    chk("identical parameter counts", d["params_total"] == control["params_total"]
        and d["params_trainable"] == control["params_trainable"])

    print("\n[5] a different TRAIN_SEED changes the model, never the exam")
    chk("a different training seed gives different scores",
        runs["control2"]["scores"]["1.0"] != d["scores"]["1.0"])
    for field in ("split_hash", "trials_hash", "n_trials", "train_speakers", "test_speakers"):
        vals = {r[field] for r in list(runs.values()) + [control]}
        chk(f"{field} identical in all six processes", len(vals) == 1, f"{sorted(vals)}")
    chk("the two recipes with consistency differ from the control",
        runs["dist"]["scores"]["1.0"] != d["scores"]["1.0"]
        and runs["dist_sp"]["scores"]["1.0"] != runs["sp"]["scores"]["1.0"])

    print("\n[6] the Stage 3 aggregator")
    agg = [sys.executable, str(SCRIPTS / "aggregate_stage3.py")]
    s3 = base / "stage3"
    s3.mkdir()
    shutil.copy(roots["grid_control"] / "working" / "results_mixed_novam.json", s3)
    for name, seed, cons, sp in RUNS[1:]:
        rn = bsn.run_name(seed, cons, sp)
        shutil.copy(roots[name] / "working" / f"results_{rn}.json", s3)
    p = subprocess.run(agg + [str(s3), "--boot", "200"], capture_output=True, text=True)
    chk("aggregator runs on all five", p.returncode == 0, p.stderr[-300:])
    for f in ("STAGE3_RESULTS.md", "stage3_summary.json", "stage3_results.png"):
        chk(f"wrote {f}", (s3 / f).exists() and (s3 / f).stat().st_size > 500)
    md = (s3 / "STAGE3_RESULTS.md").read_text(encoding="utf-8")
    chk("found 5/5 runs", "found 5/5" in p.stdout)
    chk("measures luck with the control rerun", "How much does luck alone move a number?" in md
        and "control again minus control" in md)
    chk("a verdict row for each of the three recipes",
        all(f"| {n} | **" in md for n in ("consistency only", "speed perturbation only",
                                          "consistency + speed perturbation")))
    chk("states the headline", "recipes SUPPORTED" in md or "No recipe is SUPPORTED" in md)
    summ = json.loads((s3 / "stage3_summary.json").read_text())
    chk("summary has the luck gap and three verdicts",
        summ["luck"] is not None and len(summ["verdicts"]) == 3)

    bad = base / "bad"
    shutil.copytree(s3, bad, ignore=shutil.ignore_patterns("*.png", "*.md"))
    f = bad / "results_mixed_novam_sp.json"
    r = json.loads(f.read_text())
    r["trials_hash"] = "deadbeef0000"
    f.write_text(json.dumps(r))
    p = subprocess.run(agg + [str(bad), "--boot", "20"], capture_output=True, text=True)
    chk("refuses runs from different exams", p.returncode == 2 and "REFUSING" in p.stdout)

    mis = base / "mislabelled"
    mis.mkdir()
    shutil.copy(s3 / "results_mixed_novam.json", mis)
    shutil.copy(s3 / "results_mixed_novam_sp.json", mis / "results_mixed_novam_dist.json")
    p = subprocess.run(agg + [str(mis), "--boot", "20"], capture_output=True, text=True)
    chk("refuses a file that is not the recipe its name promises",
        p.returncode == 2 and "not the recipe its name promises" in p.stdout)

    part = base / "partial"
    part.mkdir()
    shutil.copy(s3 / "results_mixed_novam.json", part)
    shutil.copy(s3 / "results_mixed_novam_dist.json", part)
    p = subprocess.run(agg + [str(part), "--boot", "20"], capture_output=True, text=True)
    chk("one recipe and one control: runs, lists what is missing, never says SUPPORTED",
        p.returncode == 0 and "missing:" in p.stdout and ("PENDING" in p.stdout
        or "NOT SUPPORTED" in p.stdout) and "**SUPPORTED**" not in p.stdout, p.stderr[-200:])

    lay = base / "layout"
    (lay / "stage2").mkdir(parents=True)
    (lay / "stage3").mkdir()
    shutil.copy(s3 / "results_mixed_novam.json", lay / "stage2")
    for n in ("results_mixed_novam_dist.json", "results_mixed_novam_seed4321.json"):
        shutil.copy(s3 / n, lay / "stage3")
    p = subprocess.run(agg + [str(lay / "stage3"), "--boot", "20"], capture_output=True, text=True)
    chk("finds the Stage 2 control in the sibling stage2/ folder",
        p.returncode == 0 and "found 3/5" in p.stdout, p.stderr[-200:])

    print("\n[7] the pre-registered rule, on made-up numbers")
    import aggregate_stage3 as a3

    def fake(means, spread=0.0):
        """runs and boots where every difference has a known point value and interval."""
        rr, bb = {}, {te: {} for te in a3.DURS}
        noise = np.linspace(-1, 1, 200)
        for k, per in means.items():
            rr[k] = {"eer": {str(te): {"eer": per[i]} for i, te in enumerate(a3.DURS)}}
            for i, te in enumerate(a3.DURS):
                bb[te][k] = per[i] + spread * noise * (1 if k in a3.VARIANTS else 0)
        return rr, bb

    ctrl = {"mixed_novam": (7.8, 3.0, 2.1), "mixed_novam_seed4321": (7.6, 3.1, 2.2)}
    rr, bb = fake({**ctrl, "mixed_novam_dist": (6.5, 2.9, 2.1)}, spread=0.3)
    chk("a clear win at 1 s against both controls, worse nowhere: SUPPORTED",
        a3.verdict(rr, bb, "mixed_novam_dist")[0] == "SUPPORTED")
    rr, bb = fake({**ctrl, "mixed_novam_dist": (7.2, 3.0, 2.1)}, spread=0.3)
    chk("a gain of only 0.4 to 0.6 points at 1 s: INCONCLUSIVE",
        a3.verdict(rr, bb, "mixed_novam_dist")[0] == "INCONCLUSIVE")
    rr, bb = fake({**ctrl, "mixed_novam_dist": (6.5, 3.0, 2.9)}, spread=0.2)
    chk("a win at 1 s but clearly worse at 3 s: NOT SUPPORTED",
        a3.verdict(rr, bb, "mixed_novam_dist")[0] == "NOT SUPPORTED")
    rr, bb = fake({**ctrl, "mixed_novam_dist": (6.5, 3.0, 2.1)}, spread=3.0)
    chk("a gain inside a wide interval: INCONCLUSIVE",
        a3.verdict(rr, bb, "mixed_novam_dist")[0] == "INCONCLUSIVE")
    rr, bb = fake({"mixed_novam": (7.8, 3.0, 2.1), "mixed_novam_dist": (6.5, 2.9, 2.1)}, spread=0.3)
    chk("no control rerun yet: PENDING, never SUPPORTED",
        a3.verdict(rr, bb, "mixed_novam_dist")[0] == "PENDING")
    rr, bb = fake({**ctrl, "mixed_novam_dist": (6.5, 2.9, 2.1)}, spread=0.3)
    rr["mixed_novam_seed4321"]["eer"]["1.0"]["eer"] = 6.9
    bb[1.0]["mixed_novam_seed4321"] = np.full(200, 6.9)
    chk("a lucky control rerun (6.9) blocks a 6.5 result: it must beat BOTH controls",
        a3.verdict(rr, bb, "mixed_novam_dist")[0] == "INCONCLUSIVE")

    print("\n[8] the four per-person notebooks")
    import contextlib
    import io
    try:
        import nbformat
    except ImportError:
        nbformat = None
    master = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    chk("the master is up to date with the Grid master", master == bsn.build_master(),
        "run scripts/build/build_stage3_notebooks.py")
    seen = set()
    for person, label, seed, cons, sp, what in bsn.ASSIGNMENTS:
        path = bsn.OUT / person / bsn.file_name(label, seed, cons, sp)
        n = f"{person}/{path.name}"
        chk(f"{n} exists", path.exists())
        if not path.exists():
            continue
        seen.add(path.resolve())
        nb = json.loads(path.read_text(encoding="utf-8"))
        chk(f"{n} is up to date with the master",
            nb == bsn.make(master, person, label, seed, cons, sp, what),
            "run scripts/build/build_stage3_notebooks.py")
        diff = [i for i, (a, b) in enumerate(zip(master["cells"], nb["cells"])) if a != b]
        chk(f"{n}: only the intro and the configuration cell differ",
            len(master["cells"]) == len(nb["cells"]) and all(
                i == 0 or "THE ONLY CELL YOU EDIT" in "".join(master["cells"][i]["source"])
                for i in diff), f"cells {diff}")
        cfg = next(c for c in nb["cells"] if c["cell_type"] == "code"
                   and "PRESET for" in "".join(c["source"]))
        ns = {}
        with contextlib.redirect_stdout(io.StringIO()):
            exec("".join(cfg["source"]), ns)
        chk(f"{n}: its settings say {bsn.run_name(seed, cons, sp)}",
            ns["RUN_NAME"] == bsn.run_name(seed, cons, sp) and ns["TRAIN_SEED"] == seed
            and ns["CONSISTENCY"] == cons and ns["SPEED_PERTURB"] is sp
            and ns["TRAIN_SECONDS"] == "mixed" and ns["USE_ARCHIVE"] is False
            and ns["GATE"] is False and ns["SEED"] == 1234)
        intro = "".join(nb["cells"][0]["source"])
        chk(f"{n}: the banner says to commit and names the result file",
            "Save & Run All (Commit)" in intro
            and f"results_{bsn.run_name(seed, cons, sp)}.json" in intro)
        if nbformat is not None:
            nbformat.validate(nbformat.reads(json.dumps(nb), as_version=4))
            chk(f"{n} is a valid notebook", True)
    chk("no stray notebooks in stage3/", not [q for q in bsn.OUT.glob("*/*.ipynb")
                                              if q.resolve() not in seen])
    chk("the four recipes are the three variants and the control rerun",
        sorted((c > 0, sp, s != 1234) for _, _, s, c, sp, _ in bsn.ASSIGNMENTS)
        == sorted([(True, False, False), (False, True, False), (True, True, False),
                   (False, False, True)]))
    chk("every file name is unique",
        len({bsn.file_name(l, s, c, sp) for _, l, s, c, sp, _ in bsn.ASSIGNMENTS})
        == len(bsn.ASSIGNMENTS))
    chk("the file names match the ones the aggregator looks for",
        {bsn.run_name(s, c, sp) for _, _, s, c, sp, _ in bsn.ASSIGNMENTS}
        == {"mixed_novam_dist", "mixed_novam_sp", "mixed_novam_dist_sp", "mixed_novam_seed4321"})

    if not reuse:
        shutil.rmtree(base, ignore_errors=True)
    n_ok = sum(1 for r in chk.rows if r[0])
    print(f"\n{n_ok}/{len(chk.rows)} checks passed")
    print("RESULT:", "PASS" if chk.ok else "FAIL")
    sys.exit(0 if chk.ok else 1)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(json.loads(sys.argv[2]), sys.argv[3])
    else:
        orchestrate()
