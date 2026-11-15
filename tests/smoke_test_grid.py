"""End-to-end smoke test for VAM_ECAPA_Grid_Kaggle.ipynb. Runs on CPU, no data.

It executes the notebook's REAL code cells, in order, against a tiny synthetic
dataset laid out like LibriSpeech, for all nine configurations (the six grid runs
and the three stage-2 runs), then runs both aggregators on what they produce.
Nothing is mocked except two things that cannot exist here: the pretrained WavLM
download (replaced by a stand-in that still turns audio into spectral features)
and the GPU.

What it catches: broken cells, wrong file names, a model built with the wrong
archive or gate setting, runs that are not comparable, scores that do not match
the reported EER, and broken aggregators. What it cannot catch: anything that
only happens on a real GPU or with the real dataset. The first epoch on Kaggle is
the test for that, and the notebook prints enough to tell.

    python tests/smoke_test_grid.py        (from the Implementation folder)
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
NOTEBOOK = ROOT / "notebooks" / "VAM_ECAPA_Grid_Kaggle.ipynb"

# (train length or "mixed", use_archive, gate)
GRID = [(tr, use, False) for tr in (1.0, 2.0, 3.0) for use in (True, False)]
STAGE2 = [("mixed", False, False), ("mixed", True, False), ("mixed", True, True)]
CONFIGS = GRID + STAGE2


def kind(use, gate):
    return "gate" if gate else ("vam" if use else "novam")


def run_name(tr, use, gate):
    if tr == "mixed":
        return f"mixed_{kind(use, gate)}"
    return f"train{tr:g}s_{kind(use, gate)}"


# ===================================================================== data
def make_dataset(root):
    """14 speakers x 10 utterances, LibriSpeech layout, one pitch per speaker."""
    import numpy as np
    import soundfile as sf

    rng = np.random.default_rng(0)
    base = pathlib.Path(root) / "input" / "librispeech" / "train-clean-100"
    for k in range(14):
        spk = f"{1000 + k}"
        f0 = 110.0 + 23.0 * k
        for u in range(10):
            n = int(rng.uniform(3.2, 5.0) * 16000)
            t = np.arange(n) / 16000.0
            w = sum(np.sin(2 * np.pi * f0 * h * t) / h for h in (1, 2, 3, 4))
            w = 0.25 * w / np.abs(w).max() + 0.02 * rng.standard_normal(n)
            d = base / spk / f"{200 + u // 5}"
            d.mkdir(parents=True, exist_ok=True)
            sf.write(str(d / f"{spk}-{200 + u // 5}-{u:04d}.flac"),
                     w.astype("float32"), 16000, format="FLAC")


# ===================================================================== worker
def worker(tr, use, gate, root):
    """Run every code cell of the notebook for ONE configuration."""
    import matplotlib
    matplotlib.use("Agg")
    import torch

    # ---- stand-ins -------------------------------------------------------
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
            hs = tuple(feat * (1 + 0.05 * k) for k in range(13))   # 13 states, like Kaggle
            return types.SimpleNamespace(hidden_states=hs, last_hidden_state=hs[-1])

    tf = types.ModuleType("transformers")
    tf.WavLMModel = _FakeWavLM
    sys.modules["transformers"] = tf
    ta = types.ModuleType("torchaudio")
    ta.__version__ = "stub"
    sys.modules["torchaudio"] = ta

    # ---- the notebook, patched only for speed and paths -------------------
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    rootp = pathlib.Path(root).as_posix()
    ns = {"__name__": "__main__"}
    tr_src = '"mixed"' if tr == "mixed" else f"{tr}"
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        src = "\n".join(l for l in src.splitlines()
                        if not l.lstrip().startswith(("!", "%")))
        src = src.replace("/kaggle/input", f"{rootp}/input")
        src = src.replace("/kaggle/working", f"{rootp}/working")
        if "THE ONLY CELL YOU EDIT" in src:
            subs = [(r"^TRAIN_SECONDS\s*=\s*[^\s#]+", f"TRAIN_SECONDS = {tr_src}"),
                    (r"^USE_ARCHIVE\s*=\s*\w+", f"USE_ARCHIVE = {use}"),
                    (r"^GATE\s*=\s*\w+", f"GATE = {gate}"),
                    (r"^EPOCHS\s*=\s*\d+", "EPOCHS = 3"),
                    (r"^N_TRIALS\s*=\s*\d+", "N_TRIALS = 80"),
                    (r"^POOL_PER_SPK\s*=\s*\d+", "POOL_PER_SPK = 10")]
            for pat, rep in subs:
                src, n = re.subn(pat, rep, src, flags=re.M)
                assert n == 1, f"config line not found: {pat}"
        if "WARMUP = 300" in src:
            src = src.replace("WARMUP = 300", "WARMUP = 2").replace(
                "PEAK_LR = 2e-4", "PEAK_LR = 1e-3")
        src = src.replace("num_workers=2", "num_workers=0").replace(
            "pin_memory=True", "pin_memory=False")
        try:
            exec(compile(src, f"<notebook cell {i}>", "exec"), ns)
        except SystemExit as e:
            raise RuntimeError(f"cell {i} exited: {e}")
    print("WORKER OK", run_name(tr, use, gate))


# ===================================================================== checks
class Checks:
    def __init__(self):
        self.rows = []

    def __call__(self, name, ok, detail=""):
        self.rows.append((bool(ok), name, detail))
        print(f"  {'PASS' if ok else 'FAIL'}  {name}  {detail}")

    @property
    def ok(self):
        return all(r[0] for r in self.rows)


def orchestrate():
    import numpy as np

    sys.path[:0] = [str(SRC), str(SCRIPTS)]
    chk = Checks()
    root = tempfile.mkdtemp(prefix="vam_smoke_")
    print(f"scratch: {root}\n")

    print("[1] synthetic LibriSpeech-shaped dataset")
    make_dataset(root)
    n_files = len(list(pathlib.Path(root, "input").rglob("*.flac")))
    chk("dataset written", n_files == 140, f"{n_files} files, 14 speakers")

    print("\n[2] every notebook cell, nine configurations, one process each")
    for tr, use, gate in CONFIGS:
        p = subprocess.run([sys.executable, str(pathlib.Path(__file__).resolve()),
                            "--worker", str(tr), str(use), str(gate), root],
                           capture_output=True, text=True)
        ok = p.returncode == 0 and "WORKER OK" in p.stdout
        chk(f"{run_name(tr, use, gate)} ran end to end", ok)
        if not ok:
            print("\n--- stdout (tail) ---\n" + p.stdout[-1800:])
            print("--- stderr (tail) ---\n" + p.stderr[-1800:])
            print("\nStopping: the notebook does not run.")
            shutil.rmtree(root, ignore_errors=True)
            sys.exit(1)

    work = pathlib.Path(root, "working")
    runs = {}
    for cfg in CONFIGS:
        f = work / f"results_{run_name(*cfg)}.json"
        chk(f"{run_name(*cfg)} wrote its results file", f.exists())
        runs[cfg] = json.loads(f.read_text())

    print("\n[3] each results file is complete and internally consistent")
    from vam_ecapa_impl import compute_eer
    need = {"run_name", "train_seconds", "use_archive", "gate", "mixed", "split_hash",
            "trials_hash", "n_trials", "eer", "labels", "scores", "history",
            "params_total", "params_trainable", "skipped_batches", "dial", "dial_check",
            "gate_stats", "amp", "gpu"}
    for cfg, r in runs.items():
        tr, use, gate = cfg
        n = run_name(*cfg)
        chk(f"{n}: all fields present", need <= set(r), f"missing {need - set(r)}")
        chk(f"{n}: config matches its name",
            r["train_seconds"] == tr and r["use_archive"] == use
            and r["gate"] == gate and r["mixed"] == (tr == "mixed"))
        chk(f"{n}: 3 test lengths, scores for each",
            set(r["eer"]) == {"1.0", "2.0", "3.0"}
            and all(len(r["scores"][k]) == r["n_trials"] for k in r["eer"]))
        labs = np.array(r["labels"])
        chk(f"{n}: trials balanced", labs.sum() == len(labs) // 2,
            f"{int(labs.sum())}/{len(labs)} same-speaker")
        worst = max(abs(compute_eer(np.array(r["scores"][k]), labs)[0] * 100
                        - r["eer"][k]["eer"]) for k in r["eer"])
        chk(f"{n}: stored scores reproduce the reported EER", worst < 1e-9,
            f"max diff {worst:.1e}")
        chk(f"{n}: no skipped batches", r["skipped_batches"] == 0)

        has_dial = use and not gate
        chk(f"{n}: dial measured only for a plain-archive model",
            (r["dial"] is not None) == has_dial)
        chk(f"{n}: gate readout only for the gated model",
            (r["gate_stats"] is not None) == gate)
        if has_dial:
            d = r["dial"]
            full = (set(d) == {"0.0", "0.25", "0.5", "0.75", "1.0", "1.5"}
                    and all(set(v) == {"1.0", "2.0", "3.0"} for v in d.values()))
            chk(f"{n}: dial has 6 strengths x 3 test lengths", full)
            chk(f"{n}: dial strength 1.0 agrees with the main results",
                r["dial_check"] is not None and r["dial_check"] < 0.5,
                f"gap {r['dial_check']:.3f} points")
        if gate:
            gs = r["gate_stats"]
            ok_g = all(0 < gs[k]["min"] <= gs[k]["mean"] <= gs[k]["max"] < 1
                       for k in ("1.0", "2.0", "3.0"))
            chk(f"{n}: gate values inside (0, 1) at every test length", ok_g,
                " ".join(f"{gs[k]['mean']:.3f}" for k in ("1.0", "2.0", "3.0")))

    print("\n[4] the archive and gate settings really change the model")
    for tr in (1.0, 2.0, 3.0):
        diff = runs[(tr, True, False)]["params_total"] - runs[(tr, False, False)]["params_total"]
        chk(f"train{tr:g}s: model without archive is smaller", 2.0e6 < diff < 2.5e6,
            f"{diff:,} fewer parameters")
    chk("parameter count is the same across training lengths",
        len({runs[(t, True, False)]["params_total"] for t in (1.0, 2.0, 3.0)}) == 1)
    extra = (runs[("mixed", True, True)]["params_total"]
             - runs[("mixed", True, False)]["params_total"])
    chk("the gate adds exactly 2*768 + 1 parameters", extra == 2 * 768 + 1, f"{extra}")

    print("\n[5] all nine runs took the SAME exam (the point of the fingerprints)")
    for field in ("split_hash", "trials_hash", "n_trials", "train_speakers"):
        vals = {r[field] for r in runs.values()}
        chk(f"{field} identical in nine separate processes", len(vals) == 1,
            f"{sorted(vals)}")

    print("\n[6] checkpoints carry their run's configuration")
    import torch
    for cfg in CONFIGS:
        tr, use, gate = cfg
        ck = torch.load(work / f"{run_name(*cfg)}.pt", map_location="cpu")
        c = ck["config"]
        chk(f"{run_name(*cfg)}.pt", c["use_archive"] == use and c["gate"] == gate
            and c["train_seconds"] == tr and len(ck["history"]) == 3)

    print("\n[7] the grid aggregator")
    from aggregate_grid import eer_fast
    r0 = runs[(3.0, True, False)]
    d = max(abs(eer_fast(np.array(r0["scores"][k]), np.array(r0["labels"]))
                - r0["eer"][k]["eer"]) for k in r0["eer"])
    chk("fast EER agrees with the real one", d < 1.5, f"max diff {d:.3f} points")

    agg = [sys.executable, str(SCRIPTS / "aggregate_grid.py")]
    p = subprocess.run(agg + [str(work), "--boot", "200"], capture_output=True, text=True)
    chk("aggregator runs on all six", p.returncode == 0, p.stderr[-200:])
    for f in ("GRID_RESULTS.md", "grid_summary.json", "grid_lines.png",
              "grid_heatmaps.png", "grid_dial.png"):
        chk(f"wrote {f}", (work / f).exists() and (work / f).stat().st_size > 500)
    md = (work / "GRID_RESULTS.md").read_text(encoding="utf-8")
    chk("found 6 grid runs and ignored the stage-2 files", "found 6/6" in p.stdout)
    chk("both 3x3 tables are fully filled", " - " not in md.split("### What the archive does")[0]
        .replace("| - |", "X"), "")
    chk("nine archive-effect rows", md.count("| archive ") + md.count("| inside the noise") == 9)
    chk("the dial section is there for all three plain-archive runs",
        md.count("**Trained on") == 3 and "gate would exploit" in md)

    bad = pathlib.Path(root, "bad")
    shutil.copytree(work, bad, ignore=shutil.ignore_patterns("*.pt", "*.png", "*.md"))
    f = bad / "results_train2s_vam.json"
    r = json.loads(f.read_text())
    r["trials_hash"] = "deadbeef0000"
    f.write_text(json.dumps(r))
    p = subprocess.run(agg + [str(bad), "--boot", "20"], capture_output=True, text=True)
    chk("refuses runs from different exams", p.returncode == 2 and "REFUSING" in p.stdout)

    mixed = pathlib.Path(root, "mixed")
    shutil.copytree(work, mixed, ignore=shutil.ignore_patterns("*.pt", "*.png", "*.md"))
    f = mixed / "results_train3s_novam.json"
    r = json.loads(f.read_text())
    r["amp"] = not r["amp"]                      # pretend it ran on other hardware
    f.write_text(json.dumps(r))
    p = subprocess.run(agg + [str(mixed), "--boot", "20"], capture_output=True, text=True)
    chk("warns, but still combines, when numeric precision differs",
        p.returncode == 0 and "numeric precision" in p.stdout, p.stderr[-150:])

    part = pathlib.Path(root, "partial")
    part.mkdir()
    for n in ("train1s_vam", "train1s_novam"):
        shutil.copy(work / f"results_{n}.json", part)
    p = subprocess.run(agg + [str(part), "--boot", "20"], capture_output=True, text=True)
    chk("handles a partial grid", p.returncode == 0 and "missing" in p.stdout,
        p.stderr[-150:])

    print("\n[8] the stage-2 aggregator")
    agg2 = [sys.executable, str(SCRIPTS / "aggregate_stage2.py")]
    p = subprocess.run(agg2 + [str(work), "--boot", "200"], capture_output=True, text=True)
    chk("aggregator runs on the three mixed-length runs", p.returncode == 0, p.stderr[-250:])
    for f in ("STAGE2_RESULTS.md", "stage2_summary.json", "stage2_results.png"):
        chk(f"wrote {f}", (work / f).exists() and (work / f).stat().st_size > 500)
    md2 = (work / "STAGE2_RESULTS.md").read_text(encoding="utf-8")
    chk("states a verdict on the pre-registered criterion",
        "**Hypothesis" in md2 and ("SUPPORTED" in md2 or "INCONCLUSIVE" in md2))
    chk("reports what the gate chose", "What the gate chose" in md2 and "Mean gate at 1 s" in md2)
    chk("three pairwise comparisons", md2.count("minus") >= 3)

    bad2 = pathlib.Path(root, "bad2")
    shutil.copytree(work, bad2, ignore=shutil.ignore_patterns("*.pt", "*.png", "*.md"))
    f = bad2 / "results_mixed_gate.json"
    r = json.loads(f.read_text())
    r["split_hash"] = "feedface0000"
    f.write_text(json.dumps(r))
    p = subprocess.run(agg2 + [str(bad2), "--boot", "20"], capture_output=True, text=True)
    chk("stage 2 refuses runs from different exams", p.returncode == 2 and "REFUSING" in p.stdout)

    part2 = pathlib.Path(root, "partial2")
    part2.mkdir()
    for n in ("mixed_novam", "mixed_vam"):
        shutil.copy(work / f"results_{n}.json", part2)
    p = subprocess.run(agg2 + [str(part2), "--boot", "20"], capture_output=True, text=True)
    chk("stage 2 handles two of the three models",
        p.returncode == 0 and "missing: gate" in p.stdout, p.stderr[-150:])

    print("\n[8b] stage 2 also checks the grid runs in the sibling grid/ folder")
    layout = pathlib.Path(root, "layout")
    (layout / "stage2").mkdir(parents=True)
    (layout / "grid").mkdir()
    for n in ("mixed_novam", "mixed_vam", "mixed_gate"):
        shutil.copy(work / f"results_{n}.json", layout / "stage2")
    odd = json.loads((work / "results_train1s_vam.json").read_text())
    odd["trials_hash"] = "feedface0000"
    (layout / "grid" / "results_train1s_vam.json").write_text(json.dumps(odd))
    p = subprocess.run(agg2 + [str(layout / "stage2"), "--boot", "20"],
                       capture_output=True, text=True)
    chk("warns when a grid run in ../grid took a different exam",
        p.returncode == 0 and "used different trials from stage 2" in p.stdout, p.stderr[-150:])

    print("\n[9] the nine per-person notebooks")
    import contextlib
    import io
    sys.path.insert(0, str(SCRIPTS / "build"))
    import build_run_notebooks as brn
    try:
        import nbformat
    except ImportError:
        nbformat = None
    master = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    seen = set()
    for person, label, tr, use, gate in brn.ASSIGNMENTS:
        path = brn.OUT / person / brn.file_name(label, tr, use, gate)
        n = f"{person}/{path.name}"
        chk(f"{n} exists", path.exists())
        if not path.exists():
            continue
        seen.add(path.resolve())
        nb = json.loads(path.read_text(encoding="utf-8"))
        chk(f"{n} is up to date with the master notebook",
            nb == brn.make(master, person, label, tr, use, gate),
            "run scripts/build/build_run_notebooks.py")
        diff = [i for i, (a, b) in enumerate(zip(master["cells"], nb["cells"])) if a != b]
        chk(f"{n}: only the intro and the configuration cell differ",
            len(master["cells"]) == len(nb["cells"]) and all(
                i == 0 or "THE ONLY CELL YOU EDIT" in "".join(master["cells"][i]["source"])
                for i in diff), f"cells {diff}")
        cfg = next(c for c in nb["cells"]
                   if c["cell_type"] == "code" and "PRESET for" in "".join(c["source"]))
        ns = {}
        with contextlib.redirect_stdout(io.StringIO()):
            exec("".join(cfg["source"]), ns)
        chk(f"{n}: its settings say {brn.run_name(tr, use, gate)}",
            ns["RUN_NAME"] == brn.run_name(tr, use, gate) and ns["TRAIN_SECONDS"] == tr
            and ns["USE_ARCHIVE"] is use and ns["GATE"] is gate)
        if nbformat is not None:
            nbformat.validate(nbformat.reads(json.dumps(nb), as_version=4))
            chk(f"{n} is a valid notebook", True)
    chk("no stray notebooks in runs/",
        not [q for q in brn.OUT.glob("*/*.ipynb") if q.resolve() not in seen])
    chk("the six grid runs cover every (train length, archive) pair once",
        sorted((t, u) for _, lab, t, u, _g in brn.ASSIGNMENTS if lab != "stage2")
        == sorted((t, u) for t in (1.0, 2.0, 3.0) for u in (True, False)))
    chk("stage 2 covers no-archive, plain archive and gate once each",
        sorted(brn.kind(u, g) for _, lab, _t, u, g in brn.ASSIGNMENTS if lab == "stage2")
        == ["gate", "novam", "vam"])
    chk("every file name is unique",
        len({brn.file_name(l, t, u, g) for _, l, t, u, g in brn.ASSIGNMENTS})
        == len(brn.ASSIGNMENTS))

    shutil.rmtree(root, ignore_errors=True)
    n_ok = sum(1 for r in chk.rows if r[0])
    print(f"\n{n_ok}/{len(chk.rows)} checks passed")
    print("RESULT:", "PASS" if chk.ok else "FAIL")
    sys.exit(0 if chk.ok else 1)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        t = sys.argv[2]
        worker("mixed" if t == "mixed" else float(t), sys.argv[3] == "True",
               sys.argv[4] == "True", sys.argv[5])
    else:
        orchestrate()
