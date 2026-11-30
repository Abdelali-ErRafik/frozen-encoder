"""Smoke test for the Colab copies of the Stage 5 presets. CPU, no data, stand-in WavLM.

It checks that
  * every Colab notebook is its Kaggle preset with ONLY the two folders swapped, one setup cell added at the top and
    one result cell added at the end (all other cells byte-identical)
  * no '/kaggle' path is left, every code cell parses
  * run A, as a Colab copy (the Colab-only cells removed, the two folders mapped to a scratch folder), runs end to
    end and gives EXACTLY the same trial scores and loss curve as the Kaggle preset

    python tests/smoke_test_stage5_colab.py        (from the Implementation folder)
"""
import ast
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
import build_stage5_notebooks as b5         # noqa: E402
import build_stage5_colab as bc             # noqa: E402


def to_kaggle(nb):
    """Colab copy -> runnable on the test machine: drop the Colab-only cells, map the folders back."""
    out = json.loads(json.dumps(nb))
    out["cells"] = [c for c in out["cells"] if "COLAB ONLY" not in "".join(c["source"])]
    for c in out["cells"]:
        if c["cell_type"] == "code":
            s = "".join(c["source"]).replace(bc.IN_DIR, "/kaggle/input").replace(bc.WORK_DIR, "/kaggle/working")
            c["source"] = s.splitlines(keepends=True)
    return out


def orchestrate():
    chk = grid.Checks()
    print("[1] structure of the four Colab copies")
    for run, person, opts, what, hours in b5.ASSIGNMENTS:
        kag = json.loads((b5.OUT / person / b5.file_name(opts)).read_text(encoding="utf-8"))
        col = json.loads((b5.OUT / person / bc.colab_name(opts)).read_text(encoding="utf-8"))
        chk(f"run {run}: on disk = what the builder writes today",
            (b5.OUT / person / bc.colab_name(opts)).read_text(encoding="utf-8")
            == json.dumps(bc.make(kag, run, person, opts, what, hours), indent=1, ensure_ascii=False))
        chk(f"run {run}: two cells added", len(col["cells"]) == len(kag["cells"]) + 2)
        chk(f"run {run}: no /kaggle path left", all("/kaggle" not in "".join(c["source"]) for c in col["cells"]))
        body = to_kaggle(col)["cells"][1:]                       # without the banner
        want = [c for c in json.loads(json.dumps(kag))["cells"][1:]]
        same = [("".join(a["source"]) == "".join(b["source"])) for a, b in zip(body, want)]
        chk(f"run {run}: every other cell identical to the Kaggle preset", len(body) == len(want) and all(same),
            f"{sum(not x for x in same)} differ")
        ok = True
        for c in col["cells"]:
            if c["cell_type"] == "code":
                try:
                    ast.parse("\n".join(l for l in "".join(c["source"]).splitlines() if not l.lstrip().startswith(("!", "%"))))
                except SyntaxError:
                    ok = False
        chk(f"run {run}: every code cell parses", ok)

    print("\n[2] run A as a Colab copy gives exactly the Kaggle result (3 epochs, 80 trials)")
    run, person, opts, _, _ = b5.ASSIGNMENTS[0]
    kag_path = b5.OUT / person / b5.file_name(opts)
    col = json.loads((b5.OUT / person / bc.colab_name(opts)).read_text(encoding="utf-8"))
    base = pathlib.Path(tempfile.mkdtemp(prefix="vam_colab_smoke_"))
    grid.make_dataset(base / "data")
    tmp_nb = base / "colab_as_kaggle.ipynb"
    tmp_nb.write_text(json.dumps(to_kaggle(col)), encoding="utf-8")
    R = {}
    for key, nb in (("kaggle", kag_path), ("colab", tmp_nb)):
        r = base / key
        shutil.copytree(base / "data", r)
        p = subprocess.run([sys.executable, str(HERE / "smoke_test_stage5.py"), "--worker", key, str(nb), "{}", str(r),
                            "wavlmeval"], capture_output=True, text=True)
        ok = p.returncode == 0 and "WORKER OK" in p.stdout and "UNIT OK" in p.stdout
        chk(f"{key}: every cell ran and WavLM stayed in eval mode", ok)
        if not ok:
            print(p.stdout[-2500:], p.stderr[-2500:])
            sys.exit(1)
        R[key] = json.loads((r / "working" / "results_mixed_novam_wavlmeval_ep3_seed4321.json").read_text())
    a, b = R["kaggle"], R["colab"]
    chk("identical trial scores at 1, 2 and 3 s", all(a["scores"][k] == b["scores"][k] for k in a["scores"]))
    chk("identical loss curve", [h["loss"] for h in a["history"]] == [h["loss"] for h in b["history"]])
    chk("same exam fingerprints", (a["split_hash"], a["trials_hash"]) == (b["split_hash"], b["trials_hash"]))
    shutil.rmtree(base, ignore_errors=True)
    n = len(chk.rows); bad = sum(not r[0] for r in chk.rows)
    print(f"\n{n - bad}/{n} checks pass")
    sys.exit(0 if chk.ok else 1)


if __name__ == "__main__":
    orchestrate()
