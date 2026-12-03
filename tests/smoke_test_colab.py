"""Smoke test for the Google Colab versions of Stage 7 and Stage 8. CPU only, no data, no GPU, no Colab.

  [1] all 17 Colab notebooks exist, are exactly what the builder writes today, and the README lists every one
  [2] each differs from its Kaggle notebook ONLY where intended: two cells added (setup after the banner, finish at the end),
      the folders, and the listed sentences. Undoing those changes gives back the Kaggle code cells byte for byte
  [3] no Kaggle instruction is left (Save Version, Add Data, sidebar, Output tab, /kaggle ...) and every code cell still parses
  [4] the run names, result file names and fingerprints are the Kaggle notebooks' (the config cells are unchanged)
  [5] the setup cells: GPU guard (T4 passes; an L4, an A100 or no GPU stops; ALLOW_OTHER_GPU is the one way past), LibriSpeech
      download only in the English notebooks, free-disk check only in the French ones
  [6] the finish cell, run against stand-in files with fake google.colab modules: it copies the small files to Drive (never the
      checkpoint or the zip) and downloads the results file, for the three places the results can be (CKPT_DIR, OUT)

    python tests/smoke_test_colab.py        (from the Implementation folder)
"""
import ast
import contextlib
import io
import json
import pathlib
import re
import sys
import tempfile
import types

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "scripts" / "build")]

import build_colab_notebooks as bc  # noqa: E402

FAILS = []


def chk(name, ok, extra=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  {extra}" if extra and not ok else ""))
    if not ok:
        FAILS.append(name)


def src(c):
    return "".join(c["source"])


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def parses(code):
    clean = "\n".join("pass" if re.match(r"\s*[!%]", ln) else ln for ln in code.splitlines())
    try:
        ast.parse(clean)
        return True
    except SyntaxError as ex:
        return f"{ex}"


def undo(code, rule):
    """Undo the Colab changes in a code cell: the folders, then the rule sentences back to the Kaggle ones."""
    s = code.replace(bc.WORK_DIR, "/kaggle/working").replace(bc.IN_DIR, "/kaggle/input")
    for old, new, _ in bc.RULES[rule]:
        s = s.replace(new.replace(bc.WORK_DIR, "/kaggle/working").replace(bc.IN_DIR, "/kaggle/input"), old)
    return s


def main():
    es = bc.entries()
    print("[1] files")
    chk("17 notebooks (11 Stage 7 + 6 Stage 8)", len(es) == 17 and sum(e["stage"] == 7 for e in es) == 11)
    rd = (bc.OUT / "README.md").read_text(encoding="utf-8")
    nbs = {}
    for e in es:
        ok = e["dst"].exists() and e["src"].exists()
        chk(f"{e['dst'].relative_to(bc.OUT).as_posix()} exists", ok)
        if not ok:
            continue
        built = json.dumps(bc.convert(load(e["src"]), e), indent=1, ensure_ascii=False)
        chk(f"  stage{e['stage']} run {e['rid']}: on disk == builder output", e["dst"].read_text(encoding="utf-8") == built)
        chk(f"  stage{e['stage']} run {e['rid']}: listed in the README", e["dst"].relative_to(bc.OUT).as_posix() in rd)
        nbs[(e["stage"], e["rid"])] = (load(e["src"]), load(e["dst"]), e)
    chk("no colab_* notebook beside the Kaggle ones in notebooks/stage7 and stage8 (the Colab copies live in notebooks/colab)",
        not [p for s in ("stage7", "stage8") for p in (ROOT / "notebooks" / s).rglob("colab_*")])

    print("[2] only the intended changes")
    for (st, rid), (k, c, e) in nbs.items():
        tag = f"stage{st} run {rid}"
        chk(f"{tag}: two cells added (setup at 1, finish last)", len(c["cells"]) == len(k["cells"]) + 2
            and "COLAB ONLY: run this cell first" in src(c["cells"][1]) and "COLAB ONLY: save the result" in src(c["cells"][-1]))
        bad = []
        for i, kc in enumerate(k["cells"]):
            if kc["cell_type"] != "code":
                continue
            cc = c["cells"][i + 1] if i >= 1 else c["cells"][0]
            if undo(src(cc), e["rule"]) != src(kc):
                bad.append(i)
        chk(f"{tag}: undoing the Colab changes gives the Kaggle code cells back byte for byte", not bad, f"cells {bad}")
        n = 0
        import difflib
        for i, kc in enumerate(k["cells"]):
            if kc["cell_type"] == "code":
                cc = c["cells"][i + 1]
                n += sum(1 for d in difflib.ndiff(src(kc).splitlines(), src(cc).splitlines()) if d.startswith("+ "))
        chk(f"{tag}: at most 12 code lines changed (found {n})", n <= 12)

    print("[3] no Kaggle left, everything parses")
    pat = re.compile(r"kaggle|Save Version|Add Data|sidebar|Output tab|Save & Run|Commit\)", re.I)
    for (st, rid), (k, c, e) in nbs.items():
        tag = f"stage{st} run {rid}"
        left = sorted({ln.strip()[:90] for cell in c["cells"] for ln in src(cell).splitlines() if pat.search(ln)})
        chk(f"{tag}: no Kaggle instruction left", not left, "; ".join(left))
        attach = sorted({ln.strip() for cell in c["cells"] for ln in src(cell).splitlines() if re.search(r"\battach", ln, re.I)})
        ok_attach = [a for a in attach if "upload or attach. Run this cell as-is." not in a and "No dataset attachment or manual model-code upload" not in a]
        chk(f"{tag}: the only 'attach' left are the model-code comment and 'no dataset attachment is required'", not ok_attach, str(ok_attach))
        res = [parses(src(cell)) for cell in c["cells"] if cell["cell_type"] == "code"]
        chk(f"{tag}: every code cell parses", all(r is True for r in res), str([r for r in res if r is not True]))

    print("[4] names and fingerprints")
    for (st, rid), (k, c, e) in nbs.items():
        tag = f"stage{st} run {rid}"
        names = lambda nb: sorted(set(re.findall(r'(?:RUN_NAME|BASELINE_RUN_NAME)\s*(?:\+?=)\s*f?"[^"]*"', "\n".join(src(x) for x in nb["cells"] if x["cell_type"] == "code"))))
        chk(f"{tag}: the run name lines are the Kaggle ones", names(k) == names(c) and names(k))
        head = src(c["cells"][0])
        chk(f"{tag}: the banner names {e['result']}", e["result"] in head)
        fp = ("40dfe87c", "57f3e851", "2e910b41", "78209069") if e["french"] else ("5d7e7a109892", "d3cf7dfe856e")
        chk(f"{tag}: the banner gives the fingerprints to check", all(f in head for f in fp))
        pins = [x for x in re.findall(r"transformers==[0-9.]+", "\n".join(src(x) for x in c["cells"]))]
        chk(f"{tag}: transformers stays pinned to 4.46.3", pins and set(pins) == {"transformers==4.46.3"})

    print("[5] setup cells")

    def run_guard(name, cuda=True):
        torch = types.ModuleType("torch")
        torch.cuda = types.SimpleNamespace(is_available=lambda: cuda, get_device_name=lambda i: name)
        sys.modules["torch"] = torch
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                exec(bc.GPU_GUARD, {})
            return "ok"
        except AssertionError:
            return "stop"
        finally:
            sys.modules.pop("torch", None)
    chk("GPU guard: a Tesla T4 passes", run_guard("Tesla T4") == "ok")
    chk("GPU guard: an L4 stops", run_guard("NVIDIA L4") == "stop")
    chk("GPU guard: an A100 stops", run_guard("NVIDIA A100-SXM4-40GB") == "stop")
    chk("GPU guard: no GPU stops", run_guard("none", cuda=False) == "stop")
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: True, get_device_name=lambda i: "NVIDIA L4")
    sys.modules["torch"] = torch
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            exec(bc.GPU_GUARD.replace("ALLOW_OTHER_GPU = False", "ALLOW_OTHER_GPU = True"), {})
        passed = True
    except AssertionError:
        passed = False
    finally:
        sys.modules.pop("torch", None)
    chk("GPU guard: with ALLOW_OTHER_GPU = True an L4 gets through", passed)
    for (st, rid), (k, c, e) in nbs.items():
        s = src(c["cells"][1])
        tag = f"stage{st} run {rid}"
        chk(f"{tag}: setup mounts Drive and has the GPU guard", "drive.mount" in s and "ALLOW_OTHER_GPU" in s and '"T4" in GPU' in s)
        if e["french"]:
            chk(f"{tag}: French setup checks the disk and downloads no LibriSpeech", "disk_usage" in s and "openslr" not in s and "28539" not in s)
        else:
            chk(f"{tag}: English setup downloads LibriSpeech and checks 28539 files", bc.URL in s and "28539" in s and "/content/librispeech" in s)

    print("[6] finish cell on stand-in files")
    for kind, var in (("CKPT_DIR", "CKPT_DIR"), ("OUT", "OUT")):
        es_kind = [e for e in es if (e["rule"].startswith("direct")) == (kind == "OUT")]
        e = es_kind[0]
        c = nbs[(e["stage"], e["rid"])][1]
        code = src(c["cells"][-1])
        chk(f"finish ({kind}): reads the results from {var}", f"src = {'str(OUT)' if kind == 'OUT' else 'CKPT_DIR'}" in code)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            work, drive = tmp / "work", tmp / "drive"
            work.mkdir()
            for name in ("results_demo_run.json", "protocol.json", "metrics.png", "demo.pt", "demo_outputs.zip", "x.tmp"):
                (work / name).write_text("x")
            (work / "mls_french").mkdir()
            (work / "mls_french" / "a.flac").write_text("audio")
            got = []
            colab = types.ModuleType("google.colab")
            colab.files = types.SimpleNamespace(download=lambda p: got.append(p))
            google = types.ModuleType("google")
            google.colab = colab
            sys.modules.update({"google": google, "google.colab": colab})
            ns = {"CKPT_DIR": str(work), "OUT": work}
            code2 = code.replace('"/content/drive/MyDrive/vam_stage%d"' % e["stage"], repr(str(drive)))
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    exec(code2, ns)
                ok = True
            except Exception as ex:   # noqa: BLE001
                ok, err = False, repr(ex)
            finally:
                for m in ("google", "google.colab"):
                    sys.modules.pop(m, None)
            chk(f"finish ({kind}): runs", ok, "" if ok else err)
            if ok:
                dest = drive / "demo_run"
                names = sorted(p.name for p in dest.iterdir()) if dest.exists() else []
                chk(f"finish ({kind}): copies the small files to Drive/<run>", names == ["metrics.png", "protocol.json", "results_demo_run.json"], str(names))
                chk(f"finish ({kind}): leaves the checkpoint, the zip and the audio folder", not any(n.endswith((".pt", ".zip", ".tmp")) or n == "mls_french" for n in names))
                chk(f"finish ({kind}): downloads the results file", got == [str(work / "results_demo_run.json")], str(got))
    with tempfile.TemporaryDirectory() as tmp:
        code = src(nbs[(8, "1")][1]["cells"][-1])
        try:
            colab = types.ModuleType("google.colab")
            colab.files = types.SimpleNamespace(download=lambda p: None)
            google = types.ModuleType("google")
            google.colab = colab
            sys.modules.update({"google": google, "google.colab": colab})
            exec(code, {"CKPT_DIR": tmp})
            stopped = False
        except AssertionError:
            stopped = True
        finally:
            for m in ("google", "google.colab"):
                sys.modules.pop(m, None)
    chk("finish: stops with a clear message if the run did not produce a results file", stopped)

    print()
    if FAILS:
        print(f"{len(FAILS)} FAILED:", *FAILS, sep="\n  ")
        sys.exit(1)
    print("ALL PASS")


if __name__ == "__main__":
    main()
