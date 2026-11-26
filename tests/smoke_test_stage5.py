"""Smoke test for the four Stage 5 presets (archive x WavLM mode x seed). CPU, no data, stand-in WavLM.

It checks that:
  * the Team master with USE_ARCHIVE = True and everything else off is EXACTLY the Grid notebook's
    mixed_vam recipe (the one behind results/stage2/results_mixed_vam.json), so cell B and the existing
    Stage 2 archive run are the same model, only the seed differs
  * each of the four generated preset notebooks runs end to end, as it is on disk
  * runs A, C, D never put WavLM in train mode while training; run B does
  * the archive is really on in B, C, D (more parameters) and off in A
  * the seed changes the model (C against D), and the eval switch changes it (B against D)
  * every run took the same exam; the presets on disk are what the builder writes today

    python tests/smoke_test_stage5.py        (from the Implementation folder)
"""
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "scripts" / "build"), str(ROOT / "src"), str(ROOT / "scripts")]

import smoke_test_grid as grid            # noqa: E402
import build_stage5_notebooks as b5       # noqa: E402

GRID_NB = ROOT / "notebooks" / "VAM_ECAPA_Grid_Kaggle.ipynb"
PRESETS = {r: b5.OUT / p / b5.file_name(o) for r, p, o, _, _ in b5.ASSIGNMENTS}


def worker(kind, nb_path, overrides, root, name):
    """Run one notebook with the team test's stand-in WavLM (q_proj layers, mode-aware dropout)."""
    import smoke_test_team as st
    src = pathlib.Path(nb_path).read_text(encoding="utf-8")
    # presets say "PRESET for ..." instead of the edit marker the shared worker looks for
    src = src.replace("#  PRESET for", "#  THE ONLY CELL YOU EDIT. PRESET for")
    tmp = pathlib.Path(root) / "nb_under_test.ipynb"
    tmp.write_text(src, encoding="utf-8")
    st.TEAM_NB = tmp
    st.worker("team", overrides, root, name)


def orchestrate():
    chk = grid.Checks()
    base = pathlib.Path(tempfile.mkdtemp(prefix="vam_stage5_smoke_"))
    print(f"scratch: {base}\n")
    grid.make_dataset(base / "data")
    runs = [  # name for the unit checks, notebook, overrides, expected results file
        ("grid_vam", "default", GRID_NB, {"TRAIN_SECONDS": '"mixed"', "USE_ARCHIVE": "True"}, "mixed_vam"),
        ("team_vam", "default", b5.MASTER, {"USE_ARCHIVE": "True"}, "mixed_vam_ep3"),
        ("A", "wavlmeval", PRESETS["A"], {}, "mixed_novam_wavlmeval_ep3_seed4321"),
        ("B", "default", PRESETS["B"], {}, "mixed_vam_ep3_seed4321"),
        ("C", "wavlmeval", PRESETS["C"], {}, "mixed_vam_wavlmeval_ep3"),
        ("D", "wavlmeval", PRESETS["D"], {}, "mixed_vam_wavlmeval_ep3_seed4321"),
    ]
    R = {}
    print("[1] run every notebook, one process each (3 epochs, 80 trials)")
    for key, uname, nb, over, rn in runs:
        r = base / key
        shutil.copytree(base / "data", r)
        p = subprocess.run([sys.executable, str(pathlib.Path(__file__).resolve()), "--worker", key, str(nb),
                            json.dumps(over), str(r), uname], capture_output=True, text=True)
        ok = p.returncode == 0 and "WORKER OK" in p.stdout
        chk(f"{key}: every notebook cell ran", ok)
        chk(f"{key}: WavLM mode check passed ({'never' if uname == 'wavlmeval' else 'sometimes'} train mode)",
            ok and "UNIT OK" in p.stdout)
        if not ok:
            print("\n--- stdout ---\n" + p.stdout[-3000:] + "\n--- stderr ---\n" + p.stderr[-3000:])
            sys.exit(1)
        f = r / "working" / f"results_{rn}.json"
        chk(f"{key}: wrote results_{rn}.json", f.exists())
        R[key] = json.loads(f.read_text())

    print("\n[2] the archive recipe is the Stage 2 one")
    a, b = R["team_vam"], R["grid_vam"]
    chk("Team master (archive on) = Grid mixed_vam: identical trial scores",
        all(a["scores"][k] == b["scores"][k] for k in a["scores"]))
    chk("identical loss curve", [h["loss"] for h in a["history"]] == [h["loss"] for h in b["history"]])
    chk("identical parameter count", a["params_total"] == b["params_total"])

    print("\n[3] each preset is what it says")
    chk("archive on in B, C, D and off in A (more parameters)",
        R["B"]["params_total"] == R["C"]["params_total"] == R["D"]["params_total"] > R["A"]["params_total"])
    chk("settings recorded: A", R["A"]["use_archive"] is False and R["A"]["wavlm_eval"] is True and R["A"]["train_seed"] == 4321)
    chk("settings recorded: B", R["B"]["use_archive"] is True and R["B"]["wavlm_eval"] is False and R["B"]["train_seed"] == 4321)
    chk("settings recorded: C", R["C"]["use_archive"] is True and R["C"]["wavlm_eval"] is True and R["C"]["train_seed"] == 1234)
    chk("settings recorded: D", R["D"]["use_archive"] is True and R["D"]["wavlm_eval"] is True and R["D"]["train_seed"] == 4321)
    chk("the seed changes the model (C against D)", R["C"]["scores"]["1.0"] != R["D"]["scores"]["1.0"])
    chk("the eval switch changes the model (B against D)", R["B"]["scores"]["1.0"] != R["D"]["scores"]["1.0"])
    chk("B differs from the seed-1234 archive run (team_vam)", R["B"]["scores"]["1.0"] != R["team_vam"]["scores"]["1.0"])
    chk("same exam in every process", len({(r["split_hash"], r["trials_hash"]) for r in R.values()}) == 1)
    chk("same label order in every process", len({tuple(r["labels"]) for r in R.values()}) == 1)

    print("\n[4] the presets on disk are up to date")
    master = json.loads(b5.MASTER.read_text(encoding="utf-8"))
    for run, person, opts, what, hours in b5.ASSIGNMENTS:
        want = json.dumps(b5.make(master, run, person, opts, what, hours), indent=1, ensure_ascii=False)
        chk(f"run {run}: {PRESETS[run].name} matches the builder", PRESETS[run].read_text(encoding="utf-8") == want)
    shutil.rmtree(base, ignore_errors=True)
    n = len(chk.rows); bad = sum(not r[0] for r in chk.rows)
    print(f"\n{n - bad}/{n} checks pass")
    sys.exit(0 if chk.ok else 1)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(sys.argv[2], sys.argv[3], json.loads(sys.argv[4]), sys.argv[5], sys.argv[6])
    else:
        orchestrate()
