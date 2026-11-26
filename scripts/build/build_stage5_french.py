"""Stage 5, second language: Mohamed's two French (MLS) notebooks with WavLM kept in eval mode while training.

The only change to each notebook: right after `model.train()` in the training loop, WavLM is put back in
eval mode (and checked), the run name gets `_wavlmeval`, and the recorded policy says so. Outputs are cleared.
Compared with the original French runs (same data, trials and seed), this isolates the WavLM-mode effect in
a second language.

    python scripts/build/build_stage5_french.py      (from the Implementation folder)
"""
import copy
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "notebooks" / "runs" / "mohamed" / "Frernch"
OUT = ROOT / "notebooks" / "stage5" / "mohamed"
JOBS = [("french-training.ipynb", "stage5_french_vam_wavlmeval.ipynb",
         'RUN_NAME = "mls_french_train1s_" + ("vam" if USE_ARCHIVE else "novam")',
         "results_mls_french_train1s_vam_wavlmeval.json", "French, VAM-ECAPA (archive on)"),
        ("french-training_WavLM_ECAPA.ipynb", "stage5_french_wavlm_ecapa_wavlmeval.ipynb",
         'RUN_NAME = "mls_french_train1s_wavlm_ecapa"',
         "results_mls_french_train1s_wavlm_ecapa_wavlmeval.json", "French, plain WavLM + ECAPA")]
TRAIN_OLD = "    model.train()\n"
TRAIN_NEW = ("    model.train()\n"
             "    model.frontend.wavlm.eval()   # STAGE 5: WavLM stays in eval mode (no dropout, layer-drop, masking)\n"
             "    assert not model.frontend.wavlm.training\n")
POLICY_OLD = 'frontend_mode_policy="Reference run1: weights frozen; model.train() propagates to WavLM"'
POLICY_NEW = 'frontend_mode_policy="Stage 5: weights frozen; WavLM kept in eval mode while training"'


def build(src_name, out_name, run_old, result, what):
    nb = json.loads((SRC / src_name).read_text(encoding="utf-8"))
    nb = copy.deepcopy(nb)
    counts = {"train": 0, "run": 0, "policy": 0}
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        s = "".join(c["source"])
        counts["train"] += s.count(TRAIN_OLD)
        counts["run"] += s.count(run_old)
        counts["policy"] += s.count(POLICY_OLD)
        s = s.replace(TRAIN_OLD, TRAIN_NEW).replace(run_old, run_old + ' + "_wavlmeval"').replace(POLICY_OLD, POLICY_NEW)
        c["source"] = s.splitlines(keepends=True)
        c["outputs"], c["execution_count"] = [], None
    assert counts == {"train": 1, "run": 1, "policy": 1}, (src_name, counts)
    banner = (f"> **Stage 5, preset for Mohamed: {what}, WavLM in eval mode while training.** Built from "
              f"`notebooks/runs/mohamed/Frernch/{src_name}` with one change (WavLM kept in eval mode). "
              "Same data, trials and seed as the original French run.\n"
              "> GPU **T4**, Internet **On**. **Save Version -> Save & Run All (Commit).** Download "
              f"**`{result}`** and put it in `Implementation/results/stage5/french/`.\n\n")
    nb["cells"][0]["source"] = (banner + "".join(nb["cells"][0]["source"])).splitlines(keepends=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / out_name).write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", (OUT / out_name).relative_to(ROOT))


if __name__ == "__main__":
    for job in JOBS:
        build(*job)
