"""Stage 6: the two experiments that can turn our results into a contribution.

Run 1  (Mohamed)  Feature completion on a baseline trained with WavLM in EVAL mode.
                  The earlier frozen-completion run (7.625 -> 5.925 at 1 s) trained its baseline with WavLM in train
                  mode but the completion module on eval-mode features, so part of the gain may be the WavLM fix.
                  This copy of Mohamed's notebook changes ONLY that: the baseline's WavLM stays in eval mode while
                  it trains. The notebook already scores the baseline and the completion system on the same exam.

Runs 2-4 (ablation) Which part of WavLM's train mode hurts 1-s clips? WavLM in train mode switches on three things:
                  dropout (every nn.Dropout and the attention dropout), LayerDrop (the encoder skips whole layers,
                  5 % each) and time masking (5 % of frames replaced by a learned vector). Each run turns ON exactly
                  one of them, archive off, seed 1234, everything else as the control. Compare with
                  all on = 7.85 (results/stage2/results_mixed_novam.json) and all off = 6.05
                  (results/team/results_mixed_novam_wavlmeval.json).

                  How one part is switched on alone (checked against transformers' WavLM source, see the test):
                    dropout    WavLM.train(), then WavLM.training = False (no masking) and
                               WavLM.encoder.training = False (no LayerDrop); every dropout module stays in train mode
                    layerdrop  WavLM.eval(), then WavLM.encoder.training = True (only the encoder's own flag)
                    mask       WavLM.eval(), then WavLM.training = True (only the top model's own flag)

Writes notebooks/stage6/<person>/*.ipynb, Colab copies of the ablations, and notebooks/stage6/README.md.

    python scripts/build/build_stage6_notebooks.py      (from the Implementation folder)
"""
import copy
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_team_notebooks as bt  # noqa: E402
import build_stage5_colab as bc    # noqa: E402

ROOT = bt.ROOT
MASTER = bt.MASTER
MOHAMED_NB = ROOT / "notebooks" / "stage4" / "mohamed" / "train1s_frozen_baseline_completion.ipynb"
OUT = ROOT / "notebooks" / "stage6"
PEOPLE = bt.s3.PEOPLE

# (run, person, part switched on, hours on a T4 (estimate))
ABLATIONS = [
    ("2", "abdellah", "dropout", 2),
    ("3", "abdelali", "layerdrop", 2),
    ("4", "ahmed", "mask", 2),
]
COMPLETION = ("1", "mohamed", 4)
WHAT = {
    "dropout": "WavLM train mode with ONLY dropout on (no LayerDrop, no time masking)",
    "layerdrop": "WavLM train mode with ONLY LayerDrop on (no dropout, no time masking)",
    "mask": "WavLM train mode with ONLY time masking on (no dropout, no LayerDrop)",
}


def ablation_run_name(part):
    return f"mixed_novam_only{part}"


def ablation_file(part):
    return f"stage6_{ablation_run_name(part)}.ipynb"


COMPLETION_FILE = "stage6_frozen_completion_wavlmeval.ipynb"
COMPLETION_RUN = "frozen_direct_completion_short_1s_wavlmeval"


def _src(cell):
    return "".join(cell["source"])


def _set(cell, s):
    cell["source"] = s.splitlines(keepends=True)


def _once(s, old, new):
    assert s.count(old) == 1, f"expected exactly one: {old[:70]!r}"
    return s.replace(old, new)


MODE_CODE = '''
# STAGE 6: put the frozen WavLM in the mode of this run. Called right after every model.train().
def _wavlm_mode():
    w = _wavlm_module()
    if WAVLM_EVAL:
        w.eval()
    elif WAVLM_ONLY == "dropout":      # every dropout module on; no masking, no LayerDrop
        w.train()
        w.training = False             # WavLMModel's own flag: time masking off
        w.encoder.training = False     # the encoder's own flag: LayerDrop off
    elif WAVLM_ONLY == "layerdrop":    # only the encoder's own flag
        w.eval()
        w.encoder.training = True
    elif WAVLM_ONLY == "mask":         # only WavLMModel's own flag
        w.eval()
        w.training = True


if WAVLM_ONLY:
    _w = _wavlm_module()
    if type(_w).__module__.startswith("transformers"):
        import inspect
        _enc_src = inspect.getsource(type(_w.encoder).forward)
        _mask_src = inspect.getsource(type(_w)._mask_hidden_states)
        assert "self.training" in _enc_src and "layerdrop" in _enc_src, \\
            "this transformers version decides LayerDrop differently: tell Abdelali"
        assert "self.training" in _mask_src, "this transformers version decides masking differently: tell Abdelali"
        _c = _w.config
        print(f"STAGE 6: WavLM config: dropout {_c.hidden_dropout} / attention {_c.attention_dropout} / "
              f"projection {_c.feat_proj_dropout}, layerdrop {_c.layerdrop}, mask_time_prob {_c.mask_time_prob}")
        if WAVLM_ONLY == "layerdrop":
            assert _c.layerdrop > 0, "LayerDrop is 0 in this WavLM: nothing to test"
        if WAVLM_ONLY == "mask":
            assert _c.mask_time_prob > 0 and getattr(_c, "apply_spec_augment", True), "masking is off in this WavLM"
    print(f"STAGE 6: WavLM train mode with ONLY {WAVLM_ONLY} on while training")
'''


def make_ablation(master, run, person, part, hours):
    nb = copy.deepcopy(master)
    cells = nb["cells"]
    name = PEOPLE[person]

    cfg = bt.s3.find(cells, "code", "THE ONLY CELL YOU EDIT")
    s = _src(cfg)
    s = s.replace("#  THE ONLY CELL YOU EDIT.     One run = one team recipe.",
                  f"#  PRESET for {name} (Stage 6, run {run}). Do not edit anything.")
    s = re.sub(r"^(WAVLM_EVAL\s*=\s*False[^\n]*\n)",
               lambda m: m.group(1) + f'WAVLM_ONLY    = "{part}"   # STAGE 6: WavLM train mode with ONLY this '
                                      'part on ("dropout", "layerdrop", "mask"); None = off\n',
               s, count=1, flags=re.M)
    assert "WAVLM_ONLY    =" in s
    s = _once(s, "TEAM = LMFT_EPOCHS > 0 or ASNORM or WAVLM_EVAL or AUGMENT or LORA_RANK > 0",
              "TEAM = LMFT_EPOCHS > 0 or ASNORM or WAVLM_EVAL or AUGMENT or LORA_RANK > 0 or bool(WAVLM_ONLY)\n"
              'assert WAVLM_ONLY in (None, "dropout", "layerdrop", "mask")\n'
              'assert not (WAVLM_ONLY and WAVLM_EVAL), "WAVLM_ONLY needs WAVLM_EVAL = False"\n'
              'assert not (WAVLM_ONLY and LORA_RANK > 0), "test one thing at a time: LORA_RANK = 0"')
    s = _once(s, 'if WAVLM_EVAL:\n    RUN_NAME += "_wavlmeval"\n',
              'if WAVLM_EVAL:\n    RUN_NAME += "_wavlmeval"\nif WAVLM_ONLY:\n    RUN_NAME += f"_only{WAVLM_ONLY}"\n')
    s = _once(s, 'if WAVLM_EVAL:\n    _extras.append("WavLM in eval mode while training")\n',
              'if WAVLM_EVAL:\n    _extras.append("WavLM in eval mode while training")\n'
              'if WAVLM_ONLY:\n    _extras.append(f"WavLM train mode with only {WAVLM_ONLY} on")\n')
    s = _once(s, "lora_rank=LORA_RANK, lora_layers=LORA_LAYERS)",
              "lora_rank=LORA_RANK, lora_layers=LORA_LAYERS, wavlm_only=WAVLM_ONLY)")
    _set(cfg, s)

    team = bt.s3.find(cells, "code", "# TEAM: WavLM eval mode (Abdellah) and LoRA (Ahmed).")
    _set(team, _src(team).rstrip("\n") + "\n" + MODE_CODE)

    pat = re.compile(r"if WAVLM_EVAL:([^\n]*)\n(\s+)_wavlm_module\(\)\.eval\(\)")
    n = 0
    for c in cells:
        if c["cell_type"] == "code" and c is not team:
            new, k = pat.subn(lambda m: f"if WAVLM_EVAL or WAVLM_ONLY:{m.group(1)}\n{m.group(2)}_wavlm_mode()", _src(c))
            if k:
                _set(c, new)
                n += k
    assert n == 3, f"expected 3 places that re-apply the WavLM mode after model.train(), found {n}"

    rn = ablation_run_name(part)
    banner = [
        f"> **Stage 6, run {run}, preset for {name}:** {WHAT[part]}.",
        "> Archive **off**, seed **1234**, everything else as the control. Compare with all noise on = 7.85 % and "
        "all noise off = 6.05 % at 1 s.",
        "> Do not edit anything. GPU **T4**, Internet **On**, attach `bacnguyenne/librispeech-train-clean-100`.",
        "> **Click Save Version -> Save & Run All (Commit).** Plain Run All loses the results file.",
        f"> Expect about {hours} hours (an estimate). Check the log: fingerprints `5d7e7a109892` and `d3cf7dfe856e`, "
        f"and the line `STAGE 6: WavLM train mode with ONLY {part} on while training`.",
        f"> Then download **`results_{rn}.json`** (keep the `.json` name) and put it in `Implementation/results/stage6/`.",
    ]
    cells[0]["source"] = ("\n".join(banner) + "\n\n" + _src(cells[0])).splitlines(keepends=True)
    return nb


def make_ablation_colab(kaggle_nb, run, person, part, hours):
    nb = copy.deepcopy(kaggle_nb)
    cells = nb["cells"]
    for c in cells:
        if c["cell_type"] == "code":
            _set(c, _src(c).replace("/kaggle/input", bc.IN_DIR).replace("/kaggle/working", bc.WORK_DIR))
    lines = _src(cells[0]).splitlines()
    k = 0
    while k < len(lines) and (lines[k].startswith(">") or not lines[k].strip()):
        k += 1
    rn = ablation_run_name(part)
    banner = [
        f"> **Stage 6, run {run}, Google Colab copy, preset for {PEOPLE[person]}:** {WHAT[part]}.",
        "> Do not edit anything. **Runtime -> Change runtime type -> T4 GPU.** Then **Runtime -> Run all**, and keep "
        "this tab open.",
        f"> About {hours} hours after a 15-minute download. The result `results_{rn}.json` is copied to Google Drive "
        "(`MyDrive/vam_stage5`) and downloaded at the end.",
        f"> Check the log: fingerprints `5d7e7a109892` and `d3cf7dfe856e`, and the line "
        f"`STAGE 6: WavLM train mode with ONLY {part} on while training`.",
        "",
    ]
    _set(cells[0], "\n".join(banner) + "\n" + "\n".join(lines[k:]))
    cells.insert(1, bc.code_cell(bc.SETUP))
    cells.append(bc.code_cell(bc.FINISH))
    return nb


def make_completion(src_nb):
    nb = copy.deepcopy(src_nb)
    cells = nb["cells"]

    c1 = next(c for c in cells if c["cell_type"] == "code" and 'RUN_NAME = "frozen_direct_completion_" + MODE' in _src(c))
    s = _once(_src(c1), 'RUN_NAME = "frozen_direct_completion_" + MODE',
              "WAVLM_EVAL = True  # STAGE 6: the baseline's frozen WavLM stays in eval mode while the baseline trains\n"
              'RUN_NAME = "frozen_direct_completion_" + MODE + ("_wavlmeval" if WAVLM_EVAL else "")')
    _set(c1, s)

    c22 = next(c for c in cells if c["cell_type"] == "code" and "source_history = fit_baseline(" in _src(c))
    s = _src(c22)
    s = _once(s, 'config = dict(run_name="train1s_wavlm_ecapa_direct",',
              'config = dict(run_name="train1s_wavlm_ecapa_direct" + ("_wavlmeval" if WAVLM_EVAL else ""),')
    s = _once(s, "wavlm_eval_during_training=False,", "wavlm_eval_during_training=WAVLM_EVAL,")
    s = _once(s, 'source_history = fit_baseline("train1s_wavlm_ecapa_direct", train_dl, objective, model.train)',
              "def baseline_training_mode():\n"
              "    model.train()\n"
              "    if WAVLM_EVAL:  # STAGE 6: no WavLM dropout, LayerDrop or masking while the baseline trains\n"
              "        model.frontend.wavlm.eval()\n"
              "        assert not any(m.training for m in model.frontend.wavlm.modules())\n"
              "    print(\"STAGE 6: baseline WavLM in\", \"eval\" if WAVLM_EVAL else \"train\", \"mode while training\")\n\n"
              'source_history = fit_baseline("train1s_wavlm_ecapa_direct", train_dl, objective, baseline_training_mode)')
    _set(c22, s)

    banner = [
        "> **Stage 6, run 1, for Mohamed:** the same notebook as `stage4/mohamed/train1s_frozen_baseline_completion.ipynb`,",
        "> with ONE change: the baseline's frozen WavLM stays in **eval mode** while the baseline trains (it was in train",
        "> mode before, while the completion module always saw eval-mode features). Everything else is identical.",
        "> **The question:** does completion still beat its own baseline at 1 s (by at least 0.5 points, interval below",
        "> zero) when both see eval-mode features? Before: 7.625 -> 5.925.",
        "> Kaggle, GPU **T4**, Internet **On**, attach `bacnguyenne/librispeech-train-clean-100`, **Save Version -> Save &",
        f"> Run All (Commit)**. About {COMPLETION[2]} hours (an estimate). Check the log line",
        "> `STAGE 6: baseline WavLM in eval mode while training`. Then download",
        f"> **`results_{COMPLETION_RUN}.json`** (it is in the `{COMPLETION_RUN}` output folder) and put it in",
        "> `Implementation/results/stage6/`.",
    ]
    cells[0]["source"] = ("\n".join(banner) + "\n\n" + _src(cells[0])).splitlines(keepends=True)
    return nb


COMPLETION_DRIVE = "/content/drive/MyDrive/vam_stage6"   # Colab: checkpoints live on Drive, so a disconnect resumes
COMPLETION_FINISH = f'''# ===== COLAB ONLY: download the result (everything is already saved on Google Drive) =====
from google.colab import files
print("saved on Google Drive:", OUT, sorted(p.name for p in OUT.iterdir() if p.suffix != ".pt"))
files.download(str(OUT / f"results_{{RUN_NAME}}.json"))
'''


def make_completion_colab(kaggle_nb):
    nb = copy.deepcopy(kaggle_nb)
    cells = nb["cells"]
    for c in cells:
        if c["cell_type"] == "code":
            _set(c, _src(c).replace("/kaggle/input", bc.IN_DIR).replace("/kaggle/working", COMPLETION_DRIVE))
    lines = _src(cells[0]).splitlines()
    k = 0
    while k < len(lines) and (lines[k].startswith(">") or not lines[k].strip()):
        k += 1
    banner = [
        "> **Stage 6, run 1, Google Colab copy, for Mohamed:** feature completion on a baseline trained with WavLM in",
        "> **eval mode** (the only change from `stage4/mohamed/train1s_frozen_baseline_completion.ipynb`).",
        "> Do not edit anything. **Runtime -> Change runtime type -> T4 GPU.** Then **Runtime -> Run all**, and keep this tab open.",
        f"> About {COMPLETION[2]} hours after a 15-minute download. Checkpoints and results are saved on Google Drive in",
        f"> `MyDrive/vam_stage6/{COMPLETION_RUN}/` after every epoch: **if Colab disconnects, just Run all again** and it",
        "> resumes from the last finished epoch (the LibriSpeech download is repeated, the training is not).",
        "> Check the log: `Matched reference split and ordered trials` and `STAGE 6: baseline WavLM in eval mode while training`.",
        f"> At the end `results_{COMPLETION_RUN}.json` is downloaded: put it in `Implementation/results/stage6/`.",
        "",
    ]
    _set(cells[0], "\n".join(banner) + "\n" + "\n".join(lines[k:]))
    cells.insert(1, bc.code_cell(bc.SETUP))
    cells.append(bc.code_cell(COMPLETION_FINISH))
    return nb


def readme():
    rows = [f"| 1 | {PEOPLE['mohamed']} | `mohamed/{COMPLETION_FILE}` (Colab: `mohamed/colab_{COMPLETION_FILE}`) | feature completion on a baseline trained with "
            f"WavLM in eval mode | about {COMPLETION[2]} h | `results_{COMPLETION_RUN}.json` |"]
    rows += [f"| {r} | {PEOPLE[p]} | `{p}/{ablation_file(part)}` (Colab: `{p}/colab_{ablation_file(part)}`) | "
             f"{WHAT[part]} | about {h} h | `results_{ablation_run_name(part)}.json` |" for r, p, part, h in ABLATIONS]
    return "\n".join([
        "# Stage 6: the deciding runs", "",
        "Generated by `scripts/build/build_stage6_notebooks.py`. Do not edit the notebooks by hand.", "",
        "| run | person | notebook | what it tests | time (T4, estimate) | result file |",
        "|---|---|---|---|---|---|", *rows, "",
        "**Run 1 first**: it decides whether feature completion is a method contribution. Runs 2-4 explain *why* the "
        "WavLM fix matters (which part of train mode hurts 1-s clips).", "",
        "Kaggle: GPU **T4**, Internet **On**, attach `bacnguyenne/librispeech-train-clean-100`, **Save Version, Save & "
        "Run All (Commit)**. Colab copies: Runtime -> T4 GPU, then Run all (run 1's Colab copy saves its checkpoints "
        "on Google Drive, so after a disconnect Run all resumes). Put each `.json` in "
        "`results/stage6/` and run `python scripts/aggregate_stage6.py`. The rules are written in that script before "
        "any result.", ""])


def main():
    master = json.loads(MASTER.read_text(encoding="utf-8"))
    for run, person, part, hours in ABLATIONS:
        d = OUT / person
        d.mkdir(parents=True, exist_ok=True)
        kag = make_ablation(master, run, person, part, hours)
        (d / ablation_file(part)).write_text(json.dumps(kag, indent=1, ensure_ascii=False), encoding="utf-8")
        col = make_ablation_colab(kag, run, person, part, hours)
        (d / ("colab_" + ablation_file(part))).write_text(json.dumps(col, indent=1, ensure_ascii=False), encoding="utf-8")
        print("wrote", (d / ablation_file(part)).relative_to(ROOT), "and its Colab copy")
    d = OUT / COMPLETION[1]
    d.mkdir(parents=True, exist_ok=True)
    src = json.loads(MOHAMED_NB.read_text(encoding="utf-8"))
    comp = make_completion(src)
    (d / COMPLETION_FILE).write_text(json.dumps(comp, indent=1, ensure_ascii=False), encoding="utf-8")
    (d / ("colab_" + COMPLETION_FILE)).write_text(json.dumps(make_completion_colab(comp), indent=1, ensure_ascii=False),
                                                 encoding="utf-8")
    print("wrote", (d / COMPLETION_FILE).relative_to(ROOT), "and its Colab copy")
    (OUT / "README.md").write_text(readme(), encoding="utf-8")
    print("wrote", (OUT / "README.md").relative_to(ROOT))


if __name__ == "__main__":
    main()
