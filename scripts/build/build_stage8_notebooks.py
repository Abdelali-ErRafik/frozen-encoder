"""Stage 8: is the frozen-encoder mismatch a WavLM peculiarity? The same train-mode / eval-mode pair, with other frozen encoders.

    python scripts/build/build_stage8_notebooks.py        (from the Implementation folder; CPU only, writes notebooks/stage8/)

WHAT THIS TESTS. Every result so far uses WavLM-Base+. A reviewer will ask whether the cost belongs to WavLM or to the pattern.
Three other frozen self-supervised encoders are put through exactly the French MLS direct recipe that already gave a matched
pair for WavLM-Base+ (Section 5.6 of the paper): same data, same 8,000 trials, same seed 1234, same schedule; the ONLY change
between the two runs of an encoder is whether model.train() reaches the frozen encoder.

    HuBERT-Base       facebook/hubert-base-ls960   dropout 0.1, LayerDrop 0.1,  time masking p 0.05 (10 frames, min 2 spans)
    wav2vec 2.0-Base  facebook/wav2vec2-base       dropout 0.1, LayerDrop 0.0,  time masking p 0.05 (10 frames, min 2 spans)
    WavLM-Large       microsoft/wavlm-large        dropout 0.1, LayerDrop 0.1,  time masking p 0.075 (10 frames, min 2 spans)

(values read from each checkpoint's config.json on 2026-12-02). wav2vec 2.0-Base has LayerDrop OFF: if the effect still appears
there, LayerDrop is not needed for it, which is a useful second look at the mechanism question of Section 5.4.

INPUT CONVENTION. All three encoders' feature extractors set do_normalize = true (each utterance is scaled to zero mean and unit
variance before the encoder), whereas WavLM-Base+, which the existing notebooks feed with raw audio, has do_normalize = false.
The first convolutional layer of these encoders is itself normalised (group norm in HuBERT-Base and wav2vec 2.0-Base, layer norm
in WavLM-Large), so omitting the normalisation would probably change little. It is applied anyway, to follow each checkpoint's own
preprocessing exactly and so that nobody can say the input convention was wrong: the patched frontend normalises every crop as the
Hugging Face Wav2Vec2FeatureExtractor does ((x - mean) / sqrt(var + 1e-7), population variance), in both modes, and the smoke test
captures what actually reaches the encoder to check it.

TRANSFORMERS VERSION. Every notebook pins transformers==4.46.3 and Stage 8 keeps that pin (the smoke test checks it). Do not
upgrade: in transformers 5.x the hidden states are collected by hooks on each layer, so a layer skipped by LayerDrop returns no
hidden state and the frontend's own safety check ("returned N hidden states but layer_weights has M") raises in train mode.

Built from the two existing French notebooks by exact string replacement. Every replacement asserts how many times it matched,
so a source notebook that changed makes the build fail instead of silently producing a different experiment.
"""
import copy
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_stage6_notebooks as b6  # noqa: E402

ROOT = b6.ROOT
OUT = ROOT / "notebooks" / "stage8"
PEOPLE = b6.PEOPLE
FRENCH_TRAIN = ROOT / "notebooks" / "runs" / "mohamed" / "Frernch" / "french-training_WavLM_ECAPA.ipynb"
FRENCH_EVAL = ROOT / "notebooks" / "stage5" / "mohamed" / "stage5_french_wavlm_ecapa_wavlmeval.ipynb"

# tag: (Hugging Face id, display name, do_normalize, hidden size, what is active in training mode)
ENCODERS = {
    "hubert": ("facebook/hubert-base-ls960", "HuBERT-Base", True, 768,
               "dropout 0.1, LayerDrop 0.1, time masking p 0.05"),
    "wav2vec2": ("facebook/wav2vec2-base", "wav2vec 2.0-Base", True, 768,
                 "dropout 0.1, LayerDrop 0.0 (off), time masking p 0.05"),
    "wavlmlarge": ("microsoft/wavlm-large", "WavLM-Large", True, 1024,
                   "dropout 0.1, LayerDrop 0.1, time masking p 0.075"),
}
# (run, person, encoder tag, mode, hours on a T4 (estimate))
RUNS = [
    ("1", "abdelali", "hubert", "train", 1),
    ("2", "abdelali", "hubert", "eval", 1),
    ("3", "abdellah", "wav2vec2", "train", 1),
    ("4", "abdellah", "wav2vec2", "eval", 1),
    ("5", "ahmed", "wavlmlarge", "train", 3),
    ("6", "mohamed", "wavlmlarge", "eval", 3),
]
OLD_NAME = "microsoft/wavlm-base-plus"


def _src(c):
    return "".join(c["source"])


def _set(c, s):
    c["source"] = s.splitlines(keepends=True)


def run_name(tag, mode):
    return f"mls_french_train1s_{tag}_ecapa" + ("_frozeneval" if mode == "eval" else "")


def file_name(rid, tag, mode):
    return f"stage8_run{rid}_{run_name(tag, mode)}.ipynb"


def sub1(s, old, new, want=1):
    got = s.count(old)
    assert got == want, f"expected {want} x {old!r}, found {got}"
    return s.replace(old, new)


def patch(nb, tag, mode):
    hf, disp, norm, hidden, active = ENCODERS[tag]
    cells = nb["cells"]
    code = [c for c in cells if c["cell_type"] == "code"]

    # 1. the frontend: any Hugging Face encoder, plus the per-utterance normalisation these encoders expect
    fc = [c for c in code if "class WavLMFrontend" in _src(c)]
    assert len(fc) == 1
    s = _src(fc[0])
    s = sub1(s, "from transformers import WavLMModel", "from transformers import AutoModel")
    s = sub1(s, "self.wavlm = WavLMModel.from_pretrained(model_name)",
             f"self.wavlm = AutoModel.from_pretrained(model_name)   # STAGE 8: {disp}; the attribute keeps the name `wavlm`")
    s = sub1(s, f'model_name: str = "{OLD_NAME}"', f'model_name: str = "{hf}"')
    s = sub1(s, "        self.out_dim = self.wavlm.config.hidden_size  # 768 for base+",
             f"        self.out_dim = self.wavlm.config.hidden_size  # {hidden} for {disp}\n"
             f"        # STAGE 8: this encoder's feature extractor has do_normalize = {str(norm).lower()}; the old WavLM-Base+ notebooks feed raw audio\n"
             f"        self.normalize = {norm}")
    s = sub1(s, "        with torch.no_grad():\n            out = self.wavlm(wav, output_hidden_states=True)",
             "        if self.normalize:   # same as Wav2Vec2FeatureExtractor: zero mean, unit variance per utterance, in BOTH modes\n"
             "            wav = (wav - wav.mean(dim=-1, keepdim=True)) / torch.sqrt(wav.var(dim=-1, keepdim=True, unbiased=False) + 1e-7)\n"
             "        with torch.no_grad():\n            out = self.wavlm(wav, output_hidden_states=True)")
    _set(fc[0], s)

    # 2. the model's default encoder name, and the name recorded in the result file
    n = 0
    for c in code:
        t = _src(c)
        k = t.count(f'wavlm_name="{OLD_NAME}"')
        if k:
            if "frontend_mode_policy=" in t:      # the results cell: also record which encoder this was
                t = sub1(t, f'wavlm_name="{OLD_NAME}",',
                         f'wavlm_name="{hf}", encoder_hf_id="{hf}", encoder_tag="{tag}", encoder_do_normalize={norm},')
            else:
                t = sub1(t, f'wavlm_name="{OLD_NAME}"', f'wavlm_name="{hf}"')
            _set(c, t)
            n += k
    assert n == 2, f"expected 2 encoder names to rewrite, found {n}"

    # 3. the mode policy text that the aggregator checks, and the run name
    pol_old = ('frontend_mode_policy="Stage 5: weights frozen; WavLM kept in eval mode while training"' if mode == "eval" else
               'frontend_mode_policy="Reference run1: weights frozen; model.train() propagates to WavLM"')
    pol_new = (f'frontend_mode_policy="Stage 8: weights frozen; the frozen encoder ({disp}) kept in eval mode while training"'
               if mode == "eval" else
               f'frontend_mode_policy="Reference run1: weights frozen; model.train() propagates to the frozen encoder ({disp})"')
    hits = [c for c in code if pol_old in _src(c)]
    assert len(hits) == 1
    _set(hits[0], sub1(_src(hits[0]), pol_old, pol_new))

    cfg = [c for c in code if re.search(r"^RUN_NAME = ", _src(c), re.M)]
    assert len(cfg) == 1
    s = _src(cfg[0])
    old = ('RUN_NAME = "mls_french_train1s_wavlm_ecapa" + "_wavlmeval"' if mode == "eval" else
           'RUN_NAME = "mls_french_train1s_wavlm_ecapa"')
    new = (f'RUN_NAME = "mls_french_train1s_{tag}_ecapa" + "_frozeneval"' if mode == "eval" else
           f'RUN_NAME = "mls_french_train1s_{tag}_ecapa"')
    s = sub1(s, old, new)
    s = sub1(s, 'CONFIG.update(architecture="wavlm_ecapa", use_tvamsp=False)',
             f'CONFIG.update(architecture="wavlm_ecapa", use_tvamsp=False, encoder_tag="{tag}", encoder_hf_id="{hf}")')
    _set(cfg[0], s)

    # 4. nothing WavLM-specific may be left in code
    for c in code:
        t = _src(c)
        assert "WavLMModel" not in t, "a WavLMModel reference is left"
        assert OLD_NAME not in t, "the old encoder name is left"
        c["outputs"], c["execution_count"] = [], None
    return nb


def banner(rid, person, tag, mode, hours):
    hf, disp, norm, hidden, active = ENCODERS[tag]
    rn = run_name(tag, mode)
    what = ("the frozen encoder is left in TRAIN mode (model.train() reaches it: the mismatched recipe)" if mode == "train" else
            "the frozen encoder is kept in EVAL mode (the repair)")
    return [
        f"> **Stage 8, run {rid}, preset for {PEOPLE[person]}:** French MLS, direct WavLM-recipe with **{disp}** (`{hf}`) instead of WavLM-Base+; {what}.",
        f"> Active in training mode (config.json): {active}. Per-utterance input normalisation is ON for this encoder (do_normalize = {str(norm).lower()}).",
        "> Seed **1234**, the same data and 8,000 trials as the WavLM-Base+ French pair: **the only difference between the two runs of this encoder is the "
        "encoder's mode.** The notebook stops if the fingerprints differ.",
        f"> Kaggle, GPU **T4**, Internet **On** (it downloads Multilingual LibriSpeech and `{hf}` itself). **Save Version -> Save & Run All (Commit).** "
        f"Plain Run All loses the results file. About {hours} h (an estimate).",
        f"> Download **`results_{rn}.json`** (keep the `.json` name) and put it in `Implementation/results/stage8/french/`.",
    ]


def make(rid, person, tag, mode, hours):
    src = FRENCH_EVAL if mode == "eval" else FRENCH_TRAIN
    nb = patch(copy.deepcopy(json.loads(src.read_text(encoding="utf-8"))), tag, mode)
    _set(nb["cells"][0], "\n".join(banner(rid, person, tag, mode, hours)) + "\n\n" + _src(nb["cells"][0]))
    return nb


def readme():
    rows = ["| run | person | notebook | what it is | time (T4, estimate) | result file |", "|---|---|---|---|---|---|"]
    for rid, person, tag, mode, hours in RUNS:
        hf, disp, *_ = ENCODERS[tag]
        rows.append(f"| {rid} | {PEOPLE[person]} | `{person}/{file_name(rid, tag, mode)}` | {disp}, French, "
                    f"{'TRAIN mode (mismatched)' if mode == 'train' else 'EVAL mode (the repair)'} | about {hours} h | "
                    f"`results/stage8/french/results_{run_name(tag, mode)}.json` |")
    return "\n".join([
        "# Stage 8: is the mismatch a WavLM peculiarity? Other frozen encoders, same French protocol", "",
        "Generated by `scripts/build/build_stage8_notebooks.py`. Do not edit the notebooks by hand.", "",
        "The rules that judge these runs are fixed in `scripts/aggregate_stage8.py`. **Commit that file BEFORE running anything**, so the git "
        "history shows the rules came first:", "",
        "```bash", "git add Implementation/scripts/aggregate_stage8.py Implementation/scripts/build/build_stage8_notebooks.py \\",
        "        Implementation/tests/smoke_test_stage8.py Implementation/notebooks/stage8",
        'git commit -m "Fix the Stage 8 decision rules before any run"', "```", "",
        "Each encoder is a matched pair: the same French protocol as the existing WavLM-Base+ pair, the same seed 1234, and the ONLY change "
        "between its two runs is whether `model.train()` reaches the frozen encoder.", "",
        *rows, "",
        "**Order:** HuBERT (runs 1, 2) and wav2vec 2.0 (runs 3, 4) first: they cost about one hour each. WavLM-Large (runs 5, 6) is slower "
        "and uses more memory; if it does not fit on a T4 at batch size 16, report it, do not change the batch size silently.", "",
        "Every run: **Save Version -> Save & Run All (Commit)**, GPU T4, Internet On. French runs download Multilingual LibriSpeech and the "
        "encoder themselves; check the fingerprints `40dfe87c`, `57f3e851`, `2e910b41`, `78209069` in the log. Put each `.json` in "
        "`results/stage8/french/` and run `python scripts/aggregate_stage8.py`.", "",
        "These Kaggle notebooks are the reference. Google Colab copies of every run are in `notebooks/colab/stage8/` "
        "(see `notebooks/colab/README.md`).", "",
        "**Input normalisation.** HuBERT-Base, wav2vec 2.0-Base and WavLM-Large expect each utterance scaled to zero mean and unit variance "
        "(`do_normalize = true`); the earlier WavLM-Base+ notebooks feed raw audio (`do_normalize = false`). The patched frontend normalises "
        "in both modes, to follow each checkpoint's own preprocessing exactly. (Their first convolutional layer is itself normalised, so "
        "omitting it would probably matter little; it is kept so that the input convention cannot be questioned.)", "",
        "**Do not upgrade `transformers`.** Every notebook pins `transformers==4.46.3`. In version 5.x a layer skipped by LayerDrop returns no "
        "hidden state, and the frontend's own check would raise in train mode.", ""])


def main():
    for rid, person, tag, mode, hours in RUNS:
        d = OUT / person
        d.mkdir(parents=True, exist_ok=True)
        nb = make(rid, person, tag, mode, hours)
        (d / file_name(rid, tag, mode)).write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
        print("wrote", (d / file_name(rid, tag, mode)).relative_to(ROOT))
    (OUT / "README.md").write_text(readme(), encoding="utf-8")
    print("wrote", (OUT / "README.md").relative_to(ROOT))


if __name__ == "__main__":
    main()
