"""Generate matched MLS-French Kaggle experiments from Abdellah's 1-second VAM.

    python Implementation/scripts/build/build_french_mls_notebooks.py

The reference architecture is extracted safely with ast, then emitted as visible
notebook code. No source strings, exec calls, repository upload or dataset upload
are required inside the generated notebooks.
"""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "notebooks/runs/abdellah/run1_train1s_vam.ipynb"
OUTPUT = ROOT / "notebooks/runs/mohamed/contribution"
TEMPLATES = Path(__file__).with_name("french_mls_templates")


def reference_model_source():
    notebook = json.loads(REFERENCE.read_text())
    cell = "".join(notebook["cells"][12]["source"])
    assignment = next(node for node in ast.parse(cell).body if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == "_code" for target in node.targets))
    if isinstance(assignment.value, ast.Constant):
        return assignment.value.value
    # The original notebook removes the raw string's initial newline with [1:].
    node = assignment.value
    if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Constant)
            and isinstance(node.slice, ast.Slice) and ast.literal_eval(node.slice.lower) == 1
            and node.slice.upper is None and node.slice.step is None):
        return node.value.value[1:]
    raise ValueError("Unexpected reference model embedding; inspect before regenerating")


def cell(kind, source):
    output = dict(cell_type=kind, metadata={}, source=source.strip("\n").splitlines(keepends=True))
    if kind == "code":
        output.update(execution_count=None, outputs=[])
    return output


def template(name):
    return (TEMPLATES / name).read_text()


INTRO = """
# MLS French — train 1 second, evaluate 1 / 2 / 3 seconds

**Preset: __VARIANT__.** This is a paired French-training experiment using
`facebook/multilingual_librispeech`, config `french`, source split `train`.
Dataset: https://huggingface.co/datasets/facebook/multilingual_librispeech

**Kaggle:** enable GPU (T4 recommended for matching the reference precision) and Internet,
then Run All. No dataset attachment or manual model-code upload is required. Public data
and pretrained WavLM download in code. A complete French download is about 17 GB; these
notebooks read metadata columns first, choose the experiment subset deterministically,
then retrieve only required Parquet audio blocks and save selected mono 16-kHz FLACs.
Some unselected rows share a downloaded audio block. Preparation time and network traffic
depend on Hugging Face and Kaggle; a full run is not guaranteed to fit a free GPU session.

**Paired protocol:** sorted French speakers, cap 251 using seed 1234, then the same
speaker-disjoint split algorithm as `abdellah/run1_train1s_vam.ipynb` (up to 40 held-out
speakers). The actual French speaker count is printed, not assumed. First up to 60
utterances per training speaker; first up to 40 per test speaker; 8,000 unique balanced
trials. SAME speakers, recordings, labels, pairs and order in BOTH notebooks, at ALL three
test durations. Fingerprints cover the split, train manifest, decoded audio and trials.
These are new French trials, not the English trial IDs. This is a custom verification
partition of MLS **train**, not MLS's official ASR train/test protocol.

**Model:** exact visible model definitions copied from the reference: frozen-parameter
`microsoft/wavlm-base-plus` with learned layer mixing -> TVAMSP -> ECAPA-512 -> 192-d
embedding; no learned gate. VAM uses four 149-vector archives, summed K/V before attention.
The no-VAM run removes ONLY the archive; it retains the TVAMSP transformer, attentive
pooling and broadcast. It is trained independently, not switched off after VAM training.

**Shared training parameters:** 1-second random crops, 12 epochs, seed 1234, physical batch
16, two data workers, AdamW LR 2e-4, weight decay 1e-5, 300-step warmup and cosine decay,
gradient clipping 1.0; AAM margin .2, scale 30. Original FP32/BF16 hardware policy retained;
use the same GPU/precision for both runs. WavLM train/eval-mode propagation is also retained
exactly from run1; parameter freezing does not imply dropout is disabled during training.

**Harness improvements, not architecture changes:** data shuffle/crops have their own
seed so architecture RNG cannot change the data schedule; complete resume state saves after
every epoch, before evaluation; non-finite loss/gradients stop explicitly; no test trials
are inspected during training. No test-dependent model selection or archive-dial tuning.

**Evaluation:** deterministic centered crops at 1/2/3 seconds, right-zero-padding if shorter,
normalized embedding cosine scores, EER (%) and normalized minDCF (P_target=.05, unit costs).
Both metrics are plotted against duration. Raw trial scores and padding counts are saved.
The final model is saved BEFORE evaluation. A ZIP includes checkpoint, metrics, figures and
manifests. The selected audio is kept separately in `mls_french/` to avoid duplicating it.

**Reuse/resume:** to avoid downloading the same audio twice, save the first Kaggle version,
attach its Output to the other notebook, and set `PREPARED_DATA_DIR` to its `mls_french`
folder. To resume this model, set `CHECKPOINT_PATH` to its trusted saved .pt. To evaluate a
completed checkpoint without training, also set `EVALUATION_ONLY=True`. Checkpoint loaders
reject differing method/config/data/trial fingerprints. Kaggle persistence requires
**Save Version -> Save & Run All**, then download Output.

This tests French-trained models on unseen French speakers. It does **not** measure
zero-shot English-trained-to-French transfer, and it makes no accuracy claim before running.

Dataset sources/implementation references:
- French files: https://huggingface.co/datasets/facebook/multilingual_librispeech/tree/main/french
- Pinned revision: https://huggingface.co/datasets/facebook/multilingual_librispeech/commit/2e83e61823b4c47dcbcb1980bb88601274127609
- HF filesystem: https://huggingface.co/docs/huggingface_hub/guides/hf_file_system
- Parquet column/block reading: https://arrow.apache.org/docs/python/generated/pyarrow.parquet.ParquetFile.html
"""


def build():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    source = reference_model_source()
    tree = ast.parse(source)
    # One visible code cell per model section, with unchanged class/function bodies.
    parts = [ast.get_source_segment(source, node) for node in tree.body
             if isinstance(node, (ast.ClassDef, ast.FunctionDef))]
    plain_parts = [ast.get_source_segment(source, node) for node in tree.body
                   if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                   and node.name not in {"VectorArchiveMapping", "TVAMSP", "VAMECAPA"}]
    for archive, plain in ((True, False), (False, False), (False, True)):
        variant = "VAM ON" if archive else "archive OFF (independently trained)"
        intro = INTRO.replace("__VARIANT__", variant)
        config = template("config.py").replace("__USE_ARCHIVE__", repr(archive))
        training = template("training.py")
        evaluation = template("evaluation.py")
        model_parts = parts
        model_heading = "## 5. Exact reference model — ordinary visible Python code"
        if plain:
            intro = plain_intro()
            config = config.replace("# Paired French experiment. The two notebooks differ ONLY in USE_ARCHIVE.",
                                    "# Direct WavLM + ECAPA baseline; the entire TVAMSP stage is absent.")
            config = config.replace('RUN_NAME = "mls_french_train1s_" + ("vam" if USE_ARCHIVE else "novam")',
                                    'RUN_NAME = "mls_french_train1s_wavlm_ecapa"')
            config = config.replace('print(RUN_NAME, CONFIG)',
                                    'CONFIG.update(architecture="wavlm_ecapa", use_tvamsp=False)\nprint(RUN_NAME, CONFIG)')
            _, separator, remainder = training.partition("trainable =")
            if not separator:
                raise ValueError("Reference training initializer changed")
            training = ("# Direct WavLM -> ECAPA; no intermediate TVAMSP module.\n"
                        "reseed(SEED)\n"
                        "model = WavLMECAPA(emb_dim=192).to(DEVICE)\n"
                        "loss_fn = AAMSoftmax(192, len(train_spk), margin=0.2, scale=30.0).to(DEVICE)\n"
                        "assert not hasattr(model, 'tvamsp')\n"
                        "assert not any(name.startswith('tvamsp.') for name in model.state_dict())\n"
                        "trainable =" + remainder)
            training = training.replace(
                "# No StableFrontend override, alternate multilingual frontend or TVAMSP removal.",
                "# Frontend behavior is unchanged; the whole intermediate TVAMSP is removed.")
            evaluation = evaluation.replace('summary = dict(run_name=RUN_NAME, config=CONFIG, language=LANGUAGE,',
                'summary = dict(architecture="wavlm_ecapa", use_tvamsp=False,\n'
                '        run_name=RUN_NAME, config=CONFIG, language=LANGUAGE,')
            evaluation = evaluation.replace("{'VAM' if USE_ARCHIVE else 'no VAM'}", "WavLM + ECAPA (no TVAMSP)")
            model_parts = plain_parts + [template("model_plain.py")]
            model_heading = "## 5. Direct WavLM + ECAPA — no TVAMSP or archive definitions"
        cells = [cell("markdown", intro),
                 cell("markdown", "## 1. Configuration"),
                 cell("code", config),
                 cell("markdown", "## 2. Dependencies and GPU"),
                 cell("code", "!pip -q install transformers==4.46.3 'huggingface_hub>=0.27,<1' "
                      "'pyarrow>=17,<23' 'soundfile>=0.12,<0.15' 'scipy>=1.11,<2' "
                      "'scikit-learn>=1.4,<2' matplotlib\n\n" + template("setup.py")),
                 cell("markdown", "## 3. Download a reproducible French subset from Hugging Face"),
                 cell("code", template("data.py")),
                 cell("markdown", "## 4. Identical speaker-disjoint split, trials and training crops"),
                 cell("code", template("protocol.py")),
                 cell("markdown", model_heading)]
        cells.extend(cell("code", part) for part in model_parts)
        cells.extend([cell("markdown", "## 6. Train / resume and save the final model before testing"),
                      cell("code", training),
                      cell("markdown", "## 7. EER and minDCF at 1 / 2 / 3 s, graphs and downloadable outputs"),
                      cell("code", evaluation)])
        name = "french_train1s_" + ("wavlm_ecapa" if plain else "vam" if archive else "novam") + ".ipynb"
        for index, entry in enumerate(cells):
            entry["id"] = f"cell-{index:03d}"
            if entry["cell_type"] == "code":
                text = "".join(entry["source"])
                ast.parse("\n".join("" if line.startswith("!") else line for line in text.splitlines()),
                          filename=f"{name}:cell{index}")
        notebook = dict(nbformat=4, nbformat_minor=5, cells=cells,
            metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                          language_info=dict(name="python", version="3.12"), accelerator="GPU",
                          source_reference=str(REFERENCE.relative_to(ROOT))))
        (OUTPUT/name).write_text(json.dumps(notebook, indent=1, ensure_ascii=False)+"\n")
        print("Generated", OUTPUT/name)


def plain_intro():
    start, model, tail = INTRO.partition("**Model:**")
    if not model:
        raise ValueError("Reference notebook introduction changed")
    _, shared, training = tail.partition("**Shared training parameters:**")
    if not shared:
        raise ValueError("Reference notebook training introduction changed")
    start = start.replace("__VARIANT__", "direct WavLM + ECAPA (entire TVAMSP removed)")
    start = start.replace("This is a paired French-training experiment", "This is a matched French-training experiment")
    start = start.replace("in BOTH notebooks", "across all French notebooks")
    architecture = """**Model:** `microsoft/wavlm-base-plus` (frozen parameters, trainable layer mixture)
-> ECAPA-TDNN (512 channels) -> 192-d embedding -> cosine scoring.
The entire intermediate TVAMSP stage is absent: no additional TVAMSP transformer,
archive, gate, or TVAMSP pooling/broadcast. There are no TVAMSP/archive class definitions
in this notebook. ECAPA keeps its own standard SE blocks and attentive statistics pooling;
the pretrained WavLM still contains its native transformer layers.

The WavLM and ECAPA class definitions and dimensions are copied unchanged from the
reference. This is a separately trained direct baseline, with a distinct run name and
checkpoint configuration. The earlier `french_train1s_novam.ipynb` retains TVAMSP and
removes only its archive. This notebook removes the whole intermediate stage.

"""
    return start + architecture + shared + training.replace("for both runs", "for all runs")


if __name__ == "__main__":
    build()
