"""Build self-contained Kaggle pilots around ONE frozen reference checkpoint.

Run from any directory:
    python Implementation/scripts/build/build_short_evidence_notebooks.py

Data selection, split/trial construction, crop policies and baseline definitions
are copied verbatim from the executed Mohamed reference notebook. Every idea's
implementation is emitted as ordinary, editable notebook code, never exec strings.
"""
import ast
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "notebooks/stage4/mohamed/contribution_mohamed.ipynb"
OUT = ROOT / "notebooks/runs/mohamed/ideas"
TEMPLATES = Path(__file__).with_name("short_evidence_templates")

IDEAS = (
    ("01_phonetic_statistics_completion", "phonetic_completion", "model_completion.py",
     "Phonetic-coverage-conditioned statistics completion",
     "Estimate missing broad-phone ECAPA statistics and diagonal uncertainty, then learn a "
     "bounded embedding correction. Observed statistics remain observed; generated statistics "
     "are priors, not independent extra speech. Targets come from actual 6-second TRAINING crops. "
     "Additional masking trains completion of measurable held-out groups. A cross-utterance "
     "identity target and the frozen reference AAM classifier encourage identity preservation."),
    ("02_directional_residual_correction", "directional_correction", "model_directional.py",
     "Uncertainty-shrunk directional residual correction",
     "Fit a rank-32 residual basis using training short embeddings and leave-one-utterance-out "
     "long same-speaker centroids. Regress standardized coefficients and uncertainty, shrink "
     "uncertain coefficients, and bound the tangent correction. No phoneme model, archive, "
     "retrieval attention or additional enrollment speech is used. The basis describes training "
     "residual variation; predictability and generalization must be established experimentally."),
    ("03_conditional_reconstruction_scoring", "reconstruction_evidence", "model_reconstruction.py",
     "Observed-evidence reconstruction under speaker hypotheses",
     "Decode projected broad-phone statistics conditioned on an identity embedding. Positive "
     "identity embeddings come from DIFFERENT training utterances of the same speaker; negatives "
     "come from different speakers. Identity-source durations are sampled from 1/2/6 seconds, "
     "so the decoder sees short and long conditioning during training. A zero identity "
     "embedding learns a population predictor. "
     "At test time, compare conditional and population likelihoods of the actually observed "
     "statistics in both directions, then add bounded evidence to cosine for short trials only. "
     "This changes scoring, not the baseline embeddings."),
)


def code(source):
    return dict(cell_type="code", execution_count=None, outputs=[], metadata={},
                source=source.strip("\n").splitlines(keepends=True))


def markdown(source):
    return dict(cell_type="markdown", metadata={}, source=source.strip("\n").splitlines(keepends=True))


def template(name):
    return (TEMPLATES / name).read_text()


def clean(cell):
    result = copy.deepcopy(cell)
    result["metadata"] = {}
    if result["cell_type"] == "code":
        result.update(execution_count=None, outputs=[])
    return result


def write_notebook(path, cells, reference):
    for index, cell in enumerate(cells):
        cell["id"] = f"cell-{index:03d}"
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            source = "\n".join("" if line.startswith(("!", "%")) else line for line in source.splitlines())
            ast.parse(source, filename=f"{path.name}:cell{index}")
    nb = dict(nbformat=4, nbformat_minor=5, cells=cells,
              metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                            language_info=dict(name="python", version="3.12"),
                            accelerator="GPU", source_reference=str(REFERENCE.relative_to(ROOT))))
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")


SHARED_GUIDE = """
**Experimental pilots: no improvement, calibrated uncertainty or publication novelty is assumed.**

**Kaggle setup.** Enable a GPU and Internet. Attach the SAME LibriSpeech train-clean-100
dataset and the SAME final `duration_phonetic_matching.pt` checkpoint produced by
`stage4/mohamed/contribution_mohamed.ipynb`. Set `BASELINE_CHECKPOINT` in the configuration
cell. The results JSON alone does not contain the trained model. If that checkpoint is
unavailable, run `00_shared_baseline.ipynb` ONCE, then attach its output to all three ideas.
Loading uses trusted project checkpoints with `weights_only=False`.

**What stays identical.** Seed 1234; 211/40 speaker split; exact 10,736 training and
844 validation utterances when using the reference dataset; the reference WavLM-base-plus,
layer mixture, ECAPA-512 and 192-dimensional embeddings; original 8,000 trial pairs, order
and labels; primary 1/2/3-second center crops and original padding; supplementary 6,528
genuine-6-second pairs at 1/2/3/4/5/6 seconds. Primary and supplementary results are NEVER
merged. EER is percent; normalized minDCF uses P_target=0.05 and unit costs.

**What necessarily changes.** This is an EXTRA training phase for a new module around a
fully frozen encoder, not another end-to-end training run. The reference encoder was
trained on uniformly sampled 1–6 seconds. New modules use cached deterministic 1/2-second
views and actual 6-second targets from the SAME training utterances. All three get 12
additional epochs, AdamW LR 2e-4, weight decay 1e-5, warmup 300, microbatch 4 and
accumulation 4. Their new losses and module parameters are explicit below. Extra training
cost is reported separately. They do not claim equal total compute to an unadapted model.
One cached crop per file/duration is a resource-conscious pilot, not online crop augmentation.

**Protecting long segments.** The encoder, classifier and BN buffers are frozen in eval
mode. A deterministic bypass protects requested durations >=3 seconds. Long–long scores
must be identical to this checkpoint's cosine scores; long–short trials may change. This
protection follows the requested duration used by the original padded evaluation protocol.
It does not reclassify a padded 3-second crop as a genuinely long recording.

**Validation and outputs.** Select correction strength from {0,.25,.5,1} using ONLY the
120 within-training-speaker validation pairs. The encoder/module final epoch stays fixed.
Report baseline, default-strength method and validation-selected method, including raw
scores for each. If validation selects zero, the selected system is exactly the baseline;
this is not an improvement claim. Do not select hyperparameters using the 40 test speakers.
An optional 6x6 matrix tests mismatched enrollment/test durations on the supplementary cohort.
The small validation set is a pilot limitation; use speaker-disjoint development data for a
larger study, consistently for every method, before making generalization claims.

Each completed epoch saves a resumable adapter checkpoint BEFORE validation. Feature shards
and per-duration JSON are saved incrementally. The final ZIP includes baseline checkpoint,
adapter, JSON, plots and phone-group mapping when used; caches are optional restart files.
To reuse attached feature shards, set `FEATURE_CACHE_INPUT` to their `ideas_feature_cache`
directory. Methods 1 and 3 share feature identities. Phone-model revisions and the fixed
projection are recorded in the adapter; all three ideas extract frozen features in FP32
on every GPU to avoid a precision change between T4 and newer allocations.
To re-evaluate, set `EVALUATION_ONLY=True` and `ADAPTER_CHECKPOINT` to the saved adapter.
Kaggle persistent outputs require **Save Version -> Save & Run All**, then download Output.
GPU training/inference cost depends on the allocated GPU; no free-session runtime is promised.

The code is intentionally visible and editable. These are implementations of the proposed
mechanisms, not reproductions of a published method. Related work includes short-to-long
mapping (https://www.seas.ucla.edu/spapl/paper/jinxi_speechcom_18.pdf), feature generation
(https://arxiv.org/abs/2310.04681), and phonetic richness
(https://arxiv.org/abs/2407.08017). Novelty requires a fuller review and controlled experiments.
"""

INTEGRITY = """
# Strict fingerprints of the actually executed Mohamed reference.
if REQUIRE_REFERENCE_FINGERPRINTS:
    assert TRAIN_HASH == "67fd26e8fd084af8", "Training utterance manifest differs"
    assert VAL_HASH == "f7f2f6c23389551d", "Validation utterance manifest differs"
    assert COMMON_TRIALS_HASH == "1089cd4d90e1", "Supplementary trial cohort differs"
    assert len(eval_trials) == 8000 and len(long_eval_trials) == 6528
print("All reference dataset/split/pair fingerprints verified.")
"""


def build():
    reference = json.loads(REFERENCE.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    # Optional baseline: preserve every reference code cell except its method preset.
    baseline = [clean(cell) for cell in reference["cells"]]
    baseline[0] = markdown("""# Shared frozen baseline (optional, train once)

Use your existing final `duration_phonetic_matching.pt` whenever possible. This notebook
reproduces that encoder's direct WavLM + ECAPA training recipe without the phonetic backend.
It retains the reference training cells and data protocol. This is NOT the old 1-second
TVAMSP/no-archive baseline. Its final `duration_baseline.pt` must be shared across all ideas.
Enable Kaggle GPU and Internet; attach the same LibriSpeech train-clean-100 dataset.
""")
    source = "".join(baseline[2]["source"])
    baseline[2] = code(source.replace("METHOD = 'phonetic_matching'", "METHOD = 'baseline'"))
    baseline.insert(11, code(INTEGRITY))
    write_notebook(OUT / "00_shared_baseline.ipynb", baseline, reference)

    for filename, method, model_file, title, description in IDEAS:
        cells = [markdown(f"# {title}\n\n{description}\n\n{SHARED_GUIDE}"),
                 markdown("## 1. Configuration — set the shared checkpoint path"),
                 code(template("config.py").replace("__METHOD__", method)),
                 markdown("## 2. Packages and GPU"), clean(reference["cells"][4]),
                 code('AMP = False  # fixed FP32 inference/training for all three extra modules\n'
                      'print("All ideas use FP32 frozen feature extraction for comparison.")'),
                 markdown("## 3. Exact reference dataset, split, pairs and crop policies")]
        cells.extend(clean(reference["cells"][i]) for i in (6, 7, 8, 10))
        cells.append(code(INTEGRITY))
        cells.append(markdown("## 4. Exact reference WavLM, ECAPA, AAM and metric definitions\n"
                              "Shared definitions are copied unchanged. Optional legacy classes below are "
                              "inactive; ResearchSpeaker('baseline') has no archive/TVAMSP/variance head."))
        cells.extend(clean(reference["cells"][i]) for i in range(12, 19))
        cells.append(clean(reference["cells"][20]))
        cells.extend([markdown("## 5. Load and freeze the SAME reference checkpoint"),
                      code(template("baseline.py")),
                      markdown("## 6. Frozen feature extraction and training-only target construction"),
                      code(template("features.py")),
                      markdown("## 7. New method — implementation and exact long-duration bypass\n" + description),
                      code(template("models_common.py")), code(template(model_file)),
                      markdown("## 8. Train/resume the new module; select strength using validation only"),
                      code(template("training.py")),
                      markdown("## 9. Matched evaluation, long-segment invariance, plots and downloadable outputs"),
                      code(template("evaluation.py"))])
        write_notebook(OUT / f"{filename}.ipynb", cells, reference)
    print("Generated", ", ".join(p.name for p in sorted(OUT.glob("*.ipynb"))))


if __name__ == "__main__":
    build()
