"""Google Colab versions of Stage 7 and Stage 8: notebooks/colab/stage7/<person>/ and notebooks/colab/stage8/<person>/.

    python scripts/build/build_colab_notebooks.py        (from the Implementation folder; CPU only)

The Kaggle notebooks in notebooks/stage7 and notebooks/stage8 stay the reference. A Colab copy is made FROM them and changes only:

  * the two folders      /kaggle/input -> /content/librispeech      /kaggle/working -> /content/working
  * the sentences that tell a Kaggle user what to click (banner, "how to run", a few error messages)
  * one setup cell right after the banner: mount Google Drive, check the GPU, and (English runs) download LibriSpeech
    train-clean-100 from OpenSLR; (French runs) check the free disk, because the notebooks download Multilingual
    LibriSpeech themselves
  * one finish cell at the end: copy the small output files to Google Drive and download results_<run name>.json

Every model, training and evaluation cell is otherwise the Kaggle cell, byte for byte (tests/smoke_test_colab.py checks it),
so the recipe, the run names and the fingerprints are the same. The fingerprints hash paths relative to the data root, so
the new folder does not change them, and each notebook still stops if they differ.

THE GPU. Every run of this study is a Tesla T4 run (fp32 on a T4, bf16 on newer GPUs). The setup cell stops on any other GPU
unless ALLOW_OTHER_GPU is set to True, because a different precision would make a run not comparable with the others.

Every replacement asserts how many times it matched, so a Kaggle notebook that changed makes the build fail instead of
silently producing a different experiment.
"""
import copy
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_stage7_notebooks as b7  # noqa: E402
import build_stage8_notebooks as b8  # noqa: E402

ROOT = b7.ROOT
OUT = ROOT / "notebooks" / "colab"
PEOPLE = b7.PEOPLE
IN_DIR, WORK_DIR = "/content/librispeech", "/content/working"
URL = "https://www.openslr.org/resources/12/train-clean-100.tar.gz"
FP_EN = "`5d7e7a109892` and `d3cf7dfe856e`"
FP_FR = "`40dfe87c`, `57f3e851`, `2e910b41` and `78209069`"


def _src(c):
    return "".join(c["source"])


def _set(c, s):
    c["source"] = s.splitlines(keepends=True)


def code_cell(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(keepends=True)}


# ------------------------------------------------------------------------------------------------------ setup and finish
GPU_GUARD = '''import torch
assert torch.cuda.is_available(), "no GPU: Runtime -> Change runtime type -> T4 GPU, then run again from the top"
GPU = torch.cuda.get_device_name(0)
print("GPU:", GPU)
ALLOW_OTHER_GPU = False     # every run of this study is a Tesla T4 run; another GPU changes the precision (bf16 instead of fp32),
                            # so its numbers would not be comparable. Set True only if you accept that.
assert ALLOW_OTHER_GPU or "T4" in GPU, (f"this runtime has a {GPU}, not a T4: Runtime -> Change runtime type -> T4 GPU "
                                        "(or set ALLOW_OTHER_GPU = True and accept that the numbers are not comparable)")
'''

SETUP_EN = f'''# ===== COLAB ONLY: run this cell first =====
import os, pathlib, subprocess
from google.colab import drive

drive.mount('/content/drive')                       # a pop-up asks you to sign in; the results are copied here at the end
os.makedirs('{WORK_DIR}', exist_ok=True)
{GPU_GUARD}
DATA = pathlib.Path('{IN_DIR}')
if not (DATA.exists() and any(DATA.rglob('*.flac'))):
    DATA.mkdir(parents=True, exist_ok=True)
    print("downloading LibriSpeech train-clean-100 (6.4 GB, about 10 to 20 minutes) ...")
    subprocess.run("wget -q -c {URL} -O /content/train-clean-100.tar.gz "
                   "&& tar -xzf /content/train-clean-100.tar.gz -C {IN_DIR} "
                   "&& rm /content/train-clean-100.tar.gz", shell=True, check=True)
n = sum(1 for _ in DATA.rglob('*.flac'))
print("audio files:", n, "(expected 28539)")
assert n == 28539, "the download is incomplete or the wrong dataset: delete /content/librispeech and run this cell again"
'''

SETUP_FR = f'''# ===== COLAB ONLY: run this cell first (nothing to download by hand: this notebook fetches Multilingual LibriSpeech itself) =====
import os, shutil
from google.colab import drive

drive.mount('/content/drive')                       # a pop-up asks you to sign in; the results are copied here at the end
os.makedirs('{WORK_DIR}', exist_ok=True)
{GPU_GUARD}
free_gb = shutil.disk_usage('/content').free / 2**30
print(f"free disk: {{free_gb:.0f}} GB")
assert free_gb > 25, "less than 25 GB free: Runtime -> Disconnect and delete runtime, then connect again"
'''


def finish_cell(stage, src_expr):
    return f'''# ===== COLAB ONLY: save the result =====
import glob, os, shutil
from google.colab import files

src = {src_expr}
res = sorted(glob.glob(f"{{src}}/results_*.json"))
assert res, "no results_*.json yet: the run did not finish (read the error above, fix it, run again from the top)"
tag = os.path.basename(res[-1])[len("results_"):-len(".json")]
DRIVE_DIR = "/content/drive/MyDrive/vam_stage{stage}"
dest = f"{{DRIVE_DIR}}/{{tag}}"
os.makedirs(dest, exist_ok=True)
for f in sorted(glob.glob(f"{{src}}/*")):
    if os.path.isfile(f) and not f.endswith((".pt", ".zip", ".tmp")):      # checkpoints are large: leave them
        shutil.copy(f, dest)
print("copied to Google Drive:", dest, sorted(os.listdir(dest)))
print("results file:", res[-1])
files.download(res[-1])
'''


# ------------------------------------------------------------------------------------------------------ text rules
DATASET_RULES = [
    ("# The dataset is already attached -- nothing to download.",
     "# The dataset was downloaded by the COLAB setup cell at the top of this notebook.", 1),
    ('"Nothing attached. Right sidebar -> Add Data -> search "\n        "\'librispeech train-clean-100\' -> Add.")',
     '"No audio under /content/librispeech: run the COLAB setup cell (the first code cell) "\n        "first.")', 1),
    ('print("Attached, but no .flac/.wav found. What IS there:\\n")', 'print("No .flac/.wav found under /content/librispeech. What IS there:\\n")', 1),
]
DIRECT_RULE = ('"Attach the same train-clean-100 audio used by run1.")', '"Use the same train-clean-100 audio as run1: the COLAB setup cell downloads it.")', 1)
RULES = {
    "mixed": [("# Kaggle auto-saves /kaggle/working as notebook output -- no Drive needed.",
               "# Colab: /content/working is lost when the runtime ends; the last cell copies the results to Google Drive.", 1)] + DATASET_RULES,
    "direct_train": [
        ("Import this notebook into Kaggle. Attach `bacnguyenne/librispeech-train-clean-100`, enable a GPU and Internet, and use "
         "**Save Version → Save & Run All** to retain the outputs.",
         "Open this notebook in Google Colab, choose a T4 GPU and use **Runtime → Run all**: the setup cell downloads LibriSpeech "
         "train-clean-100 and the last cell copies the outputs to Google Drive.", 1),
        ('print("Download these Kaggle output files from", OUT)', 'print("Output files are in", OUT, "(the last cell copies the small ones to Google Drive)")', 1),
        DIRECT_RULE,
    ] + DATASET_RULES,
    "direct_eval": [
        ("Attach `bacnguyenne/librispeech-train-clean-100`, enable GPU and Internet, and use **Save Version → Save & Run All**. "
         "All model code is included.",
         "Open this notebook in Google Colab, choose a T4 GPU and use **Runtime → Run all**: the setup cell downloads LibriSpeech "
         "train-clean-100 and the last cell copies the outputs to Google Drive. All model code is included.", 1),
        ('print("Kaggle output directory:", OUT)', 'print("Output directory:", OUT, "(the last cell copies the small files to Google Drive)")', 1),
        DIRECT_RULE,
    ] + DATASET_RULES,
    "french": [
        ("**Kaggle:** enable GPU (T4 recommended for matching the reference precision) and Internet,\nthen Run All.",
         "**Colab:** Runtime -> Change runtime type -> T4 GPU (the GPU every run of this study uses, for matching the reference\n"
         "precision), then Runtime -> Run all.", 1),
        ("depend on Hugging Face and Kaggle;", "depend on Hugging Face and Colab;", 1),
        ("**Reuse/resume:** to avoid downloading the same audio twice, save the first Kaggle version,\n"
         "attach its Output to the other notebook, and set `PREPARED_DATA_DIR` to its `mls_french`\nfolder.",
         "**Reuse/resume:** the audio stays in `mls_french/` under `/content/working` until the runtime ends;\n"
         "to reuse it later, copy that folder to Google Drive and set `PREPARED_DATA_DIR` to the copy.", 1),
        ("reject differing method/config/data/trial fingerprints. Kaggle persistence requires\n"
         "**Save Version -> Save & Run All**, then download Output.",
         "reject differing method/config/data/trial fingerprints. Colab does not keep `/content`:\n"
         "the last cell copies the results to Google Drive.", 1),
        ("# Optional: attach the first run's output and point to its mls_french directory.",
         "# Optional: point to a copy of an earlier run's mls_french directory (for example on Google Drive).", 1),
        ("# optional attached checkpoint to resume/evaluate THIS run", "# optional saved checkpoint to resume/evaluate THIS run", 1),
        ('raise RuntimeError("Kaggle Settings -> Accelerator -> GPU, and enable Internet.")',
         'raise RuntimeError("Colab: Runtime -> Change runtime type -> T4 GPU, then run again from the top.")', 1),
        ('raise OSError("Less than 512 MiB free; attach prepared data or free notebook disk space")',
         'raise OSError("Less than 512 MiB free; set PREPARED_DATA_DIR or free disk space")', 1),
        ('raise ValueError("Attached French preparation is incomplete; finish the downloading notebook first")',
         'raise ValueError("The prepared French data in PREPARED_DATA_DIR is incomplete; finish downloading it first")', 1),
        ('"To avoid downloading again, attach the notebook\'s saved output and set PREPARED_DATA_DIR "\n        "to its mls_french directory.',
         '"To avoid downloading again, copy the runtime\'s mls_french folder to Google Drive and set PREPARED_DATA_DIR "\n        "to the copy.', 1),
        ('print("Kaggle: Save Version -> Save & Run All -> download saved Output.")',
         'print("Colab: the next cell copies the results to Google Drive and downloads the results file.")', 1),
    ],
}
RULES["maskmin"] = RULES["mixed"]

HOWTO_MARK = "## How to run it"


def howto(stage):
    return (f"{HOWTO_MARK} (Google Colab)\n\n1. Do not edit anything.\n"
            "2. **Runtime -> Change runtime type -> T4 GPU**, then **Runtime -> Run all**, and keep this tab open.\n"
            "3. The first code cell mounts Google Drive (a pop-up asks you to sign in) and downloads LibriSpeech train-clean-100 "
            "from OpenSLR (6.4 GB, about 15 minutes).\n"
            f"4. The fingerprints must be {FP_EN}.\n"
            f"5. The last cell copies the results to Google Drive and downloads `results_<run name>.json`: put it in "
            f"`Implementation/results/stage{stage}/`.\n")


# ------------------------------------------------------------------------------------------------------------ one notebook
def convert(nb, e):
    nb = copy.deepcopy(nb)
    cells = nb["cells"]
    for old, new, want in RULES[e["rule"]]:
        got = sum(_src(c).count(old) for c in cells)
        assert got == want, f"{e['src'].name}: expected {want} x {old[:70]!r}, found {got}"
        for c in cells:
            if old in _src(c):
                _set(c, _src(c).replace(old, new))
    for c in cells:                                   # the folders (specific text rules above ran first)
        s = _src(c).replace("/kaggle/input/YOUR-SAVED-OUTPUT/", WORK_DIR + "/").replace("/kaggle/input", IN_DIR).replace("/kaggle/working", WORK_DIR)
        _set(c, s)
    # banner: keep the "what it is" lines, drop the Kaggle instructions, add the Colab ones
    lines = _src(cells[0]).splitlines()
    k = 0
    while k < len(lines) and (lines[k].startswith(">") or not lines[k].strip()):
        k += 1
    head, rest = lines[:k], lines[k:]
    kaggle_words = ("> Kaggle,", "Save Version", "Do not edit anything. GPU", "> Download **`results_", "Expect about")
    keep = [ln for ln in head if ln.startswith(">") and not any(w in ln for w in kaggle_words)]
    assert keep and ", preset for " in keep[0], e["src"].name
    keep[0] = keep[0].replace(", preset for ", ", Google Colab copy, preset for ", 1)
    banner_text = "\n".join(head)
    rn = re.search(r"results_[A-Za-z0-9_.]+?\.json", banner_text).group(0)
    hours = re.search(r"[Aa]bout (\d+) h", banner_text).group(1)
    sub = "french/" if e["french"] else ""
    keep += [
        "> **Runtime -> Change runtime type -> T4 GPU.** Then **Runtime -> Run all**, and keep this tab open. Do not edit anything.",
        f"> About {hours} h on a T4 (an estimate)" + ("" if e["french"] else ", after a 15-minute LibriSpeech download")
        + f". `{rn}` is copied to Google Drive (`MyDrive/vam_stage{e['stage']}/`) and downloaded at the end.",
        f"> Put the downloaded file in `Implementation/results/stage{e['stage']}/{sub}` (keep the `.json` name).",
        f"> Check the log: fingerprints {FP_FR if e['french'] else FP_EN}.",
    ]
    text0 = "\n".join(keep) + "\n\n" + "\n".join(rest)
    if e["rule"] in ("mixed", "maskmin"):             # the numbered "how to run it" list of the team master notebook
        i = text0.index(HOWTO_MARK)
        text0 = text0[:i] + howto(e["stage"])
    _set(cells[0], text0)
    src_expr = "str(OUT)" if e["rule"].startswith("direct") else "CKPT_DIR"
    cells.insert(1, code_cell(SETUP_FR if e["french"] else SETUP_EN))
    cells.append(code_cell(finish_cell(e["stage"], src_expr)))
    return nb


def entries():
    out = []
    for rid, person, kind, o, what, hours in b7.RUNS:
        src = b7.OUT / person / b7.file_name(rid, kind, o)
        rule = ("direct_eval" if o["MODE"] == "eval" else "direct_train") if kind == "direct" else kind
        out.append(dict(stage=7, rid=rid, person=person, kind=kind, rule=rule, french=kind == "french", src=src,
                        dst=OUT / "stage7" / person / ("colab_" + src.name), what=what, hours=hours,
                        result=f"results_{b7.run_name(kind, o)}.json"))
    for rid, person, tag, mode, hours in b8.RUNS:
        src = b8.OUT / person / b8.file_name(rid, tag, mode)
        enc = b8.ENCODERS[tag][1]
        out.append(dict(stage=8, rid=rid, person=person, kind="french", rule="french", french=True, src=src,
                        dst=OUT / "stage8" / person / ("colab_" + src.name), hours=hours,
                        what=f"{enc}, French, " + ("EVAL mode (the repair)" if mode == "eval" else "TRAIN mode (mismatched)"),
                        result=f"results_{b8.run_name(tag, mode)}.json"))
    return out


def readme(es):
    rows7 = [e for e in es if e["stage"] == 7]
    rows8 = [e for e in es if e["stage"] == 8]

    def table(rows):
        return ["| run | person | notebook | what it is | data | time (T4, estimate) | result file |", "|---|---|---|---|---|---|---|"] + [
            f"| {e['rid']} | {PEOPLE[e['person']]} | `{e['dst'].relative_to(OUT).as_posix()}` | {e['what']} | "
            f"{'downloads Multilingual LibriSpeech itself' if e['french'] else 'downloads LibriSpeech train-clean-100 (6.4 GB)'} | "
            f"about {e['hours']} h | `results/stage{e['stage']}/{'french/' if e['french'] else ''}{e['result']}` |" for e in rows]
    return "\n".join([
        "# Google Colab versions of Stage 7 and Stage 8", "",
        "Generated by `scripts/build/build_colab_notebooks.py` from the Kaggle notebooks in `notebooks/stage7` and `notebooks/stage8`. "
        "Do not edit them by hand. **The Kaggle notebooks stay the reference**; these are the same experiments for people who use Google Colab.", "",
        "## What is different from the Kaggle notebook (and nothing else)", "",
        "- the two folders: `/kaggle/input` becomes `/content/librispeech`, `/kaggle/working` becomes `/content/working`;",
        "- the banner and the sentences that tell a Kaggle user what to click;",
        "- a **setup cell** after the banner: it mounts Google Drive, checks the GPU, and (English runs) downloads LibriSpeech "
        "`train-clean-100` from OpenSLR, or (French runs) checks the free disk space;",
        "- a **finish cell** at the end: it copies the small output files to `MyDrive/vam_stage7/<run>` or `MyDrive/vam_stage8/<run>` "
        "and downloads `results_<run name>.json`.", "",
        "Every model, training and evaluation cell is the Kaggle cell, byte for byte (`tests/smoke_test_colab.py` checks it). "
        "So the recipe, the run names and the fingerprints are the same, and each notebook still stops if the fingerprints differ.", "",
        "## How to run one", "",
        "1. Go to <https://colab.research.google.com>, **File -> Upload notebook**, choose the `.ipynb`.",
        "2. **Runtime -> Change runtime type -> T4 GPU.**",
        "3. **Runtime -> Run all**. A pop-up asks you to sign in to Google Drive. Keep the tab open until the last cell has downloaded "
        "`results_<run name>.json`.",
        "4. Put the `.json` in `Implementation/results/stage7/` (French in `.../french/`) or `Implementation/results/stage8/french/`, "
        "keep its name, and run `python scripts/aggregate_stage7.py` or `python scripts/aggregate_stage8.py`.", "",
        "**A T4 is required.** Every run of this study is a Tesla T4 run (fp32 on a T4, bf16 on newer GPUs). The setup cell stops on any "
        "other GPU unless you set `ALLOW_OTHER_GPU = True`, and then the numbers are not comparable with the other runs.", "",
        "Priority and decision rules are the same as in `notebooks/stage7/README.md` and `notebooks/stage8/README.md` "
        "(run 6 first for Stage 7; HuBERT and wav2vec 2.0 before WavLM-Large for Stage 8). "
        "**Commit `scripts/aggregate_stage7.py` and `scripts/aggregate_stage8.py` before any run.**", "",
        "## Stage 7", "", *table(rows7), "", "## Stage 8", "", *table(rows8), "",
        "## Limits", "",
        "- These notebooks were generated and checked on a CPU (`tests/smoke_test_colab.py`): they parse, differ from the Kaggle "
        "notebooks only where listed above, and the finish cell was run against stand-in files. **No run on a live Colab runtime has "
        "been done yet.** Try the shortest one first (a French run, about 1 hour) before committing the others.",
        "- Free Colab ends a session after a period of inactivity or when its usage limit is reached, and gives no guarantee about the "
        "GPU. A run of about 2 or 3 hours (the English runs, and WavLM-Large in Stage 8) may not finish on a free runtime. "
        "A run that is cut off starts again from the top: `/content` does not survive.",
        "- Do not upgrade `transformers`: every notebook pins `transformers==4.46.3`.", ""])


def main():
    es = entries()
    for e in es:
        assert e["src"].exists(), f"build the Kaggle notebook first: {e['src']}"
        nb = convert(json.loads(e["src"].read_text(encoding="utf-8")), e)
        e["dst"].parent.mkdir(parents=True, exist_ok=True)
        e["dst"].write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
        print("wrote", e["dst"].relative_to(ROOT))
    (OUT / "README.md").write_text(readme(es), encoding="utf-8")
    print("wrote", (OUT / "README.md").relative_to(ROOT))


if __name__ == "__main__":
    main()
