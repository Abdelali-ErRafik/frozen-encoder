"""Stage 5 on Google Colab: a Colab copy of each Kaggle preset (A, B, C, D).

The Kaggle notebooks read the data from /kaggle/input and write to /kaggle/working. A Colab copy changes ONLY:
  * the two folders (/kaggle/input -> /content/librispeech, /kaggle/working -> /content/working)
  * one new setup cell at the top (mount Drive, download LibriSpeech train-clean-100 from OpenSLR)
  * one new cell at the end (copy the result to Drive and download it)
  * the banner text
Every model, training and evaluation cell is byte-for-byte the same as the Kaggle preset, so the recipe, the
split fingerprint (5d7e7a109892) and the trial fingerprint (d3cf7dfe856e) are the same. The fingerprints hash
paths relative to the data root, so the new location does not change them.

    python scripts/build/build_stage5_colab.py      (from the Implementation folder)
"""
import copy
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_stage5_notebooks as b5  # noqa: E402

ROOT = b5.ROOT
IN_DIR, WORK_DIR = "/content/librispeech", "/content/working"
URL = "https://www.openslr.org/resources/12/train-clean-100.tar.gz"

SETUP = f'''# ===== COLAB ONLY: run this cell first (it is replaced by Kaggle's attached dataset on Kaggle) =====
import os, pathlib, subprocess
from google.colab import drive

drive.mount('/content/drive')                       # a pop-up asks you to sign in; results are copied here at the end
os.makedirs('{WORK_DIR}', exist_ok=True)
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
import torch
assert torch.cuda.is_available(), "no GPU: Runtime -> Change runtime type -> T4 GPU, then run again from the top"
print("GPU:", torch.cuda.get_device_name(0))
'''

FINISH = f'''# ===== COLAB ONLY: save the result =====
import glob, shutil
from google.colab import files

dest = '/content/drive/MyDrive/vam_stage5'
os.makedirs(dest, exist_ok=True)
for f in glob.glob(f'{WORK_DIR}/*_{{RUN_NAME}}.*'):
    if not f.endswith('.pt'):                       # the checkpoint is 400 MB: leave it
        shutil.copy(f, dest)
print("copied to Google Drive:", dest, sorted(os.listdir(dest)))
files.download(f'{WORK_DIR}/results_{{RUN_NAME}}.json')
'''


def code_cell(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": src.splitlines(keepends=True)}


def colab_name(o):
    return "colab_" + b5.file_name(o)


def make(kaggle_nb, run, person, opts, what, hours):
    nb = copy.deepcopy(kaggle_nb)
    rn = b5.run_name(opts)
    cells = nb["cells"]
    for c in cells:
        if c["cell_type"] == "code":
            s = "".join(c["source"])
            s = s.replace("/kaggle/input", IN_DIR).replace("/kaggle/working", WORK_DIR)
            c["source"] = s.splitlines(keepends=True)
    # banner: replace the Kaggle instructions (the leading '>' lines) with the Colab ones
    lines = "".join(cells[0]["source"]).splitlines()
    k = 0
    while k < len(lines) and (lines[k].startswith(">") or not lines[k].strip()):
        k += 1
    banner = [
        f"> **Stage 5, run {run}, Google Colab copy, preset for {b5.PEOPLE[person]}:** {what}",
        f"> Settings: archive **{'on' if opts['USE_ARCHIVE'] else 'off'}**, WavLM "
        f"**{'eval' if opts['WAVLM_EVAL'] else 'train'} mode** while training, seed **{opts['TRAIN_SEED']}**.",
        "> Do not edit anything. **Runtime -> Change runtime type -> T4 GPU.** Then **Runtime -> Run all**, and keep this tab open.",
        f"> About {hours} hours after a 15-minute download. The result `results_{rn}.json` is copied to Google Drive "
        "(`MyDrive/vam_stage5`) and downloaded at the end.",
        "> Check the log: fingerprints `5d7e7a109892` and `d3cf7dfe856e`"
        + (", and the line `TEAM: WavLM stays in eval mode while training`." if opts["WAVLM_EVAL"] else "."),
        "",
    ]
    cells[0]["source"] = ("\n".join(banner) + "\n" + "\n".join(lines[k:])).splitlines(keepends=True)
    cells.insert(1, code_cell(SETUP))
    cells.append(code_cell(FINISH))
    return nb


def main():
    for run, person, opts, what, hours in b5.ASSIGNMENTS:
        src = b5.OUT / person / b5.file_name(opts)
        kaggle_nb = json.loads(src.read_text(encoding="utf-8"))
        out = b5.OUT / person / colab_name(opts)
        out.write_text(json.dumps(make(kaggle_nb, run, person, opts, what, hours), indent=1, ensure_ascii=False),
                       encoding="utf-8")
        print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
