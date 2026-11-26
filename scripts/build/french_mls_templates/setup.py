import gc
import hashlib
import io
import itertools
import json
import math
import os
import random
import shutil
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "120")

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast
from scipy.signal import resample_poly
from huggingface_hub import HfApi, HfFileSystem
import pyarrow.parquet as pq

def reseed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

reseed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE != "cuda":
    raise RuntimeError("Kaggle Settings -> Accelerator -> GPU, and enable Internet.")
# Same policy as the reference: BF16 if supported, FP32 on a T4; never FP16.
AMP = torch.cuda.is_bf16_supported()
AMP_DTYPE = torch.bfloat16
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
Path(CKPT_DIR).mkdir(parents=True, exist_ok=True)
print("GPU", torch.cuda.get_device_name(0), "torch", torch.__version__,
      "precision", "bf16" if AMP else "fp32")

def atomic_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)

def atomic_save(value, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)

def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

def tuple_rng(value):
    return tuple(tuple_rng(v) for v in value) if isinstance(value, (list, tuple)) else value
