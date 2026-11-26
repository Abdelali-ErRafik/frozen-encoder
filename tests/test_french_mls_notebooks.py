"""Offline French notebook checks (CPU Torch; optional Arrow/SoundFile/SciPy).

    python Implementation/tests/test_french_mls_notebooks.py
"""
import ast
from collections import defaultdict
import contextlib
import hashlib
import importlib.util
import io
import itertools
import json
import math
from pathlib import Path
import random
import runpy
import shutil
import tempfile
import time
import types
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "scripts/build/build_french_mls_notebooks.py"
TEMPLATES = BUILD.with_name("french_mls_templates")
OUTPUT = ROOT / "notebooks/runs/mohamed/contribution"
BUILDER = runpy.run_path(str(BUILD))
MODEL_SOURCE = BUILDER["reference_model_source"]()
HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_AUDIO = all(importlib.util.find_spec(m) is not None for m in ("pyarrow", "soundfile", "scipy", "sklearn"))
if HAS_TORCH:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    torch.set_num_threads(2)
if HAS_AUDIO:
    import pyarrow as pa
    import pyarrow.parquet as pq
    import soundfile as sf
    from scipy.signal import resample_poly


def definitions(source):
    tree = ast.parse(source)
    tree.body = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
                 or isinstance(node, ast.Assign) and any(isinstance(n, ast.Name) and n.id == "SELECTION_CONFIG"
                                                         for n in node.targets)]
    return compile(tree, "definitions", "exec")


def scope(directory, archive=True):
    s = dict(np=np, random=random, math=math, Path=Path, defaultdict=defaultdict,
             itertools=itertools, hashlib=hashlib, json=json, io=io, os=__import__("os"),
             shutil=shutil, time=time, gc=__import__("gc"))
    if HAS_TORCH:
        s.update(torch=torch, nn=nn, F=F, autocast=torch.amp.autocast,
                 DEVICE="cpu", AMP=False, AMP_DTYPE=torch.bfloat16)
    if HAS_AUDIO:
        s.update(pq=pq, sf=sf, resample_poly=resample_poly)
    with contextlib.redirect_stdout(io.StringIO()):
        exec((TEMPLATES/"config.py").read_text().replace("__USE_ARCHIVE__", repr(archive)), s)
    s["CKPT_DIR"] = str(directory)
    exec(definitions((TEMPLATES/"setup.py").read_text()), s)
    exec(definitions((TEMPLATES/"data.py").read_text()), s)
    return s


class StructureChecks(unittest.TestCase):
    def test_direct_baseline_reuses_data_and_omits_all_tvamsp_definitions(self):
        direct_path = OUTPUT/"french_train1s_wavlm_ecapa.ipynb"
        before = direct_path.read_bytes()
        with contextlib.redirect_stdout(io.StringIO()):
            BUILDER["build"]()
        self.assertEqual(before, direct_path.read_bytes())
        direct = json.loads(direct_path.read_text())
        previous = json.loads((OUTPUT/"french_train1s_novam.ipynb").read_text())
        code = ["".join(c["source"]) for c in direct["cells"] if c["cell_type"] == "code"]
        definitions_found = {}
        for source in code:
            source = "\n".join("" if line.startswith("!") else line for line in source.splitlines())
            for node in ast.parse(source).body:
                if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                    definitions_found[node.name] = ast.dump(node)
        self.assertIn("WavLMECAPA", definitions_found)
        for name in ("VectorArchiveMapping", "TVAMSP", "VAMECAPA"):
            self.assertNotIn(name, definitions_found)
        reference = {n.name: ast.dump(n) for n in ast.parse(MODEL_SOURCE).body
                     if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
        for name in ("WavLMFrontend", "ECAPA_TDNN", "AttentiveStatsPooling", "SERes2Block", "AAMSoftmax",
                     "compute_eer", "compute_min_dcf"):
            self.assertEqual(definitions_found[name], reference[name])
        for source in (TEMPLATES/"data.py").read_text(), (TEMPLATES/"protocol.py").read_text():
            self.assertIn(source.strip("\n"), [s.strip("\n") for s in code])
        prior_config = {}
        direct_config = {}
        with contextlib.redirect_stdout(io.StringIO()):
            exec("".join(previous["cells"][2]["source"]), prior_config)
            exec("".join(direct["cells"][2]["source"]), direct_config)
        for key, value in prior_config["CONFIG"].items():
            self.assertEqual(direct_config["CONFIG"][key], value)
        self.assertFalse(direct_config["CONFIG"]["use_tvamsp"])
        self.assertEqual(direct_config["RUN_NAME"], "mls_french_train1s_wavlm_ecapa")
        for entry in direct["cells"]:
            if entry["cell_type"] == "code":
                self.assertIsNone(entry["execution_count"])
                self.assertEqual(entry["outputs"], [])

    def test_clean_reproducible_generation_and_exact_architecture(self):
        paths = [OUTPUT/f"french_train1s_{name}.ipynb" for name in ("vam", "novam")]
        before = [p.read_bytes() for p in paths]
        with contextlib.redirect_stdout(io.StringIO()):
            BUILDER["build"]()
        expected = {node.name: ast.dump(node) for node in ast.parse(MODEL_SOURCE).body
                    if isinstance(node, (ast.ClassDef, ast.FunctionDef))}
        for path, previous in zip(paths, before):
            self.assertEqual(previous, path.read_bytes())
            notebook = json.loads(path.read_text())
            found = {}
            for entry in notebook["cells"]:
                if entry["cell_type"] != "code":
                    continue
                self.assertEqual(entry["outputs"], [])
                self.assertIsNone(entry["execution_count"])
                source = "\n".join("" if line.startswith("!") else line for line in "".join(entry["source"]).splitlines())
                tree = ast.parse(source)
                for node in tree.body:
                    if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                        found[node.name] = ast.dump(node)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                        self.assertNotIn(node.func.id, {"exec", "eval"})
            for name, definition in expected.items():
                self.assertEqual(found[name], definition, name)

    def test_only_archive_flag_differs_between_code_cells(self):
        notebooks = [json.loads((OUTPUT/f"french_train1s_{name}.ipynb").read_text()) for name in ("vam", "novam")]
        source = ["\n".join("".join(c["source"]) for c in n["cells"] if c["cell_type"] == "code") for n in notebooks]
        self.assertEqual(source[0].replace("USE_ARCHIVE = True", "USE_ARCHIVE = False"), source[1])
        with tempfile.TemporaryDirectory() as directory:
            s = scope(directory)
        for key, value in dict(EPOCHS=12, SEED=1234, TRAIN_SECONDS=1., BATCH_SIZE=16,
                               PEAK_LR=2e-4, WEIGHT_DECAY=1e-5, WARMUP=300,
                               TEST_SECONDS=(1, 2, 3), N_TRIALS=8000, GATE=False).items():
            self.assertEqual(s[key], value)

    def test_selection_order_and_pair_rng_survive_json(self):
        with tempfile.TemporaryDirectory() as directory:
            s = scope(directory)
            candidates = {str(i): [dict(speaker=str(i), id=f"{i}_1_{j:06d}", chapter="1", duration=4.,
                                      shard="train.parquet", group=j//5, row=j%5) for j in range(12)]
                          for i in range(20)}
            totals = {k: len(v) for k, v in candidates.items()}
            first = s["select_manifest"](candidates, totals)
            reverse = s["select_manifest"](dict(reversed(list(candidates.items()))), totals)
            self.assertEqual(first, reverse)
            restored = json.loads(json.dumps(first))
            rng = random.Random()
            rng.setstate(s["tuple_rng"](restored["pair_rng_state"]))
            expected = random.Random(1234)
            items = sorted(candidates)
            expected.shuffle(items)
            self.assertEqual(rng.random(), expected.random())
            self.assertTrue(set(first["train_speakers"]).isdisjoint(first["test_speakers"]))


@unittest.skipUnless(HAS_TORCH, "CPU Torch required")
class ModelChecks(unittest.TestCase):
    def test_direct_ecapa_forward_backward_without_intermediate_modules(self):
        s = dict(torch=torch, nn=nn, F=F, math=math)
        notebook = json.loads((OUTPUT/"french_train1s_wavlm_ecapa.ipynb").read_text())
        for entry in notebook["cells"]:
            if entry["cell_type"] != "code":
                continue
            source = "\n".join("" if line.startswith("!") else line for line in "".join(entry["source"]).splitlines())
            tree = ast.parse(source)
            tree.body = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))]
            exec(compile(tree, "direct_model", "exec"), s)
        class FakeFrontend(nn.Module):
            def __init__(self, name=None):
                super().__init__()
                self.out_dim = 768
                self.layer_weights = nn.Parameter(torch.ones(1))
            def forward(self, wav):
                signal = F.adaptive_avg_pool1d(wav[:, None], 25).transpose(1, 2)
                return signal * torch.linspace(.5, 1.5, 768)[None, None] * self.layer_weights
        s["WavLMFrontend"] = FakeFrontend
        model = s["WavLMECAPA"]()
        self.assertEqual(set(dict(model.named_children())), {"frontend", "encoder"})
        self.assertFalse(hasattr(model, "tvamsp"))
        self.assertFalse(any(name.startswith("tvamsp.") for name in model.state_dict()))
        self.assertEqual(model.encoder.conv1.in_channels, 768)
        self.assertEqual(model.encoder.conv1.out_channels, 512)
        for samples in (16000, 32000, 48000):
            model.eval()
            with torch.no_grad():
                output = model(torch.randn(2, samples))
            self.assertEqual(output.shape, (2, 192))
            self.assertTrue(torch.isfinite(output).all())
        classifier = s["AAMSoftmax"](192, 4)
        model.train()
        loss, _ = classifier(model(torch.randn(2, 16000)), torch.tensor([0, 1]))
        loss.backward()
        self.assertGreater(float(model.encoder.fc.weight.grad.abs().sum()), 0)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_full_reference_heads_forward_backward_and_archive_ablation(self):
        s = dict(torch=torch, nn=nn, F=F, math=math)
        exec(MODEL_SOURCE, s)
        class FakeFrontend(nn.Module):
            def __init__(self, name=None):
                super().__init__()
                self.out_dim = 768
                self.layer_weights = nn.Parameter(torch.ones(1))
            def forward(self, wav):
                signal = F.adaptive_avg_pool1d(wav[:, None], 25).transpose(1, 2)
                return signal * torch.linspace(.5, 1.5, 768)[None, None] * self.layer_weights
        s["WavLMFrontend"] = FakeFrontend
        for archive in (True, False):
            model = s["VAMECAPA"](use_archive=archive)
            classifier = s["AAMSoftmax"](192, 4)
            self.assertEqual(model.tvamsp.transformer.linear1.out_features, 1536)
            self.assertEqual(model.encoder.fc.out_features, 192)
            self.assertEqual(model.encoder.conv1.out_channels, 512)
            self.assertEqual(model.tvamsp.vam is not None, archive)
            for samples in (16000, 32000, 48000):
                model.eval()
                with torch.no_grad():
                    output = model(torch.randn(2, samples))
                self.assertEqual(output.shape, (2, 192))
                self.assertTrue(torch.isfinite(output).all())
            model.train()
            loss, _ = classifier(model(torch.randn(2, 16000)), torch.tensor([0, 1]))
            loss.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
            if archive:
                self.assertEqual(model.tvamsp.vam.library.shape, (4, 149, 768))
                self.assertGreater(float(model.tvamsp.vam.library.grad.abs().sum()), 0)
            else:
                self.assertFalse(any("tvamsp.vam." in k for k in model.state_dict()))


@unittest.skipUnless(HAS_TORCH and HAS_AUDIO, "Torch, Arrow, SoundFile, SciPy, sklearn required")
class DataAndTrainingChecks(unittest.TestCase):
    def test_real_parquet_metadata_selected_audio_resampling_and_reuse(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            s = scope(directory)
            s.update(MAX_PER_SPK=6, POOL_PER_SPK=4, N_TRIALS=16)
            exec(definitions((TEMPLATES/"data.py").read_text()), s)
            buffer = io.BytesIO()
            wav = np.sin(2*np.pi*240*np.arange(48000*3)/48000).astype("float32")*.2
            # Exercise actual Opus decoding if supported by the installed wheel.
            opus = "OPUS" in sf.available_subtypes("OGG")
            sf.write(buffer, wav, 48000, format="OGG" if opus else "WAV", subtype="OPUS" if opus else "FLOAT")
            rows = [dict(speaker_id=str(i), id=f"{i}_1_{j:06d}", chapter_id="1", audio_duration=3.,
                         audio=dict(bytes=buffer.getvalue(), path="sample.opus"))
                    for i in range(10) for j in range(6)]
            random.Random(99).shuffle(rows)
            source = directory/"source"
            source.mkdir()
            shards = ["train-0.parquet", "train-1.parquet"]
            for index, name in enumerate(shards):
                pq.write_table(pa.Table.from_pylist(rows[index::2]), source/name, row_group_size=7)
            s["open_parquet"] = lambda fs, shard: open(source/shard, "rb")
            with contextlib.redirect_stdout(io.StringIO()):
                candidates, totals = s["scan_metadata"](None, shards, directory/"metadata")
                reversed_candidates, _ = s["scan_metadata"](None, shards[::-1], directory/"metadata")
                self.assertEqual(candidates, reversed_candidates)
                manifest = s["select_manifest"](candidates, totals)
                prepared = directory/"prepared"
                prepared.mkdir()
                manifest = s["materialize_audio"](None, manifest, prepared)
                self.assertTrue(all(s["valid_cached_audio"](prepared, r) for r in manifest["records"]))
                first = json.dumps(manifest, sort_keys=True)
                s["materialize_audio"](None, manifest, prepared)
                self.assertEqual(first, json.dumps(manifest, sort_keys=True))
                s["PREPARED_DATA_DIR"] = str(prepared)
                exec((TEMPLATES/"data.py").read_text(), s)
                exec((TEMPLATES/"protocol.py").read_text(), s)
            self.assertEqual(len(s["trials"]), 16)
            self.assertEqual(sum(y for _, _, y in s["trials"]), 8)
            path = s["train_items"][0][0]
            self.assertEqual(sf.info(path).samplerate, 16000)
            self.assertEqual(s["crop_audio"](path, 2).shape, (32000,))
            self.assertEqual(s["crop_audio"](path, 4).shape, (64000,))
            ds = s["train_ds"]
            ds.epoch = 7
            self.assertTrue(torch.equal(ds[0][0], ds[0][0]))
            self.assertEqual(s["crop_audio"](path, 1).shape, (16000,))
            with open(path, "ab") as handle:
                handle.write(b"tampered")
            record = next(r for r in manifest["records"] if str(prepared/r["path"]) == path)
            with self.assertRaisesRegex(ValueError, "checksum"):
                s["valid_cached_audio"](prepared, record)

    def test_metrics_have_correct_scale_and_direction(self):
        s = {}
        exec(MODEL_SOURCE, s)
        labels = [0, 0, 1, 1]
        self.assertEqual(s["compute_eer"]([-.9, -.8, .8, .9], labels)[0], 0)
        self.assertEqual(s["compute_min_dcf"]([-.9, -.8, .8, .9], labels), 0)
        self.assertEqual(s["compute_eer"]([0, 0, 0, 0], labels)[0], .5)
        self.assertEqual(s["compute_min_dcf"]([0, 0, 0, 0], labels), 1)

    def test_interrupted_training_resume_matches_uninterrupted_and_evaluation(self):
        class TinyModel(nn.Module):
            def __init__(self, use_archive=True, **kwargs):
                super().__init__()
                self.input = nn.Linear(2, 192)
                self.dropout = nn.Dropout(.1)
                self.tvamsp = nn.Module()
                self.tvamsp.vam = nn.Linear(192, 192) if use_archive else None
                self.tvamsp.gate_net = None
            def forward(self, wav):
                stats = torch.stack([wav.mean(-1), wav.std(-1, unbiased=False)], -1)
                z = self.dropout(self.input(stats))
                return z + self.tvamsp.vam(z) if self.tvamsp.vam is not None else z
        class Interrupted(Exception):
            pass
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            cases = []
            for name in ("full", "resume"):
                target = directory/name
                target.mkdir()
                s = scope(target)
                exec(MODEL_SOURCE, s)
                s["VAMECAPA"] = TinyModel
                s.update(EPOCHS=2, BATCH_SIZE=2, NUM_WORKERS=0, WARMUP=2,
                         train_spk=["0", "1"], test_spk=["2", "3"],
                         CONFIG={"test": True, "epochs": 2}, SPLIT_HASH="split", DATA_HASH="data",
                         TRAIN_HASH="train", TRIALS_HASH="trials", DATA_DIR=target)
                for i in range(6):
                    wav = np.sin(np.arange(16000)*(.01+i*.001)).astype("float32")*.2
                    sf.write(target/f"{i}.flac", wav, 16000)
                s["relative_path"] = lambda p, root=target: str(Path(p).relative_to(root))
                s["train_items"] = [(str(target/f"{i}.flac"), i//3) for i in range(6)]
                tree = ast.parse((TEMPLATES/"protocol.py").read_text())
                tree.body = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))]
                exec(compile(tree, "dataset", "exec"), s)
                s["train_ds"] = s["SpeakerDataset"](s["train_items"])
                source = (TEMPLATES/"training.py").read_text()
                save = s["atomic_save"]
                if name == "resume":
                    def interrupt_after_save(value, path):
                        save(value, path)
                        raise Interrupted()
                    s["atomic_save"] = interrupt_after_save
                    with self.assertRaises(Interrupted), contextlib.redirect_stdout(io.StringIO()):
                        exec(source, s)
                    s["atomic_save"] = save
                with contextlib.redirect_stdout(io.StringIO()):
                    exec(source, s)
                self.assertEqual(len(s["history"]), 2)
                self.assertEqual(s["global_step"], 6)
                self.assertTrue(s["checkpoint"].is_file())
                cases.append(s)
            for key, value in cases[0]["model"].state_dict().items():
                self.assertTrue(torch.equal(value, cases[1]["model"].state_dict()[key]), key)
            s = cases[1]
            s["EVALUATION_ONLY"] = True
            with contextlib.redirect_stdout(io.StringIO()):
                exec(source, s)
            self.assertEqual(len(s["history"]), 2)
            s["trials"] = [(s["train_items"][0][0], s["train_items"][1][0], 1),
                           (s["train_items"][0][0], s["train_items"][3][0], 0)]
            s["manifest"] = dict(records=[dict(path=f"{i}.flac", frames=16000) for i in range(6)])
            # Execute the actual score/JSON loop; plotting is a separate presentation layer.
            evaluation = (TEMPLATES/"evaluation.py").read_text().split("import matplotlib.pyplot as plt")[0]
            with mock.patch.object(torch.cuda, "get_device_name", return_value="CPU test"), contextlib.redirect_stdout(io.StringIO()):
                exec(evaluation, s)
            result = json.loads(s["result_path"].read_text())
            self.assertEqual(set(result["eer"]), {"1", "2", "3"})
            self.assertEqual(result["labels"], [1, 0])
            self.assertEqual(result["trials_hash"], "trials")
            self.assertEqual(result["eer"]["3"]["trials_with_padding"], 2)
            s["DATA_HASH"] = "wrong-audio"
            with self.assertRaisesRegex(ValueError, "data_hash"), contextlib.redirect_stdout(io.StringIO()):
                exec(source, s)


if __name__ == "__main__":
    unittest.main(verbosity=2)
