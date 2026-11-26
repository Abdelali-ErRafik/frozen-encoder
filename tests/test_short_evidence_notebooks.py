"""Offline checks; use a Python environment with CPU PyTorch for numerical tests.

    python Implementation/tests/test_short_evidence_notebooks.py

No pretrained model download or GPU run is performed by this test suite.
"""
import ast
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
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = ROOT / "scripts/build/short_evidence_templates"
OUTPUT = ROOT / "notebooks/runs/mohamed/ideas"
REFERENCE = ROOT / "notebooks/stage4/mohamed/contribution_mohamed.ipynb"
HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from torch import nn
    import torch.nn.functional as F
    torch.set_num_threads(2)


def text(cell):
    return "".join(cell["source"])


class NotebookChecks(unittest.TestCase):
    def test_reproducible_generation_and_clean_code(self):
        paths = sorted(OUTPUT.glob("*.ipynb"))
        self.assertEqual(len(paths), 4)
        before = {path: path.read_bytes() for path in paths}
        with contextlib.redirect_stdout(io.StringIO()):
            runpy.run_path(str(ROOT / "scripts/build/build_short_evidence_notebooks.py"), run_name="__main__")
        for path in paths:
            self.assertEqual(before[path], path.read_bytes())
            notebook = json.loads(path.read_text())
            for index, cell in enumerate(notebook["cells"]):
                if cell["cell_type"] != "code":
                    continue
                self.assertIsNone(cell["execution_count"])
                self.assertEqual(cell["outputs"], [])
                source = "\n".join("" if line.startswith(("!", "%")) else line for line in text(cell).splitlines())
                tree = ast.parse(source, filename=f"{path}:{index}")
                for node in ast.walk(tree):
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                        self.assertNotIn(node.func.id, {"exec", "eval"})

    def test_reference_cells_and_protocol_are_identical(self):
        reference = json.loads(REFERENCE.read_text())
        required = [text(reference["cells"][i]) for i in (6, 7, 8, 10, 12, 13, 14, 15, 16, 17, 18, 20)]
        for path in OUTPUT.glob("0[123]_*.ipynb"):
            cells = [text(c) for c in json.loads(path.read_text())["cells"]]
            for source in required:
                self.assertIn(source, cells, f"{path}: reference cell changed")
            config = next(c for c in cells if c.startswith("# The baseline recipe"))
            scope = {}
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile(config, str(path), "exec"), scope)
            for key, value in {"SEED": 1234, "EPOCHS": 12, "MICRO_BATCH": 4,
                               "ACCUM_STEPS": 4, "PEAK_LR": 2e-4, "WARMUP": 300,
                               "TRAIN_SECONDS": (1, 2, 3, 4, 5, 6), "N_TRIALS": 8000,
                               "PROTECT_FROM_SECONDS": 3.0, "P_TARGET": 0.05}.items():
                self.assertEqual(scope[key], value)
            self.assertIsNone(scope["BASELINE_CHECKPOINT"])
            self.assertIn('BASELINE_FILE_HASH', "\n".join(cells))


@unittest.skipUnless(HAS_TORCH, "CPU PyTorch is required")
class NumericalChecks(unittest.TestCase):
    def scope(self, method):
        scope = dict(torch=torch, nn=nn, F=F, np=np, random=random, math=math,
                     Path=Path, hashlib=hashlib, json=json, itertools=itertools,
                     DEVICE="cpu", autocast=torch.amp.autocast, AMP=False, AMP_DTYPE=torch.bfloat16)
        with contextlib.redirect_stdout(io.StringIO()):
            exec((TEMPLATES / "config.py").read_text().replace("__METHOD__", method), scope)
        # Utilities without the real checkpoint/model downloads.
        tree = ast.parse((TEMPLATES / "baseline.py").read_text())
        definitions = ast.Module(body=[n for n in tree.body if not isinstance(n, ast.If)], type_ignores=[])
        exec(compile(definitions, "baseline_utilities", "exec"), scope)
        exec((TEMPLATES / "features.py").read_text(), scope)
        exec((TEMPLATES / "models_common.py").read_text(), scope)
        filename = {"phonetic_completion": "model_completion.py", "directional_correction": "model_directional.py",
                    "reconstruction_evidence": "model_reconstruction.py"}[method]
        exec((TEMPLATES / filename).read_text(), scope)
        return scope

    def record(self, scope, count=6):
        generator = torch.Generator().manual_seed(7)
        return dict(z=F.normalize(torch.randn(count, 192, generator=generator), dim=-1),
                    stats=torch.randn(count, scope["G"], scope["STAT_DIM"], generator=generator),
                    mass=torch.rand(count, scope["G"], generator=generator) * 0.1)

    def test_all_methods_have_real_gradients_and_exact_long_bypass(self):
        for method in ("phonetic_completion", "directional_correction", "reconstruction_evidence"):
            s = self.scope(method)
            observed, target = self.record(s), self.record(s)
            target["identity"] = F.normalize(torch.randn_like(observed["z"]), dim=-1)
            if method == "phonetic_completion":
                observed["mass"][:, :3] = 0
                module = s["PhoneticCompletion"]()
            elif method == "directional_correction":
                basis, scale = s["fit_direction_basis"]([observed], target["identity"])
                module = s["DirectionalCorrection"](basis, scale)
            else:
                module = s["ReconstructionEvidence"]()
            optimizer = torch.optim.AdamW(module.parameters(), lr=0.001)
            for _ in range(2):
                optimizer.zero_grad()
                if method == "reconstruction_evidence":
                    loss = module.training_loss(observed, target["identity"], target["identity"].roll(1, 0))
                else:
                    correction = s["corrected_embeddings"](module, observed, 1)
                    loss = module.auxiliary_loss(observed, target, 1)
                    loss = loss + (1 - (correction * target["identity"]).sum(-1)).mean()
                loss.backward()
                grads = [p.grad for p in module.parameters() if p.grad is not None]
                self.assertTrue(all(torch.isfinite(g).all() for g in grads))
                self.assertGreater(sum(float(g.abs().sum()) for g in grads), 0)
                optimizer.step()
            for seconds in (3, 4, 5, 6):
                # Mock makes sure protection does not even call the new mechanism.
                if method == "reconstruction_evidence":
                    module.directional_evidence = lambda *args: self.fail("Long trial called reconstruction")
                    score = s["reconstruction_scores"](module, observed, target, seconds, seconds)
                    self.assertTrue(torch.equal(score, (observed["z"] * target["z"]).sum(-1)))
                else:
                    module.delta = lambda *args: self.fail("Long clip called correction")
                    value = s["corrected_embeddings"](module, observed, seconds)
                    self.assertIs(value, observed["z"])

    def test_correction_bound_and_uncertainty_shrinkage(self):
        s = self.scope("directional_correction")
        z = F.normalize(torch.randn(20, 192), dim=-1)
        delta = s["bounded_tangent_delta"](z, torch.randn_like(z) * 100)
        self.assertLessEqual(float(delta.norm(dim=-1).max()), s["MAX_CORRECTION_NORM"] + 1e-6)
        self.assertLess(float((delta * z).sum(-1).abs().max()), 1e-6)
        basis = torch.linalg.qr(torch.randn(192, 4), mode="reduced").Q
        module = s["DirectionalCorrection"](basis, torch.ones(4) * 0.01)
        record = self.record(s)
        def prediction(variance):
            return lambda *args: (torch.ones(6, 4), torch.full((6, 4), variance))
        module.predict = prediction(-4.)
        reliable = module.delta(record, 1).norm(dim=-1)
        module.predict = prediction(3.)
        uncertain = module.delta(record, 1).norm(dim=-1)
        self.assertTrue((reliable > uncertain).all())

    def test_observed_groups_are_not_overwritten_by_completion(self):
        s = self.scope("phonetic_completion")
        module = s["PhoneticCompletion"]()
        nn.init.normal_(module.to_residual.weight)
        record = self.record(s)
        record["mass"].fill_(0.1)
        self.assertTrue(torch.equal(module.delta(record, 1), torch.zeros_like(record["z"])))
        record["mass"][:, 0] = 0
        self.assertGreater(float(module.delta(record, 1).abs().sum()), 0)

    def test_cross_utterance_targets_exclude_the_current_utterance(self):
        s = self.scope("directional_correction")
        z = F.normalize(torch.randn(6, 192), dim=-1)
        labels = torch.tensor([0, 0, 0, 1, 1, 1])
        targets = s["cross_utterance_targets"](z, labels)
        expected = F.normalize(z[1] + z[2], dim=-1)
        self.assertTrue(torch.allclose(targets[0], expected, atol=1e-6))
        changed = z.clone()
        changed[0] = F.normalize(torch.randn(192), dim=-1)
        self.assertTrue(torch.allclose(targets[0], s["cross_utterance_targets"](changed, labels)[0], atol=1e-7))

    def test_state_checksum_includes_scalar_bn_buffers(self):
        s = self.scope("directional_correction")
        module = nn.BatchNorm1d(4).eval()
        first = s["state_sha256"](module)
        module.num_batches_tracked.add_(1)
        self.assertNotEqual(first, s["state_sha256"](module))

    def test_real_ecapa_feature_path_phone_grouping_and_portable_cache(self):
        s = self.scope("phonetic_completion")
        reference = json.loads(REFERENCE.read_text())
        # Actual ECAPA-512 and ResearchSpeaker code, with a tiny substitute for
        # the pretrained waveform frontend and phone network only.
        for index in (*range(12, 19), 20):
            exec(text(reference["cells"][index]), s)
        class FakeFrontend(nn.Module):
            out_dim = 768
            def forward(self, wav):
                signal = F.adaptive_avg_pool1d(wav[:, None], 25).transpose(1, 2)
                return signal * torch.linspace(0.5, 1.5, self.out_dim)[None, None]
        speaker = s["ResearchSpeaker"](frontend=FakeFrontend()).eval().requires_grad_(False)
        class Phone(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = types.SimpleNamespace(vocab_size=10, pad_token_id=0, _commit_hash="test-revision")
            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                return cls()
            def forward(self, wav):
                return types.SimpleNamespace(logits=F.adaptive_avg_pool1d(wav[:, None], 20)
                                             .transpose(1, 2).repeat(1, 1, 10))
        class WaveExtractor:
            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                return cls()
            def __call__(self, wav, **kwargs):
                return types.SimpleNamespace(input_values=torch.from_numpy(wav.copy())[None])
        fake_transformers = types.ModuleType("transformers")
        fake_transformers.AutoModelForCTC = Phone
        fake_transformers.Wav2Vec2FeatureExtractor = WaveExtractor
        fake_hub = types.ModuleType("huggingface_hub")
        with tempfile.TemporaryDirectory() as directory:
            s.update(CKPT_DIR=directory, BASELINE_FILE_HASH="weights", TRAIN_HASH="train", VAL_HASH="val",
                     SPLIT_HASH="split", _rel=lambda p: p)
            vocab = Path(directory) / "vocab.json"
            vocab.write_text(json.dumps({"<pad>": 0, "a": 1, "t": 2, "s": 3, "tʃ": 4,
                                         "m": 5, "l": 6, "ǃ": 7, "<unk>": 8, "|": 9}))
            fake_hub.hf_hub_download = lambda *args, **kwargs: str(vocab)
            s["read_eval_crop"] = lambda path, seconds, pad_short: torch.sin(torch.arange(int(seconds*16000)) / 100)
            with mock.patch.dict(sys.modules, {"transformers": fake_transformers, "huggingface_hub": fake_hub}), contextlib.redirect_stdout(io.StringIO()):
                extractor = s["FrozenFeatures"](speaker)
                self.assertEqual(extractor.group_tokens["affricate"], ["tʃ"])
                self.assertEqual(extractor.group_tokens["vowel"], ["a"])
                self.assertTrue(torch.equal(extractor.token_groups[0], torch.zeros(s["G"])))
                baseline_hash = s["state_sha256"](speaker)
                one = extractor.one("audio", 1)
                self.assertEqual(one["z"].shape, (192,))
                self.assertEqual(one["stats"].shape, (s["G"], s["STAT_DIM"]))
                self.assertTrue(torch.isfinite(one["stats"]).all())
                self.assertAlmostEqual(float(one["mass"].sum()), 0.7, places=5)
                self.assertEqual(baseline_hash, s["state_sha256"](speaker))
                calls = []
                actual_one = extractor.one
                def counted_one(*args, **kwargs):
                    calls.append(args)
                    return actual_one(*args, **kwargs)
                extractor.one = counted_one
                first = extractor.all(["a", "b"], 1, "original_pairs", True)
                second = extractor.all(["a", "b"], 1, "original_pairs", True)
                self.assertEqual(len(calls), 2)
                self.assertTrue(torch.equal(first["a"]["z"], second["a"]["z"]))
                s["FEATURE_CACHE_INPUT"] = str(Path(directory) / "ideas_feature_cache")
                s["CKPT_DIR"] = str(Path(directory) / "continued")
                third = extractor.all(["a", "b"], 1, "original_pairs", True)
                self.assertEqual(len(calls), 2)
                self.assertTrue(torch.equal(first["a"]["stats"], third["a"]["stats"]))
                extractor.projection = -extractor.projection
                extractor.all(["a", "b"], 1, "original_pairs", True)
                self.assertEqual(len(calls), 4, "Projection change must invalidate the cache")

    def test_actual_adapter_training_resume_and_evaluation_pipeline(self):
        # Execute the real training/evaluation code on tiny synthetic frozen features.
        # This checks gradients, checkpoint format, resume, and protected long scores
        # without downloading WavLM or using any actual test speaker for fitting.
        for method in ("phonetic_completion", "directional_correction", "reconstruction_evidence"):
            with self.subTest(method=method), tempfile.TemporaryDirectory() as directory:
                s = self.scope(method)
                s.update(CKPT_DIR=directory, EPOCHS=1, ADAPTER_EPOCHS=1, MICRO_BATCH=4,
                         ACCUM_STEPS=2, VALIDATE_EVERY=1, EVAL_LONG_COHORT=True,
                         EVAL_MISMATCHED=True, TRAIN_HASH="train", VAL_HASH="val",
                         SPLIT_HASH="split", TRIALS_HASH="trials", COMMON_TRIALS_HASH="long",
                         BASELINE_FILE_HASH="baseline", REQUIRE_REFERENCE_FINGERPRINTS=False,
                         CONFIG={"method": method, "test": True})
                s["model"] = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4)).eval().requires_grad_(False)
                reference = json.loads(REFERENCE.read_text())
                exec(text(reference["cells"][16]), s)
                s["classifier"] = s["AAMSoftmax"](192, 2).requires_grad_(False).eval()
                s["BASELINE_STATE_HASH"] = s["state_sha256"](s["model"])
                s["train_items"] = [(f"train-{i}", i // 3) for i in range(6)]
                s["validation_trials"] = [("val-0", "val-1", 1), ("val-0", "val-2", 0)]
                s["eval_trials"] = [("test-0", "test-1", 1), ("test-0", "test-2", 0)]
                s["long_eval_trials"] = s["eval_trials"][:]
                s["durations"] = {f"test-{i}": 7. for i in range(3)}
                s["_rel"] = lambda p: str(p)
                s["BASELINE_CHECKPOINT"] = str(Path(directory) / "baseline.pt")
                torch.save({"synthetic": True}, s["BASELINE_CHECKPOINT"])
                all_paths = [p for p, _ in s["train_items"]] + [f"val-{i}" for i in range(3)] + [f"test-{i}" for i in range(3)]
                values = self.record(s, count=len(all_paths))
                values["mass"][:, :2] = 0
                records = {p: {k: v[i] for k, v in values.items()} for i, p in enumerate(all_paths)}
                class FakeFeatures:
                    def __init__(self, model):
                        self.use_phones = method != "directional_correction"
                        self.projection = torch.zeros(1536, s["PROJECTION_DIM"])
                    def signature(self):
                        return dict(phone_revision=None, projection_sha256="projection", amp=False)
                    def all(self, paths, seconds, purpose, pad_short=False):
                        return {p: {k: v.clone() for k, v in records[p].items()
                                    if self.use_phones or k == "z"} for p in paths}
                s["FrozenFeatures"] = FakeFeatures
                def toy_metrics(scores, labels):
                    # Keep test checks independent of unavailable sklearn.
                    # Actual metric functions are unchanged reference notebook cells.
                    return {"eer": float(np.mean(scores)), "minDCF": float(np.std(scores))}
                s["metrics"] = toy_metrics
                training_source = (TEMPLATES / "training.py").read_text()
                with contextlib.redirect_stdout(io.StringIO()):
                    exec(training_source, s)
                checkpoint = torch.load(s["ADAPTER_PATH"], weights_only=False)
                self.assertEqual(checkpoint["epoch"], 0)
                self.assertEqual(checkpoint["baseline_sha256"], "baseline")
                self.assertEqual(len(checkpoint["history"]), 1)
                first_weights = {k: v.clone() for k, v in s["module"].state_dict().items()}
                with contextlib.redirect_stdout(io.StringIO()):
                    exec(training_source, s)  # completed epoch must not train again
                self.assertEqual(len(s["history"]), 1)
                for key, value in first_weights.items():
                    self.assertTrue(torch.equal(value, s["module"].state_dict()[key]), key)
                s["EVALUATION_ONLY"] = True
                with contextlib.redirect_stdout(io.StringIO()):
                    exec(training_source, s)
                # Run the real JSON and scoring loop, omitting plotting/ZIP only.
                evaluation = (TEMPLATES / "evaluation.py").read_text().split("import matplotlib.pyplot as plt")[0]
                original_get_name = torch.cuda.get_device_name
                torch.cuda.get_device_name = lambda index: "synthetic CPU"
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        exec(evaluation, s)
                finally:
                    torch.cuda.get_device_name = original_get_name
                result = json.loads(s["target"].read_text())
                self.assertTrue(result["baseline_state_unchanged"])
                self.assertEqual(result["labels"], [1, 0])
                self.assertEqual(result["trials_hash"], "trials")
                for seconds in (3, 4, 5, 6):
                    k = str(seconds)
                    cohort = result["long_cohort"]
                    self.assertEqual(cohort["scores"][k], cohort["baseline_scores"][k])
                    self.assertEqual(cohort["eer"][k], cohort["baseline"][k])
                self.assertEqual(len(result["long_cohort"]["mismatched"]), 36)


if __name__ == "__main__":
    unittest.main(verbosity=2)
