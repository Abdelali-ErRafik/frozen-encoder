"""Smoke test for Stage 8 (other frozen encoders on the French protocol). CPU, no data, no GPU, no downloads.

  [1] all 6 notebooks build, parse as Python, and the files on disk are exactly what the builder writes today
  [2] they differ from the two French originals ONLY in the intended cells (frontend, config, results), the train-mode notebooks
      never contain the eval-mode override and the eval-mode notebooks always do, and no WavLM-Base+ name is left
  [3] the run names and result file names are the ones aggregate_stage8.py and the README expect
  [4] the patched frontend, executed from the notebook's own source on tiny but REAL transformers models (HuBERT, wav2vec 2.0,
      WavLM; randomly initialised, so nothing is downloaded):
        - it returns (batch, frames, hidden) and learns one weight per hidden state
        - per-utterance normalisation is on: scaling the input by 3 does not change the output (and it WOULD change it without)
        - after model.train() the encoder is stochastic; with the eval-mode override of the Stage 8 notebooks it is deterministic
  [5] the aggregator: verdict rules, the pipeline on stand-in files, and refusal of mislabelled or foreign files

    python tests/smoke_test_stage8.py        (from the Implementation folder)
"""
import contextlib
import copy
import difflib
import io
import json
import pathlib
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "scripts" / "build"), str(ROOT / "src"), str(ROOT / "scripts")]

import smoke_test_stage6 as s6          # noqa: E402  (src, parses)
import build_stage8_notebooks as b8     # noqa: E402

src = s6.src
FAILS = []


def chk(name, ok, extra=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  {extra}" if extra and not ok else ""))
    if not ok:
        FAILS.append(name)


def build_all():
    built = {}
    for rid, person, tag, mode, hours in b8.RUNS:
        built[(tag, mode)] = (rid, person, b8.make(rid, person, tag, mode, hours))
    return built


def changed_cells(old_nb, new_nb):
    res = {}
    assert len(old_nb["cells"]) == len(new_nb["cells"]), "cell count changed"
    for i, (a, b) in enumerate(zip(old_nb["cells"], new_nb["cells"])):
        if src(a) != src(b):
            res[i] = [l[2:] for l in difflib.ndiff(src(a).splitlines(), src(b).splitlines()) if l.startswith("+ ")]
    return res


def builder_checks(built):
    chk("6 notebooks built (3 encoders x 2 modes)", len(built) == 6)
    for (tag, mode), (rid, person, nb) in built.items():
        chk(f"{tag}/{mode}: parses as Python", s6.parses(nb))
        path = b8.OUT / person / b8.file_name(rid, tag, mode)
        chk(f"{tag}/{mode}: the file on disk is what the builder writes today",
            path.exists() and json.loads(path.read_text(encoding="utf-8")) == json.loads(json.dumps(nb)))
        text = "\n".join(src(c) for c in nb["cells"] if c["cell_type"] == "code")
        chk(f"{tag}/{mode}: no WavLMModel and no WavLM-Base+ name left in code", "WavLMModel" not in text and b8.OLD_NAME not in text)
        chk(f"{tag}/{mode}: the encoder's Hugging Face id is used", b8.ENCODERS[tag][0] in text)
        chk(f"{tag}/{mode}: per-utterance normalisation is in the frontend", "wav.var(dim=-1, keepdim=True, unbiased=False)" in text)
        override = "model.frontend.wavlm.eval()" in text
        chk(f"{tag}/{mode}: the eval-mode override is {'present' if mode == 'eval' else 'absent'}", override == (mode == "eval"))
        chk(f"{tag}/{mode}: transformers is pinned to 4.46.3 like every other notebook", "transformers==4.46.3" in text)
        chk(f"{tag}/{mode}: outputs are cleared", all(not c.get("outputs") for c in nb["cells"] if c["cell_type"] == "code"))


def intended_checks(built):
    orig = {"train": json.loads(b8.FRENCH_TRAIN.read_text(encoding="utf-8")), "eval": json.loads(b8.FRENCH_EVAL.read_text(encoding="utf-8"))}
    for (tag, mode), (rid, person, nb) in built.items():
        ch = changed_cells(orig[mode], nb)
        # cell 0 (banner), 2 (config / run name), 10 (frontend), 17 (model default), 21 (results)
        chk(f"{tag}/{mode}: only the intended cells changed {sorted(ch)}", set(ch) <= {0, 2, 10, 17, 21} and {2, 10, 17, 21} <= set(ch))
        added = "\n".join(l for v in ch.values() for l in v)
        chk(f"{tag}/{mode}: the seed and the exam are untouched", "SEED" not in " ".join(l for l in ch[2] if "TRAIN_SEED" in l))
        chk(f"{tag}/{mode}: the training schedule is untouched", "EPOCHS" not in added and "BATCH_SIZE" not in added)


def name_checks(built):
    import aggregate_stage8 as ag
    readme = b8.readme()
    for (tag, mode), (rid, person, nb) in built.items():
        rn = b8.run_name(tag, mode)
        f_tr, f_ev = ag.files(tag)
        expected = f"results_{rn}.json"
        chk(f"{tag}/{mode}: the notebook's RUN_NAME gives {expected}", f'RUN_NAME = "mls_french_train1s_{tag}_ecapa"' in src(nb["cells"][2]))
        chk(f"{tag}/{mode}: the aggregator expects {expected}", expected in (pathlib.PurePosixPath(f_tr).name, pathlib.PurePosixPath(f_ev).name))
        chk(f"{tag}/{mode}: the README lists it", expected in readme)
        chk(f"{tag}/{mode}: the banner names the destination folder", "results/stage8/french/" in src(nb["cells"][0]))


# ---- [4] the patched frontend on tiny real models ---------------------------------------------------------------------
def tiny_models():
    import torch
    from transformers import HubertConfig, HubertModel, Wav2Vec2Config, Wav2Vec2Model
    common = dict(hidden_size=32, num_hidden_layers=3, num_attention_heads=2, intermediate_size=64, conv_dim=(32, 32),
                  conv_kernel=(10, 3), conv_stride=(5, 2), num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2,
                  hidden_dropout=0.1, attention_dropout=0.1, activation_dropout=0.1, feat_proj_dropout=0.1, mask_time_prob=0.5,
                  mask_time_length=2, mask_time_min_masks=1, apply_spec_augment=True)
    out = {}
    torch.manual_seed(0)
    out["facebook/hubert-base-ls960"] = HubertModel(HubertConfig(layerdrop=0.0, **common))
    out["facebook/wav2vec2-base"] = Wav2Vec2Model(Wav2Vec2Config(layerdrop=0.0, **common))     # LayerDrop OFF, as in the real config
    out["microsoft/wavlm-large"] = s6.tiny_wavlm()
    # LayerDrop is switched OFF in these tiny models for the frontend test only. The notebooks pin transformers 4.46.3, where a layer
    # skipped by LayerDrop still returns its hidden state; this machine has transformers 5.x, where it does not, and the frontend's own
    # safety check would (rightly) raise. Dropout and time masking keep the encoder stochastic in train mode, which is what is tested.
    out["microsoft/wavlm-large"].config.layerdrop = 0.0
    return out


def frontend_checks(built):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import transformers
    models = tiny_models()
    real = transformers.AutoModel.from_pretrained
    transformers.AutoModel.from_pretrained = staticmethod(lambda name, *a, **k: models[name])
    try:
        for tag, (hf, disp, norm, hidden, active) in b8.ENCODERS.items():
            nb = built[(tag, "eval")][2]
            cell = next(src(c) for c in nb["cells"] if c["cell_type"] == "code" and "class WavLMFrontend" in src(c))
            ns = {"torch": torch, "nn": nn, "F": F}
            exec(compile(cell, f"<frontend {tag}>", "exec"), ns)
            with contextlib.redirect_stdout(io.StringIO()):
                fe = ns["WavLMFrontend"]()                       # the default name is the encoder's own id
            wav = torch.randn(2, 4000)
            n_states = models[hf].config.num_hidden_layers + 1
            out = fe(wav)
            chk(f"{tag}: one learnable weight per hidden state ({n_states})", fe.layer_weights.numel() == n_states)
            chk(f"{tag}: output is (batch, frames, hidden)", out.dim() == 3 and out.shape[0] == 2 and out.shape[2] == models[hf].config.hidden_size)
            chk(f"{tag}: every encoder weight is frozen", all(not p.requires_grad for p in fe.wavlm.parameters()))
            # normalisation: capture what actually reaches the encoder
            seen = []
            h = fe.wavlm.register_forward_pre_hook(lambda m, a, k: seen.append(a[0].detach().clone()), with_kwargs=True)
            fe.eval()
            fe(7.0 * wav + 0.3)                       # arbitrary scale and offset
            fe.normalize = False
            fe(7.0 * wav + 0.3)
            fe.normalize = norm
            h.remove()
            got, raw = seen[-2], seen[-1]
            chk(f"{tag}: with normalisation the encoder receives zero mean, unit variance per utterance",
                torch.allclose(got.mean(-1), torch.zeros(2), atol=1e-5) and torch.allclose(got.var(-1, unbiased=False), torch.ones(2), atol=1e-4))
            chk(f"{tag}: (control) without it the raw scale and offset reach the encoder", abs(float(raw.mean()) - 0.3) < 0.5 and float(raw.std()) > 3)
            a, b = fe(wav), fe(3.0 * wav)
            chk(f"{tag}: the output does not depend on the input's scale", torch.allclose(a, b, atol=1e-4))

            # the mode mismatch itself, on the pattern of the notebooks: a parent model whose train() reaches the encoder
            class Parent(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.frontend = fe
            parent = Parent()
            parent.train()
            torch.manual_seed(1)
            x, y = fe(wav), fe(wav)
            chk(f"{tag}: after model.train() the frozen encoder is stochastic (the mismatch exists)", not torch.allclose(x, y, atol=1e-5))
            parent.frontend.wavlm.eval()                         # the Stage 8 eval-mode override
            torch.manual_seed(1)
            x, y = fe(wav), fe(wav)
            chk(f"{tag}: with the override it is deterministic", torch.allclose(x, y, atol=1e-6))
            chk(f"{tag}: and its flag says eval", not fe.wavlm.training)
            # the eval-mode notebook sets the flag in the same place as the code under test
            nb_train = built[(tag, "train")][2]
            chk(f"{tag}: the train-mode notebook has no such override", all("frontend.wavlm.eval()" not in src(c) for c in nb_train["cells"] if c["cell_type"] == "code"))
    finally:
        transformers.AutoModel.from_pretrained = real


# ---- [5] the aggregator ---------------------------------------------------------------------------------------------
def aggregator_checks():
    import aggregate_stage8 as ag
    chk("E1: -3.9 [-4.6, -3.2] REPEATS", ag.verdict_e1((-3.9, -4.6, -3.2)) == "REPEATS")
    chk("E1: exactly -0.5 [-0.9, -0.1] REPEATS", ag.verdict_e1((-0.5, -0.9, -0.1)) == "REPEATS")
    chk("E1: -0.3 [-0.6, -0.1] SMALLER", ag.verdict_e1((-0.3, -0.6, -0.1)) == "SMALLER")
    chk("E1: -1.5 [-2.5, +0.2] (not significant) ABSENT", ag.verdict_e1((-1.5, -2.5, 0.2)) == "ABSENT")
    chk("E1: +0.4 [-0.1, +0.9] ABSENT", ag.verdict_e1((0.4, -0.1, 0.9)) == "ABSENT")
    chk("E2: three REPEATS -> GENERAL", ag.overall(["REPEATS"] * 3) == "GENERAL")
    chk("E2: REPEATS, ABSENT, ABSENT -> PARTLY", ag.overall(["REPEATS", "ABSENT", "ABSENT"]) == "PARTLY")
    chk("E2: three SMALLER -> PARTLY", ag.overall(["SMALLER"] * 3) == "PARTLY")
    chk("E2: SMALLER, SMALLER, ABSENT -> NOT GENERAL", ag.overall(["SMALLER", "SMALLER", "ABSENT"]) == "NOT GENERAL")
    chk("E2: three ABSENT -> NOT GENERAL", ag.overall(["ABSENT"] * 3) == "NOT GENERAL")

    ref_tr, ref_ev = ag.agf.load(ag.REF_TRAIN), ag.agf.load(ag.REF_EVAL)

    def stand_in(tag, mode, base, **over):
        d = copy.deepcopy(base)
        disp = ag.ENC[tag][0]
        d["run_name"] = f"mls_french_train1s_{tag}_ecapa" + ("_frozeneval" if mode == "eval" else "")
        d["encoder_tag"], d["encoder_hf_id"], d["encoder_do_normalize"] = tag, ag.ENC[tag][1], True
        d["use_archive"] = False
        d["frontend_mode_policy"] = ("Stage 8: weights frozen; the frozen encoder (%s) kept in eval mode while training" % disp if mode == "eval"
                                     else "Reference run1: weights frozen; model.train() propagates to the frozen encoder (%s)" % disp)
        d.update(over)
        return d

    def run(provider, expect_exit=False):
        real_load, real_root = ag.agf.load, ag.ROOT
        tmp = tempfile.mkdtemp()
        ag.agf.load = lambda rel: provider(rel)
        ag.ROOT = tmp                                            # main() writes its report under ROOT: keep it out of results/
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                ag.main()
            return buf.getvalue(), None
        except SystemExit as e:
            return buf.getvalue(), str(e)
        finally:
            ag.agf.load, ag.ROOT = real_load, real_root

    def provider_for(pairs):
        table = {ag.REF_TRAIN: ref_tr, ag.REF_EVAL: ref_ev}
        for tag, (tr, ev) in pairs.items():
            f_tr, f_ev = ag.files(tag)
            table[f_tr], table[f_ev] = tr, ev
        return lambda rel: copy.deepcopy(table.get(rel))

    # 1. no Stage 8 file yet: PENDING, and the reference row still reproduces the French pair
    text, err = run(provider_for({}))
    chk("no results yet: runs and reports PENDING", err is None and "E2: PENDING (0 of 3" in text)
    chk("the WavLM-Base+ reference row is reproduced", "-3.91*" in text and "REPEATS (reference)" in text)

    # 2. all three encoders present: eval = the real eval-mode data (REPEATS); one encoder with train = eval data (ABSENT)
    pairs = {t: (stand_in(t, "train", ref_tr), stand_in(t, "eval", ref_ev)) for t in ag.ENC}
    text, err = run(provider_for(pairs))
    chk("three stand-in pairs: E1 REPEATS x3 and E2 GENERAL", err is None and text.count("**REPEATS**") == 3 and "**E2: GENERAL**" in text)
    chk("the wav2vec 2.0 descriptive reading appears", "LayerDrop is off, so LayerDrop is not needed" in text)
    pairs["wav2vec2"] = (stand_in("wav2vec2", "train", ref_tr), stand_in("wav2vec2", "eval", ref_tr))      # no change at all
    text, err = run(provider_for(pairs))
    chk("one encoder with no effect: ABSENT and E2 PARTLY", err is None and "**ABSENT**" in text and "**E2: PARTLY**" in text)

    # 3. refusals
    def refused(mutate, needle, label):
        tr, ev = stand_in("hubert", "train", ref_tr), stand_in("hubert", "eval", ref_ev)
        mutate(tr, ev)
        _, err = run(provider_for({"hubert": (tr, ev)}))
        chk(f"refused: {label}", err is not None and needle in err, str(err)[:150])
    refused(lambda tr, ev: ev.update(encoder_tag="wav2vec2"), "does not record encoder", "an eval file that says another encoder")
    refused(lambda tr, ev: ev.update(encoder_do_normalize=False), "normalisation", "a file without input normalisation")
    refused(lambda tr, ev: ev.update(frontend_mode_policy="Reference run1: weights frozen; model.train() propagates to the frozen encoder"),
            "kept in eval mode", "an 'eval' file whose policy says train mode")
    refused(lambda tr, ev: tr.update(frontend_mode_policy="Stage 8: kept in eval mode"), "propagated", "a 'train' file whose policy says eval mode")
    refused(lambda tr, ev: ev.update(run_name="mls_french_train1s_hubert_ecapa"), "run_name", "an eval file with the train run's name")
    refused(lambda tr, ev: ev.update(split_hash="deadbeef"), "split_hash", "a different speaker split")
    refused(lambda tr, ev: ev.update(trials=list(reversed(ev["trials"]))), "trial list", "a different trial order")
    refused(lambda tr, ev: ev.update(use_archive=True), "archive", "an archive model")
    refused(lambda tr, ev: tr["config"].update(seed=99), "seed", "a different seed")
    _, err = run(lambda rel: None)
    chk("refused: the WavLM-Base+ reference is missing", err is not None and "reference pair is missing" in err)


def main():
    built = build_all()
    print("[1] builder")
    builder_checks(built)
    print("[2] the notebooks differ from the French originals only where intended")
    intended_checks(built)
    print("[3] run names and file names")
    name_checks(built)
    print("[4] the patched frontend on tiny real HuBERT / wav2vec 2.0 / WavLM models")
    frontend_checks(built)
    print("[5] the aggregator")
    aggregator_checks()
    n_fail = len(FAILS)
    print(f"\n{'ALL CHECKS PASS' if not n_fail else str(n_fail) + ' CHECKS FAILED'}")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
