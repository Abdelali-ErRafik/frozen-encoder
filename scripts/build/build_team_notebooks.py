"""Build the team notebook (Mohamed's, Abdellah's and Ahmed's contributions) and its six copies.

Each contribution is one switch in the configuration cell, OFF by default. With every switch off
this notebook is the Stage 4 notebook, which is proven to reproduce the Stage 2 control exactly
(tests/smoke_test_team.py checks the scores are identical). So every team run is comparable with
the two controls and with Abdelali's Stage 4 runs.

  Mohamed   LMFT_EPOCHS   large-margin fine-tuning after training (3 s clips, AAM margin 0.5)
            ASNORM        adaptive score normalisation with a training-speaker cohort (test time)
  Abdellah  WAVLM_EVAL    keep the frozen WavLM in eval mode while training (no dropout, layer-drop
                          or time masking; today model.train() switches them on)
            AUGMENT       additive noise and simulated reverberation on the training clips
  Ahmed     EPOCHS = 24   train twice as long
            LORA_RANK     LoRA on the q and v projections of WavLM's top layers. WavLM's attention
                          reads q_proj.weight directly (F.multi_head_attention_forward), so LoRA is
                          a weight PARAMETRIZATION; wrapping the layer in a module would do nothing.

    python scripts/build/build_team_notebooks.py       (from the Implementation folder)
"""
import copy
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import build_stage3_notebooks as s3  # noqa: E402
import build_stage4_notebooks as b4  # noqa: E402

ROOT = s3.ROOT
MASTER = ROOT / "notebooks" / "VAM_ECAPA_Team_Kaggle.ipynb"
OUT = b4.OUT          # notebooks/stage4: everyone's notebooks live together
text, put, find, sub, new_code, new_md = s3.text, s3.put, s3.find, s3.sub, b4.new_code, b4.new_md

LOOK = {'lmft': 'after training, `LMFT epoch 0` and `LMFT epoch 1` lines with `margin 0.5`; section 6c then prints the model before and after fine-tuning.', 'asnorm': 'a line `AS-norm: cohort of N training clips, top 200`, and the final results are the AS-norm scores (section 6c also prints the raw ones).', 'wavlmeval': 'the line `TEAM: WavLM stays in eval mode while training (no dropout, layer-drop or masking)`.', 'aug': "nothing special in the log. A training accuracy a little below the control's 0.97 is normal: the clips are harder.", 'ep24': '24 `epoch NN` lines instead of 12. It takes about twice as long, so it is the one most worth committing and walking away from.', 'lora': '`TEAM: LoRA rank 8 on 4 WavLM layers: 98,304 new trainable parameters`. Training accuracy will start low and stay below 0.97; that is expected.'}

DEFAULTS = dict(LMFT_EPOCHS=0, ASNORM=False, WAVLM_EVAL=False, AUGMENT=False, LORA_RANK=0, EPOCHS=12)

# (person, label, settings, what it is, hours on a T4 (estimate))
ASSIGNMENTS = [
    ("mohamed", "lmft", dict(LMFT_EPOCHS=2),
     "Mohamed 1: large-margin fine-tuning (2 epochs, 3 s clips, margin 0.5)", 2.5),
    ("mohamed", "asnorm", dict(ASNORM=True),
     "Mohamed 2: adaptive score normalisation (AS-norm) with a training-speaker cohort", 2),
    ("abdellah", "wavlmeval", dict(WAVLM_EVAL=True),
     "Abdellah 1: WavLM kept in eval mode while training (truly frozen)", 2),
    ("abdellah", "aug", dict(AUGMENT=True),
     "Abdellah 2: noise and reverberation augmentation", 2),
    ("ahmed", "ep24", dict(EPOCHS=24),
     "Ahmed 1: train for 24 epochs instead of 12", 4),
    ("ahmed", "lora", dict(LORA_RANK=8),
     "Ahmed 2: LoRA (rank 8) on the top 4 WavLM layers", 2.5),
]


def run_name(o):
    """Same formula as the notebook's configuration cell."""
    o = {**DEFAULTS, **o}
    name = "mixed_novam"
    if o["LMFT_EPOCHS"] > 0:
        name += "_lmft"
    if o["ASNORM"]:
        name += "_asnorm"
    if o["WAVLM_EVAL"]:
        name += "_wavlmeval"
    if o["AUGMENT"]:
        name += "_aug"
    if o["LORA_RANK"] > 0:
        name += f"_lora{o['LORA_RANK']}"
    if o["EPOCHS"] != 12:
        name += f"_ep{o['EPOCHS']}"
    return name


def file_name(o):
    return f"team_{run_name(o)}.ipynb"


INTRO = r'''
# VAM-ECAPA: the team's contributions (Mohamed, Abdellah, Ahmed)

Every run trains the best recipe so far (mixed 1-3 s clips, no archive, training seed 1234) and
changes **one thing**, set by one switch in the configuration cell. With every switch off this is
exactly the control, so each run is compared with the two controls on the same 8,000 trials.

| who | switch | what changes | file |
|---|---|---|---|
| Mohamed | `LMFT_EPOCHS = 2` | after training, 2 epochs on 3 s clips with AAM margin 0.5 and learning rate 2e-5 (large-margin fine-tuning) | `results_mixed_novam_lmft.json` |
| Mohamed | `ASNORM = True` | test-time adaptive score normalisation, cohort = 2 clips of each training speaker, top 200 | `results_mixed_novam_asnorm.json` |
| Abdellah | `WAVLM_EVAL = True` | the frozen WavLM stays in eval mode while training (no dropout, layer-drop or masking) | `results_mixed_novam_wavlmeval.json` |
| Abdellah | `AUGMENT = True` | training clips get additive noise (5-20 dB SNR, p 0.6) and simulated reverberation (p 0.3) | `results_mixed_novam_aug.json` |
| Ahmed | `EPOCHS = 24` | twice as many epochs | `results_mixed_novam_ep24.json` |
| Ahmed | `LORA_RANK = 8` | LoRA on the q and v projections of WavLM's top 4 layers | `results_mixed_novam_lora8.json` |

Runs that have a natural "before" also test it on the same trials: LMFT tests the model before
fine-tuning, AS-norm tests the raw scores. Those comparisons need no control.

## How to run it

1. Use your preset copy in `notebooks/stage4/<your name>/`. Do not edit anything.
2. GPU **T4**, Internet **On**, Add Data `bacnguyenne/librispeech-train-clean-100`.
3. **Save Version -> Save & Run All (Commit).**
4. The fingerprints must be `5d7e7a109892` and `d3cf7dfe856e`.
5. Download `results_<run name>.json` from the version's Output tab into `Implementation/results/team/`.
'''

CFG_AFTER = "                        # average (needs N_HEADS >= 2). The number is its loss weight\n"
CFG_INSERT = '''# ---- the team's contributions: each OFF by default ----------------------
LMFT_EPOCHS   = 0       # MOHAMED: > 0 = that many large-margin fine-tuning epochs after
LMFT_MARGIN   = 0.5     #   training, on 3 s clips with this AAM margin and lr 2e-5
ASNORM        = False   # MOHAMED: True = adaptive score normalisation at test time
WAVLM_EVAL    = False   # ABDELLAH: True = the frozen WavLM stays in eval mode in training
AUGMENT       = False   # ABDELLAH: True = noise and reverberation on the training clips
LORA_RANK     = 0       # AHMED: > 0 = LoRA of this rank on WavLM's top layers (q and v)
LORA_LAYERS   = 4       #   how many of the top layers get LoRA
'''

ASSERT_AFTER = "MULTI = N_HEADS > 1 or STUDENT > 0\n"
ASSERT_INSERT = '''TEAM = LMFT_EPOCHS > 0 or ASNORM or WAVLM_EVAL or AUGMENT or LORA_RANK > 0
assert not (TEAM and (MULTI or EMA_DECAY > 0)), \\
    "the team switches are tested on ONE plain model: keep N_HEADS = 1, STUDENT = 0, EMA_DECAY = 0"
assert LMFT_EPOCHS == 0 or MIXED, "large-margin fine-tuning uses the 3 s clips of the mixed recipe"
assert LORA_RANK == 0 or 1 <= LORA_LAYERS <= 12
'''

RUN_OLD = 'if TRAIN_SEED != SEED:\n    RUN_NAME += f"_seed{TRAIN_SEED}"\n'
RUN_NEW = '''if LMFT_EPOCHS > 0:
    RUN_NAME += "_lmft"
if ASNORM:
    RUN_NAME += "_asnorm"
if WAVLM_EVAL:
    RUN_NAME += "_wavlmeval"
if AUGMENT:
    RUN_NAME += "_aug"
if LORA_RANK > 0:
    RUN_NAME += f"_lora{LORA_RANK}"
if EPOCHS != 12:
    RUN_NAME += f"_ep{EPOCHS}"
''' + RUN_OLD

EXTRAS_OLD = 'EXTRAS_DESC = ", ".join(_extras) or "none (the plain control recipe)"\n'
EXTRAS_NEW = '''if LMFT_EPOCHS > 0:
    _extras.append(f"large-margin fine-tuning, {LMFT_EPOCHS} epochs at margin {LMFT_MARGIN:g}")
if ASNORM:
    _extras.append("AS-norm at test time")
if WAVLM_EVAL:
    _extras.append("WavLM in eval mode while training")
if AUGMENT:
    _extras.append("noise and reverberation augmentation")
if LORA_RANK > 0:
    _extras.append(f"LoRA rank {LORA_RANK} on the top {LORA_LAYERS} WavLM layers")
if EPOCHS != 12:
    _extras.append(f"{EPOCHS} epochs")
''' + EXTRAS_OLD

CFGD_OLD = "              student=STUDENT)\n"
CFGD_NEW = ("              student=STUDENT, lmft_epochs=LMFT_EPOCHS, lmft_margin=LMFT_MARGIN,\n"
            "              asnorm=ASNORM, wavlm_eval=WAVLM_EVAL, augment=AUGMENT,\n"
            "              lora_rank=LORA_RANK, lora_layers=LORA_LAYERS)\n")

AUG_BEFORE = "class SpeakerDataset(torch.utils.data.Dataset):\n"
AUG_FN = '''def augment_wave(x):
    """ABDELLAH (AUGMENT): simulated reverberation (p 0.3) then additive noise (p 0.6, 5-20 dB SNR,
    white or pink). Random numbers come from Python's random module, drawn only when AUGMENT is on."""
    x = x.astype('float32')
    if random.random() < 0.3:                  # a room: exponentially decaying noise as impulse response
        rt60 = random.uniform(0.2, 0.6)
        t = np.arange(int(0.4 * SR)) / SR
        rir = np.random.RandomState(random.randrange(2 ** 31)).randn(len(t)).astype('float32')
        rir *= np.exp(-6.9 * t / rt60).astype('float32')
        rir[0] = 1.0                           # the direct path
        try:
            from scipy.signal import fftconvolve
            y = fftconvolve(x, rir)[:len(x)]
        except ImportError:
            y = np.convolve(x, rir)[:len(x)]
        x = (y * np.sqrt(((x ** 2).mean() + 1e-9) / ((y ** 2).mean() + 1e-9))).astype('float32')
    if random.random() < 0.6:                  # additive noise
        noise = np.random.RandomState(random.randrange(2 ** 31)).randn(len(x)).astype('float32')
        if random.random() < 0.5:              # pink noise: a 1/f power spectrum
            f = np.fft.rfft(noise)
            f /= np.sqrt(np.arange(1, len(f) + 1))
            noise = np.fft.irfft(f, n=len(x)).astype('float32')
        snr = random.uniform(5.0, 20.0)
        scale = np.sqrt(((x ** 2).mean() + 1e-9) / (((noise ** 2).mean() + 1e-9) * 10 ** (snr / 10)))
        x = x + noise * scale
    return x.astype('float32')


'''
RET_OLD = "        return torch.from_numpy(np.ascontiguousarray(seg[:self.crop])), label\n"
RET_NEW = '''        seg = seg[:self.crop]
        if AUGMENT:
            seg = augment_wave(seg)
        return torch.from_numpy(np.ascontiguousarray(seg)), label
'''

TEAM_MODEL = r'''
# ==================================================================
# TEAM: WavLM eval mode (Abdellah) and LoRA (Ahmed). With every switch off this cell changes nothing.
# ==================================================================
import types


def _wavlm_module():
    return model.wavlm if MULTI else model.frontend.wavlm


LORA_PARAMS = []
if LORA_RANK > 0:
    import torch.nn.utils.parametrize as _P

    class LoRA(nn.Module):
        """W -> W + B A. B starts at zero, so the model starts exactly as the frozen one."""

        def __init__(self, out_f, in_f, r):
            super().__init__()
            self.A = nn.Parameter(torch.randn(r, in_f) / math.sqrt(in_f))
            self.B = nn.Parameter(torch.zeros(out_f, r))

        def forward(self, W):
            return W + self.B @ self.A

    import math
    _layers = _wavlm_module().encoder.layers[-LORA_LAYERS:]
    for _layer in _layers:
        for _nm in ("q_proj", "v_proj"):
            _lin = getattr(_layer.attention, _nm)
            # WavLM's attention reads q_proj.weight directly, so the weight itself must change:
            _P.register_parametrization(_lin, "weight", LoRA(_lin.out_features, _lin.in_features, LORA_RANK).to(DEVICE))
            LORA_PARAMS += list(_lin.parametrizations.weight[0].parameters())

    def _frontend_with_grad(self, wav):        # like WavLMFrontend.forward, without torch.no_grad()
        out = self.wavlm(wav, output_hidden_states=True)
        stacked = torch.stack(out.hidden_states, dim=0)
        w = F.softmax(self.layer_weights.to(stacked.dtype), dim=0)
        return (stacked * w.view(-1, 1, 1, 1)).sum(dim=0)

    model.frontend.forward = types.MethodType(_frontend_with_grad, model.frontend)
    trainable = ([p for p in model.parameters() if p.requires_grad] + list(loss_fn.parameters()))
    total = sum(p.numel() for p in model.parameters())
    train_n = sum(p.numel() for p in trainable)
    print(f"TEAM: LoRA rank {LORA_RANK} on {len(_layers)} WavLM layers: "
          f"{sum(p.numel() for p in LORA_PARAMS):,} new trainable parameters")
    print(f"trainable params {train_n/1e6:7.2f} M")
if WAVLM_EVAL:
    print("TEAM: WavLM stays in eval mode while training (no dropout, layer-drop or masking)")
'''

TRAIN_OLD1 = "    model.train(); t0 = time.time(); tot = n = correct = seen = skipped = 0\n"
TRAIN_NEW1 = TRAIN_OLD1 + ("    if WAVLM_EVAL:                    # ABDELLAH: no WavLM dropout, layer-drop or masking\n"
                           "        _wavlm_module().eval()\n")
TRAIN_OLD2 = "        model.train()\n\nprint(\"done\")"
TRAIN_NEW2 = ("        model.train()\n        if WAVLM_EVAL:\n            _wavlm_module().eval()\n\nprint(\"done\")")

LMFT = r'''
# ==================================================================
# MOHAMED (LMFT_EPOCHS > 0): large-margin fine-tuning. A few more epochs on 3 s clips with a larger
# AAM margin and a small learning rate. The model before this step is kept and tested too.
# ==================================================================
import math

LMFT_HISTORY, PRE_LMFT, lmft_minutes = [], None, 0.0
if LMFT_EPOCHS > 0:
    PRE_LMFT = copy.deepcopy(model.state_dict())
    _m = LMFT_MARGIN
    loss_fn.margin, loss_fn.cos_m, loss_fn.sin_m = _m, math.cos(_m), math.sin(_m)
    loss_fn.th, loss_fn.mm = math.cos(math.pi - _m), math.sin(math.pi - _m) * _m
    lmft_dl = torch.utils.data.DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=2,
                                          drop_last=True, pin_memory=True)   # 3 s clips, no mixing
    for _g in opt.param_groups:
        _g["lr"] = 2e-5
    for _ep in range(LMFT_EPOCHS):
        model.train()
        if WAVLM_EVAL:
            _wavlm_module().eval()
        t0 = time.time(); tot = n = correct = seen = skipped = 0
        for wav, lab in lmft_dl:
            wav, lab = wav.to(DEVICE, non_blocking=True), lab.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with autocast(DEVICE, dtype=AMP_DTYPE, enabled=AMP):
                emb = model(wav)
            loss, logits = loss_fn(emb.float(), lab)
            if not torch.isfinite(loss):
                skipped += 1
                continue
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            if torch.isfinite(gnorm):
                opt.step()
            else:
                skipped += 1
            tot += loss.item(); n += 1
            correct += (logits.argmax(1) == lab).sum().item(); seen += lab.numel()
        rec = dict(epoch=_ep, loss=tot / max(n, 1), acc=correct / max(seen, 1),
                   mins=(time.time() - t0) / 60, skipped=skipped)
        LMFT_HISTORY.append(rec)
        lmft_minutes += rec["mins"]
        print(f"LMFT epoch {_ep}  loss {rec['loss']:.4f}  acc {rec['acc']:.3f}  margin {_m:g}  "
              f"{rec['mins']:.1f} min" + (f"  (skipped {skipped})" if skipped else ""))
    torch.save({'model': model.state_dict(), 'config': CONFIG, 'lmft_history': LMFT_HISTORY},
               f"{CKPT_DIR}/{RUN_NAME}.pt")
else:
    print("no large-margin fine-tuning in this run")
'''

SYS_MD = r'''
## 6c. The team's "before and after" on the same trials

Large-margin fine-tuning is compared with the same model before it; AS-norm with the raw scores of
the same embeddings. For AS-norm, the normalised scores are the main result.'''

SYS = r'''
_team_names = (["lmft", "before_lmft"] if LMFT_EPOCHS > 0 else []) + (["asnorm", "raw"] if ASNORM else [])


def _crops_of(paths, seconds):
    want = int(seconds * SR)
    out = np.zeros((len(paths), want), dtype=np.float32)
    for i, p in enumerate(paths):
        w, _ = sf.read(p, dtype='float32')
        if len(w) < want:
            w = np.pad(w, (0, want - len(w)))
        s0 = (len(w) - want) // 2
        out[i] = w[s0:s0 + want]
    return out


def as_norm(E, C, top_k=200):
    """Adaptive symmetric score normalisation. E: test embeddings, C: cohort (both normalised)."""
    S = E @ C.T                                         # every test clip against every cohort clip
    k = min(top_k, C.shape[0])
    top = torch.topk(S, k, dim=1).values
    mu, sd = top.mean(1), top.std(1) + 1e-6
    raw = (E[pair_a] * E[pair_b]).sum(1)
    return 0.5 * ((raw - mu[pair_a]) / sd[pair_a] + (raw - mu[pair_b]) / sd[pair_b]), raw


if _team_names:
    COHORT = [by_spk[s][k] for s in train_spk for k in (0, 1) if k < len(by_spk[s])]
    for _n in _team_names:
        SYSTEMS[_n], SYS_EER[_n], SYS_SECONDS[_n] = {}, {}, 0.0
    if LMFT_EPOCHS > 0:
        _after = copy.deepcopy(model.state_dict())
    for sec in (1.0, 2.0, 3.0):
        crops = load_crops(sec)
        if LMFT_EPOCHS > 0:
            _t = time.time(); E = _embed_system(crops); SYS_SECONDS["lmft"] += time.time() - _t
            SYSTEMS["lmft"][str(sec)] = (E[pair_a] * E[pair_b]).sum(1).numpy().tolist()
            model.load_state_dict(PRE_LMFT)
            _t = time.time(); E = _embed_system(crops); SYS_SECONDS["before_lmft"] += time.time() - _t
            SYSTEMS["before_lmft"][str(sec)] = (E[pair_a] * E[pair_b]).sum(1).numpy().tolist()
            model.load_state_dict(_after)
        if ASNORM:
            _t = time.time()
            E = _embed_system(crops)
            C = _embed_system(_crops_of(COHORT, sec))       # the cohort at the SAME length as the test
            s_norm, s_raw = as_norm(E, C)
            SYS_SECONDS["asnorm"] += time.time() - _t
            SYSTEMS["asnorm"][str(sec)] = s_norm.numpy().tolist()
            SYSTEMS["raw"][str(sec)] = s_raw.numpy().tolist()
            # AS-norm is this run's main result: replace the main scores with the normalised ones
            results[sec] = (compute_eer(s_norm.numpy(), pair_y)[0] * 100, compute_min_dcf(s_norm.numpy(), pair_y))
            SCORES[sec] = (s_norm.numpy().tolist(), pair_y.tolist())
        for _n in _team_names:
            SYS_EER[_n][str(sec)] = compute_eer(np.array(SYSTEMS[_n][str(sec)]), pair_y)[0] * 100
        del crops
    print("EER (%) before and after, batched evaluation")
    print(f"  {'system':12s} |    1 s |    2 s |    3 s")
    for _n in _team_names:
        print(f"  {_n:12s} | " + " | ".join(f"{SYS_EER[_n][str(t)]:6.2f}" for t in (1.0, 2.0, 3.0)))
    if ASNORM:
        print(f"\nAS-norm: cohort of {len(COHORT)} training clips, top 200. The main results are now AS-norm:")
        for s in (1.0, 2.0, 3.0):
            print(f"  test {s:.0f} s   EER {results[s][0]:6.2f} %   minDCF {results[s][1]:.4f}")
else:
    print("no before-and-after comparison in this run")
'''

SAVE_OLD = "    systems=SYSTEMS, system_eer=SYS_EER, system_seconds=SYS_SECONDS,\n"
SAVE_NEW = SAVE_OLD + ("    lmft_epochs=LMFT_EPOCHS, lmft_margin=LMFT_MARGIN, lmft_history=LMFT_HISTORY,\n"
                       "    lmft_minutes=lmft_minutes, asnorm=ASNORM, wavlm_eval=WAVLM_EVAL, augment=AUGMENT,\n"
                       "    lora_rank=LORA_RANK, lora_layers=LORA_LAYERS,\n")


def build_master():
    nb = b4.build_master()
    cells = nb["cells"]
    put(cells[0], INTRO)
    cfg = find(cells, "code", "THE ONLY CELL YOU EDIT")
    sub(cfg, b4.HEADER, "#  THE ONLY CELL YOU EDIT.     One run = one team recipe.")
    sub(cfg, CFG_AFTER, CFG_AFTER + CFG_INSERT)
    sub(cfg, ASSERT_AFTER, ASSERT_AFTER + ASSERT_INSERT)
    sub(cfg, RUN_OLD, RUN_NEW)
    sub(cfg, EXTRAS_OLD, EXTRAS_NEW)
    sub(cfg, CFGD_OLD, CFGD_NEW)

    data = find(cells, "code", "class SpeakerDataset")
    sub(data, AUG_BEFORE, AUG_FN + AUG_BEFORE)
    sub(data, RET_OLD, RET_NEW)

    s4cell = find(cells, "code", "STAGE 4: several heads on ONE frozen WavLM pass")
    cells.insert(cells.index(s4cell) + 1, new_code(TEAM_MODEL))

    train = find(cells, "code", "PEAK_LR = 2e-4")
    sub(train, TRAIN_OLD1, TRAIN_NEW1)
    sub(train, TRAIN_OLD2, TRAIN_NEW2)

    resume = find(cells, "code", "OPTIONAL -- only after a disconnect")
    cells.insert(cells.index(resume) + 1, new_code(LMFT))

    summ = find(cells, "markdown", "## 7. Summary")
    i = cells.index(summ)
    cells[i:i] = [new_md(SYS_MD), new_code(SYS)]

    save = find(cells, "code", "summary = dict(")
    sub(save, SAVE_OLD, SAVE_NEW)
    for k, c in enumerate(cells):
        c["id"] = f"cell{k:02d}"
    return nb


def _sub(s, pattern, repl):
    new, n = re.subn(pattern, repl, s, flags=re.M)
    assert n == 1, f"expected exactly one match for {pattern!r}, found {n}"
    return new


def make(master, person, label, opts, what, hours):
    nb = copy.deepcopy(master)
    name = s3.PEOPLE[person]
    cells = nb["cells"]
    cfg = find(cells, "code", "THE ONLY CELL YOU EDIT")
    s = text(cfg)
    s = s.replace("#  THE ONLY CELL YOU EDIT.     One run = one team recipe.",
                  f"#  PRESET for {name} (team, {label}). Do not edit anything.   One run = one team recipe.")
    for key, val in opts.items():
        s = _sub(s, rf"^({key}\s*=\s*)[^\s#]+", lambda m, v=val: m.group(1) + repr(v))
    cfg["source"] = s.splitlines(keepends=True)
    rn = run_name(opts)
    banner = [
        f"> **This copy is preset for {name}: {label}** ({what}).",
        "> Do not edit anything. GPU **T4**, Internet **On**, attach `bacnguyenne/librispeech-train-clean-100`.",
        "> **Click Save Version -> Save & Run All (Commit).** Plain Run All loses the results file.",
        f"> Expect about {hours} hours (an estimate). Then download **`results_{rn}.json`** from the "
        "version's Output tab and put it in `Implementation/results/team/`.",
    ]
    cells[0]["source"] = ("\n".join(banner) + "\n\n" + text(cells[0])).splitlines(keepends=True)
    return nb


def readme():
    """notebooks/stage4/README.md: everybody's notebooks, Abdelali's three and the team's six."""
    rows = []
    for p, l, h, e, st, w, hr in b4.ASSIGNMENTS:
        rows.append(f"| {s3.PEOPLE[p]} | `{p}/{b4.file_name(l, h, e, st)}` | {w} | about {hr} h | "
                    f"`results_{b4.run_name(h, e, st)}.json` | `results/stage4/` |")
    for p, l, o, w, h in ASSIGNMENTS:
        rows.append(f"| {s3.PEOPLE[p]} | `{p}/{file_name(o)}` | {w} | about {h} h | "
                    f"`results_{run_name(o)}.json` | `results/team/` |")
    return "\n".join([
        "# Stage 4: everyone's notebooks", "",
        "One folder per person, each with its own short `README.md`. The notebooks are generated by "
        "`scripts/build/build_stage4_notebooks.py` (Abdelali's three: training variance) and "
        "`scripts/build/build_team_notebooks.py` (the six one-switch contributions). Do not edit them by hand.", "",
        "| Person | Notebook | What it is | Time (T4, estimate) | Result file | Goes in |",
        "|---|---|---|---|---|---|", *rows, "",
        "Plan, the rule fixed before any result, and the odds: "
        "[`docs/plan/STAGE4_PLAN.md`](../../docs/plan/STAGE4_PLAN.md).", "",
        "Every run: Kaggle, GPU **T4**, Internet **On**, attach `bacnguyenne/librispeech-train-clean-100`, then "
        "**Save Version, Save & Run All (Commit)**. Then `python scripts/aggregate_stage4.py results/stage4` "
        "and `python scripts/aggregate_team.py results/team`.", ""])


def main():
    master = build_master()
    MASTER.write_text(json.dumps(master, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {MASTER.relative_to(ROOT).as_posix()}: {len(master['cells'])} cells")
    wanted = set()
    for a in ASSIGNMENTS:
        path = OUT / a[0] / file_name(a[2])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(make(master, *a), indent=1, ensure_ascii=False), encoding="utf-8")
        wanted.add(path.resolve())
        print(f"wrote {path.relative_to(ROOT).as_posix()}")
    for stale in OUT.glob("*/team_*.ipynb"):                 # only this builder's own files
        if stale.resolve() not in wanted:
            stale.unlink()
    for person in sorted({a[0] for a in ASSIGNMENTS}):
        items = [(file_name(o), w, h, f"results_{run_name(o)}.json", LOOK[l])
                 for p, l, o, w, h in ASSIGNMENTS if p == person]
        b4.write_person_readme(person, items, MASTER.name, "team")
    (OUT / "README.md").write_text(readme(), encoding="utf-8")


if __name__ == "__main__":
    main()
