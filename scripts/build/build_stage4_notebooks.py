"""Build the Stage 4 notebook (training variance, Abdelali's three contributions) and its copies.

Why a Stage 4. Stages 2 and 3 found no recipe that beats a well-trained control. What our own data
does show is that ONE trained model carries a large random component at 1 s: two seeds of the same
recipe, averaged, give 6.20 % at 1 s against 7.85 and 7.51 for the single models
(docs/report/PHASE_A_REVIEW.md, section 14). Stage 4 turns that into three contributions:

  * EMA_DECAY   keep an exponential moving average of the weights while training, and test it:
                an ensemble-like model at single-model cost                       (contribution 1)
  * N_HEADS     train several heads on ONE frozen WavLM pass and test their average: an ensemble
                whose expensive part (WavLM, 95 M parameters) runs once            (contribution 2)
  * STUDENT     one extra head learns from the heads' average while they train (online ensemble
                distillation): ensemble knowledge in a single model                 (contribution 3)

This script builds on the Stage 3 master (build_stage3_notebooks.build_master), whose default is
proven to reproduce the Stage 2 control exactly. With every Stage 4 option off, this notebook is
the Stage 3 notebook (tests/smoke_test_stage4.py checks that the scores are identical).

    python scripts/build/build_stage4_notebooks.py       (from the Implementation folder)
"""
import copy
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import build_stage3_notebooks as s3  # noqa: E402

ROOT = s3.ROOT
MASTER = ROOT / "notebooks" / "VAM_ECAPA_Stage4_Kaggle.ipynb"
OUT = ROOT / "notebooks" / "stage4"
BASE_SEED = s3.BASE_SEED

# (person, label, N_HEADS, EMA_DECAY, STUDENT, what it is, hours on a T4 (estimate))
ASSIGNMENTS = [
    ("abdelali", "ema", 1, 0.999, 0.0,
     "contribution 1: weight averaging (EMA) of a single model", 2),
    ("abdelali", "heads4", 4, 0.0, 0.0,
     "contribution 2: four heads on one shared frozen WavLM, tested as their average", 3.5),
    ("abdelali", "student", 4, 0.0, 1.0,
     "contribution 3: four heads plus a student head that learns from their average", 4),
]

LOOK = {'ema': 'a line `STAGE4: EMA of N weight tensors, decay 0.999`; the final results are the averaged weights, and section 6b prints averaged against raw weights.', 'heads4': '`STAGE4: 4 heads on one WavLM.  main result = ensemble`; section 6b prints every head, the ensemble and the time each takes.', 'student': '`STAGE4: 4 heads + a student on one WavLM.  main result = student`; each epoch line ends with `student-dist`, which should fall.'}

HEADER_S3 = "#  THE ONLY CELL YOU EDIT.     One run = one Stage 3 recipe."
HEADER = "#  THE ONLY CELL YOU EDIT.     One run = one Stage 4 recipe."


def run_name(heads, ema, student):
    """Same formula as the notebook's configuration cell (mixed clips, no archive, seed 1234)."""
    name = "mixed_novam"
    if heads > 1:
        name += f"_heads{heads}"
    if student > 0:
        name += "_student"
    if ema > 0:
        name += "_ema"
    return name


def file_name(label, heads, ema, student):
    return f"stage4_{run_name(heads, ema, student)}.ipynb"


text, put, find, sub = s3.text, s3.put, s3.find, s3.sub


def new_code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(keepends=True)}


def new_md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)}


INTRO = r'''
# VAM-ECAPA, Stage 4: one model carries a lot of luck. Three ways to remove it

Stages 2 and 3 found no recipe that beats a well-trained control. What our data **does** show is
that one trained model carries a large random component at 1 s. Two seeds of the same recipe
(mixed 1-3 s clips, no archive), averaged, give **6.20 % at 1 s** against 7.85 and 7.51 for the
single models. Stage 4 tries to capture that gain cheaply.

| run | `N_HEADS` | `EMA_DECAY` | `STUDENT` | what it tests | file |
|---|---|---|---|---|---|
| contribution 1 | 1 | 0.999 | 0.0 | the averaged weights of ONE model | `results_mixed_novam_ema.json` |
| contribution 2 | 4 | 0.0 | 0.0 | four heads on one shared WavLM, averaged | `results_mixed_novam_heads4.json` |
| contribution 3 | 4 | 0.0 | 1.0 | a single student head taught by the four | `results_mixed_novam_heads4_student.json` |

**How the heads work.** WavLM is frozen, so it is computed **once** per batch and every head (layer
weights, Transformer, ECAPA-TDNN, its own AAM classifier) reads the same features. The heads start
from different random weights, so they make different errors. At test time the ensemble is the
average of the heads' normalised embeddings. The notebook times each system, so the cost of the
ensemble against one head is measured, not guessed.

**The student** is one more head. It has its own AAM loss, plus
`STUDENT x (1 - cosine(student embedding, average of the heads' embeddings))`, with the heads'
average held fixed (no gradient). Unlike the Stage 3 consistency loss, the teacher is a better,
separate model, not the student itself.

**Every system is also tested on its own** (each head, the ensemble, the student, the raw and the
averaged weights), on the same 8,000 trials, and saved in the results file.

## How to run it

1. Use your preset copy in `notebooks/stage4/<your name>/`. Do not edit anything.
2. Settings: Accelerator **GPU T4** (one GPU is enough), Internet **On**. Add Data:
   `bacnguyenne/librispeech-train-clean-100`.
3. **Save Version -> Save & Run All (Commit).** Only a committed run keeps its results file.
4. Check the fingerprints: `5d7e7a109892` and `d3cf7dfe856e`.
5. When it finishes, download **`results_<run name>.json`** from the version's Output tab and put it
   in `Implementation/results/stage4/`.
'''

CONFIG_INSERT_AFTER = "                        # speed, and each version counts as a new speaker\n"
CONFIG_INSERT = '''N_HEADS       = 1       # STAGE 4: heads trained together on ONE frozen WavLM pass,
                        # tested as the average of their embeddings. 1 = one model
EMA_DECAY     = 0.0     # STAGE 4: > 0 keeps an exponential moving average of the
                        # weights and tests it (needs N_HEADS = 1). 0.0 = off
STUDENT       = 0.0     # STAGE 4: > 0 adds a student head that learns from the heads'
                        # average (needs N_HEADS >= 2). The number is its loss weight
'''

RUN_OLD = 'if TRAIN_SEED != SEED:\n    RUN_NAME += f"_seed{TRAIN_SEED}"\n'
RUN_NEW = '''if N_HEADS > 1:
    RUN_NAME += f"_heads{N_HEADS}"
if STUDENT > 0:
    RUN_NAME += "_student"
if EMA_DECAY > 0:
    RUN_NAME += "_ema"
if TRAIN_SEED != SEED:
    RUN_NAME += f"_seed{TRAIN_SEED}"
'''

ASSERT_OLD = "ARCHIVE_KIND = "
ASSERT_NEW = '''assert N_HEADS >= 1 and EMA_DECAY >= 0 and STUDENT >= 0
assert EMA_DECAY < 1, "EMA_DECAY must be below 1 (0.999 is a typical value)"
assert not (EMA_DECAY > 0 and N_HEADS > 1), "EMA is set up for a single model: use N_HEADS = 1"
assert STUDENT == 0 or N_HEADS >= 2, "the student learns from several heads: N_HEADS >= 2"
assert not ((N_HEADS > 1 or STUDENT > 0) and (USE_ARCHIVE or GATE)), \\
    "the extra heads are built without the archive: keep USE_ARCHIVE = False"
assert not ((N_HEADS > 1 or STUDENT > 0) and (CONSISTENCY > 0)), \\
    "combine the heads with the plain recipe only: keep CONSISTENCY = 0.0"
MULTI = N_HEADS > 1 or STUDENT > 0

ARCHIVE_KIND = '''

EXTRAS_OLD = 'EXTRAS_DESC = ", ".join(_extras) or "none (the plain control recipe)"\n'
EXTRAS_NEW = '''if N_HEADS > 1:
    _extras.append(f"{N_HEADS} heads on one shared WavLM, tested as their average")
if STUDENT > 0:
    _extras.append(f"a student head taught by the heads' average (weight {STUDENT:g})")
if EMA_DECAY > 0:
    _extras.append(f"EMA of the weights (decay {EMA_DECAY:g}), tested as the main result")
EXTRAS_DESC = ", ".join(_extras) or "none (the plain control recipe)"
'''

CFGDICT_OLD = "              speed_perturb=SPEED_PERTURB)\n"
CFGDICT_NEW = ("              speed_perturb=SPEED_PERTURB, n_heads=N_HEADS, ema_decay=EMA_DECAY,\n"
               "              student=STUDENT)\n")

STAGE4_MODEL = r'''
# ==================================================================
# STAGE 4: several heads on ONE frozen WavLM pass, an optional student, an optional EMA.
# With N_HEADS = 1, STUDENT = 0 and EMA_DECAY = 0 this cell changes nothing.
# ==================================================================
import copy
import torch.nn as nn
import torch.nn.functional as F
from vam_ecapa_impl import TVAMSP, ECAPA_TDNN


class SVHead(nn.Module):
    """Everything after WavLM: layer weights, Transformer (no archive), ECAPA-TDNN."""

    def __init__(self, n_layers, d=768, emb_dim=192, from_model=None):
        super().__init__()
        if from_model is not None:            # head 0 IS the model built above (same start)
            self.layer_weights = from_model.frontend.layer_weights
            self.tvamsp, self.encoder = from_model.tvamsp, from_model.encoder
        else:
            self.layer_weights = nn.Parameter(torch.zeros(n_layers))
            self.tvamsp = TVAMSP(d, n_archives=4, archive_len=149, use_archive=False, gate=False)
            self.encoder = ECAPA_TDNN(d, emb_dim=emb_dim)

    def forward(self, stacked):               # stacked: (layers, B, T, D)
        w = F.softmax(self.layer_weights.to(stacked.dtype), dim=0)
        return self.encoder(self.tvamsp((stacked * w.view(-1, 1, 1, 1)).sum(dim=0)))


class MultiHeadSV(nn.Module):
    """K heads read the same frozen WavLM features. mode: 'ensemble', 'student' or a head index."""

    def __init__(self, base, n_heads, student):
        super().__init__()
        self.wavlm = base.frontend.wavlm
        n_layers = base.frontend.n_layers
        self.n_layers = n_layers
        self.heads = nn.ModuleList([SVHead(n_layers, from_model=base)]
                                   + [SVHead(n_layers) for _ in range(n_heads - 1)])
        self.student = SVHead(n_layers) if student else None
        self.mode = "ensemble"

    def hidden(self, wav):
        with torch.no_grad():
            out = self.wavlm(wav, output_hidden_states=True)
        stacked = torch.stack(out.hidden_states, dim=0)
        assert stacked.shape[0] == self.n_layers, "WavLM returned a different number of layers"
        return stacked

    def all_embs(self, wav):
        """Training: every head's embedding and the student's, from ONE WavLM pass."""
        stacked = self.hidden(wav)
        return ([h(stacked) for h in self.heads],
                self.student(stacked) if self.student is not None else None)

    def forward(self, wav):
        stacked = self.hidden(wav)
        if isinstance(self.mode, int):
            return self.heads[self.mode](stacked)
        if self.mode == "student":
            return self.student(stacked)
        embs = [F.normalize(h(stacked).float(), dim=1) for h in self.heads]
        return torch.stack(embs).mean(dim=0)


class EMA:
    """Exponential moving average of a model's weights and float buffers (WavLM skipped: frozen)."""

    SKIP = ("frontend.wavlm.", "wavlm.")

    def __init__(self, module, decay):
        self.decay, self.n = decay, 0
        self.shadow = {k: v.detach().clone() for k, v in module.state_dict().items()
                       if v.dtype.is_floating_point and not k.startswith(self.SKIP)}

    @torch.no_grad()
    def update(self, module):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))      # short warm-up, as in common EMA code
        sd = module.state_dict()
        for k, v in self.shadow.items():
            v.mul_(d).add_(sd[k].detach(), alpha=1 - d)

    @torch.no_grad()
    def swap(self, module):
        """Exchange the model's weights with the averaged ones (call twice to swap back)."""
        sd = module.state_dict()
        for k, v in self.shadow.items():
            tmp = sd[k].detach().clone()
            sd[k].copy_(v)
            v.copy_(tmp)


head_losses = [loss_fn]
student_loss_fn = None
CLIP_GROUPS = None
if MULTI:
    model = MultiHeadSV(model, N_HEADS, STUDENT > 0).to(DEVICE)
    head_losses += [AAMSoftmax(192, N_CLASSES, margin=0.2, scale=30.0).to(DEVICE)
                    for _ in range(N_HEADS - 1)]
    if STUDENT > 0:
        student_loss_fn = AAMSoftmax(192, N_CLASSES, margin=0.2, scale=30.0).to(DEVICE)
    # Gradients are clipped PER HEAD, to 1.0 each, so each head trains like the single control
    # model. Clipping all heads together would shrink every head's step as heads are added.
    CLIP_GROUPS = [[p for p in h.parameters() if p.requires_grad] + list(lf.parameters())
                   for h, lf in zip(model.heads, head_losses)]
    if STUDENT > 0:
        CLIP_GROUPS.append([p for p in model.student.parameters() if p.requires_grad]
                           + list(student_loss_fn.parameters()))
    MAIN_MODE = "student" if STUDENT > 0 else "ensemble"
    model.mode = MAIN_MODE
    trainable = ([p for p in model.parameters() if p.requires_grad]
                 + [p for lf in head_losses for p in lf.parameters()]
                 + (list(student_loss_fn.parameters()) if student_loss_fn is not None else []))
    total = sum(p.numel() for p in model.parameters())
    train_n = sum(p.numel() for p in trainable)
    print(f"STAGE 4: {N_HEADS} heads" + (" + a student" if STUDENT > 0 else "")
          + f" on one WavLM.  main result = {MAIN_MODE}")
    print(f"total params     {total/1e6:7.1f} M")
    print(f"trainable params {train_n/1e6:7.1f} M")

ema = EMA(model, EMA_DECAY) if EMA_DECAY > 0 else None
if ema is not None:
    print(f"STAGE 4: EMA of {len(ema.shadow)} weight tensors, decay {EMA_DECAY:g}")
'''

FWD_OLD = ("        with autocast(DEVICE, dtype=AMP_DTYPE, enabled=AMP):\n"
           "            emb = model(wav)\n"
           "        # The loss is computed OUTSIDE autocast: AAM-Softmax needs fp32.\n"
           "        loss, logits = loss_fn(emb.float(), lab)\n"
           "        aam = loss                        # the classification loss, kept apart for the printout\n")
FWD_NEW = '''        with autocast(DEVICE, dtype=AMP_DTYPE, enabled=AMP):
            if MULTI:
                head_embs, stud_emb = model.all_embs(wav)   # ONE WavLM pass for every head
                emb = head_embs[0]
            else:
                emb = model(wav)
        # The loss is computed OUTSIDE autocast: AAM-Softmax needs fp32.
        loss, logits = loss_fn(emb.float(), lab)
        aam = loss                        # the classification loss, kept apart for the printout
        if MULTI:                         # STAGE 4: every other head has its own AAM loss
            for _lf, _e in zip(head_losses[1:], head_embs[1:]):
                loss = loss + _lf(_e.float(), lab)[0]
            if stud_emb is not None:      # the student: its own AAM + pull towards the heads' average
                with torch.no_grad():
                    _teach = F.normalize(torch.stack(
                        [F.normalize(e.float(), dim=1) for e in head_embs]).mean(0), dim=1)
                stud_dist = (1.0 - F.cosine_similarity(stud_emb.float(), _teach, dim=1)).mean()
                loss = loss + student_loss_fn(stud_emb.float(), lab)[0] + STUDENT * stud_dist
'''

CLIP_OLD = "        gnorm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)\n"
CLIP_NEW = '''        if MULTI:                         # STAGE 4: clip each head to 1.0, like the single model
            gnorm = torch.stack([torch.nn.utils.clip_grad_norm_(g, 1.0).float()
                                 for g in CLIP_GROUPS]).sum()
        else:
            gnorm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
'''

STEP_OLD = "        if torch.isfinite(gnorm):\n            opt.step()\n"
STEP_NEW = ("        if torch.isfinite(gnorm):\n            opt.step()\n"
            "            if ema is not None:           # STAGE 4: update the averaged weights\n"
            "                ema.update(model)\n")

INIT_OLD = "    cons_tot = cons_n = 0\n"
INIT_NEW = "    cons_tot = cons_n = 0\n    stud_tot = stud_n = 0\n"
TOT_OLD = "        if has_teacher:\n            cons_tot += cons.item(); cons_n += 1\n"
TOT_NEW = (TOT_OLD + "        if MULTI and stud_emb is not None:\n"
           "            stud_tot += stud_dist.item(); stud_n += 1\n")
REC_OLD = "               cons=cons_tot / max(cons_n, 1))\n"
REC_NEW = ("               cons=cons_tot / max(cons_n, 1),\n"
           "               student=stud_tot / max(stud_n, 1))\n")
PRINT_OLD = "          + (f\"  cons {rec['cons']:.3f}\" if CONSISTENCY > 0 else \"\")\n"
PRINT_NEW = (PRINT_OLD + "          + (f\"  student-dist {rec['student']:.3f}\" if STUDENT > 0 else \"\")\n")

EMA_EVAL = r'''
# STAGE 4: with EMA, the AVERAGED weights are the main result. The raw weights are kept and are
# tested too, in the "every system on its own" cell below.
if ema is not None:
    ema.swap(model)
    print("testing the EMA (averaged) weights as the main result")
else:
    print("no EMA in this run")
'''

SYSTEMS_MD = r'''
## 6b. Stage 4: every system on its own

Each head, the ensemble and the student (or the raw and the averaged weights) on the same 8,000
trials, with the time each one takes to embed every test clip. The ensemble's time against one
head's is the measured cost of the ensemble.'''

SYSTEMS = r'''
import time as _time

SYSTEMS, SYS_EER, SYS_SECONDS = {}, {}, {}
if MULTI:
    _names = ([f"head{k}" for k in range(N_HEADS)] + ["ensemble"]
              + (["student"] if STUDENT > 0 else []))
elif ema is not None:
    _names = ["ema", "raw"]
else:
    _names = []


@torch.no_grad()
def _embed_system(crops, bs=64):
    model.eval()
    out = []
    for i in range(0, len(crops), bs):
        t = torch.from_numpy(crops[i:i + bs]).to(DEVICE)
        with autocast(DEVICE, dtype=AMP_DTYPE, enabled=AMP):
            e = model(t)
        out.append(torch.nn.functional.normalize(e.float(), dim=1).cpu())
    return torch.cat(out)


if _names:
    for _n in _names:
        SYSTEMS[_n], SYS_EER[_n], SYS_SECONDS[_n] = {}, {}, 0.0
    for sec in (1.0, 2.0, 3.0):
        crops = load_crops(sec)
        for _n in _names:
            if MULTI:
                model.mode = int(_n[4:]) if _n.startswith("head") else _n
            if _n == "raw":
                ema.swap(model)           # raw weights in
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            _t = _time.time()
            E = _embed_system(crops)
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            SYS_SECONDS[_n] += _time.time() - _t
            if _n == "raw":
                ema.swap(model)           # averaged weights back
            s = (E[pair_a] * E[pair_b]).sum(1).numpy()
            SYSTEMS[_n][str(sec)] = s.tolist()
            SYS_EER[_n][str(sec)] = compute_eer(s, pair_y)[0] * 100
        del crops
    if MULTI:
        model.mode = MAIN_MODE
    print("EER (%) of every system, batched evaluation")
    print(f"  {'system':10s} |    1 s |    2 s |    3 s | embed time")
    for _n in _names:
        row = " | ".join(f"{SYS_EER[_n][str(t)]:6.2f}" for t in (1.0, 2.0, 3.0))
        print(f"  {_n:10s} | {row} | {SYS_SECONDS[_n]:6.1f} s")
    _main = MAIN_MODE if MULTI else "ema"
    _gap = max(abs(SYS_EER[_main][str(t)] - results[t][0]) for t in (1.0, 2.0, 3.0))
    print(f"\ncheck: the batched '{_main}' against the main results above differ by at most {_gap:.2f} points")
    if MULTI:
        print(f"cost: the ensemble takes {SYS_SECONDS['ensemble'] / max(SYS_SECONDS['head0'], 1e-9):.2f}x "
              "the time of one head (WavLM runs once in both)")
else:
    print("one model, no EMA: nothing extra to test.")
'''

SAVE_OLD = "    train_seed=TRAIN_SEED, consistency=CONSISTENCY, speed_perturb=SPEED_PERTURB,\n"
SAVE_NEW = (SAVE_OLD + "    n_heads=N_HEADS, ema_decay=EMA_DECAY, student=STUDENT,\n"
            "    systems=SYSTEMS, system_eer=SYS_EER, system_seconds=SYS_SECONDS,\n")


def build_master():
    nb = s3.build_master()
    cells = nb["cells"]
    put(cells[0], INTRO)

    cfg = find(cells, "code", "THE ONLY CELL YOU EDIT")
    sub(cfg, HEADER_S3, HEADER)
    sub(cfg, CONFIG_INSERT_AFTER, CONFIG_INSERT_AFTER + CONFIG_INSERT)
    sub(cfg, RUN_OLD, RUN_NEW)
    sub(cfg, ASSERT_OLD, ASSERT_NEW)
    sub(cfg, EXTRAS_OLD, EXTRAS_NEW)
    sub(cfg, CFGDICT_OLD, CFGDICT_NEW)

    model_cell = find(cells, "code", "from vam_ecapa_impl import VAMECAPA")
    cells.insert(cells.index(model_cell) + 1, new_code(STAGE4_MODEL))

    train = find(cells, "code", "PEAK_LR = 2e-4")
    for old, new in ((FWD_OLD, FWD_NEW), (CLIP_OLD, CLIP_NEW), (STEP_OLD, STEP_NEW),
                     (INIT_OLD, INIT_NEW), (TOT_OLD, TOT_NEW), (REC_OLD, REC_NEW),
                     (PRINT_OLD, PRINT_NEW)):
        sub(train, old, new)

    ev = find(cells, "code", "def embed_file")
    cells.insert(cells.index(ev), new_code(EMA_EVAL))

    summ_md = find(cells, "markdown", "## 7. Summary")
    i = cells.index(summ_md)
    cells[i:i] = [new_md(SYSTEMS_MD), new_code(SYSTEMS)]

    save = find(cells, "code", "summary = dict(")
    sub(save, SAVE_OLD, SAVE_NEW)

    for k, c in enumerate(cells):
        c["id"] = f"cell{k:02d}"
    return nb


def _sub(s, pattern, repl):
    new, n = re.subn(pattern, repl, s, flags=re.M)
    assert n == 1, f"expected exactly one match for {pattern!r}, found {n}"
    return new


def make(master, person, label, heads, ema, student, what, hours):
    nb = copy.deepcopy(master)
    name = s3.PEOPLE[person]
    cells = nb["cells"]
    cfg = find(cells, "code", "THE ONLY CELL YOU EDIT")
    s = text(cfg)
    assert HEADER in s
    s = s.replace(HEADER, f"#  PRESET for {name} (stage 4, {label}). Do not edit anything.   "
                          "One run = one Stage 4 recipe.")
    s = _sub(s, r"^(N_HEADS\s*=\s*)\d+(\s+#)", lambda m: m.group(1) + str(heads) + m.group(2))
    s = _sub(s, r"^(EMA_DECAY\s*=\s*)[0-9.]+(\s+#)", lambda m: m.group(1) + repr(float(ema)) + m.group(2))
    s = _sub(s, r"^(STUDENT\s*=\s*)[0-9.]+(\s+#)", lambda m: m.group(1) + repr(float(student)) + m.group(2))
    cfg["source"] = s.splitlines(keepends=True)
    rn = run_name(heads, ema, student)
    banner = [
        f"> **This copy is preset for {name}: stage 4, {label}** ({what}).",
        "> Do not edit anything. GPU **T4**, Internet **On**, attach the dataset",
        "> `bacnguyenne/librispeech-train-clean-100`.",
        "> **Click Save Version -> Save & Run All (Commit).** Plain Run All does not keep your",
        f"> results file once the page is closed. Expect about {hours} hours (an estimate).",
        f"> When it finishes, download **`results_{rn}.json`** from the version's Output tab and put "
        "it in `Implementation/results/stage4/`.",
    ]
    intro = cells[0]
    intro["source"] = ("\n".join(banner) + "\n\n" + text(intro)).splitlines(keepends=True)
    return nb


def person_readme(person, items, master_name, results_dir):
    """A short README for one person's folder. items: (file, what, hours, result file, what to look for)."""
    name = s3.PEOPLE[person]
    lines = [f"# {name}: your notebooks", "",
             f"Each notebook below is a ready-to-run copy of `../../{master_name}` with its settings "
             "already filled in. **Do not edit anything in them.** They are generated by "
             "`scripts/build/`, and any edit is lost when they are rebuilt.", "",
             "| Notebook | What it tests | Time (T4, estimate) | Result file |",
             "|---|---|---|---|"]
    for f, what, hrs, res, _ in items:
        lines.append(f"| `{f}` | {what} | about {hrs} h | `{res}` |")
    lines += ["", "## How to run one", "",
              "1. Kaggle: **New Notebook, File, Import Notebook**, choose the file.",
              "2. Settings: Accelerator **GPU T4**, Internet **On**. **Add Data**: "
              "`bacnguyenne/librispeech-train-clean-100`.",
              "3. **Save Version, Save & Run All (Commit).** Plain Run All loses the result file when you close the page.",
              "4. After a few minutes open the version's **Logs** and check the two fingerprints: "
              "`5d7e7a109892` and `d3cf7dfe856e`. If they differ, cancel and tell Abdelali.",
              f"5. When it finishes: **Versions, the finished version, Output**, download `results_<name>.json` "
              f"into `Implementation/results/{results_dir}/`.", "",
              "## What each log should show", ""]
    for f, _, _, _, look in items:
        lines.append(f"- `{f}`: {look}")
    lines += ["", "Plan, the rule that decides the verdict, and the odds: "
              "[`docs/plan/STAGE4_PLAN.md`](../../../docs/plan/STAGE4_PLAN.md). Run "
              f"`python scripts/aggregate_{'stage4' if results_dir == 'stage4' else 'team'}.py results/{results_dir}` "
              "from `Implementation/` once your files are in.", ""]
    return "\n".join(lines)


def write_person_readme(person, items, master_name, results_dir):
    path = OUT / person / "README.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(person_readme(person, items, master_name, results_dir), encoding="utf-8")
    return path


def main():
    master = build_master()
    MASTER.write_text(json.dumps(master, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {MASTER.relative_to(ROOT).as_posix()}: {len(master['cells'])} cells")
    wanted = set()
    for a in ASSIGNMENTS:
        nb = make(master, *a)
        path = OUT / a[0] / file_name(a[1], a[2], a[3], a[4])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
        wanted.add(path.resolve())
        print(f"wrote {path.relative_to(ROOT).as_posix()}")
    for stale in OUT.glob("*/stage4_*.ipynb"):               # only this builder's own files
        if stale.resolve() not in wanted:
            stale.unlink()
            print(f"removed stale {stale.relative_to(ROOT).as_posix()}")
    for person in sorted({a[0] for a in ASSIGNMENTS}):
        items = [(file_name(l, h, e, st), w, hr, f"results_{run_name(h, e, st)}.json", LOOK[l])
                 for p, l, h, e, st, w, hr in ASSIGNMENTS if p == person]
        write_person_readme(person, items, MASTER.name, "stage4")


if __name__ == "__main__":
    main()
