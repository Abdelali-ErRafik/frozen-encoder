ADAPTER_PATH = Path(CKPT_DIR) / f"{RUN_NAME}.pt"
resume_path = (Path(ADAPTER_CHECKPOINT) if ADAPTER_CHECKPOINT else
               ADAPTER_PATH if RESUME and ADAPTER_PATH.exists() else None)
initial_state = None
if resume_path is not None:
    initial_state = torch.load(resume_path, map_location="cpu", weights_only=False)
    evaluation_keys = {"EVAL_LONG_COHORT", "EVAL_MISMATCHED", "EVAL_BATCH_SIZE"}
    training_config = lambda values: {k: v for k, v in values.items() if k not in evaluation_keys}
    if training_config(initial_state.get("config", {})) != training_config(CONFIG):
        raise ValueError("Adapter training configuration differs")
    expected = dict(method=METHOD, baseline_sha256=BASELINE_FILE_HASH,
                    split_hash=SPLIT_HASH, trials_hash=TRIALS_HASH,
                    train_hash=TRAIN_HASH, val_hash=VAL_HASH)
    for key, value in expected.items():
        if initial_state.get(key) != value:
            raise ValueError(f"Adapter checkpoint {key} differs; do not mix experiments")
if EVALUATION_ONLY and initial_state is None:
    raise FileNotFoundError("Set ADAPTER_CHECKPOINT to the trained new-module checkpoint")

if initial_state is not None:
    PHONE_REVISION = initial_state["feature_signature"]["phone_revision"]
extractor = FrozenFeatures(model)
if initial_state is not None:
    extractor.projection = initial_state["feature_projection"].to(DEVICE)
    if extractor.signature() != initial_state["feature_signature"]:
        raise ValueError("Frozen feature model revision, projection or precision differs")
training_paths = [p for p, _ in train_items]
training_labels = torch.tensor([y for _, y in train_items], dtype=torch.long)
raw_train, train_views = {}, {}
stat_mean = stat_scale = None
if not EVALUATION_ONLY:
    for seconds in (*ADAPTER_TRAIN_SECONDS, 6):
        raw_train[seconds] = stack_records(extractor.all(training_paths, seconds, "train"), training_paths)
    if "stats" in raw_train[6]:
        stat_mean, stat_scale = fit_statistics(raw_train[6])
    train_views = {s: normalize_statistics(v, stat_mean, stat_scale) for s, v in raw_train.items()}
    identity_targets = cross_utterance_targets(train_views[6]["z"], training_labels)
if initial_state is not None:
    stat_mean, stat_scale = initial_state["stat_mean"], initial_state["stat_scale"]

reseed(SEED)  # module initialization must not depend on cache hits or phone-model setup
if METHOD == "phonetic_completion":
    module = PhoneticCompletion()
elif METHOD == "directional_correction":
    if initial_state is not None:
        basis = initial_state["module"]["basis"]
        coefficient_scale = initial_state["module"]["coefficient_scale"]
    else:
        basis, coefficient_scale = fit_direction_basis(
            [train_views[s] for s in ADAPTER_TRAIN_SECONDS], identity_targets)
    module = DirectionalCorrection(basis, coefficient_scale)
elif METHOD == "reconstruction_evidence":
    module = ReconstructionEvidence()
else:
    raise ValueError(METHOD)
module = module.to(DEVICE)
if initial_state is not None:
    module.load_state_dict(initial_state["module"], strict=True)

# Validation uses only held-out utterances from TRAINING speakers.
validation_paths = sorted({p for a, b, _ in validation_trials for p in (a, b)})
validation_views = {}
for seconds in ADAPTER_TRAIN_SECONDS:
    values = stack_records(extractor.all(validation_paths, seconds, "validation"), validation_paths)
    validation_views[seconds] = normalize_statistics(values, stat_mean, stat_scale)
validation_indices = {p: i for i, p in enumerate(validation_paths)}

def move_record(record, indices=None):
    return {k: (v if indices is None else v[indices]).to(DEVICE) for k, v in record.items()}

@torch.no_grad()
def score_pair_tensors(left, right, left_seconds, right_seconds, strength):
    module.eval()
    baseline = (left["z"] * right["z"]).sum(-1)
    if min(left_seconds, right_seconds) >= PROTECT_FROM_SECONDS or strength == 0:
        return baseline, baseline
    if METHOD == "reconstruction_evidence":
        changed = reconstruction_scores(module, left, right, left_seconds, right_seconds, strength)
    else:
        a = corrected_embeddings(module, left, left_seconds, strength)
        b = corrected_embeddings(module, right, right_seconds, strength)
        changed = (a * b).sum(-1)
    if not torch.isfinite(changed).all():
        raise FloatingPointError("Non-finite verification score")
    return baseline, changed

@torch.no_grad()
def score_trials(left_views, right_views, path_indices, pairs, a_seconds, b_seconds, strength):
    base_scores, new_scores = [], []
    for start in range(0, len(pairs), 128):
        batch = pairs[start:start + 128]
        ai = torch.tensor([path_indices[a] for a, _, _ in batch])
        bi = torch.tensor([path_indices[b] for _, b, _ in batch])
        left, right = move_record(left_views, ai), move_record(right_views, bi)
        baseline, changed = score_pair_tensors(left, right, a_seconds, b_seconds, strength)
        if min(a_seconds, b_seconds) >= PROTECT_FROM_SECONDS:
            assert torch.equal(baseline, changed), "Protected long scores changed"
        base_scores.extend(baseline.cpu().tolist())
        new_scores.extend(changed.cpu().tolist())
    return base_scores, new_scores

@torch.no_grad()
def validation_summary(strength):
    result = {}
    for seconds in ADAPTER_TRAIN_SECONDS:
        _, scores = score_trials(validation_views[seconds], validation_views[seconds],
                                 validation_indices, validation_trials, seconds, seconds, strength)
        result[str(seconds)] = metrics(scores, [y for _, _, y in validation_trials])
    return result


class AdapterDataset(torch.utils.data.Dataset):
    def __init__(self):
        self.epoch = 0
        self.by_label = {int(label): torch.where(training_labels == label)[0].tolist()
                         for label in training_labels.unique()}
        self.labels = sorted(self.by_label)

    def __len__(self):
        return len(training_paths) * len(ADAPTER_TRAIN_SECONDS)

    def __getitem__(self, index):
        row, duration_index = divmod(index, len(ADAPTER_TRAIN_SECONDS))
        seconds = ADAPTER_TRAIN_SECONDS[duration_index]
        label = int(training_labels[row])
        rng = random.Random(SEED + self.epoch * 1000003 + index)
        positives = self.by_label[label]
        positive = positives[rng.randrange(len(positives))]
        if positive == row:
            positive = positives[(positives.index(row) + 1) % len(positives)]
        negative_label = rng.choice(self.labels)
        while negative_label == label:
            negative_label = rng.choice(self.labels)
        negative = rng.choice(self.by_label[negative_label])
        observed = {k: v[row] for k, v in train_views[seconds].items()}
        target = {k: v[row] for k, v in train_views[6].items()}
        target["identity"] = identity_targets[row]
        # Return a duration index; each batch is split by duration below.
        # The reconstruction decoder must also see noisy SHORT identity inputs
        # during training; training only on 6s identities would create a mismatch.
        source_seconds = rng.choice((*ADAPTER_TRAIN_SECONDS, 6))
        return (observed, target, label, seconds,
                train_views[source_seconds]["z"][positive], train_views[source_seconds]["z"][negative])


def adapter_loss(observed, target, labels, seconds, positive, negative):
    if METHOD == "reconstruction_evidence":
        return module.training_loss(observed, positive, negative)
    corrected = corrected_embeddings(module, observed, seconds, strength=1.0)
    matching = (1 - (corrected * target["identity"]).sum(-1)).mean()
    # The SAME trained AAM classifier is frozen. Gradients still reach the adapter.
    discriminative, _ = classifier(corrected, labels)
    auxiliary = module.auxiliary_loss(observed, target, seconds)
    anchor = (corrected - observed["z"]).square().sum(-1).mean()
    return matching + IDENTITY_WEIGHT * discriminative + RECON_WEIGHT * auxiliary + ANCHOR_WEIGHT * anchor


history = initial_state["history"] if initial_state else []
chosen_strength = initial_state.get("chosen_strength", 1.0) if initial_state else 1.0
validation_grid = initial_state.get("validation_grid", {}) if initial_state else {}
optimizer = torch.optim.AdamW(module.parameters(), lr=PEAK_LR, weight_decay=WEIGHT_DECAY)
steps_per_epoch = math.ceil(math.ceil(len(training_paths) * len(ADAPTER_TRAIN_SECONDS) / MICRO_BATCH) / ACCUM_STEPS)
total_steps = ADAPTER_EPOCHS * steps_per_epoch

def lr_schedule(step):
    if step < WARMUP:
        return step / max(1, WARMUP)
    return 0.5 * (1 + math.cos(math.pi * min(1, (step - WARMUP) / max(1, total_steps - WARMUP))))

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_schedule)
start_epoch = 0
if initial_state is not None and not EVALUATION_ONLY:
    optimizer.load_state_dict(initial_state["optimizer"])
    scheduler.load_state_dict(initial_state["scheduler"])
    start_epoch = initial_state["epoch"] + 1
    random.setstate(initial_state["python_rng"])
    np.random.set_state(initial_state["numpy_rng"])
    torch.set_rng_state(initial_state["torch_rng"])
    if DEVICE == "cuda":
        torch.cuda.set_rng_state_all(initial_state["cuda_rng"])
elif initial_state is None:
    reseed(SEED)

def save_adapter(epoch):
    # Written immediately after EVERY completed epoch, before validation.
    atomic_save(dict(module=module.state_dict(), optimizer=optimizer.state_dict(),
                     scheduler=scheduler.state_dict(), epoch=epoch, history=history,
                     method=METHOD, config=CONFIG, baseline_sha256=BASELINE_FILE_HASH,
                     baseline_state_sha256=BASELINE_STATE_HASH,
                     split_hash=SPLIT_HASH, trials_hash=TRIALS_HASH,
                     train_hash=TRAIN_HASH, val_hash=VAL_HASH,
                     stat_mean=stat_mean, stat_scale=stat_scale,
                     feature_projection=extractor.projection.detach().cpu(),
                     feature_signature=extractor.signature(),
                     chosen_strength=chosen_strength, validation_grid=validation_grid,
                     python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                     torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state_all() if DEVICE == "cuda" else []), ADAPTER_PATH)

if not EVALUATION_ONLY:
    dataset = AdapterDataset()
    for epoch in range(start_epoch, ADAPTER_EPOCHS):
        dataset.epoch = epoch
        generator = torch.Generator().manual_seed(SEED + epoch)
        loader = torch.utils.data.DataLoader(dataset, batch_size=MICRO_BATCH, shuffle=True,
                                             num_workers=0, generator=generator, drop_last=False)
        module.train()
        model.eval()
        classifier.eval()
        optimizer.zero_grad(set_to_none=True)
        total_loss, seen, started = 0.0, 0, time.time()
        for bi, (observed, target, labels, seconds, positive, negative) in enumerate(loader):
            module.train()
            labels, positive, negative = labels.to(DEVICE), positive.to(DEVICE), negative.to(DEVICE)
            observed, target = move_record(observed), move_record(target)
            loss = torch.zeros((), device=DEVICE)
            for duration in seconds.unique().tolist():
                selected = (seconds == duration).to(DEVICE)
                obs = {k: v[selected] for k, v in observed.items()}
                tgt = {k: v[selected] for k, v in target.items()}
                part = adapter_loss(obs, tgt, labels[selected], duration, positive[selected], negative[selected])
                loss = loss + part * (int(selected.sum()) / len(labels))
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite adapter loss; last completed epoch is saved")
            divisor = min(ACCUM_STEPS, len(loader) - (bi // ACCUM_STEPS) * ACCUM_STEPS)
            (loss / divisor).backward()
            if (bi + 1) % ACCUM_STEPS == 0 or bi + 1 == len(loader):
                norm = torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0)
                if not torch.isfinite(norm):
                    raise FloatingPointError("Non-finite adapter gradients")
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            total_loss += float(loss.detach()) * len(labels)
            seen += len(labels)
        record = dict(epoch=epoch, loss=total_loss / seen, mins=(time.time()-started)/60)
        history.append(record)
        save_adapter(epoch)
        print(record, "saved", ADAPTER_PATH, flush=True)
        if (epoch+1) % VALIDATE_EVERY == 0:
            print("Validation, fixed strength 1:", validation_summary(1.0), flush=True)

    if METHOD == "reconstruction_evidence":
        # Estimate a score scale using TRAINING observations only, not test trials.
        module.eval()
        with torch.no_grad():
            rows = torch.arange(min(1024, len(training_paths)))
            left = move_record(train_views[1], rows)
            right = move_record(train_views[2], rows.roll(1))
            evidence = 0.5 * (module.directional_evidence(left, right)
                              + module.directional_evidence(right, left))
            module.score_scale.copy_(evidence.std(unbiased=False).clamp_min(0.05))

    # Select ONLY correction strength on the same 120 validation pairs.
    # The final encoder/module epoch is fixed at 12, not chosen on test performance.
    for strength in STRENGTH_GRID:
        validation_grid[str(strength)] = validation_summary(strength)
    def validation_objective(strength):
        values = validation_grid[str(strength)].values()
        return float(np.mean([v["eer"] / 100 + v["minDCF"] for v in values]))
    chosen_strength = min(STRENGTH_GRID, key=validation_objective)
    save_adapter(ADAPTER_EPOCHS - 1)
else:
    # Copy the loaded module into this notebook's output as a portable inference artifact.
    atomic_save(initial_state, ADAPTER_PATH)

assert state_sha256(model) == BASELINE_STATE_HASH, "Baseline parameters or BN buffers changed"
assert not any(p.requires_grad for p in model.parameters())
assert all(p.grad is None for p in model.parameters())
module.eval()
print("Selected strength:", chosen_strength, "(0 means validation selected the unchanged baseline)")
print("New module trainable parameters:", sum(p.numel() for p in module.parameters()))
del raw_train, train_views
gc.collect()
