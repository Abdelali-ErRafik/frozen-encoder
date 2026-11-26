import gc
import time

def atomic_save(state, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)

def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def state_sha256(module):
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()

def reseed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def metrics(scores, labels):
    scores = np.asarray(scores)
    if not np.isfinite(scores).all() or set(labels) != {0, 1}:
        raise ValueError("Metrics require finite scores and both classes")
    return dict(eer=100 * compute_eer(scores, labels)[0],
                minDCF=compute_min_dcf(scores, labels, p_target=P_TARGET))

def duration_weight(seconds):
    # Uses the requested protocol duration, not the length of a zero-padded file.
    # The baseline cropping/padding protocol is preserved exactly.
    return max(0.0, (PROTECT_FROM_SECONDS - float(seconds)) / PROTECT_FROM_SECONDS)

if METHOD != "baseline":
    if BASELINE_CHECKPOINT is None or not Path(BASELINE_CHECKPOINT).is_file():
        raise FileNotFoundError(
            "Set BASELINE_CHECKPOINT to your trusted frozen .pt output. "
            "A results JSON is insufficient. You may train it once with 00_shared_baseline.ipynb.")
    base_state = torch.load(BASELINE_CHECKPOINT, map_location="cpu", weights_only=False)
    for key, expected in (("split_hash", SPLIT_HASH), ("train_hash", TRAIN_HASH),
                          ("val_hash", VAL_HASH), ("common_trials_hash", COMMON_TRIALS_HASH)):
        if base_state.get(key) != expected:
            raise ValueError(f"Baseline {key} differs: {base_state.get(key)} != {expected}")
    if base_state.get("method") not in {"baseline", "phonetic_matching"}:
        raise ValueError("Use the direct WavLM + ECAPA baseline or contribution_mohamed checkpoint")
    ref = base_state["config"]
    for key, expected in (("seed", SEED), ("epochs", EPOCHS),
                          ("train_seconds", list(TRAIN_SECONDS)), ("micro_batch", MICRO_BATCH),
                          ("accumulation", ACCUM_STEPS), ("peak_lr", PEAK_LR), ("warmup", WARMUP)):
        if ref.get(key) != expected:
            raise ValueError(f"Baseline training parameter {key} differs from the reference")
    if base_state.get("epoch") != EPOCHS - 1:
        raise ValueError("Use the final 12-epoch reference checkpoint for all three experiments")
    reseed(SEED)
    model = ResearchSpeaker("baseline").to(DEVICE)
    classifier = AAMSoftmax(192, len(train_spk), margin=0.2, scale=30.0).to(DEVICE)
    model.load_state_dict(base_state["model"], strict=True)
    classifier.load_state_dict(base_state["loss_fn"], strict=True)
    model.requires_grad_(False).eval()
    classifier.requires_grad_(False).eval()
    BASELINE_FILE_HASH = file_sha256(BASELINE_CHECKPOINT)
    BASELINE_STATE_HASH = state_sha256(model)
    # A byte-for-byte state checksum includes BN buffers, not just parameters.
    print("Frozen reference", BASELINE_FILE_HASH, "state", BASELINE_STATE_HASH)
    del base_state
    gc.collect()
