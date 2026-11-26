model.eval()
scores_by_duration, results = {}, {}
labels = [label for _, _, label in trials]
paths = sorted({p for a, b, _ in trials for p in (a, b)})
metadata_by_path = {str(DATA_DIR / r["path"]): r for r in manifest["records"]}
result_path = Path(CKPT_DIR) / f"results_{RUN_NAME}.json"

def save_evaluation():
    summary = dict(run_name=RUN_NAME, config=CONFIG, language=LANGUAGE,
        experiment="French-trained / French held-out-speaker verification; not zero-shot English-to-French",
        train_seconds=TRAIN_SECONDS, use_archive=USE_ARCHIVE, epochs=len(history),
        split_hash=SPLIT_HASH, train_hash=TRAIN_HASH, data_hash=DATA_HASH, trials_hash=TRIALS_HASH,
        dataset=DATASET_ID, dataset_revision=DATASET_REVISION, source_split=SOURCE_SPLIT,
        train_speakers=train_spk, test_speakers=test_spk, n_trials=len(trials),
        n_train_utterances=len(train_items), train_minutes=sum(h["mins"] for h in history),
        eer=results, scores=scores_by_duration, labels=labels, history=history,
        trials=[(relative_path(a), relative_path(b), y) for a, b, y in trials],
        protocol="Seeded speaker-disjoint subset of MLS French train; center crop; right pad if necessary",
        checkpoint=str(checkpoint), torch=torch.__version__, amp=AMP,
        gpu=torch.cuda.get_device_name(0),
        params_total=sum(p.numel() for p in model.parameters()),
        params_trainable=sum(p.numel() for p in trainable),
        wavlm_name="microsoft/wavlm-base-plus",
        frontend_mode_policy="Reference run1: weights frozen; model.train() propagates to WavLM",
        soundfile=sf.__version__, pyarrow=__import__("pyarrow").__version__,
        huggingface_hub=__import__("huggingface_hub").__version__)
    atomic_json(summary, result_path)

for seconds in TEST_SECONDS:
    embeddings = {}
    started = time.time()
    for index, path in enumerate(paths):
        wav = crop_audio(path, seconds, center=True)[None].to(DEVICE)
        with torch.no_grad(), autocast(DEVICE, dtype=AMP_DTYPE, enabled=AMP):
            embedding = F.normalize(model(wav).float(), dim=-1)[0].cpu()
        if not torch.isfinite(embedding).all():
            raise FloatingPointError("Non-finite test embedding; final training checkpoint remains saved")
        embeddings[path] = embedding
        if index % 100 == 0:
            print(f"Test {seconds}s: {index+1}/{len(paths)} recordings", flush=True)
    scores = np.array([float((embeddings[a]*embeddings[b]).sum()) for a, b, _ in trials])
    if not np.isfinite(scores).all():
        raise FloatingPointError("Non-finite verification scores")
    eer, threshold = compute_eer(scores, labels)
    # Unit costs and normalization exactly match the original metric definition.
    dcf = compute_min_dcf(scores, labels, p_target=P_TARGET, c_miss=1., c_fa=1.)
    scores_by_duration[str(seconds)] = scores.tolist()
    results[str(seconds)] = dict(eer=100*eer, minDCF=dcf,
        eer_threshold=float(threshold) if math.isfinite(threshold) else None,
        padded_utterances=sum(metadata_by_path[p]["frames"] < seconds*SR for p in paths),
        trials_with_padding=sum(metadata_by_path[a]["frames"] < seconds*SR or
                                metadata_by_path[b]["frames"] < seconds*SR for a, b, _ in trials),
        evaluation_seconds=time.time()-started)
    save_evaluation()  # write partial results after EVERY duration
    print(f"French test {seconds}s: EER {100*eer:.3f}% | minDCF {dcf:.5f}", flush=True)
    del embeddings

import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for axis, field, title in zip(axes, ("eer", "minDCF"), ("EER (%)", f"minDCF (P_target={P_TARGET})")):
    values = [results[str(t)][field] for t in TEST_SECONDS]
    axis.plot(TEST_SECONDS, values, marker="o", linewidth=2)
    axis.set(xticks=TEST_SECONDS, xlabel="Test duration (s)", ylabel=title,
             title=f"French, train 1s: {'VAM' if USE_ARCHIVE else 'no VAM'}")
    axis.grid(alpha=0.3)
    for seconds, value in zip(TEST_SECONDS, values):
        axis.annotate(f"{value:.3f}", (seconds, value), xytext=(0, 8),
                      textcoords="offset points", ha="center")
fig.tight_layout()
fig.savefig(Path(CKPT_DIR) / f"metrics_{RUN_NAME}.png", dpi=180)
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
epochs = [h["epoch"]+1 for h in history]
for axis, field in zip(axes, ("loss", "acc")):
    axis.plot(epochs, [h[field] for h in history], marker="o")
    axis.set(xlabel="Epoch", ylabel=field, title=f"{RUN_NAME}: {field}")
    axis.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(Path(CKPT_DIR) / f"training_{RUN_NAME}.png", dpi=150)
plt.show()

import zipfile
bundle = Path(CKPT_DIR) / f"{RUN_NAME}_outputs.zip"
with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_STORED) as archive:
    for path in (checkpoint, result_path, Path(CKPT_DIR)/f"metrics_{RUN_NAME}.png",
                 Path(CKPT_DIR)/f"training_{RUN_NAME}.png", Path(CKPT_DIR)/f"protocol_{RUN_NAME}.json",
                 Path(CKPT_DIR)/f"manifest_{RUN_NAME}.json"):
        archive.write(path, path.name)
    archive.writestr("REUSE.txt", "Re-run the same French notebook with CHECKPOINT_PATH set to the .pt "
        "and EVALUATION_ONLY=True. Audio is reproducibly downloadable from the pinned HF revision. "
        "To avoid downloading again, attach the notebook's saved output and set PREPARED_DATA_DIR "
        "to its mls_french directory. That audio folder is intentionally not duplicated in this ZIP. "
        "Match split_hash, train_hash, data_hash and trials_hash when comparing VAM and no-VAM.")
print("Saved model:", checkpoint)
print("Saved metrics/scores:", result_path)
print("Downloadable bundle:", bundle)
print("Kaggle: Save Version -> Save & Run All -> download saved Output.")
