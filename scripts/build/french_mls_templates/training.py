# Visible reference architecture above is unchanged: same WavLM, TVAMSP and ECAPA.
reseed(SEED)  # data download/preparation cannot perturb initialization
model = VAMECAPA(n_archives=4, archive_len=149, emb_dim=192,
                 use_archive=USE_ARCHIVE, gate=GATE).to(DEVICE)
loss_fn = AAMSoftmax(192, len(train_spk), margin=0.2, scale=30.0).to(DEVICE)
assert (model.tvamsp.vam is not None) == USE_ARCHIVE
assert model.tvamsp.gate_net is None
trainable = [p for p in model.parameters() if p.requires_grad] + list(loss_fn.parameters())
print("Parameters:", sum(p.numel() for p in model.parameters()),
      "trainable including classifier:", sum(p.numel() for p in trainable))

# Keep exact reference behavior: requires_grad=False freezes WavLM weights;
# model.train() still sets its dropout/train mode as in the English run1.
# No StableFrontend override, alternate multilingual frontend or TVAMSP removal.
cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state_all()
model.eval()
with torch.no_grad(), autocast(DEVICE, dtype=AMP_DTYPE, enabled=AMP):
    probe = model(torch.zeros(2, 3*SR, device=DEVICE))
assert probe.shape == (2, 192) and torch.isfinite(probe).all()
torch.set_rng_state(cpu_rng)
torch.cuda.set_rng_state_all(cuda_rng)

steps_per_epoch = len(train_ds)//BATCH_SIZE
total_steps = EPOCHS*steps_per_epoch
optimizer = torch.optim.AdamW(trainable, lr=PEAK_LR, weight_decay=WEIGHT_DECAY)
def lr_at(step):
    if step < WARMUP:
        return step/max(1, WARMUP)
    progress = (step-WARMUP)/max(1, total_steps-WARMUP)
    return 0.5*(1 + math.cos(math.pi*min(1, progress)))
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_at)
checkpoint = Path(CKPT_DIR) / f"{RUN_NAME}.pt"
load_path = Path(CHECKPOINT_PATH) if CHECKPOINT_PATH else checkpoint if RESUME and checkpoint.exists() else None
history, start_epoch, global_step = [], 0, 0
if load_path is not None:
    # Load your OWN trusted training output: it includes RNG/optimizer metadata.
    state = torch.load(load_path, map_location="cpu", weights_only=False)
    for key, expected in (("config", CONFIG), ("split_hash", SPLIT_HASH), ("train_hash", TRAIN_HASH),
                          ("data_hash", DATA_HASH), ("trials_hash", TRIALS_HASH), ("amp", AMP)):
        if state.get(key) != expected:
            raise ValueError(f"Checkpoint {key} differs. Do not mix French recipes, data or precision.")
    model.load_state_dict(state["model"], strict=True)
    loss_fn.load_state_dict(state["loss_fn"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    history, start_epoch, global_step = state["history"], state["epoch"]+1, state["global_step"]
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state_all(state["cuda_rng"])
    print("Loaded", load_path, "completed epochs:", start_epoch)
    del state
if EVALUATION_ONLY and load_path is None:
    raise FileNotFoundError("EVALUATION_ONLY requires the trained checkpoint, not just the results JSON")
if EVALUATION_ONLY and start_epoch != EPOCHS:
    raise ValueError("Use a completed 12-epoch checkpoint for the final comparison")

for epoch in range(start_epoch, EPOCHS) if not EVALUATION_ONLY else ():
    train_ds.epoch = epoch
    generator = torch.Generator().manual_seed(SEED + epoch)
    loader = torch.utils.data.DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, drop_last=True, pin_memory=True, generator=generator)
    model.train()
    total_loss = correct = seen = batches = skipped = 0
    started = time.time()
    for bi, (wav, labels) in enumerate(loader):
        wav, labels = wav.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast(DEVICE, dtype=AMP_DTYPE, enabled=AMP):
            embedding = model(wav)
        loss, logits = loss_fn(embedding.float(), labels)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite loss: stopped before corrupting the last saved epoch")
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        if not torch.isfinite(gradient_norm):
            raise FloatingPointError("Non-finite gradients: stopped before the optimizer step")
        optimizer.step()
        scheduler.step()
        global_step += 1
        total_loss += float(loss.detach())
        correct += int((logits.argmax(1) == labels).sum())
        seen += len(labels)
        batches += 1
        if bi % 25 == 0:
            elapsed = time.time()-started
            eta = elapsed/(bi+1)*(len(loader)-bi-1)/60
            print(f"epoch {epoch+1}/{EPOCHS}, batch {bi+1}/{len(loader)}, "
                  f"loss {total_loss/batches:.4f}, ETA {eta:.1f} min", flush=True)
    if not all(torch.isfinite(p).all() for p in trainable):
        raise FloatingPointError("Non-finite weights; last completed checkpoint is preserved")
    record = dict(epoch=epoch, loss=total_loss/batches, acc=correct/seen,
                  mins=(time.time()-started)/60, skipped=skipped)
    history.append(record)
    atomic_save(dict(model=model.state_dict(), loss_fn=loss_fn.state_dict(),
        optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
        epoch=epoch, global_step=global_step, history=history, config=CONFIG,
        split_hash=SPLIT_HASH, train_hash=TRAIN_HASH, data_hash=DATA_HASH, trials_hash=TRIALS_HASH,
        amp=AMP, python_rng=random.getstate(), numpy_rng=np.random.get_state(),
        torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all()), checkpoint)
    print(record, "SAVED:", checkpoint, flush=True)

if EVALUATION_ONLY and Path(load_path).resolve() != checkpoint.resolve():
    shutil.copyfile(load_path, checkpoint)
model.eval()
gc.collect()
torch.cuda.empty_cache()
print("Final model saved BEFORE evaluation:", checkpoint)
