evaluation_cache = {}
target = Path(CKPT_DIR) / f"results_{RUN_NAME}_matched_pairs.json"
results = dict(method=METHOD, config=CONFIG, baseline_sha256=BASELINE_FILE_HASH,
               baseline_state_sha256=BASELINE_STATE_HASH,
               baseline_checkpoint=str(BASELINE_CHECKPOINT), adapter_checkpoint=str(ADAPTER_PATH),
               split_hash=SPLIT_HASH, train_hash=TRAIN_HASH, val_hash=VAL_HASH,
               trials_hash=TRIALS_HASH, n_trials=len(eval_trials),
               trials=[[_rel(a), _rel(b), y] for a, b, y in eval_trials],
               labels=[y for _, _, y in eval_trials],
               chosen_strength=chosen_strength, validation_grid=validation_grid,
               history=history, eer={}, baseline={}, candidate_at_strength_1={},
               scores={}, baseline_scores={}, candidate_scores={}, diagnostics={},
               primary_protocol="Original 8000 pairs, same order/labels; center crop and right padding",
               protected_from_seconds=PROTECT_FROM_SECONDS,
               protection_scope="Long-long scores only; short-long trials may change",
               gpu=torch.cuda.get_device_name(0), torch=torch.__version__, amp=AMP,
               baseline_params=sum(p.numel() for p in model.parameters()),
               new_module_params=sum(p.numel() for p in module.parameters()))

def save_results():
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(results, indent=2, allow_nan=False))
    temporary.replace(target)

def evaluation_views(paths, seconds, profile, pad_short):
    key = (profile, seconds)
    if key in evaluation_cache:
        return evaluation_cache[key]
    if profile == "genuine_6s" and ("original_pairs", seconds) in evaluation_cache:
        original_paths, original_values = evaluation_cache[("original_pairs", seconds)]
        indices = {p: i for i, p in enumerate(original_paths)}
        select = torch.tensor([indices[p] for p in paths])
        # Genuine >=6s files have identical centered crops under both policies.
        values = {k: v[select] for k, v in original_values.items()}
    else:
        # Long-long trials bypass the module; do not run an unnecessary phone model.
        extractor.use_phones = METHOD in {"phonetic_completion", "reconstruction_evidence"} and (
            seconds < PROTECT_FROM_SECONDS or (METHOD == "reconstruction_evidence" and EVAL_MISMATCHED))
        records = extractor.all(paths, seconds, profile, pad_short)
        values = normalize_statistics(stack_records(records, paths), stat_mean, stat_scale)
    evaluation_cache[key] = paths, values
    return paths, values

profiles = [("original_pairs", eval_trials, MATCHED_TEST_SECONDS, True)]
if EVAL_LONG_COHORT:
    profiles.append(("genuine_6s", long_eval_trials, TEST_SECONDS, False))
    results["long_cohort"] = dict(trials_hash=COMMON_TRIALS_HASH, n_trials=len(long_eval_trials),
                                  trials=[[_rel(a), _rel(b), y] for a, b, y in long_eval_trials],
                                  labels=[y for _, _, y in long_eval_trials],
                                  protocol="Balanced genuine >=6s subset; strict center crop; no padding",
                                  eer={}, baseline={}, candidate_at_strength_1={},
                                  scores={}, baseline_scores={}, candidate_scores={}, diagnostics={})

for profile, pairs, seconds_list, pad_short in profiles:
    paths = sorted({p for a, b, _ in pairs for p in (a, b)})
    path_indices = {p: i for i, p in enumerate(paths)}
    labels = [y for _, _, y in pairs]
    output = results if pad_short else results["long_cohort"]
    for seconds in seconds_list:
        started = time.time()
        _, views = evaluation_views(paths, seconds, profile, pad_short)
        baseline_scores, changed = score_trials(views, views, path_indices, pairs,
                                                seconds, seconds, chosen_strength)
        _, fixed = score_trials(views, views, path_indices, pairs, seconds, seconds, 1.0)
        key = str(seconds)
        output["baseline"][key] = metrics(baseline_scores, labels)
        output["eer"][key] = metrics(changed, labels)
        output["candidate_at_strength_1"][key] = metrics(fixed, labels)
        output["scores"][key] = changed
        output["baseline_scores"][key] = baseline_scores
        output["candidate_scores"][key] = fixed
        difference = np.abs(np.asarray(changed) - np.asarray(baseline_scores))
        diagnostic = dict(max_score_change=float(difference.max()),
                          long_scores_identical=changed == baseline_scores if seconds >= PROTECT_FROM_SECONDS else None,
                          eval_seconds=time.time()-started)
        if pad_short:
            diagnostic["padded_utterances"] = sum(durations[p] < seconds for p in paths)
            diagnostic["trials_with_padding"] = sum(durations[a] < seconds or durations[b] < seconds
                                                     for a, b, _ in pairs)
        if METHOD != "reconstruction_evidence" and seconds < PROTECT_FROM_SECONDS:
            with torch.no_grad():
                rotations, norms = [], []
                for start in range(0, len(paths), 128):
                    record = move_record(views, slice(start, start+128))
                    corrected = corrected_embeddings(module, record, seconds, chosen_strength)
                    rotations.extend((1 - (corrected * record["z"]).sum(-1)).cpu().tolist())
                    norms.extend(module.delta(record, seconds).norm(dim=-1).cpu().tolist())
                diagnostic.update(mean_one_minus_cosine=float(np.mean(rotations)),
                                  mean_raw_correction_norm=float(np.mean(norms)),
                                  max_raw_correction_norm=float(max(norms)))
        if seconds >= PROTECT_FROM_SECONDS:
            assert changed == baseline_scores == fixed
            assert output["baseline"][key] == output["eer"][key] == output["candidate_at_strength_1"][key]
        output["diagnostics"][key] = diagnostic
        save_results()  # partial evaluation survives runtime interruption
        print(profile, seconds, "s | baseline", output["baseline"][key],
              "| selected", output["eer"][key], "| fixed strength 1", output["candidate_at_strength_1"][key], flush=True)

if EVAL_MISMATCHED:
    if not EVAL_LONG_COHORT:
        raise ValueError("EVAL_MISMATCHED requires EVAL_LONG_COHORT")
    matrix = {}
    paths = sorted({p for a, b, _ in long_eval_trials for p in (a, b)})
    indices = {p: i for i, p in enumerate(paths)}
    labels = [y for _, _, y in long_eval_trials]
    for left_seconds in TEST_SECONDS:
        for right_seconds in TEST_SECONDS:
            _, left = evaluation_views(paths, left_seconds, "genuine_6s", False)
            _, right = evaluation_views(paths, right_seconds, "genuine_6s", False)
            baseline_scores, changed = score_trials(left, right, indices, long_eval_trials,
                                                    left_seconds, right_seconds, chosen_strength)
            matrix[f"{left_seconds}s_{right_seconds}s"] = dict(
                baseline=metrics(baseline_scores, labels), selected=metrics(changed, labels),
                scores=changed, baseline_scores=baseline_scores)
    results["long_cohort"]["mismatched"] = matrix
    save_results()

assert state_sha256(model) == BASELINE_STATE_HASH, "Baseline state changed during evaluation"
results["baseline_state_unchanged"] = True
save_results()

import matplotlib.pyplot as plt
for profile, _, seconds_list, pad_short in profiles:
    values = results if pad_short else results["long_cohort"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, field in zip(axes, ("eer", "minDCF")):
        for name, label in (("baseline", "Frozen baseline"), ("eer", "Validation-selected method"),
                            ("candidate_at_strength_1", "Method at strength 1")):
            axis.plot(seconds_list, [values[name][str(t)][field] for t in seconds_list],
                      marker="o", label=label)
        axis.set(xlabel="Requested duration (s)", ylabel="EER (%)" if field == "eer" else "minDCF",
                 title=profile)
        axis.grid(alpha=0.3)
        axis.legend()
    fig.tight_layout()
    fig.savefig(Path(CKPT_DIR) / f"metrics_{RUN_NAME}_{profile}.png", dpi=150)
    plt.show()

# The archive contains the complete inference weights, results and plots.
# Feature caches are restart accelerators, not required inference artifacts.
import zipfile
bundle = Path(CKPT_DIR) / f"{RUN_NAME}_outputs.zip"
with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_STORED) as archive:
    archive.write(BASELINE_CHECKPOINT, "frozen_baseline.pt")
    archive.write(ADAPTER_PATH, ADAPTER_PATH.name)
    archive.write(target, target.name)
    for path in sorted(Path(CKPT_DIR).glob(f"metrics_{RUN_NAME}_*.png")):
        archive.write(path, path.name)
    groups_path = Path(CKPT_DIR) / f"{RUN_NAME}_phone_groups.pt"
    if groups_path.exists():
        archive.write(groups_path, groups_path.name)
    archive.writestr("HOW_TO_REUSE.txt",
                     "Use the same idea notebook. Set BASELINE_CHECKPOINT to frozen_baseline.pt, "
                     "ADAPTER_CHECKPOINT to the idea checkpoint, and EVALUATION_ONLY=True. "
                     "Attach the same LibriSpeech dataset. Pretrained WavLM/phone assets require "
                     "internet or a pre-populated Hugging Face cache. The module checkpoint includes "
                     "normalization, basis (if applicable), score scale, selected strength and optimizer state.")
print("Saved:", ADAPTER_PATH, target, bundle)
print("Kaggle: Save Version -> Save & Run All, then download the saved Output files.")
