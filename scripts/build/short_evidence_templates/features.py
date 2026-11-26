# Frozen features, shared by methods 1 and 3. No test utterance contributes
# to a target, a normalization statistic, a correction basis, or an optimizer.
class FrozenFeatures:
    def __init__(self, speaker):
        self.speaker = speaker
        self.use_phones = METHOD in {"phonetic_completion", "reconstruction_evidence"}
        generator = torch.Generator().manual_seed(SEED + 470)
        matrix = torch.randn(1536, PROJECTION_DIM, generator=generator)
        self.projection = torch.linalg.qr(matrix, mode="reduced").Q.to(DEVICE)
        self.phone_model = self.extractor = None
        if self.use_phones:
            from transformers import AutoModelForCTC, Wav2Vec2FeatureExtractor
            from huggingface_hub import hf_hub_download
            self.extractor = Wav2Vec2FeatureExtractor.from_pretrained(PHONE_MODEL, revision=PHONE_REVISION)
            self.phone_model = AutoModelForCTC.from_pretrained(PHONE_MODEL, revision=PHONE_REVISION).to(DEVICE).eval()
            self.phone_model.requires_grad_(False)
            # Reading the vocabulary does not require phonemizer/espeak binaries.
            resolved = getattr(self.phone_model.config, "_commit_hash", PHONE_REVISION)
            vocab = json.loads(Path(hf_hub_download(PHONE_MODEL, "vocab.json", revision=resolved)).read_text())
            self.token_groups = torch.zeros(self.phone_model.config.vocab_size, G, device=DEVICE)
            special = {self.phone_model.config.pad_token_id}
            # A transparent broad IPA grouping, NOT a learned phoneme taxonomy.
            # Unknown/special tokens and separators do not count as phonetic evidence.
            self.group_tokens = {name: [] for name in PHONE_GROUPS}
            for token, index in vocab.items():
                if index in special or token in {"|", " ", ""} or token.startswith("<"):
                    continue
                text = token.lower()
                if any(unit in text for unit in ("tʃ", "dʒ", "ts", "dz", "tɕ", "dʑ")):
                    name = "affricate"
                elif any(ch in text for ch in "aeiouyɑɐɒæəɘɚɛɜɝɞɤɨɪɔɵœøʉʊʌɯɶ"):
                    name = "vowel"
                elif any(ch in text for ch in "pbtdkgqʔɟʈɖɢc"):
                    name = "stop"
                elif any(ch in text for ch in "fvszʃʒθðɸβçʝxɣχʁħʕhɦɕʑʂʐ"):
                    name = "fricative"
                elif any(ch in text for ch in "mnŋɲɳɴɱ"):
                    name = "nasal"
                elif any(ch in text for ch in "lrwjɹɻɾʀʋɰɭʎʟ"):
                    name = "approximant"
                else:
                    name = "other"
                self.token_groups[index, PHONE_GROUPS.index(name)] = 1
                self.group_tokens[name].append(token)
            atomic_save(self.group_tokens, Path(CKPT_DIR) / f"{RUN_NAME}_phone_groups.pt")
            print("Broad phone groups:", {k: len(v) for k, v in self.group_tokens.items()})

    def signature(self):
        return dict(phone_revision=getattr(self.phone_model.config, "_commit_hash", PHONE_REVISION)
                    if self.phone_model is not None else None,
                    projection_sha256=hashlib.sha256(self.projection.detach().cpu().numpy().tobytes()).hexdigest(),
                    amp=AMP)

    @torch.no_grad()
    def one(self, path, seconds, training=False, pad_short=False):
        self.speaker.eval()
        if training:
            # One deterministic cached view per file and duration, shared by all ideas.
            # This is the extra module's training protocol, not a new encoder epoch.
            key = int(hashlib.sha256(_rel(path).encode()).hexdigest()[:8], 16)
            r = random.Random(SEED + key)
            six = read_crop(path, 6, center=False, generator=r)
            wav = crop_batch(six[None], seconds, random.Random(SEED + key + 71))[0]
        else:
            wav = read_eval_crop(path, seconds, pad_short)
        with autocast(DEVICE, dtype=AMP_DTYPE, enabled=AMP):
            frames = self.speaker.frame_features(wav[None].to(DEVICE))
            e = self.speaker.encoder
            embedding = e.bn_emb(e.fc(e.bn_pool(e.asp(frames))))
        result = {"z": F.normalize(embedding.float(), dim=-1)[0].cpu()}
        if self.use_phones:
            normalized = self.extractor(wav.numpy(), sampling_rate=SR,
                                        return_tensors="pt").input_values.to(DEVICE)
            with autocast(DEVICE, dtype=AMP_DTYPE, enabled=AMP):
                posterior = self.phone_model(normalized).logits.float().softmax(-1)[0]
            posterior = F.interpolate(posterior.T[None], size=frames.shape[1],
                                      mode="linear", align_corners=False)[0].T
            group_posterior = posterior @ self.token_groups
            mass = group_posterior.sum(0)
            projected = frames[0].float() @ self.projection
            weights = group_posterior / mass[None].clamp_min(1e-6)
            mean = weights.T @ projected
            variance = (weights[..., None] * (projected[:, None, :] - mean[None]).square()).sum(0).clamp_min(1e-6)
            # [mean, log-standard-deviation] is numerically easier to complete.
            result["stats"] = torch.cat([mean, 0.5 * variance.log()], dim=-1).cpu()
            result["mass"] = (mass / frames.shape[1]).cpu()
        if not all(torch.isfinite(v).all() for v in result.values()):
            raise FloatingPointError(f"Non-finite cached feature: {path}")
        return result

    def all(self, paths, seconds, purpose, pad_short=False):
        paths = sorted(paths)
        identity = dict(schema=1, baseline=BASELINE_FILE_HASH, train=TRAIN_HASH, val=VAL_HASH,
                        split=SPLIT_HASH, seconds=seconds, purpose=purpose, pad_short=pad_short,
                        phones=self.use_phones, phone_model=PHONE_MODEL if self.use_phones else None,
                        phone_revision=getattr(self.phone_model.config, "_commit_hash", None)
                        if self.use_phones else None,
                        groups=list(PHONE_GROUPS), min_mass=MIN_GROUP_MASS,
                        projection_dim=PROJECTION_DIM, seed=SEED, amp=AMP,
                        projection_sha256=self.signature()["projection_sha256"],
                        torch=torch.__version__,
                        paths=[_rel(p) for p in paths])
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
        directory = Path(CKPT_DIR) / "ideas_feature_cache" / key
        directory.mkdir(parents=True, exist_ok=True)
        records = {}
        # Shards survive interruption without repeatedly rewriting the entire cache.
        for offset in range(0, len(paths), 128):
            shard_path = directory / f"{offset:06d}.pt"
            attached = (Path(FEATURE_CACHE_INPUT) / key / shard_path.name) if FEATURE_CACHE_INPUT else None
            read_path = shard_path if shard_path.exists() else attached
            chunk = paths[offset:offset + 128]
            if read_path is not None and read_path.exists():
                shard = torch.load(read_path, map_location="cpu", weights_only=False)
                if shard["identity"] != identity or set(shard["records"]) != {_rel(p) for p in chunk}:
                    raise ValueError("Feature cache identity or file list differs")
                values = shard["records"]
            else:
                values = {_rel(p): self.one(p, seconds, purpose == "train", pad_short) for p in chunk}
                atomic_save(dict(identity=identity, records=values), shard_path)
            records.update({p: values[_rel(p)] for p in chunk})
            print(f"Features {purpose} {seconds}s: {min(offset+128, len(paths))}/{len(paths)}", flush=True)
        return records

    def release(self):
        self.phone_model = None
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()


def stack_records(records, paths):
    return {name: torch.stack([records[p][name] for p in paths]) for name in records[paths[0]]}


def normalize_statistics(records, mean, scale):
    output = dict(records)
    if "stats" in output:
        output["stats"] = ((output["stats"] - mean) / scale).clamp(-10, 10)
        present = output["mass"] >= MIN_GROUP_MASS
        output["stats"] = output["stats"] * present[..., None]
    return output


def fit_statistics(long_features):
    stats, mass = long_features["stats"], long_features["mass"]
    valid = (mass >= MIN_GROUP_MASS).float()[..., None]
    count = valid.sum(0).clamp_min(1)
    mean = (stats * valid).sum(0) / count
    variance = ((stats - mean).square() * valid).sum(0) / count
    return mean, variance.sqrt().clamp_min(0.05)


def cross_utterance_targets(long_embeddings, labels):
    """A leave-one-utterance-out long centroid, using TRAINING utterances only."""
    targets = torch.empty_like(long_embeddings)
    for speaker in labels.unique():
        selected = labels == speaker
        values = long_embeddings[selected]
        if len(values) < 2:
            raise ValueError("Cross-utterance targets require at least two training utterances per speaker")
        targets[selected] = F.normalize((values.sum(0) - values) / (len(values) - 1), dim=-1)
    return targets
