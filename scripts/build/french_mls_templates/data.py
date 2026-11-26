# Read only metadata columns first, then fetch audio only from selected row groups.
# HfFileSystem uses HTTP range reads. Parquet blocks may include unselected rows;
# no full French Arrow/audio cache or entire multilingual dataset is downloaded.
def remote_path(shard):
    return f"datasets/{DATASET_ID}@{DATASET_REVISION}/{shard}"

def open_parquet(fs, shard):
    return fs.open(remote_path(shard), "rb", block_size=256*1024, cache_type="readahead")

SELECTION_CONFIG = dict(dataset=DATASET_ID, revision=DATASET_REVISION, language=LANGUAGE,
                        source_split=SOURCE_SPLIT, seed=SEED, max_speakers=MAX_SPK,
                        max_per_speaker=MAX_PER_SPK, pool_per_speaker=POOL_PER_SPK,
                        sample_rate=SR, output_subtype="PCM_16", schema=1)

def scan_metadata(fs, shards, directory):
    directory.mkdir(parents=True, exist_ok=True)
    by_speaker = defaultdict(list)
    totals = defaultdict(int)
    cap = max(MAX_PER_SPK, POOL_PER_SPK)
    for number, shard in enumerate(shards):
        cached_path = directory / (Path(shard).stem + ".json")
        identity = dict(dataset=DATASET_ID, revision=DATASET_REVISION, shard=shard, cap=cap)
        if cached_path.exists():
            cached = json.loads(cached_path.read_text())
            if cached["identity"] != identity:
                raise ValueError("Metadata cache belongs to a different source/configuration")
        else:
            selected, counts = defaultdict(list), defaultdict(int)
            with open_parquet(fs, shard) as handle:
                parquet = pq.ParquetFile(handle, pre_buffer=False)
                required = {"speaker_id", "id", "chapter_id", "audio_duration", "audio"}
                if not required.issubset(parquet.schema_arrow.names):
                    raise ValueError(f"Unexpected dataset schema in {shard}")
                for group in range(parquet.num_row_groups):
                    table = parquet.read_row_group(group, columns=["speaker_id", "id", "chapter_id", "audio_duration"],
                                                   use_threads=False)
                    for row_number, row in enumerate(table.to_pylist()):
                        speaker, uid = str(row["speaker_id"]), str(row["id"])
                        # MLS IDs are used as filenames; reject malformed identifiers.
                        if not speaker.isdigit() or not all(c.isdigit() or c == "_" for c in uid):
                            raise ValueError(f"Unexpected MLS identifier: {speaker}, {uid}")
                        seconds = float(row["audio_duration"])
                        if not math.isfinite(seconds) or seconds <= 0:
                            raise ValueError(f"Invalid duration: {uid}")
                        selected[speaker].append(dict(speaker=speaker, id=uid,
                            chapter=str(row["chapter_id"]), duration=seconds,
                            shard=shard, group=group, row=row_number))
                        counts[speaker] += 1
                    # Keep lexical first-N, independent of shard/row enumeration order.
                    for speaker in selected:
                        selected[speaker] = sorted(selected[speaker], key=lambda r: r["id"])[:cap]
            cached = dict(identity=identity, counts=dict(counts),
                          records=[row for speaker in sorted(selected) for row in selected[speaker]])
            atomic_json(cached, cached_path)
        for speaker, count in cached["counts"].items():
            totals[speaker] += count
        for row in cached["records"]:
            by_speaker[row["speaker"]].append(row)
        for speaker in by_speaker:
            by_speaker[speaker] = sorted(by_speaker[speaker], key=lambda r: r["id"])[:cap]
        print(f"French metadata {number+1}/{len(shards)} shards; {len(totals)} speakers", flush=True)
    return by_speaker, dict(totals)

def select_manifest(candidates, totals):
    # Same split algorithm as run1: sorted speakers, seed 1234, cap 251,
    # then min(40, number//5) held-out speakers. French counts are reported,
    # rather than assuming this language has the same speakers as English.
    speakers = sorted(s for s, rows in candidates.items() if len(rows) >= 2)
    rng = random.Random(SEED)
    if len(speakers) > MAX_SPK:
        speakers = sorted(rng.sample(speakers, MAX_SPK))
    if len(speakers) < 10:
        raise ValueError("Too few French speakers for this controlled experiment")
    shuffled = speakers[:]
    rng.shuffle(shuffled)
    n_test = min(40, max(2, len(speakers)//5))
    held_out, seen = sorted(shuffled[:n_test]), sorted(shuffled[n_test:])
    rows = []
    for speaker in sorted(speakers):
        count = MAX_PER_SPK if speaker in seen else POOL_PER_SPK
        for record in sorted(candidates[speaker], key=lambda r: r["id"])[:count]:
            item = dict(record)
            item["path"] = f"audio/{speaker}/{record['id']}.flac"
            rows.append(item)
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate utterance IDs in selected data")
    return dict(selection_config=SELECTION_CONFIG, train_speakers=seen, test_speakers=held_out,
                pair_rng_state=rng.getstate(),
                source_speaker_count=len(totals), source_utterance_count=sum(totals.values()), records=rows)

def decode_audio_cell(cell):
    if not isinstance(cell, dict) or cell.get("bytes") is None:
        raise ValueError("Expected embedded audio bytes in the HF Parquet column")
    # libsndfile wheel decodes Opus directly; avoid TorchCodec/TorchAudio coupling.
    wav, rate = sf.read(io.BytesIO(cell["bytes"]), dtype="float32", always_2d=False)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    if wav.ndim != 1 or len(wav) == 0 or not np.isfinite(wav).all():
        raise ValueError("Invalid decoded MLS waveform")
    if rate != SR:
        divisor = math.gcd(int(rate), SR)
        wav = resample_poly(wav, SR//divisor, int(rate)//divisor).astype("float32")
    return np.clip(wav, -1, 1)

def valid_cached_audio(directory, record):
    path = directory / record["path"]
    if not path.is_file() or "sha256" not in record:
        return False
    if file_sha256(path) != record["sha256"]:
        raise ValueError(f"Audio checksum differs: {path}. Restore the original prepared data.")
    info = sf.info(path)
    if info.samplerate != SR or info.channels != 1 or info.frames != record["frames"]:
        raise ValueError(f"Cached waveform metadata differs: {path}")
    return True

def materialize_audio(fs, manifest, directory):
    groups = defaultdict(list)
    for record in manifest["records"]:
        if not valid_cached_audio(directory, record):
            groups[(record["shard"], record["group"])].append(record)
    written = 0
    for (shard, group), records in sorted(groups.items()):
        if shutil.disk_usage(directory).free < 512 * 1024**2:
            raise OSError("Less than 512 MiB free; attach prepared data or free notebook disk space")
        with open_parquet(fs, shard) as handle:
            parquet = pq.ParquetFile(handle, pre_buffer=False)
            table = parquet.read_row_group(group, columns=["audio", "id"], use_threads=False)
            for record in records:
                row = table.slice(record["row"], 1).to_pylist()[0]
                if str(row["id"]) != record["id"]:
                    raise ValueError("Audio row no longer matches its pinned metadata")
                wav = decode_audio_cell(row["audio"])
                if abs(len(wav)/SR - record["duration"]) > 0.25:
                    raise ValueError(f"Decoded duration differs from metadata: {record['id']}")
                path = directory / record["path"]
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(".tmp")
                sf.write(temporary, wav, SR, format="FLAC", subtype="PCM_16")
                temporary.replace(path)
                record.update(sha256=file_sha256(path), frames=len(wav))
                written += 1
        atomic_json(manifest, directory / "manifest.json")  # resume after each completed group
        print(f"Prepared {written} new utterances; {len(groups)} selected audio blocks", flush=True)
        del table
    return manifest

DATA_DIR = Path(PREPARED_DATA_DIR) if PREPARED_DATA_DIR else Path(CKPT_DIR) / "mls_french"
if PREPARED_DATA_DIR:
    manifest_path = DATA_DIR / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("PREPARED_DATA_DIR must contain manifest.json and audio/")
    manifest = json.loads(manifest_path.read_text())
    if manifest["selection_config"] != SELECTION_CONFIG:
        raise ValueError("Prepared French selection does not match this experiment")
    if not all(valid_cached_audio(DATA_DIR, row) for row in manifest["records"]):
        raise ValueError("Attached French preparation is incomplete; finish the downloading notebook first")
else:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = DATA_DIR / "manifest.json"
    fs = HfFileSystem()
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["selection_config"] != SELECTION_CONFIG:
            raise ValueError("Cached French selection differs; use another output directory")
    else:
        files = HfApi().list_repo_files(DATASET_ID, repo_type="dataset", revision=DATASET_REVISION)
        shards = sorted(p for p in files if p.startswith(f"{LANGUAGE}/{SOURCE_SPLIT}-") and p.endswith(".parquet"))
        if not shards:
            raise FileNotFoundError("No French train Parquet shards at the pinned Hugging Face revision")
        candidates, totals = scan_metadata(fs, shards, DATA_DIR / "metadata")
        manifest = select_manifest(candidates, totals)
        atomic_json(manifest, manifest_path)
        del candidates, totals
    manifest = materialize_audio(fs, manifest, DATA_DIR)

train_spk, test_spk = manifest["train_speakers"], manifest["test_speakers"]
assert set(train_spk).isdisjoint(test_spk)
by_spk = defaultdict(list)
for row in manifest["records"]:
    by_spk[row["speaker"]].append(str(DATA_DIR / row["path"]))
for speaker in by_spk:
    by_spk[speaker].sort()

def relative_path(path):
    return str(Path(path).relative_to(DATA_DIR)).replace("\\", "/")

SPLIT_HASH = json_hash(dict(train=train_spk, test=test_spk))
DATA_HASH = json_hash([(row["path"], row["sha256"]) for row in manifest["records"]])
atomic_json(manifest, Path(CKPT_DIR) / f"manifest_{RUN_NAME}.json")
print("French speakers:", len(train_spk), "train /", len(test_spk), "held-out test")
print("Selected audio:", len(manifest["records"]), "split", SPLIT_HASH, "audio", DATA_HASH)
