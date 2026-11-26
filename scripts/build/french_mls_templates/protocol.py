# Same balanced unique-pair construction as the English run1, but NEW French IDs.
# Reconstruct the split RNG state exactly; download/model RNG never enters it.
split_rng = random.Random(SEED)
# select_manifest records the RNG state after the optional cap and shuffle.
# This preserves the original pair recipe without depending on the filesystem root.
split_rng.setstate(tuple_rng(manifest["pair_rng_state"]))
test_pool = {s: by_spk[s][:POOL_PER_SPK] for s in test_spk}
same_pairs = [(a, b) for s in test_spk for a, b in itertools.combinations(test_pool[s], 2)]
split_rng.shuffle(same_pairs)
n_each = min(N_TRIALS // 2, len(same_pairs))
different, tries = set(), 0
while len(different) < n_each and tries < 50*n_each:
    tries += 1
    sa, sb = split_rng.sample(test_spk, 2)
    different.add(tuple(sorted((split_rng.choice(test_pool[sa]), split_rng.choice(test_pool[sb])))))
n_each = min(n_each, len(different))
trials = ([(a, b, 1) for a, b in same_pairs[:n_each]]
          + [(a, b, 0) for a, b in sorted(different)[:n_each]])
split_rng.shuffle(trials)
if len(trials) != N_TRIALS:
    raise ValueError(f"Only {len(trials)} balanced trials possible; expected {N_TRIALS}. "
                     "Use more eligible speakers/utterances and keep BOTH notebooks identical.")
assert len({tuple(sorted((a, b))) for a, b, _ in trials}) == len(trials)
TRIALS_HASH = json_hash([(relative_path(a), relative_path(b), y) for a, b, y in trials])
spk2id = {s: i for i, s in enumerate(train_spk)}
train_items = [(p, spk2id[s]) for s in train_spk for p in by_spk[s][:MAX_PER_SPK]]
TRAIN_HASH = json_hash([(relative_path(p), label) for p, label in train_items])
atomic_json(dict(split_hash=SPLIT_HASH, train_hash=TRAIN_HASH, data_hash=DATA_HASH,
                 trials_hash=TRIALS_HASH, train_speakers=train_spk, test_speakers=test_spk,
                 train_items=[(relative_path(p), y) for p, y in train_items],
                 trials=[(relative_path(a), relative_path(b), y) for a, b, y in trials]),
            Path(CKPT_DIR) / f"protocol_{RUN_NAME}.json")
print("Training utterances:", len(train_items), "trials:", len(trials), "positive:", n_each)
print("Compare these between VAM and no-VAM:", SPLIT_HASH, TRAIN_HASH, DATA_HASH, TRIALS_HASH)

def crop_audio(path, seconds, center=True, generator=None):
    wav, rate = sf.read(path, dtype="float32")
    if rate != SR or wav.ndim != 1:
        raise ValueError(f"Expected prepared mono {SR} Hz waveform: {path}")
    length = int(seconds*SR)
    if len(wav) < length:
        wav = np.pad(wav, (0, length-len(wav)))
    start = (len(wav)-length)//2 if center else generator.randint(0, len(wav)-length)
    return torch.from_numpy(wav[start:start+length].copy())

class SpeakerDataset(torch.utils.data.Dataset):
    def __init__(self, items):
        self.items, self.epoch = items, 0
    def __len__(self):
        return len(self.items)
    def __getitem__(self, index):
        path, label = self.items[index]
        # Match the crop policy, and make crop choices identical across architectures.
        generator = random.Random(SEED + 1000003*self.epoch + index)
        return crop_audio(path, TRAIN_SECONDS, center=False, generator=generator), label

train_ds = SpeakerDataset(train_items)
if len(train_ds) < BATCH_SIZE:
    raise ValueError("Fewer training examples than one physical batch")
