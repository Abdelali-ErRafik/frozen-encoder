# Paired French experiment. The two notebooks differ ONLY in USE_ARCHIVE.
USE_ARCHIVE = __USE_ARCHIVE__
GATE = False
TRAIN_SECONDS = 1.0
TEST_SECONDS = (1, 2, 3)
EPOCHS = 12
SEED = 1234
SR = 16000
BATCH_SIZE = 16
NUM_WORKERS = 2
MAX_SPK = 251
MAX_PER_SPK = 60
POOL_PER_SPK = 40
N_TRIALS = 8000
PEAK_LR = 2e-4
WEIGHT_DECAY = 1e-5
WARMUP = 300
P_TARGET = 0.05

DATASET_ID = "facebook/multilingual_librispeech"
LANGUAGE = "french"
SOURCE_SPLIT = "train"
# Immutable HF revision verified against the dataset repository.
DATASET_REVISION = "2e83e61823b4c47dcbcb1980bb88601274127609"
# Optional: attach the first run's output and point to its mls_french directory.
# Both notebooks can also download independently: selection stays deterministic.
PREPARED_DATA_DIR = None
CHECKPOINT_PATH = None  # optional attached checkpoint to resume/evaluate THIS run
RESUME = True
EVALUATION_ONLY = False
RUN_NAME = "mls_french_train1s_" + ("vam" if USE_ARCHIVE else "novam")
CKPT_DIR = "/kaggle/working"
CONFIG = dict(dataset=DATASET_ID, language=LANGUAGE, source_split=SOURCE_SPLIT,
              revision=DATASET_REVISION, train_seconds=TRAIN_SECONDS,
              test_seconds=list(TEST_SECONDS), use_archive=USE_ARCHIVE, gate=GATE,
              epochs=EPOCHS, seed=SEED, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS,
              max_speakers=MAX_SPK, max_per_speaker=MAX_PER_SPK,
              pool_per_speaker=POOL_PER_SPK, n_trials=N_TRIALS,
              peak_lr=PEAK_LR, weight_decay=WEIGHT_DECAY, warmup=WARMUP, p_target=P_TARGET)
print(RUN_NAME, CONFIG)
