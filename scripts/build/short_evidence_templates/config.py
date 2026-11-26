# The baseline recipe is copied from stage4/mohamed/contribution_mohamed.ipynb.
# All experiments must load the SAME trained checkpoint, never a fresh encoder.
METHOD = "__METHOD__"
RUN_NAME = "idea_" + METHOD
BASELINE_CHECKPOINT = None  # REQUIRED: /kaggle/input/<your-output>/duration_phonetic_matching.pt
ADAPTER_CHECKPOINT = None   # optional: resume from attached idea_<method>.pt
FEATURE_CACHE_INPUT = None  # optional: attached output's ideas_feature_cache directory
EVALUATION_ONLY = False
SEED = 1234
SR = 16000
EPOCHS = 12
TRAIN_SECONDS = (1, 2, 3, 4, 5, 6)
TEST_SECONDS = (1, 2, 3, 4, 5, 6)
MATCHED_TEST_SECONDS = (1, 2, 3)
N_TRIALS = 8000
POOL_PER_SPK = 40
MAX_PER_SPK = 60
VAL_PER_SPK = 4
BANK_REFS_PER_SPK = 4  # copied eligibility check; does not add any utterances
MICRO_BATCH = 4
ACCUM_STEPS = 4
EVAL_BATCH_SIZE = 4
PEAK_LR = 2e-4
WEIGHT_DECAY = 1e-5
WARMUP = 300
P_TARGET = 0.05
VALIDATE_EVERY = 3
RESUME = True
REQUIRE_REFERENCE_FINGERPRINTS = True
EVAL_LONG_COHORT = True
EVAL_MISMATCHED = False  # optional 6x6 matrix, supplementary cohort only

# Explicit NEW-module parameters. The frozen baseline is never retrained here.
PROTECT_FROM_SECONDS = 3.0
ADAPTER_TRAIN_SECONDS = (1, 2)
ADAPTER_EPOCHS = EPOCHS
HIDDEN = 256
PROJECTION_DIM = 64
RESIDUAL_RANK = 32
MAX_CORRECTION_NORM = 0.20
RECON_SCORE_WEIGHT = 0.10
RECON_WEIGHT = 0.10
IDENTITY_WEIGHT = 0.10
ANCHOR_WEIGHT = 0.01
MASK_GROUP_PROB = 0.25
MIN_GROUP_MASS = 0.01
STRENGTH_GRID = (0.0, 0.25, 0.5, 1.0)  # choose on validation, NEVER on test
PHONE_MODEL = "facebook/wav2vec2-lv-60-espeak-cv-ft"
PHONE_REVISION = None       # first run resolves a revision; adapter records and reuses it
PHONE_GROUPS = ("vowel", "stop", "fricative", "affricate", "nasal", "approximant", "other")
G = len(PHONE_GROUPS)
STAT_DIM = 2 * PROJECTION_DIM

# Keep filenames/adapter configurations stable when moving an attached checkpoint.
CONFIG = {key: value for key, value in list(globals().items())
          if key.isupper() and isinstance(value, (str, int, float, bool, tuple, type(None)))
          and key not in {"BASELINE_CHECKPOINT", "ADAPTER_CHECKPOINT", "FEATURE_CACHE_INPUT",
                          "EVALUATION_ONLY", "RESUME"}}
print(RUN_NAME, CONFIG)
