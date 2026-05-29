# config.py - preprocessing paths and leiden hyperparameters

from pathlib import Path

RAW_DIR = Path("./raw_data")
CLEANED_DIR = Path("./cleaned")
TRAIN_DIR = Path("./splits/train")
VAL_DIR = Path("./splits/val")
TEST_DIR = Path("./splits/test")
GROUPED_DIR = Path("./grouped")
GROUPED_DIR.mkdir(parents=True, exist_ok=True)
COMMUNITY_MAP_PATH  = GROUPED_DIR / "community_map.pkl"
GROUP_REGISTRY_PATH = GROUPED_DIR / "group_registry.json"
META_PATH           = GROUPED_DIR / "meta.json"
SHARD_STATE_PATH    = GROUPED_DIR / "shard_state.json"

RAW_FILES = [
    "15000000to15249999_BlockTransaction_cleaned.parquet",
    "15250000to15499999_BlockTransaction_cleaned.parquet",
    "15500000to15749999_BlockTransaction_cleaned.parquet",
    "15750000to15999999_BlockTransaction_cleaned.parquet",
]

NUM_SHARDS = 16

# train/val/test split ratio
TRAIN_RATIO = 0.60
VAL_RATIO   = 0.20
TEST_RATIO  = 0.20

# leiden parameters
LEIDEN_RESOLUTION   = 1.0
LEIDEN_N_ITERATIONS = 10
TARGET_NUM_GROUPS   = 256

N_TXS_PER_EPOCH = 50_000
