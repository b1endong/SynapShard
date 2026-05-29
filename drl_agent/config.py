# config.py - hyperparameters and dimensions for the DRL shard optimizer

import json
import logging
import warnings
from pathlib import Path

logger = logging.getLogger(__name__)

__all__ = [
    "G", "OOV_GROUP", "NUM_SHARDS", "K_HISTORY", "NUM_GROUPS",
    "DIM_STATE", "NUM_ACTIONS", "ACTIONS_PER_STEP", "COOLDOWN_STEPS",
    "OVERLOAD_FACTOR", "VAL_EVERY_STEPS", "PATIENCE",
    "TRAIN_EPOCHS_DIR", "VAL_EPOCHS_DIR", "CHECKPOINT_DIR",
]

_META_PATH = Path(__file__).parent.parent / "./data/grouped/meta.json"

if _META_PATH.exists():
    _meta = json.loads(_META_PATH.read_text())
    G           = _meta["G_effective"]
    OOV_GROUP   = _meta.get("OOV_group", -1)
else:
    # fallback when meta.json hasn't been generated yet
    warnings.warn(f"meta.json not found at {_META_PATH}, using defaults G=256")
    G         = 256
    OOV_GROUP = -1

# sharding
NUM_SHARDS = 16
K_HISTORY  = 3
NUM_GROUPS = G

# state dim: G*N + G + G + N*k + k
DIM_STATE   = G * NUM_SHARDS + G + G + NUM_SHARDS * K_HISTORY + K_HISTORY

# action space: G migrations + 1 no-op
NUM_ACTIONS = G * NUM_SHARDS + 1

# training
ACTIONS_PER_STEP = 5
COOLDOWN_STEPS   = 3
OVERLOAD_FACTOR  = 1.5

# validation / early stopping
VAL_EVERY_STEPS = 256
PATIENCE        = 10

# paths (relative to project root)
_BASE = Path(__file__).parent.parent
TRAIN_EPOCHS_DIR = str(_BASE / "data/epochs/train")
VAL_EPOCHS_DIR   = str(_BASE / "data/epochs/val")
CHECKPOINT_DIR   = str(_BASE / "checkpoints")

logger.info(
    "[config] G=%d | N=%d | DIM_STATE=%d | NUM_ACTIONS=%d",
    G, NUM_SHARDS, DIM_STATE, NUM_ACTIONS,
)