# shard_state.py - manages dynamic group-to-shard mapping

import json
import logging
import pickle
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


class ShardStateManager:
    # Maintains community_map (static) and group_to_shard (dynamic)
    def __init__(
        self,
        community_map_path: str,
        shard_state_path: str,
        num_groups: int,
        num_shards: int,
    ) -> None:
        self.shard_state_path = Path(shard_state_path)
        self.num_groups = num_groups
        self.num_shards = num_shards

        with open(community_map_path, "rb") as f:
            self._community_map: dict[str, int] = pickle.load(f)

        if self.shard_state_path.exists():
            self._load()
        else:
            # balanced init (round-robin)
            self._group_to_shard = np.zeros(num_groups, dtype=np.int32)
            for g in range(num_groups):
                self._group_to_shard[g] = g % num_shards
            self._save()

    def get_shard_for_address(self, address: str) -> int:
        group = self._community_map.get(address, 0)
        if group >= self.num_groups:
            logger.warning("group %d out of range, wrapping", group)
            group = group % self.num_groups
        return int(self._group_to_shard[group])

    def get_shard_for_group(self, group_id: int) -> int:
        return int(self._group_to_shard[group_id])

    @property
    def group_to_shard(self) -> np.ndarray:
        return self._group_to_shard.copy()

    def migrate(self, group_id: int, target_shard: int) -> None:
        assert 0 <= group_id < self.num_groups
        self._group_to_shard[group_id] = target_shard

    def apply_group_to_shard(self, arr: np.ndarray) -> None:
        assert len(arr) == self.num_groups
        self._group_to_shard = arr.astype(np.int32)

    def save(self) -> None:
        self._save()

    def _save(self) -> None:
        self.shard_state_path.parent.mkdir(parents=True, exist_ok=True)
        state = {str(g): int(s) for g, s in enumerate(self._group_to_shard)}
        self.shard_state_path.write_text(json.dumps(state, indent=2))

    def _load(self) -> None:
        state = json.loads(self.shard_state_path.read_text())
        self._group_to_shard = np.array(
            [state.get(str(g), g % self.num_shards) for g in range(self.num_groups)],
            dtype=np.int32
        )
        logger.info("loaded shard state from %s", self.shard_state_path)