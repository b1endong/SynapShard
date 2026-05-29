# test_action_masking.py - tests for action mask and decode

import numpy as np
import pytest

from drl_agent.train import build_action_mask, decode_action
from drl_agent.config import NUM_SHARDS, G, NUM_ACTIONS, OVERLOAD_FACTOR


class TestBuildActionMask:

    @pytest.fixture
    def basic_setup(self):
        group_to_shard = np.zeros(G, dtype=np.int32)
        shard_load = np.ones(NUM_SHARDS, dtype=np.float32) * 100
        cooldown_timers = np.zeros(G, dtype=np.int32)
        return group_to_shard, shard_load, cooldown_timers

    def test_mask_shape(self, basic_setup):
        """Mask should have NUM_ACTIONS elements."""
        mask = build_action_mask(*basic_setup)
        assert mask.shape == (NUM_ACTIONS,)

    def test_noop_always_valid(self, basic_setup):
        """No-op is always valid."""
        mask = build_action_mask(*basic_setup)
        assert mask[-1] == 1.0

    def test_same_shard_masked(self):
        """Can't move a group to its current shard."""
        g2s = np.array([0] * G, dtype=np.int32)
        shard_load = np.ones(NUM_SHARDS, dtype=np.float32) * 100
        cooldown = np.zeros(G, dtype=np.int32)
        mask = build_action_mask(g2s, shard_load, cooldown)
        idx = 0 * NUM_SHARDS + 0
        assert mask[idx] == 0.0

    def test_cooldown_masked(self):
        """Groups in cooldown have all moves masked."""
        g2s = np.zeros(G, dtype=np.int32)
        shard_load = np.ones(NUM_SHARDS, dtype=np.float32) * 100
        cooldown = np.zeros(G, dtype=np.int32)
        cooldown[0] = 3
        mask = build_action_mask(g2s, shard_load, cooldown)
        for s in range(NUM_SHARDS):
            assert mask[0 * NUM_SHARDS + s] == 0.0

    def test_overloaded_shard_masked(self):
        """Moves to overloaded shards are masked."""
        g2s = np.array([g % NUM_SHARDS for g in range(G)], dtype=np.int32)
        cooldown = np.zeros(G, dtype=np.int32)
        shard_load = np.ones(NUM_SHARDS, dtype=np.float32) * 100
        shard_load[1] = 100 * OVERLOAD_FACTOR + 50
        mask = build_action_mask(g2s, shard_load, cooldown)
        for g_idx in range(min(5, G)):
            if g2s[g_idx] != 1:
                idx = g_idx * NUM_SHARDS + 1
                assert mask[idx] == 0.0, f"group {g_idx} should not move to overloaded shard 1"

    def test_at_least_one_valid(self, basic_setup):
        """Always at least 1 valid action."""
        mask = build_action_mask(*basic_setup)
        assert mask.sum() >= 1.0

    def test_mask_values_binary(self, basic_setup):
        """All values are 0 or 1."""
        mask = build_action_mask(*basic_setup)
        assert np.all((mask == 0.0) | (mask == 1.0))


class TestDecodeAction:

    def test_noop_action(self):
        """Last index decodes to None."""
        assert decode_action(G * NUM_SHARDS) is None

    def test_migration_action(self):
        """Non-noop decodes to (group, shard)."""
        assert decode_action(0) == (0, 0)
        assert decode_action(NUM_SHARDS) == (1, 0)
        assert decode_action(1) == (0, 1)

    def test_roundtrip(self):
        """Encoding then decoding gives original values."""
        for g in range(min(10, G)):
            for s in range(NUM_SHARDS):
                action = g * NUM_SHARDS + s
                assert decode_action(action) == (g, s)

    def test_last_valid_migration(self):
        """Last migration action before no-op."""
        action = G * NUM_SHARDS - 1
        assert decode_action(action) == (G - 1, NUM_SHARDS - 1)
