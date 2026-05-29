# test_reward.py - unit tests for reward function

import numpy as np
import pytest

from drl_agent.train import compute_reward


class TestComputeReward:

    def test_positive_csr_improvement(self):
        """Reward should be positive when CSR decreases."""
        shard_load = np.array([100, 100, 100, 100], dtype=np.float32)
        reward = compute_reward(csr_before=0.8, csr_after=0.7, shard_load=shard_load)
        assert reward > 0

    def test_negative_csr_degradation(self):
        """Improving CSR gives higher reward than degrading."""
        shard_load = np.array([100, 100, 100, 100], dtype=np.float32)
        reward_good = compute_reward(csr_before=0.8, csr_after=0.7, shard_load=shard_load)
        reward_bad = compute_reward(csr_before=0.7, csr_after=0.8, shard_load=shard_load)
        assert reward_good > reward_bad

    def test_zero_csr_change(self):
        """No CSR change with balanced load gives level bonus only."""
        shard_load = np.array([100, 100, 100, 100], dtype=np.float32)
        reward = compute_reward(csr_before=0.5, csr_after=0.5, shard_load=shard_load)
        expected_level_bonus = (1.0 - 0.5) * 5.0
        assert abs(reward - expected_level_bonus) < 1e-5

    def test_load_imbalance_penalty(self):
        """Imbalanced load should reduce reward."""
        balanced = np.array([100, 100, 100, 100], dtype=np.float32)
        imbalanced = np.array([400, 50, 50, 100], dtype=np.float32)
        assert compute_reward(0.5, 0.5, balanced) > compute_reward(0.5, 0.5, imbalanced)

    def test_perfect_csr(self):
        """CSR=0 gives max level bonus."""
        shard_load = np.array([100, 100, 100, 100], dtype=np.float32)
        reward = compute_reward(csr_before=0.0, csr_after=0.0, shard_load=shard_load)
        assert abs(reward - 5.0) < 1e-5

    def test_reward_is_finite(self):
        """Reward should handle zero load without NaN."""
        shard_load = np.array([0, 0, 0, 0], dtype=np.float32)
        reward = compute_reward(0.5, 0.5, shard_load)
        assert np.isfinite(reward)

    def test_delta_csr_scaling(self):
        """Delta CSR is scaled by 100x."""
        shard_load = np.array([100, 100, 100, 100], dtype=np.float32)
        r1 = compute_reward(0.50, 0.49, shard_load)
        r2 = compute_reward(0.50, 0.50, shard_load)
        delta = r1 - r2
        assert 0.9 < delta < 1.2
