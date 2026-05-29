# test_state_extraction.py - tests for observation vector and CSR

import numpy as np
import pytest

from drl_agent.state_extraction import extract_epoch_state, compute_shard_csr


class TestExtractEpochState:

    @pytest.fixture
    def simple_setup(self):
        G, N, k = 4, 2, 3
        epoch_txs = np.array([[0, 1], [1, 0], [2, 3], [3, 2]], dtype=np.int64)
        group_to_shard = np.array([0, 0, 1, 1], dtype=np.int32)
        group_load = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)
        history_local = np.zeros((N, k), dtype=np.float32)
        history_global = np.zeros(k, dtype=np.float32)
        return epoch_txs, group_to_shard, group_load, N, G, history_local, history_global

    def test_output_shape(self, simple_setup):
        """State vector has correct dim."""
        epoch_txs, g2s, gl, N, G, hl, hg = simple_setup
        k = hl.shape[1]
        state = extract_epoch_state(epoch_txs, g2s, gl, N, G, hl, hg)
        expected_dim = G * N + G + G + N * k + k
        assert state.shape == (expected_dim,)

    def test_output_dtype(self, simple_setup):
        """Should be float32."""
        state = extract_epoch_state(*simple_setup)
        assert state.dtype == np.float32

    def test_all_intra_shard_zero_csr(self, simple_setup):
        """All intra-shard txs should give C=0."""
        epoch_txs, g2s, gl, N, G, hl, hg = simple_setup
        state = extract_epoch_state(epoch_txs, g2s, gl, N, G, hl, hg)
        c_start = G * N + G
        C = state[c_start:c_start + G]
        np.testing.assert_array_almost_equal(C, 0.0, decimal=5)

    def test_cross_shard_positive_csr(self):
        """Cross-shard txs should produce positive CSR."""
        G, N, k = 4, 2, 3
        epoch_txs = np.array([[0, 2], [0, 2], [0, 2]], dtype=np.int64)
        g2s = np.array([0, 0, 1, 1], dtype=np.int32)
        gl = np.ones(G, dtype=np.float32) / G
        hl = np.zeros((N, k), dtype=np.float32)
        hg = np.zeros(k, dtype=np.float32)

        state = extract_epoch_state(epoch_txs, g2s, gl, N, G, hl, hg)
        c_start = G * N + G
        C = state[c_start:c_start + G]
        assert C[0] == pytest.approx(1.0, abs=1e-5)

    def test_m_flat_row_normalized(self, simple_setup):
        """M_flat rows should sum to ~1."""
        state = extract_epoch_state(*simple_setup)
        G, N = 4, 2
        M_flat = state[:G * N].reshape(G, N)
        for g in range(G):
            row_sum = M_flat[g].sum()
            if row_sum > 0:
                assert abs(row_sum - 1.0) < 1e-5

    def test_empty_transactions(self):
        """Should handle empty tx array."""
        G, N, k = 4, 2, 3
        epoch_txs = np.empty((0, 2), dtype=np.int64)
        g2s = np.array([0, 0, 1, 1], dtype=np.int32)
        gl = np.ones(G, dtype=np.float32) / G
        hl = np.zeros((N, k), dtype=np.float32)
        hg = np.zeros(k, dtype=np.float32)

        state = extract_epoch_state(epoch_txs, g2s, gl, N, G, hl, hg)
        assert state.shape == (G * N + G + G + N * k + k,)
        assert np.all(np.isfinite(state))


class TestComputeShardCSR:

    def test_all_intra_shard(self):
        """CSR=0 when all txs are intra-shard."""
        epoch_txs = np.array([[0, 1], [2, 3]], dtype=np.int64)
        g2s = np.array([0, 0, 1, 1], dtype=np.int32)
        _, global_csr = compute_shard_csr(epoch_txs, g2s, num_shards=2)
        assert global_csr == pytest.approx(0.0, abs=1e-6)

    def test_all_cross_shard(self):
        """CSR=1 when all txs cross shards."""
        epoch_txs = np.array([[0, 2], [1, 3]], dtype=np.int64)
        g2s = np.array([0, 0, 1, 1], dtype=np.int32)
        _, global_csr = compute_shard_csr(epoch_txs, g2s, num_shards=2)
        assert global_csr == pytest.approx(1.0, abs=1e-6)

    def test_mixed_transactions(self):
        """CSR between 0 and 1 for mixed txs."""
        epoch_txs = np.array([[0, 1], [0, 2]], dtype=np.int64)
        g2s = np.array([0, 0, 1, 1], dtype=np.int32)
        _, global_csr = compute_shard_csr(epoch_txs, g2s, num_shards=2)
        assert 0 < global_csr < 1

    def test_per_shard_shape(self):
        """Per-shard CSR array has correct shape."""
        epoch_txs = np.array([[0, 1]], dtype=np.int64)
        g2s = np.array([0, 0, 1, 1], dtype=np.int32)
        per_shard, _ = compute_shard_csr(epoch_txs, g2s, num_shards=2)
        assert per_shard.shape == (2,)

    def test_empty_transactions(self):
        """Handles empty txs without error."""
        epoch_txs = np.empty((0, 2), dtype=np.int64)
        g2s = np.array([0, 0, 1, 1], dtype=np.int32)
        per_shard, global_csr = compute_shard_csr(epoch_txs, g2s, num_shards=2)
        assert global_csr == 0.0
        assert np.all(np.isfinite(per_shard))
