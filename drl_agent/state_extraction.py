# state_extraction.py - build observation vector and compute CSR

import numpy as np


def extract_epoch_state(
    epoch_txs: np.ndarray,
    group_to_shard: np.ndarray,
    group_load: np.ndarray,
    num_shards: int,
    num_groups: int,
    history_local: np.ndarray,
    history_global: np.ndarray,
) -> np.ndarray:
    # Build full observation vector for one epoch
    # returns flat float32 array of dim G*N + 2*G + N*k + k
    G = num_groups
    N = num_shards

    # interaction matrix M (G x N)
    M = np.zeros((G, N), dtype=np.float32)
    for sg, rg in epoch_txs:
        dst_shard = group_to_shard[rg]
        M[sg, dst_shard] += 1.0

    # row-normalize
    row_sums = M.sum(axis=1, keepdims=True)
    row_sums = np.maximum(row_sums, 1.0)
    M_norm = M / row_sums

    # group load
    L = group_load.astype(np.float32)

    # per-group cross-shard ratio
    C = np.zeros(G, dtype=np.float32)
    for g in range(G):
        total = M[g].sum()
        if total > 0:
            intra = M[g, group_to_shard[g]]
            C[g] = 1.0 - intra / total

    # history vectors
    H_local = history_local.flatten().astype(np.float32)
    H_global = history_global.astype(np.float32)

    state = np.concatenate([
        M_norm.flatten(),
        L,
        C,
        H_local,
        H_global,
    ])

    return state


def compute_shard_csr(
    epoch_txs: np.ndarray,
    group_to_shard: np.ndarray,
    num_shards: int,
) -> tuple[np.ndarray, float]:
    # returns (per_shard_csr, global_csr)
    N = num_shards

    shard_total = np.zeros(N, dtype=np.int64)
    shard_cross = np.zeros(N, dtype=np.int64)

    for sg, rg in epoch_txs:
        src_shard = group_to_shard[sg]
        dst_shard = group_to_shard[rg]
        shard_total[src_shard] += 1
        if src_shard != dst_shard:
            shard_cross[src_shard] += 1

    per_shard_csr = np.divide(
        shard_cross.astype(np.float32),
        np.maximum(shard_total.astype(np.float32), 1.0),
    )

    total = shard_total.sum()
    cross = shard_cross.sum()
    global_csr = float(cross / max(total, 1))

    return per_shard_csr, global_csr
