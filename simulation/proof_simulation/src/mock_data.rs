// =============================================================================
// S-SHARD Migration v2 — Mock Data Generator
// =============================================================================
//
// Generates deterministic test data for the ZKP benchmark:
//   - 4 groups × 50,000 accounts = 200,000 accounts total
//   - Each account has a unique Poseidon hash and a Merkle inclusion path
//   - Merkle trees are built using Poseidon hashing (consistent with circuit)
//
// The mock data is designed so that all circuit constraints are satisfiable:
//   (1) Merkle inclusion proofs are valid against the computed root
//   (2) Balance sums are exact (no rounding)
//   (3) DA commitment hashes match
//   (4) Policy signatures are deterministic
// =============================================================================

use plonky2::field::types::Field;
use plonky2::hash::poseidon::PoseidonHash;
use plonky2::plonk::config::Hasher;

use crate::types::*;

/// Build a Poseidon-based Merkle tree from `leaves` and return:
///   - `root`: the Merkle root hash (single field element, first component)
///   - `paths`: authentication path for each leaf (Vec of sibling hashes)
///
/// Tree is padded to the next power of 2 with zero-leaves.
/// This uses Poseidon 2-to-1 compression as H(left, right).
pub fn build_merkle_tree(leaves: &[F]) -> (F, Vec<Vec<F>>) {
    let n = leaves.len();
    let depth = MERKLE_DEPTH;
    let tree_size = 1 << depth; // 2^16 = 65536

    // Initialize leaf layer (pad with zeros)
    let mut current_layer: Vec<F> = vec![F::ZERO; tree_size];
    for (i, leaf) in leaves.iter().enumerate() {
        current_layer[i] = *leaf;
    }

    // Store all layers for path extraction
    let mut layers: Vec<Vec<F>> = Vec::with_capacity(depth + 1);
    layers.push(current_layer.clone());

    // Build tree bottom-up
    for _level in 0..depth {
        let prev = layers.last().unwrap();
        let mut next_layer = Vec::with_capacity(prev.len() / 2);
        for pair in prev.chunks(2) {
            let hash = PoseidonHash::hash_no_pad(&[pair[0], pair[1]]);
            next_layer.push(hash.elements[0]);
        }
        layers.push(next_layer);
    }

    let root = layers[depth][0];

    // Extract authentication paths
    let mut paths = Vec::with_capacity(n);
    for leaf_idx in 0..n {
        let mut path = Vec::with_capacity(depth);
        let mut idx = leaf_idx;
        for level in 0..depth {
            let sibling_idx = idx ^ 1; // flip last bit to get sibling
            path.push(layers[level][sibling_idx]);
            idx >>= 1; // move to parent
        }
        paths.push(path);
    }

    (root, paths)
}

/// Generate all 4 migration groups with deterministic mock data.
///
/// Group layout (Many-to-Many scenario):
///   Group 0: Shard 0 → Shard 2
///   Group 1: Shard 0 → Shard 3
///   Group 2: Shard 1 → Shard 2
///   Group 3: Shard 1 → Shard 3
///
/// This creates a 2×2 many-to-many migration pattern where:
///   - 2 source shards (0, 1) each contribute 2 groups
///   - 2 destination shards (2, 3) each receive 2 groups
pub fn generate_migration_groups() -> Vec<MigrationGroup> {
    let group_configs = [
        (0u64, 0u64, 2u64), // group_id, source_shard, dest_shard
        (1,    0,    3),
        (2,    1,    2),
        (3,    1,    3),
    ];

    log::info!("Generating {} groups × {} accounts = {} total accounts",
        NUM_GROUPS, ACCOUNTS_PER_GROUP, TOTAL_ACCOUNTS);

    let mut groups = Vec::with_capacity(NUM_GROUPS);

    for &(group_id, source, dest) in &group_configs {
        log::info!("  Building Group {} (Shard {} → Shard {}): {} accounts + Merkle tree (depth {})",
            group_id, source, dest, ACCOUNTS_PER_GROUP, MERKLE_DEPTH);

        // Generate account hashes deterministically
        // Hash = Poseidon(group_id || account_index) to ensure global uniqueness
        let base_offset = group_id * ACCOUNTS_PER_GROUP as u64;
        let mut leaf_hashes = Vec::with_capacity(ACCOUNTS_PER_GROUP);
        let mut balances = Vec::with_capacity(ACCOUNTS_PER_GROUP);

        for i in 0..ACCOUNTS_PER_GROUP {
            let account_idx = base_offset + i as u64;
            // Deterministic hash: H(group_id, index)
            let h = PoseidonHash::hash_no_pad(&[
                F::from_canonical_u64(group_id),
                F::from_canonical_u64(account_idx),
            ]);
            leaf_hashes.push(h.elements[0]);
            // Balance: 100 + (i % 1000) to create variation but deterministic
            balances.push(100 + (i as u64 % 1000));
        }

        // Build Merkle tree for this group
        let (root, paths) = build_merkle_tree(&leaf_hashes);

        // Assemble accounts
        let mut accounts = Vec::with_capacity(ACCOUNTS_PER_GROUP);
        let mut total_balance: u64 = 0;
        for i in 0..ACCOUNTS_PER_GROUP {
            total_balance += balances[i];
            accounts.push(Account {
                account_hash: leaf_hashes[i],
                balance: F::from_canonical_u64(balances[i]),
                leaf_index: i,
                merkle_path: paths[i].clone(),
            });
        }

        groups.push(MigrationGroup {
            group_id,
            source_shard: source,
            dest_shard: dest,
            state_root_old: root,
            accounts,
            total_balance,
        });

        log::info!("    Root = {:?}, Total balance = {}", root, total_balance);
    }

    groups
}

/// Compute a DA commitment hash for a group's account data.
/// This simulates the Celestia delta_root: H(all account hashes concatenated).
pub fn compute_da_commitment(accounts: &[Account]) -> F {
    // Chain hash: H(H(...H(H(a0, a1), a2)...), a_{n-1})
    // We chunk to avoid extremely long hash inputs
    let mut running = F::ZERO;
    for chunk in accounts.chunks(64) {
        let mut inputs: Vec<F> = vec![running];
        for acc in chunk {
            inputs.push(acc.account_hash);
            inputs.push(acc.balance);
        }
        let h = PoseidonHash::hash_no_pad(&inputs);
        running = h.elements[0];
    }
    running
}

/// Simulate a BLS signature from the Leader Shard.
/// In production, this would be a real BLS12-381 aggregate signature.
/// For the circuit benchmark, we use H(shard_id || epoch || group_id) as a
/// deterministic mock — the circuit checks that this value matches the
/// expected computation, not that it's a real BLS signature.
pub fn mock_bls_signature(shard_id: u64, epoch: u64, group_id: u64) -> F {
    let h = PoseidonHash::hash_no_pad(&[
        F::from_canonical_u64(shard_id),
        F::from_canonical_u64(epoch),
        F::from_canonical_u64(group_id),
        // BLS domain separator
        F::from_canonical_u64(0xB15D_00A1),
    ]);
    h.elements[0]
}
