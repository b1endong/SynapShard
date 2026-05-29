// =============================================================================
// S-SHARD Migration v2 — Core Data Types
// =============================================================================
//
// Defines the domain model for migration proofs in the S-SHARD system.
// Each type maps directly to a concept in the 5-Phase migration protocol.
//
// Hierarchy:
//   Account → Group (community) → MigrationBatch → Epoch
//
// Field arithmetic uses Goldilocks field (p = 2^64 - 2^32 + 1) which is
// native to Plonky2's FRI-based proof system.
// =============================================================================

use plonky2::field::goldilocks_field::GoldilocksField;

pub type F = GoldilocksField;

// ---------------------------------------------------------------------------
// Core constants — match the experiment parameters from the paper
// ---------------------------------------------------------------------------

/// Number of groups migrating simultaneously in the benchmark.
pub const NUM_GROUPS: usize = 4;

/// Number of accounts per group (paper specification).
pub const ACCOUNTS_PER_GROUP: usize = 10_000;

/// Total accounts across all groups: 4 × 50,000 = 200,000.
pub const TOTAL_ACCOUNTS: usize = NUM_GROUPS * ACCOUNTS_PER_GROUP;

/// Merkle tree depth for 50,000 accounts: ceil(log2(50000)) = 16.
/// We use depth 16 to accommodate up to 65,536 leaves.
pub const MERKLE_DEPTH: usize = 16;

/// Number of shards in the system (for shard-id range checks).
pub const MAX_SHARDS: usize = 16;

// ---------------------------------------------------------------------------
// Batch size for leaf circuits
// ---------------------------------------------------------------------------
// Building a Plonky2 circuit with 50,000 Merkle inclusion proofs inline is
// infeasible (billions of gates). Instead, we "batch" the 50k accounts into
// smaller sub-batches. Each sub-batch generates one leaf proof. Then we
// recursively aggregate all leaf proofs for a group into one Level-0 proof.
//
// BATCH_SIZE = 500 accounts per leaf circuit is a pragmatic trade-off:
//   - ~500 Poseidon hashes × 16 depth = ~8,000 hash operations
//   - Circuit size ~2^17 gates → provable in ~0.5–2s on modern hardware
//   - 50,000 / 500 = 100 leaf proofs per group → 400 total leaf proofs
// ---------------------------------------------------------------------------

/// Number of accounts proven per leaf circuit invocation.
pub const BATCH_SIZE: usize = 100;

/// Number of leaf proofs per group.
pub const LEAVES_PER_GROUP: usize = ACCOUNTS_PER_GROUP / BATCH_SIZE; // 100

// ---------------------------------------------------------------------------
// Account representation
// ---------------------------------------------------------------------------

/// Represents a single account being migrated.
///
/// In the real S-SHARD system, `account_hash` would be H(address || nonce || storage_root).
/// For simulation, we use a deterministic hash from a sequential index.
#[derive(Clone, Debug)]
pub struct Account {
    /// Poseidon hash of the account's full state (address + nonce + storage_root).
    pub account_hash: F,

    /// Balance of the account (in the smallest unit of the native token).
    pub balance: F,

    /// Index of the Merkle leaf in the group's state tree.
    pub leaf_index: usize,

    /// Merkle authentication path from leaf to root (length = MERKLE_DEPTH).
    /// Each element is a sibling hash at that level.
    pub merkle_path: Vec<F>,
}

/// Represents a group (community) of accounts migrating together.
///
/// In S-SHARD, a "Group" is a cluster of accounts identified by the DRL agent
/// as having high cross-shard transaction affinity. The entire group moves
/// atomically from source_shard to dest_shard.
#[derive(Clone, Debug)]
pub struct MigrationGroup {
    /// Unique identifier for this group.
    pub group_id: u64,

    /// Source shard index (where accounts currently reside).
    pub source_shard: u64,

    /// Destination shard index (where accounts will move to).
    pub dest_shard: u64,

    /// The Merkle root of the group's accounts BEFORE migration (G_old).
    pub state_root_old: F,

    /// All accounts in this group (exactly ACCOUNTS_PER_GROUP).
    pub accounts: Vec<Account>,

    /// Total balance of all accounts (precomputed for witness generation).
    pub total_balance: u64,
}

/// Timing metrics collected during the benchmark.
#[derive(Clone, Debug, Default)]
pub struct BenchmarkMetrics {
    // Level 0 — Leaf proofs
    pub leaf_circuit_build_ms: f64,
    pub leaf_prove_total_ms: f64,
    pub leaf_prove_per_group_ms: Vec<f64>,
    pub leaf_proof_count: usize,

    // Level 1 — Aggregate per destination
    pub l1_circuit_build_ms: f64,
    pub l1_aggregate_ms: f64,
    pub l1_proof_count: usize,

    // Level 2 — Master proof
    pub l2_circuit_build_ms: f64,
    pub l2_aggregate_ms: f64,

    // Verification
    pub master_verify_ms: f64,
    pub master_proof_size_bytes: usize,

    // End-to-end
    pub total_zkp_ms: f64,
}
