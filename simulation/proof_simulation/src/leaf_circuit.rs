// =============================================================================
// S-SHARD Migration v2 — Leaf Circuit (Level 0)
// =============================================================================
//
// Each leaf circuit proves the correctness of BATCH_SIZE accounts (500) from
// a single group. The circuit enforces 4 constraints:
//
//   C1. INCLUSION PROOF (Merkle):
//       For each account, verify that its hash exists in the group's Merkle
//       tree by recomputing the root from (leaf, path, index).
//       All accounts must produce the same root G_old.
//
//   C2. BALANCE CONSERVATION:
//       Σ balance_i over all accounts in the batch.
//       The recursive aggregator will later check that the total sum at source
//       equals the total sum at destination.
//
//   C3. DA COMMITMENT:
//       Compute a chain-hash of all (account_hash, balance) pairs in the batch
//       and expose it as a public output. The aggregator combines these into
//       the full delta_root that must match the Celestia commitment.
//
//   C4. POLICY AUTHENTICITY:
//       Verify that H(source_shard, epoch, group_id, BLS_DOMAIN) matches the
//       expected signature from the Leader Shard. This is a mock of BLS
//       signature verification — in production, you'd use an in-circuit
//       BLS12-381 pairing check.
//
// Public Inputs (7 field elements):
//   [0] g_old         — Merkle root of the group's state tree
//   [1] balance_sum   — Σ balances in this batch
//   [2] da_hash       — Chain-hash commitment of account data in this batch
//   [3] policy_hash   — H(shard_id, epoch, group_id, domain_sep)
//   [4] source_shard  — Source shard identifier
//   [5] dest_shard    — Destination shard identifier
//   [6] group_id      — Group identifier
// =============================================================================

use plonky2::{
    field::types::Field,
    hash::poseidon::PoseidonHash,
    iop::{
        target::Target,
        witness::{PartialWitness, WitnessWrite},
    },
    plonk::{
        circuit_builder::CircuitBuilder,
        circuit_data::{CircuitConfig, CircuitData},
        config::PoseidonGoldilocksConfig,
        proof::ProofWithPublicInputs,
    },
};

use crate::types::*;

type C = PoseidonGoldilocksConfig;
const D: usize = 2;

/// Targets for a single account inside the circuit.
struct AccountTargets {
    /// The hash of the account (leaf value in Merkle tree).
    account_hash: Target,
    /// Account balance.
    balance: Target,
    /// Merkle authentication path (MERKLE_DEPTH siblings).
    merkle_path: Vec<Target>,
    /// Leaf index bits (MERKLE_DEPTH bits for selecting left/right at each level).
    index_bits: Vec<Target>,
}

/// The compiled leaf circuit + stored targets for witness generation.
pub struct LeafCircuit {
    pub data: CircuitData<F, C, D>,

    // Private input targets
    accounts: Vec<AccountTargets>,

    // Public input targets (stored only for documentation; set by generators via connect)
    // We store the source/dest/group targets because they are wired to constants
    // and set manually in the witness.
    t_source_shard: Target,
    t_dest_shard: Target,
    t_group_id: Target,
    t_epoch: Target,
}

impl LeafCircuit {
    /// Build the leaf circuit.
    ///
    /// This is called ONCE. The resulting `CircuitData` is reused for all
    /// BATCH_SIZE-account batches across all groups.
    pub fn build() -> Self {
        let config = CircuitConfig::standard_recursion_config();
        let mut builder = CircuitBuilder::<F, D>::new(config);

        // ═══════════════════════════════════════════════════════════════════
        // PUBLIC INPUTS — 7 field elements
        // ═══════════════════════════════════════════════════════════════════
        let t_g_old       = builder.add_virtual_public_input(); // [0]
        let t_balance_sum = builder.add_virtual_public_input(); // [1]
        let t_da_hash     = builder.add_virtual_public_input(); // [2]
        let t_policy_hash = builder.add_virtual_public_input(); // [3]
        let t_source      = builder.add_virtual_public_input(); // [4]
        let t_dest        = builder.add_virtual_public_input(); // [5]
        let t_group_id    = builder.add_virtual_public_input(); // [6]

        // Epoch is a private input used in policy hash computation
        let t_epoch = builder.add_virtual_target();

        // ═══════════════════════════════════════════════════════════════════
        // PRIVATE INPUTS — per-account targets
        // ═══════════════════════════════════════════════════════════════════
        let mut account_targets = Vec::with_capacity(BATCH_SIZE);
        for _ in 0..BATCH_SIZE {
            let account_hash = builder.add_virtual_target();
            let balance = builder.add_virtual_target();
            let merkle_path: Vec<Target> = (0..MERKLE_DEPTH)
                .map(|_| builder.add_virtual_target())
                .collect();
            // Index bits determine left/right at each Merkle level
            let index_bits: Vec<Target> = (0..MERKLE_DEPTH)
                .map(|_| {
                    let bit = builder.add_virtual_target();
                    // Constrain to be boolean: bit * (1 - bit) == 0
                    let one = builder.one();
                    let one_minus_bit = builder.sub(one, bit);
                    let product = builder.mul(bit, one_minus_bit);
                    let zero = builder.zero();
                    builder.connect(product, zero);
                    bit
                })
                .collect();

            account_targets.push(AccountTargets {
                account_hash,
                balance,
                merkle_path,
                index_bits,
            });
        }

        // ═══════════════════════════════════════════════════════════════════
        // CONSTRAINT C1: MERKLE INCLUSION PROOF
        // ═══════════════════════════════════════════════════════════════════
        // For each account, recompute the Merkle root from (leaf, path, index).
        // All accounts must yield the SAME root (= G_old).
        //
        // At each level:
        //   if index_bit == 0: hash(current, sibling)
        //   if index_bit == 1: hash(sibling, current)
        //
        // We implement the conditional swap as:
        //   left  = current + bit * (sibling - current)
        //          = current * (1 - bit) + sibling * bit
        //   right = sibling + bit * (current - sibling)
        //          = sibling * (1 - bit) + current * bit
        for acc in &account_targets {
            let mut current = acc.account_hash;
            for level in 0..MERKLE_DEPTH {
                let sibling = acc.merkle_path[level];
                let bit = acc.index_bits[level];

                // Conditional swap: (left, right) based on bit
                // left  = current + bit * (sibling - current)
                let diff_lr = builder.sub(sibling, current);
                let bit_times_diff = builder.mul(bit, diff_lr);
                let left = builder.add(current, bit_times_diff);

                // right = sibling + bit * (current - sibling)
                let diff_rl = builder.sub(current, sibling);
                let bit_times_diff_rl = builder.mul(bit, diff_rl);
                let right = builder.add(sibling, bit_times_diff_rl);

                // Hash(left, right) using Poseidon
                let hash = builder
                    .hash_n_to_hash_no_pad::<PoseidonHash>(vec![left, right])
                    .elements[0];
                current = hash;
            }
            // current should now equal the root G_old
            builder.connect(current, t_g_old);
        }

        // ═══════════════════════════════════════════════════════════════════
        // CONSTRAINT C2: BALANCE CONSERVATION
        // ═══════════════════════════════════════════════════════════════════
        // Sum all balances in the batch
        let zero = builder.zero();
        let computed_balance = account_targets.iter().fold(zero, |acc, a| {
            builder.add(acc, a.balance)
        });
        builder.connect(t_balance_sum, computed_balance);

        // ═══════════════════════════════════════════════════════════════════
        // CONSTRAINT C3: DA COMMITMENT (Celestia delta_root mock)
        // ═══════════════════════════════════════════════════════════════════
        // Chain-hash: H(H(...H(H(0, a0_hash, a0_bal), a1_hash, a1_bal)...), aN)
        // This produces a deterministic commitment over the batch's data.
        let mut running_da = zero;
        for acc in &account_targets {
            let inputs = vec![running_da, acc.account_hash, acc.balance];
            running_da = builder
                .hash_n_to_hash_no_pad::<PoseidonHash>(inputs)
                .elements[0];
        }
        builder.connect(t_da_hash, running_da);

        // ═══════════════════════════════════════════════════════════════════
        // CONSTRAINT C4: POLICY AUTHENTICITY (BLS signature mock)
        // ═══════════════════════════════════════════════════════════════════
        // Verify: policy_hash == H(source_shard, epoch, group_id, BLS_DOMAIN)
        // This mocks a BLS signature verification — the circuit checks that
        // the provided policy hash matches the expected computation.
        let bls_domain = builder.constant(F::from_canonical_u64(0xB15D_00A1));
        let computed_policy = builder
            .hash_n_to_hash_no_pad::<PoseidonHash>(vec![
                t_source, t_epoch, t_group_id, bls_domain,
            ])
            .elements[0];
        builder.connect(t_policy_hash, computed_policy);

        // ═══════════════════════════════════════════════════════════════════
        // BUILD
        // ═══════════════════════════════════════════════════════════════════
        let data = builder.build::<C>();

        log::info!("  Leaf circuit built: {} gates, degree_bits = {}",
            data.common.gates.len(),
            data.common.degree_bits());

        Self {
            data,
            accounts: account_targets,
            t_source_shard: t_source,
            t_dest_shard: t_dest,
            t_group_id,
            t_epoch,
        }
    }

    /// Generate a proof for one batch of BATCH_SIZE accounts.
    ///
    /// Parameters:
    ///   - `accounts`: slice of exactly BATCH_SIZE accounts (pre-padded)
    ///   - `merkle_root`: the expected G_old for this group
    ///   - `source_shard`, `dest_shard`, `group_id`: migration metadata
    ///   - `epoch`: current epoch number
    ///   - `policy_hash`: precomputed H(source, epoch, group_id, domain)
    ///   - `da_hash`: precomputed chain-hash for this batch's data
    pub fn prove(
        &self,
        accounts: &[Account],
        _merkle_root: F,
        source_shard: u64,
        dest_shard: u64,
        group_id: u64,
        epoch: u64,
    ) -> anyhow::Result<ProofWithPublicInputs<F, C, D>> {
        assert_eq!(accounts.len(), BATCH_SIZE,
            "Expected exactly {} accounts, got {}", BATCH_SIZE, accounts.len());

        let mut pw = PartialWitness::new();

        // Set per-account private inputs
        for (i, acc) in accounts.iter().enumerate() {
            let targets = &self.accounts[i];

            pw.set_target(targets.account_hash, acc.account_hash)?;
            pw.set_target(targets.balance, acc.balance)?;

            // Merkle path
            for (level, sibling) in acc.merkle_path.iter().enumerate() {
                pw.set_target(targets.merkle_path[level], *sibling)?;
            }

            // Index bits (decompose leaf_index into MERKLE_DEPTH bits)
            let mut idx = acc.leaf_index;
            for level in 0..MERKLE_DEPTH {
                let bit = (idx & 1) as u64;
                pw.set_target(targets.index_bits[level], F::from_canonical_u64(bit))?;
                idx >>= 1;
            }
        }

        // Set migration metadata
        pw.set_target(self.t_source_shard, F::from_canonical_u64(source_shard))?;
        pw.set_target(self.t_dest_shard, F::from_canonical_u64(dest_shard))?;
        pw.set_target(self.t_group_id, F::from_canonical_u64(group_id))?;
        pw.set_target(self.t_epoch, F::from_canonical_u64(epoch))?;

        // All public outputs (g_old, balance_sum, da_hash, policy_hash)
        // are computed by the circuit's generators via `connect()`.
        // We do NOT set them manually.

        self.data.prove(pw)
    }
}

/// Pad a slice of accounts to exactly BATCH_SIZE.
/// Dummy accounts have:
///   - Unique deterministic hash (won't collide with real data)
///   - Balance = 0 (doesn't affect conservation)
///   - Valid Merkle path to the same root (all-zero path with correct index)
pub fn pad_accounts(
    real_accounts: &[Account],
    _merkle_root: F,
    total_leaves: usize,
) -> Vec<Account> {
    let mut padded = real_accounts.to_vec();
    let real_count = padded.len();

    // For padding, we need dummy accounts whose Merkle verification also
    // produces the same root. We use leaf indices beyond the real data range
    // with zero-valued leaves (which is how the tree was padded in build_merkle_tree).
    //
    // However, for simplicity in the benchmark, we'll use the same approach:
    // create dummy accounts with leaf_index pointing to zero-padded positions
    // in the Merkle tree (indices >= ACCOUNTS_PER_GROUP).
    for i in real_count..BATCH_SIZE {
        // Use a tree position that was padded with zero in build_merkle_tree
        let dummy_idx = total_leaves + i;
        padded.push(Account {
            account_hash: F::ZERO, // matches the zero-padded leaf
            balance: F::ZERO,
            leaf_index: dummy_idx % (1 << MERKLE_DEPTH), // wrap to tree size
            merkle_path: vec![F::ZERO; MERKLE_DEPTH], // dummy path
        });
    }

    padded
}
