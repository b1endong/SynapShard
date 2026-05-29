// =============================================================================
// S-SHARD Migration v2 — Recursive Aggregation Circuits (Level 1 & 2)
// =============================================================================
//
// Implements the recursive proof composition:
//
//   Level 0 (Leaf):  Individual batch proofs (done by leaf_circuit.rs)
//                    100 proofs per group × 4 groups = 400 total
//
//   Level 1 (Intra-Group Aggregation):
//                    First round: pairs of leaf proofs → L1 proofs
//                    Subsequent rounds: pairs of L1 proofs → L1 proofs
//                    (Self-recursive: L1 aggregator verifies its OWN outputs)
//                    100 leaf proofs → 50 → 25 → ... → 1 proof per group
//                    Result: 4 group-level proofs
//
//   Level 2 (Cross-Group / Master):
//                    Aggregate 4 group proofs → 2 → 1 master proof (π_master)
//                    Uses the same self-recursive L1 aggregator
//
// Recursive Public Inputs (4 field elements):
//   [0] balance_sum_total  — Running sum of all balances
//   [1] da_hash_combined   — Combined DA commitment (chain-hash of children)
//   [2] group_count        — Number of groups aggregated (for debugging)
//   [3] validity_flag      — 1 if all children verified successfully
// =============================================================================

use plonky2::{
    iop::witness::{PartialWitness, WitnessWrite},
    plonk::{
        circuit_builder::CircuitBuilder,
        circuit_data::{CircuitConfig, CircuitData, CommonCircuitData, VerifierOnlyCircuitData},
        config::PoseidonGoldilocksConfig,
        proof::ProofWithPublicInputs,
    },
    hash::poseidon::PoseidonHash,
};

use crate::types::F;

type C = PoseidonGoldilocksConfig;
const D: usize = 2;

// =============================================================================
// First-round aggregator: Leaf → Aggregated
// =============================================================================
// This aggregator takes TWO leaf proofs and produces one aggregated proof.
// It's used only for the FIRST round of reduction.

pub struct LeafAggregator {
    pub data: CircuitData<F, C, D>,
    pub left_proof_target: plonky2::plonk::proof::ProofWithPublicInputsTarget<D>,
    pub right_proof_target: plonky2::plonk::proof::ProofWithPublicInputsTarget<D>,
}

impl LeafAggregator {
    /// Build a circuit that aggregates two LEAF proofs.
    ///
    /// Leaf public inputs: [0]=g_old, [1]=balance_sum, [2]=da_hash,
    ///                     [3]=policy_hash, [4]=source, [5]=dest, [6]=group_id
    ///
    /// Output public inputs (4):
    ///   [0] total_balance = left.balance + right.balance
    ///   [1] combined_da   = H(left.da, right.da)
    ///   [2] child_count   = 2 (two leaf proofs aggregated)
    ///   [3] validity      = 1
    pub fn build(
        leaf_common: &CommonCircuitData<F, D>,
        leaf_verifier: &VerifierOnlyCircuitData<C, D>,
    ) -> Self {
        let config = CircuitConfig::standard_recursion_config();
        let mut builder = CircuitBuilder::<F, D>::new(config);

        let inner_vd = builder.constant_verifier_data(leaf_verifier);

        let left_proof = builder.add_virtual_proof_with_pis(leaf_common);
        let right_proof = builder.add_virtual_proof_with_pis(leaf_common);

        builder.verify_proof::<C>(&left_proof, &inner_vd, leaf_common);
        builder.verify_proof::<C>(&right_proof, &inner_vd, leaf_common);

        // Leaf indices: balance=1, da=2
        let left_balance = left_proof.public_inputs[1];
        let right_balance = right_proof.public_inputs[1];
        let total_balance = builder.add(left_balance, right_balance);

        let left_da = left_proof.public_inputs[2];
        let right_da = right_proof.public_inputs[2];
        let combined_da = builder
            .hash_n_to_hash_no_pad::<PoseidonHash>(vec![left_da, right_da])
            .elements[0];

        let one = builder.one();
        let child_count = builder.add(one, one); // 2
        let validity = builder.one();

        builder.register_public_input(total_balance); // [0]
        builder.register_public_input(combined_da);   // [1]
        builder.register_public_input(child_count);   // [2]
        builder.register_public_input(validity);      // [3]

        let data = builder.build::<C>();

        log::info!("  LeafAggregator built: degree_bits = {}", data.common.degree_bits());

        Self {
            data,
            left_proof_target: left_proof,
            right_proof_target: right_proof,
        }
    }

    pub fn prove(
        &self,
        left: &ProofWithPublicInputs<F, C, D>,
        right: &ProofWithPublicInputs<F, C, D>,
    ) -> anyhow::Result<ProofWithPublicInputs<F, C, D>> {
        let mut pw = PartialWitness::new();
        pw.set_proof_with_pis_target(&self.left_proof_target, left)?;
        pw.set_proof_with_pis_target(&self.right_proof_target, right)?;
        self.data.prove(pw)
    }
}

// =============================================================================
// Self-recursive aggregator: Aggregated → Aggregated
// =============================================================================
// This aggregator takes TWO aggregated proofs (with 4 PIs each) and produces
// one aggregated proof. It can recursively aggregate its own outputs.

pub struct SelfAggregator {
    pub data: CircuitData<F, C, D>,
    pub left_proof_target: plonky2::plonk::proof::ProofWithPublicInputsTarget<D>,
    pub right_proof_target: plonky2::plonk::proof::ProofWithPublicInputsTarget<D>,
}

impl SelfAggregator {
    /// Build a circuit that aggregates two aggregated proofs (same format).
    ///
    /// Input public inputs: [0]=balance, [1]=da, [2]=count, [3]=validity
    /// Output public inputs: same format
    pub fn build(
        inner_common: &CommonCircuitData<F, D>,
        inner_verifier: &VerifierOnlyCircuitData<C, D>,
    ) -> Self {
        let config = CircuitConfig::standard_recursion_config();
        let mut builder = CircuitBuilder::<F, D>::new(config);

        let inner_vd = builder.constant_verifier_data(inner_verifier);

        let left_proof = builder.add_virtual_proof_with_pis(inner_common);
        let right_proof = builder.add_virtual_proof_with_pis(inner_common);

        builder.verify_proof::<C>(&left_proof, &inner_vd, inner_common);
        builder.verify_proof::<C>(&right_proof, &inner_vd, inner_common);

        // Aggregated indices: balance=0, da=1, count=2
        let total_balance = builder.add(
            left_proof.public_inputs[0],
            right_proof.public_inputs[0],
        );
        let combined_da = builder
            .hash_n_to_hash_no_pad::<PoseidonHash>(vec![
                left_proof.public_inputs[1],
                right_proof.public_inputs[1],
            ])
            .elements[0];
        let child_count = builder.add(
            left_proof.public_inputs[2],
            right_proof.public_inputs[2],
        );
        let validity = builder.one();

        builder.register_public_input(total_balance); // [0]
        builder.register_public_input(combined_da);   // [1]
        builder.register_public_input(child_count);   // [2]
        builder.register_public_input(validity);      // [3]

        let data = builder.build::<C>();

        log::info!("  SelfAggregator built: degree_bits = {}", data.common.degree_bits());

        Self {
            data,
            left_proof_target: left_proof,
            right_proof_target: right_proof,
        }
    }

    pub fn prove(
        &self,
        left: &ProofWithPublicInputs<F, C, D>,
        right: &ProofWithPublicInputs<F, C, D>,
    ) -> anyhow::Result<ProofWithPublicInputs<F, C, D>> {
        let mut pw = PartialWitness::new();
        pw.set_proof_with_pis_target(&self.left_proof_target, left)?;
        pw.set_proof_with_pis_target(&self.right_proof_target, right)?;
        self.data.prove(pw)
    }
}

// =============================================================================
// Binary tree reduction: 2-phase (first round special, then self-recursive)
// =============================================================================

/// Reduce a list of LEAF proofs into a single aggregated proof.
///
/// Phase 1: Pairs of leaf proofs → aggregated proofs (using LeafAggregator)
/// Phase 2: Pairs of aggregated proofs → aggregated proofs (using SelfAggregator)
///
/// Returns the single aggregated proof.
pub fn reduce_leaf_proofs(
    leaf_proofs: Vec<ProofWithPublicInputs<F, C, D>>,
    leaf_agg: &LeafAggregator,
    self_agg: Option<&SelfAggregator>,
) -> anyhow::Result<ProofWithPublicInputs<F, C, D>> {
    assert!(!leaf_proofs.is_empty(), "Need at least 1 proof");

    if leaf_proofs.len() == 1 {
        // Special case: single proof, wrap it through the leaf aggregator
        // by duplicating (aggregate with itself)
        return leaf_agg.prove(&leaf_proofs[0], &leaf_proofs[0]);
    }

    // ── Round 0: Leaf pairs → Aggregated ────────────────────────────────
    log::info!("    Round 0 (leaf→agg): {} leaf proofs → {} agg proofs",
        leaf_proofs.len(), (leaf_proofs.len() + 1) / 2);

    let mut current_level: Vec<ProofWithPublicInputs<F, C, D>> = Vec::new();
    let mut i = 0;
    while i + 1 < leaf_proofs.len() {
        let agg = leaf_agg.prove(&leaf_proofs[i], &leaf_proofs[i + 1])?;
        current_level.push(agg);
        i += 2;
    }
    if i < leaf_proofs.len() {
        // Odd: duplicate last leaf
        let agg = leaf_agg.prove(&leaf_proofs[i], &leaf_proofs[i])?;
        current_level.push(agg);
    }

    // ── Subsequent rounds: Agg pairs → Agg (self-recursive) ─────────────
    if current_level.len() <= 1 {
        return Ok(current_level.into_iter().next().unwrap());
    }

    let self_agg = self_agg.expect("Need SelfAggregator for multi-round reduction");

    let mut round = 1;
    while current_level.len() > 1 {
        log::info!("    Round {} (agg→agg): {} proofs → {}",
            round, current_level.len(), (current_level.len() + 1) / 2);

        let mut next_level = Vec::new();
        let mut j = 0;
        while j + 1 < current_level.len() {
            let agg = self_agg.prove(&current_level[j], &current_level[j + 1])?;
            next_level.push(agg);
            j += 2;
        }
        if j < current_level.len() {
            let agg = self_agg.prove(&current_level[j], &current_level[j])?;
            next_level.push(agg);
        }
        current_level = next_level;
        round += 1;
    }

    Ok(current_level.into_iter().next().unwrap())
}

/// Reduce a list of AGGREGATED proofs (same format, 4 PIs) into one.
/// Used for Level 2 (cross-group master proof).
pub fn reduce_agg_proofs(
    agg_proofs: Vec<ProofWithPublicInputs<F, C, D>>,
    self_agg: &SelfAggregator,
) -> anyhow::Result<ProofWithPublicInputs<F, C, D>> {
    assert!(!agg_proofs.is_empty(), "Need at least 1 proof");

    let mut current_level = agg_proofs;

    let mut round = 0;
    while current_level.len() > 1 {
        log::info!("    L2 Round {}: {} proofs → {}",
            round, current_level.len(), (current_level.len() + 1) / 2);

        let mut next_level = Vec::new();
        let mut i = 0;
        while i + 1 < current_level.len() {
            let agg = self_agg.prove(&current_level[i], &current_level[i + 1])?;
            next_level.push(agg);
            i += 2;
        }
        if i < current_level.len() {
            let agg = self_agg.prove(&current_level[i], &current_level[i])?;
            next_level.push(agg);
        }
        current_level = next_level;
        round += 1;
    }

    Ok(current_level.into_iter().next().unwrap())
}
