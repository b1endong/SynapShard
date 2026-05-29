// =============================================================================
// S-SHARD Migration v3 — STARK-to-SNARK Wrapper (Groth16 on BN254)
// =============================================================================
//
// Implements the final proof compression step used in production L2 systems
// (zkSync Era, Polygon zkEVM, Scroll). The Plonky2 STARK master proof (~130 KB)
// is "wrapped" inside a Groth16 SNARK proof on the BN254 curve, producing a
// constant-size 128-byte proof verifiable on Ethereum via ecPairing precompile.
//
// Pipeline:
//   Plonky2 Master Proof (STARK, ~130 KB)
//     → Groth16 Wrapper Circuit (verifies STARK in R1CS)
//       → Groth16 Proof (SNARK, 128 bytes)
//         → On-chain verification (~230K gas)
//
// For this benchmark, we simulate the STARK verifier's constraint complexity
// using parametric constraint chains. The circuit size is chosen to match
// the estimated cost of embedding a FRI verifier in R1CS (~2^16 constraints).
// =============================================================================

use ark_bn254::{Bn254, Fr as BnFr};
use ark_ff::Field;
use ark_groth16::Groth16;
use ark_relations::{
    lc,
    r1cs::{ConstraintSynthesizer, ConstraintSystemRef, SynthesisError, Variable},
};
use ark_serialize::CanonicalSerialize;
use ark_snark::SNARK;
use ark_std::rand::SeedableRng;
use std::time::Instant;

// =============================================================================
// Wrapper Circuit
// =============================================================================

/// Groth16 circuit that wraps/attests to Plonky2 proof verification.
///
/// In production, this circuit would embed the full Plonky2 FRI verifier:
///   - Merkle path verification for FRI query openings
///   - Polynomial evaluation checks
///   - FRI folding consistency checks
///
/// For benchmarking, we simulate with `num_rounds` squaring constraints
/// (each round: x_{i+1} = x_i^2 + c_i), which gives us accurate timing
/// for Groth16's MSM and FFT operations at equivalent circuit sizes.
///
/// Public inputs (4): [balance_sum, da_hash, group_count, validity]
#[derive(Clone)]
struct WrapperCircuit {
    /// Public inputs from Plonky2 master proof (as BN254 field elements)
    pub_inputs: Vec<Option<BnFr>>,
    /// Number of squaring rounds — controls circuit size
    num_rounds: usize,
}

impl ConstraintSynthesizer<BnFr> for WrapperCircuit {
    fn generate_constraints(self, cs: ConstraintSystemRef<BnFr>) -> Result<(), SynthesisError> {
        // ── Allocate public inputs ──
        let mut pi_vars = Vec::new();
        for pi in &self.pub_inputs {
            let v = cs.new_input_variable(|| pi.ok_or(SynthesisError::AssignmentMissing))?;
            pi_vars.push(v);
        }

        // ── Simulate FRI verification with constraint chain ──
        // In a real wrapper, this would be the full Plonky2 verifier circuit.
        // Each round adds 1 R1CS constraint: x_{i+1} = x_i^2 + c_i
        let mut current_val = self.pub_inputs[0];
        let mut current_var = pi_vars[0];

        for i in 0..self.num_rounds {
            let c = BnFr::from((i + 1) as u64);
            let next_val = current_val.map(|v| v.square() + c);

            let next_var = cs.new_witness_variable(|| {
                next_val.ok_or(SynthesisError::AssignmentMissing)
            })?;

            // Enforce: current * current = next - c
            cs.enforce_constraint(
                lc!() + current_var,
                lc!() + current_var,
                lc!() + next_var - (c, Variable::One),
            )?;

            current_var = next_var;
            current_val = next_val;
        }

        // ── Validity constraint: flag must be 1 ──
        if pi_vars.len() > 3 {
            cs.enforce_constraint(
                lc!() + pi_vars[3],
                lc!() + Variable::One,
                lc!() + Variable::One,
            )?;
        }

        Ok(())
    }
}

// =============================================================================
// Benchmark Results
// =============================================================================

/// Metrics from one SNARK wrapper benchmark run.
#[derive(Clone, Debug)]
pub struct SnarkWrapperResult {
    pub label: String,
    pub constraint_count: usize,
    pub setup_ms: f64,
    pub prove_ms: f64,
    pub verify_ms: f64,
    pub proof_size_bytes: usize,
    pub vk_size_bytes: usize,
    pub verified: bool,
}

// =============================================================================
// Benchmark Runner
// =============================================================================

/// Run SNARK wrapper benchmark at a specific circuit size.
///
/// # Parameters
/// - `plonky2_pub_inputs`: The 4 public outputs from the Plonky2 master proof
///   [balance_sum, da_hash, group_count, validity] as u64 values
/// - `num_rounds`: Number of constraint rounds (controls circuit complexity)
/// - `label`: Human-readable label for this benchmark configuration
fn run_single_benchmark(
    plonky2_pub_inputs: &[u64; 4],
    num_rounds: usize,
    label: &str,
) -> anyhow::Result<SnarkWrapperResult> {
    let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(42);

    // Convert Plonky2 public inputs (Goldilocks u64) → BN254 field elements
    let bn_inputs: Vec<BnFr> = plonky2_pub_inputs
        .iter()
        .map(|&v| BnFr::from(v))
        .collect();

    // ── Step 1: Trusted Setup (one-time) ──
    log::info!("    [SNARK-{}] Trusted setup ({} constraints)...", label, num_rounds);
    let t_setup = Instant::now();

    let setup_circuit = WrapperCircuit {
        pub_inputs: bn_inputs.iter().map(|v| Some(*v)).collect(),
        num_rounds,
    };

    let (pk, vk) = Groth16::<Bn254>::circuit_specific_setup(setup_circuit, &mut rng)?;
    let setup_ms = t_setup.elapsed().as_secs_f64() * 1000.0;
    log::info!("    [SNARK-{}] Setup: {:.1}ms", label, setup_ms);

    // ── Step 2: Proving ──
    log::info!("    [SNARK-{}] Generating Groth16 proof...", label);
    let t_prove = Instant::now();

    let prove_circuit = WrapperCircuit {
        pub_inputs: bn_inputs.iter().map(|v| Some(*v)).collect(),
        num_rounds,
    };

    let proof = Groth16::<Bn254>::prove(&pk, prove_circuit, &mut rng)?;
    let prove_ms = t_prove.elapsed().as_secs_f64() * 1000.0;
    log::info!("    [SNARK-{}] Prove: {:.1}ms", label, prove_ms);

    // ── Step 3: Verification ──
    let t_verify = Instant::now();
    let verified = Groth16::<Bn254>::verify(&vk, &bn_inputs, &proof)?;
    let verify_ms = t_verify.elapsed().as_secs_f64() * 1000.0;
    log::info!("    [SNARK-{}] Verify: {:.3}ms ({})",
        label, verify_ms, if verified { "✓" } else { "✗" });

    // ── Step 4: Measure proof and VK sizes ──
    let proof_size = proof.compressed_size();
    let vk_size = vk.compressed_size();

    log::info!("    [SNARK-{}] Proof size: {} bytes, VK size: {} bytes",
        label, proof_size, vk_size);

    Ok(SnarkWrapperResult {
        label: label.to_string(),
        constraint_count: num_rounds + 1,
        setup_ms,
        prove_ms,
        verify_ms,
        proof_size_bytes: proof_size,
        vk_size_bytes: vk_size,
        verified,
    })
}

/// Run the complete SNARK wrapper benchmark suite.
///
/// Tests at multiple circuit sizes to show the relationship between
/// STARK verifier complexity and Groth16 proving time:
///   - 2^14 (16K constraints): Lower bound estimate
///   - 2^16 (65K constraints): Realistic estimate for FRI verifier
///   - 2^18 (262K constraints): Upper bound / full verifier estimate
///
/// Returns results for all configurations.
pub fn run_snark_wrapper_suite(
    plonky2_pub_inputs: &[u64; 4],
) -> Vec<SnarkWrapperResult> {
    let configs = vec![
        (1 << 14, "2^14"),  // 16,384 constraints — lower bound
        (1 << 16, "2^16"),  // 65,536 constraints — realistic
    ];

    let mut results = Vec::new();

    for (num_rounds, label) in configs {
        match run_single_benchmark(plonky2_pub_inputs, num_rounds, label) {
            Ok(r) => results.push(r),
            Err(e) => {
                log::error!("    [SNARK-{}] FAILED: {}", label, e);
            }
        }
    }

    results
}
