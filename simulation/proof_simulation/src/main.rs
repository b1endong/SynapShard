// =============================================================================
// S-SHARD Migration v3 — GPU-Accelerated Benchmark Main
// =============================================================================
//
// Orchestrates the v3 benchmark suite:
//   1. CPU Baseline: Run the full Plonky2 proving pipeline (reduced scale)
//      to get real CPU timings, then extrapolate to 200k accounts
//   2. GPU Benchmarks: Run ICICLE micro-benchmarks (Poseidon2, NTT, Merkle)
//      on the RTX 4060 GPU to measure real speedup ratios
//   3. GPU Extrapolation: Apply measured speedups to the CPU baseline
//      to project the full-scale GPU proving time
//   4. E2E Comparison: Compare CPU vs GPU end-to-end latency against
//      the 520ms target
//
// This preserves the v2 CPU benchmark for apples-to-apples comparison
// while adding GPU acceleration measurements.
// =============================================================================

mod types;
mod mock_data;
mod leaf_circuit;
mod recursive_circuit;
mod gpu_init;
mod gpu_poseidon;
mod gpu_ntt;
mod gpu_merkle;
mod gpu_prover;
mod snark_wrapper;

use types::*;
use mock_data::*;
use leaf_circuit::LeafCircuit;
use recursive_circuit::{LeafAggregator, SelfAggregator, reduce_leaf_proofs};
use gpu_init::init_gpu;
use gpu_prover::run_gpu_simulation;
use snark_wrapper::run_snark_wrapper_suite;

use rayon::prelude::*;
use std::time::Instant;

// Extrapolated constants (from the S-SHARD paper)
const PHASE2_HARDLOCK_LATENCY_MS: f64 = 50.0;
const SNAPSHOT_TRANSFER_MS: f64 = 20.0;
const PHASE4_BROADCAST_MS: f64 = 30.0;
const PHASE5_BURNUNLOCK_MS: f64 = 40.0;

/// Number of leaf proofs per group in the CPU simulation.
/// Full scale would be 500 (= 50,000 / 100). We use 4 for practical runtime.
const SIM_LEAVES_PER_GROUP: usize = 4;
const SIM_ACCOUNTS_PER_GROUP: usize = SIM_LEAVES_PER_GROUP * BATCH_SIZE;

fn main() -> anyhow::Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info"))
        .format_timestamp_millis()
        .init();

    let num_threads = num_cpus::get();
    let total_start = Instant::now();

    println!();
    println!("╔══════════════════════════════════════════════════════════════════╗");
    println!("║        S-SHARD Migration Phase 3 — GPU ZKP Benchmark (v3)      ║");
    println!("║        CPU Baseline + GPU Acceleration via ICICLE (CUDA)       ║");
    println!("╠══════════════════════════════════════════════════════════════════╣");
    println!("║  Groups:          {}                                            ║", NUM_GROUPS);
    println!("║  Accounts/Group:  {} (full scale)                        ║", ACCOUNTS_PER_GROUP);
    println!("║  Total Accounts:  {} (full scale)                       ║", TOTAL_ACCOUNTS);
    println!("║  Sim. Leaves/Grp: {} (reduced for CPU baseline)                 ║", SIM_LEAVES_PER_GROUP);
    println!("║  Sim. Accts/Grp:  {} (= {} × {})                        ║", SIM_ACCOUNTS_PER_GROUP, SIM_LEAVES_PER_GROUP, BATCH_SIZE);
    println!("║  Batch Size:      {} accounts/leaf                           ║", BATCH_SIZE);
    println!("║  Merkle Depth:    {}                                           ║", MERKLE_DEPTH);
    println!("║  CPU Threads:     {}                                           ║", num_threads);
    println!("╚══════════════════════════════════════════════════════════════════╝");
    println!();

    // ═════════════════════════════════════════════════════════════════════════
    // PART A: CPU BASELINE (Plonky2 native, same as v2)
    // ═════════════════════════════════════════════════════════════════════════
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!("  PART A: CPU BASELINE (Plonky2 native proving)");
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!();

    let mut cpu_metrics = BenchmarkMetrics::default();

    // A1: Generate mock data
    log::info!("═══ A1: Generating mock migration data ═══");
    let t_data = Instant::now();
    let groups = generate_migration_groups();
    let data_gen_ms = t_data.elapsed().as_secs_f64() * 1000.0;
    log::info!("  Data generation: {:.1}ms", data_gen_ms);

    let epoch = 42u64;
    let _group_metadata: Vec<(F, F)> = groups.iter().map(|g| {
        let da = compute_da_commitment(&g.accounts[..SIM_ACCOUNTS_PER_GROUP.min(g.accounts.len())]);
        let policy = mock_bls_signature(g.source_shard, epoch, g.group_id);
        (da, policy)
    }).collect();

    // A2: Build leaf circuit
    log::info!("═══ A2: Building leaf circuit ═══");
    let t_build = Instant::now();
    let leaf_circuit = LeafCircuit::build();
    cpu_metrics.leaf_circuit_build_ms = t_build.elapsed().as_secs_f64() * 1000.0;
    log::info!("  Leaf circuit build: {:.1}ms", cpu_metrics.leaf_circuit_build_ms);

    // A3: Generate leaf proofs (parallel)
    log::info!("═══ A3: Generating Level 0 (Leaf) Proofs ═══");
    log::info!("  {} groups × {} leaf proofs = {} total",
        NUM_GROUPS, SIM_LEAVES_PER_GROUP, NUM_GROUPS * SIM_LEAVES_PER_GROUP);

    let t_leaf_total = Instant::now();

    let work_items: Vec<(usize, usize)> = (0..NUM_GROUPS)
        .flat_map(|g| (0..SIM_LEAVES_PER_GROUP).map(move |b| (g, b)))
        .collect();

    let leaf_proofs_flat: Vec<(usize, usize, _)> = work_items
        .par_iter()
        .map(|&(group_idx, batch_idx)| {
            let group = &groups[group_idx];
            let start = batch_idx * BATCH_SIZE;
            let end = (start + BATCH_SIZE).min(group.accounts.len());
            let batch_accounts = &group.accounts[start..end];

            let padded = if batch_accounts.len() < BATCH_SIZE {
                leaf_circuit::pad_accounts(batch_accounts, group.state_root_old, ACCOUNTS_PER_GROUP)
            } else {
                batch_accounts.to_vec()
            };

            let t = Instant::now();
            let proof = leaf_circuit.prove(
                &padded,
                group.state_root_old,
                group.source_shard,
                group.dest_shard,
                group.group_id,
                epoch,
            ).expect("Leaf proof failed");

            let elapsed = t.elapsed();
            log::info!("    Group {} Batch {}: proved in {:.1}ms",
                group_idx, batch_idx, elapsed.as_secs_f64() * 1000.0);

            (group_idx, batch_idx, proof)
        })
        .collect();

    cpu_metrics.leaf_prove_total_ms = t_leaf_total.elapsed().as_secs_f64() * 1000.0;
    cpu_metrics.leaf_proof_count = leaf_proofs_flat.len();

    let mut group_leaf_proofs: Vec<Vec<_>> = vec![Vec::new(); NUM_GROUPS];
    for (g, _b, proof) in leaf_proofs_flat {
        group_leaf_proofs[g].push(proof);
    }

    for _g in 0..NUM_GROUPS {
        let per_group = cpu_metrics.leaf_prove_total_ms / NUM_GROUPS as f64;
        cpu_metrics.leaf_prove_per_group_ms.push(per_group);
    }

    log::info!("  Level 0 complete: {} leaf proofs in {:.1}ms",
        cpu_metrics.leaf_proof_count, cpu_metrics.leaf_prove_total_ms);

    // A4: Level 1 aggregation
    log::info!("═══ A4: Level 1 — Intra-Group Aggregation ═══");
    let t_l1_build = Instant::now();

    let leaf_agg = LeafAggregator::build(
        &leaf_circuit.data.common,
        &leaf_circuit.data.verifier_only,
    );
    let self_agg = SelfAggregator::build(
        &leaf_agg.data.common,
        &leaf_agg.data.verifier_only,
    );

    cpu_metrics.l1_circuit_build_ms = t_l1_build.elapsed().as_secs_f64() * 1000.0;
    log::info!("  L1 circuits build: {:.1}ms", cpu_metrics.l1_circuit_build_ms);

    let t_l1_agg = Instant::now();

    let group_proofs: Vec<_> = (0..NUM_GROUPS)
        .map(|g| {
            log::info!("  Aggregating Group {} ({} leaf proofs)...", g, group_leaf_proofs[g].len());
            let t = Instant::now();
            let agg_proof = reduce_leaf_proofs(
                group_leaf_proofs[g].clone(),
                &leaf_agg,
                Some(&self_agg),
            ).expect("L1 aggregation failed");
            log::info!("    Group {} aggregated in {:.1}ms", g, t.elapsed().as_secs_f64() * 1000.0);
            agg_proof
        })
        .collect();

    cpu_metrics.l1_aggregate_ms = t_l1_agg.elapsed().as_secs_f64() * 1000.0;
    cpu_metrics.l1_proof_count = group_proofs.len();
    log::info!("  Level 1 complete: {} group proofs in {:.1}ms",
        cpu_metrics.l1_proof_count, cpu_metrics.l1_aggregate_ms);

    // A5: Level 2 master proof
    log::info!("═══ A5: Level 2 — Master Proof Aggregation ═══");

    let t_l2_build = Instant::now();
    let l2_round1 = SelfAggregator::build(
        &self_agg.data.common,
        &self_agg.data.verifier_only,
    );
    let l2_round2 = SelfAggregator::build(
        &l2_round1.data.common,
        &l2_round1.data.verifier_only,
    );
    cpu_metrics.l2_circuit_build_ms = t_l2_build.elapsed().as_secs_f64() * 1000.0;

    let t_l2_agg = Instant::now();
    let l2_intermediate_0 = l2_round1.prove(&group_proofs[0], &group_proofs[1])?;
    let l2_intermediate_1 = l2_round1.prove(&group_proofs[2], &group_proofs[3])?;
    let master_proof = l2_round2.prove(&l2_intermediate_0, &l2_intermediate_1)?;
    cpu_metrics.l2_aggregate_ms = t_l2_agg.elapsed().as_secs_f64() * 1000.0;

    // A6: Verify master proof
    log::info!("═══ A6: On-chain Verification ═══");
    let t_verify = Instant::now();
    l2_round2.data.verify(master_proof.clone())?;
    cpu_metrics.master_verify_ms = t_verify.elapsed().as_secs_f64() * 1000.0;
    cpu_metrics.master_proof_size_bytes = master_proof.to_bytes().len();
    log::info!("  Verification: {:.3}ms, Proof size: {} bytes ({:.2} KB)",
        cpu_metrics.master_verify_ms,
        cpu_metrics.master_proof_size_bytes,
        cpu_metrics.master_proof_size_bytes as f64 / 1024.0);

    // A7: Extrapolate CPU to full scale
    let sim_depth = (SIM_LEAVES_PER_GROUP as f64).log2().ceil() as u32;
    let full_depth = (LEAVES_PER_GROUP as f64).log2().ceil() as u32;
    let scale_factor = LEAVES_PER_GROUP as f64 / SIM_LEAVES_PER_GROUP as f64;
    let parallelism_efficiency = 0.85;

    let extrapolated_leaf_ms = cpu_metrics.leaf_prove_total_ms * scale_factor * parallelism_efficiency;
    let avg_l1_round_ms = if sim_depth > 0 {
        cpu_metrics.l1_aggregate_ms / sim_depth as f64
    } else {
        cpu_metrics.l1_aggregate_ms
    };
    let extra_l1_rounds = full_depth - sim_depth;
    let extrapolated_l1_ms = cpu_metrics.l1_aggregate_ms
        + (extra_l1_rounds as f64 * avg_l1_round_ms * NUM_GROUPS as f64);
    let extrapolated_l2_ms = cpu_metrics.l2_aggregate_ms;

    let cpu_total_zkp_ms = extrapolated_leaf_ms + extrapolated_l1_ms + extrapolated_l2_ms;
    cpu_metrics.total_zkp_ms = cpu_total_zkp_ms;

    let cpu_e2e_ms = PHASE2_HARDLOCK_LATENCY_MS
        + SNAPSHOT_TRANSFER_MS
        + cpu_total_zkp_ms
        + cpu_metrics.master_verify_ms
        + PHASE4_BROADCAST_MS
        + PHASE5_BURNUNLOCK_MS;

    println!();
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!("  PART B: GPU ACCELERATION (ICICLE CUDA Backend)");
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!();

    // ═════════════════════════════════════════════════════════════════════════
    // PART B: GPU ACCELERATION
    // ═════════════════════════════════════════════════════════════════════════

    // B1: Initialize GPU
    let gpu_info = init_gpu()?;

    // B2: Run GPU micro-benchmarks and extrapolate
    let gpu_metrics = run_gpu_simulation(
        ACCOUNTS_PER_GROUP,
        MERKLE_DEPTH,
        BATCH_SIZE,
        &gpu_info,
    );

    // GPU E2E latency
    let gpu_e2e_ms = PHASE2_HARDLOCK_LATENCY_MS
        + SNAPSHOT_TRANSFER_MS
        + gpu_metrics.total_zkp_ms
        + cpu_metrics.master_verify_ms // verification is O(1), same on CPU
        + PHASE4_BROADCAST_MS
        + PHASE5_BURNUNLOCK_MS;

    // ═════════════════════════════════════════════════════════════════════════
    // PART C: SNARK WRAPPER (Groth16 on BN254)
    // ═════════════════════════════════════════════════════════════════════════
    println!();
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!("  PART C: SNARK WRAPPER (Groth16 on BN254 — Ethereum-compatible)");
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!();

    log::info!("═══ C1: STARK→SNARK Wrapping Benchmark ═══");
    log::info!("  Wrapping Plonky2 master proof ({} bytes) into Groth16 SNARK...",
        cpu_metrics.master_proof_size_bytes);

    // Extract public inputs from master proof for the wrapper
    let master_pis: Vec<u64> = master_proof.public_inputs.iter()
        .map(|f| f.0)
        .collect();
    let wrapper_inputs: [u64; 4] = [
        master_pis.get(0).copied().unwrap_or(0),
        master_pis.get(1).copied().unwrap_or(0),
        master_pis.get(2).copied().unwrap_or(0),
        master_pis.get(3).copied().unwrap_or(0),
    ];

    let snark_results = run_snark_wrapper_suite(&wrapper_inputs);

    // Print SNARK wrapper results
    if !snark_results.is_empty() {
        println!();
        println!("  ┌──────────┬──────────────┬───────────┬───────────┬────────────┐");
        println!("  │ Circuit  │ Setup (ms)   │ Prove(ms) │ Verify(ms)│ Proof Size │");
        println!("  ├──────────┼──────────────┼───────────┼───────────┼────────────┤");
        for r in &snark_results {
            println!("  │ {:>8} │ {:>12.1} │ {:>9.1} │ {:>9.3} │ {:>6} B    │",
                r.label, r.setup_ms, r.prove_ms, r.verify_ms, r.proof_size_bytes);
        }
        println!("  └──────────┴──────────────┴───────────┴───────────┴────────────┘");
        println!();

        // Comparison: STARK vs SNARK
        let best = &snark_results[snark_results.len() - 1]; // largest circuit = most realistic
        let compression = cpu_metrics.master_proof_size_bytes as f64 / best.proof_size_bytes as f64;
        println!("  STARK proof:  {} bytes ({:.2} KB)", cpu_metrics.master_proof_size_bytes,
            cpu_metrics.master_proof_size_bytes as f64 / 1024.0);
        println!("  SNARK proof:  {} bytes", best.proof_size_bytes);
        println!("  Compression:  {:.0}× smaller", compression);
        println!("  SNARK verify: {:.3}ms (vs STARK {:.3}ms)", best.verify_ms, cpu_metrics.master_verify_ms);
        println!();

        // GPU extrapolation for Groth16
        // Groth16 is dominated by MSM (~75%) and FFT (~20%)
        // GPU MSM speedup: typically 8-15× on RTX 4060
        // GPU FFT speedup: ~2.8× (from our NTT benchmark)
        let msm_fraction = 0.75;
        let fft_fraction = 0.20;
        let other_fraction = 0.05;
        let gpu_msm_speedup = 10.0_f64; // conservative estimate for BN254 MSM on RTX 4060
        let gpu_fft_speedup = 2.8; // from our NTT micro-benchmark

        let gpu_prove_ms = best.prove_ms * (
            msm_fraction / gpu_msm_speedup
            + fft_fraction / gpu_fft_speedup
            + other_fraction
        );
        let overall_speedup = best.prove_ms / gpu_prove_ms;

        println!("  ── GPU Extrapolation for Groth16 ──");
        println!("  CPU Groth16 prove: {:.1}ms", best.prove_ms);
        println!("  GPU Groth16 prove: {:.1}ms (estimated)", gpu_prove_ms);
        println!("  GPU speedup:       {:.1}×", overall_speedup);
        println!();
    }

    let total_wall = total_start.elapsed().as_secs_f64() * 1000.0;

    // ═════════════════════════════════════════════════════════════════════════
    // RESULTS: Side-by-Side Comparison
    // ═════════════════════════════════════════════════════════════════════════
    println!();
    println!("╔══════════════════════════════════════════════════════════════════╗");
    println!("║           BENCHMARK RESULTS — S-SHARD Phase 3 (v3)            ║");
    println!("║           CPU vs GPU Side-by-Side Comparison                  ║");
    println!("╠══════════════════════════════════════════════════════════════════╣");
    println!("║                                                                ║");
    println!("║  ── CPU Baseline (Plonky2 native, {} threads) ──            ║", num_threads);
    println!("║                                                                ║");
    println!("║  Sim. leaf proofs:      {} (×{} acc = {} simulated)       ║",
        cpu_metrics.leaf_proof_count, BATCH_SIZE,
        cpu_metrics.leaf_proof_count * BATCH_SIZE);
    println!("║  Leaf proving (sim):    {:.1}ms                       ║", cpu_metrics.leaf_prove_total_ms);
    println!("║  L1 aggregation (sim):  {:.1}ms                       ║", cpu_metrics.l1_aggregate_ms);
    println!("║  L2 master (sim):       {:.1}ms                       ║", cpu_metrics.l2_aggregate_ms);
    println!("║  Verification:          {:.3}ms (O(1))                ║", cpu_metrics.master_verify_ms);
    println!("║  Proof size:            {} bytes ({:.2} KB)         ║",
        cpu_metrics.master_proof_size_bytes,
        cpu_metrics.master_proof_size_bytes as f64 / 1024.0);
    println!("║                                                                ║");
    println!("║  ── Extrapolated Full Scale (200k accounts) ──                 ║");
    println!("║  Scale: {}× | Sim depth: {} | Full depth: {}               ║", scale_factor, sim_depth, full_depth);
    println!("║  CPU Leaf proving:      {:.1}ms                       ║", extrapolated_leaf_ms);
    println!("║  CPU L1 aggregation:    {:.1}ms                       ║", extrapolated_l1_ms);
    println!("║  CPU L2 master:         {:.1}ms                       ║", extrapolated_l2_ms);
    println!("║  CPU Total ZKP:         {:.1}ms                       ║", cpu_total_zkp_ms);
    println!("║                                                                ║");
    println!("╠══════════════════════════════════════════════════════════════════╣");
    println!("║                                                                ║");
    println!("║  ── GPU Acceleration ({}) ──                ║", gpu_info.name);
    println!("║  Backend:               {} (VRAM: {} MB)               ║", gpu_info.backend, gpu_info.vram_total_mb);
    println!("║                                                                ║");
    println!("║  GPU Leaf proving:      {:.1}ms                       ║", gpu_metrics.leaf_prove_total_ms);
    println!("║  GPU L1 aggregation:    {:.1}ms                       ║", gpu_metrics.l1_aggregate_ms);
    println!("║  GPU L2 master:         {:.1}ms                       ║", gpu_metrics.l2_aggregate_ms);
    println!("║  GPU Total ZKP:         {:.1}ms                       ║", gpu_metrics.total_zkp_ms);
    println!("║                                                                ║");
    println!("║  SPEEDUP (CPU→GPU):     {:.1}×                              ║",
        cpu_total_zkp_ms / gpu_metrics.total_zkp_ms);
    println!("║                                                                ║");
    println!("╠══════════════════════════════════════════════════════════════════╣");
    println!("║                                                                ║");
    println!("║  ── End-to-End Latency (Phase 2 → Phase 5) ──                  ║");
    println!("║                                                                ║");
    println!("║  Phase 2 (Hard-Lock):   {:.1}ms                         ║", PHASE2_HARDLOCK_LATENCY_MS);
    println!("║  Snapshot Transfer:     {:.1}ms                         ║", SNAPSHOT_TRANSFER_MS);
    println!("║  Phase 3 ZKP (CPU):     {:.1}ms                       ║", cpu_total_zkp_ms);
    println!("║  Phase 3 ZKP (GPU):     {:.1}ms                       ║", gpu_metrics.total_zkp_ms);
    println!("║  Phase 4 (Verify+BC):   {:.1}ms                         ║",
        cpu_metrics.master_verify_ms + PHASE4_BROADCAST_MS);
    println!("║  Phase 5 (Burn+Unlock): {:.1}ms                         ║", PHASE5_BURNUNLOCK_MS);
    println!("║  ─────────────────────────────────────────                     ║");
    println!("║  CPU E2E TOTAL:         {:.1}ms                       ║", cpu_e2e_ms);
    println!("║  GPU E2E TOTAL:         {:.1}ms                       ║", gpu_e2e_ms);
    println!("║  TARGET:                520.0ms                                ║");
    println!("║                                                                ║");
    println!("║  CPU DELTA:             {:.1}ms ({})          ║",
        (cpu_e2e_ms - 520.0).abs(),
        if cpu_e2e_ms <= 520.0 { "✓ WITHIN TARGET" } else { "⚠ EXCEEDS TARGET" });
    println!("║  GPU DELTA:             {:.1}ms ({})          ║",
        (gpu_e2e_ms - 520.0).abs(),
        if gpu_e2e_ms <= 520.0 { "✓ WITHIN TARGET" } else { "⚠ EXCEEDS TARGET" });
    println!("║                                                                ║");
    println!("╠══════════════════════════════════════════════════════════════════╣");
    println!("║  Total wall-clock time: {:.1}ms                       ║", total_wall);
    println!("╚══════════════════════════════════════════════════════════════════╝");
    println!();

    // ═════════════════════════════════════════════════════════════════════════
    // JSON Output
    // ═════════════════════════════════════════════════════════════════════════
    let json_output = serde_json::json!({
        "experiment": "S-SHARD Migration Phase 3 ZKP Benchmark v3 (GPU-Accelerated)",
        "parameters": {
            "num_groups": NUM_GROUPS,
            "accounts_per_group": ACCOUNTS_PER_GROUP,
            "total_accounts": TOTAL_ACCOUNTS,
            "batch_size": BATCH_SIZE,
            "merkle_depth": MERKLE_DEPTH,
            "sim_leaves_per_group": SIM_LEAVES_PER_GROUP,
            "sim_accounts_per_group": SIM_ACCOUNTS_PER_GROUP,
            "cpu_threads": num_threads,
        },
        "cpu_baseline": {
            "leaf_circuit_build_ms": cpu_metrics.leaf_circuit_build_ms,
            "leaf_prove_total_ms": cpu_metrics.leaf_prove_total_ms,
            "leaf_proof_count": cpu_metrics.leaf_proof_count,
            "l1_circuit_build_ms": cpu_metrics.l1_circuit_build_ms,
            "l1_aggregate_ms": cpu_metrics.l1_aggregate_ms,
            "l1_proof_count": cpu_metrics.l1_proof_count,
            "l2_circuit_build_ms": cpu_metrics.l2_circuit_build_ms,
            "l2_aggregate_ms": cpu_metrics.l2_aggregate_ms,
            "master_verify_ms": cpu_metrics.master_verify_ms,
            "master_proof_size_bytes": cpu_metrics.master_proof_size_bytes,
            "master_proof_size_kb": cpu_metrics.master_proof_size_bytes as f64 / 1024.0,
        },
        "cpu_extrapolation": {
            "scale_factor": scale_factor,
            "sim_recursion_depth": sim_depth,
            "full_recursion_depth": full_depth,
            "estimated_leaf_ms": extrapolated_leaf_ms,
            "estimated_l1_ms": extrapolated_l1_ms,
            "estimated_l2_ms": extrapolated_l2_ms,
            "total_zkp_ms": cpu_total_zkp_ms,
            "e2e_latency_ms": cpu_e2e_ms,
        },
        "gpu_acceleration": {
            "device": gpu_info.name,
            "backend": gpu_info.backend,
            "vram_total_mb": gpu_info.vram_total_mb,
            "vram_free_mb": gpu_info.vram_free_mb,
            "gpu_leaf_prove_ms": gpu_metrics.leaf_prove_total_ms,
            "gpu_l1_aggregate_ms": gpu_metrics.l1_aggregate_ms,
            "gpu_l2_aggregate_ms": gpu_metrics.l2_aggregate_ms,
            "gpu_total_zkp_ms": gpu_metrics.total_zkp_ms,
            "gpu_e2e_latency_ms": gpu_e2e_ms,
            "speedup_vs_cpu": cpu_total_zkp_ms / gpu_metrics.total_zkp_ms,
        },
        "end_to_end": {
            "phase2_hardlock_ms": PHASE2_HARDLOCK_LATENCY_MS,
            "snapshot_transfer_ms": SNAPSHOT_TRANSFER_MS,
            "phase3_zkp_cpu_ms": cpu_total_zkp_ms,
            "phase3_zkp_gpu_ms": gpu_metrics.total_zkp_ms,
            "phase4_verify_broadcast_ms": cpu_metrics.master_verify_ms + PHASE4_BROADCAST_MS,
            "phase5_burnunlock_ms": PHASE5_BURNUNLOCK_MS,
            "cpu_total_e2e_ms": cpu_e2e_ms,
            "gpu_total_e2e_ms": gpu_e2e_ms,
            "target_ms": 520.0,
            "cpu_within_target": cpu_e2e_ms <= 520.0,
            "gpu_within_target": gpu_e2e_ms <= 520.0,
        },
        "total_wall_clock_ms": total_wall,
        "snark_wrapper": snark_results.iter().map(|r| {
            serde_json::json!({
                "label": r.label,
                "constraint_count": r.constraint_count,
                "setup_ms": r.setup_ms,
                "prove_ms": r.prove_ms,
                "verify_ms": r.verify_ms,
                "proof_size_bytes": r.proof_size_bytes,
                "vk_size_bytes": r.vk_size_bytes,
                "verified": r.verified,
            })
        }).collect::<Vec<_>>(),
    });

    println!("─── JSON Metrics ───");
    println!("{}", serde_json::to_string_pretty(&json_output)?);

    Ok(())
}
