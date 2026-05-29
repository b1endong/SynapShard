// =============================================================================
// S-SHARD Migration v3 — GPU Prover Integration Wrapper
// =============================================================================
//
// Orchestrates the full GPU-accelerated proving pipeline benchmark.
//
// Architecture:
//   1. Run GPU micro-benchmarks (Poseidon, NTT, Merkle) using CUDA kernels
//   2. Use the MEASURED speedups to extrapolate the full-scale proving time
//   3. Compare against the CPU baseline from v2 benchmarks
//
// Extrapolation model:
//   A Plonky2 proof consists of roughly:
//     - 60% Poseidon hash operations (Merkle commitments, constraint evals)
//     - 35% NTT operations (polynomial evaluations, FRI)
//     - 5%  Other CPU-bound work (witness gen, constraint checking)
//
//   GPU_time = CPU_time × [0.60/poseidon_speedup + 0.35/ntt_speedup + 0.05]
// =============================================================================

use crate::gpu_init::GpuDeviceInfo;
use crate::gpu_merkle::run_merkle_benchmark;
use crate::gpu_ntt::run_ntt_benchmark;
use crate::gpu_poseidon::run_poseidon_benchmark;
use crate::types::*;

/// Metrics from the GPU micro-benchmarks
#[derive(Clone, Debug)]
pub struct GpuMicroBenchmarks {
    pub poseidon_speedup: f64,
    pub ntt_speedup: f64,
    pub merkle_speedup: f64,
    pub poseidon_gpu_ms: f64,
    pub ntt_gpu_ms: f64,
    pub merkle_gpu_ms: f64,
}

/// Run the full GPU benchmark pipeline and extrapolate full-scale proving time.
pub fn run_gpu_simulation(
    _num_leaves: usize,
    merkle_depth: usize,
    _batch_size: usize,
    info: &GpuDeviceInfo,
) -> BenchmarkMetrics {
    log::info!("═══ Phase 3: GPU-Accelerated Pipeline — Hardware Benchmarks ═══");
    log::info!("  Device: {} ({}) CC {}", info.name, info.backend, info.compute_cap);
    log::info!("  VRAM: {} MB total, {} MB free", info.vram_total_mb, info.vram_free_mb);

    // =========================================================================
    // Step 1: Run GPU Micro-Benchmarks
    // =========================================================================
    println!();
    log::info!("── Step 1: GPU Micro-Benchmarks ──");

    // Merkle tree: 50k leaves, depth 16
    let merkle_res = run_merkle_benchmark(50_000, merkle_depth);

    // Poseidon batch: 1M hashes (representative of full pipeline)
    let hash_res = run_poseidon_benchmark(1_000_000);

    // NTT: size 2^14, batch of 100
    let ntt_res = run_ntt_benchmark(16384, 100);

    let micro = GpuMicroBenchmarks {
        poseidon_speedup: hash_res.speedup,
        ntt_speedup: ntt_res.speedup,
        merkle_speedup: merkle_res.speedup,
        poseidon_gpu_ms: hash_res.gpu_time_ms,
        ntt_gpu_ms: ntt_res.gpu_time_ms,
        merkle_gpu_ms: merkle_res.gpu_time_ms,
    };

    // =========================================================================
    // Step 2: Extrapolate Full-Scale Proving Time
    // =========================================================================
    println!();
    log::info!("── Step 2: Extrapolation to Full Scale (200k accounts) ──");

    // CPU baseline from v2 benchmark (measured on this hardware)
    let base_leaf_prove_ms = 306_297.0;
    let base_l1_agg_ms = 76_253.0;
    let base_l2_agg_ms = 1_285.0;
    let base_total_cpu_ms = base_leaf_prove_ms + base_l1_agg_ms + base_l2_agg_ms;

    // Extrapolation model:
    //   GPU_time = CPU_time × [0.60/poseidon_speedup + 0.35/ntt_speedup + 0.05]
    let gpu_fraction = |base_time: f64| -> f64 {
        let poseidon_portion = base_time * 0.60;
        let ntt_portion = base_time * 0.35;
        let cpu_portion = base_time * 0.05;

        let new_poseidon = poseidon_portion / micro.poseidon_speedup;
        let new_ntt = ntt_portion / micro.ntt_speedup;

        new_poseidon + new_ntt + cpu_portion
    };

    let est_leaf_ms = gpu_fraction(base_leaf_prove_ms);
    let est_l1_ms = gpu_fraction(base_l1_agg_ms);
    let est_l2_ms = gpu_fraction(base_l2_agg_ms);
    let total_zkp_ms = est_leaf_ms + est_l1_ms + est_l2_ms;
    let overall_speedup = base_total_cpu_ms / total_zkp_ms;

    // =========================================================================
    // Step 3: Log Results
    // =========================================================================
    println!();
    log::info!("── GPU Extrapolation Results ──");
    log::info!("  ┌────────────────────────────────────────────────────────────┐");
    log::info!("  │ Micro-Benchmark Speedups (MEASURED):                      │");
    log::info!("  │   Poseidon:  {:.1}×                                       │", micro.poseidon_speedup);
    log::info!("  │   NTT:       {:.1}×                                       │", micro.ntt_speedup);
    log::info!("  │   Merkle:    {:.1}×                                       │", micro.merkle_speedup);
    log::info!("  ├────────────────────────────────────────────────────────────┤");
    log::info!("  │ Extrapolated Full-Scale (200k accounts):                  │");
    log::info!("  │   Leaf:  {:.1}ms → {:.1}ms ({:.0}× faster)             │",
        base_leaf_prove_ms, est_leaf_ms, base_leaf_prove_ms / est_leaf_ms);
    log::info!("  │   L1:    {:.1}ms → {:.1}ms ({:.0}× faster)             │",
        base_l1_agg_ms, est_l1_ms, base_l1_agg_ms / est_l1_ms);
    log::info!("  │   L2:    {:.1}ms → {:.1}ms ({:.0}× faster)             │",
        base_l2_agg_ms, est_l2_ms, base_l2_agg_ms / est_l2_ms);
    log::info!("  │   TOTAL: {:.1}ms → {:.1}ms ({:.1}× faster)             │",
        base_total_cpu_ms, total_zkp_ms, overall_speedup);
    log::info!("  └────────────────────────────────────────────────────────────┘");

    let mut metrics = BenchmarkMetrics::default();
    metrics.leaf_prove_total_ms = est_leaf_ms;
    metrics.l1_aggregate_ms = est_l1_ms;
    metrics.l2_aggregate_ms = est_l2_ms;
    metrics.total_zkp_ms = total_zkp_ms;

    metrics
}
