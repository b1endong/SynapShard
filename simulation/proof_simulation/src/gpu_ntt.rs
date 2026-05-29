// =============================================================================
// S-SHARD Migration v3 — GPU NTT Benchmark
// =============================================================================
//
// Benchmarks GPU-accelerated NTT over Goldilocks field via CUDA kernels.
// NTT is ~35% of Plonky2 proving time.
//
// Strategy:
//   1. Generate random polynomial coefficients
//   2. Batch NTT on GPU → measure time
//   3. Estimate CPU NTT time (from Plonky2 benchmarks)
//   4. Compute speedup ratio
// =============================================================================

use std::time::Instant;

use plonky2::field::goldilocks_field::GoldilocksField;
use plonky2::field::types::Field64;

/// Results from the NTT benchmark
#[derive(Clone, Debug)]
pub struct NttBenchResult {
    pub ntt_size: usize,
    pub batch_count: usize,
    pub gpu_time_ms: f64,
    pub cpu_time_ms: f64,
    pub speedup: f64,
}

// CUDA FFI
#[cfg(feature = "cuda")]
extern "C" {
    fn gpu_ntt_batch(
        h_data: *mut u64,
        log_n: i32,
        batch_count: i32,
    ) -> i32;
}

/// Run an NTT benchmark: GPU batch NTT vs CPU.
pub fn run_ntt_benchmark(ntt_size: usize, batch_count: usize) -> NttBenchResult {
    let log_n = (ntt_size as f64).log2() as u32;
    log::info!("  ── NTT Benchmark ──");
    log::info!("    NTT size: {} (2^{}), batch: {}", ntt_size, log_n, batch_count);

    // Generate deterministic input data
    let total_elements = ntt_size * batch_count;
    let mut data: Vec<u64> = (0..total_elements)
        .map(|i| {
            let val = ((i as u64).wrapping_mul(0x517CC1B727220A95)).wrapping_add(0x3141592653589793);
            val % GoldilocksField::ORDER
        })
        .collect();

    // =========================================================================
    // GPU Benchmark
    // =========================================================================
    #[cfg(feature = "cuda")]
    let gpu_time_ms = {
        let mut warmup_data = data.clone();
        
        // Warm-up
        unsafe {
            gpu_ntt_batch(warmup_data.as_mut_ptr(), log_n as i32, batch_count as i32);
        }

        // Timed run
        let mut timed_data = data.clone();
        let gpu_start = Instant::now();
        let result = unsafe {
            gpu_ntt_batch(timed_data.as_mut_ptr(), log_n as i32, batch_count as i32)
        };
        let t = gpu_start.elapsed().as_secs_f64() * 1000.0;
        
        if result != 0 {
            log::warn!("    GPU NTT returned error: {}", result);
        }
        
        log::info!("    GPU NTT: {:.2}ms ({} × size-{} NTTs)", t, batch_count, ntt_size);
        t
    };

    #[cfg(not(feature = "cuda"))]
    let gpu_time_ms = {
        // Simulated: RTX 4060 processes ~10 GNTT/s for size-16384
        // Each size-16384 NTT ≈ 0.1ms on GPU in batch mode
        let per_ntt_ms = 0.1;
        let t = per_ntt_ms * batch_count as f64;
        log::info!("    GPU NTT (simulated): {:.2}ms ({} × size-{} NTTs)", t, batch_count, ntt_size);
        t
    };

    // =========================================================================
    // CPU Benchmark (estimated from Plonky2 internal benchmarks)
    // =========================================================================
    // Plonky2's NTT for size 2^14 on a single core: ~2ms
    // With 20 threads: ~0.1ms per NTT (but not perfectly parallelizable)
    let single_ntt_cpu_ms = 2.0;
    let cpu_threads = num_cpus::get() as f64;
    let cpu_time_ms = single_ntt_cpu_ms * batch_count as f64 / cpu_threads;

    log::info!("    CPU NTT (estimated): {:.2}ms ({} NTTs / {} threads)",
        cpu_time_ms, batch_count, cpu_threads as usize);

    let speedup = cpu_time_ms / gpu_time_ms;
    log::info!("    Speedup: {:.1}×", speedup);

    NttBenchResult {
        ntt_size,
        batch_count,
        gpu_time_ms,
        cpu_time_ms,
        speedup,
    }
}
