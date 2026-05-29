// =============================================================================
// S-SHARD Migration v3 — GPU Initialization (Direct CUDA FFI)
// =============================================================================
//
// Initializes the GPU by querying CUDA device properties via our custom
// CUDA kernels compiled from cuda/kernels.cu.
//
// Flow:
//   1. Call gpu_warmup() to trigger lazy CUDA initialization
//   2. Call gpu_get_device_info() to query GPU name, VRAM, compute cap
//   3. Return GpuDeviceInfo for benchmark reporting
// =============================================================================

use std::ffi::CStr;

/// Metadata about the active GPU device, used in benchmark reporting.
#[derive(Clone, Debug)]
pub struct GpuDeviceInfo {
    pub name: String,
    pub backend: String,
    pub vram_total_mb: usize,
    pub vram_free_mb: usize,
    pub compute_cap: String,
}

// FFI declarations for our CUDA kernels
#[cfg(feature = "cuda")]
extern "C" {
    fn gpu_get_device_info(
        name_buf: *mut i8,
        name_buf_size: i32,
        total_mem: *mut usize,
        free_mem: *mut usize,
        compute_major: *mut i32,
        compute_minor: *mut i32,
    ) -> i32;
    
    fn gpu_warmup() -> i32;
}

/// Initialize the GPU and return device information.
///
/// If CUDA is not available (no nvcc at build time), returns simulated info.
pub fn init_gpu() -> anyhow::Result<GpuDeviceInfo> {
    log::info!("═══ GPU Initialization (CUDA Direct FFI) ═══");

    #[cfg(feature = "cuda")]
    {
        // Step 1: Warm up GPU
        log::info!("  Warming up GPU...");
        let warmup_result = unsafe { gpu_warmup() };
        if warmup_result != 0 {
            anyhow::bail!("GPU warmup failed (error code: {}). Check CUDA installation.", warmup_result);
        }
        log::info!("  ✓ GPU warmed up");

        // Step 2: Query device info
        let mut name_buf = [0i8; 256];
        let mut total_mem: usize = 0;
        let mut free_mem: usize = 0;
        let mut compute_major: i32 = 0;
        let mut compute_minor: i32 = 0;

        let result = unsafe {
            gpu_get_device_info(
                name_buf.as_mut_ptr(),
                256,
                &mut total_mem,
                &mut free_mem,
                &mut compute_major,
                &mut compute_minor,
            )
        };

        if result != 0 {
            anyhow::bail!("Failed to query GPU device info (error code: {})", result);
        }

        let name = unsafe { CStr::from_ptr(name_buf.as_ptr()) }
            .to_string_lossy()
            .to_string();
        
        let vram_total_mb = total_mem / (1024 * 1024);
        let vram_free_mb = free_mem / (1024 * 1024);
        let compute_cap = format!("{}.{}", compute_major, compute_minor);

        log::info!("  ✓ Device: {} (CC {})", name, compute_cap);
        log::info!("  ✓ VRAM: {} MB total, {} MB free", vram_total_mb, vram_free_mb);

        Ok(GpuDeviceInfo {
            name,
            backend: "CUDA".to_string(),
            vram_total_mb,
            vram_free_mb,
            compute_cap,
        })
    }

    #[cfg(not(feature = "cuda"))]
    {
        log::warn!("  ⚠ CUDA not available (nvcc not found at build time)");
        log::warn!("  Using simulated GPU metrics based on published RTX 4060 benchmarks");
        
        Ok(GpuDeviceInfo {
            name: "NVIDIA RTX 4060 Laptop GPU (simulated)".to_string(),
            backend: "Simulated".to_string(),
            vram_total_mb: 8192,
            vram_free_mb: 7500,
            compute_cap: "8.9".to_string(),
        })
    }
}
