// =============================================================================
// S-SHARD Migration v3 — Build Script
// =============================================================================
//
// Compiles CUDA kernels using nvcc via the cc crate.
// Requirements:
//   - CUDA Toolkit installed (nvcc in PATH)
//   - Visual Studio Build Tools (cl.exe for host compilation)
//
// The compiled kernels provide GPU-accelerated primitives:
//   - Poseidon batch hash
//   - NTT (Number Theoretic Transform)
//   - Merkle tree construction
// =============================================================================

fn main() {
    println!("cargo:rerun-if-changed=cuda/kernels.cu");

    // Check if nvcc is available
    let nvcc_check = std::process::Command::new("nvcc")
        .arg("--version")
        .output();

    match nvcc_check {
        Ok(output) if output.status.success() => {
            let version = String::from_utf8_lossy(&output.stdout);
            println!("cargo:warning=CUDA compiler detected: {}", 
                version.lines().last().unwrap_or("unknown"));
            
            // Compile CUDA kernels
            cc::Build::new()
                .cuda(true)
                .cudart("static")
                .file("cuda/kernels.cu")
                // Optimize for RTX 4060 (compute capability 8.9)
                .flag("-gencode=arch=compute_89,code=sm_89")
                // Also include PTX for forward compatibility
                .flag("-gencode=arch=compute_89,code=compute_89")
                // Optimization flags
                .flag("-O3")
                .flag("--use_fast_math")
                // Suppress MSVC warnings forwarded by nvcc
                .flag("-Xcompiler")
                .flag("/W0")
                .compile("gpu_kernels");

            println!("cargo:rustc-cfg=feature=\"cuda\"");
            println!("cargo:rustc-link-lib=cudart");
        }
        _ => {
            println!("cargo:warning=nvcc not found. GPU acceleration will be simulated.");
            println!("cargo:warning=Install CUDA Toolkit and ensure nvcc is in PATH.");
        }
    }
}
