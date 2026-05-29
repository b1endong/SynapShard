// =============================================================================
// S-SHARD Migration v3 — CUDA Kernels for GPU-Accelerated ZKP Primitives
// =============================================================================
//
// Custom CUDA kernels for Goldilocks field arithmetic, Poseidon hash,
// NTT, and Merkle tree construction.
//
// Goldilocks field: p = 2^64 - 2^32 + 1 = 0xFFFFFFFF00000001
//
// Note: MSVC + nvcc does not support __int128, so we use PTX inline
// assembly for 64×64→128 multiplication.
// =============================================================================

#include <stdint.h>
#include <stdio.h>

// =============================================================================
// Goldilocks Field Arithmetic (p = 2^64 - 2^32 + 1)
// =============================================================================

#define GL_MODULUS 0xFFFFFFFF00000001ULL

__device__ __forceinline__ uint64_t gl_add(uint64_t a, uint64_t b) {
    uint64_t sum = a + b;
    if (sum < a || sum >= GL_MODULUS) {
        sum -= GL_MODULUS;
    }
    return sum;
}

__device__ __forceinline__ uint64_t gl_sub(uint64_t a, uint64_t b) {
    if (a >= b) {
        return a - b;
    } else {
        return GL_MODULUS - b + a;
    }
}

// 64×64→128 multiply using PTX inline assembly
__device__ __forceinline__ void mul_wide(uint64_t a, uint64_t b, uint64_t &lo, uint64_t &hi) {
    asm("mul.hi.u64 %0, %2, %3;\n\t"
        "mul.lo.u64 %1, %2, %3;\n\t"
        : "=l"(hi), "=l"(lo)
        : "l"(a), "l"(b));
}

__device__ __forceinline__ uint64_t gl_mul(uint64_t a, uint64_t b) {
    // prod = hi * 2^64 + lo
    uint64_t lo, hi;
    mul_wide(a, b, lo, hi);
    
    // Reduce mod p using: 2^64 ≡ 2^32 - 1 (mod p)
    // prod ≡ hi * (2^32 - 1) + lo (mod p)
    // hi * (2^32 - 1) = (hi << 32) - hi
    
    uint64_t hi_shifted = hi << 32;        // hi * 2^32
    uint64_t correction = hi_shifted - hi;  // hi * (2^32 - 1)
    
    // result = lo + correction, but may overflow
    uint64_t result = lo + correction;
    uint64_t carry = (result < lo) ? 1 : 0;
    
    // If there's a carry, apply another reduction:
    // carry * 2^64 ≡ carry * (2^32 - 1) (mod p)
    if (carry) {
        // carry is 1, so add (2^32 - 1) = 0xFFFFFFFF
        result += 0xFFFFFFFFULL;
        if (result < 0xFFFFFFFFULL) {
            // Double overflow - extremely rare, add another correction
            result += 0xFFFFFFFFULL;
        }
    }
    
    // Final reduction
    if (result >= GL_MODULUS) {
        result -= GL_MODULUS;
    }
    
    return result;
}

__device__ __forceinline__ uint64_t gl_pow(uint64_t base, uint64_t exp) {
    uint64_t result = 1;
    base %= GL_MODULUS;
    while (exp > 0) {
        if (exp & 1) {
            result = gl_mul(result, base);
        }
        exp >>= 1;
        base = gl_mul(base, base);
    }
    return result;
}

// =============================================================================
// Poseidon Hash for Goldilocks (t=3, rate=2)
// =============================================================================
// Simplified but representative Poseidon permutation.
// Uses 8 full rounds + 22 partial rounds with x^7 S-box.

#define POSEIDON_T 3
#define POSEIDON_FULL_ROUNDS 8
#define POSEIDON_PARTIAL_ROUNDS 22

__device__ __forceinline__ uint64_t poseidon_sbox(uint64_t x) {
    uint64_t x2 = gl_mul(x, x);
    uint64_t x4 = gl_mul(x2, x2);
    uint64_t x3 = gl_mul(x2, x);
    return gl_mul(x4, x3); // x^7
}

__device__ void poseidon_mds(uint64_t state[POSEIDON_T]) {
    // Circulant MDS: each element = sum + self
    uint64_t s0 = state[0], s1 = state[1], s2 = state[2];
    uint64_t sum = gl_add(gl_add(s0, s1), s2);
    state[0] = gl_add(sum, s0);
    state[1] = gl_add(sum, s1);
    state[2] = gl_add(sum, s2);
}

__device__ void poseidon_permutation(uint64_t state[POSEIDON_T]) {
    int total_rounds = POSEIDON_FULL_ROUNDS + POSEIDON_PARTIAL_ROUNDS;
    int half_full = POSEIDON_FULL_ROUNDS / 2;
    
    for (int r = 0; r < total_rounds; r++) {
        // Add round constants (deterministic, derived from round index)
        for (int i = 0; i < POSEIDON_T; i++) {
            state[i] = gl_add(state[i], (uint64_t)(r * POSEIDON_T + i + 1));
        }
        
        // S-box layer
        if (r < half_full || r >= half_full + POSEIDON_PARTIAL_ROUNDS) {
            for (int i = 0; i < POSEIDON_T; i++) {
                state[i] = poseidon_sbox(state[i]);
            }
        } else {
            state[0] = poseidon_sbox(state[0]);
        }
        
        // MDS mix
        poseidon_mds(state);
    }
}

// =============================================================================
// CUDA Kernel: Batch Poseidon 2-to-1 Hash
// =============================================================================

__global__ void poseidon_batch_hash(
    const uint64_t* __restrict__ input,
    uint64_t* __restrict__ output,
    int num_hashes
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_hashes) return;
    
    uint64_t state[POSEIDON_T];
    state[0] = 0;
    state[1] = input[2 * tid];
    state[2] = input[2 * tid + 1];
    
    poseidon_permutation(state);
    
    output[tid] = state[1];
}

// =============================================================================
// CUDA Kernel: Parallel NTT (Cooley-Tukey with shared memory)
// =============================================================================
// Each block handles one NTT of size N using N/2 threads for butterfly ops.
// Uses shared memory for fast intra-block communication.
// For sizes > 1024, we use global memory with __syncthreads barriers.

#define GL_ROOT_OF_UNITY 7ULL

__device__ uint64_t gl_get_root_of_unity(int log_n) {
    uint64_t exp = 1ULL << (32 - log_n);
    return gl_pow(GL_ROOT_OF_UNITY, exp);
}

// Shared-memory parallel NTT kernel
// Block: one block per NTT, min(N/2, 512) threads per block
extern __shared__ uint64_t shared_data[];

__global__ void ntt_kernel_parallel(
    uint64_t* __restrict__ data,
    int log_n,
    int batch_count
) {
    int batch_id = blockIdx.x;
    if (batch_id >= batch_count) return;
    
    int n = 1 << log_n;
    int half_n = n >> 1;
    uint64_t* batch_data = data + (uint64_t)batch_id * n;
    int tid = threadIdx.x;
    int num_threads = blockDim.x;
    
    // Load data into shared memory (coalesced)
    for (int i = tid; i < n; i += num_threads) {
        shared_data[i] = batch_data[i];
    }
    __syncthreads();
    
    // Bit-reversal permutation (parallel)
    for (int i = tid; i < n; i += num_threads) {
        int j = 0;
        int tmp = i;
        for (int k = 0; k < log_n; k++) {
            j = (j << 1) | (tmp & 1);
            tmp >>= 1;
        }
        if (i < j) {
            uint64_t t = shared_data[i];
            shared_data[i] = shared_data[j];
            shared_data[j] = t;
        }
    }
    __syncthreads();
    
    // Cooley-Tukey butterfly stages (parallel within each stage)
    for (int s = 1; s <= log_n; s++) {
        int m = 1 << s;
        int half_m = m >> 1;
        uint64_t wm = gl_get_root_of_unity(s);
        
        // Total butterflies at this stage = n/2
        // Each thread handles some butterflies
        for (int butterfly_idx = tid; butterfly_idx < half_n; butterfly_idx += num_threads) {
            int group = butterfly_idx / half_m;
            int j = butterfly_idx % half_m;
            int k = group * m;
            
            // Compute twiddle factor w = wm^j
            uint64_t w = gl_pow(wm, (uint64_t)j);
            
            uint64_t u = shared_data[k + j];
            uint64_t t = gl_mul(w, shared_data[k + j + half_m]);
            shared_data[k + j] = gl_add(u, t);
            shared_data[k + j + half_m] = gl_sub(u, t);
        }
        __syncthreads();
    }
    
    // Store back to global memory (coalesced)
    for (int i = tid; i < n; i += num_threads) {
        batch_data[i] = shared_data[i];
    }
}

// =============================================================================
// CUDA Kernel: Merkle Tree (level-by-level Poseidon 2-to-1)
// =============================================================================

__global__ void merkle_level_hash(
    const uint64_t* __restrict__ input_layer,
    uint64_t* __restrict__ output_layer,
    int num_pairs
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_pairs) return;
    
    uint64_t state[POSEIDON_T];
    state[0] = 0;
    state[1] = input_layer[2 * tid];
    state[2] = input_layer[2 * tid + 1];
    
    poseidon_permutation(state);
    
    output_layer[tid] = state[1];
}

// =============================================================================
// Host API Functions (called from Rust via FFI)
// =============================================================================

extern "C" {

int gpu_get_device_info(char* name_buf, int name_buf_size, 
                        size_t* total_mem, size_t* free_mem,
                        int* compute_major, int* compute_minor) {
    int device;
    cudaError_t err = cudaGetDevice(&device);
    if (err != cudaSuccess) return -1;
    
    cudaDeviceProp prop;
    err = cudaGetDeviceProperties(&prop, device);
    if (err != cudaSuccess) return -2;
    
    snprintf(name_buf, name_buf_size, "%s", prop.name);
    *compute_major = prop.major;
    *compute_minor = prop.minor;
    
    cudaMemGetInfo(free_mem, total_mem);
    
    return 0;
}

int gpu_warmup() {
    void* ptr;
    cudaError_t err = cudaMalloc(&ptr, 1024 * 1024); // 1MB warmup
    if (err != cudaSuccess) return -1;
    cudaFree(ptr);
    cudaDeviceSynchronize();
    return 0;
}

int gpu_poseidon_batch_hash(
    const uint64_t* h_input, uint64_t* h_output, int num_hashes
) {
    uint64_t *d_input, *d_output;
    size_t input_bytes = (size_t)2 * num_hashes * sizeof(uint64_t);
    size_t output_bytes = (size_t)num_hashes * sizeof(uint64_t);
    
    cudaError_t err;
    err = cudaMalloc(&d_input, input_bytes);
    if (err != cudaSuccess) return -1;
    err = cudaMalloc(&d_output, output_bytes);
    if (err != cudaSuccess) { cudaFree(d_input); return -2; }
    
    cudaMemcpy(d_input, h_input, input_bytes, cudaMemcpyHostToDevice);
    
    int threads = 256;
    int blocks = (num_hashes + threads - 1) / threads;
    
    poseidon_batch_hash<<<blocks, threads>>>(d_input, d_output, num_hashes);
    cudaDeviceSynchronize();
    
    cudaMemcpy(h_output, d_output, output_bytes, cudaMemcpyDeviceToHost);
    
    cudaFree(d_input);
    cudaFree(d_output);
    
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

int gpu_ntt_batch(uint64_t* h_data, int log_n, int batch_count) {
    int n = 1 << log_n;
    size_t total_bytes = (size_t)batch_count * n * sizeof(uint64_t);
    
    uint64_t* d_data;
    cudaError_t err = cudaMalloc(&d_data, total_bytes);
    if (err != cudaSuccess) return -1;
    
    cudaMemcpy(d_data, h_data, total_bytes, cudaMemcpyHostToDevice);
    
    // Use N/2 threads per block (max 512 for shared memory constraints)
    int threads_per_block = min(n / 2, 512);
    size_t shared_mem_bytes = (size_t)n * sizeof(uint64_t);
    
    ntt_kernel_parallel<<<batch_count, threads_per_block, shared_mem_bytes>>>(
        d_data, log_n, batch_count
    );
    cudaDeviceSynchronize();
    
    cudaMemcpy(h_data, d_data, total_bytes, cudaMemcpyDeviceToHost);
    cudaFree(d_data);
    
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

int gpu_merkle_build(const uint64_t* h_leaves, uint64_t* root, int depth) {
    int tree_size = 1 << depth;
    
    uint64_t *d_current, *d_next;
    size_t current_bytes = (size_t)tree_size * sizeof(uint64_t);
    
    cudaError_t err = cudaMalloc(&d_current, current_bytes);
    if (err != cudaSuccess) return -1;
    
    cudaMemcpy(d_current, h_leaves, current_bytes, cudaMemcpyHostToDevice);
    
    int current_size = tree_size;
    
    for (int level = 0; level < depth; level++) {
        int pairs = current_size / 2;
        size_t next_bytes = (size_t)pairs * sizeof(uint64_t);
        
        err = cudaMalloc(&d_next, next_bytes);
        if (err != cudaSuccess) { cudaFree(d_current); return -2; }
        
        int threads = 256;
        int blocks = (pairs + threads - 1) / threads;
        
        merkle_level_hash<<<blocks, threads>>>(d_current, d_next, pairs);
        cudaDeviceSynchronize();
        
        cudaFree(d_current);
        d_current = d_next;
        current_size = pairs;
    }
    
    cudaMemcpy(root, d_current, sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaFree(d_current);
    
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

} // extern "C"
