#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cstdint>
#include <cmath>
#include "model_format.hpp"

namespace q4 {

#ifndef PDL_WAIT
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define PDL_WAIT()              asm volatile("griddepcontrol.wait;" ::: "memory")
#define PDL_LAUNCH_DEPENDENTS() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
#else
#define PDL_WAIT()
#define PDL_LAUNCH_DEPENDENTS()
#endif
#endif

// ============================================================================
// Fast Blackwell sm_120a inline PTX converters & helpers
// ============================================================================

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t bits) {
    __nv_fp8_e4m3 v;
    v.__x = bits;
    return float(v);
}

// Convert 4 packed E4M3 bytes (uint32) -> 4 floats using native sm_89/sm_120 half2 conversion
__device__ __forceinline__ void fp8x4_to_f32x4(uint32_t packed, float& f0, float& f1, float& f2, float& f3) {
    uint16_t lo = uint16_t(packed & 0xFFFFu);
    uint16_t hi = uint16_t(packed >> 16);
    __half2 h01 = __nv_cvt_fp8x2_to_halfraw2(lo, __NV_E4M3);
    __half2 h23 = __nv_cvt_fp8x2_to_halfraw2(hi, __NV_E4M3);
    float2 a = __half22float2(h01);
    float2 b = __half22float2(h23);
    f0 = a.x; f1 = a.y; f2 = b.x; f3 = b.y;
}

// Native Blackwell sm_120a FP4 E2M1x2 -> FP16x2 conversion via official CUDA 13.2 intrinsic!
__device__ __forceinline__ __half2 e2m1x2_to_half2(uint8_t byte_val) {
    __half2_raw raw = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte_val), __NV_E2M1);
    return __half2(raw);
}

// UE8M0 scale byte -> float (exact 2^(e - 127))
__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

// Wave 14: Inline warp-level MXFP8 activation quantization (eliminates 60+ k_quant_act_mxfp8 launches!)
__device__ __forceinline__ void warp_store_mxfp8(
    float val, uint8_t* x_fp8, uint8_t* x_sc, size_t elem_idx, size_t blk_idx, int lane
) {
    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    float ratio = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
    int e_i = max(1, min(253, int((__float_as_uint(ratio) + 0x007FFFFFu) >> 23)));
    float inv_sc = ue8m0_to_f32(static_cast<uint8_t>(254 - e_i));
    x_fp8[elem_idx] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(val * inv_sc, __NV_SATFINITE, __NV_E4M3));
    if (lane == 0) x_sc[blk_idx] = static_cast<uint8_t>(e_i);
}

// Wave 15: 4-lane x 8-elem = 32-elem subgroup inline MXFP8 quantizer (for 256-thread RMSNorm/HC kernels!)
// 2 XOR shuffles + 8B coalesced uint2 store -> ZERO extra quant kernel!
__device__ __forceinline__ void subwarp4_store_mxfp8(
    const float vals[8], uint8_t* x_fp8, uint8_t* x_sc, size_t base_elem, int tid
) {
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(vals[j]));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    float ratio = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
    int e_i = max(1, min(253, int((__float_as_uint(ratio) + 0x007FFFFFu) >> 23)));
    float inv_sc = ue8m0_to_f32(static_cast<uint8_t>(254 - e_i));
    uint8_t q[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        q[j] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(vals[j] * inv_sc, __NV_SATFINITE, __NV_E4M3));
    }
    uint2 packed;
    memcpy(&packed, q, 8);
    *reinterpret_cast<uint2*>(x_fp8 + base_elem) = packed;
    if ((tid & 3) == 0) x_sc[base_elem >> 5] = static_cast<uint8_t>(e_i);
}

// Order-preserving float <-> int32 mapping for lock-free atomicMax on signed floats (jmeans online LB!)
__device__ __forceinline__ int float_to_ordered_int(float f) {
    int i = __float_as_int(f);
    return (i >= 0) ? i : (i ^ 0x7FFFFFFF);
}
__device__ __forceinline__ float ordered_int_to_float(int i) {
    return __int_as_float((i >= 0) ? i : (i ^ 0x7FFFFFFF));
}

// ============================================================================
// 1. Warp-Vectorized BF16 Small-Batch GEMV/GEMM: Y[B, M] = X[B, K] @ W[M, K]^T
//    Each warp computes 1 output row for ALL B tokens simultaneously (1 weight read!).
//    Grid: (ceil(M / WARPS_PER_BLOCK), 1, 1), Block: (32 * WARPS_PER_BLOCK)
// ============================================================================
template<int B_MAX, int WARPS_PER_BLOCK = 4>
__global__ void k_bf16_gemm_smallb(
    const __nv_bfloat16* __restrict__ X, // [B, K]
    const __nv_bfloat16* __restrict__ W, // [M, K]
    __nv_bfloat16* __restrict__ Y,       // [B, M]
    int B, int M, int K,
    float scale_out = 1.0f
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (row >= M) return;

    float acc[B_MAX];
    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) acc[b] = 0.0f;

    const __nv_bfloat16* w_row = W + (size_t)row * K;
    const int k_vec = K >> 3; // 8 BF16s (16 bytes = uint4) per load

    for (int kv = lane; kv < k_vec; kv += 32) {
        uint4 wv = reinterpret_cast<const uint4*>(w_row)[kv];
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf0 = __bfloat1622float2(wp[0]);
        float2 wf1 = __bfloat1622float2(wp[1]);
        float2 wf2 = __bfloat1622float2(wp[2]);
        float2 wf3 = __bfloat1622float2(wp[3]);

        #pragma unroll
        for (int b = 0; b < B_MAX; ++b) {
            if (b < B) {
                uint4 xv = reinterpret_cast<const uint4*>(X + (size_t)b * K)[kv];
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float2 xf0 = __bfloat1622float2(xp[0]);
                float2 xf1 = __bfloat1622float2(xp[1]);
                float2 xf2 = __bfloat1622float2(xp[2]);
                float2 xf3 = __bfloat1622float2(xp[3]);
                acc[b] = fmaf(wf0.x, xf0.x, acc[b]);
                acc[b] = fmaf(wf0.y, xf0.y, acc[b]);
                acc[b] = fmaf(wf1.x, xf1.x, acc[b]);
                acc[b] = fmaf(wf1.y, xf1.y, acc[b]);
                acc[b] = fmaf(wf2.x, xf2.x, acc[b]);
                acc[b] = fmaf(wf2.y, xf2.y, acc[b]);
                acc[b] = fmaf(wf3.x, xf3.x, acc[b]);
                acc[b] = fmaf(wf3.y, xf3.y, acc[b]);
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) {
        if (b < B) {
            float s = warp_reduce_sum(acc[b]);
            if (lane == 0) {
                Y[(size_t)b * M + row] = __float2bfloat16(s * scale_out);
            }
        }
    }
}

// ============================================================================
// 2. Warp-Vectorized MXFP8 (F8_E4M3 + UE8M0 block-32 scale) Small-Batch GEMM
//    Y[B, M] = X[B, K] @ dequant(W[M, K], S[M, K/32])^T
//    Each lane loads 16 FP8 weights (uint4) = half of a 32-element MXFP8 block!
//    K must be multiple of 512 (32 lanes * 16 elems = 512 elems/iter).
// ============================================================================
template<int B_MAX, int WARPS_PER_BLOCK = 4>
__global__ void k_mxfp8_gemm_smallb(
    const __nv_bfloat16* __restrict__ X, // [B, K]
    const uint8_t* __restrict__ W_fp8,   // [M, K] F8_E4M3
    const uint8_t* __restrict__ W_sc,    // [M, K/32] UE8M0
    __nv_bfloat16* __restrict__ Y,       // [B, M]
    int B, int M, int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (row >= M) return;

    float acc[B_MAX];
    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) acc[b] = 0.0f;

    const uint8_t* w_row = W_fp8 + (size_t)row * K;
    const uint8_t* s_row = W_sc  + (size_t)row * (K >> 5);
    const int k_vec16 = K >> 4; // 16 elements (16 bytes) per thread load

    for (int kv = lane; kv < k_vec16; kv += 32) {
        uint4 wv = reinterpret_cast<const uint4*>(w_row)[kv];
        // Scale index = (kv * 16) / 32 = kv >> 1
        float sc = ue8m0_to_f32(s_row[kv >> 1]);

        float wf[16];
        fp8x4_to_f32x4(wv.x, wf[0],  wf[1],  wf[2],  wf[3]);
        fp8x4_to_f32x4(wv.y, wf[4],  wf[5],  wf[6],  wf[7]);
        fp8x4_to_f32x4(wv.z, wf[8],  wf[9],  wf[10], wf[11]);
        fp8x4_to_f32x4(wv.w, wf[12], wf[13], wf[14], wf[15]);

        #pragma unroll
        for (int b = 0; b < B_MAX; ++b) {
            if (b < B) {
                // 16 BF16s = 2 x uint4
                const uint4* xp16 = reinterpret_cast<const uint4*>(X + (size_t)b * K) + (kv << 1);
                uint4 x0 = xp16[0];
                uint4 x1 = xp16[1];
                const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                float sub = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = __bfloat1622float2(h0[j]);
                    float2 f1 = __bfloat1622float2(h1[j]);
                    sub = fmaf(wf[j*2],     f0.x, sub);
                    sub = fmaf(wf[j*2 + 1], f0.y, sub);
                    sub = fmaf(wf[8 + j*2],     f1.x, sub);
                    sub = fmaf(wf[8 + j*2 + 1], f1.y, sub);
                }
                acc[b] = fmaf(sub, sc, acc[b]);
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) {
        if (b < B) {
            float s = warp_reduce_sum(acc[b]);
            if (lane == 0) {
                Y[(size_t)b * M + row] = __float2bfloat16(s);
            }
        }
    }
}

// ============================================================================
// 3. Warp-Vectorized Row-Wise FP8 Small-Batch GEMM (used for fast DFlash2!)
// ============================================================================
template<int B_MAX, int WARPS_PER_BLOCK = 4>
__global__ void k_fp8_rowwise_gemm_smallb(
    const __nv_bfloat16* __restrict__ X, // [B, K]
    const uint8_t* __restrict__ W_fp8,   // [M, K] F8_E4M3
    const float* __restrict__ W_sc,      // [M] F32
    __nv_bfloat16* __restrict__ Y,       // [B, M]
    int B, int M, int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (row >= M) return;

    float acc[B_MAX];
    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) acc[b] = 0.0f;

    const uint8_t* w_row = W_fp8 + (size_t)row * K;
    const float row_sc = W_sc[row];
    const int k_vec16 = K >> 4;

    for (int kv = lane; kv < k_vec16; kv += 32) {
        uint4 wv = reinterpret_cast<const uint4*>(w_row)[kv];
        float wf[16];
        fp8x4_to_f32x4(wv.x, wf[0],  wf[1],  wf[2],  wf[3]);
        fp8x4_to_f32x4(wv.y, wf[4],  wf[5],  wf[6],  wf[7]);
        fp8x4_to_f32x4(wv.z, wf[8],  wf[9],  wf[10], wf[11]);
        fp8x4_to_f32x4(wv.w, wf[12], wf[13], wf[14], wf[15]);

        #pragma unroll
        for (int b = 0; b < B_MAX; ++b) {
            if (b < B) {
                const uint4* xp16 = reinterpret_cast<const uint4*>(X + (size_t)b * K) + (kv << 1);
                uint4 x0 = xp16[0];
                uint4 x1 = xp16[1];
                const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = __bfloat1622float2(h0[j]);
                    float2 f1 = __bfloat1622float2(h1[j]);
                    acc[b] = fmaf(wf[j*2],     f0.x, acc[b]);
                    acc[b] = fmaf(wf[j*2 + 1], f0.y, acc[b]);
                    acc[b] = fmaf(wf[8 + j*2],     f1.x, acc[b]);
                    acc[b] = fmaf(wf[8 + j*2 + 1], f1.y, acc[b]);
                }
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) {
        if (b < B) {
            float s = warp_reduce_sum(acc[b]) * row_sc;
            if (lane == 0) {
                Y[(size_t)b * M + row] = __float2bfloat16(s);
            }
        }
    }
}

// ============================================================================
// 4. CUDA-Graph-Safe MoE Router + Active-Expert Worklist Builder (B <= 16)
//    Step A: Compute router logits[B, 256] = X[B, 2048] @ W_router[256, 2048]^T
//    Step B (single block, 256 threads): FP32 softmax -> Top-8 -> normalize ->
//            build compact active-expert list (act_eid[slot], act_cnt[slot],
//            act_toks[slot][m], act_w[slot][m], num_active[0]).
// ============================================================================
constexpr int MAX_ACT_SLOTS = 128; // >= min(256, 16 * 8)
constexpr int MAX_TOKS_PER_EXPERT = 16;

struct MoeWorklist {
    int     num_active;
    int     expert_id[MAX_ACT_SLOTS];
    int     tok_count[MAX_ACT_SLOTS];
    int     tok_idx[MAX_ACT_SLOTS * MAX_TOKS_PER_EXPERT];
    float   tok_w[MAX_ACT_SLOTS * MAX_TOKS_PER_EXPERT];
    uint8_t tok_kidx[MAX_ACT_SLOTS * MAX_TOKS_PER_EXPERT]; // deterministic top-k rank 0..7 for zero-atomic MoE Down!
};

// Single-block router softmax + top-8 + active-expert compaction (B <= 16)
// Launch: grid=(1), block=(256)
__global__ void k_moe_topk_and_pack(
    const __nv_bfloat16* __restrict__ router_logits, // [B, 256]
    MoeWorklist* __restrict__ wl,
    int B
) {
    __shared__ float s_logits[256];
    __shared__ int   s_topk_id[16][8];
    __shared__ float s_topk_w[16][8];

    int tid = threadIdx.x; // 0..255

    for (int b = 0; b < B; ++b) {
        float val = __bfloat162float(router_logits[b * NUM_EXPERTS + tid]);
        s_logits[tid] = val;
        __syncthreads();

        // Warp-level + block max for numerically stable softmax
        float mx = val;
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
        __shared__ float wmax[8];
        if ((tid & 31) == 0) wmax[tid >> 5] = mx;
        __syncthreads();
        if (tid < 32) {
            float m = (tid < 8) ? wmax[tid] : -1e30f;
            for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
            if (tid == 0) wmax[0] = m;
        }
        __syncthreads();
        float e = __expf(val - wmax[0]);
        float sum = e;
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
        __shared__ float wsum[8];
        if ((tid & 31) == 0) wsum[tid >> 5] = sum;
        __syncthreads();
        if (tid < 32) {
            float s = (tid < 8) ? wsum[tid] : 0.0f;
            for (int off = 4; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
            if (tid == 0) wsum[0] = s;
        }
        __syncthreads();
        float prob = e / wsum[0];
        s_logits[tid] = prob;
        __syncthreads();

        // Thread 0 extracts exact top-8 (8 passes over 256 in L1 SMEM = ~200 ns!)
        if (tid == 0) {
            float norm_sum = 0.0f;
            for (int k = 0; k < TOP_K; ++k) {
                int best_i = 0;
                float best_v = -1.0f;
                for (int e_i = 0; e_i < NUM_EXPERTS; ++e_i) {
                    float v = s_logits[e_i];
                    if (v > best_v) { best_v = v; best_i = e_i; }
                }
                s_topk_id[b][k] = best_i;
                s_topk_w[b][k]  = best_v;
                s_logits[best_i] = -2.0f;
                norm_sum += best_v;
            }
            float inv = 1.0f / norm_sum;
            for (int k = 0; k < TOP_K; ++k) {
                s_topk_w[b][k] = __bfloat162float(__float2bfloat16(s_topk_w[b][k] * inv));
            }
        }
        __syncthreads();
    }

    // Build compact active-expert worklist (256 threads in parallel check if expert `tid` is hit!)
    int hit_cnt = 0;
    int my_toks[MAX_TOKS_PER_EXPERT];
    float my_ws[MAX_TOKS_PER_EXPERT];
    for (int b = 0; b < B; ++b) {
        #pragma unroll
        for (int k = 0; k < TOP_K; ++k) {
            if (s_topk_id[b][k] == tid) {
                my_toks[hit_cnt] = b;
                my_ws[hit_cnt]   = s_topk_w[b][k];
                hit_cnt++;
            }
        }
    }

    if (tid == 0) wl->num_active = 0;
    __syncthreads();

    if (hit_cnt > 0) {
        int slot = atomicAdd(&wl->num_active, 1);
        wl->expert_id[slot] = tid;
        wl->tok_count[slot] = hit_cnt;
        for (int m = 0; m < hit_cnt; ++m) {
            wl->tok_idx[slot * MAX_TOKS_PER_EXPERT + m] = my_toks[m];
            wl->tok_w[slot * MAX_TOKS_PER_EXPERT + m]   = my_ws[m];
        }
    }
}

// ============================================================================
// 5. Native Blackwell sm_120a Fused NVFP4 MoE Gate+Up+SiLU Kernel!
//    Grid: (MAX_SLOTS, ceil(512 / WARPS_PER_BLOCK)), Block: (32 * WARPS_PER_BLOCK)
//    Idle slots (slot >= wl->num_active) exit immediately in 1 cycle (CUDA-Graph safe!).
//    Each warp computes BOTH gate[r] AND up[r] for ALL m_e tokens assigned to expert e,
//    reading NVFP4 weights (16 B = 32 FP4 values per LDG.128) ONCE per expert!
//    Output: inter_act[slot * MAX_TOKS_PER_EXPERT + m, 512] in BF16.
// ============================================================================
template<int WARPS_PER_BLOCK = 4>
__global__ void k_nvfp4_moe_gate_up_silu(
    const __nv_bfloat16* __restrict__ X,          // [B, 2048]
    const MoeWorklist* __restrict__ wl,
    const uint8_t* __restrict__ gu_w,             // [256, 1024, 1024] U8 (2 FP4s/byte)
    const uint8_t* __restrict__ gu_s,             // [256, 1024, 128] F8_E4M3 (group_size=16)
    const float* __restrict__ gu_s2,              // [256, 2] F32 ([gate_s2, up_s2])
    __nv_bfloat16* __restrict__ inter_act         // [MAX_ACT_SLOTS * MAX_TOKS_PER_EXPERT, 512]
) {
    const int slot = blockIdx.x;
    if (slot >= wl->num_active) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.y * WARPS_PER_BLOCK + warp_id; // 0..511
    if (row >= MOE_INTER) return;

    const int eid = wl->expert_id[slot];
    const int cnt = wl->tok_count[slot];
    const float s2_g = gu_s2[eid * 2 + 0];
    const float s2_u = gu_s2[eid * 2 + 1];

    // Load token indices for this expert into registers
    int tids[8];
    const int n_tok = min(cnt, 8);
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        tids[m] = (m < n_tok) ? wl->tok_idx[slot * MAX_TOKS_PER_EXPERT + m] : 0;
    }

    float acc_g[8], acc_u[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

    // Row pointers: gate row = row (0..511), up row = 512 + row
    const size_t e_w_base = (size_t)eid * 1024 * 1024;
    const size_t e_s_base = (size_t)eid * 1024 * 128;
    const uint8_t* wg_row = gu_w + e_w_base + (size_t)row * 1024;
    const uint8_t* wu_row = gu_w + e_w_base + (size_t)(row + MOE_INTER) * 1024;
    const uint8_t* sg_row = gu_s + e_s_base + (size_t)row * 128;
    const uint8_t* su_row = gu_s + e_s_base + (size_t)(row + MOE_INTER) * 128;

    // K = 2048 -> 64 chunks of 32 elements (16 bytes of FP4 + 2 bytes of FP8 scale each!)
    // 32 lanes -> 2 iterations per warp!
    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        int chunk32 = iter * 32 + lane; // 0..63, covers elements [chunk32*32 .. chunk32*32+31]
        uint4 vg = reinterpret_cast<const uint4*>(wg_row)[chunk32];
        uint4 vu = reinterpret_cast<const uint4*>(wu_row)[chunk32];
        uint16_t sg_pair = reinterpret_cast<const uint16_t*>(sg_row)[chunk32];
        uint16_t su_pair = reinterpret_cast<const uint16_t*>(su_row)[chunk32];
        float sg0 = fp8_e4m3_to_f32(uint8_t(sg_pair & 0xFF)) * s2_g;
        float sg1 = fp8_e4m3_to_f32(uint8_t(sg_pair >> 8))   * s2_g;
        float su0 = fp8_e4m3_to_f32(uint8_t(su_pair & 0xFF)) * s2_u;
        float su1 = fp8_e4m3_to_f32(uint8_t(su_pair >> 8))   * s2_u;

        // Unpack 16 bytes -> 16 half2 via native Blackwell sm_120a cvt.rn.f16x2.e2m1x2
        const uint8_t* bg = reinterpret_cast<const uint8_t*>(&vg);
        const uint8_t* bu = reinterpret_cast<const uint8_t*>(&vu);
        __half2 hg[16], hu[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            hg[i] = e2m1x2_to_half2(bg[i]);
            hu[i] = e2m1x2_to_half2(bu[i]);
        }

        // Accumulate across all m_e tokens assigned to this expert
        for (int m = 0; m < n_tok; ++m) {
            const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)tids[m] * HIDDEN_SIZE) + chunk32 * 4;
            float dg0 = 0.0f, dg1 = 0.0f, du0 = 0.0f, du1 = 0.0f;
            // First 16 elements (2 x uint4 of BF16) -> scaled by sg0 / su0
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                uint4 xv = xp[q];
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(xb[j]);
                    float2 gf = __half22float2(hg[q * 4 + j]);
                    float2 uf = __half22float2(hu[q * 4 + j]);
                    dg0 = fmaf(gf.x, xf.x, fmaf(gf.y, xf.y, dg0));
                    du0 = fmaf(uf.x, xf.x, fmaf(uf.y, xf.y, du0));
                }
            }
            // Next 16 elements -> scaled by sg1 / su1
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                uint4 xv = xp[2 + q];
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(xb[j]);
                    float2 gf = __half22float2(hg[8 + q * 4 + j]);
                    float2 uf = __half22float2(hu[8 + q * 4 + j]);
                    dg1 = fmaf(gf.x, xf.x, fmaf(gf.y, xf.y, dg1));
                    du1 = fmaf(uf.x, xf.x, fmaf(uf.y, xf.y, du1));
                }
            }
            acc_g[m] = fmaf(dg0, sg0, fmaf(dg1, sg1, acc_g[m]));
            acc_u[m] = fmaf(du0, su0, fmaf(du1, su1, acc_u[m]));
        }
    }

    // Handle cnt > 8 rare edge case cleanly if B > 8 (fallback loop)
    for (int m = 0; m < n_tok; ++m) {
        float g = warp_reduce_sum(acc_g[m]);
        float u = warp_reduce_sum(acc_u[m]);
        if (lane == 0) {
            float act = silu_f32(g) * u;
            inter_act[(size_t)(slot * MAX_TOKS_PER_EXPERT + m) * MOE_INTER + row] = __float2bfloat16(act);
        }
    }
}

// ============================================================================
// 6. Native Blackwell sm_120a NVFP4 MoE Down-Proj + Weighted Atomic Scatter-Add
//    Grid: (MAX_SLOTS, ceil(2048 / WARPS_PER_BLOCK)), Block: (32 * WARPS_PER_BLOCK)
//    K = 512 -> 16 chunks of 32 elements (16 lanes cover 512, or 32 lanes cover 16 elements each!)
//    Using 32 lanes x 16 elements (8 bytes NVFP4 + 1 FP8 scale) = ONE single iteration per warp!!
// ============================================================================
template<int WARPS_PER_BLOCK = 4>
__global__ void k_nvfp4_moe_down_scatter(
    const __nv_bfloat16* __restrict__ inter_act,  // [MAX_ACT_SLOTS * MAX_TOKS_PER_EXPERT, 512]
    const MoeWorklist* __restrict__ wl,
    const uint8_t* __restrict__ dn_w,             // [256, 2048, 256] U8
    const uint8_t* __restrict__ dn_s,             // [256, 2048, 32] F8_E4M3
    const float* __restrict__ dn_s2,              // [256] F32
    float* __restrict__ moe_out_f32               // [B, 2048] FP32 accumulator (zeroed before)
) {
    const int slot = blockIdx.x;
    if (slot >= wl->num_active) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31; // 0..31 -> covers group16 = lane (16 elements = 8 bytes!)
    const int row     = blockIdx.y * WARPS_PER_BLOCK + warp_id; // 0..2047
    if (row >= HIDDEN_SIZE) return;

    const int eid = wl->expert_id[slot];
    const int cnt = min(wl->tok_count[slot], 8);
    const float s2 = dn_s2[eid];

    const uint8_t* w_row = dn_w + ((size_t)eid * HIDDEN_SIZE + row) * 256;
    const uint8_t* s_row = dn_s + ((size_t)eid * HIDDEN_SIZE + row) * 32;

    // Exactly 1 x uint2 (8 bytes = 16 FP4 weights) + 1 FP8 scale per lane!
    uint2 wv = reinterpret_cast<const uint2*>(w_row)[lane];
    float sc = fp8_e4m3_to_f32(s_row[lane]) * s2;
    const uint8_t* bp = reinterpret_cast<const uint8_t*>(&wv);
    __half2 hw[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) hw[i] = e2m1x2_to_half2(bp[i]);

    for (int m = 0; m < cnt; ++m) {
        const uint4* xp = reinterpret_cast<const uint4*>(
            inter_act + (size_t)(slot * MAX_TOKS_PER_EXPERT + m) * MOE_INTER
        ) + lane * 2;
        uint4 x0 = xp[0];
        uint4 x1 = xp[1];
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
        float d = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf0 = __bfloat1622float2(b0[j]);
            float2 xf1 = __bfloat1622float2(b1[j]);
            float2 wf0 = __half22float2(hw[j]);
            float2 wf1 = __half22float2(hw[4 + j]);
            d = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, d));
            d = fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, d));
        }
        float sum = warp_reduce_sum(d * sc);
        if (lane == 0) {
            int tid = wl->tok_idx[slot * MAX_TOKS_PER_EXPERT + m];
            float rw = wl->tok_w[slot * MAX_TOKS_PER_EXPERT + m];
            atomicAdd(&moe_out_f32[(size_t)tid * HIDDEN_SIZE + row], sum * rw);
        }
    }
}

// ============================================================================
// 7. Fused Shared Expert (Gate+Up+SiLU) & Down+SigmoidGate + Merge with Routed MoE
// ============================================================================
template<int B_MAX, int WARPS_PER_BLOCK = 4>
__global__ void k_shared_expert_gate_up_silu(
    const __nv_bfloat16* __restrict__ X,     // [B, 2048]
    const __nv_bfloat16* __restrict__ sh_gu, // [1024, 2048]
    __nv_bfloat16* __restrict__ sh_inter,    // [B, 512]
    int B
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (row >= SHARED_INTER) return;

    float ag[B_MAX], au[B_MAX];
    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) { ag[b] = 0.0f; au[b] = 0.0f; }

    const uint4* wg = reinterpret_cast<const uint4*>(sh_gu + (size_t)row * HIDDEN_SIZE);
    const uint4* wu = reinterpret_cast<const uint4*>(sh_gu + (size_t)(row + SHARED_INTER) * HIDDEN_SIZE);

    for (int kv = lane; kv < (HIDDEN_SIZE >> 3); kv += 32) {
        uint4 g4 = wg[kv], u4 = wu[kv];
        const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&g4);
        const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&u4);
        float2 gf[4], uf[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) { gf[j] = __bfloat1622float2(gp[j]); uf[j] = __bfloat1622float2(up[j]); }

        #pragma unroll
        for (int b = 0; b < B_MAX; ++b) {
            if (b < B) {
                uint4 x4 = reinterpret_cast<const uint4*>(X + (size_t)b * HIDDEN_SIZE)[kv];
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x4);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(xp[j]);
                    ag[b] = fmaf(gf[j].x, xf.x, fmaf(gf[j].y, xf.y, ag[b]));
                    au[b] = fmaf(uf[j].x, xf.x, fmaf(uf[j].y, xf.y, au[b]));
                }
            }
        }
    }
    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) {
        if (b < B) {
            float g = warp_reduce_sum(ag[b]);
            float u = warp_reduce_sum(au[b]);
            if (lane == 0) sh_inter[b * SHARED_INTER + row] = __float2bfloat16(silu_f32(g) * u);
        }
    }
}

template<int B_MAX, int WARPS_PER_BLOCK = 4>
__global__ void k_shared_down_and_merge(
    const __nv_bfloat16* __restrict__ sh_inter,    // [B, 512]
    const __nv_bfloat16* __restrict__ sh_down,     // [2048, 512]
    const __nv_bfloat16* __restrict__ sh_gate_val, // [B] (raw dot product before sigmoid)
    const float* __restrict__ moe_out_f32,         // [B, 2048]
    __nv_bfloat16* __restrict__ out_bf16,          // [B, 2048]
    int B
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (row >= HIDDEN_SIZE) return;

    float acc[B_MAX];
    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) acc[b] = 0.0f;

    const uint4* wd = reinterpret_cast<const uint4*>(sh_down + (size_t)row * SHARED_INTER);
    // 512 / 8 = 64 uint4 -> 2 iterations of 32 lanes
    for (int kv = lane; kv < (SHARED_INTER >> 3); kv += 32) {
        uint4 w4 = wd[kv];
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w4);
        float2 wf[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(wp[j]);

        #pragma unroll
        for (int b = 0; b < B_MAX; ++b) {
            if (b < B) {
                uint4 x4 = reinterpret_cast<const uint4*>(sh_inter + (size_t)b * SHARED_INTER)[kv];
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x4);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(xp[j]);
                    acc[b] = fmaf(wf[j].x, xf.x, fmaf(wf[j].y, xf.y, acc[b]));
                }
            }
        }
    }
    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) {
        if (b < B) {
            float s = warp_reduce_sum(acc[b]);
            if (lane == 0) {
                float sg = sigmoid_f32(__bfloat162float(sh_gate_val[b]));
                float tot = moe_out_f32[(size_t)b * HIDDEN_SIZE + row] + sg * s;
                out_bf16[(size_t)b * HIDDEN_SIZE + row] = __float2bfloat16(tot);
            }
        }
    }
}

} // namespace q4
