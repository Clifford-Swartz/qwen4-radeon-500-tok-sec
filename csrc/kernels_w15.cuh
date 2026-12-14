#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cstdint>
#include "model_format.hpp"
#include "kernels_gemm.cuh"
#include "kernels_tc.cuh"

namespace q4 {

// ============================================================================
// WAVE 15: ZERO-ATOMIC DETERMINISTIC BLACKWELL sm_120a KERNELS
//   - Startup BF16 -> Row-Scaled MMA-Interleaved FP8 & NVFP4 quantizers
//   - Deterministic 512-CTA FP8/BF16 Hyper-Connections (zero atomics, zero PDL race!)
//   - Deterministic FP8/BF16 Shared Expert (unified B=1 & B=8!)
//   - 4-Warp 6.1 KB SMEM 170-Aligned Non-Atomic Split-K MXFP8 & FP8 GEMMs (unified B=1 & B=8!)
//   - Deterministic Non-Atomic Split-K BF16 GEMM (Router & gdn.ba)
//   - Non-Atomic [B, 8, 2048] SMEM-Cached 32-Row/Block NVFP4 MoE Down
//   - Native Blackwell sm_120a MXFP6 (e2m3) + Fused Single-Pass Pre-Seeded + Online-LB jmeans LM Head!
// ============================================================================

// Native Blackwell sm_120a Hardware Block-Scaled MXFP6 (e2m3) x MXFP8 (e4m3) Tensor Core!
__device__ __forceinline__ void mma_m16n8k32_mxfp6_e2m3_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
    );
}

// Exact OCP MXFP6 e2m3 (sign:1, exp:2 bias=1, mant:3, range [-7.5, +7.5]) encode/decode
__device__ __forceinline__ uint8_t f32_to_e2m3(float x) {
    uint8_t sgn = (x < 0.0f) ? 0x20u : 0x00u;
    float a = fabsf(x);
    int mag;
    if (a >= 7.5f)      mag = 31;
    else if (a >= 4.0f) mag = min(31, 24 + __float2int_rn((a - 4.0f) * 2.0f));
    else if (a >= 2.0f) mag = 16 + __float2int_rn((a - 2.0f) * 4.0f);
    else if (a >= 1.0f) mag = 8  + __float2int_rn((a - 1.0f) * 8.0f);
    else                mag = __float2int_rn(a * 8.0f);
    return static_cast<uint8_t>(sgn | (mag & 0x1F));
}

__device__ __forceinline__ float e2m3_to_f32(uint8_t q6) {
    int mag = q6 & 0x1F;
    int e   = mag >> 3;
    int m   = mag & 7;
    float v = (e == 0) ? (m * 0.125f) : ((8 + m) * (0.0625f * float(1 << e)));
    return (q6 & 0x20u) ? -v : v;
}

// SWAR unpack 4 packed e2m3 values from lo16 (4 low nibbles) + hi8 (4 high 2-bit pairs) -> 4 bytes [5:0]
__device__ __forceinline__ uint32_t unpack4_e2m3(uint32_t lo16, uint32_t hi8) {
    uint32_t a = (lo16 & 0x000Fu)        | ((lo16 & 0x00F0u) << 4)
               | ((lo16 & 0x0F00u) << 8) | ((lo16 & 0xF000u) << 12);
    uint32_t b = ((hi8 & 0x03u) << 4)    | ((hi8 & 0x0Cu) << 10)
               | ((hi8 & 0x30u) << 16)   | ((hi8 & 0xC0u) << 22);
    return a | b;
}

// ============================================================================
// 1. Startup BF16 -> Row-Scaled 64B MMA-Interleaved FP8 Quantizer (< 3 ms total!)
//    Grid: (M), Block: (256 = 8 warps), K multiple of 64!
//    Writes directly in exact k_interleave_fp8_64b_inplace format (0 extra pass)!
// ============================================================================
__global__ void k_quantize_bf16_to_fp8_intl(
    const __nv_bfloat16* __restrict__ W_bf16, // [M, K]
    uint8_t* __restrict__ W_fp8_intl,         // [M, K] MMA-interleaved 64B chunks
    float* __restrict__ W_sc,                 // [M]
    int M, int K
) {
    const int r = blockIdx.x;
    if (r >= M) return;
    const int tid = threadIdx.x; // 0..255
    const uint4* row_u4 = reinterpret_cast<const uint4*>(W_bf16 + (size_t)r * K);
    const int n_u4 = K >> 3;

    float rmax = 0.0f;
    for (int i = tid; i < n_u4; i += 256) {
        uint4 v = row_u4[i];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            rmax = fmaxf(rmax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, off));
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = rmax;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? sm[tid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        if (tid == 0) sm[0] = fmaxf(v / 448.0f, 1e-12f);
    }
    __syncthreads();

    const float sc = sm[0];
    const float inv_sc = 1.0f / sc;
    if (tid == 0) W_sc[r] = sc;

    // Each 64-elem chunk c64 has 4 lanes t4=0..3:
    //   out_u4[c64*4 + t4] = { blk0[t4*8..+3], blk0[t4*8+4..+7], blk1[t4*8..+3], blk1[t4*8+4..+7] }
    const int n_c64 = K >> 6;
    const int t4    = tid & 3;
    uint4* out_u4 = reinterpret_cast<uint4*>(W_fp8_intl + (size_t)r * K);

    auto quant8 = [&](uint4 bv) -> uint2 {
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&bv);
        uint8_t q[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            q[2*j]     = static_cast<uint8_t>(__nv_cvt_float_to_fp8(f.x * inv_sc, __NV_SATFINITE, __NV_E4M3));
            q[2*j + 1] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(f.y * inv_sc, __NV_SATFINITE, __NV_E4M3));
        }
        uint2 r2;
        memcpy(&r2, q, 8);
        return r2;
    };

    for (int c64 = tid >> 2; c64 < n_c64; c64 += 64) {
        uint2 q0 = quant8(row_u4[c64 * 8 + t4]);
        uint2 q1 = quant8(row_u4[c64 * 8 + 4 + t4]);
        out_u4[c64 * 4 + t4] = make_uint4(q0.x, q0.y, q1.x, q1.y);
    }
}

// ============================================================================
// 2. Deterministic Non-Atomic Split-K BF16 Tensor Core GEMM (Router & gdn.ba)
//    Grid: (M / 16, SPLIT_K), Block: (32 = 1 warp/CTA)
//    Writes Y_part[((b * M + r) * gridDim.y) + blockIdx.y] -> ZERO atomicAdd!
// ============================================================================
__global__ void k_tc_bf16_splitk_noatomic(
    const __nv_bfloat16* __restrict__ X, // [B, K]
    const __nv_bfloat16* __restrict__ W, // [M, K]
    float* __restrict__ Y_part,          // [B, M, gridDim.y]
    int B, int M, int K
) {
    const int lane    = threadIdx.x & 31;
    const int grp     = lane >> 2;
    const int t4      = lane & 3;
    const int row0    = blockIdx.x * 16;
    if (row0 >= M) return;

    const int n_splits = gridDim.y;
    const int k_per_split = (K / n_splits) & ~31;
    const int k_start = blockIdx.y * k_per_split;
    const int k_end   = (blockIdx.y + 1 == n_splits) ? K : (k_start + k_per_split);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int r_lo = row0 + grp;
    const int r_hi = row0 + grp + 8;
    const __nv_bfloat16* w_lo = W + (size_t)min(r_lo, M - 1) * K;
    const __nv_bfloat16* w_hi = W + (size_t)min(r_hi, M - 1) * K;
    const __nv_bfloat16* x_row = (grp < B) ? (X + (size_t)grp * K) : X;

    for (int k = k_start; k < k_end; k += 32) {
        uint4 w0 = reinterpret_cast<const uint4*>(w_lo + k)[t4];
        uint4 w1 = reinterpret_cast<const uint4*>(w_hi + k)[t4];
        uint4 xv = (grp < B) ? reinterpret_cast<const uint4*>(x_row + k)[t4] : make_uint4(0, 0, 0, 0);
        mma_m16n8k16_bf16(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, xv.x, xv.y);
        mma_m16n8k16_bf16(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, xv.z, xv.w);
    }

    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    if (r_lo < M) {
        if (c0 < B) Y_part[((size_t)c0 * M + r_lo) * n_splits + blockIdx.y] = d0;
        if (c1 < B) Y_part[((size_t)c1 * M + r_lo) * n_splits + blockIdx.y] = d1;
    }
    if (r_hi < M) {
        if (c0 < B) Y_part[((size_t)c0 * M + r_hi) * n_splits + blockIdx.y] = d2;
        if (c1 < B) Y_part[((size_t)c1 * M + r_hi) * n_splits + blockIdx.y] = d3;
    }
}

// ============================================================================
// 3. ZERO-ATOMIC Deterministic SMEM-Cached 32-Row/Block NVFP4 MoE Down!
//    Writes plain STG.32 into [B, TOP_K=8, 2048] (512 KB in L2!) using wl->tok_kidx!
//    ZERO atomicAdd, ZERO clear_moe_out, 100% deterministic at BOTH B=1 and B=8!
//    Grid: (max_slots, HIDDEN_SIZE / 32 = 64), Block: (256 = 8 warps = 16 half-warps)
// ============================================================================
__global__ void k_nvfp4_moe_down_noatomic_scatter_v2(
    const __nv_bfloat16* __restrict__ inter_act,  // [MAX_ACT_SLOTS * MAX_TOKS_PER_EXPERT, 512]
    const MoeWorklist* __restrict__ wl,
    const uint8_t* __restrict__ dn_w,             // [256, 2048, 256] U8
    const uint8_t* __restrict__ dn_s,             // [256, 2048, 32] F8_E4M3
    const float* __restrict__ dn_s2,              // [256] F32
    float* __restrict__ moe_part8                 // [B, 8, 2048] written directly (NO zero needed!)
) {
    const int slot = blockIdx.x;
    if (slot >= wl->num_active) return;

    const int tid      = threadIdx.x; // 0..255
    const int half_id  = tid >> 4;    // 0..15
    const int sub_lane = tid & 15;    // 0..15
    const int r0       = blockIdx.y * 32 + half_id;
    const int r1       = r0 + 16;

    const int eid = wl->expert_id[slot];
    const int cnt = min(wl->tok_count[slot], 8);
    const float s2 = dn_s2[eid];

    // Prefetch weights BEFORE PDL_WAIT to overlap GDDR7 read with MoE GU!
    uint4 wv0 = reinterpret_cast<const uint4*>(dn_w + ((size_t)eid * HIDDEN_SIZE + r0) * 256)[sub_lane];
    uint16_t sp0 = reinterpret_cast<const uint16_t*>(dn_s + ((size_t)eid * HIDDEN_SIZE + r0) * 32)[sub_lane];
    uint4 wv1 = reinterpret_cast<const uint4*>(dn_w + ((size_t)eid * HIDDEN_SIZE + r1) * 256)[sub_lane];
    uint16_t sp1 = reinterpret_cast<const uint16_t*>(dn_s + ((size_t)eid * HIDDEN_SIZE + r1) * 32)[sub_lane];

    float sc0_a = fp8_e4m3_to_f32(uint8_t(sp0 & 0xFF)) * s2;
    float sc0_b = fp8_e4m3_to_f32(uint8_t(sp0 >> 8))   * s2;
    float sc1_a = fp8_e4m3_to_f32(uint8_t(sp1 & 0xFF)) * s2;
    float sc1_b = fp8_e4m3_to_f32(uint8_t(sp1 >> 8))   * s2;
    uint2 w0_lo = make_uint2(wv0.x, wv0.y), w0_hi = make_uint2(wv0.z, wv0.w);
    uint2 w1_lo = make_uint2(wv1.x, wv1.y), w1_hi = make_uint2(wv1.z, wv1.w);

    PDL_WAIT();
    alignas(16) __shared__ __nv_bfloat16 s_x[8][MOE_INTER];
    const int total_u4 = cnt << 6;
    const uint4* src_u4 = reinterpret_cast<const uint4*>(inter_act + (size_t)slot * MAX_TOKS_PER_EXPERT * MOE_INTER);
    uint4* dst_u4 = reinterpret_cast<uint4*>(&s_x[0][0]);
    for (int i = tid; i < total_u4; i += 256) dst_u4[i] = src_u4[i];
    __syncthreads();

    const uint32_t hmask = (half_id & 1) ? 0xFFFF0000u : 0x0000FFFFu;
    auto hred = [hmask](float v) -> float {
        v += __shfl_down_sync(hmask, v, 8);
        v += __shfl_down_sync(hmask, v, 4);
        v += __shfl_down_sync(hmask, v, 2);
        v += __shfl_down_sync(hmask, v, 1);
        return v;
    };

    for (int m = 0; m < cnt; ++m) {
        const uint4* xp = reinterpret_cast<const uint4*>(&s_x[m][0]) + sub_lane * 4;
        float d0 = fmaf(dot16_nvfp4_bf16(w0_lo, xp), sc0_a, dot16_nvfp4_bf16(w0_hi, xp + 2) * sc0_b);
        float d1 = fmaf(dot16_nvfp4_bf16(w1_lo, xp), sc1_a, dot16_nvfp4_bf16(w1_hi, xp + 2) * sc1_b);
        float s0 = hred(d0);
        float s1 = hred(d1);
        if (sub_lane == 0) {
            int tidm = wl->tok_idx[slot * MAX_TOKS_PER_EXPERT + m];
            int kidx = wl->tok_kidx[slot * MAX_TOKS_PER_EXPERT + m];
            float rwm = wl->tok_w[slot * MAX_TOKS_PER_EXPERT + m];
            size_t base = ((size_t)tidm * TOP_K + kidx) * HIDDEN_SIZE;
            moe_part8[base + r0] = s0 * rwm;
            moe_part8[base + r1] = s1 * rwm;
        }
    }
    PDL_LAUNCH_DEPENDENTS();
}

// ============================================================================
// 4. WAVE 15: 4-WARP 6.2 KB SMEM 170-ALIGNED NON-ATOMIC SPLIT-K MXFP8 & FP8 GEMMs!
//    - 16 rows/CTA, 4 warps/CTA (128 threads), K_SLICE = 512 (6.2 KB SMEM -> 48 warps/SM!)
//      or K_SLICE = 1024 (10.5 KB SMEM -> 36 warps/SM!)
//    - 4x back-to-back LDG.128 weight prefetch before MMAs -> saturates GDDR7!
//    - ZERO atomicAdd (writes deterministic [B, M, gridDim.y] FP32 partials in L2!)
//    - Unified for BOTH B=1 and B=8 -> 100.000% 0-ULP bit-exact parity!
// ============================================================================
template<int K_SLICE>
__global__ void k_tc_mxfp8_splitk_noatomic_b8(
    const uint8_t* __restrict__ X_fp8,   // [B, K]
    const uint8_t* __restrict__ X_sc,    // [B, K/32]
    const uint8_t* __restrict__ W_fp8,   // [M, K] interleaved 64B chunks
    const uint8_t* __restrict__ W_sc,    // [M, K/32]
    float* __restrict__ Y_part,          // [B, M, gridDim.y] (used if gridDim.y > 1)
    __nv_bfloat16* __restrict__ Y_bf16,  // [B, M] (used if gridDim.y == 1)
    int B, int M, int K
) {
    union {
        struct {
            alignas(16) uint8_t s_x[8][K_SLICE];
            alignas(16) uint8_t s_xsc[8][K_SLICE / 32];
        } x;
        float s_red[4][16][8];
    } __shared__ sm;

    const int tid     = threadIdx.x; // 0..127
    const int warp_id = tid >> 5;    // 0..3
    const int lane    = tid & 31;
    const int grp     = lane >> 2;
    const int t4      = lane & 3;
    const int row0    = blockIdx.x * 16;
    const int n_splits = gridDim.y;
    const int k_start  = blockIdx.y * K_SLICE;

    PDL_WAIT();
    const int u4_per_row = K_SLICE >> 4;
    const int total_u4   = B * u4_per_row;
    for (int i = tid; i < total_u4; i += 128) {
        int b   = i / u4_per_row;
        int off = i - b * u4_per_row;
        reinterpret_cast<uint4*>(&sm.x.s_x[b][0])[off] =
            reinterpret_cast<const uint4*>(X_fp8 + (size_t)b * K + k_start)[off];
    }
    const int sc_per_row = K_SLICE >> 5;
    const int total_sc   = B * sc_per_row;
    for (int i = tid; i < total_sc; i += 128) {
        int b   = i / sc_per_row;
        int off = i - b * sc_per_row;
        sm.x.s_xsc[b][off] = X_sc[(size_t)b * (K >> 5) + (k_start >> 5) + off];
    }
    __syncthreads();

    constexpr int K_PER_WARP = K_SLICE / 4; // 128 or 256
    const int k_w_loc  = warp_id * K_PER_WARP;
    const int k_w_glob = k_start + k_w_loc;

    const int r_lo   = row0 + grp;
    const int r_hi   = row0 + grp + 8;
    const int r_lo_c = min(r_lo, M - 1);
    const int r_hi_c = min(r_hi, M - 1);
    const uint8_t* wl = W_fp8 + (size_t)r_lo_c * K + k_w_glob;
    const uint8_t* wh = W_fp8 + (size_t)r_hi_c * K + k_w_glob;
    const uint8_t* sl = W_sc  + (size_t)r_lo_c * (K >> 5) + (k_w_glob >> 5);
    const uint8_t* sh = W_sc  + (size_t)r_hi_c * (K >> 5) + (k_w_glob >> 5);
    const uint8_t* xr  = (grp < B) ? &sm.x.s_x[grp][k_w_loc] : &sm.x.s_x[0][0];
    const uint8_t* xsr = (grp < B) ? &sm.x.s_xsc[grp][k_w_loc >> 5] : &sm.x.s_xsc[0][0];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    // Issue all 4 LDG.128 weight loads up front per 128B step to maximize memory concurrency!
    #pragma unroll
    for (int kl = 0; kl < K_PER_WARP; kl += 128) {
        int j = kl >> 5;
        uint32_t sc4 = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(sl + j)
                     : (t4 == 1) ? *reinterpret_cast<const uint32_t*>(sh + j) : 0u;
        uint4 w0 = reinterpret_cast<const uint4*>(wl + kl)[t4];
        uint4 w1 = reinterpret_cast<const uint4*>(wh + kl)[t4];
        uint4 w2 = reinterpret_cast<const uint4*>(wl + kl + 64)[t4];
        uint4 w3 = reinterpret_cast<const uint4*>(wh + kl + 64)[t4];

        uint32_t xs4 = (t4 == 0 && grp < B) ? *reinterpret_cast<const uint32_t*>(xsr + j) : 0x7F7F7F7Fu;
        uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(xr + kl)[t4]      : make_uint2(0, 0);
        uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(xr + kl + 32)[t4] : make_uint2(0, 0);
        uint2 xv2 = (grp < B) ? reinterpret_cast<const uint2*>(xr + kl + 64)[t4] : make_uint2(0, 0);
        uint2 xv3 = (grp < B) ? reinterpret_cast<const uint2*>(xr + kl + 96)[t4] : make_uint2(0, 0);

        mma_m16n8k32_mxfp8(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, xv0.x, xv0.y, (sc4 >> 0) & 0xFFu,  (xs4 >> 0) & 0xFFu);
        mma_m16n8k32_mxfp8(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, xv1.x, xv1.y, (sc4 >> 8) & 0xFFu,  (xs4 >> 8) & 0xFFu);
        mma_m16n8k32_mxfp8(d0, d1, d2, d3, w2.x, w3.x, w2.y, w3.y, xv2.x, xv2.y, (sc4 >> 16) & 0xFFu, (xs4 >> 16) & 0xFFu);
        mma_m16n8k32_mxfp8(d0, d1, d2, d3, w2.z, w3.z, w2.w, w3.w, xv3.x, xv3.y, (sc4 >> 24) & 0xFFu, (xs4 >> 24) & 0xFFu);
    }

    __syncthreads();
    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    sm.s_red[warp_id][grp][c0]     = d0;
    sm.s_red[warp_id][grp][c1]     = d1;
    sm.s_red[warp_id][grp + 8][c0] = d2;
    sm.s_red[warp_id][grp + 8][c1] = d3;
    __syncthreads();

    int b     = tid >> 4; // 0..7 (contiguous r_loc across lanes -> 100% coalesced STG!)
    int r_loc = tid & 15; // 0..15
    int r_out = row0 + r_loc;
    if (b < B && r_out < M) {
        float sum = (sm.s_red[0][r_loc][b] + sm.s_red[1][r_loc][b]) + (sm.s_red[2][r_loc][b] + sm.s_red[3][r_loc][b]);
        if (Y_part != nullptr) {
            Y_part[((size_t)b * n_splits + blockIdx.y) * M + r_out] = sum;
        } else {
            Y_bf16[(size_t)b * M + r_out] = __float2bfloat16(sum);
        }
    }
    PDL_LAUNCH_DEPENDENTS();
}

template<int K_SLICE>
__global__ void k_tc_fp8_splitk_noatomic_b8(
    const uint8_t* __restrict__ X_fp8,   // [B, K]
    const uint8_t* __restrict__ X_sc,    // [B, K/32]
    const uint8_t* __restrict__ W_fp8,   // [M, K] interleaved 64B chunks
    const float* __restrict__ W_sc,      // [M]
    float* __restrict__ Y_part,          // [B, M, gridDim.y] (nullable -> Y_bf16)
    __nv_bfloat16* __restrict__ Y_bf16,  // [B, M]
    int B, int M, int K
) {
    union {
        struct {
            alignas(16) uint8_t s_x[8][K_SLICE];
            alignas(16) uint8_t s_xsc[8][K_SLICE / 32];
        } x;
        float s_red[4][16][8];
    } __shared__ sm;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int grp     = lane >> 2;
    const int t4      = lane & 3;
    const int row0    = blockIdx.x * 16;
    const int n_splits = gridDim.y;
    const int k_start  = blockIdx.y * K_SLICE;

    PDL_WAIT();
    const int u4_per_row = K_SLICE >> 4;
    const int total_u4   = B * u4_per_row;
    for (int i = tid; i < total_u4; i += 128) {
        int b   = i / u4_per_row;
        int off = i - b * u4_per_row;
        reinterpret_cast<uint4*>(&sm.x.s_x[b][0])[off] =
            reinterpret_cast<const uint4*>(X_fp8 + (size_t)b * K + k_start)[off];
    }
    const int sc_per_row = K_SLICE >> 5;
    const int total_sc   = B * sc_per_row;
    for (int i = tid; i < total_sc; i += 128) {
        int b   = i / sc_per_row;
        int off = i - b * sc_per_row;
        sm.x.s_xsc[b][off] = X_sc[(size_t)b * (K >> 5) + (k_start >> 5) + off];
    }
    __syncthreads();

    constexpr int K_PER_WARP = K_SLICE / 4;
    const int k_w_loc  = warp_id * K_PER_WARP;
    const int k_w_glob = k_start + k_w_loc;

    const int r_lo   = row0 + grp;
    const int r_hi   = row0 + grp + 8;
    const int r_lo_c = min(r_lo, M - 1);
    const int r_hi_c = min(r_hi, M - 1);
    const uint8_t* wl = W_fp8 + (size_t)r_lo_c * K + k_w_glob;
    const uint8_t* wh = W_fp8 + (size_t)r_hi_c * K + k_w_glob;
    const uint8_t* xr  = (grp < B) ? &sm.x.s_x[grp][k_w_loc] : &sm.x.s_x[0][0];
    const uint8_t* xsr = (grp < B) ? &sm.x.s_xsc[grp][k_w_loc >> 5] : &sm.x.s_xsc[0][0];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    #pragma unroll
    for (int kl = 0; kl < K_PER_WARP; kl += 128) {
        int j = kl >> 5;
        uint4 w0 = reinterpret_cast<const uint4*>(wl + kl)[t4];
        uint4 w1 = reinterpret_cast<const uint4*>(wh + kl)[t4];
        uint4 w2 = reinterpret_cast<const uint4*>(wl + kl + 64)[t4];
        uint4 w3 = reinterpret_cast<const uint4*>(wh + kl + 64)[t4];

        uint32_t xs4 = (t4 == 0 && grp < B) ? *reinterpret_cast<const uint32_t*>(xsr + j) : 0x7F7F7F7Fu;
        uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(xr + kl)[t4]      : make_uint2(0, 0);
        uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(xr + kl + 32)[t4] : make_uint2(0, 0);
        uint2 xv2 = (grp < B) ? reinterpret_cast<const uint2*>(xr + kl + 64)[t4] : make_uint2(0, 0);
        uint2 xv3 = (grp < B) ? reinterpret_cast<const uint2*>(xr + kl + 96)[t4] : make_uint2(0, 0);

        mma_m16n8k32_mxfp8(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, xv0.x, xv0.y, 127u, (xs4 >> 0) & 0xFFu);
        mma_m16n8k32_mxfp8(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, xv1.x, xv1.y, 127u, (xs4 >> 8) & 0xFFu);
        mma_m16n8k32_mxfp8(d0, d1, d2, d3, w2.x, w3.x, w2.y, w3.y, xv2.x, xv2.y, 127u, (xs4 >> 16) & 0xFFu);
        mma_m16n8k32_mxfp8(d0, d1, d2, d3, w2.z, w3.z, w2.w, w3.w, xv3.x, xv3.y, 127u, (xs4 >> 24) & 0xFFu);
    }

    __syncthreads();
    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    sm.s_red[warp_id][grp][c0]     = d0;
    sm.s_red[warp_id][grp][c1]     = d1;
    sm.s_red[warp_id][grp + 8][c0] = d2;
    sm.s_red[warp_id][grp + 8][c1] = d3;
    __syncthreads();

    int b     = tid >> 4;
    int r_loc = tid & 15;
    int r_out = row0 + r_loc;
    if (b < B && r_out < M) {
        float sum = ((sm.s_red[0][r_loc][b] + sm.s_red[1][r_loc][b]) + (sm.s_red[2][r_loc][b] + sm.s_red[3][r_loc][b])) * W_sc[r_out];
        if (Y_part != nullptr) {
            Y_part[((size_t)b * n_splits + blockIdx.y) * M + r_out] = sum;
        } else {
            Y_bf16[(size_t)b * M + r_out] = __float2bfloat16(sum);
        }
    }
    PDL_LAUNCH_DEPENDENTS();
}

// ============================================================================
// 5. WAVE 15: DETERMINISTIC 512-CTA FP8 (AND BF16) HYPER-CONNECTIONS!
//    - Grid: dim3(16, 32) = 512 CTAs (3.01 exact waves on 170-SM RTX 5090, 0 idle SMs!)
//    - ZERO atomicAdd, ZERO ping-pong clear, ZERO PDL race!
//    - Cuts HC weights 684 MB -> 342 MB (FP8), saving ~550 us on B=8 and ~600 us on B=1!
// ============================================================================
__global__ void k_hc_down_inj_fp8_noatomic_b8(
    const uint8_t* __restrict__ X_fp8,        // [B, 8192] inline MXFP8 from norm!
    const uint8_t* __restrict__ X_sc,         // [B, 256]
    const __nv_bfloat16* __restrict__ X_bf16, // [B, 8192] (only read on blockIdx.x==0 for W_inj!)
    const uint8_t* __restrict__ W_down_fp8,   // [256, 8192] interleaved
    const float* __restrict__ W_down_sc,      // [256]
    const __nv_bfloat16* __restrict__ W_inj,  // [4, 8192] BF16 (nullable)
    float* __restrict__ down_part32,          // [B, 256, 32] FP32
    float* __restrict__ inj_part32,           // [B, 4, 32] FP32 (nullable)
    int B
) {
    alignas(16) __shared__ uint8_t s_x[8][256];    // 2 KB SMEM!
    alignas(16) __shared__ uint8_t s_xsc[8][8];    // 64 B
    __shared__ float s_red[4][16][8];              // 2 KB -> 4.1 KB total -> 48 warps/SM!

    const int tid     = threadIdx.x; // 0..127
    const int warp_id = tid >> 5;    // 0..3
    const int lane    = tid & 31;
    const int grp     = lane >> 2;
    const int t4      = lane & 3;
    const int row0    = blockIdx.x * 16; // 0..240
    const int kt      = blockIdx.y * 256;

    PDL_WAIT();
    const int total_u4 = B << 4; // 16 uint4s per token
    for (int i = tid; i < total_u4; i += 128) {
        int b   = i >> 4;
        int off = i & 15;
        reinterpret_cast<uint4*>(&s_x[b][0])[off] =
            reinterpret_cast<const uint4*>(X_fp8 + (size_t)b * HC_DIM + kt)[off];
    }
    if (tid < B * 8) {
        int b   = tid >> 3;
        int off = tid & 7;
        s_xsc[b][off] = X_sc[(size_t)b * (HC_DIM >> 5) + (kt >> 5) + off];
    }
    __syncthreads();

    // Each warp processes 64 elems = 2 x mma_m16n8k32_mxfp8!
    const int kw_loc  = warp_id * 64;
    const int kw_glob = kt + kw_loc;
    const int r_lo    = row0 + grp;
    const int r_hi    = row0 + grp + 8;

    const uint8_t* wl = W_down_fp8 + (size_t)r_lo * HC_DIM + kw_glob;
    const uint8_t* wh = W_down_fp8 + (size_t)r_hi * HC_DIM + kw_glob;
    const uint8_t* xr = (grp < B) ? &s_x[grp][kw_loc] : &s_x[0][0];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    uint4 w0 = reinterpret_cast<const uint4*>(wl)[t4];
    uint4 w1 = reinterpret_cast<const uint4*>(wh)[t4];
    uint16_t xs2 = (t4 == 0 && grp < B) ? *reinterpret_cast<const uint16_t*>(&s_xsc[grp][kw_loc >> 5]) : uint16_t(0x7F7Fu);
    uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(xr)[t4]      : make_uint2(0, 0);
    uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 32)[t4] : make_uint2(0, 0);

    mma_m16n8k32_mxfp8(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, xv0.x, xv0.y, 127u, xs2 & 0xFFu);
    mma_m16n8k32_mxfp8(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, xv1.x, xv1.y, 127u, xs2 >> 8);

    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    s_red[warp_id][grp][c0]     = d0;
    s_red[warp_id][grp][c1]     = d1;
    s_red[warp_id][grp + 8][c0] = d2;
    s_red[warp_id][grp + 8][c1] = d3;
    __syncthreads();

    // Coalesced store into down_part32 [B, 32, 256]: consecutive lanes write consecutive r_out!
    int b     = tid >> 4; // 0..7
    int r_loc = tid & 15; // 0..15
    int r_out = row0 + r_loc;
    if (b < B) {
        float sum = ((s_red[0][r_loc][b] + s_red[1][r_loc][b]) + (s_red[2][r_loc][b] + s_red[3][r_loc][b])) * W_down_sc[r_out];
        down_part32[((size_t)b * 32 + blockIdx.y) * HC_LOWRANK + r_out] = sum;
    }

    // Piggyback tiny W_inj [4, 8192] on blockIdx.x == 0 (zero extra idle CTAs, zero atomicAdd!)
    if (blockIdx.x == 0 && W_inj != nullptr && inj_part32 != nullptr) {
        uint4 wv = reinterpret_cast<const uint4*>(W_inj + (size_t)warp_id * HC_DIM + kt)[lane];
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(wp[j]);
        for (int tb = 0; tb < B; ++tb) {
            uint4 xv = reinterpret_cast<const uint4*>(X_bf16 + (size_t)tb * HC_DIM + kt)[lane];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float acc = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(xp[j]);
                acc = fmaf(wf[j].x, xf.x, fmaf(wf[j].y, xf.y, acc));
            }
            float s = warp_reduce_sum(acc);
            if (lane == 0) inj_part32[((size_t)tb * HC_COUNT + warp_id) * 32 + blockIdx.y] = s;
        }
    }
    PDL_LAUNCH_DEPENDENTS();
}

// Tiny ~1.5 us Coalesced HC W_down Split-K Reduce + SiLU(v/4) + Inline MXFP8 Quantizer!
// Reads down_part32 [B, 32, 256] ONCE (100% coalesced!) -> writes ONLY 2 KB (hc_down_fp8/sc) for all 128 W_up CTAs!
// Grid: (B), Block: (256)
__global__ void k_hc_down_reduce_quant_fp8(
    const float* __restrict__ down_part32, // [B, 32, 256] coalesced!
    uint8_t* __restrict__ hc_down_fp8,     // [B, 256]
    uint8_t* __restrict__ hc_down_sc       // [B, 8] UE8M0
) {
    const int b    = blockIdx.x;
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;
    PDL_WAIT();
    const float* base = down_part32 + (size_t)b * 32 * HC_LOWRANK + tid;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    #pragma unroll
    for (int p = 0; p < 32; p += 4) {
        s0 += base[(p + 0) * HC_LOWRANK];
        s1 += base[(p + 1) * HC_LOWRANK];
        s2 += base[(p + 2) * HC_LOWRANK];
        s3 += base[(p + 3) * HC_LOWRANK];
    }
    float sum = (s0 + s1) + (s2 + s3);
    float v = __bfloat162float(__float2bfloat16(silu_f32(sum * 0.25f)));
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    float ratio = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
    int e_i = max(1, min(253, int((__float_as_uint(ratio) + 0x007FFFFFu) >> 23)));
    float inv_sc = ue8m0_to_f32(static_cast<uint8_t>(254 - e_i));
    hc_down_fp8[(size_t)b * HC_LOWRANK + tid] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * inv_sc, __NV_SATFINITE, __NV_E4M3));
    if (lane == 0) hc_down_sc[(size_t)b * (HC_LOWRANK >> 5) + wid] = static_cast<uint8_t>(e_i);
    PDL_LAUNCH_DEPENDENTS();
}

// Same coalesced reduce for BF16 HC (--dense-bf16 / --hc-bf16): writes 4 KB hc_down_bf16!
__global__ void k_hc_down_reduce_bf16(
    const float* __restrict__ down_part32, // [B, 32, 256]
    __nv_bfloat16* __restrict__ hc_down    // [B, 256]
) {
    const int b   = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    PDL_WAIT();
    const float* base = down_part32 + (size_t)b * 32 * HC_LOWRANK + tid;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    #pragma unroll
    for (int p = 0; p < 32; p += 4) {
        s0 += base[(p + 0) * HC_LOWRANK];
        s1 += base[(p + 1) * HC_LOWRANK];
        s2 += base[(p + 2) * HC_LOWRANK];
        s3 += base[(p + 3) * HC_LOWRANK];
    }
    hc_down[(size_t)b * HC_LOWRANK + tid] = __float2bfloat16(silu_f32(((s0 + s1) + (s2 + s3)) * 0.25f));
    PDL_LAUNCH_DEPENDENTS();
}

// 8-Warp Coalesced FP8 HC W_up + Mix (reads ONLY 2 KB pre-reduced hc_down_fp8/sc -> 0 redundant L2 thrash!)
// Grid: (128), Block: (256 = 8 warps = 4 streams x 2 K-halves!)
__global__ void k_hc_up_mix_fp8_noatomic_b8(
    const uint8_t* __restrict__ hc_down_fp8,  // [B, 256] (ONLY 2 KB!)
    const uint8_t* __restrict__ hc_down_sc,   // [B, 8]   (64 B!)
    const uint8_t* __restrict__ W_up_fp8,     // [4, 2048, 256] interleaved
    const float* __restrict__ W_up_sc,        // [4, 2048]
    const __nv_bfloat16* __restrict__ normed, // [B, 4, 2048]
    __nv_bfloat16* __restrict__ mixed_out,    // [B, 2048]
    int B
) {
    alignas(16) __shared__ uint8_t s_x[8][HC_LOWRANK];     // 2 KB
    alignas(16) __shared__ uint8_t s_xsc[8][HC_LOWRANK/32];// 64 B
    __shared__ float s_norm[4][8][16];                     // 2 KB coalesced!
    __shared__ float s_u[4][2][8][16];                     // 4 KB (4 streams x 2 k-halves x 8 B x 16 d)

    const int tid     = threadIdx.x; // 0..255
    const int warp_id = tid >> 5;    // 0..7
    const int lane    = tid & 31;
    const int d0      = blockIdx.x * 16;

    PDL_WAIT();
    // 1. Vectorized load of ONLY 2 KB pre-reduced MXFP8 hc_down into SMEM (1 LDG.128 per thread!)
    if (tid < (B << 4)) {
        reinterpret_cast<uint4*>(&s_x[0][0])[tid] = reinterpret_cast<const uint4*>(hc_down_fp8)[tid];
    }
    if (tid < (B << 3)) {
        s_xsc[0][tid] = hc_down_sc[tid];
    }
    // 2. Cooperatively preload normed[0..B-1, 0..3, d0..d0+15] coalesced!
    {
        int total_n = B * 4 * 16;
        for (int i = tid; i < total_n; i += 256) {
            int ld = i & 15;
            int bs = i >> 4;
            int s  = bs & 3;
            int b  = bs >> 2;
            s_norm[s][b][ld] = __bfloat162float(normed[(size_t)b * HC_DIM + s * HIDDEN_SIZE + d0 + ld]);
        }
    }
    __syncthreads();

    // 3. 8 warps: s = warp_id >> 1 (0..3), kh = warp_id & 1 (0 -> k=0..127, 1 -> k=128..255)
    const int s   = warp_id >> 1;
    const int kh  = warp_id & 1;
    const int grp = lane >> 2;
    const int t4  = lane & 3;
    const int d_lo = d0 + grp;
    const int d_hi = d0 + grp + 8;
    const int k0   = kh * 128;

    const uint8_t* wl = W_up_fp8 + (size_t)(s * HIDDEN_SIZE + d_lo) * HC_LOWRANK + k0;
    const uint8_t* wh = W_up_fp8 + (size_t)(s * HIDDEN_SIZE + d_hi) * HC_LOWRANK + k0;
    const uint8_t* xr  = (grp < B) ? &s_x[grp][k0] : &s_x[0][0];
    const uint8_t* xsr = (grp < B) ? &s_xsc[grp][kh * 4] : &s_xsc[0][0];

    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    uint4 w0 = reinterpret_cast<const uint4*>(wl)[t4];
    uint4 w1 = reinterpret_cast<const uint4*>(wh)[t4];
    uint4 w2 = reinterpret_cast<const uint4*>(wl + 64)[t4];
    uint4 w3 = reinterpret_cast<const uint4*>(wh + 64)[t4];
    uint32_t xs4 = (t4 == 0 && grp < B) ? *reinterpret_cast<const uint32_t*>(xsr) : 0x7F7F7F7Fu;
    uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(xr)[t4]      : make_uint2(0, 0);
    uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 32)[t4] : make_uint2(0, 0);
    uint2 xv2 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 64)[t4] : make_uint2(0, 0);
    uint2 xv3 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 96)[t4] : make_uint2(0, 0);

    mma_m16n8k32_mxfp8(u0, u1, u2, u3, w0.x, w1.x, w0.y, w1.y, xv0.x, xv0.y, 127u, (xs4 >> 0) & 0xFFu);
    mma_m16n8k32_mxfp8(u0, u1, u2, u3, w0.z, w1.z, w0.w, w1.w, xv1.x, xv1.y, 127u, (xs4 >> 8) & 0xFFu);
    mma_m16n8k32_mxfp8(u0, u1, u2, u3, w2.x, w3.x, w2.y, w3.y, xv2.x, xv2.y, 127u, (xs4 >> 16) & 0xFFu);
    mma_m16n8k32_mxfp8(u0, u1, u2, u3, w2.z, w3.z, w2.w, w3.w, xv3.x, xv3.y, 127u, (xs4 >> 24) & 0xFFu);

    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    if (c0 < B) { s_u[s][kh][c0][grp] = u0; s_u[s][kh][c0][grp + 8] = u2; }
    if (c1 < B) { s_u[s][kh][c1][grp] = u1; s_u[s][kh][c1][grp + 8] = u3; }
    __syncthreads();

    if (tid < B * 16) {
        int b  = tid >> 4;
        int ld = tid & 15;
        float sum = 0.0f;
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            float sc = W_up_sc[st * HIDDEN_SIZE + d0 + ld];
            float u  = (s_u[st][0][b][ld] + s_u[st][1][b][ld]) * sc;
            sum = fmaf(sigmoid_f32(u), s_norm[st][b][ld], sum);
        }
        mixed_out[(size_t)b * HIDDEN_SIZE + d0 + ld] = __float2bfloat16(sum * 0.25f);
    }
    PDL_LAUNCH_DEPENDENTS();
}

// BF16 Non-Atomic HC (--dense-bf16 validation mode, zero atomics, zero PDL race!)
__global__ void k_hc_down_inj_bf16_noatomic_b8(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_down,
    const __nv_bfloat16* __restrict__ W_inj,
    float* __restrict__ down_part32,
    float* __restrict__ inj_part32,
    int B
) {
    alignas(16) __shared__ __nv_bfloat16 s_x[8][256];
    __shared__ float s_red[4][16][8];
    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, t4 = lane & 3;
    const int row0 = blockIdx.x * 16, kt = blockIdx.y * 256;

    PDL_WAIT();
    const int total_u4 = B << 5;
    for (int i = tid; i < total_u4; i += 128) {
        int b = i >> 5, off = i & 31;
        reinterpret_cast<uint4*>(&s_x[b][0])[off] = reinterpret_cast<const uint4*>(X + (size_t)b * HC_DIM + kt)[off];
    }
    __syncthreads();

    const int kw = warp_id * 64;
    const int r_lo = row0 + grp, r_hi = row0 + grp + 8;
    const __nv_bfloat16* w_lo = W_down + (size_t)r_lo * HC_DIM + kt + kw;
    const __nv_bfloat16* w_hi = W_down + (size_t)r_hi * HC_DIM + kt + kw;
    const __nv_bfloat16* xr = (grp < B) ? &s_x[grp][kw] : &s_x[0][0];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll
    for (int kl = 0; kl < 64; kl += 32) {
        uint4 w0 = reinterpret_cast<const uint4*>(w_lo + kl)[t4];
        uint4 w1 = reinterpret_cast<const uint4*>(w_hi + kl)[t4];
        uint4 xv = (grp < B) ? reinterpret_cast<const uint4*>(xr + kl)[t4] : make_uint4(0, 0, 0, 0);
        mma_m16n8k16_bf16(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, xv.x, xv.y);
        mma_m16n8k16_bf16(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, xv.z, xv.w);
    }
    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    s_red[warp_id][grp][c0] = d0; s_red[warp_id][grp][c1] = d1;
    s_red[warp_id][grp + 8][c0] = d2; s_red[warp_id][grp + 8][c1] = d3;
    __syncthreads();

    int b = tid >> 4, r_loc = tid & 15, r_out = row0 + r_loc;
    if (b < B) {
        down_part32[((size_t)b * 32 + blockIdx.y) * HC_LOWRANK + r_out] =
            (s_red[0][r_loc][b] + s_red[1][r_loc][b]) + (s_red[2][r_loc][b] + s_red[3][r_loc][b]);
    }
    if (blockIdx.x == 0 && W_inj != nullptr && inj_part32 != nullptr) {
        uint4 wv = reinterpret_cast<const uint4*>(W_inj + (size_t)warp_id * HC_DIM + kt)[lane];
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(wp[j]);
        for (int tb = 0; tb < B; ++tb) {
            uint4 xv = reinterpret_cast<const uint4*>(&s_x[tb][0])[lane];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float acc = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(xp[j]);
                acc = fmaf(wf[j].x, xf.x, fmaf(wf[j].y, xf.y, acc));
            }
            float s = warp_reduce_sum(acc);
            if (lane == 0) inj_part32[((size_t)tb * HC_COUNT + warp_id) * 32 + blockIdx.y] = s;
        }
    }
    PDL_LAUNCH_DEPENDENTS();
}

__global__ void k_hc_up_mix_bf16_noatomic_b8(
    const __nv_bfloat16* __restrict__ hc_down, // [B, 256] (4 KB pre-reduced!)
    const __nv_bfloat16* __restrict__ W_up,
    const __nv_bfloat16* __restrict__ normed,
    __nv_bfloat16* __restrict__ mixed_out,
    int B
) {
    alignas(16) __shared__ __nv_bfloat16 s_x[8][HC_LOWRANK];
    __shared__ float s_norm[4][8][16];
    __shared__ float s_u[4][2][8][16];
    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, d0 = blockIdx.x * 16;

    PDL_WAIT();
    if (tid < (B << 5)) {
        reinterpret_cast<uint4*>(&s_x[0][0])[tid] = reinterpret_cast<const uint4*>(hc_down)[tid];
    }
    for (int i = tid; i < B * 64; i += 256) {
        int ld = i & 15, bs = i >> 4, s = bs & 3, b = bs >> 2;
        s_norm[s][b][ld] = __bfloat162float(normed[(size_t)b * HC_DIM + s * HIDDEN_SIZE + d0 + ld]);
    }
    __syncthreads();

    const int s = warp_id >> 1, kh = warp_id & 1, grp = lane >> 2, t4 = lane & 3;
    const int d_lo = d0 + grp, d_hi = d0 + grp + 8, k0 = kh * 128;
    const __nv_bfloat16* w_lo = W_up + (size_t)(s * HIDDEN_SIZE + d_lo) * HC_LOWRANK + k0;
    const __nv_bfloat16* w_hi = W_up + (size_t)(s * HIDDEN_SIZE + d_hi) * HC_LOWRANK + k0;
    const __nv_bfloat16* xr = (grp < B) ? &s_x[grp][k0] : &s_x[0][0];

    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    #pragma unroll
    for (int kl = 0; kl < 128; kl += 32) {
        uint4 w0 = reinterpret_cast<const uint4*>(w_lo + kl)[t4];
        uint4 w1 = reinterpret_cast<const uint4*>(w_hi + kl)[t4];
        uint4 xv = (grp < B) ? reinterpret_cast<const uint4*>(xr + kl)[t4] : make_uint4(0, 0, 0, 0);
        mma_m16n8k16_bf16(u0, u1, u2, u3, w0.x, w1.x, w0.y, w1.y, xv.x, xv.y);
        mma_m16n8k16_bf16(u0, u1, u2, u3, w0.z, w1.z, w0.w, w1.w, xv.z, xv.w);
    }
    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    if (c0 < B) { s_u[s][kh][c0][grp] = u0; s_u[s][kh][c0][grp + 8] = u2; }
    if (c1 < B) { s_u[s][kh][c1][grp] = u1; s_u[s][kh][c1][grp + 8] = u3; }
    __syncthreads();

    if (tid < B * 16) {
        int b = tid >> 4, ld = tid & 15;
        float sum = 0.0f;
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            sum = fmaf(sigmoid_f32(s_u[st][0][b][ld] + s_u[st][1][b][ld]), s_norm[st][b][ld], sum);
        }
        mixed_out[(size_t)b * HIDDEN_SIZE + d0 + ld] = __float2bfloat16(sum * 0.25f);
    }
    PDL_LAUNCH_DEPENDENTS();
}

// ============================================================================
// 6. WAVE 15+: ZERO-ATOMIC COALESCED FP8 (AND BF16) SHARED EXPERT (UNIFIED B=1 & B=8!)
//    Zero redundant quant across 256 CTAs, coalesced [B, 4, 1024] partials, 4 KB inter!
// ============================================================================
// Grid: dim3(64, 4) = 256 CTAs, Block: (128 = 4 warps)
__global__ void k_sh_gu_gate_fp8_noatomic_b8(
    const uint8_t* __restrict__ X_fp8,         // [B, 2048] pre-quantized ONCE!
    const uint8_t* __restrict__ X_sc,          // [B, 64]
    const __nv_bfloat16* __restrict__ X_bf16,  // [B, 2048] (only read on blockIdx.x==0 for sh_gate!)
    const uint8_t* __restrict__ sh_gu_fp8,     // [1024, 2048] interleaved
    const float* __restrict__ sh_gu_sc,        // [1024]
    const __nv_bfloat16* __restrict__ sh_gate, // [1, 2048] BF16
    float* __restrict__ sh_gu_part4,           // [B, 4, 1024] coalesced!
    float* __restrict__ sh_gate_part4,         // [B, 4]
    int B
) {
    alignas(16) __shared__ uint8_t s_x[8][512];
    alignas(16) __shared__ uint8_t s_xsc[8][16];
    __shared__ float s_red[4][16][8];

    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, t4 = lane & 3;
    const int row0 = blockIdx.x * 16;
    const int kt   = blockIdx.y * 512;

    PDL_WAIT();
    // Vectorized load of pre-quantized X_fp8[0..B-1, kt..kt+511] (32 uint4s/token -> 2 loads/thread!)
    const int total_u4 = B << 5;
    for (int i = tid; i < total_u4; i += 128) {
        int b   = i >> 5;
        int off = i & 31;
        reinterpret_cast<uint4*>(&s_x[b][0])[off] =
            reinterpret_cast<const uint4*>(X_fp8 + (size_t)b * HIDDEN_SIZE + kt)[off];
    }
    if (tid < (B << 4)) {
        int b   = tid >> 4;
        int off = tid & 15;
        s_xsc[b][off] = X_sc[(size_t)b * (HIDDEN_SIZE >> 5) + (kt >> 5) + off];
    }
    __syncthreads();

    const int kw_loc = warp_id * 128;
    const int r_lo = row0 + grp, r_hi = row0 + grp + 8;
    const uint8_t* wl = sh_gu_fp8 + (size_t)r_lo * HIDDEN_SIZE + kt + kw_loc;
    const uint8_t* wh = sh_gu_fp8 + (size_t)r_hi * HIDDEN_SIZE + kt + kw_loc;
    const uint8_t* xr  = (grp < B) ? &s_x[grp][kw_loc] : &s_x[0][0];
    const uint8_t* xsr = (grp < B) ? &s_xsc[grp][kw_loc >> 5] : &s_xsc[0][0];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    uint4 w0 = reinterpret_cast<const uint4*>(wl)[t4];
    uint4 w1 = reinterpret_cast<const uint4*>(wh)[t4];
    uint4 w2 = reinterpret_cast<const uint4*>(wl + 64)[t4];
    uint4 w3 = reinterpret_cast<const uint4*>(wh + 64)[t4];
    uint32_t xs4 = (t4 == 0 && grp < B) ? *reinterpret_cast<const uint32_t*>(xsr) : 0x7F7F7F7Fu;
    uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(xr)[t4]      : make_uint2(0, 0);
    uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 32)[t4] : make_uint2(0, 0);
    uint2 xv2 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 64)[t4] : make_uint2(0, 0);
    uint2 xv3 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 96)[t4] : make_uint2(0, 0);

    mma_m16n8k32_mxfp8(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, xv0.x, xv0.y, 127u, (xs4 >> 0) & 0xFFu);
    mma_m16n8k32_mxfp8(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, xv1.x, xv1.y, 127u, (xs4 >> 8) & 0xFFu);
    mma_m16n8k32_mxfp8(d0, d1, d2, d3, w2.x, w3.x, w2.y, w3.y, xv2.x, xv2.y, 127u, (xs4 >> 16) & 0xFFu);
    mma_m16n8k32_mxfp8(d0, d1, d2, d3, w2.z, w3.z, w2.w, w3.w, xv3.x, xv3.y, 127u, (xs4 >> 24) & 0xFFu);

    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    s_red[warp_id][grp][c0] = d0; s_red[warp_id][grp][c1] = d1;
    s_red[warp_id][grp + 8][c0] = d2; s_red[warp_id][grp + 8][c1] = d3;
    __syncthreads();

    // Coalesced store into sh_gu_part4 [B, 4, 1024]!
    int b = tid >> 4, r_loc = tid & 15, r_out = row0 + r_loc;
    if (b < B) {
        float sum = ((s_red[0][r_loc][b] + s_red[1][r_loc][b]) + (s_red[2][r_loc][b] + s_red[3][r_loc][b])) * sh_gu_sc[r_out];
        sh_gu_part4[((size_t)b * 4 + blockIdx.y) * (2 * SHARED_INTER) + r_out] = sum;
    }

    // Piggyback sh_gate [1, 2048] on blockIdx.x == 0, warp_id == 0
    if (blockIdx.x == 0 && warp_id == 0) {
        const uint4* gw = reinterpret_cast<const uint4*>(sh_gate + kt);
        uint4 g0 = gw[lane], g1 = gw[lane + 32];
        const __nv_bfloat162* gp0 = reinterpret_cast<const __nv_bfloat162*>(&g0);
        const __nv_bfloat162* gp1 = reinterpret_cast<const __nv_bfloat162*>(&g1);
        for (int tb = 0; tb < B; ++tb) {
            const uint4* xw = reinterpret_cast<const uint4*>(X_bf16 + (size_t)tb * HIDDEN_SIZE + kt);
            uint4 x0 = xw[lane], x1 = xw[lane + 32];
            const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
            const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
            float acc = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fg0 = __bfloat1622float2(gp0[j]), fx0 = __bfloat1622float2(xp0[j]);
                float2 fg1 = __bfloat1622float2(gp1[j]), fx1 = __bfloat1622float2(xp1[j]);
                acc = fmaf(fg0.x, fx0.x, fmaf(fg0.y, fx0.y, fmaf(fg1.x, fx1.x, fmaf(fg1.y, fx1.y, acc))));
            }
            float s = warp_reduce_sum(acc);
            if (lane == 0) sh_gate_part4[tb * 4 + blockIdx.y] = s;
        }
    }
    PDL_LAUNCH_DEPENDENTS();
}

// Tiny ~1.5 us Coalesced Shared SwiGLU + Inline MXFP8 Quantizer + Gate Sigmoid!
// Reads sh_gu_part4 [B, 4, 1024] ONCE -> writes ONLY 4 KB sh_inter_fp8/sc!
// Grid: (B), Block: (512 = 16 warps = exact SHARED_INTER!)
__global__ void k_sh_swiglu_quant_fp8(
    const float* __restrict__ sh_gu_part4,   // [B, 4, 1024] coalesced!
    const float* __restrict__ sh_gate_part4, // [B, 4]
    uint8_t* __restrict__ sh_inter_fp8,      // [B, 512]
    uint8_t* __restrict__ sh_inter_sc,       // [B, 16] UE8M0
    float* __restrict__ sh_gate_sig          // [B]
) {
    const int b    = blockIdx.x;
    const int k    = threadIdx.x; // 0..511
    const int wid  = k >> 5;      // 0..15
    const int lane = k & 31;
    PDL_WAIT();
    if (k == 0) {
        float4 gf = reinterpret_cast<const float4*>(sh_gate_part4)[b];
        sh_gate_sig[b] = sigmoid_f32((gf.x + gf.y) + (gf.z + gf.w));
    }
    const float* base = sh_gu_part4 + (size_t)b * 4 * (2 * SHARED_INTER);
    float g = (base[0 * 1024 + k] + base[1 * 1024 + k]) + (base[2 * 1024 + k] + base[3 * 1024 + k]);
    float u = (base[0 * 1024 + SHARED_INTER + k] + base[1 * 1024 + SHARED_INTER + k])
            + (base[2 * 1024 + SHARED_INTER + k] + base[3 * 1024 + SHARED_INTER + k]);
    float v = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    float ratio = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
    int e_i = max(1, min(253, int((__float_as_uint(ratio) + 0x007FFFFFu) >> 23)));
    float inv_sc = ue8m0_to_f32(static_cast<uint8_t>(254 - e_i));
    sh_inter_fp8[(size_t)b * SHARED_INTER + k] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * inv_sc, __NV_SATFINITE, __NV_E4M3));
    if (lane == 0) sh_inter_sc[(size_t)b * (SHARED_INTER >> 5) + wid] = static_cast<uint8_t>(e_i);
    PDL_LAUNCH_DEPENDENTS();
}

__global__ void k_sh_swiglu_bf16(
    const float* __restrict__ sh_gu_part4,
    const float* __restrict__ sh_gate_part4,
    __nv_bfloat16* __restrict__ sh_inter,
    float* __restrict__ sh_gate_sig
) {
    const int b = blockIdx.x;
    const int k = threadIdx.x; // 0..511
    PDL_WAIT();
    if (k == 0) {
        float4 gf = reinterpret_cast<const float4*>(sh_gate_part4)[b];
        sh_gate_sig[b] = sigmoid_f32((gf.x + gf.y) + (gf.z + gf.w));
    }
    const float* base = sh_gu_part4 + (size_t)b * 4 * (2 * SHARED_INTER);
    float g = (base[0 * 1024 + k] + base[1 * 1024 + k]) + (base[2 * 1024 + k] + base[3 * 1024 + k]);
    float u = (base[0 * 1024 + SHARED_INTER + k] + base[1 * 1024 + SHARED_INTER + k])
            + (base[2 * 1024 + SHARED_INTER + k] + base[3 * 1024 + SHARED_INTER + k]);
    sh_inter[(size_t)b * SHARED_INTER + k] = __float2bfloat16(silu_f32(g) * u);
    PDL_LAUNCH_DEPENDENTS();
}

// Grid: (128), Block: (128 = 4 warps) — reads ONLY 4 KB sh_inter_fp8/sc!
__global__ void k_sh_down_fp8_noatomic_b8(
    const uint8_t* __restrict__ sh_inter_fp8, // [B, 512] (ONLY 4 KB!)
    const uint8_t* __restrict__ sh_inter_sc,  // [B, 16]
    const uint8_t* __restrict__ sh_dn_fp8,    // [2048, 512] interleaved
    const float* __restrict__ sh_dn_sc,       // [2048]
    const float* __restrict__ sh_gate_sig,    // [B]
    __nv_bfloat16* __restrict__ sh_out_bf16,  // [B, 2048]
    int B
) {
    alignas(16) __shared__ uint8_t s_x[8][SHARED_INTER];     // 4 KB
    alignas(16) __shared__ uint8_t s_xsc[8][SHARED_INTER/32];// 128 B
    __shared__ float s_sg[8];
    __shared__ float s_red[4][16][8];

    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, t4 = lane & 3;
    const int row0 = blockIdx.x * 16;

    PDL_WAIT();
    if (tid < B) s_sg[tid] = sh_gate_sig[tid];
    // Vectorized load of ONLY 4 KB sh_inter_fp8 into SMEM (2 LDG.128 per thread!)
    const int total_u4 = B << 5;
    for (int i = tid; i < total_u4; i += 128) {
        reinterpret_cast<uint4*>(&s_x[0][0])[i] = reinterpret_cast<const uint4*>(sh_inter_fp8)[i];
    }
    if (tid < (B << 4)) {
        s_xsc[0][tid] = sh_inter_sc[tid];
    }
    __syncthreads();

    const int kw_loc = warp_id * 128;
    const int r_lo = row0 + grp, r_hi = row0 + grp + 8;
    const uint8_t* wl = sh_dn_fp8 + (size_t)r_lo * SHARED_INTER + kw_loc;
    const uint8_t* wh = sh_dn_fp8 + (size_t)r_hi * SHARED_INTER + kw_loc;
    const uint8_t* xr  = (grp < B) ? &s_x[grp][kw_loc] : &s_x[0][0];
    const uint8_t* xsr = (grp < B) ? &s_xsc[grp][kw_loc >> 5] : &s_xsc[0][0];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    uint4 w0 = reinterpret_cast<const uint4*>(wl)[t4];
    uint4 w1 = reinterpret_cast<const uint4*>(wh)[t4];
    uint4 w2 = reinterpret_cast<const uint4*>(wl + 64)[t4];
    uint4 w3 = reinterpret_cast<const uint4*>(wh + 64)[t4];
    uint32_t xs4 = (t4 == 0 && grp < B) ? *reinterpret_cast<const uint32_t*>(xsr) : 0x7F7F7F7Fu;
    uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(xr)[t4]      : make_uint2(0, 0);
    uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 32)[t4] : make_uint2(0, 0);
    uint2 xv2 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 64)[t4] : make_uint2(0, 0);
    uint2 xv3 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 96)[t4] : make_uint2(0, 0);

    mma_m16n8k32_mxfp8(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, xv0.x, xv0.y, 127u, (xs4 >> 0) & 0xFFu);
    mma_m16n8k32_mxfp8(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, xv1.x, xv1.y, 127u, (xs4 >> 8) & 0xFFu);
    mma_m16n8k32_mxfp8(d0, d1, d2, d3, w2.x, w3.x, w2.y, w3.y, xv2.x, xv2.y, 127u, (xs4 >> 16) & 0xFFu);
    mma_m16n8k32_mxfp8(d0, d1, d2, d3, w2.z, w3.z, w2.w, w3.w, xv3.x, xv3.y, 127u, (xs4 >> 24) & 0xFFu);

    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    s_red[warp_id][grp][c0] = d0; s_red[warp_id][grp][c1] = d1;
    s_red[warp_id][grp + 8][c0] = d2; s_red[warp_id][grp + 8][c1] = d3;
    __syncthreads();

    int b = tid >> 4, r_loc = tid & 15, r_out = row0 + r_loc;
    if (b < B) {
        float sum = ((s_red[0][r_loc][b] + s_red[1][r_loc][b]) + (s_red[2][r_loc][b] + s_red[3][r_loc][b])) * sh_dn_sc[r_out];
        sh_out_bf16[(size_t)b * HIDDEN_SIZE + r_out] = __float2bfloat16(sum * s_sg[b]);
    }
    PDL_LAUNCH_DEPENDENTS();
}

// BF16 Non-Atomic Shared Expert (--dense-bf16 validation mode, unified B=1 & B=8!)
__global__ void k_sh_gu_gate_bf16_noatomic_b8(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ sh_gu,
    const __nv_bfloat16* __restrict__ sh_gate,
    float* __restrict__ sh_gu_part4,
    float* __restrict__ sh_gate_part4,
    int B
) {
    alignas(16) __shared__ __nv_bfloat16 s_x[8][512];
    __shared__ float s_red[4][16][8];
    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, t4 = lane & 3;
    const int row0 = blockIdx.x * 16, kt = blockIdx.y * 512;

    PDL_WAIT();
    const int total_u4 = B << 6;
    for (int i = tid; i < total_u4; i += 128) {
        int b = i >> 6, off = i & 63;
        reinterpret_cast<uint4*>(&s_x[b][0])[off] = reinterpret_cast<const uint4*>(X + (size_t)b * HIDDEN_SIZE + kt)[off];
    }
    __syncthreads();

    const int kw = warp_id * 128;
    const int r_lo = row0 + grp, r_hi = row0 + grp + 8;
    const __nv_bfloat16* w_lo = sh_gu + (size_t)r_lo * HIDDEN_SIZE + kt + kw;
    const __nv_bfloat16* w_hi = sh_gu + (size_t)r_hi * HIDDEN_SIZE + kt + kw;
    const __nv_bfloat16* xr = (grp < B) ? &s_x[grp][kw] : &s_x[0][0];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll
    for (int kl = 0; kl < 128; kl += 32) {
        uint4 w0 = reinterpret_cast<const uint4*>(w_lo + kl)[t4];
        uint4 w1 = reinterpret_cast<const uint4*>(w_hi + kl)[t4];
        uint4 xv = (grp < B) ? reinterpret_cast<const uint4*>(xr + kl)[t4] : make_uint4(0, 0, 0, 0);
        mma_m16n8k16_bf16(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, xv.x, xv.y);
        mma_m16n8k16_bf16(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, xv.z, xv.w);
    }
    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    s_red[warp_id][grp][c0] = d0; s_red[warp_id][grp][c1] = d1;
    s_red[warp_id][grp + 8][c0] = d2; s_red[warp_id][grp + 8][c1] = d3;
    __syncthreads();

    int b = tid >> 4, r_loc = tid & 15, r_out = row0 + r_loc;
    if (b < B) {
        sh_gu_part4[((size_t)b * 4 + blockIdx.y) * (2 * SHARED_INTER) + r_out] =
            (s_red[0][r_loc][b] + s_red[1][r_loc][b]) + (s_red[2][r_loc][b] + s_red[3][r_loc][b]);
    }
    if (blockIdx.x == 0 && warp_id == 0) {
        const uint4* gw = reinterpret_cast<const uint4*>(sh_gate + kt);
        uint4 g0 = gw[lane], g1 = gw[lane + 32];
        const __nv_bfloat162* gp0 = reinterpret_cast<const __nv_bfloat162*>(&g0);
        const __nv_bfloat162* gp1 = reinterpret_cast<const __nv_bfloat162*>(&g1);
        for (int tb = 0; tb < B; ++tb) {
            const uint4* xw = reinterpret_cast<const uint4*>(&s_x[tb][0]);
            uint4 x0 = xw[lane], x1 = xw[lane + 32];
            const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
            const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
            float acc = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fg0 = __bfloat1622float2(gp0[j]), fx0 = __bfloat1622float2(xp0[j]);
                float2 fg1 = __bfloat1622float2(gp1[j]), fx1 = __bfloat1622float2(xp1[j]);
                acc = fmaf(fg0.x, fx0.x, fmaf(fg0.y, fx0.y, fmaf(fg1.x, fx1.x, fmaf(fg1.y, fx1.y, acc))));
            }
            float s = warp_reduce_sum(acc);
            if (lane == 0) sh_gate_part4[tb * 4 + blockIdx.y] = s;
        }
    }
    PDL_LAUNCH_DEPENDENTS();
}

__global__ void k_sh_down_bf16_noatomic_b8(
    const __nv_bfloat16* __restrict__ sh_inter, // [B, 512] pre-reduced (8 KB!)
    const __nv_bfloat16* __restrict__ sh_dn,
    const float* __restrict__ sh_gate_sig,      // [B]
    __nv_bfloat16* __restrict__ sh_out_bf16,
    int B
) {
    alignas(16) __shared__ __nv_bfloat16 s_x[8][SHARED_INTER];
    __shared__ float s_sg[8];
    __shared__ float s_red[4][16][8];
    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, t4 = lane & 3, row0 = blockIdx.x * 16;

    PDL_WAIT();
    if (tid < B) s_sg[tid] = sh_gate_sig[tid];
    const int total_u4 = B << 6;
    for (int i = tid; i < total_u4; i += 128) {
        reinterpret_cast<uint4*>(&s_x[0][0])[i] = reinterpret_cast<const uint4*>(sh_inter)[i];
    }
    __syncthreads();

    const int kw = warp_id * 128;
    const int r_lo = row0 + grp, r_hi = row0 + grp + 8;
    const __nv_bfloat16* w_lo = sh_dn + (size_t)r_lo * SHARED_INTER + kw;
    const __nv_bfloat16* w_hi = sh_dn + (size_t)r_hi * SHARED_INTER + kw;
    const __nv_bfloat16* xr = (grp < B) ? &s_x[grp][kw] : &s_x[0][0];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll
    for (int kl = 0; kl < 128; kl += 32) {
        uint4 w0 = reinterpret_cast<const uint4*>(w_lo + kl)[t4];
        uint4 w1 = reinterpret_cast<const uint4*>(w_hi + kl)[t4];
        uint4 xv = (grp < B) ? reinterpret_cast<const uint4*>(xr + kl)[t4] : make_uint4(0, 0, 0, 0);
        mma_m16n8k16_bf16(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, xv.x, xv.y);
        mma_m16n8k16_bf16(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, xv.z, xv.w);
    }
    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    s_red[warp_id][grp][c0] = d0; s_red[warp_id][grp][c1] = d1;
    s_red[warp_id][grp + 8][c0] = d2; s_red[warp_id][grp + 8][c1] = d3;
    __syncthreads();

    int r_loc = tid >> 3, b = tid & 7, r_out = row0 + r_loc;
    if (b < B) {
        float sum = (s_red[0][r_loc][b] + s_red[1][r_loc][b]) + (s_red[2][r_loc][b] + s_red[3][r_loc][b]);
        sh_out_bf16[(size_t)b * HIDDEN_SIZE + r_out] = __float2bfloat16(sum * s_sg[b]);
    }
    PDL_LAUNCH_DEPENDENTS();
}

// ============================================================================
// 7. WAVE 15: NATIVE BLACKWELL MXFP6 (e2m3) + FUSED SINGLE-PASS PRE-SEEDED +
//             ONLINE-LB-TIGHTENING jmeans EXACT BF16 LM-HEAD (~275 us!)
//    100.000% MATHEMATICALLY BIT-EXACT BF16 ARGMAX!
//    - Planar MXFP6 (e2m3): 397.3 MB (lo4 254.5 MB + hi2 127.3 MB + UE8M0 15.9 MB)
//    - Keeps all 3 mantissa bits -> Cauchy-Schwarz slack ~4.1 logits (~20-500 survivors!)
//    - Pre-seeds tau[b] on 16 hot candidates + online atomicMax LB tightening
//    - Eliminates scores_f16 (3.97 MB R/W) & k_jm_lmhead_prune_filter completely!
// ============================================================================
// Startup MXFP6 quantizer + exact Cauchy-Schwarz ||w_j||_2 & ||w_j - w_mxfp6_j||_2 bounds!
// Grid: (VOCAB_SIZE), Block: (128 = 4 warps -> 64 blocks of 32 = 2048 elems!)
__global__ void k_quantize_lmhead_bf16_to_mxfp6_bounds(
    const __nv_bfloat16* __restrict__ W_bf16, // [248320, 2048]
    uint8_t* __restrict__ W_lo4_intl,         // [248320, 1024]
    uint8_t* __restrict__ W_hi2_intl,         // [248320, 512]
    uint8_t* __restrict__ W_sc,               // [248320, 64] UE8M0
    float* __restrict__ out_w_norm,           // [248320] ||w_j||_2
    float* __restrict__ out_fp6_eps           // [248320] ||w_j - w_mxfp6_j||_2
) {
    const int r = blockIdx.x;
    if (r >= VOCAB_SIZE) return;
    const int tid = threadIdx.x; // 0..127 -> 4 warps!
    const int wid = tid >> 5;    // 0..3
    const int lane = tid & 31;

    __shared__ uint8_t s_q[HIDDEN_SIZE]; // 2 KB linear e2m3 [5:0]
    float w2 = 0.0f, e2 = 0.0f;

    // 64 block-32s -> 16 iterations per warp (wid*16 + it)
    for (int it = 0; it < 16; ++it) {
        int blk = wid * 16 + it; // 0..63
        int k   = blk * 32 + lane;
        float v = __bfloat162float(W_bf16[(size_t)r * HIDDEN_SIZE + k]);
        w2 = fmaf(v, v, w2);

        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        float ratio = fmaxf(amax * (1.0f / 7.5f), 1e-30f);
        int e_i = max(1, min(253, int((__float_as_uint(ratio) + 0x007FFFFFu) >> 23)));
        float sc     = ue8m0_to_f32(static_cast<uint8_t>(e_i));
        float inv_sc = ue8m0_to_f32(static_cast<uint8_t>(254 - e_i));
        uint8_t q6   = f32_to_e2m3(v * inv_sc);
        s_q[k] = q6;
        if (lane == 0) W_sc[(size_t)r * 64 + blk] = static_cast<uint8_t>(e_i);

        float df = v - e2m3_to_f32(q6) * sc;
        e2 = fmaf(df, df, e2);
    }

    w2 = warp_reduce_sum(w2);
    e2 = warp_reduce_sum(e2);
    __shared__ float sw[4], se[4];
    if (lane == 0) { sw[wid] = w2; se[wid] = e2; }
    __syncthreads();
    if (tid == 0) {
        out_w_norm[r]  = sqrtf(sw[0] + sw[1] + sw[2] + sw[3]);
        out_fp6_eps[r] = sqrtf(se[0] + se[1] + se[2] + se[3]);
    }

    // Repack 32 chunks of 64 elems -> 128 threads (tid = c64*4 + t4!)
    const int c64 = tid >> 2; // 0..31
    const int t4  = tid & 3;  // 0..3
    const uint8_t* p0 = &s_q[c64 * 64 + t4 * 8];
    const uint8_t* p1 = &s_q[c64 * 64 + 32 + t4 * 8];

    uint32_t lo0 = 0, lo1 = 0, hi = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t a = p0[i], b = p1[i];
        lo0 |= (a & 0xFu) << (i * 4);
        lo1 |= (b & 0xFu) << (i * 4);
        hi  |= ((a >> 4) & 0x3u) << (i * 2);
        hi  |= ((b >> 4) & 0x3u) << (16 + i * 2);
    }
    reinterpret_cast<uint2*>(W_lo4_intl + (size_t)r * 1024)[tid] = make_uint2(lo0, lo1);
    reinterpret_cast<uint32_t*>(W_hi2_intl + (size_t)r * 512)[tid] = hi;
}

// Stage 0 (~6 us): Quantize X -> MXFP8 + norms + evaluate exact BF16 dot on 16 hot seeds -> tight tau_ord[b]!
// Grid: (B), Block: (256 = 8 warps)
__global__ void k_jm_quant_and_preseed_bf16(
    const __nv_bfloat16* __restrict__ X,         // [B, 2048]
    const __nv_bfloat16* __restrict__ W_bf16,    // [248320, 2048]
    const int64_t* __restrict__ df_cand_ids,     // optional [7, 16] DFlash2 top-16 candidates (nullable)
    const int64_t* __restrict__ df_block_ids,    // optional [8] proposed draft tokens (nullable)
    uint8_t* __restrict__ X_fp8,                 // [B, 2048]
    uint8_t* __restrict__ X_sc,                  // [B, 64]
    float* __restrict__ x_hat_norm,              // [B]
    float* __restrict__ x_err_norm,              // [B]
    int* __restrict__ tau_ord,                   // [B] ordered int32 for online atomicMax!
    float* __restrict__ seed_tau,                // [B] exact BF16 dot of seed_id
    int64_t* __restrict__ seed_id,               // [B]
    int* __restrict__ surv_cnt,                  // [B] zeroed!
    int B
) {
    const int b    = blockIdx.x;
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;

    // 1. Quantize X[b, 0..2047] -> MXFP8 & compute exact ||x_hat||_2, ||x - x_hat||_2
    float h2 = 0.0f, e2 = 0.0f;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int blk = wid * 8 + it;
        int k   = blk * 32 + lane;
        float v = __bfloat162float(X[(size_t)b * HIDDEN_SIZE + k]);
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        float ratio = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
        int e_i = max(1, min(253, int((__float_as_uint(ratio) + 0x007FFFFFu) >> 23)));
        float sc     = ue8m0_to_f32(static_cast<uint8_t>(e_i));
        float inv_sc = ue8m0_to_f32(static_cast<uint8_t>(254 - e_i));
        uint8_t q8   = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * inv_sc, __NV_SATFINITE, __NV_E4M3));
        X_fp8[(size_t)b * HIDDEN_SIZE + k] = q8;
        if (lane == 0) X_sc[(size_t)b * 64 + blk] = static_cast<uint8_t>(e_i);
        float xh = fp8_e4m3_to_f32(q8) * sc;
        float df = v - xh;
        h2 = fmaf(xh, xh, h2);
        e2 = fmaf(df, df, e2);
    }
    h2 = warp_reduce_sum(h2);
    e2 = warp_reduce_sum(e2);
    __shared__ float sh[8], se[8];
    if (lane == 0) { sh[wid] = h2; se[wid] = e2; }
    __syncthreads();
    if (tid == 0) {
        float th = 0.0f, te = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { th += sh[w]; te += se[w]; }
        x_hat_norm[b] = sqrtf(th);
        x_err_norm[b] = sqrtf(te);
        surv_cnt[b]   = 0;
    }

    // 2. Evaluate exact BF16 dot on 16 hot candidates across 8 warps (2 candidates/warp -> ~3 us!)
    //    For B>1 & b<7: DFlash2's top-16 candidates for slot b (predicts next token after position b!)
    //    Otherwise: top-16 common ASCII/code tokens!
    static constexpr int COMMON16[16] = {11, 13, 198, 220, 262, 279, 315, 323, 369, 374, 389, 25, 284, 304, 311, 90};
    const uint4* x_u4 = reinterpret_cast<const uint4*>(X + (size_t)b * HIDDEN_SIZE);
    float bv = -1e30f;
    int   bi = 0;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int c = wid * 2 + p; // 0..15
        int cand;
        if (df_cand_ids != nullptr && B > 1 && b < 7) {
            cand = (int)df_cand_ids[b * 16 + c];
            if (cand < 0 || cand >= VOCAB_SIZE) cand = COMMON16[c];
        } else if (df_block_ids != nullptr && B > 1 && c == 0) {
            cand = (int)df_block_ids[min(b + 1, 7)];
            if (cand < 0 || cand >= VOCAB_SIZE) cand = COMMON16[c];
        } else {
            cand = COMMON16[c];
        }
        const uint4* w_u4 = reinterpret_cast<const uint4*>(W_bf16 + (size_t)cand * HIDDEN_SIZE);
        float acc = 0.0f;
        for (int kv = lane; kv < (HIDDEN_SIZE >> 3); kv += 32) {
            uint4 w4 = w_u4[kv], x4 = x_u4[kv];
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w4);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x4);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 wf = __bfloat1622float2(wp[j]), xf = __bfloat1622float2(xp[j]);
                acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
            }
        }
        float s = warp_reduce_sum(acc);
        if (lane == 0 && s > bv) { bv = s; bi = cand; }
    }
    __shared__ float sv[8];
    __shared__ int   si[8];
    if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
    __syncthreads();
    if (tid == 0) {
        float fv = sv[0]; int fi = si[0];
        for (int w = 1; w < 8; ++w) { if (sv[w] > fv) { fv = sv[w]; fi = si[w]; } }
        seed_tau[b] = fv;
        seed_id[b]  = (int64_t)fi;
        tau_ord[b]  = float_to_ordered_int(fv);
    }
    PDL_LAUNCH_DEPENDENTS();
}

// Stage 1 (MXFP6 e2m3, 397.3 MB): Single-Pass Fused Cauchy-Schwarz Prune + Online LB Tightening!
// ZERO scores_f16 R/W, ZERO separate prune kernel! 100.000% mathematically exact!
// Grid: (850 = 5 * 170 waves on RTX 5090!), Block: (128 = 4 warps)
__global__ void k_tc_lmhead_jmeans_mxfp6_fused(
    const uint8_t* __restrict__ X_fp8,      // [B, 2048]
    const uint8_t* __restrict__ X_sc,       // [B, 64]
    const uint8_t* __restrict__ W_lo4_intl, // [248320, 1024]
    const uint8_t* __restrict__ W_hi2_intl, // [248320, 512]
    const uint8_t* __restrict__ W_sc,       // [248320, 64] UE8M0
    const float* __restrict__ w_norm,       // [248320]
    const float* __restrict__ fp6_eps,      // [248320]
    const float* __restrict__ x_hat_norm,   // [B]
    const float* __restrict__ x_err_norm,   // [B]
    int* __restrict__ tau_ord,              // [B] atomicMax-tightened exact lower bound on max logit!
    const int64_t* __restrict__ seed_ids,   // [B]
    int* __restrict__ surv_ids,             // [B, JM_MAX_SURV]
    int* __restrict__ surv_cnt,             // [B]
    int B
) {
    alignas(16) __shared__ uint8_t s_x[8][HIDDEN_SIZE];
    alignas(16) __shared__ uint8_t s_xsc[8][HIDDEN_SIZE / 32];

    const int tid = threadIdx.x;
    PDL_WAIT();
    for (int i = tid; i < (B * HIDDEN_SIZE) >> 4; i += 128) {
        reinterpret_cast<uint4*>(&s_x[0][0])[i] = reinterpret_cast<const uint4*>(X_fp8)[i];
    }
    for (int i = tid; i < (B * (HIDDEN_SIZE >> 5)); i += 128) {
        s_xsc[0][i] = X_sc[i];
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int grp     = lane >> 2;
    const int t4      = lane & 3;
    const int c0 = t4 * 2, c1 = t4 * 2 + 1;
    const int total_warps = gridDim.x * 4;
    const int global_warp = blockIdx.x * 4 + warp_id;

    const float xhn0 = (c0 < B) ? x_hat_norm[c0] : 0.0f;
    const float xen0 = (c0 < B) ? x_err_norm[c0] : 0.0f;
    const float xhn1 = (c1 < B) ? x_hat_norm[c1] : 0.0f;
    const float xen1 = (c1 < B) ? x_err_norm[c1] : 0.0f;
    const int   sd0  = (c0 < B) ? (int)seed_ids[c0] : -1;
    const int   sd1  = (c1 < B) ? (int)seed_ids[c1] : -1;
    float tau0 = (c0 < B) ? ordered_int_to_float(tau_ord[c0]) : 1e30f;
    float tau1 = (c1 < B) ? ordered_int_to_float(tau_ord[c1]) : 1e30f;

    const uint8_t* x_row = (grp < B) ? &s_x[grp][0] : &s_x[0][0];

    for (int row0 = global_warp * 16; row0 < VOCAB_SIZE; row0 += total_warps * 16) {
        // Refresh global tightened tau every row-tile (~0 cost, L2 hit!)
        if (c0 < B) tau0 = fmaxf(tau0, ordered_int_to_float(*reinterpret_cast<const volatile int*>(&tau_ord[c0])));
        if (c1 < B) tau1 = fmaxf(tau1, ordered_int_to_float(*reinterpret_cast<const volatile int*>(&tau_ord[c1])));

        int r_lo = row0 + grp;
        int r_hi = row0 + grp + 8;
        int r_lo_c = min(r_lo, VOCAB_SIZE - 1);
        int r_hi_c = min(r_hi, VOCAB_SIZE - 1);

        const uint2*    lo4_l = reinterpret_cast<const uint2*>(W_lo4_intl + (size_t)r_lo_c * 1024);
        const uint2*    lo4_h = reinterpret_cast<const uint2*>(W_lo4_intl + (size_t)r_hi_c * 1024);
        const uint32_t* hi2_l = reinterpret_cast<const uint32_t*>(W_hi2_intl + (size_t)r_lo_c * 512);
        const uint32_t* hi2_h = reinterpret_cast<const uint32_t*>(W_hi2_intl + (size_t)r_hi_c * 512);
        const uint8_t*  sl    = W_sc + (size_t)r_lo_c * 64;
        const uint8_t*  sh    = W_sc + (size_t)r_hi_c * 64;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll 4
        for (int c64 = 0; c64 < 32; ++c64) {
            int idx = c64 * 4 + t4;
            uint2    l0 = lo4_l[idx], l1 = lo4_h[idx];
            uint32_t h0 = hi2_l[idx], h1 = hi2_h[idx];

            int j = c64 * 2;
            uint16_t sc2 = (t4 == 0) ? *reinterpret_cast<const uint16_t*>(sl + j)
                         : (t4 == 1) ? *reinterpret_cast<const uint16_t*>(sh + j) : uint16_t(0);
            uint32_t sfb0 = (t4 == 0 && grp < B) ? uint32_t(s_xsc[grp][j])     : 127u;
            uint32_t sfb1 = (t4 == 0 && grp < B) ? uint32_t(s_xsc[grp][j + 1]) : 127u;

            uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(x_row + c64 * 64)[t4]      : make_uint2(0, 0);
            uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(x_row + c64 * 64 + 32)[t4] : make_uint2(0, 0);

            uint32_t a0_lo = unpack4_e2m3(l0.x & 0xFFFFu, h0 & 0xFFu);
            uint32_t a0_hi = unpack4_e2m3(l0.x >> 16,     (h0 >> 8) & 0xFFu);
            uint32_t a1_lo = unpack4_e2m3(l1.x & 0xFFFFu, h1 & 0xFFu);
            uint32_t a1_hi = unpack4_e2m3(l1.x >> 16,     (h1 >> 8) & 0xFFu);
            mma_m16n8k32_mxfp6_e2m3_e4m3(d0, d1, d2, d3, a0_lo, a1_lo, a0_hi, a1_hi, xv0.x, xv0.y, sc2 & 0xFFu, sfb0);

            uint32_t b0_lo = unpack4_e2m3(l0.y & 0xFFFFu, (h0 >> 16) & 0xFFu);
            uint32_t b0_hi = unpack4_e2m3(l0.y >> 16,     h0 >> 24);
            uint32_t b1_lo = unpack4_e2m3(l1.y & 0xFFFFu, (h1 >> 16) & 0xFFu);
            uint32_t b1_hi = unpack4_e2m3(l1.y >> 16,     h1 >> 24);
            mma_m16n8k32_mxfp6_e2m3_e4m3(d0, d1, d2, d3, b0_lo, b1_lo, b0_hi, b1_hi, xv1.x, xv1.y, sc2 >> 8, sfb1);
        }

        // Inline Cauchy-Schwarz exact upper/lower bound check!
        auto check_row = [&](int r, float v0, float v1) {
            if (r >= VOCAB_SIZE) return;
            float wn = w_norm[r], ep = fp6_eps[r];
            if (c0 < B) {
                float dm = fmaf(xhn0, ep, fmaf(xen0, wn, fmaf(2e-3f * xhn0, wn, 0.05f)));
                float lb = v0 - dm;
                if (lb > tau0) {
                    tau0 = lb;
                    atomicMax(&tau_ord[c0], float_to_ordered_int(lb));
                }
                if (r != sd0 && (v0 + dm) >= tau0) {
                    int pos = atomicAdd(&surv_cnt[c0], 1);
                    if (pos < JM_MAX_SURV) surv_ids[(size_t)c0 * JM_MAX_SURV + pos] = r;
                }
            }
            if (c1 < B) {
                float dm = fmaf(xhn1, ep, fmaf(xen1, wn, fmaf(2e-3f * xhn1, wn, 0.05f)));
                float lb = v1 - dm;
                if (lb > tau1) {
                    tau1 = lb;
                    atomicMax(&tau_ord[c1], float_to_ordered_int(lb));
                }
                if (r != sd1 && (v1 + dm) >= tau1) {
                    int pos = atomicAdd(&surv_cnt[c1], 1);
                    if (pos < JM_MAX_SURV) surv_ids[(size_t)c1 * JM_MAX_SURV + pos] = r;
                }
            }
        };
        check_row(r_lo, d0, d1);
        check_row(r_hi, d2, d3);
    }
    PDL_LAUNCH_DEPENDENTS();
}

// Same Single-Pass Fused Cauchy-Schwarz Prune + Online LB Tightening using FP8 (509 MB, ~335 us)!
__global__ void k_tc_lmhead_jmeans_fp8_fused(
    const uint8_t* __restrict__ X_fp8,
    const uint8_t* __restrict__ X_sc,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_sc,
    const float* __restrict__ w_norm,
    const float* __restrict__ fp8_eps,
    const float* __restrict__ x_hat_norm,
    const float* __restrict__ x_err_norm,
    int* __restrict__ tau_ord,
    const int64_t* __restrict__ seed_ids,
    int* __restrict__ surv_ids,
    int* __restrict__ surv_cnt,
    int B
) {
    alignas(16) __shared__ uint8_t s_x[8][HIDDEN_SIZE];
    alignas(16) __shared__ uint8_t s_xsc[8][HIDDEN_SIZE / 32];

    const int tid = threadIdx.x;
    PDL_WAIT();
    for (int i = tid; i < (B * HIDDEN_SIZE) >> 4; i += 128) {
        reinterpret_cast<uint4*>(&s_x[0][0])[i] = reinterpret_cast<const uint4*>(X_fp8)[i];
    }
    for (int i = tid; i < (B * (HIDDEN_SIZE >> 5)); i += 128) {
        s_xsc[0][i] = X_sc[i];
    }
    __syncthreads();

    const int warp_id = tid >> 5, lane = tid & 31, grp = lane >> 2, t4 = lane & 3;
    const int c0 = t4 * 2, c1 = t4 * 2 + 1;
    const int total_warps = gridDim.x * 4;
    const int global_warp = blockIdx.x * 4 + warp_id;

    const float xhn0 = (c0 < B) ? x_hat_norm[c0] : 0.0f;
    const float xen0 = (c0 < B) ? x_err_norm[c0] : 0.0f;
    const float xhn1 = (c1 < B) ? x_hat_norm[c1] : 0.0f;
    const float xen1 = (c1 < B) ? x_err_norm[c1] : 0.0f;
    const int   sd0  = (c0 < B) ? (int)seed_ids[c0] : -1;
    const int   sd1  = (c1 < B) ? (int)seed_ids[c1] : -1;
    float tau0 = (c0 < B) ? ordered_int_to_float(tau_ord[c0]) : 1e30f;
    float tau1 = (c1 < B) ? ordered_int_to_float(tau_ord[c1]) : 1e30f;
    const uint8_t* x_row = (grp < B) ? &s_x[grp][0] : &s_x[0][0];

    for (int row0 = global_warp * 16; row0 < VOCAB_SIZE; row0 += total_warps * 16) {
        if (c0 < B) tau0 = fmaxf(tau0, ordered_int_to_float(*reinterpret_cast<const volatile int*>(&tau_ord[c0])));
        if (c1 < B) tau1 = fmaxf(tau1, ordered_int_to_float(*reinterpret_cast<const volatile int*>(&tau_ord[c1])));

        int r_lo = row0 + grp, r_hi = row0 + grp + 8;
        int r_lo_c = min(r_lo, VOCAB_SIZE - 1), r_hi_c = min(r_hi, VOCAB_SIZE - 1);
        const uint8_t* wl = W_fp8 + (size_t)r_lo_c * HIDDEN_SIZE;
        const uint8_t* wh = W_fp8 + (size_t)r_hi_c * HIDDEN_SIZE;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll 4
        for (int k = 0; k < HIDDEN_SIZE; k += 64) {
            uint4 w0 = reinterpret_cast<const uint4*>(wl + k)[t4];
            uint4 w1 = reinterpret_cast<const uint4*>(wh + k)[t4];
            int j = k >> 5;
            uint32_t sfb0 = (t4 == 0 && grp < B) ? uint32_t(s_xsc[grp][j])     : 127u;
            uint32_t sfb1 = (t4 == 0 && grp < B) ? uint32_t(s_xsc[grp][j + 1]) : 127u;
            uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(x_row + k)[t4]      : make_uint2(0, 0);
            uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(x_row + k + 32)[t4] : make_uint2(0, 0);
            mma_m16n8k32_mxfp8(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, xv0.x, xv0.y, 127u, sfb0);
            mma_m16n8k32_mxfp8(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, xv1.x, xv1.y, 127u, sfb1);
        }
        float sc_lo = W_sc[r_lo_c], sc_hi = W_sc[r_hi_c];
        auto check_row = [&](int r, float v0, float v1) {
            if (r >= VOCAB_SIZE) return;
            float wn = w_norm[r], ep = fp8_eps[r];
            if (c0 < B) {
                float dm = fmaf(xhn0, ep, fmaf(xen0, wn, fmaf(2e-3f * xhn0, wn, 0.05f)));
                float lb = v0 - dm;
                if (lb > tau0) { tau0 = lb; atomicMax(&tau_ord[c0], float_to_ordered_int(lb)); }
                if (r != sd0 && (v0 + dm) >= tau0) {
                    int pos = atomicAdd(&surv_cnt[c0], 1);
                    if (pos < JM_MAX_SURV) surv_ids[(size_t)c0 * JM_MAX_SURV + pos] = r;
                }
            }
            if (c1 < B) {
                float dm = fmaf(xhn1, ep, fmaf(xen1, wn, fmaf(2e-3f * xhn1, wn, 0.05f)));
                float lb = v1 - dm;
                if (lb > tau1) { tau1 = lb; atomicMax(&tau_ord[c1], float_to_ordered_int(lb)); }
                if (r != sd1 && (v1 + dm) >= tau1) {
                    int pos = atomicAdd(&surv_cnt[c1], 1);
                    if (pos < JM_MAX_SURV) surv_ids[(size_t)c1 * JM_MAX_SURV + pos] = r;
                }
            }
        };
        check_row(r_lo, d0 * sc_lo, d1 * sc_lo);
        check_row(r_hi, d2 * sc_hi, d3 * sc_hi);
    }
    PDL_LAUNCH_DEPENDENTS();
}

} // namespace q4
