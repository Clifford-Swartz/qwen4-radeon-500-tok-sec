#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <math.h>
#include "model_format.hpp"
#include "kernels_ops.cuh"
#include "kernels_tc.cuh"
#include "kernels_w15.cuh"
#include "kernels_w16.cuh"
#include "kernels_w18.cuh"
#include "kernels_longctx.cuh"
#include "kernels_w20.cuh"

namespace q4 {

// ============================================================================
// WAVE 21: CARBON'S BLACKWELL MATHEMATICAL & CUDA BREAKTHROUGHS
//   Phase A (Short-Ctx +14-18%):
//     1. Zero-SMEM Half-Warp Inline NVFP4 Quantizer (fixed power-of-2 s2 ->
//        eliminates 80-120 standalone quant kernel launches!)
//     2. Zero-Fence 8-Split HC W_down+W_inj (64 KB L2 partials) + PDL Weight-
//        Prefetched Zero-Split HC W_up+Mix (64-CTA & 128-CTA) with Inline
//        BF16 + FP16 + MXFP8 + NVFP4! (Kills ALL 120-160 HC __threadfence()!)
//     3. Fused Inline NVFP4 inside k_gdn_rmsnorm_gated_w21 & k_qsa_splitkv_reduce_w21
//     4. Zero-Fence 8-Split Router + L2-Reduce Top-K (kills 40 router fences!)
//     5. Zero-Fence 4-CTA gdn.ba + Exact 340-CTA (2.00-Wave!) gdn.qkvz (NVFP4 & MXFP6)
// ============================================================================

constexpr float W21_NVFP4_FIXED_S2 = 0.125f; // E4M3 normal [0.0117, 336.0], subnormal down to 0.00146!

// ----------------------------------------------------------------------------
// A0. Zero-SMEM Half-Warp (16-lane) Inline MMA-Interleaved NVFP4 Store
//     All 32 lanes of every active warp MUST call this in lockstep!
//     Only lanes with (b < B) commit to global memory.
//     Matches k_quant_bf16_to_nvfp4_intl_b8 interleaved 64B chunk layout bit-for-bit!
// ----------------------------------------------------------------------------
__device__ __forceinline__ void halfwarp16_store_nvfp4_intl(
    float v,
    uint8_t* __restrict__ X_fp4_intl, // [B, K_DIM/2]
    uint8_t* __restrict__ X_sc,       // [B, K_DIM/16]
    float*   __restrict__ X_s2,       // [B]
    int b, int B, int b16, int K_DIM, int lane16,
    float fixed_s2 = W21_NVFP4_FIXED_S2
) {
    float bmax = fabsf(v);
    bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 8));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 4));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 2));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 1));

    float sc_f = fmaxf(bmax / (6.0f * fixed_s2), 1e-12f);
    uint8_t sc_e4m3 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(sc_f, __NV_SATFINITE, __NV_E4M3));
    float inv = 1.0f / fmaxf(fp8_e4m3_to_f32(sc_e4m3) * fixed_s2, 1e-12f);

    float v_hi = __shfl_down_sync(0xFFFFFFFFu, v, 1);
    uint32_t byte_val = ((lane16 & 1) == 0) ? (uint32_t)f32x2_to_e2m1x2(v * inv, v_hi * inv) : 0u;

    uint32_t b_p2   = __shfl_down_sync(0xFFFFFFFFu, byte_val, 2);
    uint32_t u16    = byte_val | (b_p2 << 8);
    uint32_t u16_hi = __shfl_down_sync(0xFFFFFFFFu, u16, 4);
    uint32_t u32    = u16 | (u16_hi << 16);

    if (b < B && (lane16 == 0 || lane16 == 8)) {
        const int c128  = b16 >> 3;
        const int sub16 = b16 & 7;
        const int slot  = sub16 >> 1;                      // 0..3 -> .x/.y/.z/.w of uint4
        const int t4    = ((sub16 & 1) << 1) | (lane16 >> 3); // (0,1) or (2,3)
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(X_fp4_intl + (size_t)b * (K_DIM >> 1) + c128 * 64);
        dst32[t4 * 4 + slot] = u32;
        if (lane16 == 0) {
            X_sc[(size_t)b * (K_DIM >> 4) + b16] = sc_e4m3;
            if (b16 == 0) X_s2[b] = fixed_s2;
        }
    }
}

// ----------------------------------------------------------------------------
// A1. ZERO-FENCE 8-Split 1-Wave FP8 HC W_down + W_inj (64 KB L2 Partials!)
//     Grid:  dim3(has_inj ? 17 : 16, 8) = 136 CTAs (1 SINGLE WAVE on 170 SMs!)
//     Block: 128 threads (4 warps, K_SLICE = 1024 -> 256 dims/warp = 8 MMAs/warp!)
//     ZERO __threadfence(), ZERO atomicAdd, ZERO done_cnt, ZERO hc_down_fp8 write!
// ----------------------------------------------------------------------------
__global__ void k_hc_down_inj_fp8_8split_nofence_b8(
    const uint8_t* __restrict__ X_fp8,        // [B, 8192]
    const uint8_t* __restrict__ X_sc,         // [B, 256]
    const __nv_bfloat16* __restrict__ X_bf16, // [B, 8192] (only read on bx==16!)
    const uint8_t* __restrict__ W_down_fp8,   // [256, 8192] interleaved
    const float* __restrict__ W_down_sc,      // [256]
    const __nv_bfloat16* __restrict__ W_inj,  // [4, 8192] (nullable)
    float* __restrict__ down_part8,           // [B, 8, 256] coalesced L2 scratch (64 KB!)
    float* __restrict__ inj_part8,            // [B, 4, 8] L2 scratch (256 B!)
    int B
) {
    union {
        struct {
            alignas(16) uint8_t s_x[8][1024]; // 8 KB
            alignas(16) uint8_t s_xsc[8][32]; // 256 B
        } x;
        float s_red[4][16][8];                // 2 KB
    } __shared__ sm;

    const int tid     = threadIdx.x; // 0..127
    const int warp_id = tid >> 5;    // 0..3
    const int lane    = tid & 31;
    const int bx      = blockIdx.x;  // 0..15 = W_down (16 rows each), 16 = W_inj
    const int by      = blockIdx.y;  // 0..7 (K_SLICE = 1024)
    const int kt      = by * 1024;

    if (bx == 16) {
        if (W_inj != nullptr && inj_part8 != nullptr) {
            // Prefetch W_inj BEFORE PDL_WAIT! 4 warps = 4 streams; 1024 elems = 4 uint4s/lane!
            const uint4* wp = reinterpret_cast<const uint4*>(W_inj + (size_t)warp_id * HC_DIM + kt);
            uint4 w0 = wp[lane], w1 = wp[lane + 32], w2 = wp[lane + 64], w3 = wp[lane + 96];
            PDL_WAIT();
            const __nv_bfloat162* wp0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
            const __nv_bfloat162* wp1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
            const __nv_bfloat162* wp2 = reinterpret_cast<const __nv_bfloat162*>(&w2);
            const __nv_bfloat162* wp3 = reinterpret_cast<const __nv_bfloat162*>(&w3);
            for (int tb = 0; tb < B; ++tb) {
                const uint4* xp = reinterpret_cast<const uint4*>(X_bf16 + (size_t)tb * HC_DIM + kt);
                uint4 x0 = xp[lane], x1 = xp[lane + 32], x2 = xp[lane + 64], x3 = xp[lane + 96];
                const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                const __nv_bfloat162* xp2 = reinterpret_cast<const __nv_bfloat162*>(&x2);
                const __nv_bfloat162* xp3 = reinterpret_cast<const __nv_bfloat162*>(&x3);
                float acc = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 fw0 = __bfloat1622float2(wp0[j]), fx0 = __bfloat1622float2(xp0[j]);
                    float2 fw1 = __bfloat1622float2(wp1[j]), fx1 = __bfloat1622float2(xp1[j]);
                    float2 fw2 = __bfloat1622float2(wp2[j]), fx2 = __bfloat1622float2(xp2[j]);
                    float2 fw3 = __bfloat1622float2(wp3[j]), fx3 = __bfloat1622float2(xp3[j]);
                    acc = fmaf(fw0.x, fx0.x, fmaf(fw0.y, fx0.y, acc));
                    acc = fmaf(fw1.x, fx1.x, fmaf(fw1.y, fx1.y, acc));
                    acc = fmaf(fw2.x, fx2.x, fmaf(fw2.y, fx2.y, acc));
                    acc = fmaf(fw3.x, fx3.x, fmaf(fw3.y, fx3.y, acc));
                }
                float s = warp_reduce_sum(acc);
                if (lane == 0) inj_part8[((size_t)tb * HC_COUNT + warp_id) * 8 + by] = s;
            }
        }
        PDL_LAUNCH_DEPENDENTS();
        return;
    }

    const int grp    = lane >> 2;
    const int t4     = lane & 3;
    const int row0   = bx * 16;
    const int kw_loc = warp_id * 256;
    const int kw_g   = kt + kw_loc;

    // Prefetch FIRST 128 dims of W_down_fp8 BEFORE PDL_WAIT to overlap with RMSNorm!
    const uint8_t* wal = W_down_fp8 + (size_t)(row0 + grp)     * HC_DIM + kw_g;
    const uint8_t* wah = W_down_fp8 + (size_t)(row0 + grp + 8) * HC_DIM + kw_g;
    uint4 wa0 = reinterpret_cast<const uint4*>(wal)[t4];
    uint4 wa1 = reinterpret_cast<const uint4*>(wah)[t4];
    uint4 wa2 = reinterpret_cast<const uint4*>(wal + 64)[t4];
    uint4 wa3 = reinterpret_cast<const uint4*>(wah + 64)[t4];

    PDL_WAIT();
    // Load X_fp8[0..B-1, kt..kt+1023] (64 uint4s per token)
    const int total_u4 = B << 6;
    for (int i = tid; i < total_u4; i += 128) {
        int b = i >> 6, off = i & 63;
        reinterpret_cast<uint4*>(&sm.x.s_x[b][0])[off] =
            reinterpret_cast<const uint4*>(X_fp8 + (size_t)b * HC_DIM + kt)[off];
    }
    const int total_sc = B << 5;
    for (int i = tid; i < total_sc; i += 128) {
        int b = i >> 5, off = i & 31;
        sm.x.s_xsc[b][off] = X_sc[(size_t)b * (HC_DIM >> 5) + (kt >> 5) + off];
    }
    __syncthreads();

    const uint8_t* xr = (grp < B) ? &sm.x.s_x[grp][kw_loc] : &sm.x.s_x[0][0];
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    // First 128 dims (weights already prefetched!)
    {
        uint32_t xs4 = (t4 == 0 && grp < B) ? *reinterpret_cast<const uint32_t*>(&sm.x.s_xsc[grp][kw_loc >> 5]) : 0x7F7F7F7Fu;
        uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(xr)[t4]      : make_uint2(0, 0);
        uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 32)[t4] : make_uint2(0, 0);
        uint2 xv2 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 64)[t4] : make_uint2(0, 0);
        uint2 xv3 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 96)[t4] : make_uint2(0, 0);
        mma_m16n8k32_mxfp8(a0, a1, a2, a3, wa0.x, wa1.x, wa0.y, wa1.y, xv0.x, xv0.y, 127u, (xs4 >> 0)  & 0xFFu);
        mma_m16n8k32_mxfp8(a0, a1, a2, a3, wa0.z, wa1.z, wa0.w, wa1.w, xv1.x, xv1.y, 127u, (xs4 >> 8)  & 0xFFu);
        mma_m16n8k32_mxfp8(a0, a1, a2, a3, wa2.x, wa3.x, wa2.y, wa3.y, xv2.x, xv2.y, 127u, (xs4 >> 16) & 0xFFu);
        mma_m16n8k32_mxfp8(a0, a1, a2, a3, wa2.z, wa3.z, wa2.w, wa3.w, xv3.x, xv3.y, 127u, (xs4 >> 24) & 0xFFu);
    }
    // Second 128 dims
    {
        wa0 = reinterpret_cast<const uint4*>(wal + 128)[t4];
        wa1 = reinterpret_cast<const uint4*>(wah + 128)[t4];
        wa2 = reinterpret_cast<const uint4*>(wal + 192)[t4];
        wa3 = reinterpret_cast<const uint4*>(wah + 192)[t4];
        uint32_t xs4 = (t4 == 0 && grp < B) ? *reinterpret_cast<const uint32_t*>(&sm.x.s_xsc[grp][(kw_loc + 128) >> 5]) : 0x7F7F7F7Fu;
        uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 128)[t4] : make_uint2(0, 0);
        uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 160)[t4] : make_uint2(0, 0);
        uint2 xv2 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 192)[t4] : make_uint2(0, 0);
        uint2 xv3 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 224)[t4] : make_uint2(0, 0);
        mma_m16n8k32_mxfp8(a0, a1, a2, a3, wa0.x, wa1.x, wa0.y, wa1.y, xv0.x, xv0.y, 127u, (xs4 >> 0)  & 0xFFu);
        mma_m16n8k32_mxfp8(a0, a1, a2, a3, wa0.z, wa1.z, wa0.w, wa1.w, xv1.x, xv1.y, 127u, (xs4 >> 8)  & 0xFFu);
        mma_m16n8k32_mxfp8(a0, a1, a2, a3, wa2.x, wa3.x, wa2.y, wa3.y, xv2.x, xv2.y, 127u, (xs4 >> 16) & 0xFFu);
        mma_m16n8k32_mxfp8(a0, a1, a2, a3, wa2.z, wa3.z, wa2.w, wa3.w, xv3.x, xv3.y, 127u, (xs4 >> 24) & 0xFFu);
    }

    __syncthreads();
    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    sm.s_red[warp_id][grp][c0]     = a0; sm.s_red[warp_id][grp][c1]     = a1;
    sm.s_red[warp_id][grp + 8][c0] = a2; sm.s_red[warp_id][grp + 8][c1] = a3;
    __syncthreads();

    int b = tid >> 4, r_loc = tid & 15, r_out = row0 + r_loc;
    if (b < B) {
        float sc = W_down_sc[r_out];
        float sum = ((sm.s_red[0][r_loc][b] + sm.s_red[1][r_loc][b])
                   + (sm.s_red[2][r_loc][b] + sm.s_red[3][r_loc][b])) * sc;
        down_part8[((size_t)b * 8 + by) * HC_LOWRANK + r_out] = sum;
    }
    PDL_LAUNCH_DEPENDENTS();
}

// ----------------------------------------------------------------------------
// A2a. 64-CTA ZERO-SPLIT ZERO-FENCE FP8 HC W_up + Mix + L2 down_part8 Reduce
//      + Inline BF16 + FP16 + MXFP8 + NVFP4!
//      Grid: (64 = 2048/32), Block: (256 = 8 warps = 4 streams x 2 halves of 16)
//      - Prefetches ALL 2.1 MB W_up_fp8 BEFORE PDL_WAIT()!
//      - Reduces 64 KB down_part8 + 256 B inj_part8 directly from L2!
//      - Emits BF16 + optional FP16 + optional MXFP8 (32-dim) + optional NVFP4 (2x16-dim)!
//      - ZERO up_part2, ZERO __threadfence(), ZERO atomicAdd!
// ----------------------------------------------------------------------------
__global__ void k_hc_up_mix_fp8_nosplit_64cta_v3(
    const float* __restrict__ down_part8,      // [B, 8, 256] L2 partials
    const float* __restrict__ inj_part8,       // [B, 4, 8] L2 partials (nullable)
    float* __restrict__ hc_inj_w,              // [B, 4] output (nullable, written by blockIdx.x==0)
    const uint8_t* __restrict__ W_up_fp8,      // [4, 2048, 256] interleaved
    const float* __restrict__ W_up_sc,         // [4, 2048]
    const __nv_bfloat16* __restrict__ normed,  // [B, 4, 2048]
    __nv_bfloat16* __restrict__ mixed_out,     // [B, 2048]
    int B,
    __half* __restrict__ out_f16 = nullptr,
    uint8_t* __restrict__ out_mxfp8_w = nullptr,
    uint8_t* __restrict__ out_mxfp8_s = nullptr,
    uint8_t* __restrict__ out_nvfp4_w = nullptr,
    uint8_t* __restrict__ out_nvfp4_s = nullptr,
    float* __restrict__ out_nvfp4_s2  = nullptr
) {
    union {
        struct {
            alignas(16) uint8_t s_x[8][256]; // 2 KB
            alignas(16) uint8_t s_xsc[8][8]; // 64 B
        } x;
        float s_u[4][8][32];                 // 4 KB
    } __shared__ sm;

    const int tid     = threadIdx.x; // 0..255
    const int warp_id = tid >> 5;    // 0..7
    const int lane    = tid & 31;
    const int d0      = blockIdx.x * 32;

    const int s    = warp_id >> 1;   // 0..3 stream
    const int h    = warp_id & 1;    // 0..1 half of 32 dims
    const int grp  = lane >> 2;
    const int t4   = lane & 3;
    const int d_lo = d0 + h * 16 + grp;
    const int d_hi = d_lo + 8;

    // 1. PREFETCH ALL 8 uint4s of W_up_fp8 + scales from GDDR7 BEFORE PDL_WAIT()!
    const uint8_t* wl = W_up_fp8 + (size_t)(s * HIDDEN_SIZE + d_lo) * HC_LOWRANK;
    const uint8_t* wh = W_up_fp8 + (size_t)(s * HIDDEN_SIZE + d_hi) * HC_LOWRANK;
    uint4 w0 = reinterpret_cast<const uint4*>(wl)[t4];
    uint4 w1 = reinterpret_cast<const uint4*>(wh)[t4];
    uint4 w2 = reinterpret_cast<const uint4*>(wl + 64)[t4];
    uint4 w3 = reinterpret_cast<const uint4*>(wh + 64)[t4];
    uint4 w4 = reinterpret_cast<const uint4*>(wl + 128)[t4];
    uint4 w5 = reinterpret_cast<const uint4*>(wh + 128)[t4];
    uint4 w6 = reinterpret_cast<const uint4*>(wl + 192)[t4];
    uint4 w7 = reinterpret_cast<const uint4*>(wh + 192)[t4];
    float sc_lo = W_up_sc[s * HIDDEN_SIZE + d_lo];
    float sc_hi = W_up_sc[s * HIDDEN_SIZE + d_hi];

    PDL_WAIT();

    // 2. Reduce 8-split down_part8 (64 KB in L2) -> SiLU(sum/4) -> MXFP8 in SMEM!
    //    8 warps handle (B * 8) pairs of (b, blk32): 1 iter for B=1, 8 iters for B=8!
    const int n_pairs = B * 8;
    for (int idx = warp_id; idx < n_pairs; idx += 8) {
        int b     = idx >> 3;
        int blk32 = idx & 7;
        int r_out = blk32 * 32 + lane;
        const float* bp = down_part8 + (size_t)b * 8 * HC_LOWRANK + r_out;
        float sum = ((bp[0 * HC_LOWRANK] + bp[1 * HC_LOWRANK]) + (bp[2 * HC_LOWRANK] + bp[3 * HC_LOWRANK]))
                  + ((bp[4 * HC_LOWRANK] + bp[5 * HC_LOWRANK]) + (bp[6 * HC_LOWRANK] + bp[7 * HC_LOWRANK]));
        float v = __bfloat162float(__float2bfloat16(silu_f32(sum * 0.25f)));
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        float ratio = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
        int e_i = max(1, min(253, int((__float_as_uint(ratio) + 0x007FFFFFu) >> 23)));
        float inv_sc = ue8m0_to_f32(static_cast<uint8_t>(254 - e_i));
        sm.x.s_x[b][r_out] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * inv_sc, __NV_SATFINITE, __NV_E4M3));
        if (lane == 0) sm.x.s_xsc[b][blk32] = static_cast<uint8_t>(e_i);
    }
    // blockIdx.x == 0 also reduces 256 B inj_part8 -> hc_inj_w for free!
    if (blockIdx.x == 0 && inj_part8 != nullptr && hc_inj_w != nullptr && tid < B * HC_COUNT) {
        const float4* pp = reinterpret_cast<const float4*>(inj_part8 + (size_t)tid * 8);
        float4 a = pp[0], b = pp[1];
        float sum = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
        hc_inj_w[tid] = 2.0f * sigmoid_f32(sum * 0.25f);
    }
    __syncthreads();

    // 3. 8x Native MXFP8 MMA directly from prefetched W_up_fp8 registers!
    const uint8_t* xr = (grp < B) ? &sm.x.s_x[grp][0] : &sm.x.s_x[0][0];
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    {
        uint32_t xs4 = (t4 == 0 && grp < B) ? *reinterpret_cast<const uint32_t*>(&sm.x.s_xsc[grp][0]) : 0x7F7F7F7Fu;
        uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(xr)[t4]      : make_uint2(0, 0);
        uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 32)[t4] : make_uint2(0, 0);
        uint2 xv2 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 64)[t4] : make_uint2(0, 0);
        uint2 xv3 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 96)[t4] : make_uint2(0, 0);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w0.x, w1.x, w0.y, w1.y, xv0.x, xv0.y, 127u, (xs4 >> 0)  & 0xFFu);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w0.z, w1.z, w0.w, w1.w, xv1.x, xv1.y, 127u, (xs4 >> 8)  & 0xFFu);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w2.x, w3.x, w2.y, w3.y, xv2.x, xv2.y, 127u, (xs4 >> 16) & 0xFFu);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w2.z, w3.z, w2.w, w3.w, xv3.x, xv3.y, 127u, (xs4 >> 24) & 0xFFu);
    }
    {
        uint32_t xs4 = (t4 == 0 && grp < B) ? *reinterpret_cast<const uint32_t*>(&sm.x.s_xsc[grp][4]) : 0x7F7F7F7Fu;
        uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 128)[t4] : make_uint2(0, 0);
        uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 160)[t4] : make_uint2(0, 0);
        uint2 xv2 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 192)[t4] : make_uint2(0, 0);
        uint2 xv3 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 224)[t4] : make_uint2(0, 0);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w4.x, w5.x, w4.y, w5.y, xv0.x, xv0.y, 127u, (xs4 >> 0)  & 0xFFu);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w4.z, w5.z, w4.w, w5.w, xv1.x, xv1.y, 127u, (xs4 >> 8)  & 0xFFu);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w6.x, w7.x, w6.y, w7.y, xv2.x, xv2.y, 127u, (xs4 >> 16) & 0xFFu);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w6.z, w7.z, w6.w, w7.w, xv3.x, xv3.y, 127u, (xs4 >> 24) & 0xFFu);
    }

    __syncthreads();
    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    if (c0 < B) { sm.s_u[s][c0][h * 16 + grp] = u0 * sc_lo; sm.s_u[s][c0][h * 16 + grp + 8] = u2 * sc_hi; }
    if (c1 < B) { sm.s_u[s][c1][h * 16 + grp] = u1 * sc_lo; sm.s_u[s][c1][h * 16 + grp + 8] = u3 * sc_hi; }
    __syncthreads();

    // 4. Mix 4 streams (1 warp = 1 token b, 32 lanes = 32 dims!) + emit BF16 / FP16 / MXFP8 / NVFP4!
    if (warp_id < B) {
        const int b = warp_id;
        const int d = d0 + lane;
        const __nv_bfloat16* np = normed + (size_t)b * HC_DIM + d;
        float sum = 0.0f;
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            sum = fmaf(sigmoid_f32(sm.s_u[st][b][lane]), __bfloat162float(np[st * HIDDEN_SIZE]), sum);
        }
        __nv_bfloat16 out_bf = __float2bfloat16(sum * 0.25f);
        size_t idx = (size_t)b * HIDDEN_SIZE + d;
        mixed_out[idx] = out_bf;
        float v = __bfloat162float(out_bf);
        if (out_f16 != nullptr) {
            out_f16[idx] = __float2half(fminf(fmaxf(v, -65504.0f), 65504.0f));
        }
        if (out_mxfp8_w != nullptr) {
            warp_store_mxfp8(v, out_mxfp8_w, out_mxfp8_s, idx, idx >> 5, lane);
        }
        if (out_nvfp4_w != nullptr) {
            halfwarp16_store_nvfp4_intl(v, out_nvfp4_w, out_nvfp4_s, out_nvfp4_s2, b, B, d >> 4, HIDDEN_SIZE, lane & 15);
        }
    }
    PDL_LAUNCH_DEPENDENTS();
}

// ----------------------------------------------------------------------------
// A2b. 128-CTA ZERO-SPLIT ZERO-FENCE FP8 HC W_up + Mix + L2 down_part8 Reduce
//      + Inline BF16 + FP16 + NVFP4! (128 SMs active for ahc in --fp4 & hc_mixer!)
//      Grid: (128 = 2048/16), Block: (128 = 4 warps = 4 streams)
// ----------------------------------------------------------------------------
__global__ void k_hc_up_mix_fp8_nosplit_128cta_v3(
    const float* __restrict__ down_part8,      // [B, 8, 256] L2 partials
    const float* __restrict__ inj_part8,       // [B, 4, 8] L2 partials (nullable)
    float* __restrict__ hc_inj_w,              // [B, 4] output (nullable)
    const uint8_t* __restrict__ W_up_fp8,      // [4, 2048, 256] interleaved
    const float* __restrict__ W_up_sc,         // [4, 2048]
    const __nv_bfloat16* __restrict__ normed,  // [B, 4, 2048]
    __nv_bfloat16* __restrict__ mixed_out,     // [B, 2048]
    int B,
    __half* __restrict__ out_f16 = nullptr,
    uint8_t* __restrict__ out_nvfp4_w = nullptr,
    uint8_t* __restrict__ out_nvfp4_s = nullptr,
    float* __restrict__ out_nvfp4_s2  = nullptr
) {
    union {
        struct {
            alignas(16) uint8_t s_x[8][256]; // 2 KB
            alignas(16) uint8_t s_xsc[8][8]; // 64 B
        } x;
        float s_u[4][8][16];                 // 2 KB
    } __shared__ sm;

    const int tid     = threadIdx.x; // 0..127
    const int warp_id = tid >> 5;    // 0..3 = stream s
    const int lane    = tid & 31;
    const int d0      = blockIdx.x * 16;

    const int s    = warp_id;
    const int grp  = lane >> 2;
    const int t4   = lane & 3;
    const int d_lo = d0 + grp;
    const int d_hi = d_lo + 8;

    // 1. PREFETCH ALL 8 uint4s of W_up_fp8 BEFORE PDL_WAIT()!
    const uint8_t* wl = W_up_fp8 + (size_t)(s * HIDDEN_SIZE + d_lo) * HC_LOWRANK;
    const uint8_t* wh = W_up_fp8 + (size_t)(s * HIDDEN_SIZE + d_hi) * HC_LOWRANK;
    uint4 w0 = reinterpret_cast<const uint4*>(wl)[t4];
    uint4 w1 = reinterpret_cast<const uint4*>(wh)[t4];
    uint4 w2 = reinterpret_cast<const uint4*>(wl + 64)[t4];
    uint4 w3 = reinterpret_cast<const uint4*>(wh + 64)[t4];
    uint4 w4 = reinterpret_cast<const uint4*>(wl + 128)[t4];
    uint4 w5 = reinterpret_cast<const uint4*>(wh + 128)[t4];
    uint4 w6 = reinterpret_cast<const uint4*>(wl + 192)[t4];
    uint4 w7 = reinterpret_cast<const uint4*>(wh + 192)[t4];
    float sc_lo = W_up_sc[s * HIDDEN_SIZE + d_lo];
    float sc_hi = W_up_sc[s * HIDDEN_SIZE + d_hi];

    PDL_WAIT();

    // 2. Reduce 8-split down_part8 (64 KB in L2) -> SiLU(sum/4) -> MXFP8 in SMEM!
    const int n_pairs = B * 8;
    for (int idx = warp_id; idx < n_pairs; idx += 4) {
        int b     = idx >> 3;
        int blk32 = idx & 7;
        int r_out = blk32 * 32 + lane;
        const float* bp = down_part8 + (size_t)b * 8 * HC_LOWRANK + r_out;
        float sum = ((bp[0 * HC_LOWRANK] + bp[1 * HC_LOWRANK]) + (bp[2 * HC_LOWRANK] + bp[3 * HC_LOWRANK]))
                  + ((bp[4 * HC_LOWRANK] + bp[5 * HC_LOWRANK]) + (bp[6 * HC_LOWRANK] + bp[7 * HC_LOWRANK]));
        float v = __bfloat162float(__float2bfloat16(silu_f32(sum * 0.25f)));
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        float ratio = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
        int e_i = max(1, min(253, int((__float_as_uint(ratio) + 0x007FFFFFu) >> 23)));
        float inv_sc = ue8m0_to_f32(static_cast<uint8_t>(254 - e_i));
        sm.x.s_x[b][r_out] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * inv_sc, __NV_SATFINITE, __NV_E4M3));
        if (lane == 0) sm.x.s_xsc[b][blk32] = static_cast<uint8_t>(e_i);
    }
    if (blockIdx.x == 0 && inj_part8 != nullptr && hc_inj_w != nullptr && tid < B * HC_COUNT) {
        const float4* pp = reinterpret_cast<const float4*>(inj_part8 + (size_t)tid * 8);
        float4 a = pp[0], b = pp[1];
        float sum = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
        hc_inj_w[tid] = 2.0f * sigmoid_f32(sum * 0.25f);
    }
    __syncthreads();

    // 3. 8x Native MXFP8 MMA directly from prefetched W_up_fp8 registers!
    const uint8_t* xr = (grp < B) ? &sm.x.s_x[grp][0] : &sm.x.s_x[0][0];
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    {
        uint32_t xs4 = (t4 == 0 && grp < B) ? *reinterpret_cast<const uint32_t*>(&sm.x.s_xsc[grp][0]) : 0x7F7F7F7Fu;
        uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(xr)[t4]      : make_uint2(0, 0);
        uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 32)[t4] : make_uint2(0, 0);
        uint2 xv2 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 64)[t4] : make_uint2(0, 0);
        uint2 xv3 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 96)[t4] : make_uint2(0, 0);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w0.x, w1.x, w0.y, w1.y, xv0.x, xv0.y, 127u, (xs4 >> 0)  & 0xFFu);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w0.z, w1.z, w0.w, w1.w, xv1.x, xv1.y, 127u, (xs4 >> 8)  & 0xFFu);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w2.x, w3.x, w2.y, w3.y, xv2.x, xv2.y, 127u, (xs4 >> 16) & 0xFFu);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w2.z, w3.z, w2.w, w3.w, xv3.x, xv3.y, 127u, (xs4 >> 24) & 0xFFu);
    }
    {
        uint32_t xs4 = (t4 == 0 && grp < B) ? *reinterpret_cast<const uint32_t*>(&sm.x.s_xsc[grp][4]) : 0x7F7F7F7Fu;
        uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 128)[t4] : make_uint2(0, 0);
        uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 160)[t4] : make_uint2(0, 0);
        uint2 xv2 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 192)[t4] : make_uint2(0, 0);
        uint2 xv3 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 224)[t4] : make_uint2(0, 0);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w4.x, w5.x, w4.y, w5.y, xv0.x, xv0.y, 127u, (xs4 >> 0)  & 0xFFu);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w4.z, w5.z, w4.w, w5.w, xv1.x, xv1.y, 127u, (xs4 >> 8)  & 0xFFu);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w6.x, w7.x, w6.y, w7.y, xv2.x, xv2.y, 127u, (xs4 >> 16) & 0xFFu);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w6.z, w7.z, w6.w, w7.w, xv3.x, xv3.y, 127u, (xs4 >> 24) & 0xFFu);
    }

    __syncthreads();
    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    if (c0 < B) { sm.s_u[s][c0][grp] = u0 * sc_lo; sm.s_u[s][c0][grp + 8] = u2 * sc_hi; }
    if (c1 < B) { sm.s_u[s][c1][grp] = u1 * sc_lo; sm.s_u[s][c1][grp + 8] = u3 * sc_hi; }
    __syncthreads();

    // 4. Mix 4 streams (2 tokens per warp! All 32 lanes of active warps run halfwarp16 in lockstep!)
    if ((warp_id << 1) < B) {
        const int b = tid >> 4;
        const int d_loc = tid & 15;
        const int d = d0 + d_loc;
        float v = 0.0f;
        if (b < B) {
            const __nv_bfloat16* np = normed + (size_t)b * HC_DIM + d;
            float sum = 0.0f;
            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                sum = fmaf(sigmoid_f32(sm.s_u[st][b][d_loc]), __bfloat162float(np[st * HIDDEN_SIZE]), sum);
            }
            __nv_bfloat16 out_bf = __float2bfloat16(sum * 0.25f);
            size_t idx = (size_t)b * HIDDEN_SIZE + d;
            mixed_out[idx] = out_bf;
            v = __bfloat162float(out_bf);
            if (out_f16 != nullptr) {
                out_f16[idx] = __float2half(fminf(fmaxf(v, -65504.0f), 65504.0f));
            }
        }
        if (out_nvfp4_w != nullptr) {
            halfwarp16_store_nvfp4_intl(v, out_nvfp4_w, out_nvfp4_s, out_nvfp4_s2, b, B, blockIdx.x, HIDDEN_SIZE, d_loc);
        }
    }
    PDL_LAUNCH_DEPENDENTS();
}

// ----------------------------------------------------------------------------
// A3a. GDN RMSNormGated + Inline MXFP8 OR Inline NVFP4 (kills 30 quant launches!)
//      Grid: dim3(B, 32), Block: (128 = 4 warps, 128 elems = 1 c128 chunk!)
// ----------------------------------------------------------------------------
__global__ void k_gdn_rmsnorm_gated_w21(
    __nv_bfloat16* __restrict__ core_out,     // [B, 4096]
    const __nv_bfloat16* __restrict__ qkvz,   // [B, 12288] (z at +8192)
    const __nv_bfloat16* __restrict__ norm_w, // [128]
    uint8_t* __restrict__ mxfp8_w,            // optional [B, 4096]
    uint8_t* __restrict__ mxfp8_s,            // optional [B, 128]
    uint8_t* __restrict__ nvfp4_w,            // optional [B, 2048]
    uint8_t* __restrict__ nvfp4_s,            // optional [B, 256]
    float*   __restrict__ nvfp4_s2            // optional [B]
) {
    const int b = blockIdx.x;
    const int h = blockIdx.y; // 0..31
    const int d = threadIdx.x; // 0..127

    float w = __bfloat162float(norm_w[d]);
    PDL_WAIT();
    float x = __bfloat162float(core_out[(size_t)b * GDN_VAL_DIM + h * 128 + d]);
    float z = __bfloat162float(qkvz[(size_t)b * 12288 + 8192 + h * 128 + d]);

    float sq = warp_reduce_sum(x * x);
    __shared__ float smem[4];
    if ((d & 31) == 0) smem[d >> 5] = sq;
    __syncthreads();
    if (d == 0) {
        float s = (smem[0] + smem[1]) + (smem[2] + smem[3]);
        smem[0] = rsqrtf(s * (1.0f / 128.0f) + RMS_NORM_EPS);
    }
    __syncthreads();

    float normed_bf16 = __bfloat162float(__float2bfloat16(x * smem[0]));
    float scaled = __bfloat162float(__float2bfloat16(w * normed_bf16));
    __nv_bfloat16 out_bf16 = __float2bfloat16(scaled * sigmoid_f32(z));
    size_t idx = (size_t)b * GDN_VAL_DIM + h * 128 + d;
    if (nvfp4_w != nullptr) {
        halfwarp16_store_nvfp4_intl(__bfloat162float(out_bf16), nvfp4_w, nvfp4_s, nvfp4_s2,
                                    b, b + 1, h * 8 + (d >> 4), GDN_VAL_DIM, d & 15);
    } else if (mxfp8_w != nullptr) {
        warp_store_mxfp8(__bfloat162float(out_bf16), mxfp8_w, mxfp8_s, idx, idx >> 5, d & 31);
    } else {
        core_out[idx] = out_bf16;
    }
    PDL_LAUNCH_DEPENDENTS();
}

// ----------------------------------------------------------------------------
// A3b. QSA Split-KV Stage 2 Reduce + Sigmoid Gate + Inline MXFP8 OR Inline NVFP4!
//      Grid: dim3(B, 16), Block: (256 = 8 warps, 256 elems = 2 c128 chunks!)
// ----------------------------------------------------------------------------
template<int N_SPLITS = QSA_SPLIT_KV>
__global__ void k_qsa_splitkv_reduce_w21(
    const float* __restrict__ split_o,          // [B, 16, N_SPLITS, 256]
    const float2* __restrict__ split_ml,        // [B, 16, N_SPLITS]
    const __nv_bfloat16* __restrict__ gate_in,  // [B, 16, 256]
    __nv_bfloat16* __restrict__ attn_out,       // [B, 4096]
    uint8_t* __restrict__ mxfp8_w,
    uint8_t* __restrict__ mxfp8_s,
    uint8_t* __restrict__ nvfp4_w,
    uint8_t* __restrict__ nvfp4_s,
    float*   __restrict__ nvfp4_s2
) {
    const int b    = blockIdx.x;
    const int h    = blockIdx.y; // 0..15
    const int tid  = threadIdx.x; // 0..255
    const int lane = tid & 31;

    __shared__ float s_m[N_SPLITS];
    __shared__ float s_l[N_SPLITS];
    __shared__ float s_fac[N_SPLITS];
    __shared__ float s_inv_gl;

    PDL_WAIT();
    const float2* ml_base = split_ml + ((size_t)b * 16 + h) * N_SPLITS;
    for (int i = tid; i < N_SPLITS; i += 256) {
        float2 ml = ml_base[i];
        s_m[i] = ml.x;
        s_l[i] = ml.y;
    }
    __syncthreads();

    if (tid < 32) {
        constexpr int N_CHUNKS = (N_SPLITS + 31) / 32;
        float gm = -1e30f;
        #pragma unroll
        for (int k = 0; k < N_CHUNKS; ++k) {
            int idx = tid + k * 32;
            if (idx < N_SPLITS && s_l[idx] > 0.0f) gm = fmaxf(gm, s_m[idx]);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xFFFFFFFFu, gm, off));
        float gl = 0.0f;
        #pragma unroll
        for (int k = 0; k < N_CHUNKS; ++k) {
            int idx = tid + k * 32;
            if (idx < N_SPLITS) {
                float f = (s_l[idx] > 0.0f) ? __expf(s_m[idx] - gm) : 0.0f;
                s_fac[idx] = f;
                gl += s_l[idx] * f;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) gl += __shfl_xor_sync(0xFFFFFFFFu, gl, off);
        if (tid == 0) s_inv_gl = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    }
    __syncthreads();

    const float* o_base = split_o + ((size_t)b * 16 + h) * N_SPLITS * 256 + tid;
    float go = 0.0f;
    for (int sp = 0; sp < N_SPLITS; ++sp) {
        float fac = s_fac[sp];
        if (fac > 0.0f) go = fmaf(o_base[(size_t)sp * 256], fac, go);
    }
    float g = sigmoid_f32(__bfloat162float(gate_in[((size_t)b * 16 + h) * 256 + tid]));
    __nv_bfloat16 out_bf16 = __float2bfloat16(go * s_inv_gl * g);
    size_t idx = (size_t)b * ATTN_Q_DIM + h * 256 + tid;
    if (nvfp4_w != nullptr) {
        halfwarp16_store_nvfp4_intl(__bfloat162float(out_bf16), nvfp4_w, nvfp4_s, nvfp4_s2,
                                    b, b + 1, h * 16 + (tid >> 4), ATTN_Q_DIM, tid & 15);
    } else if (mxfp8_w != nullptr) {
        warp_store_mxfp8(__bfloat162float(out_bf16), mxfp8_w, mxfp8_s, idx, idx >> 5, lane);
    } else {
        attn_out[idx] = out_bf16;
    }
    PDL_LAUNCH_DEPENDENTS();
}

// ----------------------------------------------------------------------------
// A4. ZERO-FENCE 8-Split Router + L2-Reduce Top-K (kills 40 __threadfence()!)
//     k_tc_bf16_router_nofence: Grid dim3(16, 8) = 128 CTAs, Block (128)
//     Writes 64 KB router_part8[B, 8, 256] to L2; k_moe_topk_and_pack_part8 reduces it!
// ----------------------------------------------------------------------------
__global__ void k_tc_bf16_router_nofence(
    const __nv_bfloat16* __restrict__ X, // [B, 2048]
    const __nv_bfloat16* __restrict__ W, // [256, 2048]
    float* __restrict__ router_part8,    // [B, 8, 256] coalesced L2 scratch (64 KB)
    int B
) {
    union {
        alignas(16) __nv_bfloat16 s_x[8][256]; // 4 KB
        float s_red[4][16][8];                 // 2 KB
    } __shared__ sm;

    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, t4 = lane & 3;
    const int bx = blockIdx.x, by = blockIdx.y;
    const int row0 = bx * 16, kt = by * 256;
    const int kw = warp_id * 64;

    // Prefetch Router W BEFORE PDL_WAIT!
    const __nv_bfloat16* w_lo = W + (size_t)(row0 + grp)     * HIDDEN_SIZE + kt + kw;
    const __nv_bfloat16* w_hi = W + (size_t)(row0 + grp + 8) * HIDDEN_SIZE + kt + kw;
    uint4 w00 = reinterpret_cast<const uint4*>(w_lo)[t4];
    uint4 w01 = reinterpret_cast<const uint4*>(w_hi)[t4];
    uint4 w10 = reinterpret_cast<const uint4*>(w_lo + 32)[t4];
    uint4 w11 = reinterpret_cast<const uint4*>(w_hi + 32)[t4];

    PDL_WAIT();
    const int total_u4 = B << 5;
    for (int i = tid; i < total_u4; i += 128) {
        int b = i >> 5, off = i & 31;
        reinterpret_cast<uint4*>(&sm.s_x[b][0])[off] =
            reinterpret_cast<const uint4*>(X + (size_t)b * HIDDEN_SIZE + kt)[off];
    }
    __syncthreads();

    const __nv_bfloat16* xr = (grp < B) ? &sm.s_x[grp][kw] : &sm.s_x[0][0];
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    {
        uint4 xv = (grp < B) ? reinterpret_cast<const uint4*>(xr)[t4] : make_uint4(0, 0, 0, 0);
        mma_m16n8k16_bf16(d0, d1, d2, d3, w00.x, w01.x, w00.y, w01.y, xv.x, xv.y);
        mma_m16n8k16_bf16(d0, d1, d2, d3, w00.z, w01.z, w00.w, w01.w, xv.z, xv.w);
    }
    {
        uint4 xv = (grp < B) ? reinterpret_cast<const uint4*>(xr + 32)[t4] : make_uint4(0, 0, 0, 0);
        mma_m16n8k16_bf16(d0, d1, d2, d3, w10.x, w11.x, w10.y, w11.y, xv.x, xv.y);
        mma_m16n8k16_bf16(d0, d1, d2, d3, w10.z, w11.z, w10.w, w11.w, xv.z, xv.w);
    }
    __syncthreads();
    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    sm.s_red[warp_id][grp][c0]     = d0; sm.s_red[warp_id][grp][c1]     = d1;
    sm.s_red[warp_id][grp + 8][c0] = d2; sm.s_red[warp_id][grp + 8][c1] = d3;
    __syncthreads();

    int b = tid >> 4, r_loc = tid & 15, r_out = row0 + r_loc;
    if (b < B) {
        router_part8[((size_t)b * 8 + by) * NUM_EXPERTS + r_out] =
            (sm.s_red[0][r_loc][b] + sm.s_red[1][r_loc][b]) + (sm.s_red[2][r_loc][b] + sm.s_red[3][r_loc][b]);
    }
    PDL_LAUNCH_DEPENDENTS();
}

// 1-CTA L2-Reduce Top-K + Worklist Pack from router_part8[B, 8, 256] (ZERO router fence!)
__global__ void k_moe_topk_and_pack_part8(
    const float* __restrict__ router_part8, // [B, 8, 256]
    MoeWorklist* __restrict__ wl,
    int B
) {
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7 -> token b = wid
    const int lane = tid & 31;

    __shared__ uint8_t s_hit[8][256];
    __shared__ float   s_topk_w[8][8];

    PDL_WAIT();
    for (int b = 0; b < B; ++b) s_hit[b][tid] = 0xFFu;
    __syncthreads();

    if (wid < B) {
        const float* base = router_part8 + (size_t)wid * 8 * NUM_EXPERTS;
        float v[8];
        float mx = -1e30f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int e = lane + j * 32;
            const float* bp = base + e;
            v[j] = ((bp[0 * NUM_EXPERTS] + bp[1 * NUM_EXPERTS]) + (bp[2 * NUM_EXPERTS] + bp[3 * NUM_EXPERTS]))
                 + ((bp[4 * NUM_EXPERTS] + bp[5 * NUM_EXPERTS]) + (bp[6 * NUM_EXPERTS] + bp[7 * NUM_EXPERTS]));
            mx = fmaxf(mx, v[j]);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
        float sum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) { v[j] = __expf(v[j] - mx); sum += v[j]; }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
        float inv_s = 1.0f / sum;
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] *= inv_s;

        float wsum = 0.0f;
        #pragma unroll
        for (int k = 0; k < TOP_K; ++k) {
            float bv = v[0]; int bj = 0;
            #pragma unroll
            for (int j = 1; j < 8; ++j) { if (v[j] > bv) { bv = v[j]; bj = j; } }
            int beid = lane + bj * 32;
            float gv = bv; int ge = beid;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, gv, off);
                int   oe = __shfl_down_sync(0xFFFFFFFFu, ge, off);
                if (ov > gv || (ov == gv && oe < ge)) { gv = ov; ge = oe; }
            }
            ge = __shfl_sync(0xFFFFFFFFu, ge, 0);
            if (lane == 0) { s_hit[wid][ge] = static_cast<uint8_t>(k); s_topk_w[wid][k] = gv; wsum += gv; }
            if (beid == ge) v[bj] = -1.0f;
        }
        wsum = __shfl_sync(0xFFFFFFFFu, wsum, 0);
        if (lane < TOP_K) s_topk_w[wid][lane] = __bfloat162float(__float2bfloat16(s_topk_w[wid][lane] / wsum));
    }
    __syncthreads();

    int hit_cnt = 0;
    int my_toks[8], my_kidx[8];
    float my_w[8];
    for (int b = 0; b < B; ++b) {
        uint8_t kk = s_hit[b][tid];
        if (kk != 0xFFu) {
            my_toks[hit_cnt] = b;
            my_kidx[hit_cnt] = kk;
            my_w[hit_cnt]    = s_topk_w[b][kk];
            hit_cnt++;
        }
    }
    unsigned active_mask = __ballot_sync(0xFFFFFFFFu, hit_cnt > 0);
    int w_total = __popc(active_mask);
    int w_rank  = __popc(active_mask & ((1u << lane) - 1u));

    __shared__ int s_wcnt[8], s_woff[8];
    if (lane == 0) s_wcnt[wid] = w_total;
    __syncthreads();
    if (tid == 0) {
        int acc = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { s_woff[w] = acc; acc += s_wcnt[w]; }
        wl->num_active = acc;
    }
    __syncthreads();
    if (hit_cnt > 0) {
        int slot = s_woff[wid] + w_rank;
        wl->expert_id[slot] = tid;
        wl->tok_count[slot] = hit_cnt;
        for (int i = 0; i < hit_cnt; ++i) {
            wl->tok_idx[slot * MAX_TOKS_PER_EXPERT + i]  = my_toks[i];
            wl->tok_kidx[slot * MAX_TOKS_PER_EXPERT + i] = my_kidx[i];
            wl->tok_w[slot * MAX_TOKS_PER_EXPERT + i]    = my_w[i];
        }
    }
    PDL_LAUNCH_DEPENDENTS();
}

// ----------------------------------------------------------------------------
// A5. Zero-Fence Zero-Split 4-CTA BF16 gdn.ba [64, 2048] (for 1-stream PDL test!)
//     Grid: (4), Block: (256 = 8 warps, K_WARP = 256 -> 0 fences, 0 atomics!)
// ----------------------------------------------------------------------------
__global__ void k_tc_bf16_ba_nosplit_4cta(
    const __nv_bfloat16* __restrict__ X, // [B, 2048]
    const __nv_bfloat16* __restrict__ W, // [64, 2048]
    __nv_bfloat16* __restrict__ Y,       // [B, 64]
    int B
) {
    union {
        alignas(16) __nv_bfloat16 s_x[8][2048]; // 32 KB (all K=2048 in SMEM!)
        float s_red[8][16][8];                  //  4 KB
    } __shared__ sm;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, t4 = lane & 3;
    const int row0 = blockIdx.x * 16;

    PDL_WAIT();
    const int total_u4 = B * 256;
    for (int i = tid; i < total_u4; i += 256) {
        reinterpret_cast<uint4*>(&sm.s_x[0][0])[i] = reinterpret_cast<const uint4*>(X)[i];
    }
    __syncthreads();

    const int kw = wid * 256;
    const __nv_bfloat16* w_lo = W + (size_t)(row0 + grp)     * HIDDEN_SIZE + kw;
    const __nv_bfloat16* w_hi = W + (size_t)(row0 + grp + 8) * HIDDEN_SIZE + kw;
    const __nv_bfloat16* xr   = (grp < B) ? &sm.s_x[grp][kw] : &sm.s_x[0][0];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll
    for (int kl = 0; kl < 256; kl += 32) {
        uint4 w0 = reinterpret_cast<const uint4*>(w_lo + kl)[t4];
        uint4 w1 = reinterpret_cast<const uint4*>(w_hi + kl)[t4];
        uint4 xv = (grp < B) ? reinterpret_cast<const uint4*>(xr + kl)[t4] : make_uint4(0, 0, 0, 0);
        mma_m16n8k16_bf16(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, xv.x, xv.y);
        mma_m16n8k16_bf16(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, xv.z, xv.w);
    }
    __syncthreads();
    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    sm.s_red[wid][grp][c0]     = d0; sm.s_red[wid][grp][c1]     = d1;
    sm.s_red[wid][grp + 8][c0] = d2; sm.s_red[wid][grp + 8][c1] = d3;
    __syncthreads();

    if (tid < B * 16) {
        int b = tid >> 4, r_loc = tid & 15;
        float sum = ((sm.s_red[0][r_loc][b] + sm.s_red[1][r_loc][b]) + (sm.s_red[2][r_loc][b] + sm.s_red[3][r_loc][b]))
                  + ((sm.s_red[4][r_loc][b] + sm.s_red[5][r_loc][b]) + (sm.s_red[6][r_loc][b] + sm.s_red[7][r_loc][b]));
        Y[(size_t)b * 64 + row0 + r_loc] = __float2bfloat16(sum);
    }
    PDL_LAUNCH_DEPENDENTS();
}

// ----------------------------------------------------------------------------
// A6. EXACT 340-CTA (2.00 WAVES ON 170 SMs!) NVFP4 gdn.qkvz [12288, 2048]
//     Blocks 0..87 (88 CTAs)  -> 48 rows each (3 m16 tiles = 4,224 rows)
//     Blocks 88..339 (252 CTAs) -> 32 rows each (2 m16 tiles = 8,064 rows)
//     Total = 12,288 rows, ZERO wave-3 tail! Prefetches ci=0 weights BEFORE PDL_WAIT!
// ----------------------------------------------------------------------------
__global__ void k_tc_nvfp4_nosplit_340cta_b8(
    const uint8_t* __restrict__ X_fp4_intl, // [B, 1024]
    const uint8_t* __restrict__ X_sc,       // [B, 128]
    const float* __restrict__ X_s2,         // [B]
    const uint8_t* __restrict__ W_fp4_intl, // [12288, 1024]
    const uint8_t* __restrict__ W_sc,       // [12288, 128]
    const float* __restrict__ W_s2,         // [12288]
    __nv_bfloat16* __restrict__ Y_bf16,     // [B, 12288]
    int B
) {
    union {
        struct {
            alignas(16) uint8_t s_xw[8][1024]; // 8 KB
            alignas(16) uint8_t s_xs[8][128];  // 1 KB
        } x;
        float s_red[4][48][8];                 // 6 KB
    } __shared__ sm;

    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, t4 = lane & 3;
    const int bx  = blockIdx.x;
    const bool has_c = (bx < 88);
    const int row0   = has_c ? (bx * 48) : (88 * 48 + (bx - 88) * 32);

    const int ra_lo = row0 + grp,      ra_hi = row0 + 8 + grp;
    const int rb_lo = row0 + 16 + grp, rb_hi = row0 + 24 + grp;
    const int rc_lo = has_c ? (row0 + 32 + grp) : ra_lo;
    const int rc_hi = has_c ? (row0 + 40 + grp) : ra_hi;

    const uint4* wal_u4 = reinterpret_cast<const uint4*>(W_fp4_intl + (size_t)ra_lo * 1024);
    const uint4* wah_u4 = reinterpret_cast<const uint4*>(W_fp4_intl + (size_t)ra_hi * 1024);
    const uint4* sal_u4 = reinterpret_cast<const uint4*>(W_sc       + (size_t)ra_lo * 128);
    const uint4* sah_u4 = reinterpret_cast<const uint4*>(W_sc       + (size_t)ra_hi * 128);
    const uint4* wbl_u4 = reinterpret_cast<const uint4*>(W_fp4_intl + (size_t)rb_lo * 1024);
    const uint4* wbh_u4 = reinterpret_cast<const uint4*>(W_fp4_intl + (size_t)rb_hi * 1024);
    const uint4* sbl_u4 = reinterpret_cast<const uint4*>(W_sc       + (size_t)rb_lo * 128);
    const uint4* sbh_u4 = reinterpret_cast<const uint4*>(W_sc       + (size_t)rb_hi * 128);
    const uint4* wcl_u4 = reinterpret_cast<const uint4*>(W_fp4_intl + (size_t)rc_lo * 1024);
    const uint4* wch_u4 = reinterpret_cast<const uint4*>(W_fp4_intl + (size_t)rc_hi * 1024);
    const uint4* scl_u4 = reinterpret_cast<const uint4*>(W_sc       + (size_t)rc_lo * 128);
    const uint4* sch_u4 = reinterpret_cast<const uint4*>(W_sc       + (size_t)rc_hi * 128);

    // Prefetch first 128-elem chunk of A & B BEFORE PDL_WAIT!
    const int c256_0 = warp_id * 2;
    const int idx0_0 = c256_0 * 8 + t4;
    uint4 p_wa0 = wal_u4[idx0_0], p_wa1 = wah_u4[idx0_0];
    uint4 p_wb0 = wbl_u4[idx0_0], p_wb1 = wbh_u4[idx0_0];

    PDL_WAIT();
    for (int i = tid; i < (B << 6); i += 128) {
        reinterpret_cast<uint4*>(&sm.x.s_xw[0][0])[i] = reinterpret_cast<const uint4*>(X_fp4_intl)[i];
    }
    for (int i = tid; i < (B << 5); i += 128) {
        reinterpret_cast<uint32_t*>(&sm.x.s_xs[0][0])[i] = reinterpret_cast<const uint32_t*>(X_sc)[i];
    }
    __syncthreads();

    const uint4* xw_u4 = reinterpret_cast<const uint4*>((grp < B) ? &sm.x.s_xw[grp][0] : &sm.x.s_xw[0][0]);
    const uint4* xs_u4 = reinterpret_cast<const uint4*>((grp < B) ? &sm.x.s_xs[grp][0] : &sm.x.s_xs[0][0]);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    #pragma unroll
    for (int ci = 0; ci < 2; ++ci) {
        int c256 = c256_0 + ci;
        uint4 sfa4 = (t4 == 0) ? sal_u4[c256] : (t4 == 1) ? sah_u4[c256] : make_uint4(0, 0, 0, 0);
        uint4 sfb4 = (t4 == 0) ? sbl_u4[c256] : (t4 == 1) ? sbh_u4[c256] : make_uint4(0, 0, 0, 0);
        uint4 sfc4 = has_c ? ((t4 == 0) ? scl_u4[c256] : (t4 == 1) ? sch_u4[c256] : make_uint4(0, 0, 0, 0)) : make_uint4(0, 0, 0, 0);
        uint4 sfx4 = (t4 == 0 && grp < B) ? xs_u4[c256] : make_uint4(0, 0, 0, 0);

        int idx0 = c256 * 8 + t4;
        uint4 wa0 = (ci == 0) ? p_wa0 : wal_u4[idx0];
        uint4 wa1 = (ci == 0) ? p_wa1 : wah_u4[idx0];
        uint4 wb0 = (ci == 0) ? p_wb0 : wbl_u4[idx0];
        uint4 wb1 = (ci == 0) ? p_wb1 : wbh_u4[idx0];
        uint4 xv0 = (grp < B) ? xw_u4[idx0] : make_uint4(0, 0, 0, 0);
        mma_m16n8k64_nvfp4(a0, a1, a2, a3, wa0.x, wa1.x, wa0.y, wa1.y, xv0.x, xv0.y, sfa4.x, sfx4.x);
        mma_m16n8k64_nvfp4(a0, a1, a2, a3, wa0.z, wa1.z, wa0.w, wa1.w, xv0.z, xv0.w, sfa4.y, sfx4.y);
        mma_m16n8k64_nvfp4(b0, b1, b2, b3, wb0.x, wb1.x, wb0.y, wb1.y, xv0.x, xv0.y, sfb4.x, sfx4.x);
        mma_m16n8k64_nvfp4(b0, b1, b2, b3, wb0.z, wb1.z, wb0.w, wb1.w, xv0.z, xv0.w, sfb4.y, sfx4.y);
        if (has_c) {
            uint4 wc0 = wcl_u4[idx0], wc1 = wch_u4[idx0];
            mma_m16n8k64_nvfp4(c0, c1, c2, c3, wc0.x, wc1.x, wc0.y, wc1.y, xv0.x, xv0.y, sfc4.x, sfx4.x);
            mma_m16n8k64_nvfp4(c0, c1, c2, c3, wc0.z, wc1.z, wc0.w, wc1.w, xv0.z, xv0.w, sfc4.y, sfx4.y);
        }

        int idx1 = idx0 + 4;
        wa0 = wal_u4[idx1]; wa1 = wah_u4[idx1];
        wb0 = wbl_u4[idx1]; wb1 = wbh_u4[idx1];
        uint4 xv1 = (grp < B) ? xw_u4[idx1] : make_uint4(0, 0, 0, 0);
        mma_m16n8k64_nvfp4(a0, a1, a2, a3, wa0.x, wa1.x, wa0.y, wa1.y, xv1.x, xv1.y, sfa4.z, sfx4.z);
        mma_m16n8k64_nvfp4(a0, a1, a2, a3, wa0.z, wa1.z, wa0.w, wa1.w, xv1.z, xv1.w, sfa4.w, sfx4.w);
        mma_m16n8k64_nvfp4(b0, b1, b2, b3, wb0.x, wb1.x, wb0.y, wb1.y, xv1.x, xv1.y, sfb4.z, sfx4.z);
        mma_m16n8k64_nvfp4(b0, b1, b2, b3, wb0.z, wb1.z, wb0.w, wb1.w, xv1.z, xv1.w, sfb4.w, sfx4.w);
        if (has_c) {
            uint4 wc0 = wcl_u4[idx1], wc1 = wch_u4[idx1];
            mma_m16n8k64_nvfp4(c0, c1, c2, c3, wc0.x, wc1.x, wc0.y, wc1.y, xv1.x, xv1.y, sfc4.z, sfx4.z);
            mma_m16n8k64_nvfp4(c0, c1, c2, c3, wc0.z, wc1.z, wc0.w, wc1.w, xv1.z, xv1.w, sfc4.w, sfx4.w);
        }
    }

    __syncthreads();
    int col0 = t4 * 2, col1 = t4 * 2 + 1;
    sm.s_red[warp_id][grp][col0]      = a0; sm.s_red[warp_id][grp][col1]      = a1;
    sm.s_red[warp_id][grp + 8][col0]  = a2; sm.s_red[warp_id][grp + 8][col1]  = a3;
    sm.s_red[warp_id][grp + 16][col0] = b0; sm.s_red[warp_id][grp + 16][col1] = b1;
    sm.s_red[warp_id][grp + 24][col0] = b2; sm.s_red[warp_id][grp + 24][col1] = b3;
    if (has_c) {
        sm.s_red[warp_id][grp + 32][col0] = c0; sm.s_red[warp_id][grp + 32][col1] = c1;
        sm.s_red[warp_id][grp + 40][col0] = c2; sm.s_red[warp_id][grp + 40][col1] = c3;
    }
    __syncthreads();

    const int n_rows = has_c ? 48 : 32;
    for (int r_loc = lane; r_loc < n_rows; r_loc += 32) {
        int r_out = row0 + r_loc;
        float ws2 = W_s2[r_out];
        for (int b = warp_id; b < B; b += 4) {
            float sum = ((sm.s_red[0][r_loc][b] + sm.s_red[1][r_loc][b])
                       + (sm.s_red[2][r_loc][b] + sm.s_red[3][r_loc][b])) * ws2 * X_s2[b];
            Y_bf16[(size_t)b * 12288 + r_out] = __float2bfloat16(sum);
        }
    }
    PDL_LAUNCH_DEPENDENTS();
}

// ----------------------------------------------------------------------------
// A2c. UNIFIED FAST HC W_up + Mix (v4): Reads TINY 2 KB hc_down_fp8/sc (32x LESS L2!)
//      + Prefetches ALL 2.1 MB W_up_fp8 BEFORE PDL_WAIT()
//      + ZERO-SPLIT, ZERO up_part2, ZERO W_up __threadfence(), ZERO atomicAdd
//      + Inline BF16 + FP16 + MXFP8 (64cta) + NVFP4 (64cta & 128cta)!
// ----------------------------------------------------------------------------
__global__ void k_hc_up_mix_fp8_nosplit_64cta_v4(
    const uint8_t* __restrict__ hc_down_fp8,   // [B, 256] (2 KB in L2!)
    const uint8_t* __restrict__ hc_down_sc,    // [B, 8]
    const uint8_t* __restrict__ W_up_fp8,      // [4, 2048, 256] interleaved
    const float* __restrict__ W_up_sc,         // [4, 2048]
    const __nv_bfloat16* __restrict__ normed,  // [B, 4, 2048]
    __nv_bfloat16* __restrict__ mixed_out,     // [B, 2048]
    int B,
    __half* __restrict__ out_f16 = nullptr,
    uint8_t* __restrict__ out_mxfp8_w = nullptr,
    uint8_t* __restrict__ out_mxfp8_s = nullptr,
    uint8_t* __restrict__ out_nvfp4_w = nullptr,
    uint8_t* __restrict__ out_nvfp4_s = nullptr,
    float* __restrict__ out_nvfp4_s2  = nullptr
) {
    union {
        struct {
            alignas(16) uint8_t s_x[8][256]; // 2 KB
            alignas(16) uint8_t s_xsc[8][8]; // 64 B
        } x;
        float s_u[4][8][32];                 // 4 KB
    } __shared__ sm;

    const int tid     = threadIdx.x; // 0..255
    const int warp_id = tid >> 5;    // 0..7
    const int lane    = tid & 31;
    const int d0      = blockIdx.x * 32;

    const int s    = warp_id >> 1;   // 0..3 stream
    const int h    = warp_id & 1;    // 0..1 half of 32 dims
    const int grp  = lane >> 2;
    const int t4   = lane & 3;
    const int d_lo = d0 + h * 16 + grp;
    const int d_hi = d_lo + 8;

    // 1. PREFETCH ALL 8 uint4s of W_up_fp8 + scales BEFORE PDL_WAIT()!
    const uint8_t* wl = W_up_fp8 + (size_t)(s * HIDDEN_SIZE + d_lo) * HC_LOWRANK;
    const uint8_t* wh = W_up_fp8 + (size_t)(s * HIDDEN_SIZE + d_hi) * HC_LOWRANK;
    uint4 w0 = reinterpret_cast<const uint4*>(wl)[t4];
    uint4 w1 = reinterpret_cast<const uint4*>(wh)[t4];
    uint4 w2 = reinterpret_cast<const uint4*>(wl + 64)[t4];
    uint4 w3 = reinterpret_cast<const uint4*>(wh + 64)[t4];
    uint4 w4 = reinterpret_cast<const uint4*>(wl + 128)[t4];
    uint4 w5 = reinterpret_cast<const uint4*>(wh + 128)[t4];
    uint4 w6 = reinterpret_cast<const uint4*>(wl + 192)[t4];
    uint4 w7 = reinterpret_cast<const uint4*>(wh + 192)[t4];
    float sc_lo = W_up_sc[s * HIDDEN_SIZE + d_lo];
    float sc_hi = W_up_sc[s * HIDDEN_SIZE + d_hi];

    PDL_WAIT();

    // 2. Load ONLY 2 KB hc_down_fp8 + 64 B hc_down_sc (<= 1 uint4 per thread!)
    const int total_u4 = B << 4;
    if (tid < total_u4) {
        int b = tid >> 4, off = tid & 15;
        reinterpret_cast<uint4*>(&sm.x.s_x[b][0])[off] =
            reinterpret_cast<const uint4*>(hc_down_fp8 + (size_t)b * HC_LOWRANK)[off];
    }
    if (tid < (B << 3)) {
        int b = tid >> 3, off = tid & 7;
        sm.x.s_xsc[b][off] = hc_down_sc[(size_t)b * (HC_LOWRANK >> 5) + off];
    }
    __syncthreads();

    // 3. 8x Native MXFP8 MMA directly from prefetched W_up_fp8 registers!
    const uint8_t* xr = (grp < B) ? &sm.x.s_x[grp][0] : &sm.x.s_x[0][0];
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    {
        uint32_t xs4 = (t4 == 0 && grp < B) ? *reinterpret_cast<const uint32_t*>(&sm.x.s_xsc[grp][0]) : 0x7F7F7F7Fu;
        uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(xr)[t4]      : make_uint2(0, 0);
        uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 32)[t4] : make_uint2(0, 0);
        uint2 xv2 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 64)[t4] : make_uint2(0, 0);
        uint2 xv3 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 96)[t4] : make_uint2(0, 0);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w0.x, w1.x, w0.y, w1.y, xv0.x, xv0.y, 127u, (xs4 >> 0)  & 0xFFu);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w0.z, w1.z, w0.w, w1.w, xv1.x, xv1.y, 127u, (xs4 >> 8)  & 0xFFu);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w2.x, w3.x, w2.y, w3.y, xv2.x, xv2.y, 127u, (xs4 >> 16) & 0xFFu);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w2.z, w3.z, w2.w, w3.w, xv3.x, xv3.y, 127u, (xs4 >> 24) & 0xFFu);
    }
    {
        uint32_t xs4 = (t4 == 0 && grp < B) ? *reinterpret_cast<const uint32_t*>(&sm.x.s_xsc[grp][4]) : 0x7F7F7F7Fu;
        uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 128)[t4] : make_uint2(0, 0);
        uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 160)[t4] : make_uint2(0, 0);
        uint2 xv2 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 192)[t4] : make_uint2(0, 0);
        uint2 xv3 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 224)[t4] : make_uint2(0, 0);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w4.x, w5.x, w4.y, w5.y, xv0.x, xv0.y, 127u, (xs4 >> 0)  & 0xFFu);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w4.z, w5.z, w4.w, w5.w, xv1.x, xv1.y, 127u, (xs4 >> 8)  & 0xFFu);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w6.x, w7.x, w6.y, w7.y, xv2.x, xv2.y, 127u, (xs4 >> 16) & 0xFFu);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w6.z, w7.z, w6.w, w7.w, xv3.x, xv3.y, 127u, (xs4 >> 24) & 0xFFu);
    }

    __syncthreads();
    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    if (c0 < B) { sm.s_u[s][c0][h * 16 + grp] = u0 * sc_lo; sm.s_u[s][c0][h * 16 + grp + 8] = u2 * sc_hi; }
    if (c1 < B) { sm.s_u[s][c1][h * 16 + grp] = u1 * sc_lo; sm.s_u[s][c1][h * 16 + grp + 8] = u3 * sc_hi; }
    __syncthreads();

    if (warp_id < B) {
        const int b = warp_id;
        const int d = d0 + lane;
        const __nv_bfloat16* np = normed + (size_t)b * HC_DIM + d;
        float sum = 0.0f;
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            sum = fmaf(sigmoid_f32(sm.s_u[st][b][lane]), __bfloat162float(np[st * HIDDEN_SIZE]), sum);
        }
        __nv_bfloat16 out_bf = __float2bfloat16(sum * 0.25f);
        size_t idx = (size_t)b * HIDDEN_SIZE + d;
        mixed_out[idx] = out_bf;
        float v = __bfloat162float(out_bf);
        if (out_f16 != nullptr) out_f16[idx] = __float2half(fminf(fmaxf(v, -65504.0f), 65504.0f));
        if (out_mxfp8_w != nullptr) warp_store_mxfp8(v, out_mxfp8_w, out_mxfp8_s, idx, idx >> 5, lane);
        if (out_nvfp4_w != nullptr) halfwarp16_store_nvfp4_intl(v, out_nvfp4_w, out_nvfp4_s, out_nvfp4_s2, b, B, d >> 4, HIDDEN_SIZE, lane & 15);
    }
    PDL_LAUNCH_DEPENDENTS();
}

__global__ void k_hc_up_mix_fp8_nosplit_128cta_v4(
    const uint8_t* __restrict__ hc_down_fp8,   // [B, 256] (2 KB in L2!)
    const uint8_t* __restrict__ hc_down_sc,    // [B, 8]
    const uint8_t* __restrict__ W_up_fp8,      // [4, 2048, 256] interleaved
    const float* __restrict__ W_up_sc,         // [4, 2048]
    const __nv_bfloat16* __restrict__ normed,  // [B, 4, 2048]
    __nv_bfloat16* __restrict__ mixed_out,     // [B, 2048]
    int B,
    __half* __restrict__ out_f16 = nullptr,
    uint8_t* __restrict__ out_nvfp4_w = nullptr,
    uint8_t* __restrict__ out_nvfp4_s = nullptr,
    float* __restrict__ out_nvfp4_s2  = nullptr
) {
    union {
        struct {
            alignas(16) uint8_t s_x[8][256]; // 2 KB
            alignas(16) uint8_t s_xsc[8][8]; // 64 B
        } x;
        float s_u[4][8][16];                 // 2 KB
    } __shared__ sm;

    const int tid     = threadIdx.x; // 0..127
    const int warp_id = tid >> 5;    // 0..3 = stream s
    const int lane    = tid & 31;
    const int d0      = blockIdx.x * 16;

    const int s    = warp_id;
    const int grp  = lane >> 2;
    const int t4   = lane & 3;
    const int d_lo = d0 + grp;
    const int d_hi = d_lo + 8;

    const uint8_t* wl = W_up_fp8 + (size_t)(s * HIDDEN_SIZE + d_lo) * HC_LOWRANK;
    const uint8_t* wh = W_up_fp8 + (size_t)(s * HIDDEN_SIZE + d_hi) * HC_LOWRANK;
    uint4 w0 = reinterpret_cast<const uint4*>(wl)[t4];
    uint4 w1 = reinterpret_cast<const uint4*>(wh)[t4];
    uint4 w2 = reinterpret_cast<const uint4*>(wl + 64)[t4];
    uint4 w3 = reinterpret_cast<const uint4*>(wh + 64)[t4];
    uint4 w4 = reinterpret_cast<const uint4*>(wl + 128)[t4];
    uint4 w5 = reinterpret_cast<const uint4*>(wh + 128)[t4];
    uint4 w6 = reinterpret_cast<const uint4*>(wl + 192)[t4];
    uint4 w7 = reinterpret_cast<const uint4*>(wh + 192)[t4];
    float sc_lo = W_up_sc[s * HIDDEN_SIZE + d_lo];
    float sc_hi = W_up_sc[s * HIDDEN_SIZE + d_hi];

    PDL_WAIT();
    const int total_u4 = B << 4;
    if (tid < total_u4) {
        int b = tid >> 4, off = tid & 15;
        reinterpret_cast<uint4*>(&sm.x.s_x[b][0])[off] =
            reinterpret_cast<const uint4*>(hc_down_fp8 + (size_t)b * HC_LOWRANK)[off];
    }
    if (tid < (B << 3)) {
        int b = tid >> 3, off = tid & 7;
        sm.x.s_xsc[b][off] = hc_down_sc[(size_t)b * (HC_LOWRANK >> 5) + off];
    }
    __syncthreads();

    const uint8_t* xr = (grp < B) ? &sm.x.s_x[grp][0] : &sm.x.s_x[0][0];
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    {
        uint32_t xs4 = (t4 == 0 && grp < B) ? *reinterpret_cast<const uint32_t*>(&sm.x.s_xsc[grp][0]) : 0x7F7F7F7Fu;
        uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(xr)[t4]      : make_uint2(0, 0);
        uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 32)[t4] : make_uint2(0, 0);
        uint2 xv2 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 64)[t4] : make_uint2(0, 0);
        uint2 xv3 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 96)[t4] : make_uint2(0, 0);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w0.x, w1.x, w0.y, w1.y, xv0.x, xv0.y, 127u, (xs4 >> 0)  & 0xFFu);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w0.z, w1.z, w0.w, w1.w, xv1.x, xv1.y, 127u, (xs4 >> 8)  & 0xFFu);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w2.x, w3.x, w2.y, w3.y, xv2.x, xv2.y, 127u, (xs4 >> 16) & 0xFFu);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w2.z, w3.z, w2.w, w3.w, xv3.x, xv3.y, 127u, (xs4 >> 24) & 0xFFu);
    }
    {
        uint32_t xs4 = (t4 == 0 && grp < B) ? *reinterpret_cast<const uint32_t*>(&sm.x.s_xsc[grp][4]) : 0x7F7F7F7Fu;
        uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 128)[t4] : make_uint2(0, 0);
        uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 160)[t4] : make_uint2(0, 0);
        uint2 xv2 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 192)[t4] : make_uint2(0, 0);
        uint2 xv3 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 224)[t4] : make_uint2(0, 0);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w4.x, w5.x, w4.y, w5.y, xv0.x, xv0.y, 127u, (xs4 >> 0)  & 0xFFu);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w4.z, w5.z, w4.w, w5.w, xv1.x, xv1.y, 127u, (xs4 >> 8)  & 0xFFu);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w6.x, w7.x, w6.y, w7.y, xv2.x, xv2.y, 127u, (xs4 >> 16) & 0xFFu);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w6.z, w7.z, w6.w, w7.w, xv3.x, xv3.y, 127u, (xs4 >> 24) & 0xFFu);
    }

    __syncthreads();
    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    if (c0 < B) { sm.s_u[s][c0][grp] = u0 * sc_lo; sm.s_u[s][c0][grp + 8] = u2 * sc_hi; }
    if (c1 < B) { sm.s_u[s][c1][grp] = u1 * sc_lo; sm.s_u[s][c1][grp + 8] = u3 * sc_hi; }
    __syncthreads();

    if ((warp_id << 1) < B) {
        const int b = tid >> 4, d_loc = tid & 15, d = d0 + d_loc;
        float v = 0.0f;
        if (b < B) {
            const __nv_bfloat16* np = normed + (size_t)b * HC_DIM + d;
            float sum = 0.0f;
            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                sum = fmaf(sigmoid_f32(sm.s_u[st][b][d_loc]), __bfloat162float(np[st * HIDDEN_SIZE]), sum);
            }
            __nv_bfloat16 out_bf = __float2bfloat16(sum * 0.25f);
            size_t idx = (size_t)b * HIDDEN_SIZE + d;
            mixed_out[idx] = out_bf;
            v = __bfloat162float(out_bf);
            if (out_f16 != nullptr) out_f16[idx] = __float2half(fminf(fmaxf(v, -65504.0f), 65504.0f));
        }
        if (out_nvfp4_w != nullptr) {
            halfwarp16_store_nvfp4_intl(v, out_nvfp4_w, out_nvfp4_s, out_nvfp4_s2, b, B, blockIdx.x, HIDDEN_SIZE, d_loc);
        }
    }
    PDL_LAUNCH_DEPENDENTS();
}

// ============================================================================
// WAVE 21 PHASE B: HEAD-MAJOR NATIVE FP8/INT4 TENSOR-CORE SPLIT-KV FLASHDECODING
//                  + EXACT jmeans-Attn LAZY-V SOFTMAX BLOCK SKIPPING!
// ============================================================================

// Exact 100%-lossless 4-bit sign-magnitude (bit3=sign, bits0..2=|q| in 0..7) -> FP8 E4M3!
// ONLY 6 hardware instructions (__byte_perm + sign-bit scatter) for 4 elements! ZERO memory!
__device__ __forceinline__ uint32_t int4x4_to_fp8x4(uint32_t nibs16) {
    uint32_t mag = __byte_perm(0x44403800u, 0x4E4C4A48u, nibs16 & 0x7777u);
    uint32_t sgn = ((nibs16 & 0x0008u) << 4)  | ((nibs16 & 0x0080u) << 8)
                 | ((nibs16 & 0x0800u) << 12) | ((nibs16 & 0x8000u) << 16);
    return mag | sgn;
}

// ----------------------------------------------------------------------------
// B1. jmeans-Attn Exact Sink+Recent Seed Pass (< 5 us!)
//     Evaluates exact Q * K^T / 16 on Sink [0..63] + Recent [max(64, max_t-127)..max_t]
//     to produce exact global lower bound seed_m[b, qh] <= m*(b, qh)!
//     Grid: dim3(2 /*kvh*/, B), Block: (256 = 8 warps = 1 warp per GQA head!)
// ----------------------------------------------------------------------------
template<int KV_MODE>
__global__ void k_qsa_seed_bounds(
    const __nv_bfloat16* __restrict__ q_in, // [B, 16, 256]
    const void* __restrict__ k_data,
    const void* __restrict__ k_sc,
    float* __restrict__ seed_m,             // [B, 16]
    const int* __restrict__ d_start_pos,
    int B, int kv_stride
) {
    __shared__ float s_k[8][256]; // 8 KB (8 tokens cooperatively loaded by 8 warps!)
    const int kvh  = blockIdx.x;  // 0..1
    const int b    = blockIdx.y;  // 0..B-1
    const int wid  = threadIdx.x >> 5; // 0..7 = GQA head h_loc
    const int lane = threadIdx.x & 31;
    const int qh   = kvh * 8 + wid;

    const int start_pos = d_start_pos[0];
    if (start_pos < 512) {
        if (lane == 0) seed_m[(size_t)b * 16 + qh] = -1e30f;
        return;
    }

    const int max_t = start_pos + b;
    // Load Q[b, qh, lane*8 .. +7] * SCALE into 8 registers ONCE!
    constexpr float SCALE = 0.0625f;
    uint4 q4 = reinterpret_cast<const uint4*>(q_in + ((size_t)b * 16 + qh) * 256)[lane];
    const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&q4);
    float qv[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(qp[j]);
        qv[j * 2 + 0] = f.x * SCALE;
        qv[j * 2 + 1] = f.y * SCALE;
    }

    float mlb = -1e30f;
    auto eval_range = [&](int r_start, int r_end) {
        for (int tb = r_start; tb < r_end; tb += 8) {
            int n_t = min(8, r_end - tb);
            if (wid < n_t) {
                float kv8[8];
                load_kv_vec8<KV_MODE>(k_data, k_sc, tb + wid, kvh, lane, kv8, kv_stride);
                #pragma unroll
                for (int j = 0; j < 8; ++j) s_k[wid][lane * 8 + j] = kv8[j];
            }
            __syncthreads();
            for (int t = 0; t < n_t; ++t) {
                float dot = 0.0f;
                const float* kp = &s_k[t][lane * 8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) dot = fmaf(qv[j], kp[j], dot);
                dot = warp_reduce_sum(dot);
                mlb = fmaxf(mlb, dot);
            }
            __syncthreads();
        }
    };

    // Sink [0..63] + Recent [max(64, max_t - 127) .. max_t]
    eval_range(0, 64);
    int rec_start = max(64, max_t - 127);
    eval_range(rec_start, max_t + 1);

    if (lane == 0) seed_m[(size_t)b * 16 + qh] = mlb;
}

// ----------------------------------------------------------------------------
// B2. BLACKWELL NATIVE FP8/INT4 TENSOR-CORE 255-SPLIT FLASHDECODING + jmeans-Attn LAZY-V!
//     Grid:  dim3(2 /*kvh*/, QSA_SPLIT_KV=255) = 510 CTAs (EXACT 3.00 WAVES on 170 SMs!)
//     Block: B_T==1 -> 128 threads (4 warps: 4 warps load KV, warps 0..1 compute QK^T/PV)
//            B_T> 1 -> 256 threads (8 warps: 4 Q-pairs [ALL 8 TOKS!] x 2 D-warps!)
//     - Head-Major Contiguous KV [2][kv_stride][dim] -> 32-tok bursts 100% coalesced!
//     - KV_MODE==1 (FP8): ZERO dequant! Scale-absorbed P_eff = P * v_sc -> mma_m16n8k32_fp8!
//     - KV_MODE==2 (INT4): Exact int4x4_to_fp8x4 LUT + per-32-dim scale -> mma_m16n8k32_fp8!
//     - jmeans-Attn Lazy-V: loads K ONLY first; if __syncthreads_and(rmax < m_bound - delta),
//       SKIPS ALL V GMEM loads (50% of KV!), expf, P quant, and PV MMA!
//     - Peak SMEM = 21.5 KB (B=8) / 14.5 KB (B=1) -> 3 CTAs/SM = 24 warps/SM!
// ----------------------------------------------------------------------------
template<int KV_MODE, int B_T>
__global__ void __launch_bounds__((B_T > 1) ? 256 : 128, (B_T > 1) ? 2 : 3)
k_qsa_splitkv_stage1_fp8tc_v2(
    const __nv_bfloat16* __restrict__ q_in,   // [B, 16, 256]
    const void* __restrict__ k_data,
    const void* __restrict__ k_sc,
    const void* __restrict__ v_data,
    const void* __restrict__ v_sc,
    const float* __restrict__ seed_m,         // [B, 16] jmeans-Attn lower bounds (nullable)
    float* __restrict__ split_o,              // [B, 16, QSA_SPLIT_KV, 256]
    float2* __restrict__ split_ml,            // [B, 16, QSA_SPLIT_KV]
    const int* __restrict__ d_start_pos,
    int B, int kv_stride, float lazy_margin   // e.g. 16.6355f (<1 FP32 ULP!) or 1e9f to disable
) {
    static_assert(KV_MODE == 1 || KV_MODE == 2, "fp8tc_v2 supports KV_MODE 1 (FP8) and 2 (INT4)");
    constexpr int N_QPAIR = (B_T > 1) ? 4 : 1;
    constexpr int N_WARPS = (B_T > 1) ? 8 : 4;

    union {
        alignas(16) uint8_t s_q_init[B_T][8][256];     // 2 KB (B=1) / 16 KB (B=8) init only
        struct {
            union {
                alignas(16) uint8_t s_k[32][264];      // 8,448 B (live during QK^T)
                alignas(16) uint8_t s_vt[2][128][36];  // 9,216 B (live ONLY during PV!)
            } u;
            alignas(16) float   s_sp[N_QPAIR][16][33]; // 2,112 B (B=1) / 8,448 B (B=8) (also holds e[32] for INT4!)
            alignas(16) uint8_t s_p[N_QPAIR][16][36];  //   576 B (B=1) / 2,304 B (B=8) (FP8 mode)
            alignas(16) float   s_al[N_QPAIR][8][4];   //   128 B (B=1) /   512 B (B=8)
            alignas(16) float   s_ksc[32];             //   128 B (FP8)
            alignas(16) float   s_vsc[32];             //   128 B (FP8)
            alignas(16) float   s_ksc4[32][8];         // 1,024 B (INT4)
            alignas(16) float   s_vsc4[32][8];         // 1,024 B (INT4)
        } kv;                                          // Total = 22.8 KB (B=8) / 14.3 KB (B=1)
        alignas(16) float s_out[N_QPAIR][8][128];      // 4 KB (B=1) / 16 KB (B=8) epilogue half-D
    } __shared__ sm;
    __shared__ float s_qsc[B_T][8];

    const int kvh     = blockIdx.x; // 0..1
    const int sp      = blockIdx.y; // 0..QSA_SPLIT_KV-1
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int grp     = lane >> 2;  // 0..7 = GQA head
    const int t4      = lane & 3;
    const int qh      = kvh * 8 + grp;

    const int start_pos = d_start_pos[0];
    const int total_kv  = start_pos + B;
    const int per_split = ((total_kv + QSA_SPLIT_KV - 1) / QSA_SPLIT_KV + 31) & ~31;
    const int t_start   = sp * per_split;
    const int t_end     = min(total_kv, t_start + per_split);

    const bool active_w = (B_T > 1) ? true : (warp_id < 2);
    const int q_pair    = (B_T > 1) ? (warp_id >> 1) : 0;
    const int d_grp     = warp_id & 1;
    const int b_lo      = (B_T > 1) ? (q_pair * 2) : 0;
    const int b_hi      = b_lo + 1;
    const bool valid_lo = active_w && (b_lo < B);
    const bool valid_hi = active_w && (B_T > 1) && (b_hi < B);

    if (t_start >= t_end) {
        if (active_w && d_grp == 0 && t4 == 0) {
            if (valid_lo) split_ml[((size_t)b_lo * 16 + qh) * QSA_SPLIT_KV + sp] = make_float2(-1e30f, 0.0f);
            if (valid_hi) split_ml[((size_t)b_hi * 16 + qh) * QSA_SPLIT_KV + sp] = make_float2(-1e30f, 0.0f);
        }
        return;
    }

    // 0. Cooperatively quantize all (B x 8) Q vectors to FP8 E4M3 + per-head scale!
    for (int idx = warp_id; idx < B * 8; idx += N_WARPS) {
        int bt    = idx >> 3;
        int h_loc = idx & 7;
        int h_abs = kvh * 8 + h_loc;
        uint4 q4 = reinterpret_cast<const uint4*>(q_in + ((size_t)bt * 16 + h_abs) * 256)[lane];
        const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&q4);
        float qf[8], qm = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(qp[j]);
            qf[j * 2 + 0] = f.x; qf[j * 2 + 1] = f.y;
            qm = fmaxf(qm, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xFFFFFFFFu, qm, off));
        float qsc = fmaxf(qm * (1.0f / 448.0f), 1e-12f);
        float inv = 1.0f / qsc;
        alignas(8) uint16_t p16[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            p16[j] = __nv_cvt_float2_to_fp8x2(make_float2(qf[j * 2] * inv, qf[j * 2 + 1] * inv), __NV_SATFINITE, __NV_E4M3);
        }
        *reinterpret_cast<uint2*>(&sm.s_q_init[bt][h_loc][lane * 8]) = *reinterpret_cast<const uint2*>(p16);
        if (lane == 0) s_qsc[bt][h_loc] = qsc;
    }
    __syncthreads();

    constexpr float SCALE = 0.0625f;
    const float qsc_lo = valid_lo ? (s_qsc[b_lo][grp] * SCALE) : 0.0f;
    const float qsc_hi = valid_hi ? (s_qsc[b_hi][grp] * SCALE) : 0.0f;
    const int max_t_lo = valid_lo ? (start_pos + b_lo) : -1;
    const int max_t_hi = valid_hi ? (start_pos + b_hi) : -1;

    uint32_t qa[4][4];
    if (active_w) {
        #pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            int ko = d_grp * 128 + ki * 32;
            qa[ki][0] = valid_lo ? *reinterpret_cast<const uint32_t*>(&sm.s_q_init[b_lo][grp][ko + t4 * 4])      : 0u;
            qa[ki][1] = valid_hi ? *reinterpret_cast<const uint32_t*>(&sm.s_q_init[b_hi][grp][ko + t4 * 4])      : 0u;
            qa[ki][2] = valid_lo ? *reinterpret_cast<const uint32_t*>(&sm.s_q_init[b_lo][grp][ko + 16 + t4 * 4]) : 0u;
            qa[ki][3] = valid_hi ? *reinterpret_cast<const uint32_t*>(&sm.s_q_init[b_hi][grp][ko + 16 + t4 * 4]) : 0u;
        }
    }
    __syncthreads(); // sm.s_q_init is now DEAD!

    // Exact jmeans-Attn lower bounds (separate from split-local m_lo/m_hi!)
    const float lazy_delta = (seed_m != nullptr && lazy_margin < 1e6f) ? (logf((float)total_kv) + lazy_margin) : 1e9f;
    float mb_lo = (valid_lo && seed_m != nullptr) ? seed_m[(size_t)b_lo * 16 + qh] : -1e30f;
    float mb_hi = (valid_hi && seed_m != nullptr) ? seed_m[(size_t)b_hi * 16 + qh] : -1e30f;

    float m_lo = -1e30f, l_lo = 0.0f;
    float m_hi = -1e30f, l_hi = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
    }

    const int d_warp = lane >> 4;
    const int d_loc0 = (lane & 15) * 8;
    const size_t kvh_off = (size_t)kvh * kv_stride;

    const uint8_t* k_u8   = reinterpret_cast<const uint8_t*>(k_data);
    const uint8_t* v_u8   = reinterpret_cast<const uint8_t*>(v_data);
    const float*   k_f32s = reinterpret_cast<const float*>(k_sc);
    const float*   v_f32s = reinterpret_cast<const float*>(v_sc);
    const __half*  k_f16s = reinterpret_cast<const __half*>(k_sc);
    const __half*  v_f16s = reinterpret_cast<const __half*>(v_sc);

    for (int tb = t_start; tb < t_end; tb += 32) {
        const int n_t = min(32, t_end - tb);

        // 1. LOAD K ONLY (Head-Major Contiguous! ZERO V loaded until Lazy-V test passes!)
        if constexpr (KV_MODE == 1) {
            for (int t_loc = warp_id; t_loc < 32; t_loc += N_WARPS) {
                if (t_loc < n_t) {
                    size_t tok = kvh_off + (tb + t_loc);
                    *reinterpret_cast<uint2*>(&sm.kv.u.s_k[t_loc][lane * 8]) =
                        reinterpret_cast<const uint2*>(k_u8 + tok * 256)[lane];
                    if (lane == 0) sm.kv.s_ksc[t_loc] = k_f32s[tok];
                } else {
                    *reinterpret_cast<uint2*>(&sm.kv.u.s_k[t_loc][lane * 8]) = make_uint2(0u, 0u);
                    if (lane == 0) sm.kv.s_ksc[t_loc] = 0.0f;
                }
            }
        } else {
            // KV_MODE == 2 (INT4 -> Exact FP8 E4M3 via register LUT, ZERO float dequant!)
            for (int t_loc = warp_id; t_loc < 32; t_loc += N_WARPS) {
                if (t_loc < n_t) {
                    size_t tok = kvh_off + (tb + t_loc);
                    uint32_t pk = reinterpret_cast<const uint32_t*>(k_u8 + tok * 128)[lane];
                    uint32_t lo = int4x4_to_fp8x4(pk & 0xFFFFu);
                    uint32_t hi = int4x4_to_fp8x4(pk >> 16);
                    *reinterpret_cast<uint2*>(&sm.kv.u.s_k[t_loc][lane * 8]) = make_uint2(lo, hi);
                    if (lane < 8) sm.kv.s_ksc4[t_loc][lane] = __half2float(k_f16s[tok * 8 + lane]);
                } else {
                    *reinterpret_cast<uint2*>(&sm.kv.u.s_k[t_loc][lane * 8]) = make_uint2(0u, 0u);
                    if (lane < 8) sm.kv.s_ksc4[t_loc][lane] = 0.0f;
                }
            }
        }
        __syncthreads();

        // 2. Native Blackwell FP8 Tensor-Core QK^T!
        float ps[4][4] = {{0}};
        if (active_w) {
            if constexpr (KV_MODE == 1) {
                #pragma unroll
                for (int ki = 0; ki < 4; ++ki) {
                    int ko = d_grp * 128 + ki * 32;
                    #pragma unroll
                    for (int nb = 0; nb < 4; ++nb) {
                        int kr = nb * 8 + grp;
                        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.u.s_k[kr][ko + t4 * 4]);
                        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.u.s_k[kr][ko + 16 + t4 * 4]);
                        mma_m16n8k32_fp8(ps[nb][0], ps[nb][1], ps[nb][2], ps[nb][3],
                                         qa[ki][0], qa[ki][1], qa[ki][2], qa[ki][3], b0, b1);
                    }
                }
            } else {
                // Group-32 INT4 exact dot product: each ki=0..3 IS 1 exact 32-dim scale group!
                #pragma unroll
                for (int ki = 0; ki < 4; ++ki) {
                    int ko = d_grp * 128 + ki * 32;
                    int g  = d_grp * 4 + ki;
                    #pragma unroll
                    for (int nb = 0; nb < 4; ++nb) {
                        int kr = nb * 8 + grp;
                        int c0 = nb * 8 + t4 * 2, c1 = c0 + 1;
                        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.u.s_k[kr][ko + t4 * 4]);
                        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.u.s_k[kr][ko + 16 + t4 * 4]);
                        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                        mma_m16n8k32_fp8(t0, t1, t2, t3, qa[ki][0], qa[ki][1], qa[ki][2], qa[ki][3], b0, b1);
                        float ks0 = sm.kv.s_ksc4[c0][g], ks1 = sm.kv.s_ksc4[c1][g];
                        ps[nb][0] = fmaf(t0, ks0, ps[nb][0]);
                        ps[nb][1] = fmaf(t1, ks1, ps[nb][1]);
                        ps[nb][2] = fmaf(t2, ks0, ps[nb][2]);
                        ps[nb][3] = fmaf(t3, ks1, ps[nb][3]);
                    }
                }
            }
            if (d_grp == 1) {
                #pragma unroll
                for (int nb = 0; nb < 4; ++nb) {
                    int c0 = nb * 8 + t4 * 2;
                    sm.kv.s_sp[q_pair][grp][c0 + 0]     = ps[nb][0];
                    sm.kv.s_sp[q_pair][grp][c0 + 1]     = ps[nb][1];
                    sm.kv.s_sp[q_pair][grp + 8][c0 + 0] = ps[nb][2];
                    sm.kv.s_sp[q_pair][grp + 8][c0 + 1] = ps[nb][3];
                }
            }
        }
        __syncthreads();

        // 3. Score combine + Exact jmeans-Attn Lazy-V Block Skip Test!
        float slo[4][2], shi[4][2];
        float rmax_lo = -1e30f, rmax_hi = -1e30f;
        bool my_skip = true;
        if (active_w && d_grp == 0) {
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                int c0 = nb * 8 + t4 * 2, c1 = c0 + 1;
                int kv0 = tb + c0, kv1 = tb + c1;
                float ksc0 = (KV_MODE == 1) ? sm.kv.s_ksc[c0] : 1.0f;
                float ksc1 = (KV_MODE == 1) ? sm.kv.s_ksc[c1] : 1.0f;
                float d00 = (ps[nb][0] + sm.kv.s_sp[q_pair][grp][c0])     * qsc_lo * ksc0;
                float d01 = (ps[nb][1] + sm.kv.s_sp[q_pair][grp][c1])     * qsc_lo * ksc1;
                float d10 = (ps[nb][2] + sm.kv.s_sp[q_pair][grp + 8][c0]) * qsc_hi * ksc0;
                float d11 = (ps[nb][3] + sm.kv.s_sp[q_pair][grp + 8][c1]) * qsc_hi * ksc1;
                slo[nb][0] = (kv0 <= max_t_lo && kv0 < t_end) ? d00 : -1e30f;
                slo[nb][1] = (kv1 <= max_t_lo && kv1 < t_end) ? d01 : -1e30f;
                shi[nb][0] = (kv0 <= max_t_hi && kv0 < t_end) ? d10 : -1e30f;
                shi[nb][1] = (kv1 <= max_t_hi && kv1 < t_end) ? d11 : -1e30f;
                rmax_lo = fmaxf(rmax_lo, fmaxf(slo[nb][0], slo[nb][1]));
                rmax_hi = fmaxf(rmax_hi, fmaxf(shi[nb][0], shi[nb][1]));
            }
            rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 1));
            rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 2));
            rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xFFFFFFFFu, rmax_hi, 1));
            rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xFFFFFFFFu, rmax_hi, 2));
            mb_lo = fmaxf(mb_lo, rmax_lo);
            mb_hi = fmaxf(mb_hi, rmax_hi);

            bool skip_lo = (!valid_lo) || (rmax_lo <= -1e29f) || (rmax_lo < mb_lo - lazy_delta);
            bool skip_hi = (!valid_hi) || (rmax_hi <= -1e29f) || (rmax_hi < mb_hi - lazy_delta);
            my_skip = skip_lo && skip_hi;
        }
        // Hardware CTA-wide consensus! If TRUE -> SKIP V GMEM load + expf + P quant + PV MMA!
        if (__syncthreads_and(my_skip)) {
            continue;
        }

        // 4. ONLY REACHED IF AT LEAST 1 QUERY NEEDS THIS BLOCK: Load V (reusing s_k SMEM!)
        if constexpr (KV_MODE == 1) {
            for (int t_loc = warp_id; t_loc < 32; t_loc += N_WARPS) {
                if (t_loc < n_t) {
                    size_t tok = kvh_off + (tb + t_loc);
                    uint2 v8 = reinterpret_cast<const uint2*>(v_u8 + tok * 256)[lane];
                    const uint8_t* vb = reinterpret_cast<const uint8_t*>(&v8);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) sm.kv.u.s_vt[d_warp][d_loc0 + j][t_loc] = vb[j];
                    if (lane == 0) sm.kv.s_vsc[t_loc] = v_f32s[tok];
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) sm.kv.u.s_vt[d_warp][d_loc0 + j][t_loc] = 0u;
                    if (lane == 0) sm.kv.s_vsc[t_loc] = 0.0f;
                }
            }
        } else {
            for (int t_loc = warp_id; t_loc < 32; t_loc += N_WARPS) {
                if (t_loc < n_t) {
                    size_t tok = kvh_off + (tb + t_loc);
                    uint32_t pk = reinterpret_cast<const uint32_t*>(v_u8 + tok * 128)[lane];
                    uint32_t v2[2] = { int4x4_to_fp8x4(pk & 0xFFFFu), int4x4_to_fp8x4(pk >> 16) };
                    const uint8_t* vb = reinterpret_cast<const uint8_t*>(v2);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) sm.kv.u.s_vt[d_warp][d_loc0 + j][t_loc] = vb[j];
                    if (lane < 8) sm.kv.s_vsc4[t_loc][lane] = __half2float(v_f16s[tok * 8 + lane]);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) sm.kv.u.s_vt[d_warp][d_loc0 + j][t_loc] = 0u;
                    if (lane < 8) sm.kv.s_vsc4[t_loc][lane] = 0.0f;
                }
            }
        }
        __syncthreads();

        // 5. Online Softmax + Native FP8 Tensor-Core PV!
        if constexpr (KV_MODE == 1) {
            if (active_w && d_grp == 0) {
                bool has_lo = (rmax_lo > -1e29f);
                bool has_hi = (rmax_hi > -1e29f);
                float nm_lo = has_lo ? fmaxf(m_lo, rmax_lo) : m_lo;
                float nm_hi = has_hi ? fmaxf(m_hi, rmax_hi) : m_hi;
                float alpha_lo = has_lo ? ((l_lo > 0.0f) ? __expf(m_lo - nm_lo) : 0.0f) : 1.0f;
                float alpha_hi = has_hi ? ((l_hi > 0.0f) ? __expf(m_hi - nm_hi) : 0.0f) : 1.0f;

                float rsum_lo = 0.0f, rsum_hi = 0.0f, pmax_lo = 0.0f, pmax_hi = 0.0f;
                #pragma unroll
                for (int nb = 0; nb < 4; ++nb) {
                    int c0 = nb * 8 + t4 * 2, c1 = c0 + 1;
                    float vsc0 = sm.kv.s_vsc[c0], vsc1 = sm.kv.s_vsc[c1];
                    float e00 = (has_lo && slo[nb][0] > -1e29f) ? __expf(slo[nb][0] - nm_lo) : 0.0f;
                    float e01 = (has_lo && slo[nb][1] > -1e29f) ? __expf(slo[nb][1] - nm_lo) : 0.0f;
                    float e10 = (has_hi && shi[nb][0] > -1e29f) ? __expf(shi[nb][0] - nm_hi) : 0.0f;
                    float e11 = (has_hi && shi[nb][1] > -1e29f) ? __expf(shi[nb][1] - nm_hi) : 0.0f;
                    rsum_lo += e00 + e01; rsum_hi += e10 + e11;
                    slo[nb][0] = e00 * vsc0; slo[nb][1] = e01 * vsc1;
                    shi[nb][0] = e10 * vsc0; shi[nb][1] = e11 * vsc1;
                    pmax_lo = fmaxf(pmax_lo, fmaxf(slo[nb][0], slo[nb][1]));
                    pmax_hi = fmaxf(pmax_hi, fmaxf(shi[nb][0], shi[nb][1]));
                }
                rsum_lo += __shfl_xor_sync(0xFFFFFFFFu, rsum_lo, 1);
                rsum_lo += __shfl_xor_sync(0xFFFFFFFFu, rsum_lo, 2);
                rsum_hi += __shfl_xor_sync(0xFFFFFFFFu, rsum_hi, 1);
                rsum_hi += __shfl_xor_sync(0xFFFFFFFFu, rsum_hi, 2);
                if (has_lo) { l_lo = fmaf(l_lo, alpha_lo, rsum_lo); m_lo = nm_lo; }
                if (has_hi) { l_hi = fmaf(l_hi, alpha_hi, rsum_hi); m_hi = nm_hi; }

                pmax_lo = fmaxf(pmax_lo, __shfl_xor_sync(0xFFFFFFFFu, pmax_lo, 1));
                pmax_lo = fmaxf(pmax_lo, __shfl_xor_sync(0xFFFFFFFFu, pmax_lo, 2));
                pmax_hi = fmaxf(pmax_hi, __shfl_xor_sync(0xFFFFFFFFu, pmax_hi, 1));
                pmax_hi = fmaxf(pmax_hi, __shfl_xor_sync(0xFFFFFFFFu, pmax_hi, 2));
                float psc_lo = fmaxf(pmax_lo * (1.0f / 448.0f), 1e-12f);
                float psc_hi = fmaxf(pmax_hi * (1.0f / 448.0f), 1e-12f);
                float inv_plo = (pmax_lo > 0.0f) ? (1.0f / psc_lo) : 0.0f;
                float inv_phi = (pmax_hi > 0.0f) ? (1.0f / psc_hi) : 0.0f;
                #pragma unroll
                for (int nb = 0; nb < 4; ++nb) {
                    int c0 = nb * 8 + t4 * 2;
                    *reinterpret_cast<uint16_t*>(&sm.kv.s_p[q_pair][grp][c0]) =
                        __nv_cvt_float2_to_fp8x2(make_float2(slo[nb][0] * inv_plo, slo[nb][1] * inv_plo), __NV_SATFINITE, __NV_E4M3);
                    *reinterpret_cast<uint16_t*>(&sm.kv.s_p[q_pair][grp + 8][c0]) =
                        __nv_cvt_float2_to_fp8x2(make_float2(shi[nb][0] * inv_phi, shi[nb][1] * inv_phi), __NV_SATFINITE, __NV_E4M3);
                }
                if (t4 == 0) {
                    sm.kv.s_al[q_pair][grp][0] = alpha_lo;
                    sm.kv.s_al[q_pair][grp][1] = alpha_hi;
                    sm.kv.s_al[q_pair][grp][2] = psc_lo;
                    sm.kv.s_al[q_pair][grp][3] = psc_hi;
                }
            }
            __syncthreads();

            if (active_w) {
                float alpha_lo = sm.kv.s_al[q_pair][grp][0];
                float alpha_hi = sm.kv.s_al[q_pair][grp][1];
                float psc_lo   = sm.kv.s_al[q_pair][grp][2];
                float psc_hi   = sm.kv.s_al[q_pair][grp][3];
                uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_p[q_pair][grp][t4 * 4]);
                uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_p[q_pair][grp + 8][t4 * 4]);
                uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_p[q_pair][grp][16 + t4 * 4]);
                uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_p[q_pair][grp + 8][16 + t4 * 4]);
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    int dv = dt * 8 + grp;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.u.s_vt[d_grp][dv][t4 * 4]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.u.s_vt[d_grp][dv][16 + t4 * 4]);
                    mma_m16n8k32_fp8(t0, t1, t2, t3, pa0, pa1, pa2, pa3, b0, b1);
                    o[dt][0] = fmaf(t0, psc_lo, o[dt][0] * alpha_lo);
                    o[dt][1] = fmaf(t1, psc_lo, o[dt][1] * alpha_lo);
                    o[dt][2] = fmaf(t2, psc_hi, o[dt][2] * alpha_hi);
                    o[dt][3] = fmaf(t3, psc_hi, o[dt][3] * alpha_hi);
                }
            }
        } else {
            // KV_MODE == 2 (INT4): Exact per-32-dim scale absorption in registers!
            if (active_w && d_grp == 0) {
                bool has_lo = (rmax_lo > -1e29f);
                bool has_hi = (rmax_hi > -1e29f);
                float nm_lo = has_lo ? fmaxf(m_lo, rmax_lo) : m_lo;
                float nm_hi = has_hi ? fmaxf(m_hi, rmax_hi) : m_hi;
                float alpha_lo = has_lo ? ((l_lo > 0.0f) ? __expf(m_lo - nm_lo) : 0.0f) : 1.0f;
                float alpha_hi = has_hi ? ((l_hi > 0.0f) ? __expf(m_hi - nm_hi) : 0.0f) : 1.0f;
                float rsum_lo = 0.0f, rsum_hi = 0.0f;
                #pragma unroll
                for (int nb = 0; nb < 4; ++nb) {
                    int c0 = nb * 8 + t4 * 2, c1 = c0 + 1;
                    float e00 = (has_lo && slo[nb][0] > -1e29f) ? __expf(slo[nb][0] - nm_lo) : 0.0f;
                    float e01 = (has_lo && slo[nb][1] > -1e29f) ? __expf(slo[nb][1] - nm_lo) : 0.0f;
                    float e10 = (has_hi && shi[nb][0] > -1e29f) ? __expf(shi[nb][0] - nm_hi) : 0.0f;
                    float e11 = (has_hi && shi[nb][1] > -1e29f) ? __expf(shi[nb][1] - nm_hi) : 0.0f;
                    rsum_lo += e00 + e01; rsum_hi += e10 + e11;
                    sm.kv.s_sp[q_pair][grp][c0]     = e00;
                    sm.kv.s_sp[q_pair][grp][c1]     = e01;
                    sm.kv.s_sp[q_pair][grp + 8][c0] = e10;
                    sm.kv.s_sp[q_pair][grp + 8][c1] = e11;
                }
                rsum_lo += __shfl_xor_sync(0xFFFFFFFFu, rsum_lo, 1);
                rsum_lo += __shfl_xor_sync(0xFFFFFFFFu, rsum_lo, 2);
                rsum_hi += __shfl_xor_sync(0xFFFFFFFFu, rsum_hi, 1);
                rsum_hi += __shfl_xor_sync(0xFFFFFFFFu, rsum_hi, 2);
                if (has_lo) { l_lo = fmaf(l_lo, alpha_lo, rsum_lo); m_lo = nm_lo; }
                if (has_hi) { l_hi = fmaf(l_hi, alpha_hi, rsum_hi); m_hi = nm_hi; }
                if (t4 == 0) {
                    sm.kv.s_al[q_pair][grp][0] = alpha_lo;
                    sm.kv.s_al[q_pair][grp][1] = alpha_hi;
                }
            }
            __syncthreads();

            if (active_w) {
                float alpha_lo = sm.kv.s_al[q_pair][grp][0];
                float alpha_hi = sm.kv.s_al[q_pair][grp][1];
                int k0 = t4 * 4, k1 = 16 + t4 * 4;
                #pragma unroll
                for (int g4 = 0; g4 < 4; ++g4) {
                    int g = d_grp * 4 + g4;
                    float pl0[4], pl1[4], ph0[4], ph1[4];
                    float pmax_lo = 0.0f, pmax_hi = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float vs0 = sm.kv.s_vsc4[k0 + j][g];
                        float vs1 = sm.kv.s_vsc4[k1 + j][g];
                        pl0[j] = sm.kv.s_sp[q_pair][grp][k0 + j]     * vs0;
                        pl1[j] = sm.kv.s_sp[q_pair][grp][k1 + j]     * vs1;
                        ph0[j] = sm.kv.s_sp[q_pair][grp + 8][k0 + j] * vs0;
                        ph1[j] = sm.kv.s_sp[q_pair][grp + 8][k1 + j] * vs1;
                        pmax_lo = fmaxf(pmax_lo, fmaxf(pl0[j], pl1[j]));
                        pmax_hi = fmaxf(pmax_hi, fmaxf(ph0[j], ph1[j]));
                    }
                    pmax_lo = fmaxf(pmax_lo, __shfl_xor_sync(0xFFFFFFFFu, pmax_lo, 1));
                    pmax_lo = fmaxf(pmax_lo, __shfl_xor_sync(0xFFFFFFFFu, pmax_lo, 2));
                    pmax_hi = fmaxf(pmax_hi, __shfl_xor_sync(0xFFFFFFFFu, pmax_hi, 1));
                    pmax_hi = fmaxf(pmax_hi, __shfl_xor_sync(0xFFFFFFFFu, pmax_hi, 2));
                    float psc_lo = fmaxf(pmax_lo * (1.0f / 448.0f), 1e-12f);
                    float psc_hi = fmaxf(pmax_hi * (1.0f / 448.0f), 1e-12f);
                    float inv_plo = (pmax_lo > 0.0f) ? (1.0f / psc_lo) : 0.0f;
                    float inv_phi = (pmax_hi > 0.0f) ? (1.0f / psc_hi) : 0.0f;

                    auto pack4_fp8 = [](float a, float b, float c, float d, float inv) -> uint32_t {
                        uint16_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a * inv, b * inv), __NV_SATFINITE, __NV_E4M3);
                        uint16_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c * inv, d * inv), __NV_SATFINITE, __NV_E4M3);
                        return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
                    };
                    uint32_t pa0 = pack4_fp8(pl0[0], pl0[1], pl0[2], pl0[3], inv_plo);
                    uint32_t pa1 = pack4_fp8(ph0[0], ph0[1], ph0[2], ph0[3], inv_phi);
                    uint32_t pa2 = pack4_fp8(pl1[0], pl1[1], pl1[2], pl1[3], inv_plo);
                    uint32_t pa3 = pack4_fp8(ph1[0], ph1[1], ph1[2], ph1[3], inv_phi);

                    #pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        int dt = g4 * 4 + sub;
                        int dv = dt * 8 + grp;
                        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.u.s_vt[d_grp][dv][t4 * 4]);
                        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.u.s_vt[d_grp][dv][16 + t4 * 4]);
                        mma_m16n8k32_fp8(t0, t1, t2, t3, pa0, pa1, pa2, pa3, b0, b1);
                        o[dt][0] = fmaf(t0, psc_lo, o[dt][0] * alpha_lo);
                        o[dt][1] = fmaf(t1, psc_lo, o[dt][1] * alpha_lo);
                        o[dt][2] = fmaf(t2, psc_hi, o[dt][2] * alpha_hi);
                        o[dt][3] = fmaf(t3, psc_hi, o[dt][3] * alpha_hi);
                    }
                }
            }
        }
        __syncthreads();
    }

    // 6. Epilogue: store split_ml and coalesced float4 split_o (half-D staging = 16 KB SMEM!)
    if (active_w && d_grp == 0 && t4 == 0) {
        if (valid_lo) split_ml[((size_t)b_lo * 16 + qh) * QSA_SPLIT_KV + sp] = make_float2(m_lo, l_lo);
        if (valid_hi) split_ml[((size_t)b_hi * 16 + qh) * QSA_SPLIT_KV + sp] = make_float2(m_hi, l_hi);
    }
    __syncthreads(); // sm.kv is now DEAD -> reuse as sm.s_out[N_QPAIR][8][128]!

    const int n_tok = (B_T > 1) ? 2 : 1;
    for (int tok_i = 0; tok_i < n_tok; ++tok_i) {
        int b = (tok_i == 0) ? b_lo : b_hi;
        bool valid = (tok_i == 0) ? valid_lo : valid_hi;
        for (int dh = 0; dh < 2; ++dh) {
            if (valid && d_grp == dh) {
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    int d_loc = dt * 8 + t4 * 2;
                    sm.s_out[q_pair][grp][d_loc + 0] = (tok_i == 0) ? o[dt][0] : o[dt][2];
                    sm.s_out[q_pair][grp][d_loc + 1] = (tok_i == 0) ? o[dt][1] : o[dt][3];
                }
            }
            __syncthreads();
            if (valid) {
                for (int h_loc = d_grp; h_loc < 8; h_loc += 2) {
                    int h_abs = kvh * 8 + h_loc;
                    float4* dst4 = reinterpret_cast<float4*>(
                        split_o + (((size_t)b * 16 + h_abs) * QSA_SPLIT_KV + sp) * 256 + dh * 128
                    );
                    const float4* src4 = reinterpret_cast<const float4*>(&sm.s_out[q_pair][h_loc][0]);
                    dst4[lane] = src4[lane];
                }
            }
            __syncthreads();
        }
    }
}

// ----------------------------------------------------------------------------
// B3. Dynamic Active-Split QSA Stage 2 Reduce (supports QSA_SPLIT_KV = 255 with
//     ZERO short-context overhead + Inline MXFP8 OR Inline NVFP4!)
//     Grid: dim3(B, 16), Block: (256)
// ----------------------------------------------------------------------------
template<int N_SPLITS = QSA_SPLIT_KV, int ALIGN = 32>
__global__ void k_qsa_splitkv_reduce_w21_dyn(
    const float* __restrict__ split_o,          // [B, 16, N_SPLITS, 256]
    const float2* __restrict__ split_ml,        // [B, 16, N_SPLITS]
    const __nv_bfloat16* __restrict__ gate_in,  // [B, 16, 256]
    const int* __restrict__ d_start_pos,
    int B,
    __nv_bfloat16* __restrict__ attn_out,       // [B, 4096]
    uint8_t* __restrict__ mxfp8_w,
    uint8_t* __restrict__ mxfp8_s,
    uint8_t* __restrict__ nvfp4_w,
    uint8_t* __restrict__ nvfp4_s,
    float*   __restrict__ nvfp4_s2
) {
    const int b    = blockIdx.x;
    const int h    = blockIdx.y; // 0..15
    const int tid  = threadIdx.x; // 0..255
    const int lane = tid & 31;

    __shared__ float s_m[N_SPLITS];
    __shared__ float s_l[N_SPLITS];
    __shared__ float s_fac[N_SPLITS];
    __shared__ float s_inv_gl;

    PDL_WAIT();
    const int total_kv = d_start_pos[0] + B;
    const int per_sp   = ((total_kv + N_SPLITS - 1) / N_SPLITS + (ALIGN - 1)) & ~(ALIGN - 1);
    const int n_act    = min(N_SPLITS, (total_kv + per_sp - 1) / per_sp);

    const float2* ml_base = split_ml + ((size_t)b * 16 + h) * N_SPLITS;
    if (tid < n_act) {
        float2 ml = ml_base[tid];
        s_m[tid] = ml.x;
        s_l[tid] = ml.y;
    }
    __syncthreads();

    if (tid < 32) {
        float gm = -1e30f;
        for (int idx = tid; idx < n_act; idx += 32) {
            if (s_l[idx] > 0.0f) gm = fmaxf(gm, s_m[idx]);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xFFFFFFFFu, gm, off));
        float gl = 0.0f;
        for (int idx = tid; idx < n_act; idx += 32) {
            float f = (s_l[idx] > 0.0f) ? __expf(s_m[idx] - gm) : 0.0f;
            s_fac[idx] = f;
            gl += s_l[idx] * f;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) gl += __shfl_xor_sync(0xFFFFFFFFu, gl, off);
        if (tid == 0) s_inv_gl = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    }
    __syncthreads();

    const float* o_base = split_o + ((size_t)b * 16 + h) * N_SPLITS * 256 + tid;
    float go = 0.0f;
    for (int sp = 0; sp < n_act; ++sp) {
        float fac = s_fac[sp];
        if (fac > 0.0f) go = fmaf(o_base[(size_t)sp * 256], fac, go);
    }
    float g = sigmoid_f32(__bfloat162float(gate_in[((size_t)b * 16 + h) * 256 + tid]));
    __nv_bfloat16 out_bf16 = __float2bfloat16(go * s_inv_gl * g);
    size_t idx = (size_t)b * ATTN_Q_DIM + h * 256 + tid;
    if (nvfp4_w != nullptr) {
        halfwarp16_store_nvfp4_intl(__bfloat162float(out_bf16), nvfp4_w, nvfp4_s, nvfp4_s2,
                                    b, b + 1, h * 16 + (tid >> 4), ATTN_Q_DIM, tid & 15);
    } else if (mxfp8_w != nullptr) {
        warp_store_mxfp8(__bfloat162float(out_bf16), mxfp8_w, mxfp8_s, idx, idx >> 5, lane);
    } else {
        attn_out[idx] = out_bf16;
    }
    PDL_LAUNCH_DEPENDENTS();
}

// ----------------------------------------------------------------------------
// B4. ZERO-SPILL 4-D-WARP HIGH-OCCUPANCY NATIVE FP8/INT4 TC SPLIT-KV v3!
//     Grid:  dim3(2 /*kvh*/, QSA_SPLIT_KV=170) = 340 CTAs (EXACT 2.00 WAVES on 170 SMs!)
//     Block: B_T==1 -> 128 threads (4 warps: 1 Q-pair x 4 D-warps [64 dims/warp!])
//            B_T> 1 -> 512 threads (16 warps: 4 Q-pairs x 4 D-warps [64 dims/warp!])
//     - o[8][4] = ONLY 32 regs, qa[2][4] = ONLY 8 regs -> <= 64 regs/thread, ZERO SPILL!
//     - 2 CTAs/SM = 32 warps/SM on B=8 (with 100% SMEM carveout: 2x47.8 KB <= 99 KB)!
//     - 1-pass coalesced Head-Major K+V load + 6-inst __byte_perm INT4->FP8 + 3 barriers/32 toks!
// ----------------------------------------------------------------------------
template<int KV_MODE, int B_T>
__global__ void __launch_bounds__((B_T > 1) ? 512 : 128, (B_T > 1) ? 1 : 4)
k_qsa_splitkv_stage1_fp8tc_v3(
    const __nv_bfloat16* __restrict__ q_in,   // [B, 16, 256]
    const void* __restrict__ k_data,
    const void* __restrict__ k_sc,
    const void* __restrict__ v_data,
    const void* __restrict__ v_sc,
    float* __restrict__ split_o,              // [B, 16, QSA_SPLIT_KV, 256]
    float2* __restrict__ split_ml,            // [B, 16, QSA_SPLIT_KV]
    const int* __restrict__ d_start_pos,
    int B, int kv_stride
) {
    static_assert(KV_MODE == 1 || KV_MODE == 2, "fp8tc_v3 supports FP8 (1) and INT4 (2)");
    constexpr int N_QPAIR = (B_T > 1) ? 4 : 1;
    constexpr int N_WARPS = N_QPAIR * 4;

    union {
        alignas(16) uint8_t s_q_init[B_T][8][256];       //  2 KB (B=1) / 16 KB (B=8)
        struct {
            alignas(16) uint8_t s_k[32][264];            //  8,448 B
            alignas(16) uint8_t s_vt[4][64][36];         //  9,216 B
            alignas(16) float   s_sp[N_QPAIR][3][16][33];//  6,336 B (B=1) / 25,344 B (B=8)
            alignas(16) uint8_t s_p[N_QPAIR][16][36];    //    576 B (B=1) /  2,304 B (B=8)
            alignas(16) float   s_al[N_QPAIR][8][4];     //    128 B (B=1) /    512 B (B=8)
            union {
                struct { float k[32], v[32]; } f8;       //    256 B
                struct { float k[32][8], v[32][8]; } i4; //  2,048 B
            } sc;
        } kv;                                            // 47,872 B (B=8) / 27,264 B (B=1)
        alignas(16) float s_out[N_QPAIR][8][256];        //  8 KB (B=1) / 32 KB (B=8)
    } __shared__ sm;
    __shared__ float s_qsc[B_T][8];

    const int kvh     = blockIdx.x;
    const int sp      = blockIdx.y;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int q_pair  = warp_id >> 2; // 0 (B=1) or 0..3 (B=8)
    const int d_grp   = warp_id & 3;  // 0..3 -> 64 dims each!
    const int lane    = tid & 31;
    const int grp     = lane >> 2;    // 0..7 GQA head
    const int t4      = lane & 3;
    const int qh      = kvh * 8 + grp;

    const int b_lo      = (B_T > 1) ? (q_pair * 2) : 0;
    const int b_hi      = b_lo + 1;
    const bool valid_lo = (b_lo < B);
    const bool valid_hi = (B_T > 1) && (b_hi < B);

    const int start_pos = d_start_pos[0];
    const int total_kv  = start_pos + B;
    const int per_split = ((total_kv + QSA_SPLIT_KV - 1) / QSA_SPLIT_KV + 31) & ~31;
    const int t_start   = sp * per_split;
    const int t_end     = min(total_kv, t_start + per_split);

    if (t_start >= t_end) {
        if (d_grp == 0 && t4 == 0) {
            if (valid_lo) split_ml[((size_t)b_lo * 16 + qh) * QSA_SPLIT_KV + sp] = make_float2(-1e30f, 0.0f);
            if (valid_hi) split_ml[((size_t)b_hi * 16 + qh) * QSA_SPLIT_KV + sp] = make_float2(-1e30f, 0.0f);
        }
        return;
    }

    // 0. Quantize (B x 8) Q vectors to FP8 E4M3 ONCE!
    for (int idx = warp_id; idx < B * 8; idx += N_WARPS) {
        int bt = idx >> 3, h_loc = idx & 7, h_abs = kvh * 8 + h_loc;
        uint4 q4 = reinterpret_cast<const uint4*>(q_in + ((size_t)bt * 16 + h_abs) * 256)[lane];
        const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&q4);
        float qf[8], qm = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(qp[j]);
            qf[j * 2 + 0] = f.x; qf[j * 2 + 1] = f.y;
            qm = fmaxf(qm, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xFFFFFFFFu, qm, off));
        float qsc = fmaxf(qm * (1.0f / 448.0f), 1e-12f);
        float inv = 1.0f / qsc;
        alignas(8) uint16_t p16[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            p16[j] = __nv_cvt_float2_to_fp8x2(make_float2(qf[j * 2] * inv, qf[j * 2 + 1] * inv), __NV_SATFINITE, __NV_E4M3);
        }
        *reinterpret_cast<uint2*>(&sm.s_q_init[bt][h_loc][lane * 8]) = *reinterpret_cast<const uint2*>(p16);
        if (lane == 0) s_qsc[bt][h_loc] = qsc;
    }
    __syncthreads();

    constexpr float SCALE = 0.0625f;
    const float qsc_lo = valid_lo ? (s_qsc[b_lo][grp] * SCALE) : 0.0f;
    const float qsc_hi = valid_hi ? (s_qsc[b_hi][grp] * SCALE) : 0.0f;
    const int max_t_lo = valid_lo ? (start_pos + b_lo) : -1;
    const int max_t_hi = valid_hi ? (start_pos + b_hi) : -1;

    // ONLY 8 registers for Q (64 dims/warp)!
    uint32_t qa[2][4];
    #pragma unroll
    for (int ki = 0; ki < 2; ++ki) {
        int ko = d_grp * 64 + ki * 32;
        qa[ki][0] = valid_lo ? *reinterpret_cast<const uint32_t*>(&sm.s_q_init[b_lo][grp][ko + t4 * 4])      : 0u;
        qa[ki][1] = valid_hi ? *reinterpret_cast<const uint32_t*>(&sm.s_q_init[b_hi][grp][ko + t4 * 4])      : 0u;
        qa[ki][2] = valid_lo ? *reinterpret_cast<const uint32_t*>(&sm.s_q_init[b_lo][grp][ko + 16 + t4 * 4]) : 0u;
        qa[ki][3] = valid_hi ? *reinterpret_cast<const uint32_t*>(&sm.s_q_init[b_hi][grp][ko + 16 + t4 * 4]) : 0u;
    }
    __syncthreads();

    // ONLY 32 registers for O (8 tiles x 4 floats)!
    float m_lo = -1e30f, l_lo = 0.0f;
    float m_hi = -1e30f, l_hi = 0.0f;
    float o[8][4];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) { o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f; }

    const int d_warp = lane >> 3;        // 0..3 (64 dims each!)
    const int d_loc0 = (lane & 7) * 8;   // 0..56
    const size_t kvh_off = (size_t)kvh * kv_stride;
    const uint8_t* k_u8   = reinterpret_cast<const uint8_t*>(k_data);
    const uint8_t* v_u8   = reinterpret_cast<const uint8_t*>(v_data);
    const float*   k_f32s = reinterpret_cast<const float*>(k_sc);
    const float*   v_f32s = reinterpret_cast<const float*>(v_sc);
    const __half*  k_f16s = reinterpret_cast<const __half*>(k_sc);
    const __half*  v_f16s = reinterpret_cast<const __half*>(v_sc);

    for (int tb = t_start; tb < t_end; tb += 32) {
        const int n_t = min(32, t_end - tb);

        // 1. SINGLE-PASS COALESCED Head-Major K + V Load! (16 warps x 2 iters on B=8!)
        #pragma unroll
        for (int t_loc = warp_id; t_loc < 32; t_loc += N_WARPS) {
            if (t_loc < n_t) {
                size_t tok = kvh_off + (tb + t_loc);
                if constexpr (KV_MODE == 1) {
                    uint2 k8 = reinterpret_cast<const uint2*>(k_u8 + tok * 256)[lane];
                    uint2 v8 = reinterpret_cast<const uint2*>(v_u8 + tok * 256)[lane];
                    *reinterpret_cast<uint2*>(&sm.kv.s_k[t_loc][lane * 8]) = k8;
                    const uint8_t* vb = reinterpret_cast<const uint8_t*>(&v8);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) sm.kv.s_vt[d_warp][d_loc0 + j][t_loc] = vb[j];
                    if (lane == 0) { sm.kv.sc.f8.k[t_loc] = k_f32s[tok]; sm.kv.sc.f8.v[t_loc] = v_f32s[tok]; }
                } else {
                    uint32_t pk = reinterpret_cast<const uint32_t*>(k_u8 + tok * 128)[lane];
                    uint32_t pv = reinterpret_cast<const uint32_t*>(v_u8 + tok * 128)[lane];
                    *reinterpret_cast<uint2*>(&sm.kv.s_k[t_loc][lane * 8]) =
                        make_uint2(int4x4_to_fp8x4(pk & 0xFFFFu), int4x4_to_fp8x4(pk >> 16));
                    uint32_t v2[2] = { int4x4_to_fp8x4(pv & 0xFFFFu), int4x4_to_fp8x4(pv >> 16) };
                    const uint8_t* vb = reinterpret_cast<const uint8_t*>(v2);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) sm.kv.s_vt[d_warp][d_loc0 + j][t_loc] = vb[j];
                    if (lane < 8) {
                        sm.kv.sc.i4.k[t_loc][lane] = __half2float(k_f16s[tok * 8 + lane]);
                        sm.kv.sc.i4.v[t_loc][lane] = __half2float(v_f16s[tok * 8 + lane]);
                    }
                }
            } else {
                *reinterpret_cast<uint2*>(&sm.kv.s_k[t_loc][lane * 8]) = make_uint2(0u, 0u);
                #pragma unroll
                for (int j = 0; j < 8; ++j) sm.kv.s_vt[d_warp][d_loc0 + j][t_loc] = 0u;
                if constexpr (KV_MODE == 1) { if (lane == 0) { sm.kv.sc.f8.k[t_loc] = 0.0f; sm.kv.sc.f8.v[t_loc] = 0.0f; } }
                else                        { if (lane < 8)  { sm.kv.sc.i4.k[t_loc][lane] = 0.0f; sm.kv.sc.i4.v[t_loc][lane] = 0.0f; } }
            }
        }
        __syncthreads();

        // 2. Native FP8 Tensor-Core QK^T: ONLY 8 MMAs/warp!
        float ps[4][4] = {{0}};
        if constexpr (KV_MODE == 1) {
            #pragma unroll
            for (int ki = 0; ki < 2; ++ki) {
                int ko = d_grp * 64 + ki * 32;
                #pragma unroll
                for (int nb = 0; nb < 4; ++nb) {
                    int kr = nb * 8 + grp;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[kr][ko + t4 * 4]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[kr][ko + 16 + t4 * 4]);
                    mma_m16n8k32_fp8(ps[nb][0], ps[nb][1], ps[nb][2], ps[nb][3],
                                     qa[ki][0], qa[ki][1], qa[ki][2], qa[ki][3], b0, b1);
                }
            }
        } else {
            #pragma unroll
            for (int ki = 0; ki < 2; ++ki) {
                int ko = d_grp * 64 + ki * 32, g = d_grp * 2 + ki;
                #pragma unroll
                for (int nb = 0; nb < 4; ++nb) {
                    int kr = nb * 8 + grp, c0 = nb * 8 + t4 * 2, c1 = c0 + 1;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[kr][ko + t4 * 4]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[kr][ko + 16 + t4 * 4]);
                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    mma_m16n8k32_fp8(t0, t1, t2, t3, qa[ki][0], qa[ki][1], qa[ki][2], qa[ki][3], b0, b1);
                    float ks0 = sm.kv.sc.i4.k[c0][g], ks1 = sm.kv.sc.i4.k[c1][g];
                    ps[nb][0] = fmaf(t0, ks0, ps[nb][0]); ps[nb][1] = fmaf(t1, ks1, ps[nb][1]);
                    ps[nb][2] = fmaf(t2, ks0, ps[nb][2]); ps[nb][3] = fmaf(t3, ks1, ps[nb][3]);
                }
            }
        }
        if (d_grp > 0) {
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                int c0 = nb * 8 + t4 * 2;
                sm.kv.s_sp[q_pair][d_grp - 1][grp][c0 + 0]     = ps[nb][0];
                sm.kv.s_sp[q_pair][d_grp - 1][grp][c0 + 1]     = ps[nb][1];
                sm.kv.s_sp[q_pair][d_grp - 1][grp + 8][c0 + 0] = ps[nb][2];
                sm.kv.s_sp[q_pair][d_grp - 1][grp + 8][c0 + 1] = ps[nb][3];
            }
        }
        __syncthreads();

        // 3. Single-warp (d_grp==0) exact 4-warp reduce + online softmax + V-scale fusion!
        if (d_grp == 0) {
            float slo[4][2], shi[4][2];
            float rmax_lo = -1e30f, rmax_hi = -1e30f;
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                int c0 = nb * 8 + t4 * 2, c1 = c0 + 1;
                int kv0 = tb + c0, kv1 = tb + c1;
                float ksc0 = (KV_MODE == 1) ? sm.kv.sc.f8.k[c0] : 1.0f;
                float ksc1 = (KV_MODE == 1) ? sm.kv.sc.f8.k[c1] : 1.0f;
                float s00 = ((ps[nb][0] + sm.kv.s_sp[q_pair][0][grp][c0]) + (sm.kv.s_sp[q_pair][1][grp][c0] + sm.kv.s_sp[q_pair][2][grp][c0])) * qsc_lo * ksc0;
                float s01 = ((ps[nb][1] + sm.kv.s_sp[q_pair][0][grp][c1]) + (sm.kv.s_sp[q_pair][1][grp][c1] + sm.kv.s_sp[q_pair][2][grp][c1])) * qsc_lo * ksc1;
                float s10 = ((ps[nb][2] + sm.kv.s_sp[q_pair][0][grp + 8][c0]) + (sm.kv.s_sp[q_pair][1][grp + 8][c0] + sm.kv.s_sp[q_pair][2][grp + 8][c0])) * qsc_hi * ksc0;
                float s11 = ((ps[nb][3] + sm.kv.s_sp[q_pair][0][grp + 8][c1]) + (sm.kv.s_sp[q_pair][1][grp + 8][c1] + sm.kv.s_sp[q_pair][2][grp + 8][c1])) * qsc_hi * ksc1;
                slo[nb][0] = (kv0 <= max_t_lo && kv0 < t_end) ? s00 : -1e30f;
                slo[nb][1] = (kv1 <= max_t_lo && kv1 < t_end) ? s01 : -1e30f;
                shi[nb][0] = (kv0 <= max_t_hi && kv0 < t_end) ? s10 : -1e30f;
                shi[nb][1] = (kv1 <= max_t_hi && kv1 < t_end) ? s11 : -1e30f;
                rmax_lo = fmaxf(rmax_lo, fmaxf(slo[nb][0], slo[nb][1]));
                rmax_hi = fmaxf(rmax_hi, fmaxf(shi[nb][0], shi[nb][1]));
            }
            rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 1));
            rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 2));
            rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xFFFFFFFFu, rmax_hi, 1));
            rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xFFFFFFFFu, rmax_hi, 2));

            bool has_lo = (rmax_lo > -1e29f), has_hi = (rmax_hi > -1e29f);
            float nm_lo = has_lo ? fmaxf(m_lo, rmax_lo) : m_lo;
            float nm_hi = has_hi ? fmaxf(m_hi, rmax_hi) : m_hi;
            float alpha_lo = has_lo ? ((l_lo > 0.0f) ? __expf(m_lo - nm_lo) : 0.0f) : 1.0f;
            float alpha_hi = has_hi ? ((l_hi > 0.0f) ? __expf(m_hi - nm_hi) : 0.0f) : 1.0f;

            float rsum_lo = 0.0f, rsum_hi = 0.0f;
            if constexpr (KV_MODE == 1) {
                float pmax_lo = 0.0f, pmax_hi = 0.0f;
                #pragma unroll
                for (int nb = 0; nb < 4; ++nb) {
                    int c0 = nb * 8 + t4 * 2, c1 = c0 + 1;
                    float e00 = (has_lo && slo[nb][0] > -1e29f) ? __expf(slo[nb][0] - nm_lo) : 0.0f;
                    float e01 = (has_lo && slo[nb][1] > -1e29f) ? __expf(slo[nb][1] - nm_lo) : 0.0f;
                    float e10 = (has_hi && shi[nb][0] > -1e29f) ? __expf(shi[nb][0] - nm_hi) : 0.0f;
                    float e11 = (has_hi && shi[nb][1] > -1e29f) ? __expf(shi[nb][1] - nm_hi) : 0.0f;
                    rsum_lo += e00 + e01; rsum_hi += e10 + e11;
                    slo[nb][0] = e00 * sm.kv.sc.f8.v[c0]; slo[nb][1] = e01 * sm.kv.sc.f8.v[c1];
                    shi[nb][0] = e10 * sm.kv.sc.f8.v[c0]; shi[nb][1] = e11 * sm.kv.sc.f8.v[c1];
                    pmax_lo = fmaxf(pmax_lo, fmaxf(slo[nb][0], slo[nb][1]));
                    pmax_hi = fmaxf(pmax_hi, fmaxf(shi[nb][0], shi[nb][1]));
                }
                rsum_lo += __shfl_xor_sync(0xFFFFFFFFu, rsum_lo, 1); rsum_lo += __shfl_xor_sync(0xFFFFFFFFu, rsum_lo, 2);
                rsum_hi += __shfl_xor_sync(0xFFFFFFFFu, rsum_hi, 1); rsum_hi += __shfl_xor_sync(0xFFFFFFFFu, rsum_hi, 2);
                if (has_lo) { l_lo = fmaf(l_lo, alpha_lo, rsum_lo); m_lo = nm_lo; }
                if (has_hi) { l_hi = fmaf(l_hi, alpha_hi, rsum_hi); m_hi = nm_hi; }
                pmax_lo = fmaxf(pmax_lo, __shfl_xor_sync(0xFFFFFFFFu, pmax_lo, 1)); pmax_lo = fmaxf(pmax_lo, __shfl_xor_sync(0xFFFFFFFFu, pmax_lo, 2));
                pmax_hi = fmaxf(pmax_hi, __shfl_xor_sync(0xFFFFFFFFu, pmax_hi, 1)); pmax_hi = fmaxf(pmax_hi, __shfl_xor_sync(0xFFFFFFFFu, pmax_hi, 2));
                float psc_lo = fmaxf(pmax_lo * (1.0f / 448.0f), 1e-12f);
                float psc_hi = fmaxf(pmax_hi * (1.0f / 448.0f), 1e-12f);
                float inv_plo = (pmax_lo > 0.0f) ? (1.0f / psc_lo) : 0.0f;
                float inv_phi = (pmax_hi > 0.0f) ? (1.0f / psc_hi) : 0.0f;
                #pragma unroll
                for (int nb = 0; nb < 4; ++nb) {
                    int c0 = nb * 8 + t4 * 2;
                    *reinterpret_cast<uint16_t*>(&sm.kv.s_p[q_pair][grp][c0]) =
                        __nv_cvt_float2_to_fp8x2(make_float2(slo[nb][0] * inv_plo, slo[nb][1] * inv_plo), __NV_SATFINITE, __NV_E4M3);
                    *reinterpret_cast<uint16_t*>(&sm.kv.s_p[q_pair][grp + 8][c0]) =
                        __nv_cvt_float2_to_fp8x2(make_float2(shi[nb][0] * inv_phi, shi[nb][1] * inv_phi), __NV_SATFINITE, __NV_E4M3);
                }
                if (t4 == 0) {
                    sm.kv.s_al[q_pair][grp][0] = alpha_lo; sm.kv.s_al[q_pair][grp][1] = alpha_hi;
                    sm.kv.s_al[q_pair][grp][2] = psc_lo;   sm.kv.s_al[q_pair][grp][3] = psc_hi;
                }
            } else {
                #pragma unroll
                for (int nb = 0; nb < 4; ++nb) {
                    int c0 = nb * 8 + t4 * 2, c1 = c0 + 1;
                    float e00 = (has_lo && slo[nb][0] > -1e29f) ? __expf(slo[nb][0] - nm_lo) : 0.0f;
                    float e01 = (has_lo && slo[nb][1] > -1e29f) ? __expf(slo[nb][1] - nm_lo) : 0.0f;
                    float e10 = (has_hi && shi[nb][0] > -1e29f) ? __expf(shi[nb][0] - nm_hi) : 0.0f;
                    float e11 = (has_hi && shi[nb][1] > -1e29f) ? __expf(shi[nb][1] - nm_hi) : 0.0f;
                    rsum_lo += e00 + e01; rsum_hi += e10 + e11;
                    sm.kv.s_sp[q_pair][0][grp][c0]     = e00; sm.kv.s_sp[q_pair][0][grp][c1]     = e01;
                    sm.kv.s_sp[q_pair][0][grp + 8][c0] = e10; sm.kv.s_sp[q_pair][0][grp + 8][c1] = e11;
                }
                rsum_lo += __shfl_xor_sync(0xFFFFFFFFu, rsum_lo, 1); rsum_lo += __shfl_xor_sync(0xFFFFFFFFu, rsum_lo, 2);
                rsum_hi += __shfl_xor_sync(0xFFFFFFFFu, rsum_hi, 1); rsum_hi += __shfl_xor_sync(0xFFFFFFFFu, rsum_hi, 2);
                if (has_lo) { l_lo = fmaf(l_lo, alpha_lo, rsum_lo); m_lo = nm_lo; }
                if (has_hi) { l_hi = fmaf(l_hi, alpha_hi, rsum_hi); m_hi = nm_hi; }
                if (t4 == 0) { sm.kv.s_al[q_pair][grp][0] = alpha_lo; sm.kv.s_al[q_pair][grp][1] = alpha_hi; }
            }
        }
        __syncthreads();

        // 4. Native FP8 Tensor-Core PV: ONLY 8 MMAs/warp!
        float alpha_lo = sm.kv.s_al[q_pair][grp][0];
        float alpha_hi = sm.kv.s_al[q_pair][grp][1];
        if constexpr (KV_MODE == 1) {
            float psc_lo = sm.kv.s_al[q_pair][grp][2], psc_hi = sm.kv.s_al[q_pair][grp][3];
            uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_p[q_pair][grp][t4 * 4]);
            uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_p[q_pair][grp + 8][t4 * 4]);
            uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_p[q_pair][grp][16 + t4 * 4]);
            uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_p[q_pair][grp + 8][16 + t4 * 4]);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                int dv = dt * 8 + grp;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_vt[d_grp][dv][t4 * 4]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_vt[d_grp][dv][16 + t4 * 4]);
                mma_m16n8k32_fp8(t0, t1, t2, t3, pa0, pa1, pa2, pa3, b0, b1);
                o[dt][0] = fmaf(t0, psc_lo, o[dt][0] * alpha_lo);
                o[dt][1] = fmaf(t1, psc_lo, o[dt][1] * alpha_lo);
                o[dt][2] = fmaf(t2, psc_hi, o[dt][2] * alpha_hi);
                o[dt][3] = fmaf(t3, psc_hi, o[dt][3] * alpha_hi);
            }
        } else {
            // ONLY 2 groups (g2 = 0, 1) per warp!
            int k0 = t4 * 4, k1 = 16 + t4 * 4;
            #pragma unroll
            for (int g2 = 0; g2 < 2; ++g2) {
                int g = d_grp * 2 + g2;
                float pl0[4], pl1[4], ph0[4], ph1[4];
                float pmax_lo = 0.0f, pmax_hi = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float vs0 = sm.kv.sc.i4.v[k0 + j][g], vs1 = sm.kv.sc.i4.v[k1 + j][g];
                    pl0[j] = sm.kv.s_sp[q_pair][0][grp][k0 + j]     * vs0;
                    pl1[j] = sm.kv.s_sp[q_pair][0][grp][k1 + j]     * vs1;
                    ph0[j] = sm.kv.s_sp[q_pair][0][grp + 8][k0 + j] * vs0;
                    ph1[j] = sm.kv.s_sp[q_pair][0][grp + 8][k1 + j] * vs1;
                    pmax_lo = fmaxf(pmax_lo, fmaxf(pl0[j], pl1[j]));
                    pmax_hi = fmaxf(pmax_hi, fmaxf(ph0[j], ph1[j]));
                }
                pmax_lo = fmaxf(pmax_lo, __shfl_xor_sync(0xFFFFFFFFu, pmax_lo, 1)); pmax_lo = fmaxf(pmax_lo, __shfl_xor_sync(0xFFFFFFFFu, pmax_lo, 2));
                pmax_hi = fmaxf(pmax_hi, __shfl_xor_sync(0xFFFFFFFFu, pmax_hi, 1)); pmax_hi = fmaxf(pmax_hi, __shfl_xor_sync(0xFFFFFFFFu, pmax_hi, 2));
                float psc_lo = fmaxf(pmax_lo * (1.0f / 448.0f), 1e-12f);
                float psc_hi = fmaxf(pmax_hi * (1.0f / 448.0f), 1e-12f);
                float inv_plo = (pmax_lo > 0.0f) ? (1.0f / psc_lo) : 0.0f;
                float inv_phi = (pmax_hi > 0.0f) ? (1.0f / psc_hi) : 0.0f;
                auto pack4_fp8 = [](float a, float b, float c, float d, float inv) -> uint32_t {
                    uint16_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a * inv, b * inv), __NV_SATFINITE, __NV_E4M3);
                    uint16_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c * inv, d * inv), __NV_SATFINITE, __NV_E4M3);
                    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
                };
                uint32_t pa0 = pack4_fp8(pl0[0], pl0[1], pl0[2], pl0[3], inv_plo);
                uint32_t pa1 = pack4_fp8(ph0[0], ph0[1], ph0[2], ph0[3], inv_phi);
                uint32_t pa2 = pack4_fp8(pl1[0], pl1[1], pl1[2], pl1[3], inv_plo);
                uint32_t pa3 = pack4_fp8(ph1[0], ph1[1], ph1[2], ph1[3], inv_phi);
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    int dt = g2 * 4 + sub, dv = dt * 8 + grp;
                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_vt[d_grp][dv][t4 * 4]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_vt[d_grp][dv][16 + t4 * 4]);
                    mma_m16n8k32_fp8(t0, t1, t2, t3, pa0, pa1, pa2, pa3, b0, b1);
                    o[dt][0] = fmaf(t0, psc_lo, o[dt][0] * alpha_lo);
                    o[dt][1] = fmaf(t1, psc_lo, o[dt][1] * alpha_lo);
                    o[dt][2] = fmaf(t2, psc_hi, o[dt][2] * alpha_hi);
                    o[dt][3] = fmaf(t3, psc_hi, o[dt][3] * alpha_hi);
                }
            }
        }
        __syncthreads();
    }

    if (d_grp == 0 && t4 == 0) {
        if (valid_lo) split_ml[((size_t)b_lo * 16 + qh) * QSA_SPLIT_KV + sp] = make_float2(m_lo, l_lo);
        if (valid_hi) split_ml[((size_t)b_hi * 16 + qh) * QSA_SPLIT_KV + sp] = make_float2(m_hi, l_hi);
    }
    __syncthreads();

    const int n_tok = (B_T > 1) ? 2 : 1;
    for (int tok_i = 0; tok_i < n_tok; ++tok_i) {
        int b = (tok_i == 0) ? b_lo : b_hi;
        bool valid = (tok_i == 0) ? valid_lo : valid_hi;
        if (valid) {
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                int d0 = d_grp * 64 + dt * 8 + t4 * 2;
                sm.s_out[q_pair][grp][d0 + 0] = (tok_i == 0) ? o[dt][0] : o[dt][2];
                sm.s_out[q_pair][grp][d0 + 1] = (tok_i == 0) ? o[dt][1] : o[dt][3];
            }
        }
        __syncthreads();
        if (valid) {
            for (int h_loc = d_grp; h_loc < 8; h_loc += 4) {
                int h_abs = kvh * 8 + h_loc;
                float4* dst4 = reinterpret_cast<float4*>(split_o + (((size_t)b * 16 + h_abs) * QSA_SPLIT_KV + sp) * 256);
                const float4* src4 = reinterpret_cast<const float4*>(&sm.s_out[q_pair][h_loc][0]);
                dst4[lane * 2 + 0] = src4[lane * 2 + 0];
                dst4[lane * 2 + 1] = src4[lane * 2 + 1];
            }
        }
        if (tok_i + 1 < n_tok) __syncthreads();
    }
}

} // namespace q4
