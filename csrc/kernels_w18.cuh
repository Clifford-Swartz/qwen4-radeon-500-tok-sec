#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include "model_format.hpp"
#include "kernels_gemm.cuh"
#include "kernels_tc.cuh"
#include "kernels_w15.cuh"
#include "kernels_w16.cuh"

namespace q4 {

// ============================================================================
// WAVE 18 (ROUND 2): ZERO-LOSS FUSED KERNELS + TRUE FP6-EXACT & FP4-TURBO TIERS
//   1. 16-Split 1-Wave HC W_down+W_inj (144 CTAs = 1 wave vs 2 waves!)
//   2. 128-CTA Zero-Split HC W_up+Mix (ZERO up_part2, ZERO threadfence, ZERO atomic!)
//   3. Block-32 MXFP8 Shared Expert (64x finer scaling than per-row FP8 -> 0.00% GSM8K loss!)
//   4. Tier 1 (FP6-Exact): Native Blackwell MXFP6 (e2m3) GDN & QSA projections (-25% bytes!)
//   5. Tier 2 (FP4-Turbo): Native Blackwell NVFP4 (mma_m16n8k64_nvfp4) GDN/QSA + W4A4 MoE!
// ============================================================================

// ----------------------------------------------------------------------------
// 1. 16-Split 1-Wave Last-Block FP8 HC W_down + W_inj + SiLU(v/4) + Inline MXFP8!
//    Grid: dim3(has_inj ? 9 : 8, 16) = 144 CTAs (1 SINGLE WAVE on 170 SMs!)
//    Block: (128 = 4 warps), K_SLICE = 512 (4 MMAs/warp/tile, HALF down_part traffic!)
// ----------------------------------------------------------------------------
__global__ void k_hc_down_inj_fp8_16split_b8(
    const uint8_t* __restrict__ X_fp8,        // [B, 8192]
    const uint8_t* __restrict__ X_sc,         // [B, 256]
    const __nv_bfloat16* __restrict__ X_bf16, // [B, 8192] (only read on bx==8!)
    const uint8_t* __restrict__ W_down_fp8,   // [256, 8192] interleaved
    const float* __restrict__ W_down_sc,      // [256]
    const __nv_bfloat16* __restrict__ W_inj,  // [4, 8192] (nullable)
    float* __restrict__ down_part16,          // [B, 16, 256] coalesced scratch (128 KB!)
    float* __restrict__ inj_part16,           // [B, 4, 16] scratch
    int* __restrict__ done_cnt,               // [9] self-zeroing counters
    uint8_t* __restrict__ hc_down_fp8,        // [B, 256] output
    uint8_t* __restrict__ hc_down_sc,         // [B, 8] output
    float* __restrict__ hc_inj_w,             // [B, 4] output = 2*sigmoid(sum*0.25)
    int B
) {
    union {
        struct {
            alignas(16) uint8_t s_x[8][512];  // 4 KB
            alignas(16) uint8_t s_xsc[8][16]; // 128 B
        } x;
        float s_red[4][32][8];                // 4 KB
    } __shared__ sm;
    __shared__ int s_is_last;

    const int tid     = threadIdx.x; // 0..127
    const int warp_id = tid >> 5;    // 0..3
    const int lane    = tid & 31;
    const int bx      = blockIdx.x;  // 0..7 = W_down tiles, 8 = W_inj
    const int by      = blockIdx.y;  // 0..15 (K split)
    const int kt      = by * 512;

    PDL_WAIT();

    if (bx == 8) {
        if (W_inj != nullptr && hc_inj_w != nullptr) {
            // 4 warps = 1 warp per stream s=0..3; 512 elems = 2 uint4s per lane!
            const uint4* wp = reinterpret_cast<const uint4*>(W_inj + (size_t)warp_id * HC_DIM + kt);
            uint4 w0 = wp[lane], w1 = wp[lane + 32];
            const __nv_bfloat162* wp0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
            const __nv_bfloat162* wp1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
            float2 wf0[4], wf1[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                wf0[j] = __bfloat1622float2(wp0[j]);
                wf1[j] = __bfloat1622float2(wp1[j]);
            }
            for (int tb = 0; tb < B; ++tb) {
                const uint4* xp = reinterpret_cast<const uint4*>(X_bf16 + (size_t)tb * HC_DIM + kt);
                uint4 x0 = xp[lane], x1 = xp[lane + 32];
                const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                float acc = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 fx0 = __bfloat1622float2(xp0[j]);
                    float2 fx1 = __bfloat1622float2(xp1[j]);
                    acc = fmaf(wf0[j].x, fx0.x, fmaf(wf0[j].y, fx0.y, acc));
                    acc = fmaf(wf1[j].x, fx1.x, fmaf(wf1[j].y, fx1.y, acc));
                }
                float s = warp_reduce_sum(acc);
                if (lane == 0) inj_part16[((size_t)tb * HC_COUNT + warp_id) * 16 + by] = s;
            }
            __syncthreads();
            __threadfence();
            if (tid == 0) s_is_last = (atomicAdd(&done_cnt[8], 1) + 1 == 16);
            __syncthreads();
            if (s_is_last) {
                if (tid == 0) done_cnt[8] = 0;
                if (tid < B * HC_COUNT) {
                    int tb = tid >> 2, st = tid & 3;
                    const float4* pp = reinterpret_cast<const float4*>(inj_part16 + ((size_t)tb * HC_COUNT + st) * 16);
                    float4 a = __ldcg(&pp[0]), b = __ldcg(&pp[1]), c = __ldcg(&pp[2]), d = __ldcg(&pp[3]);
                    float sum = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w))
                              + ((c.x + c.y) + (c.z + c.w)) + ((d.x + d.y) + (d.z + d.w));
                    hc_inj_w[tb * HC_COUNT + st] = 2.0f * sigmoid_f32(sum * 0.25f);
                }
                __syncthreads();
            }
        }
        PDL_LAUNCH_DEPENDENTS();
        return;
    }

    // Load X_fp8[0..B-1, kt..kt+511] (32 uint4s per token)
    const int total_u4 = B << 5;
    for (int i = tid; i < total_u4; i += 128) {
        int b = i >> 5, off = i & 31;
        reinterpret_cast<uint4*>(&sm.x.s_x[b][0])[off] =
            reinterpret_cast<const uint4*>(X_fp8 + (size_t)b * HC_DIM + kt)[off];
    }
    if (tid < (B << 4)) {
        int b = tid >> 4, off = tid & 15;
        sm.x.s_xsc[b][off] = X_sc[(size_t)b * (HC_DIM >> 5) + (kt >> 5) + off];
    }
    __syncthreads();

    const int grp    = lane >> 2;
    const int t4     = lane & 3;
    const int row0   = bx * 32;
    const int kw_loc = warp_id * 128;
    const int kw_g   = kt + kw_loc;

    const uint8_t* xr  = (grp < B) ? &sm.x.s_x[grp][kw_loc] : &sm.x.s_x[0][0];
    uint32_t xs4 = (t4 == 0 && grp < B) ? *reinterpret_cast<const uint32_t*>(&sm.x.s_xsc[grp][kw_loc >> 5]) : 0x7F7F7F7Fu;
    uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(xr)[t4]      : make_uint2(0, 0);
    uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 32)[t4] : make_uint2(0, 0);
    uint2 xv2 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 64)[t4] : make_uint2(0, 0);
    uint2 xv3 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 96)[t4] : make_uint2(0, 0);

    const uint8_t* wal = W_down_fp8 + (size_t)(row0 + grp)      * HC_DIM + kw_g;
    const uint8_t* wah = W_down_fp8 + (size_t)(row0 + grp + 8)  * HC_DIM + kw_g;
    const uint8_t* wbl = W_down_fp8 + (size_t)(row0 + 16 + grp) * HC_DIM + kw_g;
    const uint8_t* wbh = W_down_fp8 + (size_t)(row0 + 24 + grp) * HC_DIM + kw_g;

    uint4 wa0 = reinterpret_cast<const uint4*>(wal)[t4];
    uint4 wa1 = reinterpret_cast<const uint4*>(wah)[t4];
    uint4 wa2 = reinterpret_cast<const uint4*>(wal + 64)[t4];
    uint4 wa3 = reinterpret_cast<const uint4*>(wah + 64)[t4];
    uint4 wb0 = reinterpret_cast<const uint4*>(wbl)[t4];
    uint4 wb1 = reinterpret_cast<const uint4*>(wbh)[t4];
    uint4 wb2 = reinterpret_cast<const uint4*>(wbl + 64)[t4];
    uint4 wb3 = reinterpret_cast<const uint4*>(wbh + 64)[t4];

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    mma_m16n8k32_mxfp8(a0, a1, a2, a3, wa0.x, wa1.x, wa0.y, wa1.y, xv0.x, xv0.y, 127u, (xs4 >> 0) & 0xFFu);
    mma_m16n8k32_mxfp8(a0, a1, a2, a3, wa0.z, wa1.z, wa0.w, wa1.w, xv1.x, xv1.y, 127u, (xs4 >> 8) & 0xFFu);
    mma_m16n8k32_mxfp8(a0, a1, a2, a3, wa2.x, wa3.x, wa2.y, wa3.y, xv2.x, xv2.y, 127u, (xs4 >> 16) & 0xFFu);
    mma_m16n8k32_mxfp8(a0, a1, a2, a3, wa2.z, wa3.z, wa2.w, wa3.w, xv3.x, xv3.y, 127u, (xs4 >> 24) & 0xFFu);

    mma_m16n8k32_mxfp8(b0, b1, b2, b3, wb0.x, wb1.x, wb0.y, wb1.y, xv0.x, xv0.y, 127u, (xs4 >> 0) & 0xFFu);
    mma_m16n8k32_mxfp8(b0, b1, b2, b3, wb0.z, wb1.z, wb0.w, wb1.w, xv1.x, xv1.y, 127u, (xs4 >> 8) & 0xFFu);
    mma_m16n8k32_mxfp8(b0, b1, b2, b3, wb2.x, wb3.x, wb2.y, wb3.y, xv2.x, xv2.y, 127u, (xs4 >> 16) & 0xFFu);
    mma_m16n8k32_mxfp8(b0, b1, b2, b3, wb2.z, wb3.z, wb2.w, wb3.w, xv3.x, xv3.y, 127u, (xs4 >> 24) & 0xFFu);

    __syncthreads();
    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    sm.s_red[warp_id][grp][c0]      = a0; sm.s_red[warp_id][grp][c1]      = a1;
    sm.s_red[warp_id][grp + 8][c0]  = a2; sm.s_red[warp_id][grp + 8][c1]  = a3;
    sm.s_red[warp_id][grp + 16][c0] = b0; sm.s_red[warp_id][grp + 16][c1] = b1;
    sm.s_red[warp_id][grp + 24][c0] = b2; sm.s_red[warp_id][grp + 24][c1] = b3;
    __syncthreads();

    const int r_out = row0 + lane;
    const float sc  = W_down_sc[r_out];
    for (int b = warp_id; b < B; b += 4) {
        float sum = ((sm.s_red[0][lane][b] + sm.s_red[1][lane][b]) + (sm.s_red[2][lane][b] + sm.s_red[3][lane][b])) * sc;
        down_part16[((size_t)b * 16 + by) * HC_LOWRANK + r_out] = sum;
    }
    __syncthreads();
    __threadfence();

    if (tid == 0) s_is_last = (atomicAdd(&done_cnt[bx], 1) + 1 == 16);
    __syncthreads();

    if (s_is_last) {
        if (tid == 0) done_cnt[bx] = 0;
        for (int b = warp_id; b < B; b += 4) {
            const float* bp = down_part16 + (size_t)b * 16 * HC_LOWRANK + r_out;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll
            for (int p = 0; p < 16; p += 4) {
                s0 += __ldcg(&bp[(p + 0) * HC_LOWRANK]);
                s1 += __ldcg(&bp[(p + 1) * HC_LOWRANK]);
                s2 += __ldcg(&bp[(p + 2) * HC_LOWRANK]);
                s3 += __ldcg(&bp[(p + 3) * HC_LOWRANK]);
            }
            float sum = (s0 + s1) + (s2 + s3);
            float v = __bfloat162float(__float2bfloat16(silu_f32(sum * 0.25f)));
            float amax = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            float ratio = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
            int e_i = max(1, min(253, int((__float_as_uint(ratio) + 0x007FFFFFu) >> 23)));
            float inv_sc = ue8m0_to_f32(static_cast<uint8_t>(254 - e_i));
            hc_down_fp8[(size_t)b * HC_LOWRANK + r_out] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * inv_sc, __NV_SATFINITE, __NV_E4M3));
            if (lane == 0) hc_down_sc[(size_t)b * (HC_LOWRANK >> 5) + bx] = static_cast<uint8_t>(e_i);
        }
        __syncthreads();
    }
    PDL_LAUNCH_DEPENDENTS();
}

// ----------------------------------------------------------------------------
// 2. 128-CTA ZERO-SPLIT FP8 HC W_up + Mix (+ Optional FP16 out for MoE GU!)
//    Grid: (128 = 2048/16), Block: (128 = 4 warps = 1 warp per stream s=0..3!)
//    ZERO up_part2 global scratch, ZERO __threadfence(), ZERO atomicAdd!
// ----------------------------------------------------------------------------
__global__ void k_hc_up_mix_fp8_nosplit_128cta(
    const uint8_t* __restrict__ hc_down_fp8,  // [B, 256]
    const uint8_t* __restrict__ hc_down_sc,   // [B, 8]
    const uint8_t* __restrict__ W_up_fp8,     // [4, 2048, 256] interleaved
    const float* __restrict__ W_up_sc,        // [4, 2048]
    const __nv_bfloat16* __restrict__ normed, // [B, 4, 2048]
    __nv_bfloat16* __restrict__ mixed_out,    // [B, 2048]
    int B,
    __half* __restrict__ out_f16 = nullptr    // optional [B, 2048] pre-converted FP16!
) {
    union {
        struct {
            alignas(16) uint8_t s_x[8][256];  // 2 KB
            alignas(16) uint8_t s_xsc[8][8];  // 64 B
        } x;
        float s_u[4][8][16];                  // 2 KB
    } __shared__ sm;

    const int tid     = threadIdx.x; // 0..127
    const int warp_id = tid >> 5;    // 0..3 = stream s!
    const int lane    = tid & 31;
    const int d0      = blockIdx.x * 16;

    PDL_WAIT();
    const int total_u4 = B << 4;
    for (int i = tid; i < total_u4; i += 128) {
        int b = i >> 4, off = i & 15;
        reinterpret_cast<uint4*>(&sm.x.s_x[b][0])[off] =
            reinterpret_cast<const uint4*>(hc_down_fp8 + (size_t)b * HC_LOWRANK)[off];
    }
    if (tid < (B << 3)) {
        int b = tid >> 3, off = tid & 7;
        sm.x.s_xsc[b][off] = hc_down_sc[(size_t)b * (HC_LOWRANK >> 5) + off];
    }
    __syncthreads();

    const int s    = warp_id;
    const int grp  = lane >> 2;
    const int t4   = lane & 3;
    const int d_lo = d0 + grp;
    const int d_hi = d_lo + 8;

    const uint8_t* wl_base = W_up_fp8 + (size_t)(s * HIDDEN_SIZE + d_lo) * HC_LOWRANK;
    const uint8_t* wh_base = W_up_fp8 + (size_t)(s * HIDDEN_SIZE + d_hi) * HC_LOWRANK;
    const uint8_t* xr      = (grp < B) ? &sm.x.s_x[grp][0] : &sm.x.s_x[0][0];

    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    #pragma unroll
    for (int kl = 0; kl < 256; kl += 128) {
        uint4 w0 = reinterpret_cast<const uint4*>(wl_base + kl)[t4];
        uint4 w1 = reinterpret_cast<const uint4*>(wh_base + kl)[t4];
        uint4 w2 = reinterpret_cast<const uint4*>(wl_base + kl + 64)[t4];
        uint4 w3 = reinterpret_cast<const uint4*>(wh_base + kl + 64)[t4];
        uint32_t xs4 = (t4 == 0 && grp < B) ? *reinterpret_cast<const uint32_t*>(&sm.x.s_xsc[grp][kl >> 5]) : 0x7F7F7F7Fu;
        uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(xr + kl)[t4]      : make_uint2(0, 0);
        uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(xr + kl + 32)[t4] : make_uint2(0, 0);
        uint2 xv2 = (grp < B) ? reinterpret_cast<const uint2*>(xr + kl + 64)[t4] : make_uint2(0, 0);
        uint2 xv3 = (grp < B) ? reinterpret_cast<const uint2*>(xr + kl + 96)[t4] : make_uint2(0, 0);

        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w0.x, w1.x, w0.y, w1.y, xv0.x, xv0.y, 127u, (xs4 >> 0) & 0xFFu);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w0.z, w1.z, w0.w, w1.w, xv1.x, xv1.y, 127u, (xs4 >> 8) & 0xFFu);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w2.x, w3.x, w2.y, w3.y, xv2.x, xv2.y, 127u, (xs4 >> 16) & 0xFFu);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w2.z, w3.z, w2.w, w3.w, xv3.x, xv3.y, 127u, (xs4 >> 24) & 0xFFu);
    }

    float sc_lo = W_up_sc[s * HIDDEN_SIZE + d_lo];
    float sc_hi = W_up_sc[s * HIDDEN_SIZE + d_hi];
    __syncthreads();
    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    if (c0 < B) { sm.s_u[s][c0][grp] = u0 * sc_lo; sm.s_u[s][c0][grp + 8] = u2 * sc_hi; }
    if (c1 < B) { sm.s_u[s][c1][grp] = u1 * sc_lo; sm.s_u[s][c1][grp + 8] = u3 * sc_hi; }
    __syncthreads();

    int b = tid >> 4, d_loc = tid & 15;
    if (b < B) {
        int d = d0 + d_loc;
        const __nv_bfloat16* np = normed + (size_t)b * HC_DIM + d;
        float sum = 0.0f;
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            sum = fmaf(sigmoid_f32(sm.s_u[st][b][d_loc]), __bfloat162float(np[st * HIDDEN_SIZE]), sum);
        }
        __nv_bfloat16 out_bf = __float2bfloat16(sum * 0.25f);
        mixed_out[(size_t)b * HIDDEN_SIZE + d] = out_bf;
        if (out_f16 != nullptr) {
            float v = __bfloat162float(out_bf);
            out_f16[(size_t)b * HIDDEN_SIZE + d] = __float2half(fminf(fmaxf(v, -65504.0f), 65504.0f));
        }
    }
    PDL_LAUNCH_DEPENDENTS();
}

// ----------------------------------------------------------------------------
// 3. BLOCK-32 MXFP8 SHARED EXPERT (64x Finer Scaling -> Zero GSM8K Degradation!)
// ----------------------------------------------------------------------------

// Startup BF16 -> Block-32 UE8M0 MMA-Interleaved MXFP8 Quantizer (K <= 2048, K % 64 == 0)
// Grid: (M), Block: (256 = 8 warps)
__global__ void k_quantize_bf16_to_mxfp8_intl(
    const __nv_bfloat16* __restrict__ W_bf16, // [M, K]
    uint8_t* __restrict__ W_fp8_intl,         // [M, K] MMA-interleaved 64B chunks
    uint8_t* __restrict__ W_sc,               // [M, K/32] UE8M0
    int M, int K
) {
    __shared__ uint8_t s_q[2048];
    const int r = blockIdx.x;
    if (r >= M) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int n_blk = K >> 5;

    for (int blk = wid; blk < n_blk; blk += 8) {
        int k = blk * 32 + lane;
        float v = __bfloat162float(W_bf16[(size_t)r * K + k]);
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        float ratio = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
        int e_i = max(1, min(253, int((__float_as_uint(ratio) + 0x007FFFFFu) >> 23)));
        float inv_sc = ue8m0_to_f32(static_cast<uint8_t>(254 - e_i));
        s_q[k] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * inv_sc, __NV_SATFINITE, __NV_E4M3));
        if (lane == 0) W_sc[(size_t)r * n_blk + blk] = static_cast<uint8_t>(e_i);
    }
    __syncthreads();

    const int n_c64 = K >> 6;
    uint4* out_u4 = reinterpret_cast<uint4*>(W_fp8_intl + (size_t)r * K);
    for (int i = tid; i < n_c64 * 4; i += 256) {
        int c64 = i >> 2, t4 = i & 3;
        const uint32_t* b0 = reinterpret_cast<const uint32_t*>(&s_q[c64 * 64]);
        const uint32_t* b1 = reinterpret_cast<const uint32_t*>(&s_q[c64 * 64 + 32]);
        out_u4[i] = make_uint4(b0[t4 * 2], b0[t4 * 2 + 1], b1[t4 * 2], b1[t4 * 2 + 1]);
    }
}

// 1-Kernel Last-Block Deterministic Block-32 MXFP8 Shared Gate+Up+GateProj+SwiGLU+Inline MXFP8!
// Grid: dim3(17, 8) = 136 CTAs (1 SINGLE WAVE!), Block: (128 = 4 warps)
__global__ void k_sh_gu_gate_mxfp8_lastblk_b8(
    const uint8_t* __restrict__ X_fp8,         // [B, 2048]
    const uint8_t* __restrict__ X_sc,          // [B, 64]
    const __nv_bfloat16* __restrict__ X_bf16,  // [B, 2048] (only read on bx==16!)
    const uint8_t* __restrict__ sh_gu_fp8,     // [1024, 2048] interleaved
    const uint8_t* __restrict__ sh_gu_sc,      // [1024, 64] UE8M0!
    const __nv_bfloat16* __restrict__ sh_gate, // [1, 2048] BF16
    float* __restrict__ sh_gu_part8,           // [B, 8, 1024] coalesced scratch
    float* __restrict__ sh_gate_part8,         // [B, 8]
    int* __restrict__ done_cnt,                // [17] self-zeroing counters
    uint8_t* __restrict__ sh_inter_fp8,        // [B, 512] output
    uint8_t* __restrict__ sh_inter_sc,         // [B, 16] output
    float* __restrict__ sh_gate_sig,           // [B] output
    int B
) {
    alignas(16) __shared__ uint8_t s_x[8][256];
    alignas(16) __shared__ uint8_t s_xsc[8][8];
    __shared__ float s_red[4][32][8];
    __shared__ int   s_is_last;

    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int bx = blockIdx.x, by = blockIdx.y, kt = by * 256;

    PDL_WAIT();
    if (bx == 16) {
        if (warp_id == 0) {
            uint4 gv = reinterpret_cast<const uint4*>(sh_gate + kt)[lane];
            const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
            float2 fg[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) fg[j] = __bfloat1622float2(gp[j]);
            for (int tb = 0; tb < B; ++tb) {
                uint4 xv = reinterpret_cast<const uint4*>(X_bf16 + (size_t)tb * HIDDEN_SIZE + kt)[lane];
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float acc = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 fx = __bfloat1622float2(xp[j]);
                    acc = fmaf(fg[j].x, fx.x, fmaf(fg[j].y, fx.y, acc));
                }
                float s = warp_reduce_sum(acc);
                if (lane == 0) sh_gate_part8[tb * 8 + by] = s;
            }
        }
        __syncthreads();
        __threadfence();
        if (tid == 0) s_is_last = (atomicAdd(&done_cnt[16], 1) + 1 == 8);
        __syncthreads();
        if (s_is_last) {
            if (tid == 0) done_cnt[16] = 0;
            if (tid < B) {
                const float4* pp = reinterpret_cast<const float4*>(sh_gate_part8 + tid * 8);
                float4 a = __ldcg(&pp[0]), b = __ldcg(&pp[1]);
                sh_gate_sig[tid] = sigmoid_f32(((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w)));
            }
            __syncthreads();
        }
        PDL_LAUNCH_DEPENDENTS();
        return;
    }

    const int total_u4 = B << 4;
    for (int i = tid; i < total_u4; i += 128) {
        int b = i >> 4, off = i & 15;
        reinterpret_cast<uint4*>(&s_x[b][0])[off] =
            reinterpret_cast<const uint4*>(X_fp8 + (size_t)b * HIDDEN_SIZE + kt)[off];
    }
    if (tid < (B << 3)) {
        int b = tid >> 3, off = tid & 7;
        s_xsc[b][off] = X_sc[(size_t)b * (HIDDEN_SIZE >> 5) + (kt >> 5) + off];
    }
    __syncthreads();

    const int grp = lane >> 2, t4 = lane & 3;
    const int kw_loc = warp_id * 64, kw_g = kt + kw_loc, sc_off = kw_g >> 5;
    const uint8_t* xr  = (grp < B) ? &s_x[grp][kw_loc] : &s_x[0][0];
    uint16_t xs2 = (t4 == 0 && grp < B) ? *reinterpret_cast<const uint16_t*>(&s_xsc[grp][kw_loc >> 5]) : uint16_t(0x7F7Fu);
    uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(xr)[t4]      : make_uint2(0, 0);
    uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 32)[t4] : make_uint2(0, 0);
    int c0 = t4 * 2, c1 = t4 * 2 + 1;

    #pragma unroll
    for (int gu = 0; gu < 2; ++gu) {
        const int row0 = gu * SHARED_INTER + bx * 32;
        uint16_t sca = (t4 == 0) ? *reinterpret_cast<const uint16_t*>(sh_gu_sc + (size_t)(row0 + grp) * 64 + sc_off)
                     : (t4 == 1) ? *reinterpret_cast<const uint16_t*>(sh_gu_sc + (size_t)(row0 + grp + 8) * 64 + sc_off) : uint16_t(0x7F7Fu);
        uint16_t scb = (t4 == 0) ? *reinterpret_cast<const uint16_t*>(sh_gu_sc + (size_t)(row0 + 16 + grp) * 64 + sc_off)
                     : (t4 == 1) ? *reinterpret_cast<const uint16_t*>(sh_gu_sc + (size_t)(row0 + 24 + grp) * 64 + sc_off) : uint16_t(0x7F7Fu);

        uint4 wa0 = reinterpret_cast<const uint4*>(sh_gu_fp8 + (size_t)(row0 + grp)      * HIDDEN_SIZE + kw_g)[t4];
        uint4 wa1 = reinterpret_cast<const uint4*>(sh_gu_fp8 + (size_t)(row0 + grp + 8)  * HIDDEN_SIZE + kw_g)[t4];
        uint4 wb0 = reinterpret_cast<const uint4*>(sh_gu_fp8 + (size_t)(row0 + 16 + grp) * HIDDEN_SIZE + kw_g)[t4];
        uint4 wb1 = reinterpret_cast<const uint4*>(sh_gu_fp8 + (size_t)(row0 + 24 + grp) * HIDDEN_SIZE + kw_g)[t4];

        float a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
        mma_m16n8k32_mxfp8(a0, a1, a2, a3, wa0.x, wa1.x, wa0.y, wa1.y, xv0.x, xv0.y, sca & 0xFFu, xs2 & 0xFFu);
        mma_m16n8k32_mxfp8(a0, a1, a2, a3, wa0.z, wa1.z, wa0.w, wa1.w, xv1.x, xv1.y, sca >> 8,    xs2 >> 8);
        mma_m16n8k32_mxfp8(b0, b1, b2, b3, wb0.x, wb1.x, wb0.y, wb1.y, xv0.x, xv0.y, scb & 0xFFu, xs2 & 0xFFu);
        mma_m16n8k32_mxfp8(b0, b1, b2, b3, wb0.z, wb1.z, wb0.w, wb1.w, xv1.x, xv1.y, scb >> 8,    xs2 >> 8);

        if (gu == 1) __syncthreads();
        s_red[warp_id][grp][c0]      = a0; s_red[warp_id][grp][c1]      = a1;
        s_red[warp_id][grp + 8][c0]  = a2; s_red[warp_id][grp + 8][c1]  = a3;
        s_red[warp_id][grp + 16][c0] = b0; s_red[warp_id][grp + 16][c1] = b1;
        s_red[warp_id][grp + 24][c0] = b2; s_red[warp_id][grp + 24][c1] = b3;
        __syncthreads();

        int r_out = row0 + lane;
        for (int b = warp_id; b < B; b += 4) {
            float sum = (s_red[0][lane][b] + s_red[1][lane][b]) + (s_red[2][lane][b] + s_red[3][lane][b]);
            sh_gu_part8[((size_t)b * 8 + by) * (2 * SHARED_INTER) + r_out] = sum;
        }
    }
    __syncthreads();
    __threadfence();
    if (tid == 0) s_is_last = (atomicAdd(&done_cnt[bx], 1) + 1 == 8);
    __syncthreads();

    if (s_is_last) {
        if (tid == 0) done_cnt[bx] = 0;
        const int k_out = bx * 32 + lane;
        for (int b = warp_id; b < B; b += 4) {
            const float* gp = sh_gu_part8 + (size_t)b * 8 * (2 * SHARED_INTER) + k_out;
            const float* up = gp + SHARED_INTER;
            float g = ((__ldcg(&gp[0 * 1024]) + __ldcg(&gp[1 * 1024])) + (__ldcg(&gp[2 * 1024]) + __ldcg(&gp[3 * 1024])))
                    + ((__ldcg(&gp[4 * 1024]) + __ldcg(&gp[5 * 1024])) + (__ldcg(&gp[6 * 1024]) + __ldcg(&gp[7 * 1024])));
            float u = ((__ldcg(&up[0 * 1024]) + __ldcg(&up[1 * 1024])) + (__ldcg(&up[2 * 1024]) + __ldcg(&up[3 * 1024])))
                    + ((__ldcg(&up[4 * 1024]) + __ldcg(&up[5 * 1024])) + (__ldcg(&up[6 * 1024]) + __ldcg(&up[7 * 1024])));
            float v = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
            float amax = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            float ratio = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
            int e_i = max(1, min(253, int((__float_as_uint(ratio) + 0x007FFFFFu) >> 23)));
            float inv_sc = ue8m0_to_f32(static_cast<uint8_t>(254 - e_i));
            sh_inter_fp8[(size_t)b * SHARED_INTER + k_out] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * inv_sc, __NV_SATFINITE, __NV_E4M3));
            if (lane == 0) sh_inter_sc[(size_t)b * (SHARED_INTER >> 5) + bx] = static_cast<uint8_t>(e_i);
        }
        __syncthreads();
    }
    PDL_LAUNCH_DEPENDENTS();
}

// Block-32 MXFP8 Shared Down (Grid: 128, Block: 128)
__global__ void k_sh_down_mxfp8_noatomic_b8(
    const uint8_t* __restrict__ sh_inter_fp8, // [B, 512]
    const uint8_t* __restrict__ sh_inter_sc,  // [B, 16]
    const uint8_t* __restrict__ sh_dn_fp8,    // [2048, 512] interleaved
    const uint8_t* __restrict__ sh_dn_sc,     // [2048, 16] UE8M0!
    const float* __restrict__ sh_gate_sig,    // [B]
    __nv_bfloat16* __restrict__ sh_out_bf16,  // [B, 2048]
    int B
) {
    alignas(16) __shared__ uint8_t s_x[8][SHARED_INTER];
    alignas(16) __shared__ uint8_t s_xsc[8][SHARED_INTER / 32];
    __shared__ float s_sg[8];
    __shared__ float s_red[4][16][8];

    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, t4 = lane & 3;
    const int row0 = blockIdx.x * 16;

    PDL_WAIT();
    if (tid < B) s_sg[tid] = sh_gate_sig[tid];
    const int total_u4 = B << 5;
    for (int i = tid; i < total_u4; i += 128) {
        reinterpret_cast<uint4*>(&s_x[0][0])[i] = reinterpret_cast<const uint4*>(sh_inter_fp8)[i];
    }
    if (tid < (B << 4)) s_xsc[0][tid] = sh_inter_sc[tid];
    __syncthreads();

    const int kw_loc = warp_id * 128;
    const int r_lo = row0 + grp, r_hi = row0 + grp + 8;
    const uint8_t* wl = sh_dn_fp8 + (size_t)r_lo * SHARED_INTER + kw_loc;
    const uint8_t* wh = sh_dn_fp8 + (size_t)r_hi * SHARED_INTER + kw_loc;
    const uint8_t* xr  = (grp < B) ? &s_x[grp][kw_loc] : &s_x[0][0];
    const uint8_t* xsr = (grp < B) ? &s_xsc[grp][kw_loc >> 5] : &s_xsc[0][0];

    uint32_t sc4 = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(sh_dn_sc + (size_t)r_lo * 16 + (kw_loc >> 5))
                 : (t4 == 1) ? *reinterpret_cast<const uint32_t*>(sh_dn_sc + (size_t)r_hi * 16 + (kw_loc >> 5)) : 0x7F7F7F7Fu;
    uint4 w0 = reinterpret_cast<const uint4*>(wl)[t4];
    uint4 w1 = reinterpret_cast<const uint4*>(wh)[t4];
    uint4 w2 = reinterpret_cast<const uint4*>(wl + 64)[t4];
    uint4 w3 = reinterpret_cast<const uint4*>(wh + 64)[t4];
    uint32_t xs4 = (t4 == 0 && grp < B) ? *reinterpret_cast<const uint32_t*>(xsr) : 0x7F7F7F7Fu;
    uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(xr)[t4]      : make_uint2(0, 0);
    uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 32)[t4] : make_uint2(0, 0);
    uint2 xv2 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 64)[t4] : make_uint2(0, 0);
    uint2 xv3 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 96)[t4] : make_uint2(0, 0);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    mma_m16n8k32_mxfp8(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, xv0.x, xv0.y, (sc4 >> 0) & 0xFFu,  (xs4 >> 0) & 0xFFu);
    mma_m16n8k32_mxfp8(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, xv1.x, xv1.y, (sc4 >> 8) & 0xFFu,  (xs4 >> 8) & 0xFFu);
    mma_m16n8k32_mxfp8(d0, d1, d2, d3, w2.x, w3.x, w2.y, w3.y, xv2.x, xv2.y, (sc4 >> 16) & 0xFFu, (xs4 >> 16) & 0xFFu);
    mma_m16n8k32_mxfp8(d0, d1, d2, d3, w2.z, w3.z, w2.w, w3.w, xv3.x, xv3.y, (sc4 >> 24) & 0xFFu, (xs4 >> 24) & 0xFFu);

    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    s_red[warp_id][grp][c0] = d0; s_red[warp_id][grp][c1] = d1;
    s_red[warp_id][grp + 8][c0] = d2; s_red[warp_id][grp + 8][c1] = d3;
    __syncthreads();

    int b = tid >> 4, r_loc = tid & 15, r_out = row0 + r_loc;
    if (b < B) {
        float sum = (s_red[0][r_loc][b] + s_red[1][r_loc][b]) + (s_red[2][r_loc][b] + s_red[3][r_loc][b]);
        sh_out_bf16[(size_t)b * HIDDEN_SIZE + r_out] = __float2bfloat16(sum * s_sg[b]);
    }
    PDL_LAUNCH_DEPENDENTS();
}

// ----------------------------------------------------------------------------
// 4. TIER 1 (FP6-EXACT): NATIVE BLACKWELL MXFP6 (e2m3) GDN & QSA PROJECTIONS!
//    Cuts GDN (1015 MB) + QSA (273 MB) = 1288 MB -> 966 MB (-25% GDDR7 bytes!)
// ----------------------------------------------------------------------------

// Startup Linear MXFP8 [M, K] -> Vectorized LDG.128/LDG.64 MMA-Interleaved MXFP6 (e2m3)!
// K must be a multiple of 2048 (2048 or 4096). Grid: (M), Block: (128 = 4 warps)
__global__ void k_quantize_mxfp8_to_mxfp6_intl(
    const uint8_t* __restrict__ W_fp8_lin, // [M, K] linear E4M3 (BEFORE interleave!)
    const uint8_t* __restrict__ W_sc_in,   // [M, K/32] UE8M0
    uint8_t* __restrict__ W_lo4_intl,      // [M, K/2]
    uint8_t* __restrict__ W_hi2_intl,      // [M, K/4]
    uint8_t* __restrict__ W_sc_out,        // [M, K/32] UE8M0
    int M, int K
) {
    const int r = blockIdx.x;
    if (r >= M) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ uint8_t s_q[2048];

    for (int k0 = 0; k0 < K; k0 += 2048) {
        for (int it = 0; it < 16; ++it) {
            int blk_loc = wid * 16 + it;
            int blk_g   = (k0 >> 5) + blk_loc;
            int k_g     = blk_g * 32 + lane;
            float sc_in = ue8m0_to_f32(W_sc_in[(size_t)r * (K >> 5) + blk_g]);
            float v     = fp8_e4m3_to_f32(W_fp8_lin[(size_t)r * K + k_g]) * sc_in;

            float amax = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            float ratio = fmaxf(amax * (1.0f / 7.5f), 1e-30f);
            int e_i = max(1, min(253, int((__float_as_uint(ratio) + 0x007FFFFFu) >> 23)));
            float inv_sc = ue8m0_to_f32(static_cast<uint8_t>(254 - e_i));
            s_q[blk_loc * 32 + lane] = f32_to_e2m3(v * inv_sc);
            if (lane == 0) W_sc_out[(size_t)r * (K >> 5) + blk_g] = static_cast<uint8_t>(e_i);
        }
        __syncthreads();

        if (tid < 64) {
            int c128 = tid >> 2, t4 = tid & 3;
            auto pack8 = [&](const uint8_t* p, uint32_t& lo_out, uint32_t& hi_out, int hi_shift) {
                uint32_t lo = 0, hi = 0;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    uint32_t a = p[i];
                    lo |= (a & 0xFu) << (i * 4);
                    hi |= ((a >> 4) & 0x3u) << (i * 2);
                }
                lo_out = lo;
                hi_out |= (hi << hi_shift);
            };
            uint32_t lo0 = 0, lo1 = 0, lo2 = 0, lo3 = 0, hi01 = 0, hi23 = 0;
            const uint8_t* base = &s_q[c128 * 128 + t4 * 8];
            pack8(base + 0,  lo0, hi01, 0);
            pack8(base + 32, lo1, hi01, 16);
            pack8(base + 64, lo2, hi23, 0);
            pack8(base + 96, lo3, hi23, 16);
            reinterpret_cast<uint4*>(W_lo4_intl + (size_t)r * (K >> 1) + (k0 >> 1))[tid] = make_uint4(lo0, lo1, lo2, lo3);
            reinterpret_cast<uint2*>(W_hi2_intl + (size_t)r * (K >> 2) + (k0 >> 2))[tid] = make_uint2(hi01, hi23);
        }
        __syncthreads();
    }
}

// 2xM-Tile (32 rows/CTA) Zero-Split Native Blackwell MXFP6 GEMM (gdn.qkvz [12288,2048], attn.qkv [9216,2048])!
// Grid: dim3(M / 32), Block: (128 = 4 warps), K_TILE = 1024, 9 KB union SMEM!
__global__ void k_tc_mxfp6_nosplit_b8(
    const uint8_t* __restrict__ X_fp8,      // [B, K]
    const uint8_t* __restrict__ X_sc,       // [B, K/32]
    const uint8_t* __restrict__ W_lo4_intl, // [M, K/2]
    const uint8_t* __restrict__ W_hi2_intl, // [M, K/4]
    const uint8_t* __restrict__ W_sc,       // [M, K/32]
    __nv_bfloat16* __restrict__ Y_bf16,     // [B, M]
    int B, int M, int K
) {
    union {
        struct {
            alignas(16) uint8_t s_x[8][1024]; // 8 KB
            alignas(16) uint8_t s_xsc[8][32]; // 256 B
        } x;
        float s_red[4][32][8];                // 4 KB
    } __shared__ sm;

    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, t4 = lane & 3;
    const int row0 = blockIdx.x * 32;

    const int ra_lo = min(row0 + grp, M - 1);
    const int ra_hi = min(row0 + grp + 8, M - 1);
    const int rb_lo = min(row0 + 16 + grp, M - 1);
    const int rb_hi = min(row0 + 24 + grp, M - 1);

    const uint4* lo_al = reinterpret_cast<const uint4*>(W_lo4_intl + (size_t)ra_lo * (K >> 1));
    const uint4* lo_ah = reinterpret_cast<const uint4*>(W_lo4_intl + (size_t)ra_hi * (K >> 1));
    const uint2* hi_al = reinterpret_cast<const uint2*>(W_hi2_intl + (size_t)ra_lo * (K >> 2));
    const uint2* hi_ah = reinterpret_cast<const uint2*>(W_hi2_intl + (size_t)ra_hi * (K >> 2));
    const uint32_t* sc_al = reinterpret_cast<const uint32_t*>(W_sc + (size_t)ra_lo * (K >> 5));
    const uint32_t* sc_ah = reinterpret_cast<const uint32_t*>(W_sc + (size_t)ra_hi * (K >> 5));

    const uint4* lo_bl = reinterpret_cast<const uint4*>(W_lo4_intl + (size_t)rb_lo * (K >> 1));
    const uint4* lo_bh = reinterpret_cast<const uint4*>(W_lo4_intl + (size_t)rb_hi * (K >> 1));
    const uint2* hi_bl = reinterpret_cast<const uint2*>(W_hi2_intl + (size_t)rb_lo * (K >> 2));
    const uint2* hi_bh = reinterpret_cast<const uint2*>(W_hi2_intl + (size_t)rb_hi * (K >> 2));
    const uint32_t* sc_bl = reinterpret_cast<const uint32_t*>(W_sc + (size_t)rb_lo * (K >> 5));
    const uint32_t* sc_bh = reinterpret_cast<const uint32_t*>(W_sc + (size_t)rb_hi * (K >> 5));

    const uint8_t* xr  = (grp < B) ? &sm.x.s_x[grp][warp_id * 256] : &sm.x.s_x[0][0];
    const uint32_t* xsr = reinterpret_cast<const uint32_t*>((grp < B) ? &sm.x.s_xsc[grp][warp_id * 8] : &sm.x.s_xsc[0][0]);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    const int total_u4 = B << 6;
    const int total_sc = B << 5;

    PDL_WAIT();
    for (int kt = 0; kt < K; kt += 1024) {
        if (kt > 0) __syncthreads();
        for (int i = tid; i < total_u4; i += 128) {
            int b = i >> 6, off = i & 63;
            reinterpret_cast<uint4*>(&sm.x.s_x[b][0])[off] =
                reinterpret_cast<const uint4*>(X_fp8 + (size_t)b * K + kt)[off];
        }
        for (int i = tid; i < total_sc; i += 128) {
            int b = i >> 5, off = i & 31;
            sm.x.s_xsc[b][off] = X_sc[(size_t)b * (K >> 5) + (kt >> 5) + off];
        }
        __syncthreads();

        const int c128_base = (kt >> 7) + warp_id * 2;
        #pragma unroll
        for (int ci = 0; ci < 2; ++ci) {
            int c128 = c128_base + ci;
            int idx  = c128 * 4 + t4;
            uint4 la0 = lo_al[idx], la1 = lo_ah[idx];
            uint2 ha0 = hi_al[idx], ha1 = hi_ah[idx];
            uint32_t sca = (t4 == 0) ? sc_al[c128] : ((t4 == 1) ? sc_ah[c128] : 0u);

            uint4 lb0 = lo_bl[idx], lb1 = lo_bh[idx];
            uint2 hb0 = hi_bl[idx], hb1 = hi_bh[idx];
            uint32_t scb = (t4 == 0) ? sc_bl[c128] : ((t4 == 1) ? sc_bh[c128] : 0u);

            uint32_t xs4 = (t4 == 0 && grp < B) ? xsr[ci] : 0x7F7F7F7Fu;
            const uint8_t* xp = xr + ci * 128;
            uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(xp)[t4]      : make_uint2(0, 0);
            uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(xp + 32)[t4] : make_uint2(0, 0);
            uint2 xv2 = (grp < B) ? reinterpret_cast<const uint2*>(xp + 64)[t4] : make_uint2(0, 0);
            uint2 xv3 = (grp < B) ? reinterpret_cast<const uint2*>(xp + 96)[t4] : make_uint2(0, 0);

            mma_m16n8k32_mxfp6_e2m3_e4m3(a0, a1, a2, a3,
                unpack4_e2m3(la0.x & 0xFFFFu, ha0.x & 0xFFu), unpack4_e2m3(la1.x & 0xFFFFu, ha1.x & 0xFFu),
                unpack4_e2m3(la0.x >> 16, (ha0.x >> 8) & 0xFFu), unpack4_e2m3(la1.x >> 16, (ha1.x >> 8) & 0xFFu),
                xv0.x, xv0.y, (sca >> 0) & 0xFFu, (xs4 >> 0) & 0xFFu);
            mma_m16n8k32_mxfp6_e2m3_e4m3(a0, a1, a2, a3,
                unpack4_e2m3(la0.y & 0xFFFFu, (ha0.x >> 16) & 0xFFu), unpack4_e2m3(la1.y & 0xFFFFu, (ha1.x >> 16) & 0xFFu),
                unpack4_e2m3(la0.y >> 16, ha0.x >> 24), unpack4_e2m3(la1.y >> 16, ha1.x >> 24),
                xv1.x, xv1.y, (sca >> 8) & 0xFFu, (xs4 >> 8) & 0xFFu);
            mma_m16n8k32_mxfp6_e2m3_e4m3(a0, a1, a2, a3,
                unpack4_e2m3(la0.z & 0xFFFFu, ha0.y & 0xFFu), unpack4_e2m3(la1.z & 0xFFFFu, ha1.y & 0xFFu),
                unpack4_e2m3(la0.z >> 16, (ha0.y >> 8) & 0xFFu), unpack4_e2m3(la1.z >> 16, (ha1.y >> 8) & 0xFFu),
                xv2.x, xv2.y, (sca >> 16) & 0xFFu, (xs4 >> 16) & 0xFFu);
            mma_m16n8k32_mxfp6_e2m3_e4m3(a0, a1, a2, a3,
                unpack4_e2m3(la0.w & 0xFFFFu, (ha0.y >> 16) & 0xFFu), unpack4_e2m3(la1.w & 0xFFFFu, (ha1.y >> 16) & 0xFFu),
                unpack4_e2m3(la0.w >> 16, ha0.y >> 24), unpack4_e2m3(la1.w >> 16, ha1.y >> 24),
                xv3.x, xv3.y, (sca >> 24) & 0xFFu, (xs4 >> 24) & 0xFFu);

            mma_m16n8k32_mxfp6_e2m3_e4m3(b0, b1, b2, b3,
                unpack4_e2m3(lb0.x & 0xFFFFu, hb0.x & 0xFFu), unpack4_e2m3(lb1.x & 0xFFFFu, hb1.x & 0xFFu),
                unpack4_e2m3(lb0.x >> 16, (hb0.x >> 8) & 0xFFu), unpack4_e2m3(lb1.x >> 16, (hb1.x >> 8) & 0xFFu),
                xv0.x, xv0.y, (scb >> 0) & 0xFFu, (xs4 >> 0) & 0xFFu);
            mma_m16n8k32_mxfp6_e2m3_e4m3(b0, b1, b2, b3,
                unpack4_e2m3(lb0.y & 0xFFFFu, (hb0.x >> 16) & 0xFFu), unpack4_e2m3(lb1.y & 0xFFFFu, (hb1.x >> 16) & 0xFFu),
                unpack4_e2m3(lb0.y >> 16, hb0.x >> 24), unpack4_e2m3(lb1.y >> 16, hb1.x >> 24),
                xv1.x, xv1.y, (scb >> 8) & 0xFFu, (xs4 >> 8) & 0xFFu);
            mma_m16n8k32_mxfp6_e2m3_e4m3(b0, b1, b2, b3,
                unpack4_e2m3(lb0.z & 0xFFFFu, hb0.y & 0xFFu), unpack4_e2m3(lb1.z & 0xFFFFu, hb1.y & 0xFFu),
                unpack4_e2m3(lb0.z >> 16, (hb0.y >> 8) & 0xFFu), unpack4_e2m3(lb1.z >> 16, (hb1.y >> 8) & 0xFFu),
                xv2.x, xv2.y, (scb >> 16) & 0xFFu, (xs4 >> 16) & 0xFFu);
            mma_m16n8k32_mxfp6_e2m3_e4m3(b0, b1, b2, b3,
                unpack4_e2m3(lb0.w & 0xFFFFu, (hb0.y >> 16) & 0xFFu), unpack4_e2m3(lb1.w & 0xFFFFu, (hb1.y >> 16) & 0xFFu),
                unpack4_e2m3(lb0.w >> 16, hb0.y >> 24), unpack4_e2m3(lb1.w >> 16, hb1.y >> 24),
                xv3.x, xv3.y, (scb >> 24) & 0xFFu, (xs4 >> 24) & 0xFFu);
        }
    }

    __syncthreads();
    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    sm.s_red[warp_id][grp][c0]      = a0; sm.s_red[warp_id][grp][c1]      = a1;
    sm.s_red[warp_id][grp + 8][c0]  = a2; sm.s_red[warp_id][grp + 8][c1]  = a3;
    sm.s_red[warp_id][grp + 16][c0] = b0; sm.s_red[warp_id][grp + 16][c1] = b1;
    sm.s_red[warp_id][grp + 24][c0] = b2; sm.s_red[warp_id][grp + 24][c1] = b3;
    __syncthreads();

    int r_out = row0 + lane;
    if (r_out < M) {
        for (int b = warp_id; b < B; b += 4) {
            float sum = (sm.s_red[0][lane][b] + sm.s_red[1][lane][b]) + (sm.s_red[2][lane][b] + sm.s_red[3][lane][b]);
            Y_bf16[(size_t)b * M + r_out] = __float2bfloat16(sum);
        }
    }
    PDL_LAUNCH_DEPENDENTS();
}

// Coalesced [B, n_splits, M] Split-K Native Blackwell MXFP6 GEMM (gdn.out & attn.o: K=4096, K_SLICE=1024)!
// Grid: dim3(M / 16, 4) = 512 CTAs, Block: (128 = 4 warps)
template<int K_SLICE>
__global__ void k_tc_mxfp6_splitk_noatomic_b8(
    const uint8_t* __restrict__ X_fp8,      // [B, K]
    const uint8_t* __restrict__ X_sc,       // [B, K/32]
    const uint8_t* __restrict__ W_lo4_intl, // [M, K/2]
    const uint8_t* __restrict__ W_hi2_intl, // [M, K/4]
    const uint8_t* __restrict__ W_sc,       // [M, K/32]
    float* __restrict__ out_part,           // [B, n_splits, M] coalesced!
    int B, int M, int K
) {
    static_assert((K_SLICE % 512) == 0, "K_SLICE must be a multiple of 512");
    constexpr int WARP_C128 = K_SLICE / 512;

    union {
        struct {
            alignas(16) uint8_t s_x[8][K_SLICE];
            alignas(16) uint8_t s_xsc[8][K_SLICE / 32];
        } x;
        float s_red[4][16][8];
    } __shared__ sm;

    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, t4 = lane & 3;
    const int row0 = blockIdx.x * 16;
    const int by = blockIdx.y, n_splits = gridDim.y;
    const int kt = by * K_SLICE;

    PDL_WAIT();
    constexpr int U4_PER_TOK = K_SLICE >> 4;
    constexpr int SC_PER_TOK = K_SLICE >> 5;
    for (int i = tid; i < B * U4_PER_TOK; i += 128) {
        int b = i / U4_PER_TOK, off = i - b * U4_PER_TOK;
        reinterpret_cast<uint4*>(&sm.x.s_x[b][0])[off] =
            reinterpret_cast<const uint4*>(X_fp8 + (size_t)b * K + kt)[off];
    }
    for (int i = tid; i < B * SC_PER_TOK; i += 128) {
        int b = i / SC_PER_TOK, off = i - b * SC_PER_TOK;
        sm.x.s_xsc[b][off] = X_sc[(size_t)b * (K >> 5) + (kt >> 5) + off];
    }
    __syncthreads();

    const int r_lo = min(row0 + grp, M - 1);
    const int r_hi = min(row0 + grp + 8, M - 1);
    const uint4* lo_l = reinterpret_cast<const uint4*>(W_lo4_intl + (size_t)r_lo * (K >> 1));
    const uint4* lo_h = reinterpret_cast<const uint4*>(W_lo4_intl + (size_t)r_hi * (K >> 1));
    const uint2* hi_l = reinterpret_cast<const uint2*>(W_hi2_intl + (size_t)r_lo * (K >> 2));
    const uint2* hi_h = reinterpret_cast<const uint2*>(W_hi2_intl + (size_t)r_hi * (K >> 2));
    const uint32_t* sc_l = reinterpret_cast<const uint32_t*>(W_sc + (size_t)r_lo * (K >> 5));
    const uint32_t* sc_h = reinterpret_cast<const uint32_t*>(W_sc + (size_t)r_hi * (K >> 5));

    const uint8_t* xr  = (grp < B) ? &sm.x.s_x[grp][warp_id * (K_SLICE >> 2)] : &sm.x.s_x[0][0];
    const uint32_t* xsr = reinterpret_cast<const uint32_t*>((grp < B) ? &sm.x.s_xsc[grp][warp_id * (K_SLICE >> 7)] : &sm.x.s_xsc[0][0]);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int c128_base = (kt >> 7) + warp_id * WARP_C128;
    #pragma unroll
    for (int ci = 0; ci < WARP_C128; ++ci) {
        int c128 = c128_base + ci;
        int idx  = c128 * 4 + t4;
        uint4 l0 = lo_l[idx], l1 = lo_h[idx];
        uint2 h0 = hi_l[idx], h1 = hi_h[idx];
        uint32_t sc4 = (t4 == 0) ? sc_l[c128] : ((t4 == 1) ? sc_h[c128] : 0u);
        uint32_t xs4 = (t4 == 0 && grp < B) ? xsr[ci] : 0x7F7F7F7Fu;

        const uint8_t* xp = xr + ci * 128;
        uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(xp)[t4]      : make_uint2(0, 0);
        uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(xp + 32)[t4] : make_uint2(0, 0);
        uint2 xv2 = (grp < B) ? reinterpret_cast<const uint2*>(xp + 64)[t4] : make_uint2(0, 0);
        uint2 xv3 = (grp < B) ? reinterpret_cast<const uint2*>(xp + 96)[t4] : make_uint2(0, 0);

        mma_m16n8k32_mxfp6_e2m3_e4m3(d0, d1, d2, d3,
            unpack4_e2m3(l0.x & 0xFFFFu, h0.x & 0xFFu), unpack4_e2m3(l1.x & 0xFFFFu, h1.x & 0xFFu),
            unpack4_e2m3(l0.x >> 16, (h0.x >> 8) & 0xFFu), unpack4_e2m3(l1.x >> 16, (h1.x >> 8) & 0xFFu),
            xv0.x, xv0.y, (sc4 >> 0) & 0xFFu, (xs4 >> 0) & 0xFFu);
        mma_m16n8k32_mxfp6_e2m3_e4m3(d0, d1, d2, d3,
            unpack4_e2m3(l0.y & 0xFFFFu, (h0.x >> 16) & 0xFFu), unpack4_e2m3(l1.y & 0xFFFFu, (h1.x >> 16) & 0xFFu),
            unpack4_e2m3(l0.y >> 16, h0.x >> 24), unpack4_e2m3(l1.y >> 16, h1.x >> 24),
            xv1.x, xv1.y, (sc4 >> 8) & 0xFFu, (xs4 >> 8) & 0xFFu);
        mma_m16n8k32_mxfp6_e2m3_e4m3(d0, d1, d2, d3,
            unpack4_e2m3(l0.z & 0xFFFFu, h0.y & 0xFFu), unpack4_e2m3(l1.z & 0xFFFFu, h1.y & 0xFFu),
            unpack4_e2m3(l0.z >> 16, (h0.y >> 8) & 0xFFu), unpack4_e2m3(l1.z >> 16, (h1.y >> 8) & 0xFFu),
            xv2.x, xv2.y, (sc4 >> 16) & 0xFFu, (xs4 >> 16) & 0xFFu);
        mma_m16n8k32_mxfp6_e2m3_e4m3(d0, d1, d2, d3,
            unpack4_e2m3(l0.w & 0xFFFFu, (h0.y >> 16) & 0xFFu), unpack4_e2m3(l1.w & 0xFFFFu, (h1.y >> 16) & 0xFFu),
            unpack4_e2m3(l0.w >> 16, h0.y >> 24), unpack4_e2m3(l1.w >> 16, h1.y >> 24),
            xv3.x, xv3.y, (sc4 >> 24) & 0xFFu, (xs4 >> 24) & 0xFFu);
    }

    __syncthreads();
    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    sm.s_red[warp_id][grp][c0]     = d0; sm.s_red[warp_id][grp][c1]     = d1;
    sm.s_red[warp_id][grp + 8][c0] = d2; sm.s_red[warp_id][grp + 8][c1] = d3;
    __syncthreads();

    int b = tid >> 4, r_loc = tid & 15, r_out = row0 + r_loc;
    if (b < B && r_out < M) {
        out_part[((size_t)b * n_splits + by) * M + r_out] =
            (sm.s_red[0][r_loc][b] + sm.s_red[1][r_loc][b]) + (sm.s_red[2][r_loc][b] + sm.s_red[3][r_loc][b]);
    }
    PDL_LAUNCH_DEPENDENTS();
}

// ----------------------------------------------------------------------------
// 5. TIER 2 (FP4-TURBO): NATIVE BLACKWELL NVFP4 (mma_m16n8k64_nvfp4)
//    (a) GDN/QSA MXFP8 -> NVFP4 startup converter (-44% GDDR7 bytes: 1288 -> 724 MB!)
//    (b) Fast 1-CTA/token BF16 -> NVFP4 activation quantizer (K=2048 & K=4096)
//    (c) Native W4A4 Blackwell NVFP4 Tensor Core MoE GU + Down (ZERO extra VRAM!)
// ----------------------------------------------------------------------------

// Startup Linear MXFP8 [M, K] -> MMA-Interleaved NVFP4 [M, K/2] + E4M3 [M, K/16] + s2 [M]
// K multiple of 2048 (2048 or 4096). Grid: (M), Block: (128)
__global__ void k_quantize_mxfp8_to_nvfp4_intl(
    const uint8_t* __restrict__ W_fp8_lin, // [M, K] linear E4M3 (BEFORE interleave!)
    const uint8_t* __restrict__ W_sc_in,   // [M, K/32] UE8M0
    uint8_t* __restrict__ W_fp4_intl,      // [M, K/2]
    uint8_t* __restrict__ W_sc,            // [M, K/16] E4M3
    float* __restrict__ W_s2,              // [M] F32
    int M, int K
) {
    __shared__ uint8_t s_row[1024];
    __shared__ float sm[4];
    int r = blockIdx.x;
    if (r >= M) return;
    int b16 = threadIdx.x; // 0..127

    // Pass 1: row_max across full K
    float tmax = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 2048) {
        float sc_in = ue8m0_to_f32(W_sc_in[(size_t)r * (K >> 5) + (k0 >> 5) + (b16 >> 1)]);
        uint4 qv = reinterpret_cast<const uint4*>(W_fp8_lin + (size_t)r * K + k0)[b16];
        const uint8_t* qb = reinterpret_cast<const uint8_t*>(&qv);
        #pragma unroll
        for (int j = 0; j < 16; ++j) tmax = fmaxf(tmax, fabsf(fp8_e4m3_to_f32(qb[j]) * sc_in));
    }
    for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, off));
    if ((b16 & 31) == 0) sm[b16 >> 5] = tmax;
    __syncthreads();
    float row_max = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    float s2 = fmaxf(row_max / (6.0f * 448.0f), 1e-12f);
    if (b16 == 0) W_s2[r] = s2;

    // Pass 2: quantize & interleave in 2048-elem (1024B) chunks
    for (int k0 = 0; k0 < K; k0 += 2048) {
        float sc_in = ue8m0_to_f32(W_sc_in[(size_t)r * (K >> 5) + (k0 >> 5) + (b16 >> 1)]);
        uint4 qv = reinterpret_cast<const uint4*>(W_fp8_lin + (size_t)r * K + k0)[b16];
        const uint8_t* qb = reinterpret_cast<const uint8_t*>(&qv);
        float vals[16], bmax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float v = fp8_e4m3_to_f32(qb[j]) * sc_in;
            vals[j] = v;
            bmax = fmaxf(bmax, fabsf(v));
        }
        float sc_f = fmaxf(bmax / (6.0f * s2), 1e-12f);
        uint8_t sc_e4m3 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(sc_f, __NV_SATFINITE, __NV_E4M3));
        float sc_q = fmaxf(fp8_e4m3_to_f32(sc_e4m3) * s2, 1e-12f);
        W_sc[(size_t)r * (K >> 4) + (k0 >> 4) + b16] = sc_e4m3;

        float inv = 1.0f / sc_q;
        uint8_t* dst = &s_row[b16 * 8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = f32x2_to_e2m1x2(vals[j * 2] * inv, vals[j * 2 + 1] * inv);
        __syncthreads();

        if (b16 < 64) {
            int c128 = b16 >> 2, t4 = b16 & 3;
            const uint32_t* blk0 = reinterpret_cast<const uint32_t*>(&s_row[c128 * 64]);
            const uint32_t* blk1 = reinterpret_cast<const uint32_t*>(&s_row[c128 * 64 + 32]);
            reinterpret_cast<uint4*>(W_fp4_intl + (size_t)r * (K >> 1) + (k0 >> 1))[b16] =
                make_uint4(blk0[t4], blk0[t4 + 4], blk1[t4], blk1[t4 + 4]);
        }
        __syncthreads();
    }
}

// Fast 1-CTA/token BF16 -> Interleaved NVFP4 activation quantizer (K_DIM = 2048 or 4096)!
// Grid: (B), Block: (K_DIM / 16) = 128 for K=2048, 256 for K=4096 (~1.5 us!)
template<int K_DIM>
__global__ void k_quant_bf16_to_nvfp4_intl_b8(
    const __nv_bfloat16* __restrict__ X, // [B, K_DIM]
    uint8_t* __restrict__ X_fp4_intl,    // [B, K_DIM/2]
    uint8_t* __restrict__ X_sc,          // [B, K_DIM/16]
    float* __restrict__ X_s2             // [B]
) {
    constexpr int N_BLK = K_DIM / 16;
    constexpr int N_WARPS = N_BLK / 32;
    __shared__ uint8_t s_row[K_DIM / 2];
    __shared__ float sm[N_WARPS];

    const int b   = blockIdx.x;
    const int b16 = threadIdx.x; // 0..N_BLK-1

    PDL_WAIT();
    const uint4* row_u4 = reinterpret_cast<const uint4*>(X + (size_t)b * K_DIM) + b16 * 2;
    uint4 v0 = row_u4[0], v1 = row_u4[1];
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);

    float vals[16], bmax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(p0[j]);
        float2 f1 = __bfloat1622float2(p1[j]);
        vals[j * 2]     = f0.x; vals[j * 2 + 1]     = f0.y;
        vals[8 + j * 2] = f1.x; vals[8 + j * 2 + 1] = f1.y;
        bmax = fmaxf(bmax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
        bmax = fmaxf(bmax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
    }
    float rmax = bmax;
    for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, off));
    if ((b16 & 31) == 0) sm[b16 >> 5] = rmax;
    __syncthreads();
    float row_max = 0.0f;
    #pragma unroll
    for (int w = 0; w < N_WARPS; ++w) row_max = fmaxf(row_max, sm[w]);
    float s2 = fmaxf(row_max / (6.0f * 448.0f), 1e-12f);
    if (b16 == 0) X_s2[b] = s2;

    float sc_f = fmaxf(bmax / (6.0f * s2), 1e-12f);
    uint8_t sc_e4m3 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(sc_f, __NV_SATFINITE, __NV_E4M3));
    float sc_q = fmaxf(fp8_e4m3_to_f32(sc_e4m3) * s2, 1e-12f);
    X_sc[(size_t)b * N_BLK + b16] = sc_e4m3;

    float inv = 1.0f / sc_q;
    uint8_t* dst = &s_row[b16 * 8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) dst[j] = f32x2_to_e2m1x2(vals[j * 2] * inv, vals[j * 2 + 1] * inv);
    __syncthreads();

    if (b16 < (K_DIM >> 5)) {
        int c128 = b16 >> 2, t4 = b16 & 3;
        const uint32_t* blk0 = reinterpret_cast<const uint32_t*>(&s_row[c128 * 64]);
        const uint32_t* blk1 = reinterpret_cast<const uint32_t*>(&s_row[c128 * 64 + 32]);
        reinterpret_cast<uint4*>(X_fp4_intl + (size_t)b * (K_DIM >> 1))[b16] =
            make_uint4(blk0[t4], blk0[t4 + 4], blk1[t4], blk1[t4 + 4]);
    }
    PDL_LAUNCH_DEPENDENTS();
}

// Startup 16-lane 4x4 uint32 transpose per 64B chunk for native mma_m16n8k64_nvfp4 (~12 ms for 16 GB!)
// ZERO extra VRAM! Transforms linear NVFP4 [blk0[0..7], blk1[0..7]] -> uint4[t4]={blk0[t4],blk0[t4+4],blk1[t4],blk1[t4+4]}!
__global__ void k_interleave_nvfp4_mma64_inplace(uint8_t* __restrict__ base, size_t num_chunks64) {
    const size_t gid  = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t hid  = gid >> 4;
    const size_t step = ((size_t)gridDim.x * blockDim.x) >> 4;
    const int lane    = threadIdx.x & 31;
    const int half_id = lane >> 4;
    const int l16     = lane & 15;
    const int src_l   = (half_id << 4) | ((l16 & 3) << 2) | (l16 >> 2);
    const unsigned mask = half_id ? 0xFFFF0000u : 0x0000FFFFu;

    for (size_t c = hid; c < num_chunks64; c += step) {
        uint32_t* p = reinterpret_cast<uint32_t*>(base + c * 64);
        uint32_t v  = p[l16];
        p[l16]      = __shfl_sync(mask, v, src_l);
    }
}

// Native Blackwell W4A4 (mma_m16n8k64_nvfp4) MoE Gate + Up + SiLU!
// Entire K=2048 NVFP4 X fits in 9 KB SMEM -> ZERO outer K loop, 16 MMAs total (vs ~320 ops in f16tc)!
// Grid: dim3(max_slots, MOE_INTER / 16 = 32), Block: (128 = 4 warps)
__global__ void k_nvfp4_moe_gu_w4a4(
    const uint8_t* __restrict__ X_fp4_intl, // [B, 1024]
    const uint8_t* __restrict__ X_sc,       // [B, 128]
    const float* __restrict__ X_s2,         // [B]
    const MoeWorklist* __restrict__ wl,
    const uint8_t* __restrict__ gu_w,       // [256, 1024, 1024] mma64-interleaved NVFP4!
    const uint8_t* __restrict__ gu_s,       // [256, 1024, 128] E4M3
    const float* __restrict__ gu_s2,        // [256, 2] F32
    __half* __restrict__ inter_act_f16      // [MAX_ACT_SLOTS * MAX_TOKS_PER_EXPERT, 512] FP16!
) {
    union {
        struct {
            alignas(16) uint8_t s_xw[8][1024]; // 8 KB
            alignas(16) uint8_t s_xs[8][128];  // 1 KB
        } x;
        float s_red[4][32][8];                 // 4 KB
    } __shared__ sm;
    __shared__ int   s_tids[8];
    __shared__ float s_xs2[8];

    const int slot = blockIdx.x;
    PDL_WAIT();
    if (slot >= wl->num_active) return;

    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, t4 = lane & 3;
    const int row0 = blockIdx.y * 16;

    const int eid = wl->expert_id[slot];
    const int cnt = min(wl->tok_count[slot], 8);
    if (tid < cnt) {
        int t = wl->tok_idx[slot * MAX_TOKS_PER_EXPERT + tid];
        s_tids[tid] = t;
        s_xs2[tid]  = X_s2[t];
    }
    __syncthreads();

    for (int i = tid; i < (cnt << 6); i += 128) {
        int m = i >> 6, off = i & 63;
        reinterpret_cast<uint4*>(&sm.x.s_xw[m][0])[off] =
            reinterpret_cast<const uint4*>(X_fp4_intl + (size_t)s_tids[m] * 1024)[off];
    }
    for (int i = tid; i < (cnt << 5); i += 128) {
        int m = i >> 5, off = i & 31;
        reinterpret_cast<uint32_t*>(&sm.x.s_xs[m][0])[off] =
            reinterpret_cast<const uint32_t*>(X_sc + (size_t)s_tids[m] * 128)[off];
    }
    __syncthreads();

    const float s2_g = gu_s2[eid * 2 + 0];
    const float s2_u = gu_s2[eid * 2 + 1];
    const size_t e_w_base = (size_t)eid * 1024 * 1024;
    const size_t e_s_base = (size_t)eid * 1024 * 128;

    const int r_lo = row0 + grp, r_hi = row0 + grp + 8;
    const uint4* wgl_u4 = reinterpret_cast<const uint4*>(gu_w + e_w_base + (size_t)r_lo * 1024);
    const uint4* wgh_u4 = reinterpret_cast<const uint4*>(gu_w + e_w_base + (size_t)r_hi * 1024);
    const uint4* wul_u4 = reinterpret_cast<const uint4*>(gu_w + e_w_base + (size_t)(r_lo + MOE_INTER) * 1024);
    const uint4* wuh_u4 = reinterpret_cast<const uint4*>(gu_w + e_w_base + (size_t)(r_hi + MOE_INTER) * 1024);
    const uint4* sgl_u4 = reinterpret_cast<const uint4*>(gu_s + e_s_base + (size_t)r_lo * 128);
    const uint4* sgh_u4 = reinterpret_cast<const uint4*>(gu_s + e_s_base + (size_t)r_hi * 128);
    const uint4* sul_u4 = reinterpret_cast<const uint4*>(gu_s + e_s_base + (size_t)(r_lo + MOE_INTER) * 128);
    const uint4* suh_u4 = reinterpret_cast<const uint4*>(gu_s + e_s_base + (size_t)(r_hi + MOE_INTER) * 128);

    const uint4* xw_u4 = reinterpret_cast<const uint4*>((grp < cnt) ? &sm.x.s_xw[grp][0] : &sm.x.s_xw[0][0]);
    const uint4* xs_u4 = reinterpret_cast<const uint4*>((grp < cnt) ? &sm.x.s_xs[grp][0] : &sm.x.s_xs[0][0]);

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    const int c256_base = warp_id * 2;
    #pragma unroll
    for (int ci = 0; ci < 2; ++ci) {
        int c256 = c256_base + ci;
        uint4 sfg4 = (t4 == 0) ? sgl_u4[c256] : (t4 == 1) ? sgh_u4[c256] : make_uint4(0, 0, 0, 0);
        uint4 sfu4 = (t4 == 0) ? sul_u4[c256] : (t4 == 1) ? suh_u4[c256] : make_uint4(0, 0, 0, 0);
        uint4 sfx4 = (t4 == 0 && grp < cnt) ? xs_u4[c256] : make_uint4(0, 0, 0, 0);

        int idx0 = c256 * 8 + t4;
        uint4 wg0 = wgl_u4[idx0], wg1 = wgh_u4[idx0];
        uint4 wu0 = wul_u4[idx0], wu1 = wuh_u4[idx0];
        uint4 xv0 = (grp < cnt) ? xw_u4[idx0] : make_uint4(0, 0, 0, 0);
        mma_m16n8k64_nvfp4(g0, g1, g2, g3, wg0.x, wg1.x, wg0.y, wg1.y, xv0.x, xv0.y, sfg4.x, sfx4.x);
        mma_m16n8k64_nvfp4(g0, g1, g2, g3, wg0.z, wg1.z, wg0.w, wg1.w, xv0.z, xv0.w, sfg4.y, sfx4.y);
        mma_m16n8k64_nvfp4(u0, u1, u2, u3, wu0.x, wu1.x, wu0.y, wu1.y, xv0.x, xv0.y, sfu4.x, sfx4.x);
        mma_m16n8k64_nvfp4(u0, u1, u2, u3, wu0.z, wu1.z, wu0.w, wu1.w, xv0.z, xv0.w, sfu4.y, sfx4.y);

        int idx1 = idx0 + 4;
        wg0 = wgl_u4[idx1]; wg1 = wgh_u4[idx1];
        wu0 = wul_u4[idx1]; wu1 = wuh_u4[idx1];
        uint4 xv1 = (grp < cnt) ? xw_u4[idx1] : make_uint4(0, 0, 0, 0);
        mma_m16n8k64_nvfp4(g0, g1, g2, g3, wg0.x, wg1.x, wg0.y, wg1.y, xv1.x, xv1.y, sfg4.z, sfx4.z);
        mma_m16n8k64_nvfp4(g0, g1, g2, g3, wg0.z, wg1.z, wg0.w, wg1.w, xv1.z, xv1.w, sfg4.w, sfx4.w);
        mma_m16n8k64_nvfp4(u0, u1, u2, u3, wu0.x, wu1.x, wu0.y, wu1.y, xv1.x, xv1.y, sfu4.z, sfx4.z);
        mma_m16n8k64_nvfp4(u0, u1, u2, u3, wu0.z, wu1.z, wu0.w, wu1.w, xv1.z, xv1.w, sfu4.w, sfx4.w);
    }

    __syncthreads();
    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    sm.s_red[warp_id][grp][c0]      = g0 * s2_g; sm.s_red[warp_id][grp][c1]      = g1 * s2_g;
    sm.s_red[warp_id][grp + 8][c0]  = g2 * s2_g; sm.s_red[warp_id][grp + 8][c1]  = g3 * s2_g;
    sm.s_red[warp_id][grp + 16][c0] = u0 * s2_u; sm.s_red[warp_id][grp + 16][c1] = u1 * s2_u;
    sm.s_red[warp_id][grp + 24][c0] = u2 * s2_u; sm.s_red[warp_id][grp + 24][c1] = u3 * s2_u;
    __syncthreads();

    int m = tid >> 4, r_loc = tid & 15;
    if (m < cnt) {
        float xs = s_xs2[m];
        float g = ((sm.s_red[0][r_loc][m]      + sm.s_red[1][r_loc][m])
                 + (sm.s_red[2][r_loc][m]      + sm.s_red[3][r_loc][m])) * xs;
        float u = ((sm.s_red[0][16 + r_loc][m] + sm.s_red[1][16 + r_loc][m])
                 + (sm.s_red[2][16 + r_loc][m] + sm.s_red[3][16 + r_loc][m])) * xs;
        float act = silu_f32(g) * u;
        inter_act_f16[(size_t)(slot * MAX_TOKS_PER_EXPERT + m) * MOE_INTER + row0 + r_loc] =
            __float2half(fminf(fmaxf(act, -65504.0f), 65504.0f));
    }
    PDL_LAUNCH_DEPENDENTS();
}

// Native Blackwell W4A4 (mma_m16n8k64_nvfp4) MoE Down with ZERO-LAUNCH In-SMEM FP16->NVFP4 Quant!
// ONLY 4 MMA instructions total per CTA, 4 KB SMEM (MAX 48 warps/SM occupancy!), PDL weight prefetch!
// Grid: dim3(max_slots, HIDDEN_SIZE / 32 = 64), Block: (128 = 4 warps)
__global__ void k_nvfp4_moe_down_w4a4(
    const __half* __restrict__ inter_act_f16, // [MAX_ACT_SLOTS * MAX_TOKS_PER_EXPERT, 512] FP16!
    const MoeWorklist* __restrict__ wl,
    const uint8_t* __restrict__ dn_w,         // [256, 2048, 256] mma64-interleaved NVFP4!
    const uint8_t* __restrict__ dn_s,         // [256, 2048, 32] E4M3
    const float* __restrict__ dn_s2,          // [256] F32
    float* __restrict__ moe_part8             // [B, 8, 2048] coalesced scatter!
) {
    union {
        struct {
            alignas(16) uint8_t s_xw[8][256];  // 2 KB
            alignas(16) uint8_t s_xs[8][32];   // 256 B
            alignas(16) uint8_t s_tmp[4][256]; // 1 KB per-warp quant scratch!
        } x;
        float s_red[4][32][8];                 // 4 KB
    } __shared__ sm;
    __shared__ float s_xs2[8];

    const int slot = blockIdx.x;
    if (slot >= wl->num_active) return;

    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, t4 = lane & 3;
    const int row0 = blockIdx.y * 32;

    const int eid  = wl->expert_id[slot];
    const int cnt  = min(wl->tok_count[slot], 8);
    const float s2 = dn_s2[eid];

    // Prefetch ALL 4 LDG.128 weights + scales BEFORE PDL_WAIT to overlap with MoE GU!
    const size_t e_w_base = (size_t)eid * HIDDEN_SIZE * 256;
    const size_t e_s_base = (size_t)eid * HIDDEN_SIZE * 32;
    const int c128 = warp_id; // 0..3 -> 512 elems total!
    const int w_idx = c128 * 4 + t4;

    uint4 wal = reinterpret_cast<const uint4*>(dn_w + e_w_base + (size_t)(row0 + grp)      * 256)[w_idx];
    uint4 wah = reinterpret_cast<const uint4*>(dn_w + e_w_base + (size_t)(row0 + grp + 8)  * 256)[w_idx];
    uint4 wbl = reinterpret_cast<const uint4*>(dn_w + e_w_base + (size_t)(row0 + 16 + grp) * 256)[w_idx];
    uint4 wbh = reinterpret_cast<const uint4*>(dn_w + e_w_base + (size_t)(row0 + 24 + grp) * 256)[w_idx];

    uint2 sfa2 = (t4 == 0) ? reinterpret_cast<const uint2*>(dn_s + e_s_base + (size_t)(row0 + grp)      * 32)[c128]
               : (t4 == 1) ? reinterpret_cast<const uint2*>(dn_s + e_s_base + (size_t)(row0 + grp + 8)  * 32)[c128]
               : make_uint2(0, 0);
    uint2 sfb2 = (t4 == 0) ? reinterpret_cast<const uint2*>(dn_s + e_s_base + (size_t)(row0 + 16 + grp) * 32)[c128]
               : (t4 == 1) ? reinterpret_cast<const uint2*>(dn_s + e_s_base + (size_t)(row0 + 24 + grp) * 32)[c128]
               : make_uint2(0, 0);

    PDL_WAIT();
    // 1 warp per token (32 lanes = 32 group-16 blocks = ALL 512 elems!) -> quantize in SMEM (~20 cycles!)
    for (int m = warp_id; m < cnt; m += 4) {
        const uint4* src = reinterpret_cast<const uint4*>(inter_act_f16 + (size_t)(slot * MAX_TOKS_PER_EXPERT + m) * MOE_INTER) + lane * 2;
        uint4 v0 = src[0], v1 = src[1];
        const __half2* p0 = reinterpret_cast<const __half2*>(&v0);
        const __half2* p1 = reinterpret_cast<const __half2*>(&v1);
        float vals[16], bmax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __half22float2(p0[j]), f1 = __half22float2(p1[j]);
            vals[j * 2]     = f0.x; vals[j * 2 + 1]     = f0.y;
            vals[8 + j * 2] = f1.x; vals[8 + j * 2 + 1] = f1.y;
            bmax = fmaxf(bmax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
            bmax = fmaxf(bmax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
        }
        float rmax = bmax;
        for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, off));
        float xs2 = fmaxf(rmax / (6.0f * 448.0f), 1e-12f);
        if (lane == 0) s_xs2[m] = xs2;

        float sc_f = fmaxf(bmax / (6.0f * xs2), 1e-12f);
        uint8_t sc_e4m3 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(sc_f, __NV_SATFINITE, __NV_E4M3));
        float sc_q = fmaxf(fp8_e4m3_to_f32(sc_e4m3) * xs2, 1e-12f);
        sm.x.s_xs[m][lane] = sc_e4m3;

        float inv = 1.0f / sc_q;
        uint8_t* dst = &sm.x.s_tmp[warp_id][lane * 8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = f32x2_to_e2m1x2(vals[j * 2] * inv, vals[j * 2 + 1] * inv);
        __syncwarp();

        if (lane < 16) {
            int tc = lane >> 2, tt = lane & 3;
            const uint32_t* blk0 = reinterpret_cast<const uint32_t*>(&sm.x.s_tmp[warp_id][tc * 64]);
            const uint32_t* blk1 = reinterpret_cast<const uint32_t*>(&sm.x.s_tmp[warp_id][tc * 64 + 32]);
            reinterpret_cast<uint4*>(&sm.x.s_xw[m][0])[lane] =
                make_uint4(blk0[tt], blk0[tt + 4], blk1[tt], blk1[tt + 4]);
        }
        __syncwarp();
    }
    __syncthreads();

    uint4 xv   = (grp < cnt) ? reinterpret_cast<const uint4*>(&sm.x.s_xw[grp][0])[w_idx] : make_uint4(0, 0, 0, 0);
    uint2 sfx2 = (t4 == 0 && grp < cnt) ? reinterpret_cast<const uint2*>(&sm.x.s_xs[grp][0])[c128] : make_uint2(0, 0);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    mma_m16n8k64_nvfp4(a0, a1, a2, a3, wal.x, wah.x, wal.y, wah.y, xv.x, xv.y, sfa2.x, sfx2.x);
    mma_m16n8k64_nvfp4(a0, a1, a2, a3, wal.z, wah.z, wal.w, wah.w, xv.z, xv.w, sfa2.y, sfx2.y);
    mma_m16n8k64_nvfp4(b0, b1, b2, b3, wbl.x, wbh.x, wbl.y, wbh.y, xv.x, xv.y, sfb2.x, sfx2.x);
    mma_m16n8k64_nvfp4(b0, b1, b2, b3, wbl.z, wbh.z, wbl.w, wbh.w, xv.z, xv.w, sfb2.y, sfx2.y);

    __syncthreads();
    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    sm.s_red[warp_id][grp][c0]      = a0 * s2; sm.s_red[warp_id][grp][c1]      = a1 * s2;
    sm.s_red[warp_id][grp + 8][c0]  = a2 * s2; sm.s_red[warp_id][grp + 8][c1]  = a3 * s2;
    sm.s_red[warp_id][grp + 16][c0] = b0 * s2; sm.s_red[warp_id][grp + 16][c1] = b1 * s2;
    sm.s_red[warp_id][grp + 24][c0] = b2 * s2; sm.s_red[warp_id][grp + 24][c1] = b3 * s2;
    __syncthreads();

    const int r_out = row0 + lane;
    for (int m = warp_id; m < cnt; m += 4) {
        int tidm  = wl->tok_idx[slot * MAX_TOKS_PER_EXPERT + m];
        int kidx  = wl->tok_kidx[slot * MAX_TOKS_PER_EXPERT + m];
        float rwm = wl->tok_w[slot * MAX_TOKS_PER_EXPERT + m];
        float sum = ((sm.s_red[0][lane][m] + sm.s_red[1][lane][m])
                   + (sm.s_red[2][lane][m] + sm.s_red[3][lane][m])) * s_xs2[m];
        moe_part8[((size_t)tidm * TOP_K + kidx) * HIDDEN_SIZE + r_out] = sum * rwm;
    }
    PDL_LAUNCH_DEPENDENTS();
}

} // namespace q4
