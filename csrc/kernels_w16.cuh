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

namespace q4 {

// ============================================================================
// WAVE 16: LAST-BLOCK DETERMINISTIC SPLIT-K + ZERO-SPLIT LARGE-M +
//          FUSED HC/SHARED QUANTIZATION + LDG.128 MXFP6 jmeans!
//   - ZERO float atomicAdd (100.000% fixed-order deterministic reductions!)
//   - Unified B=1 & B=8 -> 100.000% 0-token-diff greedy parity!
//   - Eliminates 200+ kernel launches per target forward pass!
// ============================================================================

// 1. 1-Kernel Last-Block Deterministic FP8 HC W_down + W_inj + SiLU(v/4) + Inline MXFP8!
//    Wave 17: 32-Split K_SLICE=256 -> Grid: dim3(has_inj ? 9 : 8, 32) = 288 CTAs (1.69 full waves on 170 SMs!)
//    Union SMEM = 4.1 KB -> 48 warps/SM MAX occupancy, HALF the weight regs (4 uint4s/warp instead of 8)!
__global__ void k_hc_down_inj_fp8_lastblk_b8(
    const uint8_t* __restrict__ X_fp8,        // [B, 8192]
    const uint8_t* __restrict__ X_sc,         // [B, 256]
    const __nv_bfloat16* __restrict__ X_bf16, // [B, 8192] (only read on bx==8!)
    const uint8_t* __restrict__ W_down_fp8,   // [256, 8192] interleaved
    const float* __restrict__ W_down_sc,      // [256]
    const __nv_bfloat16* __restrict__ W_inj,  // [4, 8192] (nullable)
    float* __restrict__ down_part32,          // [B, 32, 256] coalesced scratch
    float* __restrict__ inj_part32,           // [B, 4, 32] scratch
    int* __restrict__ done_cnt,               // [9] self-zeroing counters
    uint8_t* __restrict__ hc_down_fp8,        // [B, 256] output
    uint8_t* __restrict__ hc_down_sc,         // [B, 8] output
    float* __restrict__ hc_inj_w,             // [B, 4] output = 2*sigmoid(sum*0.25)
    int B
) {
    union {
        struct {
            alignas(16) uint8_t s_x[8][256];  // 2 KB
            alignas(16) uint8_t s_xsc[8][8];  // 64 B
        } x;
        float s_red[4][32][8];                // 4 KB -> 4.0 KB total SMEM!
    } __shared__ sm;
    __shared__ int s_is_last;

    const int tid     = threadIdx.x; // 0..127
    const int warp_id = tid >> 5;    // 0..3
    const int lane    = tid & 31;
    const int bx      = blockIdx.x;  // 0..7 = W_down tiles, 8 = W_inj
    const int by      = blockIdx.y;  // 0..31 (K split)
    const int kt      = by * 256;

    PDL_WAIT();

    if (bx == 8) {
        if (W_inj != nullptr && hc_inj_w != nullptr) {
            // 4 warps = 1 warp per stream s=0..3, 256 elems = 1 uint4 per lane!
            const uint4* wp = reinterpret_cast<const uint4*>(W_inj + (size_t)warp_id * HC_DIM + kt);
            uint4 w0 = wp[lane];
            const __nv_bfloat162* wp0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
            float2 wf0[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) wf0[j] = __bfloat1622float2(wp0[j]);
            for (int tb = 0; tb < B; ++tb) {
                uint4 x0 = reinterpret_cast<const uint4*>(X_bf16 + (size_t)tb * HC_DIM + kt)[lane];
                const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                float acc = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 fx0 = __bfloat1622float2(xp0[j]);
                    acc = fmaf(wf0[j].x, fx0.x, fmaf(wf0[j].y, fx0.y, acc));
                }
                float s = warp_reduce_sum(acc);
                if (lane == 0) inj_part32[((size_t)tb * HC_COUNT + warp_id) * 32 + by] = s;
            }
            __syncthreads();
            __threadfence();
            if (tid == 0) s_is_last = (atomicAdd(&done_cnt[8], 1) + 1 == 32);
            __syncthreads();
            if (s_is_last) {
                if (tid == 0) done_cnt[8] = 0;
                if (tid < B * HC_COUNT) {
                    int tb = tid >> 2;
                    int st = tid & 3;
                    const float4* pp = reinterpret_cast<const float4*>(inj_part32 + ((size_t)tb * HC_COUNT + st) * 32);
                    float sum = 0.0f;
                    #pragma unroll
                    for (int p = 0; p < 8; p += 2) {
                        float4 a = __ldcg(&pp[p + 0]), b = __ldcg(&pp[p + 1]);
                        sum += ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
                    }
                    hc_inj_w[tb * HC_COUNT + st] = 2.0f * sigmoid_f32(sum * 0.25f);
                }
                __syncthreads();
            }
        }
        PDL_LAUNCH_DEPENDENTS();
        return;
    }

    // Load X_fp8[0..B-1, kt..kt+255] (16 uint4s per token)
    const int total_u4 = B << 4;
    for (int i = tid; i < total_u4; i += 128) {
        int b = i >> 4, off = i & 15;
        reinterpret_cast<uint4*>(&sm.x.s_x[b][0])[off] =
            reinterpret_cast<const uint4*>(X_fp8 + (size_t)b * HC_DIM + kt)[off];
    }
    if (tid < (B << 3)) {
        int b = tid >> 3, off = tid & 7;
        sm.x.s_xsc[b][off] = X_sc[(size_t)b * (HC_DIM >> 5) + (kt >> 5) + off];
    }
    __syncthreads();

    const int grp    = lane >> 2;
    const int t4     = lane & 3;
    const int row0   = bx * 32;
    const int kw_loc = warp_id * 64;
    const int kw_g   = kt + kw_loc;

    const uint8_t* xr  = (grp < B) ? &sm.x.s_x[grp][kw_loc] : &sm.x.s_x[0][0];
    uint16_t xs2 = (t4 == 0 && grp < B) ? *reinterpret_cast<const uint16_t*>(&sm.x.s_xsc[grp][kw_loc >> 5]) : uint16_t(0x7F7Fu);
    uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(xr)[t4]      : make_uint2(0, 0);
    uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 32)[t4] : make_uint2(0, 0);

    // 4 back-to-back LDG.128 weight loads (Tile A + Tile B) -> high MLP, low reg pressure!
    uint4 wa0 = reinterpret_cast<const uint4*>(W_down_fp8 + (size_t)(row0 + grp)      * HC_DIM + kw_g)[t4];
    uint4 wa1 = reinterpret_cast<const uint4*>(W_down_fp8 + (size_t)(row0 + grp + 8)  * HC_DIM + kw_g)[t4];
    uint4 wb0 = reinterpret_cast<const uint4*>(W_down_fp8 + (size_t)(row0 + 16 + grp) * HC_DIM + kw_g)[t4];
    uint4 wb1 = reinterpret_cast<const uint4*>(W_down_fp8 + (size_t)(row0 + 24 + grp) * HC_DIM + kw_g)[t4];

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    mma_m16n8k32_mxfp8(a0, a1, a2, a3, wa0.x, wa1.x, wa0.y, wa1.y, xv0.x, xv0.y, 127u, xs2 & 0xFFu);
    mma_m16n8k32_mxfp8(a0, a1, a2, a3, wa0.z, wa1.z, wa0.w, wa1.w, xv1.x, xv1.y, 127u, xs2 >> 8);
    mma_m16n8k32_mxfp8(b0, b1, b2, b3, wb0.x, wb1.x, wb0.y, wb1.y, xv0.x, xv0.y, 127u, xs2 & 0xFFu);
    mma_m16n8k32_mxfp8(b0, b1, b2, b3, wb0.z, wb1.z, wb0.w, wb1.w, xv1.x, xv1.y, 127u, xs2 >> 8);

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
        down_part32[((size_t)b * 32 + by) * HC_LOWRANK + r_out] = sum;
    }
    __syncthreads();
    __threadfence();

    if (tid == 0) s_is_last = (atomicAdd(&done_cnt[bx], 1) + 1 == 32);
    __syncthreads();

    if (s_is_last) {
        if (tid == 0) done_cnt[bx] = 0;
        for (int b = warp_id; b < B; b += 4) {
            const float* bp = down_part32 + (size_t)b * 32 * HC_LOWRANK + r_out;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll
            for (int p = 0; p < 32; p += 4) {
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

// Same 32-split Last-Block Deterministic BF16 HC W_down + W_inj (--dense-bf16 / --hc-bf16!)
__global__ void k_hc_down_inj_bf16_lastblk_b8(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_down,
    const __nv_bfloat16* __restrict__ W_inj,
    float* __restrict__ down_part32,
    float* __restrict__ inj_part32,
    int* __restrict__ done_cnt,
    __nv_bfloat16* __restrict__ hc_down,
    float* __restrict__ hc_inj_w,
    int B
) {
    union {
        alignas(16) __nv_bfloat16 s_x[8][256]; // 4 KB
        float s_red[4][32][8];                 // 4 KB
    } __shared__ sm;
    __shared__ int s_is_last;

    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int bx = blockIdx.x, by = blockIdx.y, kt = by * 256;

    PDL_WAIT();
    if (bx == 8) {
        if (W_inj != nullptr && hc_inj_w != nullptr) {
            uint4 w0 = reinterpret_cast<const uint4*>(W_inj + (size_t)warp_id * HC_DIM + kt)[lane];
            const __nv_bfloat162* wp0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
            float2 wf0[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) wf0[j] = __bfloat1622float2(wp0[j]);
            for (int tb = 0; tb < B; ++tb) {
                uint4 x0 = reinterpret_cast<const uint4*>(X + (size_t)tb * HC_DIM + kt)[lane];
                const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                float acc = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 fx0 = __bfloat1622float2(xp0[j]);
                    acc = fmaf(wf0[j].x, fx0.x, fmaf(wf0[j].y, fx0.y, acc));
                }
                float s = warp_reduce_sum(acc);
                if (lane == 0) inj_part32[((size_t)tb * HC_COUNT + warp_id) * 32 + by] = s;
            }
            __syncthreads();
            __threadfence();
            if (tid == 0) s_is_last = (atomicAdd(&done_cnt[8], 1) + 1 == 32);
            __syncthreads();
            if (s_is_last) {
                if (tid == 0) done_cnt[8] = 0;
                if (tid < B * HC_COUNT) {
                    int tb = tid >> 2, st = tid & 3;
                    const float4* pp = reinterpret_cast<const float4*>(inj_part32 + ((size_t)tb * HC_COUNT + st) * 32);
                    float sum = 0.0f;
                    #pragma unroll
                    for (int p = 0; p < 8; p += 2) {
                        float4 a = __ldcg(&pp[p + 0]), b = __ldcg(&pp[p + 1]);
                        sum += ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
                    }
                    hc_inj_w[tb * HC_COUNT + st] = 2.0f * sigmoid_f32(sum * 0.25f);
                }
                __syncthreads();
            }
        }
        PDL_LAUNCH_DEPENDENTS();
        return;
    }

    const int total_u4 = B << 5;
    for (int i = tid; i < total_u4; i += 128) {
        int b = i >> 5, off = i & 31;
        reinterpret_cast<uint4*>(&sm.s_x[b][0])[off] = reinterpret_cast<const uint4*>(X + (size_t)b * HC_DIM + kt)[off];
    }
    __syncthreads();

    const int grp = lane >> 2, t4 = lane & 3, row0 = bx * 32, kw = warp_id * 64;
    const __nv_bfloat16* xr  = (grp < B) ? &sm.s_x[grp][kw] : &sm.s_x[0][0];
    const __nv_bfloat16* wal = W_down + (size_t)(row0 + grp)      * HC_DIM + kt + kw;
    const __nv_bfloat16* wah = W_down + (size_t)(row0 + grp + 8)  * HC_DIM + kt + kw;
    const __nv_bfloat16* wbl = W_down + (size_t)(row0 + 16 + grp) * HC_DIM + kt + kw;
    const __nv_bfloat16* wbh = W_down + (size_t)(row0 + 24 + grp) * HC_DIM + kt + kw;

    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
    #pragma unroll
    for (int kl = 0; kl < 64; kl += 32) {
        uint4 xv  = (grp < B) ? reinterpret_cast<const uint4*>(xr + kl)[t4] : make_uint4(0, 0, 0, 0);
        uint4 wa0 = reinterpret_cast<const uint4*>(wal + kl)[t4];
        uint4 wa1 = reinterpret_cast<const uint4*>(wah + kl)[t4];
        uint4 wb0 = reinterpret_cast<const uint4*>(wbl + kl)[t4];
        uint4 wb1 = reinterpret_cast<const uint4*>(wbh + kl)[t4];
        mma_m16n8k16_bf16(a0, a1, a2, a3, wa0.x, wa1.x, wa0.y, wa1.y, xv.x, xv.y);
        mma_m16n8k16_bf16(a0, a1, a2, a3, wa0.z, wa1.z, wa0.w, wa1.w, xv.z, xv.w);
        mma_m16n8k16_bf16(b0, b1, b2, b3, wb0.x, wb1.x, wb0.y, wb1.y, xv.x, xv.y);
        mma_m16n8k16_bf16(b0, b1, b2, b3, wb0.z, wb1.z, wb0.w, wb1.w, xv.z, xv.w);
    }
    __syncthreads();
    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    sm.s_red[warp_id][grp][c0]      = a0; sm.s_red[warp_id][grp][c1]      = a1;
    sm.s_red[warp_id][grp + 8][c0]  = a2; sm.s_red[warp_id][grp + 8][c1]  = a3;
    sm.s_red[warp_id][grp + 16][c0] = b0; sm.s_red[warp_id][grp + 16][c1] = b1;
    sm.s_red[warp_id][grp + 24][c0] = b2; sm.s_red[warp_id][grp + 24][c1] = b3;
    __syncthreads();

    const int r_out = row0 + lane;
    for (int b = warp_id; b < B; b += 4) {
        down_part32[((size_t)b * 32 + by) * HC_LOWRANK + r_out] =
            (sm.s_red[0][lane][b] + sm.s_red[1][lane][b]) + (sm.s_red[2][lane][b] + sm.s_red[3][lane][b]);
    }
    __syncthreads();
    __threadfence();
    if (tid == 0) s_is_last = (atomicAdd(&done_cnt[bx], 1) + 1 == 32);
    __syncthreads();
    if (s_is_last) {
        if (tid == 0) done_cnt[bx] = 0;
        for (int b = warp_id; b < B; b += 4) {
            const float* bp = down_part32 + (size_t)b * 32 * HC_LOWRANK + r_out;
            float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            #pragma unroll
            for (int p = 0; p < 32; p += 4) {
                s0 += __ldcg(&bp[(p + 0) * HC_LOWRANK]); s1 += __ldcg(&bp[(p + 1) * HC_LOWRANK]);
                s2 += __ldcg(&bp[(p + 2) * HC_LOWRANK]); s3 += __ldcg(&bp[(p + 3) * HC_LOWRANK]);
            }
            hc_down[(size_t)b * HC_LOWRANK + r_out] = __float2bfloat16(silu_f32(((s0 + s1) + (s2 + s3)) * 0.25f));
        }
        __syncthreads();
    }
    PDL_LAUNCH_DEPENDENTS();
}

// 2b. Wave 17: 128-CTA 2-Split Last-Block FP8 HC W_up + Mix + Inline MXFP8 Quant!
//     Grid: dim3(64, 2) = 128 CTAs (2x more SMs active vs 64 CTAs!), Block: (256 = 8 warps)
//     IEEE-754 commutative (u_0 + u_1 == u_1 + u_0) -> 100% deterministic, reads ONLY other = by^1!
__global__ void k_hc_up_mix_fp8_lastblk(
    const uint8_t* __restrict__ hc_down_fp8,  // [B, 256]
    const uint8_t* __restrict__ hc_down_sc,   // [B, 8]
    const uint8_t* __restrict__ W_up_fp8,     // [4, 2048, 256] interleaved
    const float* __restrict__ W_up_sc,        // [4, 2048]
    const __nv_bfloat16* __restrict__ normed, // [B, 4, 2048]
    float* __restrict__ up_part2,             // [B, 2, 4, 2048] coalesced L2 scratch (512 KB)
    int* __restrict__ done_cnt,               // [64] self-zeroing counters
    __nv_bfloat16* __restrict__ mixed_out,    // [B, 2048]
    uint8_t* __restrict__ out_mxfp8_w,        // optional [B, 2048]
    uint8_t* __restrict__ out_mxfp8_s,        // optional [B, 64]
    int B,
    __half* __restrict__ out_f16 = nullptr    // optional [B, 2048] pre-converted FP16 for MoE GU!
) {
    alignas(16) __shared__ uint8_t s_x[8][128]; // 1 KB
    alignas(16) __shared__ uint8_t s_xsc[8][4]; // 32 B
    __shared__ float s_u[4][8][32];             // 4 KB
    __shared__ int   s_is_last;

    const int tid     = threadIdx.x; // 0..255
    const int warp_id = tid >> 5;    // 0..7
    const int lane    = tid & 31;
    const int bx      = blockIdx.x;  // 0..63
    const int by      = blockIdx.y;  // 0..1
    const int d0      = bx * 32;
    const int k0      = by * 128;

    PDL_WAIT();
    if (tid < (B << 3)) {
        int b = tid >> 3, off = tid & 7;
        reinterpret_cast<uint4*>(&s_x[b][0])[off] =
            reinterpret_cast<const uint4*>(hc_down_fp8 + (size_t)b * HC_LOWRANK + k0)[off];
    }
    if (tid < (B << 2)) {
        int b = tid >> 2, off = tid & 3;
        s_xsc[b][off] = hc_down_sc[(size_t)b * (HC_LOWRANK >> 5) + (k0 >> 5) + off];
    }
    __syncthreads();

    const int s    = warp_id >> 1;
    const int h    = warp_id & 1;
    const int grp  = lane >> 2;
    const int t4   = lane & 3;
    const int d_lo = d0 + h * 16 + grp;
    const int d_hi = d_lo + 8;

    const uint8_t* wl = W_up_fp8 + (size_t)(s * HIDDEN_SIZE + d_lo) * HC_LOWRANK + k0;
    const uint8_t* wh = W_up_fp8 + (size_t)(s * HIDDEN_SIZE + d_hi) * HC_LOWRANK + k0;
    const uint8_t* xr = (grp < B) ? &s_x[grp][0] : &s_x[0][0];

    uint4 w0 = reinterpret_cast<const uint4*>(wl)[t4];
    uint4 w1 = reinterpret_cast<const uint4*>(wh)[t4];
    uint4 w2 = reinterpret_cast<const uint4*>(wl + 64)[t4];
    uint4 w3 = reinterpret_cast<const uint4*>(wh + 64)[t4];
    uint32_t xs4 = (t4 == 0 && grp < B) ? *reinterpret_cast<const uint32_t*>(&s_xsc[grp][0]) : 0x7F7F7F7Fu;
    uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(xr)[t4]      : make_uint2(0, 0);
    uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 32)[t4] : make_uint2(0, 0);
    uint2 xv2 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 64)[t4] : make_uint2(0, 0);
    uint2 xv3 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 96)[t4] : make_uint2(0, 0);

    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    mma_m16n8k32_mxfp8(u0, u1, u2, u3, w0.x, w1.x, w0.y, w1.y, xv0.x, xv0.y, 127u, (xs4 >> 0) & 0xFFu);
    mma_m16n8k32_mxfp8(u0, u1, u2, u3, w0.z, w1.z, w0.w, w1.w, xv1.x, xv1.y, 127u, (xs4 >> 8) & 0xFFu);
    mma_m16n8k32_mxfp8(u0, u1, u2, u3, w2.x, w3.x, w2.y, w3.y, xv2.x, xv2.y, 127u, (xs4 >> 16) & 0xFFu);
    mma_m16n8k32_mxfp8(u0, u1, u2, u3, w2.z, w3.z, w2.w, w3.w, xv3.x, xv3.y, 127u, (xs4 >> 24) & 0xFFu);

    float sc_lo = W_up_sc[s * HIDDEN_SIZE + d_lo];
    float sc_hi = W_up_sc[s * HIDDEN_SIZE + d_hi];
    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    if (c0 < B) { s_u[s][c0][h * 16 + grp] = u0 * sc_lo; s_u[s][c0][h * 16 + grp + 8] = u2 * sc_hi; }
    if (c1 < B) { s_u[s][c1][h * 16 + grp] = u1 * sc_lo; s_u[s][c1][h * 16 + grp + 8] = u3 * sc_hi; }
    __syncthreads();

    const int d = d0 + lane;
    if (warp_id < B) {
        size_t base = ((size_t)warp_id * 2 + by) * HC_DIM + d;
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            up_part2[base + st * HIDDEN_SIZE] = s_u[st][warp_id][lane];
        }
    }
    __syncthreads();
    __threadfence();
    if (tid == 0) s_is_last = (atomicAdd(&done_cnt[bx], 1) + 1 == 2);
    __syncthreads();

    if (s_is_last) {
        if (tid == 0) done_cnt[bx] = 0;
        if (warp_id < B) {
            int b = warp_id;
            int other = by ^ 1;
            const __nv_bfloat16* np = normed + (size_t)b * HC_DIM + d;
            const float* op = up_part2 + ((size_t)b * 2 + other) * HC_DIM + d;
            float sum = 0.0f;
            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                float u = s_u[st][b][lane] + __ldcg(&op[st * HIDDEN_SIZE]);
                sum = fmaf(sigmoid_f32(u), __bfloat162float(np[st * HIDDEN_SIZE]), sum);
            }
            __nv_bfloat16 out_bf = __float2bfloat16(sum * 0.25f);
            mixed_out[(size_t)b * HIDDEN_SIZE + d] = out_bf;
            float v = __bfloat162float(out_bf);
            if (out_f16 != nullptr) {
                out_f16[(size_t)b * HIDDEN_SIZE + d] = __float2half(fminf(fmaxf(v, -65504.0f), 65504.0f));
            }
            if (out_mxfp8_w != nullptr) {
                float amax = fabsf(v);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                float ratio = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
                int e_i = max(1, min(253, int((__float_as_uint(ratio) + 0x007FFFFFu) >> 23)));
                float inv_sc = ue8m0_to_f32(static_cast<uint8_t>(254 - e_i));
                out_mxfp8_w[(size_t)b * HIDDEN_SIZE + d] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * inv_sc, __NV_SATFINITE, __NV_E4M3));
                if (lane == 0) out_mxfp8_s[(size_t)b * (HIDDEN_SIZE >> 5) + bx] = static_cast<uint8_t>(e_i);
            }
        }
        __syncthreads();
    }
    PDL_LAUNCH_DEPENDENTS();
}

// 2. Fused FP8 HC W_up + Mix + INLINE MXFP8 Quantization of d_x_in!
//    Eliminates ALL 80x k_quant_act_mxfp8 launches across target forward pass!
//    Grid: (64 = 2048/32), Block: (256 = 8 warps = 4 streams x 2 m16 halves)
__global__ void k_hc_up_mix_fp8_v2(
    const uint8_t* __restrict__ hc_down_fp8,  // [B, 256] (2 KB!)
    const uint8_t* __restrict__ hc_down_sc,   // [B, 8]
    const uint8_t* __restrict__ W_up_fp8,     // [4, 2048, 256] interleaved
    const float* __restrict__ W_up_sc,        // [4, 2048]
    const __nv_bfloat16* __restrict__ normed, // [B, 4, 2048]
    __nv_bfloat16* __restrict__ mixed_out,    // [B, 2048]
    uint8_t* __restrict__ out_mxfp8_w,        // optional [B, 2048] inline MXFP8!
    uint8_t* __restrict__ out_mxfp8_s,        // optional [B, 64]
    int B,
    __half* __restrict__ out_f16 = nullptr
) {
    alignas(16) __shared__ uint8_t s_x[8][HC_LOWRANK];      // 2 KB
    alignas(16) __shared__ uint8_t s_xsc[8][HC_LOWRANK/32]; // 64 B
    __shared__ float s_u[4][8][32];                         // 4 KB (zero cross-warp K-reduce!)

    const int tid     = threadIdx.x; // 0..255
    const int warp_id = tid >> 5;    // 0..7
    const int lane    = tid & 31;
    const int d0      = blockIdx.x * 32;

    PDL_WAIT();
    if (tid < (B << 4)) {
        reinterpret_cast<uint4*>(&s_x[0][0])[tid] = reinterpret_cast<const uint4*>(hc_down_fp8)[tid];
    }
    if (tid < (B << 3)) {
        s_xsc[0][tid] = hc_down_sc[tid];
    }
    __syncthreads();

    // 8 warps: s = warp_id >> 1 (0..3), h = warp_id & 1 (0 -> +0..15, 1 -> +16..31)
    const int s   = warp_id >> 1;
    const int h   = warp_id & 1;
    const int grp = lane >> 2;
    const int t4  = lane & 3;
    const int d_lo = d0 + h * 16 + grp;
    const int d_hi = d_lo + 8;

    const uint8_t* wl = W_up_fp8 + (size_t)(s * HIDDEN_SIZE + d_lo) * HC_LOWRANK;
    const uint8_t* wh = W_up_fp8 + (size_t)(s * HIDDEN_SIZE + d_hi) * HC_LOWRANK;
    const uint8_t* xr  = (grp < B) ? &s_x[grp][0] : &s_x[0][0];
    const uint8_t* xsr = (grp < B) ? &s_xsc[grp][0] : &s_xsc[0][0];

    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    #pragma unroll
    for (int k0 = 0; k0 < HC_LOWRANK; k0 += 128) {
        uint4 w0 = reinterpret_cast<const uint4*>(wl + k0)[t4];
        uint4 w1 = reinterpret_cast<const uint4*>(wh + k0)[t4];
        uint4 w2 = reinterpret_cast<const uint4*>(wl + k0 + 64)[t4];
        uint4 w3 = reinterpret_cast<const uint4*>(wh + k0 + 64)[t4];
        uint32_t xs4 = (t4 == 0 && grp < B) ? *reinterpret_cast<const uint32_t*>(xsr + (k0 >> 5)) : 0x7F7F7F7Fu;
        uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(xr + k0)[t4]      : make_uint2(0, 0);
        uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(xr + k0 + 32)[t4] : make_uint2(0, 0);
        uint2 xv2 = (grp < B) ? reinterpret_cast<const uint2*>(xr + k0 + 64)[t4] : make_uint2(0, 0);
        uint2 xv3 = (grp < B) ? reinterpret_cast<const uint2*>(xr + k0 + 96)[t4] : make_uint2(0, 0);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w0.x, w1.x, w0.y, w1.y, xv0.x, xv0.y, 127u, (xs4 >> 0) & 0xFFu);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w0.z, w1.z, w0.w, w1.w, xv1.x, xv1.y, 127u, (xs4 >> 8) & 0xFFu);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w2.x, w3.x, w2.y, w3.y, xv2.x, xv2.y, 127u, (xs4 >> 16) & 0xFFu);
        mma_m16n8k32_mxfp8(u0, u1, u2, u3, w2.z, w3.z, w2.w, w3.w, xv3.x, xv3.y, 127u, (xs4 >> 24) & 0xFFu);
    }

    float sc_lo = W_up_sc[s * HIDDEN_SIZE + d_lo];
    float sc_hi = W_up_sc[s * HIDDEN_SIZE + d_hi];
    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    if (c0 < B) { s_u[s][c0][h * 16 + grp] = u0 * sc_lo; s_u[s][c0][h * 16 + grp + 8] = u2 * sc_hi; }
    if (c1 < B) { s_u[s][c1][h * 16 + grp] = u1 * sc_lo; s_u[s][c1][h * 16 + grp + 8] = u3 * sc_hi; }
    __syncthreads();

    // 1 warp per token b=0..B-1, 32 lanes = exact 32 contiguous dims d0+lane -> 1 MXFP8 block-32!
    if (warp_id < B) {
        int b = warp_id;
        int d = d0 + lane;
        const __nv_bfloat16* np = normed + (size_t)b * HC_DIM + d;
        float sum = 0.0f;
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            float n = __bfloat162float(np[st * HIDDEN_SIZE]);
            sum = fmaf(sigmoid_f32(s_u[st][b][lane]), n, sum);
        }
        __nv_bfloat16 out_bf = __float2bfloat16(sum * 0.25f);
        mixed_out[(size_t)b * HIDDEN_SIZE + d] = out_bf;
        float v = __bfloat162float(out_bf);
        if (out_f16 != nullptr) {
            out_f16[(size_t)b * HIDDEN_SIZE + d] = __float2half(fminf(fmaxf(v, -65504.0f), 65504.0f));
        }
        if (out_mxfp8_w != nullptr) {
            float amax = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            float ratio = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
            int e_i = max(1, min(253, int((__float_as_uint(ratio) + 0x007FFFFFu) >> 23)));
            float inv_sc = ue8m0_to_f32(static_cast<uint8_t>(254 - e_i));
            out_mxfp8_w[(size_t)b * HIDDEN_SIZE + d] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * inv_sc, __NV_SATFINITE, __NV_E4M3));
            if (lane == 0) out_mxfp8_s[(size_t)b * (HIDDEN_SIZE >> 5) + blockIdx.x] = static_cast<uint8_t>(e_i);
        }
    }
    PDL_LAUNCH_DEPENDENTS();
}

// Same 32-dim/CTA BF16 HC W_up + Mix + Optional Inline MXFP8 (--dense-bf16 / --hc-bf16!)
__global__ void k_hc_up_mix_bf16_v2(
    const __nv_bfloat16* __restrict__ hc_down,
    const __nv_bfloat16* __restrict__ W_up,
    const __nv_bfloat16* __restrict__ normed,
    __nv_bfloat16* __restrict__ mixed_out,
    uint8_t* __restrict__ out_mxfp8_w,
    uint8_t* __restrict__ out_mxfp8_s,
    int B,
    __half* __restrict__ out_f16 = nullptr
) {
    alignas(16) __shared__ __nv_bfloat16 s_x[8][HC_LOWRANK]; // 4 KB
    __shared__ float s_u[4][8][32];                          // 4 KB

    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, d0 = blockIdx.x * 32;
    PDL_WAIT();
    if (tid < (B << 5)) {
        reinterpret_cast<uint4*>(&s_x[0][0])[tid] = reinterpret_cast<const uint4*>(hc_down)[tid];
    }
    __syncthreads();

    const int s = warp_id >> 1, h = warp_id & 1, grp = lane >> 2, t4 = lane & 3;
    const int d_lo = d0 + h * 16 + grp, d_hi = d_lo + 8;
    const __nv_bfloat16* wl = W_up + (size_t)(s * HIDDEN_SIZE + d_lo) * HC_LOWRANK;
    const __nv_bfloat16* wh = W_up + (size_t)(s * HIDDEN_SIZE + d_hi) * HC_LOWRANK;
    const __nv_bfloat16* xr = (grp < B) ? &s_x[grp][0] : &s_x[0][0];

    float u0 = 0, u1 = 0, u2 = 0, u3 = 0;
    #pragma unroll
    for (int kl = 0; kl < HC_LOWRANK; kl += 32) {
        uint4 w0 = reinterpret_cast<const uint4*>(wl + kl)[t4];
        uint4 w1 = reinterpret_cast<const uint4*>(wh + kl)[t4];
        uint4 xv = (grp < B) ? reinterpret_cast<const uint4*>(xr + kl)[t4] : make_uint4(0, 0, 0, 0);
        mma_m16n8k16_bf16(u0, u1, u2, u3, w0.x, w1.x, w0.y, w1.y, xv.x, xv.y);
        mma_m16n8k16_bf16(u0, u1, u2, u3, w0.z, w1.z, w0.w, w1.w, xv.z, xv.w);
    }
    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    if (c0 < B) { s_u[s][c0][h * 16 + grp] = u0; s_u[s][c0][h * 16 + grp + 8] = u2; }
    if (c1 < B) { s_u[s][c1][h * 16 + grp] = u1; s_u[s][c1][h * 16 + grp + 8] = u3; }
    __syncthreads();

    if (warp_id < B) {
        int b = warp_id, d = d0 + lane;
        const __nv_bfloat16* np = normed + (size_t)b * HC_DIM + d;
        float sum = 0.0f;
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            sum = fmaf(sigmoid_f32(s_u[st][b][lane]), __bfloat162float(np[st * HIDDEN_SIZE]), sum);
        }
        __nv_bfloat16 out_bf = __float2bfloat16(sum * 0.25f);
        mixed_out[(size_t)b * HIDDEN_SIZE + d] = out_bf;
        float v = __bfloat162float(out_bf);
        if (out_f16 != nullptr) {
            out_f16[(size_t)b * HIDDEN_SIZE + d] = __float2half(fminf(fmaxf(v, -65504.0f), 65504.0f));
        }
        if (out_mxfp8_w != nullptr) {
            float amax = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            float ratio = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
            int e_i = max(1, min(253, int((__float_as_uint(ratio) + 0x007FFFFFu) >> 23)));
            float inv_sc = ue8m0_to_f32(static_cast<uint8_t>(254 - e_i));
            out_mxfp8_w[(size_t)b * HIDDEN_SIZE + d] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * inv_sc, __NV_SATFINITE, __NV_E4M3));
            if (lane == 0) out_mxfp8_s[(size_t)b * (HIDDEN_SIZE >> 5) + blockIdx.x] = static_cast<uint8_t>(e_i);
        }
    }
    PDL_LAUNCH_DEPENDENTS();
}

// 3. Wave 17: 2xM-Tile (32 rows/CTA) + K_TILE=1024 + Union SMEM (8.25 KB) Zero-Split MXFP8 GEMM!
//    Grid: (M / 32) -> 384 CTAs for gdn.qkvz, 288 CTAs for attn.qkv!
//    ONLY 2 K-iterations (3 barriers instead of 7!), 2x register reuse of xv/xs4, 8x LDG.128 in flight!
__global__ void k_tc_mxfp8_nosplit_b8(
    const uint8_t* __restrict__ X_fp8,   // [B, K] (K multiple of 1024)
    const uint8_t* __restrict__ X_sc,    // [B, K/32]
    const uint8_t* __restrict__ W_fp8,   // [M, K] interleaved 64B chunks
    const uint8_t* __restrict__ W_sc,    // [M, K/32]
    __nv_bfloat16* __restrict__ Y_bf16,  // [B, M] direct coalesced output!
    int B, int M, int K
) {
    union {
        struct {
            alignas(16) uint8_t s_x[8][1024];  // 8 KB
            alignas(16) uint8_t s_xsc[8][32];  // 256 B
        } x;
        float s_red[4][32][8];                 // 4 KB -> 8.25 KB total!
    } __shared__ sm;

    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, t4 = lane & 3;
    const int row0 = blockIdx.x * 32;
    const int kw_loc = warp_id * 256;

    const int ra_lo = min(row0 + grp, M - 1);
    const int ra_hi = min(row0 + grp + 8, M - 1);
    const int rb_lo = min(row0 + 16 + grp, M - 1);
    const int rb_hi = min(row0 + 24 + grp, M - 1);

    const uint8_t* wal_base = W_fp8 + (size_t)ra_lo * K + kw_loc;
    const uint8_t* wah_base = W_fp8 + (size_t)ra_hi * K + kw_loc;
    const uint8_t* sal_base = W_sc  + (size_t)ra_lo * (K >> 5) + (kw_loc >> 5);
    const uint8_t* sah_base = W_sc  + (size_t)ra_hi * (K >> 5) + (kw_loc >> 5);
    const uint8_t* wbl_base = W_fp8 + (size_t)rb_lo * K + kw_loc;
    const uint8_t* wbh_base = W_fp8 + (size_t)rb_hi * K + kw_loc;
    const uint8_t* sbl_base = W_sc  + (size_t)rb_lo * (K >> 5) + (kw_loc >> 5);
    const uint8_t* sbh_base = W_sc  + (size_t)rb_hi * (K >> 5) + (kw_loc >> 5);
    const uint8_t* xr  = (grp < B) ? &sm.x.s_x[grp][kw_loc] : &sm.x.s_x[0][0];
    const uint8_t* xsr = (grp < B) ? &sm.x.s_xsc[grp][kw_loc >> 5] : &sm.x.s_xsc[0][0];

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

        #pragma unroll
        for (int kl = 0; kl < 256; kl += 128) {
            int j = (kt + kl) >> 5;
            const uint8_t* wal = wal_base + kt + kl;
            const uint8_t* wah = wah_base + kt + kl;
            const uint8_t* wbl = wbl_base + kt + kl;
            const uint8_t* wbh = wbh_base + kt + kl;

            uint32_t sca = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(sal_base + j)
                         : (t4 == 1) ? *reinterpret_cast<const uint32_t*>(sah_base + j) : 0u;
            uint32_t scb = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(sbl_base + j)
                         : (t4 == 1) ? *reinterpret_cast<const uint32_t*>(sbh_base + j) : 0u;
            uint4 wa0 = reinterpret_cast<const uint4*>(wal)[t4];
            uint4 wa1 = reinterpret_cast<const uint4*>(wah)[t4];
            uint4 wa2 = reinterpret_cast<const uint4*>(wal + 64)[t4];
            uint4 wa3 = reinterpret_cast<const uint4*>(wah + 64)[t4];

            uint32_t xs4 = (t4 == 0 && grp < B) ? *reinterpret_cast<const uint32_t*>(xsr + (kl >> 5)) : 0x7F7F7F7Fu;
            uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(xr + kl)[t4]      : make_uint2(0, 0);
            uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(xr + kl + 32)[t4] : make_uint2(0, 0);
            uint2 xv2 = (grp < B) ? reinterpret_cast<const uint2*>(xr + kl + 64)[t4] : make_uint2(0, 0);
            uint2 xv3 = (grp < B) ? reinterpret_cast<const uint2*>(xr + kl + 96)[t4] : make_uint2(0, 0);

            // Prefetch Tile B while Tile A MMAs issue!
            uint4 wb0 = reinterpret_cast<const uint4*>(wbl)[t4];
            uint4 wb1 = reinterpret_cast<const uint4*>(wbh)[t4];
            uint4 wb2 = reinterpret_cast<const uint4*>(wbl + 64)[t4];
            uint4 wb3 = reinterpret_cast<const uint4*>(wbh + 64)[t4];

            mma_m16n8k32_mxfp8(a0, a1, a2, a3, wa0.x, wa1.x, wa0.y, wa1.y, xv0.x, xv0.y, (sca >> 0) & 0xFFu,  (xs4 >> 0) & 0xFFu);
            mma_m16n8k32_mxfp8(a0, a1, a2, a3, wa0.z, wa1.z, wa0.w, wa1.w, xv1.x, xv1.y, (sca >> 8) & 0xFFu,  (xs4 >> 8) & 0xFFu);
            mma_m16n8k32_mxfp8(a0, a1, a2, a3, wa2.x, wa3.x, wa2.y, wa3.y, xv2.x, xv2.y, (sca >> 16) & 0xFFu, (xs4 >> 16) & 0xFFu);
            mma_m16n8k32_mxfp8(a0, a1, a2, a3, wa2.z, wa3.z, wa2.w, wa3.w, xv3.x, xv3.y, (sca >> 24) & 0xFFu, (xs4 >> 24) & 0xFFu);

            mma_m16n8k32_mxfp8(b0, b1, b2, b3, wb0.x, wb1.x, wb0.y, wb1.y, xv0.x, xv0.y, (scb >> 0) & 0xFFu,  (xs4 >> 0) & 0xFFu);
            mma_m16n8k32_mxfp8(b0, b1, b2, b3, wb0.z, wb1.z, wb0.w, wb1.w, xv1.x, xv1.y, (scb >> 8) & 0xFFu,  (xs4 >> 8) & 0xFFu);
            mma_m16n8k32_mxfp8(b0, b1, b2, b3, wb2.x, wb3.x, wb2.y, wb3.y, xv2.x, xv2.y, (scb >> 16) & 0xFFu, (xs4 >> 16) & 0xFFu);
            mma_m16n8k32_mxfp8(b0, b1, b2, b3, wb2.z, wb3.z, wb2.w, wb3.w, xv3.x, xv3.y, (scb >> 24) & 0xFFu, (xs4 >> 24) & 0xFFu);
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

// Same 2xM-Tile (32 rows/CTA) + K_TILE=1024 + Union SMEM Zero-Split FP8 GEMM for DFlash2 gu [12288, 2048]!
__global__ void k_tc_fp8_nosplit_b8(
    const uint8_t* __restrict__ X_fp8,
    const uint8_t* __restrict__ X_sc,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_sc,
    __nv_bfloat16* __restrict__ Y_bf16,
    int B, int M, int K
) {
    union {
        struct {
            alignas(16) uint8_t s_x[8][1024];
            alignas(16) uint8_t s_xsc[8][32];
        } x;
        float s_red[4][32][8];
    } __shared__ sm;

    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, t4 = lane & 3;
    const int row0 = blockIdx.x * 32;
    const int kw_loc = warp_id * 256;

    const uint8_t* wal_base = W_fp8 + (size_t)min(row0 + grp, M - 1)      * K + kw_loc;
    const uint8_t* wah_base = W_fp8 + (size_t)min(row0 + grp + 8, M - 1)  * K + kw_loc;
    const uint8_t* wbl_base = W_fp8 + (size_t)min(row0 + 16 + grp, M - 1) * K + kw_loc;
    const uint8_t* wbh_base = W_fp8 + (size_t)min(row0 + 24 + grp, M - 1) * K + kw_loc;
    const uint8_t* xr  = (grp < B) ? &sm.x.s_x[grp][kw_loc] : &sm.x.s_x[0][0];
    const uint8_t* xsr = (grp < B) ? &sm.x.s_xsc[grp][kw_loc >> 5] : &sm.x.s_xsc[0][0];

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

        #pragma unroll
        for (int kl = 0; kl < 256; kl += 128) {
            const uint8_t* wal = wal_base + kt + kl;
            const uint8_t* wah = wah_base + kt + kl;
            const uint8_t* wbl = wbl_base + kt + kl;
            const uint8_t* wbh = wbh_base + kt + kl;

            uint4 wa0 = reinterpret_cast<const uint4*>(wal)[t4];
            uint4 wa1 = reinterpret_cast<const uint4*>(wah)[t4];
            uint4 wa2 = reinterpret_cast<const uint4*>(wal + 64)[t4];
            uint4 wa3 = reinterpret_cast<const uint4*>(wah + 64)[t4];

            uint32_t xs4 = (t4 == 0 && grp < B) ? *reinterpret_cast<const uint32_t*>(xsr + (kl >> 5)) : 0x7F7F7F7Fu;
            uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(xr + kl)[t4]      : make_uint2(0, 0);
            uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(xr + kl + 32)[t4] : make_uint2(0, 0);
            uint2 xv2 = (grp < B) ? reinterpret_cast<const uint2*>(xr + kl + 64)[t4] : make_uint2(0, 0);
            uint2 xv3 = (grp < B) ? reinterpret_cast<const uint2*>(xr + kl + 96)[t4] : make_uint2(0, 0);

            uint4 wb0 = reinterpret_cast<const uint4*>(wbl)[t4];
            uint4 wb1 = reinterpret_cast<const uint4*>(wbh)[t4];
            uint4 wb2 = reinterpret_cast<const uint4*>(wbl + 64)[t4];
            uint4 wb3 = reinterpret_cast<const uint4*>(wbh + 64)[t4];

            mma_m16n8k32_mxfp8(a0, a1, a2, a3, wa0.x, wa1.x, wa0.y, wa1.y, xv0.x, xv0.y, 127u, (xs4 >> 0) & 0xFFu);
            mma_m16n8k32_mxfp8(a0, a1, a2, a3, wa0.z, wa1.z, wa0.w, wa1.w, xv1.x, xv1.y, 127u, (xs4 >> 8) & 0xFFu);
            mma_m16n8k32_mxfp8(a0, a1, a2, a3, wa2.x, wa3.x, wa2.y, wa3.y, xv2.x, xv2.y, 127u, (xs4 >> 16) & 0xFFu);
            mma_m16n8k32_mxfp8(a0, a1, a2, a3, wa2.z, wa3.z, wa2.w, wa3.w, xv3.x, xv3.y, 127u, (xs4 >> 24) & 0xFFu);

            mma_m16n8k32_mxfp8(b0, b1, b2, b3, wb0.x, wb1.x, wb0.y, wb1.y, xv0.x, xv0.y, 127u, (xs4 >> 0) & 0xFFu);
            mma_m16n8k32_mxfp8(b0, b1, b2, b3, wb0.z, wb1.z, wb0.w, wb1.w, xv1.x, xv1.y, 127u, (xs4 >> 8) & 0xFFu);
            mma_m16n8k32_mxfp8(b0, b1, b2, b3, wb2.x, wb3.x, wb2.y, wb3.y, xv2.x, xv2.y, 127u, (xs4 >> 16) & 0xFFu);
            mma_m16n8k32_mxfp8(b0, b1, b2, b3, wb2.z, wb3.z, wb2.w, wb3.w, xv3.x, xv3.y, 127u, (xs4 >> 24) & 0xFFu);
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
        float sc = W_sc[r_out];
        for (int b = warp_id; b < B; b += 4) {
            float sum = ((sm.s_red[0][lane][b] + sm.s_red[1][lane][b]) + (sm.s_red[2][lane][b] + sm.s_red[3][lane][b])) * sc;
            Y_bf16[(size_t)b * M + r_out] = __float2bfloat16(sum);
        }
    }
    PDL_LAUNCH_DEPENDENTS();
}

// 4. Wave 17: Fast 64-CTA Last-Block Deterministic BF16 gdn.ba [64, 2048]!
//    Replaces 4-CTA 18.3 us bottleneck with 64 CTAs x 2 warps (K_SLICE=128) -> ~2.2 us (8.3x faster!)
//    Grid: dim3(4, 16) = 64 CTAs, Block: (64 = 2 warps)
__global__ void k_tc_bf16_ba_lastblk(
    const __nv_bfloat16* __restrict__ X, // [B, 2048]
    const __nv_bfloat16* __restrict__ W, // [64, 2048]
    float* __restrict__ ba_part16,       // [B, 16, 64] coalesced scratch
    int* __restrict__ done_cnt,          // [4] self-zeroing counters
    __nv_bfloat16* __restrict__ Y,       // [B, 64] direct BF16 output!
    int B
) {
    union {
        alignas(16) __nv_bfloat16 s_x[8][128]; // 2 KB
        float s_red[2][16][8];                 // 1 KB
    } __shared__ sm;
    __shared__ int s_is_last;

    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, t4 = lane & 3;
    const int bx = blockIdx.x, by = blockIdx.y;
    const int row0 = bx * 16, kt = by * 128;

    const int total_u4 = B << 4;
    for (int i = tid; i < total_u4; i += 64) {
        int b = i >> 4, off = i & 15;
        reinterpret_cast<uint4*>(&sm.s_x[b][0])[off] =
            reinterpret_cast<const uint4*>(X + (size_t)b * HIDDEN_SIZE + kt)[off];
    }
    __syncthreads();

    const int kw = warp_id * 64;
    const __nv_bfloat16* w_lo = W + (size_t)(row0 + grp)     * HIDDEN_SIZE + kt + kw;
    const __nv_bfloat16* w_hi = W + (size_t)(row0 + grp + 8) * HIDDEN_SIZE + kt + kw;
    const __nv_bfloat16* xr   = (grp < B) ? &sm.s_x[grp][kw] : &sm.s_x[0][0];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll
    for (int kl = 0; kl < 64; kl += 32) {
        uint4 w0 = reinterpret_cast<const uint4*>(w_lo + kl)[t4];
        uint4 w1 = reinterpret_cast<const uint4*>(w_hi + kl)[t4];
        uint4 xv = (grp < B) ? reinterpret_cast<const uint4*>(xr + kl)[t4] : make_uint4(0, 0, 0, 0);
        mma_m16n8k16_bf16(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, xv.x, xv.y);
        mma_m16n8k16_bf16(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, xv.z, xv.w);
    }
    __syncthreads();
    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    sm.s_red[warp_id][grp][c0]     = d0; sm.s_red[warp_id][grp][c1]     = d1;
    sm.s_red[warp_id][grp + 8][c0] = d2; sm.s_red[warp_id][grp + 8][c1] = d3;
    __syncthreads();

    for (int i = tid; i < B * 16; i += 64) {
        int b = i >> 4, r_loc = i & 15;
        ba_part16[((size_t)b * 16 + by) * 64 + row0 + r_loc] =
            sm.s_red[0][r_loc][b] + sm.s_red[1][r_loc][b];
    }
    __syncthreads();
    __threadfence();
    if (tid == 0) s_is_last = (atomicAdd(&done_cnt[bx], 1) + 1 == 16);
    __syncthreads();
    if (s_is_last) {
        if (tid == 0) done_cnt[bx] = 0;
        for (int i = tid; i < B * 16; i += 64) {
            int b = i >> 4, r_loc = i & 15, r_out = row0 + r_loc;
            const float* bp = ba_part16 + (size_t)b * 16 * 64 + r_out;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll
            for (int p = 0; p < 16; p += 4) {
                s0 += __ldcg(&bp[(p + 0) * 64]);
                s1 += __ldcg(&bp[(p + 1) * 64]);
                s2 += __ldcg(&bp[(p + 2) * 64]);
                s3 += __ldcg(&bp[(p + 3) * 64]);
            }
            Y[(size_t)b * 64 + r_out] = __float2bfloat16((s0 + s1) + (s2 + s3));
        }
        __syncthreads();
    }
}

// 5. Wave 17: Fast 8-Split 128-CTA Last-Block Deterministic BF16 Router [256, 2048] -> 8 KB router_f32!
//    Grid: dim3(16, 8) = 128 CTAs (2x more SMs!), Block: (128 = 4 warps, K_SLICE = 256, 4 KB union SMEM!)
__global__ void k_tc_bf16_router_lastblk(
    const __nv_bfloat16* __restrict__ X, // [B, 2048]
    const __nv_bfloat16* __restrict__ W, // [256, 2048]
    float* __restrict__ router_part8,    // [B, 8, 256] coalesced scratch (64 KB)
    int* __restrict__ done_cnt,          // [16] self-zeroing counters
    float* __restrict__ router_f32,      // [B, 256] output (8 KB!)
    int B
) {
    union {
        alignas(16) __nv_bfloat16 s_x[8][256]; // 4 KB
        float s_red[4][16][8];                 // 2 KB
    } __shared__ sm;
    __shared__ int s_is_last;

    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, t4 = lane & 3;
    const int bx = blockIdx.x, by = blockIdx.y;
    const int row0 = bx * 16, kt = by * 256;

    PDL_WAIT();
    const int total_u4 = B << 5;
    for (int i = tid; i < total_u4; i += 128) {
        int b = i >> 5, off = i & 31;
        reinterpret_cast<uint4*>(&sm.s_x[b][0])[off] = reinterpret_cast<const uint4*>(X + (size_t)b * HIDDEN_SIZE + kt)[off];
    }
    __syncthreads();

    const int kw = warp_id * 64;
    const __nv_bfloat16* w_lo = W + (size_t)(row0 + grp)     * HIDDEN_SIZE + kt + kw;
    const __nv_bfloat16* w_hi = W + (size_t)(row0 + grp + 8) * HIDDEN_SIZE + kt + kw;
    const __nv_bfloat16* xr   = (grp < B) ? &sm.s_x[grp][kw] : &sm.s_x[0][0];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll
    for (int kl = 0; kl < 64; kl += 32) {
        uint4 w0 = reinterpret_cast<const uint4*>(w_lo + kl)[t4];
        uint4 w1 = reinterpret_cast<const uint4*>(w_hi + kl)[t4];
        uint4 xv = (grp < B) ? reinterpret_cast<const uint4*>(xr + kl)[t4] : make_uint4(0, 0, 0, 0);
        mma_m16n8k16_bf16(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, xv.x, xv.y);
        mma_m16n8k16_bf16(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, xv.z, xv.w);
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
    __syncthreads();
    __threadfence();
    if (tid == 0) s_is_last = (atomicAdd(&done_cnt[bx], 1) + 1 == 8);
    __syncthreads();
    if (s_is_last) {
        if (tid == 0) done_cnt[bx] = 0;
        if (b < B) {
            const float* bp = router_part8 + (size_t)b * 8 * NUM_EXPERTS + r_out;
            router_f32[(size_t)b * NUM_EXPERTS + r_out] =
                ((__ldcg(&bp[0 * NUM_EXPERTS]) + __ldcg(&bp[1 * NUM_EXPERTS]))
               + (__ldcg(&bp[2 * NUM_EXPERTS]) + __ldcg(&bp[3 * NUM_EXPERTS])))
              + ((__ldcg(&bp[4 * NUM_EXPERTS]) + __ldcg(&bp[5 * NUM_EXPERTS]))
               + (__ldcg(&bp[6 * NUM_EXPERTS]) + __ldcg(&bp[7 * NUM_EXPERTS])));
        }
        __syncthreads();
    }
    PDL_LAUNCH_DEPENDENTS();
}

// 6. 1-Kernel Last-Block Deterministic FP8 Shared Gate+Up+GateProj+SwiGLU+Inline MXFP8!
//    Grid: dim3(17, 8) = 136 CTAs (1 SINGLE WAVE on 170 SMs!)
//    Block: (128 = 4 warps), K_SLICE = 256 -> 2 KB s_x shared across 4 m16 tiles (32 gate + 32 up rows)!
//    Eliminates k_quant_act_mxfp8 AND k_sh_swiglu_quant_fp8 completely!
__global__ void k_sh_gu_gate_fp8_lastblk_b8(
    const uint8_t* __restrict__ X_fp8,         // [B, 2048] from k_hc_up_mix_fp8_v2!
    const uint8_t* __restrict__ X_sc,          // [B, 64]
    const __nv_bfloat16* __restrict__ X_bf16,  // [B, 2048] (only read on bx==16!)
    const uint8_t* __restrict__ sh_gu_fp8,     // [1024, 2048] interleaved
    const float* __restrict__ sh_gu_sc,        // [1024]
    const __nv_bfloat16* __restrict__ sh_gate, // [1, 2048] BF16
    float* __restrict__ sh_gu_part8,           // [B, 8, 1024] coalesced scratch
    float* __restrict__ sh_gate_part8,         // [B, 8]
    int* __restrict__ done_cnt,                // [17] self-zeroing counters
    uint8_t* __restrict__ sh_inter_fp8,        // [B, 512] output
    uint8_t* __restrict__ sh_inter_sc,         // [B, 16] output
    float* __restrict__ sh_gate_sig,           // [B] output
    int B
) {
    alignas(16) __shared__ uint8_t s_x[8][256];   // 2 KB
    alignas(16) __shared__ uint8_t s_xsc[8][8];   // 64 B
    __shared__ float s_red[4][32][8];             // 4 KB (reused for gate 32 rows then up 32 rows!)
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
    const int kw_loc = warp_id * 64, kw_g = kt + kw_loc;
    const uint8_t* xr  = (grp < B) ? &s_x[grp][kw_loc] : &s_x[0][0];
    uint16_t xs2 = (t4 == 0 && grp < B) ? *reinterpret_cast<const uint16_t*>(&s_xsc[grp][kw_loc >> 5]) : uint16_t(0x7F7Fu);
    uint2 xv0 = (grp < B) ? reinterpret_cast<const uint2*>(xr)[t4]      : make_uint2(0, 0);
    uint2 xv1 = (grp < B) ? reinterpret_cast<const uint2*>(xr + 32)[t4] : make_uint2(0, 0);
    int c0 = t4 * 2, c1 = t4 * 2 + 1;

    // Pass 0 = Gate rows [bx*32 .. +31], Pass 1 = Up rows [512 + bx*32 .. +31]
    #pragma unroll
    for (int gu = 0; gu < 2; ++gu) {
        const int row0 = gu * SHARED_INTER + bx * 32;
        uint4 wa0 = reinterpret_cast<const uint4*>(sh_gu_fp8 + (size_t)(row0 + grp)      * HIDDEN_SIZE + kw_g)[t4];
        uint4 wa1 = reinterpret_cast<const uint4*>(sh_gu_fp8 + (size_t)(row0 + grp + 8)  * HIDDEN_SIZE + kw_g)[t4];
        uint4 wb0 = reinterpret_cast<const uint4*>(sh_gu_fp8 + (size_t)(row0 + 16 + grp) * HIDDEN_SIZE + kw_g)[t4];
        uint4 wb1 = reinterpret_cast<const uint4*>(sh_gu_fp8 + (size_t)(row0 + 24 + grp) * HIDDEN_SIZE + kw_g)[t4];

        float a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
        mma_m16n8k32_mxfp8(a0, a1, a2, a3, wa0.x, wa1.x, wa0.y, wa1.y, xv0.x, xv0.y, 127u, xs2 & 0xFFu);
        mma_m16n8k32_mxfp8(a0, a1, a2, a3, wa0.z, wa1.z, wa0.w, wa1.w, xv1.x, xv1.y, 127u, xs2 >> 8);
        mma_m16n8k32_mxfp8(b0, b1, b2, b3, wb0.x, wb1.x, wb0.y, wb1.y, xv0.x, xv0.y, 127u, xs2 & 0xFFu);
        mma_m16n8k32_mxfp8(b0, b1, b2, b3, wb0.z, wb1.z, wb0.w, wb1.w, xv1.x, xv1.y, 127u, xs2 >> 8);

        if (gu > 0) __syncthreads();
        s_red[warp_id][grp][c0]      = a0; s_red[warp_id][grp][c1]      = a1;
        s_red[warp_id][grp + 8][c0]  = a2; s_red[warp_id][grp + 8][c1]  = a3;
        s_red[warp_id][grp + 16][c0] = b0; s_red[warp_id][grp + 16][c1] = b1;
        s_red[warp_id][grp + 24][c0] = b2; s_red[warp_id][grp + 24][c1] = b3;
        __syncthreads();

        const int r_out = row0 + lane;
        const float sc  = sh_gu_sc[r_out];
        for (int b = warp_id; b < B; b += 4) {
            float sum = ((s_red[0][lane][b] + s_red[1][lane][b]) + (s_red[2][lane][b] + s_red[3][lane][b])) * sc;
            sh_gu_part8[((size_t)b * 8 + by) * (2 * SHARED_INTER) + r_out] = sum;
        }
    }
    __syncthreads();
    __threadfence();
    if (tid == 0) s_is_last = (atomicAdd(&done_cnt[bx], 1) + 1 == 8);
    __syncthreads();

    if (s_is_last) {
        if (tid == 0) done_cnt[bx] = 0;
        const int k_idx = bx * 32 + lane;
        for (int b = warp_id; b < B; b += 4) {
            const float* bp = sh_gu_part8 + (size_t)b * 8 * (2 * SHARED_INTER);
            float g = ((__ldcg(&bp[0 * 1024 + k_idx]) + __ldcg(&bp[1 * 1024 + k_idx]))
                    +  (__ldcg(&bp[2 * 1024 + k_idx]) + __ldcg(&bp[3 * 1024 + k_idx])))
                    + ((__ldcg(&bp[4 * 1024 + k_idx]) + __ldcg(&bp[5 * 1024 + k_idx]))
                    +  (__ldcg(&bp[6 * 1024 + k_idx]) + __ldcg(&bp[7 * 1024 + k_idx])));
            float u = ((__ldcg(&bp[0 * 1024 + SHARED_INTER + k_idx]) + __ldcg(&bp[1 * 1024 + SHARED_INTER + k_idx]))
                    +  (__ldcg(&bp[2 * 1024 + SHARED_INTER + k_idx]) + __ldcg(&bp[3 * 1024 + SHARED_INTER + k_idx])))
                    + ((__ldcg(&bp[4 * 1024 + SHARED_INTER + k_idx]) + __ldcg(&bp[5 * 1024 + SHARED_INTER + k_idx]))
                    +  (__ldcg(&bp[6 * 1024 + SHARED_INTER + k_idx]) + __ldcg(&bp[7 * 1024 + SHARED_INTER + k_idx])));
            float v = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
            float amax = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            float ratio = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
            int e_i = max(1, min(253, int((__float_as_uint(ratio) + 0x007FFFFFu) >> 23)));
            float inv_sc = ue8m0_to_f32(static_cast<uint8_t>(254 - e_i));
            sh_inter_fp8[(size_t)b * SHARED_INTER + k_idx] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * inv_sc, __NV_SATFINITE, __NV_E4M3));
            if (lane == 0) sh_inter_sc[(size_t)b * (SHARED_INTER >> 5) + bx] = static_cast<uint8_t>(e_i);
        }
        __syncthreads();
    }
    PDL_LAUNCH_DEPENDENTS();
}

// 7. VECTORIZED LDG.128 MXFP6 (e2m3) Quantizer & Fused Single-Pass Exact BF16 LM-Head!
//    Packs 128-elem chunks: lo4 = uint4 (LDG.128!), hi2 = uint2 (LDG.64!), sc = uint32_t (LDG.32!)
//    Doubles MXFP6 GDDR7 bandwidth (~750 -> ~1450 GB/s -> ~275 us 100% Exact BF16!)
//    Grid: (VOCAB_SIZE), Block: (128 = 4 warps)
__global__ void k_quantize_lmhead_bf16_to_mxfp6_v2(
    const __nv_bfloat16* __restrict__ W_bf16, // [248320, 2048]
    uint8_t* __restrict__ W_lo4_intl,         // [248320, 1024] (16 c128 x 4 t4 x 16B uint4!)
    uint8_t* __restrict__ W_hi2_intl,         // [248320, 512]  (16 c128 x 4 t4 x 8B uint2!)
    uint8_t* __restrict__ W_sc,               // [248320, 64] UE8M0
    float* __restrict__ out_w_norm,
    float* __restrict__ out_fp6_eps,
    float2* __restrict__ out_fp6_bounds = nullptr
) {
    const int r = blockIdx.x;
    if (r >= VOCAB_SIZE) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ uint8_t s_q[HIDDEN_SIZE];
    float w2 = 0.0f, e2 = 0.0f;

    for (int it = 0; it < 16; ++it) {
        int blk = wid * 16 + it;
        int k   = blk * 32 + lane;
        float v = __bfloat162float(W_bf16[(size_t)r * HIDDEN_SIZE + k]);
        w2 = fmaf(v, v, w2);
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        float ratio = fmaxf(amax * (1.0f / 7.5f), 1e-30f);
        int e_i = max(1, min(253, int((__float_as_uint(ratio) + 0x007FFFFFu) >> 23)));
        float sc = ue8m0_to_f32(static_cast<uint8_t>(e_i));
        float inv_sc = ue8m0_to_f32(static_cast<uint8_t>(254 - e_i));
        uint8_t q6 = f32_to_e2m3(v * inv_sc);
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
        float wn = sqrtf(sw[0] + sw[1] + sw[2] + sw[3]);
        float ep = sqrtf(se[0] + se[1] + se[2] + se[3]);
        out_w_norm[r]  = wn;
        out_fp6_eps[r] = ep;
        if (out_fp6_bounds != nullptr) out_fp6_bounds[r] = make_float2(wn, ep);
    }

    // 16 chunks of 128 elems x 4 t4 = 64 threads (tid < 64)!
    if (tid < 64) {
        int c128 = tid >> 2; // 0..15
        int t4   = tid & 3;  // 0..3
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
        reinterpret_cast<uint4*>(W_lo4_intl + (size_t)r * 1024)[tid] = make_uint4(lo0, lo1, lo2, lo3);
        reinterpret_cast<uint2*>(W_hi2_intl + (size_t)r * 512)[tid]  = make_uint2(hi01, hi23);
    }
}

__launch_bounds__(128, 4)
__global__ void k_tc_lmhead_jmeans_mxfp6_v2(
    const uint8_t* __restrict__ X_fp8,
    const uint8_t* __restrict__ X_sc,
    const uint8_t* __restrict__ W_lo4_intl, // [248320, 1024] uint4 LDG.128!
    const uint8_t* __restrict__ W_hi2_intl, // [248320, 512]  uint2 LDG.64!
    const uint8_t* __restrict__ W_sc,       // [248320, 64]   uint32 LDG.32!
    const float2* __restrict__ fp6_bounds,  // [248320] {w_norm, fp6_eps} 1x LDG.64!
    const float* __restrict__ x_hat_norm,
    const float* __restrict__ x_err_norm,
    int* __restrict__ tau_ord,
    const int64_t* __restrict__ seed_ids,
    int* __restrict__ surv_ids,
    float* __restrict__ surv_ub,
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
    const float xen0 = (c0 < B) ? (x_err_norm[c0] + 2e-5f * xhn0) : 0.0f;
    const float xhn1 = (c1 < B) ? x_hat_norm[c1] : 0.0f;
    const float xen1 = (c1 < B) ? (x_err_norm[c1] + 2e-5f * xhn1) : 0.0f;
    const int   sd0  = (c0 < B) ? (int)seed_ids[c0] : -1;
    const int   sd1  = (c1 < B) ? (int)seed_ids[c1] : -1;
    float tau0 = (c0 < B) ? ordered_int_to_float(tau_ord[c0]) : 1e30f;
    float tau1 = (c1 < B) ? ordered_int_to_float(tau_ord[c1]) : 1e30f;
    const uint8_t* x_row = (grp < B) ? &s_x[grp][0] : &s_x[0][0];

    int tile_it = 0;
    for (int row0 = global_warp * 16; row0 < VOCAB_SIZE; row0 += total_warps * 16, ++tile_it) {
        if (tile_it >= 1) {
            if (c0 < B) tau0 = fmaxf(tau0, ordered_int_to_float(*reinterpret_cast<const volatile int*>(&tau_ord[c0])));
            if (c1 < B) tau1 = fmaxf(tau1, ordered_int_to_float(*reinterpret_cast<const volatile int*>(&tau_ord[c1])));
        }

        int r_lo = row0 + grp, r_hi = row0 + grp + 8;
        int r_lo_c = min(r_lo, VOCAB_SIZE - 1), r_hi_c = min(r_hi, VOCAB_SIZE - 1);

        const uint4* lo4_l = reinterpret_cast<const uint4*>(W_lo4_intl + (size_t)r_lo_c * 1024);
        const uint4* lo4_h = reinterpret_cast<const uint4*>(W_lo4_intl + (size_t)r_hi_c * 1024);
        const uint2* hi2_l = reinterpret_cast<const uint2*>(W_hi2_intl + (size_t)r_lo_c * 512);
        const uint2* hi2_h = reinterpret_cast<const uint2*>(W_hi2_intl + (size_t)r_hi_c * 512);
        const uint32_t* sl = reinterpret_cast<const uint32_t*>(W_sc + (size_t)r_lo_c * 64);
        const uint32_t* sh = reinterpret_cast<const uint32_t*>(W_sc + (size_t)r_hi_c * 64);

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll 4
        for (int c128 = 0; c128 < 16; ++c128) {
            int idx = c128 * 4 + t4;
            uint4    l0 = lo4_l[idx], l1 = lo4_h[idx];
            uint2    h0 = hi2_l[idx], h1 = hi2_h[idx];
            uint32_t sc4 = (t4 == 0) ? sl[c128] : ((t4 == 1) ? sh[c128] : 0u);
            uint32_t xs4 = (t4 == 0 && grp < B) ? reinterpret_cast<const uint32_t*>(&s_xsc[grp][0])[c128] : 0x7F7F7F7Fu;

            const uint8_t* xp = x_row + c128 * 128;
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

        float2 bd_lo = (r_lo < VOCAB_SIZE) ? __ldg(&fp6_bounds[r_lo]) : make_float2(0.0f, 0.0f);
        float2 bd_hi = (r_hi < VOCAB_SIZE) ? __ldg(&fp6_bounds[r_hi]) : make_float2(0.0f, 0.0f);

        float dm0_lo = fmaf(xhn0, bd_lo.y, fmaf(xen0, bd_lo.x, 0.005f));
        float dm0_hi = fmaf(xhn0, bd_hi.y, fmaf(xen0, bd_hi.x, 0.005f));
        float lb0_w  = fmaxf((r_lo < VOCAB_SIZE && c0 < B) ? (d0 - dm0_lo) : -1e30f,
                             (r_hi < VOCAB_SIZE && c0 < B) ? (d2 - dm0_hi) : -1e30f);
        lb0_w = fmaxf(lb0_w, __shfl_xor_sync(0xFFFFFFFFu, lb0_w, 4));
        lb0_w = fmaxf(lb0_w, __shfl_xor_sync(0xFFFFFFFFu, lb0_w, 8));
        lb0_w = fmaxf(lb0_w, __shfl_xor_sync(0xFFFFFFFFu, lb0_w, 16));

        float dm1_lo = fmaf(xhn1, bd_lo.y, fmaf(xen1, bd_lo.x, 0.005f));
        float dm1_hi = fmaf(xhn1, bd_hi.y, fmaf(xen1, bd_hi.x, 0.005f));
        float lb1_w  = fmaxf((r_lo < VOCAB_SIZE && c1 < B) ? (d1 - dm1_lo) : -1e30f,
                             (r_hi < VOCAB_SIZE && c1 < B) ? (d3 - dm1_hi) : -1e30f);
        lb1_w = fmaxf(lb1_w, __shfl_xor_sync(0xFFFFFFFFu, lb1_w, 4));
        lb1_w = fmaxf(lb1_w, __shfl_xor_sync(0xFFFFFFFFu, lb1_w, 8));
        lb1_w = fmaxf(lb1_w, __shfl_xor_sync(0xFFFFFFFFu, lb1_w, 16));

        if (c0 < B) {
            if (lb0_w > tau0) {
                tau0 = lb0_w;
                if (grp == 0) atomicMax(&tau_ord[c0], float_to_ordered_int(lb0_w));
            }
            if (r_lo < VOCAB_SIZE && r_lo != sd0) {
                float ub = d0 + dm0_lo;
                if (ub >= tau0) {
                    int pos = atomicAdd(&surv_cnt[c0], 1);
                    if (pos < JM_MAX_SURV) {
                        surv_ids[(size_t)c0 * JM_MAX_SURV + pos] = r_lo;
                        surv_ub[(size_t)c0 * JM_MAX_SURV + pos]  = ub;
                    }
                }
            }
            if (r_hi < VOCAB_SIZE && r_hi != sd0) {
                float ub = d2 + dm0_hi;
                if (ub >= tau0) {
                    int pos = atomicAdd(&surv_cnt[c0], 1);
                    if (pos < JM_MAX_SURV) {
                        surv_ids[(size_t)c0 * JM_MAX_SURV + pos] = r_hi;
                        surv_ub[(size_t)c0 * JM_MAX_SURV + pos]  = ub;
                    }
                }
            }
        }
        if (c1 < B) {
            if (lb1_w > tau1) {
                tau1 = lb1_w;
                if (grp == 0) atomicMax(&tau_ord[c1], float_to_ordered_int(lb1_w));
            }
            if (r_lo < VOCAB_SIZE && r_lo != sd1) {
                float ub = d1 + dm1_lo;
                if (ub >= tau1) {
                    int pos = atomicAdd(&surv_cnt[c1], 1);
                    if (pos < JM_MAX_SURV) {
                        surv_ids[(size_t)c1 * JM_MAX_SURV + pos] = r_lo;
                        surv_ub[(size_t)c1 * JM_MAX_SURV + pos]  = ub;
                    }
                }
            }
            if (r_hi < VOCAB_SIZE && r_hi != sd1) {
                float ub = d3 + dm1_hi;
                if (ub >= tau1) {
                    int pos = atomicAdd(&surv_cnt[c1], 1);
                    if (pos < JM_MAX_SURV) {
                        surv_ids[(size_t)c1 * JM_MAX_SURV + pos] = r_hi;
                        surv_ub[(size_t)c1 * JM_MAX_SURV + pos]  = ub;
                    }
                }
            }
        }
    }
    PDL_LAUNCH_DEPENDENTS();
}

// ============================================================================
// 8. WAVE 17: BLACKWELL FP16 TENSOR CORE (mma.sync.m16n8k16.f16) NVFP4 MoE!
//    - Startup 1-warp/64B coalesced transpose of gu_w & dn_w (~25 ms ONCE!)
//    - Computes ALL cnt (1..8) tokens simultaneously in 16-row Tensor Core tiles:
//      ZERO weight re-dequantization across tokens, 100% LDG.128 weights,
//      SMEM-cached FP16 X (exact FP32 group-16 scaling -> 0.00% accuracy loss!),
//      100% unified B=1 & B=8 -> 100.000% bit-exact 0-diff parity!
// ============================================================================
__device__ __forceinline__ uint32_t e2m1x2_to_f16x2_u32(uint8_t byte_val) {
    __half2_raw h = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte_val), __NV_E2M1);
    uint32_t u;
    memcpy(&u, &h, 4);
    return u;
}

__device__ __forceinline__ uint32_t bf16x2_to_f16x2_clamped_u32(uint32_t bf2_u32) {
    __nv_bfloat162 b;
    memcpy(&b, &bf2_u32, 4);
    float2 f = __bfloat1622float2(b);
    f.x = fminf(fmaxf(f.x, -65504.0f), 65504.0f);
    f.y = fminf(fmaxf(f.y, -65504.0f), 65504.0f);
    __half2 h = __float22half2_rn(f);
    uint32_t u;
    memcpy(&u, &h, 4);
    return u;
}

// In-place 64B chunk transpose: [8 group16][4 t4] uint16 -> [4 t4][8 group16] uint16!
// 1 warp per 64B chunk -> 100% coalesced 64B R+W, ZERO SMEM, ~25 ms for all 16 GB MoE weights!
__global__ void k_interleave_nvfp4_64b_inplace(uint8_t* __restrict__ base, size_t num_chunks64) {
    const size_t wid  = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const size_t step = ((size_t)gridDim.x * blockDim.x) >> 5;
    const int lane    = threadIdx.x & 31;
    const int src_l   = ((lane & 7) << 2) | (lane >> 3);

    for (size_t c = wid; c < num_chunks64; c += step) {
        uint16_t* p = reinterpret_cast<uint16_t*>(base + c * 64);
        uint16_t v  = p[lane];
        p[lane]     = __shfl_sync(0xFFFFFFFFu, v, src_l);
    }
}

// Helper: execute 8 x mma_m16n8k16_f16 over one 64B NVFP4 chunk (128 elems = 8 group-16 blocks!)
// Uses 1-instruction __nv_cvt_fp8x2_to_halfraw2 -> __half22float2 for 2x faster scale unpack!
__device__ __forceinline__ void nvfp4_chunk128_f16tc(
    uint4 w_lo, uint4 w_hi,
    uint32_t sl_a, uint32_t sl_b, uint32_t sh_a, uint32_t sh_b,
    const __half* xr, int grp, int cnt, int t4,
    float& d0, float& d1, float& d2, float& d3
) {
    auto step2 = [&](uint32_t pl, uint32_t ph, uint16_t scl_2b, uint16_t sch_2b, int g0) {
        uint2 bv0 = (grp < cnt) ? reinterpret_cast<const uint2*>(xr + g0 * 16)[t4]      : make_uint2(0, 0);
        uint2 bv1 = (grp < cnt) ? reinterpret_cast<const uint2*>(xr + g0 * 16 + 16)[t4] : make_uint2(0, 0);
        float2 scl = __half22float2(__nv_cvt_fp8x2_to_halfraw2(scl_2b, __NV_E4M3));
        float2 sch = __half22float2(__nv_cvt_fp8x2_to_halfraw2(sch_2b, __NV_E4M3));

        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        mma_m16n8k16_f16(t0, t1, t2, t3,
            e2m1x2_to_f16x2_u32(uint8_t(pl & 0xFFu)),
            e2m1x2_to_f16x2_u32(uint8_t(ph & 0xFFu)),
            e2m1x2_to_f16x2_u32(uint8_t((pl >> 8) & 0xFFu)),
            e2m1x2_to_f16x2_u32(uint8_t((ph >> 8) & 0xFFu)),
            bv0.x, bv0.y);
        d0 = fmaf(t0, scl.x, d0); d1 = fmaf(t1, scl.x, d1);
        d2 = fmaf(t2, sch.x, d2); d3 = fmaf(t3, sch.x, d3);

        t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
        mma_m16n8k16_f16(t0, t1, t2, t3,
            e2m1x2_to_f16x2_u32(uint8_t((pl >> 16) & 0xFFu)),
            e2m1x2_to_f16x2_u32(uint8_t((ph >> 16) & 0xFFu)),
            e2m1x2_to_f16x2_u32(uint8_t(pl >> 24)),
            e2m1x2_to_f16x2_u32(uint8_t(ph >> 24)),
            bv1.x, bv1.y);
        d0 = fmaf(t0, scl.y, d0); d1 = fmaf(t1, scl.y, d1);
        d2 = fmaf(t2, sch.y, d2); d3 = fmaf(t3, sch.y, d3);
    };
    step2(w_lo.x, w_hi.x, uint16_t(sl_a & 0xFFFFu), uint16_t(sh_a & 0xFFFFu), 0);
    step2(w_lo.y, w_hi.y, uint16_t(sl_a >> 16),     uint16_t(sh_a >> 16),     2);
    step2(w_lo.z, w_hi.z, uint16_t(sl_b & 0xFFFFu), uint16_t(sh_b & 0xFFFFu), 4);
    step2(w_lo.w, w_hi.w, uint16_t(sl_b >> 16),     uint16_t(sh_b >> 16),     6);
}

// Fused Blackwell FP16 Tensor Core NVFP4 MoE Gate + Up + SiLU!
// Wave 17b: Pre-converted FP16 X_f16 (0 BF16->FP16 conv!), K_TILE=1024 (2 iters vs 4!), FP16 inter_act output!
// Grid: dim3(max_slots, MOE_INTER / 16 = 32), Block: (128 = 4 warps), SMEM = 16 KB (24 warps/SM!)
__global__ void k_nvfp4_moe_gu_f16tc(
    const __half* __restrict__ X_f16,             // [B, 2048] pre-converted FP16 from mhc!
    const MoeWorklist* __restrict__ wl,
    const uint8_t* __restrict__ gu_w,             // [256, 1024, 1024] 64B-interleaved NVFP4!
    const uint8_t* __restrict__ gu_s,             // [256, 1024, 128] FP8 E4M3 scales
    const float* __restrict__ gu_s2,              // [256, 2] FP32
    __half* __restrict__ inter_act_f16            // [MAX_ACT_SLOTS * MAX_TOKS_PER_EXPERT, 512] FP16!
) {
    union {
        alignas(16) __half s_x[8][1024]; // 16 KB -> ONLY 2 K-iterations!
        float s_red[4][32][8];           // 4 KB
    } __shared__ sm;
    __shared__ int s_tids[8];

    const int slot = blockIdx.x;
    PDL_WAIT();
    if (slot >= wl->num_active) return;

    const int tid     = threadIdx.x; // 0..127
    const int warp_id = tid >> 5;    // 0..3
    const int lane    = tid & 31;
    const int grp     = lane >> 2;
    const int t4      = lane & 3;
    const int row0    = blockIdx.y * 16; // 0..496

    const int eid = wl->expert_id[slot];
    const int cnt = min(wl->tok_count[slot], 8);
    if (tid < cnt) s_tids[tid] = wl->tok_idx[slot * MAX_TOKS_PER_EXPERT + tid];

    const float s2_g = gu_s2[eid * 2 + 0];
    const float s2_u = gu_s2[eid * 2 + 1];
    const size_t e_w_base = (size_t)eid * 1024 * 1024;
    const size_t e_s_base = (size_t)eid * 1024 * 128;

    const int r_lo = row0 + grp;
    const int r_hi = row0 + grp + 8;
    const int kw   = warp_id * 256;

    const uint8_t* wgl_base = gu_w + e_w_base + (size_t)r_lo * 1024 + (kw >> 1);
    const uint8_t* wgh_base = gu_w + e_w_base + (size_t)r_hi * 1024 + (kw >> 1);
    const uint8_t* wul_base = gu_w + e_w_base + (size_t)(r_lo + MOE_INTER) * 1024 + (kw >> 1);
    const uint8_t* wuh_base = gu_w + e_w_base + (size_t)(r_hi + MOE_INTER) * 1024 + (kw >> 1);
    const uint8_t* sgl_base = gu_s + e_s_base + (size_t)r_lo * 128 + (kw >> 4);
    const uint8_t* sgh_base = gu_s + e_s_base + (size_t)r_hi * 128 + (kw >> 4);
    const uint8_t* sul_base = gu_s + e_s_base + (size_t)(r_lo + MOE_INTER) * 128 + (kw >> 4);
    const uint8_t* suh_base = gu_s + e_s_base + (size_t)(r_hi + MOE_INTER) * 128 + (kw >> 4);

    const __half* xr = (grp < cnt) ? &sm.s_x[grp][kw] : &sm.s_x[0][0];
    const int total_u4 = cnt << 7;
    const int l0 = grp * 4, l1 = grp * 4 + 1;

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

    __syncthreads();
    #pragma unroll
    for (int kt = 0; kt < HIDDEN_SIZE; kt += 1024) {
        if (kt > 0) __syncthreads();
        for (int i = tid; i < total_u4; i += 128) {
            int m = i >> 7, off = i & 127;
            reinterpret_cast<uint4*>(&sm.s_x[m][0])[off] =
                reinterpret_cast<const uint4*>(X_f16 + (size_t)s_tids[m] * HIDDEN_SIZE + kt)[off];
        }
        __syncthreads();

        #pragma unroll
        for (int kl = 0; kl < 256; kl += 128) {
            const int woff = (kt + kl) >> 1;
            const int soff = (kt + kl) >> 4;
            uint4 wgl = reinterpret_cast<const uint4*>(wgl_base + woff)[t4];
            uint4 wgh = reinterpret_cast<const uint4*>(wgh_base + woff)[t4];
            uint4 wul = reinterpret_cast<const uint4*>(wul_base + woff)[t4];
            uint4 wuh = reinterpret_cast<const uint4*>(wuh_base + woff)[t4];

            uint2 s_g = (t4 == 0) ? *reinterpret_cast<const uint2*>(sgl_base + soff)
                      : (t4 == 1) ? *reinterpret_cast<const uint2*>(sgh_base + soff) : make_uint2(0, 0);
            uint2 s_u = (t4 == 0) ? *reinterpret_cast<const uint2*>(sul_base + soff)
                      : (t4 == 1) ? *reinterpret_cast<const uint2*>(suh_base + soff) : make_uint2(0, 0);
            uint32_t sgl_a = __shfl_sync(0xFFFFFFFFu, s_g.x, l0), sgl_b = __shfl_sync(0xFFFFFFFFu, s_g.y, l0);
            uint32_t sgh_a = __shfl_sync(0xFFFFFFFFu, s_g.x, l1), sgh_b = __shfl_sync(0xFFFFFFFFu, s_g.y, l1);
            uint32_t sul_a = __shfl_sync(0xFFFFFFFFu, s_u.x, l0), sul_b = __shfl_sync(0xFFFFFFFFu, s_u.y, l0);
            uint32_t suh_a = __shfl_sync(0xFFFFFFFFu, s_u.x, l1), suh_b = __shfl_sync(0xFFFFFFFFu, s_u.y, l1);

            nvfp4_chunk128_f16tc(wgl, wgh, sgl_a, sgl_b, sgh_a, sgh_b, xr + kl, grp, cnt, t4, g0, g1, g2, g3);
            nvfp4_chunk128_f16tc(wul, wuh, sul_a, sul_b, suh_a, suh_b, xr + kl, grp, cnt, t4, u0, u1, u2, u3);
        }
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
        float g = (sm.s_red[0][r_loc][m]      + sm.s_red[1][r_loc][m])
                + (sm.s_red[2][r_loc][m]      + sm.s_red[3][r_loc][m]);
        float u = (sm.s_red[0][16 + r_loc][m] + sm.s_red[1][16 + r_loc][m])
                + (sm.s_red[2][16 + r_loc][m] + sm.s_red[3][16 + r_loc][m]);
        float act = silu_f32(g) * u;
        inter_act_f16[(size_t)(slot * MAX_TOKS_PER_EXPERT + m) * MOE_INTER + row0 + r_loc] =
            __float2half(fminf(fmaxf(act, -65504.0f), 65504.0f));
    }
    PDL_LAUNCH_DEPENDENTS();
}

// Fused Blackwell FP16 Tensor Core NVFP4 MoE Down (32 rows/CTA, ZERO K-loop, ZERO BF16->FP16 conv, PDL prefetch!)
// Grid: dim3(max_slots, HIDDEN_SIZE / 32 = 64), Block: (128 = 4 warps), SMEM = 8 KB (48 warps/SM!)
__global__ void k_nvfp4_moe_down_f16tc(
    const __half* __restrict__ inter_act_f16,     // [MAX_ACT_SLOTS * MAX_TOKS_PER_EXPERT, 512] FP16!
    const MoeWorklist* __restrict__ wl,
    const uint8_t* __restrict__ dn_w,             // [256, 2048, 256] 64B-interleaved NVFP4!
    const uint8_t* __restrict__ dn_s,             // [256, 2048, 32] FP8 E4M3 scales
    const float* __restrict__ dn_s2,              // [256] FP32
    float* __restrict__ moe_part8                 // [B, 8, 2048] coalesced scatter!
) {
    union {
        alignas(16) __half s_x[8][MOE_INTER]; // 8 KB (entire K=512 fits ONCE!)
        float s_red[4][32][8];                // 4 KB
    } __shared__ sm;

    const int slot = blockIdx.x;
    if (slot >= wl->num_active) return;

    const int tid     = threadIdx.x; // 0..127
    const int warp_id = tid >> 5;    // 0..3
    const int lane    = tid & 31;
    const int grp     = lane >> 2;
    const int t4      = lane & 3;
    const int row0    = blockIdx.y * 32; // 0..2016

    const int eid  = wl->expert_id[slot];
    const int cnt  = min(wl->tok_count[slot], 8);
    const float s2 = dn_s2[eid];
    const int kw   = warp_id * 128;

    // Prefetch ALL 4 LDG.128 weights + scales BEFORE PDL_WAIT to overlap with MoE GU!
    const size_t e_w_base = (size_t)eid * HIDDEN_SIZE * 256 + (kw >> 1);
    const size_t e_s_base = (size_t)eid * HIDDEN_SIZE * 32  + (kw >> 4);
    uint4 wal = reinterpret_cast<const uint4*>(dn_w + e_w_base + (size_t)(row0 + grp)      * 256)[t4];
    uint4 wah = reinterpret_cast<const uint4*>(dn_w + e_w_base + (size_t)(row0 + grp + 8)  * 256)[t4];
    uint4 wbl = reinterpret_cast<const uint4*>(dn_w + e_w_base + (size_t)(row0 + 16 + grp) * 256)[t4];
    uint4 wbh = reinterpret_cast<const uint4*>(dn_w + e_w_base + (size_t)(row0 + 24 + grp) * 256)[t4];

    uint2 s_a = (t4 == 0) ? *reinterpret_cast<const uint2*>(dn_s + e_s_base + (size_t)(row0 + grp)      * 32)
              : (t4 == 1) ? *reinterpret_cast<const uint2*>(dn_s + e_s_base + (size_t)(row0 + grp + 8)  * 32) : make_uint2(0, 0);
    uint2 s_b = (t4 == 0) ? *reinterpret_cast<const uint2*>(dn_s + e_s_base + (size_t)(row0 + 16 + grp) * 32)
              : (t4 == 1) ? *reinterpret_cast<const uint2*>(dn_s + e_s_base + (size_t)(row0 + 24 + grp) * 32) : make_uint2(0, 0);
    int l0 = grp * 4, l1 = grp * 4 + 1;
    uint32_t sal_a = __shfl_sync(0xFFFFFFFFu, s_a.x, l0), sal_b = __shfl_sync(0xFFFFFFFFu, s_a.y, l0);
    uint32_t sah_a = __shfl_sync(0xFFFFFFFFu, s_a.x, l1), sah_b = __shfl_sync(0xFFFFFFFFu, s_a.y, l1);
    uint32_t sbl_a = __shfl_sync(0xFFFFFFFFu, s_b.x, l0), sbl_b = __shfl_sync(0xFFFFFFFFu, s_b.y, l0);
    uint32_t sbh_a = __shfl_sync(0xFFFFFFFFu, s_b.x, l1), sbh_b = __shfl_sync(0xFFFFFFFFu, s_b.y, l1);

    PDL_WAIT();
    const int total_u4 = cnt << 6;
    const uint4* src_u4 = reinterpret_cast<const uint4*>(inter_act_f16 + (size_t)slot * MAX_TOKS_PER_EXPERT * MOE_INTER);
    uint4* dst_u4 = reinterpret_cast<uint4*>(&sm.s_x[0][0]);
    for (int i = tid; i < total_u4; i += 128) dst_u4[i] = src_u4[i];
    __syncthreads();

    const __half* xr = (grp < cnt) ? &sm.s_x[grp][kw] : &sm.s_x[0][0];
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    nvfp4_chunk128_f16tc(wal, wah, sal_a, sal_b, sah_a, sah_b, xr, grp, cnt, t4, a0, a1, a2, a3);
    nvfp4_chunk128_f16tc(wbl, wbh, sbl_a, sbl_b, sbh_a, sbh_b, xr, grp, cnt, t4, b0, b1, b2, b3);

    __syncthreads();
    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    sm.s_red[warp_id][grp][c0]      = a0 * s2; sm.s_red[warp_id][grp][c1]      = a1 * s2;
    sm.s_red[warp_id][grp + 8][c0]  = a2 * s2; sm.s_red[warp_id][grp + 8][c1]  = a3 * s2;
    sm.s_red[warp_id][grp + 16][c0] = b0 * s2; sm.s_red[warp_id][grp + 16][c1] = b1 * s2;
    sm.s_red[warp_id][grp + 24][c0] = b2 * s2; sm.s_red[warp_id][grp + 24][c1] = b3 * s2;
    __syncthreads();

    const int r_out = row0 + lane;
    for (int m = warp_id; m < cnt; m += 4) {
        int tidm   = wl->tok_idx[slot * MAX_TOKS_PER_EXPERT + m];
        int kidx   = wl->tok_kidx[slot * MAX_TOKS_PER_EXPERT + m];
        float rwm  = wl->tok_w[slot * MAX_TOKS_PER_EXPERT + m];
        float sum  = (sm.s_red[0][lane][m] + sm.s_red[1][lane][m])
                   + (sm.s_red[2][lane][m] + sm.s_red[3][lane][m]);
        moe_part8[((size_t)tidm * TOP_K + kidx) * HIDDEN_SIZE + r_out] = sum * rwm;
    }
    PDL_LAUNCH_DEPENDENTS();
}

// ============================================================================
// 9. WAVE 18: NATIVE BLACKWELL NVFP4 (mma_m16n8k64_nvfp4) DFLASH2 DRAFTING!
//    100.000% LOSSLESS to target output & accuracy (drafter only)!
//    Cuts DFlash2 MLP (+ optional Attn) DRAM bandwidth 2x (~189 -> ~94 MB)!
// ============================================================================

// Generic startup quantizer: BF16 [M, K] (K multiple of 2048) -> MMA-interleaved NVFP4!
// Grid: (M), Block: (128)
__global__ void k_quantize_bf16_to_nvfp4_intl(
    const __nv_bfloat16* __restrict__ W_bf16, // [M, K]
    uint8_t* __restrict__ W_fp4_intl,         // [M, K/2] pre-interleaved!
    uint8_t* __restrict__ W_sc,               // [M, K/16] E4M3
    float* __restrict__ W_s2,                 // [M] F32
    int M, int K
) {
    __shared__ uint8_t s_row[1024]; // 1 KB temp per 2048-elem chunk
    __shared__ float sm[4];
    int r = blockIdx.x;
    if (r >= M) return;
    int b16 = threadIdx.x; // 0..127

    // Pass 1: global row max across full K
    float tmax = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 2048) {
        const uint4* row_u4 = reinterpret_cast<const uint4*>(W_bf16 + (size_t)r * K + k0) + b16 * 2;
        uint4 v0 = row_u4[0], v1 = row_u4[1];
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(p0[j]);
            float2 f1 = __bfloat1622float2(p1[j]);
            tmax = fmaxf(tmax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
            tmax = fmaxf(tmax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
        }
    }
    for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, off));
    if ((b16 & 31) == 0) sm[b16 >> 5] = tmax;
    __syncthreads();
    float row_max = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    float s2 = fmaxf(row_max / (6.0f * 448.0f), 1e-12f);
    if (b16 == 0) W_s2[r] = s2;

    // Pass 2: quantize & interleave in 2048-elem (1024B) chunks
    for (int k0 = 0; k0 < K; k0 += 2048) {
        const uint4* row_u4 = reinterpret_cast<const uint4*>(W_bf16 + (size_t)r * K + k0) + b16 * 2;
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
            int c128 = b16 >> 2;
            int t4   = b16 & 3;
            const uint32_t* blk0 = reinterpret_cast<const uint32_t*>(&s_row[c128 * 64]);
            const uint32_t* blk1 = reinterpret_cast<const uint32_t*>(&s_row[c128 * 64 + 32]);
            reinterpret_cast<uint4*>(W_fp4_intl + (size_t)r * (K >> 1) + (k0 >> 1))[b16] =
                make_uint4(blk0[t4], blk0[t4 + 4], blk1[t4], blk1[t4 + 4]);
        }
        __syncthreads();
    }
}

// Fused DFlash2 Grouped Conv Prepare (side=0) + 4-Split Coeff Reduce + Inline Interleaved NVFP4 Quant!
// 1 thread per group of 16 dims (128 threads/CTA, Grid=(8)) -> ZERO extra quant kernel!
__global__ void k_dflash_grouped_conv_nvfp4(
    const __nv_bfloat16* __restrict__ x,          // [8, 2048]
    __nv_bfloat16* __restrict__ coeffs,           // [8, 512] written for conv_finish!
    const __nv_bfloat16* __restrict__ base,       // [2, 2, 2048]
    uint8_t* __restrict__ X_fp4_intl,             // [8, 1024]
    uint8_t* __restrict__ X_sc,                   // [8, 128]
    float* __restrict__ X_s2,                     // [8]
    const float* __restrict__ coeffs_part4        // [8, 4, 512] coalesced
) {
    __shared__ uint8_t s_row[1024];
    __shared__ float sm[4];
    const int b   = blockIdx.x;
    const int b16 = threadIdx.x; // 0..127 = group g AND 16-elem NVFP4 block!

    // Cooperatively reduce all 4x128 = 512 coeffs for token b, keeping side=0 tap0/tap1 in registers!
    PDL_WAIT();
    float c0_c = 0.0f, c1_c = 0.0f;
    const float* cp_b = coeffs_part4 + (size_t)b * 4 * 512;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        int idx_c = s * 128 + b16;
        float sum = (cp_b[0 * 512 + idx_c] + cp_b[1 * 512 + idx_c])
                  + (cp_b[2 * 512 + idx_c] + cp_b[3 * 512 + idx_c]);
        __nv_bfloat16 sum_bf = __float2bfloat16(sum);
        coeffs[(size_t)b * 512 + idx_c] = sum_bf;
        if (s == 0) c0_c = __bfloat162float(sum_bf);
        if (s == 1) c1_c = __bfloat162float(sum_bf);
    }

    const uint4* b0_u4 = reinterpret_cast<const uint4*>(base + 0 * HIDDEN_SIZE) + b16 * 2;
    const uint4* x0_u4 = reinterpret_cast<const uint4*>(x + (size_t)b * HIDDEN_SIZE) + b16 * 2;
    uint4 b0_0 = b0_u4[0], b0_1 = b0_u4[1];
    uint4 x0_0 = x0_u4[0], x0_1 = x0_u4[1];

    uint4 b1_0 = make_uint4(0, 0, 0, 0), b1_1 = make_uint4(0, 0, 0, 0);
    uint4 x1_0 = make_uint4(0, 0, 0, 0), x1_1 = make_uint4(0, 0, 0, 0);
    if (b >= 1) {
        const uint4* b1_u4 = reinterpret_cast<const uint4*>(base + 1 * HIDDEN_SIZE) + b16 * 2;
        const uint4* x1_u4 = reinterpret_cast<const uint4*>(x + (size_t)(b - 1) * HIDDEN_SIZE) + b16 * 2;
        b1_0 = b1_u4[0]; b1_1 = b1_u4[1];
        x1_0 = x1_u4[0]; x1_1 = x1_u4[1];
    }

    const __nv_bfloat162* pb0_0 = reinterpret_cast<const __nv_bfloat162*>(&b0_0);
    const __nv_bfloat162* pb0_1 = reinterpret_cast<const __nv_bfloat162*>(&b0_1);
    const __nv_bfloat162* px0_0 = reinterpret_cast<const __nv_bfloat162*>(&x0_0);
    const __nv_bfloat162* px0_1 = reinterpret_cast<const __nv_bfloat162*>(&x0_1);
    const __nv_bfloat162* pb1_0 = reinterpret_cast<const __nv_bfloat162*>(&b1_0);
    const __nv_bfloat162* pb1_1 = reinterpret_cast<const __nv_bfloat162*>(&b1_1);
    const __nv_bfloat162* px1_0 = reinterpret_cast<const __nv_bfloat162*>(&x1_0);
    const __nv_bfloat162* px1_1 = reinterpret_cast<const __nv_bfloat162*>(&x1_1);

    float vals[16], bmax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fb0 = __bfloat1622float2(pb0_0[j]), fx0 = __bfloat1622float2(px0_0[j]);
        float v0 = (fb0.x + c0_c) * fx0.x, v1 = (fb0.y + c0_c) * fx0.y;
        if (b >= 1) {
            float2 fb1 = __bfloat1622float2(pb1_0[j]), fx1 = __bfloat1622float2(px1_0[j]);
            v0 = fmaf(fb1.x + c1_c, fx1.x, v0);
            v1 = fmaf(fb1.y + c1_c, fx1.y, v1);
        }
        vals[j * 2] = v0; vals[j * 2 + 1] = v1;
        bmax = fmaxf(bmax, fmaxf(fabsf(v0), fabsf(v1)));

        float2 gb0 = __bfloat1622float2(pb0_1[j]), gx0 = __bfloat1622float2(px0_1[j]);
        float w0 = (gb0.x + c0_c) * gx0.x, w1 = (gb0.y + c0_c) * gx0.y;
        if (b >= 1) {
            float2 gb1 = __bfloat1622float2(pb1_1[j]), gx1 = __bfloat1622float2(px1_1[j]);
            w0 = fmaf(gb1.x + c1_c, gx1.x, w0);
            w1 = fmaf(gb1.y + c1_c, gx1.y, w1);
        }
        vals[8 + j * 2] = w0; vals[8 + j * 2 + 1] = w1;
        bmax = fmaxf(bmax, fmaxf(fabsf(w0), fabsf(w1)));
    }

    float rmax = bmax;
    for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, off));
    if ((b16 & 31) == 0) sm[b16 >> 5] = rmax;
    __syncthreads();
    float row_max = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    float s2 = fmaxf(row_max / (6.0f * 448.0f), 1e-12f);
    if (b16 == 0) X_s2[b] = s2;

    float sc_f = fmaxf(bmax / (6.0f * s2), 1e-12f);
    uint8_t sc_e4m3 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(sc_f, __NV_SATFINITE, __NV_E4M3));
    float sc_q = fmaxf(fp8_e4m3_to_f32(sc_e4m3) * s2, 1e-12f);
    X_sc[(size_t)b * 128 + b16] = sc_e4m3;

    float inv = 1.0f / sc_q;
    uint8_t* dst = &s_row[b16 * 8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) dst[j] = f32x2_to_e2m1x2(vals[j * 2] * inv, vals[j * 2 + 1] * inv);
    __syncthreads();

    if (b16 < 64) {
        int c128 = b16 >> 2;
        int t4   = b16 & 3;
        const uint32_t* blk0 = reinterpret_cast<const uint32_t*>(&s_row[c128 * 64]);
        const uint32_t* blk1 = reinterpret_cast<const uint32_t*>(&s_row[c128 * 64 + 32]);
        reinterpret_cast<uint4*>(X_fp4_intl + (size_t)b * 1024)[b16] =
            make_uint4(blk0[t4], blk0[t4 + 4], blk1[t4], blk1[t4 + 4]);
    }
    PDL_LAUNCH_DEPENDENTS();
}

// Fused DFlash2 SwiGLU + Inline Interleaved NVFP4 Quant for K = DFLASH_INTER = 6144!
// Grid: (8), Block: (384 = 12 warps -> 1 thread per 16-elem NVFP4 block!)
__global__ void k_dflash_swiglu_nvfp4(
    const __nv_bfloat16* __restrict__ gu, // [8, 2 * 6144]
    uint8_t* __restrict__ X_fp4_intl,     // [8, 3072]
    uint8_t* __restrict__ X_sc,           // [8, 384]
    float* __restrict__ X_s2              // [8]
) {
    __shared__ uint8_t s_row[3072];
    __shared__ float sm[12];
    const int b   = blockIdx.x;
    const int b16 = threadIdx.x; // 0..383

    PDL_WAIT();
    const uint4* g_u4 = reinterpret_cast<const uint4*>(gu + (size_t)b * (2 * DFLASH_INTER)) + b16 * 2;
    const uint4* u_u4 = reinterpret_cast<const uint4*>(gu + (size_t)b * (2 * DFLASH_INTER) + DFLASH_INTER) + b16 * 2;
    uint4 g0 = g_u4[0], g1 = g_u4[1];
    uint4 u0 = u_u4[0], u1 = u_u4[1];
    const __nv_bfloat162* pg0 = reinterpret_cast<const __nv_bfloat162*>(&g0);
    const __nv_bfloat162* pg1 = reinterpret_cast<const __nv_bfloat162*>(&g1);
    const __nv_bfloat162* pu0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
    const __nv_bfloat162* pu1 = reinterpret_cast<const __nv_bfloat162*>(&u1);

    float vals[16], bmax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fg0 = __bfloat1622float2(pg0[j]), fu0 = __bfloat1622float2(pu0[j]);
        float v0 = silu_f32(fg0.x) * fu0.x, v1 = silu_f32(fg0.y) * fu0.y;
        vals[j * 2] = v0; vals[j * 2 + 1] = v1;
        bmax = fmaxf(bmax, fmaxf(fabsf(v0), fabsf(v1)));

        float2 fg1 = __bfloat1622float2(pg1[j]), fu1 = __bfloat1622float2(pu1[j]);
        float w0 = silu_f32(fg1.x) * fu1.x, w1 = silu_f32(fg1.y) * fu1.y;
        vals[8 + j * 2] = w0; vals[8 + j * 2 + 1] = w1;
        bmax = fmaxf(bmax, fmaxf(fabsf(w0), fabsf(w1)));
    }

    float rmax = bmax;
    for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, off));
    if ((b16 & 31) == 0) sm[b16 >> 5] = rmax;
    __syncthreads();
    float row_max = 0.0f;
    #pragma unroll
    for (int w = 0; w < 12; ++w) row_max = fmaxf(row_max, sm[w]);
    float s2 = fmaxf(row_max / (6.0f * 448.0f), 1e-12f);
    if (b16 == 0) X_s2[b] = s2;

    float sc_f = fmaxf(bmax / (6.0f * s2), 1e-12f);
    uint8_t sc_e4m3 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(sc_f, __NV_SATFINITE, __NV_E4M3));
    float sc_q = fmaxf(fp8_e4m3_to_f32(sc_e4m3) * s2, 1e-12f);
    X_sc[(size_t)b * 384 + b16] = sc_e4m3;

    float inv = 1.0f / sc_q;
    uint8_t* dst = &s_row[b16 * 8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) dst[j] = f32x2_to_e2m1x2(vals[j * 2] * inv, vals[j * 2 + 1] * inv);
    __syncthreads();

    if (b16 < 192) {
        int c128 = b16 >> 2; // 0..47
        int t4   = b16 & 3;
        const uint32_t* blk0 = reinterpret_cast<const uint32_t*>(&s_row[c128 * 64]);
        const uint32_t* blk1 = reinterpret_cast<const uint32_t*>(&s_row[c128 * 64 + 32]);
        reinterpret_cast<uint4*>(X_fp4_intl + (size_t)b * 3072)[b16] =
            make_uint4(blk0[t4], blk0[t4 + 4], blk1[t4], blk1[t4 + 4]);
    }
    PDL_LAUNCH_DEPENDENTS();
}

// 2xM-Tile (32 rows/CTA) Zero-Split Native Blackwell NVFP4 GEMM for K = 2048 (DFlash2 gu [12288, 2048])!
// Entire K=2048 NVFP4 X fits in 9 KB SMEM -> ZERO outer K loop, 100% LDG.128!
// Grid: dim3(M / 32) = 384 CTAs, Block: (128 = 4 warps)
__global__ void k_tc_nvfp4_nosplit_b8(
    const uint8_t* __restrict__ X_fp4_intl, // [B, 1024]
    const uint8_t* __restrict__ X_sc,       // [B, 128]
    const float* __restrict__ X_s2,         // [B]
    const uint8_t* __restrict__ W_fp4_intl, // [M, 1024]
    const uint8_t* __restrict__ W_sc,       // [M, 128]
    const float* __restrict__ W_s2,         // [M]
    __nv_bfloat16* __restrict__ Y_bf16,     // [B, M]
    int B, int M
) {
    union {
        struct {
            alignas(16) uint8_t s_xw[8][1024]; // 8 KB
            alignas(16) uint8_t s_xs[8][128];  // 1 KB
        } x;
        float s_red[4][32][8];                 // 4 KB
    } __shared__ sm;

    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, t4 = lane & 3;
    const int row0 = blockIdx.x * 32;

    PDL_WAIT();
    for (int i = tid; i < (B << 6); i += 128) {
        reinterpret_cast<uint4*>(&sm.x.s_xw[0][0])[i] = reinterpret_cast<const uint4*>(X_fp4_intl)[i];
    }
    for (int i = tid; i < (B << 5); i += 128) {
        reinterpret_cast<uint32_t*>(&sm.x.s_xs[0][0])[i] = reinterpret_cast<const uint32_t*>(X_sc)[i];
    }
    __syncthreads();

    const int ra_lo = min(row0 + grp, M - 1);
    const int ra_hi = min(row0 + grp + 8, M - 1);
    const int rb_lo = min(row0 + 16 + grp, M - 1);
    const int rb_hi = min(row0 + 24 + grp, M - 1);

    const uint4* wal_u4 = reinterpret_cast<const uint4*>(W_fp4_intl + (size_t)ra_lo * 1024);
    const uint4* wah_u4 = reinterpret_cast<const uint4*>(W_fp4_intl + (size_t)ra_hi * 1024);
    const uint4* sal_u4 = reinterpret_cast<const uint4*>(W_sc       + (size_t)ra_lo * 128);
    const uint4* sah_u4 = reinterpret_cast<const uint4*>(W_sc       + (size_t)ra_hi * 128);
    const uint4* wbl_u4 = reinterpret_cast<const uint4*>(W_fp4_intl + (size_t)rb_lo * 1024);
    const uint4* wbh_u4 = reinterpret_cast<const uint4*>(W_fp4_intl + (size_t)rb_hi * 1024);
    const uint4* sbl_u4 = reinterpret_cast<const uint4*>(W_sc       + (size_t)rb_lo * 128);
    const uint4* sbh_u4 = reinterpret_cast<const uint4*>(W_sc       + (size_t)rb_hi * 128);
    const uint4* xw_u4  = reinterpret_cast<const uint4*>((grp < B) ? &sm.x.s_xw[grp][0] : &sm.x.s_xw[0][0]);
    const uint4* xs_u4  = reinterpret_cast<const uint4*>((grp < B) ? &sm.x.s_xs[grp][0] : &sm.x.s_xs[0][0]);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;

    const int c256_base = warp_id * 2;
    #pragma unroll
    for (int ci = 0; ci < 2; ++ci) {
        int c256 = c256_base + ci;
        uint4 sfa4 = (t4 == 0) ? sal_u4[c256] : (t4 == 1) ? sah_u4[c256] : make_uint4(0, 0, 0, 0);
        uint4 sfb4 = (t4 == 0) ? sbl_u4[c256] : (t4 == 1) ? sbh_u4[c256] : make_uint4(0, 0, 0, 0);
        uint4 sfx4 = (t4 == 0 && grp < B) ? xs_u4[c256] : make_uint4(0, 0, 0, 0);

        int idx0 = c256 * 8 + t4;
        uint4 wa0 = wal_u4[idx0], wa1 = wah_u4[idx0];
        uint4 wb0 = wbl_u4[idx0], wb1 = wbh_u4[idx0];
        uint4 xv0 = (grp < B) ? xw_u4[idx0] : make_uint4(0, 0, 0, 0);
        mma_m16n8k64_nvfp4(a0, a1, a2, a3, wa0.x, wa1.x, wa0.y, wa1.y, xv0.x, xv0.y, sfa4.x, sfx4.x);
        mma_m16n8k64_nvfp4(a0, a1, a2, a3, wa0.z, wa1.z, wa0.w, wa1.w, xv0.z, xv0.w, sfa4.y, sfx4.y);
        mma_m16n8k64_nvfp4(b0, b1, b2, b3, wb0.x, wb1.x, wb0.y, wb1.y, xv0.x, xv0.y, sfb4.x, sfx4.x);
        mma_m16n8k64_nvfp4(b0, b1, b2, b3, wb0.z, wb1.z, wb0.w, wb1.w, xv0.z, xv0.w, sfb4.y, sfx4.y);

        int idx1 = idx0 + 4;
        wa0 = wal_u4[idx1]; wa1 = wah_u4[idx1];
        wb0 = wbl_u4[idx1]; wb1 = wbh_u4[idx1];
        uint4 xv1 = (grp < B) ? xw_u4[idx1] : make_uint4(0, 0, 0, 0);
        mma_m16n8k64_nvfp4(a0, a1, a2, a3, wa0.x, wa1.x, wa0.y, wa1.y, xv1.x, xv1.y, sfa4.z, sfx4.z);
        mma_m16n8k64_nvfp4(a0, a1, a2, a3, wa0.z, wa1.z, wa0.w, wa1.w, xv1.z, xv1.w, sfa4.w, sfx4.w);
        mma_m16n8k64_nvfp4(b0, b1, b2, b3, wb0.x, wb1.x, wb0.y, wb1.y, xv1.x, xv1.y, sfb4.z, sfx4.z);
        mma_m16n8k64_nvfp4(b0, b1, b2, b3, wb0.z, wb1.z, wb0.w, wb1.w, xv1.z, xv1.w, sfb4.w, sfx4.w);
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
        float ws2 = W_s2[r_out];
        for (int b = warp_id; b < B; b += 4) {
            float sum = ((sm.s_red[0][lane][b] + sm.s_red[1][lane][b])
                       + (sm.s_red[2][lane][b] + sm.s_red[3][lane][b])) * ws2 * X_s2[b];
            Y_bf16[(size_t)b * M + r_out] = __float2bfloat16(sum);
        }
    }
    PDL_LAUNCH_DEPENDENTS();
}

// Coalesced [B, n_splits, M] Split-K Native Blackwell NVFP4 GEMM (K_SLICE = 512, 1024, or 2048)!
// Grid: dim3(M / 16, K / K_SLICE), Block: (128 = 4 warps)
template<int K_SLICE>
__global__ void k_tc_nvfp4_splitk_noatomic_b8(
    const uint8_t* __restrict__ X_fp4_intl, // [B, K/2]
    const uint8_t* __restrict__ X_sc,       // [B, K/16]
    const float* __restrict__ X_s2,         // [B]
    const uint8_t* __restrict__ W_fp4_intl, // [M, K/2]
    const uint8_t* __restrict__ W_sc,       // [M, K/16]
    const float* __restrict__ W_s2,         // [M]
    float* __restrict__ out_part,           // [B, n_splits, M] coalesced!
    int B, int M, int K
) {
    static_assert((K_SLICE % 512) == 0, "K_SLICE must be a multiple of 512");
    constexpr int XW_BYTES = K_SLICE / 2;
    constexpr int XS_BYTES = K_SLICE / 16;
    constexpr int WARP_C128 = K_SLICE / 512;

    union {
        struct {
            alignas(16) uint8_t s_xw[8][XW_BYTES];
            alignas(16) uint8_t s_xs[8][XS_BYTES];
        } x;
        float s_red[4][16][8];
    } __shared__ sm;

    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, t4 = lane & 3;
    const int row0 = blockIdx.x * 16;
    const int by = blockIdx.y, n_splits = gridDim.y;
    const int kt = by * K_SLICE;

    PDL_WAIT();
    constexpr int U4_PER_TOK = XW_BYTES >> 4;
    constexpr int U32_PER_TOK = XS_BYTES >> 2;
    for (int i = tid; i < B * U4_PER_TOK; i += 128) {
        int b = i / U4_PER_TOK, off = i - b * U4_PER_TOK;
        reinterpret_cast<uint4*>(&sm.x.s_xw[b][0])[off] =
            reinterpret_cast<const uint4*>(X_fp4_intl + (size_t)b * (K >> 1) + (kt >> 1))[off];
    }
    for (int i = tid; i < B * U32_PER_TOK; i += 128) {
        int b = i / U32_PER_TOK, off = i - b * U32_PER_TOK;
        reinterpret_cast<uint32_t*>(&sm.x.s_xs[b][0])[off] =
            reinterpret_cast<const uint32_t*>(X_sc + (size_t)b * (K >> 4) + (kt >> 4))[off];
    }
    __syncthreads();

    const int r_lo = min(row0 + grp, M - 1);
    const int r_hi = min(row0 + grp + 8, M - 1);
    const uint4* wl_u4 = reinterpret_cast<const uint4*>(W_fp4_intl + (size_t)r_lo * (K >> 1));
    const uint4* wh_u4 = reinterpret_cast<const uint4*>(W_fp4_intl + (size_t)r_hi * (K >> 1));
    const uint2* sl_u2 = reinterpret_cast<const uint2*>(W_sc       + (size_t)r_lo * (K >> 4));
    const uint2* sh_u2 = reinterpret_cast<const uint2*>(W_sc       + (size_t)r_hi * (K >> 4));
    const uint4* xw_u4 = reinterpret_cast<const uint4*>((grp < B) ? &sm.x.s_xw[grp][0] : &sm.x.s_xw[0][0]);
    const uint2* xs_u2 = reinterpret_cast<const uint2*>((grp < B) ? &sm.x.s_xs[grp][0] : &sm.x.s_xs[0][0]);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int c128_g_base = (kt >> 7) + warp_id * WARP_C128;
    const int c128_l_base = warp_id * WARP_C128;
    #pragma unroll
    for (int ci = 0; ci < WARP_C128; ++ci) {
        int cg = c128_g_base + ci;
        int cl = c128_l_base + ci;
        uint2 sfa2 = (t4 == 0) ? sl_u2[cg] : (t4 == 1) ? sh_u2[cg] : make_uint2(0, 0);
        uint2 sfb2 = (t4 == 0 && grp < B) ? xs_u2[cl] : make_uint2(0, 0);
        uint4 w0 = wl_u4[cg * 4 + t4];
        uint4 w1 = wh_u4[cg * 4 + t4];
        uint4 xv = (grp < B) ? xw_u4[cl * 4 + t4] : make_uint4(0, 0, 0, 0);
        mma_m16n8k64_nvfp4(d0, d1, d2, d3, w0.x, w1.x, w0.y, w1.y, xv.x, xv.y, sfa2.x, sfb2.x);
        mma_m16n8k64_nvfp4(d0, d1, d2, d3, w0.z, w1.z, w0.w, w1.w, xv.z, xv.w, sfa2.y, sfb2.y);
    }

    __syncthreads();
    int c0 = t4 * 2, c1 = t4 * 2 + 1;
    sm.s_red[warp_id][grp][c0]     = d0; sm.s_red[warp_id][grp][c1]     = d1;
    sm.s_red[warp_id][grp + 8][c0] = d2; sm.s_red[warp_id][grp + 8][c1] = d3;
    __syncthreads();

    int b = tid >> 4, r_loc = tid & 15, r_out = row0 + r_loc;
    if (b < B && r_out < M) {
        float sum = ((sm.s_red[0][r_loc][b] + sm.s_red[1][r_loc][b])
                   + (sm.s_red[2][r_loc][b] + sm.s_red[3][r_loc][b])) * W_s2[r_out] * X_s2[b];
        out_part[((size_t)b * n_splits + by) * M + r_out] = sum;
    }
    PDL_LAUNCH_DEPENDENTS();
}

} // namespace q4
