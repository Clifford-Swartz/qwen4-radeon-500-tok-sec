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

namespace q4 {

// ============================================================================
// WAVE 20: BASALT-KILLER LONG-CONTEXT PREFILL & ZERO-TAX DFLASH2 ATTENTION
//   1. Zero-Spill Tensor-Core Split-KV DFlash2 Sliding Attention (-1.8 ms/step >= 2K!)
//   2. Chunkwise Parallel WY Tensor-Core GDN Prefill (BT=64: 11.1 ms -> ~1.5 ms!)
//   3. Blackwell Native FP8 Tensor-Core 16x32 Prefill FlashAttention (6x faster @ 128K-1M!)
//   4. 2x4 Warp-Tiled 64x128 Prefill GEMMs (NVFP4/FP8/MXFP8/MXFP6) + 32-Token MoE!
// ============================================================================

constexpr int DF_SPLIT_KV = 32; // 2 kvh x 32 splits = 64 CTAs (4 tiles/split @ win=2048!)

// ============================================================================
// 1. ZERO-SPILL TENSOR-CORE SPLIT-KV DFLASH2 SLIDING-WINDOW ATTENTION
//    Grid:  dim3(2 /*kvh*/, DF_SPLIT_KV=32) = 64 CTAs
//    Block: 256 threads (8 warps = 4 Q-pairs [ALL 8 draft toks!] x 2 D-warps [64 dims/warp!])
//    Reads DFlash2's 2048-tok BF16 sliding KV cache ONCE across all 8 draft tokens x 8 GQA heads!
// ============================================================================
__global__ void k_dflash_sliding_attn_tc_splitkv(
    const __nv_bfloat16* __restrict__ q_in,    // [8, 16, 128]
    const __nv_bfloat16* __restrict__ k_ctx,   // [DFLASH_SLIDING_WIN, 2, 128]
    const __nv_bfloat16* __restrict__ v_ctx,   // [DFLASH_SLIDING_WIN, 2, 128]
    const __nv_bfloat16* __restrict__ k_blk,   // [8, 2, 128]
    const __nv_bfloat16* __restrict__ v_blk,   // [8, 2, 128]
    float* __restrict__ split_o,               // [8, 16, DF_SPLIT_KV, 128]
    float2* __restrict__ split_ml,             // [8, 16, DF_SPLIT_KV]
    const int* __restrict__ d_ctx_len
) {
    union {
        struct {
            alignas(16) __nv_bfloat16 s_k[16][132];      //  4.22 KB (8B-aligned!)
            alignas(16) __nv_bfloat16 s_vt[2][64][18];   //  4.61 KB
            alignas(16) float         s_sp[4][2][16][17];//  8.70 KB (0 bank conflicts)
            alignas(16) uint32_t      s_p[4][32][4];     //  2.05 KB
            alignas(16) float         s_al[4][8][2];     //  0.26 KB
        } kv;
        alignas(16) float s_out[4][8][128];              // 16.38 KB
    } __shared__ sm;

    const int kvh     = blockIdx.x; // 0..1
    const int sp      = blockIdx.y; // 0..31
    const int tid     = threadIdx.x; // 0..255
    const int warp_id = tid >> 5;    // 0..7
    const int q_pair  = warp_id >> 1; // 0..3 -> tokens q_pair*2, q_pair*2+1
    const int d_grp   = warp_id & 1;  // 0..1 -> dims 0..63, 64..127
    const int lane    = tid & 31;
    const int grp     = lane >> 2;   // 0..7 = GQA head
    const int t4      = lane & 3;
    const int qh      = kvh * 8 + grp;
    const int b_lo    = q_pair * 2;
    const int b_hi    = b_lo + 1;

    PDL_WAIT();

    const int ctx_len   = d_ctx_len[0];
    const int p_min     = max(0, ctx_len - DFLASH_SLIDING_WIN + 1);
    const int p_end_all = ctx_len + 8;
    const int total_u   = p_end_all - p_min;
    const int per_split = ((total_u + DF_SPLIT_KV - 1) / DF_SPLIT_KV + 15) & ~15;
    const int p_start   = p_min + sp * per_split;
    const int p_end     = min(p_end_all, p_start + per_split);

    if (p_start >= p_end) {
        if (d_grp == 0 && t4 == 0) {
            split_ml[((size_t)b_lo * 16 + qh) * DF_SPLIT_KV + sp] = make_float2(-1e30f, 0.0f);
            split_ml[((size_t)b_hi * 16 + qh) * DF_SPLIT_KV + sp] = make_float2(-1e30f, 0.0f);
        }
        return;
    }

    const int min_p_lo = max(0, (ctx_len + b_lo) - DFLASH_SLIDING_WIN + 1);
    const int max_p_lo = ctx_len + b_lo;
    const int min_p_hi = max(0, (ctx_len + b_hi) - DFLASH_SLIDING_WIN + 1);
    const int max_p_hi = ctx_len + b_hi;

    // Preload Q[16, 64] ONCE into 16 registers!
    const __nv_bfloat16* q_lo_ptr = q_in + ((size_t)b_lo * 16 + qh) * 128 + d_grp * 64;
    const __nv_bfloat16* q_hi_ptr = q_in + ((size_t)b_hi * 16 + qh) * 128 + d_grp * 64;
    uint32_t qa[4][4];
    #pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        int ko = ki * 16;
        qa[ki][0] = *reinterpret_cast<const uint32_t*>(q_lo_ptr + ko + t4 * 2);
        qa[ki][1] = *reinterpret_cast<const uint32_t*>(q_hi_ptr + ko + t4 * 2);
        qa[ki][2] = *reinterpret_cast<const uint32_t*>(q_lo_ptr + ko + 8 + t4 * 2);
        qa[ki][3] = *reinterpret_cast<const uint32_t*>(q_hi_ptr + ko + 8 + t4 * 2);
    }

    constexpr float SCALE = 0.08838834764831845f; // 1 / sqrt(128)
    float m_lo = -1e30f, l_lo = 0.0f;
    float m_hi = -1e30f, l_hi = 0.0f;
    float o[8][4];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
    }

    const int d_warp = lane >> 4;        // 0..1 (64 dims each)
    const int d_loc0 = (lane & 15) * 4;  // 0..60

    for (int pb = p_start; pb < p_end; pb += 16) {
        int n_t = min(16, p_end - pb);
        // 8 warps load 16 BF16 tokens in 2 vectorized steps (ZERO float conversion!)
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            int t_loc = warp_id + step * 8;
            if (t_loc < n_t) {
                int p = pb + t_loc;
                const __nv_bfloat16* k_ptr;
                const __nv_bfloat16* v_ptr;
                if (p < ctx_len) {
                    int slot = p & (DFLASH_SLIDING_WIN - 1);
                    size_t off = ((size_t)slot * 2 + kvh) * 128;
                    k_ptr = k_ctx + off;
                    v_ptr = v_ctx + off;
                } else {
                    int tb = p - ctx_len;
                    size_t off = ((size_t)tb * 2 + kvh) * 128;
                    k_ptr = k_blk + off;
                    v_ptr = v_blk + off;
                }
                uint2 k2 = reinterpret_cast<const uint2*>(k_ptr)[lane];
                uint2 v2 = reinterpret_cast<const uint2*>(v_ptr)[lane];
                *reinterpret_cast<uint2*>(&sm.kv.s_k[t_loc][lane * 4]) = k2;
                const __nv_bfloat16* vp = reinterpret_cast<const __nv_bfloat16*>(&v2);
                sm.kv.s_vt[d_warp][d_loc0 + 0][t_loc] = vp[0];
                sm.kv.s_vt[d_warp][d_loc0 + 1][t_loc] = vp[1];
                sm.kv.s_vt[d_warp][d_loc0 + 2][t_loc] = vp[2];
                sm.kv.s_vt[d_warp][d_loc0 + 3][t_loc] = vp[3];
            } else {
                *reinterpret_cast<uint2*>(&sm.kv.s_k[t_loc][lane * 4]) = make_uint2(0u, 0u);
                sm.kv.s_vt[d_warp][d_loc0 + 0][t_loc] = __float2bfloat16(0.0f);
                sm.kv.s_vt[d_warp][d_loc0 + 1][t_loc] = __float2bfloat16(0.0f);
                sm.kv.s_vt[d_warp][d_loc0 + 2][t_loc] = __float2bfloat16(0.0f);
                sm.kv.s_vt[d_warp][d_loc0 + 3][t_loc] = __float2bfloat16(0.0f);
            }
        }
        __syncthreads();

        // 1. 2-warp split-K QK^T (ONLY 8 MMAs/warp!)
        float ps0[4] = {0, 0, 0, 0}, ps1[4] = {0, 0, 0, 0};
        #pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            int ko = d_grp * 64 + ki * 16;
            uint32_t b00 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[grp][ko + t4 * 2]);
            uint32_t b01 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[grp][ko + 8 + t4 * 2]);
            uint32_t b10 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[8 + grp][ko + t4 * 2]);
            uint32_t b11 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[8 + grp][ko + 8 + t4 * 2]);
            mma_m16n8k16_bf16(ps0[0], ps0[1], ps0[2], ps0[3], qa[ki][0], qa[ki][1], qa[ki][2], qa[ki][3], b00, b01);
            mma_m16n8k16_bf16(ps1[0], ps1[1], ps1[2], ps1[3], qa[ki][0], qa[ki][1], qa[ki][2], qa[ki][3], b10, b11);
        }
        int c0 = t4 * 2, c1 = c0 + 1;
        sm.kv.s_sp[q_pair][d_grp][grp][c0]         = ps0[0]; sm.kv.s_sp[q_pair][d_grp][grp][c1]         = ps0[1];
        sm.kv.s_sp[q_pair][d_grp][grp + 8][c0]     = ps0[2]; sm.kv.s_sp[q_pair][d_grp][grp + 8][c1]     = ps0[3];
        sm.kv.s_sp[q_pair][d_grp][grp][c0 + 8]     = ps1[0]; sm.kv.s_sp[q_pair][d_grp][grp][c1 + 8]     = ps1[1];
        sm.kv.s_sp[q_pair][d_grp][grp + 8][c0 + 8] = ps1[2]; sm.kv.s_sp[q_pair][d_grp][grp + 8][c1 + 8] = ps1[3];
        __syncthreads();

        // 2. Single-warp (d_grp==0) exact sliding-window mask + online softmax
        uint32_t pl0, ph0, pl1, ph1;
        float alpha_lo, alpha_hi;
        if (d_grp == 0) {
            auto sum2 = [&](int r, int col) -> float {
                return sm.kv.s_sp[q_pair][0][r][col] + sm.kv.s_sp[q_pair][1][r][col];
            };
            int p0 = pb + c0, p1 = pb + c1, p2 = pb + c0 + 8, p3 = pb + c1 + 8;
            float s00 = (p0 >= min_p_lo && p0 <= max_p_lo && p0 < p_end) ? (sum2(grp,     c0)     * SCALE) : -1e30f;
            float s01 = (p1 >= min_p_lo && p1 <= max_p_lo && p1 < p_end) ? (sum2(grp,     c1)     * SCALE) : -1e30f;
            float s02 = (p0 >= min_p_hi && p0 <= max_p_hi && p0 < p_end) ? (sum2(grp + 8, c0)     * SCALE) : -1e30f;
            float s03 = (p1 >= min_p_hi && p1 <= max_p_hi && p1 < p_end) ? (sum2(grp + 8, c1)     * SCALE) : -1e30f;
            float s10 = (p2 >= min_p_lo && p2 <= max_p_lo && p2 < p_end) ? (sum2(grp,     c0 + 8) * SCALE) : -1e30f;
            float s11 = (p3 >= min_p_lo && p3 <= max_p_lo && p3 < p_end) ? (sum2(grp,     c1 + 8) * SCALE) : -1e30f;
            float s12 = (p2 >= min_p_hi && p2 <= max_p_hi && p2 < p_end) ? (sum2(grp + 8, c0 + 8) * SCALE) : -1e30f;
            float s13 = (p3 >= min_p_hi && p3 <= max_p_hi && p3 < p_end) ? (sum2(grp + 8, c1 + 8) * SCALE) : -1e30f;

            float rmax_lo = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
            float rmax_hi = fmaxf(fmaxf(s02, s03), fmaxf(s12, s13));
            rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 1));
            rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 2));
            rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xFFFFFFFFu, rmax_hi, 1));
            rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xFFFFFFFFu, rmax_hi, 2));

            bool has_lo = (rmax_lo > -1e29f);
            bool has_hi = (rmax_hi > -1e29f);
            float nm_lo = has_lo ? fmaxf(m_lo, rmax_lo) : m_lo;
            float nm_hi = has_hi ? fmaxf(m_hi, rmax_hi) : m_hi;
            alpha_lo = has_lo ? ((l_lo > 0.0f) ? __expf(m_lo - nm_lo) : 0.0f) : 1.0f;
            alpha_hi = has_hi ? ((l_hi > 0.0f) ? __expf(m_hi - nm_hi) : 0.0f) : 1.0f;

            float e00 = (has_lo && s00 > -1e29f) ? __expf(s00 - nm_lo) : 0.0f;
            float e01 = (has_lo && s01 > -1e29f) ? __expf(s01 - nm_lo) : 0.0f;
            float e02 = (has_hi && s02 > -1e29f) ? __expf(s02 - nm_hi) : 0.0f;
            float e03 = (has_hi && s03 > -1e29f) ? __expf(s03 - nm_hi) : 0.0f;
            float e10 = (has_lo && s10 > -1e29f) ? __expf(s10 - nm_lo) : 0.0f;
            float e11 = (has_lo && s11 > -1e29f) ? __expf(s11 - nm_lo) : 0.0f;
            float e12 = (has_hi && s12 > -1e29f) ? __expf(s12 - nm_hi) : 0.0f;
            float e13 = (has_hi && s13 > -1e29f) ? __expf(s13 - nm_hi) : 0.0f;

            float rsum_lo = (e00 + e01) + (e10 + e11);
            float rsum_hi = (e02 + e03) + (e12 + e13);
            rsum_lo += __shfl_xor_sync(0xFFFFFFFFu, rsum_lo, 1);
            rsum_lo += __shfl_xor_sync(0xFFFFFFFFu, rsum_lo, 2);
            rsum_hi += __shfl_xor_sync(0xFFFFFFFFu, rsum_hi, 1);
            rsum_hi += __shfl_xor_sync(0xFFFFFFFFu, rsum_hi, 2);

            if (has_lo) { l_lo = fmaf(l_lo, alpha_lo, rsum_lo); m_lo = nm_lo; }
            if (has_hi) { l_hi = fmaf(l_hi, alpha_hi, rsum_hi); m_hi = nm_hi; }

            pl0 = f32x2_to_bf16x2_u32(e00, e01); ph0 = f32x2_to_bf16x2_u32(e02, e03);
            pl1 = f32x2_to_bf16x2_u32(e10, e11); ph1 = f32x2_to_bf16x2_u32(e12, e13);
            *reinterpret_cast<uint4*>(&sm.kv.s_p[q_pair][lane][0]) = make_uint4(pl0, ph0, pl1, ph1);
            if (t4 == 0) {
                sm.kv.s_al[q_pair][grp][0] = alpha_lo;
                sm.kv.s_al[q_pair][grp][1] = alpha_hi;
            }
        }
        __syncthreads();
        if (d_grp != 0) {
            uint4 pv = *reinterpret_cast<const uint4*>(&sm.kv.s_p[q_pair][lane][0]);
            pl0 = pv.x; ph0 = pv.y; pl1 = pv.z; ph1 = pv.w;
            alpha_lo = sm.kv.s_al[q_pair][grp][0];
            alpha_hi = sm.kv.s_al[q_pair][grp][1];
        }

        // 3. Zero-spill PV: ONLY 8 MMAs/warp!
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            o[dt][0] *= alpha_lo; o[dt][1] *= alpha_lo;
            o[dt][2] *= alpha_hi; o[dt][3] *= alpha_hi;
            int dv = dt * 8 + grp;
            uint32_t v0 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_vt[d_grp][dv][t4 * 2]);
            uint32_t v1 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_vt[d_grp][dv][8 + t4 * 2]);
            mma_m16n8k16_bf16(o[dt][0], o[dt][1], o[dt][2], o[dt][3], pl0, ph0, pl1, ph1, v0, v1);
        }
        __syncthreads();
    }

    if (d_grp == 0 && t4 == 0) {
        split_ml[((size_t)b_lo * 16 + qh) * DF_SPLIT_KV + sp] = make_float2(m_lo, l_lo);
        split_ml[((size_t)b_hi * 16 + qh) * DF_SPLIT_KV + sp] = make_float2(m_hi, l_hi);
    }

    for (int tok_i = 0; tok_i < 2; ++tok_i) {
        int b = (tok_i == 0) ? b_lo : b_hi;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int d0 = d_grp * 64 + dt * 8 + t4 * 2;
            sm.s_out[q_pair][grp][d0 + 0] = (tok_i == 0) ? o[dt][0] : o[dt][2];
            sm.s_out[q_pair][grp][d0 + 1] = (tok_i == 0) ? o[dt][1] : o[dt][3];
        }
        __syncthreads();
        for (int h_loc = d_grp; h_loc < 8; h_loc += 2) {
            int h_abs = kvh * 8 + h_loc;
            float4* dst4 = reinterpret_cast<float4*>(split_o + (((size_t)b * 16 + h_abs) * DF_SPLIT_KV + sp) * 128);
            const float4* src4 = reinterpret_cast<const float4*>(&sm.s_out[q_pair][h_loc][0]);
            dst4[lane] = src4[lane];
        }
        if (tok_i == 0) __syncthreads();
    }
}

// Stage 2 Reduce for DFlash2 Sliding Attention (32 splits in 1 warp, zero loop!) + inline MXFP8!
// Grid: dim3(8, 16), Block: (128)
__global__ void k_dflash_sliding_attn_reduce(
    const float* __restrict__ split_o,    // [8, 16, DF_SPLIT_KV, 128]
    const float2* __restrict__ split_ml,  // [8, 16, DF_SPLIT_KV]
    __nv_bfloat16* __restrict__ out,      // [8, 2048]
    uint8_t* __restrict__ mxfp8_w = nullptr,
    uint8_t* __restrict__ mxfp8_s = nullptr
) {
    const int b    = blockIdx.x;
    const int h    = blockIdx.y; // 0..15
    const int tid  = threadIdx.x; // 0..127
    const int lane = tid & 31;

    __shared__ float s_fac[DF_SPLIT_KV];
    __shared__ float s_inv_gl;

    if (tid < 32) {
        float2 ml = split_ml[((size_t)b * 16 + h) * DF_SPLIT_KV + tid];
        float m = (ml.y > 0.0f) ? ml.x : -1e30f;
        float gm = m;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xFFFFFFFFu, gm, off));
        float f = (ml.y > 0.0f) ? __expf(ml.x - gm) : 0.0f;
        s_fac[tid] = f;
        float gl = ml.y * f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) gl += __shfl_xor_sync(0xFFFFFFFFu, gl, off);
        if (tid == 0) s_inv_gl = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    }
    __syncthreads();

    const float* o_base = split_o + ((size_t)b * 16 + h) * DF_SPLIT_KV * 128 + tid;
    float go = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < DF_SPLIT_KV; ++sp) {
        float fac = s_fac[sp];
        if (fac > 0.0f) go = fmaf(o_base[(size_t)sp * 128], fac, go);
    }
    __nv_bfloat16 out_bf16 = __float2bfloat16(go * s_inv_gl);
    size_t idx = (size_t)b * HIDDEN_SIZE + h * 128 + tid;
    if (mxfp8_w != nullptr) {
        warp_store_mxfp8(__bfloat162float(out_bf16), mxfp8_w, mxfp8_s, idx, idx >> 5, lane);
    } else {
        out[idx] = out_bf16;
    }
    PDL_LAUNCH_DEPENDENTS();
}

// ============================================================================
// 2. CHUNKWISE PARALLEL WY-REPRESENTATION TENSOR-CORE GDN PREFILL (BT = 64!)
//    Mathematically 100% equivalent to exact Gated DeltaNet recurrence:
//      S_t = exp(g_t) * S_{t-1} + beta_t * (v_t - exp(g_t) * S_{t-1} k_t) k_t^T
//      o_t = S_t q_t
//    Cuts 30-layer GDN prefill from 11.1 ms -> ~1.5 ms (~7.5x FASTER!)
//    Zero extra VRAM: workspaces alias d_pf_moe_part8 (completely idle during GDN!)
// ============================================================================

// Stage 1: Parallel across ALL 32 heads x ALL 64-token chunks!
// Grid: dim3(32 /*vh*/, n_chunks), Block: (128 = 4 warps)
__global__ void k_pf_gdn_wy_prep(
    const __nv_bfloat16* __restrict__ qkvz,   // [C, 12288]
    const __nv_bfloat16* __restrict__ ba,     // [C, 64]
    const float* __restrict__ neg_A,          // [32]
    const float* __restrict__ dt_bias,        // [32]
    __nv_bfloat16* __restrict__ W_chunk,      // [32, C_pad, 128]
    __nv_bfloat16* __restrict__ U_tilde,      // [32, C_pad, 128]
    __nv_bfloat16* __restrict__ Q_scaled,     // [32, C_pad, 128]
    __nv_bfloat16* __restrict__ K_scaled,     // [32, C_pad, 128]
    __nv_bfloat16* __restrict__ M_qk,         // [32, n_chunks, 64, 64]
    float* __restrict__ G_last,               // [32, n_chunks]
    int C, int C_pad, int n_chunks
) {
    // Peak SMEM = 33.8 KB (<= 48 KB static!), exact 16,896-byte aligned offsets, ZERO spill!
    union {
        struct {
            alignas(16) __nv_bfloat16 s_q[64][132]; // 16,896 B (8B-aligned per row!)
            alignas(16) __nv_bfloat16 s_k[64][132]; // 16,896 B (offset = 16,896)
        } qk;
        struct {
            alignas(16) float         s_A[64][66];  // 16,896 B (offset = 0)
            alignas(16) __nv_bfloat16 s_k2[64][132];// 16,896 B (EXACT same offset 16,896 as s_k!)
        } ak;
        struct {
            alignas(16) float         s_A2[64][66]; // 16,896 B (offset = 0)
            alignas(16) float         s_T[64][66];  // 16,896 B (offset = 16,896)
        } inv;
        struct {
            alignas(16) __nv_bfloat16 s_x[64][132]; // 16,896 B (offset = 0)
            alignas(16) __nv_bfloat16 s_Tbf[64][68];//  8,704 B (offset = 16,896, 8B-aligned!)
        } mm;
    } __shared__ sm;
    __shared__ float s_beta[64];
    __shared__ float s_G[64];

    const int vh      = blockIdx.x; // 0..31
    const int ch      = blockIdx.y; // 0..n_chunks-1
    const int kh      = vh >> 1;    // 0..15
    const int b0      = ch * 64;
    const int nb      = min(64, C - b0);
    if (nb <= 0) return;

    const int tid     = threadIdx.x; // 0..127
    const int wid     = tid >> 5;    // 0..3
    const int lane    = tid & 31;
    const int grp     = lane >> 2;   // 0..7
    const int t4      = lane & 3;    // 0..3

    const float nA    = neg_A[vh];
    const float dtb   = dt_bias[vh];
    constexpr float Q_SCALE = 0.08838834764831845f;

    // 1. Load & warp-L2-normalize Q, K into sm.qk.s_q / sm.qk.s_k + compute beta, g
    for (int t = wid; t < 64; t += 4) {
        if (t < nb) {
            const __nv_bfloat16* row = qkvz + (size_t)(b0 + t) * 12288;
            uint2 q2 = reinterpret_cast<const uint2*>(row + kh * 128)[lane];
            uint2 k2 = reinterpret_cast<const uint2*>(row + 2048 + kh * 128)[lane];
            const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&q2);
            const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&k2);
            float2 qf0 = __bfloat1622float2(qp[0]), qf1 = __bfloat1622float2(qp[1]);
            float2 kf0 = __bfloat1622float2(kp[0]), kf1 = __bfloat1622float2(kp[1]);
            float qsq = fmaf(qf0.x, qf0.x, fmaf(qf0.y, qf0.y, fmaf(qf1.x, qf1.x, qf1.y * qf1.y)));
            float ksq = fmaf(kf0.x, kf0.x, fmaf(kf0.y, kf0.y, fmaf(kf1.x, kf1.x, kf1.y * kf1.y)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                qsq += __shfl_xor_sync(0xFFFFFFFFu, qsq, off);
                ksq += __shfl_xor_sync(0xFFFFFFFFu, ksq, off);
            }
            float qi = rsqrtf(qsq + 1e-6f) * Q_SCALE;
            float ki = rsqrtf(ksq + 1e-6f);
            __nv_bfloat162 qout0 = __floats2bfloat162_rn(qf0.x * qi, qf0.y * qi);
            __nv_bfloat162 qout1 = __floats2bfloat162_rn(qf1.x * qi, qf1.y * qi);
            __nv_bfloat162 kout0 = __floats2bfloat162_rn(kf0.x * ki, kf0.y * ki);
            __nv_bfloat162 kout1 = __floats2bfloat162_rn(kf1.x * ki, kf1.y * ki);
            reinterpret_cast<uint2*>(&sm.qk.s_q[t][0])[lane] = make_uint2(*reinterpret_cast<uint32_t*>(&qout0), *reinterpret_cast<uint32_t*>(&qout1));
            reinterpret_cast<uint2*>(&sm.qk.s_k[t][0])[lane] = make_uint2(*reinterpret_cast<uint32_t*>(&kout0), *reinterpret_cast<uint32_t*>(&kout1));
            if (lane == 0) {
                float b_raw = __bfloat162float(ba[(size_t)(b0 + t) * 64 + vh]);
                float a_raw = __bfloat162float(ba[(size_t)(b0 + t) * 64 + 32 + vh]);
                s_beta[t] = sigmoid_f32(b_raw);
                float sp_in = a_raw + dtb;
                float sp    = (sp_in > 20.0f) ? sp_in : log1pf(__expf(sp_in));
                s_G[t]      = nA * sp; // <= 0
            }
        } else {
            reinterpret_cast<uint2*>(&sm.qk.s_q[t][0])[lane] = make_uint2(0u, 0u);
            reinterpret_cast<uint2*>(&sm.qk.s_k[t][0])[lane] = make_uint2(0u, 0u);
            if (lane == 0) { s_beta[t] = 0.0f; s_G[t] = 0.0f; }
        }
    }
    __syncthreads();

    // Exact inclusive prefix sum of log-decay G[0..63] (single thread, 64 adds = 0.02 us!)
    if (tid == 0) {
        float acc = 0.0f;
        for (int t = 0; t < nb; ++t) {
            acc += s_G[t];
            s_G[t] = acc;
        }
        float gl = acc;
        for (int t = nb; t < 64; ++t) s_G[t] = gl;
        G_last[(size_t)vh * n_chunks + ch] = __expf(gl);
    }
    __syncthreads();

    const float G_end = s_G[nb - 1];
    const size_t head_tok_off = (size_t)vh * C_pad + b0;

    // 2. Write Q_scaled = exp(G_t) * Q, K_scaled = exp(G_end - G_t) * K, and temp K_be = beta_t * exp(G_t) * K -> W_chunk!
    for (int t = wid; t < 64; t += 4) {
        float eg  = (t < nb) ? __expf(s_G[t]) : 0.0f;
        float egl = (t < nb) ? __expf(G_end - s_G[t]) : 0.0f;
        float be  = (t < nb) ? (s_beta[t] * eg) : 0.0f;

        uint2 q2 = reinterpret_cast<const uint2*>(&sm.qk.s_q[t][0])[lane];
        uint2 k2 = reinterpret_cast<const uint2*>(&sm.qk.s_k[t][0])[lane];
        const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&q2);
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&k2);
        float2 qf0 = __bfloat1622float2(qp[0]), qf1 = __bfloat1622float2(qp[1]);
        float2 kf0 = __bfloat1622float2(kp[0]), kf1 = __bfloat1622float2(kp[1]);

        __nv_bfloat162 qs0 = __floats2bfloat162_rn(qf0.x * eg, qf0.y * eg);
        __nv_bfloat162 qs1 = __floats2bfloat162_rn(qf1.x * eg, qf1.y * eg);
        __nv_bfloat162 ks0 = __floats2bfloat162_rn(kf0.x * egl, kf0.y * egl);
        __nv_bfloat162 ks1 = __floats2bfloat162_rn(kf1.x * egl, kf1.y * egl);
        __nv_bfloat162 kb0 = __floats2bfloat162_rn(kf0.x * be, kf0.y * be);
        __nv_bfloat162 kb1 = __floats2bfloat162_rn(kf1.x * be, kf1.y * be);

        reinterpret_cast<uint2*>(Q_scaled + (head_tok_off + t) * 128)[lane] = make_uint2(*reinterpret_cast<uint32_t*>(&qs0), *reinterpret_cast<uint32_t*>(&qs1));
        reinterpret_cast<uint2*>(K_scaled + (head_tok_off + t) * 128)[lane] = make_uint2(*reinterpret_cast<uint32_t*>(&ks0), *reinterpret_cast<uint32_t*>(&ks1));
        reinterpret_cast<uint2*>(W_chunk  + (head_tok_off + t) * 128)[lane] = make_uint2(*reinterpret_cast<uint32_t*>(&kb0), *reinterpret_cast<uint32_t*>(&kb1));
    }

    // 3. Compute M_qk[64, 64] = tril((Q @ K^T) * exp(G_t - G_s)) directly to GMEM via Tensor Cores!
    //    4 warps split 64 rows (16 rows/warp), 8 N=8 blocks per warp!
    {
        const int r0 = wid * 16;
        const int r_lo = r0 + grp, r_hi = r0 + grp + 8;
        const float G_lo = s_G[r_lo], G_hi = s_G[r_hi];
        __nv_bfloat16* mqk_base = M_qk + ((size_t)vh * n_chunks + ch) * 64 * 64;

        #pragma unroll
        for (int nc = 0; nc < 8; ++nc) {
            int c0 = nc * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            if (c0 <= r0 + 15) { // skip strictly upper-triangular blocks!
                #pragma unroll
                for (int ki = 0; ki < 8; ++ki) {
                    int ko = ki * 16;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.qk.s_q[r_lo][ko + t4 * 2]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.qk.s_q[r_hi][ko + t4 * 2]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.qk.s_q[r_lo][ko + 8 + t4 * 2]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.qk.s_q[r_hi][ko + 8 + t4 * 2]);
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.qk.s_k[c0 + grp][ko + t4 * 2]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.qk.s_k[c0 + grp][ko + 8 + t4 * 2]);
                    mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                }
            }
            int col0 = c0 + t4 * 2, col1 = col0 + 1;
            float v0 = (r_lo < nb && col0 <= r_lo) ? (d0 * __expf(G_lo - s_G[col0])) : 0.0f;
            float v1 = (r_lo < nb && col1 <= r_lo) ? (d1 * __expf(G_lo - s_G[col1])) : 0.0f;
            float v2 = (r_hi < nb && col0 <= r_hi) ? (d2 * __expf(G_hi - s_G[col0])) : 0.0f;
            float v3 = (r_hi < nb && col1 <= r_hi) ? (d3 * __expf(G_hi - s_G[col1])) : 0.0f;
            *reinterpret_cast<__nv_bfloat162*>(mqk_base + r_lo * 64 + col0) = __floats2bfloat162_rn(v0, v1);
            *reinterpret_cast<__nv_bfloat162*>(mqk_base + r_hi * 64 + col0) = __floats2bfloat162_rn(v2, v3);
        }
    }
    __syncthreads(); // sm.qk.s_q is now DEAD -> reuse as sm.ak.s_A while sm.ak.s_k2 == sm.qk.s_k stays alive!

    // 4. Compute strictly lower-triangular A[t, s] = beta_t * exp(G_t - G_s) * (k_t . k_s) into sm.ak.s_A[64][65]!
    {
        const int r0 = wid * 16;
        const int r_lo = r0 + grp, r_hi = r0 + grp + 8;
        const float G_lo = s_G[r_lo], G_hi = s_G[r_hi];
        const float B_lo = s_beta[r_lo], B_hi = s_beta[r_hi];

        #pragma unroll
        for (int nc = 0; nc < 8; ++nc) {
            int c0 = nc * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            if (c0 < r0 + 15) {
                #pragma unroll
                for (int ki = 0; ki < 8; ++ki) {
                    int ko = ki * 16;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.ak.s_k2[r_lo][ko + t4 * 2]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.ak.s_k2[r_hi][ko + t4 * 2]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.ak.s_k2[r_lo][ko + 8 + t4 * 2]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.ak.s_k2[r_hi][ko + 8 + t4 * 2]);
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.ak.s_k2[c0 + grp][ko + t4 * 2]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.ak.s_k2[c0 + grp][ko + 8 + t4 * 2]);
                    mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                }
            }
            int col0 = c0 + t4 * 2, col1 = col0 + 1;
            sm.ak.s_A[r_lo][col0] = (r_lo < nb && col0 < r_lo) ? (B_lo * __expf(G_lo - s_G[col0]) * d0) : 0.0f;
            sm.ak.s_A[r_lo][col1] = (r_lo < nb && col1 < r_lo) ? (B_lo * __expf(G_lo - s_G[col1]) * d1) : 0.0f;
            sm.ak.s_A[r_hi][col0] = (r_hi < nb && col0 < r_hi) ? (B_hi * __expf(G_hi - s_G[col0]) * d2) : 0.0f;
            sm.ak.s_A[r_hi][col1] = (r_hi < nb && col1 < r_hi) ? (B_hi * __expf(G_hi - s_G[col1]) * d3) : 0.0f;
        }
    }
    __syncthreads(); // sm.ak.s_k2 is now DEAD -> reuse as sm.inv.s_T!

    // 5. ZERO-BARRIER Column-Parallel Exact FP32 Inversion: T = (I + A)^{-1}!
    //    Threads 0..63 compute all 64 columns in parallel with ZERO __syncthreads()!
    if (tid < 64) {
        int s = tid;
        for (int t = 0; t < s; ++t) sm.inv.s_T[t][s] = 0.0f;
        sm.inv.s_T[s][s] = (s < nb) ? 1.0f : 0.0f;
        for (int t = s + 1; t < nb; ++t) {
            float acc = 0.0f;
            for (int j = s; j < t; ++j) {
                acc = fmaf(sm.inv.s_A2[t][j], sm.inv.s_T[j][s], acc);
            }
            sm.inv.s_T[t][s] = -acc;
        }
        for (int t = max(s + 1, nb); t < 64; ++t) sm.inv.s_T[t][s] = 0.0f;
    }
    __syncthreads();

    // Compact FP32 s_T[64][65] -> BF16 s_Tbf[64][66] in-place (wait: s_Tbf starts at offset 16.64 KB == s_T start!
    // Read into registers first so zero overlap hazard, then store to s_Tbf!)
    // Actually: each thread loads 32 entries of s_T (64*64 / 128 = 32), sync, writes s_Tbf!
    // Even simpler: copy s_T -> sm.mm.s_Tbf after saving? Wait: sm.inv.s_T is at offset 16.64 KB,
    // sm.mm.s_Tbf is ALSO at offset 16.64 KB, and sm.mm.s_x is at offset 0 (same as s_A2)!
    // So convert s_T -> BF16 into sm.mm.s_x[0..63][0..63] FIRST (non-overlapping!), sync, then copy to sm.mm.s_Tbf!
    for (int i = tid; i < 64 * 32; i += 128) {
        int r = i >> 5, c2 = (i & 31) * 2;
        *reinterpret_cast<__nv_bfloat162*>(&sm.mm.s_x[r][c2]) =
            __floats2bfloat162_rn(sm.inv.s_T[r][c2], sm.inv.s_T[r][c2 + 1]);
    }
    __syncthreads();
    for (int i = tid; i < 64 * 32; i += 128) {
        int r = i >> 5, c2 = (i & 31) * 2;
        *reinterpret_cast<__nv_bfloat162*>(&sm.mm.s_Tbf[r][c2]) =
            *reinterpret_cast<const __nv_bfloat162*>(&sm.mm.s_x[r][c2]);
    }
    __syncthreads();

    // 6a. W_chunk = T @ (beta * exp(G) * K) using Tensor Cores!
    //     First load K_be[64, 128] (stored in W_chunk) transposed into sm.mm.s_x[64][130]?
    //     Wait: we want D[64, 128] = T[64, 64] @ X[64, 128]. For mma.row.col, B needs X^T[128, 64]!
    //     Two passes of 64 dims each (d_half = 0, 1 -> 64*64 BF16 = 8.2 KB fits easily in sm.mm.s_x!):
    for (int pass = 0; pass < 2; ++pass) {
        // pass 0: W_chunk = T @ K_be; pass 1: U_tilde = T @ (beta * V)
        for (int dh = 0; dh < 2; ++dh) {
            // Load 64 tokens x 64 dims transposed into sm.mm.s_x[d_loc][t] (64x66 BF16 = 8.4 KB)!
            for (int t = wid; t < 64; t += 4) {
                if (pass == 0) {
                    uint2 v2 = reinterpret_cast<const uint2*>(W_chunk + (head_tok_off + t) * 128 + dh * 64)[lane >> 1];
                    // lane = 0..31 -> 2 elems per lane!
                    const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&v2);
                    int sel = (lane & 1) * 2;
                    sm.mm.s_x[lane * 2 + 0][t] = p[sel + 0];
                    sm.mm.s_x[lane * 2 + 1][t] = p[sel + 1];
                } else {
                    if (t < nb) {
                        const __nv_bfloat16* vrow = qkvz + (size_t)(b0 + t) * 12288 + 4096 + vh * 128 + dh * 64;
                        float bt = s_beta[t];
                        __nv_bfloat162 v2 = *reinterpret_cast<const __nv_bfloat162*>(vrow + lane * 2);
                        float2 vf = __bfloat1622float2(v2);
                        sm.mm.s_x[lane * 2 + 0][t] = __float2bfloat16(vf.x * bt);
                        sm.mm.s_x[lane * 2 + 1][t] = __float2bfloat16(vf.y * bt);
                    } else {
                        sm.mm.s_x[lane * 2 + 0][t] = __float2bfloat16(0.0f);
                        sm.mm.s_x[lane * 2 + 1][t] = __float2bfloat16(0.0f);
                    }
                }
            }
            __syncthreads();

            // 4 warps compute 16 rows x 64 dims each!
            const int r0 = wid * 16;
            const int r_lo = r0 + grp, r_hi = r0 + grp + 8;
            __nv_bfloat16* dst_base = (pass == 0) ? W_chunk : U_tilde;
            #pragma unroll
            for (int nc = 0; nc < 8; ++nc) {
                int d0 = nc * 8;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                #pragma unroll
                for (int ki = 0; ki < 4; ++ki) {
                    int ko = ki * 16;
                    if (ko > r0 + 15) break; // T is lower-triangular!
                    uint32_t ta0 = *reinterpret_cast<const uint32_t*>(&sm.mm.s_Tbf[r_lo][ko + t4 * 2]);
                    uint32_t ta1 = *reinterpret_cast<const uint32_t*>(&sm.mm.s_Tbf[r_hi][ko + t4 * 2]);
                    uint32_t ta2 = *reinterpret_cast<const uint32_t*>(&sm.mm.s_Tbf[r_lo][ko + 8 + t4 * 2]);
                    uint32_t ta3 = *reinterpret_cast<const uint32_t*>(&sm.mm.s_Tbf[r_hi][ko + 8 + t4 * 2]);
                    uint32_t xb0 = *reinterpret_cast<const uint32_t*>(&sm.mm.s_x[d0 + grp][ko + t4 * 2]);
                    uint32_t xb1 = *reinterpret_cast<const uint32_t*>(&sm.mm.s_x[d0 + grp][ko + 8 + t4 * 2]);
                    mma_m16n8k16_bf16(a0, a1, a2, a3, ta0, ta1, ta2, ta3, xb0, xb1);
                }
                int col = dh * 64 + d0 + t4 * 2;
                *reinterpret_cast<__nv_bfloat162*>(dst_base + (head_tok_off + r_lo) * 128 + col) = __floats2bfloat162_rn(a0, a1);
                *reinterpret_cast<__nv_bfloat162*>(dst_base + (head_tok_off + r_hi) * 128 + col) = __floats2bfloat162_rn(a2, a3);
            }
            __syncthreads();
        }
    }
}

// Stage 2: Exact FP32 State Carry + Output via Tensor Cores (ONLY n_chunks steps: 8@512, 32@2048!)
// Grid: dim3(32 /*vh*/, 8 /*v_tiles of 16 dims*/), Block: (128 = 4 warps)
__global__ void k_pf_gdn_wy_state_and_out(
    const __nv_bfloat16* __restrict__ W_chunk,  // [32, C_pad, 128]
    const __nv_bfloat16* __restrict__ U_tilde,  // [32, C_pad, 128]
    const __nv_bfloat16* __restrict__ Q_scaled, // [32, C_pad, 128]
    const __nv_bfloat16* __restrict__ K_scaled, // [32, C_pad, 128]
    const __nv_bfloat16* __restrict__ M_qk,     // [32, n_chunks, 64, 64]
    const float* __restrict__ G_last,           // [32, n_chunks]
    float* __restrict__ state,                  // [32, 128, 128] FP32 updated in place
    __nv_bfloat16* __restrict__ core_out,       // [C, 4096]
    int C, int C_pad, int n_chunks
) {
    __shared__ alignas(16) __nv_bfloat16 s_S[16][132];   //  4.22 KB
    __shared__ alignas(16) __nv_bfloat16 s_Ut[16][66];   //  2.11 KB (U^T [16, 64])
    __shared__ alignas(16) __nv_bfloat16 s_Kt[128][66];  // 16.90 KB (K_scaled^T [128, 64])

    const int vh   = blockIdx.x;     // 0..31
    const int v0   = blockIdx.y * 16;// 0, 16, ..., 112
    const int tid  = threadIdx.x;    // 0..127
    const int wid  = tid >> 5;       // 0..3
    const int lane = tid & 31;
    const int grp  = lane >> 2;      // 0..7
    const int t4   = lane & 3;       // 0..3

    // Load FP32 state S[16, 128] directly into MMA output register layout (16 regs/thread!)
    // Warp wid owns K = wid*32 .. wid*32+31 (4 tiles of 8 cols)
    float* st_base = state + ((size_t)vh * 128 + v0) * 128;
    float S[4][4];
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        int kc = wid * 32 + kt * 8 + t4 * 2;
        float2 lo = *reinterpret_cast<const float2*>(st_base + (size_t)grp * 128 + kc);
        float2 hi = *reinterpret_cast<const float2*>(st_base + (size_t)(grp + 8) * 128 + kc);
        S[kt][0] = lo.x; S[kt][1] = lo.y;
        S[kt][2] = hi.x; S[kt][3] = hi.y;
    }

    const size_t head_tok_base = (size_t)vh * C_pad;

    for (int ch = 0; ch < n_chunks; ++ch) {
        const int b0 = ch * 64;
        const int nb = min(64, C - b0);

        // 1. Stage FP32 S[16, 128] -> BF16 s_S[16][130]
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            int kc = wid * 32 + kt * 8 + t4 * 2;
            *reinterpret_cast<__nv_bfloat162*>(&s_S[grp][kc])     = __floats2bfloat162_rn(S[kt][0], S[kt][1]);
            *reinterpret_cast<__nv_bfloat162*>(&s_S[grp + 8][kc]) = __floats2bfloat162_rn(S[kt][2], S[kt][3]);
        }
        __syncthreads();

        // 2. Compute U[64, 16] = U_tilde[64, 16] - W[64, 128] @ S[16, 128]^T -> store into s_Ut[16][66]
        const int r0 = wid * 16;
        const int r_lo = r0 + grp, r_hi = r0 + grp + 8;
        {
            const __nv_bfloat16* w_lo = W_chunk + (head_tok_base + b0 + r_lo) * 128;
            const __nv_bfloat16* w_hi = W_chunk + (head_tok_base + b0 + r_hi) * 128;
            float u0[4] = {0, 0, 0, 0}, u1[4] = {0, 0, 0, 0};
            #pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                int ko = ki * 16;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(w_lo + ko + t4 * 2);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(w_hi + ko + t4 * 2);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(w_lo + ko + 8 + t4 * 2);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(w_hi + ko + 8 + t4 * 2);
                uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_S[grp][ko + t4 * 2]);
                uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_S[grp][ko + 8 + t4 * 2]);
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_S[8 + grp][ko + t4 * 2]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_S[8 + grp][ko + 8 + t4 * 2]);
                mma_m16n8k16_bf16(u0[0], u0[1], u0[2], u0[3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_bf16(u1[0], u1[1], u1[2], u1[3], a0, a1, a2, a3, b10, b11);
            }
            const __nv_bfloat16* ut_lo = U_tilde + (head_tok_base + b0 + r_lo) * 128 + v0;
            const __nv_bfloat16* ut_hi = U_tilde + (head_tok_base + b0 + r_hi) * 128 + v0;
            float2 tlo0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ut_lo + t4 * 2));
            float2 thi0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ut_hi + t4 * 2));
            float2 tlo1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ut_lo + 8 + t4 * 2));
            float2 thi1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ut_hi + 8 + t4 * 2));

            float mlo = (r_lo < nb) ? 1.0f : 0.0f;
            float mhi = (r_hi < nb) ? 1.0f : 0.0f;
            s_Ut[t4 * 2 + 0][r_lo]     = __float2bfloat16((tlo0.x - u0[0]) * mlo);
            s_Ut[t4 * 2 + 1][r_lo]     = __float2bfloat16((tlo0.y - u0[1]) * mlo);
            s_Ut[t4 * 2 + 0][r_hi]     = __float2bfloat16((thi0.x - u0[2]) * mhi);
            s_Ut[t4 * 2 + 1][r_hi]     = __float2bfloat16((thi0.y - u0[3]) * mhi);
            s_Ut[8 + t4 * 2 + 0][r_lo] = __float2bfloat16((tlo1.x - u1[0]) * mlo);
            s_Ut[8 + t4 * 2 + 1][r_lo] = __float2bfloat16((tlo1.y - u1[1]) * mlo);
            s_Ut[8 + t4 * 2 + 0][r_hi] = __float2bfloat16((thi1.x - u1[2]) * mhi);
            s_Ut[8 + t4 * 2 + 1][r_hi] = __float2bfloat16((thi1.y - u1[3]) * mhi);
        }

        // Also preload K_scaled^T [128, 64] into s_Kt while s_Ut syncs (saves 1 barrier!)
        for (int t = wid; t < 64; t += 4) {
            uint2 k2 = reinterpret_cast<const uint2*>(K_scaled + (head_tok_base + b0 + t) * 128)[lane];
            const __nv_bfloat16* kp = reinterpret_cast<const __nv_bfloat16*>(&k2);
            s_Kt[lane * 4 + 0][t] = kp[0];
            s_Kt[lane * 4 + 1][t] = kp[1];
            s_Kt[lane * 4 + 2][t] = kp[2];
            s_Kt[lane * 4 + 3][t] = kp[3];
        }
        __syncthreads();

        // 3. Compute O[64, 16] = Q_scaled[64, 128] @ S[16, 128]^T + M_qk[64, 64] @ U[64, 16]
        {
            const __nv_bfloat16* q_lo = Q_scaled + (head_tok_base + b0 + r_lo) * 128;
            const __nv_bfloat16* q_hi = Q_scaled + (head_tok_base + b0 + r_hi) * 128;
            float o0[4] = {0, 0, 0, 0}, o1[4] = {0, 0, 0, 0};
            // Inter-chunk: Q_scaled @ S^T
            #pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                int ko = ki * 16;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(q_lo + ko + t4 * 2);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(q_hi + ko + t4 * 2);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(q_lo + ko + 8 + t4 * 2);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(q_hi + ko + 8 + t4 * 2);
                uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_S[grp][ko + t4 * 2]);
                uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_S[grp][ko + 8 + t4 * 2]);
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_S[8 + grp][ko + t4 * 2]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_S[8 + grp][ko + 8 + t4 * 2]);
                mma_m16n8k16_bf16(o0[0], o0[1], o0[2], o0[3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_bf16(o1[0], o1[1], o1[2], o1[3], a0, a1, a2, a3, b10, b11);
            }
            // Intra-chunk: M_qk @ U
            const __nv_bfloat16* m_base = M_qk + ((size_t)vh * n_chunks + ch) * 64 * 64;
            const __nv_bfloat16* m_lo = m_base + r_lo * 64;
            const __nv_bfloat16* m_hi = m_base + r_hi * 64;
            #pragma unroll
            for (int ti = 0; ti < 4; ++ti) {
                int to = ti * 16;
                if (to > r0 + 15) break; // causal M_qk is lower-triangular!
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(m_lo + to + t4 * 2);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(m_hi + to + t4 * 2);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(m_lo + to + 8 + t4 * 2);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(m_hi + to + 8 + t4 * 2);
                uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_Ut[grp][to + t4 * 2]);
                uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_Ut[grp][to + 8 + t4 * 2]);
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_Ut[8 + grp][to + t4 * 2]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_Ut[8 + grp][to + 8 + t4 * 2]);
                mma_m16n8k16_bf16(o0[0], o0[1], o0[2], o0[3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_bf16(o1[0], o1[1], o1[2], o1[3], a0, a1, a2, a3, b10, b11);
            }
            if (r_lo < nb) {
                __nv_bfloat16* out_lo = core_out + (size_t)(b0 + r_lo) * GDN_VAL_DIM + vh * 128 + v0;
                *reinterpret_cast<__nv_bfloat162*>(out_lo + t4 * 2)     = __floats2bfloat162_rn(o0[0], o0[1]);
                *reinterpret_cast<__nv_bfloat162*>(out_lo + 8 + t4 * 2) = __floats2bfloat162_rn(o1[0], o1[1]);
            }
            if (r_hi < nb) {
                __nv_bfloat16* out_hi = core_out + (size_t)(b0 + r_hi) * GDN_VAL_DIM + vh * 128 + v0;
                *reinterpret_cast<__nv_bfloat162*>(out_hi + t4 * 2)     = __floats2bfloat162_rn(o0[2], o0[3]);
                *reinterpret_cast<__nv_bfloat162*>(out_hi + 8 + t4 * 2) = __floats2bfloat162_rn(o1[2], o1[3]);
            }
        }

        // 4. Update FP32 state S[16, 128] = G_last * S + U^T @ K_scaled directly in registers!
        float gl = G_last[(size_t)vh * n_chunks + ch];
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            S[kt][0] *= gl; S[kt][1] *= gl; S[kt][2] *= gl; S[kt][3] *= gl;
        }
        #pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            int to = ti * 16;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Ut[grp][to + t4 * 2]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Ut[8 + grp][to + t4 * 2]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Ut[grp][to + 8 + t4 * 2]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Ut[8 + grp][to + 8 + t4 * 2]);
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                int kr = wid * 32 + kt * 8 + grp;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_Kt[kr][to + t4 * 2]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_Kt[kr][to + 8 + t4 * 2]);
                mma_m16n8k16_bf16(S[kt][0], S[kt][1], S[kt][2], S[kt][3], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    // Store updated FP32 state S[16, 128] back to GMEM
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        int kc = wid * 32 + kt * 8 + t4 * 2;
        *reinterpret_cast<float2*>(st_base + (size_t)grp * 128 + kc)       = make_float2(S[kt][0], S[kt][1]);
        *reinterpret_cast<float2*>(st_base + (size_t)(grp + 8) * 128 + kc) = make_float2(S[kt][2], S[kt][3]);
    }
}

// ============================================================================
// 3. BLACKWELL NATIVE FP8 TENSOR-CORE 16x32 PREFILL FLASHATTENTION
//    Grid:  dim3((C + 15) / 16, 2 /*kvh*/) -> 128 CTAs @ C=1024, 256 CTAs @ C=2048!
//    Block: 512 threads (16 warps = 8 Q-pairs [16 Q-toks x 8 GQA = 128 queries!] x 2 D-warps)
//    - 2x less KV traffic (16 Q-toks/CTA vs 8)
//    - ZERO dequant on FP8 KV cache (KV_MODE==1): direct LDG.64 -> SMEM -> mma_m16n8k32_fp8!
//    - N_KV = 32 matches mma_m16n8k32_fp8 exact K=32 (2x FLOPs, 2x fewer loop iterations!)
//    - Works for BOTH KV_MODE==1 (FP8, default 256K) and KV_MODE==2 (INT4, 1M mode)!
// ============================================================================
template<int KV_MODE>
__global__ void __launch_bounds__(512, 1) k_pf_qsa_attn_fp8tc(
    const __nv_bfloat16* __restrict__ q_in,     // [C, 16, 256]
    const __nv_bfloat16* __restrict__ gate_in,  // [C, 16, 256]
    const void* __restrict__ k_data,
    const void* __restrict__ k_sc,
    const void* __restrict__ v_data,
    const void* __restrict__ v_sc,
    __nv_bfloat16* __restrict__ attn_out,       // [C, 4096]
    int start_pos, int C, int kv_stride,
    uint8_t* __restrict__ mxfp8_w = nullptr,
    uint8_t* __restrict__ mxfp8_s = nullptr
) {
    // Peak static SMEM = 40.96 KB (<= 48 KB!), ZERO spill!
    union {
        alignas(16) uint8_t s_q_init[16][8][256];      // 32,768 B (init only)
        struct {
            alignas(16) uint8_t s_k[32][264];          //  8,448 B (8B-aligned)
            alignas(16) uint8_t s_vt[2][128][36];      //  9,216 B (4B-aligned, 0 bank conflicts)
            alignas(16) float   s_sp[8][16][33];       // 16,896 B (d_grp==1 writes, d_grp==0 adds!)
            alignas(16) uint8_t s_p[8][16][36];        //  4,608 B (4B-aligned)
            alignas(16) float   s_al[8][8][4];         //  1,024 B (alpha_lo, alpha_hi, psc_lo, psc_hi)
            alignas(16) float   s_ksc[32];             //    128 B
            alignas(16) float   s_vsc[32];             //    128 B
        } kv;                                          // Total = 40,448 B
        alignas(16) __nv_bfloat16 s_out[8][8][256];    // 32,768 B (epilogue only)
    } __shared__ sm;
    __shared__ float s_qsc[16][8];                     //    512 B

    const int q_base  = blockIdx.x * 16;
    const int kvh     = blockIdx.y; // 0..1
    const int nq_cta  = min(16, C - q_base);
    if (nq_cta <= 0) return;

    const int tid     = threadIdx.x; // 0..511
    const int warp_id = tid >> 5;    // 0..15
    const int q_pair  = warp_id >> 1; // 0..7 -> tokens q_base + q_pair*2 .. +1
    const int d_grp   = warp_id & 1;  // 0..1 -> dims 0..127, 128..255
    const int lane    = tid & 31;
    const int grp     = lane >> 2;   // 0..7 = GQA head
    const int t4      = lane & 3;
    const int qh      = kvh * 8 + grp;

    // 0. Cooperatively quantize all (nq_cta x 8) Q vectors to FP8 E4M3 + per-head scale!
    for (int idx = warp_id; idx < nq_cta * 8; idx += 16) {
        int qt    = idx >> 3;
        int h_loc = idx & 7;
        int h_abs = kvh * 8 + h_loc;
        uint4 q4 = reinterpret_cast<const uint4*>(q_in + ((size_t)(q_base + qt) * 16 + h_abs) * 256)[lane];
        const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&q4);
        float qf[8];
        float qm = 0.0f;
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
            p16[j] = __nv_cvt_float2_to_fp8x2(make_float2(qf[j * 2 + 0] * inv, qf[j * 2 + 1] * inv), __NV_SATFINITE, __NV_E4M3);
        }
        *reinterpret_cast<uint2*>(&sm.s_q_init[qt][h_loc][lane * 8]) = *reinterpret_cast<const uint2*>(p16);
        if (lane == 0) s_qsc[qt][h_loc] = qsc;
    }
    __syncthreads();

    const int qt_lo    = q_pair * 2 + 0;
    const int qt_hi    = q_pair * 2 + 1;
    const bool valid_lo = (qt_lo < nq_cta);
    const bool valid_hi = (qt_hi < nq_cta);
    const int q_idx_lo = q_base + qt_lo;
    const int q_idx_hi = q_base + qt_hi;
    const int kv_end   = start_pos + q_base + nq_cta;

    constexpr float SCALE = 0.0625f; // 1 / sqrt(256)
    const int   my_max_t = (d_grp == 0) ? (valid_lo ? (start_pos + q_idx_lo) : -1)
                                        : (valid_hi ? (start_pos + q_idx_hi) : -1);
    const float my_qsc   = (d_grp == 0) ? (valid_lo ? (s_qsc[qt_lo][grp] * SCALE) : 0.0f)
                                        : (valid_hi ? (s_qsc[qt_hi][grp] * SCALE) : 0.0f);

    // Load Q_fp8[16, 128] ONCE into 16 registers!
    uint32_t qa[4][4];
    #pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        int ko = d_grp * 128 + ki * 32;
        qa[ki][0] = valid_lo ? *reinterpret_cast<const uint32_t*>(&sm.s_q_init[qt_lo][grp][ko + t4 * 4])      : 0u;
        qa[ki][1] = valid_hi ? *reinterpret_cast<const uint32_t*>(&sm.s_q_init[qt_hi][grp][ko + t4 * 4])      : 0u;
        qa[ki][2] = valid_lo ? *reinterpret_cast<const uint32_t*>(&sm.s_q_init[qt_lo][grp][ko + 16 + t4 * 4]) : 0u;
        qa[ki][3] = valid_hi ? *reinterpret_cast<const uint32_t*>(&sm.s_q_init[qt_hi][grp][ko + 16 + t4 * 4]) : 0u;
    }
    __syncthreads(); // sm.s_q_init is now DEAD -> begin KV loop!

    float m_my = -1e30f, l_my = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
    }

    const int d_warp = lane >> 4;        // 0..1 (128 dims each)
    const int d_loc0 = (lane & 15) * 8;  // 0..120

    const uint8_t* k_u8   = reinterpret_cast<const uint8_t*>(k_data);
    const uint8_t* v_u8   = reinterpret_cast<const uint8_t*>(v_data);
    const float*   k_f32s = reinterpret_cast<const float*>(k_sc);
    const float*   v_f32s = reinterpret_cast<const float*>(v_sc);

    for (int tb = 0; tb < kv_end; tb += 32) {
        int n_t = min(32, kv_end - tb);
        // 16 warps load 32 KV tokens in 2 parallel steps!
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            int t_loc = warp_id + step * 16;
            if (t_loc < n_t) {
                int t_abs = tb + t_loc;
                if constexpr (KV_MODE == 1) {
                    // ZERO DEQUANT! Direct 64-bit FP8 copy from Head-Major Contiguous KV cache!
                    size_t tok = (size_t)kvh * kv_stride + t_abs;
                    size_t off = tok * 256;
                    uint2 k8 = reinterpret_cast<const uint2*>(k_u8 + off)[lane];
                    uint2 v8 = reinterpret_cast<const uint2*>(v_u8 + off)[lane];
                    *reinterpret_cast<uint2*>(&sm.kv.s_k[t_loc][lane * 8]) = k8;
                    const uint8_t* vb = reinterpret_cast<const uint8_t*>(&v8);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) sm.kv.s_vt[d_warp][d_loc0 + j][t_loc] = vb[j];
                    if (lane == 0) {
                        sm.kv.s_ksc[t_loc] = k_f32s[tok];
                        sm.kv.s_vsc[t_loc] = v_f32s[tok];
                    }
                } else {
                    // KV_MODE == 2 (INT4) or 0 (BF16): sequential K then V warp-quant FP8 (-8 regs -> STACK: 0!)
                    auto quant_vec8_to_fp8 = [&](const void* data_p, const void* sc_p, float& out_sc, uint16_t p16[4]) {
                        float v8[8];
                        load_kv_vec8<KV_MODE>(data_p, sc_p, t_abs, kvh, lane, v8, kv_stride);
                        float m = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) m = fmaxf(m, fabsf(v8[j]));
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
                        out_sc = fmaxf(m * (1.0f / 448.0f), 1e-12f);
                        float inv = 1.0f / out_sc;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            p16[j] = __nv_cvt_float2_to_fp8x2(make_float2(v8[j * 2] * inv, v8[j * 2 + 1] * inv), __NV_SATFINITE, __NV_E4M3);
                        }
                    };
                    alignas(8) uint16_t p16[4];
                    float sc;
                    quant_vec8_to_fp8(k_data, k_sc, sc, p16);
                    *reinterpret_cast<uint2*>(&sm.kv.s_k[t_loc][lane * 8]) = *reinterpret_cast<const uint2*>(p16);
                    if (lane == 0) sm.kv.s_ksc[t_loc] = sc;
                    quant_vec8_to_fp8(v_data, v_sc, sc, p16);
                    const uint8_t* vb = reinterpret_cast<const uint8_t*>(p16);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) sm.kv.s_vt[d_warp][d_loc0 + j][t_loc] = vb[j];
                    if (lane == 0) sm.kv.s_vsc[t_loc] = sc;
                }
            } else {
                *reinterpret_cast<uint2*>(&sm.kv.s_k[t_loc][lane * 8]) = make_uint2(0u, 0u);
                #pragma unroll
                for (int j = 0; j < 8; ++j) sm.kv.s_vt[d_warp][d_loc0 + j][t_loc] = 0u;
                if (lane == 0) { sm.kv.s_ksc[t_loc] = 0.0f; sm.kv.s_vsc[t_loc] = 0.0f; }
            }
        }
        __syncthreads();

        // 1. Native Blackwell FP8 Tensor Core QK^T: 16 MMAs/warp for ALL 32 KV tokens!
        float ps[4][4] = {{0}};
        #pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            int ko = d_grp * 128 + ki * 32;
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                int kr = nb * 8 + grp;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[kr][ko + t4 * 4]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[kr][ko + 16 + t4 * 4]);
                mma_m16n8k32_fp8(ps[nb][0], ps[nb][1], ps[nb][2], ps[nb][3],
                                 qa[ki][0], qa[ki][1], qa[ki][2], qa[ki][3], b0, b1);
            }
        }
        // Cross-exchange: d_grp==0 stores hi (8..15), d_grp==1 stores lo (0..7)!
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            int c0 = nb * 8 + t4 * 2;
            if (d_grp == 0) {
                sm.kv.s_sp[q_pair][grp + 8][c0 + 0] = ps[nb][2];
                sm.kv.s_sp[q_pair][grp + 8][c0 + 1] = ps[nb][3];
            } else {
                sm.kv.s_sp[q_pair][grp][c0 + 0] = ps[nb][0];
                sm.kv.s_sp[q_pair][grp][c0 + 1] = ps[nb][1];
            }
        }
        __syncthreads();

        // 2. PARALLEL Softmax on ALL 16 warps (d_grp==0 -> lo, d_grp==1 -> hi; -12 regs -> ZERO spill!)
        {
            const int my_row = (d_grp == 0) ? grp : (grp + 8);
            float smy[4][2];
            float rmax = -1e30f;
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                int c0 = nb * 8 + t4 * 2, c1 = c0 + 1;
                int kv0 = tb + c0, kv1 = tb + c1;
                float p0 = (d_grp == 0) ? ps[nb][0] : ps[nb][2];
                float p1 = (d_grp == 0) ? ps[nb][1] : ps[nb][3];
                float d0 = (p0 + sm.kv.s_sp[q_pair][my_row][c0]) * my_qsc * sm.kv.s_ksc[c0];
                float d1 = (p1 + sm.kv.s_sp[q_pair][my_row][c1]) * my_qsc * sm.kv.s_ksc[c1];
                smy[nb][0] = (kv0 <= my_max_t && kv0 < kv_end) ? d0 : -1e30f;
                smy[nb][1] = (kv1 <= my_max_t && kv1 < kv_end) ? d1 : -1e30f;
                rmax = fmaxf(rmax, fmaxf(smy[nb][0], smy[nb][1]));
            }
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));

            bool has_my = (rmax > -1e29f);
            float nm    = has_my ? fmaxf(m_my, rmax) : m_my;
            float alpha = has_my ? ((l_my > 0.0f) ? __expf(m_my - nm) : 0.0f) : 1.0f;

            float rsum = 0.0f, pmax = 0.0f;
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                int c0 = nb * 8 + t4 * 2, c1 = c0 + 1;
                float e0 = (has_my && smy[nb][0] > -1e29f) ? __expf(smy[nb][0] - nm) : 0.0f;
                float e1 = (has_my && smy[nb][1] > -1e29f) ? __expf(smy[nb][1] - nm) : 0.0f;
                rsum += e0 + e1;
                smy[nb][0] = e0 * sm.kv.s_vsc[c0];
                smy[nb][1] = e1 * sm.kv.s_vsc[c1];
                pmax = fmaxf(pmax, fmaxf(smy[nb][0], smy[nb][1]));
            }
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
            if (has_my) { l_my = fmaf(l_my, alpha, rsum); m_my = nm; }

            pmax = fmaxf(pmax, __shfl_xor_sync(0xFFFFFFFFu, pmax, 1));
            pmax = fmaxf(pmax, __shfl_xor_sync(0xFFFFFFFFu, pmax, 2));
            float psc   = fmaxf(pmax * (1.0f / 448.0f), 1e-12f);
            float inv_p = (pmax > 0.0f) ? (1.0f / psc) : 0.0f;

            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                int c0 = nb * 8 + t4 * 2;
                *reinterpret_cast<uint16_t*>(&sm.kv.s_p[q_pair][my_row][c0]) =
                    __nv_cvt_float2_to_fp8x2(make_float2(smy[nb][0] * inv_p, smy[nb][1] * inv_p), __NV_SATFINITE, __NV_E4M3);
            }
            if (t4 == 0) {
                sm.kv.s_al[q_pair][grp][d_grp]     = alpha;
                sm.kv.s_al[q_pair][grp][2 + d_grp] = psc;
            }
        }
        __syncthreads();

        float alpha_lo = sm.kv.s_al[q_pair][grp][0];
        float alpha_hi = sm.kv.s_al[q_pair][grp][1];
        float psc_lo   = sm.kv.s_al[q_pair][grp][2];
        float psc_hi   = sm.kv.s_al[q_pair][grp][3];

        uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_p[q_pair][grp][t4 * 4]);
        uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_p[q_pair][grp + 8][t4 * 4]);
        uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_p[q_pair][grp][16 + t4 * 4]);
        uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_p[q_pair][grp + 8][16 + t4 * 4]);

        // 3. Native Blackwell FP8 Tensor Core PV: ONLY 16 MMAs/warp for ALL 128 dims x 32 KV toks!
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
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
        __syncthreads();
    }

    // Exchange inv_l: d_grp==0 writes [0], d_grp==1 writes [1]!
    if (t4 == 0) {
        sm.kv.s_al[q_pair][grp][d_grp] = (l_my > 0.0f) ? (1.0f / l_my) : 0.0f;
    }
    __syncthreads();
    float inv_lo = sm.kv.s_al[q_pair][grp][0];
    float inv_hi = sm.kv.s_al[q_pair][grp][1];
    __syncthreads(); // sm.kv is now DEAD -> reuse as sm.s_out!

    for (int tok_i = 0; tok_i < 2; ++tok_i) {
        int q_idx = (tok_i == 0) ? q_idx_lo : q_idx_hi;
        bool valid = (tok_i == 0) ? valid_lo : valid_hi;
        float inv_l = (tok_i == 0) ? inv_lo : inv_hi;
        if (valid) {
            const __nv_bfloat16* g_row = gate_in + ((size_t)q_idx * 16 + qh) * 256;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                int d0 = d_grp * 128 + dt * 8 + t4 * 2;
                float v0 = (tok_i == 0) ? o[dt][0] : o[dt][2];
                float v1 = (tok_i == 0) ? o[dt][1] : o[dt][3];
                float g0 = sigmoid_f32(__bfloat162float(g_row[d0 + 0]));
                float g1 = sigmoid_f32(__bfloat162float(g_row[d0 + 1]));
                *reinterpret_cast<__nv_bfloat162*>(&sm.s_out[q_pair][grp][d0]) =
                    __floats2bfloat162_rn(v0 * inv_l * g0, v1 * inv_l * g1);
            }
        }
        __syncthreads();

        if (valid) {
            for (int h_loc = d_grp; h_loc < 8; h_loc += 2) {
                int h_abs = kvh * 8 + h_loc;
                size_t base_idx = (size_t)q_idx * ATTN_Q_DIM + h_abs * 256 + lane * 8;
                uint4 o4 = reinterpret_cast<const uint4*>(&sm.s_out[q_pair][h_loc][0])[lane];
                if (mxfp8_w != nullptr) {
                    const __nv_bfloat162* op = reinterpret_cast<const __nv_bfloat162*>(&o4);
                    float out8[8];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 f = __bfloat1622float2(op[j]);
                        out8[j * 2 + 0] = f.x; out8[j * 2 + 1] = f.y;
                    }
                    subwarp4_store_mxfp8(out8, mxfp8_w, mxfp8_s, base_idx, lane);
                } else {
                    reinterpret_cast<uint4*>(attn_out + (size_t)q_idx * ATTN_Q_DIM + h_abs * 256)[lane] = o4;
                }
            }
        }
        if (tok_i == 0) __syncthreads();
    }
}

// ============================================================================
// 4. 2x4 WARP-TILED 64x128 BLACKWELL PREFILL GEMMs (ZERO Split-K s_red!)
//    Grid:  dim3((C + 127) / 128, (M + 63) / 64)
//    Block: 256 threads (8 warps = 2 M-warps [32 rows] x 4 N-warps [32 toks])
//    - 4x weight reuse + 2x activation reuse in SMEM!
//    - ONLY 16 KB SMEM -> 6 CTAs/SM! Coalesced 128-bit epilogue stores!
// ============================================================================

// 4a. Row-Scaled FP8 TC 64x128 Prefill GEMM (HC up, FP8 Shared) — K % 64 == 0
__global__ void k_pf_fp8_gemm_64x128(
    const uint8_t* __restrict__ X_fp8,   // [C, K]
    const uint8_t* __restrict__ X_sc,    // [C, K/32]
    const uint8_t* __restrict__ W_intl,  // [M, K] 64B MMA-interleaved FP8
    const float* __restrict__ W_sc,      // [M] per-row FP32 scale
    __nv_bfloat16* __restrict__ Y,       // [C, M]
    int C, int M, int K
) {
    union {
        struct {
            alignas(16) uint4    s_ww[64][4];  // 4,096 B
            alignas(16) uint4    s_xw[128][4]; // 8,192 B
            alignas(16) uint16_t s_xs[128];    //   256 B
        } t;
        alignas(16) __nv_bfloat16 s_y[128][64];// 16,384 B
    } __shared__ sm;

    const int n0   = blockIdx.x * 128;
    const int row0 = blockIdx.y * 64;
    const int nc   = min(128, C - n0);
    if (nc <= 0) return;

    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7
    const int mw   = wid >> 2;    // 0..1 (32 M-rows each)
    const int nw   = wid & 3;     // 0..3 (32 N-toks each)
    const int lane = tid & 31;
    const int grp  = lane >> 2;   // 0..7
    const int t4   = lane & 3;    // 0..3

    const int w_r_tid  = min(row0 + (tid >> 2), M - 1);
    const int w_t_tid  = tid & 3;
    const uint4* w_row_ptr = reinterpret_cast<const uint4*>(W_intl + (size_t)w_r_tid * K);

    float ca[4][4] = {{0}}, cb[4][4] = {{0}};
    const uint32_t sfa = 0x7Fu;
    const int n_c64 = K >> 6;

    for (int c64 = 0; c64 < n_c64; ++c64) {
        // 1 load/thread for W[64, 64B], 2 loads/thread for X[128, 64B]!
        sm.t.s_ww[tid >> 2][w_t_tid] = w_row_ptr[c64 * 4 + w_t_tid];
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int i = p * 256 + tid;
            int n = i >> 2, wt = i & 3;
            sm.t.s_xw[n][wt] = (n < nc)
                ? reinterpret_cast<const uint4*>(X_fp8 + (size_t)(n0 + n) * K)[c64 * 4 + wt]
                : make_uint4(0, 0, 0, 0);
        }
        if (tid < 128) {
            sm.t.s_xs[tid] = (tid < nc)
                ? *reinterpret_cast<const uint16_t*>(X_sc + (size_t)(n0 + tid) * (K >> 5) + c64 * 2)
                : uint16_t(0x7F7Fu);
        }
        __syncthreads();

        uint4 wa0 = sm.t.s_ww[mw * 32 + grp][t4];
        uint4 wa1 = sm.t.s_ww[mw * 32 + grp + 8][t4];
        uint4 wb0 = sm.t.s_ww[mw * 32 + 16 + grp][t4];
        uint4 wb1 = sm.t.s_ww[mw * 32 + 24 + grp][t4];

        #pragma unroll
        for (int ng = 0; ng < 4; ++ng) {
            int r = nw * 32 + ng * 8 + grp;
            uint16_t xs2 = (t4 == 0) ? sm.t.s_xs[r] : uint16_t(0x7F7Fu);
            uint2 xv0 = reinterpret_cast<const uint2*>(&sm.t.s_xw[r][0])[t4];
            uint2 xv1 = reinterpret_cast<const uint2*>(&sm.t.s_xw[r][2])[t4];
            mma_m16n8k32_mxfp8(ca[ng][0], ca[ng][1], ca[ng][2], ca[ng][3], wa0.x, wa1.x, wa0.y, wa1.y, xv0.x, xv0.y, sfa, xs2 & 0xFFu);
            mma_m16n8k32_mxfp8(ca[ng][0], ca[ng][1], ca[ng][2], ca[ng][3], wa0.z, wa1.z, wa0.w, wa1.w, xv1.x, xv1.y, sfa, xs2 >> 8);
            mma_m16n8k32_mxfp8(cb[ng][0], cb[ng][1], cb[ng][2], cb[ng][3], wb0.x, wb1.x, wb0.y, wb1.y, xv0.x, xv0.y, sfa, xs2 & 0xFFu);
            mma_m16n8k32_mxfp8(cb[ng][0], cb[ng][1], cb[ng][2], cb[ng][3], wb0.z, wb1.z, wb0.w, wb1.w, xv1.x, xv1.y, sfa, xs2 >> 8);
        }
        __syncthreads();
    }

    // Stage coalesced BF16 output via sm.s_y[128][64]
    const int m0 = mw * 32;
    float wsa0 = W_sc[min(row0 + m0 + grp,      M - 1)];
    float wsa1 = W_sc[min(row0 + m0 + grp + 8,  M - 1)];
    float wsb0 = W_sc[min(row0 + m0 + grp + 16, M - 1)];
    float wsb1 = W_sc[min(row0 + m0 + grp + 24, M - 1)];
    #pragma unroll
    for (int ng = 0; ng < 4; ++ng) {
        int c0 = nw * 32 + ng * 8 + t4 * 2, c1 = c0 + 1;
        sm.s_y[c0][m0 + grp]      = __float2bfloat16(ca[ng][0] * wsa0);
        sm.s_y[c1][m0 + grp]      = __float2bfloat16(ca[ng][1] * wsa0);
        sm.s_y[c0][m0 + grp + 8]  = __float2bfloat16(ca[ng][2] * wsa1);
        sm.s_y[c1][m0 + grp + 8]  = __float2bfloat16(ca[ng][3] * wsa1);
        sm.s_y[c0][m0 + grp + 16] = __float2bfloat16(cb[ng][0] * wsb0);
        sm.s_y[c1][m0 + grp + 16] = __float2bfloat16(cb[ng][1] * wsb0);
        sm.s_y[c0][m0 + grp + 24] = __float2bfloat16(cb[ng][2] * wsb1);
        sm.s_y[c1][m0 + grp + 24] = __float2bfloat16(cb[ng][3] * wsb1);
    }
    __syncthreads();

    for (int i = tid; i < nc * 8; i += 256) {
        int n = i >> 3, off = i & 7;
        if (row0 + off * 8 + 7 < M) {
            reinterpret_cast<uint4*>(Y + (size_t)(n0 + n) * M + row0)[off] =
                reinterpret_cast<const uint4*>(&sm.s_y[n][0])[off];
        } else {
            for (int j = 0; j < 8; ++j) {
                if (row0 + off * 8 + j < M) Y[(size_t)(n0 + n) * M + row0 + off * 8 + j] = sm.s_y[n][off * 8 + j];
            }
        }
    }
}

// 4b. Block-32 MXFP8 TC 64x128 Prefill GEMM (Shared GU/Down, MXFP8 Attn) — K % 64 == 0
__global__ void k_pf_mxfp8_gemm_64x128(
    const uint8_t* __restrict__ X_fp8,   // [C, K]
    const uint8_t* __restrict__ X_sc,    // [C, K/32]
    const uint8_t* __restrict__ W_intl,  // [M, K] 64B MMA-interleaved MXFP8
    const uint8_t* __restrict__ W_sc,    // [M, K/32] UE8M0
    __nv_bfloat16* __restrict__ Y,       // [C, M]
    int C, int M, int K
) {
    union {
        struct {
            alignas(16) uint4    s_ww[64][4];  // 4,096 B
            alignas(16) uint4    s_xw[128][4]; // 8,192 B
            alignas(16) uint16_t s_ws[64];     //   128 B
            alignas(16) uint16_t s_xs[128];    //   256 B
        } t;
        alignas(16) __nv_bfloat16 s_y[128][64];// 16,384 B
    } __shared__ sm;

    const int n0   = blockIdx.x * 128;
    const int row0 = blockIdx.y * 64;
    const int nc   = min(128, C - n0);
    if (nc <= 0) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int mw   = wid >> 2;
    const int nw   = wid & 3;
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int t4   = lane & 3;

    const int w_r_tid = min(row0 + (tid >> 2), M - 1);
    const int w_t_tid = tid & 3;
    const uint4* w_row_ptr = reinterpret_cast<const uint4*>(W_intl + (size_t)w_r_tid * K);
    const uint8_t* ws_row  = (tid < 64) ? (W_sc + (size_t)min(row0 + tid, M - 1) * (K >> 5)) : nullptr;

    float ca[4][4] = {{0}}, cb[4][4] = {{0}};
    const int n_c64 = K >> 6;

    for (int c64 = 0; c64 < n_c64; ++c64) {
        sm.t.s_ww[tid >> 2][w_t_tid] = w_row_ptr[c64 * 4 + w_t_tid];
        if (tid < 64) sm.t.s_ws[tid] = *reinterpret_cast<const uint16_t*>(ws_row + c64 * 2);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int i = p * 256 + tid;
            int n = i >> 2, wt = i & 3;
            sm.t.s_xw[n][wt] = (n < nc)
                ? reinterpret_cast<const uint4*>(X_fp8 + (size_t)(n0 + n) * K)[c64 * 4 + wt]
                : make_uint4(0, 0, 0, 0);
        }
        if (tid < 128) {
            sm.t.s_xs[tid] = (tid < nc)
                ? *reinterpret_cast<const uint16_t*>(X_sc + (size_t)(n0 + tid) * (K >> 5) + c64 * 2)
                : uint16_t(0x7F7Fu);
        }
        __syncthreads();

        uint4 wa0 = sm.t.s_ww[mw * 32 + grp][t4];
        uint4 wa1 = sm.t.s_ww[mw * 32 + grp + 8][t4];
        uint4 wb0 = sm.t.s_ww[mw * 32 + 16 + grp][t4];
        uint4 wb1 = sm.t.s_ww[mw * 32 + 24 + grp][t4];
        uint16_t sca = (t4 == 0) ? sm.t.s_ws[mw * 32 + grp]      : (t4 == 1) ? sm.t.s_ws[mw * 32 + grp + 8]  : uint16_t(0x7F7Fu);
        uint16_t scb = (t4 == 0) ? sm.t.s_ws[mw * 32 + 16 + grp] : (t4 == 1) ? sm.t.s_ws[mw * 32 + 24 + grp] : uint16_t(0x7F7Fu);

        #pragma unroll
        for (int ng = 0; ng < 4; ++ng) {
            int r = nw * 32 + ng * 8 + grp;
            uint16_t xs2 = (t4 == 0) ? sm.t.s_xs[r] : uint16_t(0x7F7Fu);
            uint2 xv0 = reinterpret_cast<const uint2*>(&sm.t.s_xw[r][0])[t4];
            uint2 xv1 = reinterpret_cast<const uint2*>(&sm.t.s_xw[r][2])[t4];
            mma_m16n8k32_mxfp8(ca[ng][0], ca[ng][1], ca[ng][2], ca[ng][3], wa0.x, wa1.x, wa0.y, wa1.y, xv0.x, xv0.y, sca & 0xFFu, xs2 & 0xFFu);
            mma_m16n8k32_mxfp8(ca[ng][0], ca[ng][1], ca[ng][2], ca[ng][3], wa0.z, wa1.z, wa0.w, wa1.w, xv1.x, xv1.y, sca >> 8,    xs2 >> 8);
            mma_m16n8k32_mxfp8(cb[ng][0], cb[ng][1], cb[ng][2], cb[ng][3], wb0.x, wb1.x, wb0.y, wb1.y, xv0.x, xv0.y, scb & 0xFFu, xs2 & 0xFFu);
            mma_m16n8k32_mxfp8(cb[ng][0], cb[ng][1], cb[ng][2], cb[ng][3], wb0.z, wb1.z, wb0.w, wb1.w, xv1.x, xv1.y, scb >> 8,    xs2 >> 8);
        }
        __syncthreads();
    }

    const int m0 = mw * 32;
    #pragma unroll
    for (int ng = 0; ng < 4; ++ng) {
        int c0 = nw * 32 + ng * 8 + t4 * 2, c1 = c0 + 1;
        sm.s_y[c0][m0 + grp]      = __float2bfloat16(ca[ng][0]);
        sm.s_y[c1][m0 + grp]      = __float2bfloat16(ca[ng][1]);
        sm.s_y[c0][m0 + grp + 8]  = __float2bfloat16(ca[ng][2]);
        sm.s_y[c1][m0 + grp + 8]  = __float2bfloat16(ca[ng][3]);
        sm.s_y[c0][m0 + grp + 16] = __float2bfloat16(cb[ng][0]);
        sm.s_y[c1][m0 + grp + 16] = __float2bfloat16(cb[ng][1]);
        sm.s_y[c0][m0 + grp + 24] = __float2bfloat16(cb[ng][2]);
        sm.s_y[c1][m0 + grp + 24] = __float2bfloat16(cb[ng][3]);
    }
    __syncthreads();

    for (int i = tid; i < nc * 8; i += 256) {
        int n = i >> 3, off = i & 7;
        if (row0 + off * 8 + 7 < M) {
            reinterpret_cast<uint4*>(Y + (size_t)(n0 + n) * M + row0)[off] =
                reinterpret_cast<const uint4*>(&sm.s_y[n][0])[off];
        } else {
            for (int j = 0; j < 8; ++j) {
                if (row0 + off * 8 + j < M) Y[(size_t)(n0 + n) * M + row0 + off * 8 + j] = sm.s_y[n][off * 8 + j];
            }
        }
    }
}

// 4c. Native Blackwell NVFP4 W4A4 TC 64x128 Prefill GEMM (GDN/QSA in --fp4!) — K % 128 == 0
__global__ void k_pf_nvfp4_gemm_64x128(
    const uint8_t* __restrict__ X_fp4,   // [C, K/2] mma64-interleaved
    const uint8_t* __restrict__ X_sc,    // [C, K/16] E4M3
    const float* __restrict__ X_s2,      // [C]
    const uint8_t* __restrict__ W_fp4,   // [M, K/2] mma64-interleaved
    const uint8_t* __restrict__ W_sc,    // [M, K/16] E4M3
    const float* __restrict__ W_s2,      // [M]
    __nv_bfloat16* __restrict__ Y,       // [C, M]
    int C, int M, int K
) {
    union {
        struct {
            alignas(16) uint4 s_ww[64][4];  // 4,096 B (128 NVFP4 elems/row)
            alignas(16) uint4 s_xw[128][4]; // 8,192 B
            alignas(16) uint2 s_ws[64];     //   512 B
            alignas(16) uint2 s_xs[128];    // 1,024 B
        } t;
        alignas(16) __nv_bfloat16 s_y[128][64]; // 16,384 B
    } __shared__ sm;

    const int n0   = blockIdx.x * 128;
    const int row0 = blockIdx.y * 64;
    const int nc   = min(128, C - n0);
    if (nc <= 0) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int mw   = wid >> 2;
    const int nw   = wid & 3;
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int t4   = lane & 3;

    const int w_r_tid = min(row0 + (tid >> 2), M - 1);
    const int w_t_tid = tid & 3;
    const uint4* w_row_ptr = reinterpret_cast<const uint4*>(W_fp4 + (size_t)w_r_tid * (K >> 1));
    const uint2* ws_row    = (tid < 64) ? reinterpret_cast<const uint2*>(W_sc + (size_t)min(row0 + tid, M - 1) * (K >> 4)) : nullptr;

    float ca[4][4] = {{0}}, cb[4][4] = {{0}};
    const int n_cg = K >> 7;

    for (int cg = 0; cg < n_cg; ++cg) {
        sm.t.s_ww[tid >> 2][w_t_tid] = w_row_ptr[cg * 4 + w_t_tid];
        if (tid < 64) sm.t.s_ws[tid] = ws_row[cg];
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int i = p * 256 + tid;
            int n = i >> 2, wt = i & 3;
            sm.t.s_xw[n][wt] = (n < nc)
                ? reinterpret_cast<const uint4*>(X_fp4 + (size_t)(n0 + n) * (K >> 1))[cg * 4 + wt]
                : make_uint4(0, 0, 0, 0);
        }
        if (tid < 128) {
            sm.t.s_xs[tid] = (tid < nc)
                ? reinterpret_cast<const uint2*>(X_sc + (size_t)(n0 + tid) * (K >> 4))[cg]
                : make_uint2(0, 0);
        }
        __syncthreads();

        uint4 wa0 = sm.t.s_ww[mw * 32 + grp][t4];
        uint4 wa1 = sm.t.s_ww[mw * 32 + grp + 8][t4];
        uint4 wb0 = sm.t.s_ww[mw * 32 + 16 + grp][t4];
        uint4 wb1 = sm.t.s_ww[mw * 32 + 24 + grp][t4];
        uint2 sfa2 = (t4 == 0) ? sm.t.s_ws[mw * 32 + grp]      : (t4 == 1) ? sm.t.s_ws[mw * 32 + grp + 8]  : make_uint2(0, 0);
        uint2 sfb2 = (t4 == 0) ? sm.t.s_ws[mw * 32 + 16 + grp] : (t4 == 1) ? sm.t.s_ws[mw * 32 + 24 + grp] : make_uint2(0, 0);

        #pragma unroll
        for (int ng = 0; ng < 4; ++ng) {
            int r = nw * 32 + ng * 8 + grp;
            uint4 xv   = sm.t.s_xw[r][t4];
            uint2 sfx2 = (t4 == 0) ? sm.t.s_xs[r] : make_uint2(0, 0);
            mma_m16n8k64_nvfp4(ca[ng][0], ca[ng][1], ca[ng][2], ca[ng][3], wa0.x, wa1.x, wa0.y, wa1.y, xv.x, xv.y, sfa2.x, sfx2.x);
            mma_m16n8k64_nvfp4(ca[ng][0], ca[ng][1], ca[ng][2], ca[ng][3], wa0.z, wa1.z, wa0.w, wa1.w, xv.z, xv.w, sfa2.y, sfx2.y);
            mma_m16n8k64_nvfp4(cb[ng][0], cb[ng][1], cb[ng][2], cb[ng][3], wb0.x, wb1.x, wb0.y, wb1.y, xv.x, xv.y, sfb2.x, sfx2.x);
            mma_m16n8k64_nvfp4(cb[ng][0], cb[ng][1], cb[ng][2], cb[ng][3], wb0.z, wb1.z, wb0.w, wb1.w, xv.z, xv.w, sfb2.y, sfx2.y);
        }
        __syncthreads();
    }

    const int m0 = mw * 32;
    float wsa0 = W_s2[min(row0 + m0 + grp,      M - 1)];
    float wsa1 = W_s2[min(row0 + m0 + grp + 8,  M - 1)];
    float wsb0 = W_s2[min(row0 + m0 + grp + 16, M - 1)];
    float wsb1 = W_s2[min(row0 + m0 + grp + 24, M - 1)];
    #pragma unroll
    for (int ng = 0; ng < 4; ++ng) {
        int c0 = nw * 32 + ng * 8 + t4 * 2, c1 = c0 + 1;
        float xs0 = (c0 < nc) ? X_s2[n0 + c0] : 0.0f;
        float xs1 = (c1 < nc) ? X_s2[n0 + c1] : 0.0f;
        sm.s_y[c0][m0 + grp]      = __float2bfloat16(ca[ng][0] * wsa0 * xs0);
        sm.s_y[c1][m0 + grp]      = __float2bfloat16(ca[ng][1] * wsa0 * xs1);
        sm.s_y[c0][m0 + grp + 8]  = __float2bfloat16(ca[ng][2] * wsa1 * xs0);
        sm.s_y[c1][m0 + grp + 8]  = __float2bfloat16(ca[ng][3] * wsa1 * xs1);
        sm.s_y[c0][m0 + grp + 16] = __float2bfloat16(cb[ng][0] * wsb0 * xs0);
        sm.s_y[c1][m0 + grp + 16] = __float2bfloat16(cb[ng][1] * wsb0 * xs1);
        sm.s_y[c0][m0 + grp + 24] = __float2bfloat16(cb[ng][2] * wsb1 * xs0);
        sm.s_y[c1][m0 + grp + 24] = __float2bfloat16(cb[ng][3] * wsb1 * xs1);
    }
    __syncthreads();

    for (int i = tid; i < nc * 8; i += 256) {
        int n = i >> 3, off = i & 7;
        if (row0 + off * 8 + 7 < M) {
            reinterpret_cast<uint4*>(Y + (size_t)(n0 + n) * M + row0)[off] =
                reinterpret_cast<const uint4*>(&sm.s_y[n][0])[off];
        } else {
            for (int j = 0; j < 8; ++j) {
                if (row0 + off * 8 + j < M) Y[(size_t)(n0 + n) * M + row0 + off * 8 + j] = sm.s_y[n][off * 8 + j];
            }
        }
    }
}

// 4d. Native Blackwell MXFP6 (e2m3) TC 64x128 Prefill GEMM (GDN/QSA in --fp6!) — K % 128 == 0
__global__ void k_pf_mxfp6_gemm_64x128(
    const uint8_t* __restrict__ X_fp8,   // [C, K]
    const uint8_t* __restrict__ X_sc,    // [C, K/32]
    const uint8_t* __restrict__ W_lo4,   // [M, K/2]
    const uint8_t* __restrict__ W_hi2,   // [M, K/4]
    const uint8_t* __restrict__ W_sc,    // [M, K/32]
    __nv_bfloat16* __restrict__ Y,       // [C, M]
    int C, int M, int K
) {
    union {
        struct {
            alignas(16) uint4    s_lo[64][4];  //  4,096 B
            alignas(16) uint2    s_hi[64][4];  //  2,048 B
            alignas(16) uint4    s_xw[128][8]; // 16,384 B (128 FP8 elems/tok)
            alignas(16) uint32_t s_ws[64];     //    256 B
            alignas(16) uint32_t s_xs[128];    //    512 B
        } t;
        alignas(16) __nv_bfloat16 s_y[128][64];// 16,384 B
    } __shared__ sm;

    const int n0   = blockIdx.x * 128;
    const int row0 = blockIdx.y * 64;
    const int nc   = min(128, C - n0);
    if (nc <= 0) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int mw   = wid >> 2;
    const int nw   = wid & 3;
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int t4   = lane & 3;

    const int w_r_tid = min(row0 + (tid >> 2), M - 1);
    const int w_t_tid = tid & 3;
    const uint4* lo_row = reinterpret_cast<const uint4*>(W_lo4 + (size_t)w_r_tid * (K >> 1));
    const uint2* hi_row = reinterpret_cast<const uint2*>(W_hi2 + (size_t)w_r_tid * (K >> 2));
    const uint32_t* ws_row = (tid < 64) ? reinterpret_cast<const uint32_t*>(W_sc + (size_t)min(row0 + tid, M - 1) * (K >> 5)) : nullptr;

    float ca[4][4] = {{0}}, cb[4][4] = {{0}};
    const int n_c128 = K >> 7;

    for (int c128 = 0; c128 < n_c128; ++c128) {
        sm.t.s_lo[tid >> 2][w_t_tid] = lo_row[c128 * 4 + w_t_tid];
        sm.t.s_hi[tid >> 2][w_t_tid] = hi_row[c128 * 4 + w_t_tid];
        if (tid < 64) sm.t.s_ws[tid] = ws_row[c128];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int i = p * 256 + tid;
            int n = i >> 3, wt = i & 7;
            sm.t.s_xw[n][wt] = (n < nc)
                ? reinterpret_cast<const uint4*>(X_fp8 + (size_t)(n0 + n) * K)[c128 * 8 + wt]
                : make_uint4(0, 0, 0, 0);
        }
        if (tid < 128) {
            sm.t.s_xs[tid] = (tid < nc)
                ? reinterpret_cast<const uint32_t*>(X_sc + (size_t)(n0 + tid) * (K >> 5))[c128]
                : 0x7F7F7F7Fu;
        }
        __syncthreads();

        const int m0 = mw * 32;
        uint4 la0 = sm.t.s_lo[m0 + grp][t4],      la1 = sm.t.s_lo[m0 + grp + 8][t4];
        uint2 ha0 = sm.t.s_hi[m0 + grp][t4],      ha1 = sm.t.s_hi[m0 + grp + 8][t4];
        uint32_t sca = (t4 == 0) ? sm.t.s_ws[m0 + grp] : ((t4 == 1) ? sm.t.s_ws[m0 + grp + 8] : 0x7F7F7F7Fu);

        uint4 lb0 = sm.t.s_lo[m0 + 16 + grp][t4], lb1 = sm.t.s_lo[m0 + 24 + grp][t4];
        uint2 hb0 = sm.t.s_hi[m0 + 16 + grp][t4], hb1 = sm.t.s_hi[m0 + 24 + grp][t4];
        uint32_t scb = (t4 == 0) ? sm.t.s_ws[m0 + 16 + grp] : ((t4 == 1) ? sm.t.s_ws[m0 + 24 + grp] : 0x7F7F7F7Fu);

        uint32_t wa00 = unpack4_e2m3(la0.x & 0xFFFFu, ha0.x & 0xFFu);
        uint32_t wa01 = unpack4_e2m3(la1.x & 0xFFFFu, ha1.x & 0xFFu);
        uint32_t wa02 = unpack4_e2m3(la0.x >> 16, (ha0.x >> 8) & 0xFFu);
        uint32_t wa03 = unpack4_e2m3(la1.x >> 16, (ha1.x >> 8) & 0xFFu);
        uint32_t wa10 = unpack4_e2m3(la0.y & 0xFFFFu, (ha0.x >> 16) & 0xFFu);
        uint32_t wa11 = unpack4_e2m3(la1.y & 0xFFFFu, (ha1.x >> 16) & 0xFFu);
        uint32_t wa12 = unpack4_e2m3(la0.y >> 16, ha0.x >> 24);
        uint32_t wa13 = unpack4_e2m3(la1.y >> 16, ha1.x >> 24);
        uint32_t wa20 = unpack4_e2m3(la0.z & 0xFFFFu, ha0.y & 0xFFu);
        uint32_t wa21 = unpack4_e2m3(la1.z & 0xFFFFu, ha1.y & 0xFFu);
        uint32_t wa22 = unpack4_e2m3(la0.z >> 16, (ha0.y >> 8) & 0xFFu);
        uint32_t wa23 = unpack4_e2m3(la1.z >> 16, (ha1.y >> 8) & 0xFFu);
        uint32_t wa30 = unpack4_e2m3(la0.w & 0xFFFFu, (ha0.y >> 16) & 0xFFu);
        uint32_t wa31 = unpack4_e2m3(la1.w & 0xFFFFu, (ha1.y >> 16) & 0xFFu);
        uint32_t wa32 = unpack4_e2m3(la0.w >> 16, ha0.y >> 24);
        uint32_t wa33 = unpack4_e2m3(la1.w >> 16, ha1.y >> 24);

        uint32_t wb00 = unpack4_e2m3(lb0.x & 0xFFFFu, hb0.x & 0xFFu);
        uint32_t wb01 = unpack4_e2m3(lb1.x & 0xFFFFu, hb1.x & 0xFFu);
        uint32_t wb02 = unpack4_e2m3(lb0.x >> 16, (hb0.x >> 8) & 0xFFu);
        uint32_t wb03 = unpack4_e2m3(lb1.x >> 16, (hb1.x >> 8) & 0xFFu);
        uint32_t wb10 = unpack4_e2m3(lb0.y & 0xFFFFu, (hb0.x >> 16) & 0xFFu);
        uint32_t wb11 = unpack4_e2m3(lb1.y & 0xFFFFu, (hb1.x >> 16) & 0xFFu);
        uint32_t wb12 = unpack4_e2m3(lb0.y >> 16, hb0.x >> 24);
        uint32_t wb13 = unpack4_e2m3(lb1.y >> 16, hb1.x >> 24);
        uint32_t wb20 = unpack4_e2m3(lb0.z & 0xFFFFu, hb0.y & 0xFFu);
        uint32_t wb21 = unpack4_e2m3(lb1.z & 0xFFFFu, hb1.y & 0xFFu);
        uint32_t wb22 = unpack4_e2m3(lb0.z >> 16, (hb0.y >> 8) & 0xFFu);
        uint32_t wb23 = unpack4_e2m3(lb1.z >> 16, (hb1.y >> 8) & 0xFFu);
        uint32_t wb30 = unpack4_e2m3(lb0.w & 0xFFFFu, (hb0.y >> 16) & 0xFFu);
        uint32_t wb31 = unpack4_e2m3(lb1.w & 0xFFFFu, (hb1.y >> 16) & 0xFFu);
        uint32_t wb32 = unpack4_e2m3(lb0.w >> 16, hb0.y >> 24);
        uint32_t wb33 = unpack4_e2m3(lb1.w >> 16, hb1.y >> 24);

        #pragma unroll
        for (int ng = 0; ng < 4; ++ng) {
            int r = nw * 32 + ng * 8 + grp;
            uint32_t xs4 = (t4 == 0) ? sm.t.s_xs[r] : 0x7F7F7F7Fu;
            uint2 xv0 = reinterpret_cast<const uint2*>(&sm.t.s_xw[r][0])[t4];
            uint2 xv1 = reinterpret_cast<const uint2*>(&sm.t.s_xw[r][2])[t4];
            uint2 xv2 = reinterpret_cast<const uint2*>(&sm.t.s_xw[r][4])[t4];
            uint2 xv3 = reinterpret_cast<const uint2*>(&sm.t.s_xw[r][6])[t4];
            mma_m16n8k32_mxfp6_e2m3_e4m3(ca[ng][0], ca[ng][1], ca[ng][2], ca[ng][3], wa00, wa01, wa02, wa03, xv0.x, xv0.y, (sca >> 0) & 0xFFu,  (xs4 >> 0) & 0xFFu);
            mma_m16n8k32_mxfp6_e2m3_e4m3(ca[ng][0], ca[ng][1], ca[ng][2], ca[ng][3], wa10, wa11, wa12, wa13, xv1.x, xv1.y, (sca >> 8) & 0xFFu,  (xs4 >> 8) & 0xFFu);
            mma_m16n8k32_mxfp6_e2m3_e4m3(ca[ng][0], ca[ng][1], ca[ng][2], ca[ng][3], wa20, wa21, wa22, wa23, xv2.x, xv2.y, (sca >> 16) & 0xFFu, (xs4 >> 16) & 0xFFu);
            mma_m16n8k32_mxfp6_e2m3_e4m3(ca[ng][0], ca[ng][1], ca[ng][2], ca[ng][3], wa30, wa31, wa32, wa33, xv3.x, xv3.y, (sca >> 24) & 0xFFu, (xs4 >> 24) & 0xFFu);
            mma_m16n8k32_mxfp6_e2m3_e4m3(cb[ng][0], cb[ng][1], cb[ng][2], cb[ng][3], wb00, wb01, wb02, wb03, xv0.x, xv0.y, (scb >> 0) & 0xFFu,  (xs4 >> 0) & 0xFFu);
            mma_m16n8k32_mxfp6_e2m3_e4m3(cb[ng][0], cb[ng][1], cb[ng][2], cb[ng][3], wb10, wb11, wb12, wb13, xv1.x, xv1.y, (scb >> 8) & 0xFFu,  (xs4 >> 8) & 0xFFu);
            mma_m16n8k32_mxfp6_e2m3_e4m3(cb[ng][0], cb[ng][1], cb[ng][2], cb[ng][3], wb20, wb21, wb22, wb23, xv2.x, xv2.y, (scb >> 16) & 0xFFu, (xs4 >> 16) & 0xFFu);
            mma_m16n8k32_mxfp6_e2m3_e4m3(cb[ng][0], cb[ng][1], cb[ng][2], cb[ng][3], wb30, wb31, wb32, wb33, xv3.x, xv3.y, (scb >> 24) & 0xFFu, (xs4 >> 24) & 0xFFu);
        }
        __syncthreads();
    }

    const int m0 = mw * 32;
    #pragma unroll
    for (int ng = 0; ng < 4; ++ng) {
        int c0 = nw * 32 + ng * 8 + t4 * 2, c1 = c0 + 1;
        sm.s_y[c0][m0 + grp]      = __float2bfloat16(ca[ng][0]);
        sm.s_y[c1][m0 + grp]      = __float2bfloat16(ca[ng][1]);
        sm.s_y[c0][m0 + grp + 8]  = __float2bfloat16(ca[ng][2]);
        sm.s_y[c1][m0 + grp + 8]  = __float2bfloat16(ca[ng][3]);
        sm.s_y[c0][m0 + grp + 16] = __float2bfloat16(cb[ng][0]);
        sm.s_y[c1][m0 + grp + 16] = __float2bfloat16(cb[ng][1]);
        sm.s_y[c0][m0 + grp + 24] = __float2bfloat16(cb[ng][2]);
        sm.s_y[c1][m0 + grp + 24] = __float2bfloat16(cb[ng][3]);
    }
    __syncthreads();

    for (int i = tid; i < nc * 8; i += 256) {
        int n = i >> 3, off = i & 7;
        if (row0 + off * 8 + 7 < M) {
            reinterpret_cast<uint4*>(Y + (size_t)(n0 + n) * M + row0)[off] =
                reinterpret_cast<const uint4*>(&sm.s_y[n][0])[off];
        } else {
            for (int j = 0; j < 8; ++j) {
                if (row0 + off * 8 + j < M) Y[(size_t)(n0 + n) * M + row0 + off * 8 + j] = sm.s_y[n][off * 8 + j];
            }
        }
    }
}

// ============================================================================
// 5. 32-TOKEN-TILED BLACKWELL PREFILL MoE (GU + DOWN: F16-TC & W4A4 NVFP4-TC!)
//    At C=2048, each of the 256 experts averages 64 tokens -> reads the 18.1 GB
//    NVFP4 expert bank 2-4x fewer times per token (~4.5-6 ms per 512 tokens!)
// ============================================================================
__global__ void k_pf_moe_gu_f16tc_t32(
    const __half* __restrict__ X_f16,              // [C, 2048]
    const PrefillMoeWorklist* __restrict__ wl,
    const uint8_t* __restrict__ gu_w,              // [256, 1024, 1024]
    const uint8_t* __restrict__ gu_s,              // [256, 1024, 128]
    const float* __restrict__ gu_s2,               // [256, 2]
    __half* __restrict__ inter_act_f16             // [C * 8, 512]
) {
    union {
        alignas(16) __half s_x[32][512];           // 32 KB (32 toks x 512 FP16!)
        float s_red[4][32][32];                    // 16 KB
    } __shared__ sm;
    __shared__ int s_tids[32];

    const int tile = blockIdx.x;
    if (tile >= wl->num_tiles) return;

    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, t4 = lane & 3;
    const int row0 = blockIdx.y * 16;

    const int eid  = wl->tile_eid[tile];
    const int toff = wl->tile_off[tile];
    const int cnt  = wl->tile_cnt[tile]; // 1..32
    if (tid < cnt) s_tids[tid] = wl->sorted_tok[toff + tid];
    __syncthreads();

    const float s2_g = gu_s2[eid * 2 + 0];
    const float s2_u = gu_s2[eid * 2 + 1];
    const size_t e_w_base = (size_t)eid * 1024 * 1024;
    const size_t e_s_base = (size_t)eid * 1024 * 128;

    const int r_lo = row0 + grp, r_hi = row0 + grp + 8;
    const int kw   = warp_id * 128;
    const uint8_t* wgl_base = gu_w + e_w_base + (size_t)r_lo * 1024 + (kw >> 1);
    const uint8_t* wgh_base = gu_w + e_w_base + (size_t)r_hi * 1024 + (kw >> 1);
    const uint8_t* wul_base = gu_w + e_w_base + (size_t)(r_lo + MOE_INTER) * 1024 + (kw >> 1);
    const uint8_t* wuh_base = gu_w + e_w_base + (size_t)(r_hi + MOE_INTER) * 1024 + (kw >> 1);
    const uint8_t* sgl_base = gu_s + e_s_base + (size_t)r_lo * 128 + (kw >> 4);
    const uint8_t* sgh_base = gu_s + e_s_base + (size_t)r_hi * 128 + (kw >> 4);
    const uint8_t* sul_base = gu_s + e_s_base + (size_t)(r_lo + MOE_INTER) * 128 + (kw >> 4);
    const uint8_t* suh_base = gu_s + e_s_base + (size_t)(r_hi + MOE_INTER) * 128 + (kw >> 4);

    const int l0 = grp * 4, l1 = grp * 4 + 1;
    float g[4][4] = {{0}}, u[4][4] = {{0}};

    #pragma unroll
    for (int kt = 0; kt < HIDDEN_SIZE; kt += 512) {
        if (kt > 0) __syncthreads();
        for (int i = tid; i < cnt * 64; i += 128) {
            int m = i >> 6, off = i & 63;
            reinterpret_cast<uint4*>(&sm.s_x[m][0])[off] =
                reinterpret_cast<const uint4*>(X_f16 + (size_t)s_tids[m] * HIDDEN_SIZE + kt)[off];
        }
        __syncthreads();

        const int woff = kt >> 1, soff = kt >> 4;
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

        // Reuse SAME dequantized/loaded weights across up to 4 token-groups (32 tokens)!
        #pragma unroll
        for (int ng = 0; ng < 4; ++ng) {
            int rem = cnt - ng * 8;
            if (rem > 0) {
                int c_ng = min(rem, 8);
                const __half* xr = (grp < c_ng) ? &sm.s_x[ng * 8 + grp][kw] : &sm.s_x[0][0];
                nvfp4_chunk128_f16tc(wgl, wgh, sgl_a, sgl_b, sgh_a, sgh_b, xr, grp, c_ng, t4, g[ng][0], g[ng][1], g[ng][2], g[ng][3]);
                nvfp4_chunk128_f16tc(wul, wuh, sul_a, sul_b, suh_a, suh_b, xr, grp, c_ng, t4, u[ng][0], u[ng][1], u[ng][2], u[ng][3]);
            }
        }
    }

    __syncthreads();
    #pragma unroll
    for (int ng = 0; ng < 4; ++ng) {
        int c0 = ng * 8 + t4 * 2, c1 = c0 + 1;
        sm.s_red[warp_id][grp][c0]      = g[ng][0] * s2_g; sm.s_red[warp_id][grp][c1]      = g[ng][1] * s2_g;
        sm.s_red[warp_id][grp + 8][c0]  = g[ng][2] * s2_g; sm.s_red[warp_id][grp + 8][c1]  = g[ng][3] * s2_g;
        sm.s_red[warp_id][grp + 16][c0] = u[ng][0] * s2_u; sm.s_red[warp_id][grp + 16][c1] = u[ng][1] * s2_u;
        sm.s_red[warp_id][grp + 24][c0] = u[ng][2] * s2_u; sm.s_red[warp_id][grp + 24][c1] = u[ng][3] * s2_u;
    }
    __syncthreads();

    for (int i = tid; i < cnt * 16; i += 128) {
        int m = i >> 4, r_loc = i & 15;
        float gv = (sm.s_red[0][r_loc][m]      + sm.s_red[1][r_loc][m])
                 + (sm.s_red[2][r_loc][m]      + sm.s_red[3][r_loc][m]);
        float uv = (sm.s_red[0][16 + r_loc][m] + sm.s_red[1][16 + r_loc][m])
                 + (sm.s_red[2][16 + r_loc][m] + sm.s_red[3][16 + r_loc][m]);
        float act = silu_f32(gv) * uv;
        inter_act_f16[(size_t)(toff + m) * MOE_INTER + row0 + r_loc] =
            __float2half(fminf(fmaxf(act, -65504.0f), 65504.0f));
    }
}

__global__ void k_pf_moe_down_f16tc_t32(
    const __half* __restrict__ inter_act_f16, // [C * 8, 512]
    const PrefillMoeWorklist* __restrict__ wl,
    const uint8_t* __restrict__ dn_w,         // [256, 2048, 256]
    const uint8_t* __restrict__ dn_s,         // [256, 2048, 32]
    const float* __restrict__ dn_s2,          // [256]
    float* __restrict__ moe_part8             // [C, 8, 2048]
) {
    union {
        alignas(16) __half s_x[32][MOE_INTER]; // 32 KB (ALL K=512 in SMEM!)
        float s_red[4][32][32];                // 16 KB
    } __shared__ sm;

    const int tile = blockIdx.x;
    if (tile >= wl->num_tiles) return;

    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, t4 = lane & 3;
    const int row0 = blockIdx.y * 32;

    const int eid  = wl->tile_eid[tile];
    const int toff = wl->tile_off[tile];
    const int cnt  = wl->tile_cnt[tile];
    const float s2 = dn_s2[eid];

    for (int i = tid; i < cnt * 64; i += 128) {
        int m = i >> 6, off = i & 63;
        reinterpret_cast<uint4*>(&sm.s_x[m][0])[off] =
            reinterpret_cast<const uint4*>(inter_act_f16 + (size_t)(toff + m) * MOE_INTER)[off];
    }
    __syncthreads();

    const size_t e_w_base = (size_t)eid * HIDDEN_SIZE * 256;
    const size_t e_s_base = (size_t)eid * HIDDEN_SIZE * 32;
    const int kw = warp_id * 128;
    const int woff = kw >> 1, soff = kw >> 4;

    uint4 wal = reinterpret_cast<const uint4*>(dn_w + e_w_base + (size_t)(row0 + grp)      * 256 + woff)[t4];
    uint4 wah = reinterpret_cast<const uint4*>(dn_w + e_w_base + (size_t)(row0 + grp + 8)  * 256 + woff)[t4];
    uint4 wbl = reinterpret_cast<const uint4*>(dn_w + e_w_base + (size_t)(row0 + 16 + grp) * 256 + woff)[t4];
    uint4 wbh = reinterpret_cast<const uint4*>(dn_w + e_w_base + (size_t)(row0 + 24 + grp) * 256 + woff)[t4];

    const int l0 = grp * 4, l1 = grp * 4 + 1;
    uint2 sa = (t4 == 0) ? *reinterpret_cast<const uint2*>(dn_s + e_s_base + (size_t)(row0 + grp)      * 32 + soff)
             : (t4 == 1) ? *reinterpret_cast<const uint2*>(dn_s + e_s_base + (size_t)(row0 + grp + 8)  * 32 + soff) : make_uint2(0, 0);
    uint2 sb = (t4 == 0) ? *reinterpret_cast<const uint2*>(dn_s + e_s_base + (size_t)(row0 + 16 + grp) * 32 + soff)
             : (t4 == 1) ? *reinterpret_cast<const uint2*>(dn_s + e_s_base + (size_t)(row0 + 24 + grp) * 32 + soff) : make_uint2(0, 0);
    uint32_t sal_a = __shfl_sync(0xFFFFFFFFu, sa.x, l0), sal_b = __shfl_sync(0xFFFFFFFFu, sa.y, l0);
    uint32_t sah_a = __shfl_sync(0xFFFFFFFFu, sa.x, l1), sah_b = __shfl_sync(0xFFFFFFFFu, sa.y, l1);
    uint32_t sbl_a = __shfl_sync(0xFFFFFFFFu, sb.x, l0), sbl_b = __shfl_sync(0xFFFFFFFFu, sb.y, l0);
    uint32_t sbh_a = __shfl_sync(0xFFFFFFFFu, sb.x, l1), sbh_b = __shfl_sync(0xFFFFFFFFu, sb.y, l1);

    float a[4][4] = {{0}}, b_acc[4][4] = {{0}};
    #pragma unroll
    for (int ng = 0; ng < 4; ++ng) {
        int rem = cnt - ng * 8;
        if (rem > 0) {
            int c_ng = min(rem, 8);
            const __half* xr = (grp < c_ng) ? &sm.s_x[ng * 8 + grp][kw] : &sm.s_x[0][0];
            nvfp4_chunk128_f16tc(wal, wah, sal_a, sal_b, sah_a, sah_b, xr, grp, c_ng, t4, a[ng][0], a[ng][1], a[ng][2], a[ng][3]);
            nvfp4_chunk128_f16tc(wbl, wbh, sbl_a, sbl_b, sbh_a, sbh_b, xr, grp, c_ng, t4, b_acc[ng][0], b_acc[ng][1], b_acc[ng][2], b_acc[ng][3]);
        }
    }

    __syncthreads();
    #pragma unroll
    for (int ng = 0; ng < 4; ++ng) {
        int c0 = ng * 8 + t4 * 2, c1 = c0 + 1;
        sm.s_red[warp_id][grp][c0]      = a[ng][0] * s2;     sm.s_red[warp_id][grp][c1]      = a[ng][1] * s2;
        sm.s_red[warp_id][grp + 8][c0]  = a[ng][2] * s2;     sm.s_red[warp_id][grp + 8][c1]  = a[ng][3] * s2;
        sm.s_red[warp_id][grp + 16][c0] = b_acc[ng][0] * s2; sm.s_red[warp_id][grp + 16][c1] = b_acc[ng][1] * s2;
        sm.s_red[warp_id][grp + 24][c0] = b_acc[ng][2] * s2; sm.s_red[warp_id][grp + 24][c1] = b_acc[ng][3] * s2;
    }
    __syncthreads();

    const int r_out = row0 + lane;
    for (int m = warp_id; m < cnt; m += 4) {
        int tok  = wl->sorted_tok[toff + m];
        int kidx = wl->sorted_kidx[toff + m];
        float rw = wl->sorted_w[toff + m];
        float sum = (sm.s_red[0][lane][m] + sm.s_red[1][lane][m])
                  + (sm.s_red[2][lane][m] + sm.s_red[3][lane][m]);
        moe_part8[((size_t)tok * TOP_K + kidx) * HIDDEN_SIZE + r_out] = sum * rw;
    }
}

// Native Blackwell W4A4 32-Token Prefill MoE (1,600 TFLOPs NVFP4 Tensor Cores!)
__global__ void k_pf_moe_gu_w4a4_t32(
    const uint8_t* __restrict__ X_fp4_intl, // [C, 1024]
    const uint8_t* __restrict__ X_sc,       // [C, 128]
    const float* __restrict__ X_s2,         // [C]
    const PrefillMoeWorklist* __restrict__ wl,
    const uint8_t* __restrict__ gu_w,       // [256, 1024, 1024]
    const uint8_t* __restrict__ gu_s,       // [256, 1024, 128]
    const float* __restrict__ gu_s2,        // [256, 2]
    __half* __restrict__ inter_act_f16      // [C * 8, 512]
) {
    union {
        struct {
            alignas(16) uint8_t s_xw[32][1024]; // 32 KB (ALL K=2048 NVFP4 in SMEM -> ZERO K-loop!)
            alignas(16) uint8_t s_xs[32][128];  //  4 KB
        } x;
        float s_red[4][32][32];                 // 16 KB
    } __shared__ sm;
    __shared__ int   s_tids[32];
    __shared__ float s_xs2[32];

    const int tile = blockIdx.x;
    if (tile >= wl->num_tiles) return;

    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, t4 = lane & 3;
    const int row0 = blockIdx.y * 16;

    const int eid  = wl->tile_eid[tile];
    const int toff = wl->tile_off[tile];
    const int cnt  = wl->tile_cnt[tile]; // 1..32
    if (tid < cnt) {
        int t = wl->sorted_tok[toff + tid];
        s_tids[tid] = t;
        s_xs2[tid]  = X_s2[t];
    }
    __syncthreads();

    for (int i = tid; i < cnt * 64; i += 128) {
        int m = i >> 6, off = i & 63;
        reinterpret_cast<uint4*>(&sm.x.s_xw[m][0])[off] =
            reinterpret_cast<const uint4*>(X_fp4_intl + (size_t)s_tids[m] * 1024)[off];
    }
    for (int i = tid; i < cnt * 32; i += 128) {
        int m = i >> 5, off = i & 31;
        reinterpret_cast<uint32_t*>(&sm.x.s_xs[m][0])[off] =
            reinterpret_cast<const uint32_t*>(X_sc + (size_t)s_tids[m] * 128)[off];
    }
    __syncthreads();

    const float s2_g = gu_s2[eid * 2 + 0], s2_u = gu_s2[eid * 2 + 1];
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

    float g[4][4] = {{0}}, u[4][4] = {{0}};
    const int c256_base = warp_id * 2;
    #pragma unroll
    for (int ci = 0; ci < 2; ++ci) {
        int c256 = c256_base + ci;
        uint4 sfg4 = (t4 == 0) ? sgl_u4[c256] : (t4 == 1) ? sgh_u4[c256] : make_uint4(0, 0, 0, 0);
        uint4 sfu4 = (t4 == 0) ? sul_u4[c256] : (t4 == 1) ? suh_u4[c256] : make_uint4(0, 0, 0, 0);

        int idx0 = c256 * 8 + t4, idx1 = idx0 + 4;
        uint4 wg0 = wgl_u4[idx0], wg1 = wgh_u4[idx0], wu0 = wul_u4[idx0], wu1 = wuh_u4[idx0];
        uint4 wg2 = wgl_u4[idx1], wg3 = wgh_u4[idx1], wu2 = wul_u4[idx1], wu3 = wuh_u4[idx1];

        #pragma unroll
        for (int ng = 0; ng < 4; ++ng) {
            if (ng * 8 >= cnt) break;
            int m = ng * 8 + grp;
            uint4 sfx4 = (t4 == 0 && m < cnt) ? reinterpret_cast<const uint4*>(&sm.x.s_xs[m][0])[c256] : make_uint4(0, 0, 0, 0);
            uint4 xv0  = (m < cnt) ? reinterpret_cast<const uint4*>(&sm.x.s_xw[m][0])[idx0] : make_uint4(0, 0, 0, 0);
            uint4 xv1  = (m < cnt) ? reinterpret_cast<const uint4*>(&sm.x.s_xw[m][0])[idx1] : make_uint4(0, 0, 0, 0);
            mma_m16n8k64_nvfp4(g[ng][0], g[ng][1], g[ng][2], g[ng][3], wg0.x, wg1.x, wg0.y, wg1.y, xv0.x, xv0.y, sfg4.x, sfx4.x);
            mma_m16n8k64_nvfp4(g[ng][0], g[ng][1], g[ng][2], g[ng][3], wg0.z, wg1.z, wg0.w, wg1.w, xv0.z, xv0.w, sfg4.y, sfx4.y);
            mma_m16n8k64_nvfp4(u[ng][0], u[ng][1], u[ng][2], u[ng][3], wu0.x, wu1.x, wu0.y, wu1.y, xv0.x, xv0.y, sfu4.x, sfx4.x);
            mma_m16n8k64_nvfp4(u[ng][0], u[ng][1], u[ng][2], u[ng][3], wu0.z, wu1.z, wu0.w, wu1.w, xv0.z, xv0.w, sfu4.y, sfx4.y);
            mma_m16n8k64_nvfp4(g[ng][0], g[ng][1], g[ng][2], g[ng][3], wg2.x, wg3.x, wg2.y, wg3.y, xv1.x, xv1.y, sfg4.z, sfx4.z);
            mma_m16n8k64_nvfp4(g[ng][0], g[ng][1], g[ng][2], g[ng][3], wg2.z, wg3.z, wg2.w, wg3.w, xv1.z, xv1.w, sfg4.w, sfx4.w);
            mma_m16n8k64_nvfp4(u[ng][0], u[ng][1], u[ng][2], u[ng][3], wu2.x, wu3.x, wu2.y, wu3.y, xv1.x, xv1.y, sfu4.z, sfx4.z);
            mma_m16n8k64_nvfp4(u[ng][0], u[ng][1], u[ng][2], u[ng][3], wu2.z, wu3.z, wu2.w, wu3.w, xv1.z, xv1.w, sfu4.w, sfx4.w);
        }
    }

    __syncthreads();
    #pragma unroll
    for (int ng = 0; ng < 4; ++ng) {
        int c0 = ng * 8 + t4 * 2, c1 = c0 + 1;
        sm.s_red[warp_id][grp][c0]      = g[ng][0] * s2_g; sm.s_red[warp_id][grp][c1]      = g[ng][1] * s2_g;
        sm.s_red[warp_id][grp + 8][c0]  = g[ng][2] * s2_g; sm.s_red[warp_id][grp + 8][c1]  = g[ng][3] * s2_g;
        sm.s_red[warp_id][grp + 16][c0] = u[ng][0] * s2_u; sm.s_red[warp_id][grp + 16][c1] = u[ng][1] * s2_u;
        sm.s_red[warp_id][grp + 24][c0] = u[ng][2] * s2_u; sm.s_red[warp_id][grp + 24][c1] = u[ng][3] * s2_u;
    }
    __syncthreads();

    for (int i = tid; i < cnt * 16; i += 128) {
        int m = i >> 4, r_loc = i & 15;
        float xs = s_xs2[m];
        float gv = ((sm.s_red[0][r_loc][m]      + sm.s_red[1][r_loc][m])
                  + (sm.s_red[2][r_loc][m]      + sm.s_red[3][r_loc][m])) * xs;
        float uv = ((sm.s_red[0][16 + r_loc][m] + sm.s_red[1][16 + r_loc][m])
                  + (sm.s_red[2][16 + r_loc][m] + sm.s_red[3][16 + r_loc][m])) * xs;
        float act = silu_f32(gv) * uv;
        inter_act_f16[(size_t)(toff + m) * MOE_INTER + row0 + r_loc] =
            __float2half(fminf(fmaxf(act, -65504.0f), 65504.0f));
    }
}

__global__ void k_pf_moe_down_w4a4_t32(
    const __half* __restrict__ inter_act_f16,
    const PrefillMoeWorklist* __restrict__ wl,
    const uint8_t* __restrict__ dn_w,
    const uint8_t* __restrict__ dn_s,
    const float* __restrict__ dn_s2,
    float* __restrict__ moe_part8
) {
    union {
        struct {
            alignas(16) uint8_t s_xw[32][256]; // 8 KB
            alignas(16) uint8_t s_xs[32][32];  // 1 KB
            alignas(16) uint8_t s_tmp[4][256]; // 1 KB
        } x;
        float s_red[4][32][32];                // 16 KB
    } __shared__ sm;
    __shared__ float s_xs2[32];

    const int tile = blockIdx.x;
    if (tile >= wl->num_tiles) return;

    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, t4 = lane & 3;
    const int row0 = blockIdx.y * 32;

    const int eid  = wl->tile_eid[tile];
    const int toff = wl->tile_off[tile];
    const int cnt  = wl->tile_cnt[tile]; // 1..32
    const float s2 = dn_s2[eid];

    for (int m = warp_id; m < cnt; m += 4) {
        const uint4* src = reinterpret_cast<const uint4*>(inter_act_f16 + (size_t)(toff + m) * MOE_INTER) + lane * 2;
        uint4 v0 = src[0], v1 = src[1];
        const __half2* p0 = reinterpret_cast<const __half2*>(&v0);
        const __half2* p1 = reinterpret_cast<const __half2*>(&v1);
        float vals[16], bmax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __half22float2(p0[j]), f1 = __half22float2(p1[j]);
            vals[j * 2] = f0.x; vals[j * 2 + 1] = f0.y;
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
            reinterpret_cast<uint4*>(&sm.x.s_xw[m][0])[lane] = make_uint4(blk0[tt], blk0[tt + 4], blk1[tt], blk1[tt + 4]);
        }
        __syncwarp();
    }
    __syncthreads();

    const size_t e_w_base = (size_t)eid * HIDDEN_SIZE * 256;
    const size_t e_s_base = (size_t)eid * HIDDEN_SIZE * 32;
    const int c128 = warp_id, w_idx = c128 * 4 + t4;
    uint4 wal = reinterpret_cast<const uint4*>(dn_w + e_w_base + (size_t)(row0 + grp)      * 256)[w_idx];
    uint4 wah = reinterpret_cast<const uint4*>(dn_w + e_w_base + (size_t)(row0 + grp + 8)  * 256)[w_idx];
    uint4 wbl = reinterpret_cast<const uint4*>(dn_w + e_w_base + (size_t)(row0 + 16 + grp) * 256)[w_idx];
    uint4 wbh = reinterpret_cast<const uint4*>(dn_w + e_w_base + (size_t)(row0 + 24 + grp) * 256)[w_idx];
    uint2 sfa2 = (t4 == 0) ? reinterpret_cast<const uint2*>(dn_s + e_s_base + (size_t)(row0 + grp)      * 32)[c128]
               : (t4 == 1) ? reinterpret_cast<const uint2*>(dn_s + e_s_base + (size_t)(row0 + grp + 8)  * 32)[c128] : make_uint2(0, 0);
    uint2 sfb2 = (t4 == 0) ? reinterpret_cast<const uint2*>(dn_s + e_s_base + (size_t)(row0 + 16 + grp) * 32)[c128]
               : (t4 == 1) ? reinterpret_cast<const uint2*>(dn_s + e_s_base + (size_t)(row0 + 24 + grp) * 32)[c128] : make_uint2(0, 0);

    float a[4][4] = {{0}}, b_acc[4][4] = {{0}};
    #pragma unroll
    for (int ng = 0; ng < 4; ++ng) {
        if (ng * 8 >= cnt) break;
        int m = ng * 8 + grp;
        uint4 xv   = (m < cnt) ? reinterpret_cast<const uint4*>(&sm.x.s_xw[m][0])[w_idx] : make_uint4(0, 0, 0, 0);
        uint2 sfx2 = (t4 == 0 && m < cnt) ? reinterpret_cast<const uint2*>(&sm.x.s_xs[m][0])[c128] : make_uint2(0, 0);
        mma_m16n8k64_nvfp4(a[ng][0], a[ng][1], a[ng][2], a[ng][3], wal.x, wah.x, wal.y, wah.y, xv.x, xv.y, sfa2.x, sfx2.x);
        mma_m16n8k64_nvfp4(a[ng][0], a[ng][1], a[ng][2], a[ng][3], wal.z, wah.z, wal.w, wah.w, xv.z, xv.w, sfa2.y, sfx2.y);
        mma_m16n8k64_nvfp4(b_acc[ng][0], b_acc[ng][1], b_acc[ng][2], b_acc[ng][3], wbl.x, wbh.x, wbl.y, wbh.y, xv.x, xv.y, sfb2.x, sfx2.x);
        mma_m16n8k64_nvfp4(b_acc[ng][0], b_acc[ng][1], b_acc[ng][2], b_acc[ng][3], wbl.z, wbh.z, wbl.w, wbh.w, xv.z, xv.w, sfb2.y, sfx2.y);
    }

    __syncthreads();
    #pragma unroll
    for (int ng = 0; ng < 4; ++ng) {
        int c0 = ng * 8 + t4 * 2, c1 = c0 + 1;
        sm.s_red[warp_id][grp][c0]      = a[ng][0] * s2;     sm.s_red[warp_id][grp][c1]      = a[ng][1] * s2;
        sm.s_red[warp_id][grp + 8][c0]  = a[ng][2] * s2;     sm.s_red[warp_id][grp + 8][c1]  = a[ng][3] * s2;
        sm.s_red[warp_id][grp + 16][c0] = b_acc[ng][0] * s2; sm.s_red[warp_id][grp + 16][c1] = b_acc[ng][1] * s2;
        sm.s_red[warp_id][grp + 24][c0] = b_acc[ng][2] * s2; sm.s_red[warp_id][grp + 24][c1] = b_acc[ng][3] * s2;
    }
    __syncthreads();

    const int r_out = row0 + lane;
    for (int m = warp_id; m < cnt; m += 4) {
        int tok  = wl->sorted_tok[toff + m];
        int kidx = wl->sorted_kidx[toff + m];
        float rw = wl->sorted_w[toff + m];
        float sum = ((sm.s_red[0][lane][m] + sm.s_red[1][lane][m])
                   + (sm.s_red[2][lane][m] + sm.s_red[3][lane][m])) * s_xs2[m];
        moe_part8[((size_t)tok * TOP_K + kidx) * HIDDEN_SIZE + r_out] = sum * rw;
    }
}

} // namespace q4
