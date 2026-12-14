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
#include "kernels_w21.cuh"

namespace q4 {

// ============================================================================
// WAVE 21 PHASE C: PREFILL SPRINT (BEAT 18k+ tok/s @ 8K & ~2x FASTER 128K-1M TTFT!)
//   C1. 64-Row GU + 128-Row Down 16-KB-SMEM High-Occupancy Prefill MoE (4x less X reads!)
//   C2. Parallel 32x32 Schur-Complement GDN WY Prep + 1-Wave V_TILE=32 State&Out (2x less GMEM!)
//   C3. Parallel-Softmax Sink-Seeded Lazy-V FP8/INT4 Tensor-Core QSA Prefill v2 (~2.5x faster!)
// ============================================================================

// ----------------------------------------------------------------------------
// C1a. 64-Row-per-CTA 16-KB-SMEM F16TC Prefill MoE GU (grid.y = 8 vs 32 -> 4x LESS X READS!)
//      Grid:  dim3(max_tiles, MOE_INTER / 64 = 8)
//      Block: 256 threads (8 warps = 4 M-warps [16 gate+16 up each] x 2 K-warps [128 dims each])
//      Peak SMEM = 16.0 KB -> 3-4 CTAs/SM = 24-32 warps/SM (vs 4 warps/SM in Wave 20!)
// ----------------------------------------------------------------------------
__global__ void k_pf_moe_gu_f16tc_t32_r64(
    const __half* __restrict__ X_f16,              // [C, 2048]
    const PrefillMoeWorklist* __restrict__ wl,
    const uint8_t* __restrict__ gu_w,              // [256, 1024, 1024]
    const uint8_t* __restrict__ gu_s,              // [256, 1024, 128]
    const float* __restrict__ gu_s2,               // [256, 2]
    __half* __restrict__ inter_act_f16             // [C * 8, 512]
) {
    union {
        alignas(16) __half s_x[32][256];           // 16,384 B (K_SLICE = 256!)
        alignas(16) float  s_red[4][32][32];       // 16,384 B (kw_id==1 writes, kw_id==0 adds!)
        alignas(16) __half s_out[4][32][16];       //  4,096 B (coalesced epilogue staging!)
    } __shared__ sm;
    __shared__ int s_tids[32];

    const int tile = blockIdx.x;
    if (tile >= wl->num_tiles) return;

    const int tid   = threadIdx.x; // 0..255
    const int wid   = tid >> 5;    // 0..7
    const int mw    = wid >> 1;    // 0..3 (16 gate + 16 up rows each!)
    const int kw_id = wid & 1;     // 0..1 (128 dims each of K_SLICE=256!)
    const int lane  = tid & 31;
    const int grp   = lane >> 2;
    const int t4    = lane & 3;
    const int row0  = blockIdx.y * 64 + mw * 16;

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
    const int kw   = kw_id * 128;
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
    for (int kt = 0; kt < HIDDEN_SIZE; kt += 256) {
        if (kt > 0) __syncthreads();
        // cnt * 32 uint4s loaded cooperatively by 256 threads (<= 4 uint4s/thread!)
        for (int i = tid; i < cnt * 32; i += 256) {
            int m = i >> 5, off = i & 31;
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
    if (kw_id == 1) {
        #pragma unroll
        for (int ng = 0; ng < 4; ++ng) {
            int c0 = ng * 8 + t4 * 2, c1 = c0 + 1;
            sm.s_red[mw][grp][c0]      = g[ng][0]; sm.s_red[mw][grp][c1]      = g[ng][1];
            sm.s_red[mw][grp + 8][c0]  = g[ng][2]; sm.s_red[mw][grp + 8][c1]  = g[ng][3];
            sm.s_red[mw][grp + 16][c0] = u[ng][0]; sm.s_red[mw][grp + 16][c1] = u[ng][1];
            sm.s_red[mw][grp + 24][c0] = u[ng][2]; sm.s_red[mw][grp + 24][c1] = u[ng][3];
        }
    }
    __syncthreads();

    // kw_id == 0 adds sm.s_red[mw] in registers -> SwiGLU -> stage into sm.s_out!
    __half h_act[4][4];
    if (kw_id == 0) {
        #pragma unroll
        for (int ng = 0; ng < 4; ++ng) {
            int c0 = ng * 8 + t4 * 2, c1 = c0 + 1;
            float g0 = (g[ng][0] + sm.s_red[mw][grp][c0])     * s2_g;
            float g1 = (g[ng][1] + sm.s_red[mw][grp][c1])     * s2_g;
            float g2 = (g[ng][2] + sm.s_red[mw][grp + 8][c0]) * s2_g;
            float g3 = (g[ng][3] + sm.s_red[mw][grp + 8][c1]) * s2_g;
            float u0 = (u[ng][0] + sm.s_red[mw][grp + 16][c0]) * s2_u;
            float u1 = (u[ng][1] + sm.s_red[mw][grp + 16][c1]) * s2_u;
            float u2 = (u[ng][2] + sm.s_red[mw][grp + 24][c0]) * s2_u;
            float u3 = (u[ng][3] + sm.s_red[mw][grp + 24][c1]) * s2_u;
            h_act[ng][0] = __float2half(fminf(fmaxf(silu_f32(g0) * u0, -65504.0f), 65504.0f));
            h_act[ng][1] = __float2half(fminf(fmaxf(silu_f32(g1) * u1, -65504.0f), 65504.0f));
            h_act[ng][2] = __float2half(fminf(fmaxf(silu_f32(g2) * u2, -65504.0f), 65504.0f));
            h_act[ng][3] = __float2half(fminf(fmaxf(silu_f32(g3) * u3, -65504.0f), 65504.0f));
        }
    }
    __syncthreads(); // s_red is now DEAD -> reuse as s_out[4][32][16]!
    if (kw_id == 0) {
        #pragma unroll
        for (int ng = 0; ng < 4; ++ng) {
            int c0 = ng * 8 + t4 * 2, c1 = c0 + 1;
            sm.s_out[mw][c0][grp]     = h_act[ng][0];
            sm.s_out[mw][c1][grp]     = h_act[ng][1];
            sm.s_out[mw][c0][grp + 8] = h_act[ng][2];
            sm.s_out[mw][c1][grp + 8] = h_act[ng][3];
        }
    }
    __syncthreads();

    // Coalesced 128-bit stores (2 uint4s = 16 __halfs per (mw, m) -> all 256 threads active!)
    const int base_row = blockIdx.y * 64;
    for (int i = tid; i < cnt * 8; i += 256) {
        int m   = i >> 3;        // 0..cnt-1
        int u4i = i & 7;         // 0..7 -> 4 mw x 2 uint4s!
        int mw_i = u4i >> 1;
        int half_i = u4i & 1;
        reinterpret_cast<uint4*>(inter_act_f16 + (size_t)(toff + m) * MOE_INTER + base_row + mw_i * 16)[half_i] =
            reinterpret_cast<const uint4*>(&sm.s_out[mw_i][m][0])[half_i];
    }
}

// ----------------------------------------------------------------------------
// C1b. 128-Row-per-CTA 16-KB-SMEM F16TC Prefill MoE Down (grid.y = 16 vs 64 -> 4x LESS READS!)
//      Grid:  dim3(max_tiles, HIDDEN_SIZE / 128 = 16)
//      Block: 256 threads (8 warps = 4 M-warps [32 rows each] x 2 K-warps [128 dims each])
//      Peak SMEM = 16.0 KB -> 3-4 CTAs/SM = 24-32 warps/SM!
// ----------------------------------------------------------------------------
__global__ void k_pf_moe_down_f16tc_t32_r128(
    const __half* __restrict__ inter_act_f16, // [C * 8, 512]
    const PrefillMoeWorklist* __restrict__ wl,
    const uint8_t* __restrict__ dn_w,         // [256, 2048, 256]
    const uint8_t* __restrict__ dn_s,         // [256, 2048, 32]
    const float* __restrict__ dn_s2,          // [256]
    float* __restrict__ moe_part8             // [C, 8, 2048]
) {
    union {
        alignas(16) __half s_x[32][256];      // 16,384 B (K_SLICE = 256, 2 iters for K=512!)
        alignas(16) float  s_red[4][32][32];  // 16,384 B
    } __shared__ sm;

    const int tile = blockIdx.x;
    if (tile >= wl->num_tiles) return;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int mw    = wid >> 1;    // 0..3 (32 output rows each -> 128 rows/CTA!)
    const int kw_id = wid & 1;     // 0..1
    const int lane  = tid & 31;
    const int grp   = lane >> 2;
    const int t4    = lane & 3;
    const int row0  = blockIdx.y * 128 + mw * 32;

    const int eid  = wl->tile_eid[tile];
    const int toff = wl->tile_off[tile];
    const int cnt  = wl->tile_cnt[tile];
    const float s2 = dn_s2[eid];

    const size_t e_w_base = (size_t)eid * HIDDEN_SIZE * 256;
    const size_t e_s_base = (size_t)eid * HIDDEN_SIZE * 32;
    const int kw = kw_id * 128;
    const int l0 = grp * 4, l1 = grp * 4 + 1;

    float a[4][4] = {{0}}, b_acc[4][4] = {{0}};

    #pragma unroll
    for (int kt = 0; kt < MOE_INTER; kt += 256) {
        if (kt > 0) __syncthreads();
        for (int i = tid; i < cnt * 32; i += 256) {
            int m = i >> 5, off = i & 31;
            reinterpret_cast<uint4*>(&sm.s_x[m][0])[off] =
                reinterpret_cast<const uint4*>(inter_act_f16 + (size_t)(toff + m) * MOE_INTER + kt)[off];
        }
        __syncthreads();

        const int woff = (kt + kw) >> 1, soff = (kt + kw) >> 4;
        uint4 wal = reinterpret_cast<const uint4*>(dn_w + e_w_base + (size_t)(row0 + grp)      * 256 + woff)[t4];
        uint4 wah = reinterpret_cast<const uint4*>(dn_w + e_w_base + (size_t)(row0 + grp + 8)  * 256 + woff)[t4];
        uint4 wbl = reinterpret_cast<const uint4*>(dn_w + e_w_base + (size_t)(row0 + 16 + grp) * 256 + woff)[t4];
        uint4 wbh = reinterpret_cast<const uint4*>(dn_w + e_w_base + (size_t)(row0 + 24 + grp) * 256 + woff)[t4];

        uint2 sa = (t4 == 0) ? *reinterpret_cast<const uint2*>(dn_s + e_s_base + (size_t)(row0 + grp)      * 32 + soff)
                 : (t4 == 1) ? *reinterpret_cast<const uint2*>(dn_s + e_s_base + (size_t)(row0 + grp + 8)  * 32 + soff) : make_uint2(0, 0);
        uint2 sb = (t4 == 0) ? *reinterpret_cast<const uint2*>(dn_s + e_s_base + (size_t)(row0 + 16 + grp) * 32 + soff)
                 : (t4 == 1) ? *reinterpret_cast<const uint2*>(dn_s + e_s_base + (size_t)(row0 + 24 + grp) * 32 + soff) : make_uint2(0, 0);
        uint32_t sal_a = __shfl_sync(0xFFFFFFFFu, sa.x, l0), sal_b = __shfl_sync(0xFFFFFFFFu, sa.y, l0);
        uint32_t sah_a = __shfl_sync(0xFFFFFFFFu, sa.x, l1), sah_b = __shfl_sync(0xFFFFFFFFu, sa.y, l1);
        uint32_t sbl_a = __shfl_sync(0xFFFFFFFFu, sb.x, l0), sbl_b = __shfl_sync(0xFFFFFFFFu, sb.y, l0);
        uint32_t sbh_a = __shfl_sync(0xFFFFFFFFu, sb.x, l1), sbh_b = __shfl_sync(0xFFFFFFFFu, sb.y, l1);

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
    }

    __syncthreads();
    if (kw_id == 1) {
        #pragma unroll
        for (int ng = 0; ng < 4; ++ng) {
            int c0 = ng * 8 + t4 * 2, c1 = c0 + 1;
            sm.s_red[mw][grp][c0]      = a[ng][0];     sm.s_red[mw][grp][c1]      = a[ng][1];
            sm.s_red[mw][grp + 8][c0]  = a[ng][2];     sm.s_red[mw][grp + 8][c1]  = a[ng][3];
            sm.s_red[mw][grp + 16][c0] = b_acc[ng][0]; sm.s_red[mw][grp + 16][c1] = b_acc[ng][1];
            sm.s_red[mw][grp + 24][c0] = b_acc[ng][2]; sm.s_red[mw][grp + 24][c1] = b_acc[ng][3];
        }
    }
    __syncthreads();
    if (kw_id == 0) {
        #pragma unroll
        for (int ng = 0; ng < 4; ++ng) {
            int c0 = ng * 8 + t4 * 2, c1 = c0 + 1;
            sm.s_red[mw][grp][c0]      = (a[ng][0]     + sm.s_red[mw][grp][c0])      * s2;
            sm.s_red[mw][grp][c1]      = (a[ng][1]     + sm.s_red[mw][grp][c1])      * s2;
            sm.s_red[mw][grp + 8][c0]  = (a[ng][2]     + sm.s_red[mw][grp + 8][c0])  * s2;
            sm.s_red[mw][grp + 8][c1]  = (a[ng][3]     + sm.s_red[mw][grp + 8][c1])  * s2;
            sm.s_red[mw][grp + 16][c0] = (b_acc[ng][0] + sm.s_red[mw][grp + 16][c0]) * s2;
            sm.s_red[mw][grp + 16][c1] = (b_acc[ng][1] + sm.s_red[mw][grp + 16][c1]) * s2;
            sm.s_red[mw][grp + 24][c0] = (b_acc[ng][2] + sm.s_red[mw][grp + 24][c0]) * s2;
            sm.s_red[mw][grp + 24][c1] = (b_acc[ng][3] + sm.s_red[mw][grp + 24][c1]) * s2;
        }
    }
    __syncthreads();

    // Both kw_id=0,1 cooperate: 32 contiguous lanes write 32 contiguous floats per token!
    const int r_out = row0 + lane;
    for (int m = kw_id; m < cnt; m += 2) {
        int tok  = wl->sorted_tok[toff + m];
        int kidx = wl->sorted_kidx[toff + m];
        float rw = wl->sorted_w[toff + m];
        moe_part8[((size_t)tok * TOP_K + kidx) * HIDDEN_SIZE + r_out] = sm.s_red[mw][lane][m] * rw;
    }
}

// ----------------------------------------------------------------------------
// C2. GDN Conv1D + WY Prefill v2:
//     (0) k_pf_gdn_conv1d_save_halo + k_pf_gdn_conv1d_silu_par: 100% bit-exact 2D-parallel
//         4-tap Conv1D+SiLU (1,344 CTAs vs 32 serial CTAs -> ~25x faster, 0 extra VRAM!)
//     (a) k_pf_gdn_wy_prep_v2: Parallel 32x32 Schur-Complement TC Inversion (4x less serial depth!)
//     (b) k_pf_gdn_wy_state_and_out_v2: 1-Wave V_TILE=32 (grid=(32,4)=128 CTAs, 2x less GMEM!)
// ----------------------------------------------------------------------------
// Grid: dim3(GDN_CONV_DIM / 1024 = 8, n_chunks + 1), Block: 128 (8 BF16s/thread via uint4!)
__global__ void k_pf_gdn_conv1d_save_halo(
    const __nv_bfloat16* __restrict__ qkvz,       // [C, 12288]
    const __nv_bfloat16* __restrict__ conv_state, // [3, 8192]
    __nv_bfloat16* __restrict__ halo,             // [n_chunks + 1, 3, 8192]
    int C, int n_chunks
) {
    const int slot = blockIdx.y; // 0..n_chunks
    const int c8   = blockIdx.x * 128 + threadIdx.x; // 0..1023
    if (slot == 0) {
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            reinterpret_cast<uint4*>(halo + ((size_t)0 * 3 + k) * GDN_CONV_DIM)[c8] =
                reinterpret_cast<const uint4*>(conv_state + (size_t)k * GDN_CONV_DIM)[c8];
        }
    } else if (slot < n_chunks) {
        int b0 = slot * 64 - 3;
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            reinterpret_cast<uint4*>(halo + ((size_t)slot * 3 + k) * GDN_CONV_DIM)[c8] =
                reinterpret_cast<const uint4*>(qkvz + (size_t)(b0 + k) * 12288)[c8];
        }
    } else {
        int b0 = C - 3;
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            reinterpret_cast<uint4*>(halo + ((size_t)n_chunks * 3 + k) * GDN_CONV_DIM)[c8] =
                reinterpret_cast<const uint4*>(qkvz + (size_t)(b0 + k) * 12288)[c8];
        }
    }
}

// Grid: dim3(GDN_CONV_DIM / 256 = 32, n_chunks), Block: 128 (2 BF16s/thread -> 128B coalesced/warp!)
__global__ void k_pf_gdn_conv1d_silu_par(
    __nv_bfloat16* __restrict__ qkvz,             // [C, 12288] updated in-place
    const __nv_bfloat16* __restrict__ conv_w,     // [8192, 4]
    const __nv_bfloat16* __restrict__ halo,       // [n_chunks + 1, 3, 8192]
    __nv_bfloat16* __restrict__ conv_state,       // [3, 8192] updated by last chunk only!
    int C, int n_chunks
) {
    const int ch = blockIdx.y; // 0..n_chunks - 1
    const int c2 = blockIdx.x * 128 + threadIdx.x; // 0..4095
    const int c  = c2 * 2;

    uint4 w4 = *reinterpret_cast<const uint4*>(conv_w + (size_t)c * 4);
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w4);
    float2 w01_a = __bfloat1622float2(wp[0]), w23_a = __bfloat1622float2(wp[1]);
    float2 w01_b = __bfloat1622float2(wp[2]), w23_b = __bfloat1622float2(wp[3]);

    float2 h0 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(halo + ((size_t)ch * 3 + 0) * GDN_CONV_DIM)[c2]);
    float2 h1 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(halo + ((size_t)ch * 3 + 1) * GDN_CONV_DIM)[c2]);
    float2 h2 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(halo + ((size_t)ch * 3 + 2) * GDN_CONV_DIM)[c2]);

    const int b0 = ch * 64;
    const int b1 = min(C, b0 + 64);
    for (int b = b0; b < b1; ++b) {
        __nv_bfloat162* ptr = reinterpret_cast<__nv_bfloat162*>(qkvz + (size_t)b * 12288) + c2;
        float2 cur = __bfloat1622float2(*ptr);
        float acc_a = w01_a.x * h0.x + w01_a.y * h1.x + w23_a.x * h2.x + w23_a.y * cur.x;
        float acc_b = w01_b.x * h0.y + w01_b.y * h1.y + w23_b.x * h2.y + w23_b.y * cur.y;
        *ptr = __floats2bfloat162_rn(silu_f32(acc_a), silu_f32(acc_b));
        h0 = h1; h1 = h2; h2 = cur;
    }

    if (ch == n_chunks - 1) {
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            reinterpret_cast<__nv_bfloat162*>(conv_state + (size_t)k * GDN_CONV_DIM)[c2] =
                reinterpret_cast<const __nv_bfloat162*>(halo + ((size_t)n_chunks * 3 + k) * GDN_CONV_DIM)[c2];
        }
    }
}

__global__ void k_pf_gdn_wy_prep_v2(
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
    union {
        struct {
            alignas(16) __nv_bfloat16 s_q[64][132]; // 16,896 B (offset 0)
            alignas(16) __nv_bfloat16 s_k[64][132]; // 16,896 B (offset 16,896)
        } qk;
        struct {
            alignas(16) float         s_A[64][66];  // 16,896 B (offset 0)
            alignas(16) __nv_bfloat16 s_k2[64][132];// 16,896 B (offset 16,896)
        } ak;
        struct {
            alignas(16) float         s_A2[64][66]; // 16,896 B (offset 0)
            alignas(16) float         s_T[64][66];  // 16,896 B (offset 16,896)
        } inv;
        struct {
            alignas(16) __nv_bfloat16 s_T00t[32][34]; //  2,176 B (inside s_A2[0..31]!)
            alignas(16) __nv_bfloat16 s_T11[32][34];  //  2,176 B
            alignas(16) __nv_bfloat16 s_A10[32][34];  //  2,176 B
            alignas(16) __nv_bfloat16 s_Bt[32][34];   //  2,176 B (total = 8,704 B <= 16,896 B!)
            alignas(16) uint8_t       pad_to_16896[16896 - 8704];
            alignas(16) float         s_T_keep[64][66]; // EXACT offset 16,896!
        } schur;
        struct {
            alignas(16) __nv_bfloat16 s_x[64][132]; // 16,896 B (offset 0)
            alignas(16) __nv_bfloat16 s_Tbf[64][68];//  8,704 B (offset 16,896)
        } mm;
    } __shared__ sm;
    __shared__ float s_beta[64];
    __shared__ float s_G[64];

    const int vh = blockIdx.x, ch = blockIdx.y, kh = vh >> 1;
    const int b0 = ch * 64, nb = min(64, C - b0);
    if (nb <= 0) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, t4 = lane & 3;
    const float nA = neg_A[vh], dtb = dt_bias[vh];
    constexpr float Q_SCALE = 0.08838834764831845f;

    // 1. Load & L2-normalize Q, K + beta, G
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
                s_G[t]      = nA * sp;
            }
        } else {
            reinterpret_cast<uint2*>(&sm.qk.s_q[t][0])[lane] = make_uint2(0u, 0u);
            reinterpret_cast<uint2*>(&sm.qk.s_k[t][0])[lane] = make_uint2(0u, 0u);
            if (lane == 0) { s_beta[t] = 0.0f; s_G[t] = 0.0f; }
        }
    }
    __syncthreads();

    if (tid == 0) {
        float acc = 0.0f;
        for (int t = 0; t < nb; ++t) { acc += s_G[t]; s_G[t] = acc; }
        float gl = acc;
        for (int t = nb; t < 64; ++t) s_G[t] = gl;
        G_last[(size_t)vh * n_chunks + ch] = __expf(gl);
    }
    __syncthreads();

    const float G_end = s_G[nb - 1];
    const size_t head_tok_off = (size_t)vh * C_pad + b0;

    // 2. Write Q_scaled, K_scaled, K_be -> W_chunk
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

    // 3. M_qk[64, 64]
    {
        const int r0 = wid * 16, r_lo = r0 + grp, r_hi = r0 + grp + 8;
        const float G_lo = s_G[r_lo], G_hi = s_G[r_hi];
        __nv_bfloat16* mqk_base = M_qk + ((size_t)vh * n_chunks + ch) * 64 * 64;
        #pragma unroll
        for (int nc = 0; nc < 8; ++nc) {
            int c0 = nc * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            if (c0 <= r0 + 15) {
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
    __syncthreads();

    // 4. Strictly lower-triangular A into sm.ak.s_A[64][66]
    {
        const int r0 = wid * 16, r_lo = r0 + grp, r_hi = r0 + grp + 8;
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
    __syncthreads();

    // 5. PARALLEL 32x32 SCHUR-COMPLEMENT INVERSION (4x LESS SERIAL DEPTH + TC T_10!)
    //    Step 5a: Invert T_00 (threads 0..31) AND T_11 (threads 32..63) IN PARALLEL!
    //             Zero top-right block T_01 on threads 64..127 simultaneously!
    if (tid < 32) {
        int s = tid;
        int nb0 = min(32, nb);
        for (int t = 0; t < s; ++t) sm.inv.s_T[t][s] = 0.0f;
        sm.inv.s_T[s][s] = (s < nb0) ? 1.0f : 0.0f;
        for (int t = s + 1; t < nb0; ++t) {
            float acc = 0.0f;
            for (int j = s; j < t; ++j) acc = fmaf(sm.inv.s_A2[t][j], sm.inv.s_T[j][s], acc);
            sm.inv.s_T[t][s] = -acc;
        }
        for (int t = max(s + 1, nb0); t < 32; ++t) sm.inv.s_T[t][s] = 0.0f;
    } else if (tid < 64) {
        int s = tid; // 32..63
        for (int t = 32; t < s; ++t) sm.inv.s_T[t][s] = 0.0f;
        sm.inv.s_T[s][s] = (s < nb) ? 1.0f : 0.0f;
        for (int t = s + 1; t < nb; ++t) {
            float acc = 0.0f;
            for (int j = s; j < t; ++j) acc = fmaf(sm.inv.s_A2[t][j], sm.inv.s_T[j][s], acc);
            sm.inv.s_T[t][s] = -acc;
        }
        for (int t = max(s + 1, nb); t < 64; ++t) sm.inv.s_T[t][s] = 0.0f;
    } else {
        // Zero T_01 [0..31][32..63]
        int idx0 = tid - 64; // 0..63
        for (int i = idx0; i < 32 * 32; i += 64) {
            sm.inv.s_T[i >> 5][32 + (i & 31)] = 0.0f;
        }
    }
    __syncthreads();

    // Step 5b: Stage A_10[32,32] in registers before overwriting s_A2 with sm.schur!
    float a10_reg[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int idx = tid + k * 128; // 0..1023
        a10_reg[k] = sm.inv.s_A2[32 + (idx >> 5)][idx & 31];
    }
    __syncthreads(); // s_A2 is now DEAD -> reuse as sm.schur (s_T_keep untouched!)

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int idx = tid + k * 128;
        int r = idx >> 5, c = idx & 31;
        sm.schur.s_A10[r][c]  = __float2bfloat16(a10_reg[k]);
        sm.schur.s_T00t[c][r] = __float2bfloat16(sm.schur.s_T_keep[r][c]);         // T_00^T!
        sm.schur.s_T11[r][c]  = __float2bfloat16(sm.schur.s_T_keep[32 + r][32 + c]);
    }
    __syncthreads();

    // Step 5c: B = A_10[32,32] @ T_00[32,32] via Tensor Cores -> store B^T into sm.schur.s_Bt!
    //          4 warps: mw2 = wid >> 1 (0..1, 16 rows), nw2 = wid & 1 (0..1, 16 cols = 2 N=8 tiles)
    {
        const int r0 = (wid >> 1) * 16, c_base = (wid & 1) * 16;
        const int r_lo = r0 + grp, r_hi = r0 + grp + 8;
        #pragma unroll
        for (int nc = 0; nc < 2; ++nc) {
            int c0 = c_base + nc * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int ki = 0; ki < 2; ++ki) {
                int ko = ki * 16;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_A10[r_lo][ko + t4 * 2]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_A10[r_hi][ko + t4 * 2]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_A10[r_lo][ko + 8 + t4 * 2]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_A10[r_hi][ko + 8 + t4 * 2]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T00t[c0 + grp][ko + t4 * 2]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T00t[c0 + grp][ko + 8 + t4 * 2]);
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            int col0 = c0 + t4 * 2, col1 = col0 + 1;
            sm.schur.s_Bt[col0][r_lo] = __float2bfloat16(d0);
            sm.schur.s_Bt[col1][r_lo] = __float2bfloat16(d1);
            sm.schur.s_Bt[col0][r_hi] = __float2bfloat16(d2);
            sm.schur.s_Bt[col1][r_hi] = __float2bfloat16(d3);
        }
    }
    __syncthreads();

    // Step 5d: T_10 = -T_11[32,32] @ B[32,32] -> write directly into s_T[32..63][0..31]!
    {
        const int r0 = (wid >> 1) * 16, c_base = (wid & 1) * 16;
        const int r_lo = r0 + grp, r_hi = r0 + grp + 8;
        #pragma unroll
        for (int nc = 0; nc < 2; ++nc) {
            int c0 = c_base + nc * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int ki = 0; ki < 2; ++ki) {
                int ko = ki * 16;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T11[r_lo][ko + t4 * 2]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T11[r_hi][ko + t4 * 2]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T11[r_lo][ko + 8 + t4 * 2]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T11[r_hi][ko + 8 + t4 * 2]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_Bt[c0 + grp][ko + t4 * 2]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_Bt[c0 + grp][ko + 8 + t4 * 2]);
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            int col0 = c0 + t4 * 2, col1 = col0 + 1;
            sm.schur.s_T_keep[32 + r_lo][col0] = (32 + r_lo < nb) ? -d0 : 0.0f;
            sm.schur.s_T_keep[32 + r_lo][col1] = (32 + r_lo < nb) ? -d1 : 0.0f;
            sm.schur.s_T_keep[32 + r_hi][col0] = (32 + r_hi < nb) ? -d2 : 0.0f;
            sm.schur.s_T_keep[32 + r_hi][col1] = (32 + r_hi < nb) ? -d3 : 0.0f;
        }
    }
    __syncthreads();

    // Compact s_T -> sm.mm.s_Tbf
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

    // 6. W_chunk = T @ K_be and U_tilde = T @ (beta * V) via Tensor Cores
    for (int pass = 0; pass < 2; ++pass) {
        for (int dh = 0; dh < 2; ++dh) {
            for (int t = wid; t < 64; t += 4) {
                if (pass == 0) {
                    uint2 v2 = reinterpret_cast<const uint2*>(W_chunk + (head_tok_off + t) * 128 + dh * 64)[lane >> 1];
                    const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&v2);
                    int sel = (lane & 1) * 2;
                    sm.mm.s_x[lane * 2 + 0][t] = p[sel + 0];
                    sm.mm.s_x[lane * 2 + 1][t] = p[sel + 1];
                } else if (t < nb) {
                    const __nv_bfloat16* vrow = qkvz + (size_t)(b0 + t) * 12288 + 4096 + vh * 128 + dh * 64;
                    float bt = s_beta[t];
                    float2 vf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vrow + lane * 2));
                    sm.mm.s_x[lane * 2 + 0][t] = __float2bfloat16(vf.x * bt);
                    sm.mm.s_x[lane * 2 + 1][t] = __float2bfloat16(vf.y * bt);
                } else {
                    sm.mm.s_x[lane * 2 + 0][t] = __float2bfloat16(0.0f);
                    sm.mm.s_x[lane * 2 + 1][t] = __float2bfloat16(0.0f);
                }
            }
            __syncthreads();

            const int r0 = wid * 16, r_lo = r0 + grp, r_hi = r0 + grp + 8;
            __nv_bfloat16* dst_base = (pass == 0) ? W_chunk : U_tilde;
            #pragma unroll
            for (int nc = 0; nc < 8; ++nc) {
                int d0 = nc * 8;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                #pragma unroll
                for (int ki = 0; ki < 4; ++ki) {
                    int ko = ki * 16;
                    if (ko > r0 + 15) break;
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

// 1-Wave V_TILE=32 GDN WY State Carry & Output (grid=(32, 4) = 128 CTAs -> 1 WAVE, 2x LESS GMEM!)
// Block: 256 threads (8 warps = 2 V-halves of 16 dims x 4 warps!)
__global__ void k_pf_gdn_wy_state_and_out_v2(
    const __nv_bfloat16* __restrict__ W_chunk,
    const __nv_bfloat16* __restrict__ U_tilde,
    const __nv_bfloat16* __restrict__ Q_scaled,
    const __nv_bfloat16* __restrict__ K_scaled,
    const __nv_bfloat16* __restrict__ M_qk,
    const float* __restrict__ G_last,
    float* __restrict__ state,
    __nv_bfloat16* __restrict__ core_out,
    int C, int C_pad, int n_chunks
) {
    __shared__ alignas(16) __nv_bfloat16 s_S[2][16][132];  //  8.45 KB
    __shared__ alignas(16) __nv_bfloat16 s_Ut[2][16][66];  //  4.22 KB
    __shared__ alignas(16) __nv_bfloat16 s_Kt[128][66];    // 16.90 KB (SHARED across BOTH V-halves!)

    const int vh     = blockIdx.x;        // 0..31
    const int tid    = threadIdx.x;       // 0..255
    const int wid    = tid >> 5;          // 0..7
    const int vh_loc = wid >> 2;          // 0..1 (two 16-dim V-halves!)
    const int wid4   = wid & 3;           // 0..3
    const int lane   = tid & 31;
    const int grp    = lane >> 2;
    const int t4     = lane & 3;
    const int v0     = blockIdx.y * 32 + vh_loc * 16;

    float* st_base = state + ((size_t)vh * 128 + v0) * 128;
    float S[4][4];
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        int kc = wid4 * 32 + kt * 8 + t4 * 2;
        float2 lo = *reinterpret_cast<const float2*>(st_base + (size_t)grp * 128 + kc);
        float2 hi = *reinterpret_cast<const float2*>(st_base + (size_t)(grp + 8) * 128 + kc);
        S[kt][0] = lo.x; S[kt][1] = lo.y;
        S[kt][2] = hi.x; S[kt][3] = hi.y;
    }

    const size_t head_tok_base = (size_t)vh * C_pad;
    const int r0 = wid4 * 16, r_lo = r0 + grp, r_hi = r0 + grp + 8;

    for (int ch = 0; ch < n_chunks; ++ch) {
        const int b0 = ch * 64, nb = min(64, C - b0);

        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            int kc = wid4 * 32 + kt * 8 + t4 * 2;
            *reinterpret_cast<__nv_bfloat162*>(&s_S[vh_loc][grp][kc])     = __floats2bfloat162_rn(S[kt][0], S[kt][1]);
            *reinterpret_cast<__nv_bfloat162*>(&s_S[vh_loc][grp + 8][kc]) = __floats2bfloat162_rn(S[kt][2], S[kt][3]);
        }
        // ALL 8 warps cooperatively preload K_scaled^T [128, 64] ONCE (2x faster!)
        for (int t = wid; t < 64; t += 8) {
            uint2 k2 = reinterpret_cast<const uint2*>(K_scaled + (head_tok_base + b0 + t) * 128)[lane];
            const __nv_bfloat16* kp = reinterpret_cast<const __nv_bfloat16*>(&k2);
            s_Kt[lane * 4 + 0][t] = kp[0]; s_Kt[lane * 4 + 1][t] = kp[1];
            s_Kt[lane * 4 + 2][t] = kp[2]; s_Kt[lane * 4 + 3][t] = kp[3];
        }
        __syncthreads();

        // U = U_tilde - W @ S^T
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
                uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][grp][ko + t4 * 2]);
                uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][grp][ko + 8 + t4 * 2]);
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][8 + grp][ko + t4 * 2]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][8 + grp][ko + 8 + t4 * 2]);
                mma_m16n8k16_bf16(u0[0], u0[1], u0[2], u0[3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_bf16(u1[0], u1[1], u1[2], u1[3], a0, a1, a2, a3, b10, b11);
            }
            const __nv_bfloat16* ut_lo = U_tilde + (head_tok_base + b0 + r_lo) * 128 + v0;
            const __nv_bfloat16* ut_hi = U_tilde + (head_tok_base + b0 + r_hi) * 128 + v0;
            float2 tlo0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ut_lo + t4 * 2));
            float2 thi0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ut_hi + t4 * 2));
            float2 tlo1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ut_lo + 8 + t4 * 2));
            float2 thi1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ut_hi + 8 + t4 * 2));
            float mlo = (r_lo < nb) ? 1.0f : 0.0f, mhi = (r_hi < nb) ? 1.0f : 0.0f;
            s_Ut[vh_loc][t4 * 2 + 0][r_lo]     = __float2bfloat16((tlo0.x - u0[0]) * mlo);
            s_Ut[vh_loc][t4 * 2 + 1][r_lo]     = __float2bfloat16((tlo0.y - u0[1]) * mlo);
            s_Ut[vh_loc][t4 * 2 + 0][r_hi]     = __float2bfloat16((thi0.x - u0[2]) * mhi);
            s_Ut[vh_loc][t4 * 2 + 1][r_hi]     = __float2bfloat16((thi0.y - u0[3]) * mhi);
            s_Ut[vh_loc][8 + t4 * 2 + 0][r_lo] = __float2bfloat16((tlo1.x - u1[0]) * mlo);
            s_Ut[vh_loc][8 + t4 * 2 + 1][r_lo] = __float2bfloat16((tlo1.y - u1[1]) * mlo);
            s_Ut[vh_loc][8 + t4 * 2 + 0][r_hi] = __float2bfloat16((thi1.x - u1[2]) * mhi);
            s_Ut[vh_loc][8 + t4 * 2 + 1][r_hi] = __float2bfloat16((thi1.y - u1[3]) * mhi);
        }
        __syncthreads();

        // O = Q_scaled @ S^T + M_qk @ U
        {
            const __nv_bfloat16* q_lo = Q_scaled + (head_tok_base + b0 + r_lo) * 128;
            const __nv_bfloat16* q_hi = Q_scaled + (head_tok_base + b0 + r_hi) * 128;
            float o0[4] = {0, 0, 0, 0}, o1[4] = {0, 0, 0, 0};
            #pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                int ko = ki * 16;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(q_lo + ko + t4 * 2);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(q_hi + ko + t4 * 2);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(q_lo + ko + 8 + t4 * 2);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(q_hi + ko + 8 + t4 * 2);
                uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][grp][ko + t4 * 2]);
                uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][grp][ko + 8 + t4 * 2]);
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][8 + grp][ko + t4 * 2]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][8 + grp][ko + 8 + t4 * 2]);
                mma_m16n8k16_bf16(o0[0], o0[1], o0[2], o0[3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_bf16(o1[0], o1[1], o1[2], o1[3], a0, a1, a2, a3, b10, b11);
            }
            const __nv_bfloat16* m_base = M_qk + ((size_t)vh * n_chunks + ch) * 64 * 64;
            const __nv_bfloat16* m_lo = m_base + r_lo * 64;
            const __nv_bfloat16* m_hi = m_base + r_hi * 64;
            #pragma unroll
            for (int ti = 0; ti < 4; ++ti) {
                int to = ti * 16;
                if (to > r0 + 15) break;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(m_lo + to + t4 * 2);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(m_hi + to + t4 * 2);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(m_lo + to + 8 + t4 * 2);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(m_hi + to + 8 + t4 * 2);
                uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][grp][to + t4 * 2]);
                uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][grp][to + 8 + t4 * 2]);
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][8 + grp][to + t4 * 2]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][8 + grp][to + 8 + t4 * 2]);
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

        // S = G_last * S + U^T @ K_scaled
        float gl = G_last[(size_t)vh * n_chunks + ch];
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) { S[kt][0] *= gl; S[kt][1] *= gl; S[kt][2] *= gl; S[kt][3] *= gl; }
        #pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            int to = ti * 16;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][grp][to + t4 * 2]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][8 + grp][to + t4 * 2]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][grp][to + 8 + t4 * 2]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][8 + grp][to + 8 + t4 * 2]);
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                int kr = wid4 * 32 + kt * 8 + grp;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_Kt[kr][to + t4 * 2]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_Kt[kr][to + 8 + t4 * 2]);
                mma_m16n8k16_bf16(S[kt][0], S[kt][1], S[kt][2], S[kt][3], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        int kc = wid4 * 32 + kt * 8 + t4 * 2;
        *reinterpret_cast<float2*>(st_base + (size_t)grp * 128 + kc)       = make_float2(S[kt][0], S[kt][1]);
        *reinterpret_cast<float2*>(st_base + (size_t)(grp + 8) * 128 + kc) = make_float2(S[kt][2], S[kt][3]);
    }
}

// ----------------------------------------------------------------------------
// C3. BLACKWELL PARALLEL-SOFTMAX SINK-SEEDED LAZY-V FP8/INT4 TC PREFILL QSA v2!
//     - BOTH d_grp==0 (lo rows 0..7) AND d_grp==1 (hi rows 8..15) run Softmax in parallel (2x!)
//     - s_k & s_vt share union -> ONLY 32.8 KB SMEM!
//     - Sink-Seeded Lazy-V: tb=0 seeds Sink max; for tb>=32, skips V GMEM load + expf + PV
//       via __syncthreads_and whenever rmax < m_cur - (log(kv_end) + lazy_margin) (<1 FP32 ULP!)
//     - Exact int4x4_to_fp8x4 for KV_MODE==2 (ZERO float dequant on 1M INT4 prefill!)
// ----------------------------------------------------------------------------
template<int KV_MODE>
__global__ void __launch_bounds__(512, 1) k_pf_qsa_attn_fp8tc_v2(
    const __nv_bfloat16* __restrict__ q_in,     // [C, 16, 256]
    const __nv_bfloat16* __restrict__ gate_in,  // [C, 16, 256]
    const void* __restrict__ k_data,
    const void* __restrict__ k_sc,
    const void* __restrict__ v_data,
    const void* __restrict__ v_sc,
    __nv_bfloat16* __restrict__ attn_out,       // [C, 4096]
    int start_pos, int C, int kv_stride, float lazy_margin,
    uint8_t* __restrict__ mxfp8_w = nullptr,
    uint8_t* __restrict__ mxfp8_s = nullptr
) {
    static_assert(KV_MODE == 1 || KV_MODE == 2, "pf_qsa_attn_fp8tc_v2 supports FP8 (1) and INT4 (2)");
    union {
        alignas(16) uint8_t s_q_init[16][8][256];      // 32,768 B (init only)
        struct {
            union {
                alignas(16) uint8_t s_k[32][264];      //  8,448 B (live during QK^T)
                alignas(16) uint8_t s_vt[2][128][36];  //  9,216 B (live ONLY during PV!)
            } u;
            alignas(16) float   s_sp[8][16][33];       // 16,896 B (d_grp=1 writes lo, d_grp=0 writes hi!)
            alignas(16) uint8_t s_p[8][16][36];        //  4,608 B (FP8 mode)
            alignas(16) float   s_al[8][8][4];         //  1,024 B (alpha_lo, alpha_hi, psc_lo, psc_hi)
            alignas(16) float   s_ksc[32];             //    128 B
            alignas(16) float   s_vsc[32];             //    128 B
            alignas(16) float   s_ksc4[32][8];         //  1,024 B (INT4)
            alignas(16) float   s_vsc4[32][8];         //  1,024 B (INT4)
        } kv;                                          // Total = 34,048 B (<= 48 KB!)
        alignas(16) __nv_bfloat16 s_out[8][8][256];    // 32,768 B (epilogue only)
    } __shared__ sm;
    __shared__ float s_qsc[16][8];                     //    512 B

    const int q_base  = blockIdx.x * 16;
    const int kvh     = blockIdx.y; // 0..1
    const int nq_cta  = min(16, C - q_base);
    if (nq_cta <= 0) return;

    const int tid     = threadIdx.x; // 0..511
    const int warp_id = tid >> 5;    // 0..15
    const int q_pair  = warp_id >> 1; // 0..7
    const int d_grp   = warp_id & 1;  // 0..1
    const int lane    = tid & 31;
    const int grp     = lane >> 2;   // 0..7 = GQA head
    const int t4      = lane & 3;
    const int qh      = kvh * 8 + grp;

    // 0. Quantize (nq_cta x 8) Q vectors to FP8 E4M3
    for (int idx = warp_id; idx < nq_cta * 8; idx += 16) {
        int qt = idx >> 3, h_loc = idx & 7, h_abs = kvh * 8 + h_loc;
        uint4 q4 = reinterpret_cast<const uint4*>(q_in + ((size_t)(q_base + qt) * 16 + h_abs) * 256)[lane];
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
        *reinterpret_cast<uint2*>(&sm.s_q_init[qt][h_loc][lane * 8]) = *reinterpret_cast<const uint2*>(p16);
        if (lane == 0) s_qsc[qt][h_loc] = qsc;
    }
    __syncthreads();

    const int qt_lo    = q_pair * 2 + 0, qt_hi = q_pair * 2 + 1;
    const bool valid_lo = (qt_lo < nq_cta), valid_hi = (qt_hi < nq_cta);
    const int q_idx_lo = q_base + qt_lo, q_idx_hi = q_base + qt_hi;
    const int max_t_lo = valid_lo ? (start_pos + q_idx_lo) : -1;
    const int max_t_hi = valid_hi ? (start_pos + q_idx_hi) : -1;
    const int kv_end   = start_pos + q_base + nq_cta;

    // d_grp == 0 owns Softmax for lo (rows 0..7); d_grp == 1 owns Softmax for hi (rows 8..15)!
    constexpr float SCALE = 0.0625f;
    const bool my_valid = (d_grp == 0) ? valid_lo : valid_hi;
    const int  my_max_t = (d_grp == 0) ? max_t_lo : max_t_hi;
    const float my_qsc  = my_valid ? (s_qsc[(d_grp == 0) ? qt_lo : qt_hi][grp] * SCALE) : 0.0f;

    uint32_t qa[4][4];
    #pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        int ko = d_grp * 128 + ki * 32;
        qa[ki][0] = valid_lo ? *reinterpret_cast<const uint32_t*>(&sm.s_q_init[qt_lo][grp][ko + t4 * 4])      : 0u;
        qa[ki][1] = valid_hi ? *reinterpret_cast<const uint32_t*>(&sm.s_q_init[qt_hi][grp][ko + t4 * 4])      : 0u;
        qa[ki][2] = valid_lo ? *reinterpret_cast<const uint32_t*>(&sm.s_q_init[qt_lo][grp][ko + 16 + t4 * 4]) : 0u;
        qa[ki][3] = valid_hi ? *reinterpret_cast<const uint32_t*>(&sm.s_q_init[qt_hi][grp][ko + 16 + t4 * 4]) : 0u;
    }
    __syncthreads();

    const float lazy_delta = (lazy_margin < 1e6f && kv_end > 512) ? (logf((float)kv_end) + lazy_margin) : 1e9f;
    float m_my = -1e30f, l_my = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) { o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f; }

    const int d_warp = lane >> 4, d_loc0 = (lane & 15) * 8;
    const size_t kvh_off = (size_t)kvh * kv_stride;
    const uint8_t* k_u8   = reinterpret_cast<const uint8_t*>(k_data);
    const uint8_t* v_u8   = reinterpret_cast<const uint8_t*>(v_data);
    const float*   k_f32s = reinterpret_cast<const float*>(k_sc);
    const float*   v_f32s = reinterpret_cast<const float*>(v_sc);
    const __half*  k_f16s = reinterpret_cast<const __half*>(k_sc);
    const __half*  v_f16s = reinterpret_cast<const __half*>(v_sc);

    for (int tb = 0; tb < kv_end; tb += 32) {
        const int n_t = min(32, kv_end - tb);

        // 1. Load K ONLY (16 warps x 2 steps = 32 contiguous Head-Major tokens!)
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            int t_loc = warp_id + step * 16;
            if (t_loc < n_t) {
                size_t tok = kvh_off + (tb + t_loc);
                if constexpr (KV_MODE == 1) {
                    *reinterpret_cast<uint2*>(&sm.kv.u.s_k[t_loc][lane * 8]) =
                        reinterpret_cast<const uint2*>(k_u8 + tok * 256)[lane];
                    if (lane == 0) sm.kv.s_ksc[t_loc] = k_f32s[tok];
                } else {
                    uint32_t pk = reinterpret_cast<const uint32_t*>(k_u8 + tok * 128)[lane];
                    *reinterpret_cast<uint2*>(&sm.kv.u.s_k[t_loc][lane * 8]) =
                        make_uint2(int4x4_to_fp8x4(pk & 0xFFFFu), int4x4_to_fp8x4(pk >> 16));
                    if (lane < 8) sm.kv.s_ksc4[t_loc][lane] = __half2float(k_f16s[tok * 8 + lane]);
                }
            } else {
                *reinterpret_cast<uint2*>(&sm.kv.u.s_k[t_loc][lane * 8]) = make_uint2(0u, 0u);
                if constexpr (KV_MODE == 1) { if (lane == 0) sm.kv.s_ksc[t_loc] = 0.0f; }
                else                        { if (lane < 8)  sm.kv.s_ksc4[t_loc][lane] = 0.0f; }
            }
        }
        __syncthreads();

        // 2. Native FP8 Tensor-Core QK^T
        float ps[4][4] = {{0}};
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
            #pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                int ko = d_grp * 128 + ki * 32, g = d_grp * 4 + ki;
                #pragma unroll
                for (int nb = 0; nb < 4; ++nb) {
                    int kr = nb * 8 + grp, c0 = nb * 8 + t4 * 2, c1 = c0 + 1;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.u.s_k[kr][ko + t4 * 4]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.u.s_k[kr][ko + 16 + t4 * 4]);
                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    mma_m16n8k32_fp8(t0, t1, t2, t3, qa[ki][0], qa[ki][1], qa[ki][2], qa[ki][3], b0, b1);
                    float ks0 = sm.kv.s_ksc4[c0][g], ks1 = sm.kv.s_ksc4[c1][g];
                    ps[nb][0] = fmaf(t0, ks0, ps[nb][0]); ps[nb][1] = fmaf(t1, ks1, ps[nb][1]);
                    ps[nb][2] = fmaf(t2, ks0, ps[nb][2]); ps[nb][3] = fmaf(t3, ks1, ps[nb][3]);
                }
            }
        }

        // Cross-exchange: d_grp==0 stores hi rows (8..15), d_grp==1 stores lo rows (0..7)!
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

        // 3. PARALLEL Score Combine + Sink-Seeded Exact Lazy-V Block Skip on ALL 16 warps!
        float smy[4][2];
        float rmax = -1e30f;
        const int my_row = (d_grp == 0) ? grp : (grp + 8);
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            int c0 = nb * 8 + t4 * 2, c1 = c0 + 1;
            int kv0 = tb + c0, kv1 = tb + c1;
            float ksc0 = (KV_MODE == 1) ? sm.kv.s_ksc[c0] : 1.0f;
            float ksc1 = (KV_MODE == 1) ? sm.kv.s_ksc[c1] : 1.0f;
            float p0 = (d_grp == 0) ? ps[nb][0] : ps[nb][2];
            float p1 = (d_grp == 0) ? ps[nb][1] : ps[nb][3];
            float d0 = (p0 + sm.kv.s_sp[q_pair][my_row][c0]) * my_qsc * ksc0;
            float d1 = (p1 + sm.kv.s_sp[q_pair][my_row][c1]) * my_qsc * ksc1;
            smy[nb][0] = (kv0 <= my_max_t && kv0 < kv_end) ? d0 : -1e30f;
            smy[nb][1] = (kv1 <= my_max_t && kv1 < kv_end) ? d1 : -1e30f;
            rmax = fmaxf(rmax, fmaxf(smy[nb][0], smy[nb][1]));
        }
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));

        // Sink block tb==0 ALWAYS seeds m_my; for tb>=32, check provable <1 FP32 ULP Lazy-V skip!
        bool my_skip = (tb > 0) && ((!my_valid) || (rmax <= -1e29f) || (rmax < m_my - lazy_delta));
        if (__syncthreads_and(my_skip)) {
            continue;
        }

        // 4. Load V ONLY when needed (reusing s_k SMEM!)
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            int t_loc = warp_id + step * 16;
            if (t_loc < n_t) {
                size_t tok = kvh_off + (tb + t_loc);
                if constexpr (KV_MODE == 1) {
                    uint2 v8 = reinterpret_cast<const uint2*>(v_u8 + tok * 256)[lane];
                    const uint8_t* vb = reinterpret_cast<const uint8_t*>(&v8);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) sm.kv.u.s_vt[d_warp][d_loc0 + j][t_loc] = vb[j];
                    if (lane == 0) sm.kv.s_vsc[t_loc] = v_f32s[tok];
                } else {
                    uint32_t pk = reinterpret_cast<const uint32_t*>(v_u8 + tok * 128)[lane];
                    uint32_t v2[2] = { int4x4_to_fp8x4(pk & 0xFFFFu), int4x4_to_fp8x4(pk >> 16) };
                    const uint8_t* vb = reinterpret_cast<const uint8_t*>(v2);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) sm.kv.u.s_vt[d_warp][d_loc0 + j][t_loc] = vb[j];
                    if (lane < 8) sm.kv.s_vsc4[t_loc][lane] = __half2float(v_f16s[tok * 8 + lane]);
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) sm.kv.u.s_vt[d_warp][d_loc0 + j][t_loc] = 0u;
                if constexpr (KV_MODE == 1) { if (lane == 0) sm.kv.s_vsc[t_loc] = 0.0f; }
                else                        { if (lane < 8)  sm.kv.s_vsc4[t_loc][lane] = 0.0f; }
            }
        }
        __syncthreads();

        // 5. PARALLEL Softmax on ALL 16 warps (d_grp==0 -> lo, d_grp==1 -> hi!)
        bool has_my = (rmax > -1e29f) && !my_skip;
        float nm    = has_my ? fmaxf(m_my, rmax) : m_my;
        float alpha = has_my ? ((l_my > 0.0f) ? __expf(m_my - nm) : 0.0f) : 1.0f;
        float rsum  = 0.0f, pmax = 0.0f;

        if constexpr (KV_MODE == 1) {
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
            float psc = fmaxf(pmax * (1.0f / 448.0f), 1e-12f);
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
            __syncthreads();

            float alpha_lo = sm.kv.s_al[q_pair][grp][0], alpha_hi = sm.kv.s_al[q_pair][grp][1];
            float psc_lo   = sm.kv.s_al[q_pair][grp][2], psc_hi   = sm.kv.s_al[q_pair][grp][3];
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
        } else {
            // KV_MODE == 2 (INT4): write e into sm.kv.s_sp[q_pair][my_row][0..31], per-32-dim scale PV!
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                int c0 = nb * 8 + t4 * 2, c1 = c0 + 1;
                float e0 = (has_my && smy[nb][0] > -1e29f) ? __expf(smy[nb][0] - nm) : 0.0f;
                float e1 = (has_my && smy[nb][1] > -1e29f) ? __expf(smy[nb][1] - nm) : 0.0f;
                rsum += e0 + e1;
                sm.kv.s_sp[q_pair][my_row][c0] = e0;
                sm.kv.s_sp[q_pair][my_row][c1] = e1;
            }
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
            if (has_my) { l_my = fmaf(l_my, alpha, rsum); m_my = nm; }
            if (t4 == 0) sm.kv.s_al[q_pair][grp][d_grp] = alpha;
            __syncthreads();

            float alpha_lo = sm.kv.s_al[q_pair][grp][0], alpha_hi = sm.kv.s_al[q_pair][grp][1];
            int k0 = t4 * 4, k1 = 16 + t4 * 4;
            #pragma unroll
            for (int g4 = 0; g4 < 4; ++g4) {
                int g = d_grp * 4 + g4;
                float pl0[4], pl1[4], ph0[4], ph1[4];
                float pmax_lo = 0.0f, pmax_hi = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float vs0 = sm.kv.s_vsc4[k0 + j][g], vs1 = sm.kv.s_vsc4[k1 + j][g];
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
                    int dt = g4 * 4 + sub, dv = dt * 8 + grp;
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
        __syncthreads();
    }

    // Exchange inv_l: d_grp==0 writes [0], d_grp==1 writes [1]!
    if (t4 == 0) sm.kv.s_al[q_pair][grp][d_grp] = (l_my > 0.0f) ? (1.0f / l_my) : 0.0f;
    __syncthreads();
    float inv_lo = sm.kv.s_al[q_pair][grp][0];
    float inv_hi = sm.kv.s_al[q_pair][grp][1];
    __syncthreads();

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

} // namespace q4
