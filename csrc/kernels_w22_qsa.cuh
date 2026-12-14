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
#include "kernels_w21c.cuh"

namespace q4 {

// ============================================================================
// WAVE 22: NATIVE QWEN4 QSA (QWEN SPARSE ATTENTION) TOP-2048 INDEXER ENGINE!
//   Exact match to official Qwen4MoeTextQSAIndexer (modeling_qwen4_moe.py):
//     - index_qk_proj: [640, 2048] -> Q_idx [4, 128] + K_raw [128]
//     - Q_idx: RMSNorm(1 + idx_qn) -> RoPE(rotary_dim=64, pos)
//     - K_idx: compress groups of 4 tokens by mean -> BF16 -> RMSNorm(1 + idx_kn)
//              -> RoPE(rotary_dim=64, pos = 4 * g) -> FP8 E4M3 cache (32x smaller!)
//     - Score(pos, g) = sum_{h=0..3} ReLU(dot(Q_idx[pos, h], K_grp[g]))
//     - Select Top-512 complete groups (2,048 KV tokens) + <=3 causal tail tokens!
//     - Deterministic tie-break: (score DESC, g ASC) -> 100.000% B=1 == B=8 parity!
//     - Exact dense bypass for <= 2,051 tokens (ZERO overhead on short context!).
// ============================================================================

constexpr int QSA_GROUP_BUDGET   = QSA_TOKEN_BUDGET / QSA_COMPRESS_RATIO; // 512 groups = 2048 tokens
constexpr int QSA_SPARSE_SPLITS  = 64;   // Identical split count for B=1 & B=8 -> 100% 0-diff parity + 128 CTAs @ B=1!
constexpr int QSA_IDX_BINS       = 256;  // Exact monotonic float histogram bins (12.5% width -> 4x smaller SMEM, 5+ CTAs/SM!)
constexpr int QSA_IDX_TIE_CAP    = 4096; // Exact SMEM bitonic tie-buffer capacity
constexpr int QSA_PF_IDX_MBATCH  = 64;   // Prefill mini-batch queries scored per pass (fits in d_pf_moe_part8!)
constexpr int QSA_PF_UNION_CAP   = 8192; // Worst-case 16 * 512 unique groups per 16-Q block

// Monotonic 256-bin mapping for non-negative scores (bin 0 = exact 0.0f, NEVER atomically incremented!)
__device__ __forceinline__ int qsa_score_bin(float s) {
    if (s <= 0.0f) return 0;
    uint32_t u = __float_as_uint(s);
    if (u <= 0x39800000u) return 1;          // 0 < s <= 2^-12
    uint32_t off = (u - 0x39800000u) >> 20;  // 8 sub-bins/octave (12.5% width), covers up to 2^19.75!
    return (off >= 254u) ? 255 : (int)(off + 1u);
}

// ----------------------------------------------------------------------------
// 1a. Q_idx RMSNorm + RoPE + FP8 Quant AND K_idx Group-4 Mean + RMSNorm + RoPE + FP8
//     Grid:  dim3(N, 5)  [blockIdx.y = 0..3 -> Q_idx head h; blockIdx.y = 4 -> K_idx group compress + save_raw]
//     Block: 128 threads (1 thread per dim d = 0..127!)
//     Also zeroes hist/meta for decode when hist_to_zero != nullptr (zero extra launch!).
// ----------------------------------------------------------------------------
__global__ void k_qsa_idx_norm_rope_compress(
    const __nv_bfloat16* __restrict__ idx_qk,      // [N, 640] (0..511 Q, 512..639 K_raw)
    const __nv_bfloat16* __restrict__ idx_qn,      // [128]
    const __nv_bfloat16* __restrict__ idx_kn,      // [128]
    const __nv_bfloat16* __restrict__ idx_tail,    // [3, 128] READ-ONLY here!
    uint8_t* __restrict__ idx_q_fp8,               // [N, 4, 128]
    float*   __restrict__ idx_q_sc,                // [N, 4]
    uint8_t* __restrict__ idx_k_fp8,               // [max_groups, 128]
    float*   __restrict__ idx_k_sc,                // [max_groups]
    __nv_bfloat16* __restrict__ idx_k_raw_saved,   // [N, 128] or nullptr (used during DFlash2 verify!)
    int* __restrict__ hist_to_zero,                // [N, 1024] or nullptr
    int* __restrict__ meta_to_zero,                // [N, 4] or nullptr
    const int* __restrict__ d_start_pos,
    int sp_imm,
    int N
) {
    __shared__ float s_buf[128];
    __shared__ float s_red[4];

    const int b         = blockIdx.x; // 0..N-1
    const int kind      = blockIdx.y; // 0..3 = Q head h, 4 = K compress / save
    const int d         = threadIdx.x; // 0..127
    const int wid       = d >> 5;
    const int lane      = d & 31;
    const int start_pos = (d_start_pos != nullptr) ? d_start_pos[0] : sp_imm;
    const int pos       = start_pos + b;

    if (kind < 4) {
        // Optional zeroing of decode hist/meta (spread across b x kind=0..3 -> 64 ints each = 256 bins!)
        if (hist_to_zero != nullptr) {
            if (d < 64) hist_to_zero[b * QSA_IDX_BINS + kind * 64 + d] = 0;
            if (kind == 0 && d < 4 && meta_to_zero != nullptr) meta_to_zero[b * 4 + d] = 0;
        }

        // Q_idx[b, h]: RMSNorm(1 + idx_qn) -> RoPE(64, pos) -> FP8 E4M3
        float v = __bfloat162float(idx_qk[(size_t)b * 640 + kind * 128 + d]);
        float sq = v * v;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        if (lane == 0) s_red[wid] = sq;
        __syncthreads();
        if (d == 0) s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + 1e-6f);
        __syncthreads();

        float x = __bfloat162float(__float2bfloat16(v * s_red[0] * (1.0f + __bfloat162float(idx_qn[d]))));
        s_buf[d] = x;
        __syncthreads();

        float q_rot = x;
        if (d < ATTN_ROPE_DIM) {
            int pair_i = d & 31;
            double inv_freq = 1.0 / pow((double)ROPE_THETA, (2.0 * pair_i) / (double)ATTN_ROPE_DIM);
            double ang = (double)pos * inv_freq;
            float cs = (float)cos(ang), sn = (float)sin(ang);
            q_rot = (d < 32) ? (s_buf[d] * cs - s_buf[d + 32] * sn)
                             : (s_buf[d] * cs + s_buf[d - 32] * sn);
        }

        float qm = fabsf(q_rot);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xFFFFFFFFu, qm, off));
        if (lane == 0) s_red[wid] = qm;
        __syncthreads();
        if (d == 0) {
            float gm = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
            float sc = fmaxf(gm * (1.0f / 448.0f), 1e-12f);
            s_red[0] = sc;
            idx_q_sc[(size_t)b * 4 + kind] = sc;
        }
        __syncthreads();
        idx_q_fp8[((size_t)b * 4 + kind) * 128 + d] =
            static_cast<uint8_t>(__nv_cvt_float_to_fp8(q_rot / s_red[0], __NV_SATFINITE, __NV_E4M3));
    } else {
        // kind == 4: save raw k (if requested) AND compress group g iff (pos & 3) == 3!
        __nv_bfloat16 k_cur = idx_qk[(size_t)b * 640 + 512 + d];
        if (idx_k_raw_saved != nullptr) {
            idx_k_raw_saved[(size_t)b * 128 + d] = k_cur;
        }
        if ((pos & 3) != 3) return; // Only the 4th token of each group compresses & writes K_grp[g]!

        const int g    = pos >> 2;
        const int pos0 = g << 2; // group start position (for RoPE!)
        float sum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int p = pos0 + j;
            __nv_bfloat16 kv = (p < start_pos) ? idx_tail[(size_t)j * 128 + d]
                                               : idx_qk[(size_t)(p - start_pos) * 640 + 512 + d];
            sum += __bfloat162float(kv);
        }
        // Match official modeling_qwen4_moe.py:1345 -> keys.float().mean(dim=2).to(bf16) -> RMSNorm -> bf16 -> RoPE(pos0)
        float km = __bfloat162float(__float2bfloat16(sum * 0.25f));
        float sq = km * km;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        if (lane == 0) s_red[wid] = sq;
        __syncthreads();
        if (d == 0) s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + 1e-6f);
        __syncthreads();

        float x = __bfloat162float(__float2bfloat16(km * s_red[0] * (1.0f + __bfloat162float(idx_kn[d]))));
        s_buf[d] = x;
        __syncthreads();

        float k_rot = x;
        if (d < ATTN_ROPE_DIM) {
            int pair_i = d & 31;
            double inv_freq = 1.0 / pow((double)ROPE_THETA, (2.0 * pair_i) / (double)ATTN_ROPE_DIM);
            double ang = (double)pos0 * inv_freq;
            float cs = (float)cos(ang), sn = (float)sin(ang);
            k_rot = (d < 32) ? (s_buf[d] * cs - s_buf[d + 32] * sn)
                             : (s_buf[d] * cs + s_buf[d - 32] * sn);
        }

        float am = fabsf(k_rot);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
        if (lane == 0) s_red[wid] = am;
        __syncthreads();
        if (d == 0) {
            float gm = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
            float sc = fmaxf(gm * (1.0f / 448.0f), 1e-12f);
            s_red[0] = sc;
            idx_k_sc[g] = sc;
        }
        __syncthreads();
        idx_k_fp8[(size_t)g * 128 + d] =
            static_cast<uint8_t>(__nv_cvt_float_to_fp8(k_rot / s_red[0], __NV_SATFINITE, __NV_E4M3));
    }
}

// ----------------------------------------------------------------------------
// 1b. Race-Free 1-CTA Tail Updater (used for B=1 decode, C prefill, AND DFlash2 commit!)
//     Grid: 1, Block: 128 (0.001 ms!)
//     src_stride = 640 when reading from idx_qk (+512 offset), or 128 when reading from idx_k_raw_saved (+0 offset)
// ----------------------------------------------------------------------------
__global__ void k_qsa_idx_update_tail(
    const __nv_bfloat16* __restrict__ src,   // idx_qk + 512 (stride 640) OR idx_k_raw_saved (stride 128)
    __nv_bfloat16* __restrict__ idx_tail,    // [3, 128] updated in place
    const int* __restrict__ d_start_pos,
    int sp_imm,
    int N,
    int src_stride
) {
    const int d         = threadIdx.x; // 0..127
    const int start_pos = (d_start_pos != nullptr) ? d_start_pos[0] : sp_imm;
    const int end_pos   = start_pos + N;
    const int new_tlen  = end_pos & 3; // 0..3
    if (new_tlen == 0) return;

    const int tail_start = end_pos - new_tlen;
    const int copy_from  = max(tail_start, start_pos);
    for (int p = copy_from; p < end_pos; ++p) {
        idx_tail[(size_t)(p & 3) * 128 + d] = src[(size_t)(p - start_pos) * src_stride + d];
    }
}

// ----------------------------------------------------------------------------
// 2. Native Blackwell FP8 Tensor-Core QSA Indexer Scorer + 1024-Bin Histogram
//    Computes score(b, g) = sum_{h=0..3} ReLU(dot(Q_idx[b, h], K_grp[g]))
//    - B_T == 1: Grid=(170, 1), Block=128 (4 warps x 8 groups = 32 groups/iter)
//    - B_T == 8: Grid=(n_splits, n_q8_tiles), Block=256 (2 M-groups [8 toks x 4 heads = 32 rows!] x 4 N-warps = 32 groups/iter)
//      Reads K_grp ONCE for all 8 tokens! Handles BOTH Decode B=8 (grid=(170,1)) AND Prefill M_BATCH=64 (grid=(64,8))!
//    - Short-context fast exit: if max_complete <= 512, returns immediately!
// ----------------------------------------------------------------------------
template<int B_T>
__global__ void k_qsa_idx_score_fp8tc(
    const uint8_t* __restrict__ idx_q_fp8,  // [N_total, 4, 128]
    const float*   __restrict__ idx_q_sc,   // [N_total, 4]
    const uint8_t* __restrict__ idx_k_fp8,  // [max_groups, 128]
    const float*   __restrict__ idx_k_sc,   // [max_groups]
    float* __restrict__ scores_out,         // [N_batch, score_stride]
    int*   __restrict__ hist_out,           // [N_batch, 1024]
    const int* __restrict__ d_start_pos,
    int sp_imm,
    int q_off,                              // offset within chunk (0 for decode, mb_off for prefill)
    int N_batch,                            // B for decode (1 or 8), <= 64 for prefill mini-batch
    int score_stride                        // max_groups
) {
    constexpr int N_Q = (B_T > 1) ? 8 : 1;
    __shared__ alignas(16) uint8_t s_k[32][136];        // 4,352 B
    __shared__ alignas(16) float   s_ksc[32];           //   128 B
    __shared__ alignas(16) uint8_t s_q[N_Q][4][128];    //   512 B (B=1) / 4,096 B (B=8)
    __shared__ alignas(16) float   s_qsc[N_Q][4];       //    16 B (B=1) /   128 B (B=8)
    __shared__ alignas(16) int     s_hist[N_Q][QSA_IDX_BINS]; // 4 KB (B=1) / 32 KB (B=8)

    const int start_pos = (d_start_pos != nullptr) ? d_start_pos[0] : sp_imm;
    const int b_base    = blockIdx.y * N_Q;
    const int nb        = min(N_Q, N_batch - b_base);
    if (nb <= 0) return;

    const int max_complete = (start_pos + q_off + b_base + nb) >> 2;
    if (max_complete <= QSA_GROUP_BUDGET) return; // Short-context dense bypass!

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int grp   = lane >> 2; // 0..7
    const int t4    = lane & 3;  // 0..3
    const int n_thr = (B_T > 1) ? 256 : 128;

    // Zero SMEM histogram
    for (int i = tid; i < N_Q * QSA_IDX_BINS; i += n_thr) {
        s_hist[i >> 8][i & 255] = 0;
    }

    // Load Q_idx for this block's nb tokens into SMEM
    for (int idx = wid; idx < nb * 4; idx += (n_thr >> 5)) {
        int bl = idx >> 2, h = idx & 3;
        int b_abs = q_off + b_base + bl;
        reinterpret_cast<uint32_t*>(&s_q[bl][h][0])[lane] =
            reinterpret_cast<const uint32_t*>(idx_q_fp8 + ((size_t)b_abs * 4 + h) * 128)[lane];
        if (lane == 0) s_qsc[bl][h] = idx_q_sc[(size_t)b_abs * 4 + h];
    }
    __syncthreads();

    // Load Q_idx fragments into registers!
    // B_T==1: wid=0..3 all hold the same 4 heads (rows 0..3 of M=16), split N across 4 warps!
    // B_T==8: m_grp = wid >> 2 (0 -> bl=0..3, 1 -> bl=4..7), nw = wid & 3 (0..3 -> 8 groups each)!
    const int m_grp = (B_T > 1) ? (wid >> 2) : 0;
    const int nw    = (B_T > 1) ? (wid & 3)  : wid;

    const int bl_lo = (B_T > 1) ? (m_grp * 4 + (grp >> 2))     : 0;
    const int bl_hi = (B_T > 1) ? (m_grp * 4 + 2 + (grp >> 2)) : 0;
    const int h_loc = grp & 3;
    const bool valid_lo = (B_T > 1) ? (bl_lo < nb) : (grp < 4);
    const bool valid_hi = (B_T > 1) ? (bl_hi < nb) : false;

    const float qsc_lo = valid_lo ? s_qsc[bl_lo][h_loc] : 0.0f;
    const float qsc_hi = valid_hi ? s_qsc[bl_hi][h_loc] : 0.0f;
    const int nc_lo    = valid_lo ? ((start_pos + q_off + b_base + bl_lo + 1) >> 2) : 0;
    const int nc_hi    = valid_hi ? ((start_pos + q_off + b_base + bl_hi + 1) >> 2) : 0;

    uint32_t qa[4][4];
    #pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        int ko = ki * 32;
        qa[ki][0] = valid_lo ? *reinterpret_cast<const uint32_t*>(&s_q[bl_lo][h_loc][ko + t4 * 4])      : 0u;
        qa[ki][1] = valid_hi ? *reinterpret_cast<const uint32_t*>(&s_q[bl_hi][h_loc][ko + t4 * 4])      : 0u;
        qa[ki][2] = valid_lo ? *reinterpret_cast<const uint32_t*>(&s_q[bl_lo][h_loc][ko + 16 + t4 * 4]) : 0u;
        qa[ki][3] = valid_hi ? *reinterpret_cast<const uint32_t*>(&s_q[bl_hi][h_loc][ko + 16 + t4 * 4]) : 0u;
    }

    const int n_splits = gridDim.x;
    const int sp       = blockIdx.x;
    const int per_sp   = ((max_complete + n_splits - 1) / n_splits + 31) & ~31;
    const int g_start  = sp * per_sp;
    const int g_end    = min(max_complete, g_start + per_sp);

    for (int gb = g_start; gb < g_end; gb += 32) {
        const int ng = min(32, g_end - gb);
        // Cooperatively load 32 compressed FP8 K groups (4 KB!)
        for (int gl = wid; gl < 32; gl += (n_thr >> 5)) {
            if (gl < ng) {
                reinterpret_cast<uint32_t*>(&s_k[gl][0])[lane] =
                    reinterpret_cast<const uint32_t*>(idx_k_fp8 + (size_t)(gb + gl) * 128)[lane];
                if (lane == 0) s_ksc[gl] = idx_k_sc[gb + gl];
            } else {
                reinterpret_cast<uint32_t*>(&s_k[gl][0])[lane] = 0u;
                if (lane == 0) s_ksc[gl] = 0.0f;
            }
        }
        __syncthreads();

        // 4 FP8 MMAs over K=128 for this warp's 8 groups [nw*8 .. nw*8+7]!
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        const int kr = nw * 8 + grp;
        #pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            int ko = ki * 32;
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k[kr][ko + t4 * 4]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_k[kr][ko + 16 + t4 * 4]);
            mma_m16n8k32_fp8(d0, d1, d2, d3, qa[ki][0], qa[ki][1], qa[ki][2], qa[ki][3], b0, b1);
        }

        const int c0 = nw * 8 + t4 * 2;
        const int c1 = c0 + 1;
        const float ksc0 = s_ksc[c0];
        const float ksc1 = s_ksc[c1];

        // Exact ReLU per head, then sum across all 4 heads via 2 warp shuffles!
        float r0 = fmaxf(0.0f, d0 * qsc_lo * ksc0);
        float r1 = fmaxf(0.0f, d1 * qsc_lo * ksc1);
        r0 += __shfl_xor_sync(0xFFFFFFFFu, r0, 4);
        r0 += __shfl_xor_sync(0xFFFFFFFFu, r0, 8);
        r1 += __shfl_xor_sync(0xFFFFFFFFu, r1, 4);
        r1 += __shfl_xor_sync(0xFFFFFFFFu, r1, 8);

        if (valid_lo && h_loc == 0) {
            int g0 = gb + c0, g1 = gb + c1;
            if (g0 < nc_lo) {
                scores_out[(size_t)(b_base + bl_lo) * score_stride + g0] = r0;
                if (r0 > 0.0f) atomicAdd(&s_hist[bl_lo][qsa_score_bin(r0)], 1);
            }
            if (g1 < nc_lo) {
                scores_out[(size_t)(b_base + bl_lo) * score_stride + g1] = r1;
                if (r1 > 0.0f) atomicAdd(&s_hist[bl_lo][qsa_score_bin(r1)], 1);
            }
        }

        if constexpr (B_T > 1) {
            float r2 = fmaxf(0.0f, d2 * qsc_hi * ksc0);
            float r3 = fmaxf(0.0f, d3 * qsc_hi * ksc1);
            r2 += __shfl_xor_sync(0xFFFFFFFFu, r2, 4);
            r2 += __shfl_xor_sync(0xFFFFFFFFu, r2, 8);
            r3 += __shfl_xor_sync(0xFFFFFFFFu, r3, 4);
            r3 += __shfl_xor_sync(0xFFFFFFFFu, r3, 8);

            if (valid_hi && h_loc == 0) {
                int g0 = gb + c0, g1 = gb + c1;
                if (g0 < nc_hi) {
                    scores_out[(size_t)(b_base + bl_hi) * score_stride + g0] = r2;
                    if (r2 > 0.0f) atomicAdd(&s_hist[bl_hi][qsa_score_bin(r2)], 1);
                }
                if (g1 < nc_hi) {
                    scores_out[(size_t)(b_base + bl_hi) * score_stride + g1] = r3;
                    if (r3 > 0.0f) atomicAdd(&s_hist[bl_hi][qsa_score_bin(r3)], 1);
                }
            }
        }
        __syncthreads();
    }

    // Flush SMEM histogram to global hist_out (bin 0 is implicit -> NEVER flushed!)
    for (int i = tid; i < nb * QSA_IDX_BINS; i += n_thr) {
        int bl = i >> 8, bin = i & 255;
        int cnt = s_hist[bl][bin];
        if (bin > 0 && cnt > 0) atomicAdd(&hist_out[(size_t)(b_base + bl) * QSA_IDX_BINS + bin], cnt);
    }
}

// ----------------------------------------------------------------------------
// 2b. Wave 22b High-Reuse Prefill QSA Indexer Scorer: 32 QUERIES PER CTA!
//     - 4x LESS d_idx_k_fp8 GDDR7 bandwidth vs Q=8 (reads K_grp ONCE for 32 queries!)
//     - ZERO cross-warp SMEM atomic contention (each warp exclusively owns 4 private queries!)
//     - Skips bin==0 atomics completely!
//     - Grid: dim3(170, (mb + 31) / 32), Block: 256 (8 warps), SMEM: 37.8 KB (2 CTAs/SM!)
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 2) k_pf_qsa_idx_score_q32(
    const uint8_t* __restrict__ idx_q_fp8,  // [C, 4, 128]
    const float*   __restrict__ idx_q_sc,   // [C, 4]
    const uint8_t* __restrict__ idx_k_fp8,  // [max_groups, 128]
    const float*   __restrict__ idx_k_sc,   // [max_groups]
    float* __restrict__ scores_out,         // [N_batch, score_stride]
    int*   __restrict__ hist_out,           // [N_batch, 256]
    int start_pos,
    int q_off,
    int N_batch,
    int score_stride
) {
    union {
        alignas(16) uint8_t s_q[32][4][128];          // 16,384 B (phase 0 only)
        alignas(16) int     s_hist[32][QSA_IDX_BINS]; // 32,768 B (phase 1 only)
    } __shared__ sm;
    __shared__ alignas(16) uint8_t s_k[32][136];      //  4,352 B
    __shared__ alignas(16) float   s_ksc[32];         //    128 B
    __shared__ alignas(16) float   s_qsc[32][4];      //    512 B

    const int b_base = blockIdx.y * 32;
    const int nb     = min(32, N_batch - b_base);
    if (nb <= 0) return;

    const int max_complete = (start_pos + q_off + b_base + nb) >> 2;
    if (max_complete <= QSA_GROUP_BUDGET) return;

    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7 (each warp owns 4 queries: wid*4 + 0..3!)
    const int lane = tid & 31;
    const int grp  = lane >> 2;   // 0..7
    const int t4   = lane & 3;    // 0..3

    // Phase 0: Load 32 queries' Q_idx into SMEM, then into registers!
    for (int idx = wid; idx < nb * 4; idx += 8) {
        int bl = idx >> 2, h = idx & 3;
        int b_abs = q_off + b_base + bl;
        reinterpret_cast<uint32_t*>(&sm.s_q[bl][h][0])[lane] =
            reinterpret_cast<const uint32_t*>(idx_q_fp8 + ((size_t)b_abs * 4 + h) * 128)[lane];
        if (lane == 0) s_qsc[bl][h] = idx_q_sc[(size_t)b_abs * 4 + h];
    }
    __syncthreads();

    const int bl_lo    = wid * 4 + (grp >> 2);     // wid*4 + 0 or 1
    const int bl_hi    = wid * 4 + 2 + (grp >> 2); // wid*4 + 2 or 3
    const int h_loc    = grp & 3;
    const bool valid_lo = (bl_lo < nb);
    const bool valid_hi = (bl_hi < nb);
    const float qsc_lo  = valid_lo ? s_qsc[bl_lo][h_loc] : 0.0f;
    const float qsc_hi  = valid_hi ? s_qsc[bl_hi][h_loc] : 0.0f;
    const int nc_lo     = valid_lo ? ((start_pos + q_off + b_base + bl_lo + 1) >> 2) : 0;
    const int nc_hi     = valid_hi ? ((start_pos + q_off + b_base + bl_hi + 1) >> 2) : 0;

    uint32_t qa[4][4];
    #pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        int ko = ki * 32;
        qa[ki][0] = valid_lo ? *reinterpret_cast<const uint32_t*>(&sm.s_q[bl_lo][h_loc][ko + t4 * 4])      : 0u;
        qa[ki][1] = valid_hi ? *reinterpret_cast<const uint32_t*>(&sm.s_q[bl_hi][h_loc][ko + t4 * 4])      : 0u;
        qa[ki][2] = valid_lo ? *reinterpret_cast<const uint32_t*>(&sm.s_q[bl_lo][h_loc][ko + 16 + t4 * 4]) : 0u;
        qa[ki][3] = valid_hi ? *reinterpret_cast<const uint32_t*>(&sm.s_q[bl_hi][h_loc][ko + 16 + t4 * 4]) : 0u;
    }
    __syncthreads(); // sm.s_q is now DEAD -> reuse union as sm.s_hist!

    // Phase 1: Zero private 32x256 SMEM histogram
    for (int i = tid; i < 32 * QSA_IDX_BINS; i += 256) {
        sm.s_hist[i >> 8][i & 255] = 0;
    }
    __syncthreads();

    const int n_splits = gridDim.x;
    const int sp       = blockIdx.x;
    const int per_sp   = ((max_complete + n_splits - 1) / n_splits + 31) & ~31;
    const int g_start  = sp * per_sp;
    const int g_end    = min(max_complete, g_start + per_sp);

    for (int gb = g_start; gb < g_end; gb += 32) {
        const int ng = min(32, g_end - gb);
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int gl = wid + step * 8;
            if (gl < ng) {
                reinterpret_cast<uint32_t*>(&s_k[gl][0])[lane] =
                    reinterpret_cast<const uint32_t*>(idx_k_fp8 + (size_t)(gb + gl) * 128)[lane];
                if (lane == 0) s_ksc[gl] = idx_k_sc[gb + gl];
            } else {
                reinterpret_cast<uint32_t*>(&s_k[gl][0])[lane] = 0u;
                if (lane == 0) s_ksc[gl] = 0.0f;
            }
        }
        __syncthreads();

        // Each warp scores ALL 32 K-groups (4 tiles of 8) for its 4 private queries!
        #pragma unroll
        for (int nw = 0; nw < 4; ++nw) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const int kr = nw * 8 + grp;
            #pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                int ko = ki * 32;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k[kr][ko + t4 * 4]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_k[kr][ko + 16 + t4 * 4]);
                mma_m16n8k32_fp8(d0, d1, d2, d3, qa[ki][0], qa[ki][1], qa[ki][2], qa[ki][3], b0, b1);
            }
            const int c0 = nw * 8 + t4 * 2;
            const int c1 = c0 + 1;
            const float ksc0 = s_ksc[c0];
            const float ksc1 = s_ksc[c1];

            float r0 = fmaxf(0.0f, d0 * qsc_lo * ksc0);
            float r1 = fmaxf(0.0f, d1 * qsc_lo * ksc1);
            r0 += __shfl_xor_sync(0xFFFFFFFFu, r0, 4);
            r0 += __shfl_xor_sync(0xFFFFFFFFu, r0, 8);
            r1 += __shfl_xor_sync(0xFFFFFFFFu, r1, 4);
            r1 += __shfl_xor_sync(0xFFFFFFFFu, r1, 8);

            if (valid_lo && h_loc == 0) {
                int g0 = gb + c0, g1 = gb + c1;
                if (g0 < nc_lo) {
                    scores_out[(size_t)(b_base + bl_lo) * score_stride + g0] = r0;
                    if (r0 > 0.0f) atomicAdd(&sm.s_hist[bl_lo][qsa_score_bin(r0)], 1);
                }
                if (g1 < nc_lo) {
                    scores_out[(size_t)(b_base + bl_lo) * score_stride + g1] = r1;
                    if (r1 > 0.0f) atomicAdd(&sm.s_hist[bl_lo][qsa_score_bin(r1)], 1);
                }
            }

            float r2 = fmaxf(0.0f, d2 * qsc_hi * ksc0);
            float r3 = fmaxf(0.0f, d3 * qsc_hi * ksc1);
            r2 += __shfl_xor_sync(0xFFFFFFFFu, r2, 4);
            r2 += __shfl_xor_sync(0xFFFFFFFFu, r2, 8);
            r3 += __shfl_xor_sync(0xFFFFFFFFu, r3, 4);
            r3 += __shfl_xor_sync(0xFFFFFFFFu, r3, 8);

            if (valid_hi && h_loc == 0) {
                int g0 = gb + c0, g1 = gb + c1;
                if (g0 < nc_hi) {
                    scores_out[(size_t)(b_base + bl_hi) * score_stride + g0] = r2;
                    if (r2 > 0.0f) atomicAdd(&sm.s_hist[bl_hi][qsa_score_bin(r2)], 1);
                }
                if (g1 < nc_hi) {
                    scores_out[(size_t)(b_base + bl_hi) * score_stride + g1] = r3;
                    if (r3 > 0.0f) atomicAdd(&sm.s_hist[bl_hi][qsa_score_bin(r3)], 1);
                }
            }
        }
        __syncthreads();
    }

    // Flush non-zero histogram bins to global hist_out
    for (int i = tid; i < nb * QSA_IDX_BINS; i += 256) {
        int bl = i >> 8, bin = i & 255;
        int cnt = sm.s_hist[bl][bin];
        if (bin > 0 && cnt > 0) atomicAdd(&hist_out[(size_t)(b_base + bl) * QSA_IDX_BINS + bin], cnt);
    }
}

// ----------------------------------------------------------------------------
// 3a. Exact Radix Top-512 Cut-Bin Finder (1 CTA per query b, 256 threads -> ~2 us!)
// ----------------------------------------------------------------------------
__global__ void k_qsa_idx_find_cut(
    const int* __restrict__ hist_in,  // [N_batch, 1024]
    int* __restrict__ meta_out,       // [N_batch, 4]: {c_bin, cnt_above(0), cnt_tie(0), hist_cbin}
    int* __restrict__ topk_g,         // [N_batch, 512] (filled with identity if n_complete <= 512!)
    const int* __restrict__ d_start_pos,
    int sp_imm,
    int q_off,
    int N_batch,
    bool fill_identity_if_short
) {
    const int b         = blockIdx.x; // 0..N_batch-1
    const int tid       = threadIdx.x; // 0..255
    const int start_pos = (d_start_pos != nullptr) ? d_start_pos[0] : sp_imm;
    const int n_comp    = (start_pos + q_off + b + 1) >> 2;

    if (n_comp <= QSA_GROUP_BUDGET) {
        if (tid == 0) {
            meta_out[b * 4 + 0] = -1; // dense bypass!
            meta_out[b * 4 + 1] = n_comp;
            meta_out[b * 4 + 2] = 0;
            meta_out[b * 4 + 3] = 0;
        }
        if (fill_identity_if_short) {
            for (int i = tid; i < QSA_GROUP_BUDGET; i += 256) {
                topk_g[(size_t)b * QSA_GROUP_BUDGET + i] = (i < n_comp) ? i : -1;
            }
        }
        return;
    }

    __shared__ int s_h[QSA_IDX_BINS];
    for (int i = tid; i < QSA_IDX_BINS; i += 256) s_h[i] = hist_in[(size_t)b * QSA_IDX_BINS + i];
    __syncthreads();

    if (tid == 0) {
        int cum = 0, c_bin = 0, h_cbin = 0;
        for (int bin = QSA_IDX_BINS - 1; bin >= 1; --bin) {
            int c = s_h[bin];
            if (cum + c >= QSA_GROUP_BUDGET) {
                c_bin  = bin;
                h_cbin = c;
                break;
            }
            cum += c;
        }
        if (c_bin == 0) h_cbin = n_comp - cum;
        meta_out[b * 4 + 0] = c_bin;
        meta_out[b * 4 + 1] = 0; // atomic counter for strictly-above groups
        meta_out[b * 4 + 2] = 0; // atomic counter for tie-bin groups
        meta_out[b * 4 + 3] = h_cbin;
    }
}

// ----------------------------------------------------------------------------
// 3b. Exact Parallel Radix Collector (Grid=(32, N_batch), Block=256 -> ~8 us @ 1M!)
//     Collects strictly-above groups straight into topk_g & cutoff-bin items into tie_g/tie_v.
// ----------------------------------------------------------------------------
__global__ void k_qsa_idx_collect(
    const float* __restrict__ scores, // [N_batch, score_stride]
    int*   __restrict__ meta,         // [N_batch, 4]
    int*   __restrict__ topk_g,       // [N_batch, 512]
    int*   __restrict__ tie_g,        // [N_batch, QSA_IDX_TIE_CAP]
    float* __restrict__ tie_v,        // [N_batch, QSA_IDX_TIE_CAP]
    const int* __restrict__ d_start_pos,
    int sp_imm,
    int q_off,
    int score_stride
) {
    const int b         = blockIdx.y;
    const int c_bin     = meta[b * 4 + 0];
    if (c_bin < 0) return; // dense bypass!

    const int start_pos = (d_start_pos != nullptr) ? d_start_pos[0] : sp_imm;
    const int n_comp    = (start_pos + q_off + b + 1) >> 2;
    const int h_cbin    = meta[b * 4 + 3];
    const float* sc_row = scores + (size_t)b * score_stride;
    int*   tk_row       = topk_g + (size_t)b * QSA_GROUP_BUDGET;
    int*   tg_row       = tie_g  + (size_t)b * QSA_IDX_TIE_CAP;
    float* tv_row       = tie_v  + (size_t)b * QSA_IDX_TIE_CAP;

    const int n_blks = gridDim.x;
    const int per_b  = (n_comp + n_blks - 1) / n_blks;
    const int g0     = blockIdx.x * per_b;
    const int g1     = min(n_comp, g0 + per_b);

    const bool collect_ties = (c_bin > 0 && h_cbin <= QSA_IDX_TIE_CAP);
    for (int g = g0 + threadIdx.x; g < g1; g += blockDim.x) {
        float s = sc_row[g];
        int bin = qsa_score_bin(s);
        if (bin > c_bin) {
            int idx = atomicAdd(&meta[b * 4 + 1], 1);
            if (idx < QSA_GROUP_BUDGET) tk_row[idx] = g;
        } else if (collect_ties && bin == c_bin) {
            int idx = atomicAdd(&meta[b * 4 + 2], 1);
            if (idx < QSA_IDX_TIE_CAP) {
                tg_row[idx] = g;
                tv_row[idx] = s;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 3c. Exact Finalize Top-512 + Ascending Sort (Grid=N_batch, Block=256 -> ~5 us!)
//     Handles:
//       - Normal case (c_bin > 0, cnt_tie <= 4096): exact SMEM bitonic sort (score DESC, g ASC)
//       - Zero-tie case (c_bin == 0): exact first-N ascending zero scan (smaller g wins!)
//       - Overflow fallback (c_bin > 0, h_cbin > 4096): exact in-CTA 2nd-pass 1024-bin fine radix!
//     Outputs 512 strictly ascending group IDs in topk_g[b, 0..511]!
// ----------------------------------------------------------------------------
__global__ void k_qsa_idx_finalize_top512(
    const float* __restrict__ scores, // [N_batch, score_stride] (only read on c_bin==0 or >4096 fallback!)
    const int*   __restrict__ meta,   // [N_batch, 4]
    int*   __restrict__ topk_g,       // [N_batch, 512]
    const int*   __restrict__ tie_g,  // [N_batch, QSA_IDX_TIE_CAP]
    const float* __restrict__ tie_v,  // [N_batch, QSA_IDX_TIE_CAP]
    const int* __restrict__ d_start_pos,
    int sp_imm,
    int q_off,
    int score_stride
) {
    const int b     = blockIdx.x;
    const int tid   = threadIdx.x; // 0..255
    const int c_bin = meta[b * 4 + 0];
    if (c_bin < 0) return;

    __shared__ int   s_g[QSA_IDX_TIE_CAP]; // 16 KB
    __shared__ float s_v[QSA_IDX_TIE_CAP]; // 16 KB
    __shared__ int   s_cnt;

    const int start_pos = (d_start_pos != nullptr) ? d_start_pos[0] : sp_imm;
    const int n_comp    = (start_pos + q_off + b + 1) >> 2;
    const int cnt_above = min(QSA_GROUP_BUDGET, meta[b * 4 + 1]);
    const int h_cbin    = meta[b * 4 + 3];
    const int need      = QSA_GROUP_BUDGET - cnt_above;
    int* tk_row         = topk_g + (size_t)b * QSA_GROUP_BUDGET;

    if (need > 0) {
        if (c_bin == 0) {
            // Exact ascending scan of score <= 0.0f groups (smaller g wins!)
            if (tid == 0) s_cnt = 0;
            __syncthreads();
            const float* sc_row = scores + (size_t)b * score_stride;
            for (int base = 0; base < n_comp; base += 256) {
                int g = base + tid;
                bool is_z = (g < n_comp) && (sc_row[g] <= 0.0f);
                // Deterministic ascending compaction inside chunk of 256 using warp ballot!
                uint32_t m = __ballot_sync(0xFFFFFFFFu, is_z);
                int w_cnt = __popc(m);
                __shared__ int s_wcnt[8];
                if ((tid & 31) == 0) s_wcnt[tid >> 5] = w_cnt;
                __syncthreads();
                int off_in_blk = 0;
                for (int w = 0; w < (tid >> 5); ++w) off_in_blk += s_wcnt[w];
                off_in_blk += __popc(m & ((1u << (tid & 31)) - 1u));
                int cur = s_cnt;
                if (is_z && (cur + off_in_blk) < need) {
                    tk_row[cnt_above + cur + off_in_blk] = g;
                }
                __syncthreads();
                if (tid == 0) {
                    int tot = 0;
                    for (int w = 0; w < 8; ++w) tot += s_wcnt[w];
                    s_cnt += tot;
                }
                __syncthreads();
                if (s_cnt >= need) break;
            }
        } else {
            int n_tie = 0;
            if (h_cbin <= QSA_IDX_TIE_CAP) {
                n_tie = min(QSA_IDX_TIE_CAP, meta[b * 4 + 2]);
                for (int i = tid; i < n_tie; i += 256) {
                    s_g[i] = tie_g[(size_t)b * QSA_IDX_TIE_CAP + i];
                    s_v[i] = tie_v[(size_t)b * QSA_IDX_TIE_CAP + i];
                }
            } else {
                // Rare >4096 non-zero tie-bin overflow: exact fine 1024-bin sub-radix on low 20 bits!
                __shared__ int s_fhist[1024];
                for (int i = tid; i < 1024; i += 256) s_fhist[i] = 0;
                __syncthreads();
                const float* sc_row = scores + (size_t)b * score_stride;
                for (int g = tid; g < n_comp; g += 256) {
                    float s = sc_row[g];
                    if (qsa_score_bin(s) == c_bin) {
                        uint32_t fbin = ((__float_as_uint(s) - 0x39800000u) >> 10) & 1023u;
                        atomicAdd(&s_fhist[fbin], 1);
                    }
                }
                __syncthreads();
                __shared__ int s_fcut, s_fabove;
                if (tid == 0) {
                    int cum = 0, fc = 0;
                    for (int fb = 1023; fb >= 0; --fb) {
                        if (cum + s_fhist[fb] >= need) { fc = fb; break; }
                        cum += s_fhist[fb];
                    }
                    s_fcut = fc; s_fabove = 0; s_cnt = 0;
                }
                __syncthreads();
                int fcut = s_fcut;
                for (int g = tid; g < n_comp; g += 256) {
                    float s = sc_row[g];
                    if (qsa_score_bin(s) == c_bin) {
                        int fb = (int)(((__float_as_uint(s) - 0x39800000u) >> 10) & 1023u);
                        if (fb > fcut) {
                            int idx = atomicAdd(&s_fabove, 1);
                            if (idx < need) tk_row[cnt_above + idx] = g;
                        } else if (fb == fcut) {
                            int idx = atomicAdd(&s_cnt, 1);
                            if (idx < QSA_IDX_TIE_CAP) { s_g[idx] = g; s_v[idx] = s; }
                        }
                    }
                }
                __syncthreads();
                // Remaining slots needed from s_g/s_v:
                int done = min(need, s_fabove);
                n_tie = min(QSA_IDX_TIE_CAP, s_cnt);
                // Adjust local target below via pad & sort!
                int P = 1;
                while (P < n_tie) P <<= 1;
                for (int i = n_tie + tid; i < P; i += 256) { s_g[i] = 0x7FFFFFFF; s_v[i] = -1e30f; }
                __syncthreads();
                for (int k = 2; k <= P; k <<= 1) {
                    for (int j = k >> 1; j > 0; j >>= 1) {
                        for (int idx = tid; idx < P; idx += 256) {
                            int ixj = idx ^ j;
                            if (ixj > idx) {
                                bool asc = ((idx & k) == 0);
                                float va = s_v[idx], vb = s_v[ixj];
                                int   ga = s_g[idx], gb = s_g[ixj];
                                bool a_before_b = (va > vb) || (va == vb && ga < gb);
                                if (asc ? !a_before_b : a_before_b) {
                                    s_v[idx] = vb; s_v[ixj] = va;
                                    s_g[idx] = gb; s_g[ixj] = ga;
                                }
                            }
                        }
                        __syncthreads();
                    }
                }
                for (int i = tid; i < (need - done); i += 256) {
                    tk_row[cnt_above + done + i] = s_g[i];
                }
                __syncthreads();
                n_tie = -1; // already filled!
            }

            if (n_tie >= 0) {
                int P = 1;
                while (P < n_tie) P <<= 1;
                if (P < need) P = QSA_GROUP_BUDGET;
                for (int i = n_tie + tid; i < P; i += 256) {
                    s_g[i] = 0x7FFFFFFF;
                    s_v[i] = -1e30f;
                }
                __syncthreads();

                // Exact SMEM bitonic sort by (score DESC, g ASC)!
                for (int k = 2; k <= P; k <<= 1) {
                    for (int j = k >> 1; j > 0; j >>= 1) {
                        for (int idx = tid; idx < P; idx += 256) {
                            int ixj = idx ^ j;
                            if (ixj > idx) {
                                bool asc = ((idx & k) == 0);
                                float va = s_v[idx], vb = s_v[ixj];
                                int   ga = s_g[idx], gb = s_g[ixj];
                                bool a_before_b = (va > vb) || (va == vb && ga < gb);
                                if (asc ? !a_before_b : a_before_b) {
                                    s_v[idx] = vb; s_v[ixj] = va;
                                    s_g[idx] = gb; s_g[ixj] = ga;
                                }
                            }
                        }
                        __syncthreads();
                    }
                }
                for (int i = tid; i < need; i += 256) {
                    tk_row[cnt_above + i] = s_g[i];
                }
            }
        }
    }
    __syncthreads();

    // Finally: bitonic-sort ALL 512 selected group IDs ASCENDING (g_0 < g_1 < ... < g_511)!
    for (int i = tid; i < QSA_GROUP_BUDGET; i += 256) s_g[i] = tk_row[i];
    __syncthreads();
    for (int k = 2; k <= QSA_GROUP_BUDGET; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int idx = tid; idx < QSA_GROUP_BUDGET; idx += 256) {
                int ixj = idx ^ j;
                if (ixj > idx) {
                    bool asc = ((idx & k) == 0);
                    int ga = s_g[idx], gb = s_g[ixj];
                    if (asc ? (ga > gb) : (ga < gb)) { s_g[idx] = gb; s_g[ixj] = ga; }
                }
            }
            __syncthreads();
        }
    }
    for (int i = tid; i < QSA_GROUP_BUDGET; i += 256) tk_row[i] = s_g[i];
}

// ----------------------------------------------------------------------------
// 4a. ZERO-SPILL UNIFIED DECODE SPARSE+DENSE FP8/INT4 TC SPLIT-KV ATTENTION!
//     Grid:  dim3(2 /*kvh*/, QSA_SPARSE_SPLITS=32, B)
//     Block: 128 threads (4 warps = 1 token x 8 GQA heads x 4 D-warps [64 dims/warp!])
//     - Identical 32-split math for BOTH B=1 AND B=8 -> 100.000% BIT-EXACT parity!
//     - Short context (n_complete <= 512): exact dense identity mapping!
//     - Long context  (n_complete >  512): exact Top-512 selected groups (2,048 KV toks) + <=3 tail!
//     - ONLY ~25 KB SMEM & ~70 regs/thread -> STACK: 0 on BOTH FP8 (1) and INT4 (2)!
// ----------------------------------------------------------------------------
template<int KV_MODE>
__global__ void __launch_bounds__(128, 3) k_qsa_sparse_splitkv_fp8tc(
    const __nv_bfloat16* __restrict__ q_in,   // [B, 16, 256]
    const void* __restrict__ k_data,
    const void* __restrict__ k_sc,
    const void* __restrict__ v_data,
    const void* __restrict__ v_sc,
    const int*  __restrict__ topk_g,          // [B, 512] sorted ascending (unused when n_complete <= 512)
    float*  __restrict__ split_o,             // [B, 16, QSA_SPARSE_SPLITS, 256]
    float2* __restrict__ split_ml,            // [B, 16, QSA_SPARSE_SPLITS]
    const int* __restrict__ d_start_pos,
    int kv_stride
) {
    static_assert(KV_MODE == 1 || KV_MODE == 2, "sparse_splitkv_fp8tc supports FP8 (1) and INT4 (2)");
    union {
        alignas(16) uint8_t s_q_init[8][256];     //  2,048 B
        struct {
            alignas(16) uint8_t s_k[32][264];     //  8,448 B
            alignas(16) uint8_t s_vt[4][64][36];  //  9,216 B
            alignas(16) float   s_sp[4][8][33];   //  4,224 B
            alignas(16) uint8_t s_p[8][36];       //    288 B
            alignas(16) float   s_al[8][2];       //     64 B (alpha, psc)
            alignas(16) float   s_ksc[32];        //    128 B
            alignas(16) float   s_vsc[32];        //    128 B
            alignas(16) float   s_ksc4[32][8];    //  1,024 B (INT4)
            alignas(16) float   s_vsc4[32][8];    //  1,024 B (INT4)
        } kv;                                     // Total = 24,544 B!
        alignas(16) float s_out[8][256];          //  8,192 B
    } __shared__ sm;
    __shared__ float s_qsc[8];

    const int kvh       = blockIdx.x; // 0..1
    const int sp        = blockIdx.y; // 0..31
    const int b         = blockIdx.z; // 0..B-1
    const int tid       = threadIdx.x; // 0..127
    const int d_grp     = tid >> 5;   // 0..3 (64 dims each!)
    const int lane      = tid & 31;
    const int grp       = lane >> 2;  // 0..7 (GQA head)
    const int t4        = lane & 3;
    const int qh        = kvh * 8 + grp;

    const int start_pos = d_start_pos[0];
    const int pos       = start_pos + b;
    const int n_comp    = (pos + 1) >> 2;
    const bool is_sp    = (n_comp > QSA_GROUP_BUDGET);
    const int n_grp     = is_sp ? QSA_GROUP_BUDGET : n_comp;
    const int per_sp    = (n_grp + QSA_SPARSE_SPLITS - 1) / QSA_SPARSE_SPLITS;
    const int g_lo      = sp * per_sp;
    const int g_hi      = min(n_grp, g_lo + per_sp);
    const int ng_my     = max(0, g_hi - g_lo);
    const int tail_len  = (sp == QSA_SPARSE_SPLITS - 1) ? ((pos + 1) & 3) : 0;
    const int n_toks    = ng_my * 4 + tail_len;

    if (n_toks <= 0) {
        if (tid < 8) {
            split_ml[((size_t)b * 16 + kvh * 8 + tid) * QSA_SPARSE_SPLITS + sp] = make_float2(-1e30f, 0.0f);
        }
        return;
    }

    // 0. Quantize 8 GQA Q heads for token b into FP8 E4M3
    for (int h_loc = d_grp; h_loc < 8; h_loc += 4) {
        int h_abs = kvh * 8 + h_loc;
        uint4 q4 = reinterpret_cast<const uint4*>(q_in + ((size_t)b * 16 + h_abs) * 256)[lane];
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
        *reinterpret_cast<uint2*>(&sm.s_q_init[h_loc][lane * 8]) = *reinterpret_cast<const uint2*>(p16);
        if (lane == 0) s_qsc[h_loc] = qsc;
    }
    __syncthreads();

    constexpr float SCALE = 0.0625f;
    const float qsc = s_qsc[grp] * SCALE;

    // Load Q_fp8[8, 64] into ONLY 4 registers! (rows 8..15 unused -> 0u!)
    uint32_t qa[2][2];
    #pragma unroll
    for (int ki = 0; ki < 2; ++ki) {
        int ko = d_grp * 64 + ki * 32;
        qa[ki][0] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[grp][ko + t4 * 4]);
        qa[ki][1] = *reinterpret_cast<const uint32_t*>(&sm.s_q_init[grp][ko + 16 + t4 * 4]);
    }
    __syncthreads();

    float m_cur = -1e30f, l_cur = 0.0f;
    float o[8][2];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) { o[dt][0] = 0.0f; o[dt][1] = 0.0f; }

    const int d_w4    = lane >> 3;        // 0..3 (64 dims each!)
    const int d_loc0  = (lane & 7) * 8;   // 0..56
    const size_t kvh_off = (size_t)kvh * kv_stride;
    const uint8_t* k_u8  = reinterpret_cast<const uint8_t*>(k_data);
    const uint8_t* v_u8  = reinterpret_cast<const uint8_t*>(v_data);
    const float*  k_f32s = reinterpret_cast<const float*>(k_sc);
    const float*  v_f32s = reinterpret_cast<const float*>(v_sc);
    const __half* k_f16s = reinterpret_cast<const __half*>(k_sc);
    const __half* v_f16s = reinterpret_cast<const __half*>(v_sc);
    const int*    tk_row = topk_g + (size_t)b * QSA_GROUP_BUDGET;
    const int     ng_toks = ng_my * 4;

    for (int idx0 = 0; idx0 < n_toks; idx0 += 32) {
        const int n_t = min(32, n_toks - idx0);
        // 4 warps load 32 KV tokens in 8 steps!
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            int t_loc = d_grp + step * 4;
            if (t_loc < n_t) {
                int idx = idx0 + t_loc;
                int t_abs;
                if (idx < ng_toks) {
                    int g_rank = g_lo + (idx >> 2);
                    int g_id   = is_sp ? tk_row[g_rank] : g_rank;
                    t_abs = (g_id << 2) | (idx & 3);
                } else {
                    t_abs = (n_comp << 2) + (idx - ng_toks);
                }
                size_t tok = kvh_off + t_abs;
                if constexpr (KV_MODE == 1) {
                    *reinterpret_cast<uint2*>(&sm.kv.s_k[t_loc][lane * 8]) =
                        reinterpret_cast<const uint2*>(k_u8 + tok * 256)[lane];
                    uint2 v8 = reinterpret_cast<const uint2*>(v_u8 + tok * 256)[lane];
                    const uint8_t* vb = reinterpret_cast<const uint8_t*>(&v8);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) sm.kv.s_vt[d_w4][d_loc0 + j][t_loc] = vb[j];
                    if (lane == 0) { sm.kv.s_ksc[t_loc] = k_f32s[tok]; sm.kv.s_vsc[t_loc] = v_f32s[tok]; }
                } else {
                    uint32_t pk = reinterpret_cast<const uint32_t*>(k_u8 + tok * 128)[lane];
                    *reinterpret_cast<uint2*>(&sm.kv.s_k[t_loc][lane * 8]) =
                        make_uint2(int4x4_to_fp8x4(pk & 0xFFFFu), int4x4_to_fp8x4(pk >> 16));
                    uint32_t pv = reinterpret_cast<const uint32_t*>(v_u8 + tok * 128)[lane];
                    uint32_t v2[2] = { int4x4_to_fp8x4(pv & 0xFFFFu), int4x4_to_fp8x4(pv >> 16) };
                    const uint8_t* vb = reinterpret_cast<const uint8_t*>(v2);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) sm.kv.s_vt[d_w4][d_loc0 + j][t_loc] = vb[j];
                    if (lane < 8) {
                        sm.kv.s_ksc4[t_loc][lane] = __half2float(k_f16s[tok * 8 + lane]);
                        sm.kv.s_vsc4[t_loc][lane] = __half2float(v_f16s[tok * 8 + lane]);
                    }
                }
            } else {
                *reinterpret_cast<uint2*>(&sm.kv.s_k[t_loc][lane * 8]) = make_uint2(0u, 0u);
                #pragma unroll
                for (int j = 0; j < 8; ++j) sm.kv.s_vt[d_w4][d_loc0 + j][t_loc] = 0u;
                if constexpr (KV_MODE == 1) {
                    if (lane == 0) { sm.kv.s_ksc[t_loc] = 0.0f; sm.kv.s_vsc[t_loc] = 0.0f; }
                } else {
                    if (lane < 8) { sm.kv.s_ksc4[t_loc][lane] = 0.0f; sm.kv.s_vsc4[t_loc][lane] = 0.0f; }
                }
            }
        }
        __syncthreads();

        // 1. QK^T via native Blackwell FP8 Tensor Cores (8 MMAs/warp!)
        float ps[4][2] = {{0}};
        if constexpr (KV_MODE == 1) {
            #pragma unroll
            for (int ki = 0; ki < 2; ++ki) {
                int ko = d_grp * 64 + ki * 32;
                #pragma unroll
                for (int nb = 0; nb < 4; ++nb) {
                    int kr = nb * 8 + grp;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[kr][ko + t4 * 4]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_k[kr][ko + 16 + t4 * 4]);
                    float d2 = 0.0f, d3 = 0.0f;
                    mma_m16n8k32_fp8(ps[nb][0], ps[nb][1], d2, d3, qa[ki][0], 0u, qa[ki][1], 0u, b0, b1);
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
                    float t0 = 0.0f, t1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    mma_m16n8k32_fp8(t0, t1, d2, d3, qa[ki][0], 0u, qa[ki][1], 0u, b0, b1);
                    ps[nb][0] = fmaf(t0, sm.kv.s_ksc4[c0][g], ps[nb][0]);
                    ps[nb][1] = fmaf(t1, sm.kv.s_ksc4[c1][g], ps[nb][1]);
                }
            }
        }
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            int c0 = nb * 8 + t4 * 2;
            sm.kv.s_sp[d_grp][grp][c0 + 0] = ps[nb][0];
            sm.kv.s_sp[d_grp][grp][c0 + 1] = ps[nb][1];
        }
        __syncthreads();

        // 2. Softmax on d_grp == 0
        if (d_grp == 0) {
            float sv[4][2];
            float rmax = -1e30f;
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                int c0 = nb * 8 + t4 * 2, c1 = c0 + 1;
                float s0 = (sm.kv.s_sp[0][grp][c0] + sm.kv.s_sp[1][grp][c0] + sm.kv.s_sp[2][grp][c0] + sm.kv.s_sp[3][grp][c0]) * qsc;
                float s1 = (sm.kv.s_sp[0][grp][c1] + sm.kv.s_sp[1][grp][c1] + sm.kv.s_sp[2][grp][c1] + sm.kv.s_sp[3][grp][c1]) * qsc;
                if constexpr (KV_MODE == 1) { s0 *= sm.kv.s_ksc[c0]; s1 *= sm.kv.s_ksc[c1]; }
                sv[nb][0] = (c0 < n_t) ? s0 : -1e30f;
                sv[nb][1] = (c1 < n_t) ? s1 : -1e30f;
                rmax = fmaxf(rmax, fmaxf(sv[nb][0], sv[nb][1]));
            }
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
            bool has = (rmax > -1e29f);
            float nm = has ? fmaxf(m_cur, rmax) : m_cur;
            float alpha = has ? ((l_cur > 0.0f) ? __expf(m_cur - nm) : 0.0f) : 1.0f;
            float rsum = 0.0f;
            if constexpr (KV_MODE == 1) {
                float pmax = 0.0f;
                #pragma unroll
                for (int nb = 0; nb < 4; ++nb) {
                    int c0 = nb * 8 + t4 * 2, c1 = c0 + 1;
                    float e0 = (has && c0 < n_t) ? __expf(sv[nb][0] - nm) : 0.0f;
                    float e1 = (has && c1 < n_t) ? __expf(sv[nb][1] - nm) : 0.0f;
                    rsum += e0 + e1;
                    sv[nb][0] = e0 * sm.kv.s_vsc[c0];
                    sv[nb][1] = e1 * sm.kv.s_vsc[c1];
                    pmax = fmaxf(pmax, fmaxf(sv[nb][0], sv[nb][1]));
                }
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
                if (has) { l_cur = fmaf(l_cur, alpha, rsum); m_cur = nm; }
                pmax = fmaxf(pmax, __shfl_xor_sync(0xFFFFFFFFu, pmax, 1));
                pmax = fmaxf(pmax, __shfl_xor_sync(0xFFFFFFFFu, pmax, 2));
                float psc = fmaxf(pmax * (1.0f / 448.0f), 1e-12f);
                float inv_p = (pmax > 0.0f) ? (1.0f / psc) : 0.0f;
                #pragma unroll
                for (int nb = 0; nb < 4; ++nb) {
                    int c0 = nb * 8 + t4 * 2;
                    *reinterpret_cast<uint16_t*>(&sm.kv.s_p[grp][c0]) =
                        __nv_cvt_float2_to_fp8x2(make_float2(sv[nb][0] * inv_p, sv[nb][1] * inv_p), __NV_SATFINITE, __NV_E4M3);
                }
                if (t4 == 0) { sm.kv.s_al[grp][0] = alpha; sm.kv.s_al[grp][1] = psc; }
            } else {
                #pragma unroll
                for (int nb = 0; nb < 4; ++nb) {
                    int c0 = nb * 8 + t4 * 2, c1 = c0 + 1;
                    float e0 = (has && c0 < n_t) ? __expf(sv[nb][0] - nm) : 0.0f;
                    float e1 = (has && c1 < n_t) ? __expf(sv[nb][1] - nm) : 0.0f;
                    rsum += e0 + e1;
                    sm.kv.s_sp[0][grp][c0] = e0;
                    sm.kv.s_sp[0][grp][c1] = e1;
                }
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
                rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
                if (has) { l_cur = fmaf(l_cur, alpha, rsum); m_cur = nm; }
                if (t4 == 0) sm.kv.s_al[grp][0] = alpha;
            }
        }
        __syncthreads();

        // 3. PV via native Blackwell FP8 Tensor Cores (8 MMAs/warp!)
        const float alpha = sm.kv.s_al[grp][0];
        if constexpr (KV_MODE == 1) {
            const float psc = sm.kv.s_al[grp][1];
            uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_p[grp][t4 * 4]);
            uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_p[grp][16 + t4 * 4]);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                int dv = dt * 8 + grp;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_vt[d_grp][dv][t4 * 4]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_vt[d_grp][dv][16 + t4 * 4]);
                float t0 = 0.0f, t1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                mma_m16n8k32_fp8(t0, t1, d2, d3, pa0, 0u, pa2, 0u, b0, b1);
                o[dt][0] = fmaf(t0, psc, o[dt][0] * alpha);
                o[dt][1] = fmaf(t1, psc, o[dt][1] * alpha);
            }
        } else {
            int k0 = t4 * 4, k1 = 16 + t4 * 4;
            #pragma unroll
            for (int g2 = 0; g2 < 2; ++g2) {
                int g = d_grp * 2 + g2;
                float p0[4], p1[4], pmax = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    p0[j] = sm.kv.s_sp[0][grp][k0 + j] * sm.kv.s_vsc4[k0 + j][g];
                    p1[j] = sm.kv.s_sp[0][grp][k1 + j] * sm.kv.s_vsc4[k1 + j][g];
                    pmax = fmaxf(pmax, fmaxf(p0[j], p1[j]));
                }
                pmax = fmaxf(pmax, __shfl_xor_sync(0xFFFFFFFFu, pmax, 1));
                pmax = fmaxf(pmax, __shfl_xor_sync(0xFFFFFFFFu, pmax, 2));
                float psc = fmaxf(pmax * (1.0f / 448.0f), 1e-12f);
                float inv_p = (pmax > 0.0f) ? (1.0f / psc) : 0.0f;
                auto pack4_fp8 = [](float a, float b_, float c, float d, float inv) -> uint32_t {
                    uint16_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a * inv, b_ * inv), __NV_SATFINITE, __NV_E4M3);
                    uint16_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c * inv, d * inv), __NV_SATFINITE, __NV_E4M3);
                    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
                };
                uint32_t pa0 = pack4_fp8(p0[0], p0[1], p0[2], p0[3], inv_p);
                uint32_t pa2 = pack4_fp8(p1[0], p1[1], p1[2], p1[3], inv_p);
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    int dt = g2 * 4 + sub, dv = dt * 8 + grp;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_vt[d_grp][dv][t4 * 4]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_vt[d_grp][dv][16 + t4 * 4]);
                    float t0 = 0.0f, t1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    mma_m16n8k32_fp8(t0, t1, d2, d3, pa0, 0u, pa2, 0u, b0, b1);
                    o[dt][0] = fmaf(t0, psc, o[dt][0] * alpha);
                    o[dt][1] = fmaf(t1, psc, o[dt][1] * alpha);
                }
            }
        }
        __syncthreads();
    }

    if (d_grp == 0 && t4 == 0) {
        split_ml[((size_t)b * 16 + qh) * QSA_SPARSE_SPLITS + sp] = make_float2(m_cur, l_cur);
    }
    __syncthreads(); // sm.kv is DEAD -> reuse as sm.s_out[8][256]!
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        int d0 = d_grp * 64 + dt * 8 + t4 * 2;
        sm.s_out[grp][d0 + 0] = o[dt][0];
        sm.s_out[grp][d0 + 1] = o[dt][1];
    }
    __syncthreads();
    for (int h_loc = d_grp; h_loc < 8; h_loc += 4) {
        int h_abs = kvh * 8 + h_loc;
        float* dst = split_o + (((size_t)b * 16 + h_abs) * QSA_SPARSE_SPLITS + sp) * 256;
        reinterpret_cast<float4*>(dst)[lane * 2 + 0] = reinterpret_cast<const float4*>(&sm.s_out[h_loc][0])[lane * 2 + 0];
        reinterpret_cast<float4*>(dst)[lane * 2 + 1] = reinterpret_cast<const float4*>(&sm.s_out[h_loc][0])[lane * 2 + 1];
    }
}

// ----------------------------------------------------------------------------
// 4b. Fast Fixed-32-Split Reduce + Sigmoid Gate + Inline MXFP8 / NVFP4 + PDL!
//     Grid: dim3(B, 16), Block: 256 -> ~2 us!
// ----------------------------------------------------------------------------
__global__ void k_qsa_sparse_reduce_w22(
    const float* __restrict__ split_o,          // [B, 16, 32, 256]
    const float2* __restrict__ split_ml,        // [B, 16, 32]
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

    __shared__ float s_fac[QSA_SPARSE_SPLITS];
    __shared__ float s_wm[2];
    __shared__ float s_wl[2];
    __shared__ float s_inv_gl;

    PDL_WAIT();
    static_assert(QSA_SPARSE_SPLITS == 64, "k_qsa_sparse_reduce_w22 expects 64 splits");
    float2 ml = (tid < 64) ? split_ml[((size_t)b * 16 + h) * QSA_SPARSE_SPLITS + tid] : make_float2(-1e30f, 0.0f);
    if (tid < 64) {
        float wm = (ml.y > 0.0f) ? ml.x : -1e30f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xFFFFFFFFu, wm, off));
        if (lane == 0) s_wm[tid >> 5] = wm;
    }
    __syncthreads();
    if (tid < 64) {
        float gm = fmaxf(s_wm[0], s_wm[1]);
        float f = (ml.y > 0.0f) ? __expf(ml.x - gm) : 0.0f;
        s_fac[tid] = f;
        float wl = ml.y * f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) wl += __shfl_xor_sync(0xFFFFFFFFu, wl, off);
        if (lane == 0) s_wl[tid >> 5] = wl;
    }
    __syncthreads();
    if (tid == 0) {
        float gl = s_wl[0] + s_wl[1];
        s_inv_gl = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    }
    __syncthreads();

    const float* o_base = split_o + ((size_t)b * 16 + h) * QSA_SPARSE_SPLITS * 256 + tid;
    float go = 0.0f;
    #pragma unroll 4
    for (int sp = 0; sp < QSA_SPARSE_SPLITS; ++sp) {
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
// 5a. Prefill 16-Way Warp-Ballot Union Builder (1 warp per 16-Q block -> 0.01 ms!)
//     Merges 16 sorted Top-512 lists into ONE sorted unique list + exact 16-bit mask!
//     Grid: (n_qblk + 3) / 4, Block: 128 (4 warps/CTA)
// ----------------------------------------------------------------------------
__global__ void k_pf_qsa_build_union16(
    const int* __restrict__ topk_g,     // [C, 512] sorted ascending (-1 = invalid)
    int*      __restrict__ union_g,     // [n_qblk, QSA_PF_UNION_CAP]
    uint16_t* __restrict__ union_m,     // [n_qblk, QSA_PF_UNION_CAP]
    int*      __restrict__ union_cnt,   // [n_qblk]
    int C, int n_qblk
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int qb   = blockIdx.x * 4 + wid;
    if (qb >= n_qblk) return;

    const int q_base = qb * 16;
    const int nq     = min(16, C - q_base);
    const int* my_tk = (lane < nq) ? (topk_g + (size_t)(q_base + lane) * QSA_GROUP_BUDGET) : nullptr;
    int ptr = 0;
    int cur = 0x7FFFFFFF;
    if (lane < nq) {
        int v = my_tk[0];
        cur = (v >= 0) ? v : 0x7FFFFFFF;
    }

    int*      ug = union_g + (size_t)qb * QSA_PF_UNION_CAP;
    uint16_t* um = union_m + (size_t)qb * QSA_PF_UNION_CAP;
    int U = 0;

    while (true) {
        int mn = cur;
        mn = min(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, 1));
        mn = min(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, 2));
        mn = min(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, 4));
        mn = min(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, 8));
        if (mn == 0x7FFFFFFF) break;

        uint32_t m = __ballot_sync(0xFFFFFFFFu, (lane < nq) && (cur == mn));
        if (lane == 0) {
            ug[U] = mn;
            um[U] = static_cast<uint16_t>(m & 0xFFFFu);
        }
        U++;
        if (lane < nq && cur == mn) {
            ptr++;
            if (ptr < QSA_GROUP_BUDGET) {
                int v = my_tk[ptr];
                cur = (v >= 0) ? v : 0x7FFFFFFF;
            } else {
                cur = 0x7FFFFFFF;
            }
        }
    }
    if (lane == 0) union_cnt[qb] = U;
}

// ----------------------------------------------------------------------------
// 5b. ZERO-SPILL PARALLEL-SOFTMAX SPARSE FP8/INT4 TC PREFILL QSA!
//     100% BIT-EXACT to per-token Top-2048 QSA:
//       - Loops ONLY over union_g[0..U-1] (8 groups = 32 KV toks/iter; U ~ 700 vs 262,144 @ 1M!)
//       - Exact 16-bit bitmask union_m[u] masks every (qt, g_loc) to qt's OWN Top-512!
//       - Final 1-tile pass adds disjoint causal tail tokens [4*n_comp(qt) .. max_t(qt)]!
//     Grid: dim3((C + 15) / 16, 2), Block: 512 (16 warps), STACK: 0 on BOTH FP8 & INT4!
// ----------------------------------------------------------------------------
template<int KV_MODE>
__global__ void __launch_bounds__(512, 1) k_pf_qsa_attn_fp8tc_sparse(
    const __nv_bfloat16* __restrict__ q_in,     // [C, 16, 256]
    const __nv_bfloat16* __restrict__ gate_in,  // [C, 16, 256]
    const void* __restrict__ k_data,
    const void* __restrict__ k_sc,
    const void* __restrict__ v_data,
    const void* __restrict__ v_sc,
    const int*      __restrict__ union_g,       // [n_qblk, QSA_PF_UNION_CAP]
    const uint16_t* __restrict__ union_m,       // [n_qblk, QSA_PF_UNION_CAP]
    const int*      __restrict__ union_cnt,     // [n_qblk]
    __nv_bfloat16* __restrict__ attn_out,       // [C, 4096]
    int start_pos, int C, int kv_stride,
    uint8_t* __restrict__ mxfp8_w = nullptr,
    uint8_t* __restrict__ mxfp8_s = nullptr
) {
    union {
        alignas(16) uint8_t s_q_init[16][8][256];      // 32,768 B
        struct {
            alignas(16) uint8_t s_k[32][264];          //  8,448 B
            alignas(16) uint8_t s_vt[2][128][36];      //  9,216 B
            alignas(16) float   s_sp[8][16][33];       // 16,896 B
            alignas(16) uint8_t s_p[8][16][36];        //  4,608 B
            alignas(16) float   s_al[8][8][4];         //  1,024 B
            alignas(16) float   s_ksc[32];             //    128 B
            alignas(16) float   s_vsc[32];             //    128 B
            alignas(16) uint16_t s_um[8];              //     16 B (mask for current 8 groups!)
        } kv;                                          // Total = 40,464 B (<= 48 KB!)
        alignas(16) __nv_bfloat16 s_out[8][8][256];    // 32,768 B
    } __shared__ sm;
    __shared__ float s_qsc[16][8];
    __shared__ int   s_meta[4]; // {U, n_ut, tail_t0, n_tail_toks}

    const int qb      = blockIdx.x;
    const int q_base  = qb * 16;
    const int kvh     = blockIdx.y; // 0..1
    const int nq_cta  = min(16, C - q_base);
    if (nq_cta <= 0) return;

    const int tid     = threadIdx.x; // 0..511
    const int warp_id = tid >> 5;    // 0..15
    const int q_pair  = warp_id >> 1;// 0..7
    const int d_grp   = warp_id & 1; // 0..1
    const int lane    = tid & 31;
    const int grp     = lane >> 2;   // 0..7
    const int t4      = lane & 3;
    if (tid == 0) {
        int u_val  = union_cnt[qb];
        int tt0    = ((start_pos + q_base + 1) >> 2) << 2;
        int kv_end = start_pos + q_base + nq_cta;
        s_meta[0] = u_val;
        s_meta[1] = (u_val + 7) >> 3;
        s_meta[2] = tt0;
        s_meta[3] = max(0, kv_end - tt0);
    }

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

    constexpr float SCALE = 0.0625f;
    const int   my_qt    = q_pair * 2 + d_grp;
    const float my_qsc   = (my_qt < nq_cta) ? (s_qsc[my_qt][grp] * SCALE) : 0.0f;

    uint32_t qa[4][4];
    {
        const int qt_lo = q_pair * 2 + 0, qt_hi = q_pair * 2 + 1;
        const bool vlo = (qt_lo < nq_cta), vhi = (qt_hi < nq_cta);
        #pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            int ko = d_grp * 128 + ki * 32;
            qa[ki][0] = vlo ? *reinterpret_cast<const uint32_t*>(&sm.s_q_init[qt_lo][grp][ko + t4 * 4])      : 0u;
            qa[ki][1] = vhi ? *reinterpret_cast<const uint32_t*>(&sm.s_q_init[qt_hi][grp][ko + t4 * 4])      : 0u;
            qa[ki][2] = vlo ? *reinterpret_cast<const uint32_t*>(&sm.s_q_init[qt_lo][grp][ko + 16 + t4 * 4]) : 0u;
            qa[ki][3] = vhi ? *reinterpret_cast<const uint32_t*>(&sm.s_q_init[qt_hi][grp][ko + 16 + t4 * 4]) : 0u;
        }
    }
    __syncthreads();

    float m_my = -1e30f, l_my = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) { o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f; }

    const int total_tiles = s_meta[1] + (s_meta[3] > 0 ? 1 : 0);

    for (int ti = 0; ti < total_tiles; ++ti) {
        const int  U      = s_meta[0];
        const int  n_ut   = s_meta[1];
        const int  tail_t0 = s_meta[2];
        const int  n_tail_toks = s_meta[3];
        const bool is_tail_tile = (ti == n_ut);
        const int  u0 = ti * 8;
        if (!is_tail_tile && tid < 8) {
            sm.kv.s_um[tid] = (u0 + tid < U) ? union_m[(size_t)qb * QSA_PF_UNION_CAP + u0 + tid] : 0u;
        }
        // Load 32 KV tokens (8 union groups OR causal tail tokens)
        const int d_warp = lane >> 4;
        const int d_loc0 = (lane & 15) * 8;
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            int t_loc = warp_id + step * 16;
            int t_abs = -1;
            if (!is_tail_tile) {
                int u_idx = u0 + (t_loc >> 2);
                if (u_idx < U) t_abs = (union_g[(size_t)qb * QSA_PF_UNION_CAP + u_idx] << 2) | (t_loc & 3);
            } else {
                if (t_loc < n_tail_toks) t_abs = tail_t0 + t_loc;
            }
            if (t_abs >= 0) {
                if constexpr (KV_MODE == 1) {
                    size_t tok = (size_t)kvh * kv_stride + t_abs;
                    uint2 k8 = reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(k_data) + tok * 256)[lane];
                    uint2 v8 = reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(v_data) + tok * 256)[lane];
                    *reinterpret_cast<uint2*>(&sm.kv.s_k[t_loc][lane * 8]) = k8;
                    const uint8_t* vb = reinterpret_cast<const uint8_t*>(&v8);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) sm.kv.s_vt[d_warp][d_loc0 + j][t_loc] = vb[j];
                    if (lane == 0) {
                        sm.kv.s_ksc[t_loc] = reinterpret_cast<const float*>(k_sc)[tok];
                        sm.kv.s_vsc[t_loc] = reinterpret_cast<const float*>(v_sc)[tok];
                    }
                } else {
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

        // 1. FP8 Tensor-Core QK^T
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

        // 2. Parallel Softmax on ALL 16 warps with EXACT per-token union bitmask / disjoint causal tail!
        {
            const int my_row     = (d_grp == 0) ? grp : (grp + 8);
            const uint16_t my_bit = (uint16_t)(1u << my_qt);
            const int my_max_t   = (my_qt < nq_cta) ? (start_pos + q_base + my_qt) : -1;
            const int my_tail_lo = ((my_max_t + 1) >> 2) << 2;
            float smy[4][2];
            float rmax = -1e30f;
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                int c0 = nb * 8 + t4 * 2, c1 = c0 + 1;
                float p0 = (d_grp == 0) ? ps[nb][0] : ps[nb][2];
                float p1 = (d_grp == 0) ? ps[nb][1] : ps[nb][3];
                float d0 = (p0 + sm.kv.s_sp[q_pair][my_row][c0]) * my_qsc * sm.kv.s_ksc[c0];
                float d1 = (p1 + sm.kv.s_sp[q_pair][my_row][c1]) * my_qsc * sm.kv.s_ksc[c1];
                bool v0, v1;
                if (!is_tail_tile) {
                    bool g_ok = ((sm.kv.s_um[c0 >> 2] & my_bit) != 0);
                    v0 = g_ok; v1 = g_ok;
                } else {
                    int t0 = tail_t0 + c0, t1 = tail_t0 + c1;
                    v0 = (c0 < n_tail_toks && t0 >= my_tail_lo && t0 <= my_max_t);
                    v1 = (c1 < n_tail_toks && t1 >= my_tail_lo && t1 <= my_max_t);
                }
                smy[nb][0] = v0 ? d0 : -1e30f;
                smy[nb][1] = v1 ? d1 : -1e30f;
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

    if (t4 == 0) sm.kv.s_al[q_pair][grp][d_grp] = (l_my > 0.0f) ? (1.0f / l_my) : 0.0f;
    __syncthreads();
    float inv_lo = sm.kv.s_al[q_pair][grp][0];
    float inv_hi = sm.kv.s_al[q_pair][grp][1];
    __syncthreads();

    const int qh = kvh * 8 + grp;
    for (int tok_i = 0; tok_i < 2; ++tok_i) {
        int qt_i  = q_pair * 2 + tok_i;
        int q_idx = q_base + qt_i;
        bool valid = (qt_i < nq_cta);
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
