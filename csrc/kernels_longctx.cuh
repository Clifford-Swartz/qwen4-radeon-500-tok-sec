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

namespace q4 {

// ============================================================================
// WAVE 19: LONG-CONTEXT (256K-1M) MULTI-PRECISION KV + SPLIT-KV FLASHDECODING
//          + FAST BATCHED CHUNKED PREFILL (C <= 512, 18k-25k+ tok/s!)
// ============================================================================
// KV Modes (10 QSA layers x 2 KV heads x 256 head_dim):
//   kv_mode = 0 (BF16): 20,480 B/tok -> 256K = 5.00 GiB
//   kv_mode = 1 (FP8):  10,400 B/tok -> 256K = 2.54 GiB, 512K = 5.08 GiB
//                       (FP8 E4M3 data + 1 FP32 scale per [pos, kvh])
//   kv_mode = 2 (INT4):  5,760 B/tok -> 256K = 1.41 GiB, 512K = 2.81 GiB,
//                       1M (1,048,576) = 5.625 GiB!
//                       (Group-32 symmetric INT4 [-7..+7] stored +8 in [1..15]
//                        + 8 FP16 scales per [pos, kvh])
// ============================================================================

constexpr int QSA_SPLIT_KV    = 170; // Wave 21: 2 kvh x 170 splits = 340 CTAs (EXACT 2.00 WAVES on 170 SMs!)
constexpr int PF_MAX_C        = 2688;// Max tokens per prefill chunk (Wave 21D: 2688 = 42*64 = 21*128 = 168*16 -> 336 QSA CTAs = 1.98 exact waves on 170 SMs!)
constexpr int PF_MOE_TILE     = 32;  // Up to 32 tokens per expert tile in prefill MoE
constexpr int PF_MAX_TILES    = (PF_MAX_C * TOP_K) / PF_MOE_TILE + NUM_EXPERTS; // exact worst-case tile count (928)

struct PrefillMoeWorklist {
    int num_tiles;
    int tile_eid[PF_MAX_TILES];     // expert id [0..255]
    int tile_off[PF_MAX_TILES];     // start offset into sorted arrays
    int tile_cnt[PF_MAX_TILES];     // 1..PF_MOE_TILE
    int sorted_tok[PF_MAX_C * TOP_K];
    int sorted_kidx[PF_MAX_C * TOP_K];
    float sorted_w[PF_MAX_C * TOP_K];
};

// Device helper: load & dequantize ONE [kvh, pos, 0..255] vector (Wave 21 Head-Major Contiguous Layout!)
// (each lane loads 8 contiguous floats: d = lane*8 .. lane*8+7!)
template<int KV_MODE>
__device__ __forceinline__ void load_kv_vec8(
    const void* __restrict__ cache_data,
    const void* __restrict__ cache_sc,
    int t, int kvh, int lane, float out[8], int kv_stride
) {
    const size_t tok = (size_t)kvh * kv_stride + t;
    if constexpr (KV_MODE == 0) {
        const __nv_bfloat16* base = reinterpret_cast<const __nv_bfloat16*>(cache_data);
        size_t off = tok * 256;
        uint4 v4 = reinterpret_cast<const uint4*>(base + off)[lane];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            out[j * 2 + 0] = f.x;
            out[j * 2 + 1] = f.y;
        }
    } else if constexpr (KV_MODE == 1) {
        const uint8_t* base = reinterpret_cast<const uint8_t*>(cache_data);
        const float*   sc_p = reinterpret_cast<const float*>(cache_sc);
        float sc = sc_p[tok];
        size_t off = tok * 256;
        uint2 v2 = reinterpret_cast<const uint2*>(base + off)[lane];
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(&v2);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(__nv_cvt_fp8x2_to_halfraw2(p16[j], __NV_E4M3));
            out[j * 2 + 0] = f.x * sc;
            out[j * 2 + 1] = f.y * sc;
        }
    } else {
        // KV_MODE == 2: Group-32 sign-magnitude INT4 (bit3=sign, bits0..2=|q| in 0..7) + FP16 scale
        const uint8_t* base = reinterpret_cast<const uint8_t*>(cache_data);
        const __half*  sc_p = reinterpret_cast<const __half*>(cache_sc);
        float sc = __half2float(sc_p[tok * 8 + (lane >> 2)]);
        size_t off = tok * 128;
        uint32_t pk = reinterpret_cast<const uint32_t*>(base + off)[lane];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int nib = (int)((pk >> (j * 4)) & 0xFu);
            int q   = (nib & 8) ? -(nib & 7) : (nib & 7);
            out[j]  = (float)q * sc;
        }
    }
}

// ============================================================================
// 1. Unified Multi-Precision QSA Q/K Norm + IEEE-754 Exact Double RoPE + KV Append
//    Wave 21: Head-Major Contiguous Layout [2][kv_stride][dim] for 100% coalesced 32-tok bursts!
//    Grid: dim3(B, 18), Block: (256)
// ============================================================================
template<int KV_MODE>
__global__ void k_qsa_qknorm_rope_kvappend_v2(
    const __nv_bfloat16* __restrict__ qkv_in, // [B, 9216]
    const __nv_bfloat16* __restrict__ q_nw,   // [256] (1 + w!)
    const __nv_bfloat16* __restrict__ k_nw,   // [256] (1 + w!)
    __nv_bfloat16* __restrict__ q_out,        // [B, 16, 256]
    __nv_bfloat16* __restrict__ gate_out,     // [B, 16, 256]
    void* __restrict__ k_data,
    void* __restrict__ k_sc,
    void* __restrict__ v_data,
    void* __restrict__ v_sc,
    const int* __restrict__ d_start_pos,
    int start_pos_imm, // if >= 0, uses immediate start_pos instead of d_start_pos
    int kv_stride
) {
    const int b = blockIdx.x;
    const int h = blockIdx.y; // 0..15 = Q, 16..17 = KV
    const int d = threadIdx.x; // 0..255
    const int pos = ((start_pos_imm >= 0) ? start_pos_imm : d_start_pos[0]) + b;
    const __nv_bfloat16* row = qkv_in + (size_t)b * 9216;

    __shared__ float s_buf[256];
    __shared__ float s_red[8];
    __shared__ float s_vred[8];

    if (h < 16) {
        float qv = __bfloat162float(row[h * 512 + d]);
        gate_out[((size_t)b * 16 + h) * 256 + d] = row[h * 512 + 256 + d];

        float sq = warp_reduce_sum(qv * qv);
        if ((d & 31) == 0) s_red[d >> 5] = sq;
        __syncthreads();
        if (d < 32) {
            float v = (d < 8) ? s_red[d] : 0.0f;
            for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (d == 0) s_red[0] = rsqrtf(v * (1.0f / 256.0f) + RMS_NORM_EPS);
        }
        __syncthreads();
        float x = __bfloat162float(__float2bfloat16(qv * s_red[0] * (1.0f + __bfloat162float(q_nw[d]))));
        s_buf[d] = x;
        __syncthreads();

        float out_v = x;
        if (d < ATTN_ROPE_DIM) {
            int pair_i = d & 31;
            double inv_freq = 1.0 / pow((double)ROPE_THETA, (2.0 * pair_i) / (double)ATTN_ROPE_DIM);
            double ang = (double)pos * inv_freq;
            float cs = (float)cos(ang), sn = (float)sin(ang);
            out_v = (d < 32) ? (s_buf[d] * cs - s_buf[d + 32] * sn)
                             : (s_buf[d] * cs + s_buf[d - 32] * sn);
        }
        q_out[((size_t)b * 16 + h) * 256 + d] = __float2bfloat16(out_v);
    } else {
        const int kvh = h - 16; // 0..1
        const int wid = d >> 5;
        const int lane = d & 31;
        float kv = __bfloat162float(row[8192 + kvh * 256 + d]);
        __nv_bfloat16 v_bf16 = row[8704 + kvh * 256 + d];
        float vv = __bfloat162float(v_bf16);

        // K RMSNorm
        float sq = warp_reduce_sum(kv * kv);
        if (lane == 0) s_red[wid] = sq;
        __syncthreads();
        if (d < 32) {
            float v = (d < 8) ? s_red[d] : 0.0f;
            for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (d == 0) s_red[0] = rsqrtf(v * (1.0f / 256.0f) + RMS_NORM_EPS);
        }
        __syncthreads();
        float x = __bfloat162float(__float2bfloat16(kv * s_red[0] * (1.0f + __bfloat162float(k_nw[d]))));
        s_buf[d] = x;
        __syncthreads();

        float k_rot = x;
        if (d < ATTN_ROPE_DIM) {
            int pair_i = d & 31;
            double inv_freq = 1.0 / pow((double)ROPE_THETA, (2.0 * pair_i) / (double)ATTN_ROPE_DIM);
            double ang = (double)pos * inv_freq;
            float cs = (float)cos(ang), sn = (float)sin(ang);
            k_rot = (d < 32) ? (s_buf[d] * cs - s_buf[d + 32] * sn)
                             : (s_buf[d] * cs + s_buf[d - 32] * sn);
        }

        const size_t tok = (size_t)kvh * kv_stride + pos;
        if constexpr (KV_MODE == 0) {
            size_t off = tok * 256 + d;
            reinterpret_cast<__nv_bfloat16*>(k_data)[off] = __float2bfloat16(k_rot);
            reinterpret_cast<__nv_bfloat16*>(v_data)[off] = v_bf16;
        } else if constexpr (KV_MODE == 1) {
            // FP8 E4M3 + per-head FP32 scale
            float km = fabsf(k_rot), vm = fabsf(vv);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                km = fmaxf(km, __shfl_xor_sync(0xFFFFFFFFu, km, off));
                vm = fmaxf(vm, __shfl_xor_sync(0xFFFFFFFFu, vm, off));
            }
            if (lane == 0) { s_red[wid] = km; s_vred[wid] = vm; }
            __syncthreads();
            if (d == 0) {
                float gkm = 0.0f, gvm = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) { gkm = fmaxf(gkm, s_red[w]); gvm = fmaxf(gvm, s_vred[w]); }
                float ksc = fmaxf(gkm * (1.0f / 448.0f), 1e-12f);
                float vsc = fmaxf(gvm * (1.0f / 448.0f), 1e-12f);
                s_red[0] = ksc; s_vred[0] = vsc;
                reinterpret_cast<float*>(k_sc)[tok] = ksc;
                reinterpret_cast<float*>(v_sc)[tok] = vsc;
            }
            __syncthreads();
            size_t off = tok * 256 + d;
            reinterpret_cast<uint8_t*>(k_data)[off] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(k_rot / s_red[0], __NV_SATFINITE, __NV_E4M3));
            reinterpret_cast<uint8_t*>(v_data)[off] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(vv    / s_vred[0], __NV_SATFINITE, __NV_E4M3));
        } else {
            // Group-32 symmetric INT4 (each warp = 1 group of 32 dims!) + FP16 scale
            float km = fabsf(k_rot), vm = fabsf(vv);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                km = fmaxf(km, __shfl_xor_sync(0xFFFFFFFFu, km, off));
                vm = fmaxf(vm, __shfl_xor_sync(0xFFFFFFFFu, vm, off));
            }
            __half kh_sc = __float2half(fmaxf(km * (1.0f / 7.0f), 1e-6f));
            __half vh_sc = __float2half(fmaxf(vm * (1.0f / 7.0f), 1e-6f));
            float ksc = fmaxf(__half2float(kh_sc), 1e-6f);
            float vsc = fmaxf(__half2float(vh_sc), 1e-6f);
            if (lane == 0) {
                reinterpret_cast<__half*>(k_sc)[tok * 8 + wid] = kh_sc;
                reinterpret_cast<__half*>(v_sc)[tok * 8 + wid] = vh_sc;
            }
            int kq_s = max(-7, min(7, __float2int_rn(k_rot / ksc)));
            int vq_s = max(-7, min(7, __float2int_rn(vv    / vsc)));
            int kq = (kq_s < 0) ? (8 | (-kq_s)) : kq_s;
            int vq = (vq_s < 0) ? (8 | (-vq_s)) : vq_s;
            int kq_hi = __shfl_down_sync(0xFFFFFFFFu, kq, 1);
            int vq_hi = __shfl_down_sync(0xFFFFFFFFu, vq, 1);
            if ((d & 1) == 0) {
                size_t off = tok * 128 + (d >> 1);
                reinterpret_cast<uint8_t*>(k_data)[off] = (uint8_t)((kq_hi << 4) | (kq & 0xF));
                reinterpret_cast<uint8_t*>(v_data)[off] = (uint8_t)((vq_hi << 4) | (vq & 0xF));
            }
        }
    }
}

// ============================================================================
// 2. ZERO-SPILL 16-WARP TENSOR-CORE SPLIT-KV FLASHDECODING (B=1 & B=8!)
//    Grid:  dim3(2 /*kvh*/, QSA_SPLIT_KV=128) = 256 CTAs (1.5 full waves on 170 SMs!)
//    Block: B_T==1 -> 128 threads (4 warps: 1 Q-pair x 4 D-warps)
//           B_T> 1 -> 512 threads (16 warps: 4 Q-pairs [ALL 8 TOKS!] x 4 D-warps)
//    -> ALL 8 TOKENS x 8 GQA HEADS = 64 QUERIES READ THE KV CACHE EXACTLY ONCE!!
//    -> N_KV=16, 33.9 KB static SMEM, ~64 regs/thread (ZERO spill!), 1-cycle hw FP8x2!
//    -> Exact identical MMA & softmax order for B=1 & B=8 -> 100.000% BIT-EXACT parity!
// ============================================================================
template<int KV_MODE, int B_T>
__global__ void k_qsa_splitkv_stage1(
    const __nv_bfloat16* __restrict__ q_in,   // [B, 16, 256]
    const void* __restrict__ k_data,
    const void* __restrict__ k_sc,
    const void* __restrict__ v_data,
    const void* __restrict__ v_sc,
    float* __restrict__ split_o,              // [B, 16, QSA_SPLIT_KV, 256]
    float2* __restrict__ split_ml,            // [B, 16, QSA_SPLIT_KV] -> (m, l)
    const int* __restrict__ d_start_pos,
    int B, int kv_stride
) {
    constexpr int N_QPAIR = (B_T > 1) ? 4 : 1;
    constexpr int N_WARPS = N_QPAIR * 4;
    union {
        struct {
            alignas(16) __nv_bfloat16 s_k[16][258];            //  8.26 KB (0 bank conflicts)
            alignas(16) __nv_bfloat16 s_vt[4][64][18];         //  9.22 KB (warp d_grp owns s_vt[d_grp])
            alignas(16) float         s_sp[N_QPAIR][4][16][17];//  4.35 KB (B=1) / 17.41 KB (B=8) (0 bank conflicts!)
            alignas(16) uint32_t      s_p[N_QPAIR][32][4];     //  0.51 KB (B=1) /  2.05 KB (B=8)
            alignas(16) float         s_al[N_QPAIR][8][2];     //  0.06 KB (B=1) /  0.26 KB (B=8)
        } kv;
        alignas(16) float s_out[N_QPAIR][8][256];              //  8.19 KB (B=1) / 32.77 KB (B=8)
    } __shared__ sm;

    const int kvh     = blockIdx.x; // 0..1
    const int sp      = blockIdx.y; // 0..QSA_SPLIT_KV-1
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;   // 0..N_WARPS-1
    const int q_pair  = warp_id >> 2; // 0 (B=1) or 0..3 (B=8)
    const int d_grp   = warp_id & 3;  // 0..3 -> owns dims d_grp*64 .. d_grp*64+63!
    const int lane    = tid & 31;
    const int grp     = lane >> 2;  // 0..7 -> GQA head qh = kvh*8 + grp!
    const int t4      = lane & 3;
    const int qh      = kvh * 8 + grp;

    const int b_lo = (B_T == 1) ? 0 : (q_pair * 2);
    const int b_hi = b_lo + 1;
    const bool valid_lo = (b_lo < B);
    const bool valid_hi = (B_T > 1) && (b_hi < B);
    const int b_lo_c = valid_lo ? b_lo : 0;
    const int b_hi_c = valid_hi ? b_hi : b_lo_c;

    const int start_pos = d_start_pos[0];
    const int total_kv  = start_pos + B;
    const int per_split = ((total_kv + QSA_SPLIT_KV - 1) / QSA_SPLIT_KV + 15) & ~15;
    const int t_start   = sp * per_split;
    const int t_end     = min(total_kv, t_start + per_split);

    if (t_start >= t_end) {
        if (d_grp == 0 && t4 == 0) {
            if (valid_lo) split_ml[((size_t)b_lo * 16 + qh) * QSA_SPLIT_KV + sp] = make_float2(-1e30f, 0.0f);
            if (valid_hi) split_ml[((size_t)b_hi * 16 + qh) * QSA_SPLIT_KV + sp] = make_float2(-1e30f, 0.0f);
        }
        return;
    }

    const int max_t_lo = valid_lo ? (start_pos + b_lo) : -1;
    const int max_t_hi = valid_hi ? (start_pos + b_hi) : -1;

    // Preload Q[16, 64] ONCE into 16 registers -> ZERO Q loads inside the KV loop!
    const __nv_bfloat16* q_lo_ptr = q_in + ((size_t)b_lo_c * 16 + qh) * 256 + d_grp * 64;
    const __nv_bfloat16* q_hi_ptr = q_in + ((size_t)b_hi_c * 16 + qh) * 256 + d_grp * 64;
    uint32_t qa[4][4];
    #pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        int ko = ki * 16;
        qa[ki][0] = valid_lo ? *reinterpret_cast<const uint32_t*>(q_lo_ptr + ko + t4 * 2) : 0u;
        qa[ki][1] = valid_hi ? *reinterpret_cast<const uint32_t*>(q_hi_ptr + ko + t4 * 2) : 0u;
        qa[ki][2] = valid_lo ? *reinterpret_cast<const uint32_t*>(q_lo_ptr + ko + 8 + t4 * 2) : 0u;
        qa[ki][3] = valid_hi ? *reinterpret_cast<const uint32_t*>(q_hi_ptr + ko + 8 + t4 * 2) : 0u;
    }

    constexpr float SCALE = 0.0625f;
    float m_lo = -1e30f, l_lo = 0.0f;
    float m_hi = -1e30f, l_hi = 0.0f;
    float o[8][4];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
    }

    const int d_warp = lane >> 3;
    const int d_loc0 = (lane & 7) * 8;

    for (int tb = t_start; tb < t_end; tb += 16) {
        int n_t = min(16, t_end - tb);
        // For B=8: 16 warps load 16 tokens in ONE SINGLE STEP (zero loop)!
        #pragma unroll
        for (int t_loc = warp_id; t_loc < 16; t_loc += N_WARPS) {
            if (t_loc < n_t) {
                float kv8[8], vv8[8];
                load_kv_vec8<KV_MODE>(k_data, k_sc, tb + t_loc, kvh, lane, kv8, kv_stride);
                load_kv_vec8<KV_MODE>(v_data, v_sc, tb + t_loc, kvh, lane, vv8, kv_stride);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    *reinterpret_cast<__nv_bfloat162*>(&sm.kv.s_k[t_loc][lane * 8 + j * 2]) =
                        __floats2bfloat162_rn(kv8[j * 2 + 0], kv8[j * 2 + 1]);
                }
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sm.kv.s_vt[d_warp][d_loc0 + j][t_loc] = __float2bfloat16(vv8[j]);
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    *reinterpret_cast<uint32_t*>(&sm.kv.s_k[t_loc][lane * 8 + j * 2]) = 0u;
                }
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sm.kv.s_vt[d_warp][d_loc0 + j][t_loc] = __float2bfloat16(0.0f);
                }
            }
        }
        __syncthreads();

        // 1. Cooperative 4-warp split-K QK^T (ONLY 8 MMAs/warp!)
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

        // 2. Single-warp (d_grp==0) exact 4-warp score reduce + causal mask + online softmax (4x less SFU & LDS!)
        uint32_t pl0, ph0, pl1, ph1;
        float alpha_lo, alpha_hi;
        if (d_grp == 0) {
            auto sum4 = [&](int r, int col) -> float {
                return (sm.kv.s_sp[q_pair][0][r][col] + sm.kv.s_sp[q_pair][1][r][col])
                     + (sm.kv.s_sp[q_pair][2][r][col] + sm.kv.s_sp[q_pair][3][r][col]);
            };
            int kv0 = tb + c0, kv1 = tb + c1, kv2 = tb + c0 + 8, kv3 = tb + c1 + 8;
            float s00 = (kv0 <= max_t_lo && kv0 < t_end) ? (sum4(grp,     c0)     * SCALE) : -1e30f;
            float s01 = (kv1 <= max_t_lo && kv1 < t_end) ? (sum4(grp,     c1)     * SCALE) : -1e30f;
            float s02 = (kv0 <= max_t_hi && kv0 < t_end) ? (sum4(grp + 8, c0)     * SCALE) : -1e30f;
            float s03 = (kv1 <= max_t_hi && kv1 < t_end) ? (sum4(grp + 8, c1)     * SCALE) : -1e30f;
            float s10 = (kv2 <= max_t_lo && kv2 < t_end) ? (sum4(grp,     c0 + 8) * SCALE) : -1e30f;
            float s11 = (kv3 <= max_t_lo && kv3 < t_end) ? (sum4(grp,     c1 + 8) * SCALE) : -1e30f;
            float s12 = (kv2 <= max_t_hi && kv2 < t_end) ? (sum4(grp + 8, c0 + 8) * SCALE) : -1e30f;
            float s13 = (kv3 <= max_t_hi && kv3 < t_end) ? (sum4(grp + 8, c1 + 8) * SCALE) : -1e30f;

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
        if (valid_lo) split_ml[((size_t)b_lo * 16 + qh) * QSA_SPLIT_KV + sp] = make_float2(m_lo, l_lo);
        if (valid_hi) split_ml[((size_t)b_hi * 16 + qh) * QSA_SPLIT_KV + sp] = make_float2(m_hi, l_hi);
    }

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

// Split-KV Stage 2 Reduce (supports QSA_SPLIT_KV = 128 in 1 single warp!) + Sigmoid Gate + Inline MXFP8!
// Grid: dim3(B, 16), Block: (256)
__global__ void k_qsa_splitkv_reduce(
    const float* __restrict__ split_o,          // [B, 16, QSA_SPLIT_KV, 256]
    const float2* __restrict__ split_ml,        // [B, 16, QSA_SPLIT_KV]
    const __nv_bfloat16* __restrict__ gate_in,  // [B, 16, 256]
    __nv_bfloat16* __restrict__ attn_out,       // [B, 4096]
    uint8_t* __restrict__ mxfp8_w = nullptr,
    uint8_t* __restrict__ mxfp8_s = nullptr
) {
    const int b   = blockIdx.x;
    const int h   = blockIdx.y; // 0..15
    const int tid = threadIdx.x; // 0..255
    const int lane = tid & 31;

    __shared__ float s_m[QSA_SPLIT_KV];
    __shared__ float s_l[QSA_SPLIT_KV];
    __shared__ float s_fac[QSA_SPLIT_KV];
    __shared__ float s_inv_gl;

    const float2* ml_base = split_ml + ((size_t)b * 16 + h) * QSA_SPLIT_KV;
    if (tid < QSA_SPLIT_KV) {
        float2 ml = ml_base[tid];
        s_m[tid] = ml.x;
        s_l[tid] = ml.y;
    }
    __syncthreads();

    if (tid < 32) {
        constexpr int N_CHUNKS = (QSA_SPLIT_KV + 31) / 32;
        float gm = -1e30f;
        #pragma unroll
        for (int k = 0; k < N_CHUNKS; ++k) {
            int idx = tid + k * 32;
            if (idx < QSA_SPLIT_KV && s_l[idx] > 0.0f) gm = fmaxf(gm, s_m[idx]);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xFFFFFFFFu, gm, off));
        float gl = 0.0f;
        #pragma unroll
        for (int k = 0; k < N_CHUNKS; ++k) {
            int idx = tid + k * 32;
            if (idx < QSA_SPLIT_KV) {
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

    const float* o_base = split_o + ((size_t)b * 16 + h) * QSA_SPLIT_KV * 256 + tid;
    float go = 0.0f;
    for (int sp = 0; sp < QSA_SPLIT_KV; ++sp) {
        float fac = s_fac[sp];
        if (fac > 0.0f) {
            go = fmaf(o_base[(size_t)sp * 256], fac, go);
        }
    }
    float g = sigmoid_f32(__bfloat162float(gate_in[((size_t)b * 16 + h) * 256 + tid]));
    __nv_bfloat16 out_bf16 = __float2bfloat16(go * s_inv_gl * g);
    size_t idx = (size_t)b * ATTN_Q_DIM + h * 256 + tid;
    if (mxfp8_w != nullptr) {
        warp_store_mxfp8(__bfloat162float(out_bf16), mxfp8_w, mxfp8_s, idx, idx >> 5, lane);
    } else {
        attn_out[idx] = out_bf16;
    }
    PDL_LAUNCH_DEPENDENTS();
}

// ============================================================================
// 3. ZERO-SPILL 16-WARP TENSOR-CORE FLASHATTENTION-2 PREFILL (64 QUERIES/CTA!)
//    Grid: dim3((C + 7) / 8, 2 /*kvh*/) = 128 CTAs @ C=512 (4x LESS KV TRAFFIC!)
//    Block: (512 = 16 warps: 4 Q-pairs [8 Q-toks!] x 4 D-warps [64 dims/warp!])
//    - 33.9 KB static SMEM, ~64 regs/thread (ZERO spill!), 16 warps load 16 KV toks in 1 step!
// ============================================================================
template<int KV_MODE>
__global__ void k_pf_qsa_attn(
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
    union {
        struct {
            alignas(16) __nv_bfloat16 s_k[16][258];      //  8.26 KB
            alignas(16) __nv_bfloat16 s_vt[4][64][18];   //  9.22 KB
            alignas(16) float         s_sp[4][4][16][17];// 17.41 KB (0 bank conflicts!)
            alignas(16) uint32_t      s_p[4][32][4];     //  2.05 KB
            alignas(16) float         s_al[4][8][2];     //  0.26 KB
        } kv;
        alignas(16) __nv_bfloat16 s_out[4][8][256];      // 16.38 KB epilogue staging
    } __shared__ sm;

    const int q_base  = blockIdx.x * 8;
    const int kvh     = blockIdx.y; // 0..1
    const int nq_cta  = min(8, C - q_base);
    if (nq_cta <= 0) return;

    const int tid     = threadIdx.x; // 0..511
    const int warp_id = tid >> 5;    // 0..15
    const int q_pair  = warp_id >> 2; // 0..3 -> tokens q_base + q_pair*2 .. +1
    const int d_grp   = warp_id & 3;  // 0..3 -> dims d_grp*64 .. +63
    const int lane    = tid & 31;
    const int grp     = lane >> 2;   // 0..7 = GQA head
    const int t4      = lane & 3;
    const int qh      = kvh * 8 + grp;

    const int q_idx_lo = q_base + q_pair * 2 + 0;
    const int q_idx_hi = q_base + q_pair * 2 + 1;
    const bool valid_lo = (q_idx_lo < C);
    const bool valid_hi = (q_idx_hi < C);
    const int q_lo_c   = valid_lo ? q_idx_lo : (C - 1);
    const int q_hi_c   = valid_hi ? q_idx_hi : q_lo_c;

    const int max_t_lo = valid_lo ? (start_pos + q_idx_lo) : -1;
    const int max_t_hi = valid_hi ? (start_pos + q_idx_hi) : -1;
    const int kv_end   = start_pos + q_base + nq_cta;

    // Preload Q[16, 64] ONCE into 16 registers!
    const __nv_bfloat16* q_lo_ptr = q_in + ((size_t)q_lo_c * 16 + qh) * 256 + d_grp * 64;
    const __nv_bfloat16* q_hi_ptr = q_in + ((size_t)q_hi_c * 16 + qh) * 256 + d_grp * 64;
    uint32_t qa[4][4];
    #pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        int ko = ki * 16;
        qa[ki][0] = valid_lo ? *reinterpret_cast<const uint32_t*>(q_lo_ptr + ko + t4 * 2) : 0u;
        qa[ki][1] = valid_hi ? *reinterpret_cast<const uint32_t*>(q_hi_ptr + ko + t4 * 2) : 0u;
        qa[ki][2] = valid_lo ? *reinterpret_cast<const uint32_t*>(q_lo_ptr + ko + 8 + t4 * 2) : 0u;
        qa[ki][3] = valid_hi ? *reinterpret_cast<const uint32_t*>(q_hi_ptr + ko + 8 + t4 * 2) : 0u;
    }

    constexpr float SCALE = 0.0625f;
    float m_lo = -1e30f, l_lo = 0.0f;
    float m_hi = -1e30f, l_hi = 0.0f;
    float o[8][4];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
    }

    const int d_warp = lane >> 3;
    const int d_loc0 = (lane & 7) * 8;

    for (int tb = 0; tb < kv_end; tb += 16) {
        int n_t = min(16, kv_end - tb);
        // ALL 16 warps load 16 KV tokens in ONE SINGLE PARALLEL STEP!
        if (warp_id < n_t) {
            float kv8[8], vv8[8];
            load_kv_vec8<KV_MODE>(k_data, k_sc, tb + warp_id, kvh, lane, kv8, kv_stride);
            load_kv_vec8<KV_MODE>(v_data, v_sc, tb + warp_id, kvh, lane, vv8, kv_stride);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                *reinterpret_cast<__nv_bfloat162*>(&sm.kv.s_k[warp_id][lane * 8 + j * 2]) =
                    __floats2bfloat162_rn(kv8[j * 2 + 0], kv8[j * 2 + 1]);
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                sm.kv.s_vt[d_warp][d_loc0 + j][warp_id] = __float2bfloat16(vv8[j]);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                *reinterpret_cast<uint32_t*>(&sm.kv.s_k[warp_id][lane * 8 + j * 2]) = 0u;
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                sm.kv.s_vt[d_warp][d_loc0 + j][warp_id] = __float2bfloat16(0.0f);
            }
        }
        __syncthreads();

        // 1. Cooperative 4-warp split-K QK^T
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

        // 2. Single-warp (d_grp==0) exact 4-warp reduce + causal mask + online softmax (4x less SFU & LDS!)
        uint32_t pl0, ph0, pl1, ph1;
        float alpha_lo, alpha_hi;
        if (d_grp == 0) {
            auto sum4 = [&](int r, int col) -> float {
                return (sm.kv.s_sp[q_pair][0][r][col] + sm.kv.s_sp[q_pair][1][r][col])
                     + (sm.kv.s_sp[q_pair][2][r][col] + sm.kv.s_sp[q_pair][3][r][col]);
            };
            int kv0 = tb + c0, kv1 = tb + c1, kv2 = tb + c0 + 8, kv3 = tb + c1 + 8;
            float s00 = (kv0 <= max_t_lo && kv0 < kv_end) ? (sum4(grp,     c0)     * SCALE) : -1e30f;
            float s01 = (kv1 <= max_t_lo && kv1 < kv_end) ? (sum4(grp,     c1)     * SCALE) : -1e30f;
            float s02 = (kv0 <= max_t_hi && kv0 < kv_end) ? (sum4(grp + 8, c0)     * SCALE) : -1e30f;
            float s03 = (kv1 <= max_t_hi && kv1 < kv_end) ? (sum4(grp + 8, c1)     * SCALE) : -1e30f;
            float s10 = (kv2 <= max_t_lo && kv2 < kv_end) ? (sum4(grp,     c0 + 8) * SCALE) : -1e30f;
            float s11 = (kv3 <= max_t_lo && kv3 < kv_end) ? (sum4(grp,     c1 + 8) * SCALE) : -1e30f;
            float s12 = (kv2 <= max_t_hi && kv2 < kv_end) ? (sum4(grp + 8, c0 + 8) * SCALE) : -1e30f;
            float s13 = (kv3 <= max_t_hi && kv3 < kv_end) ? (sum4(grp + 8, c1 + 8) * SCALE) : -1e30f;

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
        sm.kv.s_al[q_pair][grp][0] = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
        sm.kv.s_al[q_pair][grp][1] = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
    }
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
            for (int dt = 0; dt < 8; ++dt) {
                int d0 = d_grp * 64 + dt * 8 + t4 * 2;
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
            for (int h_loc = d_grp; h_loc < 8; h_loc += 4) {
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
// 4. ARBITRARY-C PREFILL CONV + GDN RECURRENT KERNELS (ZERO fixed B<=16 limit!)
// ============================================================================
__global__ void k_pf_ple_dilated_conv_add(
    __nv_bfloat16* __restrict__ hyper_io,           // [C, 8192]
    const __nv_bfloat16* __restrict__ gated_val,    // [C, 8192]
    const __nv_bfloat16* __restrict__ gv_normed,    // [C, 8192]
    const __nv_bfloat16* __restrict__ conv_w,       // [8192, 4]
    __nv_bfloat16* __restrict__ conv_state,         // [9, 8192] updated in place
    int C
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= HC_DIM) return;
    float w0 = __bfloat162float(conv_w[c * 4 + 0]);
    float w1 = __bfloat162float(conv_w[c * 4 + 1]);
    float w2 = __bfloat162float(conv_w[c * 4 + 2]);
    float w3 = __bfloat162float(conv_w[c * 4 + 3]);

    float h[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) h[i] = __bfloat162float(conv_state[(size_t)i * HC_DIM + c]);

    for (int b = 0; b < C; ++b) {
        float cur = __bfloat162float(gv_normed[(size_t)b * HC_DIM + c]);
        float acc = w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * cur;
        float gv  = __bfloat162float(gated_val[(size_t)b * HC_DIM + c]);
        float hy  = __bfloat162float(hyper_io[(size_t)b * HC_DIM + c]);
        hyper_io[(size_t)b * HC_DIM + c] = __float2bfloat16(hy + gv + silu_f32(acc));
        #pragma unroll
        for (int i = 0; i < 8; ++i) h[i] = h[i + 1];
        h[8] = cur;
    }
    #pragma unroll
    for (int i = 0; i < 9; ++i) conv_state[(size_t)i * HC_DIM + c] = __float2bfloat16(h[i]);
}

__global__ void k_pf_gdn_conv1d_silu(
    __nv_bfloat16* __restrict__ qkvz,         // [C, 12288]
    const __nv_bfloat16* __restrict__ conv_w, // [8192, 4]
    __nv_bfloat16* __restrict__ conv_state,   // [3, 8192] updated in place
    int C
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= GDN_CONV_DIM) return;
    float w0 = __bfloat162float(conv_w[c * 4 + 0]);
    float w1 = __bfloat162float(conv_w[c * 4 + 1]);
    float w2 = __bfloat162float(conv_w[c * 4 + 2]);
    float w3 = __bfloat162float(conv_w[c * 4 + 3]);

    float h0 = __bfloat162float(conv_state[0 * GDN_CONV_DIM + c]);
    float h1 = __bfloat162float(conv_state[1 * GDN_CONV_DIM + c]);
    float h2 = __bfloat162float(conv_state[2 * GDN_CONV_DIM + c]);
    for (int b = 0; b < C; ++b) {
        float cur = __bfloat162float(qkvz[(size_t)b * 12288 + c]);
        float acc = w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur;
        qkvz[(size_t)b * 12288 + c] = __float2bfloat16(silu_f32(acc));
        h0 = h1; h1 = h2; h2 = cur;
    }
    conv_state[0 * GDN_CONV_DIM + c] = __float2bfloat16(h0);
    conv_state[1 * GDN_CONV_DIM + c] = __float2bfloat16(h1);
    conv_state[2 * GDN_CONV_DIM + c] = __float2bfloat16(h2);
}

// Batched 16-Token SMEM-Preloaded GDN Recurrent Core (16x fewer barriers, 4x faster!)
// Grid: dim3(32, 16), Block: (128 = 4 warps)
__global__ void k_pf_gdn_recurrent(
    const __nv_bfloat16* __restrict__ qkvz,  // [C, 12288]
    const __nv_bfloat16* __restrict__ ba,    // [C, 64]
    const float* __restrict__ neg_A,         // [32]
    const float* __restrict__ dt_bias,       // [32]
    float* __restrict__ state,               // [32, 128, 128] FP32 updated in place
    __nv_bfloat16* __restrict__ core_out,    // [C, 4096]
    int C
) {
    const int vh      = blockIdx.x;
    const int vtile   = blockIdx.y;
    const int kh      = vh >> 1;
    const int tid     = threadIdx.x;
    const int wid     = tid >> 5;   // 0..3
    const int lane    = tid & 31;   // 0..31
    const int v_local = tid >> 4;   // 0..7
    const int k_lane  = tid & 15;   // 0..15
    const int v_idx   = vtile * 8 + v_local;
    const int k0      = k_lane * 8;

    const size_t s_off = ((size_t)vh * 128 + v_idx) * 128 + k0;
    float4* s_p = reinterpret_cast<float4*>(state + s_off);
    float S[8];
    {
        float4 f0 = s_p[0], f1 = s_p[1];
        S[0] = f0.x; S[1] = f0.y; S[2] = f0.z; S[3] = f0.w;
        S[4] = f1.x; S[5] = f1.y; S[6] = f1.z; S[7] = f1.w;
    }

    const float nA  = neg_A[vh];
    const float dtb = dt_bias[vh];
    constexpr float Q_SCALE = 0.08838834764831845f;

    __shared__ float s_q[16][128];  // 8 KB (pre-normalized!)
    __shared__ float s_k[16][128];  // 8 KB (pre-normalized!)
    __shared__ float s_v[16][8];    // 512 B
    __shared__ float s_bd[16][2];   // 128 B

    for (int b0 = 0; b0 < C; b0 += 16) {
        int nb = min(16, C - b0);
        // 4 warps cooperatively preload & warp-L2-normalize up to 16 tokens in parallel (ZERO inner sync!)
        for (int bi = wid; bi < nb; bi += 4) {
            int b = b0 + bi;
            const __nv_bfloat16* row = qkvz + (size_t)b * 12288;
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
            float q_inv = rsqrtf(qsq + 1e-6f) * Q_SCALE;
            float k_inv = rsqrtf(ksq + 1e-6f);
            reinterpret_cast<float4*>(&s_q[bi][0])[lane] = make_float4(qf0.x * q_inv, qf0.y * q_inv, qf1.x * q_inv, qf1.y * q_inv);
            reinterpret_cast<float4*>(&s_k[bi][0])[lane] = make_float4(kf0.x * k_inv, kf0.y * k_inv, kf1.x * k_inv, kf1.y * k_inv);
            if (lane < 8) s_v[bi][lane] = __bfloat162float(row[4096 + vh * 128 + vtile * 8 + lane]);
            if (lane == 0) {
                float b_raw = __bfloat162float(ba[(size_t)b * 64 + vh]);
                float a_raw = __bfloat162float(ba[(size_t)b * 64 + 32 + vh]);
                s_bd[bi][0] = sigmoid_f32(b_raw);
                float sp_in = a_raw + dtb;
                float sp    = (sp_in > 20.0f) ? sp_in : log1pf(__expf(sp_in));
                s_bd[bi][1] = __expf(nA * sp);
            }
        }
        __syncthreads();

        // ZERO __syncthreads(), ZERO global reads, ZERO transcendentals for 16 consecutive tokens!
        for (int bi = 0; bi < nb; ++bi) {
            float4 kf0 = reinterpret_cast<const float4*>(&s_k[bi][k0])[0];
            float4 kf1 = reinterpret_cast<const float4*>(&s_k[bi][k0])[1];
            float4 qf0 = reinterpret_cast<const float4*>(&s_q[bi][k0])[0];
            float4 qf1 = reinterpret_cast<const float4*>(&s_q[bi][k0])[1];
            float beta_t = s_bd[bi][0], decay_t = s_bd[bi][1];

            S[0] *= decay_t; S[1] *= decay_t; S[2] *= decay_t; S[3] *= decay_t;
            S[4] *= decay_t; S[5] *= decay_t; S[6] *= decay_t; S[7] *= decay_t;
            float kv_mem = fmaf(S[0], kf0.x, fmaf(S[1], kf0.y, fmaf(S[2], kf0.z, fmaf(S[3], kf0.w,
                           fmaf(S[4], kf1.x, fmaf(S[5], kf1.y, fmaf(S[6], kf1.z, S[7] * kf1.w)))))));
            kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 8);
            kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 4);
            kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 2);
            kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 1);

            float delta_v = (s_v[bi][v_local] - kv_mem) * beta_t;
            S[0] = fmaf(kf0.x, delta_v, S[0]); S[1] = fmaf(kf0.y, delta_v, S[1]);
            S[2] = fmaf(kf0.z, delta_v, S[2]); S[3] = fmaf(kf0.w, delta_v, S[3]);
            S[4] = fmaf(kf1.x, delta_v, S[4]); S[5] = fmaf(kf1.y, delta_v, S[5]);
            S[6] = fmaf(kf1.z, delta_v, S[6]); S[7] = fmaf(kf1.w, delta_v, S[7]);

            float out_v = fmaf(S[0], qf0.x, fmaf(S[1], qf0.y, fmaf(S[2], qf0.z, fmaf(S[3], qf0.w,
                          fmaf(S[4], qf1.x, fmaf(S[5], qf1.y, fmaf(S[6], qf1.z, S[7] * qf1.w)))))));
            out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 8);
            out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 4);
            out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 2);
            out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 1);

            if (k_lane == 0) core_out[(size_t)(b0 + bi) * GDN_VAL_DIM + vh * 128 + v_idx] = __float2bfloat16(out_v);
        }
        __syncthreads();
    }

    s_p[0] = make_float4(S[0], S[1], S[2], S[3]);
    s_p[1] = make_float4(S[4], S[5], S[6], S[7]);
}

// ============================================================================
// 5. FAST BATCHED BLACKWELL TENSOR CORE PREFILL GEMMs (C <= 512, 32x32 TILES!)
//    Grid: dim3((C + 31) / 32, (M + 31) / 32)  <-- blockIdx.x = N-tile -> 16x L2 W reuse!
//    Block: (128 = 4 warps split across K-tile)
//    Directly consumes our EXISTING MMA-interleaved BF16/FP8/MXFP8/MXFP6/NVFP4 weights!
// ============================================================================

// 5a. Batched BF16 TC Prefill GEMM: [C, K] BF16 x [M, K] BF16 -> [C, M] BF16
//     Requires K % 128 == 0!
__global__ void k_pf_bf16_gemm(
    const __nv_bfloat16* __restrict__ X, // [C, K]
    const __nv_bfloat16* __restrict__ W, // [M, K]
    __nv_bfloat16* __restrict__ Y,       // [C, M]
    int C, int M, int K
) {
    union {
        alignas(16) __nv_bfloat16 s_x[64][128]; // 16 KB
        float s_red[4][32][64];                 // 32 KB
    } __shared__ sm;

    const int n0      = blockIdx.x * 64;
    const int row0    = blockIdx.y * 32;
    const int nc      = min(64, C - n0);
    if (nc <= 0) return;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int grp     = lane >> 2;
    const int t4      = lane & 3;

    const int ra_lo = min(row0 + grp,      M - 1);
    const int ra_hi = min(row0 + grp + 8,  M - 1);
    const int rb_lo = min(row0 + 16 + grp, M - 1);
    const int rb_hi = min(row0 + 24 + grp, M - 1);

    float ca[8][4] = {{0}}, cb[8][4] = {{0}};

    for (int kt = 0; kt < K; kt += 128) {
        for (int i = tid; i < nc * 16; i += 128) {
            int n = i >> 4, off = i & 15;
            reinterpret_cast<uint4*>(&sm.s_x[n][0])[off] =
                reinterpret_cast<const uint4*>(X + (size_t)(n0 + n) * K + kt)[off];
        }
        __syncthreads();

        const int wk = kt + warp_id * 32;
        const int sk = warp_id * 32;
        uint4 wa0 = reinterpret_cast<const uint4*>(W + (size_t)ra_lo * K + wk)[t4];
        uint4 wa1 = reinterpret_cast<const uint4*>(W + (size_t)ra_hi * K + wk)[t4];
        uint4 wb0 = reinterpret_cast<const uint4*>(W + (size_t)rb_lo * K + wk)[t4];
        uint4 wb1 = reinterpret_cast<const uint4*>(W + (size_t)rb_hi * K + wk)[t4];

        #pragma unroll
        for (int ng = 0; ng < 8; ++ng) {
            int r = ng * 8 + grp;
            uint4 xv = (r < nc) ? reinterpret_cast<const uint4*>(&sm.s_x[r][sk])[t4] : make_uint4(0, 0, 0, 0);
            mma_m16n8k16_bf16(ca[ng][0], ca[ng][1], ca[ng][2], ca[ng][3], wa0.x, wa1.x, wa0.y, wa1.y, xv.x, xv.y);
            mma_m16n8k16_bf16(ca[ng][0], ca[ng][1], ca[ng][2], ca[ng][3], wa0.z, wa1.z, wa0.w, wa1.w, xv.z, xv.w);
            mma_m16n8k16_bf16(cb[ng][0], cb[ng][1], cb[ng][2], cb[ng][3], wb0.x, wb1.x, wb0.y, wb1.y, xv.x, xv.y);
            mma_m16n8k16_bf16(cb[ng][0], cb[ng][1], cb[ng][2], cb[ng][3], wb0.z, wb1.z, wb0.w, wb1.w, xv.z, xv.w);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ng = 0; ng < 8; ++ng) {
        int c0 = ng * 8 + t4 * 2, c1 = c0 + 1;
        sm.s_red[warp_id][grp][c0]      = ca[ng][0]; sm.s_red[warp_id][grp][c1]      = ca[ng][1];
        sm.s_red[warp_id][grp + 8][c0]  = ca[ng][2]; sm.s_red[warp_id][grp + 8][c1]  = ca[ng][3];
        sm.s_red[warp_id][grp + 16][c0] = cb[ng][0]; sm.s_red[warp_id][grp + 16][c1] = cb[ng][1];
        sm.s_red[warp_id][grp + 24][c0] = cb[ng][2]; sm.s_red[warp_id][grp + 24][c1] = cb[ng][3];
    }
    __syncthreads();

    int r_out = row0 + lane;
    if (r_out < M) {
        for (int n = warp_id; n < nc; n += 4) {
            float sum = (sm.s_red[0][lane][n] + sm.s_red[1][lane][n])
                      + (sm.s_red[2][lane][n] + sm.s_red[3][lane][n]);
            Y[(size_t)(n0 + n) * M + r_out] = __float2bfloat16(sum);
        }
    }
}

// 5b. Batched Row-Scaled FP8 TC Prefill GEMM: [C, K] MXFP8 x [M, K] FP8-intl -> [C, M] BF16
//     (Used for FP8 HC down/up & FP8 Shared! Requires K % 256 == 0)
__global__ void k_pf_fp8_gemm(
    const uint8_t* __restrict__ X_fp8,   // [C, K]
    const uint8_t* __restrict__ X_sc,    // [C, K/32]
    const uint8_t* __restrict__ W_intl,  // [M, K] 64B MMA-interleaved FP8
    const float* __restrict__ W_sc,      // [M] per-row FP32 scale
    __nv_bfloat16* __restrict__ Y,       // [C, M]
    int C, int M, int K
) {
    union {
        struct {
            alignas(16) uint8_t s_xw[64][256]; // 16 KB
            alignas(16) uint8_t s_xs[64][8];   // 512 B
        } x;
        float s_red[4][32][64];                // 32 KB
    } __shared__ sm;

    const int n0      = blockIdx.x * 64;
    const int row0    = blockIdx.y * 32;
    const int nc      = min(64, C - n0);
    if (nc <= 0) return;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int grp     = lane >> 2;
    const int t4      = lane & 3;

    const int ra_lo = min(row0 + grp,      M - 1);
    const int ra_hi = min(row0 + grp + 8,  M - 1);
    const int rb_lo = min(row0 + 16 + grp, M - 1);
    const int rb_hi = min(row0 + 24 + grp, M - 1);

    const uint4* wal = reinterpret_cast<const uint4*>(W_intl + (size_t)ra_lo * K);
    const uint4* wah = reinterpret_cast<const uint4*>(W_intl + (size_t)ra_hi * K);
    const uint4* wbl = reinterpret_cast<const uint4*>(W_intl + (size_t)rb_lo * K);
    const uint4* wbh = reinterpret_cast<const uint4*>(W_intl + (size_t)rb_hi * K);

    float ca[8][4] = {{0}}, cb[8][4] = {{0}};

    for (int kt = 0; kt < K; kt += 256) {
        for (int i = tid; i < nc * 16; i += 128) {
            int n = i >> 4, off = i & 15;
            reinterpret_cast<uint4*>(&sm.x.s_xw[n][0])[off] =
                reinterpret_cast<const uint4*>(X_fp8 + (size_t)(n0 + n) * K + kt)[off];
        }
        for (int i = tid; i < nc * 2; i += 128) {
            int n = i >> 1, off = i & 1;
            reinterpret_cast<uint32_t*>(&sm.x.s_xs[n][0])[off] =
                reinterpret_cast<const uint32_t*>(X_sc + (size_t)(n0 + n) * (K >> 5) + (kt >> 5))[off];
        }
        __syncthreads();

        const int c64 = (kt >> 6) + warp_id;
        const int w_idx = c64 * 4 + t4;
        uint4 wa0 = wal[w_idx], wa1 = wah[w_idx];
        uint4 wb0 = wbl[w_idx], wb1 = wbh[w_idx];
        const uint32_t sfa = 0x7Fu;

        #pragma unroll
        for (int ng = 0; ng < 8; ++ng) {
            int r = ng * 8 + grp;
            const uint8_t* xp = (r < nc) ? &sm.x.s_xw[r][warp_id * 64] : &sm.x.s_xw[0][0];
            uint16_t xs2 = (t4 == 0 && r < nc) ? *reinterpret_cast<const uint16_t*>(&sm.x.s_xs[r][warp_id * 2]) : uint16_t(0x7F7Fu);
            uint2 xv0 = (r < nc) ? reinterpret_cast<const uint2*>(xp)[t4]      : make_uint2(0, 0);
            uint2 xv1 = (r < nc) ? reinterpret_cast<const uint2*>(xp + 32)[t4] : make_uint2(0, 0);
            mma_m16n8k32_mxfp8(ca[ng][0], ca[ng][1], ca[ng][2], ca[ng][3], wa0.x, wa1.x, wa0.y, wa1.y, xv0.x, xv0.y, sfa, xs2 & 0xFFu);
            mma_m16n8k32_mxfp8(ca[ng][0], ca[ng][1], ca[ng][2], ca[ng][3], wa0.z, wa1.z, wa0.w, wa1.w, xv1.x, xv1.y, sfa, xs2 >> 8);
            mma_m16n8k32_mxfp8(cb[ng][0], cb[ng][1], cb[ng][2], cb[ng][3], wb0.x, wb1.x, wb0.y, wb1.y, xv0.x, xv0.y, sfa, xs2 & 0xFFu);
            mma_m16n8k32_mxfp8(cb[ng][0], cb[ng][1], cb[ng][2], cb[ng][3], wb0.z, wb1.z, wb0.w, wb1.w, xv1.x, xv1.y, sfa, xs2 >> 8);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ng = 0; ng < 8; ++ng) {
        int c0 = ng * 8 + t4 * 2, c1 = c0 + 1;
        sm.s_red[warp_id][grp][c0]      = ca[ng][0]; sm.s_red[warp_id][grp][c1]      = ca[ng][1];
        sm.s_red[warp_id][grp + 8][c0]  = ca[ng][2]; sm.s_red[warp_id][grp + 8][c1]  = ca[ng][3];
        sm.s_red[warp_id][grp + 16][c0] = cb[ng][0]; sm.s_red[warp_id][grp + 16][c1] = cb[ng][1];
        sm.s_red[warp_id][grp + 24][c0] = cb[ng][2]; sm.s_red[warp_id][grp + 24][c1] = cb[ng][3];
    }
    __syncthreads();

    int r_out = row0 + lane;
    if (r_out < M) {
        float ws = W_sc[r_out];
        for (int n = warp_id; n < nc; n += 4) {
            float sum = ((sm.s_red[0][lane][n] + sm.s_red[1][lane][n])
                       + (sm.s_red[2][lane][n] + sm.s_red[3][lane][n])) * ws;
            Y[(size_t)(n0 + n) * M + r_out] = __float2bfloat16(sum);
        }
    }
}

// 5c. Batched Block-32 MXFP8 TC Prefill GEMM: [C, K] MXFP8 x [M, K] MXFP8-intl -> [C, M] BF16
__global__ void k_pf_mxfp8_gemm(
    const uint8_t* __restrict__ X_fp8,   // [C, K]
    const uint8_t* __restrict__ X_sc,    // [C, K/32]
    const uint8_t* __restrict__ W_intl,  // [M, K] 64B MMA-interleaved MXFP8
    const uint8_t* __restrict__ W_sc,    // [M, K/32] UE8M0
    __nv_bfloat16* __restrict__ Y,       // [C, M]
    int C, int M, int K
) {
    union {
        struct {
            alignas(16) uint8_t s_xw[64][256];
            alignas(16) uint8_t s_xs[64][8];
        } x;
        float s_red[4][32][64];
    } __shared__ sm;

    const int n0      = blockIdx.x * 64;
    const int row0    = blockIdx.y * 32;
    const int nc      = min(64, C - n0);
    if (nc <= 0) return;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int grp     = lane >> 2;
    const int t4      = lane & 3;

    const int ra_lo = min(row0 + grp,      M - 1);
    const int ra_hi = min(row0 + grp + 8,  M - 1);
    const int rb_lo = min(row0 + 16 + grp, M - 1);
    const int rb_hi = min(row0 + 24 + grp, M - 1);

    const uint4* wal = reinterpret_cast<const uint4*>(W_intl + (size_t)ra_lo * K);
    const uint4* wah = reinterpret_cast<const uint4*>(W_intl + (size_t)ra_hi * K);
    const uint4* wbl = reinterpret_cast<const uint4*>(W_intl + (size_t)rb_lo * K);
    const uint4* wbh = reinterpret_cast<const uint4*>(W_intl + (size_t)rb_hi * K);
    const uint8_t* sal = W_sc + (size_t)ra_lo * (K >> 5);
    const uint8_t* sah = W_sc + (size_t)ra_hi * (K >> 5);
    const uint8_t* sbl = W_sc + (size_t)rb_lo * (K >> 5);
    const uint8_t* sbh = W_sc + (size_t)rb_hi * (K >> 5);

    float ca[8][4] = {{0}}, cb[8][4] = {{0}};

    for (int kt = 0; kt < K; kt += 256) {
        for (int i = tid; i < nc * 16; i += 128) {
            int n = i >> 4, off = i & 15;
            reinterpret_cast<uint4*>(&sm.x.s_xw[n][0])[off] =
                reinterpret_cast<const uint4*>(X_fp8 + (size_t)(n0 + n) * K + kt)[off];
        }
        for (int i = tid; i < nc * 2; i += 128) {
            int n = i >> 1, off = i & 1;
            reinterpret_cast<uint32_t*>(&sm.x.s_xs[n][0])[off] =
                reinterpret_cast<const uint32_t*>(X_sc + (size_t)(n0 + n) * (K >> 5) + (kt >> 5))[off];
        }
        __syncthreads();

        const int c64 = (kt >> 6) + warp_id;
        const int w_idx = c64 * 4 + t4;
        uint4 wa0 = wal[w_idx], wa1 = wah[w_idx];
        uint4 wb0 = wbl[w_idx], wb1 = wbh[w_idx];
        const int s_idx = c64 * 2;
        uint16_t sca = (t4 == 0) ? *reinterpret_cast<const uint16_t*>(&sal[s_idx])
                     : (t4 == 1) ? *reinterpret_cast<const uint16_t*>(&sah[s_idx]) : uint16_t(0x7F7Fu);
        uint16_t scb = (t4 == 0) ? *reinterpret_cast<const uint16_t*>(&sbl[s_idx])
                     : (t4 == 1) ? *reinterpret_cast<const uint16_t*>(&sbh[s_idx]) : uint16_t(0x7F7Fu);

        #pragma unroll
        for (int ng = 0; ng < 8; ++ng) {
            int r = ng * 8 + grp;
            const uint8_t* xp = (r < nc) ? &sm.x.s_xw[r][warp_id * 64] : &sm.x.s_xw[0][0];
            uint16_t xs2 = (t4 == 0 && r < nc) ? *reinterpret_cast<const uint16_t*>(&sm.x.s_xs[r][warp_id * 2]) : uint16_t(0x7F7Fu);
            uint2 xv0 = (r < nc) ? reinterpret_cast<const uint2*>(xp)[t4]      : make_uint2(0, 0);
            uint2 xv1 = (r < nc) ? reinterpret_cast<const uint2*>(xp + 32)[t4] : make_uint2(0, 0);
            mma_m16n8k32_mxfp8(ca[ng][0], ca[ng][1], ca[ng][2], ca[ng][3], wa0.x, wa1.x, wa0.y, wa1.y, xv0.x, xv0.y, sca & 0xFFu, xs2 & 0xFFu);
            mma_m16n8k32_mxfp8(ca[ng][0], ca[ng][1], ca[ng][2], ca[ng][3], wa0.z, wa1.z, wa0.w, wa1.w, xv1.x, xv1.y, sca >> 8,    xs2 >> 8);
            mma_m16n8k32_mxfp8(cb[ng][0], cb[ng][1], cb[ng][2], cb[ng][3], wb0.x, wb1.x, wb0.y, wb1.y, xv0.x, xv0.y, scb & 0xFFu, xs2 & 0xFFu);
            mma_m16n8k32_mxfp8(cb[ng][0], cb[ng][1], cb[ng][2], cb[ng][3], wb0.z, wb1.z, wb0.w, wb1.w, xv1.x, xv1.y, scb >> 8,    xs2 >> 8);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ng = 0; ng < 8; ++ng) {
        int c0 = ng * 8 + t4 * 2, c1 = c0 + 1;
        sm.s_red[warp_id][grp][c0]      = ca[ng][0]; sm.s_red[warp_id][grp][c1]      = ca[ng][1];
        sm.s_red[warp_id][grp + 8][c0]  = ca[ng][2]; sm.s_red[warp_id][grp + 8][c1]  = ca[ng][3];
        sm.s_red[warp_id][grp + 16][c0] = cb[ng][0]; sm.s_red[warp_id][grp + 16][c1] = cb[ng][1];
        sm.s_red[warp_id][grp + 24][c0] = cb[ng][2]; sm.s_red[warp_id][grp + 24][c1] = cb[ng][3];
    }
    __syncthreads();

    int r_out = row0 + lane;
    if (r_out < M) {
        for (int n = warp_id; n < nc; n += 4) {
            float sum = (sm.s_red[0][lane][n] + sm.s_red[1][lane][n])
                      + (sm.s_red[2][lane][n] + sm.s_red[3][lane][n]);
            Y[(size_t)(n0 + n) * M + r_out] = __float2bfloat16(sum);
        }
    }
}

// 5d. Batched Native Blackwell MXFP6 (e2m3) TC Prefill GEMM: [C, K] MXFP8 x [M, K] MXFP6 -> [C, M] BF16
//     Requires K % 512 == 0! Matches k_tc_mxfp6_nosplit_b8 layout 100%!
__global__ void k_pf_mxfp6_gemm(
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
            alignas(16) uint8_t s_xw[64][512]; // 32 KB
            alignas(16) uint8_t s_xs[64][16];  // 1 KB
        } x;
        float s_red[4][32][64];                // 32 KB
    } __shared__ sm;

    const int n0      = blockIdx.x * 64;
    const int row0    = blockIdx.y * 32;
    const int nc      = min(64, C - n0);
    if (nc <= 0) return;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int grp     = lane >> 2;
    const int t4      = lane & 3;

    const int ra_lo = min(row0 + grp,      M - 1);
    const int ra_hi = min(row0 + grp + 8,  M - 1);
    const int rb_lo = min(row0 + 16 + grp, M - 1);
    const int rb_hi = min(row0 + 24 + grp, M - 1);

    const uint4* lo_al = reinterpret_cast<const uint4*>(W_lo4 + (size_t)ra_lo * (K >> 1));
    const uint4* lo_ah = reinterpret_cast<const uint4*>(W_lo4 + (size_t)ra_hi * (K >> 1));
    const uint4* lo_bl = reinterpret_cast<const uint4*>(W_lo4 + (size_t)rb_lo * (K >> 1));
    const uint4* lo_bh = reinterpret_cast<const uint4*>(W_lo4 + (size_t)rb_hi * (K >> 1));
    const uint2* hi_al = reinterpret_cast<const uint2*>(W_hi2 + (size_t)ra_lo * (K >> 2));
    const uint2* hi_ah = reinterpret_cast<const uint2*>(W_hi2 + (size_t)ra_hi * (K >> 2));
    const uint2* hi_bl = reinterpret_cast<const uint2*>(W_hi2 + (size_t)rb_lo * (K >> 2));
    const uint2* hi_bh = reinterpret_cast<const uint2*>(W_hi2 + (size_t)rb_hi * (K >> 2));
    const uint32_t* sc_al = reinterpret_cast<const uint32_t*>(W_sc + (size_t)ra_lo * (K >> 5));
    const uint32_t* sc_ah = reinterpret_cast<const uint32_t*>(W_sc + (size_t)ra_hi * (K >> 5));
    const uint32_t* sc_bl = reinterpret_cast<const uint32_t*>(W_sc + (size_t)rb_lo * (K >> 5));
    const uint32_t* sc_bh = reinterpret_cast<const uint32_t*>(W_sc + (size_t)rb_hi * (K >> 5));

    float ca[8][4] = {{0}}, cb[8][4] = {{0}};

    for (int kt = 0; kt < K; kt += 512) {
        for (int i = tid; i < nc * 32; i += 128) {
            int n = i >> 5, off = i & 31;
            reinterpret_cast<uint4*>(&sm.x.s_xw[n][0])[off] =
                reinterpret_cast<const uint4*>(X_fp8 + (size_t)(n0 + n) * K + kt)[off];
        }
        for (int i = tid; i < nc * 4; i += 128) {
            int n = i >> 2, off = i & 3;
            reinterpret_cast<uint32_t*>(&sm.x.s_xs[n][0])[off] =
                reinterpret_cast<const uint32_t*>(X_sc + (size_t)(n0 + n) * (K >> 5) + (kt >> 5))[off];
        }
        __syncthreads();

        const int c128 = (kt >> 7) + warp_id;
        const int idx  = c128 * 4 + t4;
        uint4 la0 = lo_al[idx], la1 = lo_ah[idx];
        uint2 ha0 = hi_al[idx], ha1 = hi_ah[idx];
        uint32_t sca = (t4 == 0) ? sc_al[c128] : ((t4 == 1) ? sc_ah[c128] : 0x7F7F7F7Fu);

        uint4 lb0 = lo_bl[idx], lb1 = lo_bh[idx];
        uint2 hb0 = hi_bl[idx], hb1 = hi_bh[idx];
        uint32_t scb = (t4 == 0) ? sc_bl[c128] : ((t4 == 1) ? sc_bh[c128] : 0x7F7F7F7Fu);

        // Unpack all 32 FP6 weight regs ONCE and reuse across all 8 token-groups (64 tokens)!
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
        for (int ng = 0; ng < 8; ++ng) {
            int r = ng * 8 + grp;
            const uint8_t* xp = (r < nc) ? &sm.x.s_xw[r][warp_id * 128] : &sm.x.s_xw[0][0];
            uint32_t xs4 = (t4 == 0 && r < nc) ? reinterpret_cast<const uint32_t*>(&sm.x.s_xs[r][0])[warp_id] : 0x7F7F7F7Fu;
            uint2 xv0 = (r < nc) ? reinterpret_cast<const uint2*>(xp)[t4]      : make_uint2(0, 0);
            uint2 xv1 = (r < nc) ? reinterpret_cast<const uint2*>(xp + 32)[t4] : make_uint2(0, 0);
            uint2 xv2 = (r < nc) ? reinterpret_cast<const uint2*>(xp + 64)[t4] : make_uint2(0, 0);
            uint2 xv3 = (r < nc) ? reinterpret_cast<const uint2*>(xp + 96)[t4] : make_uint2(0, 0);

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

    #pragma unroll
    for (int ng = 0; ng < 8; ++ng) {
        int c0 = ng * 8 + t4 * 2, c1 = c0 + 1;
        sm.s_red[warp_id][grp][c0]      = ca[ng][0]; sm.s_red[warp_id][grp][c1]      = ca[ng][1];
        sm.s_red[warp_id][grp + 8][c0]  = ca[ng][2]; sm.s_red[warp_id][grp + 8][c1]  = ca[ng][3];
        sm.s_red[warp_id][grp + 16][c0] = cb[ng][0]; sm.s_red[warp_id][grp + 16][c1] = cb[ng][1];
        sm.s_red[warp_id][grp + 24][c0] = cb[ng][2]; sm.s_red[warp_id][grp + 24][c1] = cb[ng][3];
    }
    __syncthreads();

    int r_out = row0 + lane;
    if (r_out < M) {
        for (int n = warp_id; n < nc; n += 4) {
            float sum = (sm.s_red[0][lane][n] + sm.s_red[1][lane][n])
                      + (sm.s_red[2][lane][n] + sm.s_red[3][lane][n]);
            Y[(size_t)(n0 + n) * M + r_out] = __float2bfloat16(sum);
        }
    }
}

// 5e. Batched Native Blackwell NVFP4 TC Prefill GEMM: [C, K] NVFP4 x [M, K] NVFP4 -> [C, M] BF16
//     Requires K % 512 == 0!
__global__ void k_pf_nvfp4_gemm(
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
            alignas(16) uint8_t s_xw[64][256]; // 16 KB (512 NVFP4 elems/tok!)
            alignas(16) uint8_t s_xs[64][32];  // 2 KB
        } x;
        float s_red[4][32][64];                // 32 KB
    } __shared__ sm;

    const int n0      = blockIdx.x * 64;
    const int row0    = blockIdx.y * 32;
    const int nc      = min(64, C - n0);
    if (nc <= 0) return;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int grp     = lane >> 2;
    const int t4      = lane & 3;

    const int ra_lo = min(row0 + grp,      M - 1);
    const int ra_hi = min(row0 + grp + 8,  M - 1);
    const int rb_lo = min(row0 + 16 + grp, M - 1);
    const int rb_hi = min(row0 + 24 + grp, M - 1);

    const uint4* wal = reinterpret_cast<const uint4*>(W_fp4 + (size_t)ra_lo * (K >> 1));
    const uint4* wah = reinterpret_cast<const uint4*>(W_fp4 + (size_t)ra_hi * (K >> 1));
    const uint4* wbl = reinterpret_cast<const uint4*>(W_fp4 + (size_t)rb_lo * (K >> 1));
    const uint4* wbh = reinterpret_cast<const uint4*>(W_fp4 + (size_t)rb_hi * (K >> 1));
    const uint2* sal = reinterpret_cast<const uint2*>(W_sc  + (size_t)ra_lo * (K >> 4));
    const uint2* sah = reinterpret_cast<const uint2*>(W_sc  + (size_t)ra_hi * (K >> 4));
    const uint2* sbl = reinterpret_cast<const uint2*>(W_sc  + (size_t)rb_lo * (K >> 4));
    const uint2* sbh = reinterpret_cast<const uint2*>(W_sc  + (size_t)rb_hi * (K >> 4));

    float ca[8][4] = {{0}}, cb[8][4] = {{0}};

    for (int kt = 0; kt < K; kt += 512) {
        for (int i = tid; i < nc * 16; i += 128) {
            int n = i >> 4, off = i & 15;
            reinterpret_cast<uint4*>(&sm.x.s_xw[n][0])[off] =
                reinterpret_cast<const uint4*>(X_fp4 + (size_t)(n0 + n) * (K >> 1) + (kt >> 1))[off];
        }
        for (int i = tid; i < nc * 8; i += 128) {
            int n = i >> 3, off = i & 7;
            reinterpret_cast<uint32_t*>(&sm.x.s_xs[n][0])[off] =
                reinterpret_cast<const uint32_t*>(X_sc + (size_t)(n0 + n) * (K >> 4) + (kt >> 4))[off];
        }
        __syncthreads();

        const int cg = (kt >> 7) + warp_id;
        uint2 sfa2 = (t4 == 0) ? sal[cg] : (t4 == 1) ? sah[cg] : make_uint2(0, 0);
        uint2 sfb2 = (t4 == 0) ? sbl[cg] : (t4 == 1) ? sbh[cg] : make_uint2(0, 0);
        uint4 wa0 = wal[cg * 4 + t4], wa1 = wah[cg * 4 + t4];
        uint4 wb0 = wbl[cg * 4 + t4], wb1 = wbh[cg * 4 + t4];

        #pragma unroll
        for (int ng = 0; ng < 8; ++ng) {
            int r = ng * 8 + grp;
            uint4 xv = (r < nc) ? reinterpret_cast<const uint4*>(&sm.x.s_xw[r][0])[warp_id * 4 + t4] : make_uint4(0, 0, 0, 0);
            uint2 sfx2 = (t4 == 0 && r < nc) ? reinterpret_cast<const uint2*>(&sm.x.s_xs[r][0])[warp_id] : make_uint2(0, 0);
            mma_m16n8k64_nvfp4(ca[ng][0], ca[ng][1], ca[ng][2], ca[ng][3], wa0.x, wa1.x, wa0.y, wa1.y, xv.x, xv.y, sfa2.x, sfx2.x);
            mma_m16n8k64_nvfp4(ca[ng][0], ca[ng][1], ca[ng][2], ca[ng][3], wa0.z, wa1.z, wa0.w, wa1.w, xv.z, xv.w, sfa2.y, sfx2.y);
            mma_m16n8k64_nvfp4(cb[ng][0], cb[ng][1], cb[ng][2], cb[ng][3], wb0.x, wb1.x, wb0.y, wb1.y, xv.x, xv.y, sfb2.x, sfx2.x);
            mma_m16n8k64_nvfp4(cb[ng][0], cb[ng][1], cb[ng][2], cb[ng][3], wb0.z, wb1.z, wb0.w, wb1.w, xv.z, xv.w, sfb2.y, sfx2.y);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ng = 0; ng < 8; ++ng) {
        int c0 = ng * 8 + t4 * 2, c1 = c0 + 1;
        sm.s_red[warp_id][grp][c0]      = ca[ng][0]; sm.s_red[warp_id][grp][c1]      = ca[ng][1];
        sm.s_red[warp_id][grp + 8][c0]  = ca[ng][2]; sm.s_red[warp_id][grp + 8][c1]  = ca[ng][3];
        sm.s_red[warp_id][grp + 16][c0] = cb[ng][0]; sm.s_red[warp_id][grp + 16][c1] = cb[ng][1];
        sm.s_red[warp_id][grp + 24][c0] = cb[ng][2]; sm.s_red[warp_id][grp + 24][c1] = cb[ng][3];
    }
    __syncthreads();

    int r_out = row0 + lane;
    if (r_out < M) {
        float ws2 = W_s2[r_out];
        for (int n = warp_id; n < nc; n += 4) {
            float sum = ((sm.s_red[0][lane][n] + sm.s_red[1][lane][n])
                       + (sm.s_red[2][lane][n] + sm.s_red[3][lane][n])) * ws2 * X_s2[n0 + n];
            Y[(size_t)(n0 + n) * M + r_out] = __float2bfloat16(sum);
        }
    }
}

// ============================================================================
// 6. BATCHED PREFILL HELPER KERNELS (HC Mix, Shared SwiGLU, MoE Bucket & FP16-TC/W4A4!)
// ============================================================================

// HC inj_w = 2 * sigmoid(W_inj * hyper_norm * 0.25) + silu(hc_down * 0.25) + quantize hc_down -> MXFP8!
// Grid: dim3(C), Block: (256)
__global__ void k_pf_hc_inj_and_quant_down(
    const __nv_bfloat16* __restrict__ hyper_norm, // [C, 8192]
    const __nv_bfloat16* __restrict__ W_inj,      // [4, 8192] (nullable)
    __nv_bfloat16* __restrict__ hc_down,          // [C, 256] updated in place with silu(x * 0.25)
    float* __restrict__ hc_inj_w,                 // [C, 4] (nullable)
    uint8_t* __restrict__ hc_down_fp8,            // [C, 256] (nullable)
    uint8_t* __restrict__ hc_down_sc              // [C, 8] (nullable)
) {
    int b = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    int lane = tid & 31;

    size_t d_idx = (size_t)b * HC_LOWRANK + tid;
    float raw = __bfloat162float(hc_down[d_idx]);
    __nv_bfloat16 act_bf = __float2bfloat16(silu_f32(raw * 0.25f));
    hc_down[d_idx] = act_bf;
    if (hc_down_fp8 != nullptr) {
        warp_store_mxfp8(__bfloat162float(act_bf), hc_down_fp8, hc_down_sc, d_idx, (size_t)b * 8 + (tid >> 5), lane);
    }
    if (W_inj != nullptr && hc_inj_w != nullptr) {
        __shared__ float s_r[8];
        const uint4* h_u4 = reinterpret_cast<const uint4*>(hyper_norm + (size_t)b * HC_DIM);
        for (int s = 0; s < 4; ++s) {
            const uint4* w_u4 = reinterpret_cast<const uint4*>(W_inj + (size_t)s * HC_DIM);
            float acc = 0.0f;
            for (int i = tid; i < HC_DIM / 8; i += 256) {
                uint4 hv = h_u4[i], wv = w_u4[i];
                const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&hv);
                const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 hf = __bfloat1622float2(hp[j]), wf = __bfloat1622float2(wp[j]);
                    acc = fmaf(hf.x, wf.x, fmaf(hf.y, wf.y, acc));
                }
            }
            acc = warp_reduce_sum(acc);
            if (lane == 0) s_r[tid >> 5] = acc;
            __syncthreads();
            if (tid == 0) {
                float sum = (s_r[0] + s_r[1] + s_r[2] + s_r[3]) + (s_r[4] + s_r[5] + s_r[6] + s_r[7]);
                hc_inj_w[(size_t)b * 4 + s] = 2.0f * sigmoid_f32(sum * 0.25f);
            }
            __syncthreads();
        }
    }
}

// HC Up Mix: x_in[b, c] = 0.25 * sum_{s=0..3} sigmoid(hc_up[b, s*2048+c]) * hyper_norm[b, s*2048+c]
//            + optional inline MXFP8 & FP16!
// Grid: dim3(C, HIDDEN_SIZE / 256 = 8), Block: (256)
__global__ void k_pf_hc_up_mix(
    const __nv_bfloat16* __restrict__ hc_up,      // [C, 8192]
    const __nv_bfloat16* __restrict__ hyper_norm, // [C, 8192]
    __nv_bfloat16* __restrict__ x_in,             // [C, 2048]
    uint8_t* __restrict__ x_mxfp8_w,              // optional [C, 2048]
    uint8_t* __restrict__ x_mxfp8_s,              // optional [C, 64]
    __half* __restrict__ x_f16                    // optional [C, 2048]
) {
    int b = blockIdx.x;
    int c = blockIdx.y * 256 + threadIdx.x;
    int lane = threadIdx.x & 31;
    const __nv_bfloat16* up = hc_up + (size_t)b * HC_DIM;
    const __nv_bfloat16* hn = hyper_norm + (size_t)b * HC_DIM;

    float sum = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float w = sigmoid_f32(__bfloat162float(up[s * HIDDEN_SIZE + c]));
        sum = fmaf(w, __bfloat162float(hn[s * HIDDEN_SIZE + c]), sum);
    }
    __nv_bfloat16 bf = __float2bfloat16(sum * 0.25f);
    float fv = __bfloat162float(bf);
    size_t idx = (size_t)b * HIDDEN_SIZE + c;
    x_in[idx] = bf;
    if (x_f16 != nullptr) x_f16[idx] = __float2half(fminf(fmaxf(fv, -65504.0f), 65504.0f));
    if (x_mxfp8_w != nullptr) {
        warp_store_mxfp8(fv, x_mxfp8_w, x_mxfp8_s, idx, idx >> 5, lane);
    }
}

// Prefill HC Combine (Attn OR MoE+Shared) + Next Layer RMSNorm (+ inline MXFP8)!
// Grid: dim3(C, 4), Block: (256)
__global__ void k_pf_hc_combine_and_norm(
    __nv_bfloat16* __restrict__ hyper,           // [C, 8192] updated in place
    const __nv_bfloat16* __restrict__ block_out, // [C, 2048] (if moe_part8 == nullptr)
    const float* __restrict__ moe_part8,         // optional [C, 8, 2048]
    const __nv_bfloat16* __restrict__ sh_out,    // optional [C, 2048]
    const float* __restrict__ sh_gate_sig,       // optional [C]
    const float* __restrict__ hc_inj_w,          // [C, 4]
    const __nv_bfloat16* __restrict__ next_nw,   // optional [8192] (1+w per stream s!)
    __nv_bfloat16* __restrict__ hyper_norm,      // optional [C, 8192]
    uint8_t* __restrict__ hyper_mxfp8_w,         // optional [C, 8192]
    uint8_t* __restrict__ hyper_mxfp8_s          // optional [C, 256]
) {
    int b = blockIdx.x;
    int s = blockIdx.y; // 0..3
    int tid = threadIdx.x; // 0..255 -> 8 elems/thread!
    int lane = tid & 31;
    float inj = hc_inj_w[(size_t)b * 4 + s];
    float sg  = (sh_gate_sig != nullptr) ? sh_gate_sig[b] : 1.0f;

    float vals[8];
    float sq = 0.0f;
    __nv_bfloat16* h_ptr = hyper + (size_t)b * HC_DIM + s * HIDDEN_SIZE;
    const uint4 hv4 = reinterpret_cast<const uint4*>(h_ptr)[tid];
    const __nv_bfloat162* hp2 = reinterpret_cast<const __nv_bfloat162*>(&hv4);

    if (moe_part8 != nullptr) {
        const float* mp = moe_part8 + (size_t)b * TOP_K * HIDDEN_SIZE + tid * 8;
        uint4 sv4 = reinterpret_cast<const uint4*>(sh_out + (size_t)b * HIDDEN_SIZE)[tid];
        const __nv_bfloat162* sp2 = reinterpret_cast<const __nv_bfloat162*>(&sv4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 hf = __bfloat1622float2(hp2[j]);
            float2 sf = __bfloat1622float2(sp2[j]);
            float m0 = 0.0f, m1 = 0.0f;
            #pragma unroll
            for (int k = 0; k < TOP_K; ++k) {
                m0 += mp[(size_t)k * HIDDEN_SIZE + j * 2 + 0];
                m1 += mp[(size_t)k * HIDDEN_SIZE + j * 2 + 1];
            }
            float s0 = __bfloat162float(__float2bfloat16(sf.x * sg));
            float s1 = __bfloat162float(__float2bfloat16(sf.y * sg));
            float b0 = __bfloat162float(__float2bfloat16(m0 + s0));
            float b1 = __bfloat162float(__float2bfloat16(m1 + s1));
            float y0 = __bfloat162float(__float2bfloat16(fmaf(b0, inj, hf.x)));
            float y1 = __bfloat162float(__float2bfloat16(fmaf(b1, inj, hf.y)));
            vals[j * 2 + 0] = y0; vals[j * 2 + 1] = y1;
            sq = fmaf(y0, y0, fmaf(y1, y1, sq));
        }
    } else {
        uint4 bv4 = reinterpret_cast<const uint4*>(block_out + (size_t)b * HIDDEN_SIZE)[tid];
        const __nv_bfloat162* bp2 = reinterpret_cast<const __nv_bfloat162*>(&bv4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 hf = __bfloat1622float2(hp2[j]);
            float2 bf = __bfloat1622float2(bp2[j]);
            float y0 = __bfloat162float(__float2bfloat16(fmaf(bf.x, inj, hf.x)));
            float y1 = __bfloat162float(__float2bfloat16(fmaf(bf.y, inj, hf.y)));
            vals[j * 2 + 0] = y0; vals[j * 2 + 1] = y1;
            sq = fmaf(y0, y0, fmaf(y1, y1, sq));
        }
    }

    // Write updated hyper
    uint4 hout;
    __nv_bfloat162* ho2 = reinterpret_cast<__nv_bfloat162*>(&hout);
    #pragma unroll
    for (int j = 0; j < 4; ++j) ho2[j] = __floats2bfloat162_rn(vals[j * 2 + 0], vals[j * 2 + 1]);
    reinterpret_cast<uint4*>(h_ptr)[tid] = hout;

    if (next_nw == nullptr) return;

    __shared__ float s_r[8];
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_r[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? s_r[tid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (tid == 0) s_r[0] = rsqrtf(v * (1.0f / HIDDEN_SIZE) + RMS_NORM_EPS);
    }
    __syncthreads();
    float inv_rms = s_r[0];

    uint4 nw4 = reinterpret_cast<const uint4*>(next_nw + s * HIDDEN_SIZE)[tid];
    const __nv_bfloat162* nwp = reinterpret_cast<const __nv_bfloat162*>(&nw4);
    float nvals[8];
    uint4 nout;
    __nv_bfloat162* no2 = reinterpret_cast<__nv_bfloat162*>(&nout);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = __bfloat1622float2(nwp[j]);
        float n0 = vals[j * 2 + 0] * inv_rms * (1.0f + wf.x);
        float n1 = vals[j * 2 + 1] * inv_rms * (1.0f + wf.y);
        no2[j] = __floats2bfloat162_rn(n0, n1);
        float2 nf = __bfloat1622float2(no2[j]);
        nvals[j * 2 + 0] = nf.x; nvals[j * 2 + 1] = nf.y;
    }
    reinterpret_cast<uint4*>(hyper_norm + (size_t)b * HC_DIM + s * HIDDEN_SIZE)[tid] = nout;

    if (hyper_mxfp8_w != nullptr) {
        size_t base_idx = (size_t)b * HC_DIM + s * HIDDEN_SIZE + tid * 8;
        subwarp4_store_mxfp8(nvals, hyper_mxfp8_w, hyper_mxfp8_s, base_idx, tid);
    }
}

// Prefill Shared Expert SwiGLU + Gate Dot + Optional MXFP8 Quant!
// Grid: dim3(C), Block: (512 = SHARED_INTER)
__global__ void k_pf_sh_swiglu_and_gate(
    const __nv_bfloat16* __restrict__ sh_gu_out, // [C, 1024]
    const __nv_bfloat16* __restrict__ x_in,      // [C, 2048]
    const __nv_bfloat16* __restrict__ sh_gate_w, // [2048]
    __nv_bfloat16* __restrict__ sh_inter_bf16,   // [C, 512]
    uint8_t* __restrict__ sh_inter_fp8,          // optional [C, 512]
    uint8_t* __restrict__ sh_inter_sc,           // optional [C, 16]
    float* __restrict__ sh_gate_sig              // [C]
) {
    int b = blockIdx.x;
    int tid = threadIdx.x; // 0..511
    int lane = tid & 31;

    // 1. Shared SwiGLU
    float g = __bfloat162float(sh_gu_out[(size_t)b * (2 * SHARED_INTER) + tid]);
    float u = __bfloat162float(sh_gu_out[(size_t)b * (2 * SHARED_INTER) + SHARED_INTER + tid]);
    float act = silu_f32(g) * u;
    __nv_bfloat16 bf = __float2bfloat16(act);
    sh_inter_bf16[(size_t)b * SHARED_INTER + tid] = bf;
    if (sh_inter_fp8 != nullptr) {
        warp_store_mxfp8(__bfloat162float(bf), sh_inter_fp8, sh_inter_sc, (size_t)b * SHARED_INTER + tid, (size_t)b * 16 + (tid >> 5), lane);
    }

    // 2. Shared Gate sigmoid(dot(x_in[b], sh_gate_w)) (4 elems/thread!)
    float dot = 0.0f;
    const __nv_bfloat16* xr = x_in + (size_t)b * HIDDEN_SIZE;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int c = tid * 4 + j;
        dot = fmaf(__bfloat162float(xr[c]), __bfloat162float(sh_gate_w[c]), dot);
    }
    dot = warp_reduce_sum(dot);
    __shared__ float s_g[16];
    if (lane == 0) s_g[tid >> 5] = dot;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; ++w) tot += s_g[w];
        sh_gate_sig[b] = sigmoid_f32(tot);
    }
}

// Prefill MoE Top-K (per token) + GPU Counting-Sort Bucket into 16-Token Tiles!
// Step A: Grid: dim3(C), Block: (256 = NUM_EXPERTS)
__global__ void k_pf_moe_topk(
    const __nv_bfloat16* __restrict__ router_bf16, // [C, 256]
    int* __restrict__ tok_eids,                    // [C, 8]
    float* __restrict__ tok_ws                     // [C, 8]
) {
    int b = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    float v = __bfloat162float(router_bf16[(size_t)b * NUM_EXPERTS + tid]);

    __shared__ float s_val[256];
    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_topv[TOP_K];
    __shared__ int   s_topi[TOP_K];

    // Softmax over 256 experts
    float wm = v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xFFFFFFFFu, wm, off));
    if ((tid & 31) == 0) s_max[tid >> 5] = wm;
    __syncthreads();
    float gm = fmaxf(fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3])),
                     fmaxf(fmaxf(s_max[4], s_max[5]), fmaxf(s_max[6], s_max[7])));
    float ex = __expf(v - gm);
    float ws = warp_reduce_sum(ex);
    if ((tid & 31) == 0) s_sum[tid >> 5] = ws;
    __syncthreads();
    float gs = (s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) + (s_sum[4] + s_sum[5] + s_sum[6] + s_sum[7]);
    s_val[tid] = ex / gs;
    __syncthreads();

    // Exact Top-8 selection (identical tie-breaking to decode!)
    if (tid == 0) {
        float tsum = 0.0f;
        for (int k = 0; k < TOP_K; ++k) {
            float bv = -1.0f; int bi = 0;
            for (int e = 0; e < NUM_EXPERTS; ++e) {
                if (s_val[e] > bv) { bv = s_val[e]; bi = e; }
            }
            s_topv[k] = bv;
            s_topi[k] = bi;
            s_val[bi] = -2.0f;
            tsum += bv;
        }
        float inv_ts = (tsum > 0.0f) ? (1.0f / tsum) : 1.0f;
        for (int k = 0; k < TOP_K; ++k) {
            tok_eids[(size_t)b * TOP_K + k] = s_topi[k];
            tok_ws[(size_t)b * TOP_K + k]   = s_topv[k] * inv_ts;
        }
    }
}

// Step B: Counting-Sort into PrefillMoeWorklist tiles (1 CTA, 256 threads -> < 8 us!)
__global__ void k_pf_moe_bucket(
    const int* __restrict__ tok_eids,   // [C, 8]
    const float* __restrict__ tok_ws,   // [C, 8]
    PrefillMoeWorklist* __restrict__ wl,
    int C
) {
    __shared__ int s_cnt[NUM_EXPERTS];
    __shared__ int s_cur[NUM_EXPERTS];
    int tid = threadIdx.x; // 0..255
    s_cnt[tid] = 0;
    __syncthreads();

    int total = C * TOP_K;
    for (int i = tid; i < total; i += 256) {
        atomicAdd(&s_cnt[tok_eids[i]], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0, nt = 0;
        for (int e = 0; e < NUM_EXPERTS; ++e) {
            s_cur[e] = acc;
            int cnt = s_cnt[e];
            for (int t0 = 0; t0 < cnt; t0 += PF_MOE_TILE) {
                wl->tile_eid[nt] = e;
                wl->tile_off[nt] = acc + t0;
                wl->tile_cnt[nt] = min(PF_MOE_TILE, cnt - t0);
                nt++;
            }
            acc += cnt;
        }
        wl->num_tiles = nt;
    }
    __syncthreads();

    for (int i = tid; i < total; i += 256) {
        int e = tok_eids[i];
        int pos = atomicAdd(&s_cur[e], 1);
        wl->sorted_tok[pos]  = i / TOP_K;
        wl->sorted_kidx[pos] = i % TOP_K;
        wl->sorted_w[pos]    = tok_ws[i];
    }
}

// ============================================================================
// 7. BATCHED 16-TOKEN-TILED FP16-TC & W4A4 PREFILL MoE (GU + DOWN)
//    Amortizes the 18.1 GB NVFP4 expert bank across ALL C=512 prompt tokens!
// ============================================================================
// Grid: dim3(max_tiles, MOE_INTER / 16 = 32), Block: (128 = 4 warps)
__global__ void k_pf_moe_gu_f16tc(
    const __half* __restrict__ X_f16,              // [C, 2048]
    const PrefillMoeWorklist* __restrict__ wl,
    const uint8_t* __restrict__ gu_w,              // [256, 1024, 1024] 64B-interleaved NVFP4
    const uint8_t* __restrict__ gu_s,              // [256, 1024, 128] E4M3
    const float* __restrict__ gu_s2,               // [256, 2]
    __half* __restrict__ inter_act_f16             // [C * 8, 512] FP16 indexed by sorted pos!
) {
    union {
        alignas(16) __half s_x[PF_MOE_TILE][512];  // 16 KB (16 toks x 512 FP16 -> 4 K-iters!)
        float s_red[4][32][PF_MOE_TILE];           // 8 KB
    } __shared__ sm;
    __shared__ int s_tids[PF_MOE_TILE];

    const int tile = blockIdx.x;
    if (tile >= wl->num_tiles) return;

    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, t4 = lane & 3;
    const int row0 = blockIdx.y * 16;

    const int eid  = wl->tile_eid[tile];
    const int toff = wl->tile_off[tile];
    const int cnt  = wl->tile_cnt[tile]; // 1..16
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
    float g0[2] = {0, 0}, g1[2] = {0, 0}, g2[2] = {0, 0}, g3[2] = {0, 0};
    float u0[2] = {0, 0}, u1[2] = {0, 0}, u2[2] = {0, 0}, u3[2] = {0, 0};

    #pragma unroll
    for (int kt = 0; kt < HIDDEN_SIZE; kt += 512) {
        if (kt > 0) __syncthreads();
        for (int i = tid; i < cnt * 64; i += 128) {
            int m = i >> 6, off = i & 63;
            reinterpret_cast<uint4*>(&sm.s_x[m][0])[off] =
                reinterpret_cast<const uint4*>(X_f16 + (size_t)s_tids[m] * HIDDEN_SIZE + kt)[off];
        }
        __syncthreads();

        const int woff = kt >> 1;
        const int soff = kt >> 4;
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

        // Group 0 (tokens 0..min(8,cnt)-1)
        const __half* xr0 = (grp < cnt) ? &sm.s_x[grp][kw] : &sm.s_x[0][0];
        nvfp4_chunk128_f16tc(wgl, wgh, sgl_a, sgl_b, sgh_a, sgh_b, xr0, grp, min(cnt, 8), t4, g0[0], g1[0], g2[0], g3[0]);
        nvfp4_chunk128_f16tc(wul, wuh, sul_a, sul_b, suh_a, suh_b, xr0, grp, min(cnt, 8), t4, u0[0], u1[0], u2[0], u3[0]);
        // Group 1 (tokens 8..cnt-1, reuses SAME weights in registers!)
        if (cnt > 8) {
            int cnt1 = cnt - 8;
            const __half* xr1 = (grp < cnt1) ? &sm.s_x[8 + grp][kw] : &sm.s_x[0][0];
            nvfp4_chunk128_f16tc(wgl, wgh, sgl_a, sgl_b, sgh_a, sgh_b, xr1, grp, cnt1, t4, g0[1], g1[1], g2[1], g3[1]);
            nvfp4_chunk128_f16tc(wul, wuh, sul_a, sul_b, suh_a, suh_b, xr1, grp, cnt1, t4, u0[1], u1[1], u2[1], u3[1]);
        }
    }

    __syncthreads();
    #pragma unroll
    for (int ng = 0; ng < 2; ++ng) {
        int c0 = ng * 8 + t4 * 2, c1 = c0 + 1;
        sm.s_red[warp_id][grp][c0]      = g0[ng] * s2_g; sm.s_red[warp_id][grp][c1]      = g1[ng] * s2_g;
        sm.s_red[warp_id][grp + 8][c0]  = g2[ng] * s2_g; sm.s_red[warp_id][grp + 8][c1]  = g3[ng] * s2_g;
        sm.s_red[warp_id][grp + 16][c0] = u0[ng] * s2_u; sm.s_red[warp_id][grp + 16][c1] = u1[ng] * s2_u;
        sm.s_red[warp_id][grp + 24][c0] = u2[ng] * s2_u; sm.s_red[warp_id][grp + 24][c1] = u3[ng] * s2_u;
    }
    __syncthreads();

    for (int i = tid; i < cnt * 16; i += 128) {
        int m = i >> 4, r_loc = i & 15;
        float g = (sm.s_red[0][r_loc][m]      + sm.s_red[1][r_loc][m])
                + (sm.s_red[2][r_loc][m]      + sm.s_red[3][r_loc][m]);
        float u = (sm.s_red[0][16 + r_loc][m] + sm.s_red[1][16 + r_loc][m])
                + (sm.s_red[2][16 + r_loc][m] + sm.s_red[3][16 + r_loc][m]);
        float act = silu_f32(g) * u;
        inter_act_f16[(size_t)(toff + m) * MOE_INTER + row0 + r_loc] =
            __float2half(fminf(fmaxf(act, -65504.0f), 65504.0f));
    }
}

// Grid: dim3(max_tiles, HIDDEN_SIZE / 32 = 64), Block: (128 = 4 warps)
__global__ void k_pf_moe_down_f16tc(
    const __half* __restrict__ inter_act_f16, // [C * 8, 512] FP16
    const PrefillMoeWorklist* __restrict__ wl,
    const uint8_t* __restrict__ dn_w,         // [256, 2048, 256] 64B-interleaved NVFP4
    const uint8_t* __restrict__ dn_s,         // [256, 2048, 32] E4M3
    const float* __restrict__ dn_s2,          // [256]
    float* __restrict__ moe_part8             // [C, 8, 2048]
) {
    union {
        alignas(16) __half s_x[PF_MOE_TILE][MOE_INTER]; // 16 KB (ALL K=512 in SMEM -> ZERO K-loop!)
        float s_red[4][32][PF_MOE_TILE];                // 8 KB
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

    float a0[2] = {0, 0}, a1[2] = {0, 0}, a2[2] = {0, 0}, a3[2] = {0, 0};
    float b0[2] = {0, 0}, b1[2] = {0, 0}, b2[2] = {0, 0}, b3[2] = {0, 0};

    const __half* xr0 = (grp < cnt) ? &sm.s_x[grp][kw] : &sm.s_x[0][0];
    nvfp4_chunk128_f16tc(wal, wah, sal_a, sal_b, sah_a, sah_b, xr0, grp, min(cnt, 8), t4, a0[0], a1[0], a2[0], a3[0]);
    nvfp4_chunk128_f16tc(wbl, wbh, sbl_a, sbl_b, sbh_a, sbh_b, xr0, grp, min(cnt, 8), t4, b0[0], b1[0], b2[0], b3[0]);
    if (cnt > 8) {
        int cnt1 = cnt - 8;
        const __half* xr1 = (grp < cnt1) ? &sm.s_x[8 + grp][kw] : &sm.s_x[0][0];
        nvfp4_chunk128_f16tc(wal, wah, sal_a, sal_b, sah_a, sah_b, xr1, grp, cnt1, t4, a0[1], a1[1], a2[1], a3[1]);
        nvfp4_chunk128_f16tc(wbl, wbh, sbl_a, sbl_b, sbh_a, sbh_b, xr1, grp, cnt1, t4, b0[1], b1[1], b2[1], b3[1]);
    }

    __syncthreads();
    #pragma unroll
    for (int ng = 0; ng < 2; ++ng) {
        int c0 = ng * 8 + t4 * 2, c1 = c0 + 1;
        sm.s_red[warp_id][grp][c0]      = a0[ng] * s2; sm.s_red[warp_id][grp][c1]      = a1[ng] * s2;
        sm.s_red[warp_id][grp + 8][c0]  = a2[ng] * s2; sm.s_red[warp_id][grp + 8][c1]  = a3[ng] * s2;
        sm.s_red[warp_id][grp + 16][c0] = b0[ng] * s2; sm.s_red[warp_id][grp + 16][c1] = b1[ng] * s2;
        sm.s_red[warp_id][grp + 24][c0] = b2[ng] * s2; sm.s_red[warp_id][grp + 24][c1] = b3[ng] * s2;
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

// Also W4A4 Prefill MoE (when --moe-w4a4 is explicitly enabled!)
__global__ void k_pf_moe_gu_w4a4(
    const uint8_t* __restrict__ X_fp4_intl, // [C, 1024]
    const uint8_t* __restrict__ X_sc,       // [C, 128]
    const float* __restrict__ X_s2,         // [C]
    const PrefillMoeWorklist* __restrict__ wl,
    const uint8_t* __restrict__ gu_w,       // [256, 1024, 1024] mma64-interleaved
    const uint8_t* __restrict__ gu_s,       // [256, 1024, 128] E4M3
    const float* __restrict__ gu_s2,        // [256, 2]
    __half* __restrict__ inter_act_f16      // [C * 8, 512]
) {
    union {
        struct {
            alignas(16) uint8_t s_xw[PF_MOE_TILE][1024]; // 16 KB
            alignas(16) uint8_t s_xs[PF_MOE_TILE][128];  // 2 KB
        } x;
        float s_red[4][32][PF_MOE_TILE];                 // 8 KB
    } __shared__ sm;
    __shared__ int   s_tids[PF_MOE_TILE];
    __shared__ float s_xs2[PF_MOE_TILE];

    const int tile = blockIdx.x;
    if (tile >= wl->num_tiles) return;

    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, t4 = lane & 3;
    const int row0 = blockIdx.y * 16;

    const int eid  = wl->tile_eid[tile];
    const int toff = wl->tile_off[tile];
    const int cnt  = wl->tile_cnt[tile];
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

    float g[2][4] = {{0}}, u[2][4] = {{0}};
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
        for (int ng = 0; ng < 2; ++ng) {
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
    for (int ng = 0; ng < 2; ++ng) {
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

__global__ void k_pf_moe_down_w4a4(
    const __half* __restrict__ inter_act_f16,
    const PrefillMoeWorklist* __restrict__ wl,
    const uint8_t* __restrict__ dn_w,
    const uint8_t* __restrict__ dn_s,
    const float* __restrict__ dn_s2,
    float* __restrict__ moe_part8
) {
    union {
        struct {
            alignas(16) uint8_t s_xw[PF_MOE_TILE][256]; // 4 KB
            alignas(16) uint8_t s_xs[PF_MOE_TILE][32];  // 512 B
            alignas(16) uint8_t s_tmp[4][256];          // 1 KB
        } x;
        float s_red[4][32][PF_MOE_TILE];                // 8 KB
    } __shared__ sm;
    __shared__ float s_xs2[PF_MOE_TILE];

    const int tile = blockIdx.x;
    if (tile >= wl->num_tiles) return;

    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, t4 = lane & 3;
    const int row0 = blockIdx.y * 32;

    const int eid  = wl->tile_eid[tile];
    const int toff = wl->tile_off[tile];
    const int cnt  = wl->tile_cnt[tile];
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

    float a[2][4] = {{0}}, b_acc[2][4] = {{0}};
    #pragma unroll
    for (int ng = 0; ng < 2; ++ng) {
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
    for (int ng = 0; ng < 2; ++ng) {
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
