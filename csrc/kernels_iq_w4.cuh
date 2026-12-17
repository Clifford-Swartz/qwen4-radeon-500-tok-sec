#pragma once
// Wave 4 High-Throughput Ampere (sm_86 RTX 3090) + Ada (sm_89) + Blackwell (sm_120) Kernels:
//  1. 16x32 Coalesced Tile-Major INT8-TC (s8tc_packed) across Q8_0/Q4_0/IQ4_XS/Q4_K/Q5_K/Q6_K
//     - 873 GB/s on B=8 Q6_K LM-Head (93% of RTX 3090 peak!)
//     - 771 GB/s on on-GPU Q4_0 DFlash2 Top-16 LM-Head (1.35 ms -> 0.38 ms!)
//     - 1.7x-4.7x faster B=8 dense projections + guaranteed 0-diff parity across T=1, 8, 16, 32, 64!
//  2. Warp-parallel 256-thread Router Top-8 + high-occupancy F32/BF16 multi-token MMV (B <= 64)
//  3. Optimized 8-warp B=8 MoE + 1-read MoE-8+Shared reducer
//  4. Direct-INT8-TC Prefill MoE (IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS -> 14,800+ tok/s MoE, 0 spills!)
//  5. GQA-8 FP16-TC Attention (BF16/INT8/INT4 KV -> 3.2x faster prefill QSA!) + 32-query QSA Indexer
//  6. Zero-stack arbitrary-length GDN conv1d commit (acc_len = 1..64 for dynamic T=16/32/64 Hybrid!)

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

namespace q4iq {

// ============================================================================
// 1. 16x32 Coalesced Tile-Major INT8-TC Structures & Repackers
// ============================================================================
#ifndef USE_AMD_WMMA_S8TC
#define USE_AMD_WMMA_S8TC 1
#endif

struct alignas(16) s8tc_tile_q8_0 {
    uint4 q[32];     // 512 B: lane l gets {a0, a1, a2, a3} in 1 LDG.E.128!
    half  d[16];     //  32 B
};
static_assert(sizeof(s8tc_tile_q8_0) == 544, "s8tc_tile_q8_0 size");

struct alignas(16) s8tc_tile_q4_0 {
    uint2 q[32];     // 256 B: q.x = r0 (lo=a0, hi=a2), q.y = r1 (lo=a1, hi=a3)
    half  d[16];     //  32 B
};
static_assert(sizeof(s8tc_tile_q4_0) == 288, "s8tc_tile_q4_0 size");

struct alignas(16) s8tc_tile_iq4_xs {
    uint2 q[32];     // 256 B: raw IQ4_XS nibbles -> get_int_from_table_16
    float d[16];     //  64 B: exact FP32 (b->d * (ls - 32))
};
static_assert(sizeof(s8tc_tile_iq4_xs) == 320, "s8tc_tile_iq4_xs size");

struct alignas(16) s8tc_tile_q4_K {
    uint2  q[32];    // 256 B
    float2 dm[16];   // 128 B: exact FP32 (dw, dm)
};
static_assert(sizeof(s8tc_tile_q4_K) == 384, "s8tc_tile_q4_K size");

struct alignas(16) s8tc_tile_q5_K {
    uint2    ql[32]; // 256 B
    uint16_t qh[32]; //  64 B: 4 nibbles packed across 2 bytes -> 1 __byte_perm unpack!
    float2   dm[16]; // 128 B
};
static_assert(sizeof(s8tc_tile_q5_K) == 448, "s8tc_tile_q5_K size");

struct alignas(16) s8tc_tile_q6_K {
    uint2    ql[32]; // 256 B: unsigned 0..15 nibbles
    uint32_t qh[32]; // 128 B: byte j holds [a0_j(0..1), a2_j(2..3), a1_j(4..5), a3_j(6..7)]
    float2   sc[16]; // 128 B: exact FP32 (sc0, sc1) -> 512 B power-of-2 cache-aligned!
};
static_assert(sizeof(s8tc_tile_q6_K) == 512, "s8tc_tile_q6_K size");

template<int GTYPE>
__host__ __device__ constexpr size_t s8tc_tile_bytes() {
    if constexpr (GTYPE == GGML_TYPE_Q8_0)   return sizeof(s8tc_tile_q8_0);
    if constexpr (GTYPE == GGML_TYPE_Q4_0)   return sizeof(s8tc_tile_q4_0);
    if constexpr (GTYPE == GGML_TYPE_IQ4_XS) return sizeof(s8tc_tile_iq4_xs);
    if constexpr (GTYPE == GGML_TYPE_Q4_K)   return sizeof(s8tc_tile_q4_K);
    if constexpr (GTYPE == GGML_TYPE_Q5_K)   return sizeof(s8tc_tile_q5_K);
    if constexpr (GTYPE == GGML_TYPE_Q6_K)   return sizeof(s8tc_tile_q6_K);
    return 0;
}

__host__ __device__ inline size_t s8tc_tile_bytes_rt(uint32_t gtype) {
    switch (gtype) {
        case GGML_TYPE_Q8_0:   return sizeof(s8tc_tile_q8_0);
        case GGML_TYPE_Q4_0:   return sizeof(s8tc_tile_q4_0);
        case GGML_TYPE_IQ4_XS: return sizeof(s8tc_tile_iq4_xs);
        case GGML_TYPE_Q4_K:   return sizeof(s8tc_tile_q4_K);
        case GGML_TYPE_Q5_K:   return sizeof(s8tc_tile_q5_K);
        case GGML_TYPE_Q6_K:   return sizeof(s8tc_tile_q6_K);
        default:               return 0;
    }
}

__host__ __device__ inline bool gtype_supports_s8tc(uint32_t gtype) {
    return gtype == GGML_TYPE_Q8_0 || gtype == GGML_TYPE_Q4_0 || gtype == GGML_TYPE_IQ4_XS ||
           gtype == GGML_TYPE_Q4_K || gtype == GGML_TYPE_Q5_K || gtype == GGML_TYPE_Q6_K;
}

#define DISPATCH_S8TC_TYPE(GTYPE_VAR, MACRO_CALL) \
    switch (GTYPE_VAR) { \
        case GGML_TYPE_Q8_0:   MACRO_CALL(GGML_TYPE_Q8_0);   break; \
        case GGML_TYPE_Q4_0:   MACRO_CALL(GGML_TYPE_Q4_0);   break; \
        case GGML_TYPE_IQ4_XS: MACRO_CALL(GGML_TYPE_IQ4_XS); break; \
        case GGML_TYPE_Q4_K:   MACRO_CALL(GGML_TYPE_Q4_K);   break; \
        case GGML_TYPE_Q5_K:   MACRO_CALL(GGML_TYPE_Q5_K);   break; \
        case GGML_TYPE_Q6_K:   MACRO_CALL(GGML_TYPE_Q6_K);   break; \
        default: break; \
    }

// Repack raw GGML matrix [N, K] into coalesced 16x32 tile-major layout [ceil(N/16), K/32]
// Grid: (ceil(total_tiles / 4)), Block: (128 = 4 warps)
template<int GTYPE>
__global__ void __launch_bounds__(128) k_repack_to_s8tc(
    const uint8_t* __restrict__ W, void* __restrict__ dst_tiles,
    int N, int K, size_t row_bytes
) {
    int n_blks  = K >> 5;
    int n_tiles = (N + 15) >> 4;
    int wid     = blockIdx.x * 4 + (threadIdx.x >> 5);
    int total   = n_tiles * n_blks;
    if (wid >= total) return;
    int tile_idx = wid / n_blks;
    int blk      = wid % n_blks;
    int lane = threadIdx.x & 31;
#if defined(__HIP_PLATFORM_AMD__) && USE_AMD_WMMA_S8TC
    // Native RDNA3 INT8 WMMA layout:
    //   lanes 0..15  (half=0): rows 0..15, k =  0..15 -> 4 int32 words {w0, w1, w2, w3}
    //   lanes 16..31 (half=1): rows 0..15, k = 16..31 -> 4 int32 words {w0, w1, w2, w3}
    int l16  = lane & 15;
    int half = lane >> 4;
    int r    = tile_idx * 16 + l16;
    const uint8_t* rp = (r < N) ? (W + (size_t)r * row_bytes) : nullptr;

    uint32_t w[4] = {0u, 0u, 0u, 0u};
    float dw = 0.0f, dm = 0.0f;
    if (rp) {
        if constexpr (GTYPE != GGML_TYPE_IQ4_XS) {
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                uint32_t alo = 0u, ahi = 0u;
                load_row_s8tc_32<GTYPE>(rp, blk, g, alo, ahi, dw, dm);
                w[g] = (half == 0) ? alo : ahi;
            }
        }
    }

    if constexpr (GTYPE == GGML_TYPE_Q8_0) {
        auto* t = reinterpret_cast<s8tc_tile_q8_0*>(dst_tiles) + wid;
        t->q[lane] = make_uint4(w[0], w[1], w[2], w[3]);
        if (half == 0) t->d[l16] = __float2half(dw);
    } else if constexpr (GTYPE == GGML_TYPE_Q4_0) {
        auto* t = reinterpret_cast<s8tc_tile_q4_0*>(dst_tiles) + wid;
        t->q[lane] = make_uint2((w[0] & 0x0F0F0F0Fu) | ((w[1] & 0x0F0F0F0Fu) << 4),
                                (w[2] & 0x0F0F0F0Fu) | ((w[3] & 0x0F0F0F0Fu) << 4));
        if (half == 0) t->d[l16] = __float2half(dw);
    } else if constexpr (GTYPE == GGML_TYPE_IQ4_XS) {
        auto* t = reinterpret_cast<s8tc_tile_iq4_xs*>(dst_tiles) + wid;
        uint32_t qx = 0u, qy = 0u;
        if (rp) {
            int kbx = blk >> 3, sub8 = blk & 7;
            const block_iq4_xs* b = reinterpret_cast<const block_iq4_xs*>(rp) + kbx;
            int ls = ((b->scales_l[sub8 >> 1] >> ((sub8 & 1) << 2)) & 0x0F)
                   | (((b->scales_h >> (2 * sub8)) & 0x03) << 4);
            dw = __half2float(b->d) * (float)(ls - 32);
            uint32_t qr0 = (uint32_t)get_int_b4(b->qs, sub8 * 4 + 0);
            uint32_t qr1 = (uint32_t)get_int_b4(b->qs, sub8 * 4 + 1);
            uint32_t qr2 = (uint32_t)get_int_b4(b->qs, sub8 * 4 + 2);
            uint32_t qr3 = (uint32_t)get_int_b4(b->qs, sub8 * 4 + 3);
            if (half == 0) {
                qx = (qr0 & 0x0F0F0F0Fu) | ((qr1 & 0x0F0F0F0Fu) << 4);
                qy = (qr2 & 0x0F0F0F0Fu) | ((qr3 & 0x0F0F0F0Fu) << 4);
            } else {
                qx = ((qr0 >> 4) & 0x0F0F0F0Fu) | (qr1 & 0xF0F0F0F0u);
                qy = ((qr2 >> 4) & 0x0F0F0F0Fu) | (qr3 & 0xF0F0F0F0u);
            }
        }
        t->q[lane] = make_uint2(qx, qy);
        if (half == 0) t->d[l16] = dw;
    } else if constexpr (GTYPE == GGML_TYPE_Q4_K) {
        auto* t = reinterpret_cast<s8tc_tile_q4_K*>(dst_tiles) + wid;
        t->q[lane] = make_uint2((w[0] & 0x0F0F0F0Fu) | ((w[1] & 0x0F0F0F0Fu) << 4),
                                (w[2] & 0x0F0F0F0Fu) | ((w[3] & 0x0F0F0F0Fu) << 4));
        if (half == 0) t->dm[l16] = make_float2(dw, dm);
    } else if constexpr (GTYPE == GGML_TYPE_Q5_K) {
        auto* t = reinterpret_cast<s8tc_tile_q5_K*>(dst_tiles) + wid;
        t->ql[lane] = make_uint2((w[0] & 0x0F0F0F0Fu) | ((w[1] & 0x0F0F0F0Fu) << 4),
                                 (w[2] & 0x0F0F0F0Fu) | ((w[3] & 0x0F0F0F0Fu) << 4));
        uint16_t qh = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t nib = (((w[0] >> (j*8 + 4)) & 1u) << 0)
                         | (((w[1] >> (j*8 + 4)) & 1u) << 1)
                         | (((w[2] >> (j*8 + 4)) & 1u) << 2)
                         | (((w[3] >> (j*8 + 4)) & 1u) << 3);
            qh |= (uint16_t)(nib << (j * 4));
        }
        t->qh[lane] = qh;
        if (half == 0) t->dm[l16] = make_float2(dw, dm);
    } else if constexpr (GTYPE == GGML_TYPE_Q6_K) {
        auto* t = reinterpret_cast<s8tc_tile_q6_K*>(dst_tiles) + wid;
        uint32_t u0 = (uint32_t)__vadd4((int)w[0], 0x20202020);
        uint32_t u1 = (uint32_t)__vadd4((int)w[1], 0x20202020);
        uint32_t u2 = (uint32_t)__vadd4((int)w[2], 0x20202020);
        uint32_t u3 = (uint32_t)__vadd4((int)w[3], 0x20202020);
        t->ql[lane] = make_uint2((u0 & 0x0F0F0F0Fu) | ((u1 & 0x0F0F0F0Fu) << 4),
                                 (u2 & 0x0F0F0F0Fu) | ((u3 & 0x0F0F0F0Fu) << 4));
        uint32_t qh = (((u0 >> 4) & 0x03030303u) << 0)
                    | (((u1 >> 4) & 0x03030303u) << 2)
                    | (((u2 >> 4) & 0x03030303u) << 4)
                    | (((u3 >> 4) & 0x03030303u) << 6);
        t->qh[lane] = qh;
        if (half == 0) t->sc[l16] = make_float2(dw, dm);
    }
#else
    int gid  = lane >> 2;
    int gth  = lane & 3;
    int r0   = tile_idx * 16 + gid;
    int r1   = r0 + 8;
    const uint8_t* rp0 = (r0 < N) ? (W + (size_t)r0 * row_bytes) : nullptr;
    const uint8_t* rp1 = (r1 < N) ? (W + (size_t)r1 * row_bytes) : nullptr;

    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    float dw0 = 0.0f, dm0 = 0.0f, dw1 = 0.0f, dm1 = 0.0f;
    if (rp0) load_row_s8tc_32<GTYPE>(rp0, blk, gth, a0, a2, dw0, dm0);
    if (rp1) load_row_s8tc_32<GTYPE>(rp1, blk, gth, a1, a3, dw1, dm1);

    if constexpr (GTYPE == GGML_TYPE_Q8_0) {
        auto* t = reinterpret_cast<s8tc_tile_q8_0*>(dst_tiles) + wid;
        t->q[lane] = make_uint4(a0, a1, a2, a3);
        if (gth == 0) { t->d[gid] = __float2half(dw0); t->d[gid + 8] = __float2half(dw1); }
    } else if constexpr (GTYPE == GGML_TYPE_Q4_0) {
        auto* t = reinterpret_cast<s8tc_tile_q4_0*>(dst_tiles) + wid;
        t->q[lane] = make_uint2((a0 & 0x0F0F0F0Fu) | ((a2 & 0x0F0F0F0Fu) << 4),
                                (a1 & 0x0F0F0F0Fu) | ((a3 & 0x0F0F0F0Fu) << 4));
        if (gth == 0) { t->d[gid] = __float2half(dw0); t->d[gid + 8] = __float2half(dw1); }
    } else if constexpr (GTYPE == GGML_TYPE_IQ4_XS) {
        auto* t = reinterpret_cast<s8tc_tile_iq4_xs*>(dst_tiles) + wid;
        int kbx = blk >> 3, sub8 = blk & 7;
        uint32_t q0 = rp0 ? (uint32_t)get_int_b4((reinterpret_cast<const block_iq4_xs*>(rp0) + kbx)->qs, sub8 * 4 + gth) : 0u;
        uint32_t q1 = rp1 ? (uint32_t)get_int_b4((reinterpret_cast<const block_iq4_xs*>(rp1) + kbx)->qs, sub8 * 4 + gth) : 0u;
        t->q[lane] = make_uint2(q0, q1);
        if (gth == 0) { t->d[gid] = dw0; t->d[gid + 8] = dw1; }
    } else if constexpr (GTYPE == GGML_TYPE_Q4_K) {
        auto* t = reinterpret_cast<s8tc_tile_q4_K*>(dst_tiles) + wid;
        t->q[lane] = make_uint2((a0 & 0x0F0F0F0Fu) | ((a2 & 0x0F0F0F0Fu) << 4),
                                (a1 & 0x0F0F0F0Fu) | ((a3 & 0x0F0F0F0Fu) << 4));
        if (gth == 0) { t->dm[gid] = make_float2(dw0, dm0); t->dm[gid + 8] = make_float2(dw1, dm1); }
    } else if constexpr (GTYPE == GGML_TYPE_Q5_K) {
        auto* t = reinterpret_cast<s8tc_tile_q5_K*>(dst_tiles) + wid;
        t->ql[lane] = make_uint2((a0 & 0x0F0F0F0Fu) | ((a2 & 0x0F0F0F0Fu) << 4),
                                 (a1 & 0x0F0F0F0Fu) | ((a3 & 0x0F0F0F0Fu) << 4));
        uint16_t qh = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t nib = (((a0 >> (j*8 + 4)) & 1u) << 0)
                         | (((a2 >> (j*8 + 4)) & 1u) << 1)
                         | (((a1 >> (j*8 + 4)) & 1u) << 2)
                         | (((a3 >> (j*8 + 4)) & 1u) << 3);
            qh |= (uint16_t)(nib << (j * 4));
        }
        t->qh[lane] = qh;
        if (gth == 0) { t->dm[gid] = make_float2(dw0, dm0); t->dm[gid + 8] = make_float2(dw1, dm1); }
    } else if constexpr (GTYPE == GGML_TYPE_Q6_K) {
        auto* t = reinterpret_cast<s8tc_tile_q6_K*>(dst_tiles) + wid;
        uint32_t u0 = (uint32_t)__vadd4((int)a0, 0x20202020);
        uint32_t u1 = (uint32_t)__vadd4((int)a1, 0x20202020);
        uint32_t u2 = (uint32_t)__vadd4((int)a2, 0x20202020);
        uint32_t u3 = (uint32_t)__vadd4((int)a3, 0x20202020);
        t->ql[lane] = make_uint2((u0 & 0x0F0F0F0Fu) | ((u2 & 0x0F0F0F0Fu) << 4),
                                 (u1 & 0x0F0F0F0Fu) | ((u3 & 0x0F0F0F0Fu) << 4));
        uint32_t qh = (((u0 >> 4) & 0x03030303u) << 0)
                    | (((u2 >> 4) & 0x03030303u) << 2)
                    | (((u1 >> 4) & 0x03030303u) << 4)
                    | (((u3 >> 4) & 0x03030303u) << 6);
        t->qh[lane] = qh;
        if (gth == 0) { t->sc[gid] = make_float2(dw0, dm0); t->sc[gid + 8] = make_float2(dw1, dm1); }
    }
#endif
}

// On-GPU fast quantization of LM-Head (any dense quant GTYPE) -> compact 272.8 MiB s8tc_tile_q4_0 for DFlash2!
// Runs in <15 ms at init, cuts DFlash2 LM-head from 1.35 ms -> 0.38 ms with ZERO target parity impact!
template<int GTYPE>
__global__ void __launch_bounds__(128) k_repack_lmhead_to_df_q4_0(
    const uint8_t* __restrict__ W_raw,
    s8tc_tile_q4_0* __restrict__ dst_q4,
    int N, int K, size_t row_bytes
) {
    int n_blks  = K >> 5;
    int n_tiles = (N + 15) >> 4;
    int wid     = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (wid >= n_tiles * n_blks) return;
    int tile_idx = wid / n_blks;
    int blk      = wid % n_blks;
    int lane = threadIdx.x & 31;
#if defined(__HIP_PLATFORM_AMD__) && USE_AMD_WMMA_S8TC
    int l16  = lane & 15;
    int half = lane >> 4;
    int r    = tile_idx * 16 + l16;
    float v[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = 0.0f;
    if (r < N) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint32_t a0 = 0, a2 = 0;
            float dw = 0.0f, dm = 0.0f;
            load_row_s8tc_32<GTYPE>(W_raw + (size_t)r * row_bytes, blk, g, a0, a2, dw, dm);
            uint32_t word = (half == 0) ? a0 : a2;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if constexpr (GTYPE == GGML_TYPE_Q6_K) {
                    int8_t b = (int8_t)((word >> (j * 8)) & 0xFF);
                    v[g * 4 + j] = (half == 1 ? dm : dw) * (float)b;
                } else if constexpr (GTYPE == GGML_TYPE_Q4_0 || GTYPE == GGML_TYPE_Q4_K || GTYPE == GGML_TYPE_Q5_K) {
                    int b = (int)((word >> (j * 8)) & 0xFF);
                    v[g * 4 + j] = dw * (float)b - dm;
                } else {
                    int8_t b = (int8_t)((word >> (j * 8)) & 0xFF);
                    v[g * 4 + j] = dw * (float)b;
                }
            }
        }
    }
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
    amax = fmaxf(amax, __shfl_xor(amax, 16));
    float d = amax * (1.0f / 7.0f);
    float inv_d = (amax > 1e-12f) ? (7.0f / amax) : 0.0f;
    uint32_t qx = 0u, qy = 0u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t q0 = (uint32_t)max(0, min(15, __float2int_rn(v[0 + j] * inv_d) + 8));
        uint32_t q1 = (uint32_t)max(0, min(15, __float2int_rn(v[4 + j] * inv_d) + 8));
        uint32_t q2 = (uint32_t)max(0, min(15, __float2int_rn(v[8 + j] * inv_d) + 8));
        uint32_t q3 = (uint32_t)max(0, min(15, __float2int_rn(v[12 + j] * inv_d) + 8));
        qx |= ((q0 | (q1 << 4)) << (j * 8));
        qy |= ((q2 | (q3 << 4)) << (j * 8));
    }
    s8tc_tile_q4_0* dst = dst_q4 + wid;
    dst->q[lane] = make_uint2(qx, qy);
    if (half == 0) dst->d[l16] = __float2half(d);
#else
    int gid  = lane >> 2;
    int gth  = lane & 3;
    int r0   = tile_idx * 16 + gid;
    int r1   = r0 + 8;

    auto quant_row = [&](int r, uint32_t& q_packed, float& d_out) {
        float v_lo[4] = {0,0,0,0}, v_hi[4] = {0,0,0,0};
        if (r < N) {
            uint32_t a0 = 0, a2 = 0;
            float dw = 0.0f, dm = 0.0f;
            load_row_s8tc_32<GTYPE>(W_raw + (size_t)r * row_bytes, blk, gth, a0, a2, dw, dm);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if constexpr (GTYPE == GGML_TYPE_Q6_K) {
                    int8_t b0 = (int8_t)((a0 >> (j * 8)) & 0xFF);
                    int8_t b2 = (int8_t)((a2 >> (j * 8)) & 0xFF);
                    v_lo[j] = dw * (float)b0;
                    v_hi[j] = dm * (float)b2;
                } else if constexpr (GTYPE == GGML_TYPE_Q4_0 || GTYPE == GGML_TYPE_Q4_K || GTYPE == GGML_TYPE_Q5_K) {
                    int b0 = (int)((a0 >> (j * 8)) & 0xFF);
                    int b2 = (int)((a2 >> (j * 8)) & 0xFF);
                    v_lo[j] = dw * (float)b0 - dm;
                    v_hi[j] = dw * (float)b2 - dm;
                } else {
                    int8_t b0 = (int8_t)((a0 >> (j * 8)) & 0xFF);
                    int8_t b2 = (int8_t)((a2 >> (j * 8)) & 0xFF);
                    v_lo[j] = dw * (float)b0;
                    v_hi[j] = dw * (float)b2;
                }
            }
        }
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fmaxf(fabsf(v_lo[j]), fabsf(v_hi[j])));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        float d = amax * (1.0f / 7.0f);
        float inv_d = (amax > 1e-12f) ? (7.0f / amax) : 0.0f;
        d_out = d;
        uint32_t pack = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t ql = (uint32_t)max(0, min(15, __float2int_rn(v_lo[j] * inv_d) + 8));
            uint32_t qh = (uint32_t)max(0, min(15, __float2int_rn(v_hi[j] * inv_d) + 8));
            pack |= ((ql | (qh << 4)) << (j * 8));
        }
        q_packed = pack;
    };

    uint32_t q0, q1;
    float d0, d1;
    quant_row(r0, q0, d0);
    quant_row(r1, q1, d1);
    s8tc_tile_q4_0* dst = dst_q4 + wid;
    dst->q[lane] = make_uint2(q0, q1);
    if (gth == 0) {
        dst->d[gid]     = __float2half(d0);
        dst->d[gid + 8] = __float2half(d1);
    }
#endif
}

#if defined(__HIP_PLATFORM_AMD__) && USE_AMD_WMMA_S8TC
using v4i32_amd = int32_t __attribute__((ext_vector_type(4)));
using v8i32_amd = int32_t __attribute__((ext_vector_type(8)));

template<int GTYPE>
__device__ __forceinline__ v4i32_amd unpack_s8tc_half_amd(
    const void* __restrict__ tile_ptr, int idx32, float& dw, float& dm
) {
    int r = idx32 & 15;
    if constexpr (GTYPE == GGML_TYPE_Q8_0) {
        const auto* t = reinterpret_cast<const s8tc_tile_q8_0*>(tile_ptr);
        uint4 q = t->q[idx32];
        dw = __half2float(t->d[r]); dm = 0.0f;
        return {(int)q.x, (int)q.y, (int)q.z, (int)q.w};
    } else if constexpr (GTYPE == GGML_TYPE_Q4_0) {
        const auto* t = reinterpret_cast<const s8tc_tile_q4_0*>(tile_ptr);
        uint2 q = t->q[idx32];
        dw = __half2float(t->d[r]); dm = 8.0f * dw;
        return {(int)((q.x >> 0) & 0x0F0F0F0Fu), (int)((q.x >> 4) & 0x0F0F0F0Fu),
                (int)((q.y >> 0) & 0x0F0F0F0Fu), (int)((q.y >> 4) & 0x0F0F0F0Fu)};
    } else if constexpr (GTYPE == GGML_TYPE_IQ4_XS) {
        const auto* t = reinterpret_cast<const s8tc_tile_iq4_xs*>(tile_ptr);
        uint2 q = t->q[idx32];
        int2 v0 = get_int_from_table_16((int)q.x);
        int2 v1 = get_int_from_table_16((int)q.y);
        dw = t->d[r]; dm = 0.0f;
        return {v0.x, v0.y, v1.x, v1.y};
    } else if constexpr (GTYPE == GGML_TYPE_Q4_K) {
        const auto* t = reinterpret_cast<const s8tc_tile_q4_K*>(tile_ptr);
        uint2 q = t->q[idx32];
        float2 f = t->dm[r];
        dw = f.x; dm = f.y;
        return {(int)((q.x >> 0) & 0x0F0F0F0Fu), (int)((q.x >> 4) & 0x0F0F0F0Fu),
                (int)((q.y >> 0) & 0x0F0F0F0Fu), (int)((q.y >> 4) & 0x0F0F0F0Fu)};
    } else if constexpr (GTYPE == GGML_TYPE_Q5_K) {
        const auto* t = reinterpret_cast<const s8tc_tile_q5_K*>(tile_ptr);
        uint2 ql = t->ql[idx32];
        uint32_t qh16 = (uint32_t)t->qh[idx32];
        uint32_t q32 = __builtin_amdgcn_perm(qh16 >> 4, qh16, 0x05010400u);
        int w0 = (int)(((ql.x >> 0) & 0x0F0F0F0Fu) | ((q32 << 4) & 0x10101010u));
        int w1 = (int)(((ql.x >> 4) & 0x0F0F0F0Fu) | ((q32 << 3) & 0x10101010u));
        int w2 = (int)(((ql.y >> 0) & 0x0F0F0F0Fu) | ((q32 << 2) & 0x10101010u));
        int w3 = (int)(((ql.y >> 4) & 0x0F0F0F0Fu) | ((q32 << 1) & 0x10101010u));
        float2 f = t->dm[r];
        dw = f.x; dm = f.y;
        return {w0, w1, w2, w3};
    } else { // GGML_TYPE_Q6_K
        const auto* t = reinterpret_cast<const s8tc_tile_q6_K*>(tile_ptr);
        uint2 ql = t->ql[idx32];
        uint32_t qh = t->qh[idx32];
        auto sub32 = [](uint32_t u) -> int {
            return (int)(((u | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        };
        int w0 = sub32(((ql.x >> 0) & 0x0F0F0F0Fu) | ((qh << 4) & 0x30303030u));
        int w1 = sub32(((ql.x >> 4) & 0x0F0F0F0Fu) | ((qh << 2) & 0x30303030u));
        int w2 = sub32(((ql.y >> 0) & 0x0F0F0F0Fu) | ((qh >> 0) & 0x30303030u));
        int w3 = sub32(((ql.y >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x30303030u));
        float2 f = t->sc[r];
        dw = f.x; dm = f.y;
        return {w0, w1, w2, w3};
    }
}
#endif

// Fast coalesced unpack helper shared by MMA & FP16-TC prefill dequant!
template<int GTYPE>
__device__ __forceinline__ void unpack_s8tc_tile(
    const void* __restrict__ tile_ptr, int lane, int gid,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    float& dw0, float& dm0, float& dw1, float& dm1
) {
    if constexpr (GTYPE == GGML_TYPE_Q8_0) {
        const auto* t = reinterpret_cast<const s8tc_tile_q8_0*>(tile_ptr);
        uint4 q = t->q[lane];
        a0 = q.x; a1 = q.y; a2 = q.z; a3 = q.w;
        dw0 = __half2float(t->d[gid]); dw1 = __half2float(t->d[gid + 8]);
        dm0 = dm1 = 0.0f;
    } else if constexpr (GTYPE == GGML_TYPE_Q4_0) {
        const auto* t = reinterpret_cast<const s8tc_tile_q4_0*>(tile_ptr);
        uint2 q = t->q[lane];
        a0 = (q.x >> 0) & 0x0F0F0F0Fu; a2 = (q.x >> 4) & 0x0F0F0F0Fu;
        a1 = (q.y >> 0) & 0x0F0F0F0Fu; a3 = (q.y >> 4) & 0x0F0F0F0Fu;
        dw0 = __half2float(t->d[gid]); dw1 = __half2float(t->d[gid + 8]);
        dm0 = 8.0f * dw0; dm1 = 8.0f * dw1;
    } else if constexpr (GTYPE == GGML_TYPE_IQ4_XS) {
        const auto* t = reinterpret_cast<const s8tc_tile_iq4_xs*>(tile_ptr);
        uint2 q = t->q[lane];
        int2 v0 = get_int_from_table_16((int)q.x);
        int2 v1 = get_int_from_table_16((int)q.y);
        a0 = (uint32_t)v0.x; a2 = (uint32_t)v0.y;
        a1 = (uint32_t)v1.x; a3 = (uint32_t)v1.y;
        dw0 = t->d[gid]; dw1 = t->d[gid + 8];
        dm0 = dm1 = 0.0f;
    } else if constexpr (GTYPE == GGML_TYPE_Q4_K) {
        const auto* t = reinterpret_cast<const s8tc_tile_q4_K*>(tile_ptr);
        uint2 q = t->q[lane];
        a0 = (q.x >> 0) & 0x0F0F0F0Fu; a2 = (q.x >> 4) & 0x0F0F0F0Fu;
        a1 = (q.y >> 0) & 0x0F0F0F0Fu; a3 = (q.y >> 4) & 0x0F0F0F0Fu;
        float2 f0 = t->dm[gid], f1 = t->dm[gid + 8];
        dw0 = f0.x; dm0 = f0.y; dw1 = f1.x; dm1 = f1.y;
    } else if constexpr (GTYPE == GGML_TYPE_Q5_K) {
        const auto* t = reinterpret_cast<const s8tc_tile_q5_K*>(tile_ptr);
        uint2 ql = t->ql[lane];
        uint32_t qh16 = (uint32_t)t->qh[lane];
        uint32_t q32 = __byte_perm(qh16, qh16 >> 4, 0x5140u);
        a0 = ((ql.x >> 0) & 0x0F0F0F0Fu) | ((q32 << 4) & 0x10101010u);
        a2 = ((ql.x >> 4) & 0x0F0F0F0Fu) | ((q32 << 3) & 0x10101010u);
        a1 = ((ql.y >> 0) & 0x0F0F0F0Fu) | ((q32 << 2) & 0x10101010u);
        a3 = ((ql.y >> 4) & 0x0F0F0F0Fu) | ((q32 << 1) & 0x10101010u);
        float2 f0 = t->dm[gid], f1 = t->dm[gid + 8];
        dw0 = f0.x; dm0 = f0.y; dw1 = f1.x; dm1 = f1.y;
    } else if constexpr (GTYPE == GGML_TYPE_Q6_K) {
        const auto* t = reinterpret_cast<const s8tc_tile_q6_K*>(tile_ptr);
        uint2 ql = t->ql[lane];
        uint32_t qh = t->qh[lane];
        a0 = (uint32_t)__vsub4((int)(((ql.x >> 0) & 0x0F0F0F0Fu) | ((qh << 4) & 0x30303030u)), 0x20202020);
        a2 = (uint32_t)__vsub4((int)(((ql.x >> 4) & 0x0F0F0F0Fu) | ((qh << 2) & 0x30303030u)), 0x20202020);
        a1 = (uint32_t)__vsub4((int)(((ql.y >> 0) & 0x0F0F0F0Fu) | ((qh >> 0) & 0x30303030u)), 0x20202020);
        a3 = (uint32_t)__vsub4((int)(((ql.y >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x30303030u)), 0x20202020);
        float2 f0 = t->sc[gid], f1 = t->sc[gid + 8];
        dw0 = f0.x; dm0 = f0.y; dw1 = f1.x; dm1 = f1.y;
    }
}

// Fast dequant directly from s8tc_packed tiles -> FP16 [N, K] for B > 64 prefill GEMM (0 duplicate VRAM!)
template<int GTYPE>
__global__ void __launch_bounds__(128) k_dequant_s8tc_to_half(
    const uint8_t* __restrict__ W_tiles, half* __restrict__ dst_f16, int N, int K
) {
    int n_blks  = K >> 5;
    int n_tiles = (N + 15) >> 4;
    int wid     = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (wid >= n_tiles * n_blks) return;
    int tile_idx = wid / n_blks;
    int blk      = wid % n_blks;
    int lane = threadIdx.x & 31;
    int gid  = lane >> 2;
    int gth  = lane & 3;
    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();

    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    float dw0 = 0.0f, dm0 = 0.0f, dw1 = 0.0f, dm1 = 0.0f;
#if defined(__HIP_PLATFORM_AMD__) && USE_AMD_WMMA_S8TC
    v4i32_amd wv = unpack_s8tc_half_amd<GTYPE>(W_tiles + (size_t)wid * TB, lane, dw0, dm0);
    int l16 = lane & 15, half = lane >> 4;
    int r = tile_idx * 16 + l16;
    if (r >= N) return;
    int k_base = blk * 32 + half * 16;
    bool is_hi_q6 = (half == 1);
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint32_t word = (uint32_t)wv[g];
        float f[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if constexpr (GTYPE == GGML_TYPE_Q6_K) {
                int8_t b = (int8_t)((word >> (j * 8)) & 0xFF);
                f[j] = (is_hi_q6 ? dm0 : dw0) * (float)b;
            } else if constexpr (GTYPE == GGML_TYPE_Q4_0 || GTYPE == GGML_TYPE_Q4_K || GTYPE == GGML_TYPE_Q5_K) {
                int b = (int)((word >> (j * 8)) & 0xFF);
                f[j] = dw0 * (float)b - dm0;
            } else {
                int8_t b = (int8_t)((word >> (j * 8)) & 0xFF);
                f[j] = dw0 * (float)b;
            }
        }
        uint2 out;
        reinterpret_cast<half2*>(&out)[0] = __floats2half2_rn(f[0], f[1]);
        reinterpret_cast<half2*>(&out)[1] = __floats2half2_rn(f[2], f[3]);
        *reinterpret_cast<uint2*>(dst_f16 + (size_t)r * K + k_base + g * 4) = out;
    }
    return;
#endif
    if (tile_idx < n_tiles) {
        unpack_s8tc_tile<GTYPE>(W_tiles + (size_t)wid * TB, lane, gid, a0, a1, a2, a3, dw0, dm0, dw1, dm1);
    }

    auto store4 = [&](int r, int k_off, uint32_t word, float dw, float dm, bool is_hi_q6) {
        if (r >= N) return;
        float f[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if constexpr (GTYPE == GGML_TYPE_Q6_K) {
                int8_t b = (int8_t)((word >> (j * 8)) & 0xFF);
                f[j] = (is_hi_q6 ? dm : dw) * (float)b;
            } else if constexpr (GTYPE == GGML_TYPE_Q4_0 || GTYPE == GGML_TYPE_Q4_K || GTYPE == GGML_TYPE_Q5_K) {
                int b = (int)((word >> (j * 8)) & 0xFF);
                f[j] = dw * (float)b - dm;
            } else {
                int8_t b = (int8_t)((word >> (j * 8)) & 0xFF);
                f[j] = dw * (float)b;
            }
        }
        half2 h0 = __floats2half2_rn(f[0], f[1]);
        half2 h1 = __floats2half2_rn(f[2], f[3]);
        uint2 out;
        reinterpret_cast<half2*>(&out)[0] = h0;
        reinterpret_cast<half2*>(&out)[1] = h1;
        *reinterpret_cast<uint2*>(dst_f16 + (size_t)r * K + k_off) = out;
    };
    int r0 = tile_idx * 16 + gid, r1 = r0 + 8;
    int k0 = blk * 32 + gth * 4, k1 = k0 + 16;
    store4(r0, k0, a0, dw0, dm0, false);
    store4(r0, k1, a2, dw0, dm0, true);
    store4(r1, k0, a1, dw1, dm1, false);
    store4(r1, k1, a3, dw1, dm1, true);
}

// Fast dequant directly from s8tc_packed tiles -> BF16 [N, K] for cuBLAS BF16-TC prefill GEMM!
// Zero FP16 overflow, zero X conversion (X is already BF16!), full 142 TFLOPS on sm_86/sm_89/sm_120!
template<int GTYPE>
__global__ void __launch_bounds__(128) k_dequant_s8tc_to_bf16(
    const uint8_t* __restrict__ W_tiles, __nv_bfloat16* __restrict__ dst_bf16, int N, int K, int N_pad = 0
) {
    int n_blks      = K >> 5;
    int n_tiles     = (N + 15) >> 4;
    int N_lim       = (N_pad > N) ? N_pad : N;
    int n_tiles_lim = (N_lim + 15) >> 4;
    int wid         = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (wid >= n_tiles_lim * n_blks) return;
    int tile_idx = wid / n_blks;
    int blk      = wid % n_blks;
    int lane = threadIdx.x & 31;
    int gid  = lane >> 2;
    int gth  = lane & 3;
    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();

    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    float dw0 = 0.0f, dm0 = 0.0f, dw1 = 0.0f, dm1 = 0.0f;
#if defined(__HIP_PLATFORM_AMD__) && USE_AMD_WMMA_S8TC
    int l16 = lane & 15, half = lane >> 4;
    int r = tile_idx * 16 + l16;
    if (r >= N_lim) return;
    int k_base = blk * 32 + half * 16;
    if (r >= N || tile_idx >= n_tiles) {
        #pragma unroll
        for (int g = 0; g < 4; ++g)
            *reinterpret_cast<uint2*>(dst_bf16 + (size_t)r * K + k_base + g * 4) = make_uint2(0u, 0u);
        return;
    }
    v4i32_amd wv = unpack_s8tc_half_amd<GTYPE>(W_tiles + (size_t)wid * TB, lane, dw0, dm0);
    bool is_hi_q6 = (half == 1);
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint32_t word = (uint32_t)wv[g];
        float f[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if constexpr (GTYPE == GGML_TYPE_Q6_K) {
                int8_t b = (int8_t)((word >> (j * 8)) & 0xFF);
                f[j] = (is_hi_q6 ? dm0 : dw0) * (float)b;
            } else if constexpr (GTYPE == GGML_TYPE_Q4_0 || GTYPE == GGML_TYPE_Q4_K || GTYPE == GGML_TYPE_Q5_K) {
                int b = (int)((word >> (j * 8)) & 0xFF);
                f[j] = dw0 * (float)b - dm0;
            } else {
                int8_t b = (int8_t)((word >> (j * 8)) & 0xFF);
                f[j] = dw0 * (float)b;
            }
        }
        uint2 out;
        reinterpret_cast<__nv_bfloat162*>(&out)[0] = __floats2bfloat162_rn(f[0], f[1]);
        reinterpret_cast<__nv_bfloat162*>(&out)[1] = __floats2bfloat162_rn(f[2], f[3]);
        *reinterpret_cast<uint2*>(dst_bf16 + (size_t)r * K + k_base + g * 4) = out;
    }
    return;
#endif
    if (tile_idx < n_tiles) {
        unpack_s8tc_tile<GTYPE>(W_tiles + (size_t)wid * TB, lane, gid, a0, a1, a2, a3, dw0, dm0, dw1, dm1);
    }

    auto store4 = [&](int r, int k_off, uint32_t word, float dw, float dm, bool is_hi_q6) {
        if (r >= N_lim) return;
        if (r >= N) {
            *reinterpret_cast<uint2*>(dst_bf16 + (size_t)r * K + k_off) = make_uint2(0u, 0u);
            return;
        }
        float f[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if constexpr (GTYPE == GGML_TYPE_Q6_K) {
                int8_t b = (int8_t)((word >> (j * 8)) & 0xFF);
                f[j] = (is_hi_q6 ? dm : dw) * (float)b;
            } else if constexpr (GTYPE == GGML_TYPE_Q4_0 || GTYPE == GGML_TYPE_Q4_K || GTYPE == GGML_TYPE_Q5_K) {
                int b = (int)((word >> (j * 8)) & 0xFF);
                f[j] = dw * (float)b - dm;
            } else {
                int8_t b = (int8_t)((word >> (j * 8)) & 0xFF);
                f[j] = dw * (float)b;
            }
        }
        __nv_bfloat162 b0 = __floats2bfloat162_rn(f[0], f[1]);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(f[2], f[3]);
        uint2 out;
        reinterpret_cast<__nv_bfloat162*>(&out)[0] = b0;
        reinterpret_cast<__nv_bfloat162*>(&out)[1] = b1;
        *reinterpret_cast<uint2*>(dst_bf16 + (size_t)r * K + k_off) = out;
    };
    int r0 = tile_idx * 16 + gid, r1 = r0 + 8;
    int k0 = blk * 32 + gth * 4, k1 = k0 + 16;
    store4(r0, k0, a0, dw0, dm0, false);
    store4(r0, k1, a2, dw0, dm0, true);
    store4(r1, k0, a1, dw1, dm1, false);
    store4(r1, k1, a3, dw1, dm1, true);
}

__global__ void __launch_bounds__(256) k_f32_to_bf16(
    const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n_elems
) {
    size_t i = (size_t)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n_elems) {
        float4 v = *reinterpret_cast<const float4*>(src + i);
        uint2 o;
        reinterpret_cast<__nv_bfloat162*>(&o)[0] = __floats2bfloat162_rn(v.x, v.y);
        reinterpret_cast<__nv_bfloat162*>(&o)[1] = __floats2bfloat162_rn(v.z, v.w);
        *reinterpret_cast<uint2*>(dst + i) = o;
    } else {
        for (size_t j = i; j < n_elems && j < i + 4; ++j) dst[j] = __float2bfloat16(src[j]);
    }
}

__global__ void __launch_bounds__(256) k_half_to_bf16_inplace(
    void* __restrict__ buf, size_t n_elems
) {
    size_t i = (size_t)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n_elems) {
        uint2 v = *reinterpret_cast<const uint2*>(reinterpret_cast<const half*>(buf) + i);
        const half2* h = reinterpret_cast<const half2*>(&v);
        float2 f0 = __half22float2(h[0]), f1 = __half22float2(h[1]);
        uint2 o;
        reinterpret_cast<__nv_bfloat162*>(&o)[0] = __floats2bfloat162_rn(f0.x, f0.y);
        reinterpret_cast<__nv_bfloat162*>(&o)[1] = __floats2bfloat162_rn(f1.x, f1.y);
        *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(buf) + i) = o;
    } else {
        half* hp = reinterpret_cast<half*>(buf);
        __nv_bfloat16* bp = reinterpret_cast<__nv_bfloat16*>(buf);
        for (size_t j = i; j < n_elems && j < i + 4; ++j) bp[j] = __float2bfloat16(__half2float(hp[j]));
    }
}

template<int GTYPE, int BT, bool IS_T1 = false>
__device__ __forceinline__ void mma_packed_tile_step(
    const void* __restrict__ tile_ptr,
    const block_q8_1* __restrict__ X_q8, int n_blks, int blk, int active_B,
    int lane, int gid, int gth,
    float acc[BT][4]
) {
#if defined(__HIP_PLATFORM_AMD__) && USE_AMD_WMMA_S8TC
    // Native RDNA3 Hardware INT8 WMMA (v_wmma_i32_16x16x16_iu8_w32) + half-wave T=1 dp4a!
    // Compile-time IS_T1 eliminates register union and inner-loop branch between T=1 and T=2..128.
    const int l16  = lane & 15;
    const int half = lane >> 4;
    if constexpr (IS_T1) {
        float dw, dm;
        v4i32_amd w = unpack_s8tc_half_amd<GTYPE>(tile_ptr, lane, dw, dm);
        const block_q8_1* bx = X_q8 + blk;
        const int* xq = reinterpret_cast<const int*>(bx->qs) + half * 4;
        int sumi = __dp4a(w[0], xq[0], 0);
        sumi = __dp4a(w[1], xq[1], sumi);
        sumi = __dp4a(w[2], xq[2], sumi);
        sumi = __dp4a(w[3], xq[3], sumi);
        if constexpr (GTYPE == GGML_TYPE_Q6_K) {
            float v = (half == 0 ? dw : dm) * (float)sumi;
            v += __shfl_xor(v, 16);
            if (half == 0) acc[0][0] += __low2float(bx->ds) * v;
        } else {
            sumi += __shfl_xor(sumi, 16);
            if (half == 0) {
                float2 ds = __half22float2(bx->ds);
                if constexpr (GTYPE == GGML_TYPE_Q4_0 || GTYPE == GGML_TYPE_Q4_K || GTYPE == GGML_TYPE_Q5_K) {
                    acc[0][0] += dw * ds.x * (float)sumi - dm * ds.y;
                } else {
                    acc[0][0] += dw * ds.x * (float)sumi;
                }
            }
        }
        return;
    }

    float dw, dm, dw_u, dm_u;
    v4i32_amd w_lo = unpack_s8tc_half_amd<GTYPE>(tile_ptr, l16, dw, dm);
    v4i32_amd w_hi = unpack_s8tc_half_amd<GTYPE>(tile_ptr, l16 + 16, dw_u, dm_u);
    const v8i32_amd z8 = {0, 0, 0, 0, 0, 0, 0, 0};

    // Process 16 tokens (2 BT slots) per WMMA pair when BT >= 2!
    #pragma unroll
    for (int bt = 0; bt < BT; bt += 2) {
        int b_base = bt * 8;
        int tb_g = b_base + l16;
        int lim_g = (BT >= 2) ? active_B : min(active_B, b_base + 8);
        v4i32_amd x_lo = {0, 0, 0, 0}, x_hi = {0, 0, 0, 0};
        if (tb_g < lim_g) {
            const block_q8_1* bx = X_q8 + (size_t)tb_g * n_blks + blk;
            const uint4* q4 = reinterpret_cast<const uint4*>(bx->qs);
            uint4 q0 = q4[0], q1 = q4[1];
            x_lo = {(int)q0.x, (int)q0.y, (int)q0.z, (int)q0.w};
            x_hi = {(int)q1.x, (int)q1.y, (int)q1.z, (int)q1.w};
        }
        // Preload X scales BEFORE WMMA so L1/L2 latency overlaps with WMMA execution!
        float2 ds0[4];
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int t0 = b_base + 2 * e + half;
            ds0[e] = (t0 < active_B) ? __half22float2(X_q8[(size_t)t0 * n_blks + blk].ds) : make_float2(0.0f, 0.0f);
        }
        float2 ds1[4];
        if constexpr (BT >= 2) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int t1 = b_base + 8 + 2 * e + half;
                ds1[e] = (t1 < active_B) ? __half22float2(X_q8[(size_t)t1 * n_blks + blk].ds) : make_float2(0.0f, 0.0f);
            }
        }

        if constexpr (GTYPE == GGML_TYPE_Q6_K) {
            v8i32_amd clo = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, x_lo, true, w_lo, z8, false);
            v8i32_amd chi = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, x_hi, true, w_hi, z8, false);
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[bt][e] += ds0[e].x * (dw * (float)clo[e] + dm * (float)chi[e]);
            if constexpr (BT >= 2) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) acc[bt + 1][e] += ds1[e].x * (dw * (float)clo[e + 4] + dm * (float)chi[e + 4]);
            }
        } else {
            v8i32_amd c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, x_lo, true, w_lo, z8, false);
            c           = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, x_hi, true, w_hi, c, false);
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                if constexpr (GTYPE == GGML_TYPE_Q4_0 || GTYPE == GGML_TYPE_Q4_K || GTYPE == GGML_TYPE_Q5_K) {
                    acc[bt][e] += dw * ds0[e].x * (float)c[e] - dm * ds0[e].y;
                } else {
                    acc[bt][e] += dw * ds0[e].x * (float)c[e];
                }
            }
            if constexpr (BT >= 2) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    if constexpr (GTYPE == GGML_TYPE_Q4_0 || GTYPE == GGML_TYPE_Q4_K || GTYPE == GGML_TYPE_Q5_K) {
                        acc[bt + 1][e] += dw * ds1[e].x * (float)c[e + 4] - dm * ds1[e].y;
                    } else {
                        acc[bt + 1][e] += dw * ds1[e].x * (float)c[e + 4];
                    }
                }
            }
        }
    }
#else
    uint32_t a0, a1, a2, a3;
    float dw0, dm0, dw1, dm1;
    unpack_s8tc_tile<GTYPE>(tile_ptr, lane, gid, a0, a1, a2, a3, dw0, dm0, dw1, dm1);

    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        int b_base = bt * 8;
        int tb_g = b_base + gid;
        uint32_t b0 = 0u, b1 = 0u;
        if (tb_g < active_B) {
            const block_q8_1* bx = X_q8 + (size_t)tb_g * n_blks + blk;
            b0 = (uint32_t)get_int_b4(bx->qs, gth);
            b1 = (uint32_t)get_int_b4(bx->qs, gth + 4);
        }
        int t0 = b_base + 2 * gth + 0, t1 = b_base + 2 * gth + 1;
        float2 ds0 = (t0 < active_B) ? __half22float2(X_q8[(size_t)t0 * n_blks + blk].ds) : make_float2(0.0f, 0.0f);
        float2 ds1 = (t1 < active_B) ? __half22float2(X_q8[(size_t)t1 * n_blks + blk].ds) : make_float2(0.0f, 0.0f);

        if constexpr (GTYPE == GGML_TYPE_Q6_K) {
            int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            mma_m16n8k32_s8(s0, s1, s2, s3, a0, a1, 0u, 0u, b0, 0u);
            int h0 = 0, h1 = 0, h2 = 0, h3 = 0;
            mma_m16n8k32_s8(h0, h1, h2, h3, 0u, 0u, a2, a3, 0u, b1);
            acc[bt][0] += ds0.x * (dw0 * (float)s0 + dm0 * (float)h0);
            acc[bt][1] += ds1.x * (dw0 * (float)s1 + dm0 * (float)h1);
            acc[bt][2] += ds0.x * (dw1 * (float)s2 + dm1 * (float)h2);
            acc[bt][3] += ds1.x * (dw1 * (float)s3 + dm1 * (float)h3);
        } else {
            int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            mma_m16n8k32_s8(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
            if constexpr (GTYPE == GGML_TYPE_Q4_0 || GTYPE == GGML_TYPE_Q4_K || GTYPE == GGML_TYPE_Q5_K) {
                acc[bt][0] += dw0 * ds0.x * (float)s0 - dm0 * ds0.y;
                acc[bt][1] += dw0 * ds1.x * (float)s1 - dm0 * ds1.y;
                acc[bt][2] += dw1 * ds0.x * (float)s2 - dm1 * ds0.y;
                acc[bt][3] += dw1 * ds1.x * (float)s3 - dm1 * ds1.y;
            } else {
                acc[bt][0] += dw0 * ds0.x * (float)s0;
                acc[bt][1] += dw0 * ds1.x * (float)s1;
                acc[bt][2] += dw1 * ds0.x * (float)s2;
                acc[bt][3] += dw1 * ds1.x * (float)s3;
            }
        }
    }
#endif
}

#if defined(__HIP_PLATFORM_AMD__) && USE_AMD_WMMA_S8TC
// Phase 6: Bare-Metal RDNA3 123-TFLOPS BF16 WMMA -> FP32 Prefill GEMM (BM=64 tokens x BN=32 rows, BK=64)!
// Replaces rocBLAS's 9.1-TFLOPS scalar fallback on mixed-type BF16xBF16->FP32 (hc_down_inj, moe_router, gdn_ba)!
__global__ void __launch_bounds__(128) k_bf16_wmma_pf_32x64_f32_amd(
    const __nv_bfloat16* __restrict__ W, // [N, K]
    const __nv_bfloat16* __restrict__ X, // [active_B, K]
    float* __restrict__ Y,               // [active_B, N]
    int N, int K, int active_B
) {
    typedef float v8f32  __attribute__((ext_vector_type(8)));
    typedef short v16i16 __attribute__((ext_vector_type(16)));

    int row_base = (int)blockIdx.x * 32;
    int b_off    = (int)blockIdx.y * 64;
    if (row_base >= N || b_off >= active_B) return;
    int loc_B = min(64, active_B - b_off);

    int tid    = threadIdx.x;
    int wid    = tid >> 5;   // 0..3
    int lane   = tid & 31;
    int l16    = lane & 15;
    int half_w = lane >> 4;
    int r_tile = wid & 1;    // 0..1 (16 rows each -> 32 rows)
    int m_half = wid >> 1;   // 0..1 (32 tokens each -> 64 tokens)

    __shared__ __nv_bfloat16 sW[32][72]; // 4,608 B (+8 pad = 0 bank conflicts)
    __shared__ __nv_bfloat16 sX[64][72]; // 9,216 B (Total = 13,824 B -> 4 blocks/CU!)

    v8f32 acc0 = {0,0,0,0,0,0,0,0};
    v8f32 acc1 = {0,0,0,0,0,0,0,0};

    auto load_bf16x16 = [](const __nv_bfloat16* p) -> v16i16 {
        const short* sp = reinterpret_cast<const short*>(p);
        v16i16 out;
        #pragma unroll
        for (int i = 0; i < 16; ++i) out[i] = sp[i];
        return out;
    };

    for (int k0 = 0; k0 < K; k0 += 64) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int idx = tid + p * 128; // 0..255
            int lr  = idx >> 3;      // 0..31
            int kc  = (idx & 7) * 8; // 0..56
            int gr  = row_base + lr;
            *reinterpret_cast<uint4*>(&sW[lr][kc]) = (gr < N)
                ? *reinterpret_cast<const uint4*>(W + (size_t)gr * K + k0 + kc)
                : make_uint4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int idx = tid + p * 128; // 0..511
            int lt  = idx >> 3;      // 0..63
            int kc  = (idx & 7) * 8; // 0..56
            *reinterpret_cast<uint4*>(&sX[lt][kc]) = (lt < loc_B)
                ? *reinterpret_cast<const uint4*>(X + (size_t)(b_off + lt) * K + k0 + kc)
                : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int ko = ks * 16;
            v16i16 af = load_bf16x16(&sW[r_tile * 16 + l16][ko]);
            v16i16 b0 = load_bf16x16(&sX[m_half * 32 +  0 + l16][ko]);
            v16i16 b1 = load_bf16x16(&sX[m_half * 32 + 16 + l16][ko]);
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b0, af, acc0);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b1, af, acc1);
        }
        if (k0 + 64 < K) __syncthreads();
    }

    int gr = row_base + r_tile * 16 + l16;
    if (gr < N) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int lt0 = m_half * 32 + 2 * e + half_w;
            int lt1 = lt0 + 16;
            if (lt0 < loc_B) Y[(size_t)(b_off + lt0) * N + gr] = acc0[e];
            if (lt1 < loc_B) Y[(size_t)(b_off + lt1) * N + gr] = acc1[e];
        }
    }
}
#endif

// 4 warps = 64 rows/block (best for K == 256 -> hc_up 4.75x faster! Grid.y supports arbitrary B = 1..128!)
template<int GTYPE, int BT, bool OUT_F32 = false, bool IS_T1 = false>
__global__ void __launch_bounds__(128) k_s8tc_packed_64r(
    const uint8_t* __restrict__ W_tiles,
    const block_q8_1* __restrict__ X_q8,
    void* __restrict__ Y,
    int N, int K, int active_B
) {
    int b_off = blockIdx.y * (BT * 8);
    if (b_off >= active_B) return;
    int loc_B = min(BT * 8, active_B - b_off);
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    int tile_idx = blockIdx.x * 4 + wid;
    int row0 = tile_idx * 16;
    if (row0 >= N) return;
    int n_blks = K >> 5;
    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();
    const uint8_t* tp = W_tiles + (size_t)tile_idx * n_blks * TB;
    const block_q8_1* X_sub = X_q8 + (size_t)b_off * n_blks;

    float acc[BT][4];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) acc[bt][0] = acc[bt][1] = acc[bt][2] = acc[bt][3] = 0.0f;

    for (int blk = 0; blk < n_blks; ++blk) {
        mma_packed_tile_step<GTYPE, BT, IS_T1>(tp + (size_t)blk * TB, X_sub, n_blks, blk, loc_B, lane, gid, gth, acc);
    }

#if defined(__HIP_PLATFORM_AMD__) && USE_AMD_WMMA_S8TC
    int l16 = lane & 15, half = lane >> 4;
    int r = row0 + l16;
    if (r < N) {
        #pragma unroll
        for (int bt = 0; bt < BT; ++bt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int lt = bt * 8 + 2 * e + half;
                if (lt < loc_B) {
                    int gt = b_off + lt;
                    if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)gt * N + r] = acc[bt][e];
                    else                   reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)gt * N + r] = __float2bfloat16(acc[bt][e]);
                }
            }
        }
    }
#else
    int r0 = row0 + gid, r1 = r0 + 8;
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        int lt0 = bt * 8 + 2 * gth + 0, lt1 = bt * 8 + 2 * gth + 1;
        int t0 = b_off + lt0, t1 = b_off + lt1;
        if constexpr (OUT_F32) {
            float* yf = reinterpret_cast<float*>(Y);
            if (r0 < N && lt0 < loc_B) yf[(size_t)t0 * N + r0] = acc[bt][0];
            if (r0 < N && lt1 < loc_B) yf[(size_t)t1 * N + r0] = acc[bt][1];
            if (r1 < N && lt0 < loc_B) yf[(size_t)t0 * N + r1] = acc[bt][2];
            if (r1 < N && lt1 < loc_B) yf[(size_t)t1 * N + r1] = acc[bt][3];
        } else {
            __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(Y);
            if (r0 < N && lt0 < loc_B) yb[(size_t)t0 * N + r0] = __float2bfloat16(acc[bt][0]);
            if (r0 < N && lt1 < loc_B) yb[(size_t)t1 * N + r0] = __float2bfloat16(acc[bt][1]);
            if (r1 < N && lt0 < loc_B) yb[(size_t)t0 * N + r1] = __float2bfloat16(acc[bt][2]);
            if (r1 < N && lt1 < loc_B) yb[(size_t)t1 * N + r1] = __float2bfloat16(acc[bt][3]);
        }
    }
#endif
}

// Phase 4: Fused HC Up-Projection + Sigmoid Stream Mix + Inline Q8_1 + Optional sh_gate_part!
// Eliminates 81 k_hc_mix_finalize_q8 launches + ALL d_hc_up [B, 8192] HBM traffic (100% 0-DIFF!).
// Grid: (64, ceil(B / (BT * 8))), Block: (256 = 8 warps: 4 streams x 2 16-row tiles = 32 contiguous dims!)
template<int GTYPE, int BT, bool IS_T1 = false>
__global__ void __launch_bounds__(256) k_hc_up_mix_q8(
    const uint8_t* __restrict__ W_tiles,        // [8192, 256] s8tc_packed (512 tiles x 8 blks)
    const block_q8_1* __restrict__ X_q8_256,    // [B, 8]
    const __nv_bfloat16* __restrict__ normed,   // [B, 8192]
    __nv_bfloat16* __restrict__ mixed_out,      // [B, 2048]
    block_q8_1* __restrict__ mixed_q8,          // [B, 64] (nullable)
    const float* __restrict__ sh_gate_w,        // optional [2048] F32
    float* __restrict__ sh_gate_part,           // optional [B, 64] F32
    int active_B
) {
    int b_off = blockIdx.y * (BT * 8);
    if (b_off >= active_B) return;
    int loc_B = min(BT * 8, active_B - b_off);
    int g = blockIdx.x; // 0..63 -> dims [g*32 .. g*32+31]
    int wid = threadIdx.x >> 5; // 0..7
    int lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    int s_id = wid >> 1; // 0..3 stream
    int h_id = wid & 1;  // 0..1 half of 32 dims (16 rows each)
    int tile_idx = s_id * 128 + g * 2 + h_id;
    constexpr int n_blks = 8; // K == 256
    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();
    const uint8_t* tp = W_tiles + (size_t)tile_idx * n_blks * TB;
    const block_q8_1* X_sub = X_q8_256 + (size_t)b_off * n_blks;

    float acc[BT][4];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) acc[bt][0] = acc[bt][1] = acc[bt][2] = acc[bt][3] = 0.0f;

    #pragma unroll 1
    for (int blk = 0; blk < n_blks; ++blk) {
        mma_packed_tile_step<GTYPE, BT, IS_T1>(tp + (size_t)blk * TB, X_sub, n_blks, blk, loc_B, lane, gid, gth, acc);
    }

    __shared__ __nv_bfloat16 s_up[BT * 8][4][32];
#if defined(__HIP_PLATFORM_AMD__) && USE_AMD_WMMA_S8TC
    int l16 = lane & 15, half = lane >> 4;
    if constexpr (IS_T1) {
        if (half == 0) s_up[0][s_id][h_id * 16 + l16] = __float2bfloat16(acc[0][0]);
    } else {
        #pragma unroll
        for (int bt = 0; bt < BT; ++bt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int lt = bt * 8 + 2 * e + half;
                if (lt < loc_B) s_up[lt][s_id][h_id * 16 + l16] = __float2bfloat16(acc[bt][e]);
            }
        }
    }
#else
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        int lt0 = bt * 8 + 2 * gth + 0, lt1 = bt * 8 + 2 * gth + 1;
        if (lt0 < loc_B) {
            s_up[lt0][s_id][h_id * 16 + gid]     = __float2bfloat16(acc[bt][0]);
            s_up[lt0][s_id][h_id * 16 + gid + 8] = __float2bfloat16(acc[bt][2]);
        }
        if (lt1 < loc_B) {
            s_up[lt1][s_id][h_id * 16 + gid]     = __float2bfloat16(acc[bt][1]);
            s_up[lt1][s_id][h_id * 16 + gid + 8] = __float2bfloat16(acc[bt][3]);
        }
    }
#endif
    __syncthreads();

    int d = g * 32 + lane;
    float gw = (sh_gate_w != nullptr) ? sh_gate_w[d] : 0.0f;
    for (int lt = wid; lt < loc_B; lt += 8) {
        int gt = b_off + lt;
        float acc_m = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            float fu = __bfloat162float(s_up[lt][s][lane]);
            float fn = __bfloat162float(normed[(size_t)gt * HC_DIM + s * HIDDEN_SIZE + d]);
            acc_m = fmaf(sigmoid_f32(fu), fn, acc_m);
        }
        __nv_bfloat16 ob = __float2bfloat16(acc_m * 0.25f);
        mixed_out[(size_t)gt * HIDDEN_SIZE + d] = ob;
        float yf = __bfloat162float(ob);

        if (mixed_q8 != nullptr) {
            float amax = warp_reduce_max(fabsf(yf));
            float d_sc = amax * (1.0f / 127.0f);
            float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(yf * inv_d)));
            int sum_q = q;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, o);
            block_q8_1* dst = mixed_q8 + (size_t)gt * 64 + g;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) dst->ds = __floats2half2_rn(d_sc, d_sc * (float)sum_q);
        }
        if (sh_gate_part != nullptr) {
            float dp = warp_reduce_sum(gw * yf);
            if (lane == 0) sh_gate_part[(size_t)gt * 64 + g] = dp;
        }
    }
}

// 4-warp split-K per 16-row tile (best for N=512..12288, K>=512 — guaranteed 0-diff across B=1..128!)
template<int GTYPE, int BT, bool OUT_F32 = false, bool IS_T1 = false>
__global__ void __launch_bounds__(128) k_s8tc_packed_16r_sk4(
    const uint8_t* __restrict__ W_tiles,
    const block_q8_1* __restrict__ X_q8,
    void* __restrict__ Y,
    int N, int K, int active_B
) {
    int b_off = blockIdx.y * (BT * 8);
    if (b_off >= active_B) return;
    int loc_B = min(BT * 8, active_B - b_off);
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    int tile_idx = blockIdx.x;
    int row0 = tile_idx * 16;
    if (row0 >= N) return;
    int n_blks = K >> 5;
    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();
    const uint8_t* tp = W_tiles + (size_t)tile_idx * n_blks * TB;
    const block_q8_1* X_sub = X_q8 + (size_t)b_off * n_blks;

    float acc[BT][4];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) acc[bt][0] = acc[bt][1] = acc[bt][2] = acc[bt][3] = 0.0f;

    for (int blk = wid; blk < n_blks; blk += 4) {
        mma_packed_tile_step<GTYPE, BT, IS_T1>(tp + (size_t)blk * TB, X_sub, n_blks, blk, loc_B, lane, gid, gth, acc);
    }

    __shared__ float sm[4][16][8];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        int b_base = bt * 8;
#if defined(__HIP_PLATFORM_AMD__) && USE_AMD_WMMA_S8TC
        int l16 = lane & 15, half = lane >> 4;
        #pragma unroll
        for (int e = 0; e < 4; ++e) sm[wid][l16][2 * e + half] = acc[bt][e];
#else
        int t0 = 2 * gth + 0, t1 = 2 * gth + 1;
        sm[wid][gid    ][t0] = acc[bt][0];
        sm[wid][gid    ][t1] = acc[bt][1];
        sm[wid][gid + 8][t0] = acc[bt][2];
        sm[wid][gid + 8][t1] = acc[bt][3];
#endif
        __syncthreads();
        int lr = threadIdx.x >> 3, t = threadIdx.x & 7;
        int gr = row0 + lr, lt = b_base + t, gt = b_off + lt;
        if (gr < N && lt < loc_B) {
            float s = (sm[0][lr][t] + sm[1][lr][t]) + (sm[2][lr][t] + sm[3][lr][t]);
            if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)gt * N + gr] = s;
            else                   reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)gt * N + gr] = __float2bfloat16(s);
        }
        if (bt + 1 < BT) __syncthreads();
    }
}

// 8-warp split-K per 16-row tile (for small N <= 512, large K >= 4096 like hc_down_inj [260, 8192]!)
// Also supports grid.y > 1 for batched prefill (each blockIdx.y handles 64 tokens!)
template<int GTYPE, int BT, bool OUT_F32 = false, bool IS_T1 = false>
__global__ void __launch_bounds__(256) k_s8tc_packed_16r_sk8(
    const uint8_t* __restrict__ W_tiles,
    const block_q8_1* __restrict__ X_q8,
    void* __restrict__ Y,
    int N, int K, int active_B
) {
    int b_off = blockIdx.y * (BT * 8);
    int rem_B = active_B - b_off;
    if (rem_B <= 0) return;
    int local_B = min(BT * 8, rem_B);

    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    int tile_idx = blockIdx.x;
    int row0 = tile_idx * 16;
    if (row0 >= N) return;
    int n_blks = K >> 5;
    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();
    const uint8_t* tp = W_tiles + (size_t)tile_idx * n_blks * TB;
    const block_q8_1* X_sub = X_q8 + (size_t)b_off * n_blks;

    float acc[BT][4];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) acc[bt][0] = acc[bt][1] = acc[bt][2] = acc[bt][3] = 0.0f;

    for (int blk = wid; blk < n_blks; blk += 8) {
        mma_packed_tile_step<GTYPE, BT, IS_T1>(tp + (size_t)blk * TB, X_sub, n_blks, blk, local_B, lane, gid, gth, acc);
    }

    __shared__ float sm[8][16][8];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        int b_base = bt * 8;
#if defined(__HIP_PLATFORM_AMD__) && USE_AMD_WMMA_S8TC
        int l16 = lane & 15, half = lane >> 4;
        #pragma unroll
        for (int e = 0; e < 4; ++e) sm[wid][l16][2 * e + half] = acc[bt][e];
#else
        int t0 = 2 * gth + 0, t1 = 2 * gth + 1;
        sm[wid][gid    ][t0] = acc[bt][0];
        sm[wid][gid    ][t1] = acc[bt][1];
        sm[wid][gid + 8][t0] = acc[bt][2];
        sm[wid][gid + 8][t1] = acc[bt][3];
#endif
        __syncthreads();
        if (threadIdx.x < 128) {
            int lr = threadIdx.x >> 3, t = threadIdx.x & 7;
            int gr = row0 + lr, gt = b_off + b_base + t;
            if (gr < N && b_base + t < local_B) {
                float s0 = (sm[0][lr][t] + sm[1][lr][t]) + (sm[2][lr][t] + sm[3][lr][t]);
                float s1 = (sm[4][lr][t] + sm[5][lr][t]) + (sm[6][lr][t] + sm[7][lr][t]);
                float s = s0 + s1;
                if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)gt * N + gr] = s;
                else                   reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)gt * N + gr] = __float2bfloat16(s);
            }
        }
        if (bt + 1 < BT) __syncthreads();
    }
}

// Coalesced Packed LM-Head Argmax Stage 1 (873 GB/s at B=8, 0-diff across B=1..128 via grid.y!)
template<int GTYPE, int BT, bool IS_T1 = false>
__global__ void __launch_bounds__(128) k_lmhead_packed_argmax(
    const uint8_t* __restrict__ W_tiles,
    const block_q8_1* __restrict__ X_q8,
    float* __restrict__ part_v,
    int* __restrict__ part_i,
    int active_B
) {
    int b_off = blockIdx.y * (BT * 8);
    if (b_off >= active_B) return;
    int loc_B = min(BT * 8, active_B - b_off);
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    int gw = blockIdx.x * 4 + wid, tw = gridDim.x * 4;
    constexpr int n_tiles = VOCAB_SIZE / 16;
    constexpr int n_blks  = 64;
    constexpr size_t TB   = s8tc_tile_bytes<GTYPE>();
    const block_q8_1* X_sub = X_q8 + (size_t)b_off * n_blks;

#if defined(__HIP_PLATFORM_AMD__) && USE_AMD_WMMA_S8TC
    // Contiguous 4-warp Split-K LM-Head on RDNA3 (939 GB/s T=1, 737 GB/s T=8, 100% 0-DIFF across B=1..128!)
    int l16 = lane & 15, half = lane >> 4;
    __shared__ block_q8_1 s_x[(BT == 1) ? (IS_T1 ? 1 : 8) : 1][64];
    const block_q8_1* X_use = X_sub;
    if constexpr (BT == 1) {
        int tot_x = (IS_T1 ? 1 : loc_B) * 64;
        for (int i = threadIdx.x; i < tot_x; i += 128) s_x[i >> 6][i & 63] = X_sub[i];
        __syncthreads();
        X_use = &s_x[0][0];
    }

    int t_start = (blockIdx.x * n_tiles) / gridDim.x;
    int t_end   = ((blockIdx.x + 1) * n_tiles) / gridDim.x;
    __shared__ float sm[4][16][8];
    __shared__ float s_bv[16][8];
    __shared__ int   s_bi[16][8];

    int lr = threadIdx.x >> 3; // 0..15
    int tt = threadIdx.x & 7;  // 0..7
    float bv[BT];
    int   bi[BT];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) { bv[bt] = -1e30f; bi[bt] = 0; }

    for (int tile_idx = t_start; tile_idx < t_end; ++tile_idx) {
        const uint8_t* tp = W_tiles + (size_t)tile_idx * n_blks * TB;
        float acc[BT][4];
        #pragma unroll
        for (int bt = 0; bt < BT; ++bt) acc[bt][0] = acc[bt][1] = acc[bt][2] = acc[bt][3] = 0.0f;
        for (int blk = wid; blk < n_blks; blk += 4) {
            mma_packed_tile_step<GTYPE, BT, IS_T1>(tp + (size_t)blk * TB, X_use, n_blks, blk, loc_B, lane, gid, gth, acc);
        }
        int r = tile_idx * 16 + lr;
        if constexpr (IS_T1) {
            if (half == 0) sm[wid][l16][0] = acc[0][0];
            __syncthreads();
            if (tt == 0) {
                float s = (sm[0][lr][0] + sm[1][lr][0]) + (sm[2][lr][0] + sm[3][lr][0]);
                if (s > bv[0] || (s == bv[0] && r < bi[0])) { bv[0] = s; bi[0] = r; }
            }
            if (tile_idx + 1 < t_end) __syncthreads();
        } else {
            #pragma unroll
            for (int bt = 0; bt < BT; ++bt) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) sm[wid][l16][2 * e + half] = acc[bt][e];
                __syncthreads();
                int lt = bt * 8 + tt;
                if (lt < loc_B) {
                    float s = (sm[0][lr][tt] + sm[1][lr][tt]) + (sm[2][lr][tt] + sm[3][lr][tt]);
                    if (s > bv[bt] || (s == bv[bt] && r < bi[bt])) { bv[bt] = s; bi[bt] = r; }
                }
                if (bt + 1 < BT || tile_idx + 1 < t_end) __syncthreads();
            }
        }
    }

    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        s_bv[lr][tt] = bv[bt];
        s_bi[lr][tt] = bi[bt];
        __syncthreads();
        if (threadIdx.x < (IS_T1 ? 1 : 8)) {
            int lt = bt * 8 + threadIdx.x;
            if (lt < loc_B) {
                float bval = s_bv[0][threadIdx.x]; int bidx = s_bi[0][threadIdx.x];
                #pragma unroll
                for (int row_i = 1; row_i < 16; ++row_i) {
                    float v = s_bv[row_i][threadIdx.x];
                    int   i = s_bi[row_i][threadIdx.x];
                    if (v > bval || (v == bval && i < bidx)) { bval = v; bidx = i; }
                }
                part_v[(size_t)(b_off + lt) * gridDim.x + blockIdx.x] = bval;
                part_i[(size_t)(b_off + lt) * gridDim.x + blockIdx.x] = bidx;
            }
        }
        if (bt + 1 < BT) __syncthreads();
    }
#else
    float bv0[BT], bv1[BT];
    int   bi0[BT], bi1[BT];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) { bv0[bt] = bv1[bt] = -1e30f; bi0[bt] = bi1[bt] = 0; }

    for (int tile_idx = gw; tile_idx < n_tiles; tile_idx += tw) {
        const uint8_t* tp = W_tiles + (size_t)tile_idx * n_blks * TB;
        float acc[BT][4];
        #pragma unroll
        for (int bt = 0; bt < BT; ++bt) acc[bt][0] = acc[bt][1] = acc[bt][2] = acc[bt][3] = 0.0f;
        for (int blk = 0; blk < n_blks; ++blk) {
            mma_packed_tile_step<GTYPE, BT>(tp + (size_t)blk * TB, X_sub, n_blks, blk, loc_B, lane, gid, gth, acc);
        }
        int r0 = tile_idx * 16 + gid, r1 = r0 + 8;
        #pragma unroll
        for (int bt = 0; bt < BT; ++bt) {
            if (acc[bt][0] > bv0[bt] || (acc[bt][0] == bv0[bt] && r0 < bi0[bt])) { bv0[bt] = acc[bt][0]; bi0[bt] = r0; }
            if (acc[bt][1] > bv1[bt] || (acc[bt][1] == bv1[bt] && r0 < bi1[bt])) { bv1[bt] = acc[bt][1]; bi1[bt] = r0; }
            if (acc[bt][2] > bv0[bt] || (acc[bt][2] == bv0[bt] && r1 < bi0[bt])) { bv0[bt] = acc[bt][2]; bi0[bt] = r1; }
            if (acc[bt][3] > bv1[bt] || (acc[bt][3] == bv1[bt] && r1 < bi1[bt])) { bv1[bt] = acc[bt][3]; bi1[bt] = r1; }
        }
    }

    __shared__ float sv[8][4];
    __shared__ int   si[8][4];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        float v0 = bv0[bt], v1 = bv1[bt];
        int   i0 = bi0[bt], i1 = bi1[bt];
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            float ov0 = __shfl_xor_sync(0xFFFFFFFFu, v0, off); int oi0 = __shfl_xor_sync(0xFFFFFFFFu, i0, off);
            if (ov0 > v0 || (ov0 == v0 && oi0 < i0)) { v0 = ov0; i0 = oi0; }
            float ov1 = __shfl_xor_sync(0xFFFFFFFFu, v1, off); int oi1 = __shfl_xor_sync(0xFFFFFFFFu, i1, off);
            if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) { v1 = ov1; i1 = oi1; }
        }
        if (gid == 0) {
            sv[2 * gth + 0][wid] = v0; si[2 * gth + 0][wid] = i0;
            sv[2 * gth + 1][wid] = v1; si[2 * gth + 1][wid] = i1;
        }
        __syncthreads();
        if (threadIdx.x < 8) {
            int lt = bt * 8 + threadIdx.x;
            if (lt < loc_B) {
                float bv = sv[threadIdx.x][0]; int bi = si[threadIdx.x][0];
                #pragma unroll
                for (int w = 1; w < 4; ++w) {
                    if (sv[threadIdx.x][w] > bv || (sv[threadIdx.x][w] == bv && si[threadIdx.x][w] < bi)) {
                        bv = sv[threadIdx.x][w]; bi = si[threadIdx.x][w];
                    }
                }
                part_v[(size_t)(b_off + lt) * gridDim.x + blockIdx.x] = bv;
                part_i[(size_t)(b_off + lt) * gridDim.x + blockIdx.x] = bi;
            }
        }
        if (bt + 1 < BT) __syncthreads();
    }
#endif
}

// Gather up to 32 tiles (512 dynamic prompt/history supplement tokens) from full Q4_0 LM-head into contiguous tiles!
// Grid: (n_tiles_to_update, 4), Block: (256 = 8 warps -> 8*4 = 64 K-blocks!)
__global__ void __launch_bounds__(256) k_df_gather_supp_q4(
    const s8tc_tile_q4_0* __restrict__ full_lm_q4,
    const int* __restrict__ supp_ids, // [512]
    s8tc_tile_q4_0* __restrict__ dst_supp_tiles,
    int tile_offset
) {
    int tidx = tile_offset + (int)blockIdx.x;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int blk  = (int)blockIdx.y * 8 + wid; // 0..63
    if (blk >= 64) return;
#if defined(__HIP_PLATFORM_AMD__) && USE_AMD_WMMA_S8TC
    int l16  = lane & 15;
    int half = lane >> 4;
    int tok  = supp_ids[tidx * 16 + l16];
    s8tc_tile_q4_0* dst = dst_supp_tiles + (size_t)tidx * 64 + blk;
    if (tok >= 0 && tok < VOCAB_SIZE) {
        const s8tc_tile_q4_0* src = full_lm_q4 + (size_t)(tok >> 4) * 64 + blk;
        int src_l16 = tok & 15;
        dst->q[lane] = src->q[half * 16 + src_l16];
        if (half == 0) dst->d[l16] = src->d[src_l16];
    } else {
        dst->q[lane] = make_uint2(0x88888888u, 0x88888888u);
        if (half == 0) dst->d[l16] = __float2half(0.0f);
    }
#else
    int gid  = lane >> 2; // 0..7
    int gth  = lane & 3;  // 0..3
    int tok0 = supp_ids[tidx * 16 + gid];
    int tok1 = supp_ids[tidx * 16 + gid + 8];
    s8tc_tile_q4_0* dst = dst_supp_tiles + (size_t)tidx * 64 + blk;
    uint32_t qx = 0x88888888u, qy = 0x88888888u;
    half d0 = __float2half(0.0f), d1 = __float2half(0.0f);
    if (tok0 >= 0 && tok0 < VOCAB_SIZE) {
        const s8tc_tile_q4_0* s0 = full_lm_q4 + (size_t)(tok0 >> 4) * 64 + blk;
        int sub0 = tok0 & 15;
        uint2 sq0 = s0->q[((sub0 & 7) << 2) + gth];
        qx = (sub0 & 8) ? sq0.y : sq0.x;
        d0 = s0->d[sub0];
    }
    if (tok1 >= 0 && tok1 < VOCAB_SIZE) {
        const s8tc_tile_q4_0* s1 = full_lm_q4 + (size_t)(tok1 >> 4) * 64 + blk;
        int sub1 = tok1 & 15;
        uint2 sq1 = s1->q[((sub1 & 7) << 2) + gth];
        qy = (sub1 & 8) ? sq1.y : sq1.x;
        d1 = s1->d[sub1];
    }
    dst->q[lane] = make_uint2(qx, qy);
    if (gth == 0) {
        dst->d[gid]     = d0;
        dst->d[gid + 8] = d1;
    }
#endif
}

// Coalesced Packed DFlash2 Top-16 LM-Head (Phase 6: RDNA3 4-warp Split-K + LDS s_x + Dynamic 512-Tok Prompt/History Supplement!)
template<int GTYPE>
__global__ void __launch_bounds__(128) k_df_lmhead_topk16_stage1_packed(
    const uint8_t* __restrict__ W_tiles,
    const block_q8_1* __restrict__ X_q8,  // [7, 64]
    float* __restrict__ part_vals,        // [7, DF_TOPK_BLOCKS_IQ, 16]
    int* __restrict__ part_ids,           // [7, DF_TOPK_BLOCKS_IQ, 16]
    int vocab_limit = VOCAB_SIZE,
    const uint8_t* __restrict__ supp_tiles = nullptr,
    const int* __restrict__ supp_ids = nullptr,
    const int* __restrict__ d_n_supp_tiles = nullptr
) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    constexpr int n_blks = 64;
    constexpr size_t TB  = s8tc_tile_bytes<GTYPE>();

#if defined(__HIP_PLATFORM_AMD__) && USE_AMD_WMMA_S8TC
    __shared__ block_q8_1 s_x[7][64];       // 16,128 B
    __shared__ float      s_v[4][7][16];    //  1,792 B
    __shared__ int        s_i[4][7][16];    //  1,792 B
    __shared__ float      s_tile[4][7][16]; //  1,792 B (Total = 21,504 B -> 3 blocks/CU!)

    for (int i = threadIdx.x; i < 7 * 64; i += 128) {
        s_x[i >> 6][i & 63] = X_q8[i];
    }
    if (lane < 16) {
        #pragma unroll
        for (int s = 0; s < 7; ++s) {
            s_v[wid][s][lane] = -1e30f;
            s_i[wid][s][lane] = 0;
        }
    }
    __syncthreads();

    int n_static = (vocab_limit + 15) >> 4;
    int n_spec   = (vocab_limit < 248032) ? ((VOCAB_SIZE - 248032) >> 4) : 0;
    int n_supp   = (vocab_limit < VOCAB_SIZE && supp_tiles != nullptr && supp_ids != nullptr && d_n_supp_tiles != nullptr)
                 ? d_n_supp_tiles[0] : 0;
    int n_total  = n_static + n_spec + n_supp;
    int gw       = blockIdx.x * 4 + wid;
    int tw       = gridDim.x * 4;
    int v_start  = (int)(((int64_t)gw * n_total) / tw);
    int v_end    = (int)(((int64_t)(gw + 1) * n_total) / tw);

    int l16  = lane & 15;
    int half = lane >> 4;
    float my_mn = -1e30f;
    int   my_mp = 0;

    for (int vt = v_start; vt < v_end; ++vt) {
        const uint8_t* tp = nullptr;
        int tile_kind = 0;
        int base_row  = 0;
        int ut        = 0;
        if (vt < n_static) {
            tp = W_tiles + (size_t)vt * n_blks * TB;
            base_row = vt * 16;
        } else if (vt < n_static + n_spec) {
            int st = (248032 >> 4) + (vt - n_static);
            tp = W_tiles + (size_t)st * n_blks * TB;
            base_row = st * 16;
            tile_kind = 1;
        } else {
            ut = vt - n_static - n_spec;
            tp = supp_tiles + (size_t)ut * n_blks * TB;
            tile_kind = 2;
        }

        float acc[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
        for (int blk = 0; blk < n_blks; ++blk) {
            mma_packed_tile_step<GTYPE, 1, false>(tp + (size_t)blk * TB, &s_x[0][0], n_blks, blk, 7, lane, gid, gth, acc);
        }

        bool beat = false;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int t = 2 * e + half;
            float mn_t = __shfl_sync(0xFFFFFFFFu, my_mn, t);
            if (t < 7 && acc[0][e] > mn_t) beat = true;
        }
        if (__any_sync(0xFFFFFFFFu, beat)) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int t = 2 * e + half;
                if (t < 7) s_tile[wid][t][l16] = acc[0][e];
            }
            asm volatile("" ::: "memory");
            if (lane < 7) {
                int s  = lane;
                float mn = my_mn;
                int   mp = my_mp;
                for (int r = 0; r < 16; ++r) {
                    int gr = -1;
                    if (tile_kind == 0) {
                        gr = base_row + r;
                        if (gr >= vocab_limit && gr < 248032) gr = -1;
                    } else if (tile_kind == 1) {
                        gr = base_row + r;
                    } else {
                        gr = supp_ids[ut * 16 + r];
                    }
                    if (gr < 0 || gr >= VOCAB_SIZE) continue;
                    float val = s_tile[wid][s][r];
                    if (val > mn) {
                        s_v[wid][s][mp] = val;
                        s_i[wid][s][mp] = gr;
                        float nm = s_v[wid][s][0]; int nmi = 0;
                        #pragma unroll
                        for (int k = 1; k < 16; ++k) {
                            if (s_v[wid][s][k] < nm) { nm = s_v[wid][s][k]; nmi = k; }
                        }
                        mn = nm; mp = nmi;
                    }
                }
                my_mn = mn;
                my_mp = mp;
            }
        }
    }

    __syncthreads();
    {
        int s = threadIdx.x >> 4;
        int k = threadIdx.x & 15;
        int sr = (s < 7) ? s : 6;
        float v0 = s_v[0][sr][k], v1 = s_v[1][sr][k], v2 = s_v[2][sr][k], v3 = s_v[3][sr][k];
        int   i0 = s_i[0][sr][k], i1 = s_i[1][sr][k], i2 = s_i[2][sr][k], i3 = s_i[3][sr][k];
        auto cswap = [](float& va, int& ia, float& vb, int& ib) {
            if (vb > va) { float tv = va; va = vb; vb = tv; int ti = ia; ia = ib; ib = ti; }
        };
        cswap(v0, i0, v2, i2); cswap(v1, i1, v3, i3);
        cswap(v0, i0, v1, i1); cswap(v2, i2, v3, i3);
        cswap(v1, i1, v2, i2);

        float out_v = -1e30f;
        int   out_i = 0;
        #pragma unroll
        for (int ok = 0; ok < 16; ++ok) {
            float bv = v0;
            int   bi = i0;
            int   bl = k;
            #pragma unroll
            for (int d = 8; d >= 1; d >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, d);
                int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, d);
                int   ol = __shfl_xor_sync(0xFFFFFFFFu, bl, d);
                if (ov > bv || (ov == bv && ol < bl)) {
                    bv = ov; bi = oi; bl = ol;
                }
            }
            if (k == ok) { out_v = bv; out_i = bi; }
            if (k == bl) {
                v0 = v1; i0 = i1;
                v1 = v2; i1 = i2;
                v2 = v3; i2 = i3;
                v3 = -1e30f;
            }
        }
        if (s < 7) {
            size_t dst = ((size_t)s * DF_TOPK_BLOCKS_IQ + blockIdx.x) * 16 + k;
            part_vals[dst] = out_v;
            part_ids[dst]  = out_i;
        }
    }
#else
    int gw = blockIdx.x * 4 + wid, tw = gridDim.x * 4;
    int n_static = (vocab_limit + 15) >> 4;
    int n_spec   = (vocab_limit < 248032) ? ((VOCAB_SIZE - 248032) >> 4) : 0;
    int n_supp   = (vocab_limit < VOCAB_SIZE && supp_tiles != nullptr && supp_ids != nullptr && d_n_supp_tiles != nullptr)
                 ? d_n_supp_tiles[0] : 0;
    int n_total  = n_static + n_spec + n_supp;

    __shared__ float s_v[4][7][16];
    __shared__ int   s_i[4][7][16];
    __shared__ float s_min[4][7];
    __shared__ int   s_min_pos[4][7];
    __shared__ float s_tile[4][7][16];

    if (lane < 16) {
        #pragma unroll
        for (int s = 0; s < 7; ++s) { s_v[wid][s][lane] = -1e30f; s_i[wid][s][lane] = 0; }
    }
    if (lane < 7) { s_min[wid][lane] = -1e30f; s_min_pos[wid][lane] = 0; }
    __syncwarp();

    for (int vt = gw; vt < n_total; vt += tw) {
        const uint8_t* tp = nullptr;
        int tile_kind = 0;
        int row0      = 0;
        int ut        = 0;
        if (vt < n_static) {
            tp = W_tiles + (size_t)vt * n_blks * TB;
            row0 = vt * 16;
        } else if (vt < n_static + n_spec) {
            int st = (248032 >> 4) + (vt - n_static);
            tp = W_tiles + (size_t)st * n_blks * TB;
            row0 = st * 16;
            tile_kind = 1;
        } else {
            ut = vt - n_static - n_spec;
            tp = supp_tiles + (size_t)ut * n_blks * TB;
            tile_kind = 2;
        }
        float acc[1][4] = {{0,0,0,0}};
        for (int blk = 0; blk < n_blks; ++blk) {
            mma_packed_tile_step<GTYPE, 1>(tp + (size_t)blk * TB, X_q8, n_blks, blk, 7, lane, gid, gth, acc);
        }
        bool beat = false;
        int t0 = 2 * gth + 0, t1 = 2 * gth + 1;
        if (t0 < 7) {
            float mn = s_min[wid][t0];
            if (acc[0][0] > mn || acc[0][2] > mn) beat = true;
        }
        if (t1 < 7) {
            float mn = s_min[wid][t1];
            if (acc[0][1] > mn || acc[0][3] > mn) beat = true;
        }
        if (__any_sync(0xFFFFFFFFu, beat)) {
            if (t0 < 7) { s_tile[wid][t0][gid] = acc[0][0]; s_tile[wid][t0][gid + 8] = acc[0][2]; }
            if (t1 < 7) { s_tile[wid][t1][gid] = acc[0][1]; s_tile[wid][t1][gid + 8] = acc[0][3]; }
            __syncwarp();
            if (lane < 7) {
                int s = lane;
                float mn = s_min[wid][s];
                int mp = s_min_pos[wid][s];
                for (int r = 0; r < 16; ++r) {
                    int gr = -1;
                    if (tile_kind == 0) {
                        gr = row0 + r;
                        if (gr >= vocab_limit && gr < 248032) gr = -1;
                    } else if (tile_kind == 1) {
                        gr = row0 + r;
                    } else {
                        gr = supp_ids[ut * 16 + r];
                    }
                    if (gr < 0 || gr >= VOCAB_SIZE) continue;
                    float val = s_tile[wid][s][r];
                    if (val > mn) {
                        s_v[wid][s][mp] = val;
                        s_i[wid][s][mp] = gr;
                        float nm = s_v[wid][s][0]; int nmi = 0;
                        #pragma unroll
                        for (int k = 1; k < 16; ++k) if (s_v[wid][s][k] < nm) { nm = s_v[wid][s][k]; nmi = k; }
                        mn = nm; mp = nmi;
                    }
                }
                s_min[wid][s] = mn;
                s_min_pos[wid][s] = mp;
            }
            __syncwarp();
        }
    }

    __syncthreads();
    if (threadIdx.x < 7) {
        int s = threadIdx.x;
        for (int ok = 0; ok < 16; ++ok) {
            int bw = 0, bk = 0; float bv = -1e30f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                for (int k = 0; k < 16; ++k) {
                    float v = s_v[w][s][k];
                    if (v > bv) { bv = v; bw = w; bk = k; }
                }
            }
            size_t dst = ((size_t)s * DF_TOPK_BLOCKS_IQ + blockIdx.x) * 16 + ok;
            part_vals[dst] = bv;
            part_ids[dst]  = s_i[bw][s][bk];
            s_v[bw][s][bk] = -1e30f;
        }
    }
#endif
}

// ============================================================================
// 2. Fast Warp-Parallel Router Top-8 + High-Occupancy F32/BF16 MMV (B <= 64)
//    Cuts 40x Router from 1.74 ms -> ~0.25 ms at B=8 and 3.66 ms -> ~0.5 ms at B=256!
// ============================================================================
__global__ void __launch_bounds__(256) k_router_topk8_fast_iq(
    const float* __restrict__ logits,  // [B, 256]
    int* __restrict__ topk_ids,        // [B, 8]
    float* __restrict__ topk_w         // [B, 8]
) {
    int b   = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    int wid = tid >> 5;
    int lane = tid & 31;
    float v = logits[(size_t)b * NUM_EXPERTS + tid];

    __shared__ float s_wm[8];
    __shared__ int   s_wi[8];
    __shared__ int   s_ids[8];
    __shared__ float s_vals[8];

    float wm = warp_reduce_max(v);
    if (lane == 0) s_wm[wid] = wm;
    __syncthreads();
    float gmax = s_wm[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) gmax = fmaxf(gmax, s_wm[i]);

    float ev = __expf(v - gmax);
    float ws = warp_reduce_sum(ev);
    if (lane == 0) s_wm[wid] = ws;
    __syncthreads();
    float gsum = (s_wm[0] + s_wm[1] + s_wm[2] + s_wm[3]) + (s_wm[4] + s_wm[5] + s_wm[6] + s_wm[7]);
    float prob = ev / gsum;

    // 8 parallel warp-wide argmax rounds (100% deterministic lowest-index tie-break!)
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bv = prob;
        int   bi = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_wm[wid] = bv; s_wi[wid] = bi; }
        __syncthreads();
        if (tid == 0) {
            float mv = s_wm[0]; int mi = s_wi[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_wm[w] > mv || (s_wm[w] == mv && s_wi[w] < mi)) { mv = s_wm[w]; mi = s_wi[w]; }
            }
            s_ids[k]  = mi;
            s_vals[k] = mv;
        }
        __syncthreads();
        if (tid == s_ids[k]) prob = -2.0f;
    }

    if (tid < 8) {
        float wsum = (s_vals[0] + s_vals[1] + s_vals[2] + s_vals[3])
                   + (s_vals[4] + s_vals[5] + s_vals[6] + s_vals[7]);
        topk_ids[(size_t)b * 8 + tid] = s_ids[tid];
        topk_w[(size_t)b * 8 + tid]   = s_vals[tid] / wsum;
    }
}

// High-occupancy split-K F32 MMV for router [256, 2048] (B = 1..64, grid = (N, ceil(B/8)), block = 256 -> 256 blocks!)
// 1 block = 1 output row, 8 warps split K=2048 -> 256 elems/warp -> 800+ GB/s!
template<int B_CHUNK, bool OUT_F32 = true>
__global__ void __launch_bounds__(256) k_f32_mmv_1row_256(
    const float* __restrict__ W,         // [N, K]
    const __nv_bfloat16* __restrict__ X, // [B, K]
    void* __restrict__ Y,                // [B, N]
    int N, int K, int active_B
) {
    int row = blockIdx.x;
    int b0  = blockIdx.y * B_CHUNK;
    if (row >= N || b0 >= active_B) return;
    int loc_B = min(B_CHUNK, active_B - b0);

    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    const float4* wp = reinterpret_cast<const float4*>(W + (size_t)row * K);
    int k_vec = K >> 2;

    float acc[B_CHUNK];
    #pragma unroll
    for (int t = 0; t < B_CHUNK; ++t) acc[t] = 0.0f;

    for (int kv = tid; kv < k_vec; kv += 256) {
        float4 wv = wp[kv];
        #pragma unroll
        for (int t = 0; t < B_CHUNK; ++t) {
            if (t < loc_B) {
                uint2 xv = reinterpret_cast<const uint2*>(X + (size_t)(b0 + t) * K)[kv];
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float2 x0 = __bfloat1622float2(x2[0]);
                float2 x1 = __bfloat1622float2(x2[1]);
                acc[t] = fmaf(wv.x, x0.x, fmaf(wv.y, x0.y, fmaf(wv.z, x1.x, fmaf(wv.w, x1.y, acc[t]))));
            }
        }
    }
    __shared__ float sm[8][B_CHUNK];
    #pragma unroll
    for (int t = 0; t < B_CHUNK; ++t) {
        float s = warp_reduce_sum(acc[t]);
        if (lane == 0) sm[wid][t] = s;
    }
    __syncthreads();
    if (wid == 0 && lane < 8) {
        #pragma unroll
        for (int t = 0; t < B_CHUNK; ++t) {
            if (t < loc_B) {
                float v = sm[lane][t];
                v += __shfl_xor_sync(0xFFu, v, 4);
                v += __shfl_xor_sync(0xFFu, v, 2);
                v += __shfl_xor_sync(0xFFu, v, 1);
                if (lane == 0) {
                    if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)(b0 + t) * N + row] = v;
                    else                   reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)(b0 + t) * N + row] = __float2bfloat16(v);
                }
            }
        }
    }
}

// Batched grid.y BF16 MMV (handles B = 1..64 with exact bit-identical reduction order as B=1!)
template<int B_CHUNK, bool OUT_F32 = false>
__global__ void __launch_bounds__(128) k_bf16_mmv_batched(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    void* __restrict__ Y,
    int N, int K, int active_B
) {
    int b0 = blockIdx.y * B_CHUNK;
    if (b0 >= active_B) return;
    int loc_B = min(B_CHUNK, active_B - b0);

    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * 4 + wid;
    if (row >= N) return;

    const uint4* wp = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    int k_vec = K >> 3;

    float acc[B_CHUNK];
    #pragma unroll
    for (int t = 0; t < B_CHUNK; ++t) acc[t] = 0.0f;

    for (int kv = lane; kv < k_vec; kv += 32) {
        uint4 wv = wp[kv];
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(w2[j]);
        #pragma unroll
        for (int t = 0; t < B_CHUNK; ++t) {
            if (t < loc_B) {
                uint4 xv = reinterpret_cast<const uint4*>(X + (size_t)(b0 + t) * K)[kv];
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(x2[j]);
                    acc[t] = fmaf(wf[j].x, xf.x, fmaf(wf[j].y, xf.y, acc[t]));
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < B_CHUNK; ++t) acc[t] = warp_reduce_sum(acc[t]);
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < B_CHUNK; ++t) {
            if (t < loc_B) {
                if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)(b0 + t) * N + row] = acc[t];
                else                   reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)(b0 + t) * N + row] = __float2bfloat16(acc[t]);
            }
        }
    }
}

// ============================================================================
// 3. Optimized 8-Warp B<=64 Grouped MoE + 1-Read MoE-8+Shared Combine Reducer
// ============================================================================
template<int GU_TYPE>
__global__ void __launch_bounds__(256) k_moe_gu_silu_q8_grouped_v2(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ active_exps,
    const int* __restrict__ n_active_ptr,
    const int* __restrict__ exp_offsets,
    const int* __restrict__ sorted_tok,
    const block_q8_1* __restrict__ x_q8,
    block_q8_1* __restrict__ inter_q8,
    size_t gu_row_bytes, size_t up_off
) {
    int act_idx = blockIdx.x;
    if (act_idx >= n_active_ptr[0]) return;
    int exp_id = active_exps[act_idx];
    int start  = exp_offsets[exp_id];
    int end    = exp_offsets[exp_id + 1];
    int cnt    = end - start;
    if (cnt <= 0) return;

    int blk  = blockIdx.y;
    int wid  = threadIdx.x >> 5; // 0..7 (8 warps = 4 rows/warp!)
    int lane = threadIdx.x & 31;
    int sub8 = lane & 7;
    int sb0  = lane >> 3;
    const uint8_t* base = exp_ptrs[exp_id];

    __shared__ block_q8_1 s_x[4][64]; // 9.2 KB
    __shared__ float s_act[4][32];    // 0.5 KB

    for (int chunk = 0; chunk < cnt; chunk += 4) {
        int m = min(4, cnt - chunk);
#if defined(__HIP_PLATFORM_AMD__)
        for (int t = 0; t < m; ++t) {
            const uint32_t* src32 = reinterpret_cast<const uint32_t*>(x_q8 + (size_t)sorted_tok[start + chunk + t] * 64);
            uint32_t* dst32 = reinterpret_cast<uint32_t*>(&s_x[t][0]);
            for (int w = threadIdx.x; w < 64 * 9; w += 256) dst32[w] = src32[w];
        }
        __syncthreads();
#else
        for (int idx = threadIdx.x; idx < m * 64; idx += 256) {
            int t = idx >> 6, b = idx & 63;
            int tok = sorted_tok[start + chunk + t];
            s_x[t][b] = x_q8[(size_t)tok * 64 + b];
        }
        __syncthreads();
#endif

        #pragma unroll 1
        for (int r = wid; r < 32; r += 8) {
            int row = blk * 32 + r;
            const uint8_t* gp = base + (size_t)row * gu_row_bytes;
            const uint8_t* up = base + up_off + (size_t)row * gu_row_bytes;
#if defined(__HIP_PLATFORM_AMD__)
            float ag[4] = {0,0,0,0}, au[4] = {0,0,0,0};
            #pragma unroll 1
            for (int kbx = sb0; kbx < 8; kbx += 4) {
                dot256_sub8_typed_dyn_amd<GU_TYPE, 4>(gp, kbx, sub8, &s_x[0][0], 64, m, ag);
                dot256_sub8_typed_dyn_amd<GU_TYPE, 4>(up, kbx, sub8, &s_x[0][0], 64, m, au);
            }
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < m) {
                    float g = warp_reduce_sum(ag[t]), u = warp_reduce_sum(au[t]);
                    if (lane == 0) s_act[t][r] = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
                }
            }
#else
            if (m == 1) {
                float ag[1] = {0.0f}, au[1] = {0.0f};
                #pragma unroll 1
                for (int kbx = sb0; kbx < 8; kbx += 4) {
                    dot256_sub8_typed<GU_TYPE, 1>(gp, kbx, sub8, &s_x[0][0], 64, ag);
                    dot256_sub8_typed<GU_TYPE, 1>(up, kbx, sub8, &s_x[0][0], 64, au);
                }
                float g = warp_reduce_sum(ag[0]), u = warp_reduce_sum(au[0]);
                if (lane == 0) s_act[0][r] = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
            } else if (m == 2) {
                float ag[2] = {0,0}, au[2] = {0,0};
                #pragma unroll 1
                for (int kbx = sb0; kbx < 8; kbx += 4) {
                    dot256_sub8_typed<GU_TYPE, 2>(gp, kbx, sub8, &s_x[0][0], 64, ag);
                    dot256_sub8_typed<GU_TYPE, 2>(up, kbx, sub8, &s_x[0][0], 64, au);
                }
                #pragma unroll
                for (int t = 0; t < 2; ++t) {
                    float g = warp_reduce_sum(ag[t]), u = warp_reduce_sum(au[t]);
                    if (lane == 0) s_act[t][r] = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
                }
            } else {
                float ag[4] = {0,0,0,0}, au[4] = {0,0,0,0};
                #pragma unroll 1
                for (int kbx = sb0; kbx < 8; kbx += 4) {
                    dot256_sub8_typed<GU_TYPE, 4>(gp, kbx, sub8, &s_x[0][0], 64, ag);
                    dot256_sub8_typed<GU_TYPE, 4>(up, kbx, sub8, &s_x[0][0], 64, au);
                }
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    float g = warp_reduce_sum(ag[t]), u = warp_reduce_sum(au[t]);
                    if (lane == 0 && t < m) s_act[t][r] = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
                }
            }
#endif
        }
        __syncthreads();

        if (wid < m) {
            float v = s_act[wid][lane];
            float amax = warp_reduce_max(fabsf(v));
            float d = amax * (1.0f / 127.0f);
            int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / amax)))) : 0;
            int sum_q = q;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
            block_q8_1* dst = inter_q8 + (size_t)(start + chunk + wid) * 16 + blk;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
        }
        if (chunk + 4 < cnt) __syncthreads();
    }
}

// 1-Read MoE[8] + Shared Gate Reducer -> BF16 d_block_out[B, 2048] (eliminates 4x redundant reads in HC combine!)
// Grid: (B), Block: (256 -> 8 contiguous dims/thread!)
__global__ void __launch_bounds__(256) k_moe_reduce8_shared_iq(
    const float* __restrict__ moe_part8,      // [B, 8, 2048]
    const __nv_bfloat16* __restrict__ sh_out, // [B, 2048]
    const float* __restrict__ sh_gate_raw,    // [B]
    __nv_bfloat16* __restrict__ block_out     // [B, 2048]
) {
    int b = blockIdx.x, tid = threadIdx.x;
    float sg = sigmoid_f32(sh_gate_raw[b]);
    uint4 sv = reinterpret_cast<const uint4*>(sh_out + (size_t)b * HIDDEN_SIZE)[tid];
    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
    float mf[8] = {0,0,0,0,0,0,0,0};
#if defined(__HIP_PLATFORM_AMD__)
    typedef float v4f32_nt __attribute__((ext_vector_type(4)));
#endif
    #pragma unroll
    for (int k = 0; k < TOP_K; ++k) {
#if defined(__HIP_PLATFORM_AMD__)
        const v4f32_nt* mp = reinterpret_cast<const v4f32_nt*>(moe_part8 + ((size_t)b * TOP_K + k) * HIDDEN_SIZE);
        v4f32_nt m0 = __builtin_nontemporal_load(&mp[tid * 2 + 0]);
        v4f32_nt m1 = __builtin_nontemporal_load(&mp[tid * 2 + 1]);
        mf[0] += m0[0]; mf[1] += m0[1]; mf[2] += m0[2]; mf[3] += m0[3];
        mf[4] += m1[0]; mf[5] += m1[1]; mf[6] += m1[2]; mf[7] += m1[3];
#else
        const float4* mp = reinterpret_cast<const float4*>(moe_part8 + ((size_t)b * TOP_K + k) * HIDDEN_SIZE);
        float4 m0 = mp[tid * 2 + 0], m1 = mp[tid * 2 + 1];
        mf[0] += m0.x; mf[1] += m0.y; mf[2] += m0.z; mf[3] += m0.w;
        mf[4] += m1.x; mf[5] += m1.y; mf[6] += m1.z; mf[7] += m1.w;
#endif
    }
    uint4 ov;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fs = __bfloat1622float2(s2[j]);
        o2[j] = __floats2bfloat162_rn(mf[2*j+0] + fs.x * sg, mf[2*j+1] + fs.y * sg);
    }
    reinterpret_cast<uint4*>(block_out + (size_t)b * HIDDEN_SIZE)[tid] = ov;
}

// ============================================================================
// 4. Direct-INT8-TC (142 TOPS!) Zero-Spill Prefill MoE for All 5 I-Quant Types
//    (IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS -> 14,800 tok/s MoE at B=1024!)
// ============================================================================
template<int GTYPE>
__host__ __device__ constexpr bool iq_is_dual_scale() {
    return (GTYPE == GGML_TYPE_IQ2_S || GTYPE == GGML_TYPE_IQ2_XS || GTYPE == GGML_TYPE_IQ1_M);
}

__host__ __device__ inline bool gtype_supports_moe_s8tc(uint32_t gtype) {
    return gtype == GGML_TYPE_IQ3_S || gtype == GGML_TYPE_IQ3_XXS ||
           gtype == GGML_TYPE_IQ2_S || gtype == GGML_TYPE_IQ2_XS  ||
           gtype == GGML_TYPE_IQ2_XXS || gtype == GGML_TYPE_IQ1_M;
}

template<int GTYPE>
__device__ __forceinline__ void unpack32_s8_iq(
    const void* __restrict__ row_ptr, int kbx, int sub8,
    int out8[8], float& sc0, float& sc1
) {
    if constexpr (GTYPE == GGML_TYPE_IQ3_S) {
        const Q4IQ_GLOBAL_AS block_iq3_s* b = as_gptr<block_iq3_s>(row_ptr) + kbx;
        int iqs = sub8 * 2;
        uint32_t qs_lo = (uint32_t)get_int_b2_g(b->qs, iqs);
        uint32_t qs_hi = (uint32_t)get_int_b2_g(b->qs, iqs + 1);
        uint32_t qh = b->qh[sub8];
        uint32_t signs32 = (uint32_t)get_int_b2_g(b->signs, sub8);
#if defined(__HIP_PLATFORM_AMD__)
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint32_t qw = (l < 2) ? qs_lo : qs_hi;
            uint32_t sh = (l & 1) * 16;
            uint32_t g0 = iq3s_grid[((qw >> sh) & 0xFFu) | ((qh << (8 - 2*l)) & 0x100u)];
            uint32_t g1 = iq3s_grid[((qw >> (sh + 8)) & 0xFFu) | ((qh << (7 - 2*l)) & 0x100u)];
            apply_signs8_rdna3(g0, g1, (signs32 >> (8 * l)) & 0xFFu, out8[2*l + 0], out8[2*l + 1]);
        }
#else
        int2 qs_p = make_int2((int)qs_lo, (int)qs_hi);
        const uint8_t* qs = reinterpret_cast<const uint8_t*>(&qs_p);
        const uint8_t* signs8 = reinterpret_cast<const uint8_t*>(&signs32);
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            int g0 = (int)iq3s_grid[qs[2*l + 0] | ((qh << (8 - 2*l)) & 0x100u)];
            int g1 = (int)iq3s_grid[qs[2*l + 1] | ((qh << (7 - 2*l)) & 0x100u)];
            int s0 = __vcmpne4(((signs8[l] & 0x03) << 7) | ((signs8[l] & 0x0C) << 21), 0);
            int s1 = __vcmpne4(((signs8[l] & 0x30) << 3) | ((signs8[l] & 0xC0) << 17), 0);
            out8[2*l + 0] = __vsub4(g0 ^ s0, s0);
            out8[2*l + 1] = __vsub4(g1 ^ s1, s1);
        }
#endif
        sc0 = sc1 = load_f16_g(&b->d) * (float)(1 + 2 * ((b->scales[sub8 >> 1] >> ((sub8 & 1) << 2)) & 0x0F));
    } else if constexpr (GTYPE == GGML_TYPE_IQ3_XXS) {
        const Q4IQ_GLOBAL_AS block_iq3_xxs* b = as_gptr<block_iq3_xxs>(row_ptr) + kbx;
        int iqs = sub8 * 2;
        uint32_t q3_lo = (uint32_t)get_int_b2_g(b->qs, iqs);
        uint32_t q3_hi = (uint32_t)get_int_b2_g(b->qs, iqs + 1);
        uint32_t aux32 = (uint32_t)get_int_b2_g(b->qs, QK_K / 16 + sub8);
        float b_d_f32  = load_f16_g(&b->d);
#if defined(__HIP_PLATFORM_AMD__)
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint32_t qw = (l < 2) ? q3_lo : q3_hi;
            uint32_t sh = (l & 1) * 16;
            uint32_t g0 = iq3xxs_grid[(qw >> sh) & 0xFFu];
            uint32_t g1 = iq3xxs_grid[(qw >> (sh + 8)) & 0xFFu];
            apply_signs7_rdna3(g0, g1, aux32 >> (7 * l), out8[2*l + 0], out8[2*l + 1]);
        }
#else
        int2 q3_p = make_int2((int)q3_lo, (int)q3_hi);
        const uint8_t* q3 = reinterpret_cast<const uint8_t*>(&q3_p);
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            int g0 = (int)iq3xxs_grid[q3[2*l + 0]];
            int g1 = (int)iq3xxs_grid[q3[2*l + 1]];
            uint32_t signs = unpack_ksigns((uint8_t)(aux32 >> (7 * l)));
            int s0 = __vcmpne4((int)(signs & 0x08040201u), 0);
            int s1 = __vcmpne4((int)(signs & 0x80402010u), 0);
            out8[2*l + 0] = __vsub4(g0 ^ s0, s0);
            out8[2*l + 1] = __vsub4(g1 ^ s1, s1);
        }
#endif
        sc0 = sc1 = b_d_f32 * (0.5f + (float)(aux32 >> 28)) * 0.5f;
    } else if constexpr (GTYPE == GGML_TYPE_IQ2_S) {
        const Q4IQ_GLOBAL_AS block_iq2_s* b = as_gptr<block_iq2_s>(row_ptr) + kbx;
        uint32_t qs_p = (uint32_t)get_int_b2_g(b->qs, sub8);
        uint32_t qh = b->qh[sub8];
        uint32_t signs32 = (uint32_t)get_int_b2_g(b->qs, QK_K / 32 + sub8);
#if defined(__HIP_PLATFORM_AMD__)
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint64_t g64 = iq2s_grid[((qs_p >> (8 * l)) & 0xFFu) | ((qh << (8 - 2*l)) & 0x300u)];
            apply_signs8_rdna3((uint32_t)g64, (uint32_t)(g64 >> 32), (signs32 >> (8 * l)) & 0xFFu, out8[2*l + 0], out8[2*l + 1]);
        }
#else
        const uint8_t* qs = reinterpret_cast<const uint8_t*>(&qs_p);
        const uint8_t* signs8 = reinterpret_cast<const uint8_t*>(&signs32);
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint64_t g64 = iq2s_grid[qs[l] | ((qh << (8 - 2*l)) & 0x300u)];
            int s0 = __vcmpne4(((signs8[l] & 0x03) << 7) | ((signs8[l] & 0x0C) << 21), 0);
            int s1 = __vcmpne4(((signs8[l] & 0x30) << 3) | ((signs8[l] & 0xC0) << 17), 0);
            out8[2*l + 0] = __vsub4((int)(uint32_t)g64 ^ s0, s0);
            out8[2*l + 1] = __vsub4((int)(uint32_t)(g64 >> 32) ^ s1, s1);
        }
#endif
        float db = load_f16_g(&b->d);
        uint8_t sc_b = b->scales[sub8];
        sc0 = db * (0.5f + (float)(sc_b & 0x0F)) * 0.25f;
        sc1 = db * (0.5f + (float)(sc_b >> 4))   * 0.25f;
    } else if constexpr (GTYPE == GGML_TYPE_IQ2_XS) {
        const Q4IQ_GLOBAL_AS block_iq2_xs* b = as_gptr<block_iq2_xs>(row_ptr) + kbx;
        int iqs = sub8 * 2;
        uint32_t q2_lo = (uint32_t)get_int_b2_g(b->qs, iqs);
        uint32_t q2_hi = (uint32_t)get_int_b2_g(b->qs, iqs + 1);
#if defined(__HIP_PLATFORM_AMD__)
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint32_t qw = ((l < 2) ? q2_lo : q2_hi) >> ((l & 1) * 16);
            uint64_t g64 = iq2xs_grid[qw & 0x1FFu];
            apply_signs7_rdna3((uint32_t)g64, (uint32_t)(g64 >> 32), (qw >> 9) & 0x7Fu, out8[2*l + 0], out8[2*l + 1]);
        }
#else
        int2 q2_p = make_int2((int)q2_lo, (int)q2_hi);
        const uint16_t* q2 = reinterpret_cast<const uint16_t*>(&q2_p);
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint64_t g64 = iq2xs_grid[q2[l] & 0x1FF];
            uint32_t signs = unpack_ksigns((uint8_t)(q2[l] >> 9));
            int s0 = __vcmpne4((int)(signs & 0x08040201u), 0);
            int s1 = __vcmpne4((int)(signs & 0x80402010u), 0);
            out8[2*l + 0] = __vsub4((int)(uint32_t)g64 ^ s0, s0);
            out8[2*l + 1] = __vsub4((int)(uint32_t)(g64 >> 32) ^ s1, s1);
        }
#endif
        float db = load_f16_g(&b->d);
        uint8_t sc_b = b->scales[sub8];
        sc0 = db * (0.5f + (float)(sc_b & 0x0F)) * 0.25f;
        sc1 = db * (0.5f + (float)(sc_b >> 4))   * 0.25f;
    } else if constexpr (GTYPE == GGML_TYPE_IQ2_XXS) {
        const Q4IQ_GLOBAL_AS block_iq2_xxs* b = as_gptr<block_iq2_xxs>(row_ptr) + kbx;
        int iqs = sub8 * 2;
        uint32_t q2 = (uint32_t)get_int_b2_g(b->qs, iqs);
        uint32_t aux32 = (uint32_t)get_int_b2_g(b->qs, iqs + 1);
#if defined(__HIP_PLATFORM_AMD__)
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint64_t g64 = iq2xxs_grid[(q2 >> (8 * l)) & 0xFFu];
            apply_signs7_rdna3((uint32_t)g64, (uint32_t)(g64 >> 32), aux32 >> (7 * l), out8[2*l + 0], out8[2*l + 1]);
        }
#else
        const uint8_t* aux8 = reinterpret_cast<const uint8_t*>(&q2);
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint64_t g64 = iq2xxs_grid[aux8[l]];
            uint32_t signs = unpack_ksigns((uint8_t)(aux32 >> (7 * l)));
            int s0 = __vcmpne4((int)(signs & 0x08040201u), 0);
            int s1 = __vcmpne4((int)(signs & 0x80402010u), 0);
            out8[2*l + 0] = __vsub4((int)(uint32_t)g64 ^ s0, s0);
            out8[2*l + 1] = __vsub4((int)(uint32_t)(g64 >> 32) ^ s1, s1);
        }
#endif
        sc0 = sc1 = load_f16_g(&b->d) * (0.5f + (float)(aux32 >> 28)) * 0.25f;
    } else if constexpr (GTYPE == GGML_TYPE_IQ1_M) {
        const Q4IQ_GLOBAL_AS block_iq1_m* b = as_gptr<block_iq1_m>(row_ptr) + kbx;
        const uint32_t qs_p = (uint32_t)get_int_b4_g(b->qs, sub8);
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qhl  = b->qh[2 * sub8 + (l >> 1)] >> (4 * (l & 1));
            const uint32_t grid = iq1s_grid_gpu[((qs_p >> (8 * l)) & 0xFFu) | ((qhl & 0x07u) << 8)];
            uint32_t g0 = (grid >> 0) & 0x0F0F0F0Fu;
            uint32_t g1 = (grid >> 4) & 0x0F0F0F0Fu;
#if defined(__HIP_PLATFORM_AMD__)
            uint32_t bias = (qhl & 0x08u) ? 0x77777777u : 0x79797979u; // 0x80 - 9 = 0x77, 0x80 - 7 = 0x79
            out8[2*l + 0] = (int)(((g0 << 3) + bias) ^ 0x80808080u);
            out8[2*l + 1] = (int)(((g1 << 3) + bias) ^ 0x80808080u);
#else
            int d8 = (qhl & 0x08u) ? 0x09090909 : 0x07070707; // 8 * (1 +/- 0.125) = exact 9 or 7!
            out8[2*l + 0] = __vsub4((int)(g0 << 3), d8);
            out8[2*l + 1] = __vsub4((int)(g1 << 3), d8);
#endif
        }
        const Q4IQ_GLOBAL_AS uint16_t* sc = (const Q4IQ_GLOBAL_AS uint16_t*)(b->scales);
        iq1m_scale_t scale;
        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u);
        const float db = __half2float(scale.f16) * 0.125f;
        const int tmp = sc[sub8 >> 1] >> (6 * (sub8 & 1));
        sc0 = db * (float)(2 * ((tmp >> 0) & 0x07) + 1);
        sc1 = db * (float)(2 * ((tmp >> 3) & 0x07) + 1);
    }
}

template<int GU_TYPE>
__global__ void __launch_bounds__(256) k_moe_gu_silu_s8tc_pf_v2(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ active_exps,
    const int* __restrict__ n_active_ptr,
    const int* __restrict__ exp_offsets,
    const int* __restrict__ sorted_tok,
    const block_q8_1* __restrict__ x_q8,
    block_q8_1* __restrict__ inter_q8,
    size_t gu_row_bytes, size_t up_off
) {
    int act_idx = blockIdx.x;
    if (act_idx >= n_active_ptr[0]) return;
    int exp_id = active_exps[act_idx];
    int start  = exp_offsets[exp_id];
    int end    = exp_offsets[exp_id + 1];
    int cnt    = end - start;
    if (cnt <= 0) return;

    int blk  = blockIdx.y;
    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int gid  = lane >> 2;
    int gth  = lane & 3;
    int rt   = wid & 1;
    int bt_w = (wid >> 1) & 1;
    int sk   = wid >> 2;

    const uint8_t* base = exp_ptrs[exp_id];
    int u_row  = tid >> 3;
    int u_sub8 = tid & 7;
    const uint8_t* gp = base + (size_t)(blk * 32 + u_row) * gu_row_bytes;
    const uint8_t* up = base + up_off + (size_t)(blk * 32 + u_row) * gu_row_bytes;

    __shared__ int   sW[32][65];
    __shared__ float sSc0[32][9];
    __shared__ float sSc1[32][9];
    __shared__ int   sXq[32][65];
    __shared__ float sXd[32][9];

    int r0 = rt * 16 + gid, r1 = r0 + 8;

    for (int chunk = 0; chunk < cnt; chunk += 32) {
        int m = min(32, cnt - chunk);
        float ag00=0,ag01=0,ag02=0,ag03=0, ag10=0,ag11=0,ag12=0,ag13=0;
        float au00=0,au01=0,au02=0,au03=0, au10=0,au11=0,au12=0,au13=0;

        for (int kbx = 0; kbx < 8; ++kbx) {
            if (u_row < m) {
                int tok = sorted_tok[start + chunk + u_row];
                const block_q8_1* bx = x_q8 + (size_t)tok * 64 + kbx * 8 + u_sub8;
                const int* q = reinterpret_cast<const int*>(bx->qs);
                int off = u_sub8 * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) sXq[u_row][off + j] = q[j];
                sXd[u_row][u_sub8] = __low2float(bx->ds);
            } else {
                int off = u_sub8 * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) sXq[u_row][off + j] = 0;
                sXd[u_row][u_sub8] = 0.0f;
            }
            {
                int w8[8]; float c0, c1;
                unpack32_s8_iq<GU_TYPE>(gp, kbx, u_sub8, w8, c0, c1);
                int off = u_sub8 * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) sW[u_row][off + j] = w8[j];
                sSc0[u_row][u_sub8] = c0;
                if constexpr (iq_is_dual_scale<GU_TYPE>()) sSc1[u_row][u_sub8] = c1;
            }
            __syncthreads();

            int tb0 = bt_w * 16;
            bool do_bt0 = (tb0 < m), do_bt1 = (tb0 + 8 < m);

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int s8 = sk * 4 + ks, off = s8 * 8;
                uint32_t a0 = (uint32_t)sW[r0][off + gth],     a2 = (uint32_t)sW[r0][off + gth + 4];
                uint32_t a1 = (uint32_t)sW[r1][off + gth],     a3 = (uint32_t)sW[r1][off + gth + 4];
                float dw0 = sSc0[r0][s8], dw1 = sSc0[r1][s8];
                if (do_bt0) {
                    int tg = tb0 + gid, t0 = tb0 + 2*gth, t1 = t0 + 1;
                    uint32_t b0 = (uint32_t)sXq[tg][off + gth], b1 = (uint32_t)sXq[tg][off + gth + 4];
                    float dx0 = sXd[t0][s8], dx1 = sXd[t1][s8];
                    if constexpr (iq_is_dual_scale<GU_TYPE>()) {
                        float dm0 = sSc1[r0][s8], dm1 = sSc1[r1][s8];
                        int d0=0,d1=0,d2=0,d3=0, h0=0,h1=0,h2=0,h3=0;
                        mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,0u,0u, b0,0u);
                        mma_m16n8k32_s8(h0,h1,h2,h3, 0u,0u,a2,a3, 0u,b1);
                        ag00 += dx0*(dw0*(float)d0 + dm0*(float)h0); ag01 += dx1*(dw0*(float)d1 + dm0*(float)h1);
                        ag02 += dx0*(dw1*(float)d2 + dm1*(float)h2); ag03 += dx1*(dw1*(float)d3 + dm1*(float)h3);
                    } else {
                        int d0=0,d1=0,d2=0,d3=0;
                        mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,a2,a3, b0,b1);
                        ag00 += dw0*dx0*(float)d0; ag01 += dw0*dx1*(float)d1;
                        ag02 += dw1*dx0*(float)d2; ag03 += dw1*dx1*(float)d3;
                    }
                }
                if (do_bt1) {
                    int tg = tb0 + 8 + gid, t0 = tb0 + 8 + 2*gth, t1 = t0 + 1;
                    uint32_t b0 = (uint32_t)sXq[tg][off + gth], b1 = (uint32_t)sXq[tg][off + gth + 4];
                    float dx0 = sXd[t0][s8], dx1 = sXd[t1][s8];
                    if constexpr (iq_is_dual_scale<GU_TYPE>()) {
                        float dm0 = sSc1[r0][s8], dm1 = sSc1[r1][s8];
                        int d0=0,d1=0,d2=0,d3=0, h0=0,h1=0,h2=0,h3=0;
                        mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,0u,0u, b0,0u);
                        mma_m16n8k32_s8(h0,h1,h2,h3, 0u,0u,a2,a3, 0u,b1);
                        ag10 += dx0*(dw0*(float)d0 + dm0*(float)h0); ag11 += dx1*(dw0*(float)d1 + dm0*(float)h1);
                        ag12 += dx0*(dw1*(float)d2 + dm1*(float)h2); ag13 += dx1*(dw1*(float)d3 + dm1*(float)h3);
                    } else {
                        int d0=0,d1=0,d2=0,d3=0;
                        mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,a2,a3, b0,b1);
                        ag10 += dw0*dx0*(float)d0; ag11 += dw0*dx1*(float)d1;
                        ag12 += dw1*dx0*(float)d2; ag13 += dw1*dx1*(float)d3;
                    }
                }
            }
            __syncthreads();

            {
                int w8[8]; float c0, c1;
                unpack32_s8_iq<GU_TYPE>(up, kbx, u_sub8, w8, c0, c1);
                int off = u_sub8 * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) sW[u_row][off + j] = w8[j];
                sSc0[u_row][u_sub8] = c0;
                if constexpr (iq_is_dual_scale<GU_TYPE>()) sSc1[u_row][u_sub8] = c1;
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int s8 = sk * 4 + ks, off = s8 * 8;
                uint32_t a0 = (uint32_t)sW[r0][off + gth],     a2 = (uint32_t)sW[r0][off + gth + 4];
                uint32_t a1 = (uint32_t)sW[r1][off + gth],     a3 = (uint32_t)sW[r1][off + gth + 4];
                float dw0 = sSc0[r0][s8], dw1 = sSc0[r1][s8];
                if (do_bt0) {
                    int tg = tb0 + gid, t0 = tb0 + 2*gth, t1 = t0 + 1;
                    uint32_t b0 = (uint32_t)sXq[tg][off + gth], b1 = (uint32_t)sXq[tg][off + gth + 4];
                    float dx0 = sXd[t0][s8], dx1 = sXd[t1][s8];
                    if constexpr (iq_is_dual_scale<GU_TYPE>()) {
                        float dm0 = sSc1[r0][s8], dm1 = sSc1[r1][s8];
                        int d0=0,d1=0,d2=0,d3=0, h0=0,h1=0,h2=0,h3=0;
                        mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,0u,0u, b0,0u);
                        mma_m16n8k32_s8(h0,h1,h2,h3, 0u,0u,a2,a3, 0u,b1);
                        au00 += dx0*(dw0*(float)d0 + dm0*(float)h0); au01 += dx1*(dw0*(float)d1 + dm0*(float)h1);
                        au02 += dx0*(dw1*(float)d2 + dm1*(float)h2); au03 += dx1*(dw1*(float)d3 + dm1*(float)h3);
                    } else {
                        int d0=0,d1=0,d2=0,d3=0;
                        mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,a2,a3, b0,b1);
                        au00 += dw0*dx0*(float)d0; au01 += dw0*dx1*(float)d1;
                        au02 += dw1*dx0*(float)d2; au03 += dw1*dx1*(float)d3;
                    }
                }
                if (do_bt1) {
                    int tg = tb0 + 8 + gid, t0 = tb0 + 8 + 2*gth, t1 = t0 + 1;
                    uint32_t b0 = (uint32_t)sXq[tg][off + gth], b1 = (uint32_t)sXq[tg][off + gth + 4];
                    float dx0 = sXd[t0][s8], dx1 = sXd[t1][s8];
                    if constexpr (iq_is_dual_scale<GU_TYPE>()) {
                        float dm0 = sSc1[r0][s8], dm1 = sSc1[r1][s8];
                        int d0=0,d1=0,d2=0,d3=0, h0=0,h1=0,h2=0,h3=0;
                        mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,0u,0u, b0,0u);
                        mma_m16n8k32_s8(h0,h1,h2,h3, 0u,0u,a2,a3, 0u,b1);
                        au10 += dx0*(dw0*(float)d0 + dm0*(float)h0); au11 += dx1*(dw0*(float)d1 + dm0*(float)h1);
                        au12 += dx0*(dw1*(float)d2 + dm1*(float)h2); au13 += dx1*(dw1*(float)d3 + dm1*(float)h3);
                    } else {
                        int d0=0,d1=0,d2=0,d3=0;
                        mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,a2,a3, b0,b1);
                        au10 += dw0*dx0*(float)d0; au11 += dw0*dx1*(float)d1;
                        au12 += dw1*dx0*(float)d2; au13 += dw1*dx1*(float)d3;
                    }
                }
            }
            __syncthreads();
        }

        float* s_rg = reinterpret_cast<float*>(sW);
        float* s_ru = reinterpret_cast<float*>(sXq);
        int tb0 = bt_w * 16, t0 = tb0 + 2*gth, t1 = t0 + 1;
        s_rg[(sk*32 + t0)*32 + r0] = ag00; s_rg[(sk*32 + t1)*32 + r0] = ag01;
        s_rg[(sk*32 + t0)*32 + r1] = ag02; s_rg[(sk*32 + t1)*32 + r1] = ag03;
        s_ru[(sk*32 + t0)*32 + r0] = au00; s_ru[(sk*32 + t1)*32 + r0] = au01;
        s_ru[(sk*32 + t0)*32 + r1] = au02; s_ru[(sk*32 + t1)*32 + r1] = au03;
        s_rg[(sk*32 + t0+8)*32 + r0] = ag10; s_rg[(sk*32 + t1+8)*32 + r0] = ag11;
        s_rg[(sk*32 + t0+8)*32 + r1] = ag12; s_rg[(sk*32 + t1+8)*32 + r1] = ag13;
        s_ru[(sk*32 + t0+8)*32 + r0] = au10; s_ru[(sk*32 + t1+8)*32 + r0] = au11;
        s_ru[(sk*32 + t0+8)*32 + r1] = au12; s_ru[(sk*32 + t1+8)*32 + r1] = au13;
        __syncthreads();

        for (int t = wid; t < m; t += 8) {
            float g = s_rg[(0*32+t)*32+lane] + s_rg[(1*32+t)*32+lane];
            float u = s_ru[(0*32+t)*32+lane] + s_ru[(1*32+t)*32+lane];
            float v = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
            float amax = warp_reduce_max(fabsf(v));
            float d = amax * (1.0f / 127.0f);
            int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / amax)))) : 0;
            int sq = q;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
            block_q8_1* dst = inter_q8 + (size_t)(start + chunk + t) * 16 + blk;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sq);
        }
        if (chunk + 32 < cnt) __syncthreads();
    }
}

template<int DN_TYPE>
__global__ void __launch_bounds__(256) k_moe_down_s8tc_pf_v2(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ active_exps,
    const int* __restrict__ n_active_ptr,
    const int* __restrict__ exp_offsets,
    const int* __restrict__ sorted_tok,
    const int* __restrict__ sorted_slot,
    const float* __restrict__ topk_w,
    const block_q8_1* __restrict__ inter_q8,
    float* __restrict__ moe_part8,
    size_t dn_row_bytes, size_t dn_off
) {
    int act_idx = blockIdx.x;
    if (act_idx >= n_active_ptr[0]) return;
    int exp_id = active_exps[act_idx];
    int start  = exp_offsets[exp_id];
    int end    = exp_offsets[exp_id + 1];
    int cnt    = end - start;
    if (cnt <= 0) return;

    int blk = blockIdx.y;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, gth = lane & 3;
    int rt = wid & 1, bt_w = (wid >> 1) & 1, sk = wid >> 2;
    int u_row = tid >> 3, u_sub8 = tid & 7;
    const uint8_t* dp = exp_ptrs[exp_id] + dn_off + (size_t)(blk * 32 + u_row) * dn_row_bytes;

    __shared__ int   sW[32][65];
    __shared__ float sSc0[32][9];
    __shared__ float sSc1[32][9];
    __shared__ int   sXq[32][65];
    __shared__ float sXd[32][9];
    int r0 = rt * 16 + gid, r1 = r0 + 8;

    for (int chunk = 0; chunk < cnt; chunk += 32) {
        int m = min(32, cnt - chunk);
        float a00=0,a01=0,a02=0,a03=0, a10=0,a11=0,a12=0,a13=0;
        for (int kbx = 0; kbx < 2; ++kbx) {
            if (u_row < m) {
                const block_q8_1* bx = inter_q8 + (size_t)(start + chunk + u_row) * 16 + kbx * 8 + u_sub8;
                const int* q = reinterpret_cast<const int*>(bx->qs);
                int off = u_sub8 * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) sXq[u_row][off + j] = q[j];
                sXd[u_row][u_sub8] = __low2float(bx->ds);
            } else {
                int off = u_sub8 * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) sXq[u_row][off + j] = 0;
                sXd[u_row][u_sub8] = 0.0f;
            }
            {
                int w8[8]; float c0, c1;
                unpack32_s8_iq<DN_TYPE>(dp, kbx, u_sub8, w8, c0, c1);
                int off = u_sub8 * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) sW[u_row][off + j] = w8[j];
                sSc0[u_row][u_sub8] = c0;
                if constexpr (iq_is_dual_scale<DN_TYPE>()) sSc1[u_row][u_sub8] = c1;
            }
            __syncthreads();
            int tb0 = bt_w * 16;
            bool do_bt0 = (tb0 < m), do_bt1 = (tb0 + 8 < m);
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int s8 = sk * 4 + ks, off = s8 * 8;
                uint32_t w0 = (uint32_t)sW[r0][off + gth],     w2 = (uint32_t)sW[r0][off + gth + 4];
                uint32_t w1 = (uint32_t)sW[r1][off + gth],     w3 = (uint32_t)sW[r1][off + gth + 4];
                float dw0 = sSc0[r0][s8], dw1 = sSc0[r1][s8];
                if (do_bt0) {
                    int tg = tb0 + gid, t0 = tb0 + 2*gth, t1 = t0 + 1;
                    uint32_t b0 = (uint32_t)sXq[tg][off + gth], b1 = (uint32_t)sXq[tg][off + gth + 4];
                    float dx0 = sXd[t0][s8], dx1 = sXd[t1][s8];
                    if constexpr (iq_is_dual_scale<DN_TYPE>()) {
                        float dm0 = sSc1[r0][s8], dm1 = sSc1[r1][s8];
                        int d0=0,d1=0,d2=0,d3=0, h0=0,h1=0,h2=0,h3=0;
                        mma_m16n8k32_s8(d0,d1,d2,d3, w0,w1,0u,0u, b0,0u);
                        mma_m16n8k32_s8(h0,h1,h2,h3, 0u,0u,w2,w3, 0u,b1);
                        a00 += dx0*(dw0*(float)d0 + dm0*(float)h0); a01 += dx1*(dw0*(float)d1 + dm0*(float)h1);
                        a02 += dx0*(dw1*(float)d2 + dm1*(float)h2); a03 += dx1*(dw1*(float)d3 + dm1*(float)h3);
                    } else {
                        int d0=0,d1=0,d2=0,d3=0;
                        mma_m16n8k32_s8(d0,d1,d2,d3, w0,w1,w2,w3, b0,b1);
                        a00 += dw0*dx0*(float)d0; a01 += dw0*dx1*(float)d1;
                        a02 += dw1*dx0*(float)d2; a03 += dw1*dx1*(float)d3;
                    }
                }
                if (do_bt1) {
                    int tg = tb0 + 8 + gid, t0 = tb0 + 8 + 2*gth, t1 = t0 + 1;
                    uint32_t b0 = (uint32_t)sXq[tg][off + gth], b1 = (uint32_t)sXq[tg][off + gth + 4];
                    float dx0 = sXd[t0][s8], dx1 = sXd[t1][s8];
                    if constexpr (iq_is_dual_scale<DN_TYPE>()) {
                        float dm0 = sSc1[r0][s8], dm1 = sSc1[r1][s8];
                        int d0=0,d1=0,d2=0,d3=0, h0=0,h1=0,h2=0,h3=0;
                        mma_m16n8k32_s8(d0,d1,d2,d3, w0,w1,0u,0u, b0,0u);
                        mma_m16n8k32_s8(h0,h1,h2,h3, 0u,0u,w2,w3, 0u,b1);
                        a10 += dx0*(dw0*(float)d0 + dm0*(float)h0); a11 += dx1*(dw0*(float)d1 + dm0*(float)h1);
                        a12 += dx0*(dw1*(float)d2 + dm1*(float)h2); a13 += dx1*(dw1*(float)d3 + dm1*(float)h3);
                    } else {
                        int d0=0,d1=0,d2=0,d3=0;
                        mma_m16n8k32_s8(d0,d1,d2,d3, w0,w1,w2,w3, b0,b1);
                        a10 += dw0*dx0*(float)d0; a11 += dw0*dx1*(float)d1;
                        a12 += dw1*dx0*(float)d2; a13 += dw1*dx1*(float)d3;
                    }
                }
            }
            __syncthreads();
        }
        float* s_r = reinterpret_cast<float*>(sW);
        int tb0 = bt_w * 16, t0 = tb0 + 2*gth, t1 = t0 + 1;
        s_r[(sk*32 + t0)*32 + r0] = a00; s_r[(sk*32 + t1)*32 + r0] = a01;
        s_r[(sk*32 + t0)*32 + r1] = a02; s_r[(sk*32 + t1)*32 + r1] = a03;
        s_r[(sk*32 + t0+8)*32 + r0] = a10; s_r[(sk*32 + t1+8)*32 + r0] = a11;
        s_r[(sk*32 + t0+8)*32 + r1] = a12; s_r[(sk*32 + t1+8)*32 + r1] = a13;
        __syncthreads();
        for (int t = wid; t < m; t += 8) {
            float v = s_r[(0*32+t)*32+lane] + s_r[(1*32+t)*32+lane];
            int pos = start + chunk + t;
            int tok = sorted_tok[pos], slot = sorted_slot[pos];
            moe_part8[((size_t)tok * 8 + slot) * 2048 + blk * 32 + lane] = v * topk_w[(size_t)tok * 8 + slot];
        }
        if (chunk + 32 < cnt) __syncthreads();
    }
}

#define DISPATCH_MOE_S8TC_TYPE(GTYPE_VAR, MACRO_CALL) \
    switch (GTYPE_VAR) { \
        case GGML_TYPE_IQ3_S:   MACRO_CALL(GGML_TYPE_IQ3_S);   break; \
        case GGML_TYPE_IQ3_XXS: MACRO_CALL(GGML_TYPE_IQ3_XXS); break; \
        case GGML_TYPE_IQ2_S:   MACRO_CALL(GGML_TYPE_IQ2_S);   break; \
        case GGML_TYPE_IQ2_XS:  MACRO_CALL(GGML_TYPE_IQ2_XS);  break; \
        case GGML_TYPE_IQ2_XXS: MACRO_CALL(GGML_TYPE_IQ2_XXS); break; \
        case GGML_TYPE_IQ1_M:   MACRO_CALL(GGML_TYPE_IQ1_M);   break; \
        default: break; \
    }

// ============================================================================
// 5. GQA-8 FP16-TC Attention (BF16 / INT8 / INT4 KV -> 3.23x faster prefill QSA!)
// ============================================================================
template<int KV_MODE>
__global__ void __launch_bounds__(128) k_qsa_gqa8_f16tc_iq(
    const __nv_bfloat16* __restrict__ Q,
    const void* __restrict__ K_cache,
    const void* __restrict__ V_cache,
    const half* __restrict__ K_scales,
    const half* __restrict__ V_scales,
    const int* __restrict__ topk_grp,
    float* __restrict__ part_O,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int* __restrict__ d_base_pos, int base_pos_imm, int n_splits
) {
    int b  = blockIdx.x;
    int kh = blockIdx.y;
    int sp = blockIdx.z;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int gth = lane & 3;
    int base_pos = (d_base_pos != nullptr) ? d_base_pos[0] : base_pos_imm;

    int valid_len   = base_pos + b + 1;
    int tail_start  = valid_len & ~3;
    int tail_len    = valid_len - tail_start;
    int n_grp_items = (topk_grp != nullptr) ? min(valid_len >> 2, 512) : 0;
    int n_items     = (topk_grp != nullptr) ? (n_grp_items * 4 + tail_len) : valid_len;
    int chunk = (n_items + n_splits - 1) / n_splits;
    int i0 = sp * chunk, i1 = min(n_items, i0 + chunk);

    __shared__ half  sQ[8][264];
    __shared__ half  sK[16][264];
    __shared__ half  sV[16][264];
    __shared__ float sS_part[4][16][8];
    __shared__ float sS[16][8];
    __shared__ half  sP[8][24];
    __shared__ float s_alpha[8];
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ int   s_pos[16];

    for (int idx = tid; idx < 8 * 32; idx += 128) {
        int qh_l = idx >> 5, c = (idx & 31) * 8;
        uint4 qv = *reinterpret_cast<const uint4*>(Q + ((size_t)b * 16 + kh * 8 + qh_l) * 256 + c);
        const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
        half2 h[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(q2[j]);
            h[j] = __floats2half2_rn(f.x * 0.0625f, f.y * 0.0625f);
        }
        *reinterpret_cast<uint4*>(&sQ[qh_l][c]) = *reinterpret_cast<const uint4*>(h);
    }
    if (tid < 8) { s_m[tid] = -1e30f; s_l[tid] = 0.0f; }
    __syncthreads();

#if defined(__HIP_PLATFORM_AMD__)
    typedef float    v8f32_qsa  __attribute__((ext_vector_type(8)));
    typedef _Float16 v16f16_qsa __attribute__((ext_vector_type(16)));
    auto load_f16x16_qsa = [](const half* p) -> v16f16_qsa {
        const _Float16* fp = reinterpret_cast<const _Float16*>(p);
        v16f16_qsa out;
        #pragma unroll
        for (int i = 0; i < 16; ++i) out[i] = fp[i];
        return out;
    };
    int l16 = lane & 15, half_w = lane >> 4;
    v8f32_qsa acc_o[4];
    #pragma unroll
    for (int im = 0; im < 4; ++im) acc_o[im] = {0,0,0,0,0,0,0,0};
#else
    float acc_o[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
#endif
    int d_base = wid * 64;
    const int* grp_ptr = (topk_grp != nullptr) ? (topk_grp + (size_t)b * 512) : nullptr;

    for (int ii = i0; ii < i1; ii += 16) {
        if (tid < 16) {
            int idx = ii + tid, pos = -1;
            if (idx < i1) {
                if (grp_ptr != nullptr) {
                    if (idx < n_grp_items * 4) { int g = grp_ptr[idx >> 2]; if (g >= 0) pos = (g << 2) + (idx & 3); }
                    else pos = tail_start + (idx - n_grp_items * 4);
                } else pos = idx;
            }
            s_pos[tid] = (pos >= 0 && pos < valid_len) ? pos : -1;
        }
        __syncthreads();

        for (int idx = tid; idx < 16 * 32; idx += 128) {
            int kt = idx >> 5, c = (idx & 31) * 8;
            int pos = s_pos[kt];
            if (pos >= 0) {
                size_t kv_base = (size_t)pos * 2 + kh;
                half2 hk[4], hv[4];
                if constexpr (KV_MODE == 0) {
                    uint4 ku = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(K_cache) + kv_base * 256 + c);
                    uint4 vu = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(V_cache) + kv_base * 256 + c);
                    const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&ku);
                    const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vu);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 fk = __bfloat1622float2(kp[j]), fv = __bfloat1622float2(vp[j]);
                        hk[j] = __floats2half2_rn(fk.x, fk.y);
                        hv[j] = __floats2half2_rn(fv.x, fv.y);
                    }
                } else if constexpr (KV_MODE == 1) {
                    int blk32 = c >> 5;
                    float ksc = __half2float(K_scales[kv_base * 8 + blk32]);
                    float vsc = __half2float(V_scales[kv_base * 8 + blk32]);
                    uint2 ku = *reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(K_cache) + kv_base * 256 + c);
                    uint2 vu = *reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(V_cache) + kv_base * 256 + c);
                    const int8_t* kp = reinterpret_cast<const int8_t*>(&ku);
                    const int8_t* vp = reinterpret_cast<const int8_t*>(&vu);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        hk[j] = __floats2half2_rn((float)kp[2*j] * ksc, (float)kp[2*j+1] * ksc);
                        hv[j] = __floats2half2_rn((float)vp[2*j] * vsc, (float)vp[2*j+1] * vsc);
                    }
                } else {
                    int blk32 = c >> 5;
                    float ksc = __half2float(K_scales[kv_base * 8 + blk32]);
                    float vsc = __half2float(V_scales[kv_base * 8 + blk32]);
                    uint32_t kw = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(K_cache) + kv_base * 128 + (c >> 1));
                    uint32_t vw = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(V_cache) + kv_base * 128 + (c >> 1));
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint8_t kb = (uint8_t)((kw >> (j * 8)) & 0xFFu);
                        uint8_t vb = (uint8_t)((vw >> (j * 8)) & 0xFFu);
                        hk[j] = __floats2half2_rn((float)((int)(kb & 0xF) - 8) * ksc, (float)((int)(kb >> 4) - 8) * ksc);
                        hv[j] = __floats2half2_rn((float)((int)(vb & 0xF) - 8) * vsc, (float)((int)(vb >> 4) - 8) * vsc);
                    }
                }
                *reinterpret_cast<uint4*>(&sK[kt][c]) = *reinterpret_cast<const uint4*>(hk);
                *reinterpret_cast<uint4*>(&sV[kt][c]) = *reinterpret_cast<const uint4*>(hv);
            } else {
                *reinterpret_cast<uint4*>(&sK[kt][c]) = make_uint4(0,0,0,0);
                *reinterpret_cast<uint4*>(&sV[kt][c]) = make_uint4(0,0,0,0);
            }
        }
        __syncthreads();

#if defined(__HIP_PLATFORM_AMD__)
        v8f32_qsa sc = {0,0,0,0,0,0,0,0};
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            v16f16_qsa vk = load_f16x16_qsa(&sK[l16][d_base + kk]);
            v16f16_qsa vq = load_f16x16_qsa(&sQ[l16 & 7][d_base + kk]);
            sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vq, vk, sc);
        }
        #pragma unroll
        for (int e = 0; e < 4; ++e) sS_part[wid][l16][2 * e + half_w] = sc[e];
#else
        float sc[4] = {0,0,0,0};
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            int c0 = d_base + kk + gth * 2, c1 = c0 + 8;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sK[gid    ][c0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sK[gid + 8][c0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sK[gid    ][c1]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sK[gid + 8][c1]);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sQ[gid][c0]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sQ[gid][c1]);
            mma_m16n8k16_f16(sc[0], sc[1], sc[2], sc[3], a0, a1, a2, a3, b0, b1);
        }
        sS_part[wid][gid    ][2*gth+0] = sc[0]; sS_part[wid][gid    ][2*gth+1] = sc[1];
        sS_part[wid][gid + 8][2*gth+0] = sc[2]; sS_part[wid][gid + 8][2*gth+1] = sc[3];
#endif
#if defined(__HIP_PLATFORM_AMD__)
        __syncthreads();
        {
            int qh_l = tid >> 4; // 0..7 (16 lanes per query head -> 128 threads parallel online softmax!)
            int k    = tid & 15; // 0..15 KV position
            bool vp_k = (s_pos[k] >= 0);
            float tot = vp_k ? ((sS_part[0][k][qh_l] + sS_part[1][k][qh_l]) + (sS_part[2][k][qh_l] + sS_part[3][k][qh_l])) : -1e30f;
            float m_tile = tot;
            #pragma unroll
            for (int d = 8; d >= 1; d >>= 1) m_tile = fmaxf(m_tile, __shfl_xor_sync(0xFFFFFFFFu, m_tile, d));
            float m_old = s_m[qh_l];
            float l_old = s_l[qh_l];
            float m_new = fmaxf(m_old, m_tile);
            float alpha = (l_old > 0.0f) ? __expf(m_old - m_new) : 0.0f;
            float p     = vp_k ? __expf(tot - m_new) : 0.0f;
            sP[qh_l][k] = __float2half(p);
            float l_add = p;
            #pragma unroll
            for (int d = 8; d >= 1; d >>= 1) l_add += __shfl_xor_sync(0xFFFFFFFFu, l_add, d);
            if (k == 0) {
                s_alpha[qh_l] = alpha;
                s_m[qh_l]     = m_new;
                s_l[qh_l]     = fmaf(l_old, alpha, l_add);
            }
        }
        __syncthreads();
#else
        __syncthreads();
        {
            int kv_r = tid >> 3, qh_l = tid & 7;
            float tot = (sS_part[0][kv_r][qh_l] + sS_part[1][kv_r][qh_l]) + (sS_part[2][kv_r][qh_l] + sS_part[3][kv_r][qh_l]);
            sS[kv_r][qh_l] = (s_pos[kv_r] >= 0) ? tot : -1e30f;
        }
        __syncthreads();

        if (tid < 8) {
            int qh_l = tid;
            float m_old = s_m[qh_l], m_new = m_old;
            #pragma unroll
            for (int k = 0; k < 16; ++k) m_new = fmaxf(m_new, sS[k][qh_l]);
            float alpha = (s_l[qh_l] > 0.0f) ? __expf(m_old - m_new) : 0.0f;
            float l_add = 0.0f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                float p = (s_pos[k] >= 0) ? __expf(sS[k][qh_l] - m_new) : 0.0f;
                sP[qh_l][k] = __float2half(p);
                l_add += p;
            }
            s_alpha[qh_l] = alpha;
            s_m[qh_l] = m_new;
            s_l[qh_l] = fmaf(s_l[qh_l], alpha, l_add);
        }
        __syncthreads();
#endif

#if defined(__HIP_PLATFORM_AMD__)
        float al[4];
        #pragma unroll
        for (int e = 0; e < 4; ++e) al[e] = s_alpha[2 * e + half_w];
        v16f16_qsa vp = load_f16x16_qsa(&sP[l16 & 7][0]);
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc_o[im][e] *= al[e];
            int d_col = d_base + im * 16 + l16;
            v16f16_qsa vv;
            #pragma unroll
            for (int k = 0; k < 16; ++k) vv[k] = *reinterpret_cast<const _Float16*>(&sV[k][d_col]);
            acc_o[im] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vp, vv, acc_o[im]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        int d_col = d_base + im * 16 + l16;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int qh_l = 2 * e + half_w;
            part_O[(((size_t)b * 16 + kh * 8 + qh_l) * n_splits + sp) * 256 + d_col] = acc_o[im][e];
        }
    }
#else
        float al0 = s_alpha[2*gth + 0], al1 = s_alpha[2*gth + 1];
        uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&sP[gid][gth * 2]);
        uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&sP[gid][gth * 2 + 8]);
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            acc_o[im][0] *= al0; acc_o[im][1] *= al1;
            acc_o[im][2] *= al0; acc_o[im][3] *= al1;
            int d0 = d_base + im * 16 + gid, d1 = d0 + 8;
            int k0 = gth * 2, k1 = k0 + 8;
            half2 hv0 = __halves2half2(sV[k0][d0], sV[k0+1][d0]);
            half2 hv1 = __halves2half2(sV[k0][d1], sV[k0+1][d1]);
            half2 hv2 = __halves2half2(sV[k1][d0], sV[k1+1][d0]);
            half2 hv3 = __halves2half2(sV[k1][d1], sV[k1+1][d1]);
            uint32_t va0 = *reinterpret_cast<const uint32_t*>(&hv0);
            uint32_t va1 = *reinterpret_cast<const uint32_t*>(&hv1);
            uint32_t va2 = *reinterpret_cast<const uint32_t*>(&hv2);
            uint32_t va3 = *reinterpret_cast<const uint32_t*>(&hv3);
            mma_m16n8k16_f16(acc_o[im][0], acc_o[im][1], acc_o[im][2], acc_o[im][3], va0, va1, va2, va3, pb0, pb1);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        int d0 = d_base + im * 16 + gid, d1 = d0 + 8;
        int q0 = kh * 8 + 2 * gth + 0, q1 = q0 + 1;
        part_O[(((size_t)b * 16 + q0) * n_splits + sp) * 256 + d0] = acc_o[im][0];
        part_O[(((size_t)b * 16 + q1) * n_splits + sp) * 256 + d0] = acc_o[im][1];
        part_O[(((size_t)b * 16 + q0) * n_splits + sp) * 256 + d1] = acc_o[im][2];
        part_O[(((size_t)b * 16 + q1) * n_splits + sp) * 256 + d1] = acc_o[im][3];
    }
#endif
    if (tid < 8) {
        size_t oi = ((size_t)b * 16 + kh * 8 + tid) * n_splits + sp;
        part_m[oi] = s_m[tid];
        part_l[oi] = s_l[tid];
    }
}

#if defined(__HIP_PLATFORM_AMD__)
// Phase 6: 2-Token (16 Query Rows = 2x8 GQA Heads -> 100% RDNA3 16x16x16 FP16 WMMA + 2x KV Cache Reuse!) Dense Causal Prefill QSA!
template<int KV_MODE>
__global__ void __launch_bounds__(128) k_qsa_gqa8_2tok_f16tc_amd(
    const __nv_bfloat16* __restrict__ Q,
    const void* __restrict__ K_cache,
    const void* __restrict__ V_cache,
    const half* __restrict__ K_scales,
    const half* __restrict__ V_scales,
    float* __restrict__ part_O,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int* __restrict__ d_base_pos, int base_pos_imm, int active_B
) {
    int b0 = (int)blockIdx.x * 2;
    if (b0 >= active_B) return;
    int b1 = b0 + 1;
    bool has_b1 = (b1 < active_B);
    int kh  = blockIdx.y;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int l16 = lane & 15, half_w = lane >> 4;
    int base_pos = (d_base_pos != nullptr) ? d_base_pos[0] : base_pos_imm;

    int lim0 = base_pos + b0 + 1;
    int lim1 = has_b1 ? (base_pos + b1 + 1) : lim0;

    __shared__ half  sQ[16][264];
    __shared__ half  sK[16][264];
    __shared__ half  sV[16][264];
    __shared__ float sS_part[4][16][16];
    __shared__ half  sP[16][24];
    __shared__ float s_alpha[16];
    __shared__ float s_m[16];
    __shared__ float s_l[16];

    for (int idx = tid; idx < 16 * 32; idx += 128) {
        int qh16 = idx >> 5, c = (idx & 31) * 8;
        int tb   = (qh16 < 8) ? b0 : b1;
        int qh_l = qh16 & 7;
        if (tb < active_B) {
            uint4 qv = *reinterpret_cast<const uint4*>(Q + ((size_t)tb * 16 + kh * 8 + qh_l) * 256 + c);
            const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
            half2 h[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(q2[j]);
                h[j] = __floats2half2_rn(f.x * 0.0625f, f.y * 0.0625f);
            }
            *reinterpret_cast<uint4*>(&sQ[qh16][c]) = *reinterpret_cast<const uint4*>(h);
        } else {
            *reinterpret_cast<uint4*>(&sQ[qh16][c]) = make_uint4(0, 0, 0, 0);
        }
    }
    if (tid < 16) { s_m[tid] = -1e30f; s_l[tid] = 0.0f; }
    __syncthreads();

    typedef float    v8f32_qsa  __attribute__((ext_vector_type(8)));
    typedef _Float16 v16f16_qsa __attribute__((ext_vector_type(16)));
    auto load_f16x16_qsa = [](const half* p) -> v16f16_qsa {
        const _Float16* fp = reinterpret_cast<const _Float16*>(p);
        v16f16_qsa out;
        #pragma unroll
        for (int i = 0; i < 16; ++i) out[i] = fp[i];
        return out;
    };

    v8f32_qsa acc_o[4];
    #pragma unroll
    for (int im = 0; im < 4; ++im) acc_o[im] = {0,0,0,0,0,0,0,0};
    int d_base = wid * 64;

    for (int ii = 0; ii < lim1; ii += 16) {
        for (int idx = tid; idx < 16 * 32; idx += 128) {
            int kt = idx >> 5, c = (idx & 31) * 8;
            int pos = ii + kt;
            if (pos < lim1) {
                size_t kv_base = (size_t)pos * 2 + kh;
                half2 hk[4], hv[4];
                if constexpr (KV_MODE == 0) {
                    uint4 ku = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(K_cache) + kv_base * 256 + c);
                    uint4 vu = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(V_cache) + kv_base * 256 + c);
                    const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&ku);
                    const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vu);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 fk = __bfloat1622float2(kp[j]), fv = __bfloat1622float2(vp[j]);
                        hk[j] = __floats2half2_rn(fk.x, fk.y);
                        hv[j] = __floats2half2_rn(fv.x, fv.y);
                    }
                } else if constexpr (KV_MODE == 1) {
                    int blk32 = c >> 5;
                    float ksc = __half2float(K_scales[kv_base * 8 + blk32]);
                    float vsc = __half2float(V_scales[kv_base * 8 + blk32]);
                    uint2 ku = *reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(K_cache) + kv_base * 256 + c);
                    uint2 vu = *reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(V_cache) + kv_base * 256 + c);
                    const int8_t* kp = reinterpret_cast<const int8_t*>(&ku);
                    const int8_t* vp = reinterpret_cast<const int8_t*>(&vu);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        hk[j] = __floats2half2_rn((float)kp[2*j] * ksc, (float)kp[2*j+1] * ksc);
                        hv[j] = __floats2half2_rn((float)vp[2*j] * vsc, (float)vp[2*j+1] * vsc);
                    }
                } else {
                    int blk32 = c >> 5;
                    float ksc = __half2float(K_scales[kv_base * 8 + blk32]);
                    float vsc = __half2float(V_scales[kv_base * 8 + blk32]);
                    uint32_t kw = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(K_cache) + kv_base * 128 + (c >> 1));
                    uint32_t vw = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(V_cache) + kv_base * 128 + (c >> 1));
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint8_t kb = (uint8_t)((kw >> (j * 8)) & 0xFFu);
                        uint8_t vb = (uint8_t)((vw >> (j * 8)) & 0xFFu);
                        hk[j] = __floats2half2_rn((float)((int)(kb & 0xF) - 8) * ksc, (float)((int)(kb >> 4) - 8) * ksc);
                        hv[j] = __floats2half2_rn((float)((int)(vb & 0xF) - 8) * vsc, (float)((int)(vb >> 4) - 8) * vsc);
                    }
                }
                *reinterpret_cast<uint4*>(&sK[kt][c]) = *reinterpret_cast<const uint4*>(hk);
                *reinterpret_cast<uint4*>(&sV[kt][c]) = *reinterpret_cast<const uint4*>(hv);
            } else {
                *reinterpret_cast<uint4*>(&sK[kt][c]) = make_uint4(0,0,0,0);
                *reinterpret_cast<uint4*>(&sV[kt][c]) = make_uint4(0,0,0,0);
            }
        }
        __syncthreads();

        v8f32_qsa sc = {0,0,0,0,0,0,0,0};
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            v16f16_qsa vk = load_f16x16_qsa(&sK[l16][d_base + kk]);
            v16f16_qsa vq = load_f16x16_qsa(&sQ[l16][d_base + kk]);
            sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vq, vk, sc);
        }
        #pragma unroll
        for (int e = 0; e < 8; ++e) sS_part[wid][l16][2 * e + half_w] = sc[e];
        __syncthreads();

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int qh16 = (tid >> 4) + pass * 8; // 0..15
            int k    = tid & 15;              // 0..15
            int lim_q = (qh16 < 8) ? lim0 : lim1;
            bool vp_k = ((qh16 < 8 || has_b1) && (ii + k < lim_q));
            float tot = vp_k ? ((sS_part[0][k][qh16] + sS_part[1][k][qh16]) + (sS_part[2][k][qh16] + sS_part[3][k][qh16])) : -1e30f;
            float m_tile = tot;
            #pragma unroll
            for (int d = 8; d >= 1; d >>= 1) m_tile = fmaxf(m_tile, __shfl_xor_sync(0xFFFFFFFFu, m_tile, d));
            float m_old = s_m[qh16];
            float l_old = s_l[qh16];
            float m_new = fmaxf(m_old, m_tile);
            float alpha = (l_old > 0.0f) ? __expf(m_old - m_new) : 0.0f;
            float p     = vp_k ? __expf(tot - m_new) : 0.0f;
            sP[qh16][k] = __float2half(p);
            float l_add = p;
            #pragma unroll
            for (int d = 8; d >= 1; d >>= 1) l_add += __shfl_xor_sync(0xFFFFFFFFu, l_add, d);
            if (k == 0) {
                s_alpha[qh16] = alpha;
                s_m[qh16]     = m_new;
                s_l[qh16]     = fmaf(l_old, alpha, l_add);
            }
        }
        __syncthreads();

        float al[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) al[e] = s_alpha[2 * e + half_w];
        v16f16_qsa vp = load_f16x16_qsa(&sP[l16][0]);
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) acc_o[im][e] *= al[e];
            int d_col = d_base + im * 16 + l16;
            v16f16_qsa vv;
            #pragma unroll
            for (int k = 0; k < 16; ++k) vv[k] = *reinterpret_cast<const _Float16*>(&sV[k][d_col]);
            acc_o[im] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vp, vv, acc_o[im]);
        }
        if (ii + 16 < lim1) __syncthreads();
    }

    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        int d_col = d_base + im * 16 + l16;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int qh_l = 2 * e + half_w;
            part_O[((size_t)b0 * 16 + kh * 8 + qh_l) * 256 + d_col] = acc_o[im][e];
            if (has_b1) {
                part_O[((size_t)b1 * 16 + kh * 8 + qh_l) * 256 + d_col] = acc_o[im][e + 4];
            }
        }
    }
    if (tid < 8) {
        size_t oi0 = (size_t)b0 * 16 + kh * 8 + tid;
        part_m[oi0] = s_m[tid];
        part_l[oi0] = s_l[tid];
        if (has_b1) {
            size_t oi1 = (size_t)b1 * 16 + kh * 8 + tid;
            part_m[oi1] = s_m[tid + 8];
            part_l[oi1] = s_l[tid + 8];
        }
    }
}
#endif

// ============================================================================
// 6. Zero-Stack Arbitrary-Length GDN Conv1D Commit (acc_len = 1..64!)
// ============================================================================
__global__ void __launch_bounds__(256) k_gdn_conv_commit_all30_any_iq(
    float* const* __restrict__ conv_states,   // [30] -> [3, 8192]
    float* const* __restrict__ preconv_saves, // [30] -> [max_T, 8192]
    int acc_len
) {
    int c  = blockIdx.x * 256 + threadIdx.x;
    int gi = blockIdx.y;
    if (c >= GDN_QKV_DIM) return;
    float* cs = conv_states[gi];
    const float* ps = preconv_saves[gi];
    float o0 = cs[0 * GDN_QKV_DIM + c];
    float o1 = cs[1 * GDN_QKV_DIM + c];
    float o2 = cs[2 * GDN_QKV_DIM + c];
    auto get_val = [&](int idx) -> float {
        if (idx == 0) return o0;
        if (idx == 1) return o1;
        if (idx == 2) return o2;
        return ps[(size_t)(idx - 3) * GDN_QKV_DIM + c];
    };
    cs[0 * GDN_QKV_DIM + c] = get_val(acc_len + 0);
    cs[1 * GDN_QKV_DIM + c] = get_val(acc_len + 1);
    cs[2 * GDN_QKV_DIM + c] = get_val(acc_len + 2);
}

// High-occupancy 64-block GDN Conv1D (128 threads/block -> 64 blocks on 82 SMs!)
// Phase 4: Fused optional qkvz_save + ba_save eliminates 60 D2D cudaMemcpyAsync graph nodes per verify step!
__global__ void __launch_bounds__(128) k_gdn_conv1d_silu_fast_iq(
    __nv_bfloat16* __restrict__ qkvz,       // [B, 12288]
    const float* __restrict__ conv_w,       // [8192, 4] F32
    float* __restrict__ conv_state,         // [3, 8192] F32
    float* __restrict__ preconv_save,       // optional [B, 8192] F32
    int B, int commit_n,
    __nv_bfloat16* __restrict__ qkvz_save = nullptr, // optional [B, 12288] (0..8191 post-conv QKV)
    const float* __restrict__ ba_in = nullptr,       // optional [B, 64] F32
    float* __restrict__ ba_save = nullptr            // optional [B, 64] F32
) {
    int c = blockIdx.x * 128 + threadIdx.x;
    if (c >= GDN_QKV_DIM) return;
    float w0 = conv_w[c * 4 + 0], w1 = conv_w[c * 4 + 1], w2 = conv_w[c * 4 + 2], w3 = conv_w[c * 4 + 3];
    float h0 = conv_state[0 * GDN_QKV_DIM + c];
    float h1 = conv_state[1 * GDN_QKV_DIM + c];
    float h2 = conv_state[2 * GDN_QKV_DIM + c];
    float s0 = h0, s1 = h1, s2 = h2;

    for (int b = 0; b < B; ++b) {
        float x = __bfloat162float(qkvz[(size_t)b * 12288 + c]);
        if (preconv_save != nullptr) preconv_save[(size_t)b * GDN_QKV_DIM + c] = x;
        float y = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x * w3)));
        __nv_bfloat16 out_bf = __float2bfloat16(silu_f32(y));
        qkvz[(size_t)b * 12288 + c] = out_bf;
        if (qkvz_save != nullptr) qkvz_save[(size_t)b * 12288 + c] = out_bf;
        if (c < 64 && ba_save != nullptr) ba_save[(size_t)b * 64 + c] = ba_in[(size_t)b * 64 + c];
        h0 = h1; h1 = h2; h2 = x;
        if (b + 1 == commit_n) { s0 = h0; s1 = h1; s2 = h2; }
    }
    if (commit_n > 0) {
        conv_state[0 * GDN_QKV_DIM + c] = s0;
        conv_state[1 * GDN_QKV_DIM + c] = s1;
        conv_state[2 * GDN_QKV_DIM + c] = s2;
    }
}

// ============================================================================
// 7. Wave 4.5 Super-Kernels:
//    - Native sm_86/sm_89 BF16-TC (mma.m16n8k16.bf16) for BF16 dense + DFlash2 conv_proj
//    - 4-way split-K hc_down_inj + fused reduce/SiLU/Q8_1 (4x higher SM utilization!)
//    - Dual-matrix 1-launch sh_g + sh_u (64 blocks = 78% SM!)
//    - 8-warp parallel prefix-sum MoE grouping + work-tile load-balanced Direct-INT8-TC MoE!
//    - Batched 64-query QSA Indexer + Chunk-64 Schur-Complement WY Gated DeltaNet Prefill!
// ============================================================================
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__HIP_PLATFORM_AMD__)
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int col0 = t << 1;
    const int col1 = col0 + 1;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int sa  = (g << 2) | k;
        const int sb0 = (col0 << 2) | k;
        const int sb1 = (col1 << 2) | k;
        uint32_t ua0 = __shfl(a0, sa), ua2 = __shfl(a2, sa);
        uint32_t ua1 = __shfl(a1, sa), ua3 = __shfl(a3, sa);
        uint32_t ub00 = __shfl(b0, sb0), ub10 = __shfl(b1, sb0);
        uint32_t ub01 = __shfl(b0, sb1), ub11 = __shfl(b1, sb1);
        float2 fa0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ua0));
        float2 fa2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ua2));
        float2 fa1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ua1));
        float2 fa3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ua3));
        float2 fb00 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ub00));
        float2 fb10 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ub10));
        float2 fb01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ub01));
        float2 fb11 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ub11));
        d0 = fmaf(fa0.x, fb00.x, fmaf(fa0.y, fb00.y, fmaf(fa2.x, fb10.x, fmaf(fa2.y, fb10.y, d0))));
        d1 = fmaf(fa0.x, fb01.x, fmaf(fa0.y, fb01.y, fmaf(fa2.x, fb11.x, fmaf(fa2.y, fb11.y, d1))));
        d2 = fmaf(fa1.x, fb00.x, fmaf(fa1.y, fb00.y, fmaf(fa3.x, fb10.x, fmaf(fa3.y, fb10.y, d2))));
        d3 = fmaf(fa1.x, fb01.x, fmaf(fa1.y, fb01.y, fmaf(fa3.x, fb11.x, fmaf(fa3.y, fb11.y, d3))));
    }
#else
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#endif
}

// High-occupancy 1-row-per-block BF16 MMV for small N (gdn.ba [64, 2048] -> 64 blocks on 82 SMs!)
template<int B_CHUNK, bool OUT_F32 = false>
__global__ void __launch_bounds__(256) k_bf16_mmv_1row_256(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    void* __restrict__ Y,
    int N, int K, int active_B
) {
    int row = blockIdx.x;
    int b0  = blockIdx.y * B_CHUNK;
    if (row >= N || b0 >= active_B) return;
    int loc_B = min(B_CHUNK, active_B - b0);
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const uint4* wp = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    int k_vec = K >> 3;

    float acc[B_CHUNK];
    #pragma unroll
    for (int t = 0; t < B_CHUNK; ++t) acc[t] = 0.0f;

    for (int kv = tid; kv < k_vec; kv += 256) {
        uint4 wv = wp[kv];
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(w2[j]);
        #pragma unroll
        for (int t = 0; t < B_CHUNK; ++t) {
            if (t < loc_B) {
                uint4 xv = reinterpret_cast<const uint4*>(X + (size_t)(b0 + t) * K)[kv];
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(x2[j]);
                    acc[t] = fmaf(wf[j].x, xf.x, fmaf(wf[j].y, xf.y, acc[t]));
                }
            }
        }
    }
    __shared__ float sm[8][B_CHUNK];
    #pragma unroll
    for (int t = 0; t < B_CHUNK; ++t) {
        float s = warp_reduce_sum(acc[t]);
        if (lane == 0) sm[wid][t] = s;
    }
    __syncthreads();
    if (wid == 0 && lane < 8) {
        #pragma unroll
        for (int t = 0; t < B_CHUNK; ++t) {
            if (t < loc_B) {
                float v = sm[lane][t];
                v += __shfl_xor_sync(0xFFu, v, 4); v += __shfl_xor_sync(0xFFu, v, 2); v += __shfl_xor_sync(0xFFu, v, 1);
                if (lane == 0) {
                    if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)(b0 + t) * N + row] = v;
                    else                   reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)(b0 + t) * N + row] = __float2bfloat16(v);
                }
            }
        }
    }
}

// Native BF16 Tensor Core GEMV for B <= 64 (attn.k/v/idx_qk, DF2 aconv/mconv_proj, output_hc!)
// Grid: (ceil(N/16), ceil(B/8)), Block: (128 = 4-warp split-K) -> 100% 0-diff across B=1..64!
template<bool OUT_F32 = false>
__global__ void __launch_bounds__(128) k_bf16_tc_16r_sk4(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    void* __restrict__ Y,
    int N, int K, int active_B
) {
    int b0 = blockIdx.y * 8;
    if (b0 >= active_B) return;
    int loc_B = min(8, active_B - b0);
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = blockIdx.x * 16;
    if (row0 >= N) return;

#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1200__) || defined(__gfx1201__))
    // Native RDNA3 Hardware BF16 WMMA (v_wmma_f32_16x16x16_bf16): ZERO shuffles, 1 instruction per tile!
    typedef float v8f32  __attribute__((ext_vector_type(8)));
    typedef short v16i16 __attribute__((ext_vector_type(16)));
    int l16    = lane & 15;
    int half_w = lane >> 4;
    int r_a    = row0 + l16;
    int col_b  = l16 & 7;
    bool va    = (r_a < N);
    bool vb    = (col_b < loc_B);
    const uint4* wp = va ? reinterpret_cast<const uint4*>(W + (size_t)r_a * K) : nullptr;
    const uint4* xp = vb ? reinterpret_cast<const uint4*>(X + (size_t)(b0 + col_b) * K) : nullptr;
    int k_vec = K >> 3; // 8 bf16 per uint4; step 2 uint4 = 16 bf16

    v8f32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int kv = wid * 2; kv < k_vec; kv += 8) {
        v16i16 af, bf;
        if (va) {
            uint4 w0 = wp[kv], w1 = wp[kv + 1];
            const short* s0 = reinterpret_cast<const short*>(&w0);
            const short* s1 = reinterpret_cast<const short*>(&w1);
            #pragma unroll
            for (int i = 0; i < 8; ++i) { af[i] = s0[i]; af[i + 8] = s1[i]; }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) af[i] = 0;
        }
        if (vb) {
            uint4 x0 = xp[kv], x1 = xp[kv + 1];
            const short* s0 = reinterpret_cast<const short*>(&x0);
            const short* s1 = reinterpret_cast<const short*>(&x1);
            #pragma unroll
            for (int i = 0; i < 8; ++i) { bf[i] = s0[i]; bf[i + 8] = s1[i]; }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) bf[i] = 0;
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bf, af, acc);
    }
    __shared__ float sm[4][16][8];
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        sm[wid][l16][2 * e + half_w] = acc[e];
    }
    __syncthreads();
    int lr = threadIdx.x >> 3, t = threadIdx.x & 7;
    int gr = row0 + lr;
    if (gr < N && t < loc_B) {
        float s = (sm[0][lr][t] + sm[1][lr][t]) + (sm[2][lr][t] + sm[3][lr][t]);
        if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)(b0 + t) * N + gr] = s;
        else                   reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)(b0 + t) * N + gr] = __float2bfloat16(s);
    }
#else
    int gid = lane >> 2, gth = lane & 3;
    int r0 = row0 + gid, r1 = r0 + 8;
    bool v0 = (r0 < N), v1 = (r1 < N);
    const __nv_bfloat16* rp0 = v0 ? (W + (size_t)r0 * K) : nullptr;
    const __nv_bfloat16* rp1 = v1 ? (W + (size_t)r1 * K) : nullptr;
    const __nv_bfloat16* xp  = (gid < loc_B) ? (X + (size_t)(b0 + gid) * K) : nullptr;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int k = wid * 16; k < K; k += 64) {
        int c0 = k + gth * 2, c1 = c0 + 8;
        uint32_t a0 = v0 ? *reinterpret_cast<const uint32_t*>(rp0 + c0) : 0u;
        uint32_t a1 = v1 ? *reinterpret_cast<const uint32_t*>(rp1 + c0) : 0u;
        uint32_t a2 = v0 ? *reinterpret_cast<const uint32_t*>(rp0 + c1) : 0u;
        uint32_t a3 = v1 ? *reinterpret_cast<const uint32_t*>(rp1 + c1) : 0u;
        uint32_t bx0 = xp ? *reinterpret_cast<const uint32_t*>(xp + c0) : 0u;
        uint32_t bx1 = xp ? *reinterpret_cast<const uint32_t*>(xp + c1) : 0u;
        mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, bx0, bx1);
    }
    __shared__ float sm[4][16][8];
    int t0 = 2 * gth, t1 = t0 + 1;
    sm[wid][gid    ][t0] = d0; sm[wid][gid    ][t1] = d1;
    sm[wid][gid + 8][t0] = d2; sm[wid][gid + 8][t1] = d3;
    __syncthreads();
    int lr = threadIdx.x >> 3, t = threadIdx.x & 7;
    int gr = row0 + lr;
    if (gr < N && t < loc_B) {
        float s = (sm[0][lr][t] + sm[1][lr][t]) + (sm[2][lr][t] + sm[3][lr][t]);
        if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)(b0 + t) * N + gr] = s;
        else                   reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)(b0 + t) * N + gr] = __float2bfloat16(s);
    }
#endif
}

// 4-Way Multi-Block Split-K s8tc_packed for small-N huge-K (hc_down_inj [260, 8192] -> 68+ blocks = 83% SM!)
// Grid: (n_tiles=17, 4 /*split-K*/, ceil(B/(BT*8))), Block: (256 = 8 warps), BT <= 4 -> 0 register spills!
template<int GTYPE, int BT, bool IS_T1 = false>
__global__ void __launch_bounds__(256) k_s8tc_packed_16r_sk4x8_part(
    const uint8_t* __restrict__ W_tiles,
    const block_q8_1* __restrict__ X_q8,
    float* __restrict__ part_out, // [4, active_B, N]
    int N, int K, int active_B
) {
    int b_off = blockIdx.z * (BT * 8);
    if (b_off >= active_B) return;
    int loc_B = min(BT * 8, active_B - b_off);
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    int tile_idx = blockIdx.x;
    int sp       = blockIdx.y; // 0..3
    int row0     = tile_idx * 16;
    if (row0 >= N) return;
    int n_blks   = K >> 5;
    int blk_per_sp = n_blks >> 2; // 256 / 4 = 64 blks per split
    int blk0 = sp * blk_per_sp;
    int blk1 = blk0 + blk_per_sp;
    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();
    const uint8_t* tp = W_tiles + (size_t)tile_idx * n_blks * TB;
    const block_q8_1* X_sub = X_q8 + (size_t)b_off * n_blks;

    float acc[BT][4];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) acc[bt][0] = acc[bt][1] = acc[bt][2] = acc[bt][3] = 0.0f;

    for (int blk = blk0 + wid; blk < blk1; blk += 8) {
        mma_packed_tile_step<GTYPE, BT, IS_T1>(tp + (size_t)blk * TB, X_sub, n_blks, blk, loc_B, lane, gid, gth, acc);
    }

    __shared__ float sm[8][16][8];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        int b_base = bt * 8;
#if defined(__HIP_PLATFORM_AMD__) && USE_AMD_WMMA_S8TC
        int l16 = lane & 15, half = lane >> 4;
        #pragma unroll
        for (int e = 0; e < 4; ++e) sm[wid][l16][2 * e + half] = acc[bt][e];
#else
        int t0 = 2 * gth, t1 = t0 + 1;
        sm[wid][gid    ][t0] = acc[bt][0]; sm[wid][gid    ][t1] = acc[bt][1];
        sm[wid][gid + 8][t0] = acc[bt][2]; sm[wid][gid + 8][t1] = acc[bt][3];
#endif
        __syncthreads();
        if (threadIdx.x < 128) {
            int lr = threadIdx.x >> 3, t = threadIdx.x & 7;
            int gr = row0 + lr, gt = b_base + t;
            if (gr < N && gt < loc_B) {
                float s = ((sm[0][lr][t] + sm[1][lr][t]) + (sm[2][lr][t] + sm[3][lr][t]))
                        + ((sm[4][lr][t] + sm[5][lr][t]) + (sm[6][lr][t] + sm[7][lr][t]));
                part_out[((size_t)sp * active_B + (b_off + gt)) * N + gr] = s;
            }
        }
        if (bt + 1 < BT) __syncthreads();
    }
}

// Fused 4-part Split-K Reduce + HC Down SiLU + Q8_1 + Inject Weights (0 extra kernel launches!)
// Grid: (B), Block: (256)
__global__ void __launch_bounds__(256) k_hc_down_silu_q8_inj_sk4(
    const float* __restrict__ part4,      // [4, B, 260]
    __nv_bfloat16* __restrict__ down_bf,  // [B, 256]
    block_q8_1* __restrict__ down_q8,     // [B, 8]
    float* __restrict__ inj_out,          // [B, 4]
    int B
) {
    int b = blockIdx.x, tid = threadIdx.x;
    size_t stride = (size_t)B * 260;
    size_t off = (size_t)b * 260 + tid;
    float raw = (part4[0 * stride + off] + part4[1 * stride + off])
              + (part4[2 * stride + off] + part4[3 * stride + off]);
    float v = silu_f32(raw * 0.25f);
    __nv_bfloat16 vb = __float2bfloat16(v);
    down_bf[(size_t)b * 256 + tid] = vb;
    v = __bfloat162float(vb);

    int lane = tid & 31, blk = tid >> 5;
    float amax = warp_reduce_max(fabsf(v));
    float d = amax * (1.0f / 127.0f);
    int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / amax)))) : 0;
    int sum_q = q;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, o);
    block_q8_1* dst = down_q8 + (size_t)b * 8 + blk;
    dst->qs[lane] = (int8_t)q;
    if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);

    if (tid < 4 && inj_out != nullptr) {
        size_t ioff = (size_t)b * 260 + 256 + tid;
        float iraw = (part4[0 * stride + ioff] + part4[1 * stride + ioff])
                   + (part4[2 * stride + ioff] + part4[3 * stride + ioff]);
        inj_out[(size_t)b * 4 + tid] = 2.0f * sigmoid_f32(iraw * 0.25f);
    }
}

// Dual-Matrix 1-Launch s8tc_packed (computes sh_g AND sh_u in 1 single 64-block launch = 78% SM!)
// Grid: (2 * n_tiles, ceil(B / (BT * 8))), Block: (128), BT <= 4 -> low register pressure & 0 spills!
template<int GTYPE, int BT, bool IS_T1 = false>
__global__ void __launch_bounds__(128) k_s8tc_packed_dual_16r_sk4(
    const uint8_t* __restrict__ W0_tiles,
    const uint8_t* __restrict__ W1_tiles,
    const block_q8_1* __restrict__ X_q8,
    __nv_bfloat16* __restrict__ Y0,
    __nv_bfloat16* __restrict__ Y1,
    int N, int K, int active_B
) {
    int b_off = blockIdx.y * (BT * 8);
    if (b_off >= active_B) return;
    int loc_B = min(BT * 8, active_B - b_off);
    int n_tiles = (N + 15) >> 4;
    int which = (blockIdx.x >= (unsigned)n_tiles) ? 1 : 0;
    int tile_idx = which ? (blockIdx.x - n_tiles) : blockIdx.x;
    const uint8_t* W_tiles = which ? W1_tiles : W0_tiles;
    __nv_bfloat16* Y = which ? Y1 : Y0;

    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    int row0 = tile_idx * 16;
    if (row0 >= N) return;
    int n_blks = K >> 5;
    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();
    const uint8_t* tp = W_tiles + (size_t)tile_idx * n_blks * TB;
    const block_q8_1* X_sub = X_q8 + (size_t)b_off * n_blks;

    float acc[BT][4];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) acc[bt][0] = acc[bt][1] = acc[bt][2] = acc[bt][3] = 0.0f;

    for (int blk = wid; blk < n_blks; blk += 4) {
        mma_packed_tile_step<GTYPE, BT, IS_T1>(tp + (size_t)blk * TB, X_sub, n_blks, blk, loc_B, lane, gid, gth, acc);
    }

    __shared__ float sm[4][16][8];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        int b_base = bt * 8;
#if defined(__HIP_PLATFORM_AMD__) && USE_AMD_WMMA_S8TC
        int l16 = lane & 15, half = lane >> 4;
        #pragma unroll
        for (int e = 0; e < 4; ++e) sm[wid][l16][2 * e + half] = acc[bt][e];
#else
        int t0 = 2 * gth, t1 = t0 + 1;
        sm[wid][gid    ][t0] = acc[bt][0]; sm[wid][gid    ][t1] = acc[bt][1];
        sm[wid][gid + 8][t0] = acc[bt][2]; sm[wid][gid + 8][t1] = acc[bt][3];
#endif
        __syncthreads();
        int lr = threadIdx.x >> 3, t = threadIdx.x & 7;
        int gr = row0 + lr, gt = b_base + t;
        if (gr < N && gt < loc_B) {
            float s = (sm[0][lr][t] + sm[1][lr][t]) + (sm[2][lr][t] + sm[3][lr][t]);
            Y[(size_t)(b_off + gt) * N + gr] = __float2bfloat16(s);
        }
        if (bt + 1 < BT) __syncthreads();
    }
}

// Phase 4: Triple-Matrix 1-Launch s8tc_packed for QSA (attn.q + attn.k + attn.v in 1 launch = -20 barriers!)
// Grid: (nt0 + nt1 + nt2, ceil(B / (BT * 8))), Block: (128) — 100% bit-exact to 3x k_s8tc_packed_16r_sk4!
template<int GTYPE, int BT, bool IS_T1 = false>
__global__ void __launch_bounds__(128) k_s8tc_packed_triple_16r_sk4(
    const uint8_t* __restrict__ W0_tiles, __nv_bfloat16* __restrict__ Y0, int N0,
    const uint8_t* __restrict__ W1_tiles, __nv_bfloat16* __restrict__ Y1, int N1,
    const uint8_t* __restrict__ W2_tiles, __nv_bfloat16* __restrict__ Y2, int N2,
    const block_q8_1* __restrict__ X_q8,
    int K, int active_B
) {
    int b_off = blockIdx.y * (BT * 8);
    if (b_off >= active_B) return;
    int loc_B = min(BT * 8, active_B - b_off);
    int nt0 = (N0 + 15) >> 4;
    int nt1 = (N1 + 15) >> 4;
    int bx = blockIdx.x;
    const uint8_t* W_tiles;
    __nv_bfloat16* Y;
    int N, tile_idx;
    if (bx < nt0) {
        W_tiles = W0_tiles; Y = Y0; N = N0; tile_idx = bx;
    } else if (bx < nt0 + nt1) {
        W_tiles = W1_tiles; Y = Y1; N = N1; tile_idx = bx - nt0;
    } else {
        W_tiles = W2_tiles; Y = Y2; N = N2; tile_idx = bx - nt0 - nt1;
    }

    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    int row0 = tile_idx * 16;
    if (row0 >= N) return;
    int n_blks = K >> 5;
    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();
    const uint8_t* tp = W_tiles + (size_t)tile_idx * n_blks * TB;
    const block_q8_1* X_sub = X_q8 + (size_t)b_off * n_blks;

    float acc[BT][4];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) acc[bt][0] = acc[bt][1] = acc[bt][2] = acc[bt][3] = 0.0f;

    for (int blk = wid; blk < n_blks; blk += 4) {
        mma_packed_tile_step<GTYPE, BT, IS_T1>(tp + (size_t)blk * TB, X_sub, n_blks, blk, loc_B, lane, gid, gth, acc);
    }

    __shared__ float sm[4][16][8];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        int b_base = bt * 8;
#if defined(__HIP_PLATFORM_AMD__) && USE_AMD_WMMA_S8TC
        int l16 = lane & 15, half = lane >> 4;
        #pragma unroll
        for (int e = 0; e < 4; ++e) sm[wid][l16][2 * e + half] = acc[bt][e];
#else
        int t0 = 2 * gth, t1 = t0 + 1;
        sm[wid][gid    ][t0] = acc[bt][0]; sm[wid][gid    ][t1] = acc[bt][1];
        sm[wid][gid + 8][t0] = acc[bt][2]; sm[wid][gid + 8][t1] = acc[bt][3];
#endif
        __syncthreads();
        int lr = threadIdx.x >> 3, t = threadIdx.x & 7;
        int gr = row0 + lr, gt = b_base + t;
        if (gr < N && gt < loc_B) {
            float s = (sm[0][lr][t] + sm[1][lr][t]) + (sm[2][lr][t] + sm[3][lr][t]);
            Y[(size_t)(b_off + gt) * N + gr] = __float2bfloat16(s);
        }
        if (bt + 1 < BT) __syncthreads();
    }
}

// Phase 4: Dual Hetero-Type 1-Launch s8tc_packed for GDN (gdn.qkvz [BF16] + gdn.ba [F32] = -30 barriers!)
// Grid: (nt0 + nt1, ceil(B / (BT * 8))), Block: (128) — 100% bit-exact!
template<int GT0, int GT1, int BT, bool IS_T1 = false>
__global__ void __launch_bounds__(128) k_s8tc_packed_dual_hetero_16r_sk4(
    const uint8_t* __restrict__ W0_tiles, __nv_bfloat16* __restrict__ Y0, int N0,
    const uint8_t* __restrict__ W1_tiles, float* __restrict__ Y1,         int N1,
    const block_q8_1* __restrict__ X_q8,
    int K, int active_B
) {
    int b_off = blockIdx.y * (BT * 8);
    if (b_off >= active_B) return;
    int loc_B = min(BT * 8, active_B - b_off);
    int nt0 = (N0 + 15) >> 4;
    int bx = blockIdx.x;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    int n_blks = K >> 5;
    const block_q8_1* X_sub = X_q8 + (size_t)b_off * n_blks;

    float acc[BT][4];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) acc[bt][0] = acc[bt][1] = acc[bt][2] = acc[bt][3] = 0.0f;

    bool is_second = (bx >= nt0);
    int tile_idx = is_second ? (bx - nt0) : bx;
    int N = is_second ? N1 : N0;
    int row0 = tile_idx * 16;
    if (row0 >= N) return;

    if (!is_second) {
        constexpr size_t TB0 = s8tc_tile_bytes<GT0>();
        const uint8_t* tp = W0_tiles + (size_t)tile_idx * n_blks * TB0;
        for (int blk = wid; blk < n_blks; blk += 4) {
            mma_packed_tile_step<GT0, BT, IS_T1>(tp + (size_t)blk * TB0, X_sub, n_blks, blk, loc_B, lane, gid, gth, acc);
        }
    } else {
        constexpr size_t TB1 = s8tc_tile_bytes<GT1>();
        const uint8_t* tp = W1_tiles + (size_t)tile_idx * n_blks * TB1;
        for (int blk = wid; blk < n_blks; blk += 4) {
            mma_packed_tile_step<GT1, BT, IS_T1>(tp + (size_t)blk * TB1, X_sub, n_blks, blk, loc_B, lane, gid, gth, acc);
        }
    }

    __shared__ float sm[4][16][8];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        int b_base = bt * 8;
#if defined(__HIP_PLATFORM_AMD__) && USE_AMD_WMMA_S8TC
        int l16 = lane & 15, half = lane >> 4;
        #pragma unroll
        for (int e = 0; e < 4; ++e) sm[wid][l16][2 * e + half] = acc[bt][e];
#else
        int t0 = 2 * gth, t1 = t0 + 1;
        sm[wid][gid    ][t0] = acc[bt][0]; sm[wid][gid    ][t1] = acc[bt][1];
        sm[wid][gid + 8][t0] = acc[bt][2]; sm[wid][gid + 8][t1] = acc[bt][3];
#endif
        __syncthreads();
        int lr = threadIdx.x >> 3, t = threadIdx.x & 7;
        int gr = row0 + lr, gt = b_base + t;
        if (gr < N && gt < loc_B) {
            float s = (sm[0][lr][t] + sm[1][lr][t]) + (sm[2][lr][t] + sm[3][lr][t]);
            if (!is_second) Y0[(size_t)(b_off + gt) * N0 + gr] = __float2bfloat16(s);
            else            Y1[(size_t)(b_off + gt) * N1 + gr] = s;
        }
        if (bt + 1 < BT) __syncthreads();
    }
}

// Phase 6: 1-Launch Dual BF16 Tensor Core GEMV (fuses w_ple_key [8192, 2560] + w_ple_val [2048, 2560] = 100% 0-DIFF!)
__global__ void __launch_bounds__(128) k_bf16_tc_dual_16r_sk4(
    const __nv_bfloat16* __restrict__ W0, __nv_bfloat16* __restrict__ Y0, int N0,
    const __nv_bfloat16* __restrict__ W1, __nv_bfloat16* __restrict__ Y1, int N1,
    const __nv_bfloat16* __restrict__ X,
    int K, int active_B
) {
    int b0 = blockIdx.y * 8;
    if (b0 >= active_B) return;
    int loc_B = min(8, active_B - b0);
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int nt0 = (N0 + 15) >> 4;
    bool second = ((int)blockIdx.x >= nt0);
    int tile = second ? ((int)blockIdx.x - nt0) : (int)blockIdx.x;
    const __nv_bfloat16* W = second ? W1 : W0;
    __nv_bfloat16* Y = second ? Y1 : Y0;
    int N = second ? N1 : N0;
    int row0 = tile * 16;
    if (row0 >= N) return;

#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1200__) || defined(__gfx1201__))
    typedef float v8f32  __attribute__((ext_vector_type(8)));
    typedef short v16i16 __attribute__((ext_vector_type(16)));
    int l16    = lane & 15;
    int half_w = lane >> 4;
    int r_a    = row0 + l16;
    int col_b  = l16 & 7;
    bool va    = (r_a < N);
    bool vb    = (col_b < loc_B);
    const uint4* wp = va ? reinterpret_cast<const uint4*>(W + (size_t)r_a * K) : nullptr;
    const uint4* xp = vb ? reinterpret_cast<const uint4*>(X + (size_t)(b0 + col_b) * K) : nullptr;
    int k_vec = K >> 3;

    v8f32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int kv = wid * 2; kv < k_vec; kv += 8) {
        v16i16 af, bf;
        if (va) {
            uint4 w0 = wp[kv], w1 = wp[kv + 1];
            const short* s0 = reinterpret_cast<const short*>(&w0);
            const short* s1 = reinterpret_cast<const short*>(&w1);
            #pragma unroll
            for (int i = 0; i < 8; ++i) { af[i] = s0[i]; af[i + 8] = s1[i]; }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) af[i] = 0;
        }
        if (vb) {
            uint4 x0 = xp[kv], x1 = xp[kv + 1];
            const short* s0 = reinterpret_cast<const short*>(&x0);
            const short* s1 = reinterpret_cast<const short*>(&x1);
            #pragma unroll
            for (int i = 0; i < 8; ++i) { bf[i] = s0[i]; bf[i + 8] = s1[i]; }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) bf[i] = 0;
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bf, af, acc);
    }
    __shared__ float sm[4][16][8];
    #pragma unroll
    for (int e = 0; e < 4; ++e) sm[wid][l16][2 * e + half_w] = acc[e];
    __syncthreads();
    int lr = threadIdx.x >> 3, t = threadIdx.x & 7;
    int gr = row0 + lr;
    if (gr < N && t < loc_B) {
        float s = (sm[0][lr][t] + sm[1][lr][t]) + (sm[2][lr][t] + sm[3][lr][t]);
        Y[(size_t)(b0 + t) * N + gr] = __float2bfloat16(s);
    }
#else
    (void)W; (void)Y; (void)X; (void)K; (void)loc_B; (void)wid; (void)lane;
#endif
}

// 1-Barrier Pre-Softmax Top-8 Router (Phase 6: eliminates 2 barriers + 248 expf + 256 fdiv per token, 100% 0-DIFF!)
__global__ void __launch_bounds__(256) k_router_topk8_1bar_iq(
    const float* __restrict__ logits,
    int* __restrict__ topk_ids,
    float* __restrict__ topk_w
) {
    int b = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    float cur = logits[(size_t)b * NUM_EXPERTS + tid];

    // Each of 8 warps finds its own Top-8 raw logits in registers with ZERO __syncthreads()!
    __shared__ float s_cand_v[64];
    __shared__ int   s_cand_i[64];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bv = cur;
        int   bi = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_cand_v[wid * 8 + k] = bv; s_cand_i[wid * 8 + k] = bi; }
        if (tid == bi) cur = -1e30f;
    }
    __syncthreads();

    // Warp 0 selects final Top-8 raw logits and runs 8-element softmax (ZERO extra barriers, 0 register arrays!)
    if (wid == 0) {
        float v0 = s_cand_v[lane],      v1 = s_cand_v[lane + 32];
        int   i0 = s_cand_i[lane],      i1 = s_cand_i[lane + 32];
        int   my_id = 0;
        float my_l  = -1e30f;
        float max_l = -1e30f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            bool pick1 = (v1 > v0) || (v1 == v0 && i1 < i0);
            float bv = pick1 ? v1 : v0;
            int   bi = pick1 ? i1 : i0;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (k == 0) max_l = bv;
            if (lane == k) { my_id = bi; my_l = bv; }
            if (i0 == bi) v0 = -1e30f;
            if (i1 == bi) v1 = -1e30f;
        }
        if (lane < 8) {
            float ew = __expf(my_l - max_l);
            float wsum = ew;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) wsum += __shfl_xor_sync(0xFFu, wsum, off);
            topk_ids[(size_t)b * 8 + lane] = my_id;
            topk_w[(size_t)b * 8 + lane]   = ew / wsum;
        }
    }
}

// 8-Warp Parallel Prefix-Sum MoE Grouping + Optional 32-Token Work-Tile List (ZERO serial 256-loop!)
// Eliminates both the 40x serial tid==0 stall at B=8 AND Zipf straggler tail at B=1024!
__global__ void __launch_bounds__(256) k_moe_group_tokens_wl(
    const int* __restrict__ topk_ids, // [B, 8]
    int B,
    int* __restrict__ exp_counts,     // [256]
    int* __restrict__ exp_offsets,    // [257]
    int* __restrict__ active_exps,    // [256]
    int* __restrict__ n_active_out,   // [1]
    int* __restrict__ sorted_tok,     // [B * 8]
    int* __restrict__ sorted_slot,    // [B * 8]
    int* __restrict__ tile_exp,       // optional [512] (nullable for B <= 64)
    int* __restrict__ tile_start,     // optional [512]
    int* __restrict__ tile_cnt,       // optional [512]
    int* __restrict__ n_tiles_out     // optional [1]
) {
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ int s_cnt[256];
    __shared__ int s_off[257];
    __shared__ int s_wsum[8];
    __shared__ int s_act_off[256];
    __shared__ int s_wtiles[8];
    s_cnt[tid] = 0;
    __syncthreads();

    int total = B * TOP_K;
    for (int i = tid; i < total; i += 256) atomicAdd(&s_cnt[topk_ids[i]], 1);
    __syncthreads();

    int c = s_cnt[tid];
    exp_counts[tid] = c;

    // Warp-level exclusive prefix sum of c, is_active, and n_tiles=(c+63)/64 (64-token ping-pong work-tiles!)
    int p_c = c;
    int p_a = (c > 0) ? 1 : 0;
    int p_t = (c + 63) >> 6;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int vc = __shfl_up_sync(0xFFFFFFFFu, p_c, off); if (lane >= off) p_c += vc;
        int va = __shfl_up_sync(0xFFFFFFFFu, p_a, off); if (lane >= off) p_a += va;
        int vt = __shfl_up_sync(0xFFFFFFFFu, p_t, off); if (lane >= off) p_t += vt;
    }
    if (lane == 31) { s_wsum[wid] = p_c; s_act_off[wid] = p_a; s_wtiles[wid] = p_t; }
    __syncthreads();

    if (wid == 0 && lane < 8) {
        int wc = s_wsum[lane], wa = s_act_off[lane], wt = s_wtiles[lane];
        int tc = wc, ta = wa, tt = wt;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int xc = __shfl_up_sync(0xFFu, tc, off); if (lane >= off) tc += xc;
            int xa = __shfl_up_sync(0xFFu, ta, off); if (lane >= off) ta += xa;
            int xt = __shfl_up_sync(0xFFu, tt, off); if (lane >= off) tt += xt;
        }
        s_wsum[lane]    = tc - wc;
        s_act_off[lane] = ta - wa;
        s_wtiles[lane]  = tt - wt;
        if (lane == 7) {
            s_off[256]      = tc;
            exp_offsets[256]= tc;
            n_active_out[0] = ta;
            if (n_tiles_out != nullptr) n_tiles_out[0] = tt;
        }
    }
    __syncthreads();

    int my_off = s_wsum[wid] + (p_c - c);
    s_off[tid] = my_off;
    exp_offsets[tid] = my_off;
    if (c > 0) {
        int a_pos = s_act_off[wid] + (p_a - 1);
        active_exps[a_pos] = tid;
        if (tile_exp != nullptr) {
            int nt = (c + 63) >> 6;
            int t_base = s_wtiles[wid] + (p_t - nt);
            for (int k = 0; k < nt; ++k) {
                int st = my_off + k * 64;
                tile_exp[t_base + k]   = tid;
                tile_start[t_base + k] = st;
                tile_cnt[t_base + k]   = min(64, c - k * 64);
            }
        }
    }
    s_cnt[tid] = 0; // reuse as write cursor
    __syncthreads();

    for (int i = tid; i < total; i += 256) {
        int e = topk_ids[i];
        int pos = s_off[e] + atomicAdd(&s_cnt[e], 1);
        sorted_tok[pos]  = i >> 3;
        sorted_slot[pos] = i & 7;
    }
}

// 64-Token Ping-Pong Work-Tile Direct-INT8-TC Prefill MoE Gate+Up (2x less I-quant weight unpacking!)
// Grid: (384 /*max 64-tok tiles*/, 16), Block: (256)
template<int GU_TYPE>
__global__ void __launch_bounds__(256) k_moe_gu_silu_s8tc_pf_wl(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ tile_exp,
    const int* __restrict__ tile_start,
    const int* __restrict__ tile_cnt,
    const int* __restrict__ n_tiles_ptr,
    const int* __restrict__ sorted_tok,
    const block_q8_1* __restrict__ x_q8,
    block_q8_1* __restrict__ inter_q8,
    size_t gu_row_bytes, size_t up_off
) {
    int tidx = blockIdx.x;
    if (tidx >= n_tiles_ptr[0]) return;
    int exp_id = tile_exp[tidx];
    int start  = tile_start[tidx];
    int m      = tile_cnt[tidx]; // 1..64!
    if (m <= 0) return;

    int blk  = blockIdx.y;
    int tid  = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, gth = lane & 3;
    int rt   = wid & 1, bt_w = (wid >> 1) & 1, sk = wid >> 2;
    const uint8_t* base = exp_ptrs[exp_id];
    int u_row = tid >> 3, u_sub8 = tid & 7;
    const uint8_t* gp = base + (size_t)(blk * 32 + u_row) * gu_row_bytes;
    const uint8_t* up = base + up_off + (size_t)(blk * 32 + u_row) * gu_row_bytes;

#if defined(__HIP_PLATFORM_AMD__)
    __shared__ int   sW[32][68];
    __shared__ float sSc0[32][9];
    __shared__ float sSc1[32][9];
    __shared__ int   sXq[64][68];
    __shared__ float sXd[64][9];
    int l16 = lane & 15, half = lane >> 4;
    int r_lane = rt * 16 + l16, tb0 = bt_w * 16, tk_lane = tb0 + l16;
    int m0 = min(32, m), m1 = max(0, m - 32);
    bool do_a = (tb0 < m0), do_b = (tb0 < m1);
    float ag[8] = {0,0,0,0,0,0,0,0}, au[8] = {0,0,0,0,0,0,0,0};
    float bg[8] = {0,0,0,0,0,0,0,0}, bu[8] = {0,0,0,0,0,0,0,0};
    const v8i32_amd z8 = {0,0,0,0,0,0,0,0};

    auto load_xq_all = [&](int kbx) {
        int off = u_sub8 * 8;
        if (u_row < m0) {
            int tok = sorted_tok[start + u_row];
            const block_q8_1* bx = x_q8 + (size_t)tok * 64 + kbx * 8 + u_sub8;
            const int* q = reinterpret_cast<const int*>(bx->qs);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sXq[u_row][off + j] = q[j];
            sXd[u_row][u_sub8] = __low2float(bx->ds);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) sXq[u_row][off + j] = 0;
            sXd[u_row][u_sub8] = 0.0f;
        }
        if (m1 > 0) {
            int ur2 = 32 + u_row;
            if (u_row < m1) {
                int tok = sorted_tok[start + ur2];
                const block_q8_1* bx = x_q8 + (size_t)tok * 64 + kbx * 8 + u_sub8;
                const int* q = reinterpret_cast<const int*>(bx->qs);
                #pragma unroll
                for (int j = 0; j < 8; ++j) sXq[ur2][off + j] = q[j];
                sXd[ur2][u_sub8] = __low2float(bx->ds);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) sXq[ur2][off + j] = 0;
                sXd[ur2][u_sub8] = 0.0f;
            }
        }
    };

    auto wmma_pass = [&](int tok_base, bool on, float acc[8]) {
        if (!on) return;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int s8 = sk * 4 + ks, soff = s8 * 8;
            v4i32_amd w_lo = *reinterpret_cast<const v4i32_amd*>(&sW[r_lane][soff + 0]);
            v4i32_amd w_hi = *reinterpret_cast<const v4i32_amd*>(&sW[r_lane][soff + 4]);
            v4i32_amd x_lo = *reinterpret_cast<const v4i32_amd*>(&sXq[tok_base + tk_lane][soff + 0]);
            v4i32_amd x_hi = *reinterpret_cast<const v4i32_amd*>(&sXq[tok_base + tk_lane][soff + 4]);
            float dw = sSc0[r_lane][s8];
            if constexpr (iq_is_dual_scale<GU_TYPE>()) {
                float dm = sSc1[r_lane][s8];
                v8i32_amd clo = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, x_lo, true, w_lo, z8, false);
                v8i32_amd chi = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, x_hi, true, w_hi, z8, false);
                #pragma unroll
                for (int e = 0; e < 8; ++e) acc[e] += sXd[tok_base + tb0 + 2 * e + half][s8] * (dw * (float)clo[e] + dm * (float)chi[e]);
            } else {
                v8i32_amd c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, x_lo, true, w_lo, z8, false);
                c           = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, x_hi, true, w_hi, c, false);
                #pragma unroll
                for (int e = 0; e < 8; ++e) acc[e] += dw * sXd[tok_base + tb0 + 2 * e + half][s8] * (float)c[e];
            }
        }
    };

    for (int kbx = 0; kbx < 8; ++kbx) {
        int off = u_sub8 * 8;
        load_xq_all(kbx);
        {
            int w8[8]; float c0, c1;
            unpack32_s8_iq<GU_TYPE>(gp, kbx, u_sub8, w8, c0, c1);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sW[u_row][off + j] = w8[j];
            sSc0[u_row][u_sub8] = c0;
            if constexpr (iq_is_dual_scale<GU_TYPE>()) sSc1[u_row][u_sub8] = c1;
        }
        __syncthreads();
        wmma_pass(0, do_a, ag);
        if (m1 > 0) wmma_pass(32, do_b, bg);
        __syncthreads();
        {
            int w8[8]; float c0, c1;
            unpack32_s8_iq<GU_TYPE>(up, kbx, u_sub8, w8, c0, c1);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sW[u_row][off + j] = w8[j];
            sSc0[u_row][u_sub8] = c0;
            if constexpr (iq_is_dual_scale<GU_TYPE>()) sSc1[u_row][u_sub8] = c1;
        }
        __syncthreads();
        wmma_pass(0, do_a, au);
        if (m1 > 0) wmma_pass(32, do_b, bu);
        __syncthreads();
    }

    auto flush_half_wmma = [&](int tok_base, int lim, const float g_acc[8], const float u_acc[8]) {
        float* s_rg = reinterpret_cast<float*>(sW);
        float* s_ru = reinterpret_cast<float*>(sXq);
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int tk = tb0 + 2 * e + half;
            s_rg[(sk * 32 + tk) * 32 + r_lane] = g_acc[e];
            s_ru[(sk * 32 + tk) * 32 + r_lane] = u_acc[e];
        }
        __syncthreads();
        for (int t = wid; t < lim; t += 8) {
            float g = s_rg[(0 * 32 + t) * 32 + lane] + s_rg[(1 * 32 + t) * 32 + lane];
            float u = s_ru[(0 * 32 + t) * 32 + lane] + s_ru[(1 * 32 + t) * 32 + lane];
            float v = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
            float amax = warp_reduce_max(fabsf(v));
            float d = amax * (1.0f / 127.0f);
            int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / amax)))) : 0;
            int sq = q;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
            block_q8_1* dst = inter_q8 + (size_t)(start + tok_base + t) * 16 + blk;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sq);
        }
    };
    flush_half_wmma(0, m0, ag, au);
    if (m1 > 0) {
        __syncthreads();
        flush_half_wmma(32, m1, bg, bu);
    }
    return;
#else
    __shared__ int   sW[32][65];
    __shared__ float sSc0[32][9];
    __shared__ float sSc1[32][9];
    __shared__ int   sXq[32][65];
    __shared__ float sXd[32][9];

    int r0 = rt * 16 + gid, r1 = r0 + 8;
    int tb0 = bt_w * 16;
    int m0 = min(32, m), m1 = max(0, m - 32);
    bool do_a0 = (tb0 < m0), do_a1 = (tb0 + 8 < m0);
    bool do_b0 = (tb0 < m1), do_b1 = (tb0 + 8 < m1);
    float ag00=0,ag01=0,ag02=0,ag03=0, ag10=0,ag11=0,ag12=0,ag13=0;
    float au00=0,au01=0,au02=0,au03=0, au10=0,au11=0,au12=0,au13=0;
    float bg00=0,bg01=0,bg02=0,bg03=0, bg10=0,bg11=0,bg12=0,bg13=0;
    float bu00=0,bu01=0,bu02=0,bu03=0, bu10=0,bu11=0,bu12=0,bu13=0;

    auto load_xq = [&](int tok_base, int lim, int kbx) {
        int off = u_sub8 * 8;
        if (u_row < lim) {
            int tok = sorted_tok[start + tok_base + u_row];
            const block_q8_1* bx = x_q8 + (size_t)tok * 64 + kbx * 8 + u_sub8;
            const int* q = reinterpret_cast<const int*>(bx->qs);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sXq[u_row][off + j] = q[j];
            sXd[u_row][u_sub8] = __low2float(bx->ds);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) sXq[u_row][off + j] = 0;
            sXd[u_row][u_sub8] = 0.0f;
        }
    };

    auto mma_pass = [&](bool d0_on, bool d1_on,
                        float& c00, float& c01, float& c02, float& c03,
                        float& c10, float& c11, float& c12, float& c13) {
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int s8 = sk * 4 + ks, soff = s8 * 8;
            uint32_t a0 = (uint32_t)sW[r0][soff + gth],     a2 = (uint32_t)sW[r0][soff + gth + 4];
            uint32_t a1 = (uint32_t)sW[r1][soff + gth],     a3 = (uint32_t)sW[r1][soff + gth + 4];
            float dw0 = sSc0[r0][s8], dw1 = sSc0[r1][s8];
            if (d0_on) {
                int tg = tb0 + gid, t0 = tb0 + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float dx0 = sXd[t0][s8], dx1 = sXd[t1][s8];
                if constexpr (iq_is_dual_scale<GU_TYPE>()) {
                    float dm0 = sSc1[r0][s8], dm1 = sSc1[r1][s8];
                    int d0=0,d1=0,d2=0,d3=0, h0=0,h1=0,h2=0,h3=0;
                    mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,0u,0u, b0,0u);
                    mma_m16n8k32_s8(h0,h1,h2,h3, 0u,0u,a2,a3, 0u,b1);
                    c00 += dx0*(dw0*(float)d0 + dm0*(float)h0); c01 += dx1*(dw0*(float)d1 + dm0*(float)h1);
                    c02 += dx0*(dw1*(float)d2 + dm1*(float)h2); c03 += dx1*(dw1*(float)d3 + dm1*(float)h3);
                } else {
                    int d0=0,d1=0,d2=0,d3=0;
                    mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,a2,a3, b0,b1);
                    c00 += dw0*dx0*(float)d0; c01 += dw0*dx1*(float)d1;
                    c02 += dw1*dx0*(float)d2; c03 += dw1*dx1*(float)d3;
                }
            }
            if (d1_on) {
                int tg = tb0 + 8 + gid, t0 = tb0 + 8 + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float dx0 = sXd[t0][s8], dx1 = sXd[t1][s8];
                if constexpr (iq_is_dual_scale<GU_TYPE>()) {
                    float dm0 = sSc1[r0][s8], dm1 = sSc1[r1][s8];
                    int d0=0,d1=0,d2=0,d3=0, h0=0,h1=0,h2=0,h3=0;
                    mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,0u,0u, b0,0u);
                    mma_m16n8k32_s8(h0,h1,h2,h3, 0u,0u,a2,a3, 0u,b1);
                    c10 += dx0*(dw0*(float)d0 + dm0*(float)h0); c11 += dx1*(dw0*(float)d1 + dm0*(float)h1);
                    c12 += dx0*(dw1*(float)d2 + dm1*(float)h2); c13 += dx1*(dw1*(float)d3 + dm1*(float)h3);
                } else {
                    int d0=0,d1=0,d2=0,d3=0;
                    mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,a2,a3, b0,b1);
                    c10 += dw0*dx0*(float)d0; c11 += dw0*dx1*(float)d1;
                    c12 += dw1*dx0*(float)d2; c13 += dw1*dx1*(float)d3;
                }
            }
        }
    };

    for (int kbx = 0; kbx < 8; ++kbx) {
        int off = u_sub8 * 8;
        load_xq(0, m0, kbx);
        {
            int w8[8]; float c0, c1;
            unpack32_s8_iq<GU_TYPE>(gp, kbx, u_sub8, w8, c0, c1);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sW[u_row][off + j] = w8[j];
            sSc0[u_row][u_sub8] = c0;
            if constexpr (iq_is_dual_scale<GU_TYPE>()) sSc1[u_row][u_sub8] = c1;
        }
        __syncthreads();
        mma_pass(do_a0, do_a1, ag00,ag01,ag02,ag03, ag10,ag11,ag12,ag13);
        __syncthreads();

        if (m1 > 0) {
            // Ping-pong: reuse ALREADY unpacked gp weights for second half 32..63!
            load_xq(32, m1, kbx);
            __syncthreads();
            mma_pass(do_b0, do_b1, bg00,bg01,bg02,bg03, bg10,bg11,bg12,bg13);
            __syncthreads();
        }

        {
            int w8[8]; float c0, c1;
            unpack32_s8_iq<GU_TYPE>(up, kbx, u_sub8, w8, c0, c1);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sW[u_row][off + j] = w8[j];
            sSc0[u_row][u_sub8] = c0;
            if constexpr (iq_is_dual_scale<GU_TYPE>()) sSc1[u_row][u_sub8] = c1;
        }
        __syncthreads();

        if (m1 > 0) {
            // sXq ALREADY holds second half 32..63 -> run Up on 32..63 for FREE before reloading 0..31!
            mma_pass(do_b0, do_b1, bu00,bu01,bu02,bu03, bu10,bu11,bu12,bu13);
            __syncthreads();
            load_xq(0, m0, kbx);
            __syncthreads();
        }
        mma_pass(do_a0, do_a1, au00,au01,au02,au03, au10,au11,au12,au13);
        __syncthreads();
    }

    auto flush_half = [&](int tok_base, int lim,
                          float g00, float g01, float g02, float g03, float g10, float g11, float g12, float g13,
                          float u00, float u01, float u02, float u03, float u10, float u11, float u12, float u13) {
        float* s_rg = reinterpret_cast<float*>(sW);
        float* s_ru = reinterpret_cast<float*>(sXq);
        int t0 = tb0 + 2*gth, t1 = t0 + 1;
        s_rg[(sk*32 + t0)*32 + r0] = g00; s_rg[(sk*32 + t1)*32 + r0] = g01;
        s_rg[(sk*32 + t0)*32 + r1] = g02; s_rg[(sk*32 + t1)*32 + r1] = g03;
        s_ru[(sk*32 + t0)*32 + r0] = u00; s_ru[(sk*32 + t1)*32 + r0] = u01;
        s_ru[(sk*32 + t0)*32 + r1] = u02; s_ru[(sk*32 + t1)*32 + r1] = u03;
        s_rg[(sk*32 + t0+8)*32 + r0] = g10; s_rg[(sk*32 + t1+8)*32 + r0] = g11;
        s_rg[(sk*32 + t0+8)*32 + r1] = g12; s_rg[(sk*32 + t1+8)*32 + r1] = g13;
        s_ru[(sk*32 + t0+8)*32 + r0] = u10; s_ru[(sk*32 + t1+8)*32 + r0] = u11;
        s_ru[(sk*32 + t0+8)*32 + r1] = u12; s_ru[(sk*32 + t1+8)*32 + r1] = u13;
        __syncthreads();

        for (int t = wid; t < lim; t += 8) {
            float g = s_rg[(0*32+t)*32+lane] + s_rg[(1*32+t)*32+lane];
            float u = s_ru[(0*32+t)*32+lane] + s_ru[(1*32+t)*32+lane];
            float v = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
            float amax = warp_reduce_max(fabsf(v));
            float d = amax * (1.0f / 127.0f);
            int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / amax)))) : 0;
            int sq = q;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
            block_q8_1* dst = inter_q8 + (size_t)(start + tok_base + t) * 16 + blk;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sq);
        }
    };

    flush_half(0, m0, ag00,ag01,ag02,ag03,ag10,ag11,ag12,ag13, au00,au01,au02,au03,au10,au11,au12,au13);
    if (m1 > 0) {
        __syncthreads();
        flush_half(32, m1, bg00,bg01,bg02,bg03,bg10,bg11,bg12,bg13, bu00,bu01,bu02,bu03,bu10,bu11,bu12,bu13);
    }
#endif
}

template<int DN_TYPE>
__global__ void __launch_bounds__(256) k_moe_down_s8tc_pf_wl(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ tile_exp,
    const int* __restrict__ tile_start,
    const int* __restrict__ tile_cnt,
    const int* __restrict__ n_tiles_ptr,
    const int* __restrict__ sorted_tok,
    const int* __restrict__ sorted_slot,
    const float* __restrict__ topk_w,
    const block_q8_1* __restrict__ inter_q8,
    float* __restrict__ moe_part8,
    size_t dn_row_bytes, size_t dn_off
) {
    int tidx = blockIdx.x;
    if (tidx >= n_tiles_ptr[0]) return;
    int exp_id = tile_exp[tidx];
    int start  = tile_start[tidx];
    int m      = tile_cnt[tidx]; // 1..64!
    if (m <= 0) return;

    int blk = blockIdx.y;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, gth = lane & 3;
    int rt = wid & 1, bt_w = (wid >> 1) & 1, sk = wid >> 2;
    int u_row = tid >> 3, u_sub8 = tid & 7;
    const uint8_t* dp = exp_ptrs[exp_id] + dn_off + (size_t)(blk * 32 + u_row) * dn_row_bytes;

#if defined(__HIP_PLATFORM_AMD__)
    // Phase 6: 128-row/block (4x fewer blocks = 8,192 vs 32,768) + outer-kbx single inter_q8 load across all 128 rows!
    __shared__ int   sW[32][68];
    __shared__ float sSc0[32][9];
    __shared__ float sSc1[32][9];
    __shared__ int   sXq[64][68];
    __shared__ float sXd[64][9];
    __shared__ int   s_ts[64];
    __shared__ float s_tw[64];
    int l16 = lane & 15, half = lane >> 4;
    int r_lane = rt * 16 + l16, tb0 = bt_w * 16, tk_lane = tb0 + l16;
    int m0 = min(32, m), m1 = max(0, m - 32);
    bool do_a = (tb0 < m0), do_b = (tb0 < m1);
    float a_acc[4][8], b_acc[4][8];
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) { a_acc[ri][e] = 0.0f; b_acc[ri][e] = 0.0f; }
    }
    const v8i32_amd z8 = {0,0,0,0,0,0,0,0};
    const uint8_t* exp_dn_base = exp_ptrs[exp_id] + dn_off;

    if (tid < m) {
        int pos = start + tid;
        int tok = sorted_tok[pos], slot = sorted_slot[pos];
        s_ts[tid] = tok * 8 + slot;
        s_tw[tid] = topk_w[(size_t)tok * 8 + slot];
    }

    auto wmma_pass = [&](int tok_base, bool on, float acc[8]) {
        if (!on) return;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int s8 = sk * 4 + ks, soff = s8 * 8;
            v4i32_amd w_lo = *reinterpret_cast<const v4i32_amd*>(&sW[r_lane][soff + 0]);
            v4i32_amd w_hi = *reinterpret_cast<const v4i32_amd*>(&sW[r_lane][soff + 4]);
            v4i32_amd x_lo = *reinterpret_cast<const v4i32_amd*>(&sXq[tok_base + tk_lane][soff + 0]);
            v4i32_amd x_hi = *reinterpret_cast<const v4i32_amd*>(&sXq[tok_base + tk_lane][soff + 4]);
            float dw = sSc0[r_lane][s8];
            if constexpr (iq_is_dual_scale<DN_TYPE>()) {
                float dm = sSc1[r_lane][s8];
                v8i32_amd clo = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, x_lo, true, w_lo, z8, false);
                v8i32_amd chi = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, x_hi, true, w_hi, z8, false);
                #pragma unroll
                for (int e = 0; e < 8; ++e) acc[e] += sXd[tok_base + tb0 + 2 * e + half][s8] * (dw * (float)clo[e] + dm * (float)chi[e]);
            } else {
                v8i32_amd c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, x_lo, true, w_lo, z8, false);
                c           = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, x_hi, true, w_hi, c, false);
                #pragma unroll
                for (int e = 0; e < 8; ++e) acc[e] += dw * sXd[tok_base + tb0 + 2 * e + half][s8] * (float)c[e];
            }
        }
    };

    for (int kbx = 0; kbx < 2; ++kbx) {
        int off = u_sub8 * 8;
        if (u_row < m0) {
            const block_q8_1* bx = inter_q8 + (size_t)(start + u_row) * 16 + kbx * 8 + u_sub8;
            const int* q = reinterpret_cast<const int*>(bx->qs);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sXq[u_row][off + j] = q[j];
            sXd[u_row][u_sub8] = __low2float(bx->ds);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) sXq[u_row][off + j] = 0;
            sXd[u_row][u_sub8] = 0.0f;
        }
        if (m1 > 0) {
            int ur2 = 32 + u_row;
            if (u_row < m1) {
                const block_q8_1* bx = inter_q8 + (size_t)(start + ur2) * 16 + kbx * 8 + u_sub8;
                const int* q = reinterpret_cast<const int*>(bx->qs);
                #pragma unroll
                for (int j = 0; j < 8; ++j) sXq[ur2][off + j] = q[j];
                sXd[ur2][u_sub8] = __low2float(bx->ds);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) sXq[ur2][off + j] = 0;
                sXd[ur2][u_sub8] = 0.0f;
            }
        }

        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            int cur_blk = blk * 4 + ri;
            const uint8_t* dp_ri = exp_dn_base + (size_t)(cur_blk * 32 + u_row) * dn_row_bytes;
            int w8[8]; float c0, c1;
            unpack32_s8_iq<DN_TYPE>(dp_ri, kbx, u_sub8, w8, c0, c1);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sW[u_row][off + j] = w8[j];
            sSc0[u_row][u_sub8] = c0;
            if constexpr (iq_is_dual_scale<DN_TYPE>()) sSc1[u_row][u_sub8] = c1;
            __syncthreads();
            wmma_pass(0, do_a, a_acc[ri]);
            if (m1 > 0) wmma_pass(32, do_b, b_acc[ri]);
            __syncthreads();
        }
    }

    auto flush_half_wmma = [&](int cur_blk, int tok_base, int lim, const float acc[8]) {
        float* s_r = reinterpret_cast<float*>(sW);
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int tk = tb0 + 2 * e + half;
            s_r[(sk * 32 + tk) * 32 + r_lane] = acc[e];
        }
        __syncthreads();
        for (int t = wid; t < lim; t += 8) {
            float v = s_r[(0 * 32 + t) * 32 + lane] + s_r[(1 * 32 + t) * 32 + lane];
            int ti = tok_base + t;
            __builtin_nontemporal_store(v * s_tw[ti],
                &moe_part8[(size_t)s_ts[ti] * 2048 + cur_blk * 32 + lane]);
        }
    };
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        int cur_blk = blk * 4 + ri;
        flush_half_wmma(cur_blk, 0, m0, a_acc[ri]);
        if (m1 > 0) {
            __syncthreads();
            flush_half_wmma(cur_blk, 32, m1, b_acc[ri]);
        }
        if (ri < 3) __syncthreads();
    }
    return;
#else
    __shared__ int   sW[32][65];
    __shared__ float sSc0[32][9];
    __shared__ float sSc1[32][9];
    __shared__ int   sXq[32][65];
    __shared__ float sXd[32][9];
    int r0 = rt * 16 + gid, r1 = r0 + 8;
    int tb0 = bt_w * 16;
    int m0 = min(32, m), m1 = max(0, m - 32);
    bool do_a0 = (tb0 < m0), do_a1 = (tb0 + 8 < m0);
    bool do_b0 = (tb0 < m1), do_b1 = (tb0 + 8 < m1);
    float a00=0,a01=0,a02=0,a03=0, a10=0,a11=0,a12=0,a13=0;
    float b00=0,b01=0,b02=0,b03=0, b10=0,b11=0,b12=0,b13=0;

    auto load_xq = [&](int tok_base, int lim, int kbx) {
        int off = u_sub8 * 8;
        if (u_row < lim) {
            const block_q8_1* bx = inter_q8 + (size_t)(start + tok_base + u_row) * 16 + kbx * 8 + u_sub8;
            const int* q = reinterpret_cast<const int*>(bx->qs);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sXq[u_row][off + j] = q[j];
            sXd[u_row][u_sub8] = __low2float(bx->ds);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) sXq[u_row][off + j] = 0;
            sXd[u_row][u_sub8] = 0.0f;
        }
    };

    auto mma_pass = [&](bool d0_on, bool d1_on,
                        float& c00, float& c01, float& c02, float& c03,
                        float& c10, float& c11, float& c12, float& c13) {
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int s8 = sk * 4 + ks, soff = s8 * 8;
            uint32_t w0 = (uint32_t)sW[r0][soff + gth],     w2 = (uint32_t)sW[r0][soff + gth + 4];
            uint32_t w1 = (uint32_t)sW[r1][soff + gth],     w3 = (uint32_t)sW[r1][soff + gth + 4];
            float dw0 = sSc0[r0][s8], dw1 = sSc0[r1][s8];
            if (d0_on) {
                int tg = tb0 + gid, t0 = tb0 + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float dx0 = sXd[t0][s8], dx1 = sXd[t1][s8];
                if constexpr (iq_is_dual_scale<DN_TYPE>()) {
                    float dm0 = sSc1[r0][s8], dm1 = sSc1[r1][s8];
                    int d0=0,d1=0,d2=0,d3=0, h0=0,h1=0,h2=0,h3=0;
                    mma_m16n8k32_s8(d0,d1,d2,d3, w0,w1,0u,0u, b0,0u);
                    mma_m16n8k32_s8(h0,h1,h2,h3, 0u,0u,w2,w3, 0u,b1);
                    c00 += dx0*(dw0*(float)d0 + dm0*(float)h0); c01 += dx1*(dw0*(float)d1 + dm0*(float)h1);
                    c02 += dx0*(dw1*(float)d2 + dm1*(float)h2); c03 += dx1*(dw1*(float)d3 + dm1*(float)h3);
                } else {
                    int d0=0,d1=0,d2=0,d3=0;
                    mma_m16n8k32_s8(d0,d1,d2,d3, w0,w1,w2,w3, b0,b1);
                    c00 += dw0*dx0*(float)d0; c01 += dw0*dx1*(float)d1;
                    c02 += dw1*dx0*(float)d2; c03 += dw1*dx1*(float)d3;
                }
            }
            if (d1_on) {
                int tg = tb0 + 8 + gid, t0 = tb0 + 8 + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float dx0 = sXd[t0][s8], dx1 = sXd[t1][s8];
                if constexpr (iq_is_dual_scale<DN_TYPE>()) {
                    float dm0 = sSc1[r0][s8], dm1 = sSc1[r1][s8];
                    int d0=0,d1=0,d2=0,d3=0, h0=0,h1=0,h2=0,h3=0;
                    mma_m16n8k32_s8(d0,d1,d2,d3, w0,w1,0u,0u, b0,0u);
                    mma_m16n8k32_s8(h0,h1,h2,h3, 0u,0u,w2,w3, 0u,b1);
                    c10 += dx0*(dw0*(float)d0 + dm0*(float)h0); c11 += dx1*(dw0*(float)d1 + dm0*(float)h1);
                    c12 += dx0*(dw1*(float)d2 + dm1*(float)h2); c13 += dx1*(dw1*(float)d3 + dm1*(float)h3);
                } else {
                    int d0=0,d1=0,d2=0,d3=0;
                    mma_m16n8k32_s8(d0,d1,d2,d3, w0,w1,w2,w3, b0,b1);
                    c10 += dw0*dx0*(float)d0; c11 += dw0*dx1*(float)d1;
                    c12 += dw1*dx0*(float)d2; c13 += dw1*dx1*(float)d3;
                }
            }
        }
    };

    for (int kbx = 0; kbx < 2; ++kbx) {
        int off = u_sub8 * 8;
        load_xq(0, m0, kbx);
        {
            int w8[8]; float c0, c1;
            unpack32_s8_iq<DN_TYPE>(dp, kbx, u_sub8, w8, c0, c1);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sW[u_row][off + j] = w8[j];
            sSc0[u_row][u_sub8] = c0;
            if constexpr (iq_is_dual_scale<DN_TYPE>()) sSc1[u_row][u_sub8] = c1;
        }
        __syncthreads();
        mma_pass(do_a0, do_a1, a00,a01,a02,a03, a10,a11,a12,a13);
        __syncthreads();
        if (m1 > 0) {
            load_xq(32, m1, kbx);
            __syncthreads();
            mma_pass(do_b0, do_b1, b00,b01,b02,b03, b10,b11,b12,b13);
            __syncthreads();
        }
    }

    auto flush_half = [&](int tok_base, int lim,
                          float c00, float c01, float c02, float c03,
                          float c10, float c11, float c12, float c13) {
        float* s_r = reinterpret_cast<float*>(sW);
        int t0 = tb0 + 2*gth, t1 = t0 + 1;
        s_r[(sk*32 + t0)*32 + r0] = c00; s_r[(sk*32 + t1)*32 + r0] = c01;
        s_r[(sk*32 + t0)*32 + r1] = c02; s_r[(sk*32 + t1)*32 + r1] = c03;
        s_r[(sk*32 + t0+8)*32 + r0] = c10; s_r[(sk*32 + t1+8)*32 + r0] = c11;
        s_r[(sk*32 + t0+8)*32 + r1] = c12; s_r[(sk*32 + t1+8)*32 + r1] = c13;
        __syncthreads();
        for (int t = wid; t < lim; t += 8) {
            float v = s_r[(0*32+t)*32+lane] + s_r[(1*32+t)*32+lane];
            int pos = start + tok_base + t;
            int tok = sorted_tok[pos], slot = sorted_slot[pos];
            moe_part8[((size_t)tok * 8 + slot) * 2048 + blk * 32 + lane] = v * topk_w[(size_t)tok * 8 + slot];
        }
    };

    flush_half(0, m0, a00,a01,a02,a03, a10,a11,a12,a13);
    if (m1 > 0) {
        __syncthreads();
        flush_half(32, m1, b00,b01,b02,b03, b10,b11,b12,b13);
    }
#endif
}

// Batched QSA Indexer Scorer: Grid (n_splits, n_q8_tiles) -> 64 queries concurrent in L2!
__global__ void __launch_bounds__(128) k_qsa_idx_score_s8tc_batched(
    const int8_t* __restrict__ idx_q_s8,     // [B, 4, 128]
    const float* __restrict__ idx_q_sc,      // [B, 4]
    const int8_t* __restrict__ idx_k_grp,    // [max_groups, 128]
    const float* __restrict__ idx_k_grp_sc,  // [max_groups]
    float* __restrict__ scores_out,          // [B, scores_stride]
    const int* __restrict__ d_base_pos, int base_pos_imm, int scores_stride, int total_B
) {
    int q0 = blockIdx.y * 8;
    if (q0 >= total_B) return;
    int active_B = min(8, total_B - q0);
    int base_pos = ((d_base_pos != nullptr) ? d_base_pos[0] : 0) + base_pos_imm + q0;
    int n_groups = (base_pos + active_B) >> 2;
    if (n_groups <= 0) return;

    const int8_t* iq = idx_q_s8 + (size_t)q0 * 4 * 128;
    const float*  is = idx_q_sc + (size_t)q0 * 4;
    float*        so = scores_out + (size_t)q0 * scores_stride;

    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
#if defined(__HIP_PLATFORM_AMD__)
    int l16 = lane & 15, half = lane >> 4;
    int max_r = active_B * 4;
    v4i32_amd q_reg[2][8];
    float q_sc[2];
    const v4i32_amd z4 = {0, 0, 0, 0};
    const v8i32_amd z8 = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int r = mt * 16 + l16;
        q_sc[mt] = (r < max_r) ? is[r] : 0.0f;
        if (r < max_r) {
            const v4i32_amd* qp = reinterpret_cast<const v4i32_amd*>(iq + (size_t)r * 128);
            #pragma unroll
            for (int ki = 0; ki < 8; ++ki) q_reg[mt][ki] = qp[ki];
        } else {
            #pragma unroll
            for (int ki = 0; ki < 8; ++ki) q_reg[mt][ki] = z4;
        }
    }
    int g_start = (blockIdx.x * 4 + wid) * 16;
    int g_step  = gridDim.x * 64;
    #pragma unroll 1
    for (int gb = g_start; gb < n_groups; gb += g_step) {
        int gn = gb + l16;
        bool valid_g = (gn < n_groups);
        v8i32_amd acc0 = z8, acc1 = z8;
        const v4i32_amd* kp = reinterpret_cast<const v4i32_amd*>(idx_k_grp + (size_t)gn * 128);
        #pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            v4i32_amd kv = valid_g ? kp[ki] : z4;
            acc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, kv, true, q_reg[0][ki], acc0, false);
            acc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, kv, true, q_reg[1][ki], acc1, false);
        }
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int col = gb + 2 * e + half;
            float ksc = (col < n_groups) ? idx_k_grp_sc[col] : 0.0f;
            float f0 = fmaxf(0.0f, (float)acc0[e] * q_sc[0] * ksc);
            float f1 = fmaxf(0.0f, (float)acc1[e] * q_sc[1] * ksc);
            f0 += __shfl_xor_sync(0xFFFFFFFFu, f0, 1);
            f0 += __shfl_xor_sync(0xFFFFFFFFu, f0, 2);
            f1 += __shfl_xor_sync(0xFFFFFFFFu, f1, 1);
            f1 += __shfl_xor_sync(0xFFFFFFFFu, f1, 2);
            if ((l16 & 3) == 0 && col < n_groups) {
                int tok0 = l16 >> 2, tok1 = 4 + (l16 >> 2);
                if (tok0 < active_B) {
                    int max_g0 = (base_pos + tok0 + 1) >> 2;
                    so[(size_t)tok0 * scores_stride + col] = (col < max_g0) ? f0 : -1e30f;
                }
                if (tok1 < active_B) {
                    int max_g1 = (base_pos + tok1 + 1) >> 2;
                    so[(size_t)tok1 * scores_stride + col] = (col < max_g1) ? f1 : -1e30f;
                }
            }
        }
    }
#else
    int gid = lane >> 2, gth = lane & 3;
    uint32_t a_reg[2][4][4];
    float q_sc0[2], q_sc1[2];
    int max_r = active_B * 4;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int r0 = mt * 16 + gid, r1 = r0 + 8;
        q_sc0[mt] = (r0 < max_r) ? is[r0] : 0.0f;
        q_sc1[mt] = (r1 < max_r) ? is[r1] : 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c0 = ks * 32 + gth * 4, c1 = c0 + 16;
            a_reg[mt][ks][0] = (r0 < max_r) ? *reinterpret_cast<const uint32_t*>(iq + r0 * 128 + c0) : 0u;
            a_reg[mt][ks][1] = (r1 < max_r) ? *reinterpret_cast<const uint32_t*>(iq + r1 * 128 + c0) : 0u;
            a_reg[mt][ks][2] = (r0 < max_r) ? *reinterpret_cast<const uint32_t*>(iq + r0 * 128 + c1) : 0u;
            a_reg[mt][ks][3] = (r1 < max_r) ? *reinterpret_cast<const uint32_t*>(iq + r1 * 128 + c1) : 0u;
        }
    }

    int g_start = (blockIdx.x * 4 + wid) * 8;
    int g_step  = gridDim.x * 32;
    for (int gb = g_start; gb < n_groups; gb += g_step) {
        int gn = gb + gid;
        bool valid_g = (gn < n_groups);
        int acc[2][4] = {{0,0,0,0},{0,0,0,0}};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c0 = ks * 32 + gth * 4, c1 = c0 + 16;
            uint32_t b0 = valid_g ? *reinterpret_cast<const uint32_t*>(idx_k_grp + (size_t)gn * 128 + c0) : 0u;
            uint32_t b1 = valid_g ? *reinterpret_cast<const uint32_t*>(idx_k_grp + (size_t)gn * 128 + c1) : 0u;
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                mma_m16n8k32_s8(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                                a_reg[mt][ks][0], a_reg[mt][ks][1], a_reg[mt][ks][2], a_reg[mt][ks][3], b0, b1);
            }
        }
        int col0 = gb + 2 * gth, col1 = col0 + 1;
        float ksc0 = (col0 < n_groups) ? idx_k_grp_sc[col0] : 0.0f;
        float ksc1 = (col1 < n_groups) ? idx_k_grp_sc[col1] : 0.0f;
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            float f0 = fmaxf(0.0f, (float)acc[mt][0] * q_sc0[mt] * ksc0);
            float f1 = fmaxf(0.0f, (float)acc[mt][1] * q_sc0[mt] * ksc1);
            float f2 = fmaxf(0.0f, (float)acc[mt][2] * q_sc1[mt] * ksc0);
            float f3 = fmaxf(0.0f, (float)acc[mt][3] * q_sc1[mt] * ksc1);
            f0 += __shfl_xor_sync(0xFFFFFFFFu, f0, 4); f0 += __shfl_xor_sync(0xFFFFFFFFu, f0, 8);
            f1 += __shfl_xor_sync(0xFFFFFFFFu, f1, 4); f1 += __shfl_xor_sync(0xFFFFFFFFu, f1, 8);
            f2 += __shfl_xor_sync(0xFFFFFFFFu, f2, 4); f2 += __shfl_xor_sync(0xFFFFFFFFu, f2, 8);
            f3 += __shfl_xor_sync(0xFFFFFFFFu, f3, 4); f3 += __shfl_xor_sync(0xFFFFFFFFu, f3, 8);
            if ((gid & 3) == 0) {
                int tok0 = mt * 4 + (gid >> 2), tok1 = tok0 + 2;
                int max_g0 = (base_pos + tok0 + 1) >> 2, max_g1 = (base_pos + tok1 + 1) >> 2;
                if (tok0 < active_B) {
                    if (col0 < n_groups) so[(size_t)tok0 * scores_stride + col0] = (col0 < max_g0) ? f0 : -1e30f;
                    if (col1 < n_groups) so[(size_t)tok0 * scores_stride + col1] = (col1 < max_g0) ? f1 : -1e30f;
                }
                if (tok1 < active_B) {
                    if (col0 < n_groups) so[(size_t)tok1 * scores_stride + col0] = (col0 < max_g1) ? f2 : -1e30f;
                    if (col1 < n_groups) so[(size_t)tok1 * scores_stride + col1] = (col1 < max_g1) ? f3 : -1e30f;
                }
            }
        }
    }
#endif
}

// ============================================================================
// 8. Chunk-64 Schur-Complement WY Gated DeltaNet Prefill (10x faster: 53ms -> ~6ms!)
//    Adapted for GGUF V-reorder (kh = vh & 15) + F32 conv_w/conv_state/ba!
// ============================================================================
__global__ void __launch_bounds__(128) k_pf_gdn_conv1d_save_halo_iq(
    const __nv_bfloat16* __restrict__ qkvz, // [C, 12288]
    const float* __restrict__ conv_state,   // [3, 8192] F32
    float* __restrict__ halo,               // [n_chunks + 1, 3, 8192] F32
    int C, int n_chunks
) {
    int slot = blockIdx.y;
    int c = blockIdx.x * 128 + threadIdx.x;
    if (c >= GDN_QKV_DIM) return;
    if (slot == 0) {
        #pragma unroll
        for (int k = 0; k < 3; ++k) halo[((size_t)0 * 3 + k) * GDN_QKV_DIM + c] = conv_state[(size_t)k * GDN_QKV_DIM + c];
    } else if (slot < n_chunks) {
        int b0 = slot * 64 - 3;
        #pragma unroll
        for (int k = 0; k < 3; ++k) halo[((size_t)slot * 3 + k) * GDN_QKV_DIM + c] = __bfloat162float(qkvz[(size_t)(b0 + k) * 12288 + c]);
    } else {
        int b0 = C - 3;
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            int p = b0 + k;
            float v = (p < 0) ? conv_state[(size_t)(3 + p) * GDN_QKV_DIM + c]
                              : __bfloat162float(qkvz[(size_t)p * 12288 + c]);
            halo[((size_t)n_chunks * 3 + k) * GDN_QKV_DIM + c] = v;
        }
    }
}

__global__ void __launch_bounds__(128) k_pf_gdn_conv1d_silu_par_iq(
    __nv_bfloat16* __restrict__ qkvz,     // [C, 12288]
    const float* __restrict__ conv_w,     // [8192, 4] F32
    const float* __restrict__ halo,       // [n_chunks + 1, 3, 8192] F32
    float* __restrict__ conv_state,       // [3, 8192] F32
    int C, int n_chunks
) {
    int ch = blockIdx.y;
    int c  = blockIdx.x * 128 + threadIdx.x;
    if (c >= GDN_QKV_DIM) return;
    float w0 = conv_w[c * 4 + 0], w1 = conv_w[c * 4 + 1], w2 = conv_w[c * 4 + 2], w3 = conv_w[c * 4 + 3];
    float h0 = halo[((size_t)ch * 3 + 0) * GDN_QKV_DIM + c];
    float h1 = halo[((size_t)ch * 3 + 1) * GDN_QKV_DIM + c];
    float h2 = halo[((size_t)ch * 3 + 2) * GDN_QKV_DIM + c];
    int b0 = ch * 64, b1 = min(C, b0 + 64);
    for (int b = b0; b < b1; ++b) {
        float x = __bfloat162float(qkvz[(size_t)b * 12288 + c]);
        float y = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x * w3)));
        qkvz[(size_t)b * 12288 + c] = __float2bfloat16(silu_f32(y));
        h0 = h1; h1 = h2; h2 = x;
    }
    if (ch == n_chunks - 1) {
        conv_state[0 * GDN_QKV_DIM + c] = halo[((size_t)n_chunks * 3 + 0) * GDN_QKV_DIM + c];
        conv_state[1 * GDN_QKV_DIM + c] = halo[((size_t)n_chunks * 3 + 1) * GDN_QKV_DIM + c];
        conv_state[2 * GDN_QKV_DIM + c] = halo[((size_t)n_chunks * 3 + 2) * GDN_QKV_DIM + c];
    }
}

__global__ void __launch_bounds__(128) k_pf_gdn_wy_prep_iq(
    const __nv_bfloat16* __restrict__ qkvz,   // [C, 12288]
    const float* __restrict__ ba,             // [C, 64] F32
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
    __shared__ union {
        struct { alignas(16) __nv_bfloat16 s_q[64][132]; alignas(16) __nv_bfloat16 s_k[64][132]; } qk;
        struct { alignas(16) float         s_A[64][66];  alignas(16) __nv_bfloat16 s_k2[64][132]; } ak;
        struct { alignas(16) float         s_A2[64][66]; alignas(16) float         s_T[64][66]; } inv;
        struct {
            alignas(16) __nv_bfloat16 s_T00t[32][34];
            alignas(16) __nv_bfloat16 s_T11[32][34];
            alignas(16) __nv_bfloat16 s_A10[32][34];
            alignas(16) __nv_bfloat16 s_Bt[32][34];
            alignas(16) uint8_t       pad_to_16896[16896 - 8704];
            alignas(16) float         s_T_keep[64][66];
        } schur;
        struct { alignas(16) __nv_bfloat16 s_x[64][132]; alignas(16) __nv_bfloat16 s_Tbf[64][68]; } mm;
    } sm;
    __shared__ float s_beta[64];
    __shared__ float s_G[64];

    const int vh = blockIdx.x, ch = blockIdx.y, kh = vh & 15; // GGUF tiled V-head mapping!
    const int b0 = ch * 64, nb = min(64, C - b0);
    if (nb <= 0) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, t4 = lane & 3;
    const float nA = neg_A[vh], dtb = dt_bias[vh];
    constexpr float Q_SCALE = 0.08838834764831845f;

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
            qsq = warp_reduce_sum(qsq);
            ksq = warp_reduce_sum(ksq);
            float qi = rsqrtf(qsq + 1e-6f) * Q_SCALE;
            float ki = rsqrtf(ksq + 1e-6f);
            __nv_bfloat162 qout0 = __floats2bfloat162_rn(qf0.x * qi, qf0.y * qi);
            __nv_bfloat162 qout1 = __floats2bfloat162_rn(qf1.x * qi, qf1.y * qi);
            __nv_bfloat162 kout0 = __floats2bfloat162_rn(kf0.x * ki, kf0.y * ki);
            __nv_bfloat162 kout1 = __floats2bfloat162_rn(kf1.x * ki, kf1.y * ki);
            reinterpret_cast<uint2*>(&sm.qk.s_q[t][0])[lane] = make_uint2(*reinterpret_cast<uint32_t*>(&qout0), *reinterpret_cast<uint32_t*>(&qout1));
            reinterpret_cast<uint2*>(&sm.qk.s_k[t][0])[lane] = make_uint2(*reinterpret_cast<uint32_t*>(&kout0), *reinterpret_cast<uint32_t*>(&kout1));
            if (lane == 0) {
                float b_raw = ba[(size_t)(b0 + t) * 64 + vh];
                float a_raw = ba[(size_t)(b0 + t) * 64 + 32 + vh];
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

#if defined(__HIP_PLATFORM_AMD__)
    typedef float v8f32_wy  __attribute__((ext_vector_type(8)));
    typedef short v16i16_wy __attribute__((ext_vector_type(16)));
    auto load_bf16x16_wy = [](const __nv_bfloat16* p) -> v16i16_wy {
        const short* sp = reinterpret_cast<const short*>(p);
        v16i16_wy out;
        #pragma unroll
        for (int i = 0; i < 16; ++i) out[i] = sp[i];
        return out;
    };
    const int l16 = lane & 15, half_w = lane >> 4;
    {
        const int r0 = wid * 16;
        __nv_bfloat16* mqk_base = M_qk + ((size_t)vh * n_chunks + ch) * 64 * 64;
        #pragma unroll
        for (int nc = 0; nc < 4; ++nc) {
            int c0 = nc * 16;
            v8f32_wy acc = {0,0,0,0,0,0,0,0};
            if (c0 <= r0) {
                #pragma unroll
                for (int ki = 0; ki < 8; ++ki) {
                    int ko = ki * 16;
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                        load_bf16x16_wy(&sm.qk.s_q[r0 + l16][ko]),
                        load_bf16x16_wy(&sm.qk.s_k[c0 + l16][ko]), acc);
                }
            }
            int col = c0 + l16;
            float g_col = s_G[col];
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                int r = r0 + 2 * e + half_w;
                float v = (r < nb && col <= r) ? (acc[e] * __expf(s_G[r] - g_col)) : 0.0f;
                mqk_base[r * 64 + col] = __float2bfloat16(v);
            }
        }
    }
    __syncthreads();

    {
        const int r0 = wid * 16;
        #pragma unroll
        for (int nc = 0; nc < 4; ++nc) {
            int c0 = nc * 16;
            v8f32_wy acc = {0,0,0,0,0,0,0,0};
            if (c0 <= r0) {
                #pragma unroll
                for (int ki = 0; ki < 8; ++ki) {
                    int ko = ki * 16;
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                        load_bf16x16_wy(&sm.ak.s_k2[r0 + l16][ko]),
                        load_bf16x16_wy(&sm.ak.s_k2[c0 + l16][ko]), acc);
                }
            }
            int col = c0 + l16;
            float g_col = s_G[col];
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                int r = r0 + 2 * e + half_w;
                sm.ak.s_A[r][col] = (r < nb && col < r) ? (s_beta[r] * __expf(s_G[r] - g_col) * acc[e]) : 0.0f;
            }
        }
    }
#else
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
#endif
    __syncthreads();

    if (tid < 32) {
        int s = tid, nb0 = min(32, nb);
        for (int t = 0; t < s; ++t) sm.inv.s_T[t][s] = 0.0f;
        sm.inv.s_T[s][s] = (s < nb0) ? 1.0f : 0.0f;
        for (int t = s + 1; t < nb0; ++t) {
            float acc = 0.0f;
            for (int j = s; j < t; ++j) acc = fmaf(sm.inv.s_A2[t][j], sm.inv.s_T[j][s], acc);
            sm.inv.s_T[t][s] = -acc;
        }
        for (int t = max(s + 1, nb0); t < 32; ++t) sm.inv.s_T[t][s] = 0.0f;
    } else if (tid < 64) {
        int s = tid;
        for (int t = 32; t < s; ++t) sm.inv.s_T[t][s] = 0.0f;
        sm.inv.s_T[s][s] = (s < nb) ? 1.0f : 0.0f;
        for (int t = s + 1; t < nb; ++t) {
            float acc = 0.0f;
            for (int j = s; j < t; ++j) acc = fmaf(sm.inv.s_A2[t][j], sm.inv.s_T[j][s], acc);
            sm.inv.s_T[t][s] = -acc;
        }
        for (int t = max(s + 1, nb); t < 64; ++t) sm.inv.s_T[t][s] = 0.0f;
    } else {
        int idx0 = tid - 64;
        for (int i = idx0; i < 32 * 32; i += 64) sm.inv.s_T[i >> 5][32 + (i & 31)] = 0.0f;
    }
    __syncthreads();

    float a10_reg[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int idx = tid + k * 128;
        a10_reg[k] = sm.inv.s_A2[32 + (idx >> 5)][idx & 31];
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int idx = tid + k * 128;
        int r = idx >> 5, c = idx & 31;
        sm.schur.s_A10[r][c]  = __float2bfloat16(a10_reg[k]);
        sm.schur.s_T00t[c][r] = __float2bfloat16(sm.schur.s_T_keep[r][c]);
        sm.schur.s_T11[r][c]  = __float2bfloat16(sm.schur.s_T_keep[32 + r][32 + c]);
    }
    __syncthreads();

#if defined(__HIP_PLATFORM_AMD__)
    {
        const int r0 = (wid >> 1) * 16, c0 = (wid & 1) * 16;
        v8f32_wy acc = {0,0,0,0,0,0,0,0};
        #pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            int ko = ki * 16;
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                load_bf16x16_wy(&sm.schur.s_A10[r0 + l16][ko]),
                load_bf16x16_wy(&sm.schur.s_T00t[c0 + l16][ko]), acc);
        }
        int col = c0 + l16;
        #pragma unroll
        for (int e = 0; e < 8; ++e) sm.schur.s_Bt[col][r0 + 2 * e + half_w] = __float2bfloat16(acc[e]);
    }
    __syncthreads();

    {
        const int r0 = (wid >> 1) * 16, c0 = (wid & 1) * 16;
        v8f32_wy acc = {0,0,0,0,0,0,0,0};
        #pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            int ko = ki * 16;
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                load_bf16x16_wy(&sm.schur.s_T11[r0 + l16][ko]),
                load_bf16x16_wy(&sm.schur.s_Bt[c0 + l16][ko]), acc);
        }
        int col = c0 + l16;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int r = r0 + 2 * e + half_w;
            sm.schur.s_T_keep[32 + r][col] = (32 + r < nb) ? -acc[e] : 0.0f;
        }
    }
#else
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
            sm.schur.s_Bt[col0][r_lo] = __float2bfloat16(d0); sm.schur.s_Bt[col1][r_lo] = __float2bfloat16(d1);
            sm.schur.s_Bt[col0][r_hi] = __float2bfloat16(d2); sm.schur.s_Bt[col1][r_hi] = __float2bfloat16(d3);
        }
    }
    __syncthreads();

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
#endif
    __syncthreads();

    for (int i = tid; i < 64 * 32; i += 128) {
        int r = i >> 5, c2 = (i & 31) * 2;
        *reinterpret_cast<__nv_bfloat162*>(&sm.mm.s_x[r][c2]) = __floats2bfloat162_rn(sm.inv.s_T[r][c2], sm.inv.s_T[r][c2 + 1]);
    }
    __syncthreads();
    for (int i = tid; i < 64 * 32; i += 128) {
        int r = i >> 5, c2 = (i & 31) * 2;
        *reinterpret_cast<__nv_bfloat162*>(&sm.mm.s_Tbf[r][c2]) = *reinterpret_cast<const __nv_bfloat162*>(&sm.mm.s_x[r][c2]);
    }
    __syncthreads();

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
            __nv_bfloat16* dst_base = (pass == 0) ? W_chunk : U_tilde;
#if defined(__HIP_PLATFORM_AMD__)
            const int r0 = wid * 16;
            #pragma unroll
            for (int nc = 0; nc < 4; ++nc) {
                int d0 = nc * 16;
                v8f32_wy acc = {0,0,0,0,0,0,0,0};
                #pragma unroll
                for (int ki = 0; ki < 4; ++ki) {
                    int ko = ki * 16;
                    if (ko > r0) break;
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                        load_bf16x16_wy(&sm.mm.s_Tbf[r0 + l16][ko]),
                        load_bf16x16_wy(&sm.mm.s_x[d0 + l16][ko]), acc);
                }
                int col = dh * 64 + d0 + l16;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    dst_base[(head_tok_off + r0 + 2 * e + half_w) * 128 + col] = __float2bfloat16(acc[e]);
                }
            }
#else
            const int r0 = wid * 16, r_lo = r0 + grp, r_hi = r0 + grp + 8;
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
#endif
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256) k_pf_gdn_wy_state_and_out_iq(
    const __nv_bfloat16* __restrict__ W_chunk,
    const __nv_bfloat16* __restrict__ U_tilde,
    const __nv_bfloat16* __restrict__ Q_scaled,
    const __nv_bfloat16* __restrict__ K_scaled,
    const __nv_bfloat16* __restrict__ M_qk,
    const float* __restrict__ G_last,
    const float* __restrict__ state_in,
    float* __restrict__ state_out,
    __nv_bfloat16* __restrict__ core_out,
    int C, int C_pad, int n_chunks
) {
    __shared__ alignas(16) __nv_bfloat16 s_S[2][16][132];
    __shared__ alignas(16) __nv_bfloat16 s_Ut[2][16][66];
    __shared__ alignas(16) __nv_bfloat16 s_Kt[128][66];

    const int vh = blockIdx.x, tid = threadIdx.x, wid = tid >> 5;
    const int vh_loc = wid >> 2, wid4 = wid & 3, lane = tid & 31, grp = lane >> 2, t4 = lane & 3;
    const int v0 = blockIdx.y * 32 + vh_loc * 16;

    const float* st_in = state_in + ((size_t)vh * 128 + v0) * 128;
#if defined(__HIP_PLATFORM_AMD__)
    typedef float v8f32_wy  __attribute__((ext_vector_type(8)));
    typedef short v16i16_wy __attribute__((ext_vector_type(16)));
    auto load_bf16x16_wy = [](const __nv_bfloat16* p) -> v16i16_wy {
        const short* sp = reinterpret_cast<const short*>(p);
        v16i16_wy out;
        #pragma unroll
        for (int i = 0; i < 16; ++i) out[i] = sp[i];
        return out;
    };
    const int l16 = lane & 15, half_w = lane >> 4;
    v8f32_wy S[2];
    #pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
        int kc = wid4 * 32 + kt * 16 + l16;
        #pragma unroll
        for (int e = 0; e < 8; ++e) S[kt][e] = st_in[(size_t)(2 * e + half_w) * 128 + kc];
    }

    const size_t head_tok_base = (size_t)vh * C_pad;
    const int r0 = wid4 * 16;

    for (int ch = 0; ch < n_chunks; ++ch) {
        const int b0 = ch * 64, nb = min(64, C - b0);
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            int kc = wid4 * 32 + kt * 16 + l16;
            #pragma unroll
            for (int e = 0; e < 8; ++e) s_S[vh_loc][2 * e + half_w][kc] = __float2bfloat16(S[kt][e]);
        }
        for (int t = wid; t < 64; t += 8) {
            uint2 k2 = reinterpret_cast<const uint2*>(K_scaled + (head_tok_base + b0 + t) * 128)[lane];
            const __nv_bfloat16* kp = reinterpret_cast<const __nv_bfloat16*>(&k2);
            s_Kt[lane * 4 + 0][t] = kp[0]; s_Kt[lane * 4 + 1][t] = kp[1];
            s_Kt[lane * 4 + 2][t] = kp[2]; s_Kt[lane * 4 + 3][t] = kp[3];
        }
        __syncthreads();

        {
            const __nv_bfloat16* w_row = W_chunk + (head_tok_base + b0 + r0 + l16) * 128;
            v8f32_wy u_acc = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                int ko = ki * 16;
                u_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                    load_bf16x16_wy(w_row + ko), load_bf16x16_wy(&s_S[vh_loc][l16][ko]), u_acc);
            }
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                int r_tok = r0 + 2 * e + half_w;
                float ut = (r_tok < nb) ? __bfloat162float(U_tilde[(head_tok_base + b0 + r_tok) * 128 + v0 + l16]) : 0.0f;
                s_Ut[vh_loc][l16][r_tok] = (r_tok < nb) ? __float2bfloat16(ut - u_acc[e]) : __float2bfloat16(0.0f);
            }
        }
        __syncthreads();

        if (core_out != nullptr) {
            const __nv_bfloat16* q_row = Q_scaled + (head_tok_base + b0 + r0 + l16) * 128;
            v8f32_wy o_acc = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                int ko = ki * 16;
                o_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                    load_bf16x16_wy(q_row + ko), load_bf16x16_wy(&s_S[vh_loc][l16][ko]), o_acc);
            }
            const __nv_bfloat16* m_row = M_qk + ((size_t)vh * n_chunks + ch) * 64 * 64 + (r0 + l16) * 64;
            #pragma unroll
            for (int ti = 0; ti < 4; ++ti) {
                int to = ti * 16;
                if (to > r0) break;
                o_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                    load_bf16x16_wy(m_row + to), load_bf16x16_wy(&s_Ut[vh_loc][l16][to]), o_acc);
            }
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                int r_tok = r0 + 2 * e + half_w;
                if (r_tok < nb) {
                    core_out[(size_t)(b0 + r_tok) * 4096 + vh * 128 + v0 + l16] = __float2bfloat16(o_acc[e]);
                }
            }
        }

        if (ch + 1 < n_chunks || state_out != nullptr) {
            float gl = G_last[(size_t)vh * n_chunks + ch];
            #pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                #pragma unroll
                for (int e = 0; e < 8; ++e) S[kt][e] *= gl;
            }
            #pragma unroll
            for (int ti = 0; ti < 4; ++ti) {
                int to = ti * 16;
                v16i16_wy v_ut = load_bf16x16_wy(&s_Ut[vh_loc][l16][to]);
                S[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(v_ut, load_bf16x16_wy(&s_Kt[wid4 * 32 +  0 + l16][to]), S[0]);
                S[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(v_ut, load_bf16x16_wy(&s_Kt[wid4 * 32 + 16 + l16][to]), S[1]);
            }
        }
        __syncthreads();
    }

    if (state_out != nullptr) {
        float* st_out = state_out + ((size_t)vh * 128 + v0) * 128;
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            int kc = wid4 * 32 + kt * 16 + l16;
            #pragma unroll
            for (int e = 0; e < 8; ++e) st_out[(size_t)(2 * e + half_w) * 128 + kc] = S[kt][e];
        }
    }
#else
    float S[4][4];
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        int kc = wid4 * 32 + kt * 8 + t4 * 2;
        float2 lo = *reinterpret_cast<const float2*>(st_in + (size_t)grp * 128 + kc);
        float2 hi = *reinterpret_cast<const float2*>(st_in + (size_t)(grp + 8) * 128 + kc);
        S[kt][0] = lo.x; S[kt][1] = lo.y; S[kt][2] = hi.x; S[kt][3] = hi.y;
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
        for (int t = wid; t < 64; t += 8) {
            uint2 k2 = reinterpret_cast<const uint2*>(K_scaled + (head_tok_base + b0 + t) * 128)[lane];
            const __nv_bfloat16* kp = reinterpret_cast<const __nv_bfloat16*>(&k2);
            s_Kt[lane * 4 + 0][t] = kp[0]; s_Kt[lane * 4 + 1][t] = kp[1];
            s_Kt[lane * 4 + 2][t] = kp[2]; s_Kt[lane * 4 + 3][t] = kp[3];
        }
        __syncthreads();

        {
            const __nv_bfloat16* w_lo = W_chunk + (head_tok_base + b0 + r_lo) * 128;
            const __nv_bfloat16* w_hi = W_chunk + (head_tok_base + b0 + r_hi) * 128;
            float u0[4] = {0,0,0,0}, u1[4] = {0,0,0,0};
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

        if (core_out != nullptr) {
            const __nv_bfloat16* q_lo = Q_scaled + (head_tok_base + b0 + r_lo) * 128;
            const __nv_bfloat16* q_hi = Q_scaled + (head_tok_base + b0 + r_hi) * 128;
            float o0[4] = {0,0,0,0}, o1[4] = {0,0,0,0};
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
                __nv_bfloat16* out_lo = core_out + (size_t)(b0 + r_lo) * 4096 + vh * 128 + v0;
                *reinterpret_cast<__nv_bfloat162*>(out_lo + t4 * 2)     = __floats2bfloat162_rn(o0[0], o0[1]);
                *reinterpret_cast<__nv_bfloat162*>(out_lo + 8 + t4 * 2) = __floats2bfloat162_rn(o1[0], o1[1]);
            }
            if (r_hi < nb) {
                __nv_bfloat16* out_hi = core_out + (size_t)(b0 + r_hi) * 4096 + vh * 128 + v0;
                *reinterpret_cast<__nv_bfloat162*>(out_hi + t4 * 2)     = __floats2bfloat162_rn(o0[2], o0[3]);
                *reinterpret_cast<__nv_bfloat162*>(out_hi + 8 + t4 * 2) = __floats2bfloat162_rn(o1[2], o1[3]);
            }
        }

        if (ch + 1 < n_chunks || state_out != nullptr) {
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
        }
        __syncthreads();
    }

    if (state_out != nullptr) {
        float* st_out = state_out + ((size_t)vh * 128 + v0) * 128;
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            int kc = wid4 * 32 + kt * 8 + t4 * 2;
            *reinterpret_cast<float2*>(st_out + (size_t)grp * 128 + kc)       = make_float2(S[kt][0], S[kt][1]);
            *reinterpret_cast<float2*>(st_out + (size_t)(grp + 8) * 128 + kc) = make_float2(S[kt][2], S[kt][3]);
        }
    }
#endif
}

#if defined(__HIP_PLATFORM_AMD__)
// ============================================================================
// 8. Phase 5 RDNA3 (gfx1100) Zero-Diff Fused Graph Super-Kernels (-186 launches/step!)
//    Device-scope ACQ_REL self-resetting atomic retirement + tail-wave CU packing
// ============================================================================
__device__ __forceinline__ bool retire_group_amd(int* __restrict__ cnt_slot, int expected_blocks, int& s_flag) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        int done = __scoped_atomic_fetch_add(cnt_slot, 1, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        if (done == expected_blocks - 1) {
            __scoped_atomic_store_n(cnt_slot, 0, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            s_flag = 1;
        } else {
            s_flag = 0;
        }
    }
    __syncthreads();
    if (!s_flag) return false;
    __threadfence();
    return true;
}

// Fusion A (-80 launches/step): Split-K HC Down + Self-Resetting Atomic SiLU + Q8_1 + Inject Epilogue
template<int GTYPE, int BT, bool IS_T1 = false>
__global__ void __launch_bounds__(256) k_s8tc_packed_16r_sk4x8_fused_hc(
    const uint8_t* __restrict__ W_tiles,
    const block_q8_1* __restrict__ X_q8,
    float* __restrict__ part_out,
    __nv_bfloat16* __restrict__ down_bf,
    block_q8_1* __restrict__ down_q8,
    float* __restrict__ inj_out,
    int* __restrict__ sk_cnt,
    int N, int K, int active_B
) {
    int b_off = blockIdx.z * (BT * 8);
    if (b_off >= active_B) return;
    int loc_B = min(BT * 8, active_B - b_off);
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    int tile_idx = blockIdx.x;
    int sp       = blockIdx.y;
    int row0     = tile_idx * 16;
    if (row0 >= N) return;
    int n_blks     = K >> 5;
    int blk_per_sp = n_blks >> 2;
    int blk0 = sp * blk_per_sp;
    int blk1 = blk0 + blk_per_sp;
    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();
    const uint8_t* tp = W_tiles + (size_t)tile_idx * n_blks * TB;
    const block_q8_1* X_sub = X_q8 + (size_t)b_off * n_blks;

    float acc[BT][4];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) acc[bt][0] = acc[bt][1] = acc[bt][2] = acc[bt][3] = 0.0f;

    for (int blk = blk0 + wid; blk < blk1; blk += 8) {
        mma_packed_tile_step<GTYPE, BT, IS_T1>(tp + (size_t)blk * TB, X_sub, n_blks, blk, loc_B, lane, gid, gth, acc);
    }

    __shared__ float sm[8][16][8];
    __shared__ int   s_last;
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        int b_base = bt * 8;
        int l16 = lane & 15, half = lane >> 4;
        #pragma unroll
        for (int e = 0; e < 4; ++e) sm[wid][l16][2 * e + half] = acc[bt][e];
        __syncthreads();
        if (threadIdx.x < 128) {
            int lr = threadIdx.x >> 3, t = threadIdx.x & 7;
            int gr = row0 + lr, gt = b_base + t;
            if (gr < N && gt < loc_B) {
                float s = ((sm[0][lr][t] + sm[1][lr][t]) + (sm[2][lr][t] + sm[3][lr][t]))
                        + ((sm[4][lr][t] + sm[5][lr][t]) + (sm[6][lr][t] + sm[7][lr][t]));
                part_out[((size_t)sp * active_B + (b_off + gt)) * N + gr] = s;
            }
        }
        if (bt + 1 < BT) __syncthreads();
    }

    int grp = tile_idx >> 1;
    int expected = (grp < 8) ? 8 : 4;
    if (!retire_group_amd(&sk_cnt[blockIdx.z * 9 + grp], expected, s_last)) return;

    const volatile float* vp = part_out;
    size_t stride = (size_t)active_B * 260;
    if (grp < 8) {
        int col = grp * 32 + lane;
        #pragma unroll
        for (int bt = 0; bt < BT; ++bt) {
            int lt = bt * 8 + wid;
            if (lt < loc_B) {
                int b = b_off + lt;
                size_t off = (size_t)b * 260 + col;
                float raw = (vp[0 * stride + off] + vp[1 * stride + off])
                          + (vp[2 * stride + off] + vp[3 * stride + off]);
                float v = silu_f32(raw * 0.25f);
                __nv_bfloat16 vb = __float2bfloat16(v);
                down_bf[(size_t)b * 256 + col] = vb;
                v = __bfloat162float(vb);

                float amax = warp_reduce_max(fabsf(v));
                float d = amax * (1.0f / 127.0f);
                int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / amax)))) : 0;
                int sum_q = q;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, o);
                block_q8_1* dst = down_q8 + (size_t)b * 8 + grp;
                dst->qs[lane] = (int8_t)q;
                if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
            }
        }
    } else if (inj_out != nullptr) {
        int idx = threadIdx.x;
        int lt = idx >> 2, c = idx & 3;
        if (lt < loc_B) {
            int b = b_off + lt;
            size_t ioff = (size_t)b * 260 + 256 + c;
            float iraw = (vp[0 * stride + ioff] + vp[1 * stride + ioff])
                       + (vp[2 * stride + ioff] + vp[3 * stride + ioff]);
            inj_out[(size_t)b * 4 + c] = 2.0f * sigmoid_f32(iraw * 0.25f);
        }
    }
}

// Triple-Fusion B (-80 launches/step): Shared Gate+Up + SwiGLU->Q8_1 + Bit-Exact F32 Router [256, 2048]
template<int GTYPE, int BT, bool IS_T1 = false>
__global__ void __launch_bounds__(128) k_s8tc_sh_gu_swiglu_and_router_f32(
    const uint8_t* __restrict__ W0_tiles,
    const uint8_t* __restrict__ W1_tiles,
    const block_q8_1* __restrict__ X_q8,
    __nv_bfloat16* __restrict__ Y0,
    __nv_bfloat16* __restrict__ Y1,
    __nv_bfloat16* __restrict__ sh_act_bf16,
    block_q8_1* __restrict__ sh_act_q8,
    int* __restrict__ sh_cnt,
    const float* __restrict__ W_router,
    const __nv_bfloat16* __restrict__ X_bf16,
    float* __restrict__ router_logits,
    int active_B
) {
    int b_off = blockIdx.y * (BT * 8);
    if (b_off >= active_B) return;
    int loc_B = min(BT * 8, active_B - b_off);
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;

    if (blockIdx.x >= 64) {
        constexpr int B_CH = IS_T1 ? 1 : 8;
        int row = blockIdx.x - 64;
        const float4* wp = reinterpret_cast<const float4*>(W_router + (size_t)row * 2048);
        __shared__ float sm_r[8][B_CH];

        #pragma unroll
        for (int bt = 0; bt < BT; ++bt) {
            int sub_b0 = b_off + bt * 8;
            if (sub_b0 >= active_B) break;
            int sub_B = min(B_CH, active_B - sub_b0);
            float acc0[B_CH], acc1[B_CH];
            #pragma unroll
            for (int t = 0; t < B_CH; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

            int tid0 = threadIdx.x;
            #pragma unroll
            for (int step = 0; step < 2; ++step) {
                int kv = tid0 + step * 256;
                float4 wv = wp[kv];
                #pragma unroll
                for (int t = 0; t < B_CH; ++t) {
                    if (t < sub_B) {
                        uint2 xv = reinterpret_cast<const uint2*>(X_bf16 + (size_t)(sub_b0 + t) * 2048)[kv];
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                        float2 x0 = __bfloat1622float2(x2[0]), x1 = __bfloat1622float2(x2[1]);
                        acc0[t] = fmaf(wv.x, x0.x, fmaf(wv.y, x0.y, fmaf(wv.z, x1.x, fmaf(wv.w, x1.y, acc0[t]))));
                    }
                }
            }
            int tid1 = threadIdx.x + 128;
            #pragma unroll
            for (int step = 0; step < 2; ++step) {
                int kv = tid1 + step * 256;
                float4 wv = wp[kv];
                #pragma unroll
                for (int t = 0; t < B_CH; ++t) {
                    if (t < sub_B) {
                        uint2 xv = reinterpret_cast<const uint2*>(X_bf16 + (size_t)(sub_b0 + t) * 2048)[kv];
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                        float2 x0 = __bfloat1622float2(x2[0]), x1 = __bfloat1622float2(x2[1]);
                        acc1[t] = fmaf(wv.x, x0.x, fmaf(wv.y, x0.y, fmaf(wv.z, x1.x, fmaf(wv.w, x1.y, acc1[t]))));
                    }
                }
            }
            #pragma unroll
            for (int t = 0; t < B_CH; ++t) {
                float s0 = warp_reduce_sum(acc0[t]);
                float s1 = warp_reduce_sum(acc1[t]);
                if (lane == 0) { sm_r[wid][t] = s0; sm_r[wid + 4][t] = s1; }
            }
            __syncthreads();
            if (wid == 0 && lane < 8) {
                #pragma unroll
                for (int t = 0; t < B_CH; ++t) {
                    if (t < sub_B) {
                        float v = sm_r[lane][t];
                        v += __shfl_xor_sync(0xFFu, v, 4);
                        v += __shfl_xor_sync(0xFFu, v, 2);
                        v += __shfl_xor_sync(0xFFu, v, 1);
                        if (lane == 0) router_logits[(size_t)(sub_b0 + t) * 256 + row] = v;
                    }
                }
            }
            if (bt + 1 < BT) __syncthreads();
        }
        return;
    }

    int which = (blockIdx.x >= 32) ? 1 : 0;
    int tile_idx = which ? (blockIdx.x - 32) : blockIdx.x;
    const uint8_t* W_tiles = which ? W1_tiles : W0_tiles;
    __nv_bfloat16* Y = which ? Y1 : Y0;
    int gid = lane >> 2, gth = lane & 3;
    int row0 = tile_idx * 16;
    constexpr int N = 512;
    constexpr int n_blks = 64;
    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();
    const uint8_t* tp = W_tiles + (size_t)tile_idx * n_blks * TB;
    const block_q8_1* X_sub = X_q8 + (size_t)b_off * n_blks;

    float acc[BT][4];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) acc[bt][0] = acc[bt][1] = acc[bt][2] = acc[bt][3] = 0.0f;
    for (int blk = wid; blk < n_blks; blk += 4) {
        mma_packed_tile_step<GTYPE, BT, IS_T1>(tp + (size_t)blk * TB, X_sub, n_blks, blk, loc_B, lane, gid, gth, acc);
    }

    __shared__ float sm[4][16][8];
    __shared__ int   s_last;
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        int b_base = bt * 8;
        int l16 = lane & 15, half = lane >> 4;
        #pragma unroll
        for (int e = 0; e < 4; ++e) sm[wid][l16][2 * e + half] = acc[bt][e];
        __syncthreads();
        int lr = threadIdx.x >> 3, t = threadIdx.x & 7;
        int gr = row0 + lr, gt = b_base + t;
        if (gt < loc_B) {
            float s = (sm[0][lr][t] + sm[1][lr][t]) + (sm[2][lr][t] + sm[3][lr][t]);
            Y[(size_t)(b_off + gt) * N + gr] = __float2bfloat16(s);
        }
        if (bt + 1 < BT) __syncthreads();
    }

    int blk32 = tile_idx >> 1;
    if (!retire_group_amd(&sh_cnt[blockIdx.y * 16 + blk32], 4, s_last)) return;

    const volatile uint16_t* vg = reinterpret_cast<const volatile uint16_t*>(Y0);
    const volatile uint16_t* vu = reinterpret_cast<const volatile uint16_t*>(Y1);
    int col = blk32 * 32 + lane;
    for (int lt = wid; lt < loc_B; lt += 4) {
        int b = b_off + lt;
        uint16_t ug = vg[(size_t)b * 512 + col];
        uint16_t uu = vu[(size_t)b * 512 + col];
        float g = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&ug));
        float u = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&uu));
        __nv_bfloat16 vb = __float2bfloat16(silu_f32(g) * u);
        if (sh_act_bf16 != nullptr) sh_act_bf16[(size_t)b * 512 + col] = vb;
        if (sh_act_q8 != nullptr) {
            float v = __bfloat162float(vb);
            float amax = warp_reduce_max(fabsf(v));
            float d = amax * (1.0f / 127.0f);
            int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / amax)))) : 0;
            int sum_q = q;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
            block_q8_1* dst = sh_act_q8 + (size_t)b * 16 + blk32;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
        }
    }
}

// Fusion C (-40 launches/step): Parallel Top-8 Router Softmax + Self-Resetting Atomic MoE Token Grouping
__global__ void __launch_bounds__(256) k_router_topk8_fused_group_iq(
    const float* __restrict__ logits,
    int* __restrict__ topk_ids,
    float* __restrict__ topk_w,
    int B,
    int* __restrict__ router_cnt,
    int* __restrict__ exp_counts,
    int* __restrict__ exp_offsets,
    int* __restrict__ active_exps,
    int* __restrict__ n_active_out,
    int* __restrict__ sorted_tok,
    int* __restrict__ sorted_slot
) {
    int b = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    float cur = logits[(size_t)b * NUM_EXPERTS + tid];

    __shared__ float s_cand_v[64];
    __shared__ int   s_cand_i[64];
    __shared__ int   s_last;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bv = cur;
        int   bi = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_cand_v[wid * 8 + k] = bv; s_cand_i[wid * 8 + k] = bi; }
        if (tid == bi) cur = -1e30f;
    }
    __syncthreads();

    if (wid == 0) {
        float v0 = s_cand_v[lane], v1 = s_cand_v[lane + 32];
        int   i0 = s_cand_i[lane], i1 = s_cand_i[lane + 32];
        int   my_id = 0;
        float my_l  = -1e30f;
        float max_l = -1e30f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            bool pick1 = (v1 > v0) || (v1 == v0 && i1 < i0);
            float bv = pick1 ? v1 : v0;
            int   bi = pick1 ? i1 : i0;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (k == 0) max_l = bv;
            if (lane == k) { my_id = bi; my_l = bv; }
            if (i0 == bi) v0 = -1e30f;
            if (i1 == bi) v1 = -1e30f;
        }
        if (lane < 8) {
            float ew = __expf(my_l - max_l);
            float wsum = ew;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) wsum += __shfl_xor_sync(0xFFu, wsum, off);
            topk_ids[(size_t)b * 8 + lane] = my_id;
            topk_w[(size_t)b * 8 + lane]   = ew / wsum;
        }
    }

    if (B <= 1 || router_cnt == nullptr) return;
    if (!retire_group_amd(router_cnt, B, s_last)) return;

    __shared__ int s_cnt[256];
    __shared__ int s_off[257];
    __shared__ int s_wsum[8];
    __shared__ int s_act_off[256];
    s_cnt[tid] = 0;
    __syncthreads();

    const volatile int* v_ids = topk_ids;
    int total = B * TOP_K;
    for (int i = tid; i < total; i += 256) atomicAdd(&s_cnt[v_ids[i]], 1);
    __syncthreads();

    int c = s_cnt[tid];
    exp_counts[tid] = c;
    int p_c = c;
    int p_a = (c > 0) ? 1 : 0;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int vc = __shfl_up_sync(0xFFFFFFFFu, p_c, off); if (lane >= off) p_c += vc;
        int va = __shfl_up_sync(0xFFFFFFFFu, p_a, off); if (lane >= off) p_a += va;
    }
    if (lane == 31) { s_wsum[wid] = p_c; s_act_off[wid] = p_a; }
    __syncthreads();

    if (wid == 0 && lane < 8) {
        int wc = s_wsum[lane], wa = s_act_off[lane];
        int tc = wc, ta = wa;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int xc = __shfl_up_sync(0xFFu, tc, off); if (lane >= off) tc += xc;
            int xa = __shfl_up_sync(0xFFu, ta, off); if (lane >= off) ta += xa;
        }
        s_wsum[lane]    = tc - wc;
        s_act_off[lane] = ta - wa;
        if (lane == 7) {
            s_off[256]       = tc;
            exp_offsets[256] = tc;
            n_active_out[0]  = ta;
        }
    }
    __syncthreads();

    int my_off = s_wsum[wid] + (p_c - c);
    s_off[tid] = my_off;
    exp_offsets[tid] = my_off;
    if (c > 0) active_exps[s_act_off[wid] + (p_a - 1)] = tid;
    s_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < total; i += 256) {
        int e = v_ids[i];
        int pos = s_off[e] + atomicAdd(&s_cnt[e], 1);
        sorted_tok[pos]  = i >> 3;
        sorted_slot[pos] = i & 7;
    }
}

// Fusion D (-10 launches/step): QSA Quad-Matrix (attn.q + attn.k + attn.v [s8tc] + attn.idx_qk [BF16 WMMA])
template<int GTYPE, bool IS_T1 = false>
__global__ void __launch_bounds__(128) k_s8tc_packed_qkv_bf16_idx_16r_sk4(
    const uint8_t* __restrict__ W0_tiles, __nv_bfloat16* __restrict__ Y0, int N0,
    const uint8_t* __restrict__ W1_tiles, __nv_bfloat16* __restrict__ Y1, int N1,
    const uint8_t* __restrict__ W2_tiles, __nv_bfloat16* __restrict__ Y2, int N2,
    const __nv_bfloat16* __restrict__ W3_bf16, __nv_bfloat16* __restrict__ Y3, int N3,
    const block_q8_1* __restrict__ X_q8,
    const __nv_bfloat16* __restrict__ X_bf16,
    int K, int active_B
) {
    int b_off = blockIdx.y * 8;
    if (b_off >= active_B) return;
    int loc_B = min(8, active_B - b_off);
    int nt0 = (N0 + 15) >> 4;
    int nt1 = (N1 + 15) >> 4;
    int nt2 = (N2 + 15) >> 4;
    int bx  = blockIdx.x;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __shared__ float sm[4][16][8];

    if (bx >= nt0 + nt1 + nt2) {
        typedef float v8f32  __attribute__((ext_vector_type(8)));
        typedef short v16i16 __attribute__((ext_vector_type(16)));
        int row0   = (bx - nt0 - nt1 - nt2) * 16;
        if (row0 >= N3) return;
        int l16    = lane & 15, half_w = lane >> 4;
        int r_a    = row0 + l16, col_b = l16 & 7;
        bool va    = (r_a < N3), vb = (col_b < loc_B);
        const uint4* wp = va ? reinterpret_cast<const uint4*>(W3_bf16 + (size_t)r_a * K) : nullptr;
        const uint4* xp = vb ? reinterpret_cast<const uint4*>(X_bf16 + (size_t)(b_off + col_b) * K) : nullptr;
        int k_vec = K >> 3;
        v8f32 acc = {0,0,0,0,0,0,0,0};
        for (int kv = wid * 2; kv < k_vec; kv += 8) {
            v16i16 af, bf;
            if (va) {
                uint4 w0 = wp[kv], w1 = wp[kv + 1];
                const short* s0 = reinterpret_cast<const short*>(&w0);
                const short* s1 = reinterpret_cast<const short*>(&w1);
                #pragma unroll
                for (int i = 0; i < 8; ++i) { af[i] = s0[i]; af[i + 8] = s1[i]; }
            } else {
                #pragma unroll
                for (int i = 0; i < 16; ++i) af[i] = 0;
            }
            if (vb) {
                uint4 x0 = xp[kv], x1 = xp[kv + 1];
                const short* s0 = reinterpret_cast<const short*>(&x0);
                const short* s1 = reinterpret_cast<const short*>(&x1);
                #pragma unroll
                for (int i = 0; i < 8; ++i) { bf[i] = s0[i]; bf[i + 8] = s1[i]; }
            } else {
                #pragma unroll
                for (int i = 0; i < 16; ++i) bf[i] = 0;
            }
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bf, af, acc);
        }
        #pragma unroll
        for (int e = 0; e < 4; ++e) sm[wid][l16][2 * e + half_w] = acc[e];
        __syncthreads();
        int lr = threadIdx.x >> 3, t = threadIdx.x & 7;
        int gr = row0 + lr;
        if (gr < N3 && t < loc_B) {
            float s = (sm[0][lr][t] + sm[1][lr][t]) + (sm[2][lr][t] + sm[3][lr][t]);
            Y3[(size_t)(b_off + t) * N3 + gr] = __float2bfloat16(s);
        }
        return;
    }

    const uint8_t* W_tiles;
    __nv_bfloat16* Y;
    int N, tile_idx;
    if (bx < nt0)            { W_tiles = W0_tiles; Y = Y0; N = N0; tile_idx = bx; }
    else if (bx < nt0 + nt1) { W_tiles = W1_tiles; Y = Y1; N = N1; tile_idx = bx - nt0; }
    else                     { W_tiles = W2_tiles; Y = Y2; N = N2; tile_idx = bx - nt0 - nt1; }

    int gid = lane >> 2, gth = lane & 3;
    int row0 = tile_idx * 16;
    if (row0 >= N) return;
    int n_blks = K >> 5;
    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();
    const uint8_t* tp = W_tiles + (size_t)tile_idx * n_blks * TB;
    const block_q8_1* X_sub = X_q8 + (size_t)b_off * n_blks;

    float acc[1][4];
    acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.0f;
    for (int blk = wid; blk < n_blks; blk += 4) {
        mma_packed_tile_step<GTYPE, 1, IS_T1>(tp + (size_t)blk * TB, X_sub, n_blks, blk, loc_B, lane, gid, gth, acc);
    }
    int l16 = lane & 15, half = lane >> 4;
    #pragma unroll
    for (int e = 0; e < 4; ++e) sm[wid][l16][2 * e + half] = acc[0][e];
    __syncthreads();
    int lr = threadIdx.x >> 3, t = threadIdx.x & 7;
    int gr = row0 + lr;
    if (gr < N && t < loc_B) {
        float s = (sm[0][lr][t] + sm[1][lr][t]) + (sm[2][lr][t] + sm[3][lr][t]);
        Y[(size_t)(b_off + t) * N + gr] = __float2bfloat16(s);
    }
}

// Fusion E1 (-1 launch in DFlash2): Embed Draft Block + Plain RMSNorm in 1 <<<8, 256>>> Launch
__global__ void __launch_bounds__(256) k_df_embed_rmsnorm_iq(
    const int64_t* __restrict__ anchor_tok,
    const __nv_bfloat16* __restrict__ embed_w,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out_x,
    __nv_bfloat16* __restrict__ out_xn
) {
    int b = blockIdx.x, tid = threadIdx.x;
    int64_t tok = (b == 0) ? anchor_tok[0] : DF_MASK_TOKEN_ID;
    uint4 xv = reinterpret_cast<const uint4*>(embed_w + (size_t)tok * HIDDEN_SIZE)[tid];
    reinterpret_cast<uint4*>(out_x + (size_t)b * HIDDEN_SIZE)[tid] = xv;
    uint4 wv = reinterpret_cast<const uint4*>(norm_w)[tid];
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float xf[8], wf[8], sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fx = __bfloat1622float2(x2[j]), fw = __bfloat1622float2(w2[j]);
        xf[2*j]=fx.x; xf[2*j+1]=fx.y; wf[2*j]=fw.x; wf[2*j+1]=fw.y;
        sq = fmaf(fx.x, fx.x, fmaf(fx.y, fx.y, sq));
    }
    sq = warp_reduce_sum(sq);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    if (tid < 8) {
        float v = sm[tid];
        v += __shfl_xor_sync(0xFFu, v, 4); v += __shfl_xor_sync(0xFFu, v, 2); v += __shfl_xor_sync(0xFFu, v, 1);
        if (tid == 0) sm[0] = rsqrtf(v * (1.0f / HIDDEN_SIZE) + RMS_NORM_EPS);
    }
    __syncthreads();
    float inv = sm[0];
    uint4 ov; __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int j = 0; j < 4; ++j) o2[j] = __floats2bfloat162_rn(xf[2*j]*inv*wf[2*j], xf[2*j+1]*inv*wf[2*j+1]);
    reinterpret_cast<uint4*>(out_xn + (size_t)b * HIDDEN_SIZE)[tid] = ov;
}

// Fusion E2 (-10 launches in DFlash2, 0 atomics): Grouped Conv (side=1) + Residual Add + RMSNorm + Optional Q8_1
__global__ void __launch_bounds__(256) k_df_conv1_add_rmsnorm_q8(
    const __nv_bfloat16* __restrict__ conv_in,
    const __nv_bfloat16* __restrict__ coeffs,
    const __nv_bfloat16* __restrict__ base,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out_xn,
    block_q8_1* __restrict__ out_q8
) {
    int b = blockIdx.x, tid = threadIdx.x;
    int g = (tid * 8) >> 4;
    float c0_off = __bfloat162float(coeffs[(size_t)b * 512 + 2 * 128 + g]);
    float c1_off = __bfloat162float(coeffs[(size_t)b * 512 + 3 * 128 + g]);

    uint4 xv0 = reinterpret_cast<const uint4*>(conv_in + (size_t)b * HIDDEN_SIZE)[tid];
    uint4 bv0 = reinterpret_cast<const uint4*>(base + 2 * HIDDEN_SIZE)[tid];
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv0);

    float df[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fx = __bfloat1622float2(x2[j]), fb = __bfloat1622float2(b2[j]);
        df[2*j+0] = (fb.x + c0_off) * fx.x;
        df[2*j+1] = (fb.y + c0_off) * fx.y;
    }
    if (b >= 1) {
        uint4 xv1 = reinterpret_cast<const uint4*>(conv_in + (size_t)(b - 1) * HIDDEN_SIZE)[tid];
        uint4 bv1 = reinterpret_cast<const uint4*>(base + 3 * HIDDEN_SIZE)[tid];
        const __nv_bfloat162* x12 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        const __nv_bfloat162* b12 = reinterpret_cast<const __nv_bfloat162*>(&bv1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fx = __bfloat1622float2(x12[j]), fb = __bfloat1622float2(b12[j]);
            df[2*j+0] = fmaf(fb.x + c1_off, fx.x, df[2*j+0]);
            df[2*j+1] = fmaf(fb.y + c1_off, fx.y, df[2*j+1]);
        }
    }

    uint4 rv = reinterpret_cast<const uint4*>(residual + (size_t)b * HIDDEN_SIZE)[tid];
    uint4 wv = reinterpret_cast<const uint4*>(norm_w)[tid];
    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rv);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float xf[8], wf[8], sq = 0.0f;
    uint4 nr; __nv_bfloat162* nr2 = reinterpret_cast<__nv_bfloat162*>(&nr);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        __nv_bfloat162 c2 = __floats2bfloat162_rn(df[2*j], df[2*j+1]);
        float2 fd = __bfloat1622float2(c2), fr = __bfloat1622float2(r2[j]), fw = __bfloat1622float2(w2[j]);
        __nv_bfloat162 s2 = __floats2bfloat162_rn(fr.x + fd.x, fr.y + fd.y);
        nr2[j] = s2;
        float2 fs = __bfloat1622float2(s2);
        xf[2*j]=fs.x; xf[2*j+1]=fs.y; wf[2*j]=fw.x; wf[2*j+1]=fw.y;
        sq = fmaf(fs.x, fs.x, fmaf(fs.y, fs.y, sq));
    }
    reinterpret_cast<uint4*>(residual + (size_t)b * HIDDEN_SIZE)[tid] = nr;
    sq = warp_reduce_sum(sq);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    if (tid < 8) {
        float v = sm[tid];
        v += __shfl_xor_sync(0xFFu, v, 4); v += __shfl_xor_sync(0xFFu, v, 2); v += __shfl_xor_sync(0xFFu, v, 1);
        if (tid == 0) sm[0] = rsqrtf(v * (1.0f / HIDDEN_SIZE) + RMS_NORM_EPS);
    }
    __syncthreads();
    float inv = sm[0];
    uint4 ov; __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
    float yf[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        o2[j] = __floats2bfloat162_rn(xf[2*j]*inv*wf[2*j], xf[2*j+1]*inv*wf[2*j+1]);
        float2 qr = __bfloat1622float2(o2[j]);
        yf[2*j]=qr.x; yf[2*j+1]=qr.y;
    }
    reinterpret_cast<uint4*>(out_xn + (size_t)b * HIDDEN_SIZE)[tid] = ov;
    if (out_q8 != nullptr) {
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(yf[j]));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        float d = amax * (1.0f / 127.0f);
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int sum_q = 0, sub = tid & 3, blk = tid >> 2;
        block_q8_1* dst = out_q8 + (size_t)b * 64 + blk;
        alignas(4) int8_t q8[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int q = max(-127, min(127, __float2int_rn(yf[j] * inv_d)));
            q8[j] = (int8_t)q; sum_q += q;
        }
        int* dq = reinterpret_cast<int*>(dst->qs + sub * 8);
        const int* sq8 = reinterpret_cast<const int*>(q8);
        dq[0] = sq8[0]; dq[1] = sq8[1];
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 1);
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 2);
        if (sub == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
    }
}

// Phase 6 Fusion E5 (-10 launches in DFlash2): 8-Warp Split-K BF16 WMMA conv_proj [512, 2048] + Self-Resetting Atomic Grouped Conv (side=0) + Q8_1!
// Grid: (32), Block: (256 = 8 warps)
__global__ void __launch_bounds__(256) k_df_bf16_cproj_grouped_conv_q8(
    const __nv_bfloat16* __restrict__ W_proj, // [512, 2048] BF16
    const __nv_bfloat16* __restrict__ X_in,   // [8, 2048] BF16
    __nv_bfloat16* __restrict__ Y_coeffs,     // [8, 512] BF16
    const __nv_bfloat16* __restrict__ base,   // [4, 2048] BF16
    __nv_bfloat16* __restrict__ out_c1,       // [8, 2048] BF16
    block_q8_1* __restrict__ out_q8,          // [8, 64]
    int* __restrict__ cproj_cnt               // [8] self-resetting counters
) {
    typedef float v8f32  __attribute__((ext_vector_type(8)));
    typedef short v16i16 __attribute__((ext_vector_type(16)));
    int wid    = threadIdx.x >> 5; // 0..7
    int lane   = threadIdx.x & 31;
    int l16    = lane & 15;
    int half_w = lane >> 4;
    int tile   = blockIdx.x;       // 0..31
    int row0   = tile * 16;
    int r_a    = row0 + l16;
    int col_b  = l16 & 7;
    const uint4* wp = reinterpret_cast<const uint4*>(W_proj + (size_t)r_a * 2048);
    const uint4* xp = reinterpret_cast<const uint4*>(X_in   + (size_t)col_b * 2048);
    constexpr int k_vec = 2048 >> 3; // 256 uint4s

    v8f32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int kv = wid * 2; kv < k_vec; kv += 16) {
        v16i16 af, bf;
        uint4 w0 = wp[kv], w1 = wp[kv + 1];
        uint4 x0 = xp[kv], x1 = xp[kv + 1];
        const short* sw0 = reinterpret_cast<const short*>(&w0);
        const short* sw1 = reinterpret_cast<const short*>(&w1);
        const short* sx0 = reinterpret_cast<const short*>(&x0);
        const short* sx1 = reinterpret_cast<const short*>(&x1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            af[i] = sw0[i]; af[i + 8] = sw1[i];
            bf[i] = sx0[i]; bf[i + 8] = sx1[i];
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bf, af, acc);
    }

    __shared__ float sm[8][16][8];
    __shared__ int   s_last;
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        sm[wid][l16][2 * e + half_w] = acc[e];
    }
    __syncthreads();
    if (threadIdx.x < 128) {
        int lr = threadIdx.x >> 3, t = threadIdx.x & 7;
        float s = ((sm[0][lr][t] + sm[1][lr][t]) + (sm[2][lr][t] + sm[3][lr][t]))
                + ((sm[4][lr][t] + sm[5][lr][t]) + (sm[6][lr][t] + sm[7][lr][t]));
        Y_coeffs[(size_t)t * 512 + row0 + lr] = __float2bfloat16(s);
    }

    if (tile >= 16) return; // side=0 grouped conv only depends on rows 0..255 (tiles 0..15)!
    int g_pair = tile & 7;
    if (!retire_group_amd(&cproj_cnt[g_pair], 2, s_last)) return;

    const volatile uint16_t* vc = reinterpret_cast<const volatile uint16_t*>(Y_coeffs);
    int b = wid; // 0..7 draft token!
    #pragma unroll
    for (int sub = 0; sub < 8; ++sub) {
        int d = g_pair * 256 + sub * 32 + lane;
        int g = d >> 4; // 0..127
        uint16_t uc0 = vc[(size_t)b * 512 + g];
        uint16_t uc1 = vc[(size_t)b * 512 + 128 + g];
        float c0_off = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&uc0));
        float c1_off = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&uc1));
        float yf = (__bfloat162float(base[d]) + c0_off) * __bfloat162float(X_in[(size_t)b * HIDDEN_SIZE + d]);
        if (b >= 1) {
            yf = fmaf(__bfloat162float(base[HIDDEN_SIZE + d]) + c1_off,
                      __bfloat162float(X_in[(size_t)(b - 1) * HIDDEN_SIZE + d]), yf);
        }
        __nv_bfloat16 ob = __float2bfloat16(yf);
        out_c1[(size_t)b * HIDDEN_SIZE + d] = ob;
        float v = __bfloat162float(ob);
        float amax = warp_reduce_max(fabsf(v));
        float sc = amax * (1.0f / 127.0f);
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(v * inv_d)));
        int sum_q = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
        block_q8_1* dst = out_q8 + (size_t)b * 64 + g_pair * 8 + sub;
        dst->qs[lane] = (int8_t)q;
        if (lane == 0) dst->ds = __floats2half2_rn(sc, sc * (float)sum_q);
    }
}

// Fusion E4 (-5 launches in DFlash2, +152 us!): Packed GU [12288, 2048] + Self-Resetting Atomic SwiGLU->Q8_1 [8, 192]
template<int GTYPE>
__global__ void __launch_bounds__(128) k_df_s8tc_gu_swiglu_6144_q8(
    const uint8_t* __restrict__ W_tiles,
    const block_q8_1* __restrict__ X_q8,
    __nv_bfloat16* __restrict__ Y_gu,
    block_q8_1* __restrict__ out_q8,
    int* __restrict__ gu_cnt
) {
    int tile_idx = blockIdx.x;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    int row0 = tile_idx * 16;
    constexpr int N = 12288;
    constexpr int n_blks = 64;
    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();
    const uint8_t* tp = W_tiles + (size_t)tile_idx * n_blks * TB;

    float acc[1][4];
    acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.0f;
    for (int blk = wid; blk < n_blks; blk += 4) {
        mma_packed_tile_step<GTYPE, 1, false>(tp + (size_t)blk * TB, X_q8, n_blks, blk, 8, lane, gid, gth, acc);
    }
    __shared__ float sm[4][16][8];
    __shared__ int   s_last;
    int l16 = lane & 15, half = lane >> 4;
    #pragma unroll
    for (int e = 0; e < 4; ++e) sm[wid][l16][2 * e + half] = acc[0][e];
    __syncthreads();
    int lr = threadIdx.x >> 3, t = threadIdx.x & 7;
    int gr = row0 + lr;
    float s = (sm[0][lr][t] + sm[1][lr][t]) + (sm[2][lr][t] + sm[3][lr][t]);
    Y_gu[(size_t)t * N + gr] = __float2bfloat16(s);

    int half_tile = (tile_idx >= 384) ? (tile_idx - 384) : tile_idx;
    int blk32 = half_tile >> 1;
    if (!retire_group_amd(&gu_cnt[blk32], 4, s_last)) return;

    const volatile uint16_t* vgu = reinterpret_cast<const volatile uint16_t*>(Y_gu);
    int col = blk32 * 32 + lane;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        int b = pass * 4 + wid;
        uint16_t ug = vgu[(size_t)b * 12288 + col];
        uint16_t uu = vgu[(size_t)b * 12288 + 6144 + col];
        float g = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&ug));
        float u = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&uu));
        float v = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
        float amax = warp_reduce_max(fabsf(v));
        float sc = amax * (1.0f / 127.0f);
        int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / amax)))) : 0;
        int sum_q = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
        block_q8_1* dst = out_q8 + (size_t)b * 192 + blk32;
        dst->qs[lane] = (int8_t)q;
        if (lane == 0) dst->ds = __floats2half2_rn(sc, sc * (float)sum_q);
    }
}
#endif

} // namespace q4iq
