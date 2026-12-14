#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cmath>
#include "model_format.hpp"
#include "kernels_gemm.cuh"

namespace q4 {

// ============================================================================
// 1. Plain RMSNorm (NO 1+! used by DFlash2: use_gemma_norm = false)
//    Optional fused residual add: residual += x; out = rmsnorm(residual, w)
//    Grid: (B), Block: (256)
// ============================================================================
__global__ void k_plain_rmsnorm_2048(
    const __nv_bfloat16* __restrict__ x,      // [B, 2048] (ignored if x_part10 != nullptr)
    const __nv_bfloat16* __restrict__ weight, // [2048]
    __nv_bfloat16* __restrict__ out,          // [B, 2048]
    uint8_t* __restrict__ out_mxfp8_w = nullptr, // optional inline MXFP8 [B, 2048]
    uint8_t* __restrict__ out_mxfp8_s = nullptr, // optional inline MXFP8 scales [B, 64]
    const float* __restrict__ x_part10 = nullptr // optional [B, 2048, 10] FP32 from 10-split df_fc!
) {
    int b = blockIdx.x;
    int tid = threadIdx.x; // 0..255 -> 8 elems each
    const uint4 wv = reinterpret_cast<const uint4*>(weight)[tid];
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);

    float xf[8], wf[8], sq = 0.0f;
    if (x_part10 != nullptr) {
        // Coalesced [B, 10, 2048] layout -> 2x float4 LDG.128 per split!
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int p = 0; p < 10; ++p) {
            const float4* pp = reinterpret_cast<const float4*>(x_part10 + ((size_t)b * 10 + p) * HIDDEN_SIZE);
            float4 a = pp[tid * 2 + 0];
            float4 c = pp[tid * 2 + 1];
            acc[0] += a.x; acc[1] += a.y; acc[2] += a.z; acc[3] += a.w;
            acc[4] += c.x; acc[5] += c.y; acc[6] += c.z; acc[7] += c.w;
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            xf[j] = __bfloat162float(__float2bfloat16(acc[j]));
            sq = fmaf(xf[j], xf[j], sq);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fw = __bfloat1622float2(w2[j]);
            wf[2*j] = fw.x; wf[2*j+1] = fw.y;
        }
    } else {
        const uint4 xv = reinterpret_cast<const uint4*>(x + (size_t)b * HIDDEN_SIZE)[tid];
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fx = __bfloat1622float2(x2[j]);
            float2 fw = __bfloat1622float2(w2[j]);
            xf[2*j] = fx.x; xf[2*j+1] = fx.y;
            wf[2*j] = fw.x; wf[2*j+1] = fw.y;
            sq = fmaf(fx.x, fx.x, fmaf(fx.y, fx.y, sq));
        }
    }
    sq = warp_reduce_sum(sq);
    __shared__ float smem[8];
    if ((tid & 31) == 0) smem[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? smem[tid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (tid == 0) smem[0] = rsqrtf(v * (1.0f / HIDDEN_SIZE) + RMS_NORM_EPS);
    }
    __syncthreads();
    float inv = smem[0];

    uint4 ov;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
    float qf[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        o2[j] = __floats2bfloat162_rn(xf[2*j] * inv * wf[2*j], xf[2*j+1] * inv * wf[2*j+1]);
        float2 qr = __bfloat1622float2(o2[j]);
        qf[2*j] = qr.x; qf[2*j+1] = qr.y;
    }
    reinterpret_cast<uint4*>(out + (size_t)b * HIDDEN_SIZE)[tid] = ov;
    if (out_mxfp8_w != nullptr) {
        subwarp4_store_mxfp8(qf, out_mxfp8_w, out_mxfp8_s, (size_t)b * HIDDEN_SIZE + tid * 8, tid);
        PDL_LAUNCH_DEPENDENTS();
    }
}

__global__ void k_add_plain_rmsnorm_2048(
    const __nv_bfloat16* __restrict__ delta,  // [B, 2048]
    __nv_bfloat16* __restrict__ residual,     // [B, 2048] updated in-place
    const __nv_bfloat16* __restrict__ weight, // [2048]
    __nv_bfloat16* __restrict__ out           // [B, 2048]
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    uint4 dv = reinterpret_cast<const uint4*>(delta + (size_t)b * HIDDEN_SIZE)[tid];
    uint4 rv = reinterpret_cast<const uint4*>(residual + (size_t)b * HIDDEN_SIZE)[tid];
    uint4 wv = reinterpret_cast<const uint4*>(weight)[tid];
    const __nv_bfloat162* d2 = reinterpret_cast<const __nv_bfloat162*>(&dv);
    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rv);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);

    float xf[8], wf[8], sq = 0.0f;
    uint4 nr;
    __nv_bfloat162* nr2 = reinterpret_cast<__nv_bfloat162*>(&nr);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fd = __bfloat1622float2(d2[j]);
        float2 fr = __bfloat1622float2(r2[j]);
        float2 fw = __bfloat1622float2(w2[j]);
        __nv_bfloat162 s2 = __floats2bfloat162_rn(fr.x + fd.x, fr.y + fd.y);
        nr2[j] = s2;
        float2 fs = __bfloat1622float2(s2);
        xf[2*j] = fs.x; xf[2*j+1] = fs.y;
        wf[2*j] = fw.x; wf[2*j+1] = fw.y;
        sq = fmaf(fs.x, fs.x, fmaf(fs.y, fs.y, sq));
    }
    reinterpret_cast<uint4*>(residual + (size_t)b * HIDDEN_SIZE)[tid] = nr;

    sq = warp_reduce_sum(sq);
    __shared__ float smem[8];
    if ((tid & 31) == 0) smem[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? smem[tid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (tid == 0) smem[0] = rsqrtf(v * (1.0f / HIDDEN_SIZE) + RMS_NORM_EPS);
    }
    __syncthreads();
    float inv = smem[0];

    uint4 ov;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        o2[j] = __floats2bfloat162_rn(xf[2*j] * inv * wf[2*j], xf[2*j+1] * inv * wf[2*j+1]);
    }
    reinterpret_cast<uint4*>(out + (size_t)b * HIDDEN_SIZE)[tid] = ov;
}

// ============================================================================
// 2. DFlash2 Grouped 2-Tap Dynamic Convolution (block_size=8, group_size=16, taps=2)
//    coeffs: [B, 2, 2, 128] (side=0 for prepare, side=1 for finish)
//    base:   [2, 2, 2048]
//    Grid: (B, 8), Block: (256)
// ============================================================================
__global__ void k_dflash_grouped_conv(
    const __nv_bfloat16* __restrict__ x,      // [B, 2048]
    __nv_bfloat16* __restrict__ coeffs,       // [B, 512] = [B, 2(side), 2(tap), 128(group)]
    const __nv_bfloat16* __restrict__ base,   // [2, 2, 2048]
    __nv_bfloat16* __restrict__ out,          // [B, 2048]
    int side, int block_size,
    uint8_t* __restrict__ mxfp8_w = nullptr,
    uint8_t* __restrict__ mxfp8_s = nullptr,
    const float* __restrict__ coeffs_part4 = nullptr // optional [B, 512, 4] FP32 from 4-split aconv/mconv!
) {
    int b = blockIdx.x;
    int d = blockIdx.y * blockDim.x + threadIdx.x; // 0..2047
    if (d >= HIDDEN_SIZE) return;
    // Cooperatively reduce coalesced coeffs_part4 [B, 4, 512] -> coeffs [B, 512] on side==0!
    if (side == 0 && coeffs_part4 != nullptr && d < 512) {
        const float* cp = coeffs_part4 + (size_t)b * 4 * 512 + d;
        float s = (cp[0 * 512] + cp[1 * 512]) + (cp[2 * 512] + cp[3 * 512]);
        coeffs[(size_t)b * 512 + d] = __float2bfloat16(s);
    }
    int g = d >> 4; // group_size = 16 -> 0..127
    int pos_in_blk = b & (block_size - 1);

    auto load_coeff = [&](int idx_c) -> float {
        if (side == 0 && coeffs_part4 != nullptr) {
            const float* cp = coeffs_part4 + (size_t)b * 4 * 512 + idx_c;
            float s = (cp[0 * 512] + cp[1 * 512]) + (cp[2 * 512] + cp[3 * 512]);
            return __bfloat162float(__float2bfloat16(s));
        }
        return __bfloat162float(coeffs[(size_t)b * 512 + idx_c]);
    };

    float c0 = __bfloat162float(base[(side * 2 + 0) * HIDDEN_SIZE + d])
             + load_coeff((side * 2 + 0) * 128 + g);
    float x0 = __bfloat162float(x[(size_t)b * HIDDEN_SIZE + d]);
    float acc = c0 * x0;

    if (pos_in_blk >= 1) {
        float c1 = __bfloat162float(base[(side * 2 + 1) * HIDDEN_SIZE + d])
                 + load_coeff((side * 2 + 1) * 128 + g);
        float x1 = __bfloat162float(x[(size_t)(b - 1) * HIDDEN_SIZE + d]);
        acc = fmaf(c1, x1, acc);
    }
    __nv_bfloat16 out_bf16 = __float2bfloat16(acc);
    size_t idx = (size_t)b * HIDDEN_SIZE + d;
    if (mxfp8_w != nullptr) {
        warp_store_mxfp8(__bfloat162float(out_bf16), mxfp8_w, mxfp8_s, idx, idx >> 5, threadIdx.x & 31);
        PDL_LAUNCH_DEPENDENTS();
    } else {
        out[idx] = out_bf16;
    }
}

// Wave 15: FUSED Split-K Reduce (o_part4 or dn_part12) + Grouped Conv Finish (side=1)
//          + Residual Add + Plain RMSNorm + Optional Inline MXFP8 Quant!
// Collapses 30 DFlash2 kernels (f32_to_bf16 + conv_finish + add_rmsnorm) into 10!
// Grid: (B=8), Block: (256 -> 8 contiguous dims/thread!)
template<int N_SPLITS>
__global__ void k_dflash_conv_finish_add_rmsnorm(
    const float* __restrict__ x_part,          // [B, 2048, N_SPLITS] FP32 (used if N_SPLITS > 0)
    const __nv_bfloat16* __restrict__ x_bf16,  // [B, 2048] (used if N_SPLITS == 0)
    const __nv_bfloat16* __restrict__ coeffs,  // [B, 512]
    const __nv_bfloat16* __restrict__ base,    // [2, 2, 2048]
    __nv_bfloat16* __restrict__ residual,      // [B, 2048] updated in-place
    const __nv_bfloat16* __restrict__ weight,  // [2048]
    __nv_bfloat16* __restrict__ out,           // [B, 2048]
    uint8_t* __restrict__ out_mxfp8_w = nullptr,
    uint8_t* __restrict__ out_mxfp8_s = nullptr
) {
    int b   = blockIdx.x;
    int tid = threadIdx.x; // 0..255 -> 8 dims d0..d0+7 (all in same group g = tid >> 1!)
    int d0  = tid * 8;
    int g   = tid >> 1;

    float c0_c = __bfloat162float(coeffs[(size_t)b * 512 + 2 * 128 + g]);
    float c1_c = (b >= 1) ? __bfloat162float(coeffs[(size_t)b * 512 + 3 * 128 + g]) : 0.0f;

    uint4 b0v = reinterpret_cast<const uint4*>(base + 2 * HIDDEN_SIZE)[tid];
    uint4 b1v = (b >= 1) ? reinterpret_cast<const uint4*>(base + 3 * HIDDEN_SIZE)[tid] : make_uint4(0, 0, 0, 0);
    uint4 rv  = reinterpret_cast<const uint4*>(residual + (size_t)b * HIDDEN_SIZE)[tid];
    uint4 wv  = reinterpret_cast<const uint4*>(weight)[tid];
    PDL_WAIT();
    const __nv_bfloat162* b0p = reinterpret_cast<const __nv_bfloat162*>(&b0v);
    const __nv_bfloat162* b1p = reinterpret_cast<const __nv_bfloat162*>(&b1v);
    const __nv_bfloat162* rp  = reinterpret_cast<const __nv_bfloat162*>(&rv);
    const __nv_bfloat162* wp  = reinterpret_cast<const __nv_bfloat162*>(&wv);

    auto load_x = [&](int tb, float dst[8]) {
        if constexpr (N_SPLITS > 0) {
            // 100% coalesced [B, N_SPLITS, 2048] layout -> 2x float4 LDG.128 per split!
            float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int p = 0; p < N_SPLITS; ++p) {
                const float4* pp = reinterpret_cast<const float4*>(x_part + ((size_t)tb * N_SPLITS + p) * HIDDEN_SIZE);
                float4 a = pp[tid * 2 + 0];
                float4 c = pp[tid * 2 + 1];
                acc[0] += a.x; acc[1] += a.y; acc[2] += a.z; acc[3] += a.w;
                acc[4] += c.x; acc[5] += c.y; acc[6] += c.z; acc[7] += c.w;
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                dst[j] = __bfloat162float(__float2bfloat16(acc[j]));
            }
        } else {
            uint4 xv = reinterpret_cast<const uint4*>(x_bf16 + (size_t)tb * HIDDEN_SIZE)[tid];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fx = __bfloat1622float2(xp[j]);
                dst[2*j] = fx.x; dst[2*j+1] = fx.y;
            }
        }
    };

    float x0[8], x1[8];
    load_x(b, x0);
    if (b >= 1) load_x(b - 1, x1);

    float xf[8], wf[8], sq = 0.0f;
    uint4 nr;
    __nv_bfloat162* nr2 = reinterpret_cast<__nv_bfloat162*>(&nr);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fb0 = __bfloat1622float2(b0p[j]);
        float2 fr  = __bfloat1622float2(rp[j]);
        float2 fw  = __bfloat1622float2(wp[j]);
        float a0 = (fb0.x + c0_c) * x0[2*j];
        float a1 = (fb0.y + c0_c) * x0[2*j + 1];
        if (b >= 1) {
            float2 fb1 = __bfloat1622float2(b1p[j]);
            a0 = fmaf(fb1.x + c1_c, x1[2*j],     a0);
            a1 = fmaf(fb1.y + c1_c, x1[2*j + 1], a1);
        }
        float2 fd = __bfloat1622float2(__floats2bfloat162_rn(a0, a1));
        __nv_bfloat162 s2 = __floats2bfloat162_rn(fr.x + fd.x, fr.y + fd.y);
        nr2[j] = s2;
        float2 fs = __bfloat1622float2(s2);
        xf[2*j] = fs.x; xf[2*j+1] = fs.y;
        wf[2*j] = fw.x; wf[2*j+1] = fw.y;
        sq = fmaf(fs.x, fs.x, fmaf(fs.y, fs.y, sq));
    }
    reinterpret_cast<uint4*>(residual + (size_t)b * HIDDEN_SIZE)[tid] = nr;

    sq = warp_reduce_sum(sq);
    __shared__ float smem[8];
    if ((tid & 31) == 0) smem[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? smem[tid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (tid == 0) smem[0] = rsqrtf(v * (1.0f / HIDDEN_SIZE) + RMS_NORM_EPS);
    }
    __syncthreads();
    float inv = smem[0];

    uint4 ov;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
    float qf[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        o2[j] = __floats2bfloat162_rn(xf[2*j] * inv * wf[2*j], xf[2*j+1] * inv * wf[2*j+1]);
        float2 qr = __bfloat1622float2(o2[j]);
        qf[2*j] = qr.x; qf[2*j+1] = qr.y;
    }
    reinterpret_cast<uint4*>(out + (size_t)b * HIDDEN_SIZE)[tid] = ov;
    if (out_mxfp8_w != nullptr) {
        subwarp4_store_mxfp8(qf, out_mxfp8_w, out_mxfp8_s, (size_t)b * HIDDEN_SIZE + d0, tid);
        PDL_LAUNCH_DEPENDENTS();
    }
}

// ============================================================================
// 3. DFlash2 Context KV Write: takes projected ctx_hidden [N, 2048], computes K/V
//    (via prior GEMM -> kv_raw [N, 512]), applies k_norm (128, plain RMSNorm!)
//    + full neox RoPE (128, theta=1e7), and stores into circular sliding window [2048, 2, 128]!
//    Grid: (N, 2), Block: (128)
// ============================================================================
__global__ void k_dflash_ctx_kv_store(
    const __nv_bfloat16* __restrict__ kv_raw,  // [N, 512]: K[0..255], V[256..511]
    const __nv_bfloat16* __restrict__ k_nw,    // [128] (plain RMSNorm, NO 1+)
    __nv_bfloat16* __restrict__ k_cache,       // [DFLASH_SLIDING_WIN, 2, 128]
    __nv_bfloat16* __restrict__ v_cache,       // [DFLASH_SLIDING_WIN, 2, 128]
    const int* __restrict__ d_start_pos,
    const float* __restrict__ kv_part4 = nullptr // optional [N, 512, 4] FP32 from 4-split ctx_kv!
) {
    int b = blockIdx.x;
    int h = blockIdx.y; // 0..1
    int d = threadIdx.x; // 0..127
    int pos = d_start_pos[0] + b;
    int slot = pos & (DFLASH_SLIDING_WIN - 1);

    const __nv_bfloat16* row = kv_raw + (size_t)b * 512;
    const float* pbase = (kv_part4 != nullptr) ? (kv_part4 + (size_t)b * 4 * 512) : nullptr;
    auto load_bf16 = [&](int col) -> __nv_bfloat16 {
        if (pbase != nullptr) {
            float s = (pbase[0 * 512 + col] + pbase[1 * 512 + col])
                    + (pbase[2 * 512 + col] + pbase[3 * 512 + col]);
            return __float2bfloat16(s);
        }
        return row[col];
    };
    v_cache[((size_t)slot * 2 + h) * 128 + d] = load_bf16(256 + h * 128 + d);

    float kv = __bfloat162float(load_bf16(h * 128 + d));
    float sq = warp_reduce_sum(kv * kv);
    __shared__ float s_red[4];
    __shared__ float s_buf[128];
    if ((d & 31) == 0) s_red[d >> 5] = sq;
    __syncthreads();
    if (d == 0) {
        float s = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        s_red[0] = rsqrtf(s * (1.0f / 128.0f) + RMS_NORM_EPS);
    }
    __syncthreads();
    float x = __bfloat162float(__float2bfloat16(kv * s_red[0] * __bfloat162float(k_nw[d])));
    s_buf[d] = x;
    __syncthreads();

    int pair_i = d & 63;
    double inv_freq = 1.0 / pow((double)ROPE_THETA, (2.0 * pair_i) / 128.0);
    double ang = (double)pos * inv_freq;
    float cs = (float)cos(ang), sn = (float)sin(ang);
    float out_v = (d < 64) ? (s_buf[d] * cs - s_buf[d + 64] * sn)
                           : (s_buf[d] * cs + s_buf[d - 64] * sn);
    k_cache[((size_t)slot * 2 + h) * 128 + d] = __float2bfloat16(out_v);
}

// ============================================================================
// 4. DFlash2 Block Q/K Norm + Full Neox RoPE (qkv_raw [8, 2560] -> Q [8,16,128], K_blk [8,2,128], V_blk [8,2,128])
//    Grid: (B=8, 18), Block: (128)
// ============================================================================
__global__ void k_dflash_block_qknorm_rope(
    const __nv_bfloat16* __restrict__ qkv_raw, // [B, 2560]: Q[0..2047], K[2048..2303], V[2304..2559]
    const __nv_bfloat16* __restrict__ q_nw,    // [128]
    const __nv_bfloat16* __restrict__ k_nw,    // [128]
    __nv_bfloat16* __restrict__ q_out,         // [B, 16, 128]
    __nv_bfloat16* __restrict__ k_blk,         // [B, 2, 128]
    __nv_bfloat16* __restrict__ v_blk,         // [B, 2, 128]
    const int* __restrict__ d_start_pos,
    const float* __restrict__ qkv_part4 = nullptr // optional [B, 2560, 4] FP32 from 4-split qkv!
) {
    int b = blockIdx.x;
    int h = blockIdx.y; // 0..15 = Q, 16..17 = KV
    int d = threadIdx.x; // 0..127
    int pos = d_start_pos[0] + b;
    PDL_WAIT();
    const __nv_bfloat16* row = qkv_raw + (size_t)b * 2560;
    const float* pbase = (qkv_part4 != nullptr) ? (qkv_part4 + (size_t)b * 4 * 2560) : nullptr;
    auto load_bf16 = [&](int col) -> __nv_bfloat16 {
        if (pbase != nullptr) {
            float s = (pbase[0 * 2560 + col] + pbase[1 * 2560 + col])
                    + (pbase[2 * 2560 + col] + pbase[3 * 2560 + col]);
            return __float2bfloat16(s);
        }
        return row[col];
    };

    __shared__ float s_red[4];
    __shared__ float s_buf[128];

    bool is_q = (h < 16);
    float v_in = is_q ? __bfloat162float(load_bf16(h * 128 + d))
                      : __bfloat162float(load_bf16(2048 + (h - 16) * 128 + d));
    if (!is_q) {
        v_blk[((size_t)b * 2 + (h - 16)) * 128 + d] = load_bf16(2304 + (h - 16) * 128 + d);
    }

    float sq = warp_reduce_sum(v_in * v_in);
    if ((d & 31) == 0) s_red[d >> 5] = sq;
    __syncthreads();
    if (d == 0) {
        float s = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        s_red[0] = rsqrtf(s * (1.0f / 128.0f) + RMS_NORM_EPS);
    }
    __syncthreads();
    float nw = __bfloat162float((is_q ? q_nw : k_nw)[d]);
    float x = __bfloat162float(__float2bfloat16(v_in * s_red[0] * nw));
    s_buf[d] = x;
    __syncthreads();

    int pair_i = d & 63;
    double inv_freq = 1.0 / pow((double)ROPE_THETA, (2.0 * pair_i) / 128.0);
    double ang = (double)pos * inv_freq;
    float cs = (float)cos(ang), sn = (float)sin(ang);
    float out_v = (d < 64) ? (s_buf[d] * cs - s_buf[d + 64] * sn)
                           : (s_buf[d] * cs + s_buf[d - 64] * sn);
    if (is_q) {
        q_out[((size_t)b * 16 + h) * 128 + d] = __float2bfloat16(out_v);
    } else {
        k_blk[((size_t)b * 2 + (h - 16)) * 128 + d] = __float2bfloat16(out_v);
    }
    PDL_LAUNCH_DEPENDENTS();
}

// ============================================================================
// 5. Wave 9: ZERO-BARRIER 4-Warp Vectorized DFlash2 Causal Sliding-Window GQA Attention
//    Grid: (B=8, 16), Block: (128 = 4 warps)
//    Each warp owns all 128 head dims across its 32 lanes (4 floats/lane via uint2 LDG.64!)
//    and scans disjoint KV positions in parallel with ZERO __syncthreads() in the loop!
// ============================================================================
__global__ void k_dflash_sliding_attn(
    const __nv_bfloat16* __restrict__ q_in,    // [B, 16, 128]
    const __nv_bfloat16* __restrict__ k_ctx,   // [DFLASH_SLIDING_WIN, 2, 128]
    const __nv_bfloat16* __restrict__ v_ctx,   // [DFLASH_SLIDING_WIN, 2, 128]
    const __nv_bfloat16* __restrict__ k_blk,   // [B, 2, 128]
    const __nv_bfloat16* __restrict__ v_blk,   // [B, 2, 128]
    __nv_bfloat16* __restrict__ out,           // [B, 2048]
    const int* __restrict__ d_ctx_len, // number of committed target context tokens (positions 0..ctx_len-1)
    uint8_t* __restrict__ mxfp8_w = nullptr,
    uint8_t* __restrict__ mxfp8_s = nullptr
) {
    const int b       = blockIdx.x;
    const int h       = blockIdx.y; // 0..15
    const int kvh     = h >> 3;     // 0..1
    const int tid     = threadIdx.x; // 0..127
    const int warp_id = tid >> 5;    // 0..3
    const int lane    = tid & 31;    // 0..31 -> 4 dims: lane*4 .. lane*4+3
    const int ctx_len = d_ctx_len[0];
    constexpr float SCALE = 0.08838834764831845f; // 1 / sqrt(128)
    PDL_WAIT();

    uint2 q2 = reinterpret_cast<const uint2*>(q_in + ((size_t)b * 16 + h) * 128)[lane];
    const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&q2);
    float2 qf0 = __bfloat1622float2(qp[0]);
    float2 qf1 = __bfloat1622float2(qp[1]);
    const float q0 = qf0.x * SCALE, q1 = qf0.y * SCALE;
    const float q2_f = qf1.x * SCALE, q3 = qf1.y * SCALE;

    const int win_start = max(0, (ctx_len + b) - DFLASH_SLIDING_WIN + 1);
    const int ctx_cnt   = max(0, ctx_len - win_start);
    const int total_kv  = ctx_cnt + (b + 1);

    float m_max = -1e30f, l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int idx = warp_id; idx < total_kv; idx += 4) {
        const __nv_bfloat16* k_ptr;
        const __nv_bfloat16* v_ptr;
        if (idx < ctx_cnt) {
            int slot = (win_start + idx) & (DFLASH_SLIDING_WIN - 1);
            size_t off = ((size_t)slot * 2 + kvh) * 128;
            k_ptr = k_ctx + off;
            v_ptr = v_ctx + off;
        } else {
            int tb = idx - ctx_cnt;
            size_t off = ((size_t)tb * 2 + kvh) * 128;
            k_ptr = k_blk + off;
            v_ptr = v_blk + off;
        }
        uint2 k2 = reinterpret_cast<const uint2*>(k_ptr)[lane];
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&k2);
        float2 kf0 = __bfloat1622float2(kp[0]);
        float2 kf1 = __bfloat1622float2(kp[1]);
        float dot = fmaf(q0, kf0.x, fmaf(q1, kf0.y, fmaf(q2_f, kf1.x, q3 * kf1.y)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }

        float nm    = fmaxf(m_max, dot);
        float alpha = (l_sum > 0.0f) ? __expf(m_max - nm) : 0.0f;
        float p     = __expf(dot - nm);

        uint2 v2 = reinterpret_cast<const uint2*>(v_ptr)[lane];
        const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&v2);
        float2 vf0 = __bfloat1622float2(vp[0]);
        float2 vf1 = __bfloat1622float2(vp[1]);
        a0 = fmaf(a0, alpha, p * vf0.x);
        a1 = fmaf(a1, alpha, p * vf0.y);
        a2 = fmaf(a2, alpha, p * vf1.x);
        a3 = fmaf(a3, alpha, p * vf1.y);
        l_sum = fmaf(l_sum, alpha, p);
        m_max = nm;
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][128];
    if (lane == 0) {
        s_m[warp_id] = m_max;
        s_l[warp_id] = l_sum;
    }
    s_o[warp_id][lane * 4 + 0] = a0;
    s_o[warp_id][lane * 4 + 1] = a1;
    s_o[warp_id][lane * 4 + 2] = a2;
    s_o[warp_id][lane * 4 + 3] = a3;
    __syncthreads();

    float gm = -1e30f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (s_l[w] > 0.0f) gm = fmaxf(gm, s_m[w]);
    }
    float gl = 0.0f, go = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (s_l[w] > 0.0f) {
            float fac = __expf(s_m[w] - gm);
            gl += s_l[w] * fac;
            go += s_o[w][tid] * fac;
        }
    }
    __nv_bfloat16 out_bf16 = __float2bfloat16(go / gl);
    size_t idx = (size_t)b * HIDDEN_SIZE + h * 128 + tid;
    if (mxfp8_w != nullptr) {
        warp_store_mxfp8(__bfloat162float(out_bf16), mxfp8_w, mxfp8_s, idx, idx >> 5, lane);
    } else {
        out[idx] = out_bf16;
    }
    PDL_LAUNCH_DEPENDENTS();
}

// SwiGLU activation for DFlash2 MLP: gu [B, 12288] (or 2-split FP32 gu_part2) -> act [B, 6144]
__global__ void k_dflash_swiglu(
    const __nv_bfloat16* __restrict__ gu, // [B, 2*6144]
    __nv_bfloat16* __restrict__ out,      // [B, 6144]
    int B,
    uint8_t* __restrict__ mxfp8_w = nullptr,
    uint8_t* __restrict__ mxfp8_s = nullptr,
    const float* __restrict__ gu_part2 = nullptr // optional [B, 12288, 2] FP32 from 2-split gu!
) {
    int b = blockIdx.x;
    int i = blockIdx.y * blockDim.x + threadIdx.x;
    if (b >= B || i >= DFLASH_INTER) return;
    float g, u;
    if (gu_part2 != nullptr) {
        float2 fg = *reinterpret_cast<const float2*>(gu_part2 + ((size_t)b * (2 * DFLASH_INTER) + i) * 2);
        float2 fu = *reinterpret_cast<const float2*>(gu_part2 + ((size_t)b * (2 * DFLASH_INTER) + DFLASH_INTER + i) * 2);
        g = __bfloat162float(__float2bfloat16(fg.x + fg.y));
        u = __bfloat162float(__float2bfloat16(fu.x + fu.y));
    } else {
        g = __bfloat162float(gu[(size_t)b * (2 * DFLASH_INTER) + i]);
        u = __bfloat162float(gu[(size_t)b * (2 * DFLASH_INTER) + DFLASH_INTER + i]);
    }
    __nv_bfloat16 out_bf16 = __float2bfloat16(silu_f32(g) * u);
    size_t idx = (size_t)b * DFLASH_INTER + i;
    if (mxfp8_w != nullptr) {
        warp_store_mxfp8(__bfloat162float(out_bf16), mxfp8_w, mxfp8_s, idx, idx >> 5, threadIdx.x & 31);
        PDL_LAUNCH_DEPENDENTS();
    } else {
        out[idx] = out_bf16;
    }
}

// ============================================================================
// 6. Fast Lossless FP8 Row-Wise LM-Head + Fused Top-16 Reduction for DFlash2 (7 slots!)
//    Never writes [7, 248320] logits to global memory!
//    Stage 1: Grid = (256 blocks), Block = (128 = 4 warps). Each warp maintains a tiny
//             top-16 buffer for each of the 7 slots? Better: each block handles 1024 vocab rows
//             and reduces top-16 across its warps -> writes [7, 256, 16] partial top-16.
//    Stage 2: 7 blocks reduce 256*16 = 4096 candidates -> exact global top-16 per slot!
// ============================================================================
constexpr int DF_TOPK_BLOCKS = 256;

__global__ void k_dflash_lmhead_topk16_stage1_fp8(
    const __nv_bfloat16* __restrict__ X, // [7, 2048] (slots 1..7 of DFlash2 output)
    const uint8_t* __restrict__ W_fp8,   // [248320, 2048]
    const float* __restrict__ W_sc,      // [248320]
    float* __restrict__ part_vals,       // [7, DF_TOPK_BLOCKS, 16]
    int* __restrict__ part_ids           // [7, DF_TOPK_BLOCKS, 16]
) {
    // Each block scans rows [blockIdx.x .. VOCAB_SIZE) stride gridDim.x
    // 4 warps per block; store local warp top-16 in shared memory, then merge!
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int total_warps = gridDim.x * 4;
    const int global_warp = blockIdx.x * 4 + warp_id;

    // Track top-16 per slot in registers? 7*16 = 112 regs is too heavy; store in SMEM!
    __shared__ float s_v[4][7][16];
    __shared__ int   s_i[4][7][16];
    __shared__ float s_min[4][7];
    __shared__ int   s_min_pos[4][7];

    if (lane < 16) {
        #pragma unroll
        for (int s = 0; s < 7; ++s) {
            s_v[warp_id][s][lane] = -1e30f;
            s_i[warp_id][s][lane] = 0;
        }
    }
    if (lane < 7) {
        s_min[warp_id][lane] = -1e30f;
        s_min_pos[warp_id][lane] = 0;
    }
    __syncwarp();

    for (int row = global_warp; row < VOCAB_SIZE; row += total_warps) {
        float acc[7] = {0, 0, 0, 0, 0, 0, 0};
        const uint8_t* w_row = W_fp8 + (size_t)row * HIDDEN_SIZE;
        const float rsc = W_sc[row];

        // 2048 / 16 = 128 chunks -> 4 iters per warp
        for (int kv = lane; kv < (HIDDEN_SIZE >> 4); kv += 32) {
            uint4 wv = reinterpret_cast<const uint4*>(w_row)[kv];
            float wf[16];
            fp8x4_to_f32x4(wv.x, wf[0],  wf[1],  wf[2],  wf[3]);
            fp8x4_to_f32x4(wv.y, wf[4],  wf[5],  wf[6],  wf[7]);
            fp8x4_to_f32x4(wv.z, wf[8],  wf[9],  wf[10], wf[11]);
            fp8x4_to_f32x4(wv.w, wf[12], wf[13], wf[14], wf[15]);

            #pragma unroll
            for (int s = 0; s < 7; ++s) {
                const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)s * HIDDEN_SIZE) + (kv << 1);
                uint4 x0 = xp[0], x1 = xp[1];
                const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = __bfloat1622float2(h0[j]);
                    float2 f1 = __bfloat1622float2(h1[j]);
                    acc[s] = fmaf(wf[j*2],     f0.x, fmaf(wf[j*2+1],     f0.y, acc[s]));
                    acc[s] = fmaf(wf[8 + j*2], f1.x, fmaf(wf[8 + j*2+1], f1.y, acc[s]));
                }
            }
        }

        #pragma unroll
        for (int s = 0; s < 7; ++s) {
            float val = warp_reduce_sum(acc[s]) * rsc;
            if (lane == 0 && val > s_min[warp_id][s]) {
                int mp = s_min_pos[warp_id][s];
                s_v[warp_id][s][mp] = val;
                s_i[warp_id][s][mp] = row;
                // Find new min in 16 elements
                float mv = s_v[warp_id][s][0]; int mi = 0;
                #pragma unroll
                for (int k = 1; k < 16; ++k) {
                    if (s_v[warp_id][s][k] < mv) { mv = s_v[warp_id][s][k]; mi = k; }
                }
                s_min[warp_id][s] = mv;
                s_min_pos[warp_id][s] = mi;
            }
        }
    }

    __syncthreads();
    // Merge 4 warps' top-16 (64 items) -> top-16 per slot using threads 0..6 (1 thread per slot!)
    if (threadIdx.x < 7) {
        int s = threadIdx.x;
        float cand_v[64];
        int   cand_i[64];
        for (int w = 0; w < 4; ++w) {
            for (int k = 0; k < 16; ++k) {
                cand_v[w * 16 + k] = s_v[w][s][k];
                cand_i[w * 16 + k] = s_i[w][s][k];
            }
        }
        for (int out_k = 0; out_k < 16; ++out_k) {
            int bi = out_k;
            float bv = cand_v[out_k];
            for (int j = out_k + 1; j < 64; ++j) {
                if (cand_v[j] > bv) { bv = cand_v[j]; bi = j; }
            }
            float tv = cand_v[out_k]; int ti = cand_i[out_k];
            cand_v[out_k] = cand_v[bi]; cand_i[out_k] = cand_i[bi];
            cand_v[bi] = tv; cand_i[bi] = ti;
            size_t dst = ((size_t)s * DF_TOPK_BLOCKS + blockIdx.x) * 16 + out_k;
            part_vals[dst] = cand_v[out_k];
            part_ids[dst]  = cand_i[out_k];
        }
    }
}

// Stage 2: 7 blocks reduce 256*16 = 4096 candidates -> exact sorted global top-16 per slot!
// Grid: (7), Block: (128)
__global__ void k_dflash_lmhead_topk16_stage2(
    const float* __restrict__ part_vals, // [7, 256, 16]
    const int* __restrict__ part_ids,    // [7, 256, 16]
    float* __restrict__ out_vals,        // [7, 16]
    int64_t* __restrict__ out_ids        // [7, 16]
) {
    int s = blockIdx.x; // 0..6
    int tid = threadIdx.x; // 0..127
    constexpr int N_TOT = DF_TOPK_BLOCKS * 16; // 4096
    PDL_WAIT();

    __shared__ float sv[N_TOT];
    __shared__ int   si[N_TOT];
    for (int i = tid; i < N_TOT; i += blockDim.x) {
        sv[i] = part_vals[(size_t)s * N_TOT + i];
        si[i] = part_ids[(size_t)s * N_TOT + i];
    }
    __syncthreads();

    // 16 parallel argmax sweeps across 128 threads -> ~3 µs total!
    __shared__ float r_v[128];
    __shared__ int   r_idx[128];
    for (int k = 0; k < 16; ++k) {
        float bv = -1e30f; int bpos = 0;
        for (int i = tid; i < N_TOT; i += blockDim.x) {
            if (sv[i] > bv) { bv = sv[i]; bpos = i; }
        }
        r_v[tid] = bv; r_idx[tid] = bpos;
        __syncthreads();
        for (int st = 64; st > 0; st >>= 1) {
            if (tid < st && r_v[tid + st] > r_v[tid]) {
                r_v[tid] = r_v[tid + st];
                r_idx[tid] = r_idx[tid + st];
            }
            __syncthreads();
        }
        if (tid == 0) {
            int win = r_idx[0];
            out_vals[s * 16 + k] = sv[win];
            out_ids[s * 16 + k]  = (int64_t)si[win];
            sv[win] = -1e30f;
        }
        __syncthreads();
    }
    PDL_LAUNCH_DEPENDENTS();
}

// ============================================================================
// 7. Fused DFlash2 CandidateSelector Lattice + Greedy Path Walk (1 single block!)
//    Matches CandidateSelector.build_lattice + sample_path (greedy) 100% exactly:
//    score[s, p, c] = unary[s, c] + <pred_cb[pred_id] * h_proj[s], succ_cb[cand[s, c]]>
//    Grid: (1), Block: (256) -> runs in < 10 µs!
//    Outputs proposed block: out_block[0] = anchor_tok, out_block[1..7] = 7 draft tokens!
// ============================================================================
// Wave 15: 16-Warp Parallel DFlash2 CandidateSelector Greedy Walk (512 threads = 16 warps, 1 warp/cand!)
// Cuts 112 barriers -> 7 barriers total (~3.5 us vs ~18 us)!
// Grid: (1), Block: (512 = 16 warps)
__global__ void k_dflash2_selector_greedy(
    const int64_t* __restrict__ anchor_tok_ptr,   // [1] current verified anchor token
    const int64_t* __restrict__ cand_ids,         // [7, 16]
    const float* __restrict__ unary_logits,       // [7, 16]
    const __nv_bfloat16* __restrict__ h_proj,     // [7, 256] (or nullptr if h_proj_part4 != nullptr)
    const __nv_bfloat16* __restrict__ pred_cb,    // [248320, 256]
    const __nv_bfloat16* __restrict__ succ_cb,    // [248320, 256]
    int64_t* __restrict__ out_block,              // [8] = [anchor, d1..d7]
    const float* __restrict__ h_proj_part4 = nullptr // optional [7, 256, 4] FP32 from 4-split sel.hproj!
) {
    const int tid  = threadIdx.x; // 0..511
    const int c    = tid >> 5;    // 0..15 (1 warp per candidate!)
    const int lane = tid & 31;    // 0..31 -> 8 dims of 256 via uint4!

    __shared__ int64_t s_cur_pred;
    __shared__ float   s_scores[16];
    alignas(16) __shared__ float s_ph[256];

    if (tid == 0) {
        int64_t anc = anchor_tok_ptr[0];
        s_cur_pred = anc;
        out_block[0] = anc;
    }
    PDL_WAIT();
    __syncthreads();

    for (int s = 0; s < 7; ++s) {
        int64_t pid = s_cur_pred;
        if (tid < 256) {
            float p_val = __bfloat162float(pred_cb[(size_t)pid * 256 + tid]);
            float h_val;
            if (h_proj_part4 != nullptr) {
                const float* hp = h_proj_part4 + (size_t)s * 4 * 256 + tid;
                float sum = (hp[0 * 256] + hp[1 * 256]) + (hp[2 * 256] + hp[3 * 256]);
                h_val = __bfloat162float(__float2bfloat16(sum));
            } else {
                h_val = __bfloat162float(h_proj[s * 256 + tid]);
            }
            s_ph[tid] = p_val * h_val;
        }
        __syncthreads();

        // All 16 warps evaluate all 16 candidates in parallel (1 uint4 = 8 BF16s per lane -> 0 extra barriers!)
        int64_t cid = cand_ids[s * 16 + c];
        uint4 kv = reinterpret_cast<const uint4*>(succ_cb + (size_t)cid * 256)[lane];
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kv);
        float4 ph0 = reinterpret_cast<const float4*>(s_ph)[lane * 2 + 0];
        float4 ph1 = reinterpret_cast<const float4*>(s_ph)[lane * 2 + 1];
        float2 k0 = __bfloat1622float2(kp[0]), k1 = __bfloat1622float2(kp[1]);
        float2 k2 = __bfloat1622float2(kp[2]), k3 = __bfloat1622float2(kp[3]);
        float dot = fmaf(ph0.x, k0.x, fmaf(ph0.y, k0.y, fmaf(ph0.z, k1.x, fmaf(ph0.w, k1.y,
                    fmaf(ph1.x, k2.x, fmaf(ph1.y, k2.y, fmaf(ph1.z, k3.x, ph1.w * k3.y)))))));
        dot = warp_reduce_sum(dot);
        if (lane == 0) s_scores[c] = unary_logits[s * 16 + c] + dot;
        __syncthreads();

        if (tid == 0) {
            int best_c = 0;
            float best_sc = s_scores[0];
            #pragma unroll
            for (int k = 1; k < 16; ++k) {
                if (s_scores[k] > best_sc) { best_sc = s_scores[k]; best_c = k; }
            }
            int64_t chosen = cand_ids[s * 16 + best_c];
            out_block[1 + s] = chosen;
            s_cur_pred = chosen;
        }
        __syncthreads();
    }
    PDL_LAUNCH_DEPENDENTS();
}

} // namespace q4
