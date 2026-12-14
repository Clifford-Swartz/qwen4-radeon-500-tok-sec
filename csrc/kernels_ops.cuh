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
// 1. Embedding Lookup + 4-Stream Hyper-Connection Expansion
//    Grid: (B, 8), Block: (256)  -> copies 2048 BF16s to all 4 streams [B, 8192]
// ============================================================================
__global__ void k_embed_and_widen(
    const int64_t* __restrict__ token_ids,        // [B]
    const __nv_bfloat16* __restrict__ embed_w,    // [248320, 2048]
    __nv_bfloat16* __restrict__ hyper_out,        // [B, 8192]
    float* __restrict__ clear_down0 = nullptr,    // optional [8*256 = 2048] ping-pong clear!
    float* __restrict__ clear_inj0  = nullptr     // optional [8*4 = 32] ping-pong clear!
) {
    int b = blockIdx.x;
    int tid = blockIdx.y * blockDim.x + threadIdx.x; // 0..2047
    if (tid >= HIDDEN_SIZE) return;
    if (b == 0) {
        if (clear_down0 != nullptr) clear_down0[tid] = 0.0f;
        if (clear_inj0 != nullptr && tid < 32) clear_inj0[tid] = 0.0f;
    }
    int64_t tok = token_ids[b];
    __nv_bfloat16 v = embed_w[(size_t)tok * HIDDEN_SIZE + tid];
    __nv_bfloat16* dst = hyper_out + (size_t)b * HC_DIM;
    dst[0 * HIDDEN_SIZE + tid] = v;
    dst[1 * HIDDEN_SIZE + tid] = v;
    dst[2 * HIDDEN_SIZE + tid] = v;
    dst[3 * HIDDEN_SIZE + tid] = v;
}

// Plain embedding lookup for DFlash2 [B, 2048]
__global__ void k_embed_lookup(
    const int64_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ embed_w,
    __nv_bfloat16* __restrict__ out
) {
    int b = blockIdx.x;
    int tid = blockIdx.y * blockDim.x + threadIdx.x;
    if (tid >= HIDDEN_SIZE) return;
    int64_t tok = token_ids[b];
    out[(size_t)b * HIDDEN_SIZE + tid] = embed_w[(size_t)tok * HIDDEN_SIZE + tid];
}

// ============================================================================
// 2. Grouped Gemma-Style RMSNorm (1.0 + weight), group_size = 2048
//    Grid: (B, 4), Block: (256) -> 1 block per (b, stream)
// ============================================================================
__global__ void k_grouped_rmsnorm_2048(
    const __nv_bfloat16* __restrict__ x,      // [B, 8192]
    const __nv_bfloat16* __restrict__ weight, // [8192]
    __nv_bfloat16* __restrict__ out,          // [B, 8192]
    uint8_t* __restrict__ mxfp8_w = nullptr,  // optional inline MXFP8 [B, 8192]
    uint8_t* __restrict__ mxfp8_s = nullptr   // optional inline MXFP8 scales [B, 256]
) {
    int b = blockIdx.x;
    int s = blockIdx.y; // 0..3
    int tid = threadIdx.x; // 0..255 -> 8 elements each = 2048
    const __nv_bfloat16* xp = x + (size_t)b * HC_DIM + s * HIDDEN_SIZE;
    const __nv_bfloat16* wp = weight + s * HIDDEN_SIZE;
    __nv_bfloat16* op = out + (size_t)b * HC_DIM + s * HIDDEN_SIZE;

    uint4 xv = reinterpret_cast<const uint4*>(xp)[tid];
    uint4 wv = reinterpret_cast<const uint4*>(wp)[tid];
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);

    float xf[8], wf[8];
    float sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fx = __bfloat1622float2(x2[j]);
        float2 fw = __bfloat1622float2(w2[j]);
        xf[2*j] = fx.x; xf[2*j+1] = fx.y;
        wf[2*j] = fw.x; wf[2*j+1] = fw.y;
        sq = fmaf(fx.x, fx.x, fmaf(fx.y, fx.y, sq));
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
    float inv_rms = smem[0];

    uint4 ov;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
    float qf[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float y0 = xf[2*j]   * inv_rms * (1.0f + wf[2*j]);
        float y1 = xf[2*j+1] * inv_rms * (1.0f + wf[2*j+1]);
        o2[j] = __floats2bfloat162_rn(y0, y1);
        float2 qr = __bfloat1622float2(o2[j]);
        qf[2*j] = qr.x; qf[2*j+1] = qr.y;
    }
    reinterpret_cast<uint4*>(op)[tid] = ov;
    if (mxfp8_w != nullptr) {
        size_t base_e = (size_t)b * HC_DIM + s * HIDDEN_SIZE + tid * 8;
        subwarp4_store_mxfp8(qf, mxfp8_w, mxfp8_s, base_e, tid);
        PDL_LAUNCH_DEPENDENTS();
    }
}

// ============================================================================
// 3. Hyper-Connection Helpers:
//    (a) k_silu_div4_inplace: x = silu(x / 4) on [B, 256]
//    (b) k_hc_mix_finalize: mixed[b, d] = mean_s(sigmoid(up[b, s, d]) * normed[b, s, d])
//        and inj[b, s] = 2 * sigmoid(inj_raw[b, s] / 4)
//    (c) k_hc_combine_and_norm: FUSED hyper_out = hyper_in + block_out * inj
//        AND immediately computes next_normed = grouped_rmsnorm(hyper_out, next_w)!
// ============================================================================
__global__ void k_silu_div4_inplace(__nv_bfloat16* __restrict__ x, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float v = __bfloat162float(x[i]) * 0.25f;
        x[i] = __float2bfloat16(silu_f32(v));
    }
}

__global__ void k_hc_mix_finalize(
    const __nv_bfloat16* __restrict__ normed,  // [B, 8192]
    const __nv_bfloat16* __restrict__ up_out,  // [B, 8192]
    const __nv_bfloat16* __restrict__ inj_raw, // [B, 4] (nullptr if no combine)
    __nv_bfloat16* __restrict__ mixed_out,     // [B, 2048]
    float* __restrict__ inj_out                // [B, 4] (nullptr if no combine)
) {
    int b = blockIdx.x;
    int d = blockIdx.y * blockDim.x + threadIdx.x; // 0..2047
    if (d < HIDDEN_SIZE) {
        const __nv_bfloat16* np = normed + (size_t)b * HC_DIM;
        const __nv_bfloat16* up = up_out + (size_t)b * HC_DIM;
        float acc = 0.0f;
        #pragma unroll
        for (int s = 0; s < HC_COUNT; ++s) {
            float m = sigmoid_f32(__bfloat162float(up[s * HIDDEN_SIZE + d]));
            float n = __bfloat162float(np[s * HIDDEN_SIZE + d]);
            acc = fmaf(m, n, acc);
        }
        mixed_out[(size_t)b * HIDDEN_SIZE + d] = __float2bfloat16(acc * 0.25f);
    }
    if (blockIdx.y == 0 && threadIdx.x < HC_COUNT && inj_raw != nullptr && inj_out != nullptr) {
        float v = __bfloat162float(inj_raw[b * HC_COUNT + threadIdx.x]) * 0.25f;
        inj_out[b * HC_COUNT + threadIdx.x] = 2.0f * sigmoid_f32(v);
    }
}

// FUSED combine + next-stage grouped RMSNorm (saves a full [B, 8192] global round-trip!)
// Grid: (B, 4), Block: (256)
__global__ void k_hc_combine_and_norm(
    __nv_bfloat16* __restrict__ hyper_io,         // [B, 8192] updated in place
    const __nv_bfloat16* __restrict__ block_out,  // [B, 2048]
    const float* __restrict__ inj_w,              // [B, 4]
    const __nv_bfloat16* __restrict__ next_nw,    // [8192] (nullptr to skip norm)
    __nv_bfloat16* __restrict__ next_normed       // [B, 8192]
) {
    int b = blockIdx.x;
    int s = blockIdx.y; // 0..3
    int tid = threadIdx.x; // 0..255 (8 elems each)

    __nv_bfloat16* hp = hyper_io + (size_t)b * HC_DIM + s * HIDDEN_SIZE;
    const __nv_bfloat16* bp = block_out + (size_t)b * HIDDEN_SIZE;
    float iw = inj_w[b * HC_COUNT + s];

    uint4 hv = reinterpret_cast<const uint4*>(hp)[tid];
    uint4 bv = reinterpret_cast<const uint4*>(bp)[tid];
    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);

    float xf[8];
    float sq = 0.0f;
    uint4 out_h;
    __nv_bfloat162* oh2 = reinterpret_cast<__nv_bfloat162*>(&out_h);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fh = __bfloat1622float2(h2[j]);
        float2 fb = __bfloat1622float2(b2[j]);
        float y0 = fmaf(fb.x, iw, fh.x);
        float y1 = fmaf(fb.y, iw, fh.y);
        // Round to BF16 identically to separate residual add + norm!
        __nv_bfloat162 y2 = __floats2bfloat162_rn(y0, y1);
        oh2[j] = y2;
        float2 yr = __bfloat1622float2(y2);
        xf[2*j] = yr.x; xf[2*j+1] = yr.y;
        sq = fmaf(yr.x, yr.x, fmaf(yr.y, yr.y, sq));
    }
    reinterpret_cast<uint4*>(hp)[tid] = out_h;

    if (next_nw == nullptr || next_normed == nullptr) return;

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
    float inv_rms = smem[0];

    const __nv_bfloat16* wp = next_nw + s * HIDDEN_SIZE;
    uint4 wv = reinterpret_cast<const uint4*>(wp)[tid];
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    uint4 on;
    __nv_bfloat162* on2 = reinterpret_cast<__nv_bfloat162*>(&on);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fw = __bfloat1622float2(w2[j]);
        on2[j] = __floats2bfloat162_rn(
            xf[2*j]   * inv_rms * (1.0f + fw.x),
            xf[2*j+1] * inv_rms * (1.0f + fw.y)
        );
    }
    reinterpret_cast<uint4*>(next_normed + (size_t)b * HC_DIM + s * HIDDEN_SIZE)[tid] = on;
}

// Same fused combine + next-stage grouped RMSNorm, reading raw FP32 inj_f32 directly
// (applies 2*sigmoid(v*0.25f) on the fly -> eliminates k_hc_finalize_down_inj!)
__global__ void k_hc_combine_and_norm_injf32(
    __nv_bfloat16* __restrict__ hyper_io,         // [B, 8192] updated in place
    const __nv_bfloat16* __restrict__ block_out,  // [B, 2048]
    const float* __restrict__ inj_f32,            // [B, 4] raw FP32 dot product
    const __nv_bfloat16* __restrict__ next_nw,    // [8192] (nullptr to skip norm)
    __nv_bfloat16* __restrict__ next_normed       // [B, 8192]
) {
    int b = blockIdx.x;
    int s = blockIdx.y; // 0..3
    int tid = threadIdx.x; // 0..255 (8 elems each)

    __nv_bfloat16* hp = hyper_io + (size_t)b * HC_DIM + s * HIDDEN_SIZE;
    const __nv_bfloat16* bp = block_out + (size_t)b * HIDDEN_SIZE;
    float iw = 2.0f * sigmoid_f32(inj_f32[b * HC_COUNT + s] * 0.25f);

    uint4 hv = reinterpret_cast<const uint4*>(hp)[tid];
    uint4 bv = reinterpret_cast<const uint4*>(bp)[tid];
    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);

    float xf[8];
    float sq = 0.0f;
    uint4 out_h;
    __nv_bfloat162* oh2 = reinterpret_cast<__nv_bfloat162*>(&out_h);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fh = __bfloat1622float2(h2[j]);
        float2 fb = __bfloat1622float2(b2[j]);
        float y0 = fmaf(fb.x, iw, fh.x);
        float y1 = fmaf(fb.y, iw, fh.y);
        __nv_bfloat162 y2 = __floats2bfloat162_rn(y0, y1);
        oh2[j] = y2;
        float2 yf = __bfloat1622float2(y2);
        xf[j*2] = yf.x; xf[j*2 + 1] = yf.y;
        sq = fmaf(yf.x, yf.x, fmaf(yf.y, yf.y, sq));
    }
    reinterpret_cast<uint4*>(hp)[tid] = out_h;
    if (next_nw == nullptr) return;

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
    float inv_rms = smem[0];

    const uint4 wv = reinterpret_cast<const uint4*>(next_nw + s * HIDDEN_SIZE)[tid];
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    uint4 on;
    __nv_bfloat162* on2 = reinterpret_cast<__nv_bfloat162*>(&on);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fw = __bfloat1622float2(w2[j]);
        on2[j] = __floats2bfloat162_rn(
            xf[2*j]   * inv_rms * (1.0f + fw.x),
            xf[2*j+1] * inv_rms * (1.0f + fw.y)
        );
    }
    reinterpret_cast<uint4*>(next_normed + (size_t)b * HC_DIM + s * HIDDEN_SIZE)[tid] = on;
    PDL_LAUNCH_DEPENDENTS();
}

// Wave 15: ZERO-ATOMIC Deterministic HC Combine (reduces 8-split out_part + 32-split inj_part!)
//          + Next-Stage Grouped RMSNorm + Inline MXFP8 Quantization of next_normed!
// Eliminates ALL 40x k_f32_to_bf16_zero on gdn.out/attn.o AND all HC W_inj atomics!
// Grid: (B, 4), Block: (256)
__global__ void k_hc_combine_part_and_norm(
    __nv_bfloat16* __restrict__ hyper_io,         // [B, 8192] updated in place
    const float* __restrict__ out_part8,          // [B, 2048, 8] FP32 from 8-split gdn.out/attn.o (nullable -> uses block_out)
    const __nv_bfloat16* __restrict__ block_out,  // [B, 2048] fallback if out_part8 == nullptr
    const float* __restrict__ inj_part32,         // [B, 4, 32] FP32 deterministic W_inj splits (nullable -> uses inj_ready!)
    const __nv_bfloat16* __restrict__ next_nw,    // [8192] (nullptr to skip norm)
    __nv_bfloat16* __restrict__ next_normed,      // [B, 8192]
    uint8_t* __restrict__ next_mxfp8_w = nullptr, // optional inline MXFP8 [B, 8192]
    uint8_t* __restrict__ next_mxfp8_s = nullptr, // optional inline MXFP8 scales [B, 256]
    const float* __restrict__ inj_ready = nullptr // optional pre-computed [B, 4] = 2*sigmoid(sum*0.25)
) {
    int b   = blockIdx.x;
    int s   = blockIdx.y; // 0..3
    int tid = threadIdx.x; // 0..255 (8 dims: tid*8 .. tid*8+7)

    __shared__ float s_iw;
    __shared__ float smem[8];
    float iw;
    if (inj_ready != nullptr) {
        iw = inj_ready[b * HC_COUNT + s];
    } else {
        if (tid < 32) {
            float iv = inj_part32[((size_t)b * HC_COUNT + s) * 32 + tid];
            iv = warp_reduce_sum(iv);
            if (tid == 0) s_iw = 2.0f * sigmoid_f32(iv * 0.25f);
        }
        __syncthreads();
        iw = s_iw;
    }

    __nv_bfloat16* hp = hyper_io + (size_t)b * HC_DIM + s * HIDDEN_SIZE;
    uint4 hv = reinterpret_cast<const uint4*>(hp)[tid];
    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);

    PDL_WAIT();
    float bf[8];
    if (out_part8 != nullptr) {
        // Wave 17: 100% coalesced [B, 4, 2048] layout -> 2x float4 LDG.128 per split!
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float4* op = reinterpret_cast<const float4*>(out_part8 + ((size_t)b * 4 + p) * HIDDEN_SIZE);
            float4 a = op[tid * 2 + 0];
            float4 c = op[tid * 2 + 1];
            acc[0] += a.x; acc[1] += a.y; acc[2] += a.z; acc[3] += a.w;
            acc[4] += c.x; acc[5] += c.y; acc[6] += c.z; acc[7] += c.w;
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            bf[j] = __bfloat162float(__float2bfloat16(acc[j]));
        }
    } else {
        uint4 bv = reinterpret_cast<const uint4*>(block_out + (size_t)b * HIDDEN_SIZE)[tid];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fb = __bfloat1622float2(b2[j]);
            bf[2*j] = fb.x; bf[2*j+1] = fb.y;
        }
    }

    float xf[8];
    float sq = 0.0f;
    uint4 out_h;
    __nv_bfloat162* oh2 = reinterpret_cast<__nv_bfloat162*>(&out_h);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fh = __bfloat1622float2(h2[j]);
        __nv_bfloat162 y2 = __floats2bfloat162_rn(fmaf(bf[2*j], iw, fh.x), fmaf(bf[2*j+1], iw, fh.y));
        oh2[j] = y2;
        float2 yf = __bfloat1622float2(y2);
        xf[2*j] = yf.x; xf[2*j+1] = yf.y;
        sq = fmaf(yf.x, yf.x, fmaf(yf.y, yf.y, sq));
    }
    reinterpret_cast<uint4*>(hp)[tid] = out_h;
    if (next_nw == nullptr) return;

    sq = warp_reduce_sum(sq);
    if ((tid & 31) == 0) smem[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? smem[tid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (tid == 0) smem[0] = rsqrtf(v * (1.0f / HIDDEN_SIZE) + RMS_NORM_EPS);
    }
    __syncthreads();
    float inv_rms = smem[0];

    const uint4 wv = reinterpret_cast<const uint4*>(next_nw + s * HIDDEN_SIZE)[tid];
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    uint4 on;
    __nv_bfloat162* on2 = reinterpret_cast<__nv_bfloat162*>(&on);
    float qf[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fw = __bfloat1622float2(w2[j]);
        on2[j] = __floats2bfloat162_rn(
            xf[2*j]   * inv_rms * (1.0f + fw.x),
            xf[2*j+1] * inv_rms * (1.0f + fw.y)
        );
        float2 qr = __bfloat1622float2(on2[j]);
        qf[2*j] = qr.x; qf[2*j+1] = qr.y;
    }
    reinterpret_cast<uint4*>(next_normed + (size_t)b * HC_DIM + s * HIDDEN_SIZE)[tid] = on;
    if (next_mxfp8_w != nullptr) {
        size_t base_e = (size_t)b * HC_DIM + s * HIDDEN_SIZE + tid * 8;
        subwarp4_store_mxfp8(qf, next_mxfp8_w, next_mxfp8_s, base_e, tid);
    }
    PDL_LAUNCH_DEPENDENTS();
}

// Wave 15: ZERO-ATOMIC Deterministic MoE [B, 8, 2048] Reduce + Shared Merge + 32-split W_inj
//          + Next-Layer Grouped RMSNorm + Inline MXFP8 Quantization!
// Used identically for BOTH B=1 and B=8 -> 100.000% bit-exact parity!
// Grid: (B, 4), Block: (256)
__global__ void k_hc_combine_moe_part_sh_and_norm(
    __nv_bfloat16* __restrict__ hyper_io,         // [B, 8192]
    const float* __restrict__ moe_part8,          // [B, 8, 2048] FP32 (deterministic rank order 0..7!)
    const __nv_bfloat16* __restrict__ sh_out,     // [B, 2048]
    const float* __restrict__ inj_part32,         // [B, 4, 32] FP32 (nullable -> uses inj_ready!)
    const __nv_bfloat16* __restrict__ next_nw,    // [8192] (nullptr to skip norm)
    __nv_bfloat16* __restrict__ next_normed,      // [B, 8192]
    uint8_t* __restrict__ next_mxfp8_w = nullptr,
    uint8_t* __restrict__ next_mxfp8_s = nullptr,
    const float* __restrict__ inj_ready = nullptr
) {
    int b   = blockIdx.x;
    int s   = blockIdx.y; // 0..3
    int tid = threadIdx.x; // 0..255 (8 elems each)

    __shared__ float s_iw;
    __shared__ float smem[8];
    float iw;
    if (inj_ready != nullptr) {
        iw = inj_ready[b * HC_COUNT + s];
    } else {
        if (tid < 32) {
            float iv = inj_part32[((size_t)b * HC_COUNT + s) * 32 + tid];
            iv = warp_reduce_sum(iv);
            if (tid == 0) s_iw = 2.0f * sigmoid_f32(iv * 0.25f);
        }
        __syncthreads();
        iw = s_iw;
    }

    __nv_bfloat16* hp = hyper_io + (size_t)b * HC_DIM + s * HIDDEN_SIZE;
    const __nv_bfloat16* sp = sh_out + (size_t)b * HIDDEN_SIZE;
    uint4 hv = reinterpret_cast<const uint4*>(hp)[tid];
    PDL_WAIT();
    uint4 sv = reinterpret_cast<const uint4*>(sp)[tid];
    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);
    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sv);

    // Deterministic sum across k=0..7 top-k slots of moe_part8[b, k, tid*8..+7] (100% L2 hit!)
    float mf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int k = 0; k < TOP_K; ++k) {
        const float4* mp = reinterpret_cast<const float4*>(moe_part8 + ((size_t)b * TOP_K + k) * HIDDEN_SIZE);
        float4 m0 = mp[tid * 2 + 0];
        float4 m1 = mp[tid * 2 + 1];
        mf[0] += m0.x; mf[1] += m0.y; mf[2] += m0.z; mf[3] += m0.w;
        mf[4] += m1.x; mf[5] += m1.y; mf[6] += m1.z; mf[7] += m1.w;
    }

    float xf[8];
    float sq = 0.0f;
    uint4 out_h;
    __nv_bfloat162* oh2 = reinterpret_cast<__nv_bfloat162*>(&out_h);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fh = __bfloat1622float2(h2[j]);
        float2 fs = __bfloat1622float2(s2[j]);
        __nv_bfloat162 b2 = __floats2bfloat162_rn(mf[2*j] + fs.x, mf[2*j+1] + fs.y);
        float2 fb = __bfloat1622float2(b2);
        __nv_bfloat162 y2 = __floats2bfloat162_rn(fmaf(fb.x, iw, fh.x), fmaf(fb.y, iw, fh.y));
        oh2[j] = y2;
        float2 yf = __bfloat1622float2(y2);
        xf[2*j] = yf.x; xf[2*j+1] = yf.y;
        sq = fmaf(yf.x, yf.x, fmaf(yf.y, yf.y, sq));
    }
    reinterpret_cast<uint4*>(hp)[tid] = out_h;
    if (next_nw == nullptr) return;

    sq = warp_reduce_sum(sq);
    if ((tid & 31) == 0) smem[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? smem[tid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (tid == 0) smem[0] = rsqrtf(v * (1.0f / HIDDEN_SIZE) + RMS_NORM_EPS);
    }
    __syncthreads();
    float inv_rms = smem[0];

    const uint4 wv = reinterpret_cast<const uint4*>(next_nw + s * HIDDEN_SIZE)[tid];
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    uint4 on;
    __nv_bfloat162* on2 = reinterpret_cast<__nv_bfloat162*>(&on);
    float qf[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fw = __bfloat1622float2(w2[j]);
        on2[j] = __floats2bfloat162_rn(
            xf[2*j]   * inv_rms * (1.0f + fw.x),
            xf[2*j+1] * inv_rms * (1.0f + fw.y)
        );
        float2 qr = __bfloat1622float2(on2[j]);
        qf[2*j] = qr.x; qf[2*j+1] = qr.y;
    }
    reinterpret_cast<uint4*>(next_normed + (size_t)b * HC_DIM + s * HIDDEN_SIZE)[tid] = on;
    if (next_mxfp8_w != nullptr) {
        size_t base_e = (size_t)b * HC_DIM + s * HIDDEN_SIZE + tid * 8;
        subwarp4_store_mxfp8(qf, next_mxfp8_w, next_mxfp8_s, base_e, tid);
    }
    PDL_LAUNCH_DEPENDENTS();
}

// FUSED MoE + Shared Merge + HC Combine + Next-Layer Grouped RMSNorm!
// Enables Shared Expert to run 100% CONCURRENTLY with MoE on stream_aux inside CUDA Graph!
__global__ void k_hc_combine_moe_sh_and_norm(
    __nv_bfloat16* __restrict__ hyper_io,         // [B, 8192] updated in place
    const float* __restrict__ moe_out_f32,        // [B, 2048]
    const __nv_bfloat16* __restrict__ sh_out,     // [B, 2048]
    const float* __restrict__ inj_f32,            // [B, 4] raw FP32 dot product
    const __nv_bfloat16* __restrict__ next_nw,    // [8192] (nullptr to skip norm)
    __nv_bfloat16* __restrict__ next_normed       // [B, 8192]
) {
    int b = blockIdx.x;
    int s = blockIdx.y; // 0..3
    int tid = threadIdx.x; // 0..255 (8 elems each)

    __nv_bfloat16* hp = hyper_io + (size_t)b * HC_DIM + s * HIDDEN_SIZE;
    const float* mp = moe_out_f32 + (size_t)b * HIDDEN_SIZE;
    const __nv_bfloat16* sp = sh_out + (size_t)b * HIDDEN_SIZE;
    float iw = 2.0f * sigmoid_f32(inj_f32[b * HC_COUNT + s] * 0.25f);

    uint4 hv = reinterpret_cast<const uint4*>(hp)[tid];
    uint4 sv = reinterpret_cast<const uint4*>(sp)[tid];
    float4 m0 = reinterpret_cast<const float4*>(mp)[tid * 2];
    float4 m1 = reinterpret_cast<const float4*>(mp)[tid * 2 + 1];
    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);
    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
    const float mf[8] = {m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w};

    float xf[8];
    float sq = 0.0f;
    uint4 out_h;
    __nv_bfloat162* oh2 = reinterpret_cast<__nv_bfloat162*>(&out_h);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fh = __bfloat1622float2(h2[j]);
        float2 fs = __bfloat1622float2(s2[j]);
        // Match exact BF16 cast of (moe_out_f32 + sh_out) before HC injection
        __nv_bfloat162 b2 = __floats2bfloat162_rn(mf[j*2] + fs.x, mf[j*2 + 1] + fs.y);
        float2 fb = __bfloat1622float2(b2);
        float y0 = fmaf(fb.x, iw, fh.x);
        float y1 = fmaf(fb.y, iw, fh.y);
        __nv_bfloat162 y2 = __floats2bfloat162_rn(y0, y1);
        oh2[j] = y2;
        float2 yf = __bfloat1622float2(y2);
        xf[j*2] = yf.x; xf[j*2 + 1] = yf.y;
        sq = fmaf(yf.x, yf.x, fmaf(yf.y, yf.y, sq));
    }
    reinterpret_cast<uint4*>(hp)[tid] = out_h;
    if (next_nw == nullptr) return;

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
    float inv_rms = smem[0];

    const uint4 wv = reinterpret_cast<const uint4*>(next_nw + s * HIDDEN_SIZE)[tid];
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    uint4 on;
    __nv_bfloat162* on2 = reinterpret_cast<__nv_bfloat162*>(&on);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fw = __bfloat1622float2(w2[j]);
        on2[j] = __floats2bfloat162_rn(
            xf[2*j]   * inv_rms * (1.0f + fw.x),
            xf[2*j+1] * inv_rms * (1.0f + fw.y)
        );
    }
    reinterpret_cast<uint4*>(next_normed + (size_t)b * HC_DIM + s * HIDDEN_SIZE)[tid] = on;
    PDL_LAUNCH_DEPENDENTS();
}


// ============================================================================
// 4. ZERO-COPY GPU-DIRECT PCIe UVA PLE N-gram Hash & Gather!
//    Runs INSIDE the single unbroken CUDA Graph with ZERO CPU sync!
//    Grid: (B, 16), Block: (128) -> 1 block per (token b, ngram head h=0..15)
//    Reads 128 bytes of FP8 directly from cudaHostAllocMapped host RAM over PCIe!
// ============================================================================
__global__ void k_ple_uva_hash_and_gather(
    const int64_t* __restrict__ token_ids,         // [B] current tokens
    const int64_t* __restrict__ prev_ctx,          // [2] previous 2 tokens (t_{-2}, t_{-1})
    const int64_t* __restrict__ multipliers,       // [3] layer_multipliers
    const int64_t* __restrict__ offsets,           // [16] ngram_heads_offsets
    const int64_t* __restrict__ vocab_sizes,       // [16] ngram_heads_vocab_sizes
    const uint8_t* __restrict__ host_ple_table,    // [160003584, 128] F8_E4M3 in mapped pinned RAM!
    float weight_scale,
    __nv_bfloat16* __restrict__ ple_embed_out,     // [B, 2048]
    int B,
    uint8_t* __restrict__ ple_mxfp8_w = nullptr,   // optional inline MXFP8 [B, 2048]!
    uint8_t* __restrict__ ple_mxfp8_s = nullptr    // optional inline MXFP8 [B, 64]
) {
    int b = blockIdx.x;
    int h = blockIdx.y; // 0..15 (0..7 = bigram, 8..15 = trigram)
    int d = threadIdx.x; // 0..127

    // Build [t_{-2}, t_{-1}, token_ids[0..B-1]] with EOS boundary reset identically to HF!
    int64_t t0 = token_ids[b];
    int64_t t1 = (b >= 1) ? token_ids[b - 1] : prev_ctx[1];
    int64_t t2 = (b >= 2) ? token_ids[b - 2] : ((b == 1) ? prev_ctx[1] : prev_ctx[0]);
    if (b == 1) t2 = prev_ctx[1];
    else if (b == 0) t2 = prev_ctx[0];

    if (t1 == PLE_EOS_TOKEN_ID) {
        t2 = PLE_EOS_TOKEN_ID;
    }

    int64_t m0 = multipliers[0];
    int64_t m1 = multipliers[1];
    int64_t m2 = multipliers[2];

    int64_t mixed = (t0 * m0) ^ (t1 * m1);
    if (h >= 8) {
        mixed = mixed ^ (t2 * m2);
    }
    int64_t vs = vocab_sizes[h];
    int64_t rem = mixed % vs;
    if (rem < 0) rem += vs;
    int64_t row = rem + offsets[h];

    // Direct zero-copy PCIe UVA read (128 bytes coalesced across 128 threads = 1 cacheline x 2!)
    uint8_t fp8_bits = host_ple_table[(size_t)row * PLE_HEAD_DIM + d];
    float val = fp8_e4m3_to_f32(fp8_bits) * weight_scale;
    __nv_bfloat16 bf = __float2bfloat16(val);
    size_t idx = (size_t)b * PLE_EMBED_DIM + h * PLE_HEAD_DIM + d;
    ple_embed_out[idx] = bf;
    if (ple_mxfp8_w != nullptr) {
        warp_store_mxfp8(__bfloat162float(bf), ple_mxfp8_w, ple_mxfp8_s, idx, idx >> 5, d & 31);
        PDL_LAUNCH_DEPENDENTS();
    }
}

// PLE gate + norm_conv + dilated causal conv1d (k=4, d=3, state_len=9) + residual add
// Step A: k_ple_gate_streams -> Grid: (B, 4), Block: (256)
__global__ void k_ple_gate_streams(
    const __nv_bfloat16* __restrict__ key_normed,   // [B, 8192]
    const __nv_bfloat16* __restrict__ query_normed, // [B, 8192]
    const __nv_bfloat16* __restrict__ value,        // [B, 2048]
    const __nv_bfloat16* __restrict__ norm_conv_w,  // [8192]
    __nv_bfloat16* __restrict__ gated_val,          // [B, 8192]
    __nv_bfloat16* __restrict__ gated_val_normed    // [B, 8192]
) {
    int b = blockIdx.x;
    int s = blockIdx.y; // 0..3
    int tid = threadIdx.x; // 0..255 (8 elems each)

    const __nv_bfloat16* kp = key_normed   + (size_t)b * HC_DIM + s * HIDDEN_SIZE;
    const __nv_bfloat16* qp = query_normed + (size_t)b * HC_DIM + s * HIDDEN_SIZE;
    const __nv_bfloat16* vp = value        + (size_t)b * HIDDEN_SIZE;
    const __nv_bfloat16* wp = norm_conv_w  + s * HIDDEN_SIZE;

    uint4 kv = reinterpret_cast<const uint4*>(kp)[tid];
    uint4 qv = reinterpret_cast<const uint4*>(qp)[tid];
    uint4 vv = reinterpret_cast<const uint4*>(vp)[tid];
    const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
    const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
    const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv);

    float dot = 0.0f;
    float vf[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fk = __bfloat1622float2(k2[j]);
        float2 fq = __bfloat1622float2(q2[j]);
        float2 fv = __bfloat1622float2(v2[j]);
        vf[2*j] = fv.x; vf[2*j+1] = fv.y;
        dot = fmaf(fk.x, fq.x, fmaf(fk.y, fq.y, dot));
    }
    dot = warp_reduce_sum(dot);
    __shared__ float smem[8];
    if ((tid & 31) == 0) smem[tid >> 5] = dot;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? smem[tid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (tid == 0) {
            float g = v * (1.0f / sqrtf((float)HIDDEN_SIZE));
            float sg = (g >= 0.0f ? 1.0f : -1.0f) * sqrtf(fmaxf(fabsf(g), 1e-6f));
            smem[0] = sigmoid_f32(sg);
        }
    }
    __syncthreads();
    float gate_s = smem[0];

    // gated_val = gate_s * value; also compute RMS of gated_val for norm_conv!
    uint4 gv_out;
    __nv_bfloat162* gv2 = reinterpret_cast<__nv_bfloat162*>(&gv_out);
    float gf[8];
    float sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        __nv_bfloat162 y2 = __floats2bfloat162_rn(vf[2*j] * gate_s, vf[2*j+1] * gate_s);
        gv2[j] = y2;
        float2 yr = __bfloat1622float2(y2);
        gf[2*j] = yr.x; gf[2*j+1] = yr.y;
        sq = fmaf(yr.x, yr.x, fmaf(yr.y, yr.y, sq));
    }
    reinterpret_cast<uint4*>(gated_val + (size_t)b * HC_DIM + s * HIDDEN_SIZE)[tid] = gv_out;

    sq = warp_reduce_sum(sq);
    if ((tid & 31) == 0) smem[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? smem[tid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (tid == 0) smem[0] = rsqrtf(v * (1.0f / HIDDEN_SIZE) + RMS_NORM_EPS);
    }
    __syncthreads();
    float inv_rms = smem[0];

    uint4 wv = reinterpret_cast<const uint4*>(wp)[tid];
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    uint4 gn_out;
    __nv_bfloat162* gn2 = reinterpret_cast<__nv_bfloat162*>(&gn_out);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fw = __bfloat1622float2(w2[j]);
        gn2[j] = __floats2bfloat162_rn(
            gf[2*j]   * inv_rms * (1.0f + fw.x),
            gf[2*j+1] * inv_rms * (1.0f + fw.y)
        );
    }
    reinterpret_cast<uint4*>(gated_val_normed + (size_t)b * HC_DIM + s * HIDDEN_SIZE)[tid] = gn_out;
}

// Step B: PLE dilated causal conv1d (k=4, d=3, state_len=9) + SiLU + add gated_val to hyper_states!
// Grid: (8192 / 256 = 32), Block: (256)
__global__ void k_ple_dilated_conv_add(
    __nv_bfloat16* __restrict__ hyper_io,           // [B, 8192] updated in place
    const __nv_bfloat16* __restrict__ gated_val,    // [B, 8192]
    const __nv_bfloat16* __restrict__ gv_normed,    // [B, 8192]
    const __nv_bfloat16* __restrict__ conv_w,       // [8192, 4]
    __nv_bfloat16* __restrict__ conv_state,         // [9, 8192] (old state t-9..t-1)
    __nv_bfloat16* __restrict__ conv_state_out,     // [9, 8192] (updated state, can alias conv_state if B==commit)
    int B, int commit_n
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x; // 0..8191
    if (c >= HC_DIM) return;

    float w0 = __bfloat162float(conv_w[c * 4 + 0]);
    float w1 = __bfloat162float(conv_w[c * 4 + 1]);
    float w2 = __bfloat162float(conv_w[c * 4 + 2]);
    float w3 = __bfloat162float(conv_w[c * 4 + 3]);

    // Load 9-slot history + up to 16 new values into registers!
    float buf[9 + 16];
    #pragma unroll
    for (int i = 0; i < 9; ++i) buf[i] = __bfloat162float(conv_state[(size_t)i * HC_DIM + c]);
    for (int b = 0; b < B; ++b) buf[9 + b] = __bfloat162float(gv_normed[(size_t)b * HC_DIM + c]);

    // Dilated causal conv: taps at idx-9, idx-6, idx-3, idx (weight 0..3)
    if (hyper_io != nullptr) {
        for (int b = 0; b < B; ++b) {
            int idx = 9 + b;
            float acc = w0 * buf[idx - 9] + w1 * buf[idx - 6] + w2 * buf[idx - 3] + w3 * buf[idx];
            float conv_out = silu_f32(acc);
            float gv = __bfloat162float(gated_val[(size_t)b * HC_DIM + c]);
            float h  = __bfloat162float(hyper_io[(size_t)b * HC_DIM + c]);
            hyper_io[(size_t)b * HC_DIM + c] = __float2bfloat16(h + gv + conv_out);
        }
    }

    // Write back committed state (last 9 elements up to 9 + commit_n)
    if (commit_n > 0 && conv_state_out != nullptr) {
        for (int i = 0; i < 9; ++i) {
            conv_state_out[(size_t)i * HC_DIM + c] = __float2bfloat16(buf[commit_n + i]);
        }
    }
}

// ============================================================================
// 5. Gated DeltaNet Causal Conv1d (k=4, d=1, SiLU) on [B, 8192]
//    Note: qkvz buffer has layout [B, 12288] where first 8192 cols are mixed_qkv!
//    Grid: (8192 / 256 = 32), Block: (256)
// ============================================================================
__global__ void k_gdn_conv1d_silu(
    __nv_bfloat16* __restrict__ qkvz,         // [B, 12288] (first 8192 written with post-conv!)
    const __nv_bfloat16* __restrict__ conv_w, // [8192, 4]
    __nv_bfloat16* __restrict__ conv_state,   // [3, 8192]
    __nv_bfloat16* __restrict__ conv_state_out, // [3, 8192]
    __nv_bfloat16* __restrict__ preconv_save, // optional [B, 8192] saved pre-conv input for exact rollback
    int B, int commit_n,
    __nv_bfloat16* __restrict__ conv_state_bk = nullptr, // optional [3, 8192]
    const float* __restrict__ qkvz_part2 = nullptr       // optional [B, 12288, 2] FP32 from 2-split gdn.qkvz!
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= GDN_CONV_DIM) return;

    float w0 = __bfloat162float(conv_w[c * 4 + 0]);
    float w1 = __bfloat162float(conv_w[c * 4 + 1]);
    float w2 = __bfloat162float(conv_w[c * 4 + 2]);
    float w3 = __bfloat162float(conv_w[c * 4 + 3]);

    __nv_bfloat16 cs0 = conv_state[0 * GDN_CONV_DIM + c];
    __nv_bfloat16 cs1 = conv_state[1 * GDN_CONV_DIM + c];
    __nv_bfloat16 cs2 = conv_state[2 * GDN_CONV_DIM + c];
    if (conv_state_bk != nullptr) {
        conv_state_bk[0 * GDN_CONV_DIM + c] = cs0;
        conv_state_bk[1 * GDN_CONV_DIM + c] = cs1;
        conv_state_bk[2 * GDN_CONV_DIM + c] = cs2;
    }

    float buf[3 + 16];
    buf[0] = __bfloat162float(cs0);
    buf[1] = __bfloat162float(cs1);
    buf[2] = __bfloat162float(cs2);
    PDL_WAIT();
    for (int b = 0; b < B; ++b) {
        __nv_bfloat16 raw;
        if (qkvz_part2 != nullptr) {
            float2 p2 = *reinterpret_cast<const float2*>(qkvz_part2 + ((size_t)b * 12288 + c) * 2);
            raw = __float2bfloat16(p2.x + p2.y);
        } else {
            raw = qkvz[(size_t)b * 12288 + c];
        }
        if (preconv_save != nullptr) preconv_save[(size_t)b * GDN_CONV_DIM + c] = raw;
        buf[3 + b] = __bfloat162float(raw);
    }
    for (int b = 0; b < B; ++b) {
        int idx = 3 + b;
        float acc = w0 * buf[idx - 3] + w1 * buf[idx - 2] + w2 * buf[idx - 1] + w3 * buf[idx];
        qkvz[(size_t)b * 12288 + c] = __float2bfloat16(silu_f32(acc));
    }
    if (commit_n > 0 && conv_state_out != nullptr) {
        conv_state_out[0 * GDN_CONV_DIM + c] = __float2bfloat16(buf[commit_n + 0]);
        conv_state_out[1 * GDN_CONV_DIM + c] = __float2bfloat16(buf[commit_n + 1]);
        conv_state_out[2 * GDN_CONV_DIM + c] = __float2bfloat16(buf[commit_n + 2]);
    }
    PDL_LAUNCH_DEPENDENTS();
}

// Exact GDN conv_state rollback helper: takes [conv_bk (3), preconv_save (acc_len)] -> last 3 into conv_state
__global__ void k_gdn_conv_state_commit(
    const __nv_bfloat16* __restrict__ conv_bk,      // [3, 8192]
    const __nv_bfloat16* __restrict__ preconv_save, // [B, 8192]
    __nv_bfloat16* __restrict__ conv_state_out,     // [3, 8192]
    int acc_len
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= GDN_CONV_DIM) return;
    __nv_bfloat16 h[3 + 8];
    h[0] = conv_bk[0 * GDN_CONV_DIM + c];
    h[1] = conv_bk[1 * GDN_CONV_DIM + c];
    h[2] = conv_bk[2 * GDN_CONV_DIM + c];
    for (int b = 0; b < acc_len; ++b) h[3 + b] = preconv_save[(size_t)b * GDN_CONV_DIM + c];
    conv_state_out[0 * GDN_CONV_DIM + c] = h[acc_len + 0];
    conv_state_out[1 * GDN_CONV_DIM + c] = h[acc_len + 1];
    conv_state_out[2 * GDN_CONV_DIM + c] = h[acc_len + 2];
}

// Wave 17: Batched 1-Kernel GDN conv_state commit for ALL 30 GDN layers at once (-55 us on commit+rb!)
// Grid: dim3(GDN_CONV_DIM / 256 = 32, 30), Block: (256)
__global__ void k_gdn_conv_state_commit_all30(
    __nv_bfloat16* const* __restrict__ conv_states,   // [30] -> [3, 8192]
    __nv_bfloat16* const* __restrict__ preconv_saves, // [30] -> [MAX_B, 8192]
    int acc_len
) {
    int c  = blockIdx.x * blockDim.x + threadIdx.x;
    int gi = blockIdx.y;
    if (c >= GDN_CONV_DIM) return;
    __nv_bfloat16* cs = conv_states[gi];
    const __nv_bfloat16* ps = preconv_saves[gi];
    __nv_bfloat16 h[3 + 8];
    h[0] = cs[0 * GDN_CONV_DIM + c];
    h[1] = cs[1 * GDN_CONV_DIM + c];
    h[2] = cs[2 * GDN_CONV_DIM + c];
    for (int b = 0; b < acc_len; ++b) h[3 + b] = ps[(size_t)b * GDN_CONV_DIM + c];
    cs[0 * GDN_CONV_DIM + c] = h[acc_len + 0];
    cs[1 * GDN_CONV_DIM + c] = h[acc_len + 1];
    cs[2 * GDN_CONV_DIM + c] = h[acc_len + 2];
}

// ============================================================================
// 6. HIGH-SPEED FUSED GATED DELTANET RECURRENT KERNEL (B = 1..16)
//    Grid: (32 V-heads, 4 V-tiles of 32 cols = 128 blocks -> saturates ALL SMs!)
//    Block: (128 threads -> 1 thread per k_dim 0..127!)
//    Each thread holds S[k, v0..v31] = 32 FP32 registers!
//    Loads S ONCE from GDDR7, runs ALL B steps in registers (with L2-norm + decay
//    + delta rule + state update), fuses RMSNormGated(sigmoid(z)) on exit!
//    Note: For speculative rollback, caller passes state_in and state_out (or commits
//    only step `commit_n - 1` cleanly via a single register snapshot!).
// ============================================================================
__global__ void k_fused_gdn_recurrent(
    const __nv_bfloat16* __restrict__ qkvz,      // [B, 12288]: Q[0..2047], K[2048..4095], V[4096..8191], Z[8192..12287]
    const __nv_bfloat16* __restrict__ ba,        // [B, 64]: b[0..31], a[32..63]
    const float* __restrict__ neg_A,             // [32] (-exp(A_log))
    const float* __restrict__ dt_bias,           // [32]
    float* __restrict__ state,                   // [32, 128, 128] FP32 [h, k, v]
    float* __restrict__ state_backup,            // optional [32, 128, 128] snapshot before verify (if non-null)
    __nv_bfloat16* __restrict__ core_out,        // [B, 4096]
    int B
) {
    const int vh     = blockIdx.x;       // 0..31
    const int vtile  = blockIdx.y;       // 0..3 -> covers v = vtile*32 .. vtile*32+31
    const int kh     = vh >> 1;          // GVA 2:1 repeat_interleave: kh = vh / 2 (0..15)
    const int k_idx  = threadIdx.x;      // 0..127
    const int v_base = vtile * 32;

    // Load S[vh, k_idx, v_base..v_base+31] into 32 FP32 registers!
    float* s_ptr = state + ((size_t)vh * 128 + k_idx) * 128 + v_base;
    float S[32];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float4 f4 = reinterpret_cast<const float4*>(s_ptr)[j];
        S[j*4 + 0] = f4.x; S[j*4 + 1] = f4.y; S[j*4 + 2] = f4.z; S[j*4 + 3] = f4.w;
    }

    if (state_backup != nullptr) {
        float* bk_ptr = state_backup + ((size_t)vh * 128 + k_idx) * 128 + v_base;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float4 f4 = make_float4(S[j*4+0], S[j*4+1], S[j*4+2], S[j*4+3]);
            reinterpret_cast<float4*>(bk_ptr)[j] = f4;
        }
    }

    const float nA  = neg_A[vh];
    const float dtb = dt_bias[vh];
    constexpr float Q_SCALE = 0.08838834764831845f; // 1 / sqrt(128)

    __shared__ float smem_v[32];
    __shared__ float smem_red[4][32]; // 4 warps x 32 v-cols for fast block reduction!
    __shared__ float smem_norm[4];

    for (int b = 0; b < B; ++b) {
        const __nv_bfloat16* row = qkvz + (size_t)b * 12288;
        float qv = __bfloat162float(row[kh * 128 + k_idx]);
        float kv = __bfloat162float(row[2048 + kh * 128 + k_idx]);

        // L2-norm(q) and L2-norm(k) across 128 threads (4 warps)
        float qsq = warp_reduce_sum(qv * qv);
        float ksq = warp_reduce_sum(kv * kv);
        if ((k_idx & 31) == 0) {
            smem_norm[k_idx >> 5] = qsq;
            smem_red[0][k_idx >> 5] = ksq;
        }
        __syncthreads();
        if (k_idx == 0) {
            float qs = smem_norm[0] + smem_norm[1] + smem_norm[2] + smem_norm[3];
            float ks = smem_red[0][0] + smem_red[0][1] + smem_red[0][2] + smem_red[0][3];
            smem_norm[0] = rsqrtf(qs + 1e-6f) * Q_SCALE;
            smem_norm[1] = rsqrtf(ks + 1e-6f);
        }
        if (k_idx < 32) {
            smem_v[k_idx] = __bfloat162float(row[4096 + vh * 128 + v_base + k_idx]);
        }
        __syncthreads();

        float q_t = qv * smem_norm[0];
        float k_t = kv * smem_norm[1];

        // Decay & beta
        float b_raw = __bfloat162float(ba[b * 64 + vh]);
        float a_raw = __bfloat162float(ba[b * 64 + 32 + vh]);
        float beta_t = sigmoid_f32(b_raw);
        float sp_in = a_raw + dtb;
        float sp = (sp_in > 20.0f) ? sp_in : log1pf(__expf(sp_in));
        float decay_t = __expf(nA * sp);

        // 1. Decay S and compute kv_mem[0..31] = sum_k (S[k, v] * k_t)
        // Reduce across 128 k-threads using warp shuffle + 4-warp shared reduction
        int wid = k_idx >> 5;
        int lane = k_idx & 31;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            S[j] *= decay_t;
            float prod = S[j] * k_t;
            prod = warp_reduce_sum(prod);
            if (lane == 0) smem_red[wid][j] = prod;
        }
        __syncthreads();

        // Compute delta[0..31] = (v[j] - kv_mem[j]) * beta_t
        if (k_idx < 32) {
            float kv_mem = smem_red[0][k_idx] + smem_red[1][k_idx] + smem_red[2][k_idx] + smem_red[3][k_idx];
            smem_v[k_idx] = (smem_v[k_idx] - kv_mem) * beta_t;
        }
        __syncthreads();

        // 2. Update S += k_t * delta[j] and compute out[j] = sum_k (S[k, j] * q_t)
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            S[j] = fmaf(k_t, smem_v[j], S[j]);
            float oprod = S[j] * q_t;
            oprod = warp_reduce_sum(oprod);
            if (lane == 0) smem_red[wid][j] = oprod;
        }
        __syncthreads();

        if (k_idx < 32) {
            float out_j = smem_red[0][k_idx] + smem_red[1][k_idx] + smem_red[2][k_idx] + smem_red[3][k_idx];
            core_out[(size_t)b * GDN_VAL_DIM + vh * 128 + v_base + k_idx] = __float2bfloat16(out_j);
        }
        __syncthreads();
    }

    // Write final updated state S back to GDDR7 ONCE!
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float4 f4 = make_float4(S[j*4+0], S[j*4+1], S[j*4+2], S[j*4+3]);
        reinterpret_cast<float4*>(s_ptr)[j] = f4;
    }
}

// ============================================================================
// 6b. ULTRA-FAST TRANSPOSED GATED DELTANET RECURRENT KERNEL v2 (B = 1..16)
//     Wave 17: 2x OCCUPANCY! Grid (32 V-heads, 16 V-tiles = 512 CTAs), Block (128 = 4 warps)!
//     8 v-cols x 16 k-lanes -> ONLY 8 S regs/thread (2x warps/SM!), 1 load/thread q/k, hoisted SMEM ba!
// ============================================================================
__global__ void k_fused_gdn_recurrent_v2(
    const __nv_bfloat16* __restrict__ qkvz,      // [B, 12288]
    const __nv_bfloat16* __restrict__ ba,        // [B, 64] (used if ba_part16 == nullptr)
    const float* __restrict__ neg_A,             // [32]
    const float* __restrict__ dt_bias,           // [32]
    const float* __restrict__ state_in,          // [32, V=128, K=128] FP32
    float* __restrict__ state_out,               // [32, V=128, K=128] FP32 (may alias state_in)
    float* __restrict__ state_backup,            // optional snapshot of state_in (nullable)
    __nv_bfloat16* __restrict__ core_out,        // [B, 4096]
    int B,
    const float* __restrict__ ba_part16 = nullptr, // optional [B, 64, 16] FP32 deterministic splits!
    __nv_bfloat16* __restrict__ ba_save = nullptr  // optional [B, 64] save reduced BF16 for rollback!
) {
    const int vh      = blockIdx.x;        // 0..31
    const int vtile   = blockIdx.y;        // 0..15 -> 8 v-cols
    const int kh      = vh >> 1;           // 0..15 (2:1 GVA)
    const int tid     = threadIdx.x;       // 0..127
    const int v_local = tid >> 4;          // 0..7
    const int k_lane  = tid & 15;          // 0..15 -> k = k_lane*8 .. k_lane*8+7
    const int v_idx   = vtile * 8 + v_local;
    const int k0      = k_lane * 8;

    const size_t s_off = ((size_t)vh * 128 + v_idx) * 128 + k0;
    const float4* s_in_p = reinterpret_cast<const float4*>(state_in + s_off);
    float S[8];
    {
        float4 f0 = s_in_p[0], f1 = s_in_p[1];
        S[0] = f0.x; S[1] = f0.y; S[2] = f0.z; S[3] = f0.w;
        S[4] = f1.x; S[5] = f1.y; S[6] = f1.z; S[7] = f1.w;
    }

    if (state_backup != nullptr) {
        float4* bk_p = reinterpret_cast<float4*>(state_backup + s_off);
        bk_p[0] = make_float4(S[0], S[1], S[2], S[3]);
        bk_p[1] = make_float4(S[4], S[5], S[6], S[7]);
    }

    const float nA  = neg_A[vh];
    const float dtb = dt_bias[vh];
    constexpr float Q_SCALE = 0.08838834764831845f; // 1 / sqrt(128)

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_v[8];
    __shared__ float s_beta[16];
    __shared__ float s_decay[16];
    __shared__ float smem_q[4];
    __shared__ float smem_k[4];

    // Prefetch 60 MiB GDN state BEFORE PDL_WAIT to overlap with gdn_conv1d_silu!
    PDL_WAIT();
    // Hoist ALL B tokens' beta & decay computation ONCE before the loop (eliminates redundant ba reads & expf!)
    if (tid < B) {
        float b_raw, a_raw;
        if (ba_part16 != nullptr) {
            const float4* bp = reinterpret_cast<const float4*>(ba_part16 + ((size_t)tid * 64 + vh) * 16);
            const float4* ap = reinterpret_cast<const float4*>(ba_part16 + ((size_t)tid * 64 + 32 + vh) * 16);
            float bs = 0.0f, as = 0.0f;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float4 fb = bp[p], fa = ap[p];
                bs += (fb.x + fb.y) + (fb.z + fb.w);
                as += (fa.x + fa.y) + (fa.z + fa.w);
            }
            __nv_bfloat16 b_bf = __float2bfloat16(bs);
            __nv_bfloat16 a_bf = __float2bfloat16(as);
            b_raw = __bfloat162float(b_bf);
            a_raw = __bfloat162float(a_bf);
            if (ba_save != nullptr && vtile == 0) {
                ba_save[tid * 64 + vh]      = b_bf;
                ba_save[tid * 64 + 32 + vh] = a_bf;
            }
        } else {
            b_raw = __bfloat162float(ba[tid * 64 + vh]);
            a_raw = __bfloat162float(ba[tid * 64 + 32 + vh]);
        }
        s_beta[tid] = sigmoid_f32(b_raw);
        float sp_in = a_raw + dtb;
        float sp    = (sp_in > 20.0f) ? sp_in : log1pf(__expf(sp_in));
        s_decay[tid] = __expf(nA * sp);
    }

    for (int b = 0; b < B; ++b) {
        if (b > 0) __syncthreads();
        const __nv_bfloat16* row = qkvz + (size_t)b * 12288;
        float qv = __bfloat162float(row[kh * 128 + tid]);
        float kv = __bfloat162float(row[2048 + kh * 128 + tid]);
        s_q[tid] = qv;
        s_k[tid] = kv;
        if (tid < 8) {
            s_v[tid] = __bfloat162float(row[4096 + vh * 128 + vtile * 8 + tid]);
        }

        float qsq = warp_reduce_sum(qv * qv);
        float ksq = warp_reduce_sum(kv * kv);
        if ((tid & 31) == 0) {
            smem_q[tid >> 5] = qsq;
            smem_k[tid >> 5] = ksq;
        }
        __syncthreads();

        float q_inv = rsqrtf((smem_q[0] + smem_q[1]) + (smem_q[2] + smem_q[3]) + 1e-6f) * Q_SCALE;
        float k_inv = rsqrtf((smem_k[0] + smem_k[1]) + (smem_k[2] + smem_k[3]) + 1e-6f);

        float kt[8], qt[8];
        {
            float4 kf0 = reinterpret_cast<const float4*>(s_k + k0)[0];
            float4 kf1 = reinterpret_cast<const float4*>(s_k + k0)[1];
            float4 qf0 = reinterpret_cast<const float4*>(s_q + k0)[0];
            float4 qf1 = reinterpret_cast<const float4*>(s_q + k0)[1];
            kt[0] = kf0.x * k_inv; kt[1] = kf0.y * k_inv; kt[2] = kf0.z * k_inv; kt[3] = kf0.w * k_inv;
            kt[4] = kf1.x * k_inv; kt[5] = kf1.y * k_inv; kt[6] = kf1.z * k_inv; kt[7] = kf1.w * k_inv;
            qt[0] = qf0.x * q_inv; qt[1] = qf0.y * q_inv; qt[2] = qf0.z * q_inv; qt[3] = qf0.w * q_inv;
            qt[4] = qf1.x * q_inv; qt[5] = qf1.y * q_inv; qt[6] = qf1.z * q_inv; qt[7] = qf1.w * q_inv;
        }

        float beta_t  = s_beta[b];
        float decay_t = s_decay[b];

        // 1. Decay S and dot with kt (16-lane XOR reduction, 0 barriers!)
        float kv_mem = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            S[j] *= decay_t;
            kv_mem = fmaf(S[j], kt[j], kv_mem);
        }
        kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 8);
        kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 4);
        kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 2);
        kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 1);

        float delta_v = (s_v[v_local] - kv_mem) * beta_t;

        // 2. Rank-1 update S += kt * delta_v and dot with qt (16-lane XOR reduction!)
        float out_v = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            S[j] = fmaf(kt[j], delta_v, S[j]);
            out_v = fmaf(S[j], qt[j], out_v);
        }
        out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 8);
        out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 4);
        out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 2);
        out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 1);

        if (k_lane == 0 && core_out != nullptr) {
            core_out[(size_t)b * GDN_VAL_DIM + vh * 128 + v_idx] = __float2bfloat16(out_v);
        }
    }

    if (state_out != nullptr) {
        float4* s_out_p = reinterpret_cast<float4*>(state_out + s_off);
        s_out_p[0] = make_float4(S[0], S[1], S[2], S[3]);
        s_out_p[1] = make_float4(S[4], S[5], S[6], S[7]);
    }
    PDL_LAUNCH_DEPENDENTS();
}

// RMSNormGated for Gated DeltaNet: norm(core_out) * weight * sigmoid(z)
// Grid: (B, 32), Block: (128) -> 1 block per (b, head_v)
__global__ void k_gdn_rmsnorm_gated(
    __nv_bfloat16* __restrict__ core_out,     // [B, 4096] in-place
    const __nv_bfloat16* __restrict__ qkvz,   // [B, 12288] (z starts at offset 8192!)
    const __nv_bfloat16* __restrict__ norm_w, // [128] (NO 1+ here!)
    uint8_t* __restrict__ mxfp8_w = nullptr,  // optional fused MXFP8 quant output [B, 4096]
    uint8_t* __restrict__ mxfp8_s = nullptr,  // optional fused MXFP8 scale output [B, 128]
    const float* __restrict__ z_part2 = nullptr // optional [B, 12288, 2] FP32 from 2-split gdn.qkvz!
) {
    int b = blockIdx.x;
    int h = blockIdx.y; // 0..31
    int d = threadIdx.x; // 0..127

    float w = __bfloat162float(norm_w[d]);
    PDL_WAIT();
    float x = __bfloat162float(core_out[(size_t)b * GDN_VAL_DIM + h * 128 + d]);
    float z;
    if (z_part2 != nullptr) {
        float2 p2 = *reinterpret_cast<const float2*>(z_part2 + ((size_t)b * 12288 + 8192 + h * 128 + d) * 2);
        z = __bfloat162float(__float2bfloat16(p2.x + p2.y));
    } else {
        z = __bfloat162float(qkvz[(size_t)b * 12288 + 8192 + h * 128 + d]);
    }

    float sq = warp_reduce_sum(x * x);
    __shared__ float smem[4];
    if ((d & 31) == 0) smem[d >> 5] = sq;
    __syncthreads();
    if (d == 0) {
        float s = smem[0] + smem[1] + smem[2] + smem[3];
        smem[0] = rsqrtf(s * (1.0f / 128.0f) + RMS_NORM_EPS);
    }
    __syncthreads();

    // Match Qwen4MoeTextRMSNormGated exact BF16 cast sequence:
    // hidden = weight * (x * inv_rms).to(bf16) * sigmoid(z.float())
    float normed_bf16 = __bfloat162float(__float2bfloat16(x * smem[0]));
    float scaled = __bfloat162float(__float2bfloat16(w * normed_bf16));
    __nv_bfloat16 out_bf16 = __float2bfloat16(scaled * sigmoid_f32(z));
    size_t idx = (size_t)b * GDN_VAL_DIM + h * 128 + d;
    if (mxfp8_w != nullptr) {
        warp_store_mxfp8(__bfloat162float(out_bf16), mxfp8_w, mxfp8_s, idx, idx >> 5, d & 31);
    } else {
        core_out[idx] = out_bf16;
    }
    PDL_LAUNCH_DEPENDENTS();
}

// ============================================================================
// 7. QSA Full Attention: Q/K Norm + Partial RoPE (64 of 256) + KV Cache Append
//    qkv_in: [B, 9216] -> q_and_gate [8192] (16 heads x [Q_256, Gate_256]), K [512], V [512]
//    Grid: (B, 18), Block: (256) -> blocks 0..15 do Q heads, 16..17 do K/V heads!
// ============================================================================
__global__ void k_qsa_qknorm_rope_kvappend(
    const __nv_bfloat16* __restrict__ qkv_in, // [B, 9216]
    const __nv_bfloat16* __restrict__ q_nw,   // [256] (1 + w!)
    const __nv_bfloat16* __restrict__ k_nw,   // [256] (1 + w!)
    __nv_bfloat16* __restrict__ q_out,        // [B, 16, 256]
    __nv_bfloat16* __restrict__ gate_out,     // [B, 16, 256]
    __nv_bfloat16* __restrict__ k_cache,      // [max_seq, 2, 256]
    __nv_bfloat16* __restrict__ v_cache,      // [max_seq, 2, 256]
    const int* __restrict__ d_start_pos,
    const float* __restrict__ qkv_part4 = nullptr // optional [B, 9216, 4] FP32 from 4-split attn.qkv!
) {
    int b = blockIdx.x;
    int h = blockIdx.y; // 0..15 = Q, 16..17 = KV
    int d = threadIdx.x; // 0..255
    int pos = d_start_pos[0] + b;

    const __nv_bfloat16* row = qkv_in + (size_t)b * 9216;
    const float4* prow4 = (qkv_part4 != nullptr) ? reinterpret_cast<const float4*>(qkv_part4 + (size_t)b * 9216 * 4) : nullptr;
    auto load_bf16 = [&](int col) -> __nv_bfloat16 {
        if (prow4 != nullptr) {
            float4 f = prow4[col];
            return __float2bfloat16((f.x + f.y) + (f.z + f.w));
        }
        return row[col];
    };
    __shared__ float s_buf[256];
    __shared__ float s_red[8];

    if (h < 16) {
        // q_proj layout: [16, 512] where first 256 = Q, second 256 = gate!
        float qv = __bfloat162float(load_bf16(h * 512 + d));
        gate_out[((size_t)b * 16 + h) * 256 + d] = load_bf16(h * 512 + 256 + d);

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

        // Partial RoPE on first 64 dims (rotate_half: pair (d, d+32) for d<32)
        float out_v = x;
        if (d < ATTN_ROPE_DIM) {
            int pair_i = d & 31;
            float inv_freq = 1.0f / powf(ROPE_THETA, (2.0f * pair_i) / (float)ATTN_ROPE_DIM);
            float ang = (float)pos * inv_freq;
            float cs = cosf(ang), sn = sinf(ang);
            if (d < 32) {
                out_v = s_buf[d] * cs - s_buf[d + 32] * sn;
            } else {
                out_v = s_buf[d] * cs + s_buf[d - 32] * sn;
            }
        }
        q_out[((size_t)b * 16 + h) * 256 + d] = __float2bfloat16(out_v);
    } else {
        int kvh = h - 16; // 0..1
        float kv = __bfloat162float(load_bf16(8192 + kvh * 256 + d));
        v_cache[((size_t)pos * 2 + kvh) * 256 + d] = load_bf16(8704 + kvh * 256 + d);

        float sq = warp_reduce_sum(kv * kv);
        if ((d & 31) == 0) s_red[d >> 5] = sq;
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

        float out_v = x;
        if (d < ATTN_ROPE_DIM) {
            int pair_i = d & 31;
            float inv_freq = 1.0f / powf(ROPE_THETA, (2.0f * pair_i) / (float)ATTN_ROPE_DIM);
            float ang = (float)pos * inv_freq;
            float cs = cosf(ang), sn = sinf(ang);
            if (d < 32) {
                out_v = s_buf[d] * cs - s_buf[d + 32] * sn;
            } else {
                out_v = s_buf[d] * cs + s_buf[d - 32] * sn;
            }
        }
        k_cache[((size_t)pos * 2 + kvh) * 256 + d] = __float2bfloat16(out_v);
    }
}

// Wave 9: ZERO-BARRIER 8-Warp Vectorized FlashDecoding GQA Attention + Fused Sigmoid Gate!
//   Grid: (B, 16), Block: (256 = 8 warps)
//   Each warp owns all 256 head dims across its 32 lanes (8 floats/lane via 16B uint4 LDG.128!)
//   and streams t = warp_id, warp_id + 8, ... in parallel with ZERO __syncthreads() in the loop!
//   Only ONE single __syncthreads() at the end merges the 8 warps via exact online softmax!
//   ~20x faster than barrier-per-token attention (cuts 1.8 ms -> <0.10 ms at long contexts)!
__global__ void k_qsa_attention_and_gate(
    const __nv_bfloat16* __restrict__ q_in,     // [B, 16, 256]
    const __nv_bfloat16* __restrict__ gate_in,  // [B, 16, 256]
    const __nv_bfloat16* __restrict__ k_cache,  // [max_seq, 2, 256]
    const __nv_bfloat16* __restrict__ v_cache,  // [max_seq, 2, 256]
    __nv_bfloat16* __restrict__ attn_out,       // [B, 4096]
    const int* __restrict__ d_start_pos,
    uint8_t* __restrict__ mxfp8_w = nullptr,
    uint8_t* __restrict__ mxfp8_s = nullptr
) {
    const int b       = blockIdx.x;
    const int h       = blockIdx.y; // 0..15
    const int kvh     = h >> 3;     // GQA 8:1 (16 Q heads / 2 KV heads)
    const int tid     = threadIdx.x; // 0..255
    const int warp_id = tid >> 5;    // 0..7
    const int lane    = tid & 31;    // 0..31 -> owns 8 dims: lane*8 .. lane*8+7
    const int kv_len  = d_start_pos[0] + b + 1;
    constexpr float SCALE = 0.0625f; // 1 / sqrt(256)

    // Load 8 dims of Q once into registers (512B coalesced across warp!)
    uint4 q4 = reinterpret_cast<const uint4*>(q_in + ((size_t)b * 16 + h) * 256)[lane];
    const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&q4);
    float q[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(qp[j]);
        q[j * 2 + 0] = f.x * SCALE;
        q[j * 2 + 1] = f.y * SCALE;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    // Each of the 8 warps scans disjoint KV positions in parallel — ZERO __syncthreads()!
    for (int t = warp_id; t < kv_len; t += 8) {
        size_t kv_off = ((size_t)t * 2 + kvh) * 256;
        uint4 k4 = reinterpret_cast<const uint4*>(k_cache + kv_off)[lane];
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&k4);
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 kf = __bfloat1622float2(kp[j]);
            dot = fmaf(q[j * 2 + 0], kf.x, fmaf(q[j * 2 + 1], kf.y, dot));
        }
        // Warp-allreduce via XOR shuffles -> all 32 lanes immediately hold exact score!
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }

        float new_max = fmaxf(m_max, dot);
        float alpha   = (l_sum > 0.0f) ? __expf(m_max - new_max) : 0.0f;
        float p       = __expf(dot - new_max);

        uint4 v4 = reinterpret_cast<const uint4*>(v_cache + kv_off)[lane];
        const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&v4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 vf = __bfloat1622float2(vp[j]);
            acc[j * 2 + 0] = fmaf(acc[j * 2 + 0], alpha, p * vf.x);
            acc[j * 2 + 1] = fmaf(acc[j * 2 + 1], alpha, p * vf.y);
        }
        l_sum = fmaf(l_sum, alpha, p);
        m_max = new_max;
    }

    // ONE single __syncthreads() to merge the 8 warps via exact log-sum-exp!
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][256];

    if (lane == 0) {
        s_m[warp_id] = m_max;
        s_l[warp_id] = l_sum;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        s_o[warp_id][lane * 8 + j] = acc[j];
    }
    __syncthreads();

    // Thread tid = 0..255 merges dim `tid` across all 8 warps!
    float gm = -1e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) gm = fmaxf(gm, s_m[w]);
    }
    float gl = 0.0f, go = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) {
            float fac = __expf(s_m[w] - gm);
            gl += s_l[w] * fac;
            go += s_o[w][tid] * fac;
        }
    }
    float g = sigmoid_f32(__bfloat162float(gate_in[((size_t)b * 16 + h) * 256 + tid]));
    __nv_bfloat16 out_bf16 = __float2bfloat16((go / gl) * g);
    size_t idx = (size_t)b * ATTN_Q_DIM + h * 256 + tid;
    if (mxfp8_w != nullptr) {
        warp_store_mxfp8(__bfloat162float(out_bf16), mxfp8_w, mxfp8_s, idx, idx >> 5, lane);
        PDL_LAUNCH_DEPENDENTS();
    } else {
        attn_out[idx] = out_bf16;
    }
}

// ============================================================================
// 8. Fused LM-Head Argmax (Target Greedy Verify) — Zero [B, 248320] Global Logits!
//    Two-stage reduction: Stage 1 computes 1 best (val, id) per block (grid=1024 blocks)
//    Stage 2 (1 block) reduces 1024 -> final exact argmax token id per b!
// ============================================================================
template<int B_MAX, int WARPS_PER_BLOCK = 4>
__global__ void k_lm_head_argmax_stage1_bf16(
    const __nv_bfloat16* __restrict__ X,  // [B, 2048]
    const __nv_bfloat16* __restrict__ W,  // [248320, 2048]
    float* __restrict__ part_val,         // [B, gridDim.x]
    int* __restrict__ part_id,            // [B, gridDim.x]
    int B
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int total_warps = gridDim.x * WARPS_PER_BLOCK;
    const int global_warp = blockIdx.x * WARPS_PER_BLOCK + warp_id;

    float best_v[B_MAX];
    int   best_i[B_MAX];
    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) { best_v[b] = -1e30f; best_i[b] = 0; }

    for (int row = global_warp; row < VOCAB_SIZE; row += total_warps) {
        float acc[B_MAX];
        #pragma unroll
        for (int b = 0; b < B_MAX; ++b) acc[b] = 0.0f;

        const uint4* w_row = reinterpret_cast<const uint4*>(W + (size_t)row * HIDDEN_SIZE);
        for (int kv = lane; kv < (HIDDEN_SIZE >> 3); kv += 32) {
            uint4 w4 = w_row[kv];
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w4);
            float2 wf[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(wp[j]);

            #pragma unroll
            for (int b = 0; b < B_MAX; ++b) {
                if (b < B) {
                    uint4 x4 = reinterpret_cast<const uint4*>(X + (size_t)b * HIDDEN_SIZE)[kv];
                    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x4);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 xf = __bfloat1622float2(xp[j]);
                        acc[b] = fmaf(wf[j].x, xf.x, fmaf(wf[j].y, xf.y, acc[b]));
                    }
                }
            }
        }
        #pragma unroll
        for (int b = 0; b < B_MAX; ++b) {
            if (b < B) {
                float s = warp_reduce_sum(acc[b]);
                if (lane == 0 && s > best_v[b]) {
                    best_v[b] = s;
                    best_i[b] = row;
                }
            }
        }
    }

    __shared__ float sv[B_MAX][WARPS_PER_BLOCK];
    __shared__ int   si[B_MAX][WARPS_PER_BLOCK];
    if (lane == 0) {
        #pragma unroll
        for (int b = 0; b < B_MAX; ++b) {
            sv[b][warp_id] = best_v[b];
            si[b][warp_id] = best_i[b];
        }
    }
    __syncthreads();
    if (threadIdx.x < B) {
        int b = threadIdx.x;
        float bv = sv[b][0]; int bi = si[b][0];
        #pragma unroll
        for (int w = 1; w < WARPS_PER_BLOCK; ++w) {
            if (sv[b][w] > bv) { bv = sv[b][w]; bi = si[b][w]; }
        }
        part_val[b * gridDim.x + blockIdx.x] = bv;
        part_id[b * gridDim.x + blockIdx.x]  = bi;
    }
}

__global__ void k_lm_head_argmax_stage2(
    const float* __restrict__ part_val, // [B, N_PARTS]
    const int* __restrict__ part_id,    // [B, N_PARTS]
    int64_t* __restrict__ out_ids,      // [B]
    float* __restrict__ out_vals,       // [B] (optional)
    int B, int n_parts
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x; // 0..255
    float bv = -1e30f; int bi = 0;
    for (int i = tid; i < n_parts; i += blockDim.x) {
        float v = part_val[b * n_parts + i];
        if (v > bv) { bv = v; bi = part_id[b * n_parts + i]; }
    }
    // Warp reduce max
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        int   oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8];
    __shared__ int   si[8];
    if ((tid & 31) == 0) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
    __syncthreads();
    if (tid == 0) {
        float fv = sv[0]; int fi = si[0];
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > fv) { fv = sv[w]; fi = si[w]; }
        }
        out_ids[b] = (int64_t)fi;
        if (out_vals) out_vals[b] = fv;
    }
}

} // namespace q4
