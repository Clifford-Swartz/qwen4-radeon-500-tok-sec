#pragma once
// HIP compatibility shim for qwen4_fast_iq on AMD RDNA3 (gfx1100 Wave32) / ROCm 7+

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <cstdint>

// ---- Error & Core Types ----
using cudaError_t = hipError_t;
using cudaStream_t = hipStream_t;
using cudaEvent_t = hipEvent_t;
using cudaGraph_t = hipGraph_t;
using cudaGraphExec_t = hipGraphExec_t;
using cudaDeviceProp = hipDeviceProp_t;

#ifndef cudaSuccess
#define cudaSuccess hipSuccess
#endif
#ifndef cudaMemcpyHostToDevice
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#endif
#ifndef cudaMemcpyDeviceToHost
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#endif
#ifndef cudaMemcpyDeviceToDevice
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#endif
#ifndef cudaHostAllocMapped
#define cudaHostAllocMapped hipHostMallocMapped
#endif
#ifndef cudaHostRegisterMapped
#define cudaHostRegisterMapped hipHostRegisterMapped
#endif
#ifndef cudaHostRegisterReadOnly
#define cudaHostRegisterReadOnly hipHostRegisterReadOnly
#endif
#ifndef cudaStreamCaptureModeGlobal
#define cudaStreamCaptureModeGlobal hipStreamCaptureModeGlobal
#endif
#ifndef cudaStreamNonBlocking
#define cudaStreamNonBlocking hipStreamNonBlocking
#endif
#ifndef cudaEventDisableTiming
#define cudaEventDisableTiming hipEventDisableTiming
#endif

// ---- Runtime API mappings ----
#define cudaGetErrorString        hipGetErrorString
#define cudaGetDeviceProperties   hipGetDeviceProperties
#define cudaDeviceGetStreamPriorityRange hipDeviceGetStreamPriorityRange
#define cudaMemGetInfo            hipMemGetInfo
#define cudaMalloc                hipMalloc
#define cudaFree                  hipFree
#define cudaHostAlloc             hipHostMalloc
#define cudaFreeHost              hipHostFree
#define cudaHostRegister          hipHostRegister
#define cudaHostUnregister        hipHostUnregister
#define cudaHostGetDevicePointer  hipHostGetDevicePointer
#define cudaMemcpy                hipMemcpy
#define cudaMemcpyAsync           hipMemcpyAsync
#define cudaMemset                hipMemset
#define cudaMemsetAsync           hipMemsetAsync
#define cudaStreamCreate          hipStreamCreate
#define cudaStreamCreateWithPriority hipStreamCreateWithPriority
#define cudaStreamDestroy         hipStreamDestroy
#define cudaStreamSynchronize     hipStreamSynchronize
#define cudaStreamWaitEvent       hipStreamWaitEvent
#define cudaDeviceSynchronize     hipDeviceSynchronize
#define cudaEventCreate           hipEventCreate
#define cudaEventCreateWithFlags  hipEventCreateWithFlags
#define cudaEventDestroy          hipEventDestroy
#define cudaEventRecord           hipEventRecord
#define cudaEventSynchronize      hipEventSynchronize
#define cudaEventElapsedTime      hipEventElapsedTime
#define cudaStreamBeginCapture    hipStreamBeginCapture
#define cudaStreamEndCapture      hipStreamEndCapture
#define cudaGraphInstantiate      hipGraphInstantiate
#define cudaGraphLaunch           hipGraphLaunch
#define cudaGraphDestroy          hipGraphDestroy
#define cudaGraphExecDestroy      hipGraphExecDestroy

// ---- Device Intrinsics (RDNA3 Wave32) ----
#if defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)

namespace q4hip {

__device__ __forceinline__ int signed_byte(uint32_t word, int lane) {
    const unsigned v = (word >> (lane * 8)) & 0xffu;
    return v < 0x80u ? static_cast<int>(v) : static_cast<int>(v) - 0x100;
}

__device__ __forceinline__ int dp4a(int a, int b, int c) {
#if (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
     defined(__gfx1200__) || defined(__gfx1201__)) && __has_builtin(__builtin_amdgcn_sudot4)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)) && __has_builtin(__builtin_amdgcn_sdot4)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    uint32_t ua = static_cast<uint32_t>(a), ub = static_cast<uint32_t>(b), sum = static_cast<uint32_t>(c);
    #pragma unroll
    for (int i = 0; i < 4; ++i) sum += static_cast<uint32_t>(signed_byte(ua, i) * signed_byte(ub, i));
    return static_cast<int>(sum);
#endif
}

__device__ __forceinline__ uint32_t byte_perm(uint32_t x, uint32_t y, uint32_t s) {
    const uint32_t sel = (s & 0x7u) | ((s & 0x70u) << 4) | ((s & 0x700u) << 8) | ((s & 0x7000u) << 12);
    return __builtin_amdgcn_perm(y, x, sel);
}

constexpr uint32_t kHigh = 0x80808080u;

__device__ __forceinline__ int vadd4(int a, int b) {
    const uint32_t ua = static_cast<uint32_t>(a);
    const uint32_t ub = static_cast<uint32_t>(b);
    return static_cast<int>(((ua & ~kHigh) + (ub & ~kHigh)) ^ ((ua ^ ub) & kHigh));
}

__device__ __forceinline__ int vsub4(int a, int b) {
    const uint32_t ua = static_cast<uint32_t>(a);
    const uint32_t ub = static_cast<uint32_t>(b);
    return static_cast<int>(((ua | kHigh) - (ub & ~kHigh)) ^ ((ua ^ ~ub) & kHigh));
}

__device__ __forceinline__ int vsubss4(int a, int b) {
    const uint32_t ua = static_cast<uint32_t>(a);
    const uint32_t ub = static_cast<uint32_t>(b);
    const uint32_t d = static_cast<uint32_t>(vsub4(a, b));
    const uint32_t overflow = (ua ^ ub) & (ua ^ d) & kHigh;
    const uint32_t mask = (overflow >> 7) * 0xffu;
    const uint32_t bound = 0x7f7f7f7fu + ((ua & kHigh) >> 7);
    return static_cast<int>((d & ~mask) | (bound & mask));
}

__device__ __forceinline__ int vcmpne4(int a, int b) {
    const uint32_t t = static_cast<uint32_t>(a) ^ static_cast<uint32_t>(b);
    const uint32_t nonzero = (((t & ~kHigh) + ~kHigh) | t) & kHigh;
    return static_cast<int>((nonzero >> 7) * 0xffu);
}

template <typename T>
__device__ __forceinline__ T shfl_xor_sync(uint32_t /*mask*/, T val, int lane_mask, int width = 32) {
    return __shfl_xor(val, lane_mask, width);
}
template <typename T>
__device__ __forceinline__ T shfl_down_sync(uint32_t /*mask*/, T val, unsigned delta, int width = 32) {
    return __shfl_down(val, delta, width);
}
template <typename T>
__device__ __forceinline__ T shfl_up_sync(uint32_t /*mask*/, T val, unsigned delta, int width = 32) {
    return __shfl_up(val, delta, width);
}
template <typename T>
__device__ __forceinline__ T shfl_sync(uint32_t /*mask*/, T val, int src_lane, int width = 32) {
    return __shfl(val, src_lane, width);
}
__device__ __forceinline__ unsigned ballot_sync(uint32_t /*mask*/, int pred) {
    return static_cast<unsigned>(__ballot(pred));
}
__device__ __forceinline__ int any_sync(uint32_t /*mask*/, int pred) {
    return __any(pred);
}
__device__ __forceinline__ void syncwarp(uint32_t /*mask*/ = 0xffffffffu) {
    // Wave32 executes in lockstep on RDNA3; compiler memory fence prevents reordering
    __builtin_amdgcn_wave_barrier();
}

} // namespace q4hip

#undef __dp4a
#define __dp4a(a, b, c)            (::q4hip::dp4a((a), (b), (c)))
#undef __byte_perm
#define __byte_perm(x, y, s)       (::q4hip::byte_perm((x), (y), (s)))
#undef __vadd4
#define __vadd4(a, b)              (::q4hip::vadd4((a), (b)))
#undef __vsub4
#define __vsub4(a, b)              (::q4hip::vsub4((a), (b)))
#undef __vsubss4
#define __vsubss4(a, b)            (::q4hip::vsubss4((a), (b)))
#undef __vcmpne4
#define __vcmpne4(a, b)            (::q4hip::vcmpne4((a), (b)))
#undef __shfl_xor_sync
#define __shfl_xor_sync(...)       (::q4hip::shfl_xor_sync(__VA_ARGS__))
#undef __shfl_down_sync
#define __shfl_down_sync(...)      (::q4hip::shfl_down_sync(__VA_ARGS__))
#undef __shfl_up_sync
#define __shfl_up_sync(...)        (::q4hip::shfl_up_sync(__VA_ARGS__))
#undef __shfl_sync
#define __shfl_sync(...)           (::q4hip::shfl_sync(__VA_ARGS__))
#undef __ballot_sync
#define __ballot_sync(m, p)        (::q4hip::ballot_sync((m), (p)))
#undef __any_sync
#define __any_sync(m, p)           (::q4hip::any_sync((m), (p)))
#undef __syncwarp
#define __syncwarp(...)            (::q4hip::syncwarp(__VA_ARGS__))

#endif // __HIPCC__
