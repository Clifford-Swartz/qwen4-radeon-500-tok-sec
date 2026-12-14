#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

SP="$HOME/venvs/rocm714/lib/python3.14/site-packages"
ROCM714="$SP/_rocm_sdk_devel"

if [[ -x "$ROCM714/lib/llvm/bin/clang++" ]]; then
  echo "Building qwen4_fast_iq_hip_714 for RX 7900 XTX (gfx1100) using ROCm 7.14 LLVM 23 ..."
  "$ROCM714/lib/llvm/bin/clang++" -x hip --offload-arch=gfx1100 \
    --rocm-path="$ROCM714" \
    -O3 -std=c++17 -pthread \
    -fno-math-errno -fno-trapping-math -ffp-contract=off -fgpu-approx-transcendentals \
    -D__HIP_PLATFORM_AMD__ \
    -Icsrc/hip_compat -Icsrc -I"$ROCM714/include" \
    csrc/engine_iq.cu \
    -o qwen4_fast_iq_hip_714 \
    -L"$ROCM714/lib" -Wl,-rpath,"$SP/_rocm_sdk_libraries_gfx110X_all/lib:$SP/_rocm_sdk_core/lib:$ROCM714/lib" \
    -lamdhip64 -lhipblas
  echo "Built: $SCRIPT_DIR/qwen4_fast_iq_hip_714"
else
  HIPCC="$(command -v hipcc)"
  echo "Building qwen4_fast_iq_hip using system $HIPCC ..."
  "$HIPCC" -x hip --offload-arch=gfx1100 \
    -O3 -std=c++17 \
    -fno-math-errno -fno-trapping-math -ffp-contract=off -fgpu-approx-transcendentals \
    -D__HIP_PLATFORM_AMD__ \
    -Icsrc/hip_compat -Icsrc \
    csrc/engine_iq.cu \
    -o qwen4_fast_iq_hip \
    -lamdhip64 -lhipblas
  echo "Built: $SCRIPT_DIR/qwen4_fast_iq_hip"
fi
