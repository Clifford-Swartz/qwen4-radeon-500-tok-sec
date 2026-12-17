#!/usr/bin/env bash
set -euo pipefail

# Build qwen4_fast_iq_cuda for NVIDIA H100/H200 (sm_90), RTX 5090/B200 (sm_120/sm_100),
# RTX 4090/L40S (sm_89), or RTX 3090/A100 (sm_86/sm_80).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${1:-${SCRIPT_DIR}/qwen4_fast_iq_cuda}"

if [[ -z "${CUDA_ARCH:-}" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    CC_RAW="$(nvidia-smi --query-gpu=compute_capability --format=csv,noheader | head -n1 | tr -d ' .')"
    CUDA_ARCH="sm_${CC_RAW}"
  else
    CUDA_ARCH="sm_90"
  fi
fi

echo "Building ${OUT} for NVIDIA CUDA (${CUDA_ARCH}) ..."
nvcc -O3 -std=c++17 \
  -arch="${CUDA_ARCH}" \
  --expt-relaxed-constexpr \
  -Xcompiler "-pthread -march=native" \
  -I"${SCRIPT_DIR}/csrc" \
  "${SCRIPT_DIR}/csrc/engine_iq.cu" \
  -lcublas \
  -o "${OUT}"

echo "Built: ${OUT}"
