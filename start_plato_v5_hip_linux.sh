#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${1:-8080}"
MODE="${2:-hybrid}"

if [[ -d "/mnt/e/models" ]]; then
  NVME="/mnt/e"
else
  NVME="/run/media/${USER}/NVMe"
fi
MODELS_DIR="${MODELS_DIR:-$NVME/models/qwen4-35b-a3b}"
EXT4_DIR="${EXT4_DIR:-${HOME}/models}"

MODEL_FILE="${MODEL_FILE:-${EXT4_DIR}/plato_v5_iq3xxs.q4iq}"
[[ -f "$MODEL_FILE" ]] || MODEL_FILE="${MODELS_DIR}/qwen4_fast/plato_v5_iq3xxs.q4iq"

PLE_FILE="${PLE_FILE:-${EXT4_DIR}/ple_iq4_nl.gguf}"
[[ -f "$PLE_FILE" ]] || PLE_FILE="${EXT4_DIR}/ple_iq4_nl.gguf_file"
[[ -f "$PLE_FILE" ]] || PLE_FILE="${MODELS_DIR}/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"

DFLASH_FILE="${DFLASH_FILE:-${EXT4_DIR}/dflash2_plato_v4_q4.q4iq}"
[[ -f "$DFLASH_FILE" ]] || DFLASH_FILE="${EXT4_DIR}/dflash2_plato_v4_q8.q4iq"
[[ -f "$DFLASH_FILE" ]] || DFLASH_FILE="${MODELS_DIR}/qwen4_fast/dflash2_plato_v4/dflash2_plato_v4_q8.q4iq"

EXP_PROF="${EXP_PROF:-${EXT4_DIR}/expert_profile_q4ep.bin}"
[[ -f "$EXP_PROF" ]] || EXP_PROF="${MODELS_DIR}/qwen4_fast/iq3_xxs/expert_profile_q4ep.bin"

TOK_DIR="${TOK_DIR:-${EXT4_DIR}/tokenizer-compat}"
[[ -d "$TOK_DIR" ]] || TOK_DIR="${MODELS_DIR}/qwen4_fast/tokenizer-compat"

SP="$HOME/venvs/rocm714/lib/python3.14/site-packages"
export LD_LIBRARY_PATH="$SP/_rocm_sdk_libraries_gfx110X_all/lib:$SP/_rocm_sdk_core/lib:$SP/_rocm_sdk_devel/lib:${LD_LIBRARY_PATH:-}"
export ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES:-0}"

PYTHON_BIN="${PYTHON_BIN:-$HOME/venvs/qwen4/bin/python}"
[[ -x "$PYTHON_BIN" ]] || PYTHON_BIN="python3"
BIN="${SCRIPT_DIR}/qwen4_fast_iq_hip_714"

VRAM_RESERVE_MB="${VRAM_RESERVE_MB:-2048}"
ENGINE_CMD="\"${BIN}\" \
  --model \"${MODEL_FILE}\" \
  --ple-gguf \"${PLE_FILE}\" \
  --dflash \"${DFLASH_FILE}\" \
  --expert-profile \"${EXP_PROF}\" \
  --kv bf16 --max-seq 65536 --vram-reserve-mb ${VRAM_RESERVE_MB} --serve-stdin"

IDLE_UNLOAD_SEC="${IDLE_UNLOAD_SEC:-1200}"
echo "Starting Qwen4-35B-A3B-Plato-v5 (Pop!_OS ROCm 7.14 Phase 6 Fast-Load, mode=${MODE}, idle_unload=${IDLE_UNLOAD_SEC}s) on http://127.0.0.1:${PORT}/v1 ..."
exec "$PYTHON_BIN" "${SCRIPT_DIR}/tools/serve.py" \
  --host 127.0.0.1 --port "$PORT" \
  --models-dir "${EXT4_DIR}" \
  --tokenizer "${TOK_DIR}" \
  --model-id "qwen4-35b-a3b-plato-v5" \
  --mode "$MODE" \
  --reasoning-effort auto \
  --idle-unload-sec "$IDLE_UNLOAD_SEC" \
  --engine-cmd "$ENGINE_CMD"
