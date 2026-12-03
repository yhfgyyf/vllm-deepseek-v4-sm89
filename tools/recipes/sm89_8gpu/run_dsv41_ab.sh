#!/usr/bin/env bash
# Turnkey A/B launcher for DeepSeek-V4.1-Flash-1017 on 8x RTX 4090 48GB (SM89, dual-4-switch).
#
# Usage:
#   MODEL=/path/to/DeepSeek-V4.1-Flash-1017 \
#   FLASHINFER_DIR=/path/to/flashinfer-sm89 \
#   PROFILE=extreme \
#   bash tools/recipes/sm89_8gpu/run_dsv41_ab.sh
#
# Profiles:
#   baseline       : Stock vllm-deepseek-v4-sm89 flags (for A/B reference)
#   extreme        : Full Phase 1 + Phase 2 SM89 stack (b12x MLA/mHC/CSF-MoE/Indexer +
#                    SM89 CUDA PTX MXFP8/Indexer/W4A8-MoE + b12x Hier4x2 PCIe DMA AR)
#   extreme_rs     : `extreme` + Row-Sharded Encoder Attention (layers 0..19)
#   extreme_i8ar   : `extreme` + compressed i8_ring CE-DMA AllReduce
set -euo pipefail

MODEL="${MODEL:?Set MODEL=/path/to/DeepSeek-V4.1-Flash-1017}"
FLASHINFER_DIR="${FLASHINFER_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)/flashinfer-sm89}"
PROFILE="${PROFILE:-extreme}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.92}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
VLLM_BIN="${VLLM_BIN:-vllm}"

export PYTHONPATH="${FLASHINFER_DIR}:${FLASHINFER_DIR}/flashinfer/experimental:${PYTHONPATH:-}"
export VLLM_SM89_JIT_CACHE_DIR="${VLLM_SM89_JIT_CACHE_DIR:-/tmp/vllm_sm89_jit_cache}"
export NCCL_P2P_DISABLE=0
export NCCL_P2P_LEVEL=SYS
export NCCL_IB_DISABLE=1

case "${PROFILE}" in
  baseline)
    export VLLM_DEEPSEEK_V41_B12X=0
    export VLLM_DSV41_SM89_FAST_MXFP8=0
    export VLLM_DSV41_SM89_FAST_INDEXER=0
    export VLLM_DSV41_SM89_W4A8_MOE=0
    export VLLM_DSV41_SM89_MOE_CSF=0
    export VLLM_DSV41_SM89_B12X_INDEXER_DECODE=0
    export VLLM_DSV41_SM89_B12X_PCIE_AR=0
    export VLLM_DSV41_SM89_RS_ATTN=0
    ;;
  extreme)
    export VLLM_DEEPSEEK_V41_B12X=1
    export VLLM_DSV41_SM89_FAST_MXFP8=1
    export VLLM_DSV41_SM89_FAST_INDEXER=1
    export VLLM_DSV41_SM89_W4A8_MOE=1
    export VLLM_DSV41_SM89_MOE_CSF=1
    export VLLM_DSV41_SM89_B12X_INDEXER_DECODE=1
    export VLLM_DSV41_SM89_B12X_PCIE_AR=1
    export VLLM_DSV41_SM89_PCIE_AR_MODE=bf16
    export VLLM_DSV41_SM89_RS_ATTN=0
    export VLLM_DSV41_INDEXER_TP4=1
    ;;
  extreme_rs)
    export VLLM_DEEPSEEK_V41_B12X=1
    export VLLM_DSV41_SM89_FAST_MXFP8=1
    export VLLM_DSV41_SM89_FAST_INDEXER=1
    export VLLM_DSV41_SM89_W4A8_MOE=1
    export VLLM_DSV41_SM89_MOE_CSF=1
    export VLLM_DSV41_SM89_B12X_INDEXER_DECODE=1
    export VLLM_DSV41_SM89_B12X_PCIE_AR=1
    export VLLM_DSV41_SM89_PCIE_AR_MODE=bf16
    export VLLM_DSV41_SM89_RS_ATTN=1
    export VLLM_DSV41_INDEXER_TP4=1
    ;;
  extreme_i8ar)
    export VLLM_DEEPSEEK_V41_B12X=1
    export VLLM_DSV41_SM89_FAST_MXFP8=1
    export VLLM_DSV41_SM89_FAST_INDEXER=1
    export VLLM_DSV41_SM89_W4A8_MOE=1
    export VLLM_DSV41_SM89_MOE_CSF=1
    export VLLM_DSV41_SM89_B12X_INDEXER_DECODE=1
    export VLLM_DSV41_SM89_B12X_PCIE_AR=1
    export VLLM_DSV41_SM89_PCIE_AR_MODE=i8_ring
    export VLLM_DSV41_SM89_RS_ATTN=1
    export VLLM_DSV41_INDEXER_TP4=1
    ;;
  *)
    echo "Unknown PROFILE=${PROFILE}. Use: baseline | extreme | extreme_rs | extreme_i8ar" >&2
    exit 1
    ;;
esac

echo "=== Launching DeepSeek-V4.1-Flash on 8x SM89 (PROFILE=${PROFILE}) ==="
env | grep -E '^VLLM_D|^VLLM_SM89|^NCCL_' | sort

exec "${VLLM_BIN}" serve "${MODEL}" \
  --tensor-parallel-size 8 \
  --port "${PORT}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --trust-remote-code \
  --disable-log-requests \
  "$@"
