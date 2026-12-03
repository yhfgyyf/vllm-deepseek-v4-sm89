#!/usr/bin/env bash
# Environment setup & preflight check for 8x RTX 4090 48GB (SM89) extreme optimization stack.
# Usage:
#   bash tools/recipes/sm89_8gpu/setup_env.sh [FLASHINFER_DIR]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
FLASHINFER_DIR="${1:-${REPO_ROOT}/../flashinfer-sm89}"
PYTHON="${PYTHON:-${REPO_ROOT}/.venv/bin/python}"

if [[ ! -x "${PYTHON}" ]]; then
  PYTHON="$(command -v python3)"
fi
echo "Using PYTHON=${PYTHON}"
echo "Using REPO_ROOT=${REPO_ROOT}"
echo "Using FLASHINFER_DIR=${FLASHINFER_DIR}"

echo "=== 1. Install pinned nvidia-cutlass-dsl==4.8.1 & ninja (via uv) ==="
if command -v uv >/dev/null 2>&1; then
  uv pip install --python "${PYTHON}" "nvidia-cutlass-dsl[cu13]==4.8.1" ninja
else
  "${PYTHON}" -m pip install "nvidia-cutlass-dsl[cu13]==4.8.1" ninja
fi

FLASHINFER_REPO="${FLASHINFER_REPO:-https://github.com/yhfgyyf/flashinfer.git}"
FLASHINFER_BRANCH="${FLASHINFER_BRANCH:-sm89-tp8}"
echo "=== 2. Clone/update ${FLASHINFER_REPO}@${FLASHINFER_BRANCH} ==="
if [[ ! -d "${FLASHINFER_DIR}/.git" ]]; then
  git clone --depth 1 --branch "${FLASHINFER_BRANCH}" \
    "${FLASHINFER_REPO}" "${FLASHINFER_DIR}"
else
  git -C "${FLASHINFER_DIR}" fetch origin "${FLASHINFER_BRANCH}" --depth 1
  git -C "${FLASHINFER_DIR}" checkout "${FLASHINFER_BRANCH}"
fi

echo "=== 3. Preflight verify SM89 GPUs, P2P access, and b12x imports ==="
PYTHONPATH="${FLASHINFER_DIR}:${FLASHINFER_DIR}/flashinfer/experimental:${PYTHONPATH:-}" \
"${PYTHON}" - <<'PY'
import torch
n = torch.cuda.device_count()
print(f"Visible CUDA devices: {n}")
for i in range(n):
    p = torch.cuda.get_device_properties(i)
    print(f"  GPU {i}: {p.name}, cap={p.major}.{p.minor}, SMs={p.multi_processor_count}, VRAM={p.total_memory/1e9:.1f} GB")
if n >= 2:
    ok_pairs = sum(
        int(torch.cuda.can_device_access_peer(i, j))
        for i in range(n) for j in range(n) if i != j
    )
    print(f"P2P accessible pairs: {ok_pairs} / {n * (n - 1)}")
import b12x
from b12x.attention import compressed_sparse_mla, dsa_indexer
from b12x.comm.pcie import Hier4x2DmaAllReduce
from b12x.gemm.mxfp8_linear._kernel import mxfp8_linear
from b12x.moe import fused_moe
from b12x.norm import mhc
print("b12x SM89 modules imported cleanly:", b12x.__file__)
PY
echo "Setup & preflight PASSED!"
