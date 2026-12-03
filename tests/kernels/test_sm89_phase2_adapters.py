# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-safe unit tests for SM89 Phase 2/3 opt-in adapters and env defaults."""

from __future__ import annotations

import torch

from vllm import envs
from vllm.distributed.device_communicators.b12x_pcie_all_reduce import (
    B12xPcieAllReduce,
)
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
)


def test_sm89_env_defaults_are_opt_in(monkeypatch) -> None:
    """All SM89 extreme-opt switches default to off so stock behavior is unchanged."""
    for name in (
        "VLLM_DSV41_SM89_FAST_MXFP8",
        "VLLM_DSV41_SM89_FAST_INDEXER",
        "VLLM_DSV41_SM89_W4A8_MOE",
        "VLLM_DSV41_SM89_MOE_CSF",
        "VLLM_DSV41_SM89_B12X_PCIE_AR",
        "VLLM_DSV41_SM89_B12X_INDEXER_DECODE",
        "VLLM_DSV41_SM89_RS_ATTN",
    ):
        monkeypatch.delenv(name, raising=False)
        assert getattr(envs, name) is False, f"{name} must default to False"
    monkeypatch.delenv("VLLM_DSV41_SM89_PCIE_AR_MODE", raising=False)
    monkeypatch.delenv("VLLM_DSV41_SM89_PCIE_AR_MAX_BYTES", raising=False)
    assert envs.VLLM_DSV41_SM89_PCIE_AR_MODE == "auto"
    assert envs.VLLM_DSV41_SM89_PCIE_AR_MAX_BYTES == 84_000_000


def test_b12x_pcie_all_reduce_should_use_guards() -> None:
    """should_use rejects disabled, non-CUDA, non-contiguous, dtype, alignment, size."""
    ar = object.__new__(B12xPcieAllReduce)
    ar.disabled = False
    ar._ring = object()
    ar._ar_plan = object()
    ar.world_size = 8
    ar.max_bytes = 1024

    # CPU tensor is always rejected.
    cpu_bf16 = torch.zeros((8, 64), dtype=torch.bfloat16)
    assert not ar.should_use(cpu_bf16)

    # Disabled instance always returns False.
    ar.disabled = True
    assert not ar.should_use(cpu_bf16)

    # Fake CUDA tensor wrapper to test dtype, contiguity, alignment, and max_bytes.
    class _FakeCudaTensor:
        def __init__(
            self,
            *,
            dtype: torch.dtype,
            numel: int,
            nbytes: int,
            contiguous: bool = True,
            is_cuda: bool = True,
        ) -> None:
            self.dtype = dtype
            self._numel = numel
            self.nbytes = nbytes
            self._contiguous = contiguous
            self.is_cuda = is_cuda

        def is_contiguous(self) -> bool:
            return self._contiguous

        def numel(self) -> int:
            return self._numel

    ar.disabled = False
    # Valid: BF16, contiguous, CUDA, numel % (8*8) == 0, nbytes <= 1024.
    assert ar.should_use(_FakeCudaTensor(dtype=torch.bfloat16, numel=512, nbytes=1024))
    assert ar.should_use(_FakeCudaTensor(dtype=torch.float16, numel=64, nbytes=128))
    # Invalid dtype (float32).
    assert not ar.should_use(_FakeCudaTensor(dtype=torch.float32, numel=64, nbytes=256))
    # Non-contiguous.
    assert not ar.should_use(
        _FakeCudaTensor(dtype=torch.bfloat16, numel=64, nbytes=128, contiguous=False)
    )
    # Misaligned numel (not a multiple of world_size * 8 = 64).
    assert not ar.should_use(
        _FakeCudaTensor(dtype=torch.bfloat16, numel=60, nbytes=120)
    )
    # Empty tensor.
    assert not ar.should_use(_FakeCudaTensor(dtype=torch.bfloat16, numel=0, nbytes=0))
    # Exceeds max_bytes.
    assert not ar.should_use(
        _FakeCudaTensor(dtype=torch.bfloat16, numel=1024, nbytes=2048)
    )


def test_rs_attn_slice_qr_tensor_and_quantized() -> None:
    """_slice_qr slices both BF16 tensors and QuantizedActivation payloads cleanly."""
    from vllm.models.deepseek_v4_1.attention import DeepseekV4Attention

    x = torch.arange(12 * 32, dtype=torch.bfloat16).view(12, 32)
    x_slice = DeepseekV4Attention._slice_qr(x, 3, 7)
    assert isinstance(x_slice, torch.Tensor)
    assert x_slice.is_contiguous()
    assert torch.equal(x_slice, x[3:7])

    data = torch.arange(12 * 32, dtype=torch.uint8).view(12, 32)
    scale = torch.arange(12 * 1, dtype=torch.uint8).view(12, 1)
    qa = QuantizedActivation(
        data=data,
        scale=scale,
        orig_dtype=torch.bfloat16,
        orig_shape=torch.Size((12, 32)),
        quant_key="mxfp8",
    )
    qa_slice = DeepseekV4Attention._slice_qr(qa, 4, 10)
    assert isinstance(qa_slice, QuantizedActivation)
    assert qa_slice.data.is_contiguous()
    assert qa_slice.scale.is_contiguous()
    assert torch.equal(qa_slice.data, data[4:10])
    assert torch.equal(qa_slice.scale, scale[4:10])
    assert qa_slice.orig_shape == torch.Size((6, 32))
    assert qa_slice.orig_dtype == torch.bfloat16
    assert qa_slice.quant_key == "mxfp8"
