# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.model_executor.kernels.linear.mxfp8.ada import AdaMxfp8LinearKernel
from vllm.model_executor.kernels.linear.mxfp8.Mxfp8LinearKernel import (
    Mxfp8LinearLayerConfig,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    _mxfp8_e4m3_quantize_torch,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.platforms import current_platform

if not (current_platform.is_cuda() and current_platform.is_device_capability(89)):
    pytest.skip("Ada MXFP8 requires SM89", allow_module_level=True)


@pytest.mark.parametrize(
    ("input_size", "output_size"),
    [
        (1280, 4096),
        (1280, 8192),
        (2048, 5120),
        (6144, 6400),
        (5120, 1152),
        (5120, 1792),
    ],
)
@pytest.mark.parametrize("rows", [1, 8, 9, 32, 33])
@torch.inference_mode()
def test_ada_mxfp8_small_rows_numerics_and_mutable_graph(
    input_size: int, output_size: int, rows: int
) -> None:
    torch.manual_seed(0)
    weight = (
        torch.randn(output_size, input_size, dtype=torch.bfloat16, device="cuda")
        * input_size**-0.5
    )
    wq, ws = _mxfp8_e4m3_quantize_torch(weight, min_amax=1e-4)
    layer = torch.nn.Module()
    layer.params_dtype = torch.bfloat16
    layer.weight = torch.nn.Parameter(wq, requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(ws, requires_grad=False)
    kernel = AdaMxfp8LinearKernel(
        Mxfp8LinearLayerConfig(
            weight_shape=(output_size, input_size), model_profile="deepseek_v41"
        )
    )
    kernel.process_weights_after_loading(layer)
    x = torch.randn(1, rows, input_size, dtype=torch.bfloat16, device="cuda")
    bias = torch.randn(output_size, dtype=torch.bfloat16, device="cuda") * 0.01
    xq, xs, dtype, shape = kernel._quantize_input(x, input_size)
    quantized = QuantizedActivation(xq, xs, dtype, shape, kMxfp8Dynamic)

    def dequant(data, scale):
        return data.double() * scale.view(
            torch.float8_e8m0fnu
        ).double().repeat_interleave(32, dim=-1)

    reference = (dequant(xq, xs) @ dequant(wq, ws).T + bias.double()).reshape(
        1, rows, output_size
    )
    actual = kernel.apply_weights(layer, x, bias)
    assert actual.shape == reference.shape
    assert actual.dtype == torch.bfloat16
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual.double(), reference, rtol=0.008, atol=2e-4)
    torch.testing.assert_close(
        actual, kernel.apply_weights(layer, quantized, bias), rtol=0, atol=0
    )

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = kernel.apply_weights(layer, x, bias)
    x.neg_()
    bias.neg_()
    graph.replay()
    torch.testing.assert_close(
        captured, kernel.apply_weights(layer, x, bias), rtol=0, atol=0
    )


@pytest.mark.parametrize("rows", [1, 3, 4, 7, 32, 128, 129])
@torch.inference_mode()
def test_inline_wo_b_quant_preserves_output_and_fresh_graph(monkeypatch, rows):
    """Consumer fusion retains the existing K32 quantization and BF16 result."""
    torch.manual_seed(20261116)
    k, n = 1024, 5120
    weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * k**-0.5
    wq, ws = _mxfp8_e4m3_quantize_torch(weight, min_amax=1e-4)
    layer = torch.nn.Module()
    layer.params_dtype = torch.bfloat16
    layer.weight = torch.nn.Parameter(wq, requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(ws, requires_grad=False)
    kernel = AdaMxfp8LinearKernel(
        Mxfp8LinearLayerConfig(weight_shape=(n, k), model_profile="deepseek_v41")
    )
    kernel.process_weights_after_loading(layer)
    x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
    x[0, :32] = 0
    x[0, 32:64] = 1e-4
    monkeypatch.setenv("VLLM_DSV41_INLINE_WOB_QUANT", "0")
    expected = kernel.apply_weights(layer, x)
    monkeypatch.setenv("VLLM_DSV41_INLINE_WOB_QUANT", "1")
    actual = kernel.apply_weights(layer, x)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = kernel.apply_weights(layer, x)
    x.neg_()
    graph.replay()
    monkeypatch.setenv("VLLM_DSV41_INLINE_WOB_QUANT", "0")
    torch.testing.assert_close(captured, kernel.apply_weights(layer, x), rtol=0, atol=0)
    strided = torch.stack((x, x), dim=-1)[..., 0]
    expected = kernel.apply_weights(layer, strided)
    monkeypatch.setenv("VLLM_DSV41_INLINE_WOB_QUANT", "1")
    torch.testing.assert_close(
        kernel.apply_weights(layer, strided), expected, rtol=0, atol=0
    )


@pytest.mark.parametrize(
    ("rows", "input_size", "output_size"),
    [
        (7, 288, 127),
        (32, 5120, 1792),
        (129, 1280, 4096),
        (257, 5120, 4608),
    ],
)
@torch.inference_mode()
def test_ada_mxfp8_sm89_fast_cuda_parity_and_graph(
    monkeypatch, rows: int, input_size: int, output_size: int
) -> None:
    """SM89 CUDA PTX MXFP8 path matches Triton baseline and CUDA Graph replay."""
    torch.manual_seed(0)
    weight = (
        torch.randn(output_size, input_size, dtype=torch.bfloat16, device="cuda")
        * input_size**-0.5
    )
    wq, ws = _mxfp8_e4m3_quantize_torch(weight, min_amax=1e-4)
    x = torch.randn(rows, input_size, dtype=torch.bfloat16, device="cuda")
    bias = torch.randn(output_size, dtype=torch.bfloat16, device="cuda") * 0.01

    def make_layer():
        layer = torch.nn.Module()
        layer.params_dtype = torch.bfloat16
        layer.weight = torch.nn.Parameter(wq.clone(), requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(ws.clone(), requires_grad=False)
        return layer

    kernel = AdaMxfp8LinearKernel(
        Mxfp8LinearLayerConfig(
            weight_shape=(output_size, input_size), model_profile="deepseek_v41"
        )
    )
    monkeypatch.setenv("VLLM_DSV41_SM89_FAST_MXFP8", "0")
    ref_layer = make_layer()
    kernel.process_weights_after_loading(ref_layer)
    expected = kernel.apply_weights(ref_layer, x, bias)

    monkeypatch.setenv("VLLM_DSV41_SM89_FAST_MXFP8", "1")
    monkeypatch.setenv("VLLM_DEEPSEEK_V41_B12X", "0")
    fast_layer = make_layer()
    kernel.process_weights_after_loading(fast_layer)
    actual = kernel.apply_weights(fast_layer, x, bias)
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=2e-2)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = kernel.apply_weights(fast_layer, x, bias)
    x.neg_()
    bias.neg_()
    graph.replay()
    torch.testing.assert_close(
        captured, kernel.apply_weights(fast_layer, x, bias), rtol=0, atol=0
    )
