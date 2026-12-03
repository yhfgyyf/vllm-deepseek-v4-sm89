# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parity and CUDA Graph checks for the SM89 native W4A8 MXFP4 MoE kernel."""

import pytest
import torch

from vllm.model_executor.kernels.moe.mxfp4_w4a8_sm89 import (
    mxfp4_w4a8_moe_sm89,
    prepare_mxfp4_scales_kn,
)
from vllm.platforms import current_platform

if not (current_platform.is_cuda() and current_platform.is_device_capability(89)):
    pytest.skip("SM89 W4A8 MXFP4 MoE requires SM89", allow_module_level=True)


_E2M1_LUT = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _decode_mxfp4(w_u8: torch.Tensor, s_u8: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(_E2M1_LUT, dtype=torch.float32, device=w_u8.device)
    lo = (w_u8 & 0xF).long()
    hi = ((w_u8 >> 4) & 0xF).long()
    vals = torch.stack([lut[lo], lut[hi]], dim=-1).reshape(w_u8.shape[0], -1)
    scales = torch.exp2(s_u8.float() - 127.0).repeat_interleave(32, dim=-1)
    return vals * scales


def _mxfp8_qdq(x: torch.Tensor, min_amax: float = 1e-4) -> torch.Tensor:
    m, k = x.shape
    blk = x.view(m, k // 32, 32)
    amax = blk.abs().amax(dim=-1).clamp(min=min_amax)
    sb = (torch.ceil(torch.log2(amax / 448.0)) + 127.0).clamp(0, 254).to(torch.uint8)
    scale = torch.exp2(sb.float() - 127.0).unsqueeze(-1)
    q = (blk / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.float() * scale).view(m, k)


def _ref_v41_moe(
    x: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    swiglu_limit: float = 10.0,
) -> torch.Tensor:
    m, h = x.shape
    e, n13, _ = w13.shape
    inter = n13 // 2
    xq = _mxfp8_qdq(x.float())
    out = torch.zeros((m, h), dtype=torch.float32, device=x.device)
    for expert in range(e):
        mask = topk_ids == expert
        if not mask.any():
            continue
        tok_idx, k_idx = mask.nonzero(as_tuple=True)
        w13_f = _decode_mxfp4(w13[expert], s13[expert])
        w2_f = _decode_mxfp4(w2[expert], s2[expert])
        fc1 = (xq[tok_idx] @ w13_f.t()).to(torch.bfloat16).float()
        gate = fc1[:, :inter].clamp(max=swiglu_limit)
        up = fc1[:, inter:].clamp(min=-swiglu_limit, max=swiglu_limit)
        rw = topk_weights[tok_idx, k_idx].unsqueeze(-1)
        act = (gate * torch.sigmoid(gate) * up * rw).to(torch.bfloat16).float()
        fc2 = (_mxfp8_qdq(act) @ w2_f.t()).to(torch.bfloat16).float()
        out.index_add_(0, tok_idx, fc2)
    return out.to(torch.bfloat16)


@pytest.mark.parametrize(
    ("num_tokens", "num_experts", "inter_size"),
    [
        (8, 32, 288),
        (137, 32, 288),
        (260, 12, 2304),
    ],
)
@torch.inference_mode()
def test_sm89_w4a8_mxfp4_moe_parity_and_graph(
    num_tokens: int, num_experts: int, inter_size: int
) -> None:
    """SM89 W4A8 MoE preserves DeepSeek-V4.1 numerics and CUDA Graph routing replay."""
    torch.manual_seed(0)
    hidden, topk = 5120, 6
    dev = "cuda"
    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device=dev) * 0.2
    w13 = torch.randint(
        0,
        256,
        (num_experts, 2 * inter_size, hidden // 2),
        dtype=torch.uint8,
        device=dev,
    )
    s13 = torch.randint(
        122,
        125,
        (num_experts, 2 * inter_size, hidden // 32),
        dtype=torch.uint8,
        device=dev,
    )
    w2 = torch.randint(
        0, 256, (num_experts, hidden, inter_size // 2), dtype=torch.uint8, device=dev
    )
    s2 = torch.randint(
        122, 125, (num_experts, hidden, inter_size // 32), dtype=torch.uint8, device=dev
    )
    s13_kn = prepare_mxfp4_scales_kn(s13)
    s2_kn = prepare_mxfp4_scales_kn(s2)
    topk_ids = torch.randint(
        0, num_experts, (num_tokens, topk), dtype=torch.int32, device=dev
    )
    topk_weights = torch.softmax(
        torch.randn((num_tokens, topk), dtype=torch.float32, device=dev), dim=-1
    )

    out = mxfp4_w4a8_moe_sm89(x, w13, s13_kn, w2, s2_kn, topk_ids, topk_weights)
    ref = _ref_v41_moe(x, w13, s13, w2, s2, topk_ids, topk_weights)
    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten(), ref.float().flatten(), dim=0
    ).item()
    assert cos > 0.9995

    out_buf = torch.empty_like(out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        mxfp4_w4a8_moe_sm89(
            x, w13, s13_kn, w2, s2_kn, topk_ids, topk_weights, out=out_buf
        )
    x.neg_()
    topk_ids.copy_(
        torch.randint(
            0, min(4, num_experts), (num_tokens, topk), dtype=torch.int32, device=dev
        )
    )
    graph.replay()
    ref2 = _ref_v41_moe(x, w13, s13, w2, s2, topk_ids, topk_weights)
    cos2 = torch.nn.functional.cosine_similarity(
        out_buf.float().flatten(), ref2.float().flatten(), dim=0
    ).item()
    assert cos2 > 0.9995
