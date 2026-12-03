# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in SM120/SM89 adapters for DeepSeek-V4.1 B12X component kernels."""

from __future__ import annotations

import functools
import importlib.metadata
from dataclasses import replace
from typing import Any

import torch

from vllm import envs
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)
_PLANS: dict[tuple, Any] = {}
_SM89_MXFP8_WEIGHTS: dict[int, Any] = {}


def _is_sm89() -> bool:
    return current_platform.is_cuda() and current_platform.is_device_capability(89)


def enabled() -> bool:
    return (
        envs.VLLM_DEEPSEEK_V41_B12X
        and current_platform.is_cuda()
        and (
            current_platform.is_device_capability(120)
            or current_platform.is_device_capability(89)
        )
    )


@functools.cache
def _modules():
    is_sm89 = _is_sm89()
    try:
        if not is_sm89 and importlib.metadata.version("b12x") != "1.3.0":
            raise ImportError("the measured SM120 adapter uses B12X 1.3.0")
        from b12x import preparation
        from b12x.attention import compressed_sparse_mla
        from b12x.gemm import mxfp8_linear
        from b12x.norm import mhc

        return preparation, compressed_sparse_mla, mxfp8_linear, mhc
    except ImportError as first_exc:
        if is_sm89:
            try:
                from flashinfer.experimental.b12x import preparation
                from flashinfer.experimental.b12x.attention import (
                    compressed_sparse_mla,
                )
                from flashinfer.experimental.b12x.gemm import mxfp8_linear
                from flashinfer.experimental.b12x.norm import mhc

                return preparation, compressed_sparse_mla, mxfp8_linear, mhc
            except ImportError as exc:
                raise RuntimeError(
                    "VLLM_DEEPSEEK_V41_B12X on SM89 requires b12x or "
                    "flashinfer.experimental.b12x "
                    "(hughmadden/flashinfer@sm89-4090d-tp8)."
                ) from exc
        raise RuntimeError(
            "VLLM_DEEPSEEK_V41_B12X requires the tested B12X source "
            "e9ce547767ff9ee6509faf294fa1b4e2380dfbf5 (1.3.0); see "
            "docs/models/deepseek_v41_sm120_b12x.md."
        ) from first_exc


def _prepared(key: tuple, build):
    plan = _PLANS.get(key)
    if plan is None:
        if torch.cuda.is_current_stream_capturing():
            logger.warning_once(
                "V4.1 B12X %s shape was not warmed before capture; using native.",
                key[0],
            )
            return None
        with torch.accelerator.device_index(key[1].index):
            preparation = _modules()[0]
            plan = build()
            preparation.prepare_default(
                plan.request(
                    name=f"vllm-v41-{key[0]}",
                    prepare_call=lambda state: preparation.PreparedCall(
                        run=lambda: None
                    ),
                )
            )
        _PLANS[key] = plan
    return plan


def try_mhc(residual, fn, scale, base, pre_mix, norm_weight, rms_eps, hc_eps, norm_eps):
    """Called after native validation, only for the carried, full-width input."""
    preparation, _, _, mhc = _modules()
    tokens, _, hidden = residual.shape
    max_tokens = 64 if tokens <= 64 else ((tokens + 255) // 256) * 256
    key = ("mhc", residual.device, hidden, max_tokens, rms_eps, hc_eps, norm_eps)

    def build():
        return mhc.plan(
            mhc.Caps(device=residual.device, max_tokens=max_tokens, hidden_size=hidden),
            invocation=preparation.FrozenMapping(
                dict(
                    operation="pre",
                    output_mode="provided",
                    expanded_residual=True,
                    lagged_mix=True,
                    has_norm_weight=True,
                    norm_weight_dtype="bfloat16",
                    has_fn_bf16=False,
                    rms_eps=rms_eps,
                    hc_eps=hc_eps,
                    sinkhorn_iters=20,
                    norm_eps=norm_eps,
                )
            ),
        )

    plan = _prepared(key, build)
    if plan is None:
        return None
    (spec,) = plan.scratch_specs()
    next_pre = torch.empty_like(pre_mix)
    binding = mhc.bind(
        plan,
        scratch=torch.empty(spec.shape, dtype=spec.dtype, device=residual.device),
        tokens=tokens,
        out=torch.empty_like(residual),
        y=torch.empty((tokens, hidden), dtype=residual.dtype, device=residual.device),
        post=torch.empty_like(pre_mix),
        comb=torch.empty((tokens, 4, 4), dtype=torch.float32, device=residual.device),
        pre_out=next_pre,
    )
    _, post, comb, y = mhc.run_pre(
        residual,
        fn,
        scale,
        base,
        binding=binding,
        pre_mix=pre_mix,
        norm_weight=norm_weight,
        rms_eps=rms_eps,
        hc_eps=hc_eps,
        sinkhorn_iters=20,
        norm_eps=norm_eps,
    )
    return post[..., None], comb, y, next_pre


def try_mhc_post_pre(
    x,
    residual,
    post_layer_mix,
    comb_res_mix,
    fn,
    scale,
    base,
    pre_mix,
    norm_weight,
    rms_eps,
    hc_eps,
    norm_eps,
):
    """Fused post+pre delayed mHC via `b12x.norm.mhc.run_post_pre`."""
    preparation, _, _, mhc = _modules()
    tokens, _, hidden = residual.shape
    max_tokens = 64 if tokens <= 64 else ((tokens + 255) // 256) * 256
    key = (
        "mhc_post_pre",
        residual.device,
        hidden,
        max_tokens,
        rms_eps,
        hc_eps,
        norm_eps,
    )

    def build():
        return mhc.plan(
            mhc.Caps(device=residual.device, max_tokens=max_tokens, hidden_size=hidden),
            invocation=preparation.FrozenMapping(
                dict(
                    operation="post_pre",
                    output_mode="provided",
                    expanded_residual=False,
                    lagged_mix=True,
                    has_norm_weight=True,
                    norm_weight_dtype="bfloat16",
                    has_fn_bf16=False,
                    rms_eps=rms_eps,
                    hc_eps=hc_eps,
                    sinkhorn_iters=20,
                    norm_eps=norm_eps,
                )
            ),
        )

    plan = _prepared(key, build)
    if plan is None:
        return None
    (spec,) = plan.scratch_specs()
    next_pre = torch.empty_like(pre_mix)
    residual_out = torch.empty_like(residual)
    y_out = torch.empty((tokens, hidden), dtype=residual.dtype, device=residual.device)
    post_out = torch.empty_like(pre_mix)
    comb_out = torch.empty((tokens, 4, 4), dtype=torch.float32, device=residual.device)
    binding = mhc.bind(
        plan,
        scratch=torch.empty(spec.shape, dtype=spec.dtype, device=residual.device),
        tokens=tokens,
        out=residual_out,
        y=y_out,
        post=post_out,
        comb=comb_out,
        pre_out=next_pre,
    )
    prev_post = (
        post_layer_mix.squeeze(-1).contiguous()
        if post_layer_mix.ndim == 3
        else post_layer_mix.contiguous()
    )
    res_out, post, comb, y = mhc.run_post_pre(
        x.contiguous(),
        residual,
        prev_post,
        comb_res_mix.contiguous(),
        fn,
        scale,
        base,
        binding=binding,
        pre_mix=pre_mix,
        norm_weight=norm_weight,
        rms_eps=rms_eps,
        hc_eps=hc_eps,
        sinkhorn_iters=20,
        norm_eps=norm_eps,
    )
    return res_out, post[..., None], comb, y, next_pre


@functools.cache
def _dsa_indexer_module():
    try:
        from b12x.attention import dsa_indexer

        return dsa_indexer
    except ImportError:
        from flashinfer.experimental.b12x.attention import dsa_indexer

        return dsa_indexer


def try_indexer_decode_topk(
    q_values: torch.Tensor,
    q_scales: torch.Tensor,
    k_cache: torch.Tensor,
    weights: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    topk_indices_out: torch.Tensor,
    *,
    topk: int = 512,
) -> bool:
    """SM89 decode fused MXFP4 indexer + TopK via `b12x.attention.dsa_indexer`.

    Uses device-side `active_width = seq_lens.amax()` so CUDA Graph replays scan
    only the live context length instead of the padded capture width.
    """
    if not (
        envs.VLLM_DSV41_SM89_B12X_INDEXER_DECODE
        and enabled()
        and _is_sm89()
        and topk == 512
        and q_values.ndim == 3
        and 0 < q_values.shape[0] <= 64
        and q_values.shape[1:] == (32, 64)
        and k_cache.ndim == 3
        and k_cache.shape[1] in (64, 128)
        and k_cache.shape[2] == 68
        and k_cache.stride(1) == 68
        and k_cache.stride(2) == 1
        and block_tables.shape[0] == q_values.shape[0]
    ):
        return False
    try:
        dsa_indexer = _dsa_indexer_module()
    except ImportError:
        return False

    rows = int(q_values.shape[0])
    page_size = int(k_cache.shape[1])
    pt_width = int(block_tables.shape[1])
    max_q_rows = 64
    key = ("dsa_idx_dec", q_values.device, max_q_rows, pt_width, page_size, topk)

    def build():
        caps = dsa_indexer.Caps(
            device=q_values.device,
            num_q_heads=32,
            max_q_rows=max_q_rows,
            max_page_table_width=pt_width,
            topk=topk,
            cache_format="mxfp4",
            page_size=page_size,
        )
        return dsa_indexer.plan(caps)

    plan = _prepared(key, build)
    if plan is None:
        return False

    pool = k_cache.as_strided(
        (k_cache.shape[0], page_size * 68), (k_cache.stride(0), 1)
    )
    (spec,) = plan.scratch_specs()
    scratch = torch.empty(spec.shape, dtype=spec.dtype, device=q_values.device)
    active_width = seq_lens.to(torch.int32).amax().view(1)
    out_scores = torch.empty((rows, topk), dtype=torch.float32, device=q_values.device)
    binding = dsa_indexer.bind(
        plan,
        scratch=scratch,
        q_mxfp4=q_values.contiguous(),
        q_scales=q_scales.contiguous(),
        query_weights=weights.to(torch.bfloat16).contiguous(),
        index_k_cache=pool,
        page_table=block_tables.to(torch.int32).contiguous(),
        cache_lengths=seq_lens.to(torch.int32).contiguous(),
        active_width=active_width,
        output_indices=topk_indices_out,
        output_scores=out_scores,
    )
    dsa_indexer.run(binding)
    return True


def _mma_scale_view(scale: torch.Tensor, rows: int, width: int) -> torch.Tensor:
    """View FlashInfer F8_128x4 storage without copying or requantizing it."""
    m_tiles, k_tiles = (rows + 127) // 128, (width + 127) // 128
    return (
        scale.view(torch.float8_e8m0fnu)
        .view(m_tiles, k_tiles, 32, 4, 4)
        .permute(2, 3, 0, 4, 1)
        .unsqueeze(-1)
    )


def try_mxfp8(input_mxfp8, weight, input_scale, weight_scale, out_dtype):
    rows, width = input_mxfp8.shape
    n = weight.shape[0]
    if not (
        enabled()
        and not _is_sm89()
        and 0 < rows <= 32
        and (n, width) in ((1152, 5120), (1792, 5120))
        and out_dtype == torch.bfloat16
    ):
        return None
    _, _, linear, _ = _modules()
    key = ("linear", input_mxfp8.device, rows, n, width)
    query = linear.FixedBlockscaledQuery(
        recipe="mxfp8",
        call_kind="packed",
        max_rows=rows,
        in_features=width,
        padded_in_features=width,
        out_features=n,
        input_dtype="float8_e4m3fn",
        output_dtype="bfloat16",
        expected_m=rows,
        source_scale_form="swizzled",
    )
    plan = _prepared(key, lambda: linear.plan(query))
    if plan is None:
        return None
    return torch.ops.b12x.blockscaled_packed_mxfp8_prequantized(
        input_mxfp8,
        input_scale,
        weight,
        _mma_scale_view(weight_scale, n, width),
        plan.handle,
        out_dtype,
        None,
    )


@functools.cache
def _sm89_mxfp8_kernel_fns():
    try:
        from b12x.gemm.mxfp8_linear._kernel import (
            mxfp8_linear,
            pack_mxfp8_linear_weight,
        )

        return mxfp8_linear, pack_mxfp8_linear_weight
    except ImportError:
        from flashinfer.experimental.b12x.gemm.mxfp8_linear._kernel import (
            mxfp8_linear,
            pack_mxfp8_linear_weight,
        )

        return mxfp8_linear, pack_mxfp8_linear_weight


def try_mxfp8_sm89_decode(
    x_bf16: torch.Tensor,
    weight_nk: torch.Tensor,
    weight_scale_rm: torch.Tensor,
    *,
    layer_id: int,
) -> torch.Tensor | None:
    """SM89 decode MXFP8 linear via `b12x.gemm.mxfp8_linear` (`rows <= 64`)."""
    rows = x_bf16.shape[0]
    if not (
        enabled()
        and _is_sm89()
        and 0 < rows <= 64
        and x_bf16.dtype == torch.bfloat16
        and x_bf16.is_contiguous()
    ):
        return None
    try:
        mxfp8_linear_fn, pack_weight_fn = _sm89_mxfp8_kernel_fns()
    except ImportError:
        return None
    packed_w = _SM89_MXFP8_WEIGHTS.get(layer_id)
    if packed_w is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        packed_w = pack_weight_fn(
            weight_nk.contiguous(),
            weight_scale_rm.view(torch.uint8).contiguous(),
        )
        _SM89_MXFP8_WEIGHTS[layer_id] = packed_w
    return mxfp8_linear_fn(x_bf16, packed_w)


def try_attention(
    q,
    swa_cache,
    global_cache,
    swa_slots,
    global_slots,
    scale,
    sinks,
    positions,
    cos_sin,
    grouped_output,
    token_offset,
) -> bool:
    if not enabled():
        return False
    is_sm89 = _is_sm89()
    rows, heads, _ = q.shape
    has_global = (
        global_cache is not None
        and global_slots is not None
        and global_slots.shape[1] > 0
    )
    if is_sm89:
        if not (
            rows > 0
            and heads in (8, 16, 32, 64)
            and q.is_contiguous()
            and swa_slots.shape[1] == 128
            and swa_cache.shape[1] == 32
            and swa_cache.stride(1) == 528
            and swa_cache.stride(2) == 1
        ):
            return False
        if has_global and not (
            global_cache.shape[1] in (64, 128)
            and global_cache.stride(1) == 288
            and global_cache.stride(2) == 1
        ):
            return False
    else:
        if not (
            0 < rows <= 32
            and heads in (16, 32)
            and q.is_contiguous()
            and has_global
            and swa_slots.shape[1] == 128
            and swa_cache.shape[1] == 32
            and global_cache.shape[1] in (64, 128)
            and swa_cache.stride(1) == 528
            and swa_cache.stride(2) == 1
            and global_cache.stride(1) == 288
            and global_cache.stride(2) == 1
        ):
            return False

    _, mla, _, _ = _modules()
    swa = swa_cache.as_strided((swa_cache.shape[0], 32 * 528), (swa_cache.stride(0), 1))
    if has_global:
        page = global_cache.shape[1]
        indexed = global_cache.as_strided(
            (global_cache.shape[0], page * 288), (global_cache.stride(0), 1)
        )
        indexed_width = global_slots.shape[1]
    else:
        page = 64
        indexed = None
        indexed_width = 0

    is_decode = (not is_sm89) or (rows <= 128)
    mode = "decode" if is_decode else "extend"
    max_q_rows = (128 if is_sm89 else 64) if is_decode else ((rows + 255) // 256) * 256
    compute_mode = ("fp8" if is_decode else "bf16") if is_sm89 else "bf16"

    key = (
        "attention",
        q.device,
        mode,
        compute_mode,
        max_q_rows,
        heads,
        tuple(swa.shape),
        tuple(swa.stride()),
        None if indexed is None else tuple(indexed.shape),
        None if indexed is None else tuple(indexed.stride()),
        page,
        indexed_width,
        sinks is not None,
    )

    def build():
        query = torch.empty((max_q_rows, heads, 512), dtype=q.dtype, device=q.device)
        caps = mla.Caps(
            device=q.device,
            num_q_heads=heads,
            max_q_rows=max_q_rows,
            max_width=128 + indexed_width,
            swa_width=128,
            indexed_width=indexed_width,
            swa_page_size=32,
            indexed_page_size=page,
            max_page_table_width=0,
            cache_format="deepseek_v41",
            mode=mode,
            use_cuda_graph=is_decode,
        )
        inv_kwargs: dict[str, Any] = dict(
            q=query,
            swa_k_cache=swa,
            attn_sink=sinks,
            out=torch.empty_like(query),
        )
        if indexed is not None:
            inv_kwargs["indexed_k_cache"] = indexed
        invocation = mla.invocation_from_tensors(**inv_kwargs)
        plan = mla.plan(caps, invocation=invocation)
        config = plan.contract.configure(plan.query, device=None).default
        override = (
            replace(config, v41_compute_mode=compute_mode)
            if is_sm89
            else replace(config, v41_compute_mode="bf16", v41_heads_per_block=16)
        )
        return mla.plan(caps, invocation=invocation, override=override)

    plan = _prepared(key, build)
    if plan is None:
        return False
    (spec,) = plan.scratch_specs()
    bind_kwargs: dict[str, Any] = dict(
        scratch=torch.empty(spec.shape, dtype=spec.dtype, device=q.device),
        q=q,
        swa_indices=swa_slots,
        swa_lengths=torch.full((rows,), 128, dtype=torch.int32, device=q.device),
    )
    if has_global:
        bind_kwargs["indexed_indices"] = global_slots
        bind_kwargs["indexed_lengths"] = torch.full(
            (rows,), indexed_width, dtype=torch.int32, device=q.device
        )
    binding = mla.bind(plan, **bind_kwargs)
    core_output = torch.empty_like(q)
    run_kwargs: dict[str, Any] = dict(
        binding=binding,
        swa_k_cache=swa,
        swa_page_size=32,
        sm_scale=scale,
        attn_sink=sinks,
        out=core_output,
        cache_format="deepseek_v41",
    )
    if has_global:
        run_kwargs["indexed_k_cache"] = indexed
        run_kwargs["indexed_page_size"] = page
    mla.run(**run_kwargs)

    from vllm.models.deepseek_v4_1.common.ops.inverse_rope import (
        _inverse_rope_group_kernel,
    )

    _inverse_rope_group_kernel[(rows, heads)](
        core_output,
        positions,
        cos_sin,
        grouped_output[:, token_offset:],
        grouped_output.shape[1],
        heads // grouped_output.shape[0],
        core_output.stride(0),
        core_output.stride(1),
        cos_sin.stride(0),
        enable_fp_fusion=False,
        num_warps=4,
    )
    return True
