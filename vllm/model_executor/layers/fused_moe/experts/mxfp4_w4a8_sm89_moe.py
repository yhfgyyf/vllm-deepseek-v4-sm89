# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM89 single-layout W4A8 MXFP4 modular MoE backend for DeepSeek-V4.1."""

from __future__ import annotations

from typing import Any

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm import envs
from vllm.logger import init_logger
from vllm.model_executor.kernels.moe.mxfp4_w4a8_sm89 import (
    mxfp4_w4a8_moe_sm89,
    prepare_mxfp4_scales_kn,
)
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp4Static,
    kMxfp8Dynamic,
)
from vllm.platforms import current_platform

logger = init_logger(__name__)

_SHARED_CSF_SCRATCH: dict[
    tuple[torch.device, tuple[int, ...], tuple[int, ...]],
    tuple[torch.Tensor, torch.Tensor],
] = {}


def _get_shared_csf_scratch(
    s13: torch.Tensor, s2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (s13.device, tuple(s13.shape), tuple(s2.shape))
    buf = _SHARED_CSF_SCRATCH.get(key)
    if buf is None:
        buf = (
            torch.empty(s13.shape, dtype=s13.dtype, device=s13.device),
            torch.empty(s2.shape, dtype=s2.dtype, device=s2.device),
        )
        _SHARED_CSF_SCRATCH[key] = buf
    return buf


class Sm89Mxfp4W4A8Experts(mk.FusedMoEExpertsModular):
    """Hybrid SM89 W4A8 MXFP4 MoE backend sharing one `[E, N, K//2]` weight layout.

    - Prefill (`M > 128`, or EP, or when `b12x` is disabled): runs native SM89
      CUDA PTX `prmt.b32` + `mma.sync.m16n8k32` W4A8 kernels with exact
      DeepSeek-V4.1 `swiglu_limit=10.0`, `min_amax=1e-4`, and
      `router_weight_before_fc2_quant` semantics.
    - Decode (`M <= 128` with `VLLM_DEEPSEEK_V41_B12X=1` and TP): optionally
      dispatches to `b12x.moe.fused_moe` SM89 W4A8 (with optional lossless 1-bit
      CSF scale compression via `VLLM_DSV41_SM89_MOE_CSF=1`) sharing the exact
      same `w13` / `w2` packed FP4 storage.
    """

    def __init__(
        self,
        moe_config: mk.FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
    ):
        super().__init__(moe_config, quant_config)
        self._b12x_experts: Any | None = None
        self._b12x_decls: dict[tuple[int, int], Any] = {}
        self._b12x_scratch: dict[
            tuple[torch.device, int], tuple[torch.Tensor, ...]
        ] = {}

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        return current_platform.is_cuda() and current_platform.is_device_capability(89)

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return weight_key == kMxfp4Static and activation_key in (
            kMxfp8Dynamic,
            None,
        )

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation == MoEActivation.SILU

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return True

    @staticmethod
    def is_supported_config(
        cls: type[mk.FusedMoEExperts],
        moe_config: mk.FusedMoEConfig,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
        activation_format: mk.FusedMoEActivationFormat,
    ) -> tuple[bool, str | None]:
        if not cls._supports_current_device():
            return False, "Sm89Mxfp4W4A8Experts requires SM89"
        if moe_config.has_bias:
            return False, "Sm89Mxfp4W4A8Experts does not support expert biases"
        if moe_config.in_dtype != torch.bfloat16:
            return False, "Sm89Mxfp4W4A8Experts requires bfloat16 activations"
        if (
            moe_config.hidden_dim % 32 != 0
            or moe_config.intermediate_size_per_partition % 32 != 0
        ):
            return False, "hidden_dim and intermediate_size must be divisible by 32"
        return mk.FusedMoEExperts.is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format
        )

    @property
    def supports_chunking(self) -> bool:
        return True

    @property
    def supports_expert_map(self) -> bool:
        return True

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        del (
            N,
            topk,
            global_num_experts,
            local_num_experts,
            expert_tokens_meta,
            activation,
        )
        return (0,), (0,), (M, K)

    def keep_constants(self, layer: torch.nn.Module, prefix: str = "") -> None:
        """Bind optional SM89 `b12x` decode experts sharing the same FP4 storage."""
        del prefix
        raw_s13 = getattr(layer, "_sm89_raw_w13_scale", None)
        raw_s2 = getattr(layer, "_sm89_raw_w2_scale", None)
        if raw_s13 is not None and raw_s2 is not None:
            self.maybe_prepare_b12x_decode(
                layer.w13_weight.data,
                layer.w2_weight.data,
                raw_s13,
                raw_s2,
            )
            delattr(layer, "_sm89_raw_w13_scale")
            delattr(layer, "_sm89_raw_w2_scale")

    def maybe_prepare_b12x_decode(
        self,
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_scales: torch.Tensor,
        w2_scales: torch.Tensor,
    ) -> None:
        """Optionally prepare `b12x` SM89 decode experts sharing `w13`/`w2` storage."""
        if not envs.VLLM_DEEPSEEK_V41_B12X:
            return
        try:
            from b12x.moe import fused_moe as b12x_moe
        except ImportError:
            logger.warning_once(
                "VLLM_DEEPSEEK_V41_B12X=1 requested for SM89 MoE decode, "
                "but b12x.moe.fused_moe is not importable; using native CUDA decode."
            )
            return
        e, n13, k_half = w13.shape
        hidden = k_half * 2
        inter = n13 // 2
        one = torch.ones(e, dtype=torch.float32, device=w13.device)
        use_csf = bool(envs.VLLM_DSV41_SM89_MOE_CSF)
        constraints = (
            b12x_moe.WeightPlanConstraints(scale_compression="csf") if use_csf else None
        )
        wp = b12x_moe.plan_weights(
            source=b12x_moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
            activation=b12x_moe.ActivationSpec(
                mode="a8",
                nonlinearity="silu",
                io_dtype=torch.bfloat16,
                swiglu_limit=self.quant_config.gemm1_clamp_limit,
            ),
            geometry=b12x_moe.MoEGeometry(
                num_experts=e, hidden_size=hidden, intermediate_size=inter
            ),
            constraints=constraints,
        )
        # Clone scales when non-CSF because prepare_weights may swizzle scales.
        s13_in = w13_scales.view(torch.uint8).contiguous().clone()
        s2_in = w2_scales.view(torch.uint8).contiguous().clone()
        packed = b12x_moe.PackedWeights(
            w13=w13.view(torch.uint8),
            w2=w2.view(torch.uint8),
            w13_block_scales=s13_in,
            w2_block_scales=s2_in,
            w13_global_scales=one,
            w2_global_scales=one,
        )
        kwargs: dict[str, Any] = {}
        if use_csf:
            kwargs["scale_scratch"] = _get_shared_csf_scratch(s13_in, s2_in)
        self._b12x_experts = b12x_moe.prepare_weights(plan=wp, weights=packed, **kwargs)

    def _try_run_b12x_decode(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor,
    ) -> bool:
        if self._b12x_experts is None:
            return False
        rows = int(hidden_states.shape[0])
        topk = int(topk_ids.shape[1])
        if rows <= 0 or rows > 128:
            return False
        from b12x.moe import fused_moe as b12x_moe
        from b12x.preparation import PreparationSession, PreparedCall

        key = (rows, topk)
        decl = self._b12x_decls.get(key)
        if decl is None:
            if torch.cuda.is_current_stream_capturing():
                return False
            decl = b12x_moe.plan_execution(
                experts=self._b12x_experts,
                capacity=b12x_moe.ExecutionCapacity(max_tokens=rows, top_k=topk),
                invocation={"fast_math": False},
                routing=b12x_moe.RoutingSpec(deterministic_output=True),
            )
            with PreparationSession(
                device=hidden_states.device, autotune=False, compile_workers=0
            ) as session:
                req = decl.request(
                    name=f"vllm-sm89-moe-M{rows}-k{topk}",
                    prepare_call=lambda state: PreparedCall(run=lambda: None),
                )
                session.prepare((req,))
            self._b12x_decls[key] = decl
            sc = tuple(
                torch.empty(s.shape, dtype=s.dtype, device=hidden_states.device)
                for s in decl.scratch_specs()
            )
            self._b12x_scratch[(hidden_states.device, rows)] = sc
        sc = self._b12x_scratch[(hidden_states.device, rows)]
        binding = b12x_moe.bind(
            decl,
            a=hidden_states.contiguous(),
            topk_ids=topk_ids.to(torch.int32).contiguous(),
            topk_weights=topk_weights.to(torch.float32).contiguous(),
            output=output,
            scratch=sc,
            input_scales_static=True,
        )
        b12x_moe.run(binding=binding)
        return True

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor | None,
        workspace2: torch.Tensor | None,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool | None,
    ) -> None:
        del activation, global_num_experts, a1q_scale, a2_scale
        del workspace13, workspace2, expert_tokens_meta, apply_router_weight_on_input
        if hidden_states.shape[0] == 0:
            return
        if expert_map is None and self._try_run_b12x_decode(
            hidden_states, topk_ids, topk_weights, output
        ):
            return
        local_topk_ids = (
            expert_map[topk_ids.to(torch.long)].to(torch.int32)
            if expert_map is not None
            else topk_ids.to(torch.int32)
        )
        w1_scale_kn = self.w1_scale
        w2_scale_kn = self.w2_scale
        assert w1_scale_kn is not None and w2_scale_kn is not None
        mxfp4_w4a8_moe_sm89(
            hidden_states,
            w1,
            w1_scale_kn,
            w2,
            w2_scale_kn,
            local_topk_ids,
            topk_weights,
            out=output,
            swiglu_limit=float(self.quant_config.gemm1_clamp_limit or 0.0),
            router_weight_before_fc2_quant=bool(
                getattr(self.quant_config, "router_weight_before_fc2_quant", True)
            ),
            min_amax=1e-4,
        )

    def moe_sum(self, input: torch.Tensor, output: torch.Tensor) -> None:
        torch.sum(input, dim=1, out=output)


def prepare_sm89_w4a8_moe_scales(
    w13_weight_scale: torch.Tensor,
    w2_weight_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare `[E, K//32, N_pad]` scales for `Sm89Mxfp4W4A8Experts`."""
    return (
        prepare_mxfp4_scales_kn(w13_weight_scale.data),
        prepare_mxfp4_scales_kn(w2_weight_scale.data),
    )
