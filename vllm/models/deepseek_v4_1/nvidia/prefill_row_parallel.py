# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM89 row/head decomposition of the V4.1 CED encoder's prefill attention."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from vllm.distributed import get_tp_group
from vllm.distributed.parallel_state import get_dsv41_prefill_head_group
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.models.deepseek_v4_1.common.ops.fused_q_rope_swa import (
    fused_q_rope_swa_insert,
)
from vllm.models.deepseek_v4_1.nvidia.ced import CED_METADATA_KEY
from vllm.utils.math_utils import round_down

if TYPE_CHECKING:
    from vllm.models.deepseek_v4_1.nvidia.flashinfer_sparse import (
        DeepseekV41NativeMixedAttention,
    )
    from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadata

logger = init_logger(__name__)


class _ProjectionWeights(torch.nn.Module):
    """Non-owning views of a staging slot for the SM89 MXFP8 linear kernel."""

    def __init__(
        self,
        weight: torch.Tensor,
        scale: torch.Tensor,
        input_size: int,
        output_size: int,
    ) -> None:
        super().__init__()
        self.weight = weight
        self.weight_scale = scale
        self._ada_mxfp8_input_size = input_size
        self._ada_mxfp8_output_size = output_size


@dataclass
class _WeightSlot:
    storage: torch.Tensor
    query: _ProjectionWeights
    output_a: torch.Tensor
    output_b: _ProjectionWeights
    sinks: torch.Tensor
    ready: torch.cuda.Event
    used: torch.cuda.Event
    layer_id: int | None = None


def prefill_row_slices(
    decode: int, prefill: int, rank: int
) -> tuple[int, slice, slice]:
    """Return TP8 prefix length, absolute local rows, and prefill-relative rows.

    Reduce-scatter splits each quarter in two, so the combined bulk must
    contain a multiple of eight rows. Both members of a TP2 pair own the
    same rows and complementary query heads.
    """
    bulk = round_down(prefill, 8)
    prefix = decode + prefill - bulk
    rows_per_pair = bulk // 4
    start = prefix + (rank // 2) * rows_per_pair
    return (
        prefix,
        slice(start, start + rows_per_pair),
        slice(start - decode, start - decode + rows_per_pair),
    )


class PrefillRowParallel:
    """Host-resident TP2 weights with two device buffers shared by 20 layers."""

    NUM_ENCODER_LAYERS = 20

    def __init__(self) -> None:
        self.tp = get_tp_group()
        self.head_group = get_dsv41_prefill_head_group()
        self.rank = self.tp.rank_in_group
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.transfer = torch.cuda.Stream(device=self.device)
        self.host_weights: dict[int, torch.Tensor] = {}
        self.slots: list[_WeightSlot] = []
        # Initialize the NCCL communicator before profiling/capture.
        warmup = torch.ones(2, device=self.device)
        dist.reduce_scatter_tensor(
            torch.empty_like(warmup[:1]), warmup, group=self.head_group
        )
        logger.info_once(
            "V4.1 CED prefill attention: 4 row groups, 2 head ranks per group"
        )

    def prepare_weights(self, layer: DeepseekV41NativeMixedAttention) -> None:
        if (
            layer.wq_b.weight.shape != (1280, 4096)
            or layer.wo_b.weight.shape != (1024, 5120)
            or layer.wo_a.weight.shape != (1024, 4096)
            or layer.wo_a.weight.dtype != torch.bfloat16
            or layer.n_local_heads != 8
            or layer.wo_b.tp_size != 8
        ):
            raise ValueError(
                "Unsupported packed weights for V4.1 SM89 row-parallel prefill"
            )
        # The axes are those of the already packed checkpoint tensors.
        tensors = (
            (layer.wq_b.weight, 1),
            (layer.wq_b.weight_scale, 0),
            (layer.wo_a.weight, 0),
            (layer.wo_b.weight, 0),
            (layer.wo_b.weight_scale, 1),
            (layer.attn_sink[:8], 0),
        )
        sizes = [4 * value.numel() * value.element_size() for value, _ in tensors]
        slot_bytes = sum(sizes)
        host = torch.empty(slot_bytes, device="cpu", dtype=torch.uint8, pin_memory=True)
        if layer.layer_id in self.host_weights:
            # A checkpoint reload can replace a pinned source or a staged copy.
            self.transfer.synchronize()
            slot = self.slots[layer.layer_id % 2]
            if slot.layer_id == layer.layer_id:
                slot.used.synchronize()
                slot.layer_id = None
        self.host_weights[layer.layer_id] = host
        if not self.slots:
            arena = torch.empty(2 * slot_bytes, device=self.device, dtype=torch.uint8)
            for storage in arena.split(slot_bytes):
                views = []
                for buffer, (value, axis) in zip(storage.split(sizes), tensors):
                    shape = list(value.shape)
                    shape[axis] *= 4
                    views.append(buffer.view(value.dtype).view(shape))
                q, q_scale, a, b, b_scale, sinks = views
                self.slots.append(
                    _WeightSlot(
                        storage,
                        _ProjectionWeights(q, q_scale, 1280, 4096 * 4),
                        a.view(4, 1024, 4096),
                        _ProjectionWeights(b, b_scale, 1024 * 4, 5120),
                        sinks,
                        torch.cuda.Event(),
                        torch.cuda.Event(),
                    )
                )
        first_head_rank = (self.rank % 2) * 4
        for dest, (value, axis) in zip(host.split(sizes), tensors):
            raw = value.detach().contiguous().view(torch.uint8)
            full = torch.empty(
                (8 * raw.shape[0], *raw.shape[1:]),
                device=self.device,
                dtype=torch.uint8,
            )
            dist.all_gather_into_tensor(full, raw, group=self.tp.device_group)
            shards = full.view(value.dtype).view(8, *value.shape)
            packed = torch.cat(
                shards[first_head_rank : first_head_rank + 4].unbind(), dim=axis
            ).contiguous()
            dest.copy_(packed.view(torch.uint8).reshape(-1), non_blocking=True)
        torch.cuda.current_stream().synchronize()

    def _stage(self, layer_id: int) -> _WeightSlot:
        slot = self.slots[layer_id % 2]
        if slot.layer_id != layer_id:
            with torch.cuda.stream(self.transfer):
                if slot.layer_id is not None:
                    self.transfer.wait_event(slot.used)
                slot.storage.copy_(self.host_weights[layer_id], non_blocking=True)
                slot.ready.record()
            slot.layer_id = layer_id
        return slot

    @staticmethod
    def eligible(
        layer: DeepseekV41NativeMixedAttention, positions: torch.Tensor
    ) -> bool:
        if len(positions) < 2048:
            return False
        metadata = get_forward_context().attn_metadata
        if not isinstance(metadata, dict) or CED_METADATA_KEY not in metadata:
            return False
        swa = metadata.get(layer.swa_cache_layer.prefix)
        return (
            swa is not None
            and swa.num_prefill_tokens >= 2048
            and swa.num_decode_tokens + swa.num_prefill_tokens == len(positions)
            and swa.prefill_left_visible is None
            and swa.prefill_right_visible is None
        )

    def forward(
        self,
        layer: DeepseekV41NativeMixedAttention,
        hidden: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        weights = self._stage(layer.layer_id)
        torch.cuda.current_stream().wait_event(weights.ready)
        self._stage((layer.layer_id + 1) % self.NUM_ENCODER_LAYERS)
        meta = get_forward_context().attn_metadata
        assert isinstance(meta, dict)
        swa = meta[layer.swa_cache_layer.prefix]
        prefix, local_rows, swa_rows = prefill_row_slices(
            swa.num_decode_tokens, swa.num_prefill_tokens, self.rank
        )
        rows = local_rows.stop - local_rows.start
        cache = layer.swa_cache_layer.kv_cache
        cos_sin_cache = layer.rotary_emb.cos_sin_cache
        query_kv, score, indexer_weights = layer._run_parallel_input_projections(hidden)
        query_latent, query_scale, kv = layer._split_qkv_and_norm(query_kv)
        assert query_scale is None
        local_query = _query_slice(query_latent, local_rows)

        def project():
            q = layer.wq_b.quant_method.kernel.apply_weights(
                weights.query, local_query
            ).view(rows, 32, 512)
            # Every rank writes the complete SWA cache, then rotates just its local Q.
            fused_q_rope_swa_insert(
                q.new_empty((len(positions), 0, 512)),
                kv,
                positions,
                cos_sin_cache,
                cache,
                swa.slot_mapping,
            )
            return fused_q_rope_swa_insert(
                q,
                kv[local_rows],
                positions[local_rows],
                cos_sin_cache,
                cache,
                swa.slot_mapping[:0],
            )

        q, (index_query, index_scale, index_weights) = layer._prepare_query_and_indexer(
            project, query_latent, query_scale, score, indexer_weights, positions
        )
        if index_query is not None:
            assert layer.indexer is not None
            layer.indexer.indexer_op(
                hidden,
                (index_query, index_scale) if index_scale is not None else index_query,
                None,
                index_weights,
            )
        global_cache, global_slots = None, None
        if layer.compress_ratio:
            global_cache = layer._compressed_kv_cache()
            global_slots = layer._global_slots(
                meta[layer.compressed_cache_prefix], swa, local_rows
            )
        # Group-major output is consumed directly by wo_a, including inverse RoPE.
        grouped = q.new_empty((4, rows, 4096))
        layer._run_native(
            q,
            cache,
            global_cache,
            swa.prefill_swa_indices[swa_rows],
            global_slots,
            grouped.view_as(q),
            positions[local_rows],
            grouped,
            0,
            sinks=weights.sinks,
        )
        projected = torch.einsum("gtd,grd->tgr", grouped, weights.output_a).reshape(
            rows, 4096
        )
        partial = layer.wo_b.quant_method.kernel.apply_weights(
            weights.output_b, projected
        )
        weights.used.record()
        local = partial.new_empty((rows // 2, 5120))
        dist.reduce_scatter_tensor(local, partial, group=self.head_group)
        full = partial.new_empty((len(positions), 5120))
        dist.all_gather_into_tensor(full[prefix:], local, group=self.tp.device_group)
        if prefix:
            full[:prefix].copy_(
                _tp8_prefix(layer, query_latent, kv, positions, cache, swa, prefix)
            )
        return full


def _query_slice(
    qr: torch.Tensor | QuantizedActivation, rows: slice
) -> torch.Tensor | QuantizedActivation:
    if isinstance(qr, QuantizedActivation):
        data = qr.data[rows]
        return replace(
            qr,
            data=data,
            scale=qr.scale[rows],
            orig_shape=torch.Size((data.shape[0], qr.orig_shape[-1])),
        )
    return qr[rows]


def _tp8_prefix(
    layer: DeepseekV41NativeMixedAttention,
    qr: torch.Tensor | QuantizedActivation,
    kv: torch.Tensor,
    positions: torch.Tensor,
    cache: torch.Tensor,
    swa: DeepseekSparseSWAMetadata,
    count: int,
) -> torch.Tensor:
    # The SWA builder orders decode rows before prefill rows. Use forward_mqa's
    # normal indexer, cache and grouped-output handling for this leading range.
    prefix = slice(0, count)
    edge = count - swa.num_decode_tokens
    q = layer._wq_b_proj(_query_slice(qr, prefix)).view(count, 8, 512)
    q = fused_q_rope_swa_insert(
        q,
        kv[prefix],
        positions[prefix],
        layer.rotary_emb.cos_sin_cache,
        cache,
        swa.slot_mapping[:0],
    )
    output = torch.empty_like(q)
    layer.forward_mqa(q, kv[prefix], positions[prefix], output, prefill_limit=edge)
    return layer._o_proj(output, positions[prefix])
