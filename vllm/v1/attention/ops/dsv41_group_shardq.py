# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Group-local ShardQ for native DeepSeek-V4.1 sparse prefill.

Uses vLLM's per-request zigzag algorithm (#63956). The native indexer and
SWA metadata builders see separate KV-cache groups. They derive the same
immutable plan from the common CPU request boundaries. No layer makes a
routing decision based on the values of a GPU tensor.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.parallel_state import get_shardq_group
from vllm.platforms import current_platform
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import max_decode_query_len
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.attention.ops.shardq import zigzag_split

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.attention.backend import CommonAttentionMetadata


class NativeSplit(NamedTuple):
    num_decode_tokens: int
    token_ids: np.ndarray
    num_tokens_per_rank: np.ndarray
    rank: int

    @property
    def local_token_ids(self) -> np.ndarray:
        start = int(self.num_tokens_per_rank[: self.rank].sum())
        return self.token_ids[start : start + int(self.num_tokens_per_rank[self.rank])]


def build_native_split(
    cm: "CommonAttentionMetadata", config: "VllmConfig"
) -> NativeSplit | None:
    group = get_shardq_group()
    if group is None or not config.attention_config.sparse_mla_shard_q:
        return None
    if cm.causal is not True or not current_platform.is_device_capability(89):
        return None
    if config.compilation_config.cudagraph_mode.mixed_mode() == CUDAGraphMode.FULL:
        return None
    min_tokens = config.attention_config.sparse_mla_shard_q_min_tokens
    if cm.num_actual_tokens < min_tokens:
        return None
    nd, nprefill, decode, prefill = split_decodes_and_prefills(
        cm, decode_threshold=max_decode_query_len(config)
    )
    if not nprefill or prefill < min_tokens:
        return None
    topk = config.model_config.hf_text_config.index_topk
    # Native layers use compression ratios 1 and 2. The latter can still
    # take the direct short-context fill at 2*topk + 1. Keep the original
    # layout across every top-k producer and consumer in that case.
    if cm.max_seq_len // 2 <= topk:
        return None
    seq = cm.seq_lens_cpu_upper_bound
    if seq is None or int(seq[nd : cm.num_reqs].max()) <= topk:
        return None
    lens = cm.query_start_loc_cpu[nd : cm.num_reqs + 1].diff().numpy()
    if int(lens.sum()) != prefill or np.any(lens < 0):
        return None
    ids, counts = zigzag_split(lens, group.world_size)
    # Keep all ranks on the native prefill kernel above its small-row cutoff.
    if counts.min() <= 32:
        return None
    return NativeSplit(decode, ids, counts, group.rank_in_group)


def upload_indices(
    split: NativeSplit, query_start_loc_cpu: torch.Tensor, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-step CPU staging, following #66052, safe across async builds."""
    nd = split.num_decode_tokens
    ids = np.concatenate((np.arange(nd), split.local_token_ids + nd)).astype(np.int32)
    starts = torch.searchsorted(
        torch.from_numpy(ids), query_start_loc_cpu, out_int32=True
    )
    return async_tensor_h2d(ids, device), starts


@dataclass
class NativeRoute:
    group_size: int
    rank: int
    decode: int
    rows: int
    padded: int
    pack: torch.Tensor
    unpack: torch.Tensor
    local: torch.Tensor
    full: torch.Tensor


def upload_route(split: NativeSplit, device: torch.device) -> NativeRoute:
    # Each all-to-all needs equal-size messages. Repeat row zero only in
    # unused send slots. Local attention sees real rows only. Unpack omits
    # pads, so no duplicate writes can land in the original result.
    counts = split.num_tokens_per_rank
    g, padded = len(counts), int(counts.max())
    nd, rank = split.num_decode_tokens, split.rank
    ids = split.token_ids
    block = np.zeros((g, padded), dtype=np.int32)
    restore = np.empty(len(ids), dtype=np.int32)
    offset = 0
    for peer, length in enumerate(counts):
        owned = ids[offset : offset + length]
        block[peer, :length] = owned
        restore[owned] = peer * padded + np.arange(length)
        offset += length
    # One H2D upload for all four views, with fresh staging on each step.
    packed = np.concatenate(
        (block.ravel(), restore, split.local_token_ids + nd), dtype=np.int32
    )
    buf = async_tensor_h2d(packed, device)
    rows = int(counts[rank])
    pack, unpack, full = buf.split([g * padded, len(ids), rows])
    return NativeRoute(
        group_size=g,
        rank=rank,
        decode=nd,
        rows=rows,
        padded=padded,
        pack=pack,
        unpack=unpack,
        local=pack.view(g, padded)[rank, :rows],
        full=full,
    )
