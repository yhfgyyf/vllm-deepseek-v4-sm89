# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V4.1 prefill exchanges within contiguous TP subgroups.

The caller packs equal-sized token blocks in subgroup-rank order. It owns
the zigzag permutation, tail padding, and any leading unsharded decodes.
The exchanges operate inside the attention custom op on the current stream.
"""

import torch
import torch.distributed as dist

from vllm.distributed.parallel_state import GroupCoordinator, get_shardq_group


def _active_group() -> GroupCoordinator:
    group = get_shardq_group()
    if group is None:
        raise RuntimeError("V4.1 ShardQ exchange outside an active target TP subgroup")
    return group


def _exchange(send: torch.Tensor, group: GroupCoordinator) -> torch.Tensor:
    # The leading dimension is the peer index. NCCL's equal-size path
    # needs neither a per-call counts tensor nor any host synchronization.
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, group=group.device_group)
    return recv


def q_to_tokens(q: torch.Tensor) -> torch.Tensor:
    """Exchange `[G*T,H,D]` for `[T,G*H,D]`, with heads in TP rank order."""
    group = _active_group()
    g = group.world_size
    rows, heads, dim = q.shape
    if rows % g or not q.is_contiguous():
        raise ValueError("ShardQ needs contiguous Q with equal token blocks")
    recv = _exchange(q.view(g, rows // g, heads, dim), group)
    return recv.transpose(0, 1).contiguous().view(rows // g, g * heads, dim)


def grouped_to_heads(out: torch.Tensor) -> torch.Tensor:
    """Exchange the FlashInfer store `[G,T,4096]` for `[G*T,8,512]`."""
    group = _active_group()
    g, rows, width = out.shape
    if g != group.world_size or width != 4096 or not out.is_contiguous():
        raise ValueError("Expected contiguous V4.1 grouped output [G,T,4096]")
    return _exchange(out, group).view(g * rows, 8, 512)
