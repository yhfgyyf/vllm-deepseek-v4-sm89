# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM89/SM120 dual-4-switch PCIe CE-DMA AllReduce backed by b12x.comm.pcie."""

from __future__ import annotations

from contextlib import contextmanager, suppress
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm import envs
from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

_SUPPORTED_WORLD_SIZES = (2, 4, 8)
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
_VALID_MODES = (
    "auto",
    "bf16",
    "ring",
    "ag",
    "a2a",
    "i6_ring",
    "i8",
    "i8_ring",
    "mx_ring",
)


def _import_b12x_pcie_dma():
    try:
        from b12x.comm.pcie._dma_preparation import (
            plan as dma_plan,
        )
        from b12x.comm.pcie._dma_preparation import (
            prepared_call,
            query_from_runtime,
        )
        from b12x.comm.pcie.pcie_dma import Hier4x2DmaAllReduce, PCIeDmaAllReduce
        from b12x.preparation import PreparationSession

        return (
            Hier4x2DmaAllReduce,
            PCIeDmaAllReduce,
            dma_plan,
            prepared_call,
            query_from_runtime,
            PreparationSession,
        )
    except ImportError:
        from flashinfer.experimental.b12x.comm.pcie._dma_preparation import (
            plan as dma_plan,
        )
        from flashinfer.experimental.b12x.comm.pcie._dma_preparation import (
            prepared_call,
            query_from_runtime,
        )
        from flashinfer.experimental.b12x.comm.pcie.pcie_dma import (
            Hier4x2DmaAllReduce,
            PCIeDmaAllReduce,
        )
        from flashinfer.experimental.b12x.preparation import PreparationSession

        return (
            Hier4x2DmaAllReduce,
            PCIeDmaAllReduce,
            dma_plan,
            prepared_call,
            query_from_runtime,
            PreparationSession,
        )


def _check_full_p2p(device: torch.device, world_size: int) -> bool:
    """Return True if this GPU can peer-access all other ranks on the node."""
    local_idx = (
        device.index
        if device.index is not None
        else torch.accelerator.current_device_index()
    )
    count = torch.accelerator.device_count()
    if count < world_size:
        return False
    for peer in range(world_size):
        if peer == local_idx:
            continue
        if not torch.cuda.can_device_access_peer(local_idx, peer):
            return False
    return True


class B12xPcieAllReduce:
    """vLLM TP AllReduce wrapper using `b12x.comm.pcie.Hier4x2DmaAllReduce`.

    Designed for 8x SM89 (RTX 4090 48GB) dual-4-GPU PCIe switch servers with
    P2P unlocked: uses Copy-Engine DMA (`hier4x2` 4+4 hierarchy) to avoid SM
    contention and the SM89 BAR1 multi-target write-combining cliff.
    """

    def __init__(
        self,
        group: ProcessGroup,
        device: int | str | torch.device,
        *,
        max_bytes: int | None = None,
        mode: str | None = None,
    ) -> None:
        self.disabled = True
        self.group = group
        self.device = torch.device(device)
        self.world_size = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.max_bytes = int(
            envs.VLLM_DSV41_SM89_PCIE_AR_MAX_BYTES if max_bytes is None else max_bytes
        )
        raw_mode = (
            (envs.VLLM_DSV41_SM89_PCIE_AR_MODE if mode is None else mode)
            .strip()
            .lower()
        )
        if raw_mode not in _VALID_MODES:
            logger.warning_once(
                "Invalid VLLM_DSV41_SM89_PCIE_AR_MODE=%r; expected one of %s.",
                raw_mode,
                _VALID_MODES,
            )
            return
        self.mode = raw_mode
        self._ring: Any | None = None
        self._session: Any | None = None
        self._prep_result: Any | None = None
        self._ar_plan: Any | None = None

        if not current_platform.is_cuda():
            return
        if self.world_size not in _SUPPORTED_WORLD_SIZES:
            logger.warning_once(
                "B12xPcieAllReduce supports world_size in %s, got %d; disabled.",
                _SUPPORTED_WORLD_SIZES,
                self.world_size,
            )
            return
        if not all(in_the_same_node_as(group, source_rank=0)):
            logger.warning_once(
                "B12xPcieAllReduce requires a single-node TP group; disabled."
            )
            return
        if not _check_full_p2p(self.device, self.world_size):
            logger.warning_once(
                "B12xPcieAllReduce requires P2P peer access across all %d GPUs "
                "(apply P2P unlock + tools/recipes/sm89_8gpu/tune_pcie_host.sh); "
                "falling back to default AllReduce.",
                self.world_size,
            )
            return

        try:
            (
                hier_cls,
                dma_cls,
                dma_plan,
                prepared_call,
                query_from_runtime,
                session_cls,
            ) = _import_b12x_pcie_dma()
        except ImportError:
            logger.warning_once(
                "VLLM_DSV41_SM89_B12X_PCIE_AR=1 requested, but b12x.comm.pcie "
                "is not importable; falling back to default AllReduce."
            )
            return

        fp8_arg = None if self.mode in ("auto", "bf16") else self.mode
        ring_cls = hier_cls if self.world_size == 8 else dma_cls
        try:
            ring = ring_cls(
                exchange_group=group,
                device=self.device,
                max_bytes=self.max_bytes,
                fp8=fp8_arg,
            )
            session = session_cls(device=self.device, autotune=False)
            query = query_from_runtime(ring, surface="DmaAllReduce.all_reduce", call={})
            prime_inp = torch.zeros(
                self.world_size * 128, dtype=torch.bfloat16, device=self.device
            )
            prime_out = torch.empty_like(prime_inp)
            declaration = dma_plan(query, runtime=ring)
            request = declaration.request(
                name="vllm-b12x-pcie-dma-ar",
                prepare_call=lambda state: prepared_call(
                    state, inp=prime_inp, out=prime_out
                ),
            )
            prep_result = session.prepare((request,))
            torch.accelerator.synchronize(self.device)
        except Exception as exc:
            logger.warning_once(
                "Failed to initialize B12xPcieAllReduce (world_size=%d, mode=%s): "
                "%s; falling back to default AllReduce.",
                self.world_size,
                self.mode,
                exc,
            )
            return

        self._ring = ring
        self._session = session
        self._prep_result = prep_result
        self._ar_plan = declaration
        self.disabled = False
        logger.info_once(
            "Initialized B12xPcieAllReduce (%s, world_size=%d, mode=%s, max_bytes=%d).",
            ring_cls.__name__,
            self.world_size,
            self.mode,
            self.max_bytes,
        )

    def should_use(self, inp: torch.Tensor) -> bool:
        if (
            self.disabled
            or self._ring is None
            or self._ar_plan is None
            or not inp.is_cuda
            or not inp.is_contiguous()
            or inp.dtype not in _SUPPORTED_DTYPES
        ):
            return False
        numel = inp.numel()
        if numel == 0 or (numel % (self.world_size * 8)) != 0:
            return False
        return inp.nbytes <= self.max_bytes

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        assert self._ring is not None and self._ar_plan is not None
        out = torch.empty_like(inp)
        return self._ring.all_reduce(inp, plan=self._ar_plan, out=out)

    @contextmanager
    def capture(self):
        if self.disabled or self._session is None:
            yield
            return
        with self._session.capture():
            yield

    def destroy(self) -> None:
        self.disabled = True
        if self._prep_result is not None:
            with suppress(Exception):
                self._prep_result.close()
            self._prep_result = None
        if self._session is not None:
            with suppress(Exception):
                self._session.close()
            self._session = None
        if self._ring is not None:
            with suppress(Exception):
                self._ring.close()
            self._ring = None
        self._ar_plan = None
