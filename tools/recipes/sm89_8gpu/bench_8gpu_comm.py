# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""8-GPU dual-4-switch P2P matrix + NCCL vs b12x.comm.pcie AllReduce benchmark.

Usage:
    PYTHONPATH=$FLASHINFER_DIR:$FLASHINFER_DIR/flashinfer/experimental \
    torchrun --nproc_per_node=8 tools/recipes/sm89_8gpu/bench_8gpu_comm.py \
        --modes bf16 i8_ring i6_ring
"""

from __future__ import annotations

import argparse
import os

import torch
import torch.distributed as dist


def _measure_p2p_matrix(world_size: int) -> None:
    """Measure pairwise unidirectional P2P bandwidth (32 MiB copy) from rank 0."""
    nbytes = 32 * 1024 * 1024
    bufs = [
        torch.empty(nbytes, dtype=torch.uint8, device=f"cuda:{i}")
        for i in range(world_size)
    ]
    print("\n=== Pairwise P2P Bandwidth Matrix (GB/s, 32 MiB copy) ===")
    header = "src\\dst " + " ".join(f"{j:6d}" for j in range(world_size))
    print(header)
    for i in range(world_size):
        row = []
        torch.accelerator.set_device_index(i)
        for j in range(world_size):
            if i == j:
                row.append("   -  ")
                continue
            if not torch.cuda.can_device_access_peer(i, j):
                row.append(" NO_P2P")
                continue
            for _ in range(3):
                bufs[j].copy_(bufs[i], non_blocking=True)
            torch.accelerator.synchronize(i)
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(10):
                bufs[j].copy_(bufs[i], non_blocking=True)
            e.record()
            torch.accelerator.synchronize(i)
            gbps = (10 * nbytes) / (s.elapsed_time(e) * 1e-3) / 1e9
            row.append(f"{gbps:6.1f}")
        print(f"GPU {i:2d}  " + " ".join(row))
    del bufs
    torch.accelerator.empty_cache()


def _bench_us(
    fn, device: torch.device, iters: int = 40, warmup: int = 10
) -> tuple[float, float, float]:
    for _ in range(warmup):
        fn()
    torch.accelerator.synchronize(device)
    dist.barrier()
    ts = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.accelerator.synchronize(device)
        ts.append(s.elapsed_time(e) * 1000.0)
    ts.sort()
    return ts[len(ts) // 2], ts[len(ts) // 10], ts[int(len(ts) * 0.9)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["bf16", "i8_ring", "i6_ring"],
        help="b12x Hier4x2DmaAllReduce modes to benchmark vs NCCL",
    )
    parser.add_argument(
        "--tokens",
        nargs="+",
        type=int,
        default=[1, 4, 8, 16, 32, 64, 512, 1024, 4096, 8192],
    )
    parser.add_argument("--hidden", type=int, default=5120)
    parser.add_argument("--skip-p2p-matrix", action="store_true")
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.accelerator.set_device_index(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    dist.init_process_group("nccl", device_id=device)
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    if rank == 0 and not args.skip_p2p_matrix:
        _measure_p2p_matrix(world_size)
    dist.barrier()

    from b12x.comm.pcie._dma_preparation import (
        plan as dma_plan,
    )
    from b12x.comm.pcie._dma_preparation import (
        prepared_call,
        query_from_runtime,
    )
    from b12x.comm.pcie.pcie_dma import Hier4x2DmaAllReduce, PCIeDmaAllReduce
    from b12x.preparation import PreparationSession

    max_bytes = max(args.tokens) * args.hidden * 2
    ring_cls = Hier4x2DmaAllReduce if world_size == 8 else PCIeDmaAllReduce

    if rank == 0:
        print(f"\n=== TP{world_size} AllReduce Benchmark (H={args.hidden}, BF16) ===")
        hdr = f"{'M':>5} {'Bytes':>9} | {'NCCL(us)':>10}"
        for mode in args.modes:
            hdr += f" | {mode + '(us)':>10} {'speedup':>7} {'cos':>8}"
        print(hdr)

    # Prepare one b12x communicator per requested mode
    comms = {}
    for mode in args.modes:
        fp8 = None if mode == "bf16" else mode
        ring = ring_cls(
            exchange_group=dist.group.WORLD,
            device=device,
            max_bytes=max_bytes,
            fp8=fp8,
        )
        sess = PreparationSession(device=device, autotune=False)
        q = query_from_runtime(ring, surface="DmaAllReduce.all_reduce", call={})
        prime_in = torch.zeros(world_size * 128, dtype=torch.bfloat16, device=device)
        prime_out = torch.empty_like(prime_in)
        decl = dma_plan(q, runtime=ring)
        req = decl.request(
            name=f"bench-{mode}",
            prepare_call=lambda st, _i=prime_in, _o=prime_out: prepared_call(
                st, inp=_i, out=_o
            ),
        )
        res = sess.prepare((req,))
        comms[mode] = (ring, sess, res, decl)
    torch.accelerator.synchronize(device)
    dist.barrier()

    try:
        for m in args.tokens:
            torch.manual_seed(1000 + rank)
            inp = (
                torch.randn((m, args.hidden), dtype=torch.bfloat16, device=device) * 0.1
            ).contiguous()
            ref = inp.float()
            dist.all_reduce(ref)

            nccl_buf = inp.clone()

            def run_nccl(buf=nccl_buf, src=inp):
                buf.copy_(src)
                dist.all_reduce(buf)

            nccl_med, _, _ = _bench_us(run_nccl, device)
            line = f"{m:5d} {inp.nbytes:9d} | {nccl_med:10.1f}"

            for mode in args.modes:
                ring, sess, _, decl = comms[mode]
                out = torch.empty_like(inp)
                ring.all_reduce(inp, plan=decl, out=out)
                torch.accelerator.synchronize(device)
                cos = torch.nn.functional.cosine_similarity(
                    out.float().flatten(), ref.flatten(), dim=0
                ).item()
                # Also verify CUDA Graph replay at M=8
                if m == 8:
                    g_in = inp.clone()
                    g_out = torch.empty_like(inp)
                    g = torch.cuda.CUDAGraph()
                    with sess.capture(), torch.cuda.graph(g):
                        ring.all_reduce(g_in, plan=decl, out=g_out)
                    g_in.neg_()
                    g.replay()
                    torch.accelerator.synchronize(device)
                    cg_cos = torch.nn.functional.cosine_similarity(
                        g_out.float().flatten(), (-ref).flatten(), dim=0
                    ).item()
                    assert cg_cos > 0.99, f"CG replay mismatch for {mode}: {cg_cos}"

                med, _, _ = _bench_us(
                    lambda _r=ring, _d=decl, _i=inp, _o=out: _r.all_reduce(
                        _i, plan=_d, out=_o
                    ),
                    device,
                )
                line += f" | {med:10.1f} {nccl_med / med:6.2f}x {cos:8.5f}"
            if rank == 0:
                print(line)
    finally:
        for ring, sess, res, _ in comms.values():
            res.close()
            sess.close()
            ring.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
