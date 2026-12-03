# 8× RTX 4090 48GB (SM89, Dual-4-Switch) DeepSeek-V4.1-Flash Runbook

Turnkey setup and A/B benchmarking for `DeepSeek-V4.1-Flash-1017` on 8× unlocked
RTX 4090 48GB (128 SMs, 2× FP8/BF16 Tensor Core compute) connected via dual
4-GPU PCIe switches with P2P unlocked.

## 1. Host PCIe & P2P Tuning (once per reboot)

```bash
sudo bash tools/recipes/sm89_8gpu/tune_pcie_host.sh
```

Verify `nvidia-smi topo -m` shows two 4-GPU switch groups (`PIX`/`PXB`) and
`P2P accessible pairs: 56 / 56` in Step 2.

## 2. Environment Setup & P2P/AllReduce Verification

```bash
bash tools/recipes/sm89_8gpu/setup_env.sh /path/to/flashinfer-sm89

# Measure 8x8 P2P bandwidth matrix + NCCL vs b12x Hier4x2 CE-DMA AllReduce:
PYTHONPATH=/path/to/flashinfer-sm89:/path/to/flashinfer-sm89/flashinfer/experimental \
torchrun --nproc_per_node=8 tools/recipes/sm89_8gpu/bench_8gpu_comm.py \
  --modes bf16 i8_ring i6_ring
```

## 3. Serve & A/B Benchmark DeepSeek-V4.1-Flash-1017

```bash
# A) Baseline:
MODEL=/path/to/DeepSeek-V4.1-Flash-1017 PROFILE=baseline \
  bash tools/recipes/sm89_8gpu/run_dsv41_ab.sh

# B) Full SM89 Extreme Stack (Phase 1 + Phase 2):
MODEL=/path/to/DeepSeek-V4.1-Flash-1017 PROFILE=extreme \
  bash tools/recipes/sm89_8gpu/run_dsv41_ab.sh

# C) Full SM89 Extreme Stack + Row-Sharded Encoder Attention (layers 0..19):
MODEL=/path/to/DeepSeek-V4.1-Flash-1017 PROFILE=extreme_rs \
  bash tools/recipes/sm89_8gpu/run_dsv41_ab.sh
```

Then benchmark serving latency & throughput against `http://127.0.0.1:8000`:

```bash
vllm bench serve \
  --model /path/to/DeepSeek-V4.1-Flash-1017 \
  --dataset-name random \
  --random-input-len 8192 \
  --random-output-len 512 \
  --max-concurrency 8 \
  --num-prompts 32
```

## Environment Variable Summary (All Opt-In, Default `0`)

| Variable | Effect |
| --- | --- |
| `VLLM_DEEPSEEK_V41_B12X=1` | Enables `b12x` SM89 Sparse MLA (Prefill BF16 + Decode FP8), fused mHC (`pre` + `post_pre`), MXFP8 Decode linear, and Decode MoE |
| `VLLM_DSV41_SM89_FAST_MXFP8=1` | Enables SM89 CUDA PTX MXFP8 GEMM (`270-281 TF` prefill + Split-K small-M) |
| `VLLM_DSV41_SM89_FAST_INDEXER=1` | Enables SM89 8Q/CTA FP8-MMA MXFP4 Sparse Indexer (`238-242 TF`, CTA causal skip) |
| `VLLM_DSV41_SM89_B12X_INDEXER_DECODE=1` | Enables `b12x` SM89 fused decode indexer+TopK with device `active_width` (`49 us @ 64K`) |
| `VLLM_DSV41_SM89_W4A8_MOE=1` | Enables SM89 native single-layout W4A8 MXFP4 MoE (`223 TF` EP8 prefill + shared `b12x` decode) |
| `VLLM_DSV41_SM89_MOE_CSF=1` | Enables lossless 1-bit CSF scale compression (`5.81x`, saves `1.76 GB/GPU` + faster decode) |
| `VLLM_DSV41_SM89_B12X_PCIE_AR=1` | Enables `b12x.comm.pcie.Hier4x2DmaAllReduce` dual-4-switch CE-DMA AllReduce |
| `VLLM_DSV41_SM89_PCIE_AR_MODE=bf16\|i8_ring\|i6_ring` | Selects CE-DMA wire codec (`bf16` lossless default, or compressed ring) |
| `VLLM_DSV41_SM89_RS_ATTN=1` | Enables Row-Sharded Encoder Attention (layers 0..19, replicated 64H on 1/8 token shards) |
