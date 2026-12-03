# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""JIT-compiled SM89 FP8-MMA MXFP4 sparse indexer kernels for DeepSeek-V4.1."""

from __future__ import annotations

import functools
import os
from typing import Any

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <limits>

namespace {

constexpr int IDX_Q_TILE = 8;
constexpr int IDX_BN = 64;
constexpr int IDX_STAGES = 2;
constexpr int CAND_BLOCK_SIZE = 8;

__device__ __forceinline__ void e2m1x8_to_e4m3x8(
    uint32_t packed,
    uint32_t& b0,
    uint32_t& b1
) {
    constexpr uint32_t LUT_LO = 0x3C383000u;
    constexpr uint32_t LUT_HI = 0x4C484440u;
    uint32_t sel0 = packed & 0x00007777u;
    uint32_t mag0;
    asm("prmt.b32 %0, %1, %2, %3;"
        : "=r"(mag0) : "r"(LUT_LO), "r"(LUT_HI), "r"(sel0));
    uint32_t s0 =
        ((packed & 0x00000008u) << 4) |
        ((packed & 0x00000080u) << 8) |
        ((packed & 0x00000800u) << 12) |
        ((packed & 0x00008000u) << 16);
    b0 = mag0 | s0;

    uint32_t hi = packed >> 16;
    uint32_t sel1 = hi & 0x00007777u;
    uint32_t mag1;
    asm("prmt.b32 %0, %1, %2, %3;"
        : "=r"(mag1) : "r"(LUT_LO), "r"(LUT_HI), "r"(sel1));
    uint32_t s1 =
        ((hi & 0x00000008u) << 4) |
        ((hi & 0x00000080u) << 8) |
        ((hi & 0x00000800u) << 12) |
        ((hi & 0x00008000u) << 16);
    b1 = mag1 | s1;
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 23);
}

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async16_cg(void* dst, const void* src, bool pred) {
    uint32_t smem_addr = smem_u32(dst);
    int src_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(src), "r"(src_bytes)
    );
}

__device__ __forceinline__ void cp_async4_ca(void* dst, const void* src, bool pred) {
    uint32_t smem_addr = smem_u32(dst);
    int src_bytes = pred ? 4 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
        :: "r"(smem_addr), "l"(src), "r"(src_bytes)
    );
}

__device__ __forceinline__ void load_q_warp(
    const uint8_t* __restrict__ q_val,
    const uint8_t* __restrict__ q_sc,
    const float* __restrict__ weights,
    int64_t qv_stride_row,
    int64_t qv_stride_head,
    int64_t qs_stride_row,
    int64_t qs_stride_head,
    int64_t weight_stride_row,
    int q_idx,
    int r0,
    int t,
    uint32_t q_frag[2][4][4],
    float qs0[2][4],
    float qs1[2][4],
    float hw0[2],
    float hw1[2]
) {
    #pragma unroll
    for (int ht = 0; ht < 2; ++ht) {
        int h0 = ht * 16 + r0;
        int h1 = h0 + 8;
        hw0[ht] = weights[(int64_t)q_idx * weight_stride_row + h0];
        hw1[ht] = weights[(int64_t)q_idx * weight_stride_row + h1];
        const uint8_t* qv0 = q_val + (int64_t)q_idx * qv_stride_row + h0 * qv_stride_head;
        const uint8_t* qv1 = q_val + (int64_t)q_idx * qv_stride_row + h1 * qv_stride_head;
        const uint8_t* qsp0 = q_sc + (int64_t)q_idx * qs_stride_row + h0 * qs_stride_head;
        const uint8_t* qsp1 = q_sc + (int64_t)q_idx * qs_stride_row + h1 * qs_stride_head;
        #pragma unroll
        for (int kg = 0; kg < 4; ++kg) {
            qs0[ht][kg] = ue8m0_to_f32(qsp0[kg]);
            qs1[ht][kg] = ue8m0_to_f32(qsp1[kg]);
            uint32_t lo0 = *reinterpret_cast<const uint16_t*>(qv0 + kg * 16 + t * 2);
            uint32_t hi0 = *reinterpret_cast<const uint16_t*>(qv0 + kg * 16 + 8 + t * 2);
            e2m1x8_to_e4m3x8(lo0 | (hi0 << 16), q_frag[ht][kg][0], q_frag[ht][kg][2]);

            uint32_t lo1 = *reinterpret_cast<const uint16_t*>(qv1 + kg * 16 + t * 2);
            uint32_t hi1 = *reinterpret_cast<const uint16_t*>(qv1 + kg * 16 + 8 + t * 2);
            e2m1x8_to_e4m3x8(lo1 | (hi1 << 16), q_frag[ht][kg][1], q_frag[ht][kg][3]);
        }
    }
}

struct IdxSmem {
    uint8_t k_val[IDX_STAGES][IDX_BN * 64];
    uint8_t k_sc[IDX_STAGES][IDX_BN * 4];
    uint8_t k_valid[IDX_STAGES][IDX_BN];
    int cta_bounds[2];  // [0] = min_start, [1] = max_end
};

// =========================================================================
// 1. Multi-Query (8Q/CTA) Dense Prefill FP8-MMA Kernel
// All 8 warps share 1 paged K tile [64 keys] via 2-stage cp.async in SMEM.
// Skips tiles entirely outside [min_start, max_end) of the 8 queries.
// =========================================================================
template <int PAGE_SIZE>
__global__ void __launch_bounds__(256, 2)
sm89_mq_prefill_dense_indexer_kernel(
    const uint8_t* __restrict__ q_val,
    const uint8_t* __restrict__ q_sc,
    const uint8_t* __restrict__ k_cache,
    const float* __restrict__ weights,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ row_starts,
    const int32_t* __restrict__ row_ends,
    const int32_t* __restrict__ cu_seq_lens,
    const int32_t* __restrict__ token_to_seq,
    float* __restrict__ logits,
    int64_t qv_stride_row,
    int64_t qv_stride_head,
    int64_t qs_stride_row,
    int64_t qs_stride_head,
    int64_t weight_stride_row,
    int64_t block_table_stride,
    int64_t cache_block_stride,
    int64_t logits_stride_row,
    int block_table_width,
    int num_cache_blocks,
    int rows,
    int width,
    int tiles_per_cta
) {
    __shared__ __align__(128) IdxSmem smem;

    int q_base = blockIdx.x * IDX_Q_TILE;
    int s_block = blockIdx.y;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;  // 0..7
    int lane_id = tid & 31;
    int r0 = lane_id >> 2;   // 0..7
    int t = lane_id & 3;     // 0..3

    int q_idx = q_base + warp_id;
    bool q_valid = q_idx < rows;
    int q_start = 0;
    int q_end = 0;
    if (q_valid) {
        q_start = row_starts[q_idx];
        q_end = row_ends[q_idx];
        if (q_end <= q_start) {
            q_start = width;
            q_end = 0;
        }
    }

    // Compute CTA-wide active column span [cta_min_start, cta_max_end)
    if (tid == 0) {
        int mn = width;
        int mx = 0;
        for (int w = 0; w < IDX_Q_TILE; ++w) {
            int qi = q_base + w;
            if (qi < rows) {
                int s = row_starts[qi];
                int e = row_ends[qi];
                if (e > s) {
                    if (s < mn) mn = s;
                    if (e > mx) mx = e;
                }
            }
        }
        smem.cta_bounds[0] = max(0, min(mn, width));
        smem.cta_bounds[1] = max(0, min(mx, width));
    }
    __syncthreads();
    int cta_min_start = smem.cta_bounds[0];
    int cta_max_end = smem.cta_bounds[1];

    int total_tiles = (width + IDX_BN - 1) / IDX_BN;
    int start_tile = s_block * tiles_per_cta;
    int end_tile = min(total_tiles, start_tile + tiles_per_cta);
    if (start_tile >= end_tile) return;

    int active_first_tile = max(start_tile, cta_min_start / IDX_BN);
    int active_last_tile = min(end_tile, (cta_max_end + IDX_BN - 1) / IDX_BN);
    if (cta_min_start >= cta_max_end) {
        active_first_tile = end_tile;
        active_last_tile = end_tile;
    }

    // Fast -inf fill for all tiles outside [active_first_tile, active_last_tile)
    const float neg_inf = -INFINITY;
    if (q_valid) {
        for (int tile = start_tile; tile < active_first_tile; ++tile) {
            int c0 = tile * IDX_BN + lane_id * 2;
            if (c0 < width) logits[(int64_t)q_idx * logits_stride_row + c0] = neg_inf;
            if (c0 + 1 < width) logits[(int64_t)q_idx * logits_stride_row + c0 + 1] = neg_inf;
        }
        for (int tile = max(active_last_tile, active_first_tile); tile < end_tile; ++tile) {
            int c0 = tile * IDX_BN + lane_id * 2;
            if (c0 < width) logits[(int64_t)q_idx * logits_stride_row + c0] = neg_inf;
            if (c0 + 1 < width) logits[(int64_t)q_idx * logits_stride_row + c0 + 1] = neg_inf;
        }
    }

    if (active_first_tile >= active_last_tile) return;

    // Load Q[32, 128] into registers once for this warp
    uint32_t q_frag[2][4][4];
    float qs0[2][4], qs1[2][4];
    float hw0[2], hw1[2];
    if (q_valid) {
        load_q_warp(
            q_val, q_sc, weights,
            qv_stride_row, qv_stride_head, qs_stride_row, qs_stride_head,
            weight_stride_row, q_idx, r0, t,
            q_frag, qs0, qs1, hw0, hw1
        );
    }

    int k_row = tid >> 2;  // 0..63
    int k_c16 = tid & 3;   // 0..3
    constexpr int PAGE_SHIFT = (PAGE_SIZE == 64) ? 6 : 7;
    constexpr int PAGE_MASK = PAGE_SIZE - 1;

    auto issue_k_tile = [&](int tile_idx, int stage) {
        int col = tile_idx * IDX_BN + k_row;
        bool valid = (col < width) && (col >= cta_min_start) && (col < cta_max_end);
        int64_t pb = -1;
        int boff = 0;
        if (valid) {
            int64_t req = static_cast<int64_t>(token_to_seq[col]);
            int token = col - cu_seq_lens[req];
            int lb = token >> PAGE_SHIFT;
            boff = token & PAGE_MASK;
            if (token >= 0 && lb < block_table_width) {
                pb = static_cast<int64_t>(block_tables[req * block_table_stride + lb]);
                valid = (pb >= 0) && (pb < num_cache_blocks);
            } else {
                valid = false;
            }
        }
        const uint8_t* val_src = valid
            ? (k_cache + pb * cache_block_stride + boff * 64 + k_c16 * 16)
            : k_cache;
        cp_async16_cg(&smem.k_val[stage][k_row * 64 + k_c16 * 16], val_src, valid);
        if (k_c16 == 0) {
            const uint8_t* sc_src = valid
                ? (k_cache + pb * cache_block_stride + PAGE_SIZE * 64 + boff * 4)
                : k_cache;
            cp_async4_ca(&smem.k_sc[stage][k_row * 4], sc_src, valid);
            smem.k_valid[stage][k_row] = valid ? 1 : 0;
        }
        asm volatile("cp.async.commit_group;\n");
    };

    // Prologue: issue first active tile into stage 0
    issue_k_tile(active_first_tile, 0);

    int num_active = active_last_tile - active_first_tile;
    for (int it = 0; it < num_active; ++it) {
        int tile_idx = active_first_tile + it;
        int stage = it & 1;
        int next_it = it + 1;
        if (next_it < num_active) {
            issue_k_tile(active_first_tile + next_it, next_it & 1);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        if (q_valid) {
            #pragma unroll
            for (int n_half = 0; n_half < 2; ++n_half) {
                float hs[2][4][4];
                #pragma unroll
                for (int ht = 0; ht < 2; ++ht)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        hs[ht][j][0] = hs[ht][j][1] = hs[ht][j][2] = hs[ht][j][3] = 0.0f;

                #pragma unroll
                for (int kg = 0; kg < 4; ++kg) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int k_row_j = n_half * 32 + j * 8 + r0;
                        const uint8_t* kp = &smem.k_val[stage][k_row_j * 64 + kg * 16];
                        uint32_t lo16 = *reinterpret_cast<const uint16_t*>(kp + t * 2);
                        uint32_t hi16 = *reinterpret_cast<const uint16_t*>(kp + 8 + t * 2);
                        uint32_t b0, b1;
                        e2m1x8_to_e4m3x8(lo16 | (hi16 << 16), b0, b1);

                        int col0 = n_half * 32 + j * 8 + t * 2;
                        float ks0 = ue8m0_to_f32(smem.k_sc[stage][col0 * 4 + kg]);
                        float ks1 = ue8m0_to_f32(smem.k_sc[stage][(col0 + 1) * 4 + kg]);

                        #pragma unroll
                        for (int ht = 0; ht < 2; ++ht) {
                            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                            asm volatile(
                                "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                : "+f"(p0), "+f"(p1), "+f"(p2), "+f"(p3)
                                : "r"(q_frag[ht][kg][0]), "r"(q_frag[ht][kg][1]),
                                  "r"(q_frag[ht][kg][2]), "r"(q_frag[ht][kg][3]),
                                  "r"(b0), "r"(b1)
                            );
                            hs[ht][j][0] = fmaf(p0, qs0[ht][kg] * ks0, hs[ht][j][0]);
                            hs[ht][j][1] = fmaf(p1, qs0[ht][kg] * ks1, hs[ht][j][1]);
                            hs[ht][j][2] = fmaf(p2, qs1[ht][kg] * ks0, hs[ht][j][2]);
                            hs[ht][j][3] = fmaf(p3, qs1[ht][kg] * ks1, hs[ht][j][3]);
                        }
                    }
                }

                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float v0 =
                        fmaxf(hs[0][j][0], 0.0f) * hw0[0] +
                        fmaxf(hs[0][j][2], 0.0f) * hw1[0] +
                        fmaxf(hs[1][j][0], 0.0f) * hw0[1] +
                        fmaxf(hs[1][j][2], 0.0f) * hw1[1];
                    float v1 =
                        fmaxf(hs[0][j][1], 0.0f) * hw0[0] +
                        fmaxf(hs[0][j][3], 0.0f) * hw1[0] +
                        fmaxf(hs[1][j][1], 0.0f) * hw0[1] +
                        fmaxf(hs[1][j][3], 0.0f) * hw1[1];
                    v0 += __shfl_xor_sync(0xffffffffu, v0, 4);
                    v0 += __shfl_xor_sync(0xffffffffu, v0, 8);
                    v0 += __shfl_xor_sync(0xffffffffu, v0, 16);
                    v1 += __shfl_xor_sync(0xffffffffu, v1, 4);
                    v1 += __shfl_xor_sync(0xffffffffu, v1, 8);
                    v1 += __shfl_xor_sync(0xffffffffu, v1, 16);
                    if (r0 == 0) {
                        int loc0 = n_half * 32 + j * 8 + t * 2;
                        int col0 = tile_idx * IDX_BN + loc0;
                        int col1 = col0 + 1;
                        if (col0 < width) {
                            bool ok0 = smem.k_valid[stage][loc0] && (col0 >= q_start) && (col0 < q_end);
                            logits[(int64_t)q_idx * logits_stride_row + col0] = ok0 ? v0 : neg_inf;
                        }
                        if (col1 < width) {
                            bool ok1 = smem.k_valid[stage][loc0 + 1] && (col1 >= q_start) && (col1 < q_end);
                            logits[(int64_t)q_idx * logits_stride_row + col1] = ok1 ? v1 : neg_inf;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

// =========================================================================
// 2. Single-Query (1Q/CTA, 4 warps = 128 threads) FP8-MMA Kernel
// Handles:
//   - USE_CANDIDATES=true (prefill & decode, 2048*8=16384 keys per query)
//   - PREFILL=false, USE_CANDIDATES=false (decode fallback without b12x)
// Each warp holds Q[32, 128] in registers and scores 16 keys (2 n8 tiles)
// per 64-key SMEM tile -> 4 warps x 16 = 64 keys/tile!
// =========================================================================
template <int PAGE_SIZE, bool PREFILL, bool USE_CANDIDATES>
__global__ void __launch_bounds__(128, 4)
sm89_1q_fp8_indexer_kernel(
    const uint8_t* __restrict__ q_val,
    const uint8_t* __restrict__ q_sc,
    const uint8_t* __restrict__ k_cache,
    const float* __restrict__ weights,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ row_starts,
    const int32_t* __restrict__ row_ends,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ candidates,
    float* __restrict__ logits,
    int64_t qv_stride_row,
    int64_t qv_stride_head,
    int64_t qs_stride_row,
    int64_t qs_stride_head,
    int64_t weight_stride_row,
    int64_t block_table_stride,
    int64_t cache_block_stride,
    int64_t cand_stride_row,
    int64_t logits_stride_row,
    int block_table_width,
    int num_cache_blocks,
    int width,
    int row_repeat,
    int row_offset,
    int tiles_per_cta
) {
    __shared__ __align__(128) IdxSmem smem;

    int q_idx = blockIdx.x;
    int s_block = blockIdx.y;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;  // 0..3 -> 16 keys/warp
    int lane_id = tid & 31;
    int r0 = lane_id >> 2;   // 0..7
    int t = lane_id & 3;     // 0..3

    int start = 0;
    int end = row_ends[q_idx];
    bool has_context = true;
    int64_t req = 0;
    int stop = width;
    if constexpr (PREFILL) {
        start = row_starts[q_idx];
        has_context = end > start;
        req = has_context ? static_cast<int64_t>(token_to_seq[start]) : 0;
        stop = width;  // USE_CANDIDATES is true here
    } else {
        req = static_cast<int64_t>((q_idx + row_offset) / row_repeat);
        stop = USE_CANDIDATES ? width : min(end, width);
    }

    int total_tiles = (width + IDX_BN - 1) / IDX_BN;
    int start_tile = s_block * tiles_per_cta;
    int end_tile = min(total_tiles, start_tile + tiles_per_cta);
    if (start_tile >= end_tile) return;

    int active_last_tile = min(end_tile, (max(0, stop) + IDX_BN - 1) / IDX_BN);
    if constexpr (PREFILL) {
        if (!has_context) active_last_tile = start_tile;
    }

    const float neg_inf = -INFINITY;
    // Fill inactive tail tiles with -inf
    for (int tile = max(start_tile, active_last_tile); tile < end_tile; ++tile) {
        if (tid < IDX_BN) {
            int col = tile * IDX_BN + tid;
            if (col < width) logits[(int64_t)q_idx * logits_stride_row + col] = neg_inf;
        }
    }
    if (start_tile >= active_last_tile) return;

    uint32_t q_frag[2][4][4];
    float qs0[2][4], qs1[2][4];
    float hw0[2], hw1[2];
    load_q_warp(
        q_val, q_sc, weights,
        qv_stride_row, qv_stride_head, qs_stride_row, qs_stride_head,
        weight_stride_row, q_idx, r0, t,
        q_frag, qs0, qs1, hw0, hw1
    );

    // 128 threads load 64 keys x 64B = 256 x 16B -> 2 cp_async16 per thread
    int k_row0 = tid >> 2;       // 0..31
    int k_row1 = k_row0 + 32;    // 32..63
    int k_c16 = tid & 3;         // 0..3
    constexpr int PAGE_SHIFT = (PAGE_SIZE == 64) ? 6 : 7;
    constexpr int PAGE_MASK = PAGE_SIZE - 1;

    auto load_one_key = [&](int tile_idx, int stage, int kr) {
        int col = tile_idx * IDX_BN + kr;
        bool valid = col < width;
        int token = col;
        if constexpr (USE_CANDIDATES) {
            if (valid) {
                int cand_slot = col / CAND_BLOCK_SIZE;
                int cand_off = col % CAND_BLOCK_SIZE;
                int cb = candidates[(int64_t)q_idx * cand_stride_row + cand_slot];
                token = cb * CAND_BLOCK_SIZE + cand_off;
                int lim = PREFILL ? (end - start) : end;
                valid = has_context && (cb >= 0) && (token >= 0) && (token < lim);
            }
        } else {
            valid = valid && (token < end);
        }
        int64_t pb = -1;
        int boff = 0;
        if (valid) {
            int lb = token >> PAGE_SHIFT;
            boff = token & PAGE_MASK;
            if (lb < block_table_width) {
                pb = static_cast<int64_t>(block_tables[req * block_table_stride + lb]);
                valid = (pb >= 0) && (pb < num_cache_blocks);
            } else {
                valid = false;
            }
        }
        const uint8_t* val_src = valid
            ? (k_cache + pb * cache_block_stride + boff * 64 + k_c16 * 16)
            : k_cache;
        cp_async16_cg(&smem.k_val[stage][kr * 64 + k_c16 * 16], val_src, valid);
        if (k_c16 == 0) {
            const uint8_t* sc_src = valid
                ? (k_cache + pb * cache_block_stride + PAGE_SIZE * 64 + boff * 4)
                : k_cache;
            cp_async4_ca(&smem.k_sc[stage][kr * 4], sc_src, valid);
            smem.k_valid[stage][kr] = valid ? 1 : 0;
        }
    };

    auto issue_k_tile = [&](int tile_idx, int stage) {
        load_one_key(tile_idx, stage, k_row0);
        load_one_key(tile_idx, stage, k_row1);
        asm volatile("cp.async.commit_group;\n");
    };

    issue_k_tile(start_tile, 0);
    int num_active = active_last_tile - start_tile;

    for (int it = 0; it < num_active; ++it) {
        int tile_idx = start_tile + it;
        int stage = it & 1;
        int next_it = it + 1;
        if (next_it < num_active) {
            issue_k_tile(start_tile + next_it, next_it & 1);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        // Each warp scores 16 keys: [warp_id * 16 .. warp_id * 16 + 15] = 2 n8 tiles
        float hs[2][2][4];
        #pragma unroll
        for (int ht = 0; ht < 2; ++ht)
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                hs[ht][j][0] = hs[ht][j][1] = hs[ht][j][2] = hs[ht][j][3] = 0.0f;

        #pragma unroll
        for (int kg = 0; kg < 4; ++kg) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int k_row_j = warp_id * 16 + j * 8 + r0;
                const uint8_t* kp = &smem.k_val[stage][k_row_j * 64 + kg * 16];
                uint32_t lo16 = *reinterpret_cast<const uint16_t*>(kp + t * 2);
                uint32_t hi16 = *reinterpret_cast<const uint16_t*>(kp + 8 + t * 2);
                uint32_t b0, b1;
                e2m1x8_to_e4m3x8(lo16 | (hi16 << 16), b0, b1);

                int col0 = warp_id * 16 + j * 8 + t * 2;
                float ks0 = ue8m0_to_f32(smem.k_sc[stage][col0 * 4 + kg]);
                float ks1 = ue8m0_to_f32(smem.k_sc[stage][(col0 + 1) * 4 + kg]);

                #pragma unroll
                for (int ht = 0; ht < 2; ++ht) {
                    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(p0), "+f"(p1), "+f"(p2), "+f"(p3)
                        : "r"(q_frag[ht][kg][0]), "r"(q_frag[ht][kg][1]),
                          "r"(q_frag[ht][kg][2]), "r"(q_frag[ht][kg][3]),
                          "r"(b0), "r"(b1)
                    );
                    hs[ht][j][0] = fmaf(p0, qs0[ht][kg] * ks0, hs[ht][j][0]);
                    hs[ht][j][1] = fmaf(p1, qs0[ht][kg] * ks1, hs[ht][j][1]);
                    hs[ht][j][2] = fmaf(p2, qs1[ht][kg] * ks0, hs[ht][j][2]);
                    hs[ht][j][3] = fmaf(p3, qs1[ht][kg] * ks1, hs[ht][j][3]);
                }
            }
        }

        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float v0 =
                fmaxf(hs[0][j][0], 0.0f) * hw0[0] +
                fmaxf(hs[0][j][2], 0.0f) * hw1[0] +
                fmaxf(hs[1][j][0], 0.0f) * hw0[1] +
                fmaxf(hs[1][j][2], 0.0f) * hw1[1];
            float v1 =
                fmaxf(hs[0][j][1], 0.0f) * hw0[0] +
                fmaxf(hs[0][j][3], 0.0f) * hw1[0] +
                fmaxf(hs[1][j][1], 0.0f) * hw0[1] +
                fmaxf(hs[1][j][3], 0.0f) * hw1[1];
            v0 += __shfl_xor_sync(0xffffffffu, v0, 4);
            v0 += __shfl_xor_sync(0xffffffffu, v0, 8);
            v0 += __shfl_xor_sync(0xffffffffu, v0, 16);
            v1 += __shfl_xor_sync(0xffffffffu, v1, 4);
            v1 += __shfl_xor_sync(0xffffffffu, v1, 8);
            v1 += __shfl_xor_sync(0xffffffffu, v1, 16);
            if (r0 == 0) {
                int loc0 = warp_id * 16 + j * 8 + t * 2;
                int col0 = tile_idx * IDX_BN + loc0;
                int col1 = col0 + 1;
                if (col0 < width) {
                    bool ok0 = smem.k_valid[stage][loc0] != 0;
                    logits[(int64_t)q_idx * logits_stride_row + col0] = ok0 ? v0 : neg_inf;
                }
                if (col1 < width) {
                    bool ok1 = smem.k_valid[stage][loc0 + 1] != 0;
                    logits[(int64_t)q_idx * logits_stride_row + col1] = ok1 ? v1 : neg_inf;
                }
            }
        }
        __syncthreads();
    }
}

}  // namespace

void dsv41_indexer_logits_sm89(
    torch::Tensor q_values,
    torch::Tensor q_scales,
    torch::Tensor k_cache,
    torch::Tensor weights,
    torch::Tensor block_tables,
    torch::Tensor row_ends,
    c10::optional<torch::Tensor> row_starts_opt,
    c10::optional<torch::Tensor> cu_seq_lens_opt,
    c10::optional<torch::Tensor> token_to_seq_opt,
    c10::optional<torch::Tensor> candidates_opt,
    torch::Tensor logits,
    int row_repeat,
    int row_offset
) {
    int rows = static_cast<int>(q_values.size(0));
    int width = static_cast<int>(logits.size(1));
    if (rows == 0 || width == 0) return;

    int page_size = static_cast<int>(k_cache.size(1));
    TORCH_CHECK(page_size == 64 || page_size == 128, "page_size must be 64 or 128");
    int64_t cache_block_stride = k_cache.stride(0);
    TORCH_CHECK(
        (cache_block_stride & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(k_cache.data_ptr()) & 15) == 0,
        "k_cache blocks must be 16-byte aligned"
    );

    bool prefill = row_starts_opt.has_value();
    bool use_cand = candidates_opt.has_value();

    c10::cuda::CUDAGuard guard(q_values.device());
    auto stream = at::cuda::getCurrentCUDAStream();

    int total_tiles = (width + IDX_BN - 1) / IDX_BN;

    if (prefill && !use_cand) {
        int q_blocks = (rows + IDX_Q_TILE - 1) / IDX_Q_TILE;
        // Target >= 1024 CTAs to saturate 128 SMs while keeping K-tile reuse high
        int target_s_blocks = std::max(1, (2048 + q_blocks - 1) / q_blocks);
        int tiles_per_cta = std::max(1, (total_tiles + target_s_blocks - 1) / target_s_blocks);
        tiles_per_cta = std::min(tiles_per_cta, 32);
        int s_blocks = (total_tiles + tiles_per_cta - 1) / tiles_per_cta;
        dim3 grid(q_blocks, s_blocks);
        if (page_size == 64) {
            sm89_mq_prefill_dense_indexer_kernel<64><<<grid, 256, 0, stream>>>(
                q_values.data_ptr<uint8_t>(),
                q_scales.data_ptr<uint8_t>(),
                k_cache.data_ptr<uint8_t>(),
                weights.data_ptr<float>(),
                block_tables.data_ptr<int32_t>(),
                row_starts_opt->data_ptr<int32_t>(),
                row_ends.data_ptr<int32_t>(),
                cu_seq_lens_opt->data_ptr<int32_t>(),
                token_to_seq_opt->data_ptr<int32_t>(),
                logits.data_ptr<float>(),
                q_values.stride(0), q_values.stride(1),
                q_scales.stride(0), q_scales.stride(1),
                weights.stride(0),
                block_tables.stride(0),
                cache_block_stride,
                logits.stride(0),
                static_cast<int>(block_tables.size(1)),
                static_cast<int>(k_cache.size(0)),
                rows, width, tiles_per_cta
            );
        } else {
            sm89_mq_prefill_dense_indexer_kernel<128><<<grid, 256, 0, stream>>>(
                q_values.data_ptr<uint8_t>(),
                q_scales.data_ptr<uint8_t>(),
                k_cache.data_ptr<uint8_t>(),
                weights.data_ptr<float>(),
                block_tables.data_ptr<int32_t>(),
                row_starts_opt->data_ptr<int32_t>(),
                row_ends.data_ptr<int32_t>(),
                cu_seq_lens_opt->data_ptr<int32_t>(),
                token_to_seq_opt->data_ptr<int32_t>(),
                logits.data_ptr<float>(),
                q_values.stride(0), q_values.stride(1),
                q_scales.stride(0), q_scales.stride(1),
                weights.stride(0),
                block_tables.stride(0),
                cache_block_stride,
                logits.stride(0),
                static_cast<int>(block_tables.size(1)),
                static_cast<int>(k_cache.size(0)),
                rows, width, tiles_per_cta
            );
        }
        return;
    }

    // 1Q/CTA kernel: candidate scoring (prefill or decode) or decode dense fallback
    int target_s_blocks = std::max(1, (2048 + rows - 1) / rows);
    int tiles_per_cta = std::max(1, (total_tiles + target_s_blocks - 1) / target_s_blocks);
    tiles_per_cta = std::min(tiles_per_cta, 32);
    int s_blocks = (total_tiles + tiles_per_cta - 1) / tiles_per_cta;
    dim3 grid(rows, s_blocks);

    const int32_t* rs_ptr = prefill ? row_starts_opt->data_ptr<int32_t>() : nullptr;
    const int32_t* tts_ptr = prefill ? token_to_seq_opt->data_ptr<int32_t>() : nullptr;
    const int32_t* cand_ptr = use_cand ? candidates_opt->data_ptr<int32_t>() : nullptr;
    int64_t cand_stride = use_cand ? candidates_opt->stride(0) : 0;

    auto launch_1q = [&](auto page_tag, auto prefill_tag, auto cand_tag) {
        constexpr int PS = decltype(page_tag)::value;
        constexpr bool PF = decltype(prefill_tag)::value;
        constexpr bool UC = decltype(cand_tag)::value;
        sm89_1q_fp8_indexer_kernel<PS, PF, UC><<<grid, 128, 0, stream>>>(
            q_values.data_ptr<uint8_t>(),
            q_scales.data_ptr<uint8_t>(),
            k_cache.data_ptr<uint8_t>(),
            weights.data_ptr<float>(),
            block_tables.data_ptr<int32_t>(),
            rs_ptr,
            row_ends.data_ptr<int32_t>(),
            tts_ptr,
            cand_ptr,
            logits.data_ptr<float>(),
            q_values.stride(0), q_values.stride(1),
            q_scales.stride(0), q_scales.stride(1),
            weights.stride(0),
            block_tables.stride(0),
            cache_block_stride,
            cand_stride,
            logits.stride(0),
            static_cast<int>(block_tables.size(1)),
            static_cast<int>(k_cache.size(0)),
            width, row_repeat, row_offset, tiles_per_cta
        );
    };

    if (page_size == 64) {
        if (prefill) launch_1q(std::integral_constant<int, 64>{}, std::true_type{}, std::true_type{});
        else if (use_cand) launch_1q(std::integral_constant<int, 64>{}, std::false_type{}, std::true_type{});
        else launch_1q(std::integral_constant<int, 64>{}, std::false_type{}, std::false_type{});
    } else {
        if (prefill) launch_1q(std::integral_constant<int, 128>{}, std::true_type{}, std::true_type{});
        else if (use_cand) launch_1q(std::integral_constant<int, 128>{}, std::false_type{}, std::true_type{});
        else launch_1q(std::integral_constant<int, 128>{}, std::false_type{}, std::false_type{});
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("dsv41_indexer_logits_sm89", &dsv41_indexer_logits_sm89, "SM89 FP8-MMA MXFP4 Indexer");
}
"""


@functools.lru_cache(maxsize=1)
def _load_extension() -> Any:
    build_dir = os.environ.get("VLLM_SM89_JIT_CACHE_DIR")
    if build_dir:
        os.makedirs(build_dir, exist_ok=True)
    return load_inline(
        name="vllm_sm89_dsv41_indexer_cuda_v1",
        cpp_sources=[],
        cuda_sources=[_CUDA_SRC],
        extra_cuda_cflags=[
            "-O3",
            "--use_fast_math",
            "-gencode",
            "arch=compute_89,code=sm_89",
        ],
        build_directory=build_dir,
        verbose=False,
    )


def dsv41_mxfp4_indexer_logits_sm89(
    q_values: torch.Tensor,
    q_scales: torch.Tensor,
    k_cache: torch.Tensor,
    weights: torch.Tensor,
    block_tables: torch.Tensor,
    row_ends: torch.Tensor,
    logits: torch.Tensor,
    *,
    row_starts: torch.Tensor | None = None,
    cu_seq_lens: torch.Tensor | None = None,
    token_to_seq: torch.Tensor | None = None,
    candidates: torch.Tensor | None = None,
    row_repeat: int = 1,
    row_offset: int = 0,
) -> torch.Tensor:
    """Compute DeepSeek-V4.1 MXFP4 indexer logits using SM89 FP8-MMA kernels."""
    ext = _load_extension()
    ext.dsv41_indexer_logits_sm89(
        q_values,
        q_scales,
        k_cache,
        weights,
        block_tables,
        row_ends,
        row_starts,
        cu_seq_lens,
        token_to_seq,
        candidates,
        logits,
        int(row_repeat),
        int(row_offset),
    )
    return logits
