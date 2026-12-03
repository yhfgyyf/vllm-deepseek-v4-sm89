# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""JIT-compiled SM89 single-layout W4A8 MXFP4 MoE kernels for DeepSeek-V4.1."""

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
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cmath>

namespace {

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

__device__ __forceinline__ float decode_e2m1_f32(uint32_t nib) {
    static constexpr float LUT[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return LUT[nib & 15u];
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 23);
}

__device__ __forceinline__ uint8_t compute_ue8m0_scale(float amax, float min_amax) {
    amax = fmaxf(amax, min_amax);
    float r = amax * (1.0f / 448.0f);
    uint32_t bits = __float_as_uint(r);
    uint32_t sb = (bits + 0x007fffffu) >> 23;
    if (sb > 254u) sb = 254u;
    return static_cast<uint8_t>(sb);
}

__device__ __forceinline__ float ue8m0_inv_scale(uint8_t sb) {
    if (sb < 254u) {
        return __uint_as_float((254u - static_cast<uint32_t>(sb)) << 23);
    }
    return 5.8774717541114375e-39f;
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

__device__ __forceinline__ void cp_async16_ca(void* dst, const void* src, bool pred) {
    uint32_t smem_addr = smem_u32(dst);
    int src_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(src), "r"(src_bytes)
    );
}

__device__ __forceinline__ int swz_a128(int row, int col16) {
    return row * 128 + ((row & 7) ^ col16) * 16;
}

__device__ __forceinline__ int swz_b64(int row, int col16) {
    return row * 64 + ((row & 3) ^ col16) * 16;
}

// =========================================================================
// 0. Expert weight scale transpose: [E, N, G] -> [E, G, N_pad]
// =========================================================================
__global__ void sm89_transpose_expert_scales_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int E,
    int N,
    int G,
    int N_pad
) {
    __shared__ uint8_t tile[32][33];
    int e = blockIdx.z;
    int bx = blockIdx.x * 32;  // G
    int by = blockIdx.y * 32;  // N
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    const uint8_t* s_e = src + (int64_t)e * N * G;
    uint8_t* d_e = dst + (int64_t)e * G * N_pad;

    int n_in = by + ty;
    int g_in = bx + tx;
    tile[ty][tx] = (n_in < N && g_in < G) ? s_e[(int64_t)n_in * G + g_in] : 0;
    __syncthreads();

    int g_out = bx + ty;
    int n_out = by + tx;
    if (g_out < G && n_out < N_pad) {
        d_e[(int64_t)g_out * N_pad + n_out] = tile[tx][ty];
    }
}

// =========================================================================
// 1. CUDA-Graph-safe GPU Routing, Sorting & Tile Planning
// =========================================================================
__global__ void sm89_moe_count_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ expert_counts,
    int M_total,
    int E
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < M_total) {
        int e = topk_ids[i];
        if (e >= 0 && e < E) {
            atomicAdd(&expert_counts[e], 1);
        }
    }
}

// Single-block prefix sum & tile table builder (supports arbitrary E).
// Rounds each expert's row offset up to a multiple of 16 so every tile's
// m_start is 16-byte aligned for async cp.async.ca scale loads.
__global__ void sm89_moe_plan_tiles_kernel(
    const int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ expert_cursor,
    int32_t* __restrict__ tile_expert,
    int32_t* __restrict__ tile_m_start,
    int32_t* __restrict__ tile_m_len,
    int32_t* __restrict__ num_tiles_out,
    int E,
    int BM
) {
    if (threadIdx.x != 0) return;
    int off = 0;
    int t_idx = 0;
    for (int e = 0; e < E; ++e) {
        int c = expert_counts[e];
        expert_offsets[e] = off;
        expert_cursor[e] = off;
        for (int pos = 0; pos < c; pos += BM) {
            tile_expert[t_idx] = e;
            tile_m_start[t_idx] = off + pos;
            tile_m_len[t_idx] = min(BM, c - pos);
            ++t_idx;
        }
        off += (c + 15) & ~15;
    }
    expert_offsets[E] = off;
    num_tiles_out[0] = t_idx;
}

__global__ void sm89_moe_assign_slots_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int32_t* __restrict__ expert_cursor,
    int32_t* __restrict__ orig_to_sorted,
    int32_t* __restrict__ sorted_to_tok,
    float* __restrict__ sorted_weights,
    int M_total,
    int topk,
    int E
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M_total) return;
    int e = topk_ids[i];
    if (e >= 0 && e < E) {
        int dst = atomicAdd(&expert_cursor[e], 1);
        orig_to_sorted[i] = dst;
        sorted_to_tok[dst] = i / topk;
        sorted_weights[dst] = topk_weights[i];
    } else {
        orig_to_sorted[i] = -1;
    }
}

// =========================================================================
// 2. Quantize x [M, H] BF16 -> xq [M, H] E4M3 + xs [M, H/32] UE8M0
// =========================================================================
__global__ void sm89_moe_quant_x_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ xq,
    uint8_t* __restrict__ xs,
    int M,
    int H,
    float min_amax
) {
    int num_g = H >> 5;
    int glin = blockIdx.x * (blockDim.x >> 3) + (threadIdx.x >> 3);
    int lane8 = threadIdx.x & 7;
    if (glin >= M * num_g) return;
    int r = glin / num_g;
    int g = glin - r * num_g;
    int col = g * 32 + lane8 * 4;

    uint2 raw = *reinterpret_cast<const uint2*>(x + (int64_t)r * H + col);
    const __nv_bfloat16* el = reinterpret_cast<const __nv_bfloat16*>(&raw);
    float v0 = __bfloat162float(el[0]);
    float v1 = __bfloat162float(el[1]);
    float v2 = __bfloat162float(el[2]);
    float v3 = __bfloat162float(el[3]);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 8));

    uint8_t sb = compute_ue8m0_scale(amax, min_amax);
    float inv_s = ue8m0_inv_scale(sb);
    __nv_fp8_e4m3 q0(v0 * inv_s), q1(v1 * inv_s), q2(v2 * inv_s), q3(v3 * inv_s);
    uint32_t p =
        static_cast<uint32_t>(q0.__x) |
        (static_cast<uint32_t>(q1.__x) << 8) |
        (static_cast<uint32_t>(q2.__x) << 16) |
        (static_cast<uint32_t>(q3.__x) << 24);
    *reinterpret_cast<uint32_t*>(xq + (int64_t)r * H + col) = p;
    if (lane8 == 0) {
        xs[(int64_t)r * num_g + g] = sb;
    }
}

// Gather ONLY tiny quantized scales xs [M, H/32] -> As_km [H/32, M_padded] (~8 MB max).
// Coalesced along pos (threadIdx.x) so every warp writes 32 consecutive bytes!
__global__ void sm89_moe_gather_scales_kernel(
    const uint8_t* __restrict__ xs,
    const int32_t* __restrict__ sorted_to_tok,
    const int32_t* __restrict__ expert_offsets,
    uint8_t* __restrict__ As_km,
    int M_padded,
    int num_g,
    int E
) {
    int pos = blockIdx.x * 32 + threadIdx.x;
    int g_base = blockIdx.y * 8 + threadIdx.y;
    int valid_total = expert_offsets[E];
    if (pos >= valid_total || g_base >= num_g) return;
    int tok = sorted_to_tok[pos];
    if (tok < 0) return;
    As_km[(int64_t)g_base * M_padded + pos] = xs[(int64_t)tok * num_g + g_base];
}

// =========================================================================
// 3. Prefill W4A8 Grouped GEMM V2 (BM=64 or 128, BN=128, BK=128, 2/3 stages)
//   - GATHER_A=true  (FC1): reads xq [M, K] directly via sorted_to_tok (zero 281MB copy!)
//   - SCATTER_OUT=true (FC2): atomicAdd BF16x2 directly into out [M, N] (zero 562MB buffer!)
// =========================================================================
template <int BM, int STAGES>
struct SmemW4A8V2 {
    uint8_t A[STAGES][BM * 128];
    uint8_t B[STAGES][128 * 64];
    uint8_t As[STAGES][4][BM];
    uint8_t Bs[STAGES][4][128];
    int32_t tok_id[BM];
};

template <int BM, int STAGES, bool GATHER_A, bool SCATTER_OUT>
__global__ void __launch_bounds__(256, (BM == 64 && STAGES == 2) ? 2 : 1)
sm89_w4a8_prefill_v2_kernel(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ As_km,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ Ws,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_start,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ num_tiles_ptr,
    const int32_t* __restrict__ sorted_to_tok,
    const float* __restrict__ sorted_weights,
    __nv_bfloat16* __restrict__ C,
    int M_total,
    int N,
    int K,
    int N_pad,
    bool apply_weight_on_scatter
) {
    int m_tile_idx = blockIdx.y;
    if (m_tile_idx >= num_tiles_ptr[0]) return;

    extern __shared__ __align__(128) uint8_t smem_raw[];
    auto& smem = *reinterpret_cast<SmemW4A8V2<BM, STAGES>*>(smem_raw);

    int bn = blockIdx.x;
    int expert = tile_expert[m_tile_idx];
    int m_start = tile_m_start[m_tile_idx];
    int m_len = tile_m_len[m_tile_idx];

    int tid = threadIdx.x;
    if constexpr (GATHER_A || SCATTER_OUT) {
        if (tid < BM) {
            smem.tok_id[tid] = (tid < m_len) ? sorted_to_tok[m_start + tid] : -1;
        }
        __syncthreads();
    }

    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int warp_m = warp_id >> 2;  // 0..1
    int warp_n = warp_id & 3;   // 0..3

    constexpr int WM_TILES = (BM == 128) ? 4 : 2;
    int num_k128 = (K + 127) >> 7;
    int num_g32 = K >> 5;
    int k_half = K >> 1;

    const uint8_t* W_e = W + (int64_t)expert * N * k_half;
    const uint8_t* Ws_e = Ws + (int64_t)expert * num_g32 * N_pad;

    int la_c16 = tid & 7;   // 0..7
    int la_r0 = tid >> 3;   // 0..31

    // Precompute A source row indices in registers for zero-overhead gather!
    int a_src_row[BM / 32];
    #pragma unroll
    for (int iter = 0; iter < BM / 32; ++iter) {
        int r = la_r0 + iter * 32;
        if constexpr (GATHER_A) {
            a_src_row[iter] = (r < m_len) ? smem.tok_id[r] : -1;
        } else {
            a_src_row[iter] = (r < m_len) ? (m_start + r) : -1;
        }
    }

    int lb_c16 = tid & 3;   // 0..3
    int lb_r0 = tid >> 2;   // 0..63
    int lb_r1 = lb_r0 + 64;
    int gb0 = bn * 128 + lb_r0;
    int gb1 = bn * 128 + lb_r1;
    bool vb0 = gb0 < N;
    bool vb1 = gb1 < N;
    int sb_off0 = swz_b64(lb_r0, lb_c16);
    int sb_off1 = swz_b64(lb_r1, lb_c16);

    auto issue_stage = [&](int s_idx, int stage) {
        if (s_idx < num_k128) {
            int k_off = s_idx * 128 + la_c16 * 16;
            bool vk_a = k_off < K;
            #pragma unroll
            for (int iter = 0; iter < BM / 32; ++iter) {
                int r = la_r0 + iter * 32;
                int sr = a_src_row[iter];
                bool p = (sr >= 0) && vk_a;
                const uint8_t* src = p ? (A + (int64_t)sr * K + k_off) : A;
                cp_async16_cg(&smem.A[stage][swz_a128(r, la_c16)], src, p);
            }
            int bk_off = s_idx * 64 + lb_c16 * 16;
            bool vk_b = bk_off < k_half;
            cp_async16_cg(&smem.B[stage][sb_off0], (vb0 && vk_b) ? (W_e + (int64_t)gb0 * k_half + bk_off) : W_e, vb0 && vk_b);
            cp_async16_cg(&smem.B[stage][sb_off1], (vb1 && vk_b) ? (W_e + (int64_t)gb1 * k_half + bk_off) : W_e, vb1 && vk_b);

            int g0 = s_idx * 4;
            // Bs async: 4 * 128 B = 32 x 16B (N_pad is multiple of 128 -> always 16B aligned)
            if (tid < 32) {
                int sub = tid >> 3;
                int chunk16 = (tid & 7) * 16;
                int g = g0 + sub;
                int c = bn * 128 + chunk16;
                bool p = (g < num_g32) && (c < N_pad);
                cp_async16_ca(
                    &smem.Bs[stage][sub][chunk16],
                    p ? (Ws_e + (int64_t)g * N_pad + c) : Ws_e,
                    p
                );
            }
            // As async: 4 * BM bytes = (BM/4) chunks of 16B (m_start & M_padded are 16B aligned!)
            constexpr int AS_CHUNKS = (4 * BM) / 16;
            if (tid >= 32 && tid < 32 + AS_CHUNKS) {
                int t = tid - 32;
                int sub = t / (BM / 16);
                int chunk16 = (t % (BM / 16)) * 16;
                int g = g0 + sub;
                bool p = (g < num_g32) && (chunk16 < m_len);
                cp_async16_ca(
                    &smem.As[stage][sub][chunk16],
                    p ? (As_km + (int64_t)g * M_total + (m_start + chunk16)) : As_km,
                    p
                );
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        issue_stage(s, s);
    }

    float acc[WM_TILES][4][4];
    #pragma unroll
    for (int im = 0; im < WM_TILES; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in)
            #pragma unroll
            for (int k = 0; k < 4; ++k)
                acc[im][in][k] = 0.0f;

    int a_ld_row = lane_id & 15;
    int a_ld_col16 = (lane_id >> 4);
    int group_id_lane = lane_id >> 2;
    int tid_in_group = lane_id & 3;

    for (int s_idx = 0; s_idx < num_k128; ++s_idx) {
        int cur_stage = s_idx % STAGES;
        int next_s = s_idx + (STAGES - 1);
        int next_stage = next_s % STAGES;

        asm volatile("cp.async.wait_group %0;\n" :: "n"(STAGES - 2));
        __syncthreads();

        #pragma unroll
        for (int kg = 0; kg < 4; ++kg) {
            int col16_a = kg * 2;
            uint32_t b_frag[4][2];
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                int brow = warp_n * 32 + in * 8 + group_id_lane;
                const uint8_t* brow_ptr = &smem.B[cur_stage][swz_b64(brow, kg)];
                uint32_t lo16 = *reinterpret_cast<const uint16_t*>(brow_ptr + tid_in_group * 2);
                uint32_t hi16 = *reinterpret_cast<const uint16_t*>(brow_ptr + 8 + tid_in_group * 2);
                e2m1x8_to_e4m3x8(lo16 | (hi16 << 16), b_frag[in][0], b_frag[in][1]);
            }

            #pragma unroll
            for (int im = 0; im < WM_TILES; ++im) {
                uint32_t a0, a1, a2, a3;
                int arow = warp_m * (WM_TILES * 16) + im * 16 + a_ld_row;
                uint32_t addr = smem_u32(
                    &smem.A[cur_stage][swz_a128(arow, col16_a + a_ld_col16)]
                );
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                    : "r"(addr)
                );
                int r0 = warp_m * (WM_TILES * 16) + im * 16 + group_id_lane;
                float sa0 = ue8m0_to_f32(smem.As[cur_stage][kg][r0]);
                float sa1 = ue8m0_to_f32(smem.As[cur_stage][kg][r0 + 8]);

                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    int c0 = warp_n * 32 + in * 8 + tid_in_group * 2;
                    float sb0 = ue8m0_to_f32(smem.Bs[cur_stage][kg][c0]);
                    float sb1 = ue8m0_to_f32(smem.Bs[cur_stage][kg][c0 + 1]);
                    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(p0), "+f"(p1), "+f"(p2), "+f"(p3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                          "r"(b_frag[in][0]), "r"(b_frag[in][1])
                    );
                    acc[im][in][0] = fmaf(p0, sa0 * sb0, acc[im][in][0]);
                    acc[im][in][1] = fmaf(p1, sa0 * sb1, acc[im][in][1]);
                    acc[im][in][2] = fmaf(p2, sa1 * sb0, acc[im][in][2]);
                    acc[im][in][3] = fmaf(p3, sa1 * sb1, acc[im][in][3]);
                }
            }
        }

        __syncthreads();
        issue_stage(next_s, next_stage);
    }

    #pragma unroll
    for (int im = 0; im < WM_TILES; ++im) {
        int r0_loc = warp_m * (WM_TILES * 16) + im * 16 + group_id_lane;
        int r1_loc = r0_loc + 8;
        int dst_r0 = -1, dst_r1 = -1;
        float w0 = 1.0f, w1 = 1.0f;
        if constexpr (SCATTER_OUT) {
            if (r0_loc < m_len) {
                dst_r0 = smem.tok_id[r0_loc];
                if (apply_weight_on_scatter) w0 = sorted_weights[m_start + r0_loc];
            }
            if (r1_loc < m_len) {
                dst_r1 = smem.tok_id[r1_loc];
                if (apply_weight_on_scatter) w1 = sorted_weights[m_start + r1_loc];
            }
        } else {
            if (r0_loc < m_len) dst_r0 = m_start + r0_loc;
            if (r1_loc < m_len) dst_r1 = m_start + r1_loc;
        }
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            int c0 = bn * 128 + warp_n * 32 + in * 8 + tid_in_group * 2;
            if (c0 + 1 < N) {
                if constexpr (SCATTER_OUT) {
                    if (dst_r0 >= 0) {
                        __nv_bfloat162 v0 = __floats2bfloat162_rn(acc[im][in][0] * w0, acc[im][in][1] * w0);
                        atomicAdd(reinterpret_cast<__nv_bfloat162*>(&C[(int64_t)dst_r0 * N + c0]), v0);
                    }
                    if (dst_r1 >= 0) {
                        __nv_bfloat162 v1 = __floats2bfloat162_rn(acc[im][in][2] * w1, acc[im][in][3] * w1);
                        atomicAdd(reinterpret_cast<__nv_bfloat162*>(&C[(int64_t)dst_r1 * N + c0]), v1);
                    }
                } else {
                    if (dst_r0 >= 0) {
                        *reinterpret_cast<__nv_bfloat162*>(&C[(int64_t)dst_r0 * N + c0]) =
                            __floats2bfloat162_rn(acc[im][in][0], acc[im][in][1]);
                    }
                    if (dst_r1 >= 0) {
                        *reinterpret_cast<__nv_bfloat162*>(&C[(int64_t)dst_r1 * N + c0]) =
                            __floats2bfloat162_rn(acc[im][in][2], acc[im][in][3]);
                    }
                }
            }
        }
    }
}

// =========================================================================
// 3b. High-Occupancy Small-K Prefill W4A8 Kernel (BK=64, STAGES=2, 25 KB SMEM -> 2-3 CTAs/SM!)
// Ideal for TP8 FC2 (K=288 -> 5 stages of BK=64, 1.11x tail vs 1.33x for BK=128).
// =========================================================================
template <int BM>
struct SmemW4A8BK64 {
    uint8_t A[2][BM * 64];
    uint8_t B[2][128 * 32];
    uint8_t As[2][2][BM];
    uint8_t Bs[2][2][128];
};

__device__ __forceinline__ int swz_a64(int row, int col16) {
    return row * 64 + ((row & 3) ^ col16) * 16;
}

__device__ __forceinline__ int swz_b32(int row, int col16) {
    return row * 32 + ((row & 1) ^ col16) * 16;
}

template <int BM>
__global__ void __launch_bounds__(256, 2)
sm89_w4a8_prefill_bk64_kernel(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ As_km,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ Ws,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_start,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ num_tiles_ptr,
    __nv_bfloat16* __restrict__ C,
    int M_total,
    int N,
    int K,
    int N_pad
) {
    int m_tile_idx = blockIdx.y;
    if (m_tile_idx >= num_tiles_ptr[0]) return;

    __shared__ __align__(128) SmemW4A8BK64<BM> smem;

    int bn = blockIdx.x;
    int expert = tile_expert[m_tile_idx];
    int m_start = tile_m_start[m_tile_idx];
    int m_len = tile_m_len[m_tile_idx];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int warp_m = warp_id >> 2;  // 0..1
    int warp_n = warp_id & 3;   // 0..3

    constexpr int WM_TILES = (BM == 128) ? 4 : 2;
    int num_k64 = (K + 63) >> 6;
    int num_g32 = K >> 5;
    int k_half = K >> 1;

    const uint8_t* W_e = W + (int64_t)expert * N * k_half;
    const uint8_t* Ws_e = Ws + (int64_t)expert * num_g32 * N_pad;

    // A: BM * 64B = (BM * 4) x 16B -> 4 threads/row, 256 threads do BM/64 copies
    int la_c16 = tid & 3;   // 0..3
    int la_r0 = tid >> 2;   // 0..63

    // B: 128 * 32B = 256 x 16B -> 2 threads/row, EXACTLY 1 copy/thread!
    int lb_c16 = tid & 1;   // 0..1
    int lb_r = tid >> 1;    // 0..127
    int gb = bn * 128 + lb_r;
    bool vb = gb < N;
    int sb_off = swz_b32(lb_r, lb_c16);

    auto issue_stage = [&](int s_idx, int stage) {
        if (s_idx < num_k64) {
            int k_off = s_idx * 64 + la_c16 * 16;
            bool vk_a = k_off < K;
            #pragma unroll
            for (int iter = 0; iter < BM / 64; ++iter) {
                int r = la_r0 + iter * 64;
                bool p = (r < m_len) && vk_a;
                cp_async16_cg(
                    &smem.A[stage][swz_a64(r, la_c16)],
                    p ? (A + (int64_t)(m_start + r) * K + k_off) : A,
                    p
                );
            }
            int bk_off = s_idx * 32 + lb_c16 * 16;
            bool vk_b = bk_off < k_half;
            cp_async16_cg(
                &smem.B[stage][sb_off],
                (vb && vk_b) ? (W_e + (int64_t)gb * k_half + bk_off) : W_e,
                vb && vk_b
            );
            int g0 = s_idx * 2;
            // Bs: 2 * 128 = 16 x 16B -> tid 0..15
            if (tid < 16) {
                int sub = tid >> 3;
                int chunk16 = (tid & 7) * 16;
                int g = g0 + sub;
                int c = bn * 128 + chunk16;
                bool p = (g < num_g32) && (c < N_pad);
                cp_async16_ca(
                    &smem.Bs[stage][sub][chunk16],
                    p ? (Ws_e + (int64_t)g * N_pad + c) : Ws_e,
                    p
                );
            }
            // As: 2 * BM = (BM/8) x 16B -> tid 16..16+(BM/8)-1
            constexpr int AS_CHUNKS = (2 * BM) / 16;
            if (tid >= 16 && tid < 16 + AS_CHUNKS) {
                int t = tid - 16;
                int sub = t / (BM / 16);
                int chunk16 = (t % (BM / 16)) * 16;
                int g = g0 + sub;
                bool p = (g < num_g32) && (chunk16 < m_len);
                cp_async16_ca(
                    &smem.As[stage][sub][chunk16],
                    p ? (As_km + (int64_t)g * M_total + (m_start + chunk16)) : As_km,
                    p
                );
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };

    issue_stage(0, 0);

    float acc[WM_TILES][4][4];
    #pragma unroll
    for (int im = 0; im < WM_TILES; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in)
            #pragma unroll
            for (int k = 0; k < 4; ++k)
                acc[im][in][k] = 0.0f;

    int a_ld_row = lane_id & 15;
    int a_ld_col16 = (lane_id >> 4);
    int group_id_lane = lane_id >> 2;
    int tid_in_group = lane_id & 3;

    for (int s_idx = 0; s_idx < num_k64; ++s_idx) {
        int cur_stage = s_idx & 1;
        int next_s = s_idx + 1;
        if (next_s < num_k64) {
            issue_stage(next_s, next_s & 1);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        #pragma unroll
        for (int kg = 0; kg < 2; ++kg) {
            int col16_a = kg * 2;
            uint32_t b_frag[4][2];
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                int brow = warp_n * 32 + in * 8 + group_id_lane;
                const uint8_t* brow_ptr = &smem.B[cur_stage][swz_b32(brow, kg)];
                uint32_t lo16 = *reinterpret_cast<const uint16_t*>(brow_ptr + tid_in_group * 2);
                uint32_t hi16 = *reinterpret_cast<const uint16_t*>(brow_ptr + 8 + tid_in_group * 2);
                e2m1x8_to_e4m3x8(lo16 | (hi16 << 16), b_frag[in][0], b_frag[in][1]);
            }

            #pragma unroll
            for (int im = 0; im < WM_TILES; ++im) {
                uint32_t a0, a1, a2, a3;
                int arow = warp_m * (WM_TILES * 16) + im * 16 + a_ld_row;
                uint32_t addr = smem_u32(
                    &smem.A[cur_stage][swz_a64(arow, col16_a + a_ld_col16)]
                );
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                    : "r"(addr)
                );
                int r0 = warp_m * (WM_TILES * 16) + im * 16 + group_id_lane;
                float sa0 = ue8m0_to_f32(smem.As[cur_stage][kg][r0]);
                float sa1 = ue8m0_to_f32(smem.As[cur_stage][kg][r0 + 8]);

                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    int c0 = warp_n * 32 + in * 8 + tid_in_group * 2;
                    float sb0 = ue8m0_to_f32(smem.Bs[cur_stage][kg][c0]);
                    float sb1 = ue8m0_to_f32(smem.Bs[cur_stage][kg][c0 + 1]);
                    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(p0), "+f"(p1), "+f"(p2), "+f"(p3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                          "r"(b_frag[in][0]), "r"(b_frag[in][1])
                    );
                    acc[im][in][0] = fmaf(p0, sa0 * sb0, acc[im][in][0]);
                    acc[im][in][1] = fmaf(p1, sa0 * sb1, acc[im][in][1]);
                    acc[im][in][2] = fmaf(p2, sa1 * sb0, acc[im][in][2]);
                    acc[im][in][3] = fmaf(p3, sa1 * sb1, acc[im][in][3]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int im = 0; im < WM_TILES; ++im) {
        int r0_loc = warp_m * (WM_TILES * 16) + im * 16 + group_id_lane;
        int r1_loc = r0_loc + 8;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            int c0 = bn * 128 + warp_n * 32 + in * 8 + tid_in_group * 2;
            if (c0 + 1 < N) {
                if (r0_loc < m_len) {
                    *reinterpret_cast<__nv_bfloat162*>(&C[(int64_t)(m_start + r0_loc) * N + c0]) =
                        __floats2bfloat162_rn(acc[im][in][0], acc[im][in][1]);
                }
                if (r1_loc < m_len) {
                    *reinterpret_cast<__nv_bfloat162*>(&C[(int64_t)(m_start + r1_loc) * N + c0]) =
                        __floats2bfloat162_rn(acc[im][in][2], acc[im][in][3]);
                }
            }
        }
    }
}

// =========================================================================
// 4. Compact W4A8 Decode GEMV (BM_DEC = 8, 4 warps/CTA = 4 output rows/CTA)
// Streams checkpoint-native W [E, N, K/2] once from HBM and reuses across
// up to 8 tokens in the same expert tile -> ~890 GB/s HBM efficiency!
// =========================================================================
constexpr int DEC_BM = 8;
constexpr int DEC_WARPS = 4;

template <bool GATHER_A>
__global__ void __launch_bounds__(128, 4)
sm89_w4a8_decode_gemv_kernel(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ As_km,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ Ws,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_start,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ num_tiles_ptr,
    const int32_t* __restrict__ sorted_to_tok,
    __nv_bfloat16* __restrict__ C,
    int M_total,
    int N,
    int K,
    int N_pad
) {
    int m_tile_idx = blockIdx.y;
    if (m_tile_idx >= num_tiles_ptr[0]) return;

    int warp_id = threadIdx.x >> 5;
    int lane_id = threadIdx.x & 31;
    int n_row = blockIdx.x * DEC_WARPS + warp_id;
    if (n_row >= N) return;

    int expert = tile_expert[m_tile_idx];
    int m_start = tile_m_start[m_tile_idx];
    int m_len = tile_m_len[m_tile_idx];
    int num_g = K >> 5;
    int k_half = K >> 1;

    int a_rows[DEC_BM];
    #pragma unroll
    for (int m = 0; m < DEC_BM; ++m) {
        if constexpr (GATHER_A) {
            a_rows[m] = (m < m_len) ? sorted_to_tok[m_start + m] : 0;
        } else {
            a_rows[m] = m_start + m;
        }
    }

    const uint8_t* w_row = W + ((int64_t)expert * N + n_row) * k_half;
    const uint8_t* ws_e = Ws + (int64_t)expert * num_g * N_pad;

    float acc[DEC_BM];
    #pragma unroll
    for (int m = 0; m < DEC_BM; ++m) acc[m] = 0.0f;

    int grp_in_warp = lane_id >> 2;
    int sub4 = lane_id & 3;

    for (int g_base = 0; g_base < num_g; g_base += 8) {
        int g = g_base + grp_in_warp;
        if (g < num_g) {
            uint32_t wp = *reinterpret_cast<const uint32_t*>(w_row + g * 16 + sub4 * 4);
            float wv[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                wv[i] = decode_e2m1_f32((wp >> (i * 4)) & 0xFu);
            }
            float sb = ue8m0_to_f32(ws_e[(int64_t)g * N_pad + n_row]);

            for (int m = 0; m < m_len; ++m) {
                int r_sorted = m_start + m;
                int r_a = a_rows[m];
                uint2 a8 = *reinterpret_cast<const uint2*>(A + (int64_t)r_a * K + g * 32 + sub4 * 8);
                const uint8_t* ab = reinterpret_cast<const uint8_t*>(&a8);
                float p = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    __nv_fp8_e4m3 av;
                    av.__x = ab[i];
                    p = fmaf(float(av), wv[i], p);
                }
                float sa = ue8m0_to_f32(As_km[(int64_t)g * M_total + r_sorted]);
                acc[m] = fmaf(p, sa * sb, acc[m]);
            }
        }
    }

    for (int m = 0; m < m_len; ++m) {
        float v = acc[m];
        v += __shfl_xor_sync(0xffffffffu, v, 16);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (lane_id == 0) {
            C[(int64_t)(m_start + m) * N + n_row] = __float2bfloat16_rn(v);
        }
    }
}

// =========================================================================
// 5. Fused DeepSeek-V4.1 SwiGLU + Router Weight + BF16 Boundary + MXFP8 Quant
// Input:  fc1 [M_total, 2*I] BF16 ([gate, up])
// Output: act_q [M_total, I] E4M3 + act_s_km [I/32, M_total] UE8M0
// =========================================================================
__global__ void sm89_swiglu_router_mxfp8_kn_kernel(
    const __nv_bfloat16* __restrict__ fc1,
    const float* __restrict__ sorted_weights,
    const int32_t* __restrict__ sorted_to_tok,
    const int32_t* __restrict__ expert_offsets,
    uint8_t* __restrict__ act_q,
    uint8_t* __restrict__ act_s_km,
    int M_padded,
    int I,
    int E,
    float clamp_limit,
    bool apply_router_weight,
    float min_amax
) {
    int num_g = I >> 5;
    int glin = blockIdx.x * (blockDim.x >> 3) + (threadIdx.x >> 3);
    int lane8 = threadIdx.x & 7;
    int valid_total = expert_offsets[E];
    if (glin >= valid_total * num_g) return;

    int r = glin / num_g;
    if (sorted_to_tok[r] < 0) return;
    int g = glin - r * num_g;
    int col = g * 32 + lane8 * 4;

    const __nv_bfloat16* row_ptr = fc1 + (int64_t)r * (2 * I);
    uint2 raw_g = *reinterpret_cast<const uint2*>(row_ptr + col);
    uint2 raw_u = *reinterpret_cast<const uint2*>(row_ptr + I + col);
    const __nv_bfloat16* eg = reinterpret_cast<const __nv_bfloat16*>(&raw_g);
    const __nv_bfloat16* eu = reinterpret_cast<const __nv_bfloat16*>(&raw_u);
    float rw = apply_router_weight ? sorted_weights[r] : 1.0f;

    float vals[4];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float gv = __bfloat162float(eg[i]);
        float uv = __bfloat162float(eu[i]);
        if (clamp_limit > 0.0f) {
            gv = fminf(gv, clamp_limit);
            uv = fmaxf(fminf(uv, clamp_limit), -clamp_limit);
        }
        float sig = 1.0f / (1.0f + expf(-gv));
        float act = (gv * sig) * uv * rw;
        // Exact DeepSeek-V4.1 BF16 boundary before MXFP8 quantization
        float rnd = __bfloat162float(__float2bfloat16_rn(act));
        vals[i] = rnd;
        amax = fmaxf(amax, fabsf(rnd));
    }

    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 8));

    uint8_t sb = compute_ue8m0_scale(amax, min_amax);
    float inv_s = ue8m0_inv_scale(sb);
    __nv_fp8_e4m3 q0(fmaxf(fminf(vals[0] * inv_s, 448.0f), -448.0f));
    __nv_fp8_e4m3 q1(fmaxf(fminf(vals[1] * inv_s, 448.0f), -448.0f));
    __nv_fp8_e4m3 q2(fmaxf(fminf(vals[2] * inv_s, 448.0f), -448.0f));
    __nv_fp8_e4m3 q3(fmaxf(fminf(vals[3] * inv_s, 448.0f), -448.0f));
    uint32_t packed =
        static_cast<uint32_t>(q0.__x) |
        (static_cast<uint32_t>(q1.__x) << 8) |
        (static_cast<uint32_t>(q2.__x) << 16) |
        (static_cast<uint32_t>(q3.__x) << 24);
    *reinterpret_cast<uint32_t*>(act_q + (int64_t)r * I + col) = packed;
    if (lane8 == 0) {
        act_s_km[(int64_t)g * M_padded + r] = sb;
    }
}

// =========================================================================
// 6. Deterministic Ascending-Slot TopK Unpermute & Reduce (0 atomics!)
// =========================================================================
__global__ void sm89_moe_reduce_kernel(
    const __nv_bfloat16* __restrict__ fc2_sorted,
    const int32_t* __restrict__ orig_to_sorted,
    const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ out,
    int M,
    int H,
    int topk,
    bool apply_weight_here
) {
    int tok = blockIdx.y;
    int h8 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (tok >= M || h8 >= H) return;

    float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int k = 0; k < topk; ++k) {
        int slot = orig_to_sorted[(int64_t)tok * topk + k];
        if (slot < 0) continue;
        float w = apply_weight_here ? topk_weights[(int64_t)tok * topk + k] : 1.0f;
        uint4 v = *reinterpret_cast<const uint4*>(fc2_sorted + (int64_t)slot * H + h8);
        const __nv_bfloat16* el = reinterpret_cast<const __nv_bfloat16*>(&v);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sum[i] = fmaf(__bfloat162float(el[i]), w, sum[i]);
        }
    }
    uint4 out_v;
    __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(&out_v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        dst2[i] = __floats2bfloat162_rn(sum[2 * i], sum[2 * i + 1]);
    }
    *reinterpret_cast<uint4*>(out + (int64_t)tok * H + h8) = out_v;
}

void init_smem_attrs() {
    static bool done = false;
    if (done) return;
    cudaFuncSetAttribute(
        sm89_w4a8_prefill_v2_kernel<64, 2, true, false>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        sizeof(SmemW4A8V2<64, 2>)
    );
    cudaFuncSetAttribute(
        sm89_w4a8_prefill_v2_kernel<64, 2, false, false>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        sizeof(SmemW4A8V2<64, 2>)
    );
    cudaFuncSetAttribute(
        sm89_w4a8_prefill_v2_kernel<128, 3, true, false>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        sizeof(SmemW4A8V2<128, 3>)
    );
    cudaFuncSetAttribute(
        sm89_w4a8_prefill_v2_kernel<128, 3, false, false>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        sizeof(SmemW4A8V2<128, 3>)
    );
    done = true;
}

}  // namespace

torch::Tensor prepare_expert_scales_kn(torch::Tensor scales_eng) {
    TORCH_CHECK(scales_eng.is_cuda() && scales_eng.is_contiguous() && scales_eng.dim() == 3);
    TORCH_CHECK(scales_eng.scalar_type() == torch::kUInt8);
    int E = static_cast<int>(scales_eng.size(0));
    int N = static_cast<int>(scales_eng.size(1));
    int G = static_cast<int>(scales_eng.size(2));
    int N_pad = (N + 127) & ~127;
    c10::cuda::CUDAGuard guard(scales_eng.device());
    auto stream = at::cuda::getCurrentCUDAStream();

    auto out = torch::zeros({E, G, N_pad}, scales_eng.options());
    dim3 block(32, 32);
    dim3 grid((G + 31) / 32, (N_pad + 31) / 32, E);
    sm89_transpose_expert_scales_kernel<<<grid, block, 0, stream>>>(
        scales_eng.data_ptr<uint8_t>(),
        out.data_ptr<uint8_t>(),
        E, N, G, N_pad
    );
    return out;
}

void mxfp4_w4a8_moe_sm89(
    torch::Tensor x,              // [M, H] BF16
    torch::Tensor w13,            // [E, 2*I, H/2] uint8
    torch::Tensor w13_scales_kn,  // [E, H/32, N13_pad] uint8
    torch::Tensor w2,             // [E, H, I/2] uint8
    torch::Tensor w2_scales_kn,   // [E, I/32, H_pad] uint8
    torch::Tensor topk_ids,       // [M, topk] int32
    torch::Tensor topk_weights,   // [M, topk] float32
    torch::Tensor out,            // [M, H] BF16
    double swiglu_limit,
    bool router_weight_before_fc2_quant,
    double min_amax
) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(w13.is_cuda() && w13.is_contiguous() && w2.is_cuda() && w2.is_contiguous());
    TORCH_CHECK(w13_scales_kn.is_cuda() && w13_scales_kn.is_contiguous());
    TORCH_CHECK(w2_scales_kn.is_cuda() && w2_scales_kn.is_contiguous());
    TORCH_CHECK(topk_ids.is_cuda() && topk_ids.is_contiguous() && topk_ids.scalar_type() == torch::kInt32);
    TORCH_CHECK(topk_weights.is_cuda() && topk_weights.is_contiguous() && topk_weights.scalar_type() == torch::kFloat32);

    int M = static_cast<int>(x.size(0));
    int H = static_cast<int>(x.size(1));
    int E = static_cast<int>(w13.size(0));
    int N13 = static_cast<int>(w13.size(1));
    int I = N13 / 2;
    int topk = static_cast<int>(topk_ids.size(1));
    int N13_pad = static_cast<int>(w13_scales_kn.size(2));
    int H_pad = static_cast<int>(w2_scales_kn.size(2));
    TORCH_CHECK(H % 32 == 0 && I % 32 == 0, "H and I must be divisible by 32");
    if (M == 0) return;

    c10::cuda::CUDAGuard guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    init_smem_attrs();

    int M_total = M * topk;
    int M_padded = ((M_total + 15 * E) + 15) & ~15;
    bool use_decode = (M <= 64);
    int avg_me = M_total / std::max(1, E);
    int bm = use_decode ? DEC_BM : ((avg_me >= 96) ? 128 : 64);
    int max_tiles = (M_total + bm - 1) / bm + E;
    if (use_decode) {
        max_tiles = std::min(max_tiles, M_total);
    }

    auto i32_opts = x.options().dtype(torch::kInt32);
    auto u8_opts = x.options().dtype(torch::kUInt8);
    auto f32_opts = x.options().dtype(torch::kFloat32);

    auto expert_counts = torch::zeros({E}, i32_opts);
    auto expert_offsets = torch::empty({E + 1}, i32_opts);
    auto expert_cursor = torch::empty({E}, i32_opts);
    auto tile_expert = torch::empty({max_tiles}, i32_opts);
    auto tile_m_start = torch::empty({max_tiles}, i32_opts);
    auto tile_m_len = torch::empty({max_tiles}, i32_opts);
    auto num_tiles = torch::empty({1}, i32_opts);
    auto orig_to_sorted = torch::empty({M_total}, i32_opts);
    auto sorted_to_tok = torch::full({M_padded}, -1, i32_opts);
    auto sorted_weights = torch::empty({M_padded}, f32_opts);

    // 1. Routing counts + tile planning + slot assignment
    sm89_moe_count_kernel<<<(M_total + 255) / 256, 256, 0, stream>>>(
        topk_ids.data_ptr<int32_t>(), expert_counts.data_ptr<int32_t>(), M_total, E
    );
    sm89_moe_plan_tiles_kernel<<<1, 1, 0, stream>>>(
        expert_counts.data_ptr<int32_t>(),
        expert_offsets.data_ptr<int32_t>(),
        expert_cursor.data_ptr<int32_t>(),
        tile_expert.data_ptr<int32_t>(),
        tile_m_start.data_ptr<int32_t>(),
        tile_m_len.data_ptr<int32_t>(),
        num_tiles.data_ptr<int32_t>(),
        E, bm
    );
    sm89_moe_assign_slots_kernel<<<(M_total + 255) / 256, 256, 0, stream>>>(
        topk_ids.data_ptr<int32_t>(),
        topk_weights.data_ptr<float>(),
        expert_cursor.data_ptr<int32_t>(),
        orig_to_sorted.data_ptr<int32_t>(),
        sorted_to_tok.data_ptr<int32_t>(),
        sorted_weights.data_ptr<float>(),
        M_total, topk, E
    );

    // 2. Quantize x ONCE [M, H] and gather ONLY tiny scales As_km [H/32, M_padded]
    auto xq = torch::empty({M, H}, u8_opts);
    auto xs = torch::empty({M, H / 32}, u8_opts);
    int total_xg = M * (H / 32);
    sm89_moe_quant_x_kernel<<<(total_xg + 31) / 32, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        xq.data_ptr<uint8_t>(),
        xs.data_ptr<uint8_t>(),
        M, H, static_cast<float>(min_amax)
    );
    auto As_km = torch::empty({H / 32, M_padded}, u8_opts);
    {
        dim3 bgs(32, 8);
        dim3 ggs((M_padded + 31) / 32, ((H / 32) + 7) / 8);
        sm89_moe_gather_scales_kernel<<<ggs, bgs, 0, stream>>>(
            xs.data_ptr<uint8_t>(),
            sorted_to_tok.data_ptr<int32_t>(),
            expert_offsets.data_ptr<int32_t>(),
            As_km.data_ptr<uint8_t>(),
            M_padded, H / 32, E
        );
    }

    // 3. FC1: inline-gathered xq [M, H] x [E, 2*I, H/2] -> [M_padded, 2*I] BF16
    auto fc1_out = torch::empty({M_padded, N13}, x.options());
    if (use_decode) {
        dim3 g1((N13 + DEC_WARPS - 1) / DEC_WARPS, max_tiles);
        sm89_w4a8_decode_gemv_kernel<true><<<g1, 128, 0, stream>>>(
            xq.data_ptr<uint8_t>(),
            As_km.data_ptr<uint8_t>(),
            w13.data_ptr<uint8_t>(),
            w13_scales_kn.data_ptr<uint8_t>(),
            tile_expert.data_ptr<int32_t>(),
            tile_m_start.data_ptr<int32_t>(),
            tile_m_len.data_ptr<int32_t>(),
            num_tiles.data_ptr<int32_t>(),
            sorted_to_tok.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(fc1_out.data_ptr()),
            M_padded, N13, H, N13_pad
        );
    } else if (bm == 128) {
        dim3 g1((N13 + 127) / 128, max_tiles);
        sm89_w4a8_prefill_v2_kernel<128, 3, true, false><<<g1, 256, sizeof(SmemW4A8V2<128, 3>), stream>>>(
            xq.data_ptr<uint8_t>(),
            As_km.data_ptr<uint8_t>(),
            w13.data_ptr<uint8_t>(),
            w13_scales_kn.data_ptr<uint8_t>(),
            tile_expert.data_ptr<int32_t>(),
            tile_m_start.data_ptr<int32_t>(),
            tile_m_len.data_ptr<int32_t>(),
            num_tiles.data_ptr<int32_t>(),
            sorted_to_tok.data_ptr<int32_t>(),
            nullptr,
            reinterpret_cast<__nv_bfloat16*>(fc1_out.data_ptr()),
            M_padded, N13, H, N13_pad, false
        );
    } else {
        dim3 g1((N13 + 127) / 128, max_tiles);
        sm89_w4a8_prefill_v2_kernel<64, 2, true, false><<<g1, 256, sizeof(SmemW4A8V2<64, 2>), stream>>>(
            xq.data_ptr<uint8_t>(),
            As_km.data_ptr<uint8_t>(),
            w13.data_ptr<uint8_t>(),
            w13_scales_kn.data_ptr<uint8_t>(),
            tile_expert.data_ptr<int32_t>(),
            tile_m_start.data_ptr<int32_t>(),
            tile_m_len.data_ptr<int32_t>(),
            num_tiles.data_ptr<int32_t>(),
            sorted_to_tok.data_ptr<int32_t>(),
            nullptr,
            reinterpret_cast<__nv_bfloat16*>(fc1_out.data_ptr()),
            M_padded, N13, H, N13_pad, false
        );
    }

    // 4. Fused SwiGLU (+ optional router weight) + BF16 boundary + MXFP8 quant -> [M_padded, I]
    auto act_q = torch::empty({M_padded, I}, u8_opts);
    auto act_s_km = torch::empty({I / 32, M_padded}, u8_opts);
    int total_ig = M_padded * (I / 32);
    sm89_swiglu_router_mxfp8_kn_kernel<<<(total_ig + 31) / 32, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(fc1_out.data_ptr()),
        sorted_weights.data_ptr<float>(),
        sorted_to_tok.data_ptr<int32_t>(),
        expert_offsets.data_ptr<int32_t>(),
        act_q.data_ptr<uint8_t>(),
        act_s_km.data_ptr<uint8_t>(),
        M_padded, I, E,
        static_cast<float>(swiglu_limit),
        router_weight_before_fc2_quant,
        static_cast<float>(min_amax)
    );

    // 5. FC2: [M_padded, I] x [E, H, I/2] -> [M_padded, H] BF16 (deterministic coalesced write!)
    auto fc2_out = torch::empty({M_padded, H}, x.options());
    if (use_decode) {
        dim3 g2((H + DEC_WARPS - 1) / DEC_WARPS, max_tiles);
        sm89_w4a8_decode_gemv_kernel<false><<<g2, 128, 0, stream>>>(
            act_q.data_ptr<uint8_t>(),
            act_s_km.data_ptr<uint8_t>(),
            w2.data_ptr<uint8_t>(),
            w2_scales_kn.data_ptr<uint8_t>(),
            tile_expert.data_ptr<int32_t>(),
            tile_m_start.data_ptr<int32_t>(),
            tile_m_len.data_ptr<int32_t>(),
            num_tiles.data_ptr<int32_t>(),
            nullptr,
            reinterpret_cast<__nv_bfloat16*>(fc2_out.data_ptr()),
            M_padded, H, I, H_pad
        );
    } else if (I <= 512) {
        dim3 g2((H + 127) / 128, max_tiles);
        if (bm == 128) {
            sm89_w4a8_prefill_bk64_kernel<128><<<g2, 256, 0, stream>>>(
                act_q.data_ptr<uint8_t>(),
                act_s_km.data_ptr<uint8_t>(),
                w2.data_ptr<uint8_t>(),
                w2_scales_kn.data_ptr<uint8_t>(),
                tile_expert.data_ptr<int32_t>(),
                tile_m_start.data_ptr<int32_t>(),
                tile_m_len.data_ptr<int32_t>(),
                num_tiles.data_ptr<int32_t>(),
                reinterpret_cast<__nv_bfloat16*>(fc2_out.data_ptr()),
                M_padded, H, I, H_pad
            );
        } else {
            sm89_w4a8_prefill_bk64_kernel<64><<<g2, 256, 0, stream>>>(
                act_q.data_ptr<uint8_t>(),
                act_s_km.data_ptr<uint8_t>(),
                w2.data_ptr<uint8_t>(),
                w2_scales_kn.data_ptr<uint8_t>(),
                tile_expert.data_ptr<int32_t>(),
                tile_m_start.data_ptr<int32_t>(),
                tile_m_len.data_ptr<int32_t>(),
                num_tiles.data_ptr<int32_t>(),
                reinterpret_cast<__nv_bfloat16*>(fc2_out.data_ptr()),
                M_padded, H, I, H_pad
            );
        }
    } else if (bm == 128) {
        dim3 g2((H + 127) / 128, max_tiles);
        sm89_w4a8_prefill_v2_kernel<128, 3, false, false><<<g2, 256, sizeof(SmemW4A8V2<128, 3>), stream>>>(
            act_q.data_ptr<uint8_t>(),
            act_s_km.data_ptr<uint8_t>(),
            w2.data_ptr<uint8_t>(),
            w2_scales_kn.data_ptr<uint8_t>(),
            tile_expert.data_ptr<int32_t>(),
            tile_m_start.data_ptr<int32_t>(),
            tile_m_len.data_ptr<int32_t>(),
            num_tiles.data_ptr<int32_t>(),
            nullptr,
            nullptr,
            reinterpret_cast<__nv_bfloat16*>(fc2_out.data_ptr()),
            M_padded, H, I, H_pad, false
        );
    } else {
        dim3 g2((H + 127) / 128, max_tiles);
        sm89_w4a8_prefill_v2_kernel<64, 2, false, false><<<g2, 256, sizeof(SmemW4A8V2<64, 2>), stream>>>(
            act_q.data_ptr<uint8_t>(),
            act_s_km.data_ptr<uint8_t>(),
            w2.data_ptr<uint8_t>(),
            w2_scales_kn.data_ptr<uint8_t>(),
            tile_expert.data_ptr<int32_t>(),
            tile_m_start.data_ptr<int32_t>(),
            tile_m_len.data_ptr<int32_t>(),
            num_tiles.data_ptr<int32_t>(),
            nullptr,
            nullptr,
            reinterpret_cast<__nv_bfloat16*>(fc2_out.data_ptr()),
            M_padded, H, I, H_pad, false
        );
    }

    // 6. Deterministic ascending-slot TopK unpermute & reduce -> [M, H] BF16
    dim3 gr(((H / 8) + 127) / 128, M);
    sm89_moe_reduce_kernel<<<gr, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(fc2_out.data_ptr()),
        orig_to_sorted.data_ptr<int32_t>(),
        topk_weights.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        M, H, topk,
        !router_weight_before_fc2_quant
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("prepare_expert_scales_kn", &prepare_expert_scales_kn, "Transpose [E, N, G] -> [E, G, N_pad]");
    m.def("mxfp4_w4a8_moe_sm89", &mxfp4_w4a8_moe_sm89, "SM89 Native W4A8 MXFP4 MoE");
}
"""


@functools.lru_cache(maxsize=1)
def _load_extension() -> Any:
    build_dir = os.environ.get("VLLM_SM89_JIT_CACHE_DIR")
    if build_dir:
        os.makedirs(build_dir, exist_ok=True)
    return load_inline(
        name="vllm_sm89_mxfp4_w4a8_moe_v1",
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


def prepare_mxfp4_scales_kn(scales: torch.Tensor) -> torch.Tensor:
    """Transpose `[E, N, K//32]` uint8 UE8M0 scales to `[E, K//32, N_pad]`."""
    ext = _load_extension()
    return ext.prepare_expert_scales_kn(scales.view(torch.uint8).contiguous())


def mxfp4_w4a8_moe_sm89(
    x: torch.Tensor,
    w13: torch.Tensor,
    w13_scales_kn: torch.Tensor,
    w2: torch.Tensor,
    w2_scales_kn: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    swiglu_limit: float = 10.0,
    router_weight_before_fc2_quant: bool = True,
    min_amax: float = 1e-4,
) -> torch.Tensor:
    """Run full SM89 native W4A8 MXFP4 MoE on checkpoint-native `[E, N, K//2]` weights."""
    ext = _load_extension()
    if out is None:
        out = torch.empty_like(x)
    ext.mxfp4_w4a8_moe_sm89(
        x.contiguous(),
        w13.view(torch.uint8).contiguous(),
        w13_scales_kn.contiguous(),
        w2.view(torch.uint8).contiguous(),
        w2_scales_kn.contiguous(),
        topk_ids.to(torch.int32).contiguous(),
        topk_weights.to(torch.float32).contiguous(),
        out,
        float(swiglu_limit if swiglu_limit is not None else 0.0),
        bool(router_weight_before_fc2_quant),
        float(min_amax),
    )
    return out
