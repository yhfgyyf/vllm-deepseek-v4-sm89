# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""JIT-compiled SM89 CUDA PTX MXFP8 (E4M3 x E4M3, UE8M0 K32) GEMM kernels."""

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
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cmath>

namespace {

constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BK = 64;
constexpr int STAGES = 3;

__device__ __forceinline__ int swizzle64(int row, int col16) {
    return row * 64 + ((row & 3) ^ col16) * 16;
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

__device__ __forceinline__ float ue8m0_to_f32(uint8_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 23);
}

__device__ __forceinline__ uint8_t compute_ue8m0_scale(float amax, float min_amax) {
    amax = fmaxf(amax, min_amax);
    float r = amax * (1.0f / 448.0f);
    uint32_t bits = __float_as_uint(r);
    // Exact ceil(log2(r)) + 127 for positive normal IEEE-754 float32.
    uint32_t sb = (bits + 0x007fffffu) >> 23;
    if (sb > 254u) sb = 254u;
    return static_cast<uint8_t>(sb);
}

__device__ __forceinline__ float ue8m0_inv_scale(uint8_t sb) {
    if (sb < 254u) {
        return __uint_as_float((254u - static_cast<uint32_t>(sb)) << 23);
    }
    return 5.8774717541114375e-39f;  // 2^-127
}

template <typename InT>
__device__ __forceinline__ float to_f32(InT v);

template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <>
__device__ __forceinline__ float to_f32<__half>(__half v) {
    return __half2float(v);
}

template <typename OutT>
__device__ __forceinline__ void store_pair(OutT* dst, float a, float b);

template <>
__device__ __forceinline__ void store_pair<__nv_bfloat16>(__nv_bfloat16* dst, float a, float b) {
    *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(a, b);
}

template <>
__device__ __forceinline__ void store_pair<__half>(__half* dst, float a, float b) {
    *reinterpret_cast<__half2*>(dst) = __floats2half2_rn(a, b);
}

template <typename OutT>
__device__ __forceinline__ OutT from_f32(float v);

template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float v) {
    return __float2bfloat16_rn(v);
}

template <>
__device__ __forceinline__ __half from_f32<__half>(float v) {
    return __float2half_rn(v);
}

template <typename OutT>
__device__ __forceinline__ void store_pair_safe(OutT* dst, float a, float b) {
    if ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0u) {
        store_pair<OutT>(dst, a, b);
    } else {
        dst[0] = from_f32<OutT>(a);
        dst[1] = from_f32<OutT>(b);
    }
}

// Fused BF16/FP16 -> MXFP8 E4M3 [M, K] + transposed UE8M0 scales [K/32, M_pad].
// 8 threads collaborate per K32 group (4 elements/thread = 8B vectorized load).
template <typename InT>
__global__ void sm89_mxfp8_quantize_kn_kernel(
    const InT* __restrict__ x,
    uint8_t* __restrict__ xq,
    uint8_t* __restrict__ scales_kn,
    int M,
    int K,
    int M_pad,
    float min_amax
) {
    int num_g = K >> 5;
    int group_linear = blockIdx.x * (blockDim.x >> 3) + (threadIdx.x >> 3);
    int lane8 = threadIdx.x & 7;
    int total_groups = M * num_g;
    if (group_linear >= total_groups) return;

    int row = group_linear / num_g;
    int g = group_linear - row * num_g;
    int col = g * 32 + lane8 * 4;

    const uint2 raw = *reinterpret_cast<const uint2*>(x + (int64_t)row * K + col);
    const InT* elems = reinterpret_cast<const InT*>(&raw);
    float v0 = to_f32<InT>(elems[0]);
    float v1 = to_f32<InT>(elems[1]);
    float v2 = to_f32<InT>(elems[2]);
    float v3 = to_f32<InT>(elems[3]);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 8));

    uint8_t sb = compute_ue8m0_scale(amax, min_amax);
    float inv_s = ue8m0_inv_scale(sb);

    __nv_fp8_e4m3 q0(v0 * inv_s);
    __nv_fp8_e4m3 q1(v1 * inv_s);
    __nv_fp8_e4m3 q2(v2 * inv_s);
    __nv_fp8_e4m3 q3(v3 * inv_s);
    uint32_t packed =
        static_cast<uint32_t>(q0.__x) |
        (static_cast<uint32_t>(q1.__x) << 8) |
        (static_cast<uint32_t>(q2.__x) << 16) |
        (static_cast<uint32_t>(q3.__x) << 24);
    *reinterpret_cast<uint32_t*>(xq + (int64_t)row * K + col) = packed;

    if (lane8 == 0) {
        scales_kn[(int64_t)g * M_pad + row] = sb;
    }
}

// Transpose [R, G] uint8 -> [G, R_pad] uint8 with zero-padded tail [R..R_pad).
__global__ void sm89_transpose_scale_pad_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int R,
    int G,
    int R_pad
) {
    __shared__ uint8_t tile[32][33];
    int bx = blockIdx.x * 32;  // G dim
    int by = blockIdx.y * 32;  // R dim
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int r_in = by + ty;
    int g_in = bx + tx;
    tile[ty][tx] = (r_in < R && g_in < G) ? src[(int64_t)r_in * G + g_in] : 0;
    __syncthreads();

    int g_out = bx + ty;
    int r_out = by + tx;
    if (g_out < G && r_out < R_pad) {
        dst[(int64_t)g_out * R_pad + r_out] = tile[tx][ty];
    }
}

struct SmemLayoutV2 {
    uint8_t A[STAGES][BM * BK];
    uint8_t B[STAGES][BN * BK];
    uint8_t As[STAGES][2][BM];
    uint8_t Bs[STAGES][2][BN];
};

template <typename OutT, bool HAS_BIAS>
__global__ void __launch_bounds__(256, 2)
sm89_mxfp8_v2_kernel(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    const uint8_t* __restrict__ As,
    const uint8_t* __restrict__ Bs,
    const OutT* __restrict__ bias,
    OutT* __restrict__ C,
    int M,
    int N,
    int K,
    int M_pad,
    int N_pad
) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    auto& smem = *reinterpret_cast<SmemLayoutV2*>(smem_raw);

    constexpr int GROUP_M = 8;
    int num_bm = (M + BM - 1) / BM;
    int num_bn = (N + BN - 1) / BN;
    int pid = blockIdx.x;
    int num_in_group = GROUP_M * num_bn;
    int group_id = pid / num_in_group;
    int first_bm = group_id * GROUP_M;
    int group_sz = min(num_bm - first_bm, GROUP_M);
    int bm = first_bm + ((pid % num_in_group) % group_sz);
    int bn = (pid % num_in_group) / group_sz;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int warp_m = warp_id >> 2;  // 0..1
    int warp_n = warp_id & 3;   // 0..3

    int num_g = K >> 5;
    int num_k64 = (K + 63) >> 6;

    int lr0 = tid >> 2;
    int lr1 = lr0 + 64;
    int lc16 = tid & 3;
    int ga0 = bm * BM + lr0, ga1 = bm * BM + lr1;
    int gb0 = bn * BN + lr0, gb1 = bn * BN + lr1;
    bool va0 = ga0 < M, va1 = ga1 < M;
    bool vb0 = gb0 < N, vb1 = gb1 < N;

    int sa_off0 = swizzle64(lr0, lc16);
    int sa_off1 = swizzle64(lr1, lc16);
    int sb_off0 = swizzle64(lr0, lc16);
    int sb_off1 = swizzle64(lr1, lc16);

    auto issue_stage = [&](int s_idx, int stage) {
        if (s_idx < num_k64) {
            int k_off = s_idx * 64 + lc16 * 16;
            bool vk = k_off < K;
            cp_async16_cg(&smem.A[stage][sa_off0], A + (int64_t)ga0 * K + k_off, va0 && vk);
            cp_async16_cg(&smem.A[stage][sa_off1], A + (int64_t)ga1 * K + k_off, va1 && vk);
            cp_async16_cg(&smem.B[stage][sb_off0], B + (int64_t)gb0 * K + k_off, vb0 && vk);
            cp_async16_cg(&smem.B[stage][sb_off1], B + (int64_t)gb1 * K + k_off, vb1 && vk);
            int g0 = s_idx * 2;
            if (tid < 32) {
                int sub = tid >> 3;           // 0,1 -> As; 2,3 -> Bs
                int chunk16 = (tid & 7) * 16; // 0..112
                if (sub < 2) {
                    int g = g0 + sub;
                    int r = bm * BM + chunk16;
                    cp_async16_ca(
                        &smem.As[stage][sub][chunk16],
                        As + (int64_t)g * M_pad + r,
                        (g < num_g) && (r < M_pad)
                    );
                } else {
                    int g = g0 + (sub - 2);
                    int r = bn * BN + chunk16;
                    cp_async16_ca(
                        &smem.Bs[stage][sub - 2][chunk16],
                        Bs + (int64_t)g * N_pad + r,
                        (g < num_g) && (r < N_pad)
                    );
                }
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        issue_stage(s, s);
    }

    float acc[4][4][4];
    #pragma unroll
    for (int im = 0; im < 4; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in)
            #pragma unroll
            for (int k = 0; k < 4; ++k)
                acc[im][in][k] = 0.0f;

    int a_ld_row = lane_id & 15;
    int a_ld_col16 = (lane_id >> 4);
    int b_ld_row = lane_id & 7;
    int b_ld_col16 = (lane_id >> 3) & 1;
    int group_id_lane = lane_id >> 2;
    int tid_in_group = lane_id & 3;

    for (int s_idx = 0; s_idx < num_k64; ++s_idx) {
        int cur_stage = s_idx % STAGES;
        int next_s = s_idx + (STAGES - 1);
        int next_stage = next_s % STAGES;

        asm volatile("cp.async.wait_group %0;\n" :: "n"(STAGES - 2));
        __syncthreads();

        #pragma unroll
        for (int kg = 0; kg < 2; ++kg) {
            int col16_base = kg * 2;

            uint32_t b_frag[4][2];
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                int brow = warp_n * 32 + in * 8 + b_ld_row;
                uint32_t addr = smem_u32(
                    &smem.B[cur_stage][swizzle64(brow, col16_base + b_ld_col16)]
                );
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                    : "=r"(b_frag[in][0]), "=r"(b_frag[in][1])
                    : "r"(addr)
                );
            }

            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                uint32_t a0, a1, a2, a3;
                int arow = warp_m * 64 + im * 16 + a_ld_row;
                uint32_t addr = smem_u32(
                    &smem.A[cur_stage][swizzle64(arow, col16_base + a_ld_col16)]
                );
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                    : "r"(addr)
                );
                int r0 = warp_m * 64 + im * 16 + group_id_lane;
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
    for (int im = 0; im < 4; ++im) {
        int r0 = bm * BM + warp_m * 64 + im * 16 + group_id_lane;
        int r1 = r0 + 8;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            int c0 = bn * BN + warp_n * 32 + in * 8 + tid_in_group * 2;
            float b0 = 0.0f, b1 = 0.0f;
            if constexpr (HAS_BIAS) {
                if (c0 < N) b0 = to_f32<OutT>(bias[c0]);
                if (c0 + 1 < N) b1 = to_f32<OutT>(bias[c0 + 1]);
            }
            if (c0 + 1 < N) {
                if (r0 < M) {
                    store_pair_safe<OutT>(&C[(int64_t)r0 * N + c0], acc[im][in][0] + b0, acc[im][in][1] + b1);
                }
                if (r1 < M) {
                    store_pair_safe<OutT>(&C[(int64_t)r1 * N + c0], acc[im][in][2] + b0, acc[im][in][3] + b1);
                }
            } else if (c0 < N) {
                if (r0 < M) C[(int64_t)r0 * N + c0] = from_f32<OutT>(acc[im][in][0] + b0);
                if (r1 < M) C[(int64_t)r1 * N + c0] = from_f32<OutT>(acc[im][in][2] + b0);
            }
        }
    }
}

// Small-M Split-K MXFP8 kernel (BM=32, BN=64, BK=64, 4 warps = 128 threads).
// Shares the exact same native [N, K] weight and [K/32, N_pad] scale layout.
constexpr int SM_BM = 32;
constexpr int SM_BN = 64;
constexpr int SM_BK = 64;
constexpr int SM_STAGES = 3;

struct SmemLayoutSmallM {
    uint8_t A[SM_STAGES][SM_BM * SM_BK];
    uint8_t B[SM_STAGES][SM_BN * SM_BK];
    uint8_t As[SM_STAGES][2][SM_BM];
    uint8_t Bs[SM_STAGES][2][SM_BN];
};

template <typename OutT, bool HAS_BIAS, bool SPLIT_K_GT1>
__global__ void __launch_bounds__(128, 4)
sm89_mxfp8_smallm_kernel(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    const uint8_t* __restrict__ As,
    const uint8_t* __restrict__ Bs,
    const OutT* __restrict__ bias,
    float* __restrict__ partial,
    OutT* __restrict__ C,
    int M,
    int N,
    int K,
    int M_pad,
    int N_pad,
    int split_k
) {
    __shared__ __align__(128) SmemLayoutSmallM smem;

    int num_bn = (N + SM_BN - 1) / SM_BN;
    int tile_id = blockIdx.x;
    int split_id = blockIdx.y;
    int bm = tile_id / num_bn;
    int bn = tile_id - bm * num_bn;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;     // 0..3 -> 2x2 warps (each 16x32)
    int lane_id = tid & 31;
    int warp_m = warp_id >> 1;  // 0..1
    int warp_n = warp_id & 1;   // 0..1

    int num_g = K >> 5;
    int num_k64 = (K + 63) >> 6;
    int k64_per_split = (num_k64 + split_k - 1) / split_k;
    int s_start = split_id * k64_per_split;
    int s_end = min(num_k64, s_start + k64_per_split);
    int num_iters = max(0, s_end - s_start);

    // 128 threads: A has 32 rows * 4 chunks16 = 128 copies (1/thread)
    // B has 64 rows * 4 chunks16 = 256 copies (2/thread)
    int lr = tid >> 2;          // 0..31
    int lc16 = tid & 3;         // 0..3
    int ga = bm * SM_BM + lr;
    int gb0 = bn * SM_BN + lr;
    int gb1 = gb0 + 32;
    bool va = ga < M;
    bool vb0 = gb0 < N, vb1 = gb1 < N;

    int sa_off = swizzle64(lr, lc16);
    int sb_off0 = swizzle64(lr, lc16);
    int sb_off1 = swizzle64(lr + 32, lc16);

    auto issue_stage = [&](int s_idx, int stage) {
        if (s_idx < s_end) {
            int k_off = s_idx * 64 + lc16 * 16;
            bool vk = k_off < K;
            cp_async16_cg(&smem.A[stage][sa_off], A + (int64_t)ga * K + k_off, va && vk);
            cp_async16_cg(&smem.B[stage][sb_off0], B + (int64_t)gb0 * K + k_off, vb0 && vk);
            cp_async16_cg(&smem.B[stage][sb_off1], B + (int64_t)gb1 * K + k_off, vb1 && vk);
            int g0 = s_idx * 2;
            // As: 2*32 = 64B = 4 x 16B (tid 0..3)
            // Bs: 2*64 = 128B = 8 x 16B (tid 4..11)
            if (tid < 4) {
                int sub = tid >> 1;
                int c16 = (tid & 1) * 16;
                int g = g0 + sub;
                int r = bm * SM_BM + c16;
                cp_async16_ca(
                    &smem.As[stage][sub][c16],
                    As + (int64_t)g * M_pad + r,
                    (g < num_g) && (r < M_pad)
                );
            } else if (tid < 12) {
                int t = tid - 4;
                int sub = t >> 2;
                int c16 = (t & 3) * 16;
                int g = g0 + sub;
                int r = bn * SM_BN + c16;
                cp_async16_ca(
                    &smem.Bs[stage][sub][c16],
                    Bs + (int64_t)g * N_pad + r,
                    (g < num_g) && (r < N_pad)
                );
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };

    #pragma unroll
    for (int s = 0; s < SM_STAGES - 1; ++s) {
        issue_stage(s_start + s, s);
    }

    // Each warp computes 16x32 = 1 m-tile x 4 n-tiles.
    float acc[4][4];
    #pragma unroll
    for (int in = 0; in < 4; ++in)
        #pragma unroll
        for (int k = 0; k < 4; ++k)
            acc[in][k] = 0.0f;

    int a_ld_row = lane_id & 15;
    int a_ld_col16 = (lane_id >> 4);
    int b_ld_row = lane_id & 7;
    int b_ld_col16 = (lane_id >> 3) & 1;
    int group_id_lane = lane_id >> 2;
    int tid_in_group = lane_id & 3;

    for (int it = 0; it < num_iters; ++it) {
        int s_idx = s_start + it;
        int cur_stage = it % SM_STAGES;
        int next_s = s_idx + (SM_STAGES - 1);
        int next_stage = (it + SM_STAGES - 1) % SM_STAGES;

        asm volatile("cp.async.wait_group %0;\n" :: "n"(SM_STAGES - 2));
        __syncthreads();

        #pragma unroll
        for (int kg = 0; kg < 2; ++kg) {
            int col16_base = kg * 2;
            uint32_t a0, a1, a2, a3;
            int arow = warp_m * 16 + a_ld_row;
            uint32_t a_addr = smem_u32(
                &smem.A[cur_stage][swizzle64(arow, col16_base + a_ld_col16)]
            );
            asm volatile(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                : "r"(a_addr)
            );
            int r0 = warp_m * 16 + group_id_lane;
            float sa0 = ue8m0_to_f32(smem.As[cur_stage][kg][r0]);
            float sa1 = ue8m0_to_f32(smem.As[cur_stage][kg][r0 + 8]);

            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                uint32_t b0, b1;
                int brow = warp_n * 32 + in * 8 + b_ld_row;
                uint32_t b_addr = smem_u32(
                    &smem.B[cur_stage][swizzle64(brow, col16_base + b_ld_col16)]
                );
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                    : "=r"(b0), "=r"(b1)
                    : "r"(b_addr)
                );
                int c0 = warp_n * 32 + in * 8 + tid_in_group * 2;
                float sb0 = ue8m0_to_f32(smem.Bs[cur_stage][kg][c0]);
                float sb1 = ue8m0_to_f32(smem.Bs[cur_stage][kg][c0 + 1]);
                float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(p0), "+f"(p1), "+f"(p2), "+f"(p3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
                acc[in][0] = fmaf(p0, sa0 * sb0, acc[in][0]);
                acc[in][1] = fmaf(p1, sa0 * sb1, acc[in][1]);
                acc[in][2] = fmaf(p2, sa1 * sb0, acc[in][2]);
                acc[in][3] = fmaf(p3, sa1 * sb1, acc[in][3]);
            }
        }

        __syncthreads();
        issue_stage(next_s, next_stage);
    }

    int r0 = bm * SM_BM + warp_m * 16 + group_id_lane;
    int r1 = r0 + 8;
    #pragma unroll
    for (int in = 0; in < 4; ++in) {
        int c0 = bn * SM_BN + warp_n * 32 + in * 8 + tid_in_group * 2;
        if constexpr (SPLIT_K_GT1) {
            int64_t base = (int64_t)split_id * M * N;
            if (c0 < N) {
                if (r0 < M) partial[base + (int64_t)r0 * N + c0] = acc[in][0];
                if (r1 < M) partial[base + (int64_t)r1 * N + c0] = acc[in][2];
            }
            if (c0 + 1 < N) {
                if (r0 < M) partial[base + (int64_t)r0 * N + c0 + 1] = acc[in][1];
                if (r1 < M) partial[base + (int64_t)r1 * N + c0 + 1] = acc[in][3];
            }
        } else {
            float b0 = 0.0f, b1 = 0.0f;
            if constexpr (HAS_BIAS) {
                if (c0 < N) b0 = to_f32<OutT>(bias[c0]);
                if (c0 + 1 < N) b1 = to_f32<OutT>(bias[c0 + 1]);
            }
            if (c0 + 1 < N) {
                if (r0 < M) store_pair_safe<OutT>(&C[(int64_t)r0 * N + c0], acc[in][0] + b0, acc[in][1] + b1);
                if (r1 < M) store_pair_safe<OutT>(&C[(int64_t)r1 * N + c0], acc[in][2] + b0, acc[in][3] + b1);
            } else if (c0 < N) {
                if (r0 < M) C[(int64_t)r0 * N + c0] = from_f32<OutT>(acc[in][0] + b0);
                if (r1 < M) C[(int64_t)r1 * N + c0] = from_f32<OutT>(acc[in][2] + b0);
            }
        }
    }
}

template <typename OutT, bool HAS_BIAS>
__global__ void sm89_splitk_reduce_kernel(
    const float* __restrict__ partial,
    const OutT* __restrict__ bias,
    OutT* __restrict__ out,
    int M,
    int N,
    int split_k
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * N;
    if (idx >= total) return;
    float sum = 0.0f;
    for (int s = 0; s < split_k; ++s) {
        sum += partial[(int64_t)s * total + idx];
    }
    if constexpr (HAS_BIAS) {
        sum += to_f32<OutT>(bias[idx % N]);
    }
    out[idx] = from_f32<OutT>(sum);
}

void init_smem_attr() {
    static bool done = false;
    if (done) return;
    size_t sz = sizeof(SmemLayoutV2);
    cudaFuncSetAttribute(sm89_mxfp8_v2_kernel<__nv_bfloat16, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, sz);
    cudaFuncSetAttribute(sm89_mxfp8_v2_kernel<__nv_bfloat16, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sz);
    cudaFuncSetAttribute(sm89_mxfp8_v2_kernel<__half, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, sz);
    cudaFuncSetAttribute(sm89_mxfp8_v2_kernel<__half, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sz);
    done = true;
}

}  // namespace

std::vector<torch::Tensor> mxfp8_quantize_kn(
    torch::Tensor x,
    double min_amax
) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous(), "x must be contiguous CUDA");
    TORCH_CHECK(x.dim() == 2, "x must be 2D");
    int M = static_cast<int>(x.size(0));
    int K = static_cast<int>(x.size(1));
    TORCH_CHECK(K % 32 == 0, "K must be divisible by 32");
    c10::cuda::CUDAGuard guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();

    int M_pad = (M + 127) & ~127;
    auto xq = torch::empty({M, K}, x.options().dtype(torch::kFloat8_e4m3fn));
    auto scales_kn = torch::zeros({K / 32, M_pad}, x.options().dtype(torch::kUInt8));

    int total_groups = M * (K / 32);
    if (total_groups > 0) {
        constexpr int THREADS = 256;
        constexpr int GROUPS_PER_BLOCK = THREADS / 8;
        int grid = (total_groups + GROUPS_PER_BLOCK - 1) / GROUPS_PER_BLOCK;
        if (x.scalar_type() == torch::kBFloat16) {
            sm89_mxfp8_quantize_kn_kernel<__nv_bfloat16><<<grid, THREADS, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                reinterpret_cast<uint8_t*>(xq.data_ptr()),
                scales_kn.data_ptr<uint8_t>(),
                M, K, M_pad, static_cast<float>(min_amax)
            );
        } else if (x.scalar_type() == torch::kHalf) {
            sm89_mxfp8_quantize_kn_kernel<__half><<<grid, THREADS, 0, stream>>>(
                reinterpret_cast<const __half*>(x.data_ptr()),
                reinterpret_cast<uint8_t*>(xq.data_ptr()),
                scales_kn.data_ptr<uint8_t>(),
                M, K, M_pad, static_cast<float>(min_amax)
            );
        } else {
            TORCH_CHECK(false, "mxfp8_quantize_kn supports bfloat16 or float16");
        }
    }
    return {xq, scales_kn};
}

torch::Tensor transpose_scale_pad(torch::Tensor scale_rm) {
    TORCH_CHECK(scale_rm.is_cuda() && scale_rm.is_contiguous(), "scale must be contiguous CUDA");
    TORCH_CHECK(scale_rm.dim() == 2 && scale_rm.scalar_type() == torch::kUInt8);
    int R = static_cast<int>(scale_rm.size(0));
    int G = static_cast<int>(scale_rm.size(1));
    int R_pad = (R + 127) & ~127;
    c10::cuda::CUDAGuard guard(scale_rm.device());
    auto stream = at::cuda::getCurrentCUDAStream();

    auto out = torch::zeros({G, R_pad}, scale_rm.options());
    if (R > 0 && G > 0) {
        dim3 block(32, 32);
        dim3 grid((G + 31) / 32, (R_pad + 31) / 32);
        sm89_transpose_scale_pad_kernel<<<grid, block, 0, stream>>>(
            scale_rm.data_ptr<uint8_t>(),
            out.data_ptr<uint8_t>(),
            R, G, R_pad
        );
    }
    return out;
}

void mxfp8_gemm_sm89(
    torch::Tensor A,
    torch::Tensor B,
    torch::Tensor As_kn,
    torch::Tensor Bs_kn,
    c10::optional<torch::Tensor> bias_opt,
    torch::Tensor out
) {
    TORCH_CHECK(A.is_cuda() && B.is_cuda() && As_kn.is_cuda() && Bs_kn.is_cuda() && out.is_cuda());
    TORCH_CHECK(A.is_contiguous() && B.is_contiguous() && As_kn.is_contiguous() && Bs_kn.is_contiguous() && out.is_contiguous());
    int M = static_cast<int>(A.size(0));
    int K = static_cast<int>(A.size(1));
    int N = static_cast<int>(B.size(0));
    int M_pad = static_cast<int>(As_kn.size(1));
    int N_pad = static_cast<int>(Bs_kn.size(1));
    TORCH_CHECK(K % 32 == 0, "K must be divisible by 32");
    TORCH_CHECK(B.size(1) == K && out.size(0) == M && out.size(1) == N);
    TORCH_CHECK(M_pad >= M && (M_pad % 16 == 0) && N_pad >= N && (N_pad % 16 == 0));
    if (M == 0 || N == 0) return;

    c10::cuda::CUDAGuard guard(A.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    init_smem_attr();

    bool has_bias = bias_opt.has_value();
    const void* bias_ptr = has_bias ? bias_opt->data_ptr() : nullptr;

    auto launch_v2 = [&](auto tag) {
        using OutT = decltype(tag);
        int grid = ((M + BM - 1) / BM) * ((N + BN - 1) / BN);
        size_t smem = sizeof(SmemLayoutV2);
        if (has_bias) {
            sm89_mxfp8_v2_kernel<OutT, true><<<grid, 256, smem, stream>>>(
                reinterpret_cast<const uint8_t*>(A.data_ptr()),
                reinterpret_cast<const uint8_t*>(B.data_ptr()),
                As_kn.data_ptr<uint8_t>(),
                Bs_kn.data_ptr<uint8_t>(),
                reinterpret_cast<const OutT*>(bias_ptr),
                reinterpret_cast<OutT*>(out.data_ptr()),
                M, N, K, M_pad, N_pad
            );
        } else {
            sm89_mxfp8_v2_kernel<OutT, false><<<grid, 256, smem, stream>>>(
                reinterpret_cast<const uint8_t*>(A.data_ptr()),
                reinterpret_cast<const uint8_t*>(B.data_ptr()),
                As_kn.data_ptr<uint8_t>(),
                Bs_kn.data_ptr<uint8_t>(),
                nullptr,
                reinterpret_cast<OutT*>(out.data_ptr()),
                M, N, K, M_pad, N_pad
            );
        }
    };

    auto launch_smallm = [&](auto tag) {
        using OutT = decltype(tag);
        int tiles = ((M + SM_BM - 1) / SM_BM) * ((N + SM_BN - 1) / SM_BN);
        int num_k64 = (K + 63) >> 6;
        int target_ctas = 256;  // 2 CTAs/SM on 128-SM 4090
        int split_k = std::max(1, std::min(16, (target_ctas + tiles - 1) / std::max(1, tiles)));
        split_k = std::min(split_k, std::max(1, num_k64 / 4));
        dim3 grid(tiles, split_k);
        if (split_k == 1) {
            if (has_bias) {
                sm89_mxfp8_smallm_kernel<OutT, true, false><<<grid, 128, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(A.data_ptr()),
                    reinterpret_cast<const uint8_t*>(B.data_ptr()),
                    As_kn.data_ptr<uint8_t>(),
                    Bs_kn.data_ptr<uint8_t>(),
                    reinterpret_cast<const OutT*>(bias_ptr),
                    nullptr,
                    reinterpret_cast<OutT*>(out.data_ptr()),
                    M, N, K, M_pad, N_pad, 1
                );
            } else {
                sm89_mxfp8_smallm_kernel<OutT, false, false><<<grid, 128, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(A.data_ptr()),
                    reinterpret_cast<const uint8_t*>(B.data_ptr()),
                    As_kn.data_ptr<uint8_t>(),
                    Bs_kn.data_ptr<uint8_t>(),
                    nullptr,
                    nullptr,
                    reinterpret_cast<OutT*>(out.data_ptr()),
                    M, N, K, M_pad, N_pad, 1
                );
            }
        } else {
            auto partial = torch::empty({split_k, M, N}, out.options().dtype(torch::kFloat32));
            sm89_mxfp8_smallm_kernel<OutT, false, true><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(A.data_ptr()),
                reinterpret_cast<const uint8_t*>(B.data_ptr()),
                As_kn.data_ptr<uint8_t>(),
                Bs_kn.data_ptr<uint8_t>(),
                nullptr,
                partial.data_ptr<float>(),
                nullptr,
                M, N, K, M_pad, N_pad, split_k
            );
            int total = M * N;
            int rgrid = (total + 255) / 256;
            if (has_bias) {
                sm89_splitk_reduce_kernel<OutT, true><<<rgrid, 256, 0, stream>>>(
                    partial.data_ptr<float>(),
                    reinterpret_cast<const OutT*>(bias_ptr),
                    reinterpret_cast<OutT*>(out.data_ptr()),
                    M, N, split_k
                );
            } else {
                sm89_splitk_reduce_kernel<OutT, false><<<rgrid, 256, 0, stream>>>(
                    partial.data_ptr<float>(),
                    nullptr,
                    reinterpret_cast<OutT*>(out.data_ptr()),
                    M, N, split_k
                );
            }
        }
    };

    bool use_smallm = (M <= 64);
    if (out.scalar_type() == torch::kBFloat16) {
        if (use_smallm) launch_smallm(__nv_bfloat16{});
        else launch_v2(__nv_bfloat16{});
    } else if (out.scalar_type() == torch::kHalf) {
        if (use_smallm) launch_smallm(__half{});
        else launch_v2(__half{});
    } else {
        TORCH_CHECK(false, "mxfp8_gemm_sm89 supports bfloat16 or float16 output");
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("mxfp8_quantize_kn", &mxfp8_quantize_kn, "Fused BF16/FP16 -> MXFP8 E4M3 + [K/32, M_pad] scale");
    m.def("transpose_scale_pad", &transpose_scale_pad, "Transpose [R, G] uint8 -> [G, R_pad] uint8");
    m.def("mxfp8_gemm_sm89", &mxfp8_gemm_sm89, "SM89 PTX MXFP8 GEMM");
}
"""


@functools.lru_cache(maxsize=1)
def _load_extension() -> Any:
    build_dir = os.environ.get("VLLM_SM89_JIT_CACHE_DIR")
    if build_dir:
        os.makedirs(build_dir, exist_ok=True)
    return load_inline(
        name="vllm_sm89_mxfp8_cuda_v1",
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


def prepare_weight_scale_kn(weight_scale: torch.Tensor) -> torch.Tensor:
    """Transpose row-major `[N, K//32]` UE8M0 weight scales to `[K//32, N_pad]`."""
    ext = _load_extension()
    return ext.transpose_scale_pad(weight_scale.contiguous())


def quantize_mxfp8_kn(
    x: torch.Tensor,
    min_amax: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D BF16/FP16 activations to E4M3 `[M, K]` and `[K//32, M_pad]` scales."""
    ext = _load_extension()
    xq, scales_kn = ext.mxfp8_quantize_kn(x.contiguous(), float(min_amax))
    return xq, scales_kn


def mxfp8_linear_sm89_cuda(
    xq: torch.Tensor,
    weight_nk: torch.Tensor,
    x_scale_kn: torch.Tensor,
    w_scale_kn: torch.Tensor,
    output_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run SM89 PTX MXFP8 GEMM on native `[N, K]` weights and `[K//32, pad]` scales."""
    ext = _load_extension()
    out = torch.empty(
        (xq.shape[0], weight_nk.shape[0]),
        dtype=output_dtype,
        device=xq.device,
    )
    bias_c = None if bias is None else bias.contiguous()
    ext.mxfp8_gemm_sm89(xq, weight_nk, x_scale_kn, w_scale_kn, bias_c, out)
    return out
