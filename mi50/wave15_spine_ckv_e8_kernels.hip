// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 bespoke ontology (the kitchen)
//
// Wave 15 (CA-25): Zero-Scratch gfx906 All-Quant Spine E8-RANS4 Kernels
// (v_dot2_f32_f16 decode GEMM, grouped wo_a GEMM, FP16 HHHS unpacker)
// and SO(512) Block-8 Orthogonal c_kv E8 / 2E8 (1 + 120 + 135 = 256)
// Venkov 7-Design POVM / Shell-2 PVM 4-Byte Radix Coset Extractor.
//
// Invariants:
//   - ScratchSize == 0, 0 scratch_load/scratch_store instructions
//   - 0 system-scope PCIe RMW atomics, 0 FP atomic reductions
//   - 0 -0.0 IEEE-754 sign-bit leaks
//   - Zero bang (0x21) and zero at (0x40) bytes

#include "dsv41_all_quant_spine_ckv.hpp"
#include "../src/safetensors_mmap.hpp"

#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace dsv41 {
namespace {

using w15_f16x2_t = _Float16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float w15_bf16_to_f32(uint16_t b) noexcept {
    return __uint_as_float(static_cast<uint32_t>(b) << 16U);
}

__device__ __forceinline__ float w15_clear_neg_zero(float x) noexcept {
    return (x == 0.0f) ? 0.0f : x;
}

__device__ __forceinline__ uint16_t w15_f32_to_bf16_rne(float v) noexcept {
    v = w15_clear_neg_zero(v);
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7FFFFFFFU) > 0x7F800000U) {
        return static_cast<uint16_t>((u >> 16U) | 0x0040U);
    }
    u += 0x00007FFFU + ((u >> 16U) & 1U);
    return static_cast<uint16_t>(u >> 16U);
}

__device__ __forceinline__ uint16_t w15_f32_to_f16_clamped(float x) noexcept {
    x = w15_clear_neg_zero(fmaxf(-65504.0f, fminf(65504.0f, x)));
    return __half_as_ushort(__float2half_rn(x));
}

__device__ __forceinline__ float w15_f16_to_f32(uint16_t h) noexcept {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ uint32_t w15_pack_f16x2_rtz(float a, float b) noexcept {
    const auto v = __builtin_amdgcn_cvt_pkrtz(a, b);
    uint32_t u = 0U;
    __builtin_memcpy(&u, &v, 4);
    return u;
}

__device__ __forceinline__ float w15_fdot2_u32(uint32_t wa, uint32_t xb, float acc) noexcept {
    w15_f16x2_t va, vb;
    __builtin_memcpy(&va, &wa, 4);
    __builtin_memcpy(&vb, &xb, 4);
    return __builtin_amdgcn_fdot2(va, vb, acc, false);
}

__device__ __forceinline__ uint32_t w15_perm_d8_pair_f16x2(
    uint32_t n0, uint32_t n1, uint32_t is_c1, uint32_t tbl_b) noexcept
{
    const uint32_t s0 = (n0 & 8U) ^ 8U;
    const uint32_t s1 = (n1 & 8U) ^ 8U;
    const uint32_t idx0 = (is_c1 ? (n0 ^ (s0 ? 7U : 0U)) : (s0 ? (8U - n0) : n0)) & 7U;
    const uint32_t idx1 = (is_c1 ? (n1 ^ (s1 ? 7U : 0U)) : (s1 ? (8U - n1) : n1)) & 7U;
    const uint32_t sel = (idx1 << 24U) | (idx0 << 8U) | 0x000C000CU;
    const uint32_t sgn = (s1 << 28U) | (s0 << 12U);
    const uint32_t ext0 = is_c1 ? ((idx0 & 4U) << 5U) : ((n0 == 0U) ? 0x4800U : 0U);
    const uint32_t ext1 = is_c1 ? ((idx1 & 4U) << 21U) : ((n1 == 0U) ? 0x48000000U : 0U);
    return __builtin_amdgcn_perm(0x47464544U, tbl_b, sel) | sgn | ext0 | ext1;
}

__device__ __forceinline__ void w15_unpack_d8_lut_to_4_f16x2(
    uint32_t w,
    const uint32_t (*s_d8_lut)[256],
    uint32_t& pw0, uint32_t& pw1, uint32_t& pw2, uint32_t& pw3) noexcept
{
    const uint32_t is_c1 = w >> 31U;
    const uint32_t p7 = static_cast<uint32_t>(__popc(w & 0x01111111U)) & 1U;
    const uint32_t b3 = ((w >> 24U) & 0xFU) | (((w >> 28U) & 7U) << 5U) | (p7 << 4U);
    const uint32_t* lut = s_d8_lut[is_c1];
    pw0 = lut[w & 0xFFU];
    pw1 = lut[(w >> 8U) & 0xFFU];
    pw2 = lut[(w >> 16U) & 0xFFU];
    pw3 = lut[b3];
}

__device__ __forceinline__ float w15_d8_lane_val(uint32_t w, int lane, float base, uint32_t n7) noexcept {
    const uint32_t nib = (lane < 7) ? ((w >> static_cast<uint32_t>(lane * 4)) & 0xFU) : n7;
    return static_cast<float>(nib) + base;
}

__device__ __forceinline__ float w15_outlier_code_to_delta(uint32_t code) noexcept {
    return static_cast<float>((code < 4U) ? (int(code) * 2 - 8) : (int(code) * 2 - 6));
}

__device__ __forceinline__ void w15_pack_blk32_factored(
    float v0, float v1, float v2, float v3,
    uint32_t& out_p0, uint32_t& out_p1,
    float& out_scale, uint8_t& out_use_fma) noexcept
{
    uint32_t e_max = 0U;
    uint32_t bad = 0U;
    auto scan_v = [&](float fv) {
        const uint32_t bits = __float_as_uint(fv);
        const uint32_t mag = bits & 0x7FFFFFFFU;
        const uint32_t e = (bits >> 23U) & 0xFFU;
        const uint32_t nz = (mag not_eq 0U) ? 1U : 0U;
        const uint32_t special = ((e == 0U) or (e == 255U)) ? 1U : 0U;
        const uint32_t ok = nz & (1U ^ special);
        bad = bad | (nz & special);
        const uint32_t ev = ok ? e : 0U;
        e_max = (ev > e_max) ? ev : e_max;
    };
    scan_v(v0);
    scan_v(v1);
    scan_v(v2);
    scan_v(v3);
    uint32_t comb = (bad << 8U) | e_max;
    {
        const uint32_t x1 = __builtin_amdgcn_mov_dpp(comb, 0xB1, 0xF, 0xF, true);
        comb = (x1 > comb) ? x1 : comb;
        const uint32_t x2 = __builtin_amdgcn_mov_dpp(comb, 0x4E, 0xF, 0xF, true);
        comb = (x2 > comb) ? x2 : comb;
        const uint32_t x4 = __builtin_amdgcn_mov_dpp(comb, 0x141, 0xF, 0xF, true);
        comb = (x4 > comb) ? x4 : comb;
    }
    bad = comb >> 8U;
    e_max = comb & 0xFFU;

    const bool can_f16 = (bad == 0U) and (e_max == 0U or (e_max >= 15U and e_max <= 254U));
    if (can_f16) {
        const float scale_out = (e_max >= 15U) ? __uint_as_float((e_max - 14U) << 23U) : 1.0f;
        const float inv_scale = (e_max >= 15U) ? __uint_as_float((254U - (e_max - 14U)) << 23U) : 1.0f;
        out_p0 = w15_pack_f16x2_rtz(w15_clear_neg_zero(v0 * inv_scale),
                                    w15_clear_neg_zero(v1 * inv_scale));
        out_p1 = w15_pack_f16x2_rtz(w15_clear_neg_zero(v2 * inv_scale),
                                    w15_clear_neg_zero(v3 * inv_scale));
        out_scale = scale_out;
        out_use_fma = uint8_t(0U);
    } else {
        out_p0 = 0U;
        out_p1 = 0U;
        out_scale = 1.0f;
        out_use_fma = uint8_t(1U);
    }
}

// ============================================================================
// Kernel 1: Zero-Scratch Wave64 v_dot2_f32_f16 E8-RANS4 Dense GEMM (M = 1..64)
// Pass 2: 16 output rows / WG (96+ WGs saturating all 60 CUs), 16 threads / row
// (512 cols/step = 2x fewer barriers, 256 B coalesced HBM2 bursts) + 2 KiB LDS
// s_d8_lut[2][256] replacing 16 v_perm_b32 instructions with 4 single-cycle LDS reads.
// ============================================================================
template <int kTileT>
__device__ __forceinline__ void d_wave15_e8_dense_gemm_impl(
    const uint32_t* __restrict__ g_d8_words,
    const uint8_t*  __restrict__ g_scales_u8,
    const float*    __restrict__ g_row_max,
    const uint16_t* __restrict__ g_col_rms,
    const uint32_t* __restrict__ g_out_off,
    const uint16_t* __restrict__ g_out_items,
    const uint16_t* __restrict__ g_x_bf16,
    uint16_t*       __restrict__ g_out_bf16,
    float*          __restrict__ g_out_f32,
    int rows,
    int cols,
    int x_stride,
    int x_col_off,
    int y_stride,
    int y_col_off,
    int row_off,
    int m_base,
    int m_cnt,
    int write_f32,
    int accum_f32)
{
    const int tid = int(threadIdx.x);
    const int row_local = tid >> 4;          // 0..15 (16 rows/WG -> saturates 60 CUs)
    const int sub16 = tid & 15;              // 0..15 -> 32 cols/thread (512 cols/step)
    const int r_out = int(blockIdx.x) * 16 + row_local;
    const bool r_ok = (r_out < rows);
    const int w_row = row_off + (r_ok ? r_out : 0);

    __shared__ uint32_t s_d8_lut[2][256];    // 2 KiB D8 pair unpack LUT (synchronized by first k0 barrier)
    __shared__ uint32_t s_x[kTileT][272];    // 16 blocks x 17 uint32_t (bank-conflict-free)
    __shared__ float    s_x_sc[kTileT][16];
    __shared__ uint8_t  s_x_fma[kTileT][16];

    {
        const uint32_t n0 = uint32_t(tid) & 0xFU;
        const uint32_t n1 = uint32_t(tid) >> 4U;
        s_d8_lut[0][tid] = w15_perm_d8_pair_f16x2(n0, n1, 0U, 0x42403C00U);
        s_d8_lut[1][tid] = w15_perm_d8_pair_f16x2(n0, n1, 1U, 0x43413E38U);
    }

    const int kBlks = cols >> 5;
    const int kWords = cols >> 3;
    const float rmax_inv255 = r_ok ? (g_row_max[w_row] * (1.0f / 255.0f)) : 0.0f;
    const uint8_t* sc_row = g_scales_u8 + size_t(w_row) * size_t(kBlks);
    const uint32_t* d8_row = g_d8_words + size_t(w_row) * size_t(kWords);

    float acc[kTileT];
    #pragma unroll
    for (int t = 0; t < kTileT; ++t) acc[t] = 0.0f;

    #pragma nounroll
    for (int k0 = 0; k0 < cols; k0 += 512) {
        const int rem_blks = ((cols - k0) >= 512) ? 16 : ((cols - k0) >> 5);
        {
            const int t_sub = tid >> 7;        // 0..1 (2 tokens/pass)
            const int blk   = (tid >> 3) & 15; // 0..15
            const int lane8 = tid & 7;         // 0..7 -> 4 cols
            if (blk < rem_blks) {
                const int c = blk * 32 + lane8 * 4;
                const uint2 cr_u = *reinterpret_cast<const uint2*>(g_col_rms + size_t(k0 + c));
                const float r0 = __uint_as_float((cr_u.x & 0xFFFFU) << 16U);
                const float r1 = __uint_as_float(cr_u.x & 0xFFFF0000U);
                const float r2 = __uint_as_float((cr_u.y & 0xFFFFU) << 16U);
                const float r3 = __uint_as_float(cr_u.y & 0xFFFF0000U);

                for (int tb = 0; tb < m_cnt; tb += 2) {
                    const int t = tb + t_sub;
                    if (t < m_cnt) {
                        const uint2 x4 = *reinterpret_cast<const uint2*>(
                            g_x_bf16 + size_t(m_base + t) * size_t(x_stride) + size_t(x_col_off + k0 + c));
                        const float x0 = __uint_as_float((x4.x & 0xFFFFU) << 16U);
                        const float x1 = __uint_as_float(x4.x & 0xFFFF0000U);
                        const float x2 = __uint_as_float((x4.y & 0xFFFFU) << 16U);
                        const float x3 = __uint_as_float(x4.y & 0xFFFF0000U);
                        uint32_t px0 = 0U, px1 = 0U;
                        float scx = 1.0f;
                        uint8_t fmax_f = 0U;
                        w15_pack_blk32_factored(
                            w15_clear_neg_zero(x0 * r0),
                            w15_clear_neg_zero(x1 * r1),
                            w15_clear_neg_zero(x2 * r2),
                            w15_clear_neg_zero(x3 * r3),
                            px0, px1, scx, fmax_f);
                        s_x[t][blk * 17 + lane8 * 2 + 0] = px0;
                        s_x[t][blk * 17 + lane8 * 2 + 1] = px1;
                        if (lane8 == 0) {
                            s_x_sc[t][blk] = scx;
                            s_x_fma[t][blk] = fmax_f;
                        }
                    }
                }
            }
        }
        __syncthreads();

        if (r_ok and sub16 < rem_blks) {
            const int kb = (k0 >> 5) + sub16;
            const uint4 wq = *reinterpret_cast<const uint4*>(d8_row + size_t(kb) * 4U);
            const float sf = static_cast<float>(sc_row[kb]) * rmax_inv255;
            float dot[kTileT];
            #pragma unroll
            for (int t = 0; t < kTileT; ++t) dot[t] = 0.0f;
            const uint32_t words[4] = {wq.x, wq.y, wq.z, wq.w};
            const int x_off = sub16 * 17;
            const int c_sub = sub16 * 32;
            uint8_t any_fma = 0U;
            #pragma unroll
            for (int t = 0; t < kTileT; ++t) {
                if (t == 0 or t < m_cnt) any_fma |= s_x_fma[t][sub16];
            }
            if (any_fma == 0U) {
                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    uint32_t pw0, pw1, pw2, pw3;
                    w15_unpack_d8_lut_to_4_f16x2(words[wi], s_d8_lut, pw0, pw1, pw2, pw3);
                    const int bo = x_off + wi * 4;
                    #pragma unroll
                    for (int t = 0; t < kTileT; ++t) {
                        if (t == 0 or t < m_cnt) {
                            dot[t] = w15_fdot2_u32(pw0, s_x[t][bo + 0], dot[t]);
                            dot[t] = w15_fdot2_u32(pw1, s_x[t][bo + 1], dot[t]);
                            dot[t] = w15_fdot2_u32(pw2, s_x[t][bo + 2], dot[t]);
                            dot[t] = w15_fdot2_u32(pw3, s_x[t][bo + 3], dot[t]);
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    const uint32_t w_cur = words[wi];
                    uint32_t pw0, pw1, pw2, pw3;
                    w15_unpack_d8_lut_to_4_f16x2(w_cur, s_d8_lut, pw0, pw1, pw2, pw3);
                    const int bo = x_off + wi * 4;
                    #pragma unroll
                    for (int t = 0; t < kTileT; ++t) {
                        if (t == 0 or t < m_cnt) {
                            if (s_x_fma[t][sub16] == 0U) {
                                dot[t] = w15_fdot2_u32(pw0, s_x[t][bo + 0], dot[t]);
                                dot[t] = w15_fdot2_u32(pw1, s_x[t][bo + 1], dot[t]);
                                dot[t] = w15_fdot2_u32(pw2, s_x[t][bo + 2], dot[t]);
                                dot[t] = w15_fdot2_u32(pw3, s_x[t][bo + 3], dot[t]);
                            } else {
                                const float base = ((w_cur & 0x80000000U) not_eq 0U) ? -7.5f : -8.0f;
                                const uint32_t p7 = static_cast<uint32_t>(__popc(w_cur & 0x01111111U)) & 1U;
                                const uint32_t n7 = (((w_cur >> 28U) & 7U) << 1U) | p7;
                                const int lc0 = c_sub + wi * 8;
                                const uint16_t* xp = g_x_bf16 + size_t(m_base + t) * size_t(x_stride) +
                                                     size_t(x_col_off + k0 + lc0);
                                for (int l8 = 0; l8 < 8; ++l8) {
                                    const float wv = w15_d8_lane_val(w_cur, l8, base, n7);
                                    const float xv = w15_bf16_to_f32(xp[l8]) * w15_bf16_to_f32(g_col_rms[k0 + lc0 + l8]);
                                    dot[t] = fmaf(wv, xv, dot[t]);
                                }
                            }
                        }
                    }
                }
            }
            #pragma unroll
            for (int t = 0; t < kTileT; ++t) {
                if (t == 0 or t < m_cnt) {
                    acc[t] = fmaf(dot[t], sf * s_x_sc[t][sub16], acc[t]);
                }
            }
        }
        __syncthreads();
    }

    if (r_ok) {
        if (g_out_off not_eq nullptr and g_out_items not_eq nullptr) {
            const uint32_t ob = g_out_off[w_row];
            const uint32_t oe = g_out_off[w_row + 1];
            for (uint32_t oi = ob + static_cast<uint32_t>(sub16); oi < oe; oi += 16U) {
                const uint32_t item = static_cast<uint32_t>(g_out_items[oi]);
                const uint32_t col = item & 0x1FFFU;
                const float delta = w15_outlier_code_to_delta(item >> 13U);
                const float dw = (delta * (static_cast<float>(sc_row[col >> 5U]) * rmax_inv255)) *
                                 w15_bf16_to_f32(g_col_rms[col]);
                #pragma unroll
                for (int t = 0; t < kTileT; ++t) {
                    if (t == 0 or t < m_cnt) {
                        const uint16_t xb = g_x_bf16[size_t(m_base + t) * size_t(x_stride) +
                                                     size_t(x_col_off) + size_t(col)];
                        acc[t] = fmaf(dw, w15_bf16_to_f32(xb), acc[t]);
                    }
                }
            }
        }

        #pragma unroll
        for (int t = 0; t < kTileT; ++t) {
            if (t == 0 or t < m_cnt) {
                float sum = acc[t];
                sum += __shfl_xor(sum, 1, 64);
                sum += __shfl_xor(sum, 2, 64);
                sum += __shfl_xor(sum, 4, 64);
                sum += __shfl_xor(sum, 8, 64);
                if (sub16 == 0) {
                    const size_t dst_idx = size_t(m_base + t) * size_t(y_stride) + size_t(y_col_off + r_out);
                    if (write_f32 not_eq 0) {
                        const float prev = (accum_f32 not_eq 0) ? g_out_f32[dst_idx] : 0.0f;
                        g_out_f32[dst_idx] = w15_clear_neg_zero(prev + sum);
                    } else {
                        g_out_bf16[dst_idx] = w15_f32_to_bf16_rne(sum);
                    }
                }
            }
        }
    }
}

template <int kTileT>
__global__ __launch_bounds__(256, 2)
void k_wave15_e8_dense_gemm(
    const uint32_t* __restrict__ g_d8_words,
    const uint8_t*  __restrict__ g_scales_u8,
    const float*    __restrict__ g_row_max,
    const uint16_t* __restrict__ g_col_rms,
    const uint32_t* __restrict__ g_out_off,
    const uint16_t* __restrict__ g_out_items,
    const uint16_t* __restrict__ g_x_bf16,
    uint16_t*       __restrict__ g_out_bf16,
    float*          __restrict__ g_out_f32,
    int rows, int cols, int m_base, int m_cnt, int write_f32, int accum_f32)
{
    d_wave15_e8_dense_gemm_impl<kTileT>(
        g_d8_words, g_scales_u8, g_row_max, g_col_rms, g_out_off, g_out_items,
        g_x_bf16, g_out_bf16, g_out_f32,
        rows, cols, cols, 0, rows, 0, 0, m_base, m_cnt, write_f32, accum_f32);
}

template <int kTileT>
__global__ __launch_bounds__(256, 2)
void k_wave15_e8_grouped_wo_a(
    const uint32_t* __restrict__ g_d8_words,
    const uint8_t*  __restrict__ g_scales_u8,
    const float*    __restrict__ g_row_max,
    const uint16_t* __restrict__ g_col_rms,
    const uint32_t* __restrict__ g_out_off,
    const uint16_t* __restrict__ g_out_items,
    const uint16_t* __restrict__ g_x_bf16,
    uint16_t*       __restrict__ g_out_bf16,
    int g_cnt, int m_base, int m_cnt)
{
    const int g = int(blockIdx.y);
    if (g >= g_cnt) return;
    d_wave15_e8_dense_gemm_impl<kTileT>(
        g_d8_words, g_scales_u8, g_row_max, g_col_rms, g_out_off, g_out_items,
        g_x_bf16, g_out_bf16, nullptr,
        1024, 4096,
        g_cnt * 4096, g * 4096,
        g_cnt * 1024, g * 1024,
        g * 1024,
        m_base, m_cnt, 0, 0);
}

// ============================================================================
// Kernel 2: Coalesced E8-RANS4 -> FP16 Unpack (2 KiB LDS LUT + uint4, 0 scratch)
// ============================================================================
__global__ __launch_bounds__(256, 4)
void k_wave15_e8_dense_unpack_f16(
    const uint32_t* __restrict__ g_d8_words,
    const uint8_t*  __restrict__ g_scales_u8,
    const float*    __restrict__ g_row_max,
    const uint16_t* __restrict__ g_col_rms,
    uint16_t*       __restrict__ g_w_f16_out,
    int row_begin,
    int row_count,
    int cols)
{
    __shared__ uint32_t s_d8_lut[2][256];
    const int tid = int(threadIdx.x);
    {
        const uint32_t n0 = uint32_t(tid) & 0xFU;
        const uint32_t n1 = uint32_t(tid) >> 4U;
        s_d8_lut[0][tid] = w15_perm_d8_pair_f16x2(n0, n1, 0U, 0x42403C00U);
        s_d8_lut[1][tid] = w15_perm_d8_pair_f16x2(n0, n1, 1U, 0x43413E38U);
    }
    __syncthreads();

    const int r_loc = tid >> 3;           // 0..31 (32 rows/WG)
    const int blk_l = tid & 7;            // 0..7 -> 32 cols/thread = 256 cols/WG
    const int rel_row = int(blockIdx.y) * 32 + r_loc;
    const int col0 = int(blockIdx.x) * 256 + blk_l * 32;
    if (rel_row >= row_count or col0 >= cols) return;
    const int row = row_begin + rel_row;

    const int kBlks = cols >> 5;
    const int kWords = cols >> 3;
    const int kb = col0 >> 5;
    const uint4 wq = *reinterpret_cast<const uint4*>(g_d8_words + size_t(row) * size_t(kWords) + size_t(kb) * 4U);
    const float sf = static_cast<float>(g_scales_u8[size_t(row) * size_t(kBlks) + size_t(kb)]) *
                     (g_row_max[row] * (1.0f / 255.0f));
    const uint32_t words[4] = {wq.x, wq.y, wq.z, wq.w};
    uint16_t* dst = g_w_f16_out + size_t(rel_row) * size_t(cols) + size_t(col0);
    const uint16_t* crp = g_col_rms + size_t(col0);

    #pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        uint32_t pw0, pw1, pw2, pw3;
        w15_unpack_d8_lut_to_4_f16x2(words[wi], s_d8_lut, pw0, pw1, pw2, pw3);
        const uint4 cr = *reinterpret_cast<const uint4*>(crp + size_t(wi * 8));
        const float2 l0 = __half22float2(*reinterpret_cast<const __half2*>(&pw0));
        const float2 l1 = __half22float2(*reinterpret_cast<const __half2*>(&pw1));
        const float2 l2 = __half22float2(*reinterpret_cast<const __half2*>(&pw2));
        const float2 l3 = __half22float2(*reinterpret_cast<const __half2*>(&pw3));
        const float c0 = __uint_as_float((cr.x & 0xFFFFU) << 16U) * sf;
        const float c1 = __uint_as_float(cr.x & 0xFFFF0000U) * sf;
        const float c2 = __uint_as_float((cr.y & 0xFFFFU) << 16U) * sf;
        const float c3 = __uint_as_float(cr.y & 0xFFFF0000U) * sf;
        const float c4 = __uint_as_float((cr.z & 0xFFFFU) << 16U) * sf;
        const float c5 = __uint_as_float(cr.z & 0xFFFF0000U) * sf;
        const float c6 = __uint_as_float((cr.w & 0xFFFFU) << 16U) * sf;
        const float c7 = __uint_as_float(cr.w & 0xFFFF0000U) * sf;

        uint4 out_u;
        out_u.x = static_cast<uint32_t>(w15_f32_to_f16_clamped(l0.x * c0)) |
                  (static_cast<uint32_t>(w15_f32_to_f16_clamped(l0.y * c1)) << 16U);
        out_u.y = static_cast<uint32_t>(w15_f32_to_f16_clamped(l1.x * c2)) |
                  (static_cast<uint32_t>(w15_f32_to_f16_clamped(l1.y * c3)) << 16U);
        out_u.z = static_cast<uint32_t>(w15_f32_to_f16_clamped(l2.x * c4)) |
                  (static_cast<uint32_t>(w15_f32_to_f16_clamped(l2.y * c5)) << 16U);
        out_u.w = static_cast<uint32_t>(w15_f32_to_f16_clamped(l3.x * c6)) |
                  (static_cast<uint32_t>(w15_f32_to_f16_clamped(l3.y * c7)) << 16U);
        *reinterpret_cast<uint4*>(dst + size_t(wi * 8)) = out_u;
    }
}

__global__ __launch_bounds__(256, 4)
void k_wave15_e8_apply_outliers_f16(
    const uint8_t*  __restrict__ g_scales_u8,
    const float*    __restrict__ g_row_max,
    const uint16_t* __restrict__ g_col_rms,
    const uint32_t* __restrict__ g_out_off,
    const uint16_t* __restrict__ g_out_items,
    uint16_t*       __restrict__ g_w_f16_out,
    int row_begin,
    int row_count,
    int cols)
{
    const int tid = int(threadIdx.x);
    const int rel_row = int(blockIdx.x) * 32 + (tid >> 3);  // 32 rows/WG
    const uint32_t sub8 = static_cast<uint32_t>(tid & 7);
    if (rel_row >= row_count) return;
    const int row = row_begin + rel_row;
    const uint32_t ob = g_out_off[row];
    const uint32_t oe = g_out_off[row + 1];
    if (ob >= oe) return;
    const int kBlks = cols >> 5;
    const float rmax_inv255 = g_row_max[row] * (1.0f / 255.0f);
    const uint8_t* sc_row = g_scales_u8 + size_t(row) * size_t(kBlks);
    uint16_t* dst = g_w_f16_out + size_t(rel_row) * size_t(cols);
    for (uint32_t oi = ob + sub8; oi < oe; oi += 8U) {
        const uint32_t item = static_cast<uint32_t>(g_out_items[oi]);
        const uint32_t col = item & 0x1FFFU;
        if (int(col) < cols) {
            const float delta = w15_outlier_code_to_delta(item >> 13U);
            const float dw = (delta * (static_cast<float>(sc_row[col >> 5U]) * rmax_inv255)) *
                             w15_bf16_to_f32(g_col_rms[col]);
            const float cur = w15_f16_to_f32(dst[col]);
            dst[col] = w15_f32_to_f16_clamped(cur + dw);
        }
    }
}

// ============================================================================
// Kernel 2B (Wave 15 Pass 5): Zero-Scratch LDS DS41EGK1 Engram 160 B/row Unpack
// [M, 8 * 160 B] -> [M, 2048] rotated BF16 (0 FP atomics, 0 -0.0f leaks)
// ============================================================================
__global__ __launch_bounds__(256, 4)
void k_wave15_engram_kdk160_unpack_bf16(
    const uint8_t* __restrict__ g_engram_e8,
    uint16_t*      __restrict__ g_engram_bf16,
    int M)
{
    const int tok = int(blockIdx.x);
    if (tok >= M) return;
    const int tid = int(threadIdx.x);

    __shared__ uint32_t s_d8_lut[2][256];
    __shared__ float    s_head[8][256];

    {
        const uint32_t n0 = uint32_t(tid) & 0xFU;
        const uint32_t n1 = uint32_t(tid) >> 4U;
        s_d8_lut[0][tid] = w15_perm_d8_pair_f16x2(n0, n1, 0U, 0x42403C00U);
        s_d8_lut[1][tid] = w15_perm_d8_pair_f16x2(n0, n1, 1U, 0x43413E38U);
    }
    __syncthreads();

    const int h_loc = tid >> 5;   // 0..7 local heads
    const int b = tid & 31;       // 0..31 E8 blocks/head (8 dims each)
    const uint8_t* row_ptr = g_engram_e8 + (size_t(tok) * 8ULL + size_t(h_loc)) * 160ULL;
    const uint32_t* d8_ptr = reinterpret_cast<const uint32_t*>(row_ptr);
    const uint16_t* sc_ptr = reinterpret_cast<const uint16_t*>(row_ptr + 128U);

    const uint32_t w = d8_ptr[b];
    const float sc = w15_f16_to_f32(sc_ptr[b >> 2]);
    uint32_t pw0, pw1, pw2, pw3;
    w15_unpack_d8_lut_to_4_f16x2(w, s_d8_lut, pw0, pw1, pw2, pw3);
    const float2 l0 = __half22float2(*reinterpret_cast<const __half2*>(&pw0));
    const float2 l1 = __half22float2(*reinterpret_cast<const __half2*>(&pw1));
    const float2 l2 = __half22float2(*reinterpret_cast<const __half2*>(&pw2));
    const float2 l3 = __half22float2(*reinterpret_cast<const __half2*>(&pw3));

    const int d0 = b << 3;
    s_head[h_loc][d0 + 0] = l0.x * sc;
    s_head[h_loc][d0 + 1] = l0.y * sc;
    s_head[h_loc][d0 + 2] = l1.x * sc;
    s_head[h_loc][d0 + 3] = l1.y * sc;
    s_head[h_loc][d0 + 4] = l2.x * sc;
    s_head[h_loc][d0 + 5] = l2.y * sc;
    s_head[h_loc][d0 + 6] = l3.x * sc;
    s_head[h_loc][d0 + 7] = l3.y * sc;
    __syncthreads();

    if (b == 0) {
        const uint16_t* kptr = reinterpret_cast<const uint16_t*>(row_ptr + 144U);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint16_t item = kptr[k];
            const int8_t q8 = static_cast<int8_t>(item >> 8U);
            if (q8 not_eq 0) {
                const uint32_t idx = static_cast<uint32_t>(item & 0xFFU);
                const float delta = static_cast<float>(q8) * (0.0625f * w15_f16_to_f32(sc_ptr[idx >> 5U]));
                s_head[h_loc][idx] = s_head[h_loc][idx] + delta;
            }
        }
    }
    __syncthreads();

    uint4 out_u;
    out_u.x = static_cast<uint32_t>(w15_f32_to_bf16_rne(s_head[h_loc][d0 + 0])) |
              (static_cast<uint32_t>(w15_f32_to_bf16_rne(s_head[h_loc][d0 + 1])) << 16U);
    out_u.y = static_cast<uint32_t>(w15_f32_to_bf16_rne(s_head[h_loc][d0 + 2])) |
              (static_cast<uint32_t>(w15_f32_to_bf16_rne(s_head[h_loc][d0 + 3])) << 16U);
    out_u.z = static_cast<uint32_t>(w15_f32_to_bf16_rne(s_head[h_loc][d0 + 4])) |
              (static_cast<uint32_t>(w15_f32_to_bf16_rne(s_head[h_loc][d0 + 5])) << 16U);
    out_u.w = static_cast<uint32_t>(w15_f32_to_bf16_rne(s_head[h_loc][d0 + 6])) |
              (static_cast<uint32_t>(w15_f32_to_bf16_rne(s_head[h_loc][d0 + 7])) << 16U);
    uint16_t* dst = g_engram_bf16 + size_t(tok) * 2048ULL + size_t(h_loc) * 256ULL + size_t(d0);
    *reinterpret_cast<uint4*>(dst) = out_u;
}

__device__ __forceinline__ uint32_t w15_rans4_decode_sym(
    uint32_t& x,
    uint32_t& p,
    uint32_t lim,
    const uint8_t* __restrict__ stream,
    const uint8_t* __restrict__ s_slot_to_sym,
    const uint32_t* __restrict__ s_freq_cum)
{
    const uint32_t slot = x & 4095U;
    const uint32_t sym = static_cast<uint32_t>(s_slot_to_sym[slot]);
    const uint32_t fc = s_freq_cum[sym];
    const uint32_t f = fc & 0xFFFFU;
    const uint32_t c = fc >> 16U;
    x = f * (x >> 12U) + slot - c;
    while (x < 4096U and p < lim) {
        x = (x << 8U) | static_cast<uint32_t>(stream[p++]);
    }
    return sym;
}

// ============================================================================
// Kernel 2B-R4 (Wave 15 Pass 5): Zero-Scratch 6.125 KiB-LDS 4-Lane rANS4 Unpack
//   grid = (8 local heads, ceil(M / 64)), block = 256 (64 tokens x 4 rANS4 lanes).
//   All 64 tokens share 1 head's 4 KiB slot_to_sym + 128 B freq_cum + 2 KiB mean/rms.
// ============================================================================
__global__ __launch_bounds__(256, 4)
void k_wave15_engram_rans4_unpack_bf16(
    const uint8_t*             __restrict__ g_engram_e8,
    const EngramRans4HeadMeta* __restrict__ g_head_meta_8,
    uint16_t*                  __restrict__ g_engram_bf16,
    int M)
{
    __shared__ uint8_t  s_slot_to_sym[4096];
    __shared__ uint32_t s_freq_cum[32];
    __shared__ float    s_col_mean[256];
    __shared__ float    s_col_rms[256];

    const int h_loc = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const EngramRans4HeadMeta* hm = g_head_meta_8 + h_loc;

    reinterpret_cast<uint4*>(s_slot_to_sym)[tid] = reinterpret_cast<const uint4*>(hm->slot_to_sym)[tid];
    if (tid < 32) {
        s_freq_cum[tid] = hm->freq_cum_packed[tid];
    }
    s_col_mean[tid] = hm->col_mean[tid];
    s_col_rms[tid] = hm->col_rms[tid];
    __syncthreads();

    const int tok = int(blockIdx.y) * 64 + (tid >> 2);
    const int lane = tid & 3;
    if (tok >= M) return;

    const uint8_t* pkt = g_engram_e8 + (size_t(tok) * 8ULL + size_t(h_loc)) * 160ULL;
    const uint16_t sc_f16 = static_cast<uint16_t>(uint32_t(pkt[0]) | (uint32_t(pkt[1]) << 8U));
    const float sc = w15_f16_to_f32(sc_f16);
    const uint8_t flags_b = pkt[15];
    uint16_t* dst_base = g_engram_bf16 + size_t(tok) * 2048ULL + size_t(h_loc) * 256ULL + size_t(lane * 64);

    if ((flags_b & 0x80U) not_eq 0U) {
        if (sc == 0.0f) {
            const uint4 z4 = make_uint4(0U, 0U, 0U, 0U);
            #pragma unroll
            for (int blk = 0; blk < 8; ++blk) {
                *reinterpret_cast<uint4*>(dst_base + size_t(blk * 8)) = z4;
            }
            return;
        }
        const uint32_t* d8_ptr = reinterpret_cast<const uint32_t*>(pkt + 16U) + lane * 8;
        for (int blk = 0; blk < 8; ++blk) {
            const uint32_t w = d8_ptr[blk];
            const float base = ((w & 0x80000000U) not_eq 0U) ? -7.5f : -8.0f;
            const uint32_t n0 = (w >> 0U) & 15U;
            const uint32_t n1 = (w >> 4U) & 15U;
            const uint32_t n2 = (w >> 8U) & 15U;
            const uint32_t n3 = (w >> 12U) & 15U;
            const uint32_t n4 = (w >> 16U) & 15U;
            const uint32_t n5 = (w >> 20U) & 15U;
            const uint32_t n6 = (w >> 24U) & 15U;
            const uint32_t p7 = (n0 ^ n1 ^ n2 ^ n3 ^ n4 ^ n5 ^ n6) & 1U;
            const uint32_t n7 = (((w >> 28U) & 7U) << 1U) | p7;
            const int c0 = lane * 64 + blk * 8;
            uint4 out_u;
            out_u.x = static_cast<uint32_t>(w15_f32_to_bf16_rne(s_col_mean[c0 + 0] + (float(n0) + base) * sc * s_col_rms[c0 + 0])) |
                      (static_cast<uint32_t>(w15_f32_to_bf16_rne(s_col_mean[c0 + 1] + (float(n1) + base) * sc * s_col_rms[c0 + 1])) << 16U);
            out_u.y = static_cast<uint32_t>(w15_f32_to_bf16_rne(s_col_mean[c0 + 2] + (float(n2) + base) * sc * s_col_rms[c0 + 2])) |
                      (static_cast<uint32_t>(w15_f32_to_bf16_rne(s_col_mean[c0 + 3] + (float(n3) + base) * sc * s_col_rms[c0 + 3])) << 16U);
            out_u.z = static_cast<uint32_t>(w15_f32_to_bf16_rne(s_col_mean[c0 + 4] + (float(n4) + base) * sc * s_col_rms[c0 + 4])) |
                      (static_cast<uint32_t>(w15_f32_to_bf16_rne(s_col_mean[c0 + 5] + (float(n5) + base) * sc * s_col_rms[c0 + 5])) << 16U);
            out_u.w = static_cast<uint32_t>(w15_f32_to_bf16_rne(s_col_mean[c0 + 6] + (float(n6) + base) * sc * s_col_rms[c0 + 6])) |
                      (static_cast<uint32_t>(w15_f32_to_bf16_rne(s_col_mean[c0 + 7] + (float(n7) + base) * sc * s_col_rms[c0 + 7])) << 16U);
            *reinterpret_cast<uint4*>(dst_base + size_t(blk * 8)) = out_u;
        }
        return;
    }

    uint32_t x = 0U;
    if (lane == 0) {
        x = uint32_t(pkt[2]) | (uint32_t(pkt[3]) << 8U) | ((uint32_t(pkt[4]) & 0x0FU) << 16U);
    } else if (lane == 1) {
        x = (uint32_t(pkt[4]) >> 4U) | (uint32_t(pkt[5]) << 4U) | (uint32_t(pkt[6]) << 12U);
    } else if (lane == 2) {
        x = uint32_t(pkt[7]) | (uint32_t(pkt[8]) << 8U) | ((uint32_t(pkt[9]) & 0x0FU) << 16U);
    } else {
        x = (uint32_t(pkt[9]) >> 4U) | (uint32_t(pkt[10]) << 4U) | (uint32_t(pkt[11]) << 12U);
    }
    const uint32_t l0 = uint32_t(pkt[12]);
    const uint32_t l1 = uint32_t(pkt[13]);
    const uint32_t l2 = uint32_t(pkt[14]);
    const uint32_t l3 = uint32_t(flags_b & 0x7FU);
    const uint32_t off = 16U + ((lane >= 1) ? l0 : 0U) + ((lane >= 2) ? l1 : 0U) + ((lane >= 3) ? l2 : 0U);
    const uint32_t lim = (lane == 0) ? l0 : ((lane == 1) ? l1 : ((lane == 2) ? l2 : l3));
    const uint8_t* stream = pkt + off;
    uint32_t p = 0U;

    for (int blk = 0; blk < 8; ++blk) {
        const uint32_t s0 = w15_rans4_decode_sym(x, p, lim, stream, s_slot_to_sym, s_freq_cum);
        const uint32_t s1 = w15_rans4_decode_sym(x, p, lim, stream, s_slot_to_sym, s_freq_cum);
        const uint32_t s2 = w15_rans4_decode_sym(x, p, lim, stream, s_slot_to_sym, s_freq_cum);
        const uint32_t s3 = w15_rans4_decode_sym(x, p, lim, stream, s_slot_to_sym, s_freq_cum);
        const uint32_t s4 = w15_rans4_decode_sym(x, p, lim, stream, s_slot_to_sym, s_freq_cum);
        const uint32_t s5 = w15_rans4_decode_sym(x, p, lim, stream, s_slot_to_sym, s_freq_cum);
        const uint32_t s6 = w15_rans4_decode_sym(x, p, lim, stream, s_slot_to_sym, s_freq_cum);
        const uint32_t s7 = w15_rans4_decode_sym(x, p, lim, stream, s_slot_to_sym, s_freq_cum);

        const uint32_t gf2_xor = (s0 ^ s1 ^ s2 ^ s3 ^ s4 ^ s5 ^ s6) & 1U;
        const uint32_t coset_bit = s7 & 1U;
        const uint32_t u7 = (s7 & ~1U) | gf2_xor;
        const float sh = 0.5f * float(coset_bit) - 16.0f;

        const int c0 = lane * 64 + blk * 8;
        uint4 out_u;
        out_u.x = static_cast<uint32_t>(w15_f32_to_bf16_rne(s_col_mean[c0 + 0] + (float(s0) + sh) * sc * s_col_rms[c0 + 0])) |
                  (static_cast<uint32_t>(w15_f32_to_bf16_rne(s_col_mean[c0 + 1] + (float(s1) + sh) * sc * s_col_rms[c0 + 1])) << 16U);
        out_u.y = static_cast<uint32_t>(w15_f32_to_bf16_rne(s_col_mean[c0 + 2] + (float(s2) + sh) * sc * s_col_rms[c0 + 2])) |
                  (static_cast<uint32_t>(w15_f32_to_bf16_rne(s_col_mean[c0 + 3] + (float(s3) + sh) * sc * s_col_rms[c0 + 3])) << 16U);
        out_u.z = static_cast<uint32_t>(w15_f32_to_bf16_rne(s_col_mean[c0 + 4] + (float(s4) + sh) * sc * s_col_rms[c0 + 4])) |
                  (static_cast<uint32_t>(w15_f32_to_bf16_rne(s_col_mean[c0 + 5] + (float(s5) + sh) * sc * s_col_rms[c0 + 5])) << 16U);
        out_u.w = static_cast<uint32_t>(w15_f32_to_bf16_rne(s_col_mean[c0 + 6] + (float(s6) + sh) * sc * s_col_rms[c0 + 6])) |
                  (static_cast<uint32_t>(w15_f32_to_bf16_rne(s_col_mean[c0 + 7] + (float(u7) + sh) * sc * s_col_rms[c0 + 7])) << 16U);
        *reinterpret_cast<uint4*>(dst_base + size_t(blk * 8)) = out_u;
    }
}

// ============================================================================
// Kernel 2C & 2D (Wave 15 Pass 5): Zero-Scratch GPU TP3 Tree Logit Verification
//   - O(1) seen_vocab_bitset + ancestor rep_pen + per-row argmax (0 B logit D2H)
//   - Zero-atomic deterministic ballot softmax sum_exp + tail compaction
// ============================================================================
__global__ __launch_bounds__(256, 4)
void k_wave15_tree_rep_pen_and_argmax(
    float*          __restrict__ g_logits,
    const uint32_t* __restrict__ g_seen_bits,
    const int32_t*  __restrict__ g_anc_toks,
    const uint8_t*  __restrict__ g_anc_lens,
    int M_rows,
    int vocab_offset,
    int vocab_rows,
    float rep_pen,
    float*          __restrict__ g_out_max,
    int32_t*        __restrict__ g_out_argmax)
{
    const int r = int(blockIdx.x);
    if (r >= M_rows) return;
    const int tid = int(threadIdx.x);

    __shared__ int32_t s_anc[16];
    __shared__ int     s_anc_len;
    __shared__ float   s_max[256];
    __shared__ int32_t s_id[256];

    if (tid == 0) {
        s_anc_len = (g_anc_lens not_eq nullptr) ? int(g_anc_lens[r]) : 0;
        if (s_anc_len > 16) s_anc_len = 16;
    }
    if (tid < 16) {
        s_anc[tid] = (g_anc_toks not_eq nullptr) ? g_anc_toks[r * 16 + tid] : -1;
    }
    __syncthreads();

    const bool do_rep = (rep_pen > 1.0001f);
    const float inv_rep = do_rep ? (1.0f / rep_pen) : 1.0f;
    const int anc_n = s_anc_len;
    float* row_l = g_logits + size_t(r) * size_t(vocab_rows);

    float best_v = -3.4028234e38f;
    int32_t best_id = vocab_offset;

    for (int v = tid; v < vocab_rows; v += 256) {
        float val = row_l[v];
        const int32_t gv = vocab_offset + v;
        if (do_rep) {
            bool seen = false;
            if (g_seen_bits not_eq nullptr) {
                seen = ((g_seen_bits[uint32_t(gv) >> 5U] >> (uint32_t(gv) & 31U)) & 1U) not_eq 0U;
            }
            if (not seen) {
                for (int a = 0; a < anc_n; ++a) {
                    if (s_anc[a] == gv) {
                        seen = true;
                        break;
                    }
                }
            }
            if (seen) {
                val = (val > 0.0f) ? (val * inv_rep) : (val * rep_pen);
                row_l[v] = val;
            }
        }
        if (val > best_v or (val == best_v and gv < best_id)) {
            best_v = val;
            best_id = gv;
        }
    }

    s_max[tid] = best_v;
    s_id[tid] = best_id;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const float ov = s_max[tid + stride];
            const int32_t oi = s_id[tid + stride];
            if (ov > s_max[tid] or (ov == s_max[tid] and oi < s_id[tid])) {
                s_max[tid] = ov;
                s_id[tid] = oi;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        g_out_max[r] = s_max[0];
        g_out_argmax[r] = s_id[0];
    }
}

__global__ __launch_bounds__(256, 4)
void k_wave15_tree_softmax_compact(
    const float* __restrict__ g_logits,
    const float* __restrict__ g_global_max,
    int M_rows,
    int vocab_offset,
    int vocab_rows,
    float inv_temp,
    double*      __restrict__ g_out_sum_exp,
    int32_t*     __restrict__ g_out_cand_ids,
    float*       __restrict__ g_out_cand_exp,
    uint32_t*    __restrict__ g_out_cand_cnt,
    uint32_t*    __restrict__ g_out_overflow,
    int max_cands_per_row)
{
    const int r = int(blockIdx.x);
    if (r >= M_rows) return;
    const int tid = int(threadIdx.x);
    const uint32_t lane = static_cast<uint32_t>(tid & 63);
    const uint32_t wave = static_cast<uint32_t>(tid >> 6);

    __shared__ double   s_sum[256];
    __shared__ uint32_t s_wave_cnt[4];
    __shared__ uint32_t s_blk_off;

    if (tid == 0) s_blk_off = 0U;
    __syncthreads();

    const float gmax = g_global_max[r];
    const float* row_l = g_logits + size_t(r) * size_t(vocab_rows);
    int32_t* dst_ids = g_out_cand_ids + size_t(r) * size_t(max_cands_per_row);
    float* dst_exp = g_out_cand_exp + size_t(r) * size_t(max_cands_per_row);
    double local_sum = 0.0;

    for (int v0 = 0; v0 < vocab_rows; v0 += 256) {
        const int v = v0 + tid;
        float ef = 0.0f;
        bool keep = false;
        if (v < vocab_rows) {
            const float dx = (row_l[v] - gmax) * inv_temp;
            if (dx > -80.0f) {
                ef = __expf(fminf(dx, 0.0f));
                local_sum += static_cast<double>(ef);
                keep = (dx > -22.0f and ef > 0.0f);
            }
        }
        const uint64_t bmask = __ballot(keep ? 1 : 0);
        const uint32_t w_cnt = static_cast<uint32_t>(__popcll(bmask));
        const uint64_t low_mask = (lane == 0U) ? 0ULL : ((1ULL << lane) - 1ULL);
        const uint32_t lane_off = static_cast<uint32_t>(__popcll(bmask & low_mask));
        if (lane == 0U) s_wave_cnt[wave] = w_cnt;
        __syncthreads();

        const uint32_t w0 = s_wave_cnt[0];
        const uint32_t w1 = s_wave_cnt[1];
        const uint32_t w2 = s_wave_cnt[2];
        const uint32_t w3 = s_wave_cnt[3];
        const uint32_t chunk_tot = w0 + w1 + w2 + w3;
        if (chunk_tot > 0U) {
            const uint32_t cur_off = s_blk_off;
            const uint32_t w_base = (wave == 0U) ? 0U : ((wave == 1U) ? w0 : ((wave == 2U) ? (w0 + w1) : (w0 + w1 + w2)));
            if (keep) {
                const uint32_t dst_i = cur_off + w_base + lane_off;
                if (int(dst_i) < max_cands_per_row) {
                    dst_ids[dst_i] = vocab_offset + v;
                    dst_exp[dst_i] = ef;
                }
            }
            __syncthreads();
            if (tid == 0) s_blk_off = cur_off + chunk_tot;
            __syncthreads();
        }
    }

    s_sum[tid] = local_sum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) s_sum[tid] += s_sum[tid + stride];
        __syncthreads();
    }

    if (tid == 0) {
        const uint32_t tot = s_blk_off;
        g_out_sum_exp[r] = s_sum[0];
        g_out_cand_cnt[r] = (int(tot) <= max_cands_per_row) ? tot : static_cast<uint32_t>(max_cands_per_row);
        g_out_overflow[r] = (int(tot) > max_cands_per_row) ? 1U : 0U;
    }
}

// ============================================================================
// Kernel 3: SO(512) Block-8 Orthogonal Conjugation + Leading 4-Byte
// E8 / 2E8 (1 + 120 + 135 = 256) Venkov 7-Design POVM / Shell-2 PVM Extractor
// ============================================================================
__device__ __forceinline__ uint8_t w15_project_8d_e8_coset_dev(
    float y0, float y1, float y2, float y3,
    float y4, float y5, float y6, float y7) noexcept
{
    // Exact 8D Sylvester-Hadamard SO(8) block rotation (H_8 / sqrt(8), det = +1)
    const float a0 = y0 + y1, a1 = y0 - y1, a2 = y2 + y3, a3 = y2 - y3;
    const float a4 = y4 + y5, a5 = y4 - y5, a6 = y6 + y7, a7 = y6 - y7;
    const float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
    const float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
    const float s = 0.35355339059327376f;  // 1 / sqrt(8)
    const float r0 = (b0 + b4) * s;
    const float r1 = (b1 + b5) * s;
    const float r2 = (b2 + b6) * s;
    const float r3 = (b3 + b7) * s;
    const float r4 = (b0 - b4) * s;
    const float r5 = (b1 - b5) * s;
    const float r6 = (b2 - b6) * s;
    const float r7 = (b3 - b7) * s;

    const float n2 = r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3 +
                     r4 * r4 + r5 * r5 + r6 * r6 + r7 * r7;
    if (n2 <= 1e-12f) return 0U;
    const float inv_n = rsqrtf(n2);
    const float u0 = r0 * inv_n, u1 = r1 * inv_n, u2 = r2 * inv_n, u3 = r3 * inv_n;
    const float u4 = r4 * inv_n, u5 = r5 * inv_n, u6 = r6 * inv_n, u7 = r7 * inv_n;

    // Fast exact nearest E8 Shell-1 antipodal root across Family A (56 pairs) and Family B (64 pairs)
    // without allocating any local array (ScratchSize == 0).
    // Family A: find top-2 largest |u_i| coordinates directly (exact argmax of |u_i +- u_j| / sqrt(2)).
    int i1 = 0, i2 = 1;
    float m1 = -1.0f, m2 = -1.0f;
    float v1 = 0.0f, v2 = 0.0f;
#define W15_UPD_A(IDX, VAL) do { \
        const float _av = fabsf(VAL); \
        if (_av > m1) { m2 = m1; i2 = i1; v2 = v1; m1 = _av; i1 = (IDX); v1 = (VAL); } \
        else if (_av > m2) { m2 = _av; i2 = (IDX); v2 = (VAL); } \
    } while (0)
    W15_UPD_A(0, u0); W15_UPD_A(1, u1); W15_UPD_A(2, u2); W15_UPD_A(3, u3);
    W15_UPD_A(4, u4); W15_UPD_A(5, u5); W15_UPD_A(6, u6); W15_UPD_A(7, u7);
#undef W15_UPD_A
    const float fam_a_score = (m1 + m2) * 0.70710678118654752f;
    const int lo_i = (i1 < i2) ? i1 : i2;
    const int hi_i = (i1 < i2) ? i2 : i1;
    const int same_sgn = ((v1 * v2) >= 0.0f) ? 1 : 0;
    // Pair index in [0..27]: sum_{k=0..lo_i-1} (7 - k) + (hi_i - lo_i - 1)
    const int pair_idx = (lo_i * (15 - lo_i)) / 2 + (hi_i - lo_i - 1);
    const int fam_a_id = 1 + pair_idx * 2 + same_sgn;  // [1..56]

    // Family B: (+-1/2)^8 with even number of minus signs; exact argmax is sign(u_i) with
    // smallest-|u_i| flipped if parity is odd.
    float min_abs = 1e9f;
    int min_idx = 0;
    uint32_t sgn_mask = 0U;
    float sum_abs = 0.0f;
#define W15_SCAN_B(IDX, VAL) do { \
        const float _av = fabsf(VAL); \
        sum_abs += _av; \
        if ((VAL) < 0.0f) sgn_mask |= (1U << static_cast<unsigned>(IDX)); \
        if (_av < min_abs) { min_abs = _av; min_idx = (IDX); } \
    } while (0)
    W15_SCAN_B(0, u0); W15_SCAN_B(1, u1); W15_SCAN_B(2, u2); W15_SCAN_B(3, u3);
    W15_SCAN_B(4, u4); W15_SCAN_B(5, u5); W15_SCAN_B(6, u6); W15_SCAN_B(7, u7);
#undef W15_SCAN_B
    const uint32_t parity = static_cast<uint32_t>(__popc(sgn_mask)) & 1U;
    if (parity not_eq 0U) {
        sgn_mask ^= (1U << static_cast<unsigned>(min_idx));
        sum_abs -= 2.0f * min_abs;
    }
    const float fam_b_score = sum_abs * 0.35355339059327376f;  // 1 / sqrt(8)
    // Canonical antipodal fold: ensure bit 0 is 0
    if ((sgn_mask & 1U) not_eq 0U) sgn_mask ^= 0xFFU;
    // Compact 7-bit even-parity mask into [0..63] via bits [1..6]
    const int fam_b_id = 57 + static_cast<int>((sgn_mask >> 1U) & 0x3FU);  // [57..120]

    const float best1 = fmaxf(fam_a_score, fam_b_score);
    const float best2 = fminf(fam_a_score, fam_b_score);
    const int best_l = (fam_a_score >= fam_b_score) ? fam_a_id : fam_b_id;
    const int second_l = (fam_a_score >= fam_b_score) ? fam_b_id : fam_a_id;

    // Deep-hole / Cramer OP-3 Shell-2 boundary classifier -> [121..255]
    if (best1 < 0.68f or (best1 - best2) < 0.085f) {
        const uint32_t h = (static_cast<uint32_t>(best_l) * 131U +
                            static_cast<uint32_t>(second_l) * 17U) % 135U;
        return static_cast<uint8_t>(121U + h);
    }
    return static_cast<uint8_t>(best_l);
}

__global__ __launch_bounds__(256, 4)
void k_wave15_swiglu10_split_bf16(
    const uint16_t* __restrict__ g_gateup_bf16,
    uint16_t*       __restrict__ g_out_bf16,
    int M,
    int inter_dim)
{
    const int idx = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int tot = M * inter_dim;
    if (idx >= tot) return;
    const int m = idx / inter_dim;
    const int c = idx - m * inter_dim;
    const size_t base = size_t(m) * size_t(2 * inter_dim);
    const float g = fminf(w15_bf16_to_f32(g_gateup_bf16[base + size_t(c)]), 10.0f);
    const float u = fmaxf(-10.0f, fminf(10.0f, w15_bf16_to_f32(g_gateup_bf16[base + size_t(inter_dim + c)])));
    const float y = w15_clear_neg_zero((g / (1.0f + __expf(-g))) * u);
    g_out_bf16[idx] = w15_f32_to_bf16_rne(y);
}

__global__ __launch_bounds__(64, 4)
void k_wave15_ckv_so512_e8_coset4(
    const uint16_t* __restrict__ g_ckv_bf16,
    uint32_t*       __restrict__ g_coset4_out,
    int M)
{
    const int row = int(blockIdx.x) * 64 + int(threadIdx.x);
    if (row >= M) return;
    const uint16_t* rptr = g_ckv_bf16 + size_t(row) * 512ULL;
    // Extract 4 leading spectral 8D blocks (dims 0..31) -> 4-byte coset tuple (b_0..b_3)
    uint32_t packed = 0U;
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        const uint4 q = *reinterpret_cast<const uint4*>(rptr + size_t(d * 8));
        const float v0 = __uint_as_float((q.x & 0xFFFFU) << 16U);
        const float v1 = __uint_as_float(q.x & 0xFFFF0000U);
        const float v2 = __uint_as_float((q.y & 0xFFFFU) << 16U);
        const float v3 = __uint_as_float(q.y & 0xFFFF0000U);
        const float v4 = __uint_as_float((q.z & 0xFFFFU) << 16U);
        const float v5 = __uint_as_float(q.z & 0xFFFF0000U);
        const float v6 = __uint_as_float((q.w & 0xFFFFU) << 16U);
        const float v7 = __uint_as_float(q.w & 0xFFFF0000U);
        const uint8_t cid = w15_project_8d_e8_coset_dev(v0, v1, v2, v3, v4, v5, v6, v7);
        packed |= (static_cast<uint32_t>(cid) << static_cast<unsigned>(d * 8));
    }
    g_coset4_out[row] = packed;
}

template <typename T>
bool upload_checked_buf(
    const SafetensorsMmap& st,
    const std::string& name,
    size_t expected_elems,
    T*& dst_ptr,
    std::vector<void*>& allocs,
    size_t& bytes_accum,
    std::string& err)
{
    if (not st.contains(name)) {
        err = "missing tensor " + name;
        return false;
    }
    const auto& ent = st.at(name);
    const size_t want_bytes = expected_elems * sizeof(T);
    if (ent.byte_size() not_eq want_bytes) {
        err = "size mismatch for " + name;
        return false;
    }
    void* p = nullptr;
    if (want_bytes > 0U) {
        if (hipMalloc(&p, want_bytes) not_eq hipSuccess or p == nullptr) {
            err = "hipMalloc failed for " + name;
            return false;
        }
        if (hipMemcpy(p, st.tensor_bytes(name), want_bytes, hipMemcpyHostToDevice) not_eq hipSuccess) {
            (void)hipFree(p);
            err = "hipMemcpy failed for " + name;
            return false;
        }
        allocs.push_back(p);
        bytes_accum += want_bytes;
    }
    dst_ptr = static_cast<T*>(p);
    return true;
}

}  // namespace

bool load_e8_dense_matrix_to_gpu(
    const std::string& st_path,
    const std::string& prefix,
    E8Rans4DenseMatrixGpu& out,
    std::vector<void*>& device_allocs,
    std::string& err)
{
    out = E8Rans4DenseMatrixGpu{};
    try {
        SafetensorsMmap st(st_path);
        const std::string k_d8 = prefix + ".d8_words";
        if (not st.contains(k_d8)) {
            err = "missing " + k_d8 + " in " + st_path;
            return false;
        }
        const auto& ed8 = st.at(k_d8);
        if (ed8.shape.size() not_eq 2U) {
            err = "invalid rank for " + k_d8;
            return false;
        }
        const int rows = static_cast<int>(ed8.shape[0]);
        const int words_per_row = static_cast<int>(ed8.shape[1]);
        const int cols = words_per_row * 8;
        if (rows <= 0 or cols <= 0 or (cols & 255) not_eq 0) {
            err = "invalid shape for " + k_d8;
            return false;
        }
        size_t total_b = 0U;
        if (not upload_checked_buf<uint32_t>(st, k_d8, size_t(rows) * size_t(words_per_row),
                                             out.d_d8_words, device_allocs, total_b, err)) return false;
        if (not upload_checked_buf<uint8_t>(st, prefix + ".scales_u8", size_t(rows) * size_t(cols >> 5),
                                            out.d_scales_u8, device_allocs, total_b, err)) return false;
        if (not upload_checked_buf<float>(st, prefix + ".row_max", size_t(rows),
                                          out.d_row_max, device_allocs, total_b, err)) return false;
        if (not upload_checked_buf<uint16_t>(st, prefix + ".col_rms", size_t(cols),
                                             out.d_col_rms, device_allocs, total_b, err)) return false;
        if (st.contains(prefix + ".out_off") and st.contains(prefix + ".out_items")) {
            const uint64_t oitems_bytes = st.at(prefix + ".out_items").byte_size();
            const uint32_t n_out = static_cast<uint32_t>(oitems_bytes / sizeof(uint16_t));
            if (n_out > 0U) {
                if (not upload_checked_buf<uint32_t>(st, prefix + ".out_off", size_t(rows + 1),
                                                     out.d_out_off, device_allocs, total_b, err)) return false;
                if (not upload_checked_buf<uint16_t>(st, prefix + ".out_items", size_t(n_out),
                                                     out.d_out_items, device_allocs, total_b, err)) return false;
                out.total_outliers = n_out;
            }
        }
        out.rows = rows;
        out.cols = cols;
        out.hbm_bytes = total_b;
        out.active = true;
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        return false;
    }
}

void launch_wave15_e8_dense_gemm(
    const E8Rans4DenseMatrixGpu& mat,
    const uint16_t* d_x_bf16,
    uint16_t* d_out_bf16,
    float* d_out_f32,
    int M,
    bool write_f32,
    bool accumulate_f32,
    hipStream_t stream)
{
    if (not mat.active or M <= 0 or mat.rows <= 0 or mat.cols <= 0) return;
    const dim3 grid(static_cast<uint32_t>((mat.rows + 15) / 16), 1U, 1U);
    const uint32_t* oo = (mat.total_outliers > 0U) ? mat.d_out_off : nullptr;
    const uint16_t* oi = (mat.total_outliers > 0U) ? mat.d_out_items : nullptr;
    const int wf32 = write_f32 ? 1 : 0;
    const int af32 = accumulate_f32 ? 1 : 0;

    for (int m0 = 0; m0 < M; m0 += 16) {
        const int cur = std::min(16, M - m0);
        if (cur == 1) {
            k_wave15_e8_dense_gemm<1><<<grid, dim3(256U), 0, stream>>>(
                mat.d_d8_words, mat.d_scales_u8, mat.d_row_max, mat.d_col_rms, oo, oi,
                d_x_bf16, d_out_bf16, d_out_f32, mat.rows, mat.cols, m0, 1, wf32, af32);
        } else if (cur == 2) {
            k_wave15_e8_dense_gemm<2><<<grid, dim3(256U), 0, stream>>>(
                mat.d_d8_words, mat.d_scales_u8, mat.d_row_max, mat.d_col_rms, oo, oi,
                d_x_bf16, d_out_bf16, d_out_f32, mat.rows, mat.cols, m0, 2, wf32, af32);
        } else if (cur <= 4) {
            k_wave15_e8_dense_gemm<4><<<grid, dim3(256U), 0, stream>>>(
                mat.d_d8_words, mat.d_scales_u8, mat.d_row_max, mat.d_col_rms, oo, oi,
                d_x_bf16, d_out_bf16, d_out_f32, mat.rows, mat.cols, m0, cur, wf32, af32);
        } else if (cur <= 6) {
            k_wave15_e8_dense_gemm<6><<<grid, dim3(256U), 0, stream>>>(
                mat.d_d8_words, mat.d_scales_u8, mat.d_row_max, mat.d_col_rms, oo, oi,
                d_x_bf16, d_out_bf16, d_out_f32, mat.rows, mat.cols, m0, cur, wf32, af32);
        } else if (cur <= 8) {
            k_wave15_e8_dense_gemm<8><<<grid, dim3(256U), 0, stream>>>(
                mat.d_d8_words, mat.d_scales_u8, mat.d_row_max, mat.d_col_rms, oo, oi,
                d_x_bf16, d_out_bf16, d_out_f32, mat.rows, mat.cols, m0, cur, wf32, af32);
        } else {
            k_wave15_e8_dense_gemm<16><<<grid, dim3(256U), 0, stream>>>(
                mat.d_d8_words, mat.d_scales_u8, mat.d_row_max, mat.d_col_rms, oo, oi,
                d_x_bf16, d_out_bf16, d_out_f32, mat.rows, mat.cols, m0, cur, wf32, af32);
        }
    }
}

void launch_wave15_e8_grouped_wo_a(
    const E8Rans4DenseMatrixGpu& mat,
    const uint16_t* d_x_bf16,
    uint16_t* d_out_bf16,
    int M,
    int g_cnt,
    hipStream_t stream)
{
    if (not mat.active or M <= 0 or g_cnt <= 0) return;
    const dim3 grid(64U, static_cast<uint32_t>(g_cnt), 1U);  // 64 * 16 = 1024 rows/group
    const uint32_t* oo = (mat.total_outliers > 0U) ? mat.d_out_off : nullptr;
    const uint16_t* oi = (mat.total_outliers > 0U) ? mat.d_out_items : nullptr;

    for (int m0 = 0; m0 < M; m0 += 16) {
        const int cur = std::min(16, M - m0);
        if (cur == 1) {
            k_wave15_e8_grouped_wo_a<1><<<grid, dim3(256U), 0, stream>>>(
                mat.d_d8_words, mat.d_scales_u8, mat.d_row_max, mat.d_col_rms, oo, oi,
                d_x_bf16, d_out_bf16, g_cnt, m0, 1);
        } else if (cur == 2) {
            k_wave15_e8_grouped_wo_a<2><<<grid, dim3(256U), 0, stream>>>(
                mat.d_d8_words, mat.d_scales_u8, mat.d_row_max, mat.d_col_rms, oo, oi,
                d_x_bf16, d_out_bf16, g_cnt, m0, 2);
        } else if (cur <= 4) {
            k_wave15_e8_grouped_wo_a<4><<<grid, dim3(256U), 0, stream>>>(
                mat.d_d8_words, mat.d_scales_u8, mat.d_row_max, mat.d_col_rms, oo, oi,
                d_x_bf16, d_out_bf16, g_cnt, m0, cur);
        } else if (cur <= 6) {
            k_wave15_e8_grouped_wo_a<6><<<grid, dim3(256U), 0, stream>>>(
                mat.d_d8_words, mat.d_scales_u8, mat.d_row_max, mat.d_col_rms, oo, oi,
                d_x_bf16, d_out_bf16, g_cnt, m0, cur);
        } else if (cur <= 8) {
            k_wave15_e8_grouped_wo_a<8><<<grid, dim3(256U), 0, stream>>>(
                mat.d_d8_words, mat.d_scales_u8, mat.d_row_max, mat.d_col_rms, oo, oi,
                d_x_bf16, d_out_bf16, g_cnt, m0, cur);
        } else {
            k_wave15_e8_grouped_wo_a<16><<<grid, dim3(256U), 0, stream>>>(
                mat.d_d8_words, mat.d_scales_u8, mat.d_row_max, mat.d_col_rms, oo, oi,
                d_x_bf16, d_out_bf16, g_cnt, m0, cur);
        }
    }
}

void launch_wave15_e8_dense_unpack_f16_rows(
    const E8Rans4DenseMatrixGpu& mat,
    uint16_t* d_w_f16_out,
    int row_begin,
    int row_count,
    hipStream_t stream)
{
    if (not mat.active or d_w_f16_out == nullptr or row_begin < 0 or row_count <= 0 or
        row_begin + row_count > mat.rows or mat.cols <= 0) {
        return;
    }
    const dim3 grid(static_cast<uint32_t>((mat.cols + 255) / 256),
                    static_cast<uint32_t>((row_count + 31) / 32), 1U);
    k_wave15_e8_dense_unpack_f16<<<grid, dim3(256U), 0, stream>>>(
        mat.d_d8_words, mat.d_scales_u8, mat.d_row_max, mat.d_col_rms,
        d_w_f16_out, row_begin, row_count, mat.cols);
    if (mat.total_outliers > 0U and mat.d_out_off not_eq nullptr and mat.d_out_items not_eq nullptr) {
        const dim3 og(static_cast<uint32_t>((row_count + 31) / 32), 1U, 1U);
        k_wave15_e8_apply_outliers_f16<<<og, dim3(256U), 0, stream>>>(
            mat.d_scales_u8, mat.d_row_max, mat.d_col_rms,
            mat.d_out_off, mat.d_out_items, d_w_f16_out, row_begin, row_count, mat.cols);
    }
}

void launch_wave15_e8_dense_unpack_f16(
    const E8Rans4DenseMatrixGpu& mat,
    uint16_t* d_w_f16_out,
    hipStream_t stream)
{
    launch_wave15_e8_dense_unpack_f16_rows(mat, d_w_f16_out, 0, mat.rows, stream);
}

void launch_wave15_engram_rans4_unpack_bf16(
    const uint8_t* d_engram_in_e8,
    const EngramRans4HeadMeta* d_head_meta_8,
    uint16_t* d_engram_out_bf16,
    int M,
    hipStream_t stream)
{
    if (d_engram_in_e8 == nullptr or d_head_meta_8 == nullptr or d_engram_out_bf16 == nullptr or M <= 0) return;
    const dim3 grid(8U, static_cast<uint32_t>((M + 63) / 64), 1U);
    k_wave15_engram_rans4_unpack_bf16<<<grid, dim3(256U), 0, stream>>>(
        d_engram_in_e8, d_head_meta_8, d_engram_out_bf16, M);
}

void launch_wave15_engram_kdk160_unpack_bf16(
    const uint8_t* d_engram_in_e8,
    uint16_t* d_engram_out_bf16,
    int M,
    hipStream_t stream)
{
    if (d_engram_in_e8 == nullptr or d_engram_out_bf16 == nullptr or M <= 0) return;
    k_wave15_engram_kdk160_unpack_bf16<<<dim3(static_cast<uint32_t>(M), 1U, 1U), dim3(256U), 0, stream>>>(
        d_engram_in_e8, d_engram_out_bf16, M);
}

void launch_wave15_tree_rep_pen_and_argmax(
    float* d_logits_part_f32,
    const uint32_t* d_seen_vocab_bits,
    const int32_t* d_anc_toks_flat,
    const uint8_t* d_anc_lens,
    int M_rows,
    int vocab_offset,
    int vocab_rows,
    float rep_pen,
    float* d_out_row_max,
    int32_t* d_out_row_argmax,
    hipStream_t stream)
{
    if (d_logits_part_f32 == nullptr or M_rows <= 0 or vocab_rows <= 0) return;
    k_wave15_tree_rep_pen_and_argmax<<<dim3(static_cast<uint32_t>(M_rows), 1U, 1U), dim3(256U), 0, stream>>>(
        d_logits_part_f32, d_seen_vocab_bits, d_anc_toks_flat, d_anc_lens,
        M_rows, vocab_offset, vocab_rows, rep_pen, d_out_row_max, d_out_row_argmax);
}

void launch_wave15_tree_softmax_compact(
    const float* d_logits_part_f32,
    const float* d_global_row_max,
    int M_rows,
    int vocab_offset,
    int vocab_rows,
    float inv_temp,
    double* d_out_sum_exp,
    int32_t* d_out_cand_ids,
    float* d_out_cand_exp,
    uint32_t* d_out_cand_cnt,
    uint32_t* d_out_overflow,
    int max_cands_per_row,
    hipStream_t stream)
{
    if (d_logits_part_f32 == nullptr or M_rows <= 0 or vocab_rows <= 0 or max_cands_per_row <= 0) return;
    k_wave15_tree_softmax_compact<<<dim3(static_cast<uint32_t>(M_rows), 1U, 1U), dim3(256U), 0, stream>>>(
        d_logits_part_f32, d_global_row_max, M_rows, vocab_offset, vocab_rows, inv_temp,
        d_out_sum_exp, d_out_cand_ids, d_out_cand_exp, d_out_cand_cnt, d_out_overflow, max_cands_per_row);
}

void launch_wave15_swiglu10_split_bf16(
    const uint16_t* d_gateup_bf16,
    uint16_t* d_out_bf16,
    int M,
    int inter_dim,
    hipStream_t stream)
{
    const int tot = M * inter_dim;
    if (tot <= 0 or d_gateup_bf16 == nullptr or d_out_bf16 == nullptr) return;
    const dim3 grid(static_cast<uint32_t>((tot + 255) / 256), 1U, 1U);
    k_wave15_swiglu10_split_bf16<<<grid, dim3(256U), 0, stream>>>(d_gateup_bf16, d_out_bf16, M, inter_dim);
}

void launch_wave15_ckv_so512_e8_coset4(
    const uint16_t* d_ckv_bf16,
    uint32_t* d_coset4_out,
    int M,
    hipStream_t stream)
{
    if (d_ckv_bf16 == nullptr or d_coset4_out == nullptr or M <= 0) return;
    const dim3 grid(static_cast<uint32_t>((M + 63) / 64), 1U, 1U);
    k_wave15_ckv_so512_e8_coset4<<<grid, dim3(64U), 0, stream>>>(d_ckv_bf16, d_coset4_out, M);
}

}  // namespace dsv41
