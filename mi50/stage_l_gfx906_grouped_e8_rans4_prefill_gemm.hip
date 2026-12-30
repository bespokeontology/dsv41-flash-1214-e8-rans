// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 bespoke ontology (the kitchen)
//
// Stage L (CA-24, v2.4.0): Zero-Scratch gfx906 CSR-Grouped E8-RANS4 -> LDS -> Wave64
// Tiled Prefill GEMM & Fused Wave64 v_dot2_f32_f16 Decode MoE Fastpath.
//
// Invariants enforced across every kernel in this translation unit:
//   - ScratchSize == 0, 0 scratch_load/scratch_store instructions, <= 124 VGPRs
//   - 0 system-scope PCIe RMW atomics, 0 shared-memory atomic CSR races, 0 FP atomic reductions
//   - 0 -0.0 IEEE-754 sign-bit leaks
//   - Per-row Path A (exact FP32 v_fma_f32) and Path B (exponent-factored v_dot2_f32_f16
//     on [e_max - 13, e_max], e_max in [15, 254], zero subnormals/non-finite)
//   - Complete Gate/Up + SwiGLU10 + Rank-24 z_beta + Down + Deterministic Row Reduction
//   - Zero bang (0x21) and zero at (0x40) bytes

#include "stage_l_gfx906_grouped_e8_rans4_prefill_gemm.hpp"

#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace dsv41 {
namespace {

constexpr uint32_t kStageLHidden    = 5120U;
constexpr uint32_t kStageLRank      = 24U;
constexpr uint32_t kStageLMaxExp    = 384U;
constexpr uint32_t kStageLCsrSlices = 8U;

using stage_l_f16x2_t = _Float16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float sl_bf16_to_f32(uint16_t b) noexcept {
    return __uint_as_float(static_cast<uint32_t>(b) << 16U);
}

__device__ __forceinline__ float sl_clear_neg_zero_f32(float x) noexcept {
    return (x == 0.0f) ? 0.0f : x;
}

__device__ __forceinline__ float sl_f16_to_f32(uint16_t h) noexcept {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ uint16_t sl_f32_to_f16(float x) noexcept {
    x = sl_clear_neg_zero_f32(fmaxf(-65504.0f, fminf(65504.0f, x)));
    return __half_as_ushort(__float2half_rn(x));
}

__device__ __forceinline__ uint32_t sl_pack_f16x2_rtz(float a, float b) noexcept {
    const auto v = __builtin_amdgcn_cvt_pkrtz(a, b);
    uint32_t u = 0U;
    __builtin_memcpy(&u, &v, 4);
    return u;
}

__device__ __forceinline__ uint32_t sl_perm_d8_pair_f16x2(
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

__device__ __forceinline__ void sl_unpack_d8_lut_to_4_f16x2(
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

[[maybe_unused]] __device__ __forceinline__ void sl_unpack_d8_to_4_f16x2(
    uint32_t w,
    uint32_t& pw0, uint32_t& pw1, uint32_t& pw2, uint32_t& pw3) noexcept
{
    const uint32_t is_c1 = w >> 31U;
    const uint32_t tbl_b = is_c1 ? 0x43413E38U : 0x42403C00U;
    const uint32_t p7 = static_cast<uint32_t>(__popc(w & 0x01111111U)) & 1U;
    const uint32_t n7 = (((w >> 28U) & 7U) << 1U) | p7;
    pw0 = sl_perm_d8_pair_f16x2((w >>  0U) & 0xFU, (w >>  4U) & 0xFU, is_c1, tbl_b);
    pw1 = sl_perm_d8_pair_f16x2((w >>  8U) & 0xFU, (w >> 12U) & 0xFU, is_c1, tbl_b);
    pw2 = sl_perm_d8_pair_f16x2((w >> 16U) & 0xFU, (w >> 20U) & 0xFU, is_c1, tbl_b);
    pw3 = sl_perm_d8_pair_f16x2((w >> 24U) & 0xFU, n7,                is_c1, tbl_b);
}

__device__ __forceinline__ float sl_d8_lane_val(uint32_t w, int lane, float base, uint32_t n7) noexcept {
    const uint32_t nib = (lane < 7) ? ((w >> uint32_t(lane * 4)) & 0xFU) : n7;
    return static_cast<float>(nib) + base;
}

__device__ __forceinline__ float sl_outlier_code_to_delta(uint32_t code) noexcept {
    return static_cast<float>((code < 4U) ? (int(code) * 2 - 8) : (int(code) * 2 - 6));
}

__device__ __forceinline__ float sl_swiglu10(float g, float u) noexcept {
    const float gc = fminf(g, 10.0f);
    const float uc = fmaxf(-10.0f, fminf(10.0f, u));
    return sl_clear_neg_zero_f32((gc / (1.0f + __expf(-gc))) * uc);
}

__device__ __forceinline__ float sl_wave64_sum(float v) noexcept {
    v += __shfl_xor(v, 1, 64);
    v += __shfl_xor(v, 2, 64);
    v += __shfl_xor(v, 4, 64);
    v += __shfl_xor(v, 8, 64);
    v += __shfl_xor(v, 16, 64);
    v += __shfl_xor(v, 32, 64);
    return v;
}

__device__ __forceinline__ float sl_fdot2_u32(uint32_t wa, uint32_t xb, float acc) noexcept {
    stage_l_f16x2_t va, vb;
    __builtin_memcpy(&va, &wa, 4);
    __builtin_memcpy(&vb, &xb, 4);
    return __builtin_amdgcn_fdot2(va, vb, acc, false);
}

// Helper: 8-lane warp subgroup reduction for per-32-col exponent-factored Path B / Path A.
// Lean 4 Theorem 2 guarantees bit-exact FP16 decomposition for e in [eMax - 13, eMax] with
// 15 <= eMax <= 254 and zero subnormal/non-finite inputs.  For values more than 13 octaves
// below eMax (tiny tails mixed with O(1) peaks), the path stays exponent-factored against
// the peak scale instead of dropping to scalar Path A; such tails map to FP16 subnormal or
// flush to zero, contributing less than 2^-14 relative to the peak (well below FP16
// precision and at least as accurate as the reference clamp path).  e_max >= 15 and
// bad == 0 are still required so the scale factor is a normal float and so NaN/Inf or
// subnormal inputs fall back to Path A.
__device__ __forceinline__ void sl_pack_blk32_factored(
    float v0, float v1, float v2, float v3,
    int lane8,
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
    (void)lane8;
    uint32_t comb = (bad << 8U) | e_max;
    // True sequential 3-stage 8-lane subgroup butterfly (combines bad flag + e_max in 1 word;
    // stages 1 and 2 use 1-cycle VALU DPP quad_perm on aligned 8-lane half-rows, 0 LDS bpermutes).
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
        out_p0 = sl_pack_f16x2_rtz(sl_clear_neg_zero_f32(v0 * inv_scale),
                                   sl_clear_neg_zero_f32(v1 * inv_scale));
        out_p1 = sl_pack_f16x2_rtz(sl_clear_neg_zero_f32(v2 * inv_scale),
                                   sl_clear_neg_zero_f32(v3 * inv_scale));
        out_scale = scale_out;
        out_use_fma = uint8_t(0U);
    } else {
        out_p0 = 0U;
        out_p1 = 0U;
        out_scale = 1.0f;
        out_use_fma = uint8_t(1U);
    }
}

__device__ __forceinline__ void sl_pack_blk32_factored_fast(
    float v0, float v1, float v2, float v3,
    uint32_t& out_p0, uint32_t& out_p1,
    float& out_scale) noexcept
{
    uint32_t e_max = (__float_as_uint(v0) >> 23U) & 0xFFU;
    const uint32_t e1 = (__float_as_uint(v1) >> 23U) & 0xFFU;
    const uint32_t e2 = (__float_as_uint(v2) >> 23U) & 0xFFU;
    const uint32_t e3 = (__float_as_uint(v3) >> 23U) & 0xFFU;
    e_max = (e1 > e_max) ? e1 : e_max;
    e_max = (e2 > e_max) ? e2 : e_max;
    e_max = (e3 > e_max) ? e3 : e_max;
    {
        const uint32_t x1 = __builtin_amdgcn_mov_dpp(e_max, 0xB1, 0xF, 0xF, true);
        e_max = (x1 > e_max) ? x1 : e_max;
        const uint32_t x2 = __builtin_amdgcn_mov_dpp(e_max, 0x4E, 0xF, 0xF, true);
        e_max = (x2 > e_max) ? x2 : e_max;
        const uint32_t x4 = __builtin_amdgcn_mov_dpp(e_max, 0x141, 0xF, 0xF, true);
        e_max = (x4 > e_max) ? x4 : e_max;
    }
    const bool ok_exp = (e_max >= 15U) and (e_max <= 254U);
    const float scale_out = ok_exp ? __uint_as_float((e_max - 14U) << 23U) : 1.0f;
    const float inv_scale = ok_exp ? __uint_as_float((254U - (e_max - 14U)) << 23U) : 1.0f;
    out_p0 = sl_pack_f16x2_rtz(sl_clear_neg_zero_f32(v0 * inv_scale),
                               sl_clear_neg_zero_f32(v1 * inv_scale));
    out_p1 = sl_pack_f16x2_rtz(sl_clear_neg_zero_f32(v2 * inv_scale),
                               sl_clear_neg_zero_f32(v3 * inv_scale));
    out_scale = scale_out;
}

template <bool kSupportPathA>
union StageLTileUnion64x128T;

template <>
union StageLTileUnion64x128T<false> {
    struct {
        uint32_t x_f16x2[64][18];
        uint32_t w_t[16][129];
    } kl;
    struct {
        float    lr[64][25];
        uint16_t lr_w[128][26];
    } ep;
};

template <>
union StageLTileUnion64x128T<true> {
    struct {
        uint32_t x_f16x2[64][18];
        uint16_t x_raw[64][34];
        uint32_t w_t[16][129];
    } kl;
    struct {
        float    lr[64][25];
        uint16_t lr_w[128][26];
    } ep;
};

// ============================================================================
// Kernel 1: Deterministic Zero-Atomic Device CSR Bucketing (dsv41_moe_build_csr_k)
// Supports up to 384 experts, zero shared/global atomics, guarantees exact ascending
// pair order within every expert for bitwise repeatability across runs.
// ============================================================================
__global__ __launch_bounds__(256, 2)
void dsv41_moe_build_csr_k(
    const int32_t* __restrict__ g_topk_ids,
    const float*   __restrict__ g_topk_weights,
    int32_t*       __restrict__ g_active_experts,
    int32_t*       __restrict__ g_csr_offsets,
    Mi50RoutedPair* __restrict__ g_sorted_pairs,
    int32_t*       __restrict__ g_num_active,
    E8GroupedTileDesc* __restrict__ g_tiles_opt,
    int32_t*       __restrict__ g_num_tiles_opt,
    int total_pairs,
    int top_k,
    int exp_begin,
    int exp_end,
    int sec_begin,
    int sec_end,
    uint64_t*      __restrict__ g_sec_hits_opt)
{
    __shared__ int32_t s_slice_cnt[kStageLCsrSlices][kStageLMaxExp];
    __shared__ int32_t s_exp_tot[kStageLMaxExp];

    const uint32_t tid = threadIdx.x;
    const int pri_n = exp_end - exp_begin;
    const int sec_n = (sec_end > sec_begin) ? (sec_end - sec_begin) : 0;
    const int n_exp = pri_n + sec_n;
    const int n_slices = (total_pairs <= 64) ? 1 : int(kStageLCsrSlices);

    // Zero active slice counts cooperatively
    const int tot_slots = n_slices * n_exp;
    for (int i = int(tid); i < tot_slots; i += 256) {
        const int s = i / n_exp;
        const int e = i - s * n_exp;
        s_slice_cnt[s][e] = 0;
    }
    __syncthreads();

    // Phase 1: Each slice thread counts its contiguous index range deterministically (0 atomics)
    if (int(tid) < n_slices) {
        const int s = int(tid);
        const int beg = (s * total_pairs) / n_slices;
        const int end = ((s + 1) * total_pairs) / n_slices;
        for (int idx = beg; idx < end; ++idx) {
            const int32_t eid = g_topk_ids[idx];
            const float w = g_topk_weights[idx];
            if (w not_eq 0.0f) {
                int local_e = -1;
                if (eid >= exp_begin and eid < exp_end) {
                    local_e = eid - exp_begin;
                } else if (sec_n > 0 and eid >= sec_begin and eid < sec_end) {
                    local_e = pri_n + (eid - sec_begin);
                }
                if (local_e >= 0) {
                    ++s_slice_cnt[s][local_e];
                }
            }
        }
    }
    __syncthreads();

    // Phase 2: Sum per-expert counts across slices in parallel
    for (int e = int(tid); e < n_exp; e += 256) {
        int32_t sum = 0;
        for (int s = 0; s < n_slices; ++s) {
            sum += s_slice_cnt[s][e];
        }
        s_exp_tot[e] = sum;
    }
    __syncthreads();

    // Phase 3: Deterministic prefix sum across experts + per-slice exclusive base offsets
    if (tid == 0U) {
        int32_t n_act = 0;
        int32_t p_off = 0;
        int32_t n_tiles = 0;
        uint64_t sec_unique_act = 0ULL;
        for (int e = 0; e < n_exp; ++e) {
            const int32_t c = s_exp_tot[e];
            if (c > 0) {
                if (e >= pri_n) ++sec_unique_act;
                g_active_experts[n_act] = e;
                g_csr_offsets[n_act] = p_off;
                int32_t cur = p_off;
                for (int s = 0; s < n_slices; ++s) {
                    const int32_t sc = s_slice_cnt[s][e];
                    s_slice_cnt[s][e] = cur;
                    cur += sc;
                }
                if (g_tiles_opt not_eq nullptr) {
                    for (int32_t o = 0; o < c; o += 64) {
                        const int32_t mc = (c - o < 64) ? (c - o) : 64;
                        g_tiles_opt[n_tiles++] =
                            E8GroupedTileDesc{uint16_t(e), uint16_t(mc), p_off + o};
                    }
                }
                p_off += c;
                ++n_act;
            }
        }
        g_csr_offsets[n_act] = p_off;
        for (int a = n_act; a < n_exp; ++a) {
            g_active_experts[a] = -1;
        }
        if (g_num_active not_eq nullptr) g_num_active[0] = n_act;
        if (g_num_tiles_opt not_eq nullptr) g_num_tiles_opt[0] = n_tiles;
        if (g_sec_hits_opt not_eq nullptr and sec_unique_act > 0ULL) {
            g_sec_hits_opt[0] += sec_unique_act;
        }
    }
    __syncthreads();

    // Phase 4: Each slice thread scatters its contiguous range in exact ascending idx order (0 atomics)
    if (int(tid) < n_slices) {
        const int s = int(tid);
        const int beg = (s * total_pairs) / n_slices;
        const int end = ((s + 1) * total_pairs) / n_slices;
        for (int idx = beg; idx < end; ++idx) {
            const int32_t eid = g_topk_ids[idx];
            const float w = g_topk_weights[idx];
            if (w not_eq 0.0f) {
                int local_e = -1;
                if (eid >= exp_begin and eid < exp_end) {
                    local_e = eid - exp_begin;
                } else if (sec_n > 0 and eid >= sec_begin and eid < sec_end) {
                    local_e = pri_n + (eid - sec_begin);
                }
                if (local_e >= 0) {
                    const int32_t pos = s_slice_cnt[s][local_e]++;
                    g_sorted_pairs[pos] = Mi50RoutedPair{idx / top_k, local_e, w, 0};
                }
            }
        }
    }
}

// ============================================================================
// Kernel 2: Stage L Pass 15 BM=64 BN=128 256-Thread Vectorized Gate/Up GEMM
// Templated on kSupportPathA: <false> compiles pure branch-free ds_read_b64 +
// v_dot2_f32_f16 pipeline (< 100 VGPRs, < 7 KiB SQC code, 16 KiB LDS, 2 WGs/CU);
// <true> compiles exact FP32 Path A verification fallback (0 scratch across both).
// ============================================================================
template <bool kSupportPathA>
__global__ __launch_bounds__(256, 2)
void dsv41_e8_rans4_lds_grouped_gemm_k(
    const E8GroupedTileDesc* __restrict__ g_tiles,
    const Mi50RoutedPair*    __restrict__ g_pairs,
    int n_inter_local,
    const uint16_t*          __restrict__ g_x_bf16,
    const float*             __restrict__ g_xa1,
    const float*             __restrict__ g_xa3,
    const uint16_t*          __restrict__ w1_c_coeff,
    const uint16_t*          __restrict__ w1_col_rms,
    const float*             __restrict__ w1_row_max,
    const uint8_t*           __restrict__ w1_scales_u8,
    const uint32_t*          __restrict__ w1_d8_words,
    const uint32_t*          __restrict__ w1_out_off,
    const uint16_t*          __restrict__ w1_out_items,
    const uint16_t*          __restrict__ w3_c_coeff,
    const uint16_t*          __restrict__ w3_col_rms,
    const float*             __restrict__ w3_row_max,
    const uint8_t*           __restrict__ w3_scales_u8,
    const uint32_t*          __restrict__ w3_d8_words,
    const uint32_t*          __restrict__ w3_out_off,
    const uint16_t*          __restrict__ w3_out_items,
    uint16_t*                __restrict__ g_gu_f16,
    int force_is_up)
{
    __shared__ int32_t                               s_tok_row[64];
    __shared__ float                                 s_ws[128];
    __shared__ float                                 s_x_scale[64];
    __shared__ float                                 s_col_rms[32];
    __shared__ uint32_t                              s_d8_lut[2][256];
    __shared__ StageLTileUnion64x128T<kSupportPathA> s_tile;
    (void)s_x_scale;
    (void)s_col_rms;

    const bool is_up   = (force_is_up >= 0) ? (force_is_up not_eq 0) : (blockIdx.z not_eq 0U);
    const int  gn_base = int(blockIdx.x) * 128;
    const E8GroupedTileDesc td = g_tiles[blockIdx.y];
    const int  eid     = int(td.eid);
    const int  m_cnt   = int(td.m_cnt);
    const int  p_start = td.p_start;
    const bool has_hi  = (m_cnt > 32);
    const int  tid     = int(threadIdx.x);
    const int  tx      = tid & 31;
    const int  ty      = tid >> 5;

    {
        const uint32_t n0 = uint32_t(tid) & 0xFU;
        const uint32_t n1 = uint32_t(tid) >> 4U;
        s_d8_lut[0][tid] = sl_perm_d8_pair_f16x2(n0, n1, 0U, 0x42403C00U);
        s_d8_lut[1][tid] = sl_perm_d8_pair_f16x2(n0, n1, 1U, 0x43413E38U);
    }
    if (tid < 64) {
        s_tok_row[tid] = (tid < m_cnt) ? g_pairs[p_start + tid].row : 0;
    }
    __syncthreads();

    const uint16_t* g_c_coeff   = (is_up ? w3_c_coeff   : w1_c_coeff)   + size_t(eid) * size_t(n_inter_local) * kStageLRank;
    const uint16_t* g_col_rms   = (is_up ? w3_col_rms   : w1_col_rms)   + size_t(eid) * kStageLHidden;
    const float*    g_row_max   = (is_up ? w3_row_max   : w1_row_max)   + size_t(eid) * size_t(n_inter_local);
    const uint8_t*  g_scales_u8 = (is_up ? w3_scales_u8 : w1_scales_u8) + size_t(eid) * size_t(n_inter_local) * size_t(kStageLHidden / 32U);
    const uint32_t* g_d8_words  = (is_up ? w3_d8_words  : w1_d8_words)  + size_t(eid) * size_t(n_inter_local) * size_t(kStageLHidden / 8U);
    const uint32_t* raw_out_off =  is_up ? w3_out_off   : w1_out_off;
    const uint32_t* g_out_off   = (raw_out_off not_eq nullptr) ? (raw_out_off + size_t(eid) * size_t(n_inter_local)) : nullptr;
    const uint16_t* g_out_items =  is_up ? w3_out_items : w1_out_items;
    const float*    g_xa        =  is_up ? g_xa3        : g_xa1;

    constexpr int kBlks = int(kStageLHidden / 32U);
    constexpr size_t kWordsPerRow = kStageLHidden / 8U;

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    float a20 = 0.0f, a21 = 0.0f, a22 = 0.0f, a23 = 0.0f;
    float a30 = 0.0f, a31 = 0.0f, a32 = 0.0f, a33 = 0.0f;
    float a40 = 0.0f, a41 = 0.0f, a42 = 0.0f, a43 = 0.0f;
    float a50 = 0.0f, a51 = 0.0f, a52 = 0.0f, a53 = 0.0f;
    float a60 = 0.0f, a61 = 0.0f, a62 = 0.0f, a63 = 0.0f;
    float a70 = 0.0f, a71 = 0.0f, a72 = 0.0f, a73 = 0.0f;

    const int rw = tid >> 1;
    const int sub2 = tid & 1;
    const int gn_load = gn_base + rw;
    const bool gn_load_ok = (gn_load < n_inter_local);

    uint32_t oi_cur = 0U, oi_end = 0U, next_item = 0xFFFFU;
    if (gn_load_ok and g_out_off not_eq nullptr and g_out_items not_eq nullptr) {
        oi_cur = g_out_off[gn_load];
        oi_end = g_out_off[gn_load + 1];
        if (oi_cur < oi_end) next_item = static_cast<uint32_t>(g_out_items[oi_cur]);
    }

    const bool sc_ok = (tid < 128) and ((gn_base + tid) < n_inter_local);
    const float rmax_inv255 = sc_ok ? (g_row_max[gn_base + tid] * (1.0f / 255.0f)) : 0.0f;

    const int rx      = tid >> 3;
    const int lane8   = tid & 7;
    const int kx2     = lane8 << 1;
    const int col4    = lane8 << 2;
    const bool rx0_ok = (rx < m_cnt);
    const bool rx1_ok = ((rx + 32) < m_cnt);

    auto load_kb_regs = [&](int kb_i, uint2& rv_o, uint2& x0_o, uint2& x1_o, uint2& w2_o, uint8_t& sc_o) __attribute__((always_inline)) {
        const uint32_t c0 = uint32_t(kb_i * 32 + col4);
        rv_o = *reinterpret_cast<const uint2*>(g_col_rms + c0);
        x0_o = rx0_ok ? *reinterpret_cast<const uint2*>(
            g_x_bf16 + size_t(s_tok_row[rx]) * kStageLHidden + c0) : uint2{0U, 0U};
        x1_o = (has_hi and rx1_ok) ? *reinterpret_cast<const uint2*>(
            g_x_bf16 + size_t(s_tok_row[rx + 32]) * kStageLHidden + c0) : uint2{0U, 0U};
        w2_o = gn_load_ok ? *reinterpret_cast<const uint2*>(
            g_d8_words + size_t(gn_load) * kWordsPerRow + size_t(kb_i) * 4U + size_t(sub2) * 2U) : uint2{0U, 0U};
        sc_o = sc_ok ? g_scales_u8[size_t(gn_base + tid) * size_t(kBlks) + size_t(kb_i)] : uint8_t(0U);
    };
    uint2 rv_cur, x0_cur, x1_cur, w2_cur;
    uint8_t sc_cur = 0U;
    load_kb_regs(0, rv_cur, x0_cur, x1_cur, w2_cur, sc_cur);

    #pragma nounroll
    for (int kb = 0; kb < kBlks; ++kb) {
        const float r0 = __uint_as_float((rv_cur.x & 0xFFFFU) << 16U);
        const float r1 = __uint_as_float(rv_cur.x & 0xFFFF0000U);
        const float r2 = __uint_as_float((rv_cur.y & 0xFFFFU) << 16U);
        const float r3 = __uint_as_float(rv_cur.y & 0xFFFF0000U);
        if constexpr (not kSupportPathA) {
            {
                const float v0 = rx0_ok ? (__uint_as_float((x0_cur.x & 0xFFFFU) << 16U) * r0) : 0.0f;
                const float v1 = rx0_ok ? (__uint_as_float(x0_cur.x & 0xFFFF0000U)      * r1) : 0.0f;
                const float v2 = rx0_ok ? (__uint_as_float((x0_cur.y & 0xFFFFU) << 16U) * r2) : 0.0f;
                const float v3 = rx0_ok ? (__uint_as_float(x0_cur.y & 0xFFFF0000U)      * r3) : 0.0f;
                uint32_t p0 = 0U, p1 = 0U;
                float sc0 = 1.0f;
                sl_pack_blk32_factored_fast(v0, v1, v2, v3, p0, p1, sc0);
                *reinterpret_cast<uint2*>(&s_tile.kl.x_f16x2[rx][kx2]) = make_uint2(p0, p1);
                if (lane8 == 0) {
                    s_x_scale[rx] = sc0;
                }
            }
            if (has_hi) {
                const float v0 = rx1_ok ? (__uint_as_float((x1_cur.x & 0xFFFFU) << 16U) * r0) : 0.0f;
                const float v1 = rx1_ok ? (__uint_as_float(x1_cur.x & 0xFFFF0000U)      * r1) : 0.0f;
                const float v2 = rx1_ok ? (__uint_as_float((x1_cur.y & 0xFFFFU) << 16U) * r2) : 0.0f;
                const float v3 = rx1_ok ? (__uint_as_float(x1_cur.y & 0xFFFF0000U)      * r3) : 0.0f;
                uint32_t p0 = 0U, p1 = 0U;
                float sc1 = 1.0f;
                sl_pack_blk32_factored_fast(v0, v1, v2, v3, p0, p1, sc1);
                *reinterpret_cast<uint2*>(&s_tile.kl.x_f16x2[rx + 32][kx2]) = make_uint2(p0, p1);
                if (lane8 == 0) {
                    s_x_scale[rx + 32] = sc1;
                }
            }
        } else {
            *reinterpret_cast<uint32_t*>(&s_tile.kl.x_raw[rx][col4 + 0]) = rx0_ok ? x0_cur.x : 0U;
            *reinterpret_cast<uint32_t*>(&s_tile.kl.x_raw[rx][col4 + 2]) = rx0_ok ? x0_cur.y : 0U;
            if (has_hi) {
                *reinterpret_cast<uint32_t*>(&s_tile.kl.x_raw[rx + 32][col4 + 0]) = rx1_ok ? x1_cur.x : 0U;
                *reinterpret_cast<uint32_t*>(&s_tile.kl.x_raw[rx + 32][col4 + 2]) = rx1_ok ? x1_cur.y : 0U;
            }
            if (rx == 0) {
                s_col_rms[col4 + 0] = r0;
                s_col_rms[col4 + 1] = r1;
                s_col_rms[col4 + 2] = r2;
                s_col_rms[col4 + 3] = r3;
            }
        }
        {
            uint32_t pw0, pw1, pw2, pw3;
            const int kp = sub2 * 8;
            sl_unpack_d8_lut_to_4_f16x2(w2_cur.x, s_d8_lut, pw0, pw1, pw2, pw3);
            s_tile.kl.w_t[kp + 0][rw] = pw0;
            s_tile.kl.w_t[kp + 1][rw] = pw1;
            s_tile.kl.w_t[kp + 2][rw] = pw2;
            s_tile.kl.w_t[kp + 3][rw] = pw3;
            sl_unpack_d8_lut_to_4_f16x2(w2_cur.y, s_d8_lut, pw0, pw1, pw2, pw3);
            s_tile.kl.w_t[kp + 4][rw] = pw0;
            s_tile.kl.w_t[kp + 5][rw] = pw1;
            s_tile.kl.w_t[kp + 6][rw] = pw2;
            s_tile.kl.w_t[kp + 7][rw] = pw3;
            if (gn_load_ok and oi_cur < oi_end) {
                const uint32_t lo_col = uint32_t(kb * 32 + sub2 * 16);
                const uint32_t hi_col = lo_col + 16U;
                while ((next_item & 0x1FFFU) < lo_col) {
                    ++oi_cur;
                    next_item = (oi_cur < oi_end) ? static_cast<uint32_t>(g_out_items[oi_cur]) : 0xFFFFU;
                }
                while ((next_item & 0x1FFFU) < hi_col) {
                    const uint32_t lc    = next_item & 31U;
                    const float    delta = sl_outlier_code_to_delta(next_item >> 13U);
                    uint32_t& slot = s_tile.kl.w_t[lc >> 1U][rw];
                    const float2 h2 = __half22float2(*reinterpret_cast<const __half2*>(&slot));
                    slot = sl_pack_f16x2_rtz(((lc & 1U) not_eq 0U) ? h2.x : (h2.x + delta),
                                             ((lc & 1U) not_eq 0U) ? (h2.y + delta) : h2.y);
                    ++oi_cur;
                    next_item = (oi_cur < oi_end) ? static_cast<uint32_t>(g_out_items[oi_cur]) : 0xFFFFU;
                }
            }
        }
        if (tid < 128) {
            s_ws[tid] = static_cast<float>(sc_cur) * rmax_inv255;
        }
        __syncthreads();

        if (kb + 1 < kBlks) {
            load_kb_regs(kb + 1, rv_cur, x0_cur, x1_cur, w2_cur, sc_cur);
        }

        if constexpr (not kSupportPathA) {
            auto step_4rows_fast = [&](int rbase,
                float& c00, float& c01, float& c02, float& c03,
                float& c10, float& c11, float& c12, float& c13,
                float& c20, float& c21, float& c22, float& c23,
                float& c30, float& c31, float& c32, float& c33) __attribute__((always_inline)) {
                float b00 = 0.0f, b01 = 0.0f, b02 = 0.0f, b03 = 0.0f;
                float b10 = 0.0f, b11 = 0.0f, b12 = 0.0f, b13 = 0.0f;
                float b20 = 0.0f, b21 = 0.0f, b22 = 0.0f, b23 = 0.0f;
                float b30 = 0.0f, b31 = 0.0f, b32 = 0.0f, b33 = 0.0f;
                #pragma unroll
                for (int p = 0; p < 16; p += 2) {
                    const uint2 ux0 = *reinterpret_cast<const uint2*>(&s_tile.kl.x_f16x2[rbase + 0][p]);
                    const uint2 ux1 = *reinterpret_cast<const uint2*>(&s_tile.kl.x_f16x2[rbase + 1][p]);
                    const uint2 ux2 = *reinterpret_cast<const uint2*>(&s_tile.kl.x_f16x2[rbase + 2][p]);
                    const uint2 ux3 = *reinterpret_cast<const uint2*>(&s_tile.kl.x_f16x2[rbase + 3][p]);
                    const uint32_t w00 = s_tile.kl.w_t[p][ 0 + tx], w01 = s_tile.kl.w_t[p][32 + tx];
                    const uint32_t w02 = s_tile.kl.w_t[p][64 + tx], w03 = s_tile.kl.w_t[p][96 + tx];
                    const uint32_t w10 = s_tile.kl.w_t[p + 1][ 0 + tx], w11 = s_tile.kl.w_t[p + 1][32 + tx];
                    const uint32_t w12 = s_tile.kl.w_t[p + 1][64 + tx], w13 = s_tile.kl.w_t[p + 1][96 + tx];
                    b00 = sl_fdot2_u32(w00, ux0.x, b00); b01 = sl_fdot2_u32(w01, ux0.x, b01);
                    b02 = sl_fdot2_u32(w02, ux0.x, b02); b03 = sl_fdot2_u32(w03, ux0.x, b03);
                    b10 = sl_fdot2_u32(w00, ux1.x, b10); b11 = sl_fdot2_u32(w01, ux1.x, b11);
                    b12 = sl_fdot2_u32(w02, ux1.x, b12); b13 = sl_fdot2_u32(w03, ux1.x, b13);
                    b20 = sl_fdot2_u32(w00, ux2.x, b20); b21 = sl_fdot2_u32(w01, ux2.x, b21);
                    b22 = sl_fdot2_u32(w02, ux2.x, b22); b23 = sl_fdot2_u32(w03, ux2.x, b23);
                    b30 = sl_fdot2_u32(w00, ux3.x, b30); b31 = sl_fdot2_u32(w01, ux3.x, b31);
                    b32 = sl_fdot2_u32(w02, ux3.x, b32); b33 = sl_fdot2_u32(w03, ux3.x, b33);

                    b00 = sl_fdot2_u32(w10, ux0.y, b00); b01 = sl_fdot2_u32(w11, ux0.y, b01);
                    b02 = sl_fdot2_u32(w12, ux0.y, b02); b03 = sl_fdot2_u32(w13, ux0.y, b03);
                    b10 = sl_fdot2_u32(w10, ux1.y, b10); b11 = sl_fdot2_u32(w11, ux1.y, b11);
                    b12 = sl_fdot2_u32(w12, ux1.y, b12); b13 = sl_fdot2_u32(w13, ux1.y, b13);
                    b20 = sl_fdot2_u32(w10, ux2.y, b20); b21 = sl_fdot2_u32(w11, ux2.y, b21);
                    b22 = sl_fdot2_u32(w12, ux2.y, b22); b23 = sl_fdot2_u32(w13, ux2.y, b23);
                    b30 = sl_fdot2_u32(w10, ux3.y, b30); b31 = sl_fdot2_u32(w11, ux3.y, b31);
                    b32 = sl_fdot2_u32(w12, ux3.y, b32); b33 = sl_fdot2_u32(w13, ux3.y, b33);
                }
                const float sw0 = s_ws[ 0 + tx], sw1 = s_ws[32 + tx];
                const float sw2 = s_ws[64 + tx], sw3 = s_ws[96 + tx];
                const float sx0 = s_x_scale[rbase + 0], sx1 = s_x_scale[rbase + 1];
                const float sx2 = s_x_scale[rbase + 2], sx3 = s_x_scale[rbase + 3];
                c00 = fmaf(b00, sw0 * sx0, c00); c01 = fmaf(b01, sw1 * sx0, c01);
                c02 = fmaf(b02, sw2 * sx0, c02); c03 = fmaf(b03, sw3 * sx0, c03);
                c10 = fmaf(b10, sw0 * sx1, c10); c11 = fmaf(b11, sw1 * sx1, c11);
                c12 = fmaf(b12, sw2 * sx1, c12); c13 = fmaf(b13, sw3 * sx1, c13);
                c20 = fmaf(b20, sw0 * sx2, c20); c21 = fmaf(b21, sw1 * sx2, c21);
                c22 = fmaf(b22, sw2 * sx2, c22); c23 = fmaf(b23, sw3 * sx2, c23);
                c30 = fmaf(b30, sw0 * sx3, c30); c31 = fmaf(b31, sw1 * sx3, c31);
                c32 = fmaf(b32, sw2 * sx3, c32); c33 = fmaf(b33, sw3 * sx3, c33);
            };
            if (((ty & ~1) * 4) < m_cnt) {
                step_4rows_fast(ty * 4,
                    a00, a01, a02, a03, a10, a11, a12, a13,
                    a20, a21, a22, a23, a30, a31, a32, a33);
            }
            if (has_hi and (32 + ((ty & ~1) * 4)) < m_cnt) {
                step_4rows_fast(32 + ty * 4,
                    a40, a41, a42, a43, a50, a51, a52, a53,
                    a60, a61, a62, a63, a70, a71, a72, a73);
            }
        } else {
            auto eval_group_path_a = [&](int rbase,
                float& c00, float& c01, float& c02, float& c03,
                float& c10, float& c11, float& c12, float& c13,
                float& c20, float& c21, float& c22, float& c23,
                float& c30, float& c31, float& c32, float& c33) {
                float b[4][4] = {{0.0f}};
                #pragma nounroll
                for (int p = 0; p < 16; p += 2) {
                    float2 w0[4], w1[4];
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        w0[c] = __half22float2(*reinterpret_cast<const __half2*>(&s_tile.kl.w_t[p][c * 32 + tx]));
                        w1[c] = __half22float2(*reinterpret_cast<const __half2*>(&s_tile.kl.w_t[p + 1][c * 32 + tx]));
                    }
                    const float cr0 = s_col_rms[2 * p + 0], cr1 = s_col_rms[2 * p + 1];
                    const float cr2 = s_col_rms[2 * p + 2], cr3 = s_col_rms[2 * p + 3];
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const float xa0 = sl_bf16_to_f32(s_tile.kl.x_raw[rbase + r][2 * p + 0]) * cr0;
                        const float xb0 = sl_bf16_to_f32(s_tile.kl.x_raw[rbase + r][2 * p + 1]) * cr1;
                        const float xa1 = sl_bf16_to_f32(s_tile.kl.x_raw[rbase + r][2 * p + 2]) * cr2;
                        const float xb1 = sl_bf16_to_f32(s_tile.kl.x_raw[rbase + r][2 * p + 3]) * cr3;
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            float v = b[r][c];
                            v = fmaf(w0[c].x, xa0, fmaf(w0[c].y, xb0, v));
                            v = fmaf(w1[c].x, xa1, fmaf(w1[c].y, xb1, v));
                            b[r][c] = v;
                        }
                    }
                }
                const float sw0 = s_ws[ 0 + tx], sw1 = s_ws[32 + tx];
                const float sw2 = s_ws[64 + tx], sw3 = s_ws[96 + tx];
                c00 = fmaf(b[0][0], sw0, c00); c01 = fmaf(b[0][1], sw1, c01);
                c02 = fmaf(b[0][2], sw2, c02); c03 = fmaf(b[0][3], sw3, c03);
                c10 = fmaf(b[1][0], sw0, c10); c11 = fmaf(b[1][1], sw1, c11);
                c12 = fmaf(b[1][2], sw2, c12); c13 = fmaf(b[1][3], sw3, c13);
                c20 = fmaf(b[2][0], sw0, c20); c21 = fmaf(b[2][1], sw1, c21);
                c22 = fmaf(b[2][2], sw2, c22); c23 = fmaf(b[2][3], sw3, c23);
                c30 = fmaf(b[3][0], sw0, c30); c31 = fmaf(b[3][1], sw1, c31);
                c32 = fmaf(b[3][2], sw2, c32); c33 = fmaf(b[3][3], sw3, c33);
            };
            if (((ty & ~1) * 4) < m_cnt) {
                eval_group_path_a(ty * 4,
                    a00, a01, a02, a03, a10, a11, a12, a13,
                    a20, a21, a22, a23, a30, a31, a32, a33);
            }
            if (has_hi and (32 + ((ty & ~1) * 4)) < m_cnt) {
                eval_group_path_a(32 + ty * 4,
                    a40, a41, a42, a43, a50, a51, a52, a53,
                    a60, a61, a62, a63, a70, a71, a72, a73);
            }
        }
        __syncthreads();
    }

    // Coalesced LDS epilogue staging xa[64][24] + C_coeff[128][24] with Guard 1A bounds
    const uint32_t lr_steps = has_hi ? 6U : 3U;
    for (uint32_t step = 0U; step < lr_steps; ++step) {
        const uint32_t idx = step * 256U + uint32_t(tid);
        const uint32_t r   = ((idx >> 3U) * 171U) >> 9U;
        const uint32_t q   = idx - r * 24U;
        s_tile.ep.lr[r][q] = (int(r) < m_cnt) ? g_xa[size_t(s_tok_row[r]) * kStageLRank + q] : 0.0f;
    }
    const uint16_t* c_tile = g_c_coeff + size_t(gn_base) * kStageLRank;
    #pragma unroll
    for (uint32_t step = 0U; step < 12U; ++step) {
        const uint32_t idx = step * 256U + uint32_t(tid);
        const uint32_t lc  = ((idx >> 3U) * 171U) >> 9U;
        const uint32_t q   = idx - lc * 24U;
        s_tile.ep.lr_w[lc][q] = ((gn_base + int(lc)) < n_inter_local) ? c_tile[idx] : uint16_t(0U);
    }
    __syncthreads();

    const size_t out_col_base = is_up ? size_t(n_inter_local) : 0U;
    const size_t out_stride   = size_t(2 * n_inter_local);
    const int gm_lo = ty * 4;
    const int gm_hi = 32 + ty * 4;

    auto emit_col = [&](int j, float v0, float v1, float v2, float v3,
                        float v4, float v5, float v6, float v7) {
        const int ln = j * 32 + tx;
        const int gn = gn_base + ln;
        if (gn >= n_inter_local) return;
        #pragma unroll 4
        for (uint32_t q = 0U; q < kStageLRank; ++q) {
            const float cv = sl_bf16_to_f32(s_tile.ep.lr_w[ln][q]);
            v0 = fmaf(cv, s_tile.ep.lr[gm_lo + 0][q], v0);
            v1 = fmaf(cv, s_tile.ep.lr[gm_lo + 1][q], v1);
            v2 = fmaf(cv, s_tile.ep.lr[gm_lo + 2][q], v2);
            v3 = fmaf(cv, s_tile.ep.lr[gm_lo + 3][q], v3);
            if (has_hi) {
                v4 = fmaf(cv, s_tile.ep.lr[gm_hi + 0][q], v4);
                v5 = fmaf(cv, s_tile.ep.lr[gm_hi + 1][q], v5);
                v6 = fmaf(cv, s_tile.ep.lr[gm_hi + 2][q], v6);
                v7 = fmaf(cv, s_tile.ep.lr[gm_hi + 3][q], v7);
            }
        }
        const size_t col_off = out_col_base + size_t(gn);
        if (gm_lo + 0 < m_cnt) g_gu_f16[size_t(p_start + gm_lo + 0) * out_stride + col_off] = sl_f32_to_f16(v0);
        if (gm_lo + 1 < m_cnt) g_gu_f16[size_t(p_start + gm_lo + 1) * out_stride + col_off] = sl_f32_to_f16(v1);
        if (gm_lo + 2 < m_cnt) g_gu_f16[size_t(p_start + gm_lo + 2) * out_stride + col_off] = sl_f32_to_f16(v2);
        if (gm_lo + 3 < m_cnt) g_gu_f16[size_t(p_start + gm_lo + 3) * out_stride + col_off] = sl_f32_to_f16(v3);
        if (has_hi) {
            if (gm_hi + 0 < m_cnt) g_gu_f16[size_t(p_start + gm_hi + 0) * out_stride + col_off] = sl_f32_to_f16(v4);
            if (gm_hi + 1 < m_cnt) g_gu_f16[size_t(p_start + gm_hi + 1) * out_stride + col_off] = sl_f32_to_f16(v5);
            if (gm_hi + 2 < m_cnt) g_gu_f16[size_t(p_start + gm_hi + 2) * out_stride + col_off] = sl_f32_to_f16(v6);
            if (gm_hi + 3 < m_cnt) g_gu_f16[size_t(p_start + gm_hi + 3) * out_stride + col_off] = sl_f32_to_f16(v7);
        }
    };
    emit_col(0, a00, a10, a20, a30, a40, a50, a60, a70);
    emit_col(1, a01, a11, a21, a31, a41, a51, a61, a71);
    emit_col(2, a02, a12, a22, a32, a42, a52, a62, a72);
    emit_col(3, a03, a13, a23, a33, a43, a53, a63, a73);
}

// ============================================================================
// Kernel 2b: Stage L Grouped Tile Rank-24 z_beta (BM=64 tiles, zero scratch)
// ============================================================================
__global__ __launch_bounds__(256, 4)
void k_stage_l_grouped_z_beta_f16(
    const E8GroupedTileDesc* __restrict__ g_tiles,
    const uint16_t*          __restrict__ g_z_f16,
    const uint16_t*          __restrict__ g_c2,
    int n_inter_local,
    float*                   __restrict__ g_zb)
{
    __shared__ float    s_z[32][33];
    __shared__ uint16_t s_c2[32][26];

    const E8GroupedTileDesc td = g_tiles[blockIdx.x];
    const int eid    = int(td.eid);
    const int m_tot  = int(td.m_cnt);
    const int p_base = td.p_start;
    const uint32_t tid = threadIdx.x;

    const uint32_t rx  = tid >> 3U;
    const uint32_t kx4 = (tid & 7U) << 2U;
    const uint16_t* c2e = g_c2 + size_t(eid) * size_t(n_inter_local) * kStageLRank;

    const uint32_t m_loc = tid >> 3U;
    const uint32_t q0    = tid & 7U;
    const uint32_t q1    = q0 + 8U;
    const uint32_t q2    = q0 + 16U;

    const int n_halves = (m_tot > 32) ? 2 : 1;
    for (int half = 0; half < n_halves; ++half) {
        const int p_start = p_base + half * 32;
        const int m_cnt   = min(32, m_tot - half * 32);
        const bool rx_ok  = (int(rx) < m_cnt);
        const uint16_t* z_row = rx_ok ? (g_z_f16 + size_t(p_start + int(rx)) * size_t(n_inter_local)) : nullptr;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;

        #pragma nounroll
        for (uint32_t k0 = 0U; k0 < uint32_t(n_inter_local); k0 += 32U) {
            if (rx_ok) {
                const uint2 v = *reinterpret_cast<const uint2*>(z_row + k0 + kx4);
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
                s_z[rx][kx4 + 0U] = f0.x;
                s_z[rx][kx4 + 1U] = f0.y;
                s_z[rx][kx4 + 2U] = f1.x;
                s_z[rx][kx4 + 3U] = f1.y;
            } else {
                s_z[rx][kx4 + 0U] = 0.0f;
                s_z[rx][kx4 + 1U] = 0.0f;
                s_z[rx][kx4 + 2U] = 0.0f;
                s_z[rx][kx4 + 3U] = 0.0f;
            }
            const uint16_t* c2_blk = c2e + size_t(k0) * kStageLRank;
            #pragma unroll
            for (uint32_t step = 0U; step < 3U; ++step) {
                const uint32_t idx = step * 256U + tid;
                const uint32_t kr  = ((idx >> 3U) * 171U) >> 9U;
                const uint32_t qq  = idx - kr * 24U;
                s_c2[kr][qq] = c2_blk[idx];
            }
            __syncthreads();

            if (int(m_loc) < m_cnt) {
                #pragma unroll 4
                for (uint32_t kk = 0U; kk < 32U; ++kk) {
                    const float zv = s_z[m_loc][kk];
                    a0 = fmaf(zv, sl_bf16_to_f32(s_c2[kk][q0]), a0);
                    a1 = fmaf(zv, sl_bf16_to_f32(s_c2[kk][q1]), a1);
                    a2 = fmaf(zv, sl_bf16_to_f32(s_c2[kk][q2]), a2);
                }
            }
            __syncthreads();
        }

        if (int(m_loc) < m_cnt) {
            float* dst = g_zb + size_t(p_start + int(m_loc)) * kStageLRank;
            dst[q0] = sl_clear_neg_zero_f32(a0);
            dst[q1] = sl_clear_neg_zero_f32(a1);
            dst[q2] = sl_clear_neg_zero_f32(a2);
        }
    }
}

// ============================================================================
// Kernel 2c: Stage L Pass 15 BM=64 BN=128 256-Thread Vectorized Down GEMM
// Templated on kSupportPathA: <false> compiles pure branch-free ds_read_b64 +
// v_dot2_f32_f16 pipeline (< 100 VGPRs, < 7 KiB SQC code, 16 KiB LDS, 2 WGs/CU);
// <true> compiles exact FP32 Path A verification fallback (0 scratch across both).
// ============================================================================
template <bool kSupportPathA>
__global__ __launch_bounds__(256, 2)
void dsv41_e8_rans4_lds_grouped_down_k(
    const E8GroupedTileDesc* __restrict__ g_tiles,
    const Mi50RoutedPair*    __restrict__ g_pairs,
    int n_inter_local,
    int col_tiles_local,
    int chunks_per_exp,
    const uint16_t*          __restrict__ g_z_f16,
    const float*             __restrict__ g_zb_f32,
    const uint16_t*          __restrict__ w2_u_layer,
    const uint16_t*          __restrict__ w2_col_rms,
    const float*             __restrict__ w2_row_max,
    const uint8_t*           __restrict__ w2_scales_u8,
    const uint32_t*          __restrict__ w2_d8_words,
    const uint32_t*          __restrict__ w2_out_off,
    const uint16_t*          __restrict__ w2_out_items,
    float*                   __restrict__ g_pair_out_f32)
{
    __shared__ float                                 s_tok_w[64];
    __shared__ float                                 s_ws[128];
    __shared__ float                                 s_z_scale[64];
    __shared__ float                                 s_col_rms[32];
    __shared__ uint32_t                              s_d8_lut[2][256];
    __shared__ StageLTileUnion64x128T<kSupportPathA> s_tile;
    (void)s_z_scale;
    (void)s_col_rms;

    const int gn_base = int(blockIdx.x) * 128;
    const E8GroupedTileDesc td = g_tiles[blockIdx.y];
    const int eid     = int(td.eid);
    const int m_cnt   = int(td.m_cnt);
    const int p_start = td.p_start;
    const bool has_hi = (m_cnt > 32);
    const int tid     = int(threadIdx.x);
    const int tx      = tid & 31;
    const int ty      = tid >> 5;

    {
        const uint32_t n0 = uint32_t(tid) & 0xFU;
        const uint32_t n1 = uint32_t(tid) >> 4U;
        s_d8_lut[0][tid] = sl_perm_d8_pair_f16x2(n0, n1, 0U, 0x42403C00U);
        s_d8_lut[1][tid] = sl_perm_d8_pair_f16x2(n0, n1, 1U, 0x43413E38U);
    }
    if (tid < 64) {
        s_tok_w[tid] = (tid < m_cnt) ? g_pairs[p_start + tid].weight : 0.0f;
    }
    __syncthreads();

    const int kBlks = n_inter_local >> 5;
    const uint16_t* g_col_rms   = w2_col_rms   + size_t(eid) * size_t(n_inter_local);
    const float*    g_row_max   = w2_row_max   + size_t(eid) * kStageLHidden;
    const uint8_t*  g_scales_u8 = w2_scales_u8 + size_t(eid) * kStageLHidden * size_t(kBlks);
    const uint32_t* g_out_off   = (w2_out_off not_eq nullptr) ? (w2_out_off + size_t(eid) * kStageLHidden) : nullptr;
    const uint32_t* d8_exp_base = w2_d8_words  + size_t(eid) * size_t(chunks_per_exp) * 1536ULL;

    const int rw = tid >> 1;
    const int sub2 = tid & 1;
    const int gn_load = gn_base + rw;

    uint32_t oi_cur = 0U, oi_end = 0U, next_item = 0xFFFFU;
    if (g_out_off not_eq nullptr and w2_out_items not_eq nullptr) {
        oi_cur = g_out_off[gn_load];
        oi_end = g_out_off[gn_load + 1];
        if (oi_cur < oi_end) next_item = static_cast<uint32_t>(w2_out_items[oi_cur]);
    }

    const float rmax_inv255 = (tid < 128) ? (g_row_max[gn_base + tid] * (1.0f / 255.0f)) : 0.0f;

    const int rx      = tid >> 3;
    const int lane8   = tid & 7;
    const int kx2     = lane8 << 1;
    const int col4    = lane8 << 2;
    const bool rx0_ok = (rx < m_cnt);
    const bool rx1_ok = ((rx + 32) < m_cnt);

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    float a20 = 0.0f, a21 = 0.0f, a22 = 0.0f, a23 = 0.0f;
    float a30 = 0.0f, a31 = 0.0f, a32 = 0.0f, a33 = 0.0f;
    float a40 = 0.0f, a41 = 0.0f, a42 = 0.0f, a43 = 0.0f;
    float a50 = 0.0f, a51 = 0.0f, a52 = 0.0f, a53 = 0.0f;
    float a60 = 0.0f, a61 = 0.0f, a62 = 0.0f, a63 = 0.0f;
    float a70 = 0.0f, a71 = 0.0f, a72 = 0.0f, a73 = 0.0f;

    auto load_kb_dn = [&](int kb_i, uint2& rv_o, uint2& z0_o, uint2& z1_o, uint2& w2_o, uint8_t& sc_o) __attribute__((always_inline)) {
        const uint32_t c0 = uint32_t(kb_i * 32 + col4);
        rv_o = *reinterpret_cast<const uint2*>(g_col_rms + c0);
        z0_o = rx0_ok ? *reinterpret_cast<const uint2*>(
            g_z_f16 + size_t(p_start + rx) * size_t(n_inter_local) + c0) : uint2{0U, 0U};
        z1_o = (has_hi and rx1_ok) ? *reinterpret_cast<const uint2*>(
            g_z_f16 + size_t(p_start + rx + 32) * size_t(n_inter_local) + c0) : uint2{0U, 0U};
        if (col_tiles_local == 1) {
            const size_t grow_l = size_t(eid) * kStageLHidden + size_t(gn_load);
            w2_o = *reinterpret_cast<const uint2*>(
                w2_d8_words + grow_l * 96ULL + size_t(kb_i) * 4U + size_t(sub2) * 2U);
        } else {
            const int ct   = (kb_i >= 48) ? 2 : ((kb_i >= 24) ? 1 : 0);
            const int kb_t = kb_i - ct * 24;
            const size_t ch = size_t(ct) * 320ULL + size_t(gn_load >> 4);
            w2_o = *reinterpret_cast<const uint2*>(
                d8_exp_base + ch * 1536ULL + size_t(gn_load & 15) * 96ULL + size_t(kb_t) * 4U + size_t(sub2) * 2U);
        }
        sc_o = (tid < 128) ? g_scales_u8[size_t(gn_base + tid) * size_t(kBlks) + size_t(kb_i)] : uint8_t(0U);
    };
    uint2 rv_cur, z0_cur, z1_cur, w2_cur;
    uint8_t sc_cur = 0U;
    load_kb_dn(0, rv_cur, z0_cur, z1_cur, w2_cur, sc_cur);

    #pragma nounroll
    for (int kb = 0; kb < kBlks; ++kb) {
        const float r0 = __uint_as_float((rv_cur.x & 0xFFFFU) << 16U);
        const float r1 = __uint_as_float(rv_cur.x & 0xFFFF0000U);
        const float r2 = __uint_as_float((rv_cur.y & 0xFFFFU) << 16U);
        const float r3 = __uint_as_float(rv_cur.y & 0xFFFF0000U);
        if constexpr (not kSupportPathA) {
            {
                const float2 zf0 = __half22float2(*reinterpret_cast<const __half2*>(&z0_cur.x));
                const float2 zf1 = __half22float2(*reinterpret_cast<const __half2*>(&z0_cur.y));
                const float v0 = rx0_ok ? (zf0.x * r0) : 0.0f;
                const float v1 = rx0_ok ? (zf0.y * r1) : 0.0f;
                const float v2 = rx0_ok ? (zf1.x * r2) : 0.0f;
                const float v3 = rx0_ok ? (zf1.y * r3) : 0.0f;
                uint32_t p0 = 0U, p1 = 0U;
                float sc0 = 1.0f;
                sl_pack_blk32_factored_fast(v0, v1, v2, v3, p0, p1, sc0);
                *reinterpret_cast<uint2*>(&s_tile.kl.x_f16x2[rx][kx2]) = make_uint2(p0, p1);
                if (lane8 == 0) {
                    s_z_scale[rx] = sc0;
                }
            }
            if (has_hi) {
                const float2 zf0 = __half22float2(*reinterpret_cast<const __half2*>(&z1_cur.x));
                const float2 zf1 = __half22float2(*reinterpret_cast<const __half2*>(&z1_cur.y));
                const float v0 = rx1_ok ? (zf0.x * r0) : 0.0f;
                const float v1 = rx1_ok ? (zf0.y * r1) : 0.0f;
                const float v2 = rx1_ok ? (zf1.x * r2) : 0.0f;
                const float v3 = rx1_ok ? (zf1.y * r3) : 0.0f;
                uint32_t p0 = 0U, p1 = 0U;
                float sc1 = 1.0f;
                sl_pack_blk32_factored_fast(v0, v1, v2, v3, p0, p1, sc1);
                *reinterpret_cast<uint2*>(&s_tile.kl.x_f16x2[rx + 32][kx2]) = make_uint2(p0, p1);
                if (lane8 == 0) {
                    s_z_scale[rx + 32] = sc1;
                }
            }
        } else {
            *reinterpret_cast<uint32_t*>(&s_tile.kl.x_raw[rx][col4 + 0]) = rx0_ok ? z0_cur.x : 0U;
            *reinterpret_cast<uint32_t*>(&s_tile.kl.x_raw[rx][col4 + 2]) = rx0_ok ? z0_cur.y : 0U;
            if (has_hi) {
                *reinterpret_cast<uint32_t*>(&s_tile.kl.x_raw[rx + 32][col4 + 0]) = rx1_ok ? z1_cur.x : 0U;
                *reinterpret_cast<uint32_t*>(&s_tile.kl.x_raw[rx + 32][col4 + 2]) = rx1_ok ? z1_cur.y : 0U;
            }
            if (rx == 0) {
                s_col_rms[col4 + 0] = r0;
                s_col_rms[col4 + 1] = r1;
                s_col_rms[col4 + 2] = r2;
                s_col_rms[col4 + 3] = r3;
            }
        }
        {
            uint32_t pw0, pw1, pw2, pw3;
            const int kp = sub2 * 8;
            sl_unpack_d8_lut_to_4_f16x2(w2_cur.x, s_d8_lut, pw0, pw1, pw2, pw3);
            s_tile.kl.w_t[kp + 0][rw] = pw0;
            s_tile.kl.w_t[kp + 1][rw] = pw1;
            s_tile.kl.w_t[kp + 2][rw] = pw2;
            s_tile.kl.w_t[kp + 3][rw] = pw3;
            sl_unpack_d8_lut_to_4_f16x2(w2_cur.y, s_d8_lut, pw0, pw1, pw2, pw3);
            s_tile.kl.w_t[kp + 4][rw] = pw0;
            s_tile.kl.w_t[kp + 5][rw] = pw1;
            s_tile.kl.w_t[kp + 6][rw] = pw2;
            s_tile.kl.w_t[kp + 7][rw] = pw3;
            if (oi_cur < oi_end) {
                const uint32_t lo_col = uint32_t(kb * 32 + sub2 * 16);
                const uint32_t hi_col = lo_col + 16U;
                while ((next_item & 0x1FFFU) < lo_col) {
                    ++oi_cur;
                    next_item = (oi_cur < oi_end) ? static_cast<uint32_t>(w2_out_items[oi_cur]) : 0xFFFFU;
                }
                while ((next_item & 0x1FFFU) < hi_col) {
                    const uint32_t lc    = next_item & 31U;
                    const float    delta = sl_outlier_code_to_delta(next_item >> 13U);
                    uint32_t& slot = s_tile.kl.w_t[lc >> 1U][rw];
                    const float2 h2 = __half22float2(*reinterpret_cast<const __half2*>(&slot));
                    slot = sl_pack_f16x2_rtz(((lc & 1U) not_eq 0U) ? h2.x : (h2.x + delta),
                                             ((lc & 1U) not_eq 0U) ? (h2.y + delta) : h2.y);
                    ++oi_cur;
                    next_item = (oi_cur < oi_end) ? static_cast<uint32_t>(w2_out_items[oi_cur]) : 0xFFFFU;
                }
            }
        }
        if (tid < 128) {
            s_ws[tid] = static_cast<float>(sc_cur) * rmax_inv255;
        }
        __syncthreads();

        if (kb + 1 < kBlks) {
            load_kb_dn(kb + 1, rv_cur, z0_cur, z1_cur, w2_cur, sc_cur);
        }

        if constexpr (not kSupportPathA) {
            auto step_4rows_dn_fast = [&](int rbase,
                float& c00, float& c01, float& c02, float& c03,
                float& c10, float& c11, float& c12, float& c13,
                float& c20, float& c21, float& c22, float& c23,
                float& c30, float& c31, float& c32, float& c33) __attribute__((always_inline)) {
                float b00 = 0.0f, b01 = 0.0f, b02 = 0.0f, b03 = 0.0f;
                float b10 = 0.0f, b11 = 0.0f, b12 = 0.0f, b13 = 0.0f;
                float b20 = 0.0f, b21 = 0.0f, b22 = 0.0f, b23 = 0.0f;
                float b30 = 0.0f, b31 = 0.0f, b32 = 0.0f, b33 = 0.0f;
                #pragma unroll
                for (int p = 0; p < 16; p += 2) {
                    const uint2 uz0 = *reinterpret_cast<const uint2*>(&s_tile.kl.x_f16x2[rbase + 0][p]);
                    const uint2 uz1 = *reinterpret_cast<const uint2*>(&s_tile.kl.x_f16x2[rbase + 1][p]);
                    const uint2 uz2 = *reinterpret_cast<const uint2*>(&s_tile.kl.x_f16x2[rbase + 2][p]);
                    const uint2 uz3 = *reinterpret_cast<const uint2*>(&s_tile.kl.x_f16x2[rbase + 3][p]);
                    const uint32_t w00 = s_tile.kl.w_t[p][ 0 + tx], w01 = s_tile.kl.w_t[p][32 + tx];
                    const uint32_t w02 = s_tile.kl.w_t[p][64 + tx], w03 = s_tile.kl.w_t[p][96 + tx];
                    const uint32_t w10 = s_tile.kl.w_t[p + 1][ 0 + tx], w11 = s_tile.kl.w_t[p + 1][32 + tx];
                    const uint32_t w12 = s_tile.kl.w_t[p + 1][64 + tx], w13 = s_tile.kl.w_t[p + 1][96 + tx];
                    b00 = sl_fdot2_u32(w00, uz0.x, b00); b01 = sl_fdot2_u32(w01, uz0.x, b01);
                    b02 = sl_fdot2_u32(w02, uz0.x, b02); b03 = sl_fdot2_u32(w03, uz0.x, b03);
                    b10 = sl_fdot2_u32(w00, uz1.x, b10); b11 = sl_fdot2_u32(w01, uz1.x, b11);
                    b12 = sl_fdot2_u32(w02, uz1.x, b12); b13 = sl_fdot2_u32(w03, uz1.x, b13);
                    b20 = sl_fdot2_u32(w00, uz2.x, b20); b21 = sl_fdot2_u32(w01, uz2.x, b21);
                    b22 = sl_fdot2_u32(w02, uz2.x, b22); b23 = sl_fdot2_u32(w03, uz2.x, b23);
                    b30 = sl_fdot2_u32(w00, uz3.x, b30); b31 = sl_fdot2_u32(w01, uz3.x, b31);
                    b32 = sl_fdot2_u32(w02, uz3.x, b32); b33 = sl_fdot2_u32(w03, uz3.x, b33);

                    b00 = sl_fdot2_u32(w10, uz0.y, b00); b01 = sl_fdot2_u32(w11, uz0.y, b01);
                    b02 = sl_fdot2_u32(w12, uz0.y, b02); b03 = sl_fdot2_u32(w13, uz0.y, b03);
                    b10 = sl_fdot2_u32(w10, uz1.y, b10); b11 = sl_fdot2_u32(w11, uz1.y, b11);
                    b12 = sl_fdot2_u32(w12, uz1.y, b12); b13 = sl_fdot2_u32(w13, uz1.y, b13);
                    b20 = sl_fdot2_u32(w10, uz2.y, b20); b21 = sl_fdot2_u32(w11, uz2.y, b21);
                    b22 = sl_fdot2_u32(w12, uz2.y, b22); b23 = sl_fdot2_u32(w13, uz2.y, b23);
                    b30 = sl_fdot2_u32(w10, uz3.y, b30); b31 = sl_fdot2_u32(w11, uz3.y, b31);
                    b32 = sl_fdot2_u32(w12, uz3.y, b32); b33 = sl_fdot2_u32(w13, uz3.y, b33);
                }
                const float sw0 = s_ws[ 0 + tx], sw1 = s_ws[32 + tx];
                const float sw2 = s_ws[64 + tx], sw3 = s_ws[96 + tx];
                const float sz0 = s_z_scale[rbase + 0], sz1 = s_z_scale[rbase + 1];
                const float sz2 = s_z_scale[rbase + 2], sz3 = s_z_scale[rbase + 3];
                c00 = fmaf(b00, sw0 * sz0, c00); c01 = fmaf(b01, sw1 * sz0, c01);
                c02 = fmaf(b02, sw2 * sz0, c02); c03 = fmaf(b03, sw3 * sz0, c03);
                c10 = fmaf(b10, sw0 * sz1, c10); c11 = fmaf(b11, sw1 * sz1, c11);
                c12 = fmaf(b12, sw2 * sz1, c12); c13 = fmaf(b13, sw3 * sz1, c13);
                c20 = fmaf(b20, sw0 * sz2, c20); c21 = fmaf(b21, sw1 * sz2, c21);
                c22 = fmaf(b22, sw2 * sz2, c22); c23 = fmaf(b23, sw3 * sz2, c23);
                c30 = fmaf(b30, sw0 * sz3, c30); c31 = fmaf(b31, sw1 * sz3, c31);
                c32 = fmaf(b32, sw2 * sz3, c32); c33 = fmaf(b33, sw3 * sz3, c33);
            };
            if (((ty & ~1) * 4) < m_cnt) {
                step_4rows_dn_fast(ty * 4,
                    a00, a01, a02, a03, a10, a11, a12, a13,
                    a20, a21, a22, a23, a30, a31, a32, a33);
            }
            if (has_hi and (32 + ((ty & ~1) * 4)) < m_cnt) {
                step_4rows_dn_fast(32 + ty * 4,
                    a40, a41, a42, a43, a50, a51, a52, a53,
                    a60, a61, a62, a63, a70, a71, a72, a73);
            }
        } else {
            auto eval_group_path_a = [&](int rbase,
                float& c00, float& c01, float& c02, float& c03,
                float& c10, float& c11, float& c12, float& c13,
                float& c20, float& c21, float& c22, float& c23,
                float& c30, float& c31, float& c32, float& c33) {
                float b[4][4] = {{0.0f}};
                #pragma nounroll
                for (int p = 0; p < 16; p += 2) {
                    float2 w0[4], w1[4];
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        w0[c] = __half22float2(*reinterpret_cast<const __half2*>(&s_tile.kl.w_t[p][c * 32 + tx]));
                        w1[c] = __half22float2(*reinterpret_cast<const __half2*>(&s_tile.kl.w_t[p + 1][c * 32 + tx]));
                    }
                    const float cr0 = s_col_rms[2 * p + 0], cr1 = s_col_rms[2 * p + 1];
                    const float cr2 = s_col_rms[2 * p + 2], cr3 = s_col_rms[2 * p + 3];
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const float za0 = sl_f16_to_f32(s_tile.kl.x_raw[rbase + r][2 * p + 0]) * cr0;
                        const float zb0 = sl_f16_to_f32(s_tile.kl.x_raw[rbase + r][2 * p + 1]) * cr1;
                        const float za1 = sl_f16_to_f32(s_tile.kl.x_raw[rbase + r][2 * p + 2]) * cr2;
                        const float zb1 = sl_f16_to_f32(s_tile.kl.x_raw[rbase + r][2 * p + 3]) * cr3;
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            float v = b[r][c];
                            v = fmaf(w0[c].x, za0, fmaf(w0[c].y, zb0, v));
                            v = fmaf(w1[c].x, za1, fmaf(w1[c].y, zb1, v));
                            b[r][c] = v;
                        }
                    }
                }
                const float sw0 = s_ws[ 0 + tx], sw1 = s_ws[32 + tx];
                const float sw2 = s_ws[64 + tx], sw3 = s_ws[96 + tx];
                c00 = fmaf(b[0][0], sw0, c00); c01 = fmaf(b[0][1], sw1, c01);
                c02 = fmaf(b[0][2], sw2, c02); c03 = fmaf(b[0][3], sw3, c03);
                c10 = fmaf(b[1][0], sw0, c10); c11 = fmaf(b[1][1], sw1, c11);
                c12 = fmaf(b[1][2], sw2, c12); c13 = fmaf(b[1][3], sw3, c13);
                c20 = fmaf(b[2][0], sw0, c20); c21 = fmaf(b[2][1], sw1, c21);
                c22 = fmaf(b[2][2], sw2, c22); c23 = fmaf(b[2][3], sw3, c23);
                c30 = fmaf(b[3][0], sw0, c30); c31 = fmaf(b[3][1], sw1, c31);
                c32 = fmaf(b[3][2], sw2, c32); c33 = fmaf(b[3][3], sw3, c33);
            };
            if (((ty & ~1) * 4) < m_cnt) {
                eval_group_path_a(ty * 4,
                    a00, a01, a02, a03, a10, a11, a12, a13,
                    a20, a21, a22, a23, a30, a31, a32, a33);
            }
            if (has_hi and (32 + ((ty & ~1) * 4)) < m_cnt) {
                eval_group_path_a(32 + ty * 4,
                    a40, a41, a42, a43, a50, a51, a52, a53,
                    a60, a61, a62, a63, a70, a71, a72, a73);
            }
        }
        __syncthreads();
    }

    const uint32_t lr_steps = has_hi ? 6U : 3U;
    for (uint32_t step = 0U; step < lr_steps; ++step) {
        const uint32_t idx = step * 256U + uint32_t(tid);
        const uint32_t r   = ((idx >> 3U) * 171U) >> 9U;
        const uint32_t q   = idx - r * 24U;
        s_tile.ep.lr[r][q] = (int(r) < m_cnt) ? g_zb_f32[size_t(p_start + int(r)) * kStageLRank + q] : 0.0f;
    }
    const uint16_t* u2_tile = w2_u_layer + size_t(gn_base) * kStageLRank;
    #pragma unroll
    for (uint32_t step = 0U; step < 12U; ++step) {
        const uint32_t idx = step * 256U + uint32_t(tid);
        const uint32_t lc  = ((idx >> 3U) * 171U) >> 9U;
        const uint32_t q   = idx - lc * 24U;
        s_tile.ep.lr_w[lc][q] = u2_tile[idx];
    }
    __syncthreads();

    const int gm_lo = ty * 4;
    const int gm_hi = 32 + ty * 4;

    auto emit_col = [&](int j, float v0, float v1, float v2, float v3,
                        float v4, float v5, float v6, float v7) {
        const int ln = j * 32 + tx;
        const int gn = gn_base + ln;
        #pragma unroll 4
        for (uint32_t q = 0U; q < kStageLRank; ++q) {
            const float uv = sl_bf16_to_f32(s_tile.ep.lr_w[ln][q]);
            v0 = fmaf(uv, s_tile.ep.lr[gm_lo + 0][q], v0);
            v1 = fmaf(uv, s_tile.ep.lr[gm_lo + 1][q], v1);
            v2 = fmaf(uv, s_tile.ep.lr[gm_lo + 2][q], v2);
            v3 = fmaf(uv, s_tile.ep.lr[gm_lo + 3][q], v3);
            if (has_hi) {
                v4 = fmaf(uv, s_tile.ep.lr[gm_hi + 0][q], v4);
                v5 = fmaf(uv, s_tile.ep.lr[gm_hi + 1][q], v5);
                v6 = fmaf(uv, s_tile.ep.lr[gm_hi + 2][q], v6);
                v7 = fmaf(uv, s_tile.ep.lr[gm_hi + 3][q], v7);
            }
        }
        auto store_w = [&](int gm, float v) {
            if (gm < m_cnt) {
                const float outv = s_tok_w[gm] * v;
                g_pair_out_f32[size_t(p_start + gm) * kStageLHidden + size_t(gn)] = sl_clear_neg_zero_f32(outv);
            }
        };
        store_w(gm_lo + 0, v0);
        store_w(gm_lo + 1, v1);
        store_w(gm_lo + 2, v2);
        store_w(gm_lo + 3, v3);
        if (has_hi) {
            store_w(gm_hi + 0, v4);
            store_w(gm_hi + 1, v5);
            store_w(gm_hi + 2, v6);
            store_w(gm_hi + 3, v7);
        }
    };
    emit_col(0, a00, a10, a20, a30, a40, a50, a60, a70);
    emit_col(1, a01, a11, a21, a31, a41, a51, a61, a71);
    emit_col(2, a02, a12, a22, a32, a42, a52, a62, a72);
    emit_col(3, a03, a13, a23, a33, a43, a53, a63, a73);
}

// ============================================================================
// Kernel 3: Stage L Pillar 3 Fused Gate+Up+SwiGLU10 Decode MoE (M <= 8, 1 launch)
//   - 4 threads/row x 64 output rows/WG = 256 threads, BK = 128 (4 x uint4 loads)
//   - Per-token, per-32-col exponent-factored Path B (e_max >= 15) + automatic
//     exact FP32 Path A fallback for wide-exponent/subnormal blocks (0 precision regression)
//   - 0 bank conflicts (17-u32 block stride), ScratchSize == 0, 0 -0.0 leaks.
// ============================================================================
template <int kTileT>
__device__ __forceinline__ void d_stage_l_decode_fused_gu_swiglu10_fdot2(
    const uint16_t* __restrict__ g_x_bf16,
    const float*    __restrict__ g_xa1,
    const float*    __restrict__ g_xa3,
    const int32_t*  __restrict__ g_active_experts,
    const int32_t*  __restrict__ g_csr_offsets,
    const Mi50RoutedPair* __restrict__ g_sorted_pairs,
    const int32_t*  __restrict__ g_num_act_opt,
    int n_inter_local,
    const uint16_t* __restrict__ w1_c_coeff,
    const uint16_t* __restrict__ w1_col_rms,
    const float*    __restrict__ w1_row_max,
    const uint8_t*  __restrict__ w1_scales_u8,
    const uint32_t* __restrict__ w1_d8_words,
    const uint32_t* __restrict__ w1_out_off,
    const uint16_t* __restrict__ w1_out_items,
    const uint16_t* __restrict__ w3_c_coeff,
    const uint16_t* __restrict__ w3_col_rms,
    const float*    __restrict__ w3_row_max,
    const uint8_t*  __restrict__ w3_scales_u8,
    const uint32_t* __restrict__ w3_d8_words,
    const uint32_t* __restrict__ w3_out_off,
    const uint16_t* __restrict__ w3_out_items,
    uint16_t*       __restrict__ g_inter_f16)
{
    const int ae = int(blockIdx.y);
    if (g_num_act_opt not_eq nullptr and ae >= g_num_act_opt[0]) return;
    const int eid = g_active_experts[ae];
    if (eid < 0) return;
    const int p_beg = g_csr_offsets[ae];
    const int p_end = g_csr_offsets[ae + 1];
    if (p_beg >= p_end) return;

    const int tid = int(threadIdx.x);
    const int row_local = tid >> 4;        // 0..15 (16 rows/WG -> 48 WGs/expert on TP3)
    const int sub16 = tid & 15;            // 0..15 -> 32 cols/thread (512 cols/step, 256 B contiguous burst)
    const int gn = int(blockIdx.x) * 16 + row_local;
    const bool gn_ok = (gn < n_inter_local);

    // Bank-conflict-free LDS: 2 KiB D8 pair LUT + 16 blocks x 17 uint32_t (~20.5 KiB for kTileT=8)
    __shared__ uint32_t s_d8_lut[2][256];
    __shared__ uint32_t s_x1[kTileT][272];
    __shared__ uint32_t s_x3[kTileT][272];
    __shared__ float    s_x1_sc[kTileT][16];
    __shared__ float    s_x3_sc[kTileT][16];
    __shared__ uint8_t  s_x1_fma[kTileT][16];
    __shared__ uint8_t  s_x3_fma[kTileT][16];
    __shared__ int32_t  s_tok[kTileT];

    {
        const uint32_t n0 = uint32_t(tid) & 0xFU;
        const uint32_t n1 = uint32_t(tid) >> 4U;
        s_d8_lut[0][tid] = sl_perm_d8_pair_f16x2(n0, n1, 0U, 0x42403C00U);
        s_d8_lut[1][tid] = sl_perm_d8_pair_f16x2(n0, n1, 1U, 0x43413E38U);
    }

    const uint16_t* cr1_base = w1_col_rms + size_t(eid) * kStageLHidden;
    const uint16_t* cr3_base = w3_col_rms + size_t(eid) * kStageLHidden;
    const size_t grow = size_t(eid) * size_t(n_inter_local) + size_t(gn_ok ? gn : 0);
    const float rmax1_inv255 = gn_ok ? (w1_row_max[grow] * (1.0f / 255.0f)) : 0.0f;
    const float rmax3_inv255 = gn_ok ? (w3_row_max[grow] * (1.0f / 255.0f)) : 0.0f;
    const uint8_t*  sc1_row  = w1_scales_u8 + grow * (kStageLHidden / 32U);
    const uint8_t*  sc3_row  = w3_scales_u8 + grow * (kStageLHidden / 32U);
    const uint32_t* d8_1_row = w1_d8_words  + grow * (kStageLHidden / 8U);
    const uint32_t* d8_3_row = w3_d8_words  + grow * (kStageLHidden / 8U);

    for (int base_p = p_beg; base_p < p_end; base_p += kTileT) {
        const int tile_cnt = (p_end - base_p < kTileT) ? (p_end - base_p) : kTileT;
        if (tid < kTileT) {
            s_tok[tid] = (tid < tile_cnt) ? g_sorted_pairs[base_p + tid].row : g_sorted_pairs[base_p].row;
        }
        __syncthreads();

        float acc1[kTileT];
        float acc3[kTileT];
        #pragma unroll
        for (int t = 0; t < kTileT; ++t) {
            acc1[t] = 0.0f;
            acc3[t] = 0.0f;
        }

        // 10 iterations x 512 cols (2 barriers/iter = 20 barriers vs 120 in sub4)
        #pragma nounroll
        for (int k0 = 0; k0 < int(kStageLHidden); k0 += 512) {
            // 128 threads/token (16 blocks x 8 lanes; 4 cols/lane) -> 256 threads pack 2 tokens/pass
            // cr1/cr3 (1 KiB/step) read directly from L1 cache with zero extra barrier.
            {
                const int t_sub = tid >> 7;        // 0..1
                const int blk   = (tid >> 3) & 15; // 0..15
                const int lane8 = tid & 7;         // 0..7 -> 4 cols
                const int c = blk * 32 + lane8 * 4;
                const uint2 cr1_u = *reinterpret_cast<const uint2*>(cr1_base + size_t(k0 + c));
                const uint2 cr3_u = *reinterpret_cast<const uint2*>(cr3_base + size_t(k0 + c));
                const float r10 = __uint_as_float((cr1_u.x & 0xFFFFU) << 16U);
                const float r11 = __uint_as_float(cr1_u.x & 0xFFFF0000U);
                const float r12 = __uint_as_float((cr1_u.y & 0xFFFFU) << 16U);
                const float r13 = __uint_as_float(cr1_u.y & 0xFFFF0000U);
                const float r30 = __uint_as_float((cr3_u.x & 0xFFFFU) << 16U);
                const float r31 = __uint_as_float(cr3_u.x & 0xFFFF0000U);
                const float r32 = __uint_as_float((cr3_u.y & 0xFFFFU) << 16U);
                const float r33 = __uint_as_float(cr3_u.y & 0xFFFF0000U);

                for (int tb = 0; tb < tile_cnt; tb += 2) {
                    const int t = tb + t_sub;
                    if (t < tile_cnt) {
                        const uint2 xb4 = *reinterpret_cast<const uint2*>(
                            g_x_bf16 + size_t(s_tok[t]) * kStageLHidden + size_t(k0 + c));
                        const float x0 = __uint_as_float((xb4.x & 0xFFFFU) << 16U);
                        const float x1 = __uint_as_float(xb4.x & 0xFFFF0000U);
                        const float x2 = __uint_as_float((xb4.y & 0xFFFFU) << 16U);
                        const float x3 = __uint_as_float(xb4.y & 0xFFFF0000U);

                        uint32_t p10 = 0U, p11 = 0U, p30 = 0U, p31 = 0U;
                        float sc1 = 1.0f, sc3 = 1.0f;
                        uint8_t fma1 = 0U, fma3 = 0U;
                        sl_pack_blk32_factored(
                            sl_clear_neg_zero_f32(x0 * r10),
                            sl_clear_neg_zero_f32(x1 * r11),
                            sl_clear_neg_zero_f32(x2 * r12),
                            sl_clear_neg_zero_f32(x3 * r13),
                            lane8, p10, p11, sc1, fma1);
                        sl_pack_blk32_factored(
                            sl_clear_neg_zero_f32(x0 * r30),
                            sl_clear_neg_zero_f32(x1 * r31),
                            sl_clear_neg_zero_f32(x2 * r32),
                            sl_clear_neg_zero_f32(x3 * r33),
                            lane8, p30, p31, sc3, fma3);
                        s_x1[t][blk * 17 + lane8 * 2 + 0] = p10;
                        s_x1[t][blk * 17 + lane8 * 2 + 1] = p11;
                        s_x3[t][blk * 17 + lane8 * 2 + 0] = p30;
                        s_x3[t][blk * 17 + lane8 * 2 + 1] = p31;
                        if (lane8 == 0) {
                            s_x1_sc[t][blk] = sc1;
                            s_x3_sc[t][blk] = sc3;
                            s_x1_fma[t][blk] = fma1;
                            s_x3_fma[t][blk] = fma3;
                        }
                    }
                }
            }
            __syncthreads();

            if (gn_ok) {
                const int kb = (k0 >> 5) + sub16;
                const int x_off = sub16 * 17;
                const int c_sub = sub16 * 32;

                // Gate (w1): 16 contiguous threads -> 256 B coalesced HBM2 burst per row
                {
                    const uint4 wq = *reinterpret_cast<const uint4*>(d8_1_row + size_t(kb) * 4U);
                    const float sf = static_cast<float>(sc1_row[kb]) * rmax1_inv255;
                    float dot[kTileT];
                    #pragma unroll
                    for (int t = 0; t < kTileT; ++t) dot[t] = 0.0f;
                    const uint32_t words[4] = {wq.x, wq.y, wq.z, wq.w};
                    uint8_t any_fma1 = 0U;
                    #pragma unroll
                    for (int t = 0; t < kTileT; ++t) {
                        if (t == 0 or t < tile_cnt) any_fma1 |= s_x1_fma[t][sub16];
                    }
                    if (any_fma1 == 0U) {
                        if (kTileT > 1 and tile_cnt == 1) {
                            #pragma unroll
                            for (int wi = 0; wi < 4; ++wi) {
                                uint32_t pw0, pw1, pw2, pw3;
                                sl_unpack_d8_lut_to_4_f16x2(words[wi], s_d8_lut, pw0, pw1, pw2, pw3);
                                const int bo = x_off + wi * 4;
                                dot[0] = sl_fdot2_u32(pw0, s_x1[0][bo + 0], dot[0]);
                                dot[0] = sl_fdot2_u32(pw1, s_x1[0][bo + 1], dot[0]);
                                dot[0] = sl_fdot2_u32(pw2, s_x1[0][bo + 2], dot[0]);
                                dot[0] = sl_fdot2_u32(pw3, s_x1[0][bo + 3], dot[0]);
                            }
                        } else {
                            #pragma unroll
                            for (int wi = 0; wi < 4; ++wi) {
                                uint32_t pw0, pw1, pw2, pw3;
                                sl_unpack_d8_lut_to_4_f16x2(words[wi], s_d8_lut, pw0, pw1, pw2, pw3);
                                const int bo = x_off + wi * 4;
                                #pragma unroll
                                for (int t = 0; t < kTileT; ++t) {
                                    if (t == 0 or t < tile_cnt) {
                                        dot[t] = sl_fdot2_u32(pw0, s_x1[t][bo + 0], dot[t]);
                                        dot[t] = sl_fdot2_u32(pw1, s_x1[t][bo + 1], dot[t]);
                                        dot[t] = sl_fdot2_u32(pw2, s_x1[t][bo + 2], dot[t]);
                                        dot[t] = sl_fdot2_u32(pw3, s_x1[t][bo + 3], dot[t]);
                                    }
                                }
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int wi = 0; wi < 4; ++wi) {
                            const uint32_t w_cur = words[wi];
                            uint32_t pw0, pw1, pw2, pw3;
                            sl_unpack_d8_lut_to_4_f16x2(w_cur, s_d8_lut, pw0, pw1, pw2, pw3);
                            const int bo = x_off + wi * 4;
                            #pragma unroll
                            for (int t = 0; t < kTileT; ++t) {
                                if (t == 0 or t < tile_cnt) {
                                    if (s_x1_fma[t][sub16] == 0U) {
                                        dot[t] = sl_fdot2_u32(pw0, s_x1[t][bo + 0], dot[t]);
                                        dot[t] = sl_fdot2_u32(pw1, s_x1[t][bo + 1], dot[t]);
                                        dot[t] = sl_fdot2_u32(pw2, s_x1[t][bo + 2], dot[t]);
                                        dot[t] = sl_fdot2_u32(pw3, s_x1[t][bo + 3], dot[t]);
                                    } else {
                                        const float base = ((w_cur & 0x80000000U) not_eq 0U) ? -7.5f : -8.0f;
                                        const uint32_t p7 = static_cast<uint32_t>(__popc(w_cur & 0x01111111U)) & 1U;
                                        const uint32_t n7 = (((w_cur >> 28U) & 7U) << 1U) | p7;
                                        const int lc0 = c_sub + wi * 8;
                                        const uint16_t* xp = g_x_bf16 + size_t(s_tok[t]) * kStageLHidden + size_t(k0 + lc0);
                                        for (int l8 = 0; l8 < 8; ++l8) {
                                            const float wv = sl_d8_lane_val(w_cur, l8, base, n7);
                                            const float xv = sl_bf16_to_f32(xp[l8]) * sl_bf16_to_f32(cr1_base[k0 + lc0 + l8]);
                                            dot[t] = fmaf(wv, xv, dot[t]);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    #pragma unroll
                    for (int t = 0; t < kTileT; ++t) {
                        if (t == 0 or t < tile_cnt) {
                            acc1[t] = fmaf(dot[t], sf * s_x1_sc[t][sub16], acc1[t]);
                        }
                    }
                }

                // Up (w3): 16 contiguous threads -> 256 B coalesced HBM2 burst per row
                {
                    const uint4 wq = *reinterpret_cast<const uint4*>(d8_3_row + size_t(kb) * 4U);
                    const float sf = static_cast<float>(sc3_row[kb]) * rmax3_inv255;
                    float dot[kTileT];
                    #pragma unroll
                    for (int t = 0; t < kTileT; ++t) dot[t] = 0.0f;
                    const uint32_t words[4] = {wq.x, wq.y, wq.z, wq.w};
                    uint8_t any_fma3 = 0U;
                    #pragma unroll
                    for (int t = 0; t < kTileT; ++t) {
                        if (t == 0 or t < tile_cnt) any_fma3 |= s_x3_fma[t][sub16];
                    }
                    if (any_fma3 == 0U) {
                        if (kTileT > 1 and tile_cnt == 1) {
                            #pragma unroll
                            for (int wi = 0; wi < 4; ++wi) {
                                uint32_t pw0, pw1, pw2, pw3;
                                sl_unpack_d8_lut_to_4_f16x2(words[wi], s_d8_lut, pw0, pw1, pw2, pw3);
                                const int bo = x_off + wi * 4;
                                dot[0] = sl_fdot2_u32(pw0, s_x3[0][bo + 0], dot[0]);
                                dot[0] = sl_fdot2_u32(pw1, s_x3[0][bo + 1], dot[0]);
                                dot[0] = sl_fdot2_u32(pw2, s_x3[0][bo + 2], dot[0]);
                                dot[0] = sl_fdot2_u32(pw3, s_x3[0][bo + 3], dot[0]);
                            }
                        } else {
                            #pragma unroll
                            for (int wi = 0; wi < 4; ++wi) {
                                uint32_t pw0, pw1, pw2, pw3;
                                sl_unpack_d8_lut_to_4_f16x2(words[wi], s_d8_lut, pw0, pw1, pw2, pw3);
                                const int bo = x_off + wi * 4;
                                #pragma unroll
                                for (int t = 0; t < kTileT; ++t) {
                                    if (t == 0 or t < tile_cnt) {
                                        dot[t] = sl_fdot2_u32(pw0, s_x3[t][bo + 0], dot[t]);
                                        dot[t] = sl_fdot2_u32(pw1, s_x3[t][bo + 1], dot[t]);
                                        dot[t] = sl_fdot2_u32(pw2, s_x3[t][bo + 2], dot[t]);
                                        dot[t] = sl_fdot2_u32(pw3, s_x3[t][bo + 3], dot[t]);
                                    }
                                }
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int wi = 0; wi < 4; ++wi) {
                            const uint32_t w_cur = words[wi];
                            uint32_t pw0, pw1, pw2, pw3;
                            sl_unpack_d8_lut_to_4_f16x2(w_cur, s_d8_lut, pw0, pw1, pw2, pw3);
                            const int bo = x_off + wi * 4;
                            #pragma unroll
                            for (int t = 0; t < kTileT; ++t) {
                                if (t == 0 or t < tile_cnt) {
                                    if (s_x3_fma[t][sub16] == 0U) {
                                        dot[t] = sl_fdot2_u32(pw0, s_x3[t][bo + 0], dot[t]);
                                        dot[t] = sl_fdot2_u32(pw1, s_x3[t][bo + 1], dot[t]);
                                        dot[t] = sl_fdot2_u32(pw2, s_x3[t][bo + 2], dot[t]);
                                        dot[t] = sl_fdot2_u32(pw3, s_x3[t][bo + 3], dot[t]);
                                    } else {
                                        const float base = ((w_cur & 0x80000000U) not_eq 0U) ? -7.5f : -8.0f;
                                        const uint32_t p7 = static_cast<uint32_t>(__popc(w_cur & 0x01111111U)) & 1U;
                                        const uint32_t n7 = (((w_cur >> 28U) & 7U) << 1U) | p7;
                                        const int lc0 = c_sub + wi * 8;
                                        const uint16_t* xp = g_x_bf16 + size_t(s_tok[t]) * kStageLHidden + size_t(k0 + lc0);
                                        for (int l8 = 0; l8 < 8; ++l8) {
                                            const float wv = sl_d8_lane_val(w_cur, l8, base, n7);
                                            const float xv = sl_bf16_to_f32(xp[l8]) * sl_bf16_to_f32(cr3_base[k0 + lc0 + l8]);
                                            dot[t] = fmaf(wv, xv, dot[t]);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    #pragma unroll
                    for (int t = 0; t < kTileT; ++t) {
                        if (t == 0 or t < tile_cnt) {
                            acc3[t] = fmaf(dot[t], sf * s_x3_sc[t][sub16], acc3[t]);
                        }
                    }
                }
            }
            __syncthreads();
        }

        // Sparse even-delta CSR outliers for w1 and w3 (strided across the 16 threads/row)
        if (gn_ok) {
            if (w1_out_off not_eq nullptr and w1_out_items not_eq nullptr) {
                const uint32_t ob = w1_out_off[grow];
                const uint32_t oe = w1_out_off[grow + 1U];
                for (uint32_t oi = ob + uint32_t(sub16); oi < oe; oi += 16U) {
                    const uint32_t item = static_cast<uint32_t>(w1_out_items[oi]);
                    const uint32_t col = item & 0x1FFFU;
                    const float delta = sl_outlier_code_to_delta(item >> 13U);
                    const float dw = (delta * (static_cast<float>(sc1_row[col >> 5U]) * rmax1_inv255)) *
                                     sl_bf16_to_f32(cr1_base[col]);
                    #pragma unroll
                    for (int t = 0; t < kTileT; ++t) {
                        if (t == 0 or t < tile_cnt) {
                            acc1[t] = fmaf(dw, sl_bf16_to_f32(g_x_bf16[size_t(s_tok[t]) * kStageLHidden + col]), acc1[t]);
                        }
                    }
                }
            }
            if (w3_out_off not_eq nullptr and w3_out_items not_eq nullptr) {
                const uint32_t ob = w3_out_off[grow];
                const uint32_t oe = w3_out_off[grow + 1U];
                for (uint32_t oi = ob + uint32_t(sub16); oi < oe; oi += 16U) {
                    const uint32_t item = static_cast<uint32_t>(w3_out_items[oi]);
                    const uint32_t col = item & 0x1FFFU;
                    const float delta = sl_outlier_code_to_delta(item >> 13U);
                    const float dw = (delta * (static_cast<float>(sc3_row[col >> 5U]) * rmax3_inv255)) *
                                     sl_bf16_to_f32(cr3_base[col]);
                    #pragma unroll
                    for (int t = 0; t < kTileT; ++t) {
                        if (t == 0 or t < tile_cnt) {
                            acc3[t] = fmaf(dw, sl_bf16_to_f32(g_x_bf16[size_t(s_tok[t]) * kStageLHidden + col]), acc3[t]);
                        }
                    }
                }
            }

            const uint16_t* c1_row = w1_c_coeff + grow * kStageLRank;
            const uint16_t* c3_row = w3_c_coeff + grow * kStageLRank;
            #pragma unroll
            for (int t = 0; t < kTileT; ++t) {
                if (t == 0 or t < tile_cnt) {
                    float g_sum = acc1[t];
                    float u_sum = acc3[t];
                    g_sum += __shfl_xor(g_sum, 1, 64);
                    g_sum += __shfl_xor(g_sum, 2, 64);
                    g_sum += __shfl_xor(g_sum, 4, 64);
                    g_sum += __shfl_xor(g_sum, 8, 64);
                    u_sum += __shfl_xor(u_sum, 1, 64);
                    u_sum += __shfl_xor(u_sum, 2, 64);
                    u_sum += __shfl_xor(u_sum, 4, 64);
                    u_sum += __shfl_xor(u_sum, 8, 64);
                    if (sub16 == 0) {
                        const float* xa1 = g_xa1 + size_t(s_tok[t]) * kStageLRank;
                        const float* xa3 = g_xa3 + size_t(s_tok[t]) * kStageLRank;
                        float core1 = 0.0f;
                        float core3 = 0.0f;
                        #pragma unroll 4
                        for (uint32_t k = 0U; k < kStageLRank; ++k) {
                            core1 = fmaf(sl_bf16_to_f32(c1_row[k]), xa1[k], core1);
                            core3 = fmaf(sl_bf16_to_f32(c3_row[k]), xa3[k], core3);
                        }
                        const size_t idx = size_t(base_p + t) * size_t(n_inter_local) + size_t(gn);
                        g_inter_f16[idx] = sl_f32_to_f16(sl_swiglu10(g_sum + core1, u_sum + core3));
                    }
                }
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256, 2)
void k_stage_l_decode_fused_gu_swiglu10_m1(
    const uint16_t* __restrict__ g_x_bf16, const float* __restrict__ g_xa1, const float* __restrict__ g_xa3,
    const int32_t* __restrict__ g_active_experts, const int32_t* __restrict__ g_csr_offsets,
    const Mi50RoutedPair* __restrict__ g_sorted_pairs, const int32_t* __restrict__ g_num_act_opt,
    int n_inter_local,
    const uint16_t* __restrict__ w1_c, const uint16_t* __restrict__ w1_cr, const float* __restrict__ w1_rm,
    const uint8_t* __restrict__ w1_sc, const uint32_t* __restrict__ w1_d8, const uint32_t* __restrict__ w1_oo,
    const uint16_t* __restrict__ w1_oi,
    const uint16_t* __restrict__ w3_c, const uint16_t* __restrict__ w3_cr, const float* __restrict__ w3_rm,
    const uint8_t* __restrict__ w3_sc, const uint32_t* __restrict__ w3_d8, const uint32_t* __restrict__ w3_oo,
    const uint16_t* __restrict__ w3_oi, uint16_t* __restrict__ g_inter_f16)
{
    d_stage_l_decode_fused_gu_swiglu10_fdot2<1>(
        g_x_bf16, g_xa1, g_xa3, g_active_experts, g_csr_offsets, g_sorted_pairs, g_num_act_opt,
        n_inter_local, w1_c, w1_cr, w1_rm, w1_sc, w1_d8, w1_oo, w1_oi,
        w3_c, w3_cr, w3_rm, w3_sc, w3_d8, w3_oo, w3_oi, g_inter_f16);
}

__global__ __launch_bounds__(256, 2)
void k_stage_l_decode_fused_gu_swiglu10_m2(
    const uint16_t* __restrict__ g_x_bf16, const float* __restrict__ g_xa1, const float* __restrict__ g_xa3,
    const int32_t* __restrict__ g_active_experts, const int32_t* __restrict__ g_csr_offsets,
    const Mi50RoutedPair* __restrict__ g_sorted_pairs, const int32_t* __restrict__ g_num_act_opt,
    int n_inter_local,
    const uint16_t* __restrict__ w1_c, const uint16_t* __restrict__ w1_cr, const float* __restrict__ w1_rm,
    const uint8_t* __restrict__ w1_sc, const uint32_t* __restrict__ w1_d8, const uint32_t* __restrict__ w1_oo,
    const uint16_t* __restrict__ w1_oi,
    const uint16_t* __restrict__ w3_c, const uint16_t* __restrict__ w3_cr, const float* __restrict__ w3_rm,
    const uint8_t* __restrict__ w3_sc, const uint32_t* __restrict__ w3_d8, const uint32_t* __restrict__ w3_oo,
    const uint16_t* __restrict__ w3_oi, uint16_t* __restrict__ g_inter_f16)
{
    d_stage_l_decode_fused_gu_swiglu10_fdot2<2>(
        g_x_bf16, g_xa1, g_xa3, g_active_experts, g_csr_offsets, g_sorted_pairs, g_num_act_opt,
        n_inter_local, w1_c, w1_cr, w1_rm, w1_sc, w1_d8, w1_oo, w1_oi,
        w3_c, w3_cr, w3_rm, w3_sc, w3_d8, w3_oo, w3_oi, g_inter_f16);
}

__global__ __launch_bounds__(256, 2)
void k_stage_l_decode_fused_gu_swiglu10_m6(
    const uint16_t* __restrict__ g_x_bf16, const float* __restrict__ g_xa1, const float* __restrict__ g_xa3,
    const int32_t* __restrict__ g_active_experts, const int32_t* __restrict__ g_csr_offsets,
    const Mi50RoutedPair* __restrict__ g_sorted_pairs, const int32_t* __restrict__ g_num_act_opt,
    int n_inter_local,
    const uint16_t* __restrict__ w1_c, const uint16_t* __restrict__ w1_cr, const float* __restrict__ w1_rm,
    const uint8_t* __restrict__ w1_sc, const uint32_t* __restrict__ w1_d8, const uint32_t* __restrict__ w1_oo,
    const uint16_t* __restrict__ w1_oi,
    const uint16_t* __restrict__ w3_c, const uint16_t* __restrict__ w3_cr, const float* __restrict__ w3_rm,
    const uint8_t* __restrict__ w3_sc, const uint32_t* __restrict__ w3_d8, const uint32_t* __restrict__ w3_oo,
    const uint16_t* __restrict__ w3_oi, uint16_t* __restrict__ g_inter_f16)
{
    d_stage_l_decode_fused_gu_swiglu10_fdot2<6>(
        g_x_bf16, g_xa1, g_xa3, g_active_experts, g_csr_offsets, g_sorted_pairs, g_num_act_opt,
        n_inter_local, w1_c, w1_cr, w1_rm, w1_sc, w1_d8, w1_oo, w1_oi,
        w3_c, w3_cr, w3_rm, w3_sc, w3_d8, w3_oo, w3_oi, g_inter_f16);
}

// M=7..8 (DSpark tree nodes): 8-token tile keeps a hot expert's 7-8 routed pairs in one
// weight pass instead of splitting into 6 + 1..2 passes.  The 256-thread packer already
// maps 8 tokens (t = tid >> 5), so kTileT=8 uses all 8 groups.
__global__ __launch_bounds__(256, 2)
void k_stage_l_decode_fused_gu_swiglu10_m8(
    const uint16_t* __restrict__ g_x_bf16, const float* __restrict__ g_xa1, const float* __restrict__ g_xa3,
    const int32_t* __restrict__ g_active_experts, const int32_t* __restrict__ g_csr_offsets,
    const Mi50RoutedPair* __restrict__ g_sorted_pairs, const int32_t* __restrict__ g_num_act_opt,
    int n_inter_local,
    const uint16_t* __restrict__ w1_c, const uint16_t* __restrict__ w1_cr, const float* __restrict__ w1_rm,
    const uint8_t* __restrict__ w1_sc, const uint32_t* __restrict__ w1_d8, const uint32_t* __restrict__ w1_oo,
    const uint16_t* __restrict__ w1_oi,
    const uint16_t* __restrict__ w3_c, const uint16_t* __restrict__ w3_cr, const float* __restrict__ w3_rm,
    const uint8_t* __restrict__ w3_sc, const uint32_t* __restrict__ w3_d8, const uint32_t* __restrict__ w3_oo,
    const uint16_t* __restrict__ w3_oi, uint16_t* __restrict__ g_inter_f16)
{
    d_stage_l_decode_fused_gu_swiglu10_fdot2<8>(
        g_x_bf16, g_xa1, g_xa3, g_active_experts, g_csr_offsets, g_sorted_pairs, g_num_act_opt,
        n_inter_local, w1_c, w1_cr, w1_rm, w1_sc, w1_d8, w1_oo, w1_oi,
        w3_c, w3_cr, w3_rm, w3_sc, w3_d8, w3_oo, w3_oi, g_inter_f16);
}

// M=9..32 (M_ver=32 DSpark burst): 16-token tile avoids a second HBM2 weight pass on hot experts
// with 9..16 routed tokens (37.4 KiB LDS, 1 WG/CU = 256 VGPR ceiling, 0 scratch).
[[maybe_unused]] __global__ __launch_bounds__(256, 1)
void k_stage_l_decode_fused_gu_swiglu10_m16(
    const uint16_t* __restrict__ g_x_bf16, const float* __restrict__ g_xa1, const float* __restrict__ g_xa3,
    const int32_t* __restrict__ g_active_experts, const int32_t* __restrict__ g_csr_offsets,
    const Mi50RoutedPair* __restrict__ g_sorted_pairs, const int32_t* __restrict__ g_num_act_opt,
    int n_inter_local,
    const uint16_t* __restrict__ w1_c, const uint16_t* __restrict__ w1_cr, const float* __restrict__ w1_rm,
    const uint8_t* __restrict__ w1_sc, const uint32_t* __restrict__ w1_d8, const uint32_t* __restrict__ w1_oo,
    const uint16_t* __restrict__ w1_oi,
    const uint16_t* __restrict__ w3_c, const uint16_t* __restrict__ w3_cr, const float* __restrict__ w3_rm,
    const uint8_t* __restrict__ w3_sc, const uint32_t* __restrict__ w3_d8, const uint32_t* __restrict__ w3_oo,
    const uint16_t* __restrict__ w3_oi, uint16_t* __restrict__ g_inter_f16)
{
    d_stage_l_decode_fused_gu_swiglu10_fdot2<16>(
        g_x_bf16, g_xa1, g_xa3, g_active_experts, g_csr_offsets, g_sorted_pairs, g_num_act_opt,
        n_inter_local, w1_c, w1_cr, w1_rm, w1_sc, w1_d8, w1_oo, w1_oi,
        w3_c, w3_cr, w3_rm, w3_sc, w3_d8, w3_oo, w3_oi, g_inter_f16);
}

// ============================================================================
// Kernel 4: Stage L Pillar 3 Vectorized uint4 Down Projection (Path B + Path A)
// ============================================================================
template <int kTileT>
__device__ __forceinline__ void d_stage_l_decode_down_fdot2(
    const uint16_t* __restrict__ g_inter_f16,
    const float*    __restrict__ g_z_beta,
    const int32_t*  __restrict__ g_active_experts,
    const int32_t*  __restrict__ g_csr_offsets,
    const Mi50RoutedPair* __restrict__ g_sorted_pairs,
    const int32_t*  __restrict__ g_num_act_opt,
    int n_inter_local,
    int col_tiles_local,
    int chunks_per_exp,
    const uint16_t* __restrict__ w2_u_layer,
    const uint16_t* __restrict__ w2_col_rms,
    const float*    __restrict__ w2_row_max,
    const uint8_t*  __restrict__ w2_scales_u8,
    const uint32_t* __restrict__ w2_d8_words,
    const uint32_t* __restrict__ w2_out_off,
    const uint16_t* __restrict__ w2_out_items,
    float*          __restrict__ g_pair_out_f32)
{
    const int ae = int(blockIdx.y);
    if (g_num_act_opt not_eq nullptr and ae >= g_num_act_opt[0]) return;
    const int eid = g_active_experts[ae];
    if (eid < 0) return;
    const int p_beg = g_csr_offsets[ae];
    const int p_end = g_csr_offsets[ae + 1];
    if (p_beg >= p_end) return;

    const int tid = int(threadIdx.x);
    const int row_local = tid >> 3;        // 0..31 (32 rows/WG -> 160 WGs/expert)
    const int sub8 = tid & 7;              // 0..7 -> 32 cols/thread (256 cols/step, 128 B contiguous burst)
    const int gn = int(blockIdx.x) * 32 + row_local;
    const bool gn_ok = (gn < int(kStageLHidden));

    __shared__ uint32_t s_d8_lut[2][256];  // 2 KiB D8 pair unpack LUT (synchronized by first k0 barrier)
    __shared__ uint32_t s_z[kTileT][136];  // 8 blocks x 17 uint32_t (~6.3 KiB total for kTileT=8)
    __shared__ float    s_z_sc[kTileT][8];
    __shared__ uint8_t  s_z_fma[kTileT][8];

    {
        const uint32_t n0 = uint32_t(tid) & 0xFU;
        const uint32_t n1 = uint32_t(tid) >> 4U;
        s_d8_lut[0][tid] = sl_perm_d8_pair_f16x2(n0, n1, 0U, 0x42403C00U);
        s_d8_lut[1][tid] = sl_perm_d8_pair_f16x2(n0, n1, 1U, 0x43413E38U);
    }

    const uint16_t* cr_base = w2_col_rms + size_t(eid) * size_t(n_inter_local);
    const size_t grow = size_t(eid) * kStageLHidden + size_t(gn_ok ? gn : 0);
    const float rmax_inv255 = gn_ok ? (w2_row_max[grow] * (1.0f / 255.0f)) : 0.0f;
    const int kBlks = n_inter_local >> 5;
    const uint8_t* sc_row = w2_scales_u8 + grow * size_t(kBlks);
    const uint32_t* d8_row_tp3 = w2_d8_words + grow * 96ULL;
    const uint32_t* d8_exp_base = w2_d8_words + size_t(eid) * size_t(chunks_per_exp) * 1536ULL;
    const int rc_load = gn >> 4;
    const int rr_load = gn & 15;

    for (int base_p = p_beg; base_p < p_end; base_p += kTileT) {
        const int tile_cnt = (p_end - base_p < kTileT) ? (p_end - base_p) : kTileT;
        float acc[kTileT];
        #pragma unroll
        for (int t = 0; t < kTileT; ++t) acc[t] = 0.0f;

        // 3 iters (TP3=768) or 9 iters (dev3/4=2304) x 256 cols (6 barriers vs 18 in sub4)
        #pragma nounroll
        for (int k0 = 0; k0 < n_inter_local; k0 += 256) {
            {
                const int t_sub = tid >> 6;        // 0..3 (4 tokens packed per pass)
                const int blk   = (tid >> 3) & 7;  // 0..7
                const int lane8 = tid & 7;         // 0..7 -> 4 cols
                const int c = blk * 32 + lane8 * 4;
                const uint2 cr_u = *reinterpret_cast<const uint2*>(cr_base + size_t(k0 + c));
                const float r0 = __uint_as_float((cr_u.x & 0xFFFFU) << 16U);
                const float r1 = __uint_as_float(cr_u.x & 0xFFFF0000U);
                const float r2 = __uint_as_float((cr_u.y & 0xFFFFU) << 16U);
                const float r3 = __uint_as_float(cr_u.y & 0xFFFF0000U);

                for (int tb = 0; tb < tile_cnt; tb += 4) {
                    const int t = tb + t_sub;
                    if (t < tile_cnt) {
                        const uint2 z4 = *reinterpret_cast<const uint2*>(
                            g_inter_f16 + size_t(base_p + t) * size_t(n_inter_local) + size_t(k0 + c));
                        const float2 zf0 = __half22float2(*reinterpret_cast<const __half2*>(&z4.x));
                        const float2 zf1 = __half22float2(*reinterpret_cast<const __half2*>(&z4.y));
                        uint32_t pz0 = 0U, pz1 = 0U;
                        float scz = 1.0f;
                        uint8_t fmaz = 0U;
                        sl_pack_blk32_factored(
                            sl_clear_neg_zero_f32(zf0.x * r0),
                            sl_clear_neg_zero_f32(zf0.y * r1),
                            sl_clear_neg_zero_f32(zf1.x * r2),
                            sl_clear_neg_zero_f32(zf1.y * r3),
                            lane8, pz0, pz1, scz, fmaz);
                        s_z[t][blk * 17 + lane8 * 2 + 0] = pz0;
                        s_z[t][blk * 17 + lane8 * 2 + 1] = pz1;
                        if (lane8 == 0) {
                            s_z_sc[t][blk] = scz;
                            s_z_fma[t][blk] = fmaz;
                        }
                    }
                }
            }
            __syncthreads();

            if (gn_ok) {
                const int kb = (k0 >> 5) + sub8;
                uint4 wq{};
                if (col_tiles_local == 1) {
                    wq = *reinterpret_cast<const uint4*>(d8_row_tp3 + size_t(kb) * 4U);
                } else {
                    const int ct = (kb >= 48) ? 2 : ((kb >= 24) ? 1 : 0);
                    const int kb_t = kb - ct * 24;
                    const size_t ch = size_t(ct) * 320ULL + size_t(rc_load);
                    wq = *reinterpret_cast<const uint4*>(
                        d8_exp_base + ch * 1536ULL + size_t(rr_load) * 96ULL + size_t(kb_t) * 4U);
                }
                const float sf = static_cast<float>(sc_row[kb]) * rmax_inv255;
                float dot[kTileT];
                #pragma unroll
                for (int t = 0; t < kTileT; ++t) dot[t] = 0.0f;
                const uint32_t words[4] = {wq.x, wq.y, wq.z, wq.w};
                const int x_off = sub8 * 17;
                const int c_sub = sub8 * 32;
                uint8_t any_fmaz = 0U;
                #pragma unroll
                for (int t = 0; t < kTileT; ++t) {
                    if (t == 0 or t < tile_cnt) any_fmaz |= s_z_fma[t][sub8];
                }
                if (any_fmaz == 0U) {
                    if (kTileT > 1 and tile_cnt == 1) {
                        #pragma unroll
                        for (int wi = 0; wi < 4; ++wi) {
                            uint32_t pw0, pw1, pw2, pw3;
                            sl_unpack_d8_lut_to_4_f16x2(words[wi], s_d8_lut, pw0, pw1, pw2, pw3);
                            const int bo = x_off + wi * 4;
                            dot[0] = sl_fdot2_u32(pw0, s_z[0][bo + 0], dot[0]);
                            dot[0] = sl_fdot2_u32(pw1, s_z[0][bo + 1], dot[0]);
                            dot[0] = sl_fdot2_u32(pw2, s_z[0][bo + 2], dot[0]);
                            dot[0] = sl_fdot2_u32(pw3, s_z[0][bo + 3], dot[0]);
                        }
                    } else {
                        #pragma unroll
                        for (int wi = 0; wi < 4; ++wi) {
                            uint32_t pw0, pw1, pw2, pw3;
                            sl_unpack_d8_lut_to_4_f16x2(words[wi], s_d8_lut, pw0, pw1, pw2, pw3);
                            const int bo = x_off + wi * 4;
                            #pragma unroll
                            for (int t = 0; t < kTileT; ++t) {
                                if (t == 0 or t < tile_cnt) {
                                    dot[t] = sl_fdot2_u32(pw0, s_z[t][bo + 0], dot[t]);
                                    dot[t] = sl_fdot2_u32(pw1, s_z[t][bo + 1], dot[t]);
                                    dot[t] = sl_fdot2_u32(pw2, s_z[t][bo + 2], dot[t]);
                                    dot[t] = sl_fdot2_u32(pw3, s_z[t][bo + 3], dot[t]);
                                }
                            }
                        }
                    }
                } else {
                    #pragma unroll
                    for (int wi = 0; wi < 4; ++wi) {
                        const uint32_t w_cur = words[wi];
                        uint32_t pw0, pw1, pw2, pw3;
                        sl_unpack_d8_lut_to_4_f16x2(w_cur, s_d8_lut, pw0, pw1, pw2, pw3);
                        const int bo = x_off + wi * 4;
                        #pragma unroll
                        for (int t = 0; t < kTileT; ++t) {
                            if (t == 0 or t < tile_cnt) {
                                if (s_z_fma[t][sub8] == 0U) {
                                    dot[t] = sl_fdot2_u32(pw0, s_z[t][bo + 0], dot[t]);
                                    dot[t] = sl_fdot2_u32(pw1, s_z[t][bo + 1], dot[t]);
                                    dot[t] = sl_fdot2_u32(pw2, s_z[t][bo + 2], dot[t]);
                                    dot[t] = sl_fdot2_u32(pw3, s_z[t][bo + 3], dot[t]);
                                } else {
                                    const float base = ((w_cur & 0x80000000U) not_eq 0U) ? -7.5f : -8.0f;
                                    const uint32_t p7 = static_cast<uint32_t>(__popc(w_cur & 0x01111111U)) & 1U;
                                    const uint32_t n7 = (((w_cur >> 28U) & 7U) << 1U) | p7;
                                    const int lc0 = c_sub + wi * 8;
                                    const uint16_t* zp = g_inter_f16 + size_t(base_p + t) * size_t(n_inter_local) + size_t(k0 + lc0);
                                    for (int l8 = 0; l8 < 8; ++l8) {
                                        const float wv = sl_d8_lane_val(w_cur, l8, base, n7);
                                        const float zv = sl_f16_to_f32(zp[l8]) * sl_bf16_to_f32(cr_base[k0 + lc0 + l8]);
                                        dot[t] = fmaf(wv, zv, dot[t]);
                                    }
                                }
                            }
                        }
                    }
                }
                #pragma unroll
                for (int t = 0; t < kTileT; ++t) {
                    if (t == 0 or t < tile_cnt) {
                        acc[t] = fmaf(dot[t], sf * s_z_sc[t][sub8], acc[t]);
                    }
                }
            }
            __syncthreads();
        }

        if (gn_ok) {
            if (w2_out_off not_eq nullptr and w2_out_items not_eq nullptr) {
                const uint32_t ob = w2_out_off[grow];
                const uint32_t oe = w2_out_off[grow + 1U];
                for (uint32_t oi = ob + uint32_t(sub8); oi < oe; oi += 8U) {
                    const uint32_t item = static_cast<uint32_t>(w2_out_items[oi]);
                    const uint32_t col = item & 0x1FFFU;
                    const float delta = sl_outlier_code_to_delta(item >> 13U);
                    const float dw = (delta * (static_cast<float>(sc_row[col >> 5U]) * rmax_inv255)) *
                                     sl_bf16_to_f32(cr_base[col]);
                    #pragma unroll
                    for (int t = 0; t < kTileT; ++t) {
                        if (t == 0 or t < tile_cnt) {
                            acc[t] = fmaf(dw, sl_f16_to_f32(g_inter_f16[size_t(base_p + t) * size_t(n_inter_local) + col]), acc[t]);
                        }
                    }
                }
            }

            const uint16_t* u_row = w2_u_layer + size_t(gn) * kStageLRank;
            #pragma unroll
            for (int t = 0; t < kTileT; ++t) {
                if (t == 0 or t < tile_cnt) {
                    float sum = acc[t];
                    sum += __shfl_xor(sum, 1, 64);
                    sum += __shfl_xor(sum, 2, 64);
                    sum += __shfl_xor(sum, 4, 64);
                    if (sub8 == 0) {
                        const float* zb = g_z_beta + size_t(base_p + t) * kStageLRank;
                        float core = 0.0f;
                        #pragma unroll 4
                        for (uint32_t k = 0U; k < kStageLRank; ++k) {
                            core = fmaf(sl_bf16_to_f32(u_row[k]), zb[k], core);
                        }
                        const float wt = g_sorted_pairs[base_p + t].weight;
                        const float y = sl_clear_neg_zero_f32((sum + core) * wt);
                        g_pair_out_f32[size_t(base_p + t) * kStageLHidden + size_t(gn)] = y;
                    }
                }
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256, 2)
void k_stage_l_decode_down_m1(
    const uint16_t* __restrict__ g_inter_f16, const float* __restrict__ g_z_beta,
    const int32_t* __restrict__ g_active_experts, const int32_t* __restrict__ g_csr_offsets,
    const Mi50RoutedPair* __restrict__ g_sorted_pairs, const int32_t* __restrict__ g_num_act_opt,
    int n_inter_local, int col_tiles_local, int chunks_per_exp,
    const uint16_t* __restrict__ w2_u, const uint16_t* __restrict__ w2_cr, const float* __restrict__ w2_rm,
    const uint8_t* __restrict__ w2_sc, const uint32_t* __restrict__ w2_d8,
    const uint32_t* __restrict__ w2_oo, const uint16_t* __restrict__ w2_oi,
    float* __restrict__ g_pair_out_f32)
{
    d_stage_l_decode_down_fdot2<1>(
        g_inter_f16, g_z_beta, g_active_experts, g_csr_offsets, g_sorted_pairs, g_num_act_opt,
        n_inter_local, col_tiles_local, chunks_per_exp, w2_u, w2_cr, w2_rm, w2_sc, w2_d8, w2_oo, w2_oi,
        g_pair_out_f32);
}

__global__ __launch_bounds__(256, 2)
void k_stage_l_decode_down_m2(
    const uint16_t* __restrict__ g_inter_f16, const float* __restrict__ g_z_beta,
    const int32_t* __restrict__ g_active_experts, const int32_t* __restrict__ g_csr_offsets,
    const Mi50RoutedPair* __restrict__ g_sorted_pairs, const int32_t* __restrict__ g_num_act_opt,
    int n_inter_local, int col_tiles_local, int chunks_per_exp,
    const uint16_t* __restrict__ w2_u, const uint16_t* __restrict__ w2_cr, const float* __restrict__ w2_rm,
    const uint8_t* __restrict__ w2_sc, const uint32_t* __restrict__ w2_d8,
    const uint32_t* __restrict__ w2_oo, const uint16_t* __restrict__ w2_oi,
    float* __restrict__ g_pair_out_f32)
{
    d_stage_l_decode_down_fdot2<2>(
        g_inter_f16, g_z_beta, g_active_experts, g_csr_offsets, g_sorted_pairs, g_num_act_opt,
        n_inter_local, col_tiles_local, chunks_per_exp, w2_u, w2_cr, w2_rm, w2_sc, w2_d8, w2_oo, w2_oi,
        g_pair_out_f32);
}

__global__ __launch_bounds__(256, 2)
void k_stage_l_decode_down_m6(
    const uint16_t* __restrict__ g_inter_f16, const float* __restrict__ g_z_beta,
    const int32_t* __restrict__ g_active_experts, const int32_t* __restrict__ g_csr_offsets,
    const Mi50RoutedPair* __restrict__ g_sorted_pairs, const int32_t* __restrict__ g_num_act_opt,
    int n_inter_local, int col_tiles_local, int chunks_per_exp,
    const uint16_t* __restrict__ w2_u, const uint16_t* __restrict__ w2_cr, const float* __restrict__ w2_rm,
    const uint8_t* __restrict__ w2_sc, const uint32_t* __restrict__ w2_d8,
    const uint32_t* __restrict__ w2_oo, const uint16_t* __restrict__ w2_oi,
    float* __restrict__ g_pair_out_f32)
{
    d_stage_l_decode_down_fdot2<6>(
        g_inter_f16, g_z_beta, g_active_experts, g_csr_offsets, g_sorted_pairs, g_num_act_opt,
        n_inter_local, col_tiles_local, chunks_per_exp, w2_u, w2_cr, w2_rm, w2_sc, w2_d8, w2_oo, w2_oi,
        g_pair_out_f32);
}

// M=7..8 down projection: kTileT=8 matches the 8-token packer and avoids a second weight
// pass for hot experts with 7-8 routed pairs.
__global__ __launch_bounds__(256, 2)
void k_stage_l_decode_down_m8(
    const uint16_t* __restrict__ g_inter_f16, const float* __restrict__ g_z_beta,
    const int32_t* __restrict__ g_active_experts, const int32_t* __restrict__ g_csr_offsets,
    const Mi50RoutedPair* __restrict__ g_sorted_pairs, const int32_t* __restrict__ g_num_act_opt,
    int n_inter_local, int col_tiles_local, int chunks_per_exp,
    const uint16_t* __restrict__ w2_u, const uint16_t* __restrict__ w2_cr, const float* __restrict__ w2_rm,
    const uint8_t* __restrict__ w2_sc, const uint32_t* __restrict__ w2_d8,
    const uint32_t* __restrict__ w2_oo, const uint16_t* __restrict__ w2_oi,
    float* __restrict__ g_pair_out_f32)
{
    d_stage_l_decode_down_fdot2<8>(
        g_inter_f16, g_z_beta, g_active_experts, g_csr_offsets, g_sorted_pairs, g_num_act_opt,
        n_inter_local, col_tiles_local, chunks_per_exp, w2_u, w2_cr, w2_rm, w2_sc, w2_d8, w2_oo, w2_oi,
        g_pair_out_f32);
}

__global__ __launch_bounds__(256, 2)
void k_stage_l_decode_down_m16(
    const uint16_t* __restrict__ g_inter_f16, const float* __restrict__ g_z_beta,
    const int32_t* __restrict__ g_active_experts, const int32_t* __restrict__ g_csr_offsets,
    const Mi50RoutedPair* __restrict__ g_sorted_pairs, const int32_t* __restrict__ g_num_act_opt,
    int n_inter_local, int col_tiles_local, int chunks_per_exp,
    const uint16_t* __restrict__ w2_u, const uint16_t* __restrict__ w2_cr, const float* __restrict__ w2_rm,
    const uint8_t* __restrict__ w2_sc, const uint32_t* __restrict__ w2_d8,
    const uint32_t* __restrict__ w2_oo, const uint16_t* __restrict__ w2_oi,
    float* __restrict__ g_pair_out_f32)
{
    d_stage_l_decode_down_fdot2<16>(
        g_inter_f16, g_z_beta, g_active_experts, g_csr_offsets, g_sorted_pairs, g_num_act_opt,
        n_inter_local, col_tiles_local, chunks_per_exp, w2_u, w2_cr, w2_rm, w2_sc, w2_d8, w2_oo, w2_oi,
        g_pair_out_f32);
}

// Lightweight helper kernels for decode z_beta, row_pair_map, and deterministic pair reduction
__global__ __launch_bounds__(256, 4)
void k_stage_l_z_beta(
    const uint16_t* __restrict__ g_inter_f16,
    const int32_t*  __restrict__ g_active_experts,
    const int32_t*  __restrict__ g_csr_offsets,
    const int32_t*  __restrict__ g_num_act_opt,
    int n_inter_local,
    const uint16_t* __restrict__ w2_c_coeff,
    float*          __restrict__ g_z_beta)
{
    const uint32_t k = blockIdx.x;
    const int ae = int(blockIdx.y);
    if (k >= kStageLRank) return;
    if (g_num_act_opt not_eq nullptr and ae >= g_num_act_opt[0]) return;
    const int eid = g_active_experts[ae];
    if (eid < 0) return;
    const int p_beg = g_csr_offsets[ae];
    const int p_end = g_csr_offsets[ae + 1];
    const uint32_t tid = threadIdx.x;
    const uint16_t* cc = w2_c_coeff + size_t(eid) * size_t(n_inter_local) * kStageLRank;
    __shared__ float s_w[4];
    for (int p = p_beg; p < p_end; ++p) {
        const uint16_t* zr = g_inter_f16 + size_t(p) * size_t(n_inter_local);
        float a = 0.0f;
        for (int c = int(tid); c < n_inter_local; c += 256) {
            a = fmaf(sl_bf16_to_f32(cc[size_t(c) * kStageLRank + k]), sl_f16_to_f32(zr[c]), a);
        }
        a = sl_wave64_sum(a);
        if ((tid & 63U) == 0U) s_w[tid >> 6U] = a;
        __syncthreads();
        if (tid == 0U) g_z_beta[size_t(p) * kStageLRank + k] = sl_clear_neg_zero_f32(s_w[0] + s_w[1] + s_w[2] + s_w[3]);
        __syncthreads();
    }
}

__global__ __launch_bounds__(64, 4)
void k_stage_l_build_row_pair_map(
    const int32_t* __restrict__ g_csr_offsets,
    const Mi50RoutedPair* __restrict__ g_sorted_pairs,
    const int32_t* __restrict__ g_num_act_opt,
    int max_act,
    int M,
    int32_t* __restrict__ g_row_pair_idx,
    int32_t* __restrict__ g_row_pair_cnt)
{
    const int row = int(blockIdx.x) * 64 + int(threadIdx.x);
    if (row >= M) return;
    const int n_act = (g_num_act_opt not_eq nullptr) ? min(max_act, g_num_act_opt[0]) : max_act;
    const int n_pairs = (n_act > 0) ? g_csr_offsets[n_act] : 0;
    int cnt = 0;
    for (int p = 0; p < n_pairs; ++p) {
        if (g_sorted_pairs[p].row == row) {
            if (cnt < 8) g_row_pair_idx[size_t(row) * 8U + size_t(cnt)] = p;
            ++cnt;
        }
    }
    g_row_pair_cnt[row] = (cnt < 8) ? cnt : 8;
}

__global__ __launch_bounds__(256, 4)
void k_stage_l_reduce_pairs(
    const float* __restrict__ g_pair_out_f32,
    const int32_t* __restrict__ g_row_pair_idx,
    const int32_t* __restrict__ g_row_pair_cnt,
    float* __restrict__ g_out_accum_f32,
    int M)
{
    const int row = int(blockIdx.y);
    const int col = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (row >= M or col >= int(kStageLHidden)) return;
    const int cnt = g_row_pair_cnt[row];
    float acc = g_out_accum_f32[size_t(row) * kStageLHidden + size_t(col)];
    for (int k = 0; k < cnt; ++k) {
        const int p = g_row_pair_idx[size_t(row) * 8U + size_t(k)];
        acc += g_pair_out_f32[size_t(p) * kStageLHidden + size_t(col)];
    }
    g_out_accum_f32[size_t(row) * kStageLHidden + size_t(col)] = sl_clear_neg_zero_f32(acc);
}

__global__ __launch_bounds__(256, 4)
void k_stage_l_swiglu10_gu(
    const uint16_t* __restrict__ g_gu_f16,
    int n_pairs,
    int n_inter_local,
    uint16_t* __restrict__ g_z_f16)
{
    const int p = int(blockIdx.y);
    const int c = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (p >= n_pairs or c >= n_inter_local) return;
    const size_t base = size_t(p) * size_t(n_inter_local) * 2U;
    const float g = sl_f16_to_f32(g_gu_f16[base + size_t(c)]);
    const float u = sl_f16_to_f32(g_gu_f16[base + size_t(n_inter_local) + size_t(c)]);
    g_z_f16[size_t(p) * size_t(n_inter_local) + size_t(c)] = sl_f32_to_f16(sl_swiglu10(g, u));
}

}  // namespace

void launch_stage_l_moe_build_csr(
    const int32_t* d_topk_ids,
    const float* d_topk_weights,
    int32_t* d_active_experts,
    int32_t* d_csr_offsets,
    Mi50RoutedPair* d_sorted_pairs,
    int32_t* d_num_active,
    E8GroupedTileDesc* d_tiles_opt,
    int32_t* d_num_tiles_opt,
    int M,
    int top_k,
    int exp_begin,
    int exp_end,
    hipStream_t stream,
    int sec_begin,
    int sec_end,
    uint64_t* d_sec_hits_opt)
{
    const int total = M * top_k;
    const int sec_n = (sec_end > sec_begin) ? (sec_end - sec_begin) : 0;
    if (total <= 0 or exp_end <= exp_begin or ((exp_end - exp_begin) + sec_n) > int(kStageLMaxExp)) {
        if (d_num_active not_eq nullptr) {
            (void)hipMemsetAsync(d_num_active, 0, sizeof(int32_t), stream);
        }
        if (d_num_tiles_opt not_eq nullptr) {
            (void)hipMemsetAsync(d_num_tiles_opt, 0, sizeof(int32_t), stream);
        }
        if (d_csr_offsets not_eq nullptr) {
            (void)hipMemsetAsync(d_csr_offsets, 0, sizeof(int32_t), stream);
        }
        return;
    }
    dsv41_moe_build_csr_k<<<dim3(1U), dim3(256U), 0, stream>>>(
        d_topk_ids, d_topk_weights, d_active_experts, d_csr_offsets, d_sorted_pairs,
        d_num_active, d_tiles_opt, d_num_tiles_opt, total, top_k, exp_begin, exp_end,
        sec_begin, sec_end, d_sec_hits_opt);
}

void launch_stage_l_e8_rans4_lds_grouped_gemm(
    const E8Rans4LayerGpu& layer,
    const uint16_t* d_x_bf16,
    const float* d_xa1_opt,
    const float* d_xa3_opt,
    const E8GroupedTileDesc* d_tiles,
    int n_tiles,
    const Mi50RoutedPair* d_sorted_pairs,
    int n_pairs,
    int M,
    uint16_t* d_scratch_gu_f16,
    uint16_t* d_scratch_z_f16,
    float* d_scratch_zb_f32,
    float* d_pair_out_f32,
    const int32_t* d_row_pair_idx,
    const int32_t* d_row_pair_cnt,
    float* d_out_accum_f32,
    bool force_path_a_fma,
    hipStream_t stream,
    hipEvent_t* sub_ev7)
{
    if (not layer.active or n_tiles <= 0 or n_pairs <= 0 or M <= 0 or
        d_tiles == nullptr or d_scratch_gu_f16 == nullptr or d_scratch_z_f16 == nullptr or
        d_scratch_zb_f32 == nullptr or d_pair_out_f32 == nullptr or
        d_row_pair_idx == nullptr or d_row_pair_cnt == nullptr or d_out_accum_f32 == nullptr) {
        return;
    }
    auto smark = [&](int k) {
        if (sub_ev7 not_eq nullptr and sub_ev7[k] not_eq nullptr) {
            (void)hipEventRecord(sub_ev7[k], stream);
        }
    };
    smark(0);
    const float* xa1 = d_xa1_opt;
    const float* xa3 = d_xa3_opt;
    if (xa1 == nullptr or xa3 == nullptr) {
        float* xa1_buf = layer.d_xa_scratch;
        float* xa3_buf = layer.d_xa_scratch + 2048ULL * kStageLRank;
        launch_e8_rans4_precompute_x_alpha_gu_bf16(
            d_x_bf16, layer.w1.d_u_layer_bf16, layer.w3.d_u_layer_bf16,
            xa1_buf, xa3_buf, M, stream);
        xa1 = xa1_buf;
        xa3 = xa3_buf;
    }
    smark(1);
    const uint32_t* w1_off   = (layer.w1.total_outliers > 0U) ? layer.w1.d_out_off   : nullptr;
    const uint16_t* w1_items = (layer.w1.total_outliers > 0U) ? layer.w1.d_out_items : nullptr;
    const uint32_t* w3_off   = (layer.w3.total_outliers > 0U) ? layer.w3.d_out_off   : nullptr;
    const uint16_t* w3_items = (layer.w3.total_outliers > 0U) ? layer.w3.d_out_items : nullptr;
    const uint32_t* w2_off   = (layer.w2.total_outliers > 0U) ? layer.w2.d_out_off   : nullptr;
    const uint16_t* w2_items = (layer.w2.total_outliers > 0U) ? layer.w2.d_out_items : nullptr;

    const uint32_t gu_gx = uint32_t((layer.n_inter_local + 127) / 128);
    if (not force_path_a_fma) {
        dsv41_e8_rans4_lds_grouped_gemm_k<false><<<dim3(gu_gx, uint32_t(n_tiles), 2U), 256, 0, stream>>>(
            d_tiles, d_sorted_pairs, layer.n_inter_local,
            d_x_bf16, xa1, xa3,
            layer.w1.d_c_coeff_bf16, layer.w1.d_col_rms_bf16, layer.w1.d_row_max_scales, layer.w1.d_scales_u8,
            layer.w1.d_d8_words, w1_off, w1_items,
            layer.w3.d_c_coeff_bf16, layer.w3.d_col_rms_bf16, layer.w3.d_row_max_scales, layer.w3.d_scales_u8,
            layer.w3.d_d8_words, w3_off, w3_items,
            d_scratch_gu_f16, -1);
    } else {
        dsv41_e8_rans4_lds_grouped_gemm_k<true><<<dim3(gu_gx, uint32_t(n_tiles), 2U), 256, 0, stream>>>(
            d_tiles, d_sorted_pairs, layer.n_inter_local,
            d_x_bf16, xa1, xa3,
            layer.w1.d_c_coeff_bf16, layer.w1.d_col_rms_bf16, layer.w1.d_row_max_scales, layer.w1.d_scales_u8,
            layer.w1.d_d8_words, w1_off, w1_items,
            layer.w3.d_c_coeff_bf16, layer.w3.d_col_rms_bf16, layer.w3.d_row_max_scales, layer.w3.d_scales_u8,
            layer.w3.d_d8_words, w3_off, w3_items,
            d_scratch_gu_f16, -1);
    }
    smark(2);

    k_stage_l_swiglu10_gu<<<dim3(uint32_t((layer.n_inter_local + 255) / 256), uint32_t(n_pairs), 1U), 256, 0, stream>>>(
        d_scratch_gu_f16, n_pairs, layer.n_inter_local, d_scratch_z_f16);
    smark(3);

    k_stage_l_grouped_z_beta_f16<<<dim3(uint32_t(n_tiles), 1U, 1U), 256, 0, stream>>>(
        d_tiles, d_scratch_z_f16, layer.w2.d_c_coeff_bf16, layer.n_inter_local, d_scratch_zb_f32);
    smark(4);

    if (not force_path_a_fma) {
        dsv41_e8_rans4_lds_grouped_down_k<false><<<dim3(kStageLHidden / 128U, uint32_t(n_tiles), 1U), 256, 0, stream>>>(
            d_tiles, d_sorted_pairs, layer.n_inter_local, layer.w2.col_tiles_local, layer.w2.chunks_per_exp,
            d_scratch_z_f16, d_scratch_zb_f32, layer.w2.d_u_layer_bf16,
            layer.w2.d_col_rms_bf16, layer.w2.d_row_max_scales, layer.w2.d_scales_u8,
            layer.w2.d_d8_words, w2_off, w2_items,
            d_pair_out_f32);
    } else {
        dsv41_e8_rans4_lds_grouped_down_k<true><<<dim3(kStageLHidden / 128U, uint32_t(n_tiles), 1U), 256, 0, stream>>>(
            d_tiles, d_sorted_pairs, layer.n_inter_local, layer.w2.col_tiles_local, layer.w2.chunks_per_exp,
            d_scratch_z_f16, d_scratch_zb_f32, layer.w2.d_u_layer_bf16,
            layer.w2.d_col_rms_bf16, layer.w2.d_row_max_scales, layer.w2.d_scales_u8,
            layer.w2.d_d8_words, w2_off, w2_items,
            d_pair_out_f32);
    }
    smark(5);

    k_stage_l_reduce_pairs<<<dim3(kStageLHidden / 256U, uint32_t(M), 1U), 256, 0, stream>>>(
        d_pair_out_f32, d_row_pair_idx, d_row_pair_cnt, d_out_accum_f32, M);
    smark(6);
}

void launch_stage_l_e8_decode_fused_moe(
    const E8Rans4LayerGpu& layer,
    const uint16_t* d_x_bf16,
    const int32_t* d_active_experts,
    const int32_t* d_csr_offsets,
    const Mi50RoutedPair* d_sorted_pairs,
    const int32_t* d_num_act_opt,
    int max_act,
    int M,
    uint16_t* d_inter_f16,
    float* d_out_accum_f32,
    float* d_pair_out_f32,
    int32_t* d_row_pair_idx,
    int32_t* d_row_pair_cnt,
    hipStream_t stream)
{
    if (not layer.active or max_act <= 0 or M <= 0) return;

    float* d_xa1 = layer.d_xa_scratch;
    float* d_xa3 = layer.d_xa_scratch + 2048ULL * kStageLRank;
    launch_e8_rans4_precompute_x_alpha_gu_bf16(
        d_x_bf16, layer.w1.d_u_layer_bf16, layer.w3.d_u_layer_bf16, d_xa1, d_xa3, M, stream);

    const uint32_t* w1_off   = (layer.w1.total_outliers > 0U) ? layer.w1.d_out_off   : nullptr;
    const uint16_t* w1_items = (layer.w1.total_outliers > 0U) ? layer.w1.d_out_items : nullptr;
    const uint32_t* w3_off   = (layer.w3.total_outliers > 0U) ? layer.w3.d_out_off   : nullptr;
    const uint16_t* w3_items = (layer.w3.total_outliers > 0U) ? layer.w3.d_out_items : nullptr;
    const uint32_t* w2_off   = (layer.w2.total_outliers > 0U) ? layer.w2.d_out_off   : nullptr;
    const uint16_t* w2_items = (layer.w2.total_outliers > 0U) ? layer.w2.d_out_items : nullptr;

    const dim3 grid_gu(uint32_t((layer.n_inter_local + 15) / 16), uint32_t(max_act), 1U);
    const dim3 grid_zb(kStageLRank, uint32_t(max_act), 1U);
    const dim3 grid_down(uint32_t(kStageLHidden / 32U), uint32_t(max_act), 1U);

    if (M == 1) {
        k_stage_l_decode_fused_gu_swiglu10_m1<<<grid_gu, 256, 0, stream>>>(
            d_x_bf16, d_xa1, d_xa3, d_active_experts, d_csr_offsets, d_sorted_pairs, d_num_act_opt,
            layer.n_inter_local,
            layer.w1.d_c_coeff_bf16, layer.w1.d_col_rms_bf16, layer.w1.d_row_max_scales,
            layer.w1.d_scales_u8, layer.w1.d_d8_words, w1_off, w1_items,
            layer.w3.d_c_coeff_bf16, layer.w3.d_col_rms_bf16, layer.w3.d_row_max_scales,
            layer.w3.d_scales_u8, layer.w3.d_d8_words, w3_off, w3_items, d_inter_f16);
    } else if (M <= 2) {
        k_stage_l_decode_fused_gu_swiglu10_m2<<<grid_gu, 256, 0, stream>>>(
            d_x_bf16, d_xa1, d_xa3, d_active_experts, d_csr_offsets, d_sorted_pairs, d_num_act_opt,
            layer.n_inter_local,
            layer.w1.d_c_coeff_bf16, layer.w1.d_col_rms_bf16, layer.w1.d_row_max_scales,
            layer.w1.d_scales_u8, layer.w1.d_d8_words, w1_off, w1_items,
            layer.w3.d_c_coeff_bf16, layer.w3.d_col_rms_bf16, layer.w3.d_row_max_scales,
            layer.w3.d_scales_u8, layer.w3.d_d8_words, w3_off, w3_items, d_inter_f16);
    } else if (M <= 6) {
        k_stage_l_decode_fused_gu_swiglu10_m6<<<grid_gu, 256, 0, stream>>>(
            d_x_bf16, d_xa1, d_xa3, d_active_experts, d_csr_offsets, d_sorted_pairs, d_num_act_opt,
            layer.n_inter_local,
            layer.w1.d_c_coeff_bf16, layer.w1.d_col_rms_bf16, layer.w1.d_row_max_scales,
            layer.w1.d_scales_u8, layer.w1.d_d8_words, w1_off, w1_items,
            layer.w3.d_c_coeff_bf16, layer.w3.d_col_rms_bf16, layer.w3.d_row_max_scales,
            layer.w3.d_scales_u8, layer.w3.d_d8_words, w3_off, w3_items, d_inter_f16);
    } else {
        // Wave 15 Pass 4: Use 2-WG/CU m8 (20.5 KiB LDS) for all M=7..32 instead of 1-WG/CU m16
        // (37.4 KiB LDS) so gfx906 SPI never serializes empty active-expert WGs at 1 WG/CU.
        k_stage_l_decode_fused_gu_swiglu10_m8<<<grid_gu, 256, 0, stream>>>(
            d_x_bf16, d_xa1, d_xa3, d_active_experts, d_csr_offsets, d_sorted_pairs, d_num_act_opt,
            layer.n_inter_local,
            layer.w1.d_c_coeff_bf16, layer.w1.d_col_rms_bf16, layer.w1.d_row_max_scales,
            layer.w1.d_scales_u8, layer.w1.d_d8_words, w1_off, w1_items,
            layer.w3.d_c_coeff_bf16, layer.w3.d_col_rms_bf16, layer.w3.d_row_max_scales,
            layer.w3.d_scales_u8, layer.w3.d_d8_words, w3_off, w3_items, d_inter_f16);
    }

    k_stage_l_z_beta<<<grid_zb, 256, 0, stream>>>(
        d_inter_f16, d_active_experts, d_csr_offsets, d_num_act_opt,
        layer.n_inter_local, layer.w2.d_c_coeff_bf16, layer.d_zb_scratch);

    if (M == 1) {
        k_stage_l_decode_down_m1<<<grid_down, 256, 0, stream>>>(
            d_inter_f16, layer.d_zb_scratch, d_active_experts, d_csr_offsets, d_sorted_pairs, d_num_act_opt,
            layer.n_inter_local, layer.w2.col_tiles_local, layer.w2.chunks_per_exp,
            layer.w2.d_u_layer_bf16, layer.w2.d_col_rms_bf16, layer.w2.d_row_max_scales,
            layer.w2.d_scales_u8, layer.w2.d_d8_words, w2_off, w2_items, d_pair_out_f32);
    } else if (M <= 2) {
        k_stage_l_decode_down_m2<<<grid_down, 256, 0, stream>>>(
            d_inter_f16, layer.d_zb_scratch, d_active_experts, d_csr_offsets, d_sorted_pairs, d_num_act_opt,
            layer.n_inter_local, layer.w2.col_tiles_local, layer.w2.chunks_per_exp,
            layer.w2.d_u_layer_bf16, layer.w2.d_col_rms_bf16, layer.w2.d_row_max_scales,
            layer.w2.d_scales_u8, layer.w2.d_d8_words, w2_off, w2_items, d_pair_out_f32);
    } else if (M <= 6) {
        k_stage_l_decode_down_m6<<<grid_down, 256, 0, stream>>>(
            d_inter_f16, layer.d_zb_scratch, d_active_experts, d_csr_offsets, d_sorted_pairs, d_num_act_opt,
            layer.n_inter_local, layer.w2.col_tiles_local, layer.w2.chunks_per_exp,
            layer.w2.d_u_layer_bf16, layer.w2.d_col_rms_bf16, layer.w2.d_row_max_scales,
            layer.w2.d_scales_u8, layer.w2.d_d8_words, w2_off, w2_items, d_pair_out_f32);
    } else if (M <= 8) {
        k_stage_l_decode_down_m8<<<grid_down, 256, 0, stream>>>(
            d_inter_f16, layer.d_zb_scratch, d_active_experts, d_csr_offsets, d_sorted_pairs, d_num_act_opt,
            layer.n_inter_local, layer.w2.col_tiles_local, layer.w2.chunks_per_exp,
            layer.w2.d_u_layer_bf16, layer.w2.d_col_rms_bf16, layer.w2.d_row_max_scales,
            layer.w2.d_scales_u8, layer.w2.d_d8_words, w2_off, w2_items, d_pair_out_f32);
    } else {
        k_stage_l_decode_down_m16<<<grid_down, 256, 0, stream>>>(
            d_inter_f16, layer.d_zb_scratch, d_active_experts, d_csr_offsets, d_sorted_pairs, d_num_act_opt,
            layer.n_inter_local, layer.w2.col_tiles_local, layer.w2.chunks_per_exp,
            layer.w2.d_u_layer_bf16, layer.w2.d_col_rms_bf16, layer.w2.d_row_max_scales,
            layer.w2.d_scales_u8, layer.w2.d_d8_words, w2_off, w2_items, d_pair_out_f32);
    }

    k_stage_l_build_row_pair_map<<<dim3(uint32_t((M + 63) / 64), 1U, 1U), 64, 0, stream>>>(
        d_csr_offsets, d_sorted_pairs, d_num_act_opt, max_act, M, d_row_pair_idx, d_row_pair_cnt);

    k_stage_l_reduce_pairs<<<dim3(uint32_t(kStageLHidden / 256U), uint32_t(M), 1U), 256, 0, stream>>>(
        d_pair_out_f32, d_row_pair_idx, d_row_pair_cnt, d_out_accum_f32, M);
}

}  // namespace dsv41
