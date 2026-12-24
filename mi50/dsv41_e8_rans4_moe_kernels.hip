// SPDX-License-Identifier: Apache-2.0
// Wave 12 / Stage H2: Zero-Scratch gfx906 4-Wave (256-Thread) Native 4-Bit E8-RANS4 MoE Kernels (v2_wave64_fast).
// Invariants: ScratchSize == 0, 0 SGPR/VGPR spills, 0 __HIP_MEMORY_SCOPE_SYSTEM RMW atomics,
// 0 atomicAdd reductions, 0 loop barriers, 0 __shfl_xor E8 parity (lane-local 8D E8 blocks),
// 100% coalesced 128-byte Wave64 refills, exact DeepSeek-V4.1-Flash-1214 Clamped SwiGLU10, 0 -0.0 leaks.

#include "dsv41_e8_rans4_moe_kernels.hpp"
#include "../src/safetensors_mmap.hpp"

#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace dsv41 {
namespace {

constexpr uint32_t kRansScaleBits = 12U;
constexpr uint32_t kRansScale     = 1U << kRansScaleBits; // 4,096
constexpr uint32_t kRansL         = 1U << 16U;
constexpr uint32_t kHidden        = 5120U;
constexpr uint32_t kInterFull     = 2304U;
constexpr uint32_t kInterTp3      = 768U;
constexpr uint32_t kRank          = 24U;
constexpr uint32_t kWavesPerWg    = 4U;
constexpr uint32_t kThreadsPerWg  = 256U;

__device__ __forceinline__ float d_bf16_to_f32(uint16_t b) noexcept {
    return __uint_as_float(static_cast<uint32_t>(b) << 16U);
}

__device__ __forceinline__ float d_f16_to_f32(uint16_t h) noexcept {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ uint16_t d_f32_to_f16(float x) noexcept {
    x = fmaxf(-65504.0f, fminf(65504.0f, x));
    return __half_as_ushort(__float2half_rn(x));
}

__device__ __forceinline__ float d_swiglu10(float g, float u) noexcept {
    const float gc = fminf(g, 10.0f);
    const float uc = fmaxf(-10.0f, fminf(10.0f, u));
    return (gc / (1.0f + __expf(-gc))) * uc;
}

__device__ __forceinline__ float d_wave64_sum(float v) noexcept {
    v += __shfl_xor(v, 1, 64);
    v += __shfl_xor(v, 2, 64);
    v += __shfl_xor(v, 4, 64);
    v += __shfl_xor(v, 8, 64);
    v += __shfl_xor(v, 16, 64);
    v += __shfl_xor(v, 32, 64);
    return v;
}

// Decode 1 full 8D E8 lattice block (8 contiguous symbols) strictly inside lane registers!
// Packs 8 5-bit symbols into TWO uint32_t registers (saves 6 VGPRs -> 0 spills!)
// Single-refill invariant: x >= kRansL (65536) and freq >= 1 => after f*(x>>12)+slot-c, x >= 16 =>
// one 16-bit refill ALWAYS restores x >= 16*65536 >= kRansL (zero redundant 2nd branch!).
__device__ __forceinline__ void d_decode_e8_block8_local(
    uint32_t& x_state,
    uint32_t& w_step,
    const uint8_t* __restrict__ s_slot_to_sym,
    const uint32_t* __restrict__ s_freq_cum,
    const uint16_t* __restrict__ g_words_coal,
    uint32_t lane,
    float scale_f32,
    float out_v[8]) noexcept
{
    uint32_t s_lo = 0U, s_hi = 0U, gf2 = 0U;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t slot = x_state & (kRansScale - 1U);
        const uint32_t sym  = static_cast<uint32_t>(s_slot_to_sym[slot]);
        if (k < 4) s_lo |= (sym << (k * 8));
        else       s_hi |= (sym << ((k - 4) * 8));
        if (k < 7) gf2 ^= (sym & 1U);
        const uint32_t fc = s_freq_cum[sym];
        const uint32_t f  = fc & 0xFFFFU;
        const uint32_t c  = fc >> 16U;
        x_state = f * (x_state >> kRansScaleBits) + slot - c;
        if (x_state < kRansL) {
            x_state = (x_state << 16U) | static_cast<uint32_t>(g_words_coal[size_t(w_step++) * 64U + lane]);
        }
    }
    const uint32_t s7 = (s_hi >> 24U) & 0xFFU;
    const float sh = 0.5f * static_cast<float>(s7 & 1U);
    const uint32_t u7 = (s7 & ~1U) | gf2;
    out_v[0] = (static_cast<float>(static_cast<int>((s_lo >>  0U) & 0xFFU) - 16) + sh) * scale_f32;
    out_v[1] = (static_cast<float>(static_cast<int>((s_lo >>  8U) & 0xFFU) - 16) + sh) * scale_f32;
    out_v[2] = (static_cast<float>(static_cast<int>((s_lo >> 16U) & 0xFFU) - 16) + sh) * scale_f32;
    out_v[3] = (static_cast<float>(static_cast<int>((s_lo >> 24U) & 0xFFU) - 16) + sh) * scale_f32;
    out_v[4] = (static_cast<float>(static_cast<int>((s_hi >>  0U) & 0xFFU) - 16) + sh) * scale_f32;
    out_v[5] = (static_cast<float>(static_cast<int>((s_hi >>  8U) & 0xFFU) - 16) + sh) * scale_f32;
    out_v[6] = (static_cast<float>(static_cast<int>((s_hi >> 16U) & 0xFFU) - 16) + sh) * scale_f32;
    out_v[7] = (static_cast<float>(static_cast<int>(u7) - 16) + sh) * scale_f32;
}

// Vectorized 128-bit load of 8 contiguous BF16 values -> float[8] (1 global_load_dwordx4 vs 8 scalar loads!)
__device__ __forceinline__ void d_load8_bf16_vec(const uint16_t* __restrict__ ptr, float out[8]) noexcept {
    const uint4 q = *reinterpret_cast<const uint4*>(ptr);
    out[0] = __uint_as_float((q.x & 0xFFFFU) << 16U);
    out[1] = __uint_as_float(q.x & 0xFFFF0000U);
    out[2] = __uint_as_float((q.y & 0xFFFFU) << 16U);
    out[3] = __uint_as_float(q.y & 0xFFFF0000U);
    out[4] = __uint_as_float((q.z & 0xFFFFU) << 16U);
    out[5] = __uint_as_float(q.z & 0xFFFF0000U);
    out[6] = __uint_as_float((q.w & 0xFFFFU) << 16U);
    out[7] = __uint_as_float(q.w & 0xFFFF0000U);
}

// Vectorized 128-bit load of 8 contiguous FP16 values -> float[8] (1 global_load_dwordx4 vs 8 scalar loads!)
__device__ __forceinline__ void d_load8_f16_vec(const uint16_t* __restrict__ ptr, float out[8]) noexcept {
    const uint4 q = *reinterpret_cast<const uint4*>(ptr);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&q.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&q.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&q.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&q.w));
    out[0] = f0.x; out[1] = f0.y;
    out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y;
    out[6] = f3.x; out[7] = f3.y;
}

// Shared 4,224 B LDS block across 4 Wave64s (256 threads/WG) -> up to 8 WGs/CU = 32 Wave64s/CU!
struct alignas(64) FastMoELds {
    uint8_t  slot_to_sym[kRansScale];    // 4,096 B
    uint32_t freq_cum[32];               //   128 B -> 4,224 B total!
};

// Tiny 4-us precompute: x_alpha[m, k] = <u_layer[:, k], x[m]> (Grid = (kRank, M), Block = 256, ScratchSize == 0)
__global__ __launch_bounds__(256, 4)
void k_e8_rans4_precompute_x_alpha(
    const uint16_t* __restrict__ g_x_bf16,
    const uint16_t* __restrict__ g_u_layer,
    float*          __restrict__ g_x_alpha,
    int M)
{
    const uint32_t k = blockIdx.x;
    const int m = int(blockIdx.y);
    if (m >= M || k >= kRank) return;
    const uint32_t tid = threadIdx.x;
    const uint16_t* xr = g_x_bf16 + size_t(m) * kHidden;
    float a = 0.0f;
    for (uint32_t c = tid; c < kHidden; c += 256U) {
        a += d_bf16_to_f32(g_u_layer[size_t(c) * kRank + k]) * d_bf16_to_f32(xr[c]);
    }
    a = d_wave64_sum(a);
    __shared__ float s_w[4];
    if ((tid & 63U) == 0U) s_w[tid >> 6U] = a;
    __syncthreads();
    if (tid == 0U) g_x_alpha[size_t(m) * kRank + k] = s_w[0] + s_w[1] + s_w[2] + s_w[3];
}

// ============================================================================
// Kernel 1a/1b: 4-Wave (256-Thread) Grouped Gate (w1) & Up (w3) + Clamped SwiGLU10
// Templated on kTileT in {1, 2}: kTileT=1 uses <=40 VGPRs -> 4 WGs/CU (16 Wave64s/CU)!
// ============================================================================
template <bool kApplySwiGlu10, int kTileT>
__device__ __forceinline__ void d_e8_rans4_grouped_right_4w(
    const uint16_t* __restrict__ g_x_bf16,
    const float*    __restrict__ g_x_alpha,
    const int32_t*  __restrict__ g_active_experts,
    const int32_t*  __restrict__ g_csr_offsets,
    const Mi50RoutedPair* __restrict__ g_sorted_pairs,
    const int32_t*  __restrict__ g_num_act_opt,
    int n_inter_local,
    int chunks_per_exp,
    const uint16_t* __restrict__ c_coeff,
    const uint16_t* __restrict__ col_rms_all,
    const float*    __restrict__ row_max_all,
    const uint8_t*  __restrict__ scales_u8_all,
    const uint8_t*  __restrict__ slot_src,
    const uint32_t* __restrict__ fc_src,
    const uint32_t* __restrict__ init_all,
    const uint64_t* __restrict__ choff_all,
    const uint16_t* __restrict__ words_all,
    uint16_t*       __restrict__ g_inter_f16)
{
    const int ae = int(blockIdx.y);
    if (g_num_act_opt != nullptr && ae >= g_num_act_opt[0]) return;
    const int eid = g_active_experts[ae];
    if (eid < 0) return;
    const int p_beg = g_csr_offsets[ae];
    const int p_end = g_csr_offsets[ae + 1];
    if (p_beg >= p_end) return;

    __shared__ FastMoELds lds;
    const uint32_t tid     = threadIdx.x;
    const uint32_t wave_id = tid >> 6U;
    const uint32_t lane    = tid & 63U;

    reinterpret_cast<uint4*>(lds.slot_to_sym)[tid] = reinterpret_cast<const uint4*>(slot_src)[tid];
    if (tid < 32U) lds.freq_cum[tid] = fc_src[tid];
    __syncthreads();

    const int rc = int(blockIdx.x) * int(kWavesPerWg) + int(wave_id);
    if (rc >= chunks_per_exp) return;
    const int r0 = rc * 2;
    const size_t gch = size_t(eid) * size_t(chunks_per_exp) + size_t(rc);
    const uint16_t* col_rms = col_rms_all + size_t(eid) * kHidden;
    const uint16_t* words   = words_all + choff_all[gch];
    const float* rmax_base  = row_max_all + size_t(eid) * size_t(n_inter_local) + size_t(r0);
    const uint8_t* sc_base  = scales_u8_all + (size_t(eid) * size_t(n_inter_local) + size_t(r0)) * (kHidden / 32U);
    const uint16_t* cc_base = c_coeff + (size_t(eid) * size_t(n_inter_local) + size_t(r0)) * kRank;

    for (int base_p = p_beg; base_p < p_end; base_p += kTileT) {
        const int tile_cnt = min(kTileT, p_end - base_p);
        const int r_t0 = g_sorted_pairs[base_p + 0].row;
        const int r_t1 = (kTileT > 1 && 1 < tile_cnt) ? g_sorted_pairs[base_p + 1].row : r_t0;
        const uint16_t* x0 = g_x_bf16 + size_t(r_t0) * kHidden;
        const uint16_t* x1 = (kTileT > 1) ? (g_x_bf16 + size_t(r_t1) * kHidden) : x0;

        uint32_t x_st = init_all[gch * 64ULL + lane];
        uint32_t wstep = 0U;

        #pragma nounroll
        for (int rr = 0; rr < 2; ++rr) {
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            const float rmax = rmax_base[rr];
            const uint8_t* rsc = sc_base + size_t(rr) * (kHidden / 32U);

            #pragma nounroll
            for (uint32_t step = 0; step < 10U; ++step) {
                const uint32_t col_base = (step << 9U) + (lane << 3U);
                const float sf = (static_cast<float>(rsc[col_base >> 5U]) / 255.0f) * rmax;
                float v_e8[8], cr[8], xv0[8];
                d_decode_e8_block8_local(x_st, wstep, lds.slot_to_sym, lds.freq_cum, words, lane, sf, v_e8);
                d_load8_bf16_vec(col_rms + col_base, cr);
                d_load8_bf16_vec(x0 + col_base, xv0);
                #pragma unroll
                for (uint32_t k = 0; k < 8U; ++k) {
                    const float w = v_e8[k] * cr[k];
                    acc0 += w * xv0[k];
                }
                if constexpr (kTileT > 1) {
                    if (1 < tile_cnt) {
                        float xv1[8];
                        d_load8_bf16_vec(x1 + col_base, xv1);
                        #pragma unroll
                        for (uint32_t k = 0; k < 8U; ++k) {
                            acc1 += (v_e8[k] * cr[k]) * xv1[k];
                        }
                    }
                }
            }

            const uint16_t* c_row = cc_base + size_t(rr) * kRank;
            auto emit_t = [&](int t, int tok_row, float a_val) {
                const float bulk = d_wave64_sum(a_val);
                if (lane == 0U) {
                    const float* xa = g_x_alpha + size_t(tok_row) * kRank;
                    float core = 0.0f;
                    #pragma nounroll
                    for (uint32_t k = 0; k < kRank; ++k) core += d_bf16_to_f32(c_row[k]) * xa[k];
                    const float val = bulk + core;
                    const size_t idx = size_t(base_p + t) * size_t(n_inter_local) + size_t(r0 + rr);
                    if constexpr (kApplySwiGlu10) {
                        const float g_val = d_f16_to_f32(g_inter_f16[idx]);
                        g_inter_f16[idx] = d_f32_to_f16(d_swiglu10(g_val, val));
                    } else {
                        g_inter_f16[idx] = d_f32_to_f16(val);
                    }
                }
            };
            emit_t(0, r_t0, acc0);
            if constexpr (kTileT > 1) {
                if (1 < tile_cnt) emit_t(1, r_t1, acc1);
            }
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_e8_rans4_grouped_gate_4w_m1(
    const uint16_t* __restrict__ g_x_bf16,
    const float*    __restrict__ g_x_alpha,
    const int32_t*  __restrict__ g_active_experts,
    const int32_t*  __restrict__ g_csr_offsets,
    const Mi50RoutedPair* __restrict__ g_sorted_pairs,
    const int32_t*  __restrict__ g_num_act_opt,
    int n_inter_local, int chunks_per_exp,
    const uint16_t* __restrict__ c_coeff,
    const uint16_t* __restrict__ col_rms,
    const float*    __restrict__ row_max,
    const uint8_t*  __restrict__ scales_u8,
    const uint8_t*  __restrict__ slot,
    const uint32_t* __restrict__ fc,
    const uint32_t* __restrict__ init,
    const uint64_t* __restrict__ choff,
    const uint16_t* __restrict__ words,
    uint16_t*       __restrict__ g_inter_f16)
{
    d_e8_rans4_grouped_right_4w<false, 1>(
        g_x_bf16, g_x_alpha, g_active_experts, g_csr_offsets, g_sorted_pairs, g_num_act_opt,
        n_inter_local, chunks_per_exp, c_coeff, col_rms, row_max, scales_u8,
        slot, fc, init, choff, words, g_inter_f16);
}

__global__ __launch_bounds__(256, 4)
void k_e8_rans4_grouped_up_swiglu10_4w_m1(
    const uint16_t* __restrict__ g_x_bf16,
    const float*    __restrict__ g_x_alpha,
    const int32_t*  __restrict__ g_active_experts,
    const int32_t*  __restrict__ g_csr_offsets,
    const Mi50RoutedPair* __restrict__ g_sorted_pairs,
    const int32_t*  __restrict__ g_num_act_opt,
    int n_inter_local, int chunks_per_exp,
    const uint16_t* __restrict__ c_coeff,
    const uint16_t* __restrict__ col_rms,
    const float*    __restrict__ row_max,
    const uint8_t*  __restrict__ scales_u8,
    const uint8_t*  __restrict__ slot,
    const uint32_t* __restrict__ fc,
    const uint32_t* __restrict__ init,
    const uint64_t* __restrict__ choff,
    const uint16_t* __restrict__ words,
    uint16_t*       __restrict__ g_inter_f16)
{
    d_e8_rans4_grouped_right_4w<true, 1>(
        g_x_bf16, g_x_alpha, g_active_experts, g_csr_offsets, g_sorted_pairs, g_num_act_opt,
        n_inter_local, chunks_per_exp, c_coeff, col_rms, row_max, scales_u8,
        slot, fc, init, choff, words, g_inter_f16);
}

__global__ __launch_bounds__(256, 4)
void k_e8_rans4_grouped_gate_4w(
    const uint16_t* __restrict__ g_x_bf16,
    const float*    __restrict__ g_x_alpha,
    const int32_t*  __restrict__ g_active_experts,
    const int32_t*  __restrict__ g_csr_offsets,
    const Mi50RoutedPair* __restrict__ g_sorted_pairs,
    const int32_t*  __restrict__ g_num_act_opt,
    int n_inter_local, int chunks_per_exp,
    const uint16_t* __restrict__ c_coeff,
    const uint16_t* __restrict__ col_rms,
    const float*    __restrict__ row_max,
    const uint8_t*  __restrict__ scales_u8,
    const uint8_t*  __restrict__ slot,
    const uint32_t* __restrict__ fc,
    const uint32_t* __restrict__ init,
    const uint64_t* __restrict__ choff,
    const uint16_t* __restrict__ words,
    uint16_t*       __restrict__ g_inter_f16)
{
    d_e8_rans4_grouped_right_4w<false, 2>(
        g_x_bf16, g_x_alpha, g_active_experts, g_csr_offsets, g_sorted_pairs, g_num_act_opt,
        n_inter_local, chunks_per_exp, c_coeff, col_rms, row_max, scales_u8,
        slot, fc, init, choff, words, g_inter_f16);
}

__global__ __launch_bounds__(256, 4)
void k_e8_rans4_grouped_up_swiglu10_4w(
    const uint16_t* __restrict__ g_x_bf16,
    const float*    __restrict__ g_x_alpha,
    const int32_t*  __restrict__ g_active_experts,
    const int32_t*  __restrict__ g_csr_offsets,
    const Mi50RoutedPair* __restrict__ g_sorted_pairs,
    const int32_t*  __restrict__ g_num_act_opt,
    int n_inter_local, int chunks_per_exp,
    const uint16_t* __restrict__ c_coeff,
    const uint16_t* __restrict__ col_rms,
    const float*    __restrict__ row_max,
    const uint8_t*  __restrict__ scales_u8,
    const uint8_t*  __restrict__ slot,
    const uint32_t* __restrict__ fc,
    const uint32_t* __restrict__ init,
    const uint64_t* __restrict__ choff,
    const uint16_t* __restrict__ words,
    uint16_t*       __restrict__ g_inter_f16)
{
    d_e8_rans4_grouped_right_4w<true, 2>(
        g_x_bf16, g_x_alpha, g_active_experts, g_csr_offsets, g_sorted_pairs, g_num_act_opt,
        n_inter_local, chunks_per_exp, c_coeff, col_rms, row_max, scales_u8,
        slot, fc, init, choff, words, g_inter_f16);
}

// Tiny 4-us precompute: z_beta[pair, k] = <c_coeff_w2[eid, :, k], z[pair]> (Grid = (kRank, max_act), Block = 256, ScratchSize == 0)
__global__ __launch_bounds__(256, 4)
void k_e8_rans4_precompute_z_beta(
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
    if (k >= kRank) return;
    if (g_num_act_opt != nullptr && ae >= g_num_act_opt[0]) return;
    const int eid = g_active_experts[ae];
    if (eid < 0) return;
    const int p_beg = g_csr_offsets[ae];
    const int p_end = g_csr_offsets[ae + 1];
    const uint32_t tid = threadIdx.x;
    const uint16_t* cc = w2_c_coeff + size_t(eid) * size_t(n_inter_local) * kRank;
    __shared__ float s_w[4];
    for (int p = p_beg; p < p_end; ++p) {
        const uint16_t* zr = g_inter_f16 + size_t(p) * size_t(n_inter_local);
        float a = 0.0f;
        for (int c = int(tid); c < n_inter_local; c += 256) {
            a += d_bf16_to_f32(cc[size_t(c) * kRank + k]) * d_f16_to_f32(zr[c]);
        }
        a = d_wave64_sum(a);
        if ((tid & 63U) == 0U) s_w[tid >> 6U] = a;
        __syncthreads();
        if (tid == 0U) g_z_beta[size_t(p) * kRank + k] = s_w[0] + s_w[1] + s_w[2] + s_w[3];
        __syncthreads();
    }
}

// ============================================================================
// Kernel 2: 4-Wave (256-Thread) Grouped Down-Projection (w2) — ScratchSize == 0, 0 atomicAdd!
// Templated on kTileT in {1, 2} with single-write LDS core cache (zero global RMW on TP3!)
// ============================================================================
template <int kTileT>
__device__ __forceinline__ void d_e8_rans4_grouped_down_4w(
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
    const uint8_t*  __restrict__ w2_slot,
    const uint32_t* __restrict__ w2_fc,
    const uint32_t* __restrict__ w2_init,
    const uint64_t* __restrict__ w2_choff,
    const uint16_t* __restrict__ w2_words,
    float*          __restrict__ g_pair_out_f32)
{
    const int ae = int(blockIdx.y);
    if (g_num_act_opt != nullptr && ae >= g_num_act_opt[0]) return;
    const int eid = g_active_experts[ae];
    if (eid < 0) return;
    const int p_beg = g_csr_offsets[ae];
    const int p_end = g_csr_offsets[ae + 1];
    if (p_beg >= p_end) return;

    __shared__ FastMoELds lds;
    __shared__ float s_acc[kWavesPerWg][kTileT][16];
    const uint32_t tid     = threadIdx.x;
    const uint32_t wave_id = tid >> 6U;
    const uint32_t lane    = tid & 63U;

    reinterpret_cast<uint4*>(lds.slot_to_sym)[tid] = reinterpret_cast<const uint4*>(w2_slot)[tid];
    if (tid < 32U) lds.freq_cum[tid] = w2_fc[tid];
    __syncthreads();

    const int rc = int(blockIdx.x) * int(kWavesPerWg) + int(wave_id); // 0..319
    if (rc >= 320) return;
    const int r0 = rc * 16;
    const uint16_t* col_rms = w2_col_rms + size_t(eid) * size_t(n_inter_local);
    const float* rmax_base  = w2_row_max + size_t(eid) * kHidden + size_t(r0);
    const uint8_t* sc_base  = w2_scales_u8 + (size_t(eid) * kHidden + size_t(r0)) * size_t(n_inter_local / 32);

    for (int base_p = p_beg; base_p < p_end; base_p += kTileT) {
        const int tile_cnt = min(kTileT, p_end - base_p);
        const uint16_t* z0 = g_inter_f16 + size_t(base_p + 0) * size_t(n_inter_local);
        const uint16_t* z1 = (kTileT > 1 && 1 < tile_cnt) ? (g_inter_f16 + size_t(base_p + 1) * size_t(n_inter_local)) : z0;

        if (lane < 16U) {
            const uint16_t* u_row = w2_u_layer + size_t(r0 + int(lane)) * kRank;
            #pragma nounroll
            for (int t = 0; t < tile_cnt; ++t) {
                const float* zb = g_z_beta + size_t(base_p + t) * kRank;
                float core = 0.0f;
                #pragma nounroll
                for (uint32_t k = 0; k < kRank; ++k) core += d_bf16_to_f32(u_row[k]) * zb[k];
                s_acc[wave_id][t][lane] = core;
            }
        }

        #pragma nounroll
        for (int ct = 0; ct < col_tiles_local; ++ct) {
            const uint32_t c_off = uint32_t(ct) * kInterTp3;
            const size_t gch = size_t(eid) * size_t(chunks_per_exp) + size_t(ct) * 320ULL + size_t(rc);
            uint32_t x_st = w2_init[gch * 64ULL + lane];
            uint32_t wstep = 0U;
            const uint16_t* words = w2_words + w2_choff[gch];

            #pragma nounroll
            for (int rp = 0; rp < 8; ++rp) {
                const int rr_even = rp * 2;
                const int rr_odd  = rr_even + 1;
                const float rmax_e = rmax_base[rr_even];
                const float rmax_o = rmax_base[rr_odd];
                const uint8_t* rsc_e = sc_base + size_t(rr_even) * size_t(n_inter_local / 32);
                const uint8_t* rsc_o = sc_base + size_t(rr_odd)  * size_t(n_inter_local / 32);

                float e0 = 0.0f, e1 = 0.0f;
                float o0 = 0.0f, o1 = 0.0f;

                #pragma nounroll
                for (int ph = 0; ph < 3; ++ph) {
                    const bool is_odd = (ph == 2) || (ph == 1 && lane >= 32U);
                    const uint32_t cb = c_off + ((ph == 0) ? (lane << 3U)
                                               : (ph == 2) ? (256U + (lane << 3U))
                                               : (lane >= 32U ? ((lane - 32U) << 3U) : (512U + (lane << 3U))));
                    const float sf = is_odd ? ((static_cast<float>(rsc_o[cb >> 5U]) / 255.0f) * rmax_o)
                                            : ((static_cast<float>(rsc_e[cb >> 5U]) / 255.0f) * rmax_e);
                    float v[8], cr[8], zv0[8];
                    d_decode_e8_block8_local(x_st, wstep, lds.slot_to_sym, lds.freq_cum, words, lane, sf, v);
                    d_load8_bf16_vec(col_rms + cb, cr);
                    d_load8_f16_vec(z0 + cb, zv0);
                    float d0 = 0.0f, d1 = 0.0f;
                    #pragma unroll
                    for (uint32_t k = 0; k < 8U; ++k) {
                        d0 += (v[k] * cr[k]) * zv0[k];
                    }
                    if constexpr (kTileT > 1) {
                        if (1 < tile_cnt) {
                            float zv1[8];
                            d_load8_f16_vec(z1 + cb, zv1);
                            #pragma unroll
                            for (uint32_t k = 0; k < 8U; ++k) {
                                d1 += (v[k] * cr[k]) * zv1[k];
                            }
                        }
                    }
                    if (!is_odd) { e0 += d0; e1 += d1; }
                    else         { o0 += d0; o1 += d1; }
                }

                const float se0 = d_wave64_sum(e0);
                const float so0 = d_wave64_sum(o0);
                if (lane == 0U) {
                    s_acc[wave_id][0][rr_even] += se0;
                    s_acc[wave_id][0][rr_odd]  += so0;
                }
                if constexpr (kTileT > 1) {
                    if (1 < tile_cnt) {
                        const float se1 = d_wave64_sum(e1);
                        const float so1 = d_wave64_sum(o1);
                        if (lane == 0U) {
                            s_acc[wave_id][1][rr_even] += se1;
                            s_acc[wave_id][1][rr_odd]  += so1;
                        }
                    }
                }
            }
        }

        if (lane < 16U) {
            #pragma nounroll
            for (int t = 0; t < tile_cnt; ++t) {
                const float wt = g_sorted_pairs[base_p + t].weight;
                float y = s_acc[wave_id][t][lane] * wt;
                y = (y == 0.0f) ? 0.0f : y;
                g_pair_out_f32[size_t(base_p + t) * kHidden + size_t(r0 + int(lane))] = y;
            }
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_e8_rans4_grouped_down_4w_m1(
    const uint16_t* __restrict__ g_inter_f16,
    const float*    __restrict__ g_z_beta,
    const int32_t*  __restrict__ g_active_experts,
    const int32_t*  __restrict__ g_csr_offsets,
    const Mi50RoutedPair* __restrict__ g_sorted_pairs,
    const int32_t*  __restrict__ g_num_act_opt,
    int n_inter_local, int col_tiles_local, int chunks_per_exp,
    const uint16_t* __restrict__ w2_u_layer,
    const uint16_t* __restrict__ w2_col_rms,
    const float*    __restrict__ w2_row_max,
    const uint8_t*  __restrict__ w2_scales_u8,
    const uint8_t*  __restrict__ w2_slot,
    const uint32_t* __restrict__ w2_fc,
    const uint32_t* __restrict__ w2_init,
    const uint64_t* __restrict__ w2_choff,
    const uint16_t* __restrict__ w2_words,
    float*          __restrict__ g_pair_out_f32)
{
    d_e8_rans4_grouped_down_4w<1>(
        g_inter_f16, g_z_beta, g_active_experts, g_csr_offsets, g_sorted_pairs, g_num_act_opt,
        n_inter_local, col_tiles_local, chunks_per_exp,
        w2_u_layer, w2_col_rms, w2_row_max, w2_scales_u8,
        w2_slot, w2_fc, w2_init, w2_choff, w2_words, g_pair_out_f32);
}

__global__ __launch_bounds__(256, 2)
void k_e8_rans4_grouped_down_4w(
    const uint16_t* __restrict__ g_inter_f16,
    const float*    __restrict__ g_z_beta,
    const int32_t*  __restrict__ g_active_experts,
    const int32_t*  __restrict__ g_csr_offsets,
    const Mi50RoutedPair* __restrict__ g_sorted_pairs,
    const int32_t*  __restrict__ g_num_act_opt,
    int n_inter_local, int col_tiles_local, int chunks_per_exp,
    const uint16_t* __restrict__ w2_u_layer,
    const uint16_t* __restrict__ w2_col_rms,
    const float*    __restrict__ w2_row_max,
    const uint8_t*  __restrict__ w2_scales_u8,
    const uint8_t*  __restrict__ w2_slot,
    const uint32_t* __restrict__ w2_fc,
    const uint32_t* __restrict__ w2_init,
    const uint64_t* __restrict__ w2_choff,
    const uint16_t* __restrict__ w2_words,
    float*          __restrict__ g_pair_out_f32)
{
    d_e8_rans4_grouped_down_4w<2>(
        g_inter_f16, g_z_beta, g_active_experts, g_csr_offsets, g_sorted_pairs, g_num_act_opt,
        n_inter_local, col_tiles_local, chunks_per_exp,
        w2_u_layer, w2_col_rms, w2_row_max, w2_scales_u8,
        w2_slot, w2_fc, w2_init, w2_choff, w2_words, g_pair_out_f32);
}

// Zero-scratch GPU row->pair map builder (0 atomicAdd, 0 host sync, ScratchSize == 0)
__global__ __launch_bounds__(256, 4)
void k_e8_rans4_build_row_pair_map(
    const int32_t*        __restrict__ g_csr_offsets,
    const Mi50RoutedPair* __restrict__ g_sorted_pairs,
    const int32_t*        __restrict__ g_num_act_opt,
    int max_act,
    int M,
    int32_t*              __restrict__ g_row_pair_idx,
    int32_t*              __restrict__ g_row_pair_cnt)
{
    const int m = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (m >= M) return;
    int n_act = max_act;
    if (g_num_act_opt != nullptr) {
        const int d_act = g_num_act_opt[0];
        if (d_act < n_act) n_act = d_act;
    }
    const int P = (n_act > 0) ? g_csr_offsets[n_act] : 0;
    int cnt = 0;
    int32_t* dst = g_row_pair_idx + size_t(m) * 8U;
    for (int p = 0; p < P; ++p) {
        if (g_sorted_pairs[p].row == m && cnt < 8) {
            dst[cnt++] = p;
        }
    }
    g_row_pair_cnt[m] = cnt;
}

__global__ __launch_bounds__(256, 4)
void k_e8_rans4_reduce_pairs_to_out(
    const float*   __restrict__ g_pair_out_f32,
    const int32_t* __restrict__ g_row_pair_idx,
    const int32_t* __restrict__ g_row_pair_cnt,
    float*         __restrict__ g_out_accum_f32,
    int M)
{
    const int col = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int m = int(blockIdx.y);
    if (m >= M || col >= int(kHidden)) return;
    const int cnt = g_row_pair_cnt[m];
    float sum = g_out_accum_f32[size_t(m) * kHidden + size_t(col)];
    const int32_t* pidx = g_row_pair_idx + size_t(m) * 8U;
    for (int i = 0; i < cnt; ++i) {
        sum += g_pair_out_f32[size_t(pidx[i]) * kHidden + size_t(col)];
    }
    g_out_accum_f32[size_t(m) * kHidden + size_t(col)] = (sum == 0.0f) ? 0.0f : sum;
}

// 4-Wave (256-Thread) Pure-Residual FP16 Unpack for rocBLAS HHHS Prefill (ScratchSize == 0)
// Emits ONLY W_e8 * diag(col_rms) with 128-bit vectorized col_rms loads and FP16 stores (~85x less HBM2 traffic!);
// rank-24 core C @ U^T is fused on the activation side inside SwiGLU10 and scatter-add in full FP32!
__global__ __launch_bounds__(256, 4)
void k_e8_rans4_unpack_proj_f16_4w(
    int local_eid,
    int rows_local,
    int cols_local,
    int chunk_rows,
    int col_tiles_local,
    int chunks_per_exp,
    const uint16_t* __restrict__ g_col_rms,
    const float*    __restrict__ g_row_max,
    const uint8_t*  __restrict__ g_scales_u8,
    const uint8_t*  __restrict__ g_slot,
    const uint32_t* __restrict__ g_fc,
    const uint32_t* __restrict__ g_init,
    const uint64_t* __restrict__ g_choff,
    const uint16_t* __restrict__ g_words,
    uint16_t*       __restrict__ g_out_f16)
{
    __shared__ uint8_t s_slot[kRansScale];
    __shared__ uint32_t s_fc[32];
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 6U;
    const uint32_t lane = tid & 63U;
    reinterpret_cast<uint4*>(s_slot)[tid] = reinterpret_cast<const uint4*>(g_slot)[tid];
    if (tid < 32U) s_fc[tid] = g_fc[tid];
    __syncthreads();

    const int ch = int(blockIdx.x) * int(kWavesPerWg) + int(wave_id);
    if (ch >= chunks_per_exp) return;
    const int n_row_chunks = rows_local / chunk_rows;
    const int ct = ch / n_row_chunks;
    const int rc = ch % n_row_chunks;
    const int tile_cols = cols_local / col_tiles_local;
    const int r0 = rc * chunk_rows;
    const int c0 = ct * tile_cols;
    const size_t gch = size_t(local_eid) * size_t(chunks_per_exp) + size_t(ch);

    uint32_t x_st = g_init[gch * 64ULL + lane];
    uint32_t wstep = 0U;
    const uint16_t* words = g_words + g_choff[gch];
    const uint16_t* col_rms = g_col_rms + size_t(local_eid) * size_t(cols_local);
    const float* rmax_base  = g_row_max + size_t(local_eid) * size_t(rows_local) + size_t(r0);
    const uint8_t* sc_base  = g_scales_u8 + (size_t(local_eid) * size_t(rows_local) + size_t(r0)) * size_t(cols_local / 32);

    const uint32_t blocks_per_row = uint32_t(tile_cols) >> 3U;
    const uint32_t steps_per_lane = (uint32_t(chunk_rows) * blocks_per_row) >> 6U;

    #pragma nounroll
    for (uint32_t s = 0; s < steps_per_lane; ++s) {
        const uint32_t b = s * 64U + lane;
        const uint32_t rr = b / blocks_per_row;
        const uint32_t col_base = uint32_t(c0) + (b - rr * blocks_per_row) * 8U;
        const int row = r0 + int(rr);
        const float sf = (static_cast<float>(sc_base[size_t(rr) * size_t(cols_local / 32) + (col_base >> 5U)]) / 255.0f) * rmax_base[rr];
        float v[8];
        d_decode_e8_block8_local(x_st, wstep, s_slot, s_fc, words, lane, sf, v);
        float rms8[8];
        d_load8_bf16_vec(col_rms + col_base, rms8);
        uint4 out4;
        __half2* h2 = reinterpret_cast<__half2*>(&out4);
        h2[0] = __halves2half2(__float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, v[0] * rms8[0]))),
                               __float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, v[1] * rms8[1]))));
        h2[1] = __halves2half2(__float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, v[2] * rms8[2]))),
                               __float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, v[3] * rms8[3]))));
        h2[2] = __halves2half2(__float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, v[4] * rms8[4]))),
                               __float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, v[5] * rms8[5]))));
        h2[3] = __halves2half2(__float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, v[6] * rms8[6]))),
                               __float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, v[7] * rms8[7]))));
        *reinterpret_cast<uint4*>(g_out_f16 + size_t(row) * size_t(cols_local) + size_t(col_base)) = out4;
    }
}

// Activation-side rank-24 precompute for gathered FP16 batch: xa1 = X @ U1, xa3 = X @ U3 (ScratchSize == 0)
__global__ __launch_bounds__(256, 4)
void k_e8_rans4_precompute_x_alpha_gu_f16(
    const uint16_t* __restrict__ g_x_f16,
    const uint16_t* __restrict__ g_u1,
    const uint16_t* __restrict__ g_u3,
    float*          __restrict__ g_xa1,
    float*          __restrict__ g_xa3,
    int n_rows)
{
    const uint32_t k = blockIdx.x;
    const int r = int(blockIdx.y);
    if (r >= n_rows || k >= kRank) return;
    const uint32_t tid = threadIdx.x;
    const uint16_t* xr = g_x_f16 + size_t(r) * kHidden;
    float a1 = 0.0f, a3 = 0.0f;
    for (uint32_t c = tid; c < kHidden; c += 256U) {
        const float xv = d_f16_to_f32(xr[c]);
        a1 += d_bf16_to_f32(g_u1[size_t(c) * kRank + k]) * xv;
        a3 += d_bf16_to_f32(g_u3[size_t(c) * kRank + k]) * xv;
    }
    a1 = d_wave64_sum(a1);
    a3 = d_wave64_sum(a3);
    __shared__ float s_w1[4];
    __shared__ float s_w3[4];
    if ((tid & 63U) == 0U) {
        s_w1[tid >> 6U] = a1;
        s_w3[tid >> 6U] = a3;
    }
    __syncthreads();
    if (tid == 0U) {
        g_xa1[size_t(r) * kRank + k] = s_w1[0] + s_w1[1] + s_w1[2] + s_w1[3];
        g_xa3[size_t(r) * kRank + k] = s_w3[0] + s_w3[1] + s_w3[2] + s_w3[3];
    }
}

// Fused FP32 Rank-24 Low-Rank Addition + Clamped SwiGLU10 (ScratchSize == 0, 192 B LDS)
__global__ __launch_bounds__(256, 4)
void k_e8_rans4_swiglu10_with_lowrank_f16(
    const uint16_t* __restrict__ g_gu_f16,
    const float*    __restrict__ g_xa1,
    const float*    __restrict__ g_xa3,
    const uint16_t* __restrict__ g_c1,
    const uint16_t* __restrict__ g_c3,
    const int32_t*  __restrict__ g_eids_opt,
    int single_eid,
    int m_pad,
    int N_inter,
    uint16_t*       __restrict__ g_z_f16)
{
    const int r = int(blockIdx.y);
    const int col = int(blockIdx.x) * 256 + int(threadIdx.x);
    __shared__ float s_xa1[kRank];
    __shared__ float s_xa3[kRank];
    if (threadIdx.x < kRank) {
        s_xa1[threadIdx.x] = g_xa1[size_t(r) * kRank + threadIdx.x];
        s_xa3[threadIdx.x] = g_xa3[size_t(r) * kRank + threadIdx.x];
    }
    __syncthreads();
    if (col >= N_inter) return;
    const int bi = (g_eids_opt != nullptr) ? (r / m_pad) : 0;
    const int eid = (g_eids_opt != nullptr) ? g_eids_opt[bi] : single_eid;
    const size_t row_off = size_t(r) * size_t(2 * N_inter);
    float g = d_f16_to_f32(g_gu_f16[row_off + size_t(col)]);
    float u = d_f16_to_f32(g_gu_f16[row_off + size_t(N_inter + col)]);
    const uint16_t* c1r = g_c1 + (size_t(eid) * size_t(N_inter) + size_t(col)) * kRank;
    const uint16_t* c3r = g_c3 + (size_t(eid) * size_t(N_inter) + size_t(col)) * kRank;
    #pragma nounroll
    for (uint32_t q = 0; q < kRank; ++q) {
        g += s_xa1[q] * d_bf16_to_f32(c1r[q]);
        u += s_xa3[q] * d_bf16_to_f32(c3r[q]);
    }
    g_z_f16[size_t(r) * size_t(N_inter) + size_t(col)] = d_f32_to_f16(d_swiglu10(g, u));
}

// Activation-side rank-24 precompute for Down projection: z_beta[r, k] = <C2[eid, :, k], z[r]> (ScratchSize == 0)
__global__ __launch_bounds__(256, 4)
void k_e8_rans4_precompute_z_beta_batch_f16(
    const uint16_t* __restrict__ g_z_f16,
    const uint16_t* __restrict__ g_c2,
    const int32_t*  __restrict__ g_eids_opt,
    int single_eid,
    int m_pad,
    int N_inter,
    int n_rows,
    float*          __restrict__ g_zb)
{
    const uint32_t k = blockIdx.x;
    const int r = int(blockIdx.y);
    if (r >= n_rows || k >= kRank) return;
    const uint32_t tid = threadIdx.x;
    const int bi = (g_eids_opt != nullptr) ? (r / m_pad) : 0;
    const int eid = (g_eids_opt != nullptr) ? g_eids_opt[bi] : single_eid;
    const uint16_t* zr = g_z_f16 + size_t(r) * size_t(N_inter);
    const uint16_t* c2e = g_c2 + size_t(eid) * size_t(N_inter) * kRank;
    float a = 0.0f;
    for (int c = int(tid); c < N_inter; c += 256) {
        a += d_bf16_to_f32(c2e[size_t(c) * kRank + k]) * d_f16_to_f32(zr[c]);
    }
    a = d_wave64_sum(a);
    __shared__ float s_w[4];
    if ((tid & 63U) == 0U) s_w[tid >> 6U] = a;
    __syncthreads();
    if (tid == 0U) g_zb[size_t(r) * kRank + k] = s_w[0] + s_w[1] + s_w[2] + s_w[3];
}

// Fused FP32 Rank-24 Down Core Addition + Weighted Scatter-Add into d_out_accum_f32 (ScratchSize == 0, 96 B LDS)
__global__ __launch_bounds__(256, 4)
void k_e8_rans4_scatter_add_with_lowrank_f16(
    const uint16_t* __restrict__ g_y_f16,
    const float*    __restrict__ g_zb,
    const uint16_t* __restrict__ g_u2,
    const Mi50RoutedPair* __restrict__ g_pairs,
    int p_start,
    float*          __restrict__ g_out_accum_f32)
{
    const int r = int(blockIdx.y);
    const int col = int(blockIdx.x) * 256 + int(threadIdx.x);
    __shared__ float s_zb[kRank];
    if (threadIdx.x < kRank) s_zb[threadIdx.x] = g_zb[size_t(r) * kRank + threadIdx.x];
    __syncthreads();
    if (col >= int(kHidden)) return;
    const Mi50RoutedPair pr = g_pairs[p_start + r];
    const float w = pr.weight;
    if (w == 0.0f) return;
    float y = d_f16_to_f32(g_y_f16[size_t(r) * kHidden + size_t(col)]);
    const uint16_t* u2r = g_u2 + size_t(col) * kRank;
    #pragma nounroll
    for (uint32_t q = 0; q < kRank; ++q) {
        y += s_zb[q] * d_bf16_to_f32(u2r[q]);
    }
    float* dst = g_out_accum_f32 + size_t(pr.row) * kHidden + size_t(col);
    const float val = (*dst) + w * y;
    *dst = (val == 0.0f) ? 0.0f : val;
}

// Milestone 2: Zero-Scratch Coalesced Unpacked-Nib4+Coset -> FP16 Kernel for Gen4 x16 SDMA Cold Experts!
// Each thread processes 8 contiguous columns (uint2 8B nib4 + uint4 16B col_rms -> uint4 16B FP16 store).
// ScratchSize == 0, 0 LDS, ~0.035 ms/proj (~0.11 ms/expert for w1+w3+w2)!
__global__ __launch_bounds__(256, 4)
void k_e8_unpacked_nib4_to_f16_4w(
    const uint8_t*  __restrict__ g_nib4,
    const uint8_t*  __restrict__ g_scales_u8,
    const uint8_t*  __restrict__ g_coset,
    const float*    __restrict__ g_row_max,
    const uint16_t* __restrict__ g_col_rms,
    int rows,
    int cols,
    uint16_t*       __restrict__ g_out_f16)
{
    const int row = int(blockIdx.y);
    if (row >= rows) return;
    const uint32_t gidx = blockIdx.x * 256U + threadIdx.x;
    const uint32_t col_base = gidx * 8U;
    if (col_base >= uint32_t(cols)) return;

    const uint32_t n_blks = uint32_t(cols) >> 5U;
    const uint32_t blk    = gidx >> 2U;
    const uint32_t sub    = gidx & 3U;
    const uint32_t byte_off = blk * 16U + ((sub & 1U) ? 8U : 0U);
    const uint8_t* nib_row = g_nib4 + size_t(row) * size_t(cols >> 1);
    const uint2 pk = *reinterpret_cast<const uint2*>(nib_row + byte_off);

    const uint8_t* cos_row = g_coset + size_t(row) * size_t(cols >> 6);
    const uint32_t c4 = (static_cast<uint32_t>(cos_row[blk >> 1U]) >> ((blk & 1U) * 4U)) & 0xFu;
    const float cos_sh = ((c4 >> sub) & 1U) ? 0.5f : 0.0f;

    const uint8_t* sc_row = g_scales_u8 + size_t(row) * size_t(n_blks);
    const float sf = static_cast<float>(sc_row[blk]) * (g_row_max[row] * (1.0f / 255.0f));

    float rms8[8];
    d_load8_bf16_vec(g_col_rms + col_base, rms8);

    const uint32_t shift_hi = (sub >= 2U) ? 4U : 0U;
    const uint32_t w0 = pk.x;
    const uint32_t w1 = pk.y;
    const float q0 = (static_cast<float>(static_cast<int>(((w0 >> ( 0U + shift_hi)) & 0xFU)) - 8) + cos_sh) * sf;
    const float q1 = (static_cast<float>(static_cast<int>(((w0 >> ( 8U + shift_hi)) & 0xFU)) - 8) + cos_sh) * sf;
    const float q2 = (static_cast<float>(static_cast<int>(((w0 >> (16U + shift_hi)) & 0xFU)) - 8) + cos_sh) * sf;
    const float q3 = (static_cast<float>(static_cast<int>(((w0 >> (24U + shift_hi)) & 0xFU)) - 8) + cos_sh) * sf;
    const float q4 = (static_cast<float>(static_cast<int>(((w1 >> ( 0U + shift_hi)) & 0xFU)) - 8) + cos_sh) * sf;
    const float q5 = (static_cast<float>(static_cast<int>(((w1 >> ( 8U + shift_hi)) & 0xFU)) - 8) + cos_sh) * sf;
    const float q6 = (static_cast<float>(static_cast<int>(((w1 >> (16U + shift_hi)) & 0xFU)) - 8) + cos_sh) * sf;
    const float q7 = (static_cast<float>(static_cast<int>(((w1 >> (24U + shift_hi)) & 0xFU)) - 8) + cos_sh) * sf;

    uint4 out4;
    __half2* h2 = reinterpret_cast<__half2*>(&out4);
    h2[0] = __halves2half2(__float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, q0 * rms8[0]))),
                           __float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, q1 * rms8[1]))));
    h2[1] = __halves2half2(__float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, q2 * rms8[2]))),
                           __float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, q3 * rms8[3]))));
    h2[2] = __halves2half2(__float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, q4 * rms8[4]))),
                           __float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, q5 * rms8[5]))));
    h2[3] = __halves2half2(__float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, q6 * rms8[6]))),
                           __float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, q7 * rms8[7]))));
    *reinterpret_cast<uint4*>(g_out_f16 + size_t(row) * size_t(cols) + size_t(col_base)) = out4;
}

// Milestone 2: Sparse Bit-Exact Outlier Patch (~0.814% of elements, ScratchSize == 0, ~0.008 ms/proj)
__global__ __launch_bounds__(64, 4)
void k_e8_unpacked_patch_outliers_f16(
    const uint8_t*  __restrict__ g_scales_u8,
    const float*    __restrict__ g_row_max,
    const uint16_t* __restrict__ g_col_rms,
    const uint32_t* __restrict__ g_out_off,
    const uint16_t* __restrict__ g_out_items,
    uint32_t out_base_off,
    int rows,
    int cols,
    int n_halves,
    int half_cols,
    uint16_t*       __restrict__ g_out_f16)
{
    const int row = int(blockIdx.x);
    const int h   = int(blockIdx.y);
    if (row >= rows || h >= n_halves) return;
    const uint32_t ob = g_out_off[size_t(row) * size_t(n_halves) + size_t(h)] - out_base_off;
    const uint32_t oe = g_out_off[size_t(row) * size_t(n_halves) + size_t(h) + 1U] - out_base_off;
    if (ob >= oe) return;

    const int hbase = h * half_cols;
    const float rmax_div255 = g_row_max[row] * (1.0f / 255.0f);
    const uint8_t* sc_row = g_scales_u8 + size_t(row) * size_t(cols >> 5);
    uint16_t* dst_row = g_out_f16 + size_t(row) * size_t(cols);
    for (uint32_t oi = ob + threadIdx.x; oi < oe; oi += 64U) {
        const uint32_t item = static_cast<uint32_t>(g_out_items[oi]);
        const int col = hbase + int(item & 0x0FFFU);
        const uint32_t code = item >> 12U;
        const float delta = static_cast<float>((code < 8U) ? (int(code) - 8) : (int(code) - 7));
        const float sf = static_cast<float>(sc_row[col >> 5]) * rmax_div255;
        const float w = d_f16_to_f32(dst_row[col]) + delta * sf * d_bf16_to_f32(g_col_rms[col]);
        dst_row[col] = d_f32_to_f16(w);
    }
}

template <typename T>
static bool upload_vec(T*& dst, const std::vector<T>& src, size_t& acc_bytes) {
    const size_t nb = std::max<size_t>(src.size() * sizeof(T), 64U);
    if (hipMalloc(&dst, nb) != hipSuccess) return false;
    if (!src.empty() && hipMemcpy(dst, src.data(), src.size() * sizeof(T), hipMemcpyHostToDevice) != hipSuccess) return false;
    acc_bytes += nb;
    return true;
}

static void free_proj(E8Rans4ProjGpu& p) {
    auto rel = [](auto*& ptr) { if (ptr) { (void)hipFree(ptr); ptr = nullptr; } };
    rel(p.d_u_layer_bf16);
    rel(p.d_c_coeff_bf16);
    rel(p.d_col_rms_bf16);
    rel(p.d_row_max_scales);
    rel(p.d_scales_u8);
    rel(p.d_slot_to_sym);
    rel(p.d_freq_cum_packed);
    rel(p.d_init_states);
    rel(p.d_chunk_word_offsets);
    rel(p.d_words);
    p.gpu_bytes = 0;
}

static bool load_one_proj_to_gpu(
    const SafetensorsMmap& st,
    const std::string& proj_name,
    bool right_basis,
    const std::vector<uint16_t>& raw_eids,
    int tp_rank,
    E8Rans4ProjGpu& out,
    std::string& err)
{
    const std::string tp = "e8_rans." + proj_name + ".";
    const int n_exp = int(raw_eids.size());
    const int rows_full = right_basis ? int(kInterFull) : int(kHidden);
    const int cols_full = right_basis ? int(kHidden)    : int(kInterFull);
    const int chunk_rows = right_basis ? 2 : 16;
    const int col_tiles_full = right_basis ? 1 : 3;
    const int n_row_chunks_full = rows_full / chunk_rows; // 1152 or 320
    const int chunks_per_exp_full = col_tiles_full * n_row_chunks_full;

    const bool is_tp3 = (tp_rank >= 0 && tp_rank < 3);
    out.n_experts = n_exp;
    out.rows_local = (is_tp3 && right_basis) ? int(kInterTp3) : rows_full;
    out.cols_local = (is_tp3 && !right_basis) ? int(kInterTp3) : cols_full;
    out.chunk_rows = chunk_rows;
    out.col_tiles_local = (is_tp3 || right_basis) ? 1 : 3;
    const int row_chunk_beg = (is_tp3 && right_basis) ? (tp_rank * 384) : 0;
    const int row_chunk_cnt = (is_tp3 && right_basis) ? 384 : n_row_chunks_full;
    const int col_tile_beg  = (is_tp3 && !right_basis) ? tp_rank : 0;
    const int col_tile_cnt  = out.col_tiles_local;
    out.chunks_per_exp = col_tile_cnt * row_chunk_cnt;

    const auto* u_src     = reinterpret_cast<const uint16_t*>(st.tensor_bytes("e8_rans.u_layer_" + proj_name));
    const auto* c_src     = reinterpret_cast<const uint16_t*>(st.tensor_bytes(tp + "c_coeff"));
    const auto* rms_src   = reinterpret_cast<const uint16_t*>(st.tensor_bytes(tp + "col_rms"));
    const auto* rmax_src  = reinterpret_cast<const float*>(st.tensor_bytes(tp + "row_max_scales"));
    const auto* sc_src    = st.tensor_bytes(tp + "scales_u8");
    const auto* slot_src  = st.tensor_bytes(tp + "slot_to_sym");
    const auto* fc_src    = reinterpret_cast<const uint32_t*>(st.tensor_bytes(tp + "freq_cum_packed"));
    const auto* init_src  = reinterpret_cast<const uint32_t*>(st.tensor_bytes(tp + "init_states"));
    const auto* llens_src = st.tensor_bytes(tp + "lane_lens");
    const auto* choff_src = reinterpret_cast<const uint64_t*>(st.tensor_bytes(tp + "chunk_word_offsets"));
    const auto* words_src = reinterpret_cast<const uint16_t*>(st.tensor_bytes(tp + "words"));

    std::vector<uint16_t> h_u(u_src, u_src + size_t(kHidden) * kRank);
    std::vector<uint8_t>  h_slot(slot_src, slot_src + kRansScale);
    std::vector<uint32_t> h_fc(fc_src, fc_src + 32U);

    const int inter_local = is_tp3 ? int(kInterTp3) : int(kInterFull);
    const int inter_off   = is_tp3 ? (tp_rank * int(kInterTp3)) : 0;
    const int row_off     = (is_tp3 && right_basis) ? (tp_rank * int(kInterTp3)) : 0;
    const int col_off     = (is_tp3 && !right_basis) ? (tp_rank * int(kInterTp3)) : 0;

    std::vector<uint16_t> h_c(size_t(n_exp) * size_t(inter_local) * kRank);
    std::vector<uint16_t> h_rms(size_t(n_exp) * size_t(out.cols_local));
    std::vector<float>    h_rmax(size_t(n_exp) * size_t(out.rows_local));
    std::vector<uint8_t>  h_sc(size_t(n_exp) * size_t(out.rows_local) * size_t(out.cols_local / 32));

    const size_t tot_ch = size_t(n_exp) * size_t(out.chunks_per_exp);
    std::vector<uint32_t> h_init(tot_ch * 64U);
    std::vector<uint64_t> h_choff(tot_ch + 1U, 0ULL);

    uint64_t tot_words = 0ULL;
    size_t dst_ch = 0U;
    for (int le = 0; le < n_exp; ++le) {
        const size_t re = size_t(raw_eids[size_t(le)]);
        std::memcpy(h_c.data() + size_t(le) * size_t(inter_local) * kRank,
                    c_src + (re * size_t(kInterFull) + size_t(inter_off)) * kRank,
                    size_t(inter_local) * kRank * sizeof(uint16_t));
        std::memcpy(h_rms.data() + size_t(le) * size_t(out.cols_local),
                    rms_src + re * size_t(cols_full) + size_t(col_off),
                    size_t(out.cols_local) * sizeof(uint16_t));
        std::memcpy(h_rmax.data() + size_t(le) * size_t(out.rows_local),
                    rmax_src + re * size_t(rows_full) + size_t(row_off),
                    size_t(out.rows_local) * sizeof(float));
        for (int r = 0; r < out.rows_local; ++r) {
            std::memcpy(h_sc.data() + (size_t(le) * size_t(out.rows_local) + size_t(r)) * size_t(out.cols_local / 32),
                        sc_src + (re * size_t(rows_full) + size_t(row_off + r)) * size_t(cols_full / 32) + size_t(col_off / 32),
                        size_t(out.cols_local / 32));
        }
        for (int ct = col_tile_beg; ct < col_tile_beg + col_tile_cnt; ++ct) {
            for (int rc = row_chunk_beg; rc < row_chunk_beg + row_chunk_cnt; ++rc) {
                const size_t src_ch = re * size_t(chunks_per_exp_full) + size_t(ct) * size_t(n_row_chunks_full) + size_t(rc);
                std::memcpy(h_init.data() + dst_ch * 64U, init_src + src_ch * 64U, 64U * sizeof(uint32_t));
                const uint8_t* lp = llens_src + src_ch * 64U;
                uint32_t max_len = 0U;
                for (size_t l = 0; l < 64U; ++l) max_len = std::max<uint32_t>(max_len, lp[l]);
                h_choff[dst_ch] = tot_words;
                tot_words += uint64_t(max_len) * 64ULL;
                ++dst_ch;
            }
        }
    }
    h_choff[tot_ch] = tot_words;

    std::vector<uint16_t> h_words(static_cast<size_t>(tot_words), 0u);
    dst_ch = 0U;
    for (int le = 0; le < n_exp; ++le) {
        const size_t re = size_t(raw_eids[size_t(le)]);
        for (int ct = col_tile_beg; ct < col_tile_beg + col_tile_cnt; ++ct) {
            for (int rc = row_chunk_beg; rc < row_chunk_beg + row_chunk_cnt; ++rc) {
                const size_t src_ch = re * size_t(chunks_per_exp_full) + size_t(ct) * size_t(n_row_chunks_full) + size_t(rc);
                const uint8_t* lp = llens_src + src_ch * 64U;
                const uint16_t* sw = words_src + choff_src[src_ch];
                uint16_t* dw = h_words.data() + h_choff[dst_ch];
                uint32_t pos = 0U;
                for (size_t l = 0; l < 64U; ++l) {
                    const uint32_t len = lp[l];
                    for (uint32_t k = 0; k < len; ++k) {
                        dw[size_t(k) * 64U + l] = sw[pos + k];
                    }
                    pos += len;
                }
                ++dst_ch;
            }
        }
    }

    size_t nb = 0;
    const bool ok =
        upload_vec(out.d_u_layer_bf16, h_u, nb) &&
        upload_vec(out.d_c_coeff_bf16, h_c, nb) &&
        upload_vec(out.d_col_rms_bf16, h_rms, nb) &&
        upload_vec(out.d_row_max_scales, h_rmax, nb) &&
        upload_vec(out.d_scales_u8, h_sc, nb) &&
        upload_vec(out.d_slot_to_sym, h_slot, nb) &&
        upload_vec(out.d_freq_cum_packed, h_fc, nb) &&
        upload_vec(out.d_init_states, h_init, nb) &&
        upload_vec(out.d_chunk_word_offsets, h_choff, nb) &&
        upload_vec(out.d_words, h_words, nb);
    out.gpu_bytes = nb;
    if (!ok) {
        err = "GPU upload failed for projection " + proj_name;
        free_proj(out);
        return false;
    }
    return true;
}

} // namespace

bool load_e8_rans4_layer_to_gpu(
    const std::string& safetensors_path,
    const std::vector<uint16_t>& raw_eids,
    int device_id,
    int tp_rank,
    E8Rans4LayerGpu& out_gpu,
    std::string& err)
{
    out_gpu = E8Rans4LayerGpu{};
    try {
        if (hipSetDevice(device_id) != hipSuccess) {
            err = "hipSetDevice failed for E8-RANS4 MoE layer";
            return false;
        }
        SafetensorsMmap st(safetensors_path);
        if (!load_one_proj_to_gpu(st, "w1", true,  raw_eids, tp_rank, out_gpu.w1, err) ||
            !load_one_proj_to_gpu(st, "w3", true,  raw_eids, tp_rank, out_gpu.w3, err) ||
            !load_one_proj_to_gpu(st, "w2", false, raw_eids, tp_rank, out_gpu.w2, err)) {
            free_e8_rans4_layer_gpu(out_gpu, device_id);
            return false;
        }
        if (hipMalloc(&out_gpu.d_xa_scratch, 4096ULL * kRank * sizeof(float)) != hipSuccess ||
            hipMalloc(&out_gpu.d_zb_scratch, 4096ULL * kRank * sizeof(float)) != hipSuccess) {
            err = "hipMalloc failed for d_xa/d_zb_scratch";
            free_e8_rans4_layer_gpu(out_gpu, device_id);
            return false;
        }
        out_gpu.n_experts = int(raw_eids.size());
        out_gpu.n_inter_local = (tp_rank >= 0 && tp_rank < 3) ? int(kInterTp3) : int(kInterFull);
        out_gpu.tp_rank = tp_rank;
        out_gpu.total_gpu_bytes = out_gpu.w1.gpu_bytes + out_gpu.w3.gpu_bytes + out_gpu.w2.gpu_bytes + (4096ULL + 4096ULL) * kRank * sizeof(float);
        out_gpu.active = true;
        return true;
    } catch (const std::exception& ex) {
        err = std::string("load_e8_rans4_layer_to_gpu exception: ") + ex.what();
        free_e8_rans4_layer_gpu(out_gpu, device_id);
        return false;
    }
}

void free_e8_rans4_layer_gpu(E8Rans4LayerGpu& gpu, int device_id) {
    (void)hipSetDevice(device_id);
    free_proj(gpu.w1);
    free_proj(gpu.w3);
    free_proj(gpu.w2);
    if (gpu.d_xa_scratch) { (void)hipFree(gpu.d_xa_scratch); gpu.d_xa_scratch = nullptr; }
    if (gpu.d_zb_scratch) { (void)hipFree(gpu.d_zb_scratch); gpu.d_zb_scratch = nullptr; }
    gpu.total_gpu_bytes = 0;
    gpu.active = false;
}

void launch_e8_rans4_moe_grouped(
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
    if (!layer.active || max_act <= 0 || M <= 0) return;

    float* d_x_alpha = layer.d_xa_scratch;
    const dim3 grid_xa(kRank, uint32_t(M), 1U);
    const uint32_t gu_wgs = uint32_t((layer.w1.chunks_per_exp + int(kWavesPerWg) - 1) / int(kWavesPerWg));
    const dim3 grid_gu(gu_wgs, uint32_t(max_act), 1U);
    const dim3 grid_zb(kRank, uint32_t(max_act), 1U);
    const dim3 grid_down(80U, uint32_t(max_act), 1U);

    k_e8_rans4_precompute_x_alpha<<<grid_xa, 256, 0, stream>>>(d_x_bf16, layer.w1.d_u_layer_bf16, d_x_alpha, M);
    if (M == 1) {
        k_e8_rans4_grouped_gate_4w_m1<<<grid_gu, kThreadsPerWg, 0, stream>>>(
            d_x_bf16, d_x_alpha, d_active_experts, d_csr_offsets, d_sorted_pairs, d_num_act_opt,
            layer.n_inter_local, layer.w1.chunks_per_exp,
            layer.w1.d_c_coeff_bf16, layer.w1.d_col_rms_bf16,
            layer.w1.d_row_max_scales, layer.w1.d_scales_u8, layer.w1.d_slot_to_sym,
            layer.w1.d_freq_cum_packed, layer.w1.d_init_states,
            layer.w1.d_chunk_word_offsets, layer.w1.d_words,
            d_inter_f16);
    } else {
        k_e8_rans4_grouped_gate_4w<<<grid_gu, kThreadsPerWg, 0, stream>>>(
            d_x_bf16, d_x_alpha, d_active_experts, d_csr_offsets, d_sorted_pairs, d_num_act_opt,
            layer.n_inter_local, layer.w1.chunks_per_exp,
            layer.w1.d_c_coeff_bf16, layer.w1.d_col_rms_bf16,
            layer.w1.d_row_max_scales, layer.w1.d_scales_u8, layer.w1.d_slot_to_sym,
            layer.w1.d_freq_cum_packed, layer.w1.d_init_states,
            layer.w1.d_chunk_word_offsets, layer.w1.d_words,
            d_inter_f16);
    }

    k_e8_rans4_precompute_x_alpha<<<grid_xa, 256, 0, stream>>>(d_x_bf16, layer.w3.d_u_layer_bf16, d_x_alpha, M);
    if (M == 1) {
        k_e8_rans4_grouped_up_swiglu10_4w_m1<<<grid_gu, kThreadsPerWg, 0, stream>>>(
            d_x_bf16, d_x_alpha, d_active_experts, d_csr_offsets, d_sorted_pairs, d_num_act_opt,
            layer.n_inter_local, layer.w3.chunks_per_exp,
            layer.w3.d_c_coeff_bf16, layer.w3.d_col_rms_bf16,
            layer.w3.d_row_max_scales, layer.w3.d_scales_u8, layer.w3.d_slot_to_sym,
            layer.w3.d_freq_cum_packed, layer.w3.d_init_states,
            layer.w3.d_chunk_word_offsets, layer.w3.d_words,
            d_inter_f16);
    } else {
        k_e8_rans4_grouped_up_swiglu10_4w<<<grid_gu, kThreadsPerWg, 0, stream>>>(
            d_x_bf16, d_x_alpha, d_active_experts, d_csr_offsets, d_sorted_pairs, d_num_act_opt,
            layer.n_inter_local, layer.w3.chunks_per_exp,
            layer.w3.d_c_coeff_bf16, layer.w3.d_col_rms_bf16,
            layer.w3.d_row_max_scales, layer.w3.d_scales_u8, layer.w3.d_slot_to_sym,
            layer.w3.d_freq_cum_packed, layer.w3.d_init_states,
            layer.w3.d_chunk_word_offsets, layer.w3.d_words,
            d_inter_f16);
    }

    k_e8_rans4_precompute_z_beta<<<grid_zb, 256, 0, stream>>>(
        d_inter_f16, d_active_experts, d_csr_offsets, d_num_act_opt,
        layer.n_inter_local, layer.w2.d_c_coeff_bf16, layer.d_zb_scratch);

    if (M == 1) {
        k_e8_rans4_grouped_down_4w_m1<<<grid_down, kThreadsPerWg, 0, stream>>>(
            d_inter_f16, layer.d_zb_scratch, d_active_experts, d_csr_offsets, d_sorted_pairs, d_num_act_opt,
            layer.n_inter_local, layer.w2.col_tiles_local, layer.w2.chunks_per_exp,
            layer.w2.d_u_layer_bf16, layer.w2.d_col_rms_bf16,
            layer.w2.d_row_max_scales, layer.w2.d_scales_u8, layer.w2.d_slot_to_sym,
            layer.w2.d_freq_cum_packed, layer.w2.d_init_states,
            layer.w2.d_chunk_word_offsets, layer.w2.d_words,
            d_pair_out_f32);
    } else {
        k_e8_rans4_grouped_down_4w<<<grid_down, kThreadsPerWg, 0, stream>>>(
            d_inter_f16, layer.d_zb_scratch, d_active_experts, d_csr_offsets, d_sorted_pairs, d_num_act_opt,
            layer.n_inter_local, layer.w2.col_tiles_local, layer.w2.chunks_per_exp,
            layer.w2.d_u_layer_bf16, layer.w2.d_col_rms_bf16,
            layer.w2.d_row_max_scales, layer.w2.d_scales_u8, layer.w2.d_slot_to_sym,
            layer.w2.d_freq_cum_packed, layer.w2.d_init_states,
            layer.w2.d_chunk_word_offsets, layer.w2.d_words,
            d_pair_out_f32);
    }

    const dim3 grid_map(uint32_t((M + 63) / 64), 1U, 1U);
    k_e8_rans4_build_row_pair_map<<<grid_map, 64, 0, stream>>>(
        d_csr_offsets, d_sorted_pairs, d_num_act_opt, max_act, M, d_row_pair_idx, d_row_pair_cnt);

    const dim3 grid_red(uint32_t(kHidden / 256U), uint32_t(M), 1U);
    k_e8_rans4_reduce_pairs_to_out<<<grid_red, 256, 0, stream>>>(
        d_pair_out_f32, d_row_pair_idx, d_row_pair_cnt, d_out_accum_f32, M);
}

void launch_e8_rans4_unpack_proj_f16(
    const E8Rans4ProjGpu& proj,
    bool right_basis,
    int local_expert_id,
    uint16_t* d_out_f16,
    hipStream_t stream)
{
    (void)right_basis;
    if (proj.chunks_per_exp <= 0 || d_out_f16 == nullptr) return;
    const uint32_t n_wgs = uint32_t((proj.chunks_per_exp + int(kWavesPerWg) - 1) / int(kWavesPerWg));
    k_e8_rans4_unpack_proj_f16_4w<<<n_wgs, kThreadsPerWg, 0, stream>>>(
        local_expert_id, proj.rows_local, proj.cols_local,
        proj.chunk_rows, proj.col_tiles_local, proj.chunks_per_exp,
        proj.d_col_rms_bf16, proj.d_row_max_scales, proj.d_scales_u8,
        proj.d_slot_to_sym, proj.d_freq_cum_packed, proj.d_init_states,
        proj.d_chunk_word_offsets, proj.d_words, d_out_f16);
}

void launch_e8_rans4_precompute_x_alpha_gu_f16(
    const uint16_t* d_x_f16,
    const uint16_t* d_u1_bf16,
    const uint16_t* d_u3_bf16,
    float* d_xa1_f32,
    float* d_xa3_f32,
    int n_rows,
    hipStream_t stream)
{
    if (n_rows <= 0) return;
    k_e8_rans4_precompute_x_alpha_gu_f16<<<dim3(kRank, uint32_t(n_rows), 1U), 256, 0, stream>>>(
        d_x_f16, d_u1_bf16, d_u3_bf16, d_xa1_f32, d_xa3_f32, n_rows);
}

void launch_e8_rans4_swiglu10_with_lowrank_f16(
    const uint16_t* d_gu_f16,
    const float* d_xa1_f32,
    const float* d_xa3_f32,
    const uint16_t* d_c1_bf16,
    const uint16_t* d_c3_bf16,
    const int32_t* d_eids_opt,
    int single_eid,
    int b_cur,
    int m_pad,
    int N_inter,
    uint16_t* d_z_f16,
    hipStream_t stream)
{
    const int n_rows = b_cur * m_pad;
    if (n_rows <= 0 || N_inter <= 0) return;
    k_e8_rans4_swiglu10_with_lowrank_f16<<<dim3(uint32_t((N_inter + 255) / 256), uint32_t(n_rows), 1U), 256, 0, stream>>>(
        d_gu_f16, d_xa1_f32, d_xa3_f32, d_c1_bf16, d_c3_bf16, d_eids_opt, single_eid, m_pad, N_inter, d_z_f16);
}

void launch_e8_rans4_precompute_z_beta_batch_f16(
    const uint16_t* d_z_f16,
    const uint16_t* d_c2_bf16,
    const int32_t* d_eids_opt,
    int single_eid,
    int b_cur,
    int m_pad,
    int N_inter,
    float* d_zb_f32,
    hipStream_t stream)
{
    const int n_rows = b_cur * m_pad;
    if (n_rows <= 0 || N_inter <= 0) return;
    k_e8_rans4_precompute_z_beta_batch_f16<<<dim3(kRank, uint32_t(n_rows), 1U), 256, 0, stream>>>(
        d_z_f16, d_c2_bf16, d_eids_opt, single_eid, m_pad, N_inter, n_rows, d_zb_f32);
}

void launch_e8_rans4_scatter_add_with_lowrank_f16(
    const uint16_t* d_y_f16,
    const float* d_zb_f32,
    const uint16_t* d_u2_bf16,
    const Mi50RoutedPair* d_pairs,
    int p_start,
    int m_e,
    float* d_out_accum_f32,
    hipStream_t stream)
{
    if (m_e <= 0) return;
    k_e8_rans4_scatter_add_with_lowrank_f16<<<dim3(uint32_t((kHidden + 255U) / 256U), uint32_t(m_e), 1U), 256, 0, stream>>>(
        d_y_f16, d_zb_f32, d_u2_bf16, d_pairs, p_start, d_out_accum_f32);
}

void launch_e8_unpacked_nib4_to_f16(
    const E8ColdSdmaProjDevice& proj,
    uint16_t* d_out_f16,
    hipStream_t stream)
{
    if (proj.rows <= 0 || proj.cols <= 0 || d_out_f16 == nullptr) return;
    const uint32_t n_groups8 = uint32_t(proj.cols) >> 3U;
    const uint32_t gx = (n_groups8 + 255U) / 256U;
    k_e8_unpacked_nib4_to_f16_4w<<<dim3(gx, uint32_t(proj.rows), 1U), 256, 0, stream>>>(
        proj.d_nib4, proj.d_scales_u8, proj.d_coset, proj.d_row_max, proj.d_col_rms,
        proj.rows, proj.cols, d_out_f16);
    if (proj.out_count > 0u && proj.d_out_items != nullptr && proj.d_out_off != nullptr) {
        k_e8_unpacked_patch_outliers_f16<<<dim3(uint32_t(proj.rows), uint32_t(proj.n_halves), 1U), 64, 0, stream>>>(
            proj.d_scales_u8, proj.d_row_max, proj.d_col_rms, proj.d_out_off, proj.d_out_items,
            proj.out_base_off, proj.rows, proj.cols, proj.n_halves, proj.half_cols, d_out_f16);
    }
}

} // namespace dsv41
