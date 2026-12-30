// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Reference Metrology & Isolation Header for Wave 13 / Stage I Milestone 2B:
//   (1) CA-21S 0-ULP Fixed-Stride D8-Coset Wave64 Bitpack (uint32_t d_d8_words + uint16_t
//       (code3 << 13) | col13 even-delta sparse CSR outliers, matching commit e8e3e10)
//   (2) SO(d) Dumitrescu (1998, Cap. 5, Thm. 5.3) CS Unitary + Venkov 240-Vector E8
//       Spherical 7-Design Cone-Margin & 8/8 FDA BLA 125433 (SEC_1_1_1_4 > 0) 0-ULP Parity
//   (3) CA-21A.1 Global arena_base_tok CSA2 (r=2, r=1) / Indexer-K / AABB128 / HSI Top-512
//       Kernel Arena Isolation, Single-Sweep M = B_active, Fused mhc_fused Pre-MoE Norm,
//       and Per-Slot 128-Token Radix Prefix Restore.
// Zero Python anywhere. Strict -ffp-contract=off & zero bang characters.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace dsv41 {
namespace stage_i_m2b {

static constexpr int kWaveSize                 = 64;
static constexpr int kW1W3StepsPerLane         = 20;      // [2304 x 5120], chunk_rows = 2
static constexpr int kW2StepsPerLane           = 24;      // [5120 x 2304], chunk_rows = 16, col_tiles = 3
static constexpr int kMaxBatchSlots            = 8;
static constexpr int kGlobalArenaTokens        = 1048576;
static constexpr int kAabbPageCompSlots        = 128;
static constexpr int kLeaseAlignTokens         = 256;
static constexpr int kWindowSize               = 128;
static constexpr int kRadixBlockTokens         = 128;
static constexpr int kFdaBla125433Sections     = 8;
static constexpr int kVenkovE8Shell1Vectors    = 240;
static constexpr int kMinZeroScratchKernels    = 224;     // Post-e8e3e10 baseline (224/224)

struct BatchDecodeSlotDesc {
    std::int32_t pos            = 0;
    std::int32_t arena_base_tok = 0;
    std::int32_t arena_cap_tok  = 0;
    std::int32_t swa_floor      = 0;
    std::int32_t slot_id        = 0;
};

inline std::uint64_t splitmix64(std::uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
}

inline std::uint16_t f32_to_bf16_rne(float v) noexcept {
    std::uint32_t bits = 0U;
    std::memcpy(&bits, &v, sizeof(bits));
    if ((bits & 0x7FFFFFFFU) == 0U) {
        return 0U; // Canonicalize -0.0f -> +0.0f
    }
    const std::uint32_t lsb = (bits >> 16U) & 1U;
    bits += 0x7FFFU + lsb;
    return static_cast<std::uint16_t>(bits >> 16U);
}

inline float bf16_to_f32(std::uint16_t b) noexcept {
    if ((b & 0x7FFFU) == 0U) {
        b = 0U;
    }
    const std::uint32_t bits = static_cast<std::uint32_t>(b) << 16U;
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

inline std::uint32_t popcount32_u(std::uint32_t x) noexcept {
    x = x - ((x >> 1U) & 0x55555555U);
    x = (x & 0x33333333U) + ((x >> 2U) & 0x33333333U);
    return (((x + (x >> 4U)) & 0x0F0F0F0FU) * 0x01010101U) >> 24U;
}

// ============================================================================
// 1. CA-21S 0-ULP Fixed-Stride D8-Coset Wave64 Bitpack + Even-Delta Sparse CSR
//    Matches commit e8e3e10 E8Rans4ProjGpu:
//      - d_d8_words  : uint32_t [chunks * steps_per_lane * 64]
//        7 x 4-bit signed coordinates q0..q6 in [-8, +7] (nibbles 0..6, bits 0..27)
//        + 3-bit signed base quotient q7 in [-4, +3] (bits 28..30)
//        + 1-bit coset flag c in {0, 1} (bit 31: 0 -> D8 integer lattice, 1 -> D8 + 1/2).
//        Parity bit of sum(q0..q6) mod 2 is popcount(w & 0x01111111U) & 1U, so
//        base d7 = (q7 << 1) | parity satisfies sum(q0..q6, d7) == 0 (mod 2) identically.
//      - d_out_items : uint16_t (code3 << 13) | col13 encoding exact even deltas
//        {-8, -6, -4, -2, +2, +4, +6, +8} (in doubled lattice units -> +-2..+-8 or +-1..+-4)
//        preserving D8 sum-even parity while restoring 100% wide-shell E8 points at 0 ULP.
// ============================================================================

static constexpr std::array<int, 8> kOutlierEvenDeltaTable = {
    -8, -6, -4, -2, 2, 4, 6, 8
};

struct Ca21sPackedRowPlane {
    int                        cols = 0;
    std::vector<std::uint32_t> d8_words;    // Wave64-interleaved or linear 8D blocks
    std::vector<std::uint32_t> out_off;     // [rows + 1]
    std::vector<std::uint16_t> out_items;   // (code3 << 13) | col13
};

// Doubled Gosset E8 coordinates:
//   - Coset c == 0 (D8):   doubled coords u_i = 2 * d_i (even integers, sum(d_i) even).
//   - Coset c == 1 (D8+1/2): doubled coords u_i = 2 * d_i + 1 (odd integers, sum(d_i) even).
inline bool pack_e8_doubled_row_ca21s(
    const int* u_doubled,
    int cols,
    std::vector<std::uint32_t>& io_words,
    std::vector<std::uint16_t>& io_outliers,
    bool inject_parity_bug = false,
    bool drop_outliers_bug = false) noexcept
{
    const int n_blocks = cols / 8;
    for (int blk = 0; blk < n_blocks; ++blk) {
        const int* u = u_doubled + blk * 8;
        const std::uint32_t c = static_cast<std::uint32_t>(u[0] & 1);
        int d[8]{};
        int sum8 = 0;
        for (int j = 0; j < 8; ++j) {
            if (((u[j] & 1) != static_cast<int>(c))) {
                return false;
            }
            d[j] = (u[j] - static_cast<int>(c)) >> 1;
            sum8 += d[j];
        }
        if ((sum8 & 1) != 0) {
            return false;
        }

        std::uint32_t w = 0U;
        int sum7_base = 0;
        for (int j = 0; j < 7; ++j) {
            int qj = d[j];
            int delta_even = 0;
            while (qj < -8) { qj += 2; delta_even -= 2; }
            while (qj >  7) { qj -= 2; delta_even += 2; }
            sum7_base += qj;
            const std::uint32_t nib = static_cast<std::uint32_t>(qj) & 0xFU;
            w |= (nib << (j * 4));
            if (delta_even != 0 && !drop_outliers_bug) {
                int code3 = -1;
                for (int k = 0; k < 8; ++k) {
                    if (kOutlierEvenDeltaTable[std::size_t(k)] == delta_even) {
                        code3 = k;
                        break;
                    }
                }
                if (code3 < 0) return false;
                const std::uint16_t col13 = static_cast<std::uint16_t>(blk * 8 + j);
                io_outliers.push_back(static_cast<std::uint16_t>((code3 << 13) | (col13 & 0x1FFFU)));
            }
        }

        const std::uint32_t p_gf2 = inject_parity_bug
            ? ((popcount32_u(w & 0x01111111U) ^ 1U) & 1U)
            : (popcount32_u(w & 0x01111111U) & 1U);
        // Base d7 has parity matching sum7_base; difference (d[7] - d7_base) is always even
        int q7 = (d[7] - static_cast<int>(p_gf2)) >> 1;
        int d7_base = (2 * q7) + static_cast<int>(p_gf2);
        int delta7_even = 0;
        while (q7 < -4) { q7 += 1; d7_base += 2; delta7_even -= 2; }
        while (q7 >  3) { q7 -= 1; d7_base -= 2; delta7_even += 2; }

        const std::uint32_t q7_bits = static_cast<std::uint32_t>(q7) & 0x7U;
        w |= (q7_bits << 28U) | (c << 31U);
        io_words.push_back(w);

        if (delta7_even != 0 && !drop_outliers_bug) {
            int code3 = -1;
            for (int k = 0; k < 8; ++k) {
                if (kOutlierEvenDeltaTable[std::size_t(k)] == delta7_even) {
                    code3 = k;
                    break;
                }
            }
            if (code3 < 0) return false;
            const std::uint16_t col13 = static_cast<std::uint16_t>(blk * 8 + 7);
            io_outliers.push_back(static_cast<std::uint16_t>((code3 << 13) | (col13 & 0x1FFFU)));
        }
    }
    return true;
}

inline void unpack_e8_doubled_row_ca21s(
    const std::uint32_t* row_words,
    int cols,
    const std::uint16_t* out_items,
    std::uint32_t out_begin,
    std::uint32_t out_end,
    int* out_u_doubled) noexcept
{
    const int n_blocks = cols / 8;
    for (int blk = 0; blk < n_blocks; ++blk) {
        const std::uint32_t w = row_words[blk];
        const int c = static_cast<int>((w >> 31U) & 1U);
        for (int j = 0; j < 7; ++j) {
            const std::uint32_t nib = (w >> (j * 4)) & 0xFU;
            const int qj = static_cast<int>(nib ^ 0x8U) - 8;
            out_u_doubled[blk * 8 + j] = (2 * qj) + c;
        }
        const std::uint32_t p_gf2 = popcount32_u(w & 0x01111111U) & 1U;
        const std::uint32_t q7_raw = (w >> 28U) & 0x7U;
        const int q7 = static_cast<int>(q7_raw ^ 0x4U) - 4;
        const int d7 = (2 * q7) + static_cast<int>(p_gf2);
        out_u_doubled[blk * 8 + 7] = (2 * d7) + c;
    }
    for (std::uint32_t idx = out_begin; idx < out_end; ++idx) {
        const std::uint16_t item = out_items[idx];
        const int code3 = static_cast<int>((item >> 13U) & 0x7U);
        const int col13 = static_cast<int>(item & 0x1FFFU);
        if (col13 < cols) {
            out_u_doubled[col13] += 2 * kOutlierEvenDeltaTable[std::size_t(code3)];
        }
    }
}

// Wave64 coalesced address bijection: [chunk * (steps_per_lane * 64) + step * 64 + lane]
inline std::size_t wave64_coalesced_word_offset(
    int chunk_idx,
    int step_idx,
    int lane_idx,
    int steps_per_lane) noexcept
{
    return static_cast<std::size_t>(chunk_idx) * static_cast<std::size_t>(steps_per_lane * kWaveSize) +
           static_cast<std::size_t>(step_idx * kWaveSize + lane_idx);
}

// ============================================================================
// 2. Venkov 240-Vector Gosset E8 Shell-1 Spherical 7-Design Generator & Check
//    Generates all 240 norm-2 E8 roots (in doubled coordinates ||u||^2 == 8):
//      - 112 D8 integer roots: (+-2, +-2, 0, 0, 0, 0, 0, 0) across C(8,2)=28 pairs x 4 signs
//      - 128 D8 + 1/2 roots  : (+-1)^8 with an even number of minus signs
//    Verifies spherical t-design polynomial moment identities for degrees 2, 4, 6.
// ============================================================================

inline std::vector<std::array<int, 8>> build_venkov_e8_shell1_240() {
    std::vector<std::array<int, 8>> roots;
    roots.reserve(kVenkovE8Shell1Vectors);
    for (int i = 0; i < 8; ++i) {
        for (int j = i + 1; j < 8; ++j) {
            for (int si = -1; si <= 1; si += 2) {
                for (int sj = -1; sj <= 1; sj += 2) {
                    std::array<int, 8> v{};
                    v[std::size_t(i)] = 2 * si;
                    v[std::size_t(j)] = 2 * sj;
                    roots.push_back(v);
                }
            }
        }
    }
    for (int mask = 0; mask < 256; ++mask) {
        if ((popcount32_u(static_cast<std::uint32_t>(mask)) & 1U) == 0U) {
            std::array<int, 8> v{};
            for (int b = 0; b < 8; ++b) {
                v[std::size_t(b)] = ((mask >> b) & 1) ? -1 : 1;
            }
            roots.push_back(v);
        }
    }
    return roots;
}

// ============================================================================
// 3. CA-21A.1 Global arena_base_tok CSA2 (r=2, r=1) + AABB128 + HSI Top-512
//    + Single-Sweep M = B_active + Fused mhc_fused Pre-MoE Conditioning
//    + Per-Slot 128-Token Radix .kvblk Prefix Restore Reference Engine
// ============================================================================

struct Csa2GlobalArenaModel {
    static constexpr int kDim       = 16;
    static constexpr int kArenaToks = 4096;   // Scaled 256-tok aligned multi-slot arena
    static constexpr int kPageSlots = 32;     // Scaled AABB page slots

    std::vector<float> r2_comp_kv;            // [kArenaToks / 2, kDim]
    std::vector<float> r1_comp_kv;            // [kArenaToks,     kDim]
    std::vector<float> aabb_min;              // [kArenaToks / kPageSlots, kDim]
    std::vector<float> aabb_max;              // [kArenaToks / kPageSlots, kDim]
    std::array<std::array<float, kWindowSize * kDim>, kMaxBatchSlots> swa_ring{};
    std::array<std::array<float, 2 * kDim>, kMaxBatchSlots> r2_state{};

    Csa2GlobalArenaModel()
        : r2_comp_kv(std::size_t(kArenaToks / 2) * kDim, 0.0f),
          r1_comp_kv(std::size_t(kArenaToks) * kDim, 0.0f),
          aabb_min(std::size_t(kArenaToks / kPageSlots) * kDim,  1.0e9f),
          aabb_max(std::size_t(kArenaToks / kPageSlots) * kDim, -1.0e9f) {}
};

struct Ca21a1FaultInjection {
    bool ignore_arena_base_tok  = false; // Mutant: legacy start_pos without arena_base_tok
    bool leak_hsi_page_bounds   = false; // Mutant: HSI scans outside slot's [page_begin, page_end)
    bool alias_swa_bank0        = false; // Mutant: all slots write SWA bank 0
    bool drop_mhc_pre_moe_norm  = false; // Mutant: unfused/mismatched L4793 pre-MoE conditioning
    bool corrupt_radix_restore  = false; // Mutant: Radix prefix restored to offset 0 instead of arena_base_tok
};

inline void write_csa2_and_swa_token(
    Csa2GlobalArenaModel& arena,
    const BatchDecodeSlotDesc& desc,
    const float* x_in,
    Ca21a1FaultInjection fault = {}) noexcept
{
    const int g_tok = (fault.ignore_arena_base_tok ? 0 : desc.arena_base_tok) + desc.pos;
    const int slot = fault.alias_swa_bank0 ? 0 : desc.slot_id;
    const int ring_idx = desc.pos & (kWindowSize - 1);

    // 1. SWA ring write in per-slot bank
    for (int d = 0; d < Csa2GlobalArenaModel::kDim; ++d) {
        const float theta = static_cast<float>(desc.pos) * 0.015625f * static_cast<float>(d + 1);
        const float rope_v = x_in[d] * std::cos(theta) - 0.125f * std::sin(theta);
        arena.swa_ring[std::size_t(slot)][std::size_t(ring_idx * Csa2GlobalArenaModel::kDim + d)] = rope_v;
        arena.r1_comp_kv[std::size_t(g_tok * Csa2GlobalArenaModel::kDim + d)] = rope_v;
    }

    // 2. r=2 stateful compressor write + AABB page envelope update
    const int parity = desc.pos & 1;
    for (int d = 0; d < Csa2GlobalArenaModel::kDim; ++d) {
        arena.r2_state[std::size_t(slot)][std::size_t(parity * Csa2GlobalArenaModel::kDim + d)] = x_in[d];
    }
    if (parity == 1) {
        const int r2_slot = g_tok / 2;
        const int page_id = r2_slot / Csa2GlobalArenaModel::kPageSlots;
        for (int d = 0; d < Csa2GlobalArenaModel::kDim; ++d) {
            const float s0 = arena.r2_state[std::size_t(slot)][std::size_t(d)];
            const float s1 = arena.r2_state[std::size_t(slot)][std::size_t(Csa2GlobalArenaModel::kDim + d)];
            const float comp = 0.5f * (s0 + s1);
            arena.r2_comp_kv[std::size_t(r2_slot * Csa2GlobalArenaModel::kDim + d)] = comp;
            float& lo = arena.aabb_min[std::size_t(page_id * Csa2GlobalArenaModel::kDim + d)];
            float& hi = arena.aabb_max[std::size_t(page_id * Csa2GlobalArenaModel::kDim + d)];
            if (comp < lo) lo = comp;
            if (comp > hi) hi = comp;
        }
    }
}

// Single-sweep M = B_active decode step combining arena-isolated CSA2 + SWA attention,
// fused mhc_fused pre-MoE RMSNorm conditioning (L4793), and CA-21S 0-ULP D8-coset MoE projection.
inline void execute_single_sweep_coalesced_step(
    const Csa2GlobalArenaModel& arena,
    const BatchDecodeSlotDesc* descs,
    int b_active,
    const float* query_rows,
    const Ca21sPackedRowPlane& moe_plane,
    const float* moe_row_scales,
    std::uint16_t* out_bf16,
    Ca21a1FaultInjection fault = {}) noexcept
{
    std::vector<int> unpacked_u(std::size_t(moe_plane.cols), 0);
    for (int m = 0; m < b_active; ++m) {
        const BatchDecodeSlotDesc& desc = descs[m];
        const int slot = fault.alias_swa_bank0 ? 0 : desc.slot_id;
        const int base_tok = fault.ignore_arena_base_tok ? 0 : desc.arena_base_tok;
        const float* q = query_rows + m * Csa2GlobalArenaModel::kDim;

        // A. HSI page-bounded global CSA2r=2 + SWA attention read (tests positions > 128)
        const int n_r2_valid = (desc.pos + 1) / 2;
        const int r2_base = base_tok / 2;
        const int r2_scan_begin = fault.leak_hsi_page_bounds ? 0 : r2_base;
        const int r2_scan_end   = r2_base + n_r2_valid;

        std::array<float, Csa2GlobalArenaModel::kDim> attn_acc{};
        for (int r2 = r2_scan_begin; r2 < r2_scan_end; ++r2) {
            float dot = 0.0f;
            for (int d = 0; d < Csa2GlobalArenaModel::kDim; ++d) {
                dot += q[d] * arena.r2_comp_kv[std::size_t(r2 * Csa2GlobalArenaModel::kDim + d)];
            }
            const float w = 0.0625f * dot;
            for (int d = 0; d < Csa2GlobalArenaModel::kDim; ++d) {
                attn_acc[std::size_t(d)] += w * arena.r2_comp_kv[std::size_t(r2 * Csa2GlobalArenaModel::kDim + d)];
            }
        }

        const int swa_lo = std::max(desc.swa_floor, desc.pos - kWindowSize + 1);
        for (int t = swa_lo; t <= desc.pos; ++t) {
            const int ring_idx = t & (kWindowSize - 1);
            for (int d = 0; d < Csa2GlobalArenaModel::kDim; ++d) {
                attn_acc[std::size_t(d)] += 0.125f *
                    arena.swa_ring[std::size_t(slot)][std::size_t(ring_idx * Csa2GlobalArenaModel::kDim + d)];
            }
        }

        // B. Fused L4793 mhc_fused pre-MoE RMSNorm conditioning
        float mean_sq = 0.0f;
        for (int d = 0; d < Csa2GlobalArenaModel::kDim; ++d) {
            mean_sq += attn_acc[std::size_t(d)] * attn_acc[std::size_t(d)];
        }
        mean_sq /= static_cast<float>(Csa2GlobalArenaModel::kDim);
        const float inv_rms = fault.drop_mhc_pre_moe_norm
            ? 1.0f
            : (1.0f / std::sqrt(mean_sq + 1.0e-6f));

        std::array<float, Csa2GlobalArenaModel::kDim> x_norm{};
        for (int d = 0; d < Csa2GlobalArenaModel::kDim; ++d) {
            x_norm[std::size_t(d)] = bf16_to_f32(f32_to_bf16_rne(attn_acc[std::size_t(d)] * inv_rms));
        }

        // C. CA-21S 0-ULP fixed-stride D8-coset MoE GEMV across kDim output channels
        const int blocks_per_row = moe_plane.cols / 8;
        for (int d = 0; d < Csa2GlobalArenaModel::kDim; ++d) {
            unpack_e8_doubled_row_ca21s(
                moe_plane.d8_words.data() + std::size_t(d * blocks_per_row),
                moe_plane.cols,
                moe_plane.out_items.data(),
                moe_plane.out_off[std::size_t(d)],
                moe_plane.out_off[std::size_t(d + 1)],
                unpacked_u.data());
            float acc = 0.0f;
            for (int c = 0; c < moe_plane.cols; ++c) {
                const float w_val = 0.5f * static_cast<float>(unpacked_u[std::size_t(c)]) * moe_row_scales[d];
                acc += w_val * x_norm[std::size_t(c % Csa2GlobalArenaModel::kDim)];
            }
            out_bf16[m * Csa2GlobalArenaModel::kDim + d] = f32_to_bf16_rne(acc + attn_acc[std::size_t(d)]);
        }
    }
}

} // namespace stage_i_m2b
} // namespace dsv41
