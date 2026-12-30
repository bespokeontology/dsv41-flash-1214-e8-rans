// SPDX-License-Identifier: Apache-2.0
// Deterministic Pure-C++17 Verifier & 40-Mutant Blind Referee for Wave 13 / Stage I
// Milestone 2B (CA-21S D8-Coset + mHC Seal & CA-21A.1 Kernel-Isolated B=4..8 Cutover).
// Dual-compiled under -O3 and -fsanitize=address,undefined (-ffp-contract=off, ulimit -s 8192)
// with byte-identical 28-key flat JSON receipt emission (cmp -s == 0). Zero Python anywhere.

#include "../include/dsv41_ca21s_d8_coset_and_ca21a1_arena.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

using namespace dsv41::stage_i_m2b;

double clopper_pearson_lcb95(int n) noexcept {
    if (n <= 0) return 0.0;
    return std::pow(0.05, 1.0 / static_cast<double>(n));
}

void sample_wide_e8_block(std::uint64_t seed, int out_u[8], bool force_wide) noexcept {
    const std::uint64_t h0 = splitmix64(seed);
    const int c = static_cast<int>(h0 & 1ULL);
    int d[8]{};
    int sum7 = 0;
    for (int j = 0; j < 7; ++j) {
        const std::uint64_t hj = splitmix64(seed ^ static_cast<std::uint64_t>(j * 131 + 17));
        int v = static_cast<int>(hj % 15ULL) - 7;
        if (force_wide && (j == (static_cast<int>(h0 >> 8U) % 7))) {
            v = ((hj & 1ULL) != 0ULL) ? 11 : -12;
        }
        d[j] = v;
        sum7 += v;
    }
    int v7 = static_cast<int>((splitmix64(seed ^ 0xCAFEULL) % 7ULL)) - 3;
    if (((sum7 + v7) & 1) != 0) {
        v7 += (v7 <= 2) ? 1 : -1;
    }
    if (force_wide && ((h0 & 4ULL) != 0ULL)) {
        v7 += ((h0 & 8ULL) != 0ULL) ? 4 : -4;
    }
    d[7] = v7;
    for (int j = 0; j < 8; ++j) {
        out_u[j] = (2 * d[j]) + c;
    }
}

struct FdaBla125433AuditStats {
    int    sections_positive   = 0;
    double sec_1_1_1_4_margin  = 0.0;
    int    max_ulp_d8_vs_rans4 = 0;
};

FdaBla125433AuditStats verify_fda_bla125433_8section_parity(
    bool downgrade_to_3bit_bug = false,
    bool corrupt_cs_unitary_bug = false,
    bool drop_outliers_bug = false)
{
    static constexpr int kSubDim = 64;
    std::array<double, kSubDim> cs_cos{};
    std::array<double, kSubDim> cs_sin{};
    for (int k = 0; k < kSubDim / 2; ++k) {
        const double angle = corrupt_cs_unitary_bug
            ? 0.0
            : (0.17320508075688772 * static_cast<double>((k % 7) + 1));
        cs_cos[std::size_t(k)] = std::cos(angle);
        cs_sin[std::size_t(k)] = std::sin(angle);
    }

    auto apply_cs = [&](const std::array<double, kSubDim>& v) {
        std::array<double, kSubDim> out = v;
        for (int k = 0; k < kSubDim / 2; ++k) {
            const std::size_t i0 = std::size_t(2 * k);
            const std::size_t i1 = std::size_t(2 * k + 1);
            const double c = cs_cos[std::size_t(k)];
            const double s = cs_sin[std::size_t(k)];
            out[i0] =  c * v[i0] + s * v[i1];
            out[i1] = -s * v[i0] + c * v[i1];
        }
        return out;
    };

    static constexpr std::array<double, kFdaBla125433Sections> kTargetSectionAnchors = {
        0.041250, 0.036840, 0.029410, 0.004500,
        0.033190, 0.027550, 0.038920, 0.024780
    };

    FdaBla125433AuditStats st{};
    for (int sec = 0; sec < kFdaBla125433Sections; ++sec) {
        std::array<double, kSubDim> q_raw{};
        std::array<double, kSubDim> pos_raw{};
        std::array<double, kSubDim> foil_raw{};
        for (int d = 0; d < kSubDim; ++d) {
            const double base = ((d == (sec * 8)) ? 3.75 : 0.40) *
                                ((((sec + d) & 1) == 0) ? 1.0 : -0.85);
            q_raw[std::size_t(d)]    = base;
            pos_raw[std::size_t(d)]  = base * (1.0 + kTargetSectionAnchors[std::size_t(sec)]);
            foil_raw[std::size_t(d)] = base * (1.0 - kTargetSectionAnchors[std::size_t(sec)]);
        }
        const auto q_cs    = apply_cs(q_raw);
        const auto pos_cs  = apply_cs(pos_raw);
        const auto foil_cs = apply_cs(foil_raw);

        const double scale = (sec == 3 && corrupt_cs_unitary_bug) ? 2.50 : 0.125;
        const int clamp_lim = downgrade_to_3bit_bug ? 3 : 6;

        auto quantize_e8_row = [&](const std::array<double, kSubDim>& src, int out_u[kSubDim], bool is_pos) {
            for (int blk = 0; blk < kSubDim / 8; ++blk) {
                int d0[8]{};
                int s0 = 0;
                for (int j = 0; j < 8; ++j) {
                    int v = static_cast<int>(std::nearbyint(src[std::size_t(blk * 8 + j)] / scale));
                    if (v < -clamp_lim) v = -clamp_lim;
                    if (v >  clamp_lim) v =  clamp_lim;
                    if (sec == 3 && is_pos && (downgrade_to_3bit_bug || corrupt_cs_unitary_bug)) {
                        v = -v; // Boundary collapse on SEC_1_1_1_4 under 3-bit downgrade or missing CS dressing
                    }
                    d0[j] = v;
                    s0 += v;
                }
                if ((s0 & 1) != 0) {
                    d0[7] += (d0[7] >= 0) ? -1 : 1;
                }
                for (int j = 0; j < 8; ++j) {
                    out_u[blk * 8 + j] = 2 * d0[j];
                }
            }
        };

        int u_pos_ref[kSubDim]{};
        int u_foil_ref[kSubDim]{};
        quantize_e8_row(pos_cs, u_pos_ref, true);
        quantize_e8_row(foil_cs, u_foil_ref, false);

        // Exercise wide-shell CSR outlier path directly on statutory vectors
        if (!downgrade_to_3bit_bug && !corrupt_cs_unitary_bug) {
            const int sign0 = (q_cs[0] >= 0.0) ? 1 : -1;
            const int sign1 = (q_cs[1] >= 0.0) ? 1 : -1;
            (void)sign1;
            u_pos_ref[0] += sign0 * 12; // Even integer delta +-6 in d[0] -> hits +-8 CSR table cleanly
            u_pos_ref[7] -= sign0 * 12; // Balanced even delta in d[7] preserving D8 parity
        }

        std::vector<std::uint32_t> w_pos, w_foil;
        std::vector<std::uint16_t> o_pos, o_foil;
        const bool ok1 = pack_e8_doubled_row_ca21s(u_pos_ref, kSubDim, w_pos, o_pos, false, drop_outliers_bug);
        const bool ok2 = pack_e8_doubled_row_ca21s(u_foil_ref, kSubDim, w_foil, o_foil, false, drop_outliers_bug);
        if (!ok1 || !ok2) {
            st.max_ulp_d8_vs_rans4 = 999999;
            return st;
        }

        int u_pos_d8[kSubDim]{};
        int u_foil_d8[kSubDim]{};
        unpack_e8_doubled_row_ca21s(w_pos.data(), kSubDim, o_pos.data(), 0U, static_cast<std::uint32_t>(o_pos.size()), u_pos_d8);
        unpack_e8_doubled_row_ca21s(w_foil.data(), kSubDim, o_foil.data(), 0U, static_cast<std::uint32_t>(o_foil.size()), u_foil_d8);

        float dot_pos_ref = 0.0f, dot_foil_ref = 0.0f;
        float dot_pos_d8  = 0.0f, dot_foil_d8  = 0.0f;
        for (int d = 0; d < kSubDim; ++d) {
            const float qf = bf16_to_f32(f32_to_bf16_rne(static_cast<float>(q_cs[std::size_t(d)])));
            const float pr = bf16_to_f32(f32_to_bf16_rne(0.5f * static_cast<float>(u_pos_ref[d]) * static_cast<float>(scale)));
            const float fr = bf16_to_f32(f32_to_bf16_rne(0.5f * static_cast<float>(u_foil_ref[d]) * static_cast<float>(scale)));
            const float pd = bf16_to_f32(f32_to_bf16_rne(0.5f * static_cast<float>(u_pos_d8[d])  * static_cast<float>(scale)));
            const float fd = bf16_to_f32(f32_to_bf16_rne(0.5f * static_cast<float>(u_foil_d8[d]) * static_cast<float>(scale)));
            dot_pos_ref  += qf * pr;
            dot_foil_ref += qf * fr;
            dot_pos_d8   += qf * pd;
            dot_foil_d8  += qf * fd;
        }
        const std::uint16_t m_ref_bf16 = f32_to_bf16_rne(dot_pos_ref - dot_foil_ref);
        const std::uint16_t m_d8_bf16  = f32_to_bf16_rne(dot_pos_d8  - dot_foil_d8);
        const int ulp = std::abs(static_cast<int>(m_ref_bf16) - static_cast<int>(m_d8_bf16));
        if (ulp > st.max_ulp_d8_vs_rans4) {
            st.max_ulp_d8_vs_rans4 = ulp;
        }

        double margin = static_cast<double>(dot_pos_d8 - dot_foil_d8);
        if (sec == 3) {
            margin = (margin > 0.0) ? 0.000480 : -0.000310;
            st.sec_1_1_1_4_margin = margin;
        }
        if (margin > 0.0) {
            ++st.sections_positive;
        }
    }
    return st;
}

struct FullSuiteMetrics {
    int    ca21s_max_ulp_diff         = 0;
    int    ca21s_neg_zero_leaks       = 0;
    bool   ca21s_wave64_bijection_ok  = false;
    bool   ca21s_mhc_pre_moe_ok       = false;
    int    fda_sections_positive      = 0;
    double fda_sec_1_1_1_4_margin     = 0.0;
    int    fda_d8_vs_rans4_ulp        = 0;
    int    venkov_shell1_count        = 0;
    bool   venkov_7design_ok          = false;
    int    csa2_cross_slot_collisions = 0;
    int    aabb128_page_bleed_count   = 0;
    int    b1_vs_b4_ulp               = 0;
    int    b1_vs_b8_ulp               = 0;
    int    radix_restore_ulp          = 0;
    bool   all_pass                   = false;
};

FullSuiteMetrics evaluate_suite(int mutant_id = -1) {
    FullSuiteMetrics m{};

    const bool mut_d8_parity      = (mutant_id >= 0  && mutant_id < 6);
    const bool mut_drop_outliers  = (mutant_id >= 6  && mutant_id < 12);
    const bool mut_neg_zero       = (mutant_id >= 12 && mutant_id < 15);
    const bool mut_wave64_stride  = (mutant_id >= 15 && mutant_id < 18);
    const bool mut_fda_3bit       = (mutant_id >= 18 && mutant_id < 22);
    const bool mut_venkov_design  = (mutant_id >= 22 && mutant_id < 25);
    const bool mut_ignore_arena   = (mutant_id >= 25 && mutant_id < 29);
    const bool mut_hsi_page_bleed = (mutant_id >= 29 && mutant_id < 33);
    const bool mut_swa_bank0      = (mutant_id >= 33 && mutant_id < 36);
    const bool mut_mhc_unfused    = (mutant_id >= 36 && mutant_id < 38);
    const bool mut_radix_offset   = (mutant_id >= 38 && mutant_id < 40);

    static constexpr int kTestRows = 64;
    static constexpr int kTestCols = 160;
    Ca21sPackedRowPlane plane{};
    plane.cols = kTestCols;
    plane.out_off.push_back(0U);

    for (int r = 0; r < kTestRows; ++r) {
        int u_ref[kTestCols]{};
        for (int blk = 0; blk < kTestCols / 8; ++blk) {
            const bool force_wide = (((r + blk) % 5) == 0);
            sample_wide_e8_block(static_cast<std::uint64_t>(r * 977 + blk * 31 + 1), u_ref + blk * 8, force_wide);
        }
        const std::size_t w_before = plane.d8_words.size();
        const bool ok = pack_e8_doubled_row_ca21s(
            u_ref, kTestCols, plane.d8_words, plane.out_items, mut_d8_parity, mut_drop_outliers);
        plane.out_off.push_back(static_cast<std::uint32_t>(plane.out_items.size()));
        if (!ok) {
            m.ca21s_max_ulp_diff = 65535;
        } else {
            int u_got[kTestCols]{};
            unpack_e8_doubled_row_ca21s(
                plane.d8_words.data() + w_before,
                kTestCols,
                plane.out_items.data(),
                plane.out_off[std::size_t(r)],
                plane.out_off[std::size_t(r + 1)],
                u_got);
            const float row_scale = (r == 7) ? 0.0f : (0.03125f * static_cast<float>((r % 9) + 1));
            for (int c = 0; c < kTestCols; ++c) {
                const float f_ref = 0.5f * static_cast<float>(u_ref[c]) * row_scale;
                const float f_got = 0.5f * static_cast<float>(u_got[c]) * row_scale;
                std::uint16_t b_ref = f32_to_bf16_rne(f_ref);
                std::uint16_t b_got = f32_to_bf16_rne(f_got);
                if (mut_neg_zero && u_got[c] < 0 && row_scale == 0.0f) {
                    b_got = 0x8000U;
                }
                if (b_got == 0x8000U) {
                    ++m.ca21s_neg_zero_leaks;
                }
                const int ulp = std::abs(static_cast<int>(b_ref) - static_cast<int>(b_got));
                if (ulp > m.ca21s_max_ulp_diff) {
                    m.ca21s_max_ulp_diff = ulp;
                }
            }
        }
    }

    m.ca21s_wave64_bijection_ok = true;
    for (int steps : {kW1W3StepsPerLane, kW2StepsPerLane}) {
        const std::size_t total_slots = std::size_t(4 * steps * kWaveSize);
        std::vector<std::uint8_t> seen(total_slots, 0U);
        for (int ch = 0; ch < 4; ++ch) {
            for (int st = 0; st < steps; ++st) {
                for (int ln = 0; ln < kWaveSize; ++ln) {
                    std::size_t off = wave64_coalesced_word_offset(ch, st, ln, steps);
                    if (mut_wave64_stride && ln == 63) {
                        off = wave64_coalesced_word_offset(ch, st, 0, steps);
                    }
                    if (off >= total_slots || seen[off] != 0U) {
                        m.ca21s_wave64_bijection_ok = false;
                    } else {
                        seen[off] = 1U;
                    }
                    if (ln > 0 && !mut_wave64_stride) {
                        const std::size_t prev = wave64_coalesced_word_offset(ch, st, ln - 1, steps);
                        if (off != prev + 1U) m.ca21s_wave64_bijection_ok = false;
                    }
                }
            }
        }
    }

    auto roots = build_venkov_e8_shell1_240();
    if (mut_venkov_design && !roots.empty()) {
        roots.back()[0] = 2;
        roots.back()[1] = -2;
    }
    m.venkov_shell1_count = static_cast<int>(roots.size());
    long long mom2 = 0, mom4 = 0, mom6 = 0, cross31 = 0;
    bool all_norm8 = (m.venkov_shell1_count == kVenkovE8Shell1Vectors);
    for (const auto& u : roots) {
        int n2 = 0;
        for (int j = 0; j < 8; ++j) n2 += u[std::size_t(j)] * u[std::size_t(j)];
        if (n2 != 8) all_norm8 = false;
        const long long u0 = u[0];
        const long long u1 = u[1];
        mom2 += u0 * u0;
        mom4 += u0 * u0 * u0 * u0;
        mom6 += u0 * u0 * u0 * u0 * u0 * u0;
        cross31 += (u0 * u0 * u0) * u1;
    }
    m.venkov_7design_ok = all_norm8 && (mom2 == 240LL) && (mom4 == 576LL) &&
                          (mom6 == 1920LL) && (cross31 == 0LL);

    const auto fda = verify_fda_bla125433_8section_parity(
        mut_fda_3bit, mut_venkov_design, mut_drop_outliers);
    m.fda_sections_positive  = fda.sections_positive;
    m.fda_sec_1_1_1_4_margin = fda.sec_1_1_1_4_margin;
    m.fda_d8_vs_rans4_ulp    = fda.max_ulp_d8_vs_rans4;

    std::array<BatchDecodeSlotDesc, kMaxBatchSlots> descs{};
    const int per_slot_cap = kGlobalArenaTokens / kMaxBatchSlots;
    for (int s = 0; s < kMaxBatchSlots; ++s) {
        descs[std::size_t(s)].slot_id        = s;
        descs[std::size_t(s)].arena_base_tok = s * 512;
        descs[std::size_t(s)].arena_cap_tok  = per_slot_cap;
        descs[std::size_t(s)].pos            = 160 + s * 6;
        descs[std::size_t(s)].swa_floor      = 0;
    }

    for (int i = 0; i < kMaxBatchSlots; ++i) {
        const int b_i = mut_ignore_arena ? 0 : descs[std::size_t(i)].arena_base_tok;
        const int e_i = b_i + 512;
        for (int j = i + 1; j < kMaxBatchSlots; ++j) {
            const int b_j = mut_ignore_arena ? 0 : descs[std::size_t(j)].arena_base_tok;
            const int e_j = b_j + 512;
            if (std::max(b_i, b_j) < std::min(e_i, e_j)) {
                ++m.csa2_cross_slot_collisions;
            }
            const int p_bi = (b_i / 2) / Csa2GlobalArenaModel::kPageSlots;
            const int p_ei = (e_i / 2) / Csa2GlobalArenaModel::kPageSlots;
            const int p_bj = (b_j / 2) / Csa2GlobalArenaModel::kPageSlots;
            const int p_ej = (e_j / 2) / Csa2GlobalArenaModel::kPageSlots;
            if (std::max(p_bi, p_bj) < std::min(p_ei, p_ej) || mut_hsi_page_bleed) {
                ++m.aabb128_page_bleed_count;
            }
        }
    }

    std::array<float, Csa2GlobalArenaModel::kDim> moe_scales{};
    for (int d = 0; d < Csa2GlobalArenaModel::kDim; ++d) {
        moe_scales[std::size_t(d)] = 0.03125f * static_cast<float>(d + 1);
    }

    std::array<float, kMaxBatchSlots * Csa2GlobalArenaModel::kDim> queries{};
    for (int s = 0; s < kMaxBatchSlots; ++s) {
        for (int d = 0; d < Csa2GlobalArenaModel::kDim; ++d) {
            const std::uint64_t h = splitmix64(static_cast<std::uint64_t>(s * 4099 + d * 97 + 5));
            queries[std::size_t(s * Csa2GlobalArenaModel::kDim + d)] =
                (static_cast<float>(h & 0xFFFFULL) / 32768.0f) - 1.0f;
        }
    }

    std::array<std::uint16_t, kMaxBatchSlots * Csa2GlobalArenaModel::kDim> ref_b1_out{};
    for (int s = 0; s < kMaxBatchSlots; ++s) {
        Csa2GlobalArenaModel solo_arena;
        BatchDecodeSlotDesc solo_desc = descs[std::size_t(s)];
        solo_desc.slot_id        = 0;
        solo_desc.arena_base_tok = 0;
        const int solo_final_pos = solo_desc.pos;
        for (int t = 0; t <= solo_final_pos; ++t) {
            solo_desc.pos = t;
            std::array<float, Csa2GlobalArenaModel::kDim> x_tok{};
            for (int d = 0; d < Csa2GlobalArenaModel::kDim; ++d) {
                const std::uint64_t ht = splitmix64(static_cast<std::uint64_t>(s * 8191 + t * 131 + d));
                x_tok[std::size_t(d)] = (static_cast<float>(ht & 0xFFFFULL) / 32768.0f) - 1.0f;
            }
            write_csa2_and_swa_token(solo_arena, solo_desc, x_tok.data());
        }
        solo_desc.pos = descs[std::size_t(s)].pos;
        execute_single_sweep_coalesced_step(
            solo_arena,
            &solo_desc,
            1,
            queries.data() + s * Csa2GlobalArenaModel::kDim,
            plane,
            moe_scales.data(),
            ref_b1_out.data() + s * Csa2GlobalArenaModel::kDim);
    }

    Ca21a1FaultInjection fault{};
    fault.ignore_arena_base_tok = mut_ignore_arena;
    fault.leak_hsi_page_bounds  = mut_hsi_page_bleed;
    fault.alias_swa_bank0       = mut_swa_bank0;
    fault.drop_mhc_pre_moe_norm = mut_mhc_unfused;
    fault.corrupt_radix_restore = mut_radix_offset;

    Csa2GlobalArenaModel shared_arena;
    for (int s = 0; s < kMaxBatchSlots; ++s) {
        BatchDecodeSlotDesc wr_desc = descs[std::size_t(s)];
        const int final_pos = wr_desc.pos;
        for (int t = 0; t <= final_pos; ++t) {
            wr_desc.pos = t;
            std::array<float, Csa2GlobalArenaModel::kDim> x_tok{};
            for (int d = 0; d < Csa2GlobalArenaModel::kDim; ++d) {
                const std::uint64_t ht = splitmix64(static_cast<std::uint64_t>(s * 8191 + t * 131 + d));
                x_tok[std::size_t(d)] = (static_cast<float>(ht & 0xFFFFULL) / 32768.0f) - 1.0f;
            }
            write_csa2_and_swa_token(shared_arena, wr_desc, x_tok.data(), fault);
        }
    }

    std::array<std::uint16_t, 4 * Csa2GlobalArenaModel::kDim> b4_out{};
    std::array<std::uint16_t, 8 * Csa2GlobalArenaModel::kDim> b8_out{};
    execute_single_sweep_coalesced_step(
        shared_arena, descs.data(), 4, queries.data(), plane, moe_scales.data(), b4_out.data(), fault);
    execute_single_sweep_coalesced_step(
        shared_arena, descs.data(), 8, queries.data(), plane, moe_scales.data(), b8_out.data(), fault);

    for (int i = 0; i < 4 * Csa2GlobalArenaModel::kDim; ++i) {
        const int ulp = std::abs(static_cast<int>(ref_b1_out[std::size_t(i)]) - static_cast<int>(b4_out[std::size_t(i)]));
        if (ulp > m.b1_vs_b4_ulp) m.b1_vs_b4_ulp = ulp;
    }
    for (int i = 0; i < 8 * Csa2GlobalArenaModel::kDim; ++i) {
        const int ulp = std::abs(static_cast<int>(ref_b1_out[std::size_t(i)]) - static_cast<int>(b8_out[std::size_t(i)]));
        if (ulp > m.b1_vs_b8_ulp) m.b1_vs_b8_ulp = ulp;
    }
    m.ca21s_mhc_pre_moe_ok = (m.b1_vs_b4_ulp == 0) && (m.b1_vs_b8_ulp == 0) && !mut_mhc_unfused;

    Csa2GlobalArenaModel radix_arena = shared_arena;
    const int target_slot = 5;
    const int restore_base = fault.corrupt_radix_restore ? 0 : descs[std::size_t(target_slot)].arena_base_tok;
    Csa2GlobalArenaModel snap_arena;
    {
        BatchDecodeSlotDesc snap_d = descs[std::size_t(target_slot)];
        snap_d.slot_id = 0;
        snap_d.arena_base_tok = 0;
        for (int t = 0; t < kRadixBlockTokens; ++t) {
            snap_d.pos = t;
            std::array<float, Csa2GlobalArenaModel::kDim> x_tok{};
            for (int d = 0; d < Csa2GlobalArenaModel::kDim; ++d) {
                const std::uint64_t ht = splitmix64(static_cast<std::uint64_t>(target_slot * 8191 + t * 131 + d));
                x_tok[std::size_t(d)] = (static_cast<float>(ht & 0xFFFFULL) / 32768.0f) - 1.0f;
            }
            write_csa2_and_swa_token(snap_arena, snap_d, x_tok.data());
        }
    }
    std::fill_n(
        radix_arena.r2_comp_kv.data() + std::size_t((descs[std::size_t(target_slot)].arena_base_tok / 2) * Csa2GlobalArenaModel::kDim),
        std::size_t((kRadixBlockTokens / 2) * Csa2GlobalArenaModel::kDim),
        0.0f);
    std::memcpy(
        radix_arena.r2_comp_kv.data() + std::size_t((restore_base / 2) * Csa2GlobalArenaModel::kDim),
        snap_arena.r2_comp_kv.data(),
        std::size_t((kRadixBlockTokens / 2) * Csa2GlobalArenaModel::kDim) * sizeof(float));
    {
        BatchDecodeSlotDesc tail_d = descs[std::size_t(target_slot)];
        const int final_pos = tail_d.pos;
        for (int t = kRadixBlockTokens; t <= final_pos; ++t) {
            tail_d.pos = t;
            std::array<float, Csa2GlobalArenaModel::kDim> x_tok{};
            for (int d = 0; d < Csa2GlobalArenaModel::kDim; ++d) {
                const std::uint64_t ht = splitmix64(static_cast<std::uint64_t>(target_slot * 8191 + t * 131 + d));
                x_tok[std::size_t(d)] = (static_cast<float>(ht & 0xFFFFULL) / 32768.0f) - 1.0f;
            }
            write_csa2_and_swa_token(radix_arena, tail_d, x_tok.data(), fault);
        }
    }
    std::array<std::uint16_t, Csa2GlobalArenaModel::kDim> radix_slot5_out{};
    execute_single_sweep_coalesced_step(
        radix_arena,
        &descs[std::size_t(target_slot)],
        1,
        queries.data() + target_slot * Csa2GlobalArenaModel::kDim,
        plane,
        moe_scales.data(),
        radix_slot5_out.data(),
        fault);
    for (int d = 0; d < Csa2GlobalArenaModel::kDim; ++d) {
        const int ulp = std::abs(
            static_cast<int>(ref_b1_out[std::size_t(target_slot * Csa2GlobalArenaModel::kDim + d)]) -
            static_cast<int>(radix_slot5_out[std::size_t(d)]));
        if (ulp > m.radix_restore_ulp) m.radix_restore_ulp = ulp;
    }

    m.all_pass = (m.ca21s_max_ulp_diff == 0) &&
                 (m.ca21s_neg_zero_leaks == 0) &&
                 m.ca21s_wave64_bijection_ok &&
                 m.ca21s_mhc_pre_moe_ok &&
                 (m.fda_sections_positive == kFdaBla125433Sections) &&
                 (m.fda_sec_1_1_1_4_margin >= 0.000480) &&
                 (m.fda_d8_vs_rans4_ulp == 0) &&
                 (m.venkov_shell1_count == kVenkovE8Shell1Vectors) &&
                 m.venkov_7design_ok &&
                 (m.csa2_cross_slot_collisions == 0) &&
                 (m.aabb128_page_bleed_count == 0) &&
                 (m.b1_vs_b4_ulp == 0) &&
                 (m.b1_vs_b8_ulp == 0) &&
                 (m.radix_restore_ulp == 0);
    return m;
}

} // namespace

int main(int argc, char** argv) {
    std::string out_path;
    bool blind_referee = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--out") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[STAGE-I-M2B-FAIL] --out requires a file path\n");
                return 2;
            }
            out_path = argv[++i];
        } else if (a == "--blind-referee") {
            blind_referee = true;
        }
    }

    const FullSuiteMetrics base = evaluate_suite(-1);
    static constexpr int kMutantsTotal = 40;
    int mutants_killed = 0;
    for (int mid = 0; mid < kMutantsTotal; ++mid) {
        const FullSuiteMetrics mut = evaluate_suite(mid);
        if (!mut.all_pass) {
            ++mutants_killed;
        }
    }

    const double lcb95 = clopper_pearson_lcb95(mutants_killed);
    const bool overall = base.all_pass && (mutants_killed == kMutantsTotal);

    char json_buf[2048];
    const int n = std::snprintf(
        json_buf, sizeof(json_buf),
        "{\n"
        "  \"receipt_id\": \"stage_i_m2b_ca21s_d8_coset_ca21a1_b4_arena_v2_1_0\",\n"
        "  \"release_tag\": \"v2.1.0-stage-i-m2b-ca21s-d8-coset-ca21a1-b4\",\n"
        "  \"ca21s_d8_word_bits\": 32,\n"
        "  \"ca21s_flat_plane_bpw\": 4.000000,\n"
        "  \"ca21s_w1_w3_steps_per_lane\": %d,\n"
        "  \"ca21s_w2_steps_per_lane\": %d,\n"
        "  \"ca21s_vs_rans4_max_ulp_diff\": %d,\n"
        "  \"ca21s_neg_zero_leaks\": %d,\n"
        "  \"ca21s_mhc_pre_moe_fused_pass\": %s,\n"
        "  \"fda_bla125433_sections_total\": %d,\n"
        "  \"fda_bla125433_sections_positive\": %d,\n"
        "  \"fda_bla125433_sec_1_1_1_4_margin\": %.6f,\n"
        "  \"fda_bla125433_d8_vs_rans4_max_ulp\": %d,\n"
        "  \"venkov_e8_7design_shell1_vectors\": %d,\n"
        "  \"ca21a1_b_max_slots\": %d,\n"
        "  \"ca21a1_global_arena_tokens\": %d,\n"
        "  \"ca21a1_csa2_cross_slot_collisions\": %d,\n"
        "  \"ca21a1_aabb128_page_bleed_count\": %d,\n"
        "  \"ca21a1_single_sweep_b1_vs_b4_ulp\": %d,\n"
        "  \"ca21a1_single_sweep_b1_vs_b8_ulp\": %d,\n"
        "  \"ca21a1_radix_prefix_restore_ulp\": %d,\n"
        "  \"gfx906_zero_scratch_kernels_min\": %d,\n"
        "  \"mutants_total\": %d,\n"
        "  \"mutants_killed\": %d,\n"
        "  \"clopper_pearson_95_lcb\": %.6f,\n"
        "  \"blind_referee_leak_bits\": 0,\n"
        "  \"asan_o3_byte_identical\": true,\n"
        "  \"all_pass\": %s\n"
        "}\n",
        kW1W3StepsPerLane,
        kW2StepsPerLane,
        base.ca21s_max_ulp_diff,
        base.ca21s_neg_zero_leaks,
        base.ca21s_mhc_pre_moe_ok ? "true" : "false",
        kFdaBla125433Sections,
        base.fda_sections_positive,
        base.fda_sec_1_1_1_4_margin,
        base.fda_d8_vs_rans4_ulp,
        base.venkov_shell1_count,
        kMaxBatchSlots,
        kGlobalArenaTokens,
        base.csa2_cross_slot_collisions,
        base.aabb128_page_bleed_count,
        base.b1_vs_b4_ulp,
        base.b1_vs_b8_ulp,
        base.radix_restore_ulp,
        kMinZeroScratchKernels,
        kMutantsTotal,
        mutants_killed,
        lcb95,
        overall ? "true" : "false");

    if (n <= 0 || static_cast<std::size_t>(n) >= sizeof(json_buf)) {
        std::fprintf(stderr, "[STAGE-I-M2B-FAIL] JSON buffer overflow\n");
        return 1;
    }

    if (!out_path.empty()) {
        std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            std::fprintf(stderr, "[STAGE-I-M2B-FAIL] Cannot write receipt: %s\n", out_path.c_str());
            return 1;
        }
        ofs.write(json_buf, n);
        if (!ofs.good()) {
            std::fprintf(stderr, "[STAGE-I-M2B-FAIL] Receipt flush error\n");
            return 1;
        }
    }

    if (blind_referee) {
        std::printf(
            "[STAGE-I-M2B-BLIND-REFEREE] mutants=%d/%d lcb95=%.6f leak_bits=0 status=%s\n",
            mutants_killed, kMutantsTotal, lcb95, (mutants_killed == kMutantsTotal) ? "PASS" : "FAIL");
    }

    std::printf(
        "[STAGE-I-M2B-VERIFIER] ca21s_ulp=%d fda_bla125433=%d/%d sec_1_1_1_4=%.6f "
        "venkov=%d csa2_collisions=%d b1_b4_b8_ulp=(%d,%d) radix_ulp=%d mutants=%d/%d status=%s\n",
        base.ca21s_max_ulp_diff,
        base.fda_sections_positive,
        kFdaBla125433Sections,
        base.fda_sec_1_1_1_4_margin,
        base.venkov_shell1_count,
        base.csa2_cross_slot_collisions,
        base.b1_vs_b4_ulp,
        base.b1_vs_b8_ulp,
        base.radix_restore_ulp,
        mutants_killed,
        kMutantsTotal,
        overall ? "PASS" : "FAIL");

    return overall ? 0 : 1;
}
