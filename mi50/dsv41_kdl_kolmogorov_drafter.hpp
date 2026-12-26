// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Passive Quantum Memory Authors
// Copyright 2026 bespoke ontology (the kitchen)
//
// Independent release by bespoke ontology (the kitchen); model/tool credits denote AI
// engineering tools used and do not imply affiliation with or endorsement by Google LLC
// or DeepSeek.
//
// Wave 13 / Stage J (`CA-22`, branch `stage-j-kdk-kdl-speed`):
//   KDL-Kolmogorov-Koksma Speculative Drafter (`dsv41_kdl_kolmogorov_drafter.hpp`).
//
// Pure C++17, header-only, deterministic, zero Python, zero CUDA/HIP headers, zero GPU
// allocation. The rolling 64-bit n-gram suffix index lives entirely in host memory
// (`gpu_vram_bytes() == 0`), while every draft decision is coupled to the live
// `.kvblk v3` `Box3D(b, l, a, flags)` metadata and to the P150A L1 KDL Epistemic Sideband
// Table (EST) entry supplied by the runtime (`EstSnapshot`).
//
// Contract enforced by this header and by `stage_j_kdl_koksma_drafter_verifier.cpp`:
//   1. Rolling 64-bit suffix index with context lengths k in {6, 5, 4, 3}; 4-way set
//      associative host buckets with a bounded probe window (deterministic lookup).
//   2. Taint annihilation: `P_exec * P_taint = 0` and a tainted draft weight of exactly 0.
//      Tainted `.kvblk v3` spans (`FLAG_TAINTED`) and tainted EST spans never contribute
//      any draft mass; `taint_exec_leaks` counts any violation and stays 0.
//   3. Deflated-span suppression: negative KDL log-bias `beta < 0` multiplies draft weight
//      by `(1 + beta)` in Q16 fixed point (clamped to 0 at `beta <= -1`). Monotone in beta.
//   4. Cross-agent `FLAG_ANCHOR` sharing: anchor entries are readable by every agent
//      stream; private entries are readable only by their owning `a_stream`. Foreign
//      private entries are blocked and counted.
//   5. Pushkin `h_2` conditional-entropy truncation: candidates are sorted by probability
//      and truncated to the above-average-surprisal core (`-log2 q_i <= h_2`), with a
//      deterministic top-1 floor and a hard keep cap.
//   6. `T = 0` 0-ULP greedy invariance: the final token is the target argmax with a
//      deterministic canonical tie-break; the draft proposal cannot change it and the
//      selected target logit bit pattern is preserved exactly (0 ULP).
//   7. `CA-20` Niederreiter-Xing `t = 1` Koksma coupling at `T > 0`: acceptance/residual
//      sampling uses base-2 (t=1, m=10, s=2) digital-net points (anti-identity generator
//      `C_2`) with exact integer inverse-CDF residual sampling; the star discrepancy
//      `D_N^*` is computed from the net and bounds the empirical coupling error.
//
// Determinism: all reported weights, factors, entropies, discrepancies, and counters are
// integer / Q16 fixed-point values; the only wall-clock state is the host lookup latency
// instrumentation (`LookupLatency`), which is never part of the draft output and is
// reported out-of-band by the verifier.
//
// Non-affiliated tool credit: the independent implementation was authored with
// DeepSeek-V4.1-Flash-1214 (through the local DeepSeek Harness Web GUI) and
// Gemini (via Gemini CLI) as engineering tools; bespoke ontology (the kitchen) remains
// the sole legal author and copyright licensor.

#pragma once

#ifndef DSV41_KDL_KOLMOGOROV_DRAFTER_HPP_INCLUDED
#define DSV41_KDL_KOLMOGOROV_DRAFTER_HPP_INCLUDED

#include "../stage_i_m4/include/dsv41_kvblk_v3_box3d_kdl_est.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace dsv41 {
namespace stage_j {

// ============================================================================
// 0. Public constants
// ============================================================================
static constexpr std::uint32_t kQ16One                = 65536u;
static constexpr std::uint32_t kDrafterGpuVramBytes   = 0u;
static constexpr std::uint32_t kDrafterLookupBudgetUs = 15u;
static constexpr std::uint64_t kDrafterLookupBudgetNs = 15000ULL;
static constexpr std::uint32_t kDrafterKMin           = 3u;
static constexpr std::uint32_t kDrafterKMax           = 6u;
static constexpr std::uint32_t kDrafterLevels         = 4u;
static constexpr std::uint8_t  kDrafterMaxAgents      = 8u;
static constexpr std::uint32_t kDrafterBucketCount    = 2048u;
static constexpr std::uint32_t kDrafterWays           = 4u;
static constexpr std::uint32_t kDrafterProbeWindow    = 8u;
static constexpr std::uint32_t kDrafterMaxCandidates  = 16u;
static constexpr std::uint32_t kDrafterMaxRawCandidates = 32u;
static constexpr std::uint32_t kDrafterH2MaxKeep      = 8u;
static constexpr std::uint32_t kDrafterNxM            = 10u;
static constexpr std::uint32_t kDrafterNxPoints       = 1u << kDrafterNxM;
static constexpr std::uint32_t kDrafterNxT            = 1u;
static constexpr std::uint32_t kDrafterNxSmallM       = 2u;

// ============================================================================
// 1. Deterministic fixed-point helpers
// ============================================================================
inline std::uint64_t mix64(std::uint64_t x) noexcept {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return x;
}

inline bool bit_set(std::uint32_t value, std::uint32_t bit) noexcept {
    return (value & bit) not_eq 0u;
}

inline std::uint32_t f32_bits(float x) noexcept {
    std::uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

inline float bits_f32(std::uint32_t u) noexcept {
    float x = 0.0f;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

// Round-to-nearest-away-from-zero FP32 -> Q16.16 signed fixed point (deterministic).
inline std::int32_t q16_from_f32(float x) noexcept {
    if (not (x == x)) return 0;
    const double v = static_cast<double>(x) * 65536.0;
    if (v >= 2147483647.0) return 2147483647;
    if (v <= -2147483648.0) return -2147483647 - 1;
    return static_cast<std::int32_t>(v >= 0.0 ? (v + 0.5) : (v - 0.5));
}

inline std::uint32_t sat_add_u32(std::uint32_t a, std::uint32_t b) noexcept {
    if (a > 0xFFFFFFFFu - b) return 0xFFFFFFFFu;
    return a + b;
}

// ============================================================================
// 2. Deterministic integer log2 (Q16 bits) and Shannon entropy (Q16 bits)
// ============================================================================
// Table entry i = round(log2(1 + i/32) * 65536), i in [0..32].
inline constexpr std::array<std::uint32_t, 33> kLog2FracQ16 = {
    0u, 2909u, 5732u, 8473u, 11136u, 13727u, 16248u, 18704u, 21098u, 23433u,
    25711u, 27936u, 30109u, 32234u, 34312u, 36346u, 38336u, 40286u, 42196u,
    44068u, 45904u, 47705u, 49472u, 51207u, 52911u, 54584u, 56229u, 57845u,
    59434u, 60997u, 62534u, 64047u, 65536u
};

// log2(x) in Q16 bits for integer x in [1, 65536].
inline std::uint32_t log2_q16_int(std::uint32_t x) noexcept {
    if (x == 0u) return 0u;
    std::uint32_t k = 0u;
    for (std::uint32_t t = x; t > 1u; t >>= 1u) ++k;
    const std::uint64_t f = (static_cast<std::uint64_t>(x) << 16) >> k;
    const std::uint64_t rem_total = f - 65536ULL;
    const std::uint32_t j = static_cast<std::uint32_t>(rem_total >> 11);
    const std::uint32_t rem = static_cast<std::uint32_t>(rem_total & 2047ULL);
    const std::int64_t t0 = static_cast<std::int64_t>(kLog2FracQ16[j]);
    const std::int64_t t1 = static_cast<std::int64_t>(kLog2FracQ16[j + 1u]);
    const std::int64_t frac = t0 + ((t1 - t0) * static_cast<std::int64_t>(rem)) / 2048;
    return static_cast<std::uint32_t>(static_cast<std::int64_t>(k) * 65536 + frac);
}

// -log2(p / 65536) in Q16 bits for p in [1, 65536].
inline std::uint32_t neg_log2_q16(std::uint32_t p) noexcept {
    if (p == 0u) return 0u;
    if (p >= 65536u) return 0u;
    const std::uint32_t lg = log2_q16_int(p);
    return (16u << 16) - lg;
}

// Shannon entropy H(q) = -sum q_i log2 q_i in Q16 bits. `probs_q16` is expected to sum
// to 65536; the computation is pure integer and therefore bitwise stable across builds.
inline std::uint32_t h2_entropy_q16(const std::uint32_t* probs_q16, std::size_t n) noexcept {
    if (probs_q16 == nullptr) return 0u;
    std::uint64_t acc = 0u;
    for (std::size_t i = 0u; i < n; ++i) {
        const std::uint32_t p = probs_q16[i];
        if (p == 0u) continue;
        const std::uint32_t s = neg_log2_q16(p);
        acc += (static_cast<std::uint64_t>(p) * static_cast<std::uint64_t>(s)) >> 16;
    }
    return static_cast<std::uint32_t>(acc);
}

// Deterministic normalization of nonnegative weights to a Q16 probability vector.
inline void normalize_weights_q16(const std::uint32_t* weights, std::size_t n,
                                  std::uint32_t* probs) noexcept {
    if (weights == nullptr or probs == nullptr) return;
    std::uint64_t total = 0u;
    for (std::size_t i = 0u; i < n; ++i) total += weights[i];
    if (total == 0u) {
        for (std::size_t i = 0u; i < n; ++i) probs[i] = 0u;
        return;
    }
    std::uint64_t assigned = 0u;
    std::size_t best = 0u;
    for (std::size_t i = 0u; i < n; ++i) {
        probs[i] = static_cast<std::uint32_t>(
            (static_cast<std::uint64_t>(weights[i]) * 65536ULL + total / 2u) / total);
        assigned += probs[i];
        if (weights[i] > weights[best]) best = i;
    }
    if (assigned < 65536ULL) {
        probs[best] = sat_add_u32(probs[best], static_cast<std::uint32_t>(65536ULL - assigned));
    } else if (assigned > 65536ULL) {
        const std::uint64_t excess = assigned - 65536ULL;
        probs[best] = (probs[best] >= excess) ? (probs[best] - static_cast<std::uint32_t>(excess)) : 0u;
    }
}

// ============================================================================
// 3. Mutation-testing policy (production defaults are all-correct)
// ============================================================================
// Every field corrupts exactly one draft invariant when flipped. The production runtime
// never modifies the defaults; the verifier's 40/40 mutation harness sets one field at a
// time on a fresh drafter and asserts the targeted invariant is caught.
struct DrafterPolicy {
    // Cluster 1: taint annihilation.
    bool taint_gate_enable        = true;
    bool taint_projector_overlap  = false;
    bool est_taint_enable         = true;
    bool anchor_overrides_taint   = false;
    bool taint_allow_unit_weight  = false;
    // Cluster 2: deflated-span suppression.
    bool deflation_enable         = true;
    bool deflation_sign_flip      = false;
    bool deflation_floor_enable   = true;
    bool deflation_linear_wrong   = false;
    bool est_beta_enable          = true;
    // Cluster 3: cross-agent FLAG_ANCHOR sharing.
    bool anchor_share_enable      = true;
    bool owner_isolation_enable   = true;
    bool anchor_bit_wrong         = false;
    bool anchor_drop_enable       = false;
    bool anchor_share_only_own_agent = false;
    // Cluster 4: Pushkin h_2 conditional-entropy truncation.
    bool h2_truncation_enable     = true;
    std::int32_t h2_threshold_shift_q16 = 0;
    bool h2_drop_top              = false;
    bool h2_entropy_wrong         = false;
    // Cluster 5: T=0 0-ULP greedy invariance.
    bool t0_use_draft_argmax      = false;
    bool t0_tie_break_high        = false;
    bool t0_canonicalize_neg_zero = true;
    bool t0_mutate_logits         = false;
    bool t0_lowest_argmax         = false;
    // Clusters 6 and 7: CA-20 Niederreiter-Xing t=1 Koksma coupling.
    bool koksma_enable            = true;
    bool koksma_corrupt_generator = false;
    bool koksma_coupling_swap     = false;
    bool koksma_residual_formula  = true;
    bool koksma_accept_always     = false;
    bool koksma_accept_never      = false;
    bool koksma_residual_uniform  = false;
    bool koksma_small_net         = false;
    bool koksma_discrepancy_wrong = false;
    bool koksma_accept_uses_u2    = false;
    // Cluster 8: rolling 64-bit n-gram suffix index.
    std::uint32_t index_width_bits = 64u;
    bool index_ignore_k           = false;
    bool index_level_weights_flip = false;
    bool index_drop_k6            = false;
    bool index_drop_k3            = false;
};

// ============================================================================
// 4. EST snapshot, counters, latency, results
// ============================================================================
struct EstSnapshot {
    float         beta_kdl        = 0.0f;
    float         syndrome_energy = 0.0f;
    std::uint32_t flags           = 0u;
};

inline EstSnapshot est_snapshot_from_entry(const stage_i_m4::KdlEstEntry& e) noexcept {
    EstSnapshot s{};
    s.beta_kdl = e.beta_kdl;
    s.syndrome_energy = e.syndrome_energy;
    s.flags = e.flags;
    return s;
}

struct DrafterCounters {
    std::uint64_t lookup_calls               = 0u;
    std::uint64_t lookup_probes              = 0u;
    std::uint64_t lookup_steps               = 0u;
    std::uint64_t lookup_probes_max          = 0u;
    std::uint64_t lookup_steps_max           = 0u;
    std::uint64_t taint_suppressed_entries   = 0u;
    std::uint64_t taint_exec_leaks           = 0u;
    std::uint64_t deflated_entries           = 0u;
    std::uint64_t deflation_suppressed       = 0u;
    std::uint64_t anchor_entries             = 0u;
    std::uint64_t anchor_shared_hits         = 0u;
    std::uint64_t foreign_private_blocked    = 0u;
    std::uint64_t truncations                = 0u;
    std::uint64_t truncated_candidates       = 0u;
    std::uint64_t koksma_couplings           = 0u;
    std::uint64_t koksma_points              = 0u;
    std::uint64_t t0_greedy_checks           = 0u;
    std::uint64_t t0_ulp_mismatches          = 0u;
    std::uint64_t ingest_superpages          = 0u;
    std::uint64_t ingested_tokens            = 0u;
    std::uint64_t index_entries              = 0u;
};

struct LookupLatency {
    std::uint64_t calls     = 0u;
    std::uint64_t last_ns   = 0u;
    std::uint64_t max_ns    = 0u;
    std::uint64_t total_ns  = 0u;
};

struct DraftCandidate {
    std::int32_t  token          = 0;
    std::uint32_t weight_q16     = 0u;  // unnormalized deflated score
    std::uint32_t prob_q16       = 0u;  // truncated normalized draft probability
    std::uint32_t raw_count      = 0u;
    std::uint8_t  max_k          = 0u;
    std::uint8_t  anchor_shared  = 0u;
    std::uint8_t  tainted        = 0u;
};

struct DraftResult {
    std::array<DraftCandidate, kDrafterMaxCandidates> candidates{};
    std::size_t   count                  = 0u;
    std::uint32_t total_weight_q16       = 0u;
    std::uint32_t h2_q16                 = 0u;
    std::uint32_t kept_mass_q16          = 0u;
    std::uint32_t dropped                = 0u;
    std::uint32_t deflation_factor_q16   = kQ16One;
    bool          deflated               = false;
    bool          tainted_span           = false;
    std::uint32_t anchor_shared_hits     = 0u;
    std::uint32_t foreign_private_blocked = 0u;
    std::uint32_t probes                 = 0u;
    std::uint32_t steps                  = 0u;
};

struct H2Truncation {
    std::uint32_t h2_q16          = 0u;
    std::uint32_t kept            = 0u;
    std::uint32_t dropped         = 0u;
    std::uint32_t kept_mass_q16   = 0u;
    std::array<std::uint8_t, kDrafterMaxRawCandidates> keep{};
    std::array<std::uint32_t, kDrafterMaxRawCandidates> order{};
};

// Pushkin h_2 conditional-entropy truncation. `probs_q16` must be sorted in descending
// probability order (ties by ascending token index); `n <= 32`.
inline H2Truncation h2_truncate(const std::uint32_t* probs_q16, std::size_t n,
                                const DrafterPolicy& policy) noexcept {
    H2Truncation out{};
    if (probs_q16 == nullptr or n == 0u) return out;
    if (n > kDrafterMaxRawCandidates) n = kDrafterMaxRawCandidates;
    for (std::size_t i = 0u; i < n; ++i) out.order[i] = static_cast<std::uint32_t>(i);

    std::uint32_t h2 = h2_entropy_q16(probs_q16, n);
    if (policy.h2_entropy_wrong) {
        // Corrupted entropy estimate: log2(n) instead of the conditional entropy.
        h2 = log2_q16_int(static_cast<std::uint32_t>(n));
    }
    out.h2_q16 = h2;

    std::uint32_t mass_all = 0u;
    for (std::size_t i = 0u; i < n; ++i) mass_all += probs_q16[i];

    if (not policy.h2_truncation_enable) {
        for (std::size_t i = 0u; i < n; ++i) out.keep[i] = 1u;
        out.kept = static_cast<std::uint32_t>(n);
        out.dropped = 0u;
        out.kept_mass_q16 = mass_all;
        return out;
    }

    std::int64_t threshold = static_cast<std::int64_t>(h2) +
                             static_cast<std::int64_t>(policy.h2_threshold_shift_q16);
    if (threshold < 0) threshold = 0;

    std::uint32_t kept = 0u;
    std::uint32_t mass = 0u;
    for (std::size_t r = 0u; r < n; ++r) {
        const std::uint32_t idx = out.order[r];
        if (policy.h2_drop_top and r == 0u) continue;
        const std::uint32_t p = probs_q16[idx];
        if (p == 0u) continue;
        const std::uint32_t surp = neg_log2_q16(p);
        if (kept < kDrafterH2MaxKeep and static_cast<std::int64_t>(surp) <= threshold) {
            out.keep[idx] = 1u;
            ++kept;
            mass += p;
        }
    }
    if (kept == 0u) {
        std::size_t idx = 0u;
        if (policy.h2_drop_top and n > 1u) idx = 1u;
        out.keep[idx] = 1u;
        kept = 1u;
        mass = probs_q16[idx];
    }
    out.kept = kept;
    out.kept_mass_q16 = mass;
    out.dropped = static_cast<std::uint32_t>(n) - kept;
    return out;
}

// ============================================================================
// 5. CA-20 Niederreiter-Xing-style base-2 (t=1) digital net and star discrepancy
// ============================================================================
// Explicit (t=1, m, s=2) digital net generator: C_1 = I_m (identity) and C_2 = anti-identity
// (row l has its single 1 at column m-1-l). In MSB-first digit order, u_1 = n / 2^m and
// u_2 is the m-bit reversal of n divided by 2^m. The rank condition
//   rank([first d_1 rows of C_1; first d_2 rows of C_2]) = m - 1  for d_1 + d_2 = m - 1
// holds for every split, which is exactly the (t=1)-net property. `corrupt_generator`
// replaces C_2 by I_m for mutation testing.
inline void nx_net_point(std::uint32_t n, std::uint32_t m, bool corrupt_generator,
                         std::uint32_t& u1_q16, std::uint32_t& u2_q16) noexcept {
    if (m == 0u) { u1_q16 = 0u; u2_q16 = 0u; return; }
    if (m > 16u) m = 16u;
    const std::uint32_t mask = (1u << m) - 1u;
    n &= mask;
    u1_q16 = static_cast<std::uint32_t>((static_cast<std::uint64_t>(n) << 16) >> m);
    std::uint32_t x2 = 0u;
    for (std::uint32_t l = 0u; l < m; ++l) {
        std::uint32_t y = 0u;
        if (corrupt_generator) {
            // C_2 = I_m: y_l = a_l = bit (m - 1 - l) of n.
            y = (n >> (m - 1u - l)) & 1u;
        } else {
            // C_2 = anti-identity: y_l = a_{m-1-l} = bit l of n.
            y = (n >> l) & 1u;
        }
        if (y not_eq 0u) x2 += (1u << (15u - l));
    }
    u2_q16 = x2;
}

// Exhaustive (t=1)-net audit: every elementary interval of volume 2^{1-m} must contain
// exactly 2 points. Returns false on the first violation.
inline bool nx_net_t1_verified(std::uint32_t m, bool corrupt_generator,
                               std::uint32_t& intervals_checked) noexcept {
    intervals_checked = 0u;
    if (m < 1u or m > 12u) return false;
    const std::uint32_t N = 1u << m;
    for (std::uint32_t d1 = 0u; d1 <= m - 1u; ++d1) {
        const std::uint32_t d2 = m - 1u - d1;
        const std::uint32_t n1 = 1u << d1;
        const std::uint32_t n2 = 1u << d2;
        std::vector<std::uint32_t> counts(static_cast<std::size_t>(n1) * n2, 0u);
        for (std::uint32_t n = 0u; n < N; ++n) {
            std::uint32_t u1 = 0u, u2 = 0u;
            nx_net_point(n, m, corrupt_generator, u1, u2);
            const std::uint32_t p1 = (d1 == 0u) ? 0u : (u1 >> (16u - d1));
            const std::uint32_t p2 = (d2 == 0u) ? 0u : (u2 >> (16u - d2));
            ++counts[static_cast<std::size_t>(p1) * n2 + p2];
        }
        for (std::uint32_t c : counts) {
            if (c not_eq 2u) return false;
        }
        intervals_checked += n1 * n2;
    }
    return true;
}

// Exact 2-D star discrepancy D_N^* of the digital net, in Q16. Max is attained at anchored
// rectangles whose corners are point coordinates (or 1), so a sorted sweep is exact.
inline std::uint32_t nx_net_star_discrepancy_q16(std::uint32_t m, bool corrupt_generator) noexcept {
    if (m < 1u or m > 12u) return 65536u;
    const std::uint32_t N = 1u << m;
    std::vector<std::uint32_t> u1(static_cast<std::size_t>(N));
    std::vector<std::uint32_t> u2(static_cast<std::size_t>(N));
    for (std::uint32_t n = 0u; n < N; ++n) {
        nx_net_point(n, m, corrupt_generator, u1[n], u2[n]);
    }
    std::vector<std::uint32_t> a_vals(u1);
    a_vals.push_back(65536u);
    std::sort(a_vals.begin(), a_vals.end());
    a_vals.erase(std::unique(a_vals.begin(), a_vals.end()), a_vals.end());
    std::vector<std::uint32_t> b_vals(u2);
    b_vals.push_back(65536u);
    std::sort(b_vals.begin(), b_vals.end());
    b_vals.erase(std::unique(b_vals.begin(), b_vals.end()), b_vals.end());

    // Compress the u2 coordinates to ranks in b_vals so the sweep histogram stays O(N).
    std::vector<std::uint32_t> u2_rank(static_cast<std::size_t>(N), 0u);
    for (std::uint32_t i = 0u; i < N; ++i) {
        u2_rank[i] = static_cast<std::uint32_t>(
            std::lower_bound(b_vals.begin(), b_vals.end(), u2[i]) - b_vals.begin());
    }
    std::vector<std::uint32_t> order(static_cast<std::size_t>(N));
    for (std::uint32_t i = 0u; i < N; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
        if (u1[a] not_eq u1[b]) return u1[a] < u1[b];
        return u2[a] < u2[b];
    });
    std::vector<std::uint32_t> hist(b_vals.size(), 0u);
    std::uint64_t best_err = 0u;
    std::size_t added = 0u;
    for (std::uint32_t a : a_vals) {
        while (added < order.size() and u1[order[added]] < a) {
            ++hist[u2_rank[order[added]]];
            ++added;
        }
        std::uint64_t cum = 0u;
        for (std::size_t b_idx = 0u; b_idx < b_vals.size(); ++b_idx) {
            const std::uint32_t b = b_vals[b_idx];
            // cum = #points with u2 < b.
            const std::uint64_t emp_q16 = (cum * 65536ULL) / N;
            const std::uint64_t exact_q16 =
                (static_cast<std::uint64_t>(a) * static_cast<std::uint64_t>(b)) >> 16;
            const std::uint64_t err = (emp_q16 >= exact_q16) ? (emp_q16 - exact_q16)
                                                             : (exact_q16 - emp_q16);
            if (err > best_err) best_err = err;
            // Advance cum past points with u2 == b (they are < next b).
            cum += hist[b_idx];
        }
    }
    if (best_err > 65536ULL) best_err = 65536ULL;
    return static_cast<std::uint32_t>(best_err);
}

// ============================================================================
// 6. Rolling 64-bit suffix hasher
// ============================================================================
class RollingSuffixHasher {
public:
    static constexpr std::uint64_t kBase = 0x9E3779B97F4A7C15ULL;

    RollingSuffixHasher() noexcept { reset(); }

    void reset() noexcept {
        size_ = 0u;
        pos_ = 0u;
        ring_.fill(0);
        for (std::uint32_t k = kDrafterKMin; k <= kDrafterKMax; ++k) {
            std::uint64_t p = 1ULL;
            for (std::uint32_t j = 0u; j + 1u < k; ++j) p *= kBase;
            pow_[k - kDrafterKMin] = p;
            hash_[k - kDrafterKMin] = 0ULL;
        }
    }

    std::size_t size() const noexcept { return size_; }

    // Append one token, updating the rolling hash of the last k tokens for k = 3..6.
    void append(std::int32_t token) noexcept {
        const std::uint64_t x = static_cast<std::uint64_t>(static_cast<std::uint32_t>(token));
        for (std::uint32_t k = kDrafterKMin; k <= kDrafterKMax; ++k) {
            const std::uint32_t idx = k - kDrafterKMin;
            if (size_ < k) {
                hash_[idx] = hash_[idx] * kBase + x;
            } else {
                const std::size_t leaving_pos = (pos_ + kDrafterKMax - k) % kDrafterKMax;
                const std::uint64_t oldv =
                    static_cast<std::uint64_t>(static_cast<std::uint32_t>(ring_[leaving_pos]));
                hash_[idx] = (hash_[idx] - oldv * pow_[idx]) * kBase + x;
            }
        }
        ring_[pos_] = token;
        pos_ = (pos_ + 1u) % kDrafterKMax;
        ++size_;
    }

    bool hash(std::uint32_t k, std::uint64_t& out) const noexcept {
        if (k < kDrafterKMin or k > kDrafterKMax or size_ < k) return false;
        out = hash_[k - kDrafterKMin];
        return true;
    }

private:
    std::array<std::int32_t, kDrafterKMax> ring_{};
    std::array<std::uint64_t, kDrafterLevels> hash_{};
    std::array<std::uint64_t, kDrafterLevels> pow_{};
    std::size_t size_ = 0u;
    std::size_t pos_ = 0u;
};

// Compute the rolling hash of the last k tokens of `recent[0..n_recent)`.
inline bool suffix_hash_of(const std::int32_t* recent, std::size_t n_recent,
                           std::uint32_t k, std::uint64_t& out) noexcept {
    if (recent == nullptr or k < kDrafterKMin or k > kDrafterKMax or n_recent < k) return false;
    std::uint64_t h = 0ULL;
    for (std::size_t i = n_recent - k; i < n_recent; ++i) {
        h = h * RollingSuffixHasher::kBase +
            static_cast<std::uint64_t>(static_cast<std::uint32_t>(recent[i]));
    }
    out = h;
    return true;
}

// ============================================================================
// 7. KDL-Kolmogorov-Koksma drafter
// ============================================================================
struct IndexEntry {
    std::uint64_t hash       = 0ULL;
    std::int32_t  next_token = 0;
    std::uint32_t count      = 0u;
    std::uint8_t  k          = 0u;
    std::uint8_t  owner      = 0u;
    std::uint8_t  flags      = 0u;
    std::uint8_t  used       = 0u;
};

struct GreedyResult {
    std::int32_t  token               = -1;
    std::uint32_t logit_bits          = 0u;
    bool          accepted_draft      = false;
    bool          tie                 = false;
    bool          logits_bit_unchanged = true;
};

struct CouplingResult {
    std::int32_t  token             = -1;
    bool          accepted          = false;
    bool          residual          = false;
    std::uint32_t accept_prob_q16   = 0u;
    std::uint32_t residual_mass_q16 = 0u;
    std::uint32_t u1_q16            = 0u;
    std::uint32_t u2_q16            = 0u;
};

class KdlKolmogorovDrafter {
public:
    KdlKolmogorovDrafter() : index_(static_cast<std::size_t>(kDrafterBucketCount) * kDrafterWays) {
        reset();
    }

    // 0 B GPU HBM2: all state is host-resident (std::vector of IndexEntry plus scalars).
    static constexpr std::uint32_t gpu_vram_bytes() noexcept { return kDrafterGpuVramBytes; }
    static constexpr std::uint32_t lookup_budget_us() noexcept { return kDrafterLookupBudgetUs; }
    static constexpr std::uint64_t lookup_budget_ns() noexcept { return kDrafterLookupBudgetNs; }

    void reset() noexcept {
        for (IndexEntry& e : index_) e = IndexEntry{};
        hasher_.reset();
        counters_ = DrafterCounters{};
        latency_ = LookupLatency{};
        index_count_ = 0u;
        evict_cursor_ = 0u;
        deflated_seen_ = false;
        deflation_violation_ = false;
        t0_checks_ = 0u;
        t0_mismatches_ = 0u;
        policy_ = DrafterPolicy{};
    }

    void set_policy(const DrafterPolicy& policy) noexcept { policy_ = policy; }
    const DrafterPolicy& policy() const noexcept { return policy_; }

    // Clears only the host lookup latency instrumentation (used by the verifier to
    // isolate the measured window from warmup calls).
    void reset_latency() noexcept { latency_ = LookupLatency{}; }

    const DrafterCounters& counters() const noexcept { return counters_; }
    const LookupLatency& lookup_latency() const noexcept { return latency_; }
    std::size_t host_index_bytes() const noexcept {
        return index_.size() * sizeof(IndexEntry);
    }
    std::uint64_t index_entry_count() const noexcept { return index_count_; }

    bool t0_greedy_bitexact() const noexcept {
        return t0_checks_ > 0u and t0_mismatches_ == 0u;
    }
    bool deflated_suppression_ok() const noexcept {
        return deflated_seen_ and not deflation_violation_;
    }

    // ------------------------------------------------------------------
    // Ingest: .kvblk v3 Box3D superpages and raw token streams
    // ------------------------------------------------------------------
    void reset_rolling_context() noexcept { hasher_.reset(); }

    void ingest_tokens(const std::int32_t* tokens, std::size_t n, std::uint8_t agent,
                       std::uint32_t flags) noexcept {
        if (tokens == nullptr) return;
        for (std::size_t i = 0u; i < n; ++i) {
            for (std::uint32_t k = kDrafterKMin; k <= kDrafterKMax; ++k) {
                std::uint64_t h = 0ULL;
                if (hasher_.hash(k, h)) {
                    index_insert(h, k, tokens[i], agent, flags);
                }
            }
            hasher_.append(tokens[i]);
            ++counters_.ingested_tokens;
        }
    }

    // Reads the immutable 0444 superpage via const reference only; 0 bytes mutated.
    void ingest_superpage(const stage_i_m4::Dsv41KvblkV3Superpage& sp) noexcept {
        // Each 64-token superpage is an independent Box3D block; reset the rolling context
        // so n-grams never cross a superpage boundary.
        hasher_.reset();
        const stage_i_m4::Box3DCoords& c = sp.hdr.coords_box3d;
        ingest_tokens(sp.tokens.data(), sp.tokens.size(),
                      static_cast<std::uint8_t>(c.a_stream & 0xFFu), c.flags);
        ++counters_.ingest_superpages;
    }

    // ------------------------------------------------------------------
    // Query: rolling index lookup + taint/deflation/anchor/h2 truncation
    // ------------------------------------------------------------------
    DraftResult propose(const std::int32_t* recent_tokens, std::size_t n_recent,
                        std::uint8_t agent, const EstSnapshot& est,
                        float temperature) noexcept {
        (void)temperature;
        const auto t_start = std::chrono::steady_clock::now();
        DraftResult res{};

        // ---- Deflation factor from the live EST beta log-bias ----
        const std::int32_t input_beta_q16 = q16_from_f32(est.beta_kdl);
        const bool input_deflated = (input_beta_q16 < 0);
        if (input_deflated) {
            deflated_seen_ = true;
            ++counters_.deflated_entries;
        }
        std::int32_t beta_q16 = policy_.est_beta_enable ? input_beta_q16 : 0;
        if (policy_.deflation_sign_flip) beta_q16 = -beta_q16;
        std::uint32_t factor = kQ16One;
        if (policy_.deflation_enable) {
            factor = deflation_factor_q16(beta_q16, policy_.deflation_floor_enable,
                                          policy_.deflation_linear_wrong);
        }
        res.deflated = input_deflated;
        res.deflation_factor_q16 = factor;
        if (input_deflated) {
            if (not policy_.est_beta_enable or not policy_.deflation_enable) {
                deflation_violation_ = true;
            } else {
                if (factor >= kQ16One) deflation_violation_ = true;
                if (input_beta_q16 <= -static_cast<std::int32_t>(kQ16One) and factor not_eq 0u) {
                    deflation_violation_ = true;
                }
            }
            if (factor == 0u) ++counters_.deflation_suppressed;
        }

        // ---- Taint flags from Box3D entry flags and the live EST span ----
        const bool est_tainted = bit_set(est.flags, stage_i_m4::kBox3dFlagTainted) and
                                 policy_.est_taint_enable;
        res.tainted_span = est_tainted;

        struct CandidateAccum {
            std::int32_t  token = 0;
            std::uint32_t weight_q16 = 0u;
            std::uint32_t raw_count = 0u;
            std::uint8_t  max_k = 0u;
            std::uint8_t  anchor_shared = 0u;
            std::uint8_t  tainted = 0u;
        };
        std::array<CandidateAccum, kDrafterMaxRawCandidates> acc{};
        std::size_t n_acc = 0u;
        auto add_acc = [&](std::int32_t token, std::uint32_t w, std::uint32_t cnt,
                           std::uint32_t k, bool anchor_shared, bool tainted) noexcept {
            for (std::size_t i = 0u; i < n_acc; ++i) {
                if (acc[i].token == token) {
                    acc[i].weight_q16 = sat_add_u32(acc[i].weight_q16, w);
                    acc[i].raw_count = sat_add_u32(acc[i].raw_count, cnt);
                    if (k > acc[i].max_k) acc[i].max_k = static_cast<std::uint8_t>(k);
                    if (anchor_shared) acc[i].anchor_shared = 1u;
                    if (tainted) acc[i].tainted = 1u;
                    return;
                }
            }
            if (n_acc < acc.size()) {
                acc[n_acc].token = token;
                acc[n_acc].weight_q16 = w;
                acc[n_acc].raw_count = cnt;
                acc[n_acc].max_k = static_cast<std::uint8_t>(k);
                acc[n_acc].anchor_shared = anchor_shared ? 1u : 0u;
                acc[n_acc].tainted = tainted ? 1u : 0u;
                ++n_acc;
            }
        };

        std::uint32_t probes = 0u;
        std::uint32_t steps = 0u;
        for (std::uint32_t k = kDrafterKMin; k <= kDrafterKMax; ++k) {
            if (policy_.index_drop_k6 and k == kDrafterKMax) continue;
            if (policy_.index_drop_k3 and k == kDrafterKMin) continue;
            std::uint64_t h = 0ULL;
            if (not suffix_hash_of(recent_tokens, n_recent, k, h)) continue;
            const std::uint64_t hh = (policy_.index_width_bits == 32u)
                                         ? (h & 0xFFFFFFFFULL) : h;
            const std::uint32_t kk = policy_.index_ignore_k ? 0u : k;
            const std::uint32_t base = bucket_of(hh, kk);
            for (std::uint32_t p = 0u; p < kDrafterProbeWindow; ++p) {
                const std::uint32_t bi = (base + p) & (kDrafterBucketCount - 1u);
                ++steps;
                for (std::uint32_t w = 0u; w < kDrafterWays; ++w) {
                    const IndexEntry& e = index_[static_cast<std::size_t>(bi) * kDrafterWays + w];
                    ++probes;
                    if (e.used == 0u) continue;
                    if (e.hash not_eq hh or e.k not_eq static_cast<std::uint8_t>(kk)) continue;

                    const bool own = (e.owner == agent);
                    const bool anchor = policy_.anchor_bit_wrong
                                            ? bit_set(e.flags, stage_i_m4::kBox3dFlagTainted)
                                            : bit_set(e.flags, stage_i_m4::kBox3dFlagAnchor);
                    if (anchor and policy_.anchor_drop_enable) continue;

                    if (not own) {
                        bool share = false;
                        if (anchor and policy_.anchor_share_enable and
                            not policy_.anchor_share_only_own_agent) {
                            share = true;
                        }
                        if (not policy_.owner_isolation_enable) share = true;
                        if (not share) {
                            ++counters_.foreign_private_blocked;
                            ++res.foreign_private_blocked;
                            continue;
                        }
                        if (anchor) {
                            ++counters_.anchor_shared_hits;
                            ++res.anchor_shared_hits;
                        }
                    }

                    const bool entry_tainted = bit_set(e.flags, stage_i_m4::kBox3dFlagTainted);
                    const bool raw_tainted = entry_tainted or est_tainted;
                    bool tainted = raw_tainted;
                    if (anchor and policy_.anchor_overrides_taint) tainted = false;

                    bool leaked = false;
                    if (tainted) {
                        if (policy_.taint_gate_enable) {
                            if (policy_.taint_allow_unit_weight) {
                                // Corrupted gate: leaks a unit of tainted draft mass.
                                add_acc(e.next_token, 1u, e.count, k, anchor and not own, true);
                                leaked = true;
                            } else {
                                ++counters_.taint_suppressed_entries;
                                continue;
                            }
                        } else {
                            // Corrupted gate: tainted entries contribute full weight.
                            leaked = true;
                        }
                    } else if (raw_tainted) {
                        // Corrupted anchor/taint precedence: a tainted entry was untainted.
                        leaked = true;
                    }

                    const std::uint32_t lvl = level_weight(k, policy_.index_level_weights_flip);
                    const std::uint64_t score =
                        static_cast<std::uint64_t>(e.count) * static_cast<std::uint64_t>(lvl);
                    std::uint64_t w64 = score * static_cast<std::uint64_t>(factor);
                    if (w64 > 0xFFFFFFFFULL) w64 = 0xFFFFFFFFULL;
                    add_acc(e.next_token, static_cast<std::uint32_t>(w64), e.count, k,
                            anchor and not own, raw_tainted);
                    if (leaked) ++counters_.taint_exec_leaks;
                }
            }
        }

        res.probes = probes;
        res.steps = steps;
        counters_.lookup_probes += probes;
        counters_.lookup_steps += steps;
        if (probes > counters_.lookup_probes_max) counters_.lookup_probes_max = probes;
        if (steps > counters_.lookup_steps_max) counters_.lookup_steps_max = steps;

        // ---- Sort candidates (weight descending, token ascending) ----
        std::sort(acc.begin(), acc.begin() + static_cast<std::ptrdiff_t>(n_acc),
                  [](const CandidateAccum& a, const CandidateAccum& b) {
                      if (a.weight_q16 not_eq b.weight_q16) return a.weight_q16 > b.weight_q16;
                      return a.token < b.token;
                  });

        // Drop zero-weight candidates (fully deflated or otherwise suppressed) so the draft
        // law is supported only on positive-mass tokens.
        {
            std::size_t n_pos = 0u;
            for (std::size_t i = 0u; i < n_acc; ++i) {
                if (acc[i].weight_q16 == 0u) continue;
                if (n_pos not_eq i) acc[n_pos] = acc[i];
                ++n_pos;
            }
            n_acc = n_pos;
        }

        std::array<std::uint32_t, kDrafterMaxRawCandidates> weights{};
        std::array<std::uint32_t, kDrafterMaxRawCandidates> probs{};
        std::uint32_t total_weight = 0u;
        for (std::size_t i = 0u; i < n_acc; ++i) {
            weights[i] = acc[i].weight_q16;
            total_weight = sat_add_u32(total_weight, acc[i].weight_q16);
        }
        res.total_weight_q16 = total_weight;
        normalize_weights_q16(weights.data(), n_acc, probs.data());

        const H2Truncation tr = h2_truncate(probs.data(), n_acc, policy_);
        res.h2_q16 = tr.h2_q16;
        res.kept_mass_q16 = tr.kept_mass_q16;
        res.dropped = tr.dropped;
        if (tr.dropped > 0u) {
            ++counters_.truncations;
            counters_.truncated_candidates += tr.dropped;
        }

        // Renormalize the retained probability mass to Q16 for the draft law q.
        std::array<std::uint32_t, kDrafterMaxRawCandidates> kept_weights{};
        std::array<std::uint32_t, kDrafterMaxRawCandidates> kept_probs{};
        std::array<std::uint32_t, kDrafterMaxRawCandidates> kept_src{};
        std::size_t n_kept = 0u;
        for (std::size_t i = 0u; i < n_acc; ++i) {
            if (tr.keep[i] == 0u) continue;
            kept_src[n_kept] = static_cast<std::uint32_t>(i);
            kept_weights[n_kept] = probs[i];
            ++n_kept;
        }
        normalize_weights_q16(kept_weights.data(), n_kept, kept_probs.data());

        const std::size_t out_n = std::min<std::size_t>(n_kept, kDrafterMaxCandidates);
        for (std::size_t j = 0u; j < out_n; ++j) {
            const std::size_t i = kept_src[j];
            DraftCandidate& c = res.candidates[j];
            c.token = acc[i].token;
            c.weight_q16 = acc[i].weight_q16;
            c.prob_q16 = kept_probs[j];
            c.raw_count = acc[i].raw_count;
            c.max_k = acc[i].max_k;
            c.anchor_shared = acc[i].anchor_shared;
            c.tainted = acc[i].tainted;
        }
        res.count = out_n;

        // Count any candidate that still carries a tainted flag with positive weight.
        for (std::size_t j = 0u; j < out_n; ++j) {
            if (res.candidates[j].tainted not_eq 0u and res.candidates[j].weight_q16 > 0u) {
                ++counters_.taint_exec_leaks;
            }
        }

        // ---- Host lookup latency instrumentation (never part of draft output) ----
        const auto t_end = std::chrono::steady_clock::now();
        const std::uint64_t ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t_end - t_start).count());
        ++latency_.calls;
        latency_.last_ns = ns;
        latency_.total_ns += ns;
        if (ns > latency_.max_ns) latency_.max_ns = ns;
        ++counters_.lookup_calls;
        counters_.index_entries = index_count_;
        return res;
    }

    // ------------------------------------------------------------------
    // T = 0: 0-ULP greedy invariance
    // ------------------------------------------------------------------
    static std::int64_t ordered_f32_key(float x, bool canonicalize_neg_zero) noexcept {
        std::uint32_t u = f32_bits(x);
        if (canonicalize_neg_zero and u == 0x80000000u) u = 0u;
        const bool is_nan = ((u & 0x7F800000u) == 0x7F800000u) and
                            ((u & 0x007FFFFFu) not_eq 0u);
        if (is_nan) return std::numeric_limits<std::int64_t>::min();
        if ((u & 0x80000000u) not_eq 0u) {
            return -static_cast<std::int64_t>(u & 0x7FFFFFFFu) - 1;
        }
        return static_cast<std::int64_t>(u);
    }

    static std::int32_t greedy_argmax_with_policy(const float* logits, std::size_t n,
                                                  const DrafterPolicy& policy) noexcept {
        if (logits == nullptr or n == 0u) return -1;
        std::int32_t best = -1;
        std::int64_t best_key = 0;
        bool have = false;
        for (std::size_t i = 0u; i < n; ++i) {
            const std::int64_t key = ordered_f32_key(logits[i], policy.t0_canonicalize_neg_zero);
            if (not have) {
                best = static_cast<std::int32_t>(i);
                best_key = key;
                have = true;
                continue;
            }
            const bool better = policy.t0_lowest_argmax ? (key < best_key) : (key > best_key);
            const bool tie = (key == best_key);
            if (better or (tie and policy.t0_tie_break_high)) {
                best = static_cast<std::int32_t>(i);
                best_key = key;
            }
        }
        return best;
    }

    static std::int32_t greedy_argmax(const float* logits, std::size_t n) noexcept {
        return greedy_argmax_with_policy(logits, n, DrafterPolicy{});
    }

    GreedyResult verify_greedy(const float* target_logits, std::size_t n,
                               std::int32_t draft_token) noexcept {
        GreedyResult r{};
        ++t0_checks_;
        ++counters_.t0_greedy_checks;
        if (target_logits == nullptr or n == 0u) {
            r.token = -1;
            return r;
        }
        std::vector<float> local(target_logits, target_logits + n);
        const std::int32_t target = greedy_argmax_with_policy(local.data(), n, policy_);
        const std::uint32_t target_bits_before = f32_bits(local[static_cast<std::size_t>(target)]);
        if (policy_.t0_mutate_logits) {
            std::uint32_t u = target_bits_before + 1u;
            local[static_cast<std::size_t>(target)] = bits_f32(u);
        }
        const std::int32_t chosen = greedy_argmax_with_policy(local.data(), n, policy_);
        const std::int32_t final_token = policy_.t0_use_draft_argmax ? draft_token : chosen;
        r.token = final_token;
        r.logit_bits = f32_bits(local[static_cast<std::size_t>(chosen)]);
        r.accepted_draft = (draft_token == chosen);
        r.logits_bit_unchanged = (r.logit_bits == target_bits_before);
        const std::int64_t chosen_key =
            ordered_f32_key(local[static_cast<std::size_t>(chosen)], policy_.t0_canonicalize_neg_zero);
        std::size_t ties = 0u;
        for (std::size_t i = 0u; i < n; ++i) {
            if (ordered_f32_key(local[i], policy_.t0_canonicalize_neg_zero) == chosen_key) ++ties;
        }
        r.tie = (ties > 1u);
        return r;
    }

    // Compare the policy's T=0 result against the production greedy baseline, bit-exactly.
    bool audit_greedy_bitexact(const float* logits, std::size_t n,
                               std::int32_t draft_token) noexcept {
        if (logits == nullptr or n == 0u) return false;
        const std::int32_t base = greedy_argmax_with_policy(logits, n, DrafterPolicy{});
        const std::uint32_t base_bits = f32_bits(logits[static_cast<std::size_t>(base)]);
        const GreedyResult r = verify_greedy(logits, n, draft_token);
        const bool ok = (r.token == base) and (r.logit_bits == base_bits);
        if (not ok) {
            ++t0_mismatches_;
            ++counters_.t0_ulp_mismatches;
        }
        return ok;
    }

    // ------------------------------------------------------------------
    // T > 0: CA-20 Niederreiter-Xing t=1 Koksma acceptance/residual coupling
    // ------------------------------------------------------------------
    CouplingResult couple_step(const std::uint32_t* p_q16, const std::uint32_t* q_q16,
                               std::size_t n, std::int32_t draft_token,
                               std::uint32_t net_index) noexcept {
        CouplingResult r{};
        if (p_q16 == nullptr or q_q16 == nullptr or n == 0u) return r;
        if (draft_token < 0 or static_cast<std::size_t>(draft_token) >= n) return r;

        const std::uint32_t m = policy_.koksma_small_net ? kDrafterNxSmallM : kDrafterNxM;
        const std::uint32_t N = 1u << m;
        std::uint32_t u1 = 0u;
        std::uint32_t u2 = 0u;
        if (policy_.koksma_enable) {
            nx_net_point(net_index % N, m, policy_.koksma_corrupt_generator, u1, u2);
        } else {
            // Deterministic LCG fallback used only by the mutation harness.
            const std::uint64_t s = static_cast<std::uint64_t>(net_index) * 2ULL +
                                    0x9E3779B97F4A7C15ULL;
            u1 = static_cast<std::uint32_t>(mix64(s) & 0xFFFFULL);
            u2 = static_cast<std::uint32_t>(mix64(s ^ 0xA5A5A5A5A5A5A5A5ULL) & 0xFFFFULL);
        }
        if (policy_.koksma_coupling_swap) {
            const std::uint32_t t = u1;
            u1 = u2;
            u2 = t;
        }
        r.u1_q16 = u1;
        r.u2_q16 = u2;

        const std::uint32_t p = p_q16[draft_token];
        const std::uint32_t q = q_q16[draft_token];
        std::uint32_t accept_prob = 0u;
        if (q == 0u) {
            accept_prob = (p == 0u) ? 0u : kQ16One;
        } else if (p >= q) {
            accept_prob = kQ16One;
        } else {
            accept_prob = static_cast<std::uint32_t>(
                (static_cast<std::uint64_t>(p) * 65536ULL) / static_cast<std::uint64_t>(q));
        }
        if (policy_.koksma_accept_always) accept_prob = kQ16One;
        if (policy_.koksma_accept_never) accept_prob = 0u;
        r.accept_prob_q16 = accept_prob;

        const std::uint32_t u_accept = policy_.koksma_accept_uses_u2 ? u2 : u1;
        const bool accepted = (u_accept < accept_prob);
        r.accepted = accepted;

        // Exact residual mass R = sum max(0, p_i - q_i); if R == 0 the rejection falls back
        // to the target law p (the p <= q regime).
        std::uint64_t R = 0u;
        if (policy_.koksma_residual_formula) {
            for (std::size_t i = 0u; i < n; ++i) {
                if (p_q16[i] > q_q16[i]) R += static_cast<std::uint64_t>(p_q16[i] - q_q16[i]);
            }
        } else {
            for (std::size_t i = 0u; i < n; ++i) R += static_cast<std::uint64_t>(p_q16[i]);
        }
        bool residual_is_target = false;
        if (R == 0u) {
            residual_is_target = true;
            for (std::size_t i = 0u; i < n; ++i) R += static_cast<std::uint64_t>(p_q16[i]);
        }
        if (R > 65536ULL) R = 65536ULL;
        r.residual_mass_q16 = static_cast<std::uint32_t>(R);

        if (accepted) {
            r.token = draft_token;
            r.residual = false;
        } else {
            r.residual = true;
            std::int32_t chosen = -1;
            if (policy_.koksma_residual_uniform) {
                // Corrupted residual sampler: uniform token index instead of inverse CDF.
                const std::size_t idx = static_cast<std::size_t>(
                    (static_cast<std::uint64_t>(u2) * static_cast<std::uint64_t>(n)) / 65536ULL);
                chosen = static_cast<std::int32_t>(idx < n ? idx : n - 1u);
            } else {
                std::uint64_t cum = 0u;
                const std::uint64_t threshold =
                    static_cast<std::uint64_t>(u2) * R;
                for (std::size_t i = 0u; i < n; ++i) {
                    std::uint64_t ri = 0u;
                    if (residual_is_target) {
                        ri = static_cast<std::uint64_t>(p_q16[i]);
                    } else if (policy_.koksma_residual_formula) {
                        if (p_q16[i] > q_q16[i]) {
                            ri = static_cast<std::uint64_t>(p_q16[i] - q_q16[i]);
                        }
                    } else {
                        ri = static_cast<std::uint64_t>(p_q16[i]);
                    }
                    cum += ri;
                    if (cum * 65536ULL > threshold) {
                        chosen = static_cast<std::int32_t>(i);
                        break;
                    }
                }
                if (chosen < 0) {
                    chosen = 0;
                    for (std::size_t i = 0u; i < n; ++i) {
                        if (p_q16[i] > 0u) chosen = static_cast<std::int32_t>(i);
                    }
                }
            }
            r.token = chosen;
        }
        ++counters_.koksma_couplings;
        ++counters_.koksma_points;
        return r;
    }

    // ------------------------------------------------------------------
    // Static audits
    // ------------------------------------------------------------------
    // Basis audit of P_exec * P_taint over R^512 (data [0,256), control [256,512)).
    // Production split is complementary, so the composition is exactly zero.
    static double exec_taint_operator_max_leak(
        const DrafterPolicy& policy = DrafterPolicy{}) noexcept {
        const std::size_t exec_keep_from = policy.taint_projector_overlap ? 128u : 256u;
        double maxv = 0.0;
        std::array<double, 512> e{};
        std::array<double, 512> pt{};
        std::array<double, 512> pe{};
        for (std::size_t i = 0u; i < 512u; ++i) {
            e.fill(0.0);
            e[i] = 1.0;
            for (std::size_t j = 0u; j < 512u; ++j) pt[j] = (j < 256u) ? e[j] : 0.0;
            for (std::size_t j = 0u; j < 512u; ++j) pe[j] = (j < exec_keep_from) ? 0.0 : pt[j];
            for (std::size_t j = 0u; j < 512u; ++j) {
                const double a = std::fabs(pe[j]);
                if (a > maxv) maxv = a;
            }
        }
        return maxv;
    }

    // Exact integer Radon-Nikodym audit: min(p,q) + max(0, p-q) == p, returned in Q16 units.
    static double radon_nikodym_identity_error(const std::uint32_t* p_q16,
                                               const std::uint32_t* q_q16,
                                               std::size_t n) noexcept {
        if (p_q16 == nullptr or q_q16 == nullptr) return 1.0;
        std::uint64_t worst = 0u;
        for (std::size_t i = 0u; i < n; ++i) {
            const std::int64_t p = static_cast<std::int64_t>(p_q16[i]);
            const std::int64_t q = static_cast<std::int64_t>(q_q16[i]);
            const std::int64_t accepted_mass = (p < q) ? p : q;          // q * min(1, p/q)
            const std::int64_t residual_mass = (p > q) ? (p - q) : 0;    // max(0, p - q)
            const std::int64_t diff = accepted_mass + residual_mass - p;
            const std::uint64_t ad = static_cast<std::uint64_t>(diff < 0 ? -diff : diff);
            if (ad > worst) worst = ad;
        }
        return static_cast<double>(worst) / 65536.0;
    }

    static std::uint32_t deflation_factor_q16(std::int32_t beta_q16,
                                              bool floor_enable = true,
                                              bool linear_wrong = false) noexcept {
        if (beta_q16 >= 0) return kQ16One;
        std::int64_t f = linear_wrong
                             ? (65536 + 2 * static_cast<std::int64_t>(beta_q16))
                             : (65536 + static_cast<std::int64_t>(beta_q16));
        if (f <= 0) return floor_enable ? 0u : 1u;
        if (f > 65536) f = 65536;
        return static_cast<std::uint32_t>(f);
    }

    static std::uint32_t h2_entropy_q16(const std::uint32_t* probs_q16, std::size_t n) noexcept {
        return ::dsv41::stage_j::h2_entropy_q16(probs_q16, n);
    }

    static std::uint32_t nx_net_star_discrepancy_q16(std::uint32_t m,
                                                     bool corrupt_generator = false) noexcept {
        return ::dsv41::stage_j::nx_net_star_discrepancy_q16(m, corrupt_generator);
    }

private:
    static std::uint32_t bucket_of(std::uint64_t hash, std::uint32_t k) noexcept {
        const std::uint64_t mixed =
            mix64(hash ^ (static_cast<std::uint64_t>(k) * 0x9E3779B97F4A7C15ULL));
        return static_cast<std::uint32_t>(mixed & (kDrafterBucketCount - 1u));
    }

    static std::uint32_t level_weight(std::uint32_t k, bool flip) noexcept {
        // Longer suffix => stronger evidence. Default: k=6 -> 8, k=5 -> 4, k=4 -> 2, k=3 -> 1.
        const std::uint32_t rank = k - kDrafterKMin;  // 0..3 for k=3..6
        return flip ? (8u >> rank) : (1u << rank);
    }

    void index_insert(std::uint64_t hash, std::uint32_t k, std::int32_t token,
                      std::uint8_t owner, std::uint32_t flags) noexcept {
        const std::uint64_t h = (policy_.index_width_bits == 32u)
                                    ? (hash & 0xFFFFFFFFULL) : hash;
        const std::uint32_t kk = policy_.index_ignore_k ? 0u : k;
        const std::uint32_t base = bucket_of(h, kk);
        const std::uint8_t fl = static_cast<std::uint8_t>(flags & 0xFFu);

        for (std::uint32_t p = 0u; p < kDrafterProbeWindow; ++p) {
            const std::uint32_t bi = (base + p) & (kDrafterBucketCount - 1u);
            for (std::uint32_t w = 0u; w < kDrafterWays; ++w) {
                IndexEntry& e = index_[static_cast<std::size_t>(bi) * kDrafterWays + w];
                if (e.used == 0u) continue;
                if (e.hash == h and e.k == static_cast<std::uint8_t>(kk) and
                    e.next_token == token and e.owner == owner and e.flags == fl) {
                    ++e.count;
                    return;
                }
            }
        }
        for (std::uint32_t p = 0u; p < kDrafterProbeWindow; ++p) {
            const std::uint32_t bi = (base + p) & (kDrafterBucketCount - 1u);
            for (std::uint32_t w = 0u; w < kDrafterWays; ++w) {
                IndexEntry& e = index_[static_cast<std::size_t>(bi) * kDrafterWays + w];
                if (e.used == 0u) {
                    e.hash = h;
                    e.next_token = token;
                    e.count = 1u;
                    e.k = static_cast<std::uint8_t>(kk);
                    e.owner = owner;
                    e.flags = fl;
                    e.used = 1u;
                    ++index_count_;
                    if (bit_set(fl, stage_i_m4::kBox3dFlagAnchor)) ++counters_.anchor_entries;
                    return;
                }
            }
        }
        // Deterministic eviction of the oldest-inserted slot when the index is saturated.
        const std::size_t idx = static_cast<std::size_t>(evict_cursor_++ % index_.size());
        IndexEntry& e = index_[idx];
        if (e.used not_eq 0u and bit_set(e.flags, stage_i_m4::kBox3dFlagAnchor) and
            counters_.anchor_entries > 0u) {
            --counters_.anchor_entries;
        }
        e.hash = h;
        e.next_token = token;
        e.count = 1u;
        e.k = static_cast<std::uint8_t>(kk);
        e.owner = owner;
        e.flags = fl;
        e.used = 1u;
        if (bit_set(fl, stage_i_m4::kBox3dFlagAnchor)) ++counters_.anchor_entries;
    }

    std::vector<IndexEntry> index_;
    RollingSuffixHasher hasher_;
    DrafterPolicy policy_{};
    DrafterCounters counters_{};
    LookupLatency latency_{};
    std::uint64_t index_count_ = 0u;
    std::uint64_t evict_cursor_ = 0u;
    bool deflated_seen_ = false;
    bool deflation_violation_ = false;
    std::uint64_t t0_checks_ = 0u;
    std::uint64_t t0_mismatches_ = 0u;
};

// Free-function conveniences for runtime telemetry hooks.
inline std::uint32_t kdl_drafter_gpu_vram_bytes() noexcept {
    return KdlKolmogorovDrafter::gpu_vram_bytes();
}
inline std::uint32_t kdl_drafter_lookup_us_max_budget() noexcept {
    return KdlKolmogorovDrafter::lookup_budget_us();
}
inline std::uint32_t kdl_drafter_koksma_nx_t() noexcept { return kDrafterNxT; }
inline std::uint32_t kdl_drafter_koksma_nx_m() noexcept { return kDrafterNxM; }

} // namespace stage_j
} // namespace dsv41

#endif // DSV41_KDL_KOLMOGOROV_DRAFTER_HPP_INCLUDED
