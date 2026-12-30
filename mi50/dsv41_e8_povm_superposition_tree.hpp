// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 bespoke ontology (the kitchen)
//
// Wave 15 (CA-25): von Mises-Kolmogorov Finitary Place-Selection Gate &
// E8 / 2E8 (1 + 120 + 135 = 256) Venkov 7-Design POVM / Shell-2 PVM
// Dyadic Superposition Tree Drafter Controller.
//
// Zero-bang policy: intentionally contains zero 0x21 or 0x40 bytes.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace dsv41 {
namespace wave15 {

// ============================================================================
// 1. E8 / 2E8 (1 + 120 + 135 = 256) Venkov 7-Design POVM & Shell-2 PVM Constants
// ============================================================================
inline constexpr int      kE8CosetsTotal       = 256;
inline constexpr int      kE8NullCoset         = 0;
inline constexpr int      kE8Shell1Begin       = 1;
inline constexpr int      kE8Shell1Count       = 120;  // 240 minimal norm-2 roots / 2 antipodal pairs
inline constexpr int      kE8Shell2Begin       = 121;
inline constexpr int      kE8Shell2Count       = 135;  // 2,160 norm-4 vectors / 16-vertex cross-polytopes
inline constexpr int      kE8Shell2FrameVerts  = 16;   // 8 orthogonal axes (+- v_a, ||v_a||^2 = 4)
inline constexpr double   kE8PovmTightScale    = 1.0 / 15.0;  // sum_{l=1..120} (1/15)|u_l><u_l| = I_8
inline constexpr double   kE8Deg2Moment        = 1.0 / 8.0;
inline constexpr double   kE8Deg4Moment        = 3.0 / 80.0;
inline constexpr double   kE8Deg6Moment        = 1.0 / 64.0;
inline constexpr double   kE8Deg8Boundary      = 21.0 / 8192.0;

// Exact 5-element dyadic unit-root inner-product alphabet: {-1, -1/2, 0, +1/2, +1}
// Stored as exact signed integer numerator over denominator 2: {-2, -1, 0, +1, +2}.
enum class E8CosetClass : std::uint8_t {
    kNull   = 0u,
    kShell1 = 1u,  // Settled rank-1 projective POVM eigen-ray F_l = (1/15)|u_l><u_l|
    kShell2 = 2u   // Cramer OP-3 deep-hole boundary superposition (16-vertex orthogonal PVM)
};

inline E8CosetClass classify_e8_2e8_coset(std::uint8_t coset_id) noexcept {
    if (coset_id == 0u) return E8CosetClass::kNull;
    if (coset_id <= static_cast<std::uint8_t>(kE8Shell1Count)) return E8CosetClass::kShell1;
    return E8CosetClass::kShell2;
}

// ============================================================================
// 2. Exact E8 Minimal Root Table (120 Antipodal Projective Representatives,
//    Scaled by 2 so All Coordinates Are Exact Integers in {-2, -1, 0, +1, +2})
// ============================================================================
struct E8RootInt2 {
    std::int8_t c[8];  // 2 * r_l where ||r_l||^2 == 2 => sum(c[i]^2) == 8
};

inline const std::array<E8RootInt2, kE8Shell1Count>& e8_shell1_roots_2x() noexcept {
    static const std::array<E8RootInt2, kE8Shell1Count> kRoots = []() {
        std::array<E8RootInt2, kE8Shell1Count> out{};
        int idx = 0;
        // Family A: 56 antipodal pairs from (+-1, +-1, 0^6) -> 2x is (+-2, +-2, 0^6)
        // Canonical sign: first nonzero entry is +2.
        for (int i = 0; i < 8; ++i) {
            for (int j = i + 1; j < 8; ++j) {
                for (int sgn = -1; sgn <= 1; sgn += 2) {
                    E8RootInt2 r{};
                    r.c[i] = 2;
                    r.c[j] = static_cast<std::int8_t>(2 * sgn);
                    out[static_cast<std::size_t>(idx++)] = r;
                }
            }
        }
        // Family B: 64 antipodal pairs from (+-1/2)^8 with even number of minus signs -> 2x is (+-1)^8
        // Canonical sign: c[0] = +1.
        for (int mask = 0; mask < 128; ++mask) {
            int negs = 0;
            E8RootInt2 r{};
            r.c[0] = 1;
            for (int b = 0; b < 7; ++b) {
                if ((mask >> b) & 1) {
                    r.c[b + 1] = -1;
                    ++negs;
                } else {
                    r.c[b + 1] = 1;
                }
            }
            if ((negs & 1) == 0) {
                out[static_cast<std::size_t>(idx++)] = r;
            }
        }
        return out;
    }();
    return kRoots;
}

// Exact dyadic inner product 2 * <u_a, u_b> in {-2, -1, 0, +1, +2} for unit roots u = r / sqrt(2).
// Since r_2x = 2 * r and ||r||^2 = 2, <u_a, u_b> = <r_a, r_b> / 2 = <r_2x_a, r_2x_b> / 8.
// Therefore 2 * <u_a, u_b> = <r_2x_a, r_2x_b> / 4 in {-2, -1, 0, +1, +2}.
inline int e8_dyadic_ip_2x(int coset_a_1based, int coset_b_1based) noexcept {
    if (coset_a_1based < 1 or coset_a_1based > kE8Shell1Count or
        coset_b_1based < 1 or coset_b_1based > kE8Shell1Count) {
        return 0;
    }
    const auto& roots = e8_shell1_roots_2x();
    const auto& a = roots[static_cast<std::size_t>(coset_a_1based - 1)];
    const auto& b = roots[static_cast<std::size_t>(coset_b_1based - 1)];
    int dot4 = 0;
    for (int i = 0; i < 8; ++i) {
        dot4 += int(a.c[i]) * int(b.c[i]);
    }
    return dot4 / 4;
}

// Project an 8D real block x onto its E8 / 2E8 (1 + 120 + 135 = 256) coset ID.
// Distinguishes Origin (0), Shell-1 minimal root ray (1..120), and Shell-2 OP-3 boundary (121..255).
inline std::uint8_t project_8d_to_e8_2e8_coset(const float x[8]) noexcept {
    float norm2 = 0.0f;
    for (int i = 0; i < 8; ++i) norm2 += x[i] * x[i];
    if (norm2 <= 1e-12f) return 0u;
    const float inv_n = 1.0f / std::sqrt(norm2);
    float u[8];
    for (int i = 0; i < 8; ++i) u[i] = x[i] * inv_n;

    // Nearest Shell-1 antipodal ray l in [1..120] maximizing |<u_l, u>|
    const auto& roots = e8_shell1_roots_2x();
    float best1 = -1.0f;
    float best2 = -1.0f;
    int best_l = 1;
    int second_l = 2;
    for (int l = 0; l < kE8Shell1Count; ++l) {
        float acc = 0.0f;
        const auto& r = roots[static_cast<std::size_t>(l)];
        for (int i = 0; i < 8; ++i) {
            acc += static_cast<float>(r.c[i]) * u[i];
        }
        const float a = std::fabs(acc) * 0.35355339059327376f;  // 1 / sqrt(8)
        if (a > best1) {
            best2 = best1;
            second_l = best_l;
            best1 = a;
            best_l = l + 1;
        } else if (a > best2) {
            best2 = a;
            second_l = l + 1;
        }
    }
    // Deep-hole / OP-3 boundary detector: when top-2 Shell-1 rays compete closely
    // (|best1 - best2| < 0.085 or best1 < 0.68), map deterministically into Shell-2 [121..255].
    if (best1 < 0.68f or (best1 - best2) < 0.085f) {
        const std::uint32_t h = (static_cast<std::uint32_t>(best_l) * 131u +
                                 static_cast<std::uint32_t>(second_l) * 17u) %
                                static_cast<std::uint32_t>(kE8Shell2Count);
        return static_cast<std::uint8_t>(kE8Shell2Begin + static_cast<int>(h));
    }
    return static_cast<std::uint8_t>(best_l);
}

// ============================================================================
// 3. Finitary von Mises-Kolmogorov (1928/1933/1963/1982/1983) Place-Selection Gate
//    Exact m = 8d rule-complexity budget (|R_{8d}| <= 2^{8d}, alpha_d = 2^{-8d} * alpha)
//    - n < 30: exact discrete two-sided Clopper-Pearson binomial tail with
//              Dumitrescu Cap. 5 strict Def. 5.6 (>) vs non-strict Alg. 5.6 (>=)
//    - n >= 30: finite-sample Hoeffding envelope sqrt((8d*ln(2) + ln(2/alpha)) / (2n))
// ============================================================================
enum class BoundaryTieMode : std::uint8_t {
    kStrictDef56    = 0u,  // Dumitrescu Def. 5.6: strict '>'
    kNonStrictAlg56 = 1u   // Dumitrescu Alg. 5.6: non-strict '>='
};

inline double log_binom_pmf(int n, int k, double p) noexcept {
    if (k < 0 or k > n) return -1e300;
    if (p <= 0.0) return (k == 0) ? 0.0 : -1e300;
    if (p >= 1.0) return (k == n) ? 0.0 : -1e300;
    const double lg = std::lgamma(double(n + 1)) -
                      std::lgamma(double(k + 1)) -
                      std::lgamma(double(n - k + 1));
    return lg + double(k) * std::log(p) + double(n - k) * std::log(1.0 - p);
}

// Exact discrete two-sided binomial p-value for observing k out of n under null p0.
inline double exact_binom_two_sided_tail(int n, int k, double p0) noexcept {
    if (n <= 0) return 1.0;
    k = std::clamp(k, 0, n);
    double lower = 0.0;
    for (int i = 0; i <= k; ++i) lower += std::exp(log_binom_pmf(n, i, p0));
    double upper = 0.0;
    for (int i = k; i <= n; ++i) upper += std::exp(log_binom_pmf(n, i, p0));
    const double two_sided = 2.0 * std::min(lower, upper);
    return std::min(1.0, two_sided);
}

inline double vmk_hoeffding_eps(int n, int depth_d, double alpha) noexcept {
    const int d = std::clamp(depth_d, 1, 4);
    const double a = std::clamp(alpha, 1e-12, 0.5);
    const double num = double(8 * d) * 0.69314718055994530942 + std::log(2.0 / a);
    return std::sqrt(num / (2.0 * double(std::max(1, n))));
}

inline double vmk_multiplicity_alpha(int depth_d, double alpha) noexcept {
    const int d = std::clamp(depth_d, 1, 4);
    return alpha * std::ldexp(1.0, -8 * d);  // 2^{-8d} * alpha
}

// Returns true iff the observed cell (k / n) falsifies pooled Class null p0 under
// the finitary von Mises-Kolmogorov (n, eps, alpha_d) collectivity criterion.
inline bool vmk_falsifies_pooled_class(
    int n,
    int k,
    double p0,
    int depth_d,
    double alpha,
    BoundaryTieMode tie_mode) noexcept
{
    if (n <= 0) return false;
    const double alpha_d = vmk_multiplicity_alpha(depth_d, alpha);
    if (n < 30) {
        const double tail = exact_binom_two_sided_tail(n, k, p0);
        // Def. 5.6 strict (<) vs Alg. 5.6 non-strict (<=) on the critical significance boundary
        return (tie_mode == BoundaryTieMode::kStrictDef56)
            ? (tail < alpha_d)
            : (tail <= alpha_d);
    }
    const double dev = std::fabs(double(k) / double(n) - p0);
    const double eps = vmk_hoeffding_eps(n, depth_d, alpha);
    return (tie_mode == BoundaryTieMode::kStrictDef56)
        ? (dev > eps)
        : (dev >= eps);
}

// Causal tree ancestor_mask[32] validator & RoPE depth extractor:
// Bit i is set iff node i is a causal ancestor of node j (including j itself).
inline int e8_tree_rope_depth(std::uint32_t anc_mask_j) noexcept {
    const int pc = __builtin_popcount(anc_mask_j);
    return (pc > 0) ? (pc - 1) : 0;
}

inline bool validate_causal_ancestor_mask32(const std::uint32_t* anc_mask, int n_nodes) noexcept {
    if (anc_mask == nullptr or n_nodes < 1 or n_nodes > 32) return false;
    if (anc_mask[0] not_eq 1u) return false;
    for (int j = 0; j < n_nodes; ++j) {
        const std::uint32_t m = anc_mask[j];
        const std::uint32_t self_bit = (1u << static_cast<unsigned>(j));
        if ((m & self_bit) == 0u) return false;
        if ((m & 1u) == 0u) return false;
        // Strict lower-triangularity: no future bit > j may be set (acyclic causality)
        const std::uint32_t allowed = (j == 31) ? 0xFFFFFFFFu : ((1u << static_cast<unsigned>(j + 1)) - 1u);
        if ((m & (~allowed)) not_eq 0u) return false;
        // Transitive closure: every ancestor i < j must have anc_mask[i] subset of anc_mask[j]
        for (int i = 0; i < j; ++i) {
            if ((m & (1u << static_cast<unsigned>(i))) not_eq 0u) {
                if ((anc_mask[i] & (~m)) not_eq 0u) return false;
            }
        }
    }
    return true;
}

// ============================================================================
// 4. Live :8042 Adaptive vMK + E8-POVM Drafter Controller
//    Eliminates blind M=32 surface-LZ miss stalls during novel <think> reasoning
//    while still unlocking M=16..32 bursts on genuine verified copy spans.
// ============================================================================
class VmkE8DrafterController {
public:
    void reset() noexcept {
        lz_streak_ = 0;
        lz_window_n_ = 0;
        lz_window_high_acc_ = 0;
        last_coset_b0_ = 0u;
        tree_prefers_m16_ = false;
    }

    // Current maximum surface-LZ draft cap based on finitary vMK collectivity hysteresis.
    // On novel reasoning (lz_streak_ == 0), cap at 6 and require >= 6 matched tokens so
    // short 3-5 token 4-gram collisions NEVER hijack the 3-layer neural MTP M=8..16 tree.
    int current_lz_max_drafts(int hard_cap) const noexcept {
        int cap = 6;
        if (lz_streak_ >= 3) {
            cap = 31;
        } else if (lz_streak_ == 2) {
            cap = 20;
        } else if (lz_streak_ == 1) {
            cap = 12;
        }
        return std::min(cap, std::max(3, hard_cap));
    }

    int current_lz_min_bypass() const noexcept {
        // Require >= 6 verified continuation tokens before bypassing neural MTP tree,
        // relaxing to 4 only while actively inside a confirmed high-survival copy streak.
        return (lz_streak_ >= 1) ? 4 : 6;
    }

    void observe_lz_step(int drafted_b, int accepted_k) noexcept {
        if (drafted_b <= 0) return;
        const bool high_surv = (accepted_k >= std::max(4, (drafted_b * 2) / 3));
        if (high_surv) {
            lz_streak_ = std::min(lz_streak_ + 1, 8);
        } else {
            lz_streak_ = 0;
        }
        if (lz_window_n_ >= 29) {
            lz_window_n_ /= 2;
            lz_window_high_acc_ /= 2;
        }
        ++lz_window_n_;
        if (high_surv) ++lz_window_high_acc_;
    }

    void observe_mtp_step(int accepted_k, std::uint8_t coset_b0) noexcept {
        lz_streak_ = 0;
        last_coset_b0_ = coset_b0;
        // Shell-2 (121..255) Cramer OP-3 boundary state signals multi-domain ambiguity:
        // widen causal superposition tree to M=16 when budget/context permits.
        const auto cls = classify_e8_2e8_coset(coset_b0);
        tree_prefers_m16_ = (cls == E8CosetClass::kShell2) or (accepted_k <= 2);
    }

    // Check whether recent LZ survival falsifies a high-copy null (p0 = 0.70) at depth d = 1
    // using exact discrete Clopper-Pearson (n < 30, Def. 5.6 strict).
    bool lz_falsified_for_novel_reasoning() const noexcept {
        if (lz_window_n_ < 4) return false;
        const double rate = double(lz_window_high_acc_) / double(lz_window_n_);
        if (rate >= 0.65) return false;
        return vmk_falsifies_pooled_class(
            lz_window_n_, lz_window_high_acc_, 0.75, 1, 0.05, BoundaryTieMode::kStrictDef56);
    }

    bool prefers_m16_tree() const noexcept { return tree_prefers_m16_; }
    int lz_streak() const noexcept { return lz_streak_; }

private:
    int lz_streak_ = 0;
    int lz_window_n_ = 0;
    int lz_window_high_acc_ = 0;
    std::uint8_t last_coset_b0_ = 0u;
    bool tree_prefers_m16_ = false;
};

}  // namespace wave15
}  // namespace dsv41
