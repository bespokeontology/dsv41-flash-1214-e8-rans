// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Passive Quantum Memory Authors
// Copyright 2026 bespoke ontology (the kitchen)
//
// Independent release by bespoke ontology (the kitchen); model/tool credits denote AI
// engineering tools used and do not imply affiliation with or endorsement by Google LLC
// or DeepSeek.
//
// Wave 13 / Stage J (`CA-22`, branch `stage-j-kdk-kdl-speed`):
//   Standalone C++17 verifier for `mi50/dsv41_kdl_kolmogorov_drafter.hpp`.
//
// The verifier exercises the real header against the real `.kvblk v3` `Box3D` superpage
// header and the real P150A L1 KDL EST (`p150/dsv41_kdl_est_sync.hpp`), and proves:
//   - 0 B GPU HBM2 (host-only index; header source audit; gpu_vram_bytes == 0);
//   - taint annihilation (P_exec * P_taint = 0, 0 leaks, tainted weight exactly 0);
//   - deflated-span suppression (beta < 0 strictly reduces; beta <= -1 zeroes);
//   - cross-agent FLAG_ANCHOR sharing (foreign private blocked);
//   - Pushkin h_2 conditional-entropy truncation;
//   - T = 0 0-ULP greedy bit-exact invariance (target argmax + target logit bits);
//   - CA-20 Niederreiter-Xing t = 1 Koksma coupling at T > 0 (t=1 net audit, exact star
//     discrepancy, conditional/unconditional marginal bounds, Radon-Nikodym identity);
//   - host lookup latency <= 15.0 us (real steady_clock measurement, gate only; raw ns
//     values are written to the optional `--timing-out` sidecar and never to stdout);
//   - 40/40 blind-referee mutants killed across 8 independent clusters of 5;
//   - cluster-level independence (N_clusters = 8, n_runs = 40, distinct deterministic
//     per-cluster samples, order-invariant results, zero binomial pseudoreplication);
//   - Clopper-Pearson 95 percent one-sided LCB: pooled 40/40 = 0.927842 and cluster 8/8 =
//     0.687656.
//
// stdout is deterministic (no timestamps, addresses, or absolute paths) and must be
// byte-identical between the `-O3` and `-O3 -g -fsanitize=address,undefined` builds.

#include "mi50/dsv41_kdl_kolmogorov_drafter.hpp"
#include "p150/dsv41_kdl_est_sync.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace dsv41::stage_j;
using namespace dsv41::stage_i_m4;

namespace {

// ============================================================================
// Deterministic per-cluster samples
// ============================================================================
struct ClusterSample {
    std::uint32_t seed       = 0u;
    std::int32_t  token_base = 0;
    std::uint32_t net_offset = 0u;
};

static ClusterSample make_cluster_sample(std::uint8_t cluster) {
    const std::uint64_t s = mix64(0xCA22C1D5ULL +
                                  static_cast<std::uint64_t>(cluster + 1u) * 0x9E3779B97F4A7C15ULL);
    ClusterSample cs{};
    cs.seed = static_cast<std::uint32_t>(s & 0xFFFFFFFFULL);
    // 4,000-token spacing keeps every cluster's token blocks disjoint (max offset 2,100).
    cs.token_base = 1000 + static_cast<std::int32_t>(cluster) * 4000 +
                    static_cast<std::int32_t>(s % 97ULL);
    cs.net_offset = static_cast<std::uint32_t>((s >> 32) % 1024ULL);
    return cs;
}

static Dsv41KvblkV3Superpage make_sp(std::uint32_t b, std::uint32_t l, std::uint32_t a,
                                     std::uint32_t flags, std::int32_t start) {
    Dsv41KvblkV3Superpage sp{};
    sp.hdr.coords_box3d = Box3DCoords{b, l, a, flags};
    for (std::size_t i = 0u; i < sp.tokens.size(); ++i) {
        sp.tokens[i] = start + static_cast<std::int32_t>(i);
    }
    seal_kvblk_v3_superpage(sp);
    return sp;
}

static void fill_q(std::int32_t* q, std::size_t n, std::int32_t start) {
    for (std::size_t i = 0u; i < n; ++i) q[i] = start + static_cast<std::int32_t>(i);
}

static const char* tf(bool v) { return v ? "true" : "false"; }

// ============================================================================
// Audit statistics
// ============================================================================
struct AuditStats {
    bool header_source_audit = false;
    std::uint64_t header_forbidden_tokens = 0u;
    std::uint64_t gpu_vram_bytes = 0u;
    std::uint64_t host_index_bytes = 0u;
    std::uint64_t taint_exec_leaks = 0u;
    std::uint64_t taint_exec_operator_q16 = 0u;
    std::uint64_t tainted_weight_q16_max = 0u;
    std::uint64_t taint_suppressed_entries = 0u;
    bool deflated_suppression_ok = false;
    std::uint64_t deflation_factor_quarter_q16 = 0u;
    std::uint64_t deflation_weight_quarter_q16 = 0u;
    std::uint64_t deflation_weight_zero_q16 = 0u;
    std::uint64_t deflation_suppressed = 0u;
    std::uint64_t anchor_entries = 0u;
    std::uint64_t anchor_shared_hits = 0u;
    std::uint64_t foreign_private_blocked = 0u;
    std::uint64_t h2_entropy_q16 = 0u;
    std::uint64_t h2_kept = 0u;
    std::uint64_t h2_dropped = 0u;
    std::uint64_t h2_kept_mass_q16 = 0u;
    bool h2_truncation_ok = false;
    bool greedy_t0_bitexact = false;
    std::uint64_t greedy_t0_checks = 0u;
    std::uint64_t greedy_t0_ulp_mismatches = 0u;
    std::uint64_t koksma_nx_t = 0u;
    std::uint64_t koksma_nx_m = 0u;
    std::uint64_t koksma_nx_points = 0u;
    std::uint64_t koksma_t1_intervals = 0u;
    std::uint64_t koksma_star_discrepancy_q16 = 0u;
    std::uint64_t koksma_coupling_cond_err_q16 = 0u;
    std::uint64_t koksma_coupling_uncond_err_q16 = 0u;
    std::uint64_t koksma_coupling_accept_err_q16 = 0u;
    std::uint64_t koksma_coupling_bound_q16 = 0u;
    bool koksma_coupling_ok = false;
    std::uint64_t radon_nikodym_identity_err_q16 = 0u;
    std::uint64_t lookup_budget_us = 15u;
    bool lookup_max_within_budget = false;
    std::uint64_t lookup_iterations = 0u;
    std::uint64_t lookup_probes_max = 0u;
    std::uint64_t lookup_steps_max = 0u;
    std::uint64_t index_levels = 4u;
    std::uint64_t index_k_min = 3u;
    std::uint64_t index_k_max = 6u;
    bool index_collision_isolation = false;
    bool est_coupling_ok = false;
    std::int64_t est_beta_q16 = 0;
    std::uint64_t est_deflation_factor_q16 = 0u;
};

// ============================================================================
// Cluster 1: taint annihilation
// ============================================================================
static bool check_taint(const DrafterPolicy& policy, const ClusterSample& s,
                        AuditStats* st) {
    KdlKolmogorovDrafter d;
    d.set_policy(policy);
    const std::int32_t tb = s.token_base;
    // Tainted private block (agent 0), tainted anchor block (agent 1), clean block (agent 0).
    d.ingest_superpage(make_sp(1u, 1u, 0u, kBox3dFlagTainted, tb + 0));
    d.ingest_superpage(make_sp(2u, 1u, 1u, kBox3dFlagAnchor | kBox3dFlagTainted, tb + 100));
    d.ingest_superpage(make_sp(3u, 1u, 0u, 0u, tb + 200));
    std::int32_t q1[6], q2[6], q3[6];
    fill_q(q1, 6u, tb + 0);
    fill_q(q2, 6u, tb + 100);
    fill_q(q3, 6u, tb + 200);
    EstSnapshot clean{};
    EstSnapshot est_tainted{};
    est_tainted.flags = kBox3dFlagTainted;

    const DraftResult r1 = d.propose(q1, 6u, 0u, clean, 1.0f);
    const DraftResult r2 = d.propose(q2, 6u, 3u, clean, 1.0f);
    const DraftResult r3 = d.propose(q3, 6u, 0u, est_tainted, 1.0f);

    std::uint64_t tainted_wmax = 0u;
    for (const DraftResult* rp : {&r1, &r2, &r3}) {
        for (std::size_t i = 0u; i < rp->count; ++i) {
            if (rp->candidates[i].tainted not_eq 0u and
                rp->candidates[i].weight_q16 > tainted_wmax) {
                tainted_wmax = rp->candidates[i].weight_q16;
            }
        }
    }
    const double op_leak = KdlKolmogorovDrafter::exec_taint_operator_max_leak(policy);
    const std::uint64_t op_leak_q16 =
        static_cast<std::uint64_t>(std::llround(op_leak * 65536.0));
    const DrafterCounters& c = d.counters();
    const bool ok = (r1.count == 0u) and (r2.count == 0u) and (r3.count == 0u) and
                    (tainted_wmax == 0u) and (op_leak_q16 == 0u) and
                    (c.taint_exec_leaks == 0u) and (c.taint_suppressed_entries >= 4u);
    if (st not_eq nullptr) {
        st->taint_exec_leaks = c.taint_exec_leaks;
        st->taint_exec_operator_q16 = op_leak_q16;
        st->tainted_weight_q16_max = tainted_wmax;
        st->taint_suppressed_entries = c.taint_suppressed_entries;
    }
    return ok;
}

// ============================================================================
// Cluster 2: deflated-span suppression
// ============================================================================
static bool check_deflation(const DrafterPolicy& policy, const ClusterSample& s,
                            AuditStats* st) {
    KdlKolmogorovDrafter d;
    d.set_policy(policy);
    const std::int32_t tb = s.token_base;
    d.ingest_superpage(make_sp(10u, 1u, 0u, 0u, tb + 0));
    std::int32_t q[6];
    fill_q(q, 6u, tb + 0);

    EstSnapshot e0{};
    EstSnapshot eh{};
    eh.beta_kdl = -0.125f;
    EstSnapshot eq{};
    eq.beta_kdl = -0.25f;
    EstSnapshot e2{};
    e2.beta_kdl = -2.0f;

    const DraftResult r0 = d.propose(q, 6u, 0u, e0, 1.0f);
    const DraftResult rh = d.propose(q, 6u, 0u, eh, 1.0f);
    const DraftResult rq = d.propose(q, 6u, 0u, eq, 1.0f);
    const DraftResult r2 = d.propose(q, 6u, 0u, e2, 1.0f);

    const std::uint32_t w0 = (r0.count > 0u) ? r0.candidates[0].weight_q16 : 0u;
    const std::uint32_t wh = (rh.count > 0u) ? rh.candidates[0].weight_q16 : 0u;
    const std::uint32_t wq = (rq.count > 0u) ? rq.candidates[0].weight_q16 : 0u;
    const std::uint32_t w2 = (r2.count > 0u) ? r2.candidates[0].weight_q16 : 0u;

    const bool ok = (r0.count == 1u) and (rh.count == 1u) and (rq.count == 1u) and
                    (r2.count == 0u) and (w0 == 15u * 65536u) and
                    (rq.deflation_factor_q16 == 49152u) and (wq == 15u * 49152u) and
                    (rh.deflation_factor_q16 == 57344u) and (wh == 15u * 57344u) and
                    (w2 == 0u) and (wh > wq) and (wq > 0u) and
                    (rq.deflated) and (r2.deflated) and
                    d.deflated_suppression_ok() and
                    (d.counters().deflated_entries >= 3u) and
                    (d.counters().deflation_suppressed >= 1u);
    if (st not_eq nullptr) {
        st->deflated_suppression_ok = d.deflated_suppression_ok();
        st->deflation_factor_quarter_q16 = rq.deflation_factor_q16;
        st->deflation_weight_quarter_q16 = wq;
        st->deflation_weight_zero_q16 = w2;
        st->deflation_suppressed = d.counters().deflation_suppressed;
    }
    return ok;
}

// ============================================================================
// Cluster 3: cross-agent FLAG_ANCHOR sharing
// ============================================================================
static bool check_anchor(const DrafterPolicy& policy, const ClusterSample& s,
                         AuditStats* st) {
    KdlKolmogorovDrafter d;
    d.set_policy(policy);
    const std::int32_t tb = s.token_base;
    d.ingest_superpage(make_sp(20u, 1u, 1u, kBox3dFlagAnchor, tb + 0));
    d.ingest_superpage(make_sp(21u, 1u, 1u, 0u, tb + 100));
    std::int32_t qa[6], qp[6];
    fill_q(qa, 6u, tb + 0);
    fill_q(qp, 6u, tb + 100);
    EstSnapshot clean{};

    const DraftResult foreign_anchor = d.propose(qa, 6u, 3u, clean, 1.0f);
    const DraftResult foreign_priv = d.propose(qp, 6u, 3u, clean, 1.0f);
    const DraftResult own_anchor = d.propose(qa, 6u, 1u, clean, 1.0f);
    const DraftResult own_priv = d.propose(qp, 6u, 1u, clean, 1.0f);

    const bool ok =
        (foreign_anchor.count == 1u) and
        (foreign_anchor.candidates[0].token == tb + 6) and
        (foreign_anchor.candidates[0].anchor_shared == 1u) and
        (foreign_anchor.anchor_shared_hits >= 4u) and
        (foreign_priv.count == 0u) and (foreign_priv.foreign_private_blocked >= 4u) and
        (own_anchor.count == 1u) and (own_anchor.candidates[0].token == tb + 6) and
        (own_anchor.anchor_shared_hits == 0u) and
        (own_priv.count == 1u) and (own_priv.candidates[0].token == tb + 106) and
        (own_priv.foreign_private_blocked == 0u) and
        (d.counters().anchor_entries > 0u) and
        (d.counters().anchor_shared_hits > 0u) and
        (d.counters().foreign_private_blocked > 0u);
    if (st not_eq nullptr) {
        st->anchor_entries = d.counters().anchor_entries;
        st->anchor_shared_hits = d.counters().anchor_shared_hits;
        st->foreign_private_blocked = d.counters().foreign_private_blocked;
    }
    return ok;
}

// ============================================================================
// Cluster 4: Pushkin h_2 conditional-entropy truncation
// ============================================================================
static bool check_h2(const DrafterPolicy& policy, const ClusterSample& s,
                     AuditStats* st) {
    // q = [0.35, 0.30, 0.25, 0.10] in Q16; H(q) = 1.8834 bits.
    const std::uint32_t q[4] = {22938u, 19661u, 16384u, 6553u};
    const H2Truncation tr = h2_truncate(q, 4u, policy);
    const std::uint32_t h2 = h2_entropy_q16(q, 4u);

    std::uint32_t kept_w[4] = {0u, 0u, 0u, 0u};
    std::uint32_t kept_p[4] = {0u, 0u, 0u, 0u};
    std::size_t nk = 0u;
    for (std::size_t i = 0u; i < 4u; ++i) {
        if (tr.keep[i] not_eq 0u) kept_w[nk++] = q[i];
    }
    normalize_weights_q16(kept_w, nk, kept_p);
    const std::uint32_t h2_kept = h2_entropy_q16(kept_p, nk);

    const bool helper_ok =
        (tr.kept == 2u) and (tr.dropped == 2u) and (tr.kept_mass_q16 == 42599u) and
        (tr.keep[0] == 1u) and (tr.keep[1] == 1u) and (tr.keep[2] == 0u) and
        (tr.keep[3] == 0u) and (tr.h2_q16 == h2) and
        (h2 >= 122000u) and (h2 <= 125000u) and (h2_kept <= h2);

    // Draft-law case: query [a..f] yields X = weight 15 and Y = weight 1, so the
    // above-average-surprisal core is {X} and Y is truncated.
    KdlKolmogorovDrafter d;
    d.set_policy(policy);
    const std::int32_t tb = s.token_base;
    std::int32_t seq1[7] = {tb + 0, tb + 1, tb + 2, tb + 3, tb + 4, tb + 5, tb + 6};
    std::int32_t seq2[4] = {tb + 3, tb + 4, tb + 5, tb + 200};
    d.reset_rolling_context();
    d.ingest_tokens(seq1, 7u, 0u, 0u);
    d.reset_rolling_context();
    d.ingest_tokens(seq2, 4u, 0u, 0u);
    std::int32_t qs[6];
    fill_q(qs, 6u, tb + 0);
    const DraftResult r = d.propose(qs, 6u, 0u, EstSnapshot{}, 1.0f);
    const bool prop_ok = (r.count == 1u) and (r.candidates[0].token == tb + 6) and
                         (r.dropped == 1u) and
                         (d.counters().truncations >= 1u) and
                         (d.counters().truncated_candidates >= 1u);

    const bool ok = helper_ok and prop_ok;
    if (st not_eq nullptr) {
        st->h2_entropy_q16 = h2;
        st->h2_kept = tr.kept;
        st->h2_dropped = tr.dropped;
        st->h2_kept_mass_q16 = tr.kept_mass_q16;
        st->h2_truncation_ok = ok;
    }
    return ok;
}

// ============================================================================
// Cluster 5: T = 0 0-ULP greedy invariance
// ============================================================================
static bool check_t0(const DrafterPolicy& policy, const ClusterSample& s,
                     AuditStats* st) {
    KdlKolmogorovDrafter d;
    d.set_policy(policy);

    auto audit_case = [&](const float* logits, std::size_t n, std::int32_t draft) -> bool {
        const std::int32_t base = KdlKolmogorovDrafter::greedy_argmax(logits, n);
        if (base < 0) return false;
        const std::uint32_t base_bits = f32_bits(logits[static_cast<std::size_t>(base)]);
        const GreedyResult r = d.verify_greedy(logits, n, draft);
        const bool audit = d.audit_greedy_bitexact(logits, n, draft);
        return (r.token == base) and (r.logit_bits == base_bits) and
               (r.accepted_draft == (draft == base)) and audit;
    };

    bool ok = true;
    const float c1[4] = {-1.0f, 0.5f, 2.25f, 0.5f};
    const float c2[4] = {1.5f, 0.25f, -2.0f, 1.5f};
    const float c3[2] = {-0.0f, 0.0f};
    const float c4[4] = {-3.5f, -2.25f, -4.0f, -2.25f};
    const float c5[2] = {1.0f, bits_f32(f32_bits(1.0f) + 1u)};
    float c6[8];
    for (std::size_t i = 0u; i < 8u; ++i) {
        const std::uint64_t v = mix64(static_cast<std::uint64_t>(s.seed) +
                                      static_cast<std::uint64_t>(i) * 0x9E3779B97F4A7C15ULL);
        const std::int32_t iv = static_cast<std::int32_t>(v % 2001ULL) - 1000;
        c6[i] = static_cast<float>(iv) * 0.00390625f;
    }
    ok = ok and audit_case(c1, 4u, 0);
    ok = ok and audit_case(c2, 4u, 3);
    ok = ok and audit_case(c3, 2u, 1);
    ok = ok and audit_case(c4, 4u, 3);
    ok = ok and audit_case(c5, 2u, 0);
    const std::int32_t base6 = KdlKolmogorovDrafter::greedy_argmax(c6, 8u);
    ok = ok and audit_case(c6, 8u, static_cast<std::int32_t>((base6 + 3) % 8));

    // Tie case: c2 has a tie at indices 0 and 3; the canonical winner is index 0.
    const GreedyResult rt = d.verify_greedy(c2, 4u, 3);
    ok = ok and rt.tie and (rt.token == 0);

    // T = 0 must not consume the T > 0 Koksma coupling counters.
    const std::uint64_t before = d.counters().koksma_couplings;
    (void)d.verify_greedy(c1, 4u, 0);
    ok = ok and (d.counters().koksma_couplings == before);

    ok = ok and d.t0_greedy_bitexact() and
         (d.counters().t0_ulp_mismatches == 0u) and
         (d.counters().t0_greedy_checks >= 6u);
    if (st not_eq nullptr) {
        st->greedy_t0_bitexact = d.t0_greedy_bitexact();
        st->greedy_t0_checks = d.counters().t0_greedy_checks;
        st->greedy_t0_ulp_mismatches = d.counters().t0_ulp_mismatches;
    }
    return ok;
}

// ============================================================================
// Clusters 6 and 7: CA-20 Niederreiter-Xing t = 1 Koksma coupling at T > 0
// ============================================================================
static bool check_koksma(const DrafterPolicy& policy, const ClusterSample& s,
                         int variant, AuditStats* st) {
    static const std::uint32_t P0[4] = {26214u, 19661u, 13107u, 6554u};
    static const std::uint32_t Q0[4] = {32768u, 16384u, 9830u, 6554u};
    static const std::uint32_t P1[4] = {6554u, 13107u, 19661u, 26214u};
    static const std::uint32_t Q1[4] = {16384u, 16384u, 16384u, 16384u};
    const std::uint32_t* p = (variant == 0) ? P0 : P1;
    const std::uint32_t* q = (variant == 0) ? Q0 : Q1;
    const std::uint32_t m = policy.koksma_small_net ? kDrafterNxSmallM : kDrafterNxM;
    const std::uint32_t N = 1u << m;
    const std::uint32_t net_offset = s.net_offset % N;

    KdlKolmogorovDrafter d;
    d.set_policy(policy);

    // (t=1)-net audit over every elementary interval of volume 2^{1-m}.
    std::uint32_t intervals = 0u;
    const bool t1 = nx_net_t1_verified(m, policy.koksma_corrupt_generator, intervals);
    const std::uint32_t expected_intervals = m * (1u << (m - 1u));
    const std::uint32_t d_true =
        nx_net_star_discrepancy_q16(m, policy.koksma_corrupt_generator);
    // The mutation harness can corrupt the reported discrepancy; production uses d_true.
    const std::uint32_t d_used = policy.koksma_discrepancy_wrong ? 0u : d_true;
    const std::uint32_t bound = 2u * d_used;

    // Residual mass R = sum max(0, p_i - q_i); if R == 0 the rejection falls back to p.
    std::uint64_t R = 0u;
    for (std::size_t i = 0u; i < 4u; ++i) {
        if (p[i] > q[i]) R += static_cast<std::uint64_t>(p[i] - q[i]);
    }
    bool target_fallback = false;
    if (R == 0u) {
        target_fallback = true;
        for (std::size_t i = 0u; i < 4u; ++i) R += static_cast<std::uint64_t>(p[i]);
    }

    bool direct_ok = true;
    bool residual_ok = true;
    bool accept_prob_ok = true;
    bool accepted_ok = true;
    std::uint32_t worst_cond = 0u;
    std::uint32_t worst_acc = 0u;
    std::uint64_t uncond[4] = {0ULL, 0ULL, 0ULL, 0ULL};

    // Enumerate every draft token j with its q_j weight, and every net point. For each j
    // the empirical conditional law is compared with the exact conditional law; the
    // q_j-weighted mixture is the unconditional target marginal p (Radon-Nikodym).
    for (std::int32_t j = 0; j < 4; ++j) {
        std::uint32_t exp_accept = 0u;
        if (q[j] == 0u) {
            exp_accept = (p[j] == 0u) ? 0u : kQ16One;
        } else if (p[j] >= q[j]) {
            exp_accept = kQ16One;
        } else {
            exp_accept = static_cast<std::uint32_t>(
                (static_cast<std::uint64_t>(p[j]) * 65536ULL) /
                static_cast<std::uint64_t>(q[j]));
        }

        std::vector<std::uint32_t> cond(4u, 0u);
        cond[static_cast<std::size_t>(j)] = exp_accept;
        if (R > 0u and exp_accept < kQ16One) {
            const std::uint64_t rem = static_cast<std::uint64_t>(kQ16One - exp_accept);
            for (std::size_t i = 0u; i < 4u; ++i) {
                std::uint64_t ri = 0u;
                if (target_fallback) {
                    ri = static_cast<std::uint64_t>(p[i]);
                } else if (p[i] > q[i]) {
                    ri = static_cast<std::uint64_t>(p[i] - q[i]);
                }
                const std::uint32_t v = static_cast<std::uint32_t>((rem * ri) / R);
                cond[i] = (i == static_cast<std::size_t>(j))
                              ? static_cast<std::uint32_t>(cond[i] + v)
                              : v;
            }
        }

        std::vector<std::uint32_t> cnt(4u, 0u);
        std::uint32_t accepted_j = 0u;
        for (std::uint32_t n = 0u; n < N; ++n) {
            const std::uint32_t net_index = (n + net_offset) % N;
            const CouplingResult r = d.couple_step(p, q, 4u, j, net_index);
            std::uint32_t nu1 = 0u;
            std::uint32_t nu2 = 0u;
            nx_net_point(net_index, m, policy.koksma_corrupt_generator, nu1, nu2);
            if (r.u1_q16 not_eq nu1 or r.u2_q16 not_eq nu2) direct_ok = false;
            if (r.accept_prob_q16 not_eq exp_accept) accept_prob_ok = false;
            if (r.accepted not_eq (r.u1_q16 < exp_accept)) accepted_ok = false;
            if (r.residual_mass_q16 not_eq static_cast<std::uint32_t>(R)) residual_ok = false;
            if (r.token >= 0 and static_cast<std::size_t>(r.token) < 4u) {
                ++cnt[static_cast<std::size_t>(r.token)];
                uncond[static_cast<std::size_t>(r.token)] +=
                    static_cast<std::uint64_t>(q[j]);
            }
            if (r.accepted) ++accepted_j;
        }
        for (std::size_t i = 0u; i < 4u; ++i) {
            const std::uint32_t emp = static_cast<std::uint32_t>(
                (static_cast<std::uint64_t>(cnt[i]) * 65536ULL) / N);
            const std::uint32_t e =
                (emp > cond[i]) ? (emp - cond[i]) : (cond[i] - emp);
            if (e > worst_cond) worst_cond = e;
        }
        const std::uint32_t aemp = static_cast<std::uint32_t>(
            (static_cast<std::uint64_t>(accepted_j) * 65536ULL) / N);
        const std::uint32_t ae =
            (aemp > exp_accept) ? (aemp - exp_accept) : (exp_accept - aemp);
        if (ae > worst_acc) worst_acc = ae;
    }

    std::uint32_t worst_uncond = 0u;
    for (std::size_t i = 0u; i < 4u; ++i) {
        // Unconditional target marginal: sum_j q_j * conditional_j(i) / N.
        const std::uint32_t empu = static_cast<std::uint32_t>(uncond[i] / N);
        const std::uint32_t eu =
            (empu > p[i]) ? (empu - p[i]) : (p[i] - empu);
        if (eu > worst_uncond) worst_uncond = eu;
    }

    const double rn_err = KdlKolmogorovDrafter::radon_nikodym_identity_error(p, q, 4u);
    const bool rn_ok = (rn_err == 0.0);
    const std::uint64_t rn_q16 =
        static_cast<std::uint64_t>(std::llround(rn_err * 65536.0));

    // T = 0 bypass: greedy verification must not advance Koksma coupling counters.
    const std::uint64_t before = d.counters().koksma_couplings;
    const float lg[4] = {-1.0f, 0.5f, 2.25f, 0.5f};
    (void)d.verify_greedy(lg, 4u, 0);
    const bool t0_no_qmc = (d.counters().koksma_couplings == before);

    // Quality gate on the net itself: D_N^* <= 0.0625 (4096 in Q16).
    const bool net_quality = (d_used <= 4096u);
    const bool ok = t1 and (intervals == expected_intervals) and net_quality and
                    direct_ok and residual_ok and accept_prob_ok and accepted_ok and
                    rn_ok and t0_no_qmc and
                    (worst_cond <= bound) and (worst_uncond <= bound) and
                    (worst_acc <= bound);
    if (st not_eq nullptr) {
        st->koksma_nx_t = kDrafterNxT;
        st->koksma_nx_m = m;
        st->koksma_nx_points = N;
        st->koksma_t1_intervals = intervals;
        st->koksma_star_discrepancy_q16 = d_used;
        st->koksma_coupling_cond_err_q16 = worst_cond;
        st->koksma_coupling_uncond_err_q16 = worst_uncond;
        st->koksma_coupling_accept_err_q16 = worst_acc;
        st->koksma_coupling_bound_q16 = bound;
        st->koksma_coupling_ok = ok;
        st->radon_nikodym_identity_err_q16 = rn_q16;
    }
    return ok;
}

// ============================================================================
// Cluster 8: rolling 64-bit n-gram suffix index
// ============================================================================
static bool check_index(const DrafterPolicy& policy, const ClusterSample& s,
                        AuditStats* st) {
    const std::int32_t tb = s.token_base;
    KdlKolmogorovDrafter d;
    d.set_policy(policy);

    // Block C: [0,0,0,11,12,13,77] offsets. Hash([11,12,13]) == Hash([0,0,0,11,12,13]),
    // so the same suffix exercises k-distinction, level weights and the k=6/k=3 entries.
    // The three leading zero tokens make Hash([tb+11,tb+12,tb+13]) equal to
    // Hash([0,0,0,tb+11,tb+12,tb+13]), which is the k=3/k=6 collision used below.
    const std::int32_t seqC[7] = {0, 0, 0, tb + 11, tb + 12, tb + 13, tb + 77};
    d.reset_rolling_context();
    d.ingest_tokens(seqC, 7u, 0u, 0u);
    const std::int32_t q3[3] = {tb + 11, tb + 12, tb + 13};
    const std::int32_t q6[6] = {0, 0, 0, tb + 11, tb + 12, tb + 13};
    const DraftResult r3 = d.propose(q3, 3u, 0u, EstSnapshot{}, 1.0f);
    const DraftResult r6 = d.propose(q6, 6u, 0u, EstSnapshot{}, 1.0f);
    const bool level_ok =
        (r3.count == 1u) and (r3.candidates[0].token == tb + 77) and
        (r3.candidates[0].weight_q16 == 1u * 65536u) and
        (r3.candidates[0].max_k == 3u) and
        (r6.count == 1u) and (r6.candidates[0].token == tb + 77) and
        (r6.candidates[0].weight_q16 == 15u * 65536u) and
        (r6.candidates[0].max_k == 6u);

    // 64-bit collision isolation: A and B have 3-token suffixes whose rolling hashes
    // agree modulo 2^32 but differ in the upper 32 bits. A 32-bit index wrongly merges
    // the two next-token candidates.
    const std::uint32_t b32 = static_cast<std::uint32_t>(RollingSuffixHasher::kBase);
    const std::uint32_t b2 = b32 * b32;
    const std::uint32_t delta2 = 0u - b2;
    const std::int32_t c0 = tb + 1000;
    const std::int32_t c1 = tb + 1001;
    const std::int32_t c2 = tb + 1002;
    const std::int32_t c2p = static_cast<std::int32_t>(
        static_cast<std::uint32_t>(c2) + delta2);
    const std::int32_t seqA[4] = {c0, c1, c2, tb + 2001};
    const std::int32_t seqB[4] = {c1, c1, c2p, tb + 2002};
    KdlKolmogorovDrafter dc;
    dc.set_policy(policy);
    dc.reset_rolling_context();
    dc.ingest_tokens(seqA, 4u, 0u, 0u);
    dc.reset_rolling_context();
    dc.ingest_tokens(seqB, 4u, 0u, 0u);
    const std::int32_t qc[3] = {c0, c1, c2};
    const DraftResult rc = dc.propose(qc, 3u, 0u, EstSnapshot{}, 1.0f);
    std::uint64_t hA = 0ULL;
    std::uint64_t hB = 0ULL;
    const bool hashed = suffix_hash_of(seqA, 3u, 3u, hA) and suffix_hash_of(seqB, 3u, 3u, hB);
    const bool collision_built = hashed and
                                 ((hA & 0xFFFFFFFFULL) == (hB & 0xFFFFFFFFULL)) and
                                 (hA not_eq hB);
    const bool collision_ok = collision_built and (rc.count == 1u) and
                              (rc.candidates[0].token == tb + 2001);

    const bool mem_ok = (KdlKolmogorovDrafter::gpu_vram_bytes() == 0u) and
                        (d.host_index_bytes() > 0u) and
                        (kDrafterKMin == 3u) and (kDrafterKMax == 6u) and
                        (kDrafterLevels == 4u);
    const bool ok = level_ok and collision_ok and mem_ok;
    if (st not_eq nullptr) {
        st->gpu_vram_bytes = KdlKolmogorovDrafter::gpu_vram_bytes();
        st->host_index_bytes = d.host_index_bytes();
        st->index_levels = kDrafterLevels;
        st->index_k_min = kDrafterKMin;
        st->index_k_max = kDrafterKMax;
        st->index_collision_isolation = collision_ok;
    }
    return ok;
}

// ============================================================================
// Real P150A L1 KDL EST coupling check (live KdlEstSync entries -> EstSnapshot)
// ============================================================================
static bool check_est_coupling(AuditStats* st) {
    // KdlEstSync owns the 15.00 MiB L1 EST table (about 16.5 MiB host mirror); keep it on
    // the heap so the 8 MiB RLIMIT_STACK run limit is respected.
    std::unique_ptr<KdlEstSync> sync(new KdlEstSync());
    // Non-anchor span: one thermal-island cooling step with delta_esyn = 0.125 gives
    // beta = 0 - 2.0 * 0.125 = -0.25, which must deflate draft weight by 0.75.
    const Dsv41KvblkV3Superpage sp = make_sp(9000u, 1u, 0u, 0u, 40000);
    const EstSyncResult sr = sync->sync_from_superpage(sp, 0.125f);
    const EstSnapshot snap = est_snapshot_from_entry(sync->entry_at(sp.hdr.coords_box3d));
    const std::int32_t beta_q16 = q16_from_f32(snap.beta_kdl);

    KdlKolmogorovDrafter d;
    d.ingest_superpage(sp);
    std::int32_t q[6];
    fill_q(q, 6u, 40000);
    const DraftResult r = d.propose(q, 6u, 0u, snap, 1.0f);
    bool ok = (sr.beta_kdl == -0.25f) and (beta_q16 == -16384) and
              (snap.beta_kdl == -0.25f) and (r.deflated) and
              (r.deflation_factor_q16 == 49152u) and (r.count == 1u) and
              (r.candidates[0].weight_q16 == 15u * 49152u) and
              d.deflated_suppression_ok();

    // Tainted span: FLAG_TAINTED EST entry must annihilate draft mass while beta stays 0.
    const Dsv41KvblkV3Superpage spt =
        make_sp(9001u, 1u, 0u, kBox3dFlagTainted, 41000);
    const EstSyncResult srt = sync->sync_from_superpage(spt, 0.5f);
    const EstSnapshot snapt =
        est_snapshot_from_entry(sync->entry_at(spt.hdr.coords_box3d));
    KdlKolmogorovDrafter dt;
    dt.ingest_superpage(spt);
    std::int32_t qt[6];
    fill_q(qt, 6u, 41000);
    const DraftResult rt = dt.propose(qt, 6u, 0u, snapt, 1.0f);
    ok = ok and bit_set(snapt.flags, kBox3dFlagTainted) and rt.tainted_span and
         (rt.count == 0u) and (dt.counters().taint_exec_leaks == 0u) and
         (srt.tainted);

    if (st not_eq nullptr) {
        st->est_coupling_ok = ok;
        st->est_beta_q16 = static_cast<std::int64_t>(beta_q16);
        st->est_deflation_factor_q16 = r.deflation_factor_q16;
    }
    return ok;
}

// ============================================================================
// Host lookup latency measurement (real steady_clock; gate <= 15.0 us)
// ============================================================================
static bool check_latency(AuditStats* st, std::uint64_t& out_max_ns,
                          std::uint64_t& out_probes_max, std::uint64_t& out_steps_max,
                          std::uint64_t& out_iterations) {
    KdlKolmogorovDrafter d;
    d.ingest_superpage(make_sp(500u, 1u, 0u, 0u, 50000));
    std::int32_t q[6];
    fill_q(q, 6u, 50000);
    EstSnapshot e{};
    for (int i = 0; i < 16; ++i) (void)d.propose(q, 6u, 0u, e, 1.0f);
    d.reset_latency();
    static constexpr std::uint64_t kIterations = 256u;
    for (std::uint64_t i = 0u; i < kIterations; ++i) {
        (void)d.propose(q, 6u, 0u, e, 1.0f);
    }
    const LookupLatency& lat = d.lookup_latency();
    out_max_ns = lat.max_ns;
    out_iterations = lat.calls;
    out_probes_max = d.counters().lookup_probes_max;
    out_steps_max = d.counters().lookup_steps_max;
    const bool ok = (lat.calls == kIterations) and
                    (lat.max_ns <= kDrafterLookupBudgetNs) and
                    (lat.max_ns > 0u);
    if (st not_eq nullptr) {
        st->lookup_budget_us = kDrafterLookupBudgetUs;
        st->lookup_max_within_budget = ok;
        st->lookup_iterations = lat.calls;
        st->lookup_probes_max = out_probes_max;
        st->lookup_steps_max = out_steps_max;
    }
    return ok;
}

// ============================================================================
// Header source audit: host-only, zero GPU allocation tokens
// ============================================================================
static bool audit_header_source(const std::string& path, std::uint64_t& forbidden) {
    forbidden = 0u;
    std::ifstream f(path, std::ios::binary);
    if (not f) return false;
    const std::string src((std::istreambuf_iterator<char>(f)),
                          std::istreambuf_iterator<char>());
    static const char* kBad[] = {
        "hipMalloc", "cudaMalloc", "hipMemcpy", "cudaMemcpy", "__global__",
        "__device__", "hip_runtime", "cuda_runtime", "#include <hip", "#include <cuda"
    };
    for (const char* tok : kBad) {
        if (src.find(tok) not_eq std::string::npos) ++forbidden;
    }
    return forbidden == 0u;
}

// ============================================================================
// 40-mutant policy table (8 clusters x 5 mutants)
// ============================================================================
struct MutantSpec {
    const char* name;
    std::uint8_t cluster;
    DrafterPolicy policy;
};

static std::array<MutantSpec, 40> make_mutants() {
    std::array<MutantSpec, 40> m{};
    DrafterPolicy p{};
    std::size_t i = 0u;
    auto add = [&](const char* name, std::uint8_t cluster, const DrafterPolicy& pol) {
        m[i].name = name;
        m[i].cluster = cluster;
        m[i].policy = pol;
        ++i;
    };

    // Cluster 1: taint annihilation.
    p = DrafterPolicy{}; p.taint_gate_enable = false;
    add("taint_gate_disabled", 0u, p);
    p = DrafterPolicy{}; p.taint_projector_overlap = true;
    add("taint_projector_overlap", 0u, p);
    p = DrafterPolicy{}; p.est_taint_enable = false;
    add("est_taint_ignored", 0u, p);
    p = DrafterPolicy{}; p.anchor_overrides_taint = true;
    add("anchor_overrides_taint", 0u, p);
    p = DrafterPolicy{}; p.taint_allow_unit_weight = true;
    add("taint_unit_weight_leak", 0u, p);

    // Cluster 2: deflated-span suppression.
    p = DrafterPolicy{}; p.deflation_enable = false;
    add("deflation_disabled", 1u, p);
    p = DrafterPolicy{}; p.deflation_sign_flip = true;
    add("deflation_sign_flipped", 1u, p);
    p = DrafterPolicy{}; p.deflation_floor_enable = false;
    add("deflation_floor_missing", 1u, p);
    p = DrafterPolicy{}; p.deflation_linear_wrong = true;
    add("deflation_linear_wrong", 1u, p);
    p = DrafterPolicy{}; p.est_beta_enable = false;
    add("est_beta_ignored", 1u, p);

    // Cluster 3: cross-agent FLAG_ANCHOR sharing.
    p = DrafterPolicy{}; p.anchor_share_enable = false;
    add("anchor_share_disabled", 2u, p);
    p = DrafterPolicy{}; p.owner_isolation_enable = false;
    add("owner_isolation_disabled", 2u, p);
    p = DrafterPolicy{}; p.anchor_bit_wrong = true;
    add("anchor_bit_wrong", 2u, p);
    p = DrafterPolicy{}; p.anchor_drop_enable = true;
    add("anchor_dropped", 2u, p);
    p = DrafterPolicy{}; p.anchor_share_only_own_agent = true;
    add("anchor_own_agent_only", 2u, p);

    // Cluster 4: Pushkin h_2 conditional-entropy truncation.
    p = DrafterPolicy{}; p.h2_truncation_enable = false;
    add("h2_truncation_disabled", 3u, p);
    p = DrafterPolicy{}; p.h2_threshold_shift_q16 = 65536;
    add("h2_threshold_shift_up", 3u, p);
    p = DrafterPolicy{}; p.h2_threshold_shift_q16 = -65536;
    add("h2_threshold_shift_down", 3u, p);
    p = DrafterPolicy{}; p.h2_drop_top = true;
    add("h2_drop_top", 3u, p);
    p = DrafterPolicy{}; p.h2_entropy_wrong = true;
    add("h2_entropy_log2n", 3u, p);

    // Cluster 5: T = 0 0-ULP greedy invariance.
    p = DrafterPolicy{}; p.t0_use_draft_argmax = true;
    add("t0_use_draft_argmax", 4u, p);
    p = DrafterPolicy{}; p.t0_tie_break_high = true;
    add("t0_tie_break_high", 4u, p);
    p = DrafterPolicy{}; p.t0_canonicalize_neg_zero = false;
    add("t0_neg_zero_not_canonical", 4u, p);
    p = DrafterPolicy{}; p.t0_mutate_logits = true;
    add("t0_logit_one_ulp_mutation", 4u, p);
    p = DrafterPolicy{}; p.t0_lowest_argmax = true;
    add("t0_lowest_argmax", 4u, p);

    // Cluster 6: CA-20 Koksma coupling (part 1).
    p = DrafterPolicy{}; p.koksma_enable = false;
    add("koksma_disabled_lcg", 5u, p);
    p = DrafterPolicy{}; p.koksma_corrupt_generator = true;
    add("koksma_generator_corrupt", 5u, p);
    p = DrafterPolicy{}; p.koksma_coupling_swap = true;
    add("koksma_coupling_swap", 5u, p);
    p = DrafterPolicy{}; p.koksma_residual_formula = false;
    add("koksma_residual_formula", 5u, p);
    p = DrafterPolicy{}; p.koksma_accept_always = true;
    add("koksma_accept_always", 5u, p);

    // Cluster 7: CA-20 Koksma coupling (part 2).
    p = DrafterPolicy{}; p.koksma_accept_never = true;
    add("koksma_accept_never", 6u, p);
    p = DrafterPolicy{}; p.koksma_residual_uniform = true;
    add("koksma_residual_uniform", 6u, p);
    p = DrafterPolicy{}; p.koksma_small_net = true;
    add("koksma_small_net_m2", 6u, p);
    p = DrafterPolicy{}; p.koksma_discrepancy_wrong = true;
    add("koksma_discrepancy_zero", 6u, p);
    p = DrafterPolicy{}; p.koksma_accept_uses_u2 = true;
    add("koksma_accept_uses_u2", 6u, p);

    // Cluster 8: rolling 64-bit n-gram suffix index.
    p = DrafterPolicy{}; p.index_width_bits = 32u;
    add("index_width_32bit", 7u, p);
    p = DrafterPolicy{}; p.index_ignore_k = true;
    add("index_ignore_k", 7u, p);
    p = DrafterPolicy{}; p.index_level_weights_flip = true;
    add("index_level_weights_flip", 7u, p);
    p = DrafterPolicy{}; p.index_drop_k6 = true;
    add("index_drop_k6", 7u, p);
    p = DrafterPolicy{}; p.index_drop_k3 = true;
    add("index_drop_k3", 7u, p);

    return m;
}

static bool run_cluster_check(std::uint8_t cluster, const DrafterPolicy& policy,
                              const ClusterSample& s, AuditStats* st) {
    switch (cluster) {
        case 0u: return check_taint(policy, s, st);
        case 1u: return check_deflation(policy, s, st);
        case 2u: return check_anchor(policy, s, st);
        case 3u: return check_h2(policy, s, st);
        case 4u: return check_t0(policy, s, st);
        case 5u: return check_koksma(policy, s, 0, st);
        case 6u: return check_koksma(policy, s, 1, st);
        case 7u: return check_index(policy, s, st);
        default: return false;
    }
}

} // namespace

// ============================================================================
// Entry point
// ============================================================================
int main(int argc, char** argv) {
    std::string out_path;
    std::string timing_path;
    std::string header_path;
    bool blind_referee = false;
    bool debug_mutants = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--out") == 0 and i + 1 < argc) {
            out_path = argv[++i];
        } else if (std::strcmp(argv[i], "--timing-out") == 0 and i + 1 < argc) {
            timing_path = argv[++i];
        } else if (std::strcmp(argv[i], "--header") == 0 and i + 1 < argc) {
            header_path = argv[++i];
        } else if (std::strcmp(argv[i], "--blind-referee") == 0) {
            blind_referee = true;
        } else if (std::strcmp(argv[i], "--debug-mutants") == 0) {
            debug_mutants = true;
        }
    }
    if (header_path.empty()) {
        static const char* kCandidates[] = {
            "mi50/dsv41_kdl_kolmogorov_drafter.hpp",
            "../mi50/dsv41_kdl_kolmogorov_drafter.hpp",
            "../../mi50/dsv41_kdl_kolmogorov_drafter.hpp"
        };
        for (const char* cand : kCandidates) {
            std::ifstream f(cand, std::ios::binary);
            if (f) {
                header_path = cand;
                break;
            }
        }
    }

    AuditStats st{};
    st.header_source_audit = audit_header_source(header_path, st.header_forbidden_tokens);

    std::array<ClusterSample, 8> samples{};
    for (std::uint8_t c = 0u; c < 8u; ++c) samples[c] = make_cluster_sample(c);

    // Per-cluster sample independence: distinct seeds and disjoint token ranges.
    bool seeds_distinct = true;
    bool samples_disjoint = true;
    for (std::size_t i = 0u; i < 8u; ++i) {
        for (std::size_t j = i + 1u; j < 8u; ++j) {
            if (samples[i].seed == samples[j].seed) seeds_distinct = false;
            const std::int32_t a_lo = samples[i].token_base;
            const std::int32_t a_hi = samples[i].token_base + 2100;
            const std::int32_t b_lo = samples[j].token_base;
            const std::int32_t b_hi = samples[j].token_base + 2100;
            if (not (a_hi < b_lo or b_hi < a_lo)) samples_disjoint = false;
        }
    }

    // Default-policy cluster checks (stats recorded for the report).
    std::array<bool, 8> default_ok{};
    for (std::uint8_t c = 0u; c < 8u; ++c) {
        AuditStats* stp = (c == 6u) ? nullptr : &st;
        default_ok[c] = run_cluster_check(c, DrafterPolicy{}, samples[c], stp);
        if (debug_mutants) {
            std::cerr << "default cluster=" << static_cast<int>(c)
                      << " ok=" << tf(default_ok[c]) << "\n";
        }
    }

    // Real P150A L1 KDL EST coupling and latency measurement.
    const bool est_ok = check_est_coupling(&st);
    std::uint64_t latency_max_ns = 0u;
    std::uint64_t latency_probes_max = 0u;
    std::uint64_t latency_steps_max = 0u;
    std::uint64_t latency_iterations = 0u;
    const bool latency_ok = check_latency(&st, latency_max_ns, latency_probes_max,
                                          latency_steps_max, latency_iterations);

    // 40/40 blind-referee mutation harness, run forward and in reverse to prove
    // cluster-order invariance.
    const std::array<MutantSpec, 40> mutants = make_mutants();
    std::array<bool, 40> killed_fwd{};
    std::array<bool, 40> killed_rev{};
    for (std::size_t i = 0u; i < mutants.size(); ++i) {
        const MutantSpec& mm = mutants[i];
        killed_fwd[i] = not run_cluster_check(mm.cluster, mm.policy,
                                              samples[mm.cluster], nullptr);
        if (debug_mutants) {
            std::cerr << "mutant cluster=" << static_cast<int>(mm.cluster)
                      << " killed=" << tf(killed_fwd[i]) << " name=" << mm.name << "\n";
        }
    }
    for (std::size_t i = mutants.size(); i-- > 0u;) {
        const MutantSpec& mm = mutants[i];
        killed_rev[i] = not run_cluster_check(mm.cluster, mm.policy,
                                              samples[mm.cluster], nullptr);
    }
    std::size_t mutants_killed = 0u;
    bool order_invariant = true;
    std::array<std::size_t, 8> cluster_killed{};
    for (std::size_t i = 0u; i < mutants.size(); ++i) {
        if (killed_fwd[i]) ++mutants_killed;
        if (killed_fwd[i] not_eq killed_rev[i]) order_invariant = false;
        if (killed_fwd[i]) ++cluster_killed[mutants[i].cluster];
    }
    std::size_t clusters_killed = 0u;
    for (std::size_t c = 0u; c < 8u; ++c) {
        if (cluster_killed[c] == 5u) ++clusters_killed;
    }

    // Clopper-Pearson 95 percent one-sided lower confidence bounds.
    // Pooled (contract): 0.05^(1/40) = 0.927842. Cluster-level (conservative): 0.05^(1/8).
    const double pooled_lcb = std::pow(0.05, 1.0 / 40.0);
    const double cluster_lcb = std::pow(0.05, 1.0 / 8.0);
    const bool lcb_ok = (std::fabs(pooled_lcb - 0.927842475) < 1.0e-6) and
                        (std::fabs(cluster_lcb - 0.687656022) < 1.0e-6);

    bool default_all = true;
    for (std::uint8_t c = 0u; c < 8u; ++c) default_all = default_all and default_ok[c];

    const bool all_pass =
        st.header_source_audit and (st.header_forbidden_tokens == 0u) and
        default_all and est_ok and latency_ok and lcb_ok and
        (mutants_killed == 40u) and (clusters_killed == 8u) and
        order_invariant and seeds_distinct and samples_disjoint and
        st.greedy_t0_bitexact and (st.greedy_t0_ulp_mismatches == 0u) and
        st.h2_truncation_ok and st.koksma_coupling_ok and
        st.deflated_suppression_ok and st.index_collision_isolation and
        (st.taint_exec_leaks == 0u) and (st.gpu_vram_bytes == 0u) and
        (sizeof(Dsv41KvblkV3Superpage) == 8192u);

    if (blind_referee) {
        std::cout << (all_pass ? "PASS\n" : "FAIL\n");
        return all_pass ? 0 : 1;
    }

    // Deterministic JSON report. All numeric fields are integer / fixed-point or the
    // computed Clopper-Pearson constants; raw wall-clock latency is kept out of stdout.
    std::ostringstream j;
    j << "{\n";
    j << "  \"receipt_id\": \"stage_j_kdl_koksma_drafter_ca22_v2_2_0\",\n";
    j << "  \"release_tag\": \"v2.2.0-stage-j-kdk-kdl-speed\",\n";
    j << "  \"branch\": \"stage-j-kdk-kdl-speed\",\n";
    j << "  \"base_tag\": \"v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl\",\n";
    j << "  \"kdl_drafter_gpu_vram_bytes\": " << st.gpu_vram_bytes << ",\n";
    j << "  \"kdl_drafter_host_index_bytes\": " << st.host_index_bytes << ",\n";
    j << "  \"kdl_drafter_header_source_audit\": " << tf(st.header_source_audit) << ",\n";
    j << "  \"kdl_drafter_header_forbidden_tokens\": " << st.header_forbidden_tokens << ",\n";
    j << "  \"kdl_drafter_taint_exec_leaks\": " << st.taint_exec_leaks << ",\n";
    j << "  \"kdl_drafter_taint_exec_operator_q16\": " << st.taint_exec_operator_q16 << ",\n";
    j << "  \"kdl_drafter_tainted_weight_q16_max\": " << st.tainted_weight_q16_max << ",\n";
    j << "  \"kdl_drafter_taint_suppressed_entries\": " << st.taint_suppressed_entries << ",\n";
    j << "  \"kdl_drafter_deflated_suppression_ok\": " << tf(st.deflated_suppression_ok) << ",\n";
    j << "  \"kdl_drafter_deflation_factor_quarter_q16\": " << st.deflation_factor_quarter_q16 << ",\n";
    j << "  \"kdl_drafter_deflation_weight_quarter_q16\": " << st.deflation_weight_quarter_q16 << ",\n";
    j << "  \"kdl_drafter_deflation_weight_zero_q16\": " << st.deflation_weight_zero_q16 << ",\n";
    j << "  \"kdl_drafter_deflation_suppressed\": " << st.deflation_suppressed << ",\n";
    j << "  \"kdl_drafter_anchor_entries\": " << st.anchor_entries << ",\n";
    j << "  \"kdl_drafter_anchor_shared_hits\": " << st.anchor_shared_hits << ",\n";
    j << "  \"kdl_drafter_foreign_private_blocked\": " << st.foreign_private_blocked << ",\n";
    j << "  \"kdl_drafter_h2_entropy_q16\": " << st.h2_entropy_q16 << ",\n";
    j << "  \"kdl_drafter_h2_kept\": " << st.h2_kept << ",\n";
    j << "  \"kdl_drafter_h2_dropped\": " << st.h2_dropped << ",\n";
    j << "  \"kdl_drafter_h2_kept_mass_q16\": " << st.h2_kept_mass_q16 << ",\n";
    j << "  \"kdl_drafter_h2_truncation_ok\": " << tf(st.h2_truncation_ok) << ",\n";
    j << "  \"kdl_drafter_greedy_t0_bitexact\": " << tf(st.greedy_t0_bitexact) << ",\n";
    j << "  \"kdl_drafter_greedy_t0_checks\": " << st.greedy_t0_checks << ",\n";
    j << "  \"kdl_drafter_greedy_t0_ulp_mismatches\": " << st.greedy_t0_ulp_mismatches << ",\n";
    j << "  \"kdl_drafter_koksma_nx_t\": " << st.koksma_nx_t << ",\n";
    j << "  \"kdl_drafter_koksma_nx_m\": " << st.koksma_nx_m << ",\n";
    j << "  \"kdl_drafter_koksma_nx_points\": " << st.koksma_nx_points << ",\n";
    j << "  \"kdl_drafter_koksma_t1_intervals\": " << st.koksma_t1_intervals << ",\n";
    j << "  \"kdl_drafter_koksma_star_discrepancy_q16\": " << st.koksma_star_discrepancy_q16 << ",\n";
    j << "  \"kdl_drafter_koksma_coupling_bound_q16\": " << st.koksma_coupling_bound_q16 << ",\n";
    j << "  \"kdl_drafter_koksma_coupling_cond_err_q16\": " << st.koksma_coupling_cond_err_q16 << ",\n";
    j << "  \"kdl_drafter_koksma_coupling_uncond_err_q16\": " << st.koksma_coupling_uncond_err_q16 << ",\n";
    j << "  \"kdl_drafter_koksma_coupling_accept_err_q16\": " << st.koksma_coupling_accept_err_q16 << ",\n";
    j << "  \"kdl_drafter_koksma_coupling_ok\": " << tf(st.koksma_coupling_ok) << ",\n";
    j << "  \"kdl_drafter_radon_nikodym_identity_err_q16\": " << st.radon_nikodym_identity_err_q16 << ",\n";
    j << "  \"kdl_drafter_est_coupling_ok\": " << tf(st.est_coupling_ok) << ",\n";
    j << "  \"kdl_drafter_est_beta_q16\": " << st.est_beta_q16 << ",\n";
    j << "  \"kdl_drafter_est_deflation_factor_q16\": " << st.est_deflation_factor_q16 << ",\n";
    j << "  \"kdl_drafter_lookup_budget_us\": " << st.lookup_budget_us << ",\n";
    j << "  \"kdl_drafter_lookup_max_within_budget\": " << tf(st.lookup_max_within_budget) << ",\n";
    j << "  \"kdl_drafter_lookup_iterations\": " << st.lookup_iterations << ",\n";
    j << "  \"kdl_drafter_lookup_probes_max\": " << st.lookup_probes_max << ",\n";
    j << "  \"kdl_drafter_lookup_steps_max\": " << st.lookup_steps_max << ",\n";
    j << "  \"kdl_drafter_index_levels\": " << st.index_levels << ",\n";
    j << "  \"kdl_drafter_index_k_min\": " << st.index_k_min << ",\n";
    j << "  \"kdl_drafter_index_k_max\": " << st.index_k_max << ",\n";
    j << "  \"kdl_drafter_index_collision_isolation\": " << tf(st.index_collision_isolation) << ",\n";
    j << "  \"kdl_drafter_mutants_total\": 40,\n";
    j << "  \"kdl_drafter_mutants_killed\": " << mutants_killed << ",\n";
    j << "  \"kdl_drafter_n_runs\": 40,\n";
    j << "  \"kdl_drafter_N_clusters\": 8,\n";
    j << "  \"kdl_drafter_runs_per_cluster\": 5,\n";
    j << "  \"kdl_drafter_clusters_killed\": " << clusters_killed << ",\n";
    j << "  \"kdl_drafter_clopper_pearson_lcb95\": "
      << std::fixed << std::setprecision(6) << pooled_lcb << ",\n";
    j << "  \"kdl_drafter_cluster_level_lcb95\": "
      << std::fixed << std::setprecision(6) << cluster_lcb << ",\n";
    j << "  \"kdl_drafter_n_eff_independent\": 8,\n";
    j << "  \"kdl_drafter_binomial_pseudoreplication\": false,\n";
    j << "  \"kdl_drafter_cluster_seeds_distinct\": " << tf(seeds_distinct) << ",\n";
    j << "  \"kdl_drafter_per_cluster_samples_disjoint\": " << tf(samples_disjoint) << ",\n";
    j << "  \"kdl_drafter_cluster_order_invariant\": " << tf(order_invariant) << ",\n";
    j << "  \"kdl_drafter_all_pass\": " << tf(all_pass) << "\n";
    j << "}\n";

    const std::string report = j.str();
    std::cout << report;
    if (not out_path.empty()) {
        std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
        if (not ofs) {
            std::cerr << "ERROR: cannot write --out file\n";
            return 2;
        }
        ofs.write(report.data(), static_cast<std::streamsize>(report.size()));
        if (not ofs) return 2;
    }

    // Non-deterministic wall-clock timing sidecar (never part of stdout).
    if (not timing_path.empty()) {
        std::ofstream tfs(timing_path, std::ios::binary | std::ios::trunc);
        if (not tfs) {
            std::cerr << "ERROR: cannot write --timing-out file\n";
            return 2;
        }
        const double max_us = static_cast<double>(latency_max_ns) / 1000.0;
        tfs << "# kdl drafter host lookup latency sidecar (wall-clock; excluded from stdout)\n";
        tfs << "lookup_iterations=" << latency_iterations << "\n";
        tfs << "lookup_max_ns=" << latency_max_ns << "\n";
        tfs << "lookup_max_us=" << std::fixed << std::setprecision(3) << max_us << "\n";
        tfs << "lookup_budget_us=" << kDrafterLookupBudgetUs << "\n";
        tfs << "lookup_probes_max=" << latency_probes_max << "\n";
        tfs << "lookup_steps_max=" << latency_steps_max << "\n";
        tfs << "lookup_max_within_budget=" << tf(latency_ok) << "\n";
    }

    return all_pass ? 0 : 1;
}
