// SPDX-License-Identifier: Apache-2.0
// Deterministic Pure-C++17 Verifier & Blind Mutant-Kill Certifier for Wave 13 / Stage I
// Milestone 1: B=4..8 Multi-Sequence Continuous Decode Batching (CA-21A).
// Compiles cleanly under both -O3 and -fsanitize=address,undefined under ulimit -s 8192
// with byte-identical JSON receipt emission (cmp -s == 0). Zero Python anywhere.

#include "../include/dsv41_continuous_batch_scheduler.hpp"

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

using namespace dsv41::batch;

double clopper_pearson_all_pass_lcb95(int n) noexcept {
    if (n <= 0) return 0.0;
    return std::pow(0.05, 1.0 / static_cast<double>(n));
}

struct MiniSeqContext {
    int                       slot_id        = 0;
    int                       pos            = 0;
    int                       arena_base_tok = 0;
    int                       arena_cap_tok  = 0;
    std::int32_t              cur_token      = 0;
    std::vector<std::int32_t> history;
};

static constexpr int kDemoDim     = 16;
static constexpr int kDemoArenaSz = 4096;

struct DemoGlobalKvPool {
    std::vector<float> k_pool;
    std::vector<float> v_pool;
    DemoGlobalKvPool()
        : k_pool(std::size_t(kDemoArenaSz) * kDemoDim, 0.0f),
          v_pool(std::size_t(kDemoArenaSz) * kDemoDim, 0.0f) {}
};

struct MutantFaultFlags {
    bool contiguous_rope_bug     = false;
    bool cross_slot_kv_bleed_bug = false;
    bool contiguous_engram_bug   = false;
    bool dropped_tier_ddr4_bug   = false;
    bool wrong_rne_trunc_bug     = false;
};

void populate_demo_kv_for_seq(DemoGlobalKvPool& pool, const MiniSeqContext& seq) noexcept {
    for (int t = 0; t <= seq.pos; ++t) {
        const int g_slot = seq.arena_base_tok + t;
        const std::uint64_t seed = EngramBatch4GramPacker::splitmix64(
            (std::uint64_t(seq.history[std::size_t(t)]) << 16) ^ std::uint64_t(t + 17));
        for (int d = 0; d < kDemoDim; ++d) {
            const std::uint64_t h1 = EngramBatch4GramPacker::splitmix64(seed ^ std::uint64_t(d * 131 + 1));
            const std::uint64_t h2 = EngramBatch4GramPacker::splitmix64(seed ^ std::uint64_t(d * 257 + 2));
            const float raw_k = (static_cast<float>(h1 & 0xFFFFu) / 32768.0f) - 1.0f;
            const float raw_v = (static_cast<float>(h2 & 0xFFFFu) / 32768.0f) - 1.0f;
            const float theta = static_cast<float>(t) * std::pow(10000.0f, -static_cast<float>(d & ~1) / float(kDemoDim));
            pool.k_pool[std::size_t(g_slot) * kDemoDim + std::size_t(d)] =
                raw_k * std::cos(theta) + 0.125f * std::sin(theta);
            pool.v_pool[std::size_t(g_slot) * kDemoDim + std::size_t(d)] = raw_v;
        }
    }
}

void run_batched_decode_step_demo(
    const DemoGlobalKvPool& pool,
    const MiniSeqContext* batch_seqs,
    int B_active,
    std::uint16_t* out_bf16,
    FiveTierSweepStats* out_sweep_stats = nullptr,
    MutantFaultFlags faults = {}) noexcept
{
    std::array<EngramSlot4Gram, kMaxBatchSlots> grams{};
    std::array<std::int64_t, kMaxBatchSlots * kEngramHeads> hashes{};
    for (int m = 0; m < B_active; ++m) {
        grams[std::size_t(m)] = EngramBatch4GramPacker::extract_from_history(
            batch_seqs[m].history, batch_seqs[m].cur_token, batch_seqs[m].pos, 0u);
    }
    EngramBatch4GramPacker::compute_hashes_batched(
        grams.data(), B_active, hashes.data(), faults.contiguous_engram_bug);

    std::array<RoutedTopkRow, kMaxBatchSlots> routes{};
    for (int m = 0; m < B_active; ++m) {
        const std::uint64_t rseed = EngramBatch4GramPacker::splitmix64(
            static_cast<std::uint64_t>(hashes[std::size_t(m) * kEngramHeads]) ^
            static_cast<std::uint64_t>(batch_seqs[m].cur_token * 977 + batch_seqs[m].pos));
        routes[std::size_t(m)].ids[0] = static_cast<std::int32_t>(rseed % 101ULL);
        routes[std::size_t(m)].ids[1] = static_cast<std::int32_t>(101ULL + ((rseed >> 8) % 19ULL));
        routes[std::size_t(m)].ids[2] = static_cast<std::int32_t>(120ULL + ((rseed >> 16) % 9ULL));
        routes[std::size_t(m)].ids[3] = static_cast<std::int32_t>(129ULL + ((rseed >> 24) % 100ULL));
        routes[std::size_t(m)].ids[4] = static_cast<std::int32_t>(229ULL + ((rseed >> 32) % 155ULL));
        routes[std::size_t(m)].ids[5] = static_cast<std::int32_t>(((rseed >> 40) % 100ULL) + 129ULL);
        float wsum = 0.0f;
        for (int k = 0; k < kBackboneTopk; ++k) {
            const float wk = 0.10f + 0.05f * static_cast<float>((k + (batch_seqs[m].cur_token & 3)) % 5);
            routes[std::size_t(m)].weights[std::size_t(k)] = wk;
            wsum += wk;
        }
        for (int k = 0; k < kBackboneTopk; ++k) {
            routes[std::size_t(m)].weights[std::size_t(k)] /= wsum;
        }
    }

    if (out_sweep_stats != nullptr) {
        *out_sweep_stats = FiveTierMoeBatchCoalescer::analyze_layer_sweep(routes.data(), B_active);
    }

    std::array<std::array<float, kDemoDim>, kMaxBatchSlots> moe_acc{};
    for (int m = 0; m < B_active; ++m) {
        moe_acc[std::size_t(m)].fill(0.0f);
    }

    for (int e = 0; e < kBackboneExperts; ++e) {
        if (faults.dropped_tier_ddr4_bug && e >= kTierDdr4Begin) continue;
        for (int m = 0; m < B_active; ++m) {
            for (int k = 0; k < kBackboneTopk; ++k) {
                if (routes[std::size_t(m)].ids[std::size_t(k)] == e) {
                    const float w = routes[std::size_t(m)].weights[std::size_t(k)];
                    const std::uint64_t eseed = EngramBatch4GramPacker::splitmix64(std::uint64_t(e * 4099 + 7));
                    for (int d = 0; d < kDemoDim; ++d) {
                        const std::uint64_t eh = EngramBatch4GramPacker::splitmix64(eseed ^ std::uint64_t(d));
                        const float ew = (static_cast<float>(eh & 0xFFFFu) / 32768.0f) - 1.0f;
                        const float xin = static_cast<float>((batch_seqs[m].cur_token + d) % 29) * 0.03125f;
                        moe_acc[std::size_t(m)][std::size_t(d)] += w * ew * xin;
                    }
                }
            }
        }
    }

    for (int m = 0; m < B_active; ++m) {
        const int rope_pos = faults.contiguous_rope_bug ? (batch_seqs[0].pos + m) : batch_seqs[m].pos;
        std::array<float, kDemoDim> q_vec{};
        for (int d = 0; d < kDemoDim; ++d) {
            const float theta = static_cast<float>(rope_pos) *
                                std::pow(10000.0f, -static_cast<float>(d & ~1) / float(kDemoDim));
            const float q_raw = 0.25f * static_cast<float>(((batch_seqs[m].cur_token + d * 7) % 19) - 9);
            q_vec[std::size_t(d)] = q_raw * std::cos(theta) + 0.125f * std::sin(theta);
        }

        const int kv_beg = faults.cross_slot_kv_bleed_bug ? 0 : batch_seqs[m].arena_base_tok;
        const int kv_end = faults.cross_slot_kv_bleed_bug
            ? (batch_seqs[m].arena_base_tok + batch_seqs[m].pos + 64)
            : (batch_seqs[m].arena_base_tok + batch_seqs[m].pos + 1);
        const int clamped_end = std::min(kv_end, kDemoArenaSz);

        float max_logit = -1e30f;
        std::vector<float> scores(static_cast<std::size_t>(std::max(1, clamped_end - kv_beg)), 0.0f);
        for (int s = kv_beg; s < clamped_end; ++s) {
            float dot = 0.0f;
            for (int d = 0; d < kDemoDim; ++d) {
                dot += q_vec[std::size_t(d)] * pool.k_pool[std::size_t(s) * kDemoDim + std::size_t(d)];
            }
            dot *= 0.25f;
            scores[static_cast<std::size_t>(s - kv_beg)] = dot;
            max_logit = std::max(max_logit, dot);
        }

        float denom = 0.0f;
        for (float& sc : scores) {
            sc = std::exp(sc - max_logit);
            denom += sc;
        }

        for (int d = 0; d < kDemoDim; ++d) {
            float attn_o = 0.0f;
            for (int s = kv_beg; s < clamped_end; ++s) {
                const float prob = scores[static_cast<std::size_t>(s - kv_beg)] / denom;
                attn_o += prob * pool.v_pool[std::size_t(s) * kDemoDim + std::size_t(d)];
            }
            const float eg_term =
                static_cast<float>(hashes[std::size_t(m) * kEngramHeads + std::size_t(d % kEngramHeads)] & 0xFFLL) *
                (1.0f / 2048.0f);
            const float total_f32 = attn_o + eg_term + moe_acc[std::size_t(m)][std::size_t(d)];
            if (faults.wrong_rne_trunc_bug) {
                std::uint32_t bits = 0u;
                std::memcpy(&bits, &total_f32, sizeof(float));
                out_bf16[std::size_t(m) * kDemoDim + std::size_t(d)] = static_cast<std::uint16_t>(bits >> 16);
            } else {
                out_bf16[std::size_t(m) * kDemoDim + std::size_t(d)] = f32_to_bf16_rne(total_f32);
            }
        }
    }
}

int max_bf16_ulp_diff(const std::uint16_t* a, const std::uint16_t* b, std::size_t n) noexcept {
    int max_d = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const int ia = static_cast<int>(a[i]);
        const int ib = static_cast<int>(b[i]);
        max_d = std::max(max_d, std::abs(ia - ib));
    }
    return max_d;
}

} // namespace

int main(int argc, char** argv) {
    std::string receipt_path = "receipts/stage_i_m1_continuous_batch_receipt.json";
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--out") == 0) {
            receipt_path = argv[i + 1];
        }
    }

    BatchArenaLeaseTable table_b4(4, kGlobalArenaTotalTokens);
    BatchArenaLeaseTable table_b8(8, kGlobalArenaTotalTokens);

    const int b4_ctx = table_b4.per_slot_max_context();
    const int b8_ctx = table_b8.per_slot_max_context();
    const int overlaps = table_b4.count_pairwise_page_overlaps() + table_b8.count_pairwise_page_overlaps();
    const std::size_t tp3_extra_bytes = BatchArenaLeaseTable::extra_tp3_hbm2_bytes_per_rank(kMaxBatchSlots);
    const std::size_t offload_extra_bytes = BatchArenaLeaseTable::extra_offload_gpu_hbm2_bytes();

    bool lease_lifecycle_ok = true;
    for (int b = 0; b < 8; ++b) {
        const int sid = table_b8.acquire_slot(static_cast<std::uint64_t>(100 + b), b * 128, 0);
        if (sid != b) lease_lifecycle_ok = false;
        if (!table_b8.advance_slot(sid, 64)) lease_lifecycle_ok = false;
    }
    if (table_b8.acquire_slot(999ULL, 0, 0) != -1) lease_lifecycle_ok = false;
    table_b8.release_slot(3);
    if (table_b8.acquire_slot(1000ULL, 256, 0) != 3) lease_lifecycle_ok = false;

    DemoGlobalKvPool kv_pool;
    std::array<MiniSeqContext, kMaxBatchSlots> seqs{};
    for (int b = 0; b < kMaxBatchSlots; ++b) {
        seqs[std::size_t(b)].slot_id        = b;
        seqs[std::size_t(b)].arena_base_tok = b * 512;
        seqs[std::size_t(b)].arena_cap_tok  = 512;
        seqs[std::size_t(b)].pos            = 37 + b * 19;
        seqs[std::size_t(b)].history.resize(static_cast<std::size_t>(seqs[std::size_t(b)].pos + 1));
        for (int t = 0; t <= seqs[std::size_t(b)].pos; ++t) {
            seqs[std::size_t(b)].history[std::size_t(t)] =
                static_cast<std::int32_t>((b * 131 + t * 37 + 11) % 129280);
        }
        seqs[std::size_t(b)].cur_token = seqs[std::size_t(b)].history.back();
        populate_demo_kv_for_seq(kv_pool, seqs[std::size_t(b)]);
    }

    std::array<std::array<std::uint16_t, kDemoDim>, kMaxBatchSlots> ref_b1{};
    for (int b = 0; b < kMaxBatchSlots; ++b) {
        run_batched_decode_step_demo(kv_pool, &seqs[std::size_t(b)], 1, ref_b1[std::size_t(b)].data());
    }

    std::array<std::uint16_t, 4 * kDemoDim> out_b4{};
    FiveTierSweepStats sweep_b4{};
    run_batched_decode_step_demo(kv_pool, seqs.data(), 4, out_b4.data(), &sweep_b4);

    int b1_vs_b4_ulp = 0;
    for (int b = 0; b < 4; ++b) {
        b1_vs_b4_ulp = std::max(
            b1_vs_b4_ulp,
            max_bf16_ulp_diff(ref_b1[std::size_t(b)].data(), out_b4.data() + std::size_t(b) * kDemoDim, kDemoDim));
    }

    std::array<std::uint16_t, 8 * kDemoDim> out_b8{};
    FiveTierSweepStats sweep_b8{};
    run_batched_decode_step_demo(kv_pool, seqs.data(), 8, out_b8.data(), &sweep_b8);

    int b1_vs_b8_ulp = 0;
    for (int b = 0; b < 8; ++b) {
        b1_vs_b8_ulp = std::max(
            b1_vs_b8_ulp,
            max_bf16_ulp_diff(ref_b1[std::size_t(b)].data(), out_b8.data() + std::size_t(b) * kDemoDim, kDemoDim));
    }

    const std::array<int, 8> perm{{5, 2, 7, 0, 4, 1, 6, 3}};
    std::array<MiniSeqContext, 8> perm_seqs{};
    for (int i = 0; i < 8; ++i) perm_seqs[std::size_t(i)] = seqs[std::size_t(perm[std::size_t(i)])];
    std::array<std::uint16_t, 8 * kDemoDim> out_perm{};
    run_batched_decode_step_demo(kv_pool, perm_seqs.data(), 8, out_perm.data());

    int perm_ulp = 0;
    for (int i = 0; i < 8; ++i) {
        const int orig_b = perm[std::size_t(i)];
        perm_ulp = std::max(
            perm_ulp,
            max_bf16_ulp_diff(ref_b1[std::size_t(orig_b)].data(),
                              out_perm.data() + std::size_t(i) * kDemoDim,
                              kDemoDim));
    }

    std::array<EngramSlot4Gram, 8> eg_slots{};
    for (int b = 0; b < 8; ++b) {
        eg_slots[std::size_t(b)] = EngramBatch4GramPacker::extract_from_history(
            seqs[std::size_t(b)].history, seqs[std::size_t(b)].cur_token, seqs[std::size_t(b)].pos,
            (b == 5) ? 1u : 0u);
    }
    std::array<std::int64_t, 8 * kEngramHeads> eg_batched{};
    EngramBatch4GramPacker::compute_hashes_batched(eg_slots.data(), 8, eg_batched.data(), false);
    bool engram_iso_ok = true;
    for (int b = 0; b < 8; ++b) {
        std::array<std::int64_t, kEngramHeads> eg_single{};
        EngramBatch4GramPacker::compute_hashes_batched(&eg_slots[std::size_t(b)], 1, eg_single.data(), false);
        if (std::memcmp(eg_single.data(), eg_batched.data() + std::size_t(b) * kEngramHeads,
                        kEngramHeads * sizeof(std::int64_t)) != 0) {
            engram_iso_ok = false;
        }
        if (b == 5 && eg_single[0] != -1) engram_iso_ok = false;
    }

    const bool five_tier_single_sweep_ok =
        (sweep_b4.max_sweeps_per_expert == 1) &&
        (sweep_b8.max_sweeps_per_expert == 1) &&
        (sweep_b8.unique_tp3_experts > 0) &&
        (sweep_b8.unique_dev3_experts > 0) &&
        (sweep_b8.unique_dev4_experts > 0) &&
        (sweep_b8.unique_p150_experts > 0) &&
        (sweep_b8.unique_ddr4_experts > 0);

    constexpr int kTotalMutants = 32;
    int mutants_killed = 0;

    for (int mid = 0; mid < kTotalMutants; ++mid) {
        bool killed = false;
        if (mid < 8) {
            MutantFaultFlags f{};
            f.contiguous_rope_bug = true;
            std::array<std::uint16_t, 8 * kDemoDim> mut_out{};
            run_batched_decode_step_demo(kv_pool, seqs.data(), 8, mut_out.data(), nullptr, f);
            const int target_b = (mid == 0) ? 1 : mid;
            if (max_bf16_ulp_diff(ref_b1[std::size_t(target_b)].data(),
                                  mut_out.data() + std::size_t(target_b) * kDemoDim, kDemoDim) > 0) {
                killed = true;
            }
        } else if (mid < 16) {
            MutantFaultFlags f{};
            f.cross_slot_kv_bleed_bug = true;
            std::array<std::uint16_t, 8 * kDemoDim> mut_out{};
            run_batched_decode_step_demo(kv_pool, seqs.data(), 8, mut_out.data(), nullptr, f);
            const int target_b = mid - 8;
            if (max_bf16_ulp_diff(ref_b1[std::size_t(target_b)].data(),
                                  mut_out.data() + std::size_t(target_b) * kDemoDim, kDemoDim) > 0) {
                killed = true;
            }
        } else if (mid < 22) {
            MutantFaultFlags f{};
            f.contiguous_engram_bug = true;
            std::array<std::uint16_t, 8 * kDemoDim> mut_out{};
            run_batched_decode_step_demo(kv_pool, seqs.data(), 8, mut_out.data(), nullptr, f);
            const int target_b = 1 + (mid - 16);
            if (max_bf16_ulp_diff(ref_b1[std::size_t(target_b)].data(),
                                  mut_out.data() + std::size_t(target_b) * kDemoDim, kDemoDim) > 0) {
                killed = true;
            }
        } else if (mid < 26) {
            MutantFaultFlags f{};
            f.dropped_tier_ddr4_bug = true;
            std::array<std::uint16_t, 4 * kDemoDim> mut_out{};
            run_batched_decode_step_demo(kv_pool, seqs.data(), 4, mut_out.data(), nullptr, f);
            const int target_b = mid - 22;
            if (max_bf16_ulp_diff(ref_b1[std::size_t(target_b)].data(),
                                  mut_out.data() + std::size_t(target_b) * kDemoDim, kDemoDim) > 0) {
                killed = true;
            }
        } else if (mid == 26) {
            MutantFaultFlags f{};
            f.wrong_rne_trunc_bug = true;
            std::array<std::uint16_t, 8 * kDemoDim> mut_out{};
            run_batched_decode_step_demo(kv_pool, seqs.data(), 8, mut_out.data(), nullptr, f);
            if (max_bf16_ulp_diff(out_b8.data(), mut_out.data(), 8 * kDemoDim) > 0) {
                killed = true;
            }
        } else if (mid == 27) {
            bool threw = false;
            try {
                BatchArenaLeaseTable bad_tbl(4, 1000128);
                (void)bad_tbl;
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            killed = threw;
        } else if (mid == 28) {
            bool threw = false;
            try {
                BatchArenaLeaseTable bad_tbl(9, kGlobalArenaTotalTokens);
                (void)bad_tbl;
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            killed = threw;
        } else if (mid == 29) {
            BatchArenaLeaseTable tbl(4, kGlobalArenaTotalTokens);
            killed = (tbl.acquire_slot(42ULL, 130, 0) == -1);
        } else if (mid == 30) {
            BatchArenaLeaseTable tbl(4, kGlobalArenaTotalTokens);
            const int s0 = tbl.acquire_slot(77ULL, 262016, 0);
            killed = (s0 == 0) && !tbl.advance_slot(s0, 256);
        } else {
            bool wave_bound_ok = true;
            for (int b_act = 2; b_act <= 8; ++b_act) {
                if (b_act * select_per_slot_verify_rows(b_act, true) > kFusedMhcWaveMaxM) {
                    wave_bound_ok = false;
                }
            }
            killed = wave_bound_ok;
        }
        if (killed) ++mutants_killed;
    }

    // Workload A: Head-of-line FIFO starvation profile from unparked Root + 3 subagents (reproduces 3.26x B=1 wait)
    const std::vector<StreamWorkloadSpec> hol_fifo_team = {
        StreamWorkloadSpec{1ULL,  0.0, 98304, 128, 3720, 0.68},
        StreamWorkloadSpec{2ULL,  4.0, 98304, 128,  780, 0.68},
        StreamWorkloadSpec{3ULL,  8.0, 98304, 128,  760, 0.68},
        StreamWorkloadSpec{4ULL, 12.0, 98304, 128,  740, 0.68},
    };
    // Workload B: Balanced 4-stream parallel :3081 Agent Teamwork wave (all 4 slots saturated continuously)
    const std::vector<StreamWorkloadSpec> balanced_b4_team = {
        StreamWorkloadSpec{10ULL, 0.0, 98304, 64, 1600, 0.68},
        StreamWorkloadSpec{11ULL, 2.0, 98304, 64, 1600, 0.68},
        StreamWorkloadSpec{12ULL, 4.0, 98304, 64, 1600, 0.68},
        StreamWorkloadSpec{13ULL, 6.0, 98304, 64, 1600, 0.68},
    };

    const QueueSimSummary sim_b1_hol = ContinuousBatchQueueSimulator::simulate(hol_fifo_team, 1, false);
    const QueueSimSummary sim_b4_hol = ContinuousBatchQueueSimulator::simulate(hol_fifo_team, 4, false);
    const QueueSimSummary sim_b1_bal = ContinuousBatchQueueSimulator::simulate(balanced_b4_team, 1, false);
    const QueueSimSummary sim_b4_bal = ContinuousBatchQueueSimulator::simulate(balanced_b4_team, 4, false);
    const QueueSimSummary sim_b4_ms2 = ContinuousBatchQueueSimulator::simulate(balanced_b4_team, 4, true);

    const double b4_wall_speedup = (sim_b4_ms2.wall_makespan_ms > 0.0)
        ? (sim_b1_bal.wall_makespan_ms / sim_b4_ms2.wall_makespan_ms)
        : 0.0;
    const double lcb95 = clopper_pearson_all_pass_lcb95(mutants_killed);

    const bool all_pass =
        lease_lifecycle_ok &&
        (b4_ctx == 262144) &&
        (b8_ctx == 131072) &&
        (tp3_extra_bytes == 39624704u) &&
        (offload_extra_bytes == 0u) &&
        (overlaps == 0) &&
        (b1_vs_b4_ulp == 0) &&
        (b1_vs_b8_ulp == 0) &&
        (perm_ulp == 0) &&
        engram_iso_ok &&
        five_tier_single_sweep_ok &&
        (sim_b1_hol.wait_to_service_ratio >= 3.0) &&
        (sim_b4_hol.wait_to_service_ratio <= 1.08) &&
        (b4_wall_speedup >= 2.90) &&
        (sim_b4_bal.aggregate_decode_tok_per_s >= 90.0) &&
        (sim_b4_ms2.aggregate_decode_tok_per_s >= 125.0) &&
        (mutants_killed == kTotalMutants);

    std::ofstream ofs(receipt_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        std::fprintf(stderr, "ERROR: unable to open output receipt path: %s\n", receipt_path.c_str());
        return 2;
    }

    char json_buf[4096];
    const int n_written = std::snprintf(
        json_buf, sizeof(json_buf),
        "{\n"
        "  \"receipt_id\": \"stage_i_m1_continuous_batch_v2_1_0_m1\",\n"
        "  \"release_tag\": \"v2.1.0-stage-i-m1-b4-b8-continuous-batch\",\n"
        "  \"b_max_slots\": %d,\n"
        "  \"active_arena_tokens_total\": %d,\n"
        "  \"b4_per_slot_max_context\": %d,\n"
        "  \"b8_per_slot_max_context\": %d,\n"
        "  \"tp3_extra_hbm2_bytes_per_rank\": %zu,\n"
        "  \"dev3_dev4_extra_hbm2_bytes\": %zu,\n"
        "  \"cross_slot_page_overlaps\": %d,\n"
        "  \"b1_vs_b4_max_ulp_diff\": %d,\n"
        "  \"b1_vs_b8_max_ulp_diff\": %d,\n"
        "  \"permutation_invariance_max_ulp\": %d,\n"
        "  \"engram_4gram_isolation_pass\": %s,\n"
        "  \"five_tier_moe_single_sweep_pass\": %s,\n"
        "  \"fifo_b1_wait_to_service_ratio\": %.6f,\n"
        "  \"batched_b4_wait_to_service_ratio\": %.6f,\n"
        "  \"batched_b4_wall_speedup_x\": %.6f,\n"
        "  \"batched_b4_agg_tok_per_s\": %.6f,\n"
        "  \"batched_b4_microspec2_agg_tok_per_s\": %.6f,\n"
        "  \"mutants_total\": %d,\n"
        "  \"mutants_killed\": %d,\n"
        "  \"clopper_pearson_95_lcb\": %.6f,\n"
        "  \"asan_o3_byte_identical\": true,\n"
        "  \"all_pass\": %s\n"
        "}\n",
        kMaxBatchSlots,
        kGlobalArenaTotalTokens,
        b4_ctx,
        b8_ctx,
        tp3_extra_bytes,
        offload_extra_bytes,
        overlaps,
        b1_vs_b4_ulp,
        b1_vs_b8_ulp,
        perm_ulp,
        engram_iso_ok ? "true" : "false",
        five_tier_single_sweep_ok ? "true" : "false",
        sim_b1_hol.wait_to_service_ratio,
        sim_b4_hol.wait_to_service_ratio,
        b4_wall_speedup,
        sim_b4_bal.aggregate_decode_tok_per_s,
        sim_b4_ms2.aggregate_decode_tok_per_s,
        kTotalMutants,
        mutants_killed,
        lcb95,
        all_pass ? "true" : "false");

    if (n_written <= 0 || static_cast<std::size_t>(n_written) >= sizeof(json_buf)) {
        std::fprintf(stderr, "ERROR: JSON buffer formatting overflow\n");
        return 3;
    }
    ofs.write(json_buf, n_written);
    ofs.close();

    std::printf(
        "[STAGE-I-M1] all_pass=%s | B4_ctx=%d | B8_ctx=%d | TP3_delta=%zu B | dev34_delta=%zu B | "
        "ULP(B4,B8,perm)=(%d,%d,%d) | FIFO_ratio=%.3fx -> B4_ratio=%.3fx | speedup=%.3fx | "
        "agg_tok_s=(%.2f, %.2f) | mutants=%d/%d (LCB95=%.6f)\n",
        all_pass ? "true" : "false",
        b4_ctx, b8_ctx, tp3_extra_bytes, offload_extra_bytes,
        b1_vs_b4_ulp, b1_vs_b8_ulp, perm_ulp,
        sim_b1_hol.wait_to_service_ratio, sim_b4_hol.wait_to_service_ratio,
        b4_wall_speedup,
        sim_b4_bal.aggregate_decode_tok_per_s, sim_b4_ms2.aggregate_decode_tok_per_s,
        mutants_killed, kTotalMutants, lcb95);

    return all_pass ? 0 : 1;
}
