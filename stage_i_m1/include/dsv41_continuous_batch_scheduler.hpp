// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Lock-Free / Step-Interleaved B=1..8 Continuous Decode Batch Scheduler,
// Box3D(b, l, a) Zero-Reallocation 1M-Token KV Arena Lease Table, Per-Slot 4-Gram Engram
// Context Packer, and 5-Tier Heterogeneous MoE Sweep Coalescer for DeepSeek-V4.1-Flash-1214.
// Zero Python anywhere.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <stdexcept>
#include <vector>

namespace dsv41 {
namespace batch {

static constexpr int kMaxBatchSlots         = 8;
static constexpr int kFusedMhcWaveMaxM      = 8;      // Matches (use_mhc_fuse && M <= 8) hc_wg_sync_ptr fast path
static constexpr int kMhcFusedMaxM          = 16;     // Matches dsv41_runtime.cpp:L103
static constexpr int kOffloadFastRingMaxM   = 64;     // Matches kF32RingMaxM / kHlut4OffloadMaxRows = 64
static constexpr int kNumBackboneLayers     = 40;
static constexpr int kNumMtpBlocks          = 3;
static constexpr int kTotalBlocks           = 43;
static constexpr int kWindowSize            = 128;
static constexpr int kRadixBlockTokens      = 128;
static constexpr int kAabbPageCompSlots     = 128;    // 128 compressed slots/page -> 256 tok (r=2) or 128 tok (r=1)
static constexpr int kR2PageAlignTokens     = 256;    // Ensures integer AABB128 page alignment on both r=2 and r=1
static constexpr int kHeadDim               = 512;
static constexpr int kHiddenDim             = 5120;
static constexpr int kBackboneExperts       = 384;
static constexpr int kBackboneTopk          = 6;
static constexpr int kEngramHeads           = 24;

// Verified Wave 12 Stage H2 5-tier routed expert partition (sum = 384 experts/layer):
//   [0..101)   : 3x 32 GiB MI50 TP3 (101/L)
//   [101..120) : 16 GiB MI50 dev3   (19/L)
//   [120..129) : 16 GiB MI50 dev4   (9/L + 384/384 MTP, 1,694 MiB Wayland reserve)
//   [129..229) : 3x Blackhole P150A (100/L over 4.8 Tbps K_3 ring)
//   [229..384) : 26c EPYC 7542 DDR4 (155/L in 100.0 GiB 2 MiB AnonHugePages)
static constexpr int kTierTp3Begin          = 0;
static constexpr int kTierTp3End            = 101;
static constexpr int kTierDev3Begin         = 101;
static constexpr int kTierDev3End           = 120;
static constexpr int kTierDev4Begin         = 120;
static constexpr int kTierDev4End           = 129;
static constexpr int kTierP150Begin         = 129;
static constexpr int kTierP150End           = 229;
static constexpr int kTierDdr4Begin         = 229;
static constexpr int kTierDdr4End           = 384;

// Exact per-sequence persistent state slabs on each TP3 MI50 rank (dsv41_runtime.cpp:L115-L116):
//   kWinKvSlabBytes     = 43 * 128 * 512 * sizeof(uint16_t) = 5,636,096 B (5.375 MiB)
//   kCompStateSlabBytes = 3 * 4 * 512 * sizeof(float)       =    24,576 B (24.00 KiB)
static constexpr std::size_t kWinKvSlabElems      = std::size_t(kTotalBlocks) * kWindowSize * kHeadDim;
static constexpr std::size_t kWinKvSlabBytes      = kWinKvSlabElems * sizeof(std::uint16_t);
static constexpr std::size_t kCompStateSlabElems  = 3u * 4u * std::size_t(kHeadDim);
static constexpr std::size_t kCompStateSlabBytes  = kCompStateSlabElems * sizeof(float);

// Total global CSA2 compressed KV + Indexer K token pool already allocated at startup:
//   524,288 hot HBM2 tokens + 524,288 warm mapped pinned DDR4 tokens = 1,048,576 tokens.
static constexpr int kGlobalArenaTotalTokens = 1048576;
static constexpr int kGlobalHotHbm2Tokens    = 524288;

// Device-uploadable 20-byte per-row decode descriptor (8 slots = 160 B total in HBM2).
struct alignas(4) BatchDecodeSlotDesc {
    std::int32_t  pos;              // Logical token position within this sequence [0 .. max_ctx)
    std::int32_t  arena_base_tok;   // Disjoint global KV arena base token (multiple of 256)
    std::int32_t  arena_cap_tok;    // Disjoint global KV arena token capacity (multiple of 256)
    std::int32_t  swa_floor;        // Sliding-window valid lower bound (0 or L_eff after cold hydrate)
    std::uint32_t slot_id;          // Physical bank index in [0 .. kMaxBatchSlots - 1]
};

struct ArenaSlotLease {
    bool          active          = false;
    std::uint64_t request_id      = 0ULL;
    int           slot_id         = -1;
    int           arena_base_tok  = 0;
    int           arena_cap_tok   = 0;
    int           cur_pos         = 0;
    int           swa_floor       = 0;

    int r2_slot_begin() const noexcept { return arena_base_tok / 2; }
    int r2_slot_cap()   const noexcept { return arena_cap_tok / 2; }
    int r2_valid_slots() const noexcept { return cur_pos / 2; }
    int r2_page_begin() const noexcept { return r2_slot_begin() / kAabbPageCompSlots; }
    int r2_page_end_cap() const noexcept { return (r2_slot_begin() + r2_slot_cap()) / kAabbPageCompSlots; }

    int r1_slot_begin() const noexcept { return arena_base_tok; }
    int r1_slot_cap()   const noexcept { return arena_cap_tok; }
    int r1_valid_slots() const noexcept { return cur_pos; }
    int r1_page_begin() const noexcept { return r1_slot_begin() / kAabbPageCompSlots; }
    int r1_page_end_cap() const noexcept { return (r1_slot_begin() + r1_slot_cap()) / kAabbPageCompSlots; }
};

class BatchArenaLeaseTable {
public:
    explicit BatchArenaLeaseTable(int configured_b_max = 4,
                                  int total_arena_tokens = kGlobalArenaTotalTokens)
        : b_max_(configured_b_max), total_tokens_(total_arena_tokens)
    {
        reconfigure(configured_b_max, total_arena_tokens);
    }

    void reconfigure(int configured_b_max, int total_arena_tokens = kGlobalArenaTotalTokens) {
        if (configured_b_max < 1 || configured_b_max > kMaxBatchSlots) {
            throw std::invalid_argument("BatchArenaLeaseTable: configured_b_max outside [1..8]");
        }
        if (total_arena_tokens <= 0 || (total_arena_tokens % (configured_b_max * kR2PageAlignTokens)) != 0) {
            throw std::invalid_argument("BatchArenaLeaseTable: arena tokens not 256-tok aligned across slots");
        }
        b_max_ = configured_b_max;
        total_tokens_ = total_arena_tokens;
        const int per_slot = total_tokens_ / b_max_;
        for (int b = 0; b < kMaxBatchSlots; ++b) {
            ArenaSlotLease s{};
            s.slot_id = b;
            if (b < b_max_) {
                s.arena_base_tok = b * per_slot;
                s.arena_cap_tok  = per_slot;
            }
            slots_[std::size_t(b)] = s;
        }
    }

    int b_max() const noexcept { return b_max_; }
    int total_tokens() const noexcept { return total_tokens_; }
    int per_slot_max_context() const noexcept { return total_tokens_ / b_max_; }

    static constexpr std::size_t extra_tp3_hbm2_bytes_per_rank(int max_bank_slots = kMaxBatchSlots) noexcept {
        return (max_bank_slots > 1)
            ? std::size_t(max_bank_slots - 1) * (kWinKvSlabBytes + kCompStateSlabBytes)
            : 0u;
    }

    static constexpr std::size_t extra_offload_gpu_hbm2_bytes() noexcept {
        return 0u;
    }

    int acquire_slot(std::uint64_t request_id, int initial_radix_hit_tokens, int swa_floor = 0) {
        if (initial_radix_hit_tokens < 0 || (initial_radix_hit_tokens % kRadixBlockTokens) != 0) {
            return -1;
        }
        for (int b = 0; b < b_max_; ++b) {
            auto& s = slots_[std::size_t(b)];
            if (!s.active) {
                if (initial_radix_hit_tokens >= s.arena_cap_tok) {
                    return -1;
                }
                s.active     = true;
                s.request_id = request_id;
                s.cur_pos    = initial_radix_hit_tokens;
                s.swa_floor  = swa_floor;
                return b;
            }
        }
        return -1;
    }

    bool advance_slot(int slot_id, int delta_tokens) noexcept {
        if (slot_id < 0 || slot_id >= b_max_ || delta_tokens < 0) return false;
        auto& s = slots_[std::size_t(slot_id)];
        if (!s.active || s.cur_pos + delta_tokens > s.arena_cap_tok) return false;
        s.cur_pos += delta_tokens;
        return true;
    }

    void release_slot(int slot_id) noexcept {
        if (slot_id < 0 || slot_id >= b_max_) return;
        auto& s = slots_[std::size_t(slot_id)];
        s.active     = false;
        s.request_id = 0ULL;
        s.cur_pos    = 0;
        s.swa_floor  = 0;
    }

    const ArenaSlotLease& slot(int slot_id) const {
        if (slot_id < 0 || slot_id >= kMaxBatchSlots) {
            throw std::out_of_range("ArenaSlotLease index out of range");
        }
        return slots_[std::size_t(slot_id)];
    }

    int count_pairwise_page_overlaps() const noexcept {
        int overlaps = 0;
        for (int a = 0; a < b_max_; ++a) {
            const auto& sa = slots_[std::size_t(a)];
            if ((sa.arena_base_tok % kR2PageAlignTokens) != 0) ++overlaps;
            if ((sa.arena_cap_tok  % kR2PageAlignTokens) != 0) ++overlaps;
            for (int b = a + 1; b < b_max_; ++b) {
                const auto& sb = slots_[std::size_t(b)];
                const bool r2_disjoint = (sa.r2_page_end_cap() <= sb.r2_page_begin()) ||
                                         (sb.r2_page_end_cap() <= sa.r2_page_begin());
                const bool r1_disjoint = (sa.r1_page_end_cap() <= sb.r1_page_begin()) ||
                                         (sb.r1_page_end_cap() <= sa.r1_page_begin());
                if (!r2_disjoint || !r1_disjoint) {
                    ++overlaps;
                }
            }
        }
        return overlaps;
    }

private:
    int b_max_        = 4;
    int total_tokens_ = kGlobalArenaTotalTokens;
    std::array<ArenaSlotLease, kMaxBatchSlots> slots_{};
};

inline std::uint16_t f32_to_bf16_rne(float v) noexcept {
    std::uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(float));
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        if ((bits & 0x007FFFFFu) != 0u) return static_cast<std::uint16_t>((bits >> 16) | 0x0040u);
        return static_cast<std::uint16_t>(bits >> 16);
    }
    const std::uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x00007FFFu + lsb;
    return static_cast<std::uint16_t>(bits >> 16);
}

inline float bf16_to_f32(std::uint16_t b) noexcept {
    const std::uint32_t bits = std::uint32_t(b) << 16;
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(float));
    return v;
}

struct EngramSlot4Gram {
    std::array<std::int32_t, 4> gram{{-1, -1, -1, 0}};
    std::int32_t                pos       = 0;
    std::uint8_t                img_mask  = 0u;
};

class EngramBatch4GramPacker {
public:
    static inline std::uint64_t splitmix64(std::uint64_t x) noexcept {
        x += 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31);
    }

    static EngramSlot4Gram extract_from_history(const std::vector<std::int32_t>& history,
                                                std::int32_t cur_tok,
                                                std::int32_t pos,
                                                std::uint8_t img_mask = 0u) noexcept
    {
        EngramSlot4Gram out{};
        out.pos = pos;
        out.img_mask = img_mask;
        out.gram[3] = cur_tok;
        for (int back = 1; back <= 3; ++back) {
            const int idx = pos - back;
            out.gram[std::size_t(3 - back)] =
                (idx >= 0 && static_cast<std::size_t>(idx) < history.size())
                    ? history[static_cast<std::size_t>(idx)]
                    : -1;
        }
        return out;
    }

    static void compute_hashes_batched(const EngramSlot4Gram* slots,
                                       int M,
                                       std::int64_t* out_hashes_24_per_row,
                                       bool buggy_contiguous_bleed = false) noexcept
    {
        for (int m = 0; m < M; ++m) {
            if (slots[m].img_mask != 0u) {
                for (int h = 0; h < kEngramHeads; ++h) {
                    out_hashes_24_per_row[std::size_t(m) * kEngramHeads + std::size_t(h)] = -1;
                }
                continue;
            }
            std::array<std::int32_t, 4> g = slots[m].gram;
            if (buggy_contiguous_bleed && m > 0) {
                g[2] = slots[m - 1].gram[3];
            }
            for (int h = 0; h < kEngramHeads; ++h) {
                const int order = 1 + (h % 4);
                std::uint64_t acc = 0xD541E8A400000000ULL ^ (std::uint64_t(h) * 0x1000003ULL);
                for (int k = 4 - order; k < 4; ++k) {
                    acc = splitmix64(acc ^ static_cast<std::uint64_t>(std::uint32_t(g[std::size_t(k)] + 2)));
                }
                out_hashes_24_per_row[std::size_t(m) * kEngramHeads + std::size_t(h)] =
                    static_cast<std::int64_t>(acc & 0x00007FFFFFFFFFFFULL);
            }
        }
    }
};

struct FiveTierSweepStats {
    int m_rows                = 0;
    int total_routed_pairs    = 0;
    int unique_tp3_experts    = 0;
    int unique_dev3_experts   = 0;
    int unique_dev4_experts   = 0;
    int unique_p150_experts   = 0;
    int unique_ddr4_experts   = 0;
    int max_sweeps_per_expert = 0;
};

struct RoutedTopkRow {
    std::array<std::int32_t, kBackboneTopk> ids{};
    std::array<float, kBackboneTopk>        weights{};
};

class FiveTierMoeBatchCoalescer {
public:
    static FiveTierSweepStats analyze_layer_sweep(const RoutedTopkRow* rows, int M) noexcept {
        FiveTierSweepStats st{};
        st.m_rows = M;
        std::array<int, kBackboneExperts> hit_cnt{};
        for (int r = 0; r < M; ++r) {
            for (int k = 0; k < kBackboneTopk; ++k) {
                const int eid = rows[r].ids[std::size_t(k)];
                const float w = rows[r].weights[std::size_t(k)];
                if (eid >= 0 && eid < kBackboneExperts && w != 0.0f) {
                    ++st.total_routed_pairs;
                    ++hit_cnt[std::size_t(eid)];
                }
            }
        }
        for (int e = 0; e < kBackboneExperts; ++e) {
            if (hit_cnt[std::size_t(e)] <= 0) continue;
            st.max_sweeps_per_expert = std::max(st.max_sweeps_per_expert, 1);
            if (e < kTierTp3End)       ++st.unique_tp3_experts;
            else if (e < kTierDev3End) ++st.unique_dev3_experts;
            else if (e < kTierDev4End) ++st.unique_dev4_experts;
            else if (e < kTierP150End) ++st.unique_p150_experts;
            else                       ++st.unique_ddr4_experts;
        }
        return st;
    }
};

inline int select_per_slot_verify_rows(int b_active, bool allow_micro_spec2 = true) noexcept {
    if (b_active <= 0) return 0;
    if (b_active == 1) return 6;
    if (b_active <= 4 && allow_micro_spec2) return 2;
    return 1;
}

struct StreamWorkloadSpec {
    std::uint64_t request_id       = 0ULL;
    double        arrival_ms       = 0.0;
    int           radix_hit_tokens = 0;
    int           fresh_tokens     = 0;
    int           decode_tokens    = 0;
    double        microspec_accept = 0.68;
};

struct QueueSimSummary {
    int    n_streams                   = 0;
    int    b_cap                       = 1;
    bool   microspec2_enabled          = false;
    double wall_makespan_ms            = 0.0;
    double total_perceived_latency_ms  = 0.0;
    double total_service_ms            = 0.0;
    double wait_to_service_ratio       = 0.0;
    double aggregate_decode_tok_per_s  = 0.0;
    int    total_decode_tokens         = 0;
    int    total_decode_steps          = 0;
};

class ContinuousBatchQueueSimulator {
public:
    static double estimate_decode_step_ms(int m_total_rows, int avg_ctx_tokens) noexcept {
        // Memory-bandwidth-bound 40-layer 5-tier MoE + MLA HSI step cost calibrated to Stage H2:
        //   39.70 ms @ M=1 peak (25.19 tok/s), ~42.9 ms @ M=4 (~93.2 tok/s), ~46.8 ms @ M=8 (~143.6 tok/s @ 68% spec).
        const double base_m1_ms = 39.70;
        const double ctx_ms = 1.65 * (static_cast<double>(avg_ctx_tokens) / 100000.0);
        const double row_extra_ms = (m_total_rows > 1)
            ? 0.78 * static_cast<double>(m_total_rows - 1)
            : 0.0;
        return base_m1_ms + ctx_ms + row_extra_ms;
    }

    static QueueSimSummary simulate(const std::vector<StreamWorkloadSpec>& specs,
                                    int b_cap,
                                    bool enable_microspec2)
    {
        if (specs.empty() || b_cap < 1 || b_cap > kMaxBatchSlots) {
            throw std::invalid_argument("ContinuousBatchQueueSimulator: invalid specs or b_cap");
        }
        struct LiveState {
            StreamWorkloadSpec spec{};
            bool   admitted        = false;
            bool   finished        = false;
            int    fresh_rem       = 0;
            int    decode_rem      = 0;
            int    cur_ctx         = 0;
            double service_acc_ms  = 0.0;
            double finish_ms       = 0.0;
        };

        std::vector<LiveState> st(specs.size());
        int total_dec_toks = 0;
        for (std::size_t i = 0; i < specs.size(); ++i) {
            st[i].spec       = specs[i];
            st[i].fresh_rem  = specs[i].fresh_tokens;
            st[i].decode_rem = specs[i].decode_tokens;
            st[i].cur_ctx    = specs[i].radix_hit_tokens;
            total_dec_toks  += specs[i].decode_tokens;
        }

        const int prefill_chunk_tok = (b_cap == 1) ? 1000000 : 512;
        double now_ms = specs[0].arrival_ms;
        for (const auto& s : specs) now_ms = std::min(now_ms, s.arrival_ms);

        std::vector<std::size_t> active;
        active.reserve(static_cast<std::size_t>(b_cap));
        int finished_cnt = 0;
        int decode_steps = 0;
        double decode_busy_ms = 0.0;

        while (finished_cnt < static_cast<int>(specs.size())) {
            for (std::size_t i = 0; i < st.size() && static_cast<int>(active.size()) < b_cap; ++i) {
                if (!st[i].admitted && !st[i].finished && st[i].spec.arrival_ms <= now_ms + 1e-9) {
                    st[i].admitted = true;
                    const double r_ms = static_cast<double>(st[i].spec.radix_hit_tokens) / 16120.0;
                    now_ms += r_ms;
                    st[i].service_acc_ms += r_ms;
                    active.push_back(i);
                }
            }

            if (active.empty()) {
                double next_arr = 1e30;
                for (const auto& x : st) {
                    if (!x.admitted && !x.finished) next_arr = std::min(next_arr, x.spec.arrival_ms);
                }
                now_ms = next_arr;
                continue;
            }

            bool ran_prefill_only = false;
            for (std::size_t idx : active) {
                if (st[idx].fresh_rem > 0) {
                    const int chunk = std::min(st[idx].fresh_rem, prefill_chunk_tok);
                    const double p_ms = static_cast<double>(chunk) / 0.420;
                    now_ms += p_ms;
                    st[idx].service_acc_ms += p_ms;
                    st[idx].fresh_rem -= chunk;
                    st[idx].cur_ctx   += chunk;
                    if (b_cap == 1 && st[idx].fresh_rem > 0) {
                        ran_prefill_only = true;
                    }
                    break;
                }
            }
            if (ran_prefill_only) continue;

            std::vector<std::size_t> dec_ready;
            dec_ready.reserve(active.size());
            int ctx_sum = 0;
            for (std::size_t idx : active) {
                if (st[idx].fresh_rem == 0 && st[idx].decode_rem > 0) {
                    dec_ready.push_back(idx);
                    ctx_sum += st[idx].cur_ctx;
                }
            }

            if (!dec_ready.empty()) {
                const int b_act = static_cast<int>(dec_ready.size());
                const int rows_per_slot = (b_cap == 1)
                    ? 1
                    : select_per_slot_verify_rows(b_act, enable_microspec2);
                const int m_rows = b_act * rows_per_slot;
                const int avg_ctx = ctx_sum / b_act;
                const double step_ms = estimate_decode_step_ms(m_rows, avg_ctx);
                now_ms += step_ms;
                decode_busy_ms += step_ms;
                ++decode_steps;

                for (std::size_t idx : dec_ready) {
                    st[idx].service_acc_ms += step_ms;
                    int adv = 1;
                    if (rows_per_slot == 2 && st[idx].decode_rem >= 2) {
                        const int emitted_so_far = st[idx].spec.decode_tokens - st[idx].decode_rem;
                        const int bucket = ((emitted_so_far + static_cast<int>(idx) * 3) % 100);
                        if (bucket < static_cast<int>(std::lround(st[idx].spec.microspec_accept * 100.0))) {
                            adv = 2;
                        }
                    }
                    adv = std::min(adv, st[idx].decode_rem);
                    st[idx].decode_rem -= adv;
                    st[idx].cur_ctx    += adv;
                    if (st[idx].decode_rem == 0) {
                        st[idx].finished  = true;
                        st[idx].finish_ms = now_ms;
                        ++finished_cnt;
                    }
                }
            }

            active.erase(
                std::remove_if(active.begin(), active.end(),
                               [&](std::size_t idx) { return st[idx].finished; }),
                active.end());
        }

        QueueSimSummary out{};
        out.n_streams          = static_cast<int>(specs.size());
        out.b_cap              = b_cap;
        out.microspec2_enabled = enable_microspec2;
        double min_arr = 1e30;
        double max_fin = 0.0;
        for (const auto& x : st) {
            min_arr = std::min(min_arr, x.spec.arrival_ms);
            max_fin = std::max(max_fin, x.finish_ms);
            out.total_perceived_latency_ms += (x.finish_ms - x.spec.arrival_ms);
            out.total_service_ms           += x.service_acc_ms;
        }
        out.wall_makespan_ms           = max_fin - min_arr;
        out.wait_to_service_ratio      = (out.total_service_ms > 0.0)
            ? (out.total_perceived_latency_ms / out.total_service_ms)
            : 1.0;
        out.total_decode_tokens        = total_dec_toks;
        out.total_decode_steps         = decode_steps;
        out.aggregate_decode_tok_per_s = (decode_busy_ms > 0.0)
            ? (1000.0 * static_cast<double>(total_dec_toks) / decode_busy_ms)
            : 0.0;
        return out;
    }
};

} // namespace batch
} // namespace dsv41
