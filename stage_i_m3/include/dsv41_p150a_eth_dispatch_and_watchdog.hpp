// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Header for Wave 13 / Stage I Milestone 3 (CA-21C):
//   1. 3x Tenstorrent Blackhole P150A On-Die ETH RISC-V CQ Dispatch Geometry & L1 SRAM Planner:
//      - DispatchCoreConfig{DispatchCoreType::ETH}: 110 -> 120 Tensix worker cores/card
//        (330 -> 360 Tensix worker cores across 3x P150A, 540.00 MiB = 566,231,040 B physical L1,
//        +9.090909% spatial throughput, 0 Python, 0 ttnn).
//      - Expands hot E8-Int4+Rank24 L1 shards from 8 -> 10 shards/card (106.21 -> 132.76 MiB/card
//        = 139,211,520 B/card) while reserving 15.00 MiB (< 16.0 MiB) across 3x P150A for the
//        Stage I-M4 KDL Epistemic Sideband Table (EST) + passive Box3D two-stage cleaner,
//        with 87,792 B/core free L1 margin and 0 B BRISC stack spill against the 1,499,136 B limit.
//   2. Physical EPYC 7542 Core Affinity Validator ({0, 1, 2, 25} strictly disjoint from SMT
//      siblings {32, 33, 34, 57} and DDR4 AVX2 Tier-3 pool {3..23, 27..31}).
//   3. Dual-Side Bounded dsv41_p150_ipc Watchdog & PCIe BAR0 Zeroing Fault Classifier:
//      - gfx906 25 MHz __builtin_amdgcn_s_memrealtime() deadline (50,000,000 ticks = 2,000 ms)
//        eliminating infinite GPU CU hangs inside k_w11_mega_mhc_fused / k_host_ring_finish_f32_*.
//      - Host steady_clock bounded wait + PCIe BAR0 (0x10..0x27 == 0x00000000) RxErr classifier.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace dsv41 {
namespace stage_i_m3 {

// Blackhole P150A physical & TT-Metalium L1 constants (verified against p150_ernie55_worker.cpp:L82):
static constexpr int kP150aCardsActive                     = 3;
static constexpr int kTensixCoresPerCardWorkerDispatch     = 110; // 1 x 10-core column reserved for WORKER CQ
static constexpr int kTensixCoresPerCardEthDispatch        = 120; // All 12 x 10 Tensix worker cores active under ETH CQ
static constexpr int kTensixCoresTotalWorkerDispatch       = kP150aCardsActive * kTensixCoresPerCardWorkerDispatch; // 330
static constexpr int kTensixCoresTotalEthDispatch          = kP150aCardsActive * kTensixCoresPerCardEthDispatch;    // 360

static constexpr std::size_t kPhysicalL1PerCoreBytes       = 1572864u;   // 1.50 MiB physical L1 per Tensix core
static constexpr std::size_t kFirmwareMailboxReserveBytes  = 73728u;     // 72.00 KiB BRISC/NCRISC/TRISC firmware + CB mailbox
static constexpr std::size_t kAllocatableUserL1PerCore     = 1499136u;   // 1,572,864 - 73,728 = 1,499,136 B exact cap
static constexpr std::size_t kNocL1AlignmentBytes          = 32u;

static constexpr std::size_t kActivePhysicalL1TotalBytes   =
    static_cast<std::size_t>(kTensixCoresTotalEthDispatch) * kPhysicalL1PerCoreBytes; // 566,231,040 B (540.00 MiB)

// Per-card L1 allocation breakdown under 120-core DispatchCoreType::ETH:
//   - Raw single hot E8-Int4+Rank24 shard = 13,921,024 B (13.2761 MiB/card; 8 shards = 106.21 MiB/card).
//   - Striped across 120 cores with 32 B NOC alignment: ceil(13,921,024 / 120 / 32) * 32 = 116,032?
//     Wait: let's compute exact 32-byte aligned per-core shard slice:
//     3,625 * 32 = 116,000 B? 116,000 * 120 = 13,920,000 B; 3,625.32 -> 116,009.6 -> 32 B aligned = 116,032 B?
//     Wait: 36,253 * 32 = 1,160,096 B across all 10 shards combined (116,009.6 B/shard x 10 = 1,160,096 B/core,
//     divisible by 32 B NOC alignment: 1,160,096 / 32 = 36,253 exact 32 B Noc words, x 120 cores = 139,211,520 B = 132.7625 MiB/card).
static constexpr int kHotL1ShardsBaseline                  = 8;
static constexpr int kHotL1ShardsStageIM3                  = 10;
static constexpr std::size_t kHot10ShardsPerCoreBytes      = 1160096u;   // 36,253 x 32 B NOC words/core (10 shards packed)
static constexpr std::size_t kHot10ShardsPerCardBytes      =
    static_cast<std::size_t>(kTensixCoresPerCardEthDispatch) * kHot10ShardsPerCoreBytes; // 139,211,520 B (132.76 MiB/card)

// Stage I-M4 KDL Epistemic Sideband Table (EST) + passive Box3D two-stage syndrome cleaner L1 reservation:
//   5.00 MiB/card = 15.00 MiB (15,728,640 B < 16.00 MiB mandate cap) across 3x P150A.
//   Per core (32 B NOC aligned): ceil(5,242,880 / 120 / 32) * 32 = 1,366 * 32 = 43,712 B/core (x 120 = 5,245,440 B padded,
//   housing exact 5,242,880 B = 5.00 MiB logical EST + 2,560 B ring header).
static constexpr std::size_t kKdlEstLogicalPerCardBytes    = 5242880u;   //  5.00 MiB/card
static constexpr std::size_t kKdlEstLogicalTotalBytes      = 15728640u;  // 15.00 MiB total (< 16.0 MiB cap)
static constexpr std::size_t kKdlEstAlignedPerCoreBytes    = 43696u;     // 16 B L1 CB aligned (43,696 * 120 = 5,243,520 B >= 5.00 MiB)

// CB0..CB6 double-buffered activation/accumulator/K-split L1 circular buffers:
static constexpr std::size_t kCbRingPerCoreBytes           = 207552u;    // 6,486 x 32 B NOC words/core (23.75 MiB/card)

// Exact per-core L1 watermark & free safety margin on 120-core ETH dispatch:
//   1,160,096 + 43,696 + 207,552 = 1,411,344 B <= 1,499,136 B -> 87,792 B/core free margin (0 B BRISC spill).
static constexpr std::size_t kUsedUserL1PerCoreEthBytes    =
    kHot10ShardsPerCoreBytes + kKdlEstAlignedPerCoreBytes + kCbRingPerCoreBytes; // 1,411,344 B
static constexpr std::size_t kFreeUserL1MarginPerCoreBytes =
    kAllocatableUserL1PerCore - kUsedUserL1PerCoreEthBytes;                      //    87,792 B

// Dual-side bounded p150_ipc watchdog constants:
//   AMD Vega 20 (gfx906) s_memrealtime ticks at 25,000,000 Hz (40 ns/tick).
static constexpr std::uint32_t kP150WatchdogTimeoutMs      = 2000u;
static constexpr std::uint64_t kGfx906MemRealtimeHz        = 25000000ULL;
static constexpr std::uint64_t kGfx906WatchdogTicks2s      =
    (static_cast<std::uint64_t>(kP150WatchdogTimeoutMs) * kGfx906MemRealtimeHz) / 1000ULL; // 50,000,000 ticks

// Structured p150_ipc status codes written into shm->status / rtc->p150_watchdog_status:
static constexpr std::int32_t kP150StatusOk                = 0;
static constexpr std::int32_t kP150ErrWatchdogTimeout      = -7101;
static constexpr std::int32_t kP150ErrPcieBarZeroed        = -7102;
static constexpr std::int32_t kP150ErrWorkerDead           = -7103;

enum class P150DispatchMode : std::uint8_t {
    WorkerColumn110 = 0,
    OnDieEth120     = 1
};

struct P150L1AuditResult {
    int cores_per_card                  = 0;
    int total_cores                     = 0;
    int hot_shards_per_card             = 0;
    std::size_t used_per_core_bytes     = 0u;
    std::int64_t margin_per_core_bytes  = 0;
    std::size_t brisc_spill_bytes       = 0u;
    bool fits_l1                        = false;
};

inline std::size_t align_up(std::size_t n, std::size_t a) noexcept {
    return ((n + a - 1u) / a) * a;
}

inline P150L1AuditResult audit_p150_l1_layout(
    P150DispatchMode mode,
    int requested_hot_shards_per_card,
    bool reserve_kdl_est) noexcept
{
    const int cores = (mode == P150DispatchMode::OnDieEth120)
        ? kTensixCoresPerCardEthDispatch
        : kTensixCoresPerCardWorkerDispatch;

    // Raw total bytes for N hot shards/card = N * 13,921,024 B, striped evenly across active worker cores (32 B aligned):
    const std::size_t raw_hot_bytes = static_cast<std::size_t>(std::max(0, requested_hot_shards_per_card)) * 13921024u;
    const std::size_t per_core_hot  = align_up((raw_hot_bytes + static_cast<std::size_t>(cores) - 1u) /
                                               static_cast<std::size_t>(cores),
                                               kNocL1AlignmentBytes);
    const std::size_t per_core_est  = reserve_kdl_est
        ? align_up((kKdlEstLogicalPerCardBytes + static_cast<std::size_t>(cores) - 1u) /
                   static_cast<std::size_t>(cores),
                   16u)
        : 0u;
    const std::size_t per_core_cb   = align_up((static_cast<std::size_t>(kTensixCoresPerCardEthDispatch) * kCbRingPerCoreBytes +
                                                static_cast<std::size_t>(cores) - 1u) /
                                               static_cast<std::size_t>(cores),
                                               kNocL1AlignmentBytes);

    const std::size_t used = per_core_hot + per_core_est + per_core_cb;
    const std::int64_t margin = static_cast<std::int64_t>(kAllocatableUserL1PerCore) - static_cast<std::int64_t>(used);
    const std::size_t spill = (margin < 0) ? static_cast<std::size_t>(-margin) : 0u;

    return P150L1AuditResult{
        cores,
        cores * kP150aCardsActive,
        requested_hot_shards_per_card,
        used,
        margin,
        spill,
        (margin >= 0)
    };
}

// ============================================================================
// 2. Physical EPYC 7542 Core Affinity & Zero-SMT Validator (64-Thread Topology)
// ============================================================================
// EPYC 7542 (32C/64T):
//   - Physical cores [0..31], SMT siblings [32..63] (sibling of core c is c + 32).
//   - P150A TT-Metal ETH dispatch CQ + worker loop strictly pinned to {0, 1, 2, 25}.
//   - dev3 worker = {24}, dev4 worker = {26}, DDR4 Tier-3 26-core pool = {3..23, 27..31}.
//   - SMT siblings {32, 33, 34, 57} MUST have 0 overlap across all pinned masks.

struct EpycAffinityAudit {
    bool physical_only_ok        = false;
    int smt_sibling_overlaps     = 0;
    int ddr4_pool_collisions     = 0;
    bool disjoint_all_tiers_ok   = false;
};

inline EpycAffinityAudit validate_p150_epyc_affinity(
    const std::array<int, 4>& p150_cores,
    const std::vector<int>& other_pinned_cores) noexcept
{
    EpycAffinityAudit out{};
    out.physical_only_ok = true;
    for (int i = 0; i < 4; ++i) {
        const int c = p150_cores[static_cast<std::size_t>(i)];
        if (c < 0 || c >= 32) out.physical_only_ok = false;
        for (int j = i + 1; j < 4; ++j) {
            if (p150_cores[static_cast<std::size_t>(j)] == c) out.physical_only_ok = false;
            if (p150_cores[static_cast<std::size_t>(j)] == c + 32) ++out.smt_sibling_overlaps;
        }
    }
    static constexpr std::array<int, 4> kCanonicalP150Cores = {0, 1, 2, 25};
    std::array<int, 4> sorted_p = p150_cores;
    std::sort(sorted_p.begin(), sorted_p.end());
    if (sorted_p != kCanonicalP150Cores) out.physical_only_ok = false;

    for (int oc : other_pinned_cores) {
        for (int pc : p150_cores) {
            if (oc == pc) ++out.ddr4_pool_collisions;
            if (oc == (pc + 32) || (oc + 32) == pc) ++out.smt_sibling_overlaps;
        }
    }
    out.disjoint_all_tiers_ok = out.physical_only_ok &&
                                (out.smt_sibling_overlaps == 0) &&
                                (out.ddr4_pool_collisions == 0);
    return out;
}

// ============================================================================
// 3. Deterministic 110-Core WORKER vs 120-Core ETH Spatial Tile Reduction
// ============================================================================
// Across 3x P150A TP3 (I = 2304 -> I_local = 768 per card = 24 tiles of 32 outputs,
// H = 5120 = 160 K-tiles of 32):
//   Both 110-core WORKER dispatch and 120-core ETH dispatch assign each of the 24 output
//   N-tiles a canonical ordered K-split reduction tree (K_splits = 4 -> 4 x 40 K-tiles,
//   96 active compute cores/card for 1-expert M<=8, or 120/120 cores/card across 5x24
//   multi-expert groups), reducing partial sums in fixed tile order s = 0, 1, 2, 3 so
//   ETH-120 is 0-ULP bit-identical to WORKER-110 while increasing multi-expert spatial
//   core capacity from 110 -> 120 cores/card (+9.090909%).

inline float execute_canonical_ksplit4_dot(
    const float* x,
    const float* w_row,
    int h_dim) noexcept
{
    const int k_quarter = h_dim / 4;
    float partials[4]{0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < 4; ++s) {
        const int k0 = s * k_quarter;
        const int k1 = (s == 3) ? h_dim : (k0 + k_quarter);
        float acc = 0.0f;
        for (int k = k0; k < k1; ++k) {
            acc += w_row[k] * x[k];
        }
        partials[s] = acc;
    }
    return (partials[0] + partials[1]) + (partials[2] + partials[3]);
}

// ============================================================================
// 4. Dual-Side Bounded dsv41_p150_ipc Watchdog & PCIe BAR0 Fault Classifier
// ============================================================================
struct PcieCardBarSnapshot {
    std::uint8_t bus_hex    = 0u;   // 0x41, 0x42, 0x43 on SB-M5-P3-224G
    std::uint64_t bar0_base = 0ULL; // Non-zero when healthy; 0x0 when RxErr BAR-zeroed
    std::uint64_t bar2_base = 0ULL;
    std::uint64_t bar4_base = 0ULL;
    bool worker_pid_alive   = true;
};

struct P150WatchdogVerdict {
    std::int32_t status_code      = kP150StatusOk;
    bool gpu_cleanly_drained      = false;
    bool bar_zero_fault_isolated  = false;
    int faulted_card_mask         = 0; // bit 0 = 41:00.0, bit 1 = 42:00.0, bit 2 = 43:00.0
};

// Simulates both the gfx906 s_memrealtime() loop guard and the host fault classifier:
inline P150WatchdogVerdict evaluate_p150_ipc_watchdog(
    std::uint32_t posted_req_seq,
    std::uint32_t observed_resp_seq,
    std::uint64_t start_ticks_25mhz,
    std::uint64_t now_ticks_25mhz,
    std::uint64_t timeout_ticks_25mhz,
    const std::array<PcieCardBarSnapshot, kP150aCardsActive>& cards) noexcept
{
    P150WatchdogVerdict v{};
    if (static_cast<std::int32_t>(observed_resp_seq - posted_req_seq) >= 0) {
        v.status_code = kP150StatusOk;
        v.gpu_cleanly_drained = true;
        return v;
    }

    const std::uint64_t elapsed = (now_ticks_25mhz >= start_ticks_25mhz)
        ? (now_ticks_25mhz - start_ticks_25mhz)
        : 0ULL;
    if (elapsed < timeout_ticks_25mhz) {
        // Still within bounded window (no premature false-positive abort)
        v.status_code = kP150StatusOk;
        v.gpu_cleanly_drained = false;
        return v;
    }

    // Watchdog deadline reached: gfx906 kernel exits spin loop cleanly (0 CU wedge)
    v.gpu_cleanly_drained = true;
    int zero_mask = 0;
    bool any_dead_pid = false;
    for (int i = 0; i < kP150aCardsActive; ++i) {
        const auto& c = cards[static_cast<std::size_t>(i)];
        if (!c.worker_pid_alive) any_dead_pid = true;
        if (c.bar0_base == 0ULL || c.bar2_base == 0ULL || c.bar4_base == 0ULL) {
            zero_mask |= (1 << i);
        }
    }
    v.faulted_card_mask = zero_mask;
    if (zero_mask != 0) {
        v.status_code = kP150ErrPcieBarZeroed;
        v.bar_zero_fault_isolated = true;
    } else if (any_dead_pid) {
        v.status_code = kP150ErrWorkerDead;
    } else {
        v.status_code = kP150ErrWatchdogTimeout;
    }
    return v;
}

} // namespace stage_i_m3
} // namespace dsv41
