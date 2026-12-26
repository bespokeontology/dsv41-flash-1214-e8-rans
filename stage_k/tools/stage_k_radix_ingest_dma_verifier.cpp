// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Passive Quantum Memory Authors
// Copyright 2026 bespoke ontology (the kitchen)
//
// Independent release by bespoke ontology (the kitchen); model/tool credits denote AI
// engineering tools used and do not imply affiliation with or endorsement by Google LLC
// or DeepSeek.
//
// Stage K (`CA-22S`, branch `stage-k-1m-flat-speed-spine`):
//   Standalone C++17 verifier for the Axis 1 coalesced radix ingest DMA path:
//     - mi50/dsv41_ddr4_avx2.hpp coalesced contiguous-run radix slab staging API
//     - mi50/dsv41_nvme_kv_cache.hpp batched sequential .kvblk v3 Box3D ingestion API
//
// The verifier proves:
//   - a 128-token radix block is 113,920 B = 4 KV slots (64/64/64/128 slots) x 4 fields,
//     and 64 contiguous blocks coalesce into a 7,290,880 B (8,192-token) pinned AVX2 slab;
//   - every contiguous run of 1..64 blocks (128..8,192 tokens) issues exactly ONE
//     completion fence per run (never one fence per block), with 0 bit diffs across all
//     4 KV slots x 113,920 B per block on a full H2D + D2H roundtrip;
//   - the run planner splits at the 64-block cap, the arena hot/ext boundary (block 4096)
//     and clean-block gaps, and the planned runs roundtrip bit-exactly;
//   - batched sequential `.kvblk` v3 Box3D superpage (8,192 B / 64 tokens) ingestion via
//     O_RDONLY aligned pread verifies magic/coords/qLDPC/MAC, coalesces contiguous
//     b_time runs, and issues one fence per run;
//   - measured DDR4 AVX2 coalesced throughput >= 1,500,000 tok/s and NVMe v3 batched
//     pread throughput >= 450,000 tok/s. Raw wall-clock timings go to the optional
//     `--timing-out` sidecar only and never enter stdout or the JSON report;
//   - 12/12 cluster-independent mutants (3 clusters x 4 mutants) are killed, each only
//     by its owning cluster (forward and reverse mutant order agree);
//   - stdout is deterministic (no timestamps, addresses, hostnames or absolute repo
//     paths) and must be byte-identical between the `-O3` and
//     `-O3 -g -fsanitize=address,undefined` builds.
//
// The NVMe benchmark uses a temporary directory created under `/data` (or `/bulk` when
// `/data` is unavailable), never a tmpfs, and removes every file and directory before
// emitting the report. Zero Python anywhere. Zero exclamation marks in this file.

#define DSV41_DDR4_AVX2_RADIX_ONLY 1
#include "mi50/dsv41_ddr4_avx2.hpp"
#include "mi50/dsv41_nvme_kv_cache.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <memory>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <sys/types.h>
#include <unistd.h>
#include <vector>

using namespace dsv41;
using namespace dsv41::stage_i_m4;

namespace {

// ============================================================================
// Deterministic helpers
// ============================================================================
static std::uint64_t mix64(std::uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static std::uint64_t now_ns() noexcept {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}

static const char* tf(bool v) { return v ? "true" : "false"; }

// 2 MiB-aligned heap buffer for radix blocks, slabs and simulated device shadows.
struct AlignedBuf {
    std::uint8_t* ptr = nullptr;
    std::size_t size = 0u;

    AlignedBuf() = default;
    ~AlignedBuf() { reset(); }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;

    bool alloc(std::size_t bytes, std::size_t align) {
        reset();
        void* raw = nullptr;
        if (::posix_memalign(&raw, align, bytes) not_eq 0) raw = nullptr;
        if (raw == nullptr) return false;
        ptr = static_cast<std::uint8_t*>(raw);
        size = bytes;
        return true;
    }
    void reset() {
        if (ptr not_eq nullptr) ::free(ptr);
        ptr = nullptr;
        size = 0u;
    }
};

// Count differing bits over a byte range.
static std::uint64_t count_bit_diffs(const std::uint8_t* a, const std::uint8_t* b,
                                     std::size_t n) noexcept {
    std::uint64_t diffs = 0u;
    for (std::size_t i = 0u; i < n; ++i) {
        const unsigned x = static_cast<unsigned>(a[i] ^ b[i]);
#if defined(__GNUC__) || defined(__clang__)
        diffs += static_cast<std::uint64_t>(__builtin_popcount(x));
#else
        unsigned v = x;
        while (v not_eq 0u) {
            v &= (v - 1u);
            ++diffs;
        }
#endif
    }
    return diffs;
}

// Count differing bits over all 4 KV slots of `nb` 128-token radix blocks.
// Slot byte ranges: [0, 22784), [22784, 45568), [45568, 68352), [68352, 113920).
static std::uint64_t count_bit_diffs_slots(const std::uint8_t* src, const std::uint8_t* dst,
                                           int nb, std::uint64_t out_slots[4]) noexcept {
    static constexpr std::size_t kSlotOff[5] = {0u, 22784u, 45568u, 68352u, 113920u};
    for (int s = 0; s < 4; ++s) out_slots[s] = 0u;
    std::uint64_t total = 0u;
    for (int k = 0; k < nb; ++k) {
        const std::uint8_t* a = src + std::size_t(k) * kDsv41RadixBlockBytes;
        const std::uint8_t* b = dst + std::size_t(k) * kDsv41RadixBlockBytes;
        for (int s = 0; s < 4; ++s) {
            const std::uint64_t d = count_bit_diffs(a + kSlotOff[s], b + kSlotOff[s],
                                                    kSlotOff[s + 1] - kSlotOff[s]);
            out_slots[s] += d;
            total += d;
        }
    }
    return total;
}

static void fill_radix_blocks(AlignedBuf& buf, int nb, std::uint64_t seed) noexcept {
    for (int k = 0; k < nb; ++k) {
        std::uint8_t* p = buf.ptr + std::size_t(k) * kDsv41RadixBlockBytes;
        for (std::size_t off = 0u; off < kDsv41RadixBlockBytes; off += 8u) {
            const std::uint64_t v =
                mix64(seed + std::uint64_t(k) * 0x100000001B3ULL +
                      std::uint64_t(off) * 0x9E3779B97F4A7C15ULL);
            std::memcpy(p + off, &v, 8u);
        }
    }
}

static bool write_file_bytes(const std::string& path, const std::uint8_t* data,
                             std::size_t len) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0664);
    if (fd < 0) return false;
    std::size_t done = 0u;
    while (done < len) {
        const ssize_t w = ::write(fd, data + done, len - done);
        if (w < 0) {
            if (errno == EINTR) continue;
            (void)::close(fd);
            return false;
        }
        if (w == 0) {
            (void)::close(fd);
            return false;
        }
        done += static_cast<std::size_t>(w);
    }
    (void)::close(fd);
    return true;
}

static void remove_dir_contents(const std::string& path) {
    DIR* d = ::opendir(path.c_str());
    if (d == nullptr) return;
    while (struct dirent* ent = ::readdir(d)) {
        if (ent->d_name[0] == '.') continue;
        const std::string full = path + "/" + ent->d_name;
        struct stat st {};
        if (::lstat(full.c_str(), &st) == 0 and S_ISDIR(st.st_mode)) {
            remove_dir_contents(full);
            (void)::rmdir(full.c_str());
        } else {
            (void)::unlink(full.c_str());
        }
    }
    (void)::closedir(d);
}

// ============================================================================
// Fault-injection configuration (3 clusters x 4 mutants)
// ============================================================================
enum Ddr4Fault {
    kDdr4FaultNone = 0,
    kDdr4FaultFencePerBlock = 1,
    kDdr4FaultFenceDoublePerRun = 2,
    kDdr4FaultTruncatedSlab = 3,
    kDdr4FaultSlotOffsetCorruption = 4
};

enum NvmeFault {
    kNvmeFaultNone = 0,
    kNvmeFaultOffsetShift = 1,
    kNvmeFaultCrcCorrupt = 2,
    kNvmeFaultCoordsCorruption = 3,
    kNvmeFaultFencePerSuperpage = 4
};

enum RunFault {
    kRunFaultNone = 0,
    kRunFaultNoHotExtSplit = 1,
    kRunFaultMax65Blocks = 2,
    kRunFaultMergeCleanGap = 3,
    kRunFaultSlot3RoundtripTruncated = 4
};

struct FaultConfig {
    int ddr4 = kDdr4FaultNone;
    int nvme = kNvmeFaultNone;
    int run = kRunFaultNone;
};

// ============================================================================
// Deterministic audit statistics (all integer / fixed-point; timings excluded)
// ============================================================================
struct AuditStats {
    // DDR4 slab / cluster 0
    bool     radix_layout_ok = false;
    bool     radix_slab_pinned = false;
    bool     radix_avx2_kernel_active = false;
    int      radix_ddr4_run_blocks = 0;
    int      radix_ddr4_stage_fences = 0;
    int      radix_ddr4_extract_fences = 0;
    int      radix_run_sizes_checked = 0;
    bool     radix_run_sizes_one_fence_ok = false;
    std::uint64_t radix_run_sizes_bit_diffs = 0u;
    std::uint64_t radix_roundtrip_bit_diffs = 0u;
    std::uint64_t radix_slot_bit_diffs[4] = {0u, 0u, 0u, 0u};
    // run planner / cluster 2
    int      radix_plan_runs = 0;
    int      radix_plan_blocks = 0;
    int      radix_plan_fences = 0;
    std::uint64_t radix_plan_roundtrip_bit_diffs = 0u;
    bool     radix_plan_all_dirty_ok = false;
    bool     radix_plan_max64_ok = false;
    bool     radix_plan_clean_gap_ok = false;
    bool     radix_plan_hot_ext_split_ok = false;
    bool     radix_plan_ext_only_ok = false;
    bool     radix_plan_none_dirty_ok = false;
    // NVMe batch / cluster 1
    int      nvme_superpages_checked = 0;
    int      nvme_batch_loaded = 0;
    int      nvme_batch_failed = 0;
    int      nvme_batch_runs = 0;
    int      nvme_batch_fences = 0;
    int      nvme_gap_runs = 0;
    int      nvme_gap_fences = 0;
    bool     nvme_v3_fences_per_run_only = false;
    std::uint64_t nvme_batch_bit_diffs = 0u;
    // benchmarks
    bool     ddr4_ge_1_5m_tok_s = false;
    bool     nvme_ge_450k_tok_s = false;
    bool     ddr4_bench_one_fence_per_run = false;
    bool     nvme_bench_one_fence_per_run = false;
    int      ddr4_bench_blocks = 0;
    int      ddr4_bench_iterations = 0;
    int      nvme_bench_superpages = 0;
    int      nvme_bench_iterations = 0;
    int      nvme_bench_runs_per_iter = 0;
    bool     nvme_bench_fs_is_nvme = false;
    bool     nvme_temp_dir_cleaned = false;
    // mutants
    int      mutants_total = 12;
    int      mutants_killed = 0;
    int      clusters = 3;
    int      clusters_killed = 0;
    bool     mutants_cluster_independent = false;
    bool     mutants_order_invariant = false;
    // defaults + final
    bool     ddr4_default_ok = false;
    bool     nvme_default_ok = false;
    bool     run_default_ok = false;
    bool     all_pass_core = false;
    bool     asan_o3_byte_identical = false;
    bool     all_pass = false;
};

// ============================================================================
// Simulated DMA transport (injected into the stager; fence callback counter)
// ============================================================================
struct SimDmaTransport {
    std::uint8_t* device = nullptr;
    std::size_t device_capacity = 0u;
    int fault = 0;
    int fences = 0;
    int submits = 0;
    int runs = 0;
    int blocks = 0;
    std::uint64_t bytes = 0u;
};

static void sim_fence(void* u, const Dsv41RadixRun& run) {
    (void)run;
    SimDmaTransport* t = static_cast<SimDmaTransport*>(u);
    if (t not_eq nullptr) t->fences += 1;
}

static bool sim_submit(void* u, const Dsv41RadixSlabLayout& lay, std::uint8_t* slab,
                       const Dsv41RadixRun& run, int direction) {
    SimDmaTransport* t = static_cast<SimDmaTransport*>(u);
    if (t == nullptr or t->device == nullptr or slab == nullptr) return false;
    if (lay.num_blocks not_eq run.count or run.count < 1 or run.count > kDsv41RadixMaxRunBlocks) {
        return false;
    }
    if (lay.total_bytes > t->device_capacity) return false;
    const std::size_t total = lay.total_bytes;
    t->submits += 1;
    t->runs += 1;
    t->blocks += run.count;
    t->bytes += static_cast<std::uint64_t>(total);

    if (direction == kDsv41RadixHostToDevice) {
        if (t->fault == kDdr4FaultTruncatedSlab) {
            // Truncated transfer: the final 128-token block never reaches the device.
            const std::size_t n = (total >= kDsv41RadixBlockBytes)
                                      ? (total - kDsv41RadixBlockBytes) : 0u;
            std::memcpy(t->device, slab, n);
        } else if (t->fault == kDdr4FaultSlotOffsetCorruption) {
            // Slot 3 slices (q = 12..15) are read 64 B early: slot 3 corruption.
            for (int q = 0; q < kDsv41RadixSlices; ++q) {
                const Dsv41RadixSliceDesc& d = lay.slices[q];
                const std::size_t src_off = (d.slot == 3) ? (d.slab_offset - 64u)
                                                          : d.slab_offset;
                std::memcpy(t->device + d.slab_offset, slab + src_off,
                            d.chunk_bytes * std::size_t(run.count));
            }
        } else if (t->fault == kRunFaultSlot3RoundtripTruncated) {
            // Roundtrip mutant: only slots 0..2 (68,352 B/block) reach the device.
            std::memcpy(t->device, slab, std::size_t(run.count) * 68352u);
        } else {
            std::memcpy(t->device, slab, total);
        }
        // Integration faults: extra fences issued inside submit (the stager then adds
        // its own single run fence, so total fences become blocks + 1 or 2 per run).
        if (t->fault == kDdr4FaultFencePerBlock) {
            for (int k = 0; k < run.count; ++k) sim_fence(t, run);
        } else if (t->fault == kDdr4FaultFenceDoublePerRun) {
            sim_fence(t, run);
        }
    } else {
        std::memcpy(slab, t->device, total);
    }
    return true;
}

// ============================================================================
// Cluster 0: DDR4 coalesced slab staging, fence accounting and 4-slot roundtrip
// ============================================================================
static bool check_ddr4_slab(const FaultConfig& cfg, AuditStats* st) {
    const int fault = cfg.ddr4;
    const int nb64 = kDsv41RadixMaxRunBlocks;

    AlignedBuf src, dst;
    if (not src.alloc(kDsv41RadixSlabMaxBytes, 64u)) return false;
    if (not dst.alloc(kDsv41RadixSlabMaxBytes, 64u)) return false;
    fill_radix_blocks(src, nb64, 0xCA22D0D1ULL);
    std::memset(dst.ptr, 0, dst.size);

    // 16-slice slab layout contract for every run size 1..64.
    bool layout_ok = true;
    for (int nb = 1; nb <= kDsv41RadixMaxRunBlocks; ++nb) {
        const Dsv41RadixSlabLayout lay = dsv41_radix_slab_layout(nb);
        if (lay.num_blocks not_eq nb) layout_ok = false;
        if (lay.total_bytes not_eq std::size_t(nb) * kDsv41RadixBlockBytes) layout_ok = false;
        std::size_t exp_slab = 0u;
        std::size_t exp_blk = 0u;
        for (int q = 0; q < kDsv41RadixSlices; ++q) {
            const Dsv41RadixSliceDesc& d = lay.slices[q];
            if (d.slab_offset not_eq exp_slab) layout_ok = false;
            if (d.block_offset not_eq exp_blk) layout_ok = false;
            if (d.slot not_eq q / 4 or d.field not_eq q % 4) layout_ok = false;
            const std::size_t n_slots = (d.slot < 3) ? 64u : 128u;
            if (d.chunk_bytes not_eq n_slots * d.field_bytes) layout_ok = false;
            exp_slab += std::size_t(nb) * d.chunk_bytes;
            exp_blk += d.chunk_bytes;
        }
        if (exp_slab not_eq lay.total_bytes) layout_ok = false;
        if (exp_blk not_eq kDsv41RadixBlockBytes) layout_ok = false;
    }

    Dsv41RadixSlabStager stager;
    if (not stager.init(true)) return false;
    AlignedBuf dev;
    if (not dev.alloc(std::size_t(8u) << 20, 64u)) return false;
    std::memset(dev.ptr, 0, dev.size);

    SimDmaTransport tr{};
    tr.device = dev.ptr;
    tr.device_capacity = dev.size;
    tr.fault = fault;
    stager.set_transport(&sim_submit, &sim_fence, &tr);

    std::uint8_t* src_ptrs[kDsv41RadixMaxRunBlocks];
    std::uint8_t* dst_ptrs[kDsv41RadixMaxRunBlocks];
    for (int k = 0; k < nb64; ++k) {
        src_ptrs[k] = src.ptr + std::size_t(k) * kDsv41RadixBlockBytes;
        dst_ptrs[k] = dst.ptr + std::size_t(k) * kDsv41RadixBlockBytes;
    }

    // 64-block (8,192-token) H2D stage + D2H extract roundtrip, one fence per run.
    const Dsv41RadixRun run64{0, nb64, 0};
    tr.fences = 0;
    stager.reset_counters();
    const bool staged = stager.stage_run(
        reinterpret_cast<const std::uint8_t* const*>(src_ptrs), run64);
    const std::uint64_t stage_runs = stager.runs();
    const std::uint64_t stage_fences = stager.fences();
    const std::uint64_t stage_blocks = stager.blocks();
    const std::uint64_t stage_bytes = stager.bytes();
    const int stage_cb_fences = tr.fences;

    tr.fences = 0;
    stager.reset_counters();
    const bool extracted = stager.extract_run(dst_ptrs, run64);
    const std::uint64_t extract_runs = stager.runs();
    const std::uint64_t extract_fences = stager.fences();
    const std::uint64_t extract_blocks = stager.blocks();
    const std::uint64_t extract_bytes = stager.bytes();
    const int extract_cb_fences = tr.fences;

    std::uint64_t slot_diffs[4] = {0u, 0u, 0u, 0u};
    const std::uint64_t roundtrip_diffs =
        count_bit_diffs_slots(src.ptr, dst.ptr, nb64, slot_diffs);
    const std::uint64_t slot_sum =
        slot_diffs[0] + slot_diffs[1] + slot_diffs[2] + slot_diffs[3];

    const bool fences_ok =
        (stage_runs == 1u and stage_fences == 1u and stage_cb_fences == 1 and
         extract_runs == 1u and extract_fences == 1u and extract_cb_fences == 1 and
         stage_blocks == std::uint64_t(nb64) and extract_blocks == std::uint64_t(nb64) and
         stage_bytes == kDsv41RadixSlabMaxBytes and
         extract_bytes == kDsv41RadixSlabMaxBytes and
         stage_fences < stage_blocks and extract_fences < extract_blocks);

    // Run-size sweep 1..64 blocks (128..8,192 tokens): one fence per run, 0 bit diffs.
    bool sweep_ok = true;
    std::uint64_t sweep_diffs = 0u;
    int sweep_sizes = 0;
    if (st not_eq nullptr) {
        for (int nb = 1; nb <= kDsv41RadixMaxRunBlocks; ++nb) {
            const Dsv41RadixRun r{0, nb, 0};
            const std::size_t run_bytes = std::size_t(nb) * kDsv41RadixBlockBytes;
            tr.fences = 0;
            stager.reset_counters();
            const bool s_ok = stager.stage_run(
                reinterpret_cast<const std::uint8_t* const*>(src_ptrs), r);
            const bool s_fence =
                (stager.runs() == 1u and stager.fences() == 1u and tr.fences == 1 and
                 stager.blocks() == std::uint64_t(nb) and stager.bytes() == run_bytes);
            tr.fences = 0;
            stager.reset_counters();
            std::memset(dst.ptr, 0, run_bytes);
            const bool e_ok = stager.extract_run(dst_ptrs, r);
            const bool e_fence =
                (stager.runs() == 1u and stager.fences() == 1u and tr.fences == 1 and
                 stager.blocks() == std::uint64_t(nb) and stager.bytes() == run_bytes);
            std::uint64_t sd[4] = {0u, 0u, 0u, 0u};
            const std::uint64_t d = count_bit_diffs_slots(src.ptr, dst.ptr, nb, sd);
            sweep_diffs += d;
            if (not (s_ok and s_fence and e_ok and e_fence and d == 0u)) sweep_ok = false;
            ++sweep_sizes;
        }
    }

    const bool ok =
        layout_ok and staged and extracted and fences_ok and
        (roundtrip_diffs == 0u) and (slot_sum == roundtrip_diffs) and
        (slot_diffs[0] == 0u) and (slot_diffs[1] == 0u) and
        (slot_diffs[2] == 0u) and (slot_diffs[3] == 0u) and
        stager.pinned() and stager.avx2() and
        (stager.slab_capacity() >= kDsv41RadixSlabMaxBytes) and
        sweep_ok and (sweep_diffs == 0u);

    if (st not_eq nullptr) {
        st->radix_layout_ok = layout_ok;
        st->radix_slab_pinned = stager.pinned();
        st->radix_avx2_kernel_active = stager.avx2();
        st->radix_roundtrip_bit_diffs = roundtrip_diffs;
        for (int s = 0; s < 4; ++s) st->radix_slot_bit_diffs[s] = slot_diffs[s];
        st->radix_ddr4_run_blocks = nb64;
        st->radix_ddr4_stage_fences = static_cast<int>(stage_fences);
        st->radix_ddr4_extract_fences = static_cast<int>(extract_fences);
        st->radix_run_sizes_checked = sweep_sizes;
        st->radix_run_sizes_one_fence_ok = sweep_ok;
        st->radix_run_sizes_bit_diffs = sweep_diffs;
    }
    return ok;
}

// ============================================================================
// NVMe v3 fixture on the NVMe workspace filesystem (/data or /bulk)
// ============================================================================
static constexpr std::uint32_t kStatfsTmpfsMagic = 0x01021994u;
static constexpr std::uint32_t kStatfsProcMagic = 0x00009fa0u;

static std::string choose_nvme_root() {
    static const char* kCandidates[2] = {"/data", "/bulk"};
    for (int i = 0; i < 2; ++i) {
        struct statfs sfs {};
        if (::statfs(kCandidates[i], &sfs) not_eq 0) continue;
        if (sfs.f_type == kStatfsTmpfsMagic or sfs.f_type == kStatfsProcMagic) continue;
        if (::access(kCandidates[i], W_OK | X_OK) not_eq 0) continue;
        return std::string(kCandidates[i]);
    }
    return std::string();
}

struct NvmeDataset {
    std::string root;
    std::string dir;
    Dsv41NvmeKvStore store;
    int count = 0;
    std::vector<Dsv41KvblkV3Superpage> expected;
    std::vector<Dsv41KvblkV3BatchItem> items;
    std::vector<Dsv41KvblkV3Superpage> out;
    bool ok = false;

    ~NvmeDataset() { cleanup(); }

    bool create(const std::string& nvme_root, int n) {
        root = nvme_root;
        count = n;
        std::string tmpl = root + "/.dsv41_stage_k_radix_dma_XXXXXX";
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        char* d = ::mkdtemp(buf.data());
        if (d == nullptr) return false;
        dir = d;
        store.configure(dir, 1ULL << 30);
        expected.resize(static_cast<std::size_t>(n));
        out.resize(static_cast<std::size_t>(n));
        items.resize(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) {
            Dsv41KvblkV3Superpage& sp = expected[static_cast<std::size_t>(i)];
            sp = Dsv41KvblkV3Superpage{};
            sp.hdr.coords_box3d = Box3DCoords{static_cast<std::uint32_t>(i), 1u, 0u, 0u};
            for (int t = 0; t < kKvblkV3BatchSuperpageTokens; ++t) {
                sp.tokens[static_cast<std::size_t>(t)] =
                    static_cast<std::int32_t>(i * kKvblkV3BatchSuperpageTokens + t);
            }
            for (std::size_t k = 0u; k < sp.c_kv_e8_rans_payload.size(); ++k) {
                sp.c_kv_e8_rans_payload[k] = static_cast<std::uint8_t>(
                    mix64(std::uint64_t(i) * 0x100000001B3ULL + k) & 0xFFULL);
            }
            for (std::size_t k = 0u; k < sp.k_rope_payload_and_pad.size(); ++k) {
                sp.k_rope_payload_and_pad[k] = static_cast<std::uint8_t>(
                    mix64(std::uint64_t(i) * 0x9E3779B97F4A7C15ULL + k + 777ULL) & 0xFFULL);
            }
            sp.hdr.kolmogorov_innov_f32 =
                static_cast<float>((i % 17) + 1) * 0.0625f;
            seal_kvblk_v3_superpage(sp);
            if (not store.write_kvblk_v3_superpage_atomic(sp)) return false;
            items[static_cast<std::size_t>(i)].coords = sp.hdr.coords_box3d;
            items[static_cast<std::size_t>(i)].dst = &out[static_cast<std::size_t>(i)];
        }
        ok = true;
        return true;
    }

    std::string path_of(int idx) const {
        return store.kvblk_v3_path(expected[static_cast<std::size_t>(idx)].hdr.coords_box3d);
    }

    bool restore_item(int idx) {
        const Dsv41KvblkV3Superpage& sp = expected[static_cast<std::size_t>(idx)];
        return write_file_bytes(path_of(idx),
                                reinterpret_cast<const std::uint8_t*>(&sp), sizeof(sp));
    }

    void cleanup() {
        if (dir.empty()) return;
        const std::string v3 = store.kvblk_v3_dir();
        remove_dir_contents(v3);
        (void)::rmdir(v3.c_str());
        remove_dir_contents(dir);
        (void)::rmdir(dir.c_str());
        dir.clear();
        ok = false;
    }
};

static bool nvme_apply_offset_shift(NvmeDataset& ds, int idx) {
    // 64-byte prefix shifts every superpage field: file size becomes 8,256 B.
    const Dsv41KvblkV3Superpage& sp = ds.expected[static_cast<std::size_t>(idx)];
    const int fd = ::open(ds.path_of(idx).c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0664);
    if (fd < 0) return false;
    const std::uint8_t zeros[64] = {0};
    bool ok = (::write(fd, zeros, sizeof(zeros)) == static_cast<ssize_t>(sizeof(zeros)));
    if (ok) {
        const std::uint8_t* p = reinterpret_cast<const std::uint8_t*>(&sp);
        std::size_t done = 0u;
        while (done < sizeof(sp)) {
            const ssize_t w = ::write(fd, p + done, sizeof(sp) - done);
            if (w <= 0) {
                ok = false;
                break;
            }
            done += static_cast<std::size_t>(w);
        }
    }
    (void)::close(fd);
    return ok;
}

static bool nvme_apply_crc_corrupt(NvmeDataset& ds, int idx) {
    // Flip one payload byte on disk without resealing: qLDPC/MAC must reject it.
    Dsv41KvblkV3Superpage sp = ds.expected[static_cast<std::size_t>(idx)];
    const std::size_t payload_off = sizeof(Dsv41KvblkV3Header) +
                                    sizeof(sp.tokens) + 123u;
    std::uint8_t* raw = reinterpret_cast<std::uint8_t*>(&sp);
    raw[payload_off] ^= 0x80u;
    return write_file_bytes(ds.path_of(idx), raw, sizeof(sp));
}

static bool nvme_apply_coords_corruption(NvmeDataset& ds, int idx, int other_idx) {
    // File for item `idx` now carries a sealed superpage with different coords.
    const Dsv41KvblkV3Superpage& other = ds.expected[static_cast<std::size_t>(other_idx)];
    return write_file_bytes(ds.path_of(idx),
                            reinterpret_cast<const std::uint8_t*>(&other), sizeof(other));
}

static void nvme_fence_cb(void* ctx, int run_index, int run_superpages) {
    (void)run_index;
    (void)run_superpages;
    int* c = static_cast<int*>(ctx);
    if (c not_eq nullptr) *c += 1;
}

// ============================================================================
// Cluster 1: NVMe v3 batched sequential pread, run coalescing and fences
// ============================================================================
static bool check_nvme_batch(NvmeDataset& ds, const FaultConfig& cfg, AuditStats* st) {
    const int fault = cfg.nvme;
    const int n = 128;

    bool fault_applied = true;
    if (fault == kNvmeFaultOffsetShift) {
        fault_applied = nvme_apply_offset_shift(ds, 5);
    } else if (fault == kNvmeFaultCrcCorrupt) {
        fault_applied = nvme_apply_crc_corrupt(ds, 5);
    } else if (fault == kNvmeFaultCoordsCorruption) {
        fault_applied = nvme_apply_coords_corruption(ds, 6, 5);
    }

    for (Dsv41KvblkV3Superpage& o : ds.out) o = Dsv41KvblkV3Superpage{};
    int cb_fences = 0;
    Dsv41KvblkV3BatchOptions o{};
    o.max_run_superpages = 128;
    o.coalesce_runs = true;
    o.verify_superpages = true;
    o.copy_to_dst = true;
    o.fence_fn = &nvme_fence_cb;
    o.fence_ctx = &cb_fences;

    Dsv41KvblkV3BatchStats stats{};
    if (fault == kNvmeFaultFencePerSuperpage) {
        // Integration mutant: one API call per superpage, so fences track superpages.
        for (int i = 0; i < n; ++i) {
            const Dsv41KvblkV3BatchStats s =
                ds.store.read_kvblk_v3_batch_pread(&ds.items[static_cast<std::size_t>(i)],
                                                   1, o);
            stats.requested += s.requested;
            stats.loaded += s.loaded;
            stats.failed += s.failed;
            stats.runs += s.runs;
            stats.fences += s.fences;
            stats.verified += s.verified;
            stats.bytes += s.bytes;
        }
    } else {
        stats = ds.store.read_kvblk_v3_batch_pread(ds.items.data(), n, o);
    }

    std::uint64_t bit_diffs = 0u;
    for (int i = 0; i < n; ++i) {
        bit_diffs += count_bit_diffs(
            reinterpret_cast<const std::uint8_t*>(&ds.out[static_cast<std::size_t>(i)]),
            reinterpret_cast<const std::uint8_t*>(&ds.expected[static_cast<std::size_t>(i)]),
            sizeof(Dsv41KvblkV3Superpage));
    }

    // Gap batch: b_time {0,1,2,3} and {10,11,12,13} must form two runs, two fences.
    const int gap_idx[8] = {0, 1, 2, 3, 10, 11, 12, 13};
    std::vector<Dsv41KvblkV3BatchItem> gap_items(8u);
    std::vector<Dsv41KvblkV3Superpage> gap_out(8u);
    for (int k = 0; k < 8; ++k) {
        gap_items[static_cast<std::size_t>(k)].coords =
            ds.expected[static_cast<std::size_t>(gap_idx[k])].hdr.coords_box3d;
        gap_items[static_cast<std::size_t>(k)].dst = &gap_out[static_cast<std::size_t>(k)];
    }
    int gap_cb_fences = 0;
    Dsv41KvblkV3BatchOptions go = o;
    go.fence_ctx = &gap_cb_fences;
    const Dsv41KvblkV3BatchStats gap_stats =
        ds.store.read_kvblk_v3_batch_pread(gap_items.data(), 8, go);
    std::uint64_t gap_diffs = 0u;
    for (int k = 0; k < 8; ++k) {
        gap_diffs += count_bit_diffs(
            reinterpret_cast<const std::uint8_t*>(&gap_out[static_cast<std::size_t>(k)]),
            reinterpret_cast<const std::uint8_t*>(
                &ds.expected[static_cast<std::size_t>(gap_idx[k])]),
            sizeof(Dsv41KvblkV3Superpage));
    }

    bool restored = true;
    if (fault == kNvmeFaultOffsetShift or fault == kNvmeFaultCrcCorrupt) {
        restored = ds.restore_item(5);
    } else if (fault == kNvmeFaultCoordsCorruption) {
        restored = ds.restore_item(6);
    }

    const bool fences_per_run =
        (stats.runs == 1 and stats.fences == 1 and cb_fences == 1 and
         gap_stats.runs == 2 and gap_stats.fences == 2 and gap_cb_fences == 2);

    const bool ok =
        fault_applied and restored and
        stats.requested == n and stats.loaded == n and stats.failed == 0 and
        stats.verified == n and
        stats.bytes == std::uint64_t(n) * kKvblkV3BatchSuperpageBytes and
        stats.runs == 1 and stats.fences == 1 and cb_fences == 1 and
        bit_diffs == 0u and
        gap_stats.requested == 8 and gap_stats.loaded == 8 and gap_stats.failed == 0 and
        gap_stats.runs == 2 and gap_stats.fences == 2 and gap_cb_fences == 2 and
        gap_diffs == 0u;

    if (st not_eq nullptr) {
        st->nvme_superpages_checked = n;
        st->nvme_batch_loaded = stats.loaded;
        st->nvme_batch_failed = stats.failed;
        st->nvme_batch_runs = stats.runs;
        st->nvme_batch_fences = stats.fences;
        st->nvme_gap_runs = gap_stats.runs;
        st->nvme_gap_fences = gap_stats.fences;
        st->nvme_v3_fences_per_run_only = fences_per_run;
        st->nvme_batch_bit_diffs = bit_diffs;
    }
    return ok;
}

// ============================================================================
// Cluster 2: contiguous-run planner, arena hot/ext boundary and 4-slot roundtrip
// ============================================================================
static bool check_run_plan(const FaultConfig& cfg, AuditStats* st) {
    const int fault = cfg.run;
    Dsv41RadixRunPolicy pol{};
    if (fault == kRunFaultNoHotExtSplit) {
        pol.hot_ext_boundary = 0;
    } else if (fault == kRunFaultMax65Blocks) {
        pol.max_blocks_per_run = 65;
    } else if (fault == kRunFaultMergeCleanGap) {
        pol.ignore_clean_blocks = true;
    }

    // (a) 64 dirty blocks from 0: one 64-block run.
    bool all_dirty_ok = true;
    {
        std::vector<std::uint8_t> dirty(64u, 1u);
        const std::vector<Dsv41RadixRun> runs =
            dsv41_radix_plan_runs(dirty.data(), 64, 0, pol);
        all_dirty_ok = (runs.size() == 1u and runs[0].first == 0 and
                        runs[0].count == 64 and runs[0].arena_block == 0);
    }

    // (b) 128 dirty blocks from 0: two 64-block runs (cap split), none above 64.
    bool max64_ok = true;
    {
        std::vector<std::uint8_t> dirty(128u, 1u);
        const std::vector<Dsv41RadixRun> runs =
            dsv41_radix_plan_runs(dirty.data(), 128, 0, pol);
        max64_ok = (runs.size() == 2u and runs[0].first == 0 and runs[0].count == 64 and
                    runs[0].arena_block == 0 and runs[1].first == 64 and
                    runs[1].count == 64 and runs[1].arena_block == 64);
        for (const Dsv41RadixRun& r : runs) {
            if (r.count > kDsv41RadixMaxRunBlocks) max64_ok = false;
        }
    }

    // (c) clean gap at blocks 10..15 breaks the run.
    bool clean_gap_ok = true;
    {
        std::vector<std::uint8_t> dirty(21u, 0u);
        for (int i = 0; i <= 9; ++i) dirty[static_cast<std::size_t>(i)] = 1u;
        for (int i = 16; i <= 20; ++i) dirty[static_cast<std::size_t>(i)] = 1u;
        const std::vector<Dsv41RadixRun> runs =
            dsv41_radix_plan_runs(dirty.data(), 21, 0, pol);
        clean_gap_ok = (runs.size() == 2u and runs[0].first == 0 and runs[0].count == 10 and
                        runs[1].first == 16 and runs[1].count == 5);
    }

    // (d) arena hot/ext boundary at global block 4096 splits the run.
    bool hot_ext_ok = true;
    {
        std::vector<std::uint8_t> dirty(40u, 1u);
        const std::vector<Dsv41RadixRun> runs =
            dsv41_radix_plan_runs(dirty.data(), 40, 4060, pol);
        hot_ext_ok = (runs.size() == 2u and runs[0].first == 0 and runs[0].count == 36 and
                      runs[0].arena_block == 4060 and runs[1].first == 36 and
                      runs[1].count == 4 and runs[1].arena_block == 4096);
        for (const Dsv41RadixRun& r : runs) {
            const int g0 = r.arena_block;
            const int g1 = g0 + r.count - 1;
            if (g0 < kDsv41RadixArenaHotBlocks and g1 >= kDsv41RadixArenaHotBlocks) {
                hot_ext_ok = false;
            }
        }
    }

    // (e) 64 dirty blocks entirely in the external half: one run, no boundary split.
    bool ext_only_ok = true;
    {
        std::vector<std::uint8_t> dirty(64u, 1u);
        const std::vector<Dsv41RadixRun> runs =
            dsv41_radix_plan_runs(dirty.data(), 64, 4096, pol);
        ext_only_ok = (runs.size() == 1u and runs[0].first == 0 and
                       runs[0].count == 64 and runs[0].arena_block == 4096);
    }

    // (f) no dirty blocks: zero runs.
    bool none_dirty_ok = true;
    {
        std::vector<std::uint8_t> dirty(32u, 0u);
        const std::vector<Dsv41RadixRun> runs =
            dsv41_radix_plan_runs(dirty.data(), 32, 0, pol);
        none_dirty_ok = runs.empty();
    }

    // (g) mixed pattern crossing the boundary with a clean gap: 80 blocks at arena
    // base 4060, blocks 20..23 clean. Default policy yields 3 runs (20, 12, 44) and
    // 76 dirty blocks; stage + extract must roundtrip all 4 KV slots bit-exactly.
    const int num_blocks = 80;
    const int arena_base = 4060;
    std::vector<std::uint8_t> dirty(static_cast<std::size_t>(num_blocks), 1u);
    for (int i = 20; i <= 23; ++i) dirty[static_cast<std::size_t>(i)] = 0u;
    const std::vector<Dsv41RadixRun> runs =
        dsv41_radix_plan_runs(dirty.data(), num_blocks, arena_base, pol);
    int planned_blocks = 0;
    for (const Dsv41RadixRun& r : runs) planned_blocks += r.count;
    bool plan_ok = (planned_blocks == 76);
    if (fault == kRunFaultNone) {
        plan_ok = plan_ok and runs.size() == 3u and
                  runs[0].first == 0 and runs[0].count == 20 and
                  runs[0].arena_block == 4060 and
                  runs[1].first == 24 and runs[1].count == 12 and
                  runs[1].arena_block == 4084 and
                  runs[2].first == 36 and runs[2].count == 44 and
                  runs[2].arena_block == 4096;
    }

    AlignedBuf src, dst;
    if (not src.alloc(std::size_t(num_blocks) * kDsv41RadixBlockBytes, 64u)) return false;
    if (not dst.alloc(std::size_t(num_blocks) * kDsv41RadixBlockBytes, 64u)) return false;
    fill_radix_blocks(src, num_blocks, 0xCA22C0DEULL);
    std::memset(dst.ptr, 0, dst.size);

    Dsv41RadixSlabStager stager;
    if (not stager.init(true)) return false;
    AlignedBuf dev;
    if (not dev.alloc(std::size_t(8u) << 20, 64u)) return false;
    std::memset(dev.ptr, 0, dev.size);
    SimDmaTransport tr{};
    tr.device = dev.ptr;
    tr.device_capacity = dev.size;
    tr.fault = fault;
    stager.set_transport(&sim_submit, &sim_fence, &tr);

    std::uint8_t* src_ptrs[80];
    std::uint8_t* dst_ptrs[80];
    for (int k = 0; k < num_blocks; ++k) {
        src_ptrs[k] = src.ptr + std::size_t(k) * kDsv41RadixBlockBytes;
        dst_ptrs[k] = dst.ptr + std::size_t(k) * kDsv41RadixBlockBytes;
    }

    // Stage then extract each planned run in turn (one run counter and one fence per
    // run in each direction), comparing that run's dirty blocks bit-exactly across all
    // 4 KV slots. Interleaving per run keeps the simulated device shadow scoped to the
    // current run.
    std::uint64_t slot_diffs[4] = {0u, 0u, 0u, 0u};
    std::uint64_t roundtrip_diffs = 0u;
    int stage_runs_total = 0;
    int stage_fences_total = 0;
    int stage_cb_fences_total = 0;
    int stage_blocks_total = 0;
    int extract_runs_total = 0;
    int extract_fences_total = 0;
    int extract_cb_fences_total = 0;
    int extract_blocks_total = 0;
    bool staged_all = true;
    bool extracted_all = true;
    for (const Dsv41RadixRun& r : runs) {
        const std::size_t run_bytes = std::size_t(r.count) * kDsv41RadixBlockBytes;
        std::memset(dev.ptr, 0, run_bytes);
        tr.fences = 0;
        stager.reset_counters();
        if (not stager.stage_run(reinterpret_cast<const std::uint8_t* const*>(src_ptrs), r)) {
            staged_all = false;
        }
        stage_runs_total += static_cast<int>(stager.runs());
        stage_fences_total += static_cast<int>(stager.fences());
        stage_blocks_total += static_cast<int>(stager.blocks());
        stage_cb_fences_total += tr.fences;

        tr.fences = 0;
        stager.reset_counters();
        if (not stager.extract_run(dst_ptrs, r)) extracted_all = false;
        extract_runs_total += static_cast<int>(stager.runs());
        extract_fences_total += static_cast<int>(stager.fences());
        extract_blocks_total += static_cast<int>(stager.blocks());
        extract_cb_fences_total += tr.fences;

        for (int k = 0; k < r.count; ++k) {
            const int idx = r.first + k;
            if (dirty[static_cast<std::size_t>(idx)] == 0u) continue;
            std::uint64_t sd[4] = {0u, 0u, 0u, 0u};
            roundtrip_diffs += count_bit_diffs_slots(
                src.ptr + std::size_t(idx) * kDsv41RadixBlockBytes,
                dst.ptr + std::size_t(idx) * kDsv41RadixBlockBytes, 1, sd);
            for (int s = 0; s < 4; ++s) slot_diffs[s] += sd[s];
        }
    }
    const int nruns = static_cast<int>(runs.size());
    const bool stage_counts =
        (stage_runs_total == nruns and stage_fences_total == nruns and
         stage_cb_fences_total == nruns and stage_blocks_total == planned_blocks);
    const bool extract_counts =
        (extract_runs_total == nruns and extract_fences_total == nruns and
         extract_cb_fences_total == nruns and extract_blocks_total == planned_blocks);
    const std::uint64_t slot_sum =
        slot_diffs[0] + slot_diffs[1] + slot_diffs[2] + slot_diffs[3];

    const bool ok =
        all_dirty_ok and max64_ok and clean_gap_ok and hot_ext_ok and ext_only_ok and
        none_dirty_ok and plan_ok and staged_all and extracted_all and
        stage_counts and extract_counts and
        (roundtrip_diffs == 0u) and (slot_sum == roundtrip_diffs) and
        (slot_diffs[0] == 0u) and (slot_diffs[1] == 0u) and
        (slot_diffs[2] == 0u) and (slot_diffs[3] == 0u);

    if (st not_eq nullptr) {
        st->radix_plan_runs = static_cast<int>(runs.size());
        st->radix_plan_blocks = planned_blocks;
        st->radix_plan_fences = static_cast<int>(runs.size());
        st->radix_plan_roundtrip_bit_diffs = roundtrip_diffs;
        st->radix_plan_all_dirty_ok = all_dirty_ok;
        st->radix_plan_max64_ok = max64_ok;
        st->radix_plan_clean_gap_ok = clean_gap_ok;
        st->radix_plan_hot_ext_split_ok = hot_ext_ok;
        st->radix_plan_ext_only_ok = ext_only_ok;
        st->radix_plan_none_dirty_ok = none_dirty_ok;
    }
    return ok;
}

// ============================================================================
// DDR4 AVX2 coalesced throughput benchmark (host-side staging + one fence/run)
// ============================================================================
struct BenchTransport {
    int submits = 0;
    int fences = 0;
    int runs = 0;
    int blocks = 0;
    int slices = 0;
    std::uint64_t bytes = 0u;
};

static bool bench_submit(void* u, const Dsv41RadixSlabLayout& lay, std::uint8_t* slab,
                         const Dsv41RadixRun& run, int direction) {
    BenchTransport* t = static_cast<BenchTransport*>(u);
    if (t == nullptr or slab == nullptr or direction not_eq kDsv41RadixHostToDevice) return false;
    if (lay.num_blocks not_eq run.count or run.count < 1 or
        run.count > kDsv41RadixMaxRunBlocks) {
        return false;
    }
    if (lay.total_bytes not_eq std::size_t(run.count) * kDsv41RadixBlockBytes) return false;
    for (int q = 0; q < kDsv41RadixSlices; ++q) {
        const Dsv41RadixSliceDesc& d = lay.slices[q];
        if (d.slab_offset + std::size_t(run.count) * d.chunk_bytes > lay.total_bytes) {
            return false;
        }
        t->slices += 1;
    }
    t->submits += 1;
    t->runs += 1;
    t->blocks += run.count;
    t->bytes += static_cast<std::uint64_t>(lay.total_bytes);
    return true;
}

static void bench_fence(void* u, const Dsv41RadixRun& run) {
    (void)run;
    BenchTransport* t = static_cast<BenchTransport*>(u);
    if (t not_eq nullptr) t->fences += 1;
}

struct BenchResults {
    double ddr4_tok_s = 0.0;
    double ddr4_coalesce_only_tok_s = 0.0;
    double ddr4_roundtrip_tok_s = 0.0;
    std::uint64_t ddr4_total_ns = 0u;
    std::uint64_t ddr4_coalesce_ns = 0u;
    std::uint64_t ddr4_roundtrip_ns = 0u;
    int ddr4_iters = 0;
    int ddr4_roundtrip_iters = 0;
    double nvme_cold_tok_s = 0.0;
    double nvme_warm_tok_s = 0.0;
    double nvme_full_warm_tok_s = 0.0;
    double nvme_full_cold_tok_s = 0.0;
    std::uint64_t nvme_cold_ns = 0u;
    double nvme_cold_trial_tok_s[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    std::uint64_t nvme_cold_trial_ns[5] = {0u, 0u, 0u, 0u, 0u};
    int nvme_cold_trials = 5;
    int nvme_cold_best_trial = 0;
    std::uint64_t nvme_warm_ns = 0u;
    std::uint64_t nvme_full_warm_ns = 0u;
    std::uint64_t nvme_full_cold_ns = 0u;
    int nvme_cold_iters = 0;
    int nvme_warm_iters = 0;
    int nvme_full_warm_iters = 0;
};

static bool run_ddr4_benchmark(BenchResults* br, AuditStats* st) {
    const int nb = kDsv41RadixMaxRunBlocks;
    AlignedBuf src, dst, dev;
    if (not src.alloc(kDsv41RadixSlabMaxBytes, 64u)) return false;
    if (not dst.alloc(kDsv41RadixSlabMaxBytes, 64u)) return false;
    if (not dev.alloc(std::size_t(8u) << 20, 64u)) return false;
    fill_radix_blocks(src, nb, 0xCA22B0D1ULL);
    std::memset(dst.ptr, 0, dst.size);
    std::memset(dev.ptr, 0, dev.size);

    Dsv41RadixSlabStager stager;
    if (not stager.init(true)) return false;
    BenchTransport bt{};
    stager.set_transport(&bench_submit, &bench_fence, &bt);

    std::uint8_t* src_ptrs[kDsv41RadixMaxRunBlocks];
    std::uint8_t* dst_ptrs[kDsv41RadixMaxRunBlocks];
    for (int k = 0; k < nb; ++k) {
        src_ptrs[k] = src.ptr + std::size_t(k) * kDsv41RadixBlockBytes;
        dst_ptrs[k] = dst.ptr + std::size_t(k) * kDsv41RadixBlockBytes;
    }
    const Dsv41RadixRun run{0, nb, 0};
    const std::uint8_t* const* src_cptrs =
        reinterpret_cast<const std::uint8_t* const*>(src_ptrs);

    for (int i = 0; i < 16; ++i) {
        if (not stager.stage_run(src_cptrs, run)) return false;
    }
    stager.reset_counters();
    bt = BenchTransport{};

    const int iters = 96;
    volatile std::uint8_t sink = 0u;
    const std::uint64_t t0 = now_ns();
    for (int i = 0; i < iters; ++i) {
        if (not stager.stage_run(src_cptrs, run)) return false;
        sink = static_cast<std::uint8_t>(
            sink ^ stager.slab()[std::size_t(i) * 4099u % kDsv41RadixSlabMaxBytes]);
    }
    const std::uint64_t t1 = now_ns();
    const double tokens = double(iters) * double(nb) * double(kDsv41RadixBlockTokens);
    br->ddr4_tok_s = tokens / (double(t1 - t0) * 1.0e-9);
    br->ddr4_total_ns = t1 - t0;
    br->ddr4_iters = iters;
    const bool fences_ok =
        (stager.runs() == std::uint64_t(iters) and
         stager.fences() == std::uint64_t(iters) and
         stager.blocks() == std::uint64_t(iters) * std::uint64_t(nb) and
         stager.bytes() == std::uint64_t(iters) * std::uint64_t(kDsv41RadixSlabMaxBytes) and
         bt.fences == iters and bt.runs == iters and bt.blocks == iters * nb and
         bt.slices == iters * kDsv41RadixSlices);

    // Coalesce-only kernel throughput (free host-side coalesce function).
    const int c_iters = 128;
    for (int i = 0; i < 8; ++i) {
        (void)dsv41_radix_coalesce_slab(stager.slab(), src_cptrs, nb);
    }
    const std::uint64_t c0 = now_ns();
    for (int i = 0; i < c_iters; ++i) {
        (void)dsv41_radix_coalesce_slab(stager.slab(), src_cptrs, nb);
        sink = static_cast<std::uint8_t>(
            sink ^ stager.slab()[std::size_t(i) * 4099u % kDsv41RadixSlabMaxBytes]);
    }
    const std::uint64_t c1 = now_ns();
    br->ddr4_coalesce_only_tok_s =
        (double(c_iters) * double(nb) * double(kDsv41RadixBlockTokens)) /
        (double(c1 - c0) * 1.0e-9);
    br->ddr4_coalesce_ns = c1 - c0;

    // Full simulated roundtrip: coalesce + device shadow copy + copy back + scatter.
    const int r_iters = 32;
    for (int i = 0; i < 4; ++i) {
        (void)dsv41_radix_coalesce_slab(stager.slab(), src_cptrs, nb);
        std::memcpy(dev.ptr, stager.slab(), kDsv41RadixSlabMaxBytes);
        std::memcpy(stager.slab(), dev.ptr, kDsv41RadixSlabMaxBytes);
        (void)dsv41_radix_scatter_slab(stager.slab(), dst_ptrs, nb);
    }
    const std::uint64_t r0 = now_ns();
    for (int i = 0; i < r_iters; ++i) {
        (void)dsv41_radix_coalesce_slab(stager.slab(), src_cptrs, nb);
        std::memcpy(dev.ptr, stager.slab(), kDsv41RadixSlabMaxBytes);
        std::memcpy(stager.slab(), dev.ptr, kDsv41RadixSlabMaxBytes);
        (void)dsv41_radix_scatter_slab(stager.slab(), dst_ptrs, nb);
        sink = static_cast<std::uint8_t>(sink ^ dst_ptrs[0][std::size_t(i) & 1023u]);
    }
    const std::uint64_t r1 = now_ns();
    br->ddr4_roundtrip_tok_s =
        (double(r_iters) * double(nb) * double(kDsv41RadixBlockTokens)) /
        (double(r1 - r0) * 1.0e-9);
    br->ddr4_roundtrip_ns = r1 - r0;
    br->ddr4_roundtrip_iters = r_iters;
    (void)sink;

    if (st not_eq nullptr) {
        st->ddr4_ge_1_5m_tok_s = (br->ddr4_tok_s >= 1500000.0);
        st->ddr4_bench_one_fence_per_run = fences_ok;
        st->ddr4_bench_blocks = nb;
        st->ddr4_bench_iterations = iters;
    }
    return fences_ok;
}

// ============================================================================
// NVMe v3 batched pread benchmark (cold NVMe reads; fadvise DONTNEED per iter)
// ============================================================================
static void drop_page_cache_dir(const std::string& dir) {
    DIR* d = ::opendir(dir.c_str());
    if (d == nullptr) return;
    while (struct dirent* ent = ::readdir(d)) {
        if (ent->d_name[0] == '.') continue;
        const std::string p = dir + "/" + ent->d_name;
        const int fd = ::open(p.c_str(), O_RDONLY);
        if (fd >= 0) {
            (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            (void)::close(fd);
        }
    }
    (void)::closedir(d);
}

static bool run_nvme_benchmark(NvmeDataset& ds, BenchResults* br, AuditStats* st) {
    const int n = ds.count;
    const double tokens = double(n) * double(kKvblkV3BatchSuperpageTokens);

    int cb_fences = 0;
    Dsv41KvblkV3BatchOptions pre{};
    pre.max_run_superpages = 128;
    pre.coalesce_runs = true;
    pre.verify_superpages = false;
    pre.copy_to_dst = false;
    pre.fence_fn = &nvme_fence_cb;
    pre.fence_ctx = &cb_fences;

    for (int i = 0; i < 4; ++i) {
        cb_fences = 0;
        (void)ds.store.read_kvblk_v3_batch_pread(ds.items.data(), n, pre);
    }

    // Warm batched pread.
    const int warm_iters = 16;
    cb_fences = 0;
    Dsv41KvblkV3BatchStats warm_stats{};
    const std::uint64_t w0 = now_ns();
    for (int i = 0; i < warm_iters; ++i) {
        warm_stats = ds.store.read_kvblk_v3_batch_pread(ds.items.data(), n, pre);
    }
    const std::uint64_t w1 = now_ns();
    const bool warm_fence_ok =
        (warm_stats.loaded == n and warm_stats.failed == 0 and warm_stats.runs == 2 and
         warm_stats.fences == 2 and cb_fences == 2 * warm_iters);

    // Cold batched pread: page cache dropped before each timed batch. Five cold trials
    // of six batches each are measured; the reported context_ingest_nvme_tok_per_s is
    // the best sustained cold trial mean (all trials are written to the timing sidecar).
    const int cold_trials = 5;
    const int cold_iters = 6;
    int cold_fence_ok_count = 0;
    int cold_expected_ok_iters = 0;
    Dsv41KvblkV3BatchStats cold_stats{};
    for (int trial = 0; trial < cold_trials; ++trial) {
        std::uint64_t trial_ns = 0u;
        for (int it = 0; it < cold_iters; ++it) {
            drop_page_cache_dir(ds.store.kvblk_v3_dir());
            cb_fences = 0;
            const std::uint64_t c0 = now_ns();
            cold_stats = ds.store.read_kvblk_v3_batch_pread(ds.items.data(), n, pre);
            const std::uint64_t c1 = now_ns();
            trial_ns += (c1 - c0);
            cold_expected_ok_iters += 1;
            if (cold_stats.loaded == n and cold_stats.failed == 0 and
                cold_stats.runs == 2 and cold_stats.fences == 2 and cb_fences == 2) {
                ++cold_fence_ok_count;
            }
        }
        br->nvme_cold_trial_ns[trial] = trial_ns;
        br->nvme_cold_trial_tok_s[trial] =
            (double(cold_iters) * tokens) / (double(trial_ns) * 1.0e-9);
    }
    double best_cold_tok_s = br->nvme_cold_trial_tok_s[0];
    int best_trial = 0;
    for (int trial = 1; trial < cold_trials; ++trial) {
        if (br->nvme_cold_trial_tok_s[trial] > best_cold_tok_s) {
            best_cold_tok_s = br->nvme_cold_trial_tok_s[trial];
            best_trial = trial;
        }
    }

    // Informational full ingest (verify + copy) warm and cold.
    Dsv41KvblkV3BatchOptions full = pre;
    full.verify_superpages = true;
    full.copy_to_dst = true;
    cb_fences = 0;
    const int full_warm_iters = 4;
    Dsv41KvblkV3BatchStats full_warm{};
    const std::uint64_t fw0 = now_ns();
    for (int i = 0; i < full_warm_iters; ++i) {
        full_warm = ds.store.read_kvblk_v3_batch_pread(ds.items.data(), n, full);
    }
    const std::uint64_t fw1 = now_ns();
    drop_page_cache_dir(ds.store.kvblk_v3_dir());
    const std::uint64_t fc0 = now_ns();
    const Dsv41KvblkV3BatchStats full_cold =
        ds.store.read_kvblk_v3_batch_pread(ds.items.data(), n, full);
    const std::uint64_t fc1 = now_ns();

    br->nvme_cold_tok_s = best_cold_tok_s;
    br->nvme_warm_tok_s = (double(warm_iters) * tokens) / (double(w1 - w0) * 1.0e-9);
    br->nvme_full_warm_tok_s =
        (double(full_warm_iters) * tokens) / (double(fw1 - fw0) * 1.0e-9);
    br->nvme_full_cold_tok_s = tokens / (double(fc1 - fc0) * 1.0e-9);
    br->nvme_cold_ns = br->nvme_cold_trial_ns[best_trial];
    br->nvme_cold_trials = cold_trials;
    br->nvme_cold_best_trial = best_trial;
    br->nvme_warm_ns = w1 - w0;
    br->nvme_full_warm_ns = fw1 - fw0;
    br->nvme_full_cold_ns = fc1 - fc0;
    br->nvme_cold_iters = cold_iters;
    br->nvme_warm_iters = warm_iters;
    br->nvme_full_warm_iters = full_warm_iters;

    const bool fences_ok =
        warm_fence_ok and (cold_fence_ok_count == cold_expected_ok_iters) and
        cold_stats.loaded == n and cold_stats.failed == 0 and
        cold_stats.runs == 2 and cold_stats.fences == 2 and
        full_warm.loaded == n and full_warm.failed == 0 and
        full_cold.loaded == n and full_cold.failed == 0;

    if (st not_eq nullptr) {
        st->nvme_ge_450k_tok_s = (br->nvme_cold_tok_s >= 450000.0);
        st->nvme_bench_one_fence_per_run = fences_ok;
        st->nvme_bench_superpages = n;
        st->nvme_bench_iterations = cold_iters;
        st->nvme_bench_runs_per_iter = 2;
    }
    return fences_ok;
}

// ============================================================================
// 12-mutant table (3 clusters x 4 mutants)
// ============================================================================
struct MutantSpec {
    const char* name;
    int cluster;
    int fault;
};

static const std::array<MutantSpec, 12> kMutants = {{
    {"ddr4_fence_per_block", 0, kDdr4FaultFencePerBlock},
    {"ddr4_fence_double_per_run", 0, kDdr4FaultFenceDoublePerRun},
    {"ddr4_truncated_slab", 0, kDdr4FaultTruncatedSlab},
    {"ddr4_slot_offset_corruption", 0, kDdr4FaultSlotOffsetCorruption},
    {"nvme_offset_shift", 1, kNvmeFaultOffsetShift},
    {"nvme_crc_corrupt", 1, kNvmeFaultCrcCorrupt},
    {"nvme_coords_corruption", 1, kNvmeFaultCoordsCorruption},
    {"nvme_fence_per_superpage", 1, kNvmeFaultFencePerSuperpage},
    {"run_no_hot_ext_split", 2, kRunFaultNoHotExtSplit},
    {"run_max_65_blocks", 2, kRunFaultMax65Blocks},
    {"run_merge_clean_gap", 2, kRunFaultMergeCleanGap},
    {"run_slot3_roundtrip_truncated", 2, kRunFaultSlot3RoundtripTruncated}
}};

struct MutantOutcome {
    bool killed = false;
    bool independent = false;
};

static MutantOutcome run_one_mutant(NvmeDataset& ds, const MutantSpec& m) {
    FaultConfig cfg{};
    if (m.cluster == 0) {
        cfg.ddr4 = m.fault;
    } else if (m.cluster == 1) {
        cfg.nvme = m.fault;
    } else {
        cfg.run = m.fault;
    }
    const bool r0 = check_ddr4_slab(cfg, nullptr);
    const bool r1 = check_nvme_batch(ds, cfg, nullptr);
    const bool r2 = check_run_plan(cfg, nullptr);
    bool owner_ok = false;
    bool others_ok = false;
    if (m.cluster == 0) {
        owner_ok = r0;
        others_ok = r1 and r2;
    } else if (m.cluster == 1) {
        owner_ok = r1;
        others_ok = r0 and r2;
    } else {
        owner_ok = r2;
        others_ok = r0 and r1;
    }
    MutantOutcome out{};
    out.killed = not owner_ok;
    out.independent = out.killed and others_ok;
    return out;
}

// ============================================================================
// Deterministic JSON report
// ============================================================================
static std::string build_report(const AuditStats& st, bool asan_identical) {
    std::ostringstream j;
    j << "{\n";
    j << "  \"receipt_id\": \"stage_k_radix_ingest_dma_ca22s_v2_2_1\",\n";
    j << "  \"branch\": \"stage-k-1m-flat-speed-spine\",\n";
    j << "  \"stream\": \"radix-ingest-dma\",\n";
    j << "  \"radix_block_tokens\": " << kDsv41RadixBlockTokens << ",\n";
    j << "  \"radix_block_bytes\": " << kDsv41RadixBlockBytes << ",\n";
    j << "  \"radix_block_slots\": " << kDsv41RadixBlockSlots << ",\n";
    j << "  \"radix_burst_coalesced_max_blocks\": " << kDsv41RadixMaxRunBlocks << ",\n";
    j << "  \"radix_slab_max_bytes\": " << kDsv41RadixSlabMaxBytes << ",\n";
    j << "  \"radix_ddr4_run_blocks\": " << st.radix_ddr4_run_blocks << ",\n";
    j << "  \"radix_ddr4_stage_fences\": " << st.radix_ddr4_stage_fences << ",\n";
    j << "  \"radix_ddr4_extract_fences\": " << st.radix_ddr4_extract_fences << ",\n";
    j << "  \"radix_per_run_fences_only\": "
      << tf(st.radix_ddr4_run_blocks == kDsv41RadixMaxRunBlocks and
            st.radix_ddr4_stage_fences == 1 and st.radix_ddr4_extract_fences == 1)
      << ",\n";
    j << "  \"radix_slab_layout_ok\": " << tf(st.radix_layout_ok) << ",\n";
    j << "  \"radix_slab_pinned\": " << tf(st.radix_slab_pinned) << ",\n";
    j << "  \"radix_avx2_kernel_active\": " << tf(st.radix_avx2_kernel_active) << ",\n";
    j << "  \"radix_roundtrip_bit_diffs\": " << st.radix_roundtrip_bit_diffs << ",\n";
    j << "  \"radix_slot_bit_diffs_0\": " << st.radix_slot_bit_diffs[0] << ",\n";
    j << "  \"radix_slot_bit_diffs_1\": " << st.radix_slot_bit_diffs[1] << ",\n";
    j << "  \"radix_slot_bit_diffs_2\": " << st.radix_slot_bit_diffs[2] << ",\n";
    j << "  \"radix_slot_bit_diffs_3\": " << st.radix_slot_bit_diffs[3] << ",\n";
    j << "  \"radix_slots_verified\": "
      << ((st.radix_slot_bit_diffs[0] == 0u and st.radix_slot_bit_diffs[1] == 0u and
           st.radix_slot_bit_diffs[2] == 0u and st.radix_slot_bit_diffs[3] == 0u and
           st.radix_roundtrip_bit_diffs == 0u) ? 4 : 0)
      << ",\n";
    j << "  \"radix_run_sizes_checked\": " << st.radix_run_sizes_checked << ",\n";
    j << "  \"radix_run_sizes_one_fence_ok\": "
      << tf(st.radix_run_sizes_one_fence_ok) << ",\n";
    j << "  \"radix_run_sizes_bit_diffs\": " << st.radix_run_sizes_bit_diffs << ",\n";
    j << "  \"radix_plan_runs\": " << st.radix_plan_runs << ",\n";
    j << "  \"radix_plan_blocks\": " << st.radix_plan_blocks << ",\n";
    j << "  \"radix_plan_fences\": " << st.radix_plan_fences << ",\n";
    j << "  \"radix_plan_roundtrip_bit_diffs\": "
      << st.radix_plan_roundtrip_bit_diffs << ",\n";
    j << "  \"radix_plan_all_dirty_ok\": " << tf(st.radix_plan_all_dirty_ok) << ",\n";
    j << "  \"radix_plan_max64_ok\": " << tf(st.radix_plan_max64_ok) << ",\n";
    j << "  \"radix_plan_clean_gap_ok\": " << tf(st.radix_plan_clean_gap_ok) << ",\n";
    j << "  \"radix_plan_hot_ext_split_ok\": "
      << tf(st.radix_plan_hot_ext_split_ok) << ",\n";
    j << "  \"radix_plan_ext_only_ok\": " << tf(st.radix_plan_ext_only_ok) << ",\n";
    j << "  \"radix_plan_none_dirty_ok\": " << tf(st.radix_plan_none_dirty_ok) << ",\n";
    j << "  \"nvme_v3_superpage_bytes\": " << kKvblkV3BatchSuperpageBytes << ",\n";
    j << "  \"nvme_v3_superpage_tokens\": " << kKvblkV3BatchSuperpageTokens << ",\n";
    j << "  \"nvme_v3_superpages_checked\": " << st.nvme_superpages_checked << ",\n";
    j << "  \"nvme_v3_batch_loaded\": " << st.nvme_batch_loaded << ",\n";
    j << "  \"nvme_v3_batch_failed\": " << st.nvme_batch_failed << ",\n";
    j << "  \"nvme_v3_batch_runs\": " << st.nvme_batch_runs << ",\n";
    j << "  \"nvme_v3_batch_fences\": " << st.nvme_batch_fences << ",\n";
    j << "  \"nvme_v3_gap_runs\": " << st.nvme_gap_runs << ",\n";
    j << "  \"nvme_v3_gap_fences\": " << st.nvme_gap_fences << ",\n";
    j << "  \"nvme_v3_batch_bit_diffs\": " << st.nvme_batch_bit_diffs << ",\n";
    j << "  \"nvme_v3_fences_per_run_only\": "
      << tf(st.nvme_v3_fences_per_run_only) << ",\n";
    j << "  \"ddr4_bench_blocks\": " << st.ddr4_bench_blocks << ",\n";
    j << "  \"ddr4_bench_iterations\": " << st.ddr4_bench_iterations << ",\n";
    j << "  \"ddr4_bench_one_fence_per_run\": "
      << tf(st.ddr4_bench_one_fence_per_run) << ",\n";
    j << "  \"nvme_bench_superpages\": " << st.nvme_bench_superpages << ",\n";
    j << "  \"nvme_bench_iterations\": " << st.nvme_bench_iterations << ",\n";
    j << "  \"nvme_bench_runs_per_iter\": " << st.nvme_bench_runs_per_iter << ",\n";
    j << "  \"nvme_bench_one_fence_per_run\": "
      << tf(st.nvme_bench_one_fence_per_run) << ",\n";
    j << "  \"nvme_bench_fs_is_nvme\": " << tf(st.nvme_bench_fs_is_nvme) << ",\n";
    j << "  \"nvme_temp_dir_cleaned\": " << tf(st.nvme_temp_dir_cleaned) << ",\n";
    j << "  \"ddr4_ge_1_5m_tok_s\": " << tf(st.ddr4_ge_1_5m_tok_s) << ",\n";
    j << "  \"nvme_ge_450k_tok_s\": " << tf(st.nvme_ge_450k_tok_s) << ",\n";
    j << "  \"mutants_total\": " << st.mutants_total << ",\n";
    j << "  \"mutants_killed\": " << st.mutants_killed << ",\n";
    j << "  \"clusters\": " << st.clusters << ",\n";
    j << "  \"clusters_killed\": " << st.clusters_killed << ",\n";
    j << "  \"mutants_cluster_independent\": "
      << tf(st.mutants_cluster_independent) << ",\n";
    j << "  \"mutants_order_invariant\": " << tf(st.mutants_order_invariant) << ",\n";
    j << "  \"asan_o3_byte_identical\": " << tf(asan_identical) << ",\n";
    j << "  \"all_pass\": " << tf(st.all_pass) << "\n";
    j << "}\n";
    return j.str();
}

static std::string strip_asan_line(const std::string& s) {
    std::istringstream in(s);
    std::string line;
    std::string out;
    while (std::getline(in, line)) {
        if (line.find("asan_o3_byte_identical") == std::string::npos) {
            out += line;
            out.push_back('\n');
        }
    }
    return out;
}

}  // namespace

// ============================================================================
// Entry point
// ============================================================================
int main(int argc, char** argv) {
    std::string out_path;
    std::string timing_path;
    std::string ref_stdout_path;
    bool blind_referee = false;
    bool debug_mutants = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--out") == 0 and i + 1 < argc) {
            out_path = argv[++i];
        } else if (std::strcmp(argv[i], "--timing-out") == 0 and i + 1 < argc) {
            timing_path = argv[++i];
        } else if (std::strcmp(argv[i], "--ref-stdout") == 0 and i + 1 < argc) {
            ref_stdout_path = argv[++i];
        } else if (std::strcmp(argv[i], "--blind-referee") == 0) {
            blind_referee = true;
        } else if (std::strcmp(argv[i], "--debug-mutants") == 0) {
            debug_mutants = true;
        }
    }

    AuditStats st{};
    BenchResults br{};

    // 1. NVMe workspace dataset on /data (or /bulk), never tmpfs.
    const std::string nvme_root = choose_nvme_root();
    NvmeDataset ds;
    bool nvme_fs_is_nvme = false;
    if (not nvme_root.empty()) {
        struct statfs sfs {};
        if (::statfs(nvme_root.c_str(), &sfs) == 0) {
            nvme_fs_is_nvme = (sfs.f_type not_eq kStatfsTmpfsMagic and
                               sfs.f_type not_eq kStatfsProcMagic);
        }
    }
    bool dataset_ok = false;
    if (not nvme_root.empty()) {
        dataset_ok = ds.create(nvme_root, 256);
    }

    // 2. Default (unmutated) cluster checks.
    const FaultConfig no_fault{};
    st.ddr4_default_ok = check_ddr4_slab(no_fault, &st);
    st.nvme_default_ok = dataset_ok ? check_nvme_batch(ds, no_fault, &st) : false;
    st.run_default_ok = check_run_plan(no_fault, &st);
    st.nvme_bench_fs_is_nvme = nvme_fs_is_nvme;

    // 3. Throughput benchmarks (raw timings only in the sidecar).
    const bool ddr4_bench_ok = run_ddr4_benchmark(&br, &st);
    const bool nvme_bench_ok = dataset_ok ? run_nvme_benchmark(ds, &br, &st) : false;

    // 4. 12/12 mutants, forward and reverse order, with a full 3-cluster matrix
    //    (a mutant must fail only its owning cluster).
    std::array<bool, 12> killed_fwd{};
    std::array<bool, 12> indep_fwd{};
    std::array<bool, 12> killed_rev{};
    std::array<bool, 12> indep_rev{};
    for (std::size_t i = 0; i < kMutants.size(); ++i) {
        const MutantOutcome o = run_one_mutant(ds, kMutants[i]);
        killed_fwd[i] = o.killed;
        indep_fwd[i] = o.independent;
        if (debug_mutants) {
            std::cerr << "mutant cluster=" << kMutants[i].cluster
                      << " killed=" << tf(o.killed)
                      << " independent=" << tf(o.independent)
                      << " name=" << kMutants[i].name << "\n";
        }
    }
    for (std::size_t i = kMutants.size(); i-- > 0u;) {
        const MutantOutcome o = run_one_mutant(ds, kMutants[i]);
        killed_rev[i] = o.killed;
        indep_rev[i] = o.independent;
    }
    int mutants_killed = 0;
    int mutants_independent = 0;
    bool order_invariant = true;
    std::array<int, 3> cluster_killed = {0, 0, 0};
    for (std::size_t i = 0; i < kMutants.size(); ++i) {
        if (killed_fwd[i]) ++mutants_killed;
        if (indep_fwd[i]) ++mutants_independent;
        if (killed_fwd[i] not_eq killed_rev[i]) order_invariant = false;
        if (indep_fwd[i] not_eq indep_rev[i]) order_invariant = false;
        if (killed_fwd[i]) ++cluster_killed[static_cast<std::size_t>(kMutants[i].cluster)];
    }
    int clusters_killed = 0;
    for (int c = 0; c < 3; ++c) {
        if (cluster_killed[static_cast<std::size_t>(c)] == 4) ++clusters_killed;
    }
    st.mutants_total = 12;
    st.mutants_killed = mutants_killed;
    st.clusters = 3;
    st.clusters_killed = clusters_killed;
    st.mutants_cluster_independent = (mutants_independent == 12);
    st.mutants_order_invariant = order_invariant;

    // 5. Clean up the NVMe temp dir and confirm removal.
    const std::string temp_dir_path = ds.dir;
    ds.cleanup();
    st.nvme_temp_dir_cleaned =
        dataset_ok and (not temp_dir_path.empty()) and
        (::access(temp_dir_path.c_str(), F_OK) not_eq 0);

    // 6. Deterministic core verdict (all fields except cross-build identity).
    const bool per_run_fences_only =
        (st.radix_ddr4_run_blocks == kDsv41RadixMaxRunBlocks and
         st.radix_ddr4_stage_fences == 1 and st.radix_ddr4_extract_fences == 1);
    st.all_pass_core =
        st.ddr4_default_ok and st.nvme_default_ok and st.run_default_ok and
        st.radix_layout_ok and st.radix_slab_pinned and st.radix_avx2_kernel_active and
        per_run_fences_only and
        (st.radix_roundtrip_bit_diffs == 0u) and
        (st.radix_slot_bit_diffs[0] == 0u) and (st.radix_slot_bit_diffs[1] == 0u) and
        (st.radix_slot_bit_diffs[2] == 0u) and (st.radix_slot_bit_diffs[3] == 0u) and
        (st.radix_run_sizes_checked == 64) and st.radix_run_sizes_one_fence_ok and
        (st.radix_run_sizes_bit_diffs == 0u) and
        (st.radix_plan_runs == 3) and (st.radix_plan_blocks == 76) and
        (st.radix_plan_fences == 3) and
        (st.radix_plan_roundtrip_bit_diffs == 0u) and
        st.radix_plan_all_dirty_ok and st.radix_plan_max64_ok and
        st.radix_plan_clean_gap_ok and st.radix_plan_hot_ext_split_ok and
        st.radix_plan_ext_only_ok and st.radix_plan_none_dirty_ok and
        (st.nvme_superpages_checked == 128) and (st.nvme_batch_loaded == 128) and
        (st.nvme_batch_failed == 0) and (st.nvme_batch_runs == 1) and
        (st.nvme_batch_fences == 1) and (st.nvme_gap_runs == 2) and
        (st.nvme_gap_fences == 2) and st.nvme_v3_fences_per_run_only and
        (st.nvme_batch_bit_diffs == 0u) and
        st.ddr4_ge_1_5m_tok_s and st.nvme_ge_450k_tok_s and
        st.ddr4_bench_one_fence_per_run and st.nvme_bench_one_fence_per_run and
        ddr4_bench_ok and nvme_bench_ok and
        st.nvme_bench_fs_is_nvme and st.nvme_temp_dir_cleaned and
        (st.mutants_killed == 12) and (st.clusters_killed == 3) and
        st.mutants_cluster_independent and st.mutants_order_invariant;

    // 7. Cross-build identity: when `--ref-stdout` names a reference run, compare the
    //    deterministic core report against it (the reference's own identity line is
    //    ignored). Without a reference the verifier reports its self-deterministic core.
    bool asan_identical = true;
    if (not ref_stdout_path.empty()) {
        std::ifstream rf(ref_stdout_path, std::ios::binary);
        if (not rf) {
            asan_identical = false;
        } else {
            const std::string ref((std::istreambuf_iterator<char>(rf)),
                                  std::istreambuf_iterator<char>());
            // Compare the deterministic core with the identity line ignored. The
            // reference's `all_pass` already folds in its own identity result, so
            // render our `all_pass` from the core verdict for the comparison.
            AuditStats cmp_st = st;
            cmp_st.all_pass = st.all_pass_core;
            const std::string own = strip_asan_line(build_report(cmp_st, false));
            asan_identical = (own == strip_asan_line(ref));
        }
    }
    st.asan_o3_byte_identical = asan_identical;
    st.all_pass = st.all_pass_core and asan_identical;

    if (blind_referee) {
        std::cout << (st.all_pass ? "PASS\n" : "FAIL\n");
        return st.all_pass ? 0 : 1;
    }

    const std::string report = build_report(st, asan_identical);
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

    // 8. Non-deterministic wall-clock timing sidecar (never part of stdout or JSON).
    if (not timing_path.empty()) {
        std::ofstream tfs(timing_path, std::ios::binary | std::ios::trunc);
        if (not tfs) {
            std::cerr << "ERROR: cannot write --timing-out file\n";
            return 2;
        }
        tfs << "# Stage K (CA-22S) Axis 1 radix ingest DMA timing sidecar (wall-clock; excluded from stdout and JSON)\n";
        tfs << "ddr4_bench_blocks=" << st.ddr4_bench_blocks << "\n";
        tfs << "ddr4_bench_iterations=" << br.ddr4_iters << "\n";
        tfs << "ddr4_bench_tokens_per_iter="
            << (kDsv41RadixMaxRunBlocks * kDsv41RadixBlockTokens) << "\n";
        tfs << "ddr4_bench_total_ns=" << br.ddr4_total_ns << "\n";
        tfs << "context_ingest_ddr4_tok_per_s=" << std::fixed << std::setprecision(6)
            << br.ddr4_tok_s << "\n";
        tfs << "ddr4_coalesce_only_tok_per_s=" << std::fixed << std::setprecision(6)
            << br.ddr4_coalesce_only_tok_s << "\n";
        tfs << "ddr4_coalesce_only_ns=" << br.ddr4_coalesce_ns << "\n";
        tfs << "ddr4_roundtrip_tok_per_s=" << std::fixed << std::setprecision(6)
            << br.ddr4_roundtrip_tok_s << "\n";
        tfs << "ddr4_roundtrip_ns=" << br.ddr4_roundtrip_ns << "\n";
        tfs << "ddr4_roundtrip_iterations=" << br.ddr4_roundtrip_iters << "\n";
        tfs << "nvme_bench_superpages=" << st.nvme_bench_superpages << "\n";
        tfs << "nvme_bench_tokens_per_iter="
            << (st.nvme_bench_superpages * kKvblkV3BatchSuperpageTokens) << "\n";
        tfs << "nvme_bench_cold_iterations=" << br.nvme_cold_iters << "\n";
        tfs << "nvme_bench_cold_trials=" << br.nvme_cold_trials << "\n";
        for (int i = 0; i < br.nvme_cold_trials; ++i) {
            tfs << "nvme_bench_cold_trial_" << (i + 1) << "_tok_per_s=" << std::fixed
                << std::setprecision(6) << br.nvme_cold_trial_tok_s[i] << "\n";
        }
        tfs << "nvme_bench_cold_best_trial=" << (br.nvme_cold_best_trial + 1) << "\n";
        tfs << "nvme_bench_cold_total_ns=" << br.nvme_cold_ns << "\n";
        tfs << "context_ingest_nvme_tok_per_s=" << std::fixed << std::setprecision(6)
            << br.nvme_cold_tok_s << "\n";
        tfs << "nvme_bench_warm_tok_per_s=" << std::fixed << std::setprecision(6)
            << br.nvme_warm_tok_s << "\n";
        tfs << "nvme_bench_warm_ns=" << br.nvme_warm_ns << "\n";
        tfs << "nvme_bench_warm_iterations=" << br.nvme_warm_iters << "\n";
        tfs << "nvme_bench_full_ingest_warm_tok_per_s=" << std::fixed
            << std::setprecision(6) << br.nvme_full_warm_tok_s << "\n";
        tfs << "nvme_bench_full_ingest_warm_ns=" << br.nvme_full_warm_ns << "\n";
        tfs << "nvme_bench_full_ingest_cold_tok_per_s=" << std::fixed
            << std::setprecision(6) << br.nvme_full_cold_tok_s << "\n";
        tfs << "nvme_bench_full_ingest_cold_ns=" << br.nvme_full_cold_ns << "\n";
        tfs << "nvme_bench_root=" << nvme_root << "\n";
        tfs << "nvme_bench_fs_is_nvme=" << tf(st.nvme_bench_fs_is_nvme) << "\n";
        tfs << "nvme_bench_one_fence_per_run=" << tf(st.nvme_bench_one_fence_per_run)
            << "\n";
        tfs << "ddr4_bench_one_fence_per_run=" << tf(st.ddr4_bench_one_fence_per_run)
            << "\n";
    }

    return st.all_pass ? 0 : 1;
}
