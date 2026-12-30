// SPDX-License-Identifier: Apache-2.0
#pragma once
// Persistent Lock-Free 26-Core Pinned EPYC 7542 AVX2+FMA+F16C DDR4 AnonHugePages Tier-3 Engine
// for DeepSeek-V4.1-Flash-1214 (100% Uniform WHT128-HLUT4, 4.125 bpw, H=5120, I=2304, SwiGLU10).
// Holds the coldest 4,720 / 15,744 tail experts (118/layer x 40 layers = 80.21 GiB) inside
// 2 MiB AnonHugePages (MAP_PRIVATE | MAP_ANONYMOUS + MADV_HUGEPAGE) and executes concurrently
// behind 5x MI50 + 3x Blackhole P150A across pinned cores {2..23, 28..31} (keeping CCD 6 cores
// 24..27 dedicated to Blackhole P150A /dev/shm IPC). Zero heap allocation in the hot path.

// Stage K (CA-22S) Axis 1 note: this header also carries the self-contained, host-only
// coalesced contiguous-run radix slab staging / DMA API (below). The legacy cold-expert
// engine follows and is byte-for-byte unchanged; a translation unit may define
// `DSV41_DDR4_AVX2_RADIX_ONLY` before including this header to compile only the radix
// slab API (used by the standalone pure-C++17 Stage K verifier, which must not pull in
// the OpenMP-enabled expert pack headers).

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace dsv41 {

// ============================================================================
// Stage K (CA-22S) Axis 1: Coalesced Contiguous-Run Radix Slab Staging / DMA
// ============================================================================
// A 128-token radix block is 113,920 B = 320 slots x 356 B across 4 KV slots
// (slots 0..2: 64 slots; slot 3: 128 slots). Within each slot the four fields
// are field-major: comp_kv_fp4 (256 B/slot), comp_kv_e4m3 (32 B/slot),
// index_k_fp4 (64 B/slot), index_k_ue8m0 (4 B/slot).
//
// A contiguous run of 1..64 blocks (<= 8,192 tokens, <= 7,290,880 B) is
// coalesced into a pinned AVX2 slab in 16 contiguous field slices
// (4 slots x 4 fields), so one asynchronous SDMA batch per run is followed by
// exactly ONE completion fence per run (never one fence per block).

static constexpr int    kDsv41RadixBlockTokens    = 128;
static constexpr int    kDsv41RadixBlockSlots     = 4;
static constexpr size_t kDsv41RadixBlockBytes     = 113920u;
static constexpr int    kDsv41RadixMaxRunBlocks   = 64;
static constexpr size_t kDsv41RadixSlabMaxBytes   =
    size_t(kDsv41RadixMaxRunBlocks) * kDsv41RadixBlockBytes;  // 7,290,880 B = 8,192 tokens
static constexpr int    kDsv41RadixArenaHotBlocks = 4096;     // hot/ext arena split (262144/64, 524288/128)
static constexpr int    kDsv41RadixSlices         = 16;       // 4 KV slots x 4 fields
static constexpr int    kDsv41RadixHostToDevice   = 0;
static constexpr int    kDsv41RadixDeviceToHost   = 1;

static_assert(kDsv41RadixBlockBytes == 113920u, "radix block must be 113,920 B");
static_assert(kDsv41RadixSlabMaxBytes == 7290880u, "64-block radix slab must be 7,290,880 B");

struct Dsv41RadixSliceDesc {
    size_t slab_offset = 0u;   // byte offset of this slice inside the coalesced slab
    size_t block_offset = 0u;  // byte offset of this field inside one 113,920 B block
    size_t chunk_bytes = 0u;   // bytes per block for this field (n_slots * field_bytes)
    size_t field_bytes = 0u;   // bytes per slot for this field
    int    slot = 0;           // KV slot 0..3
    int    field = 0;          // 0=comp_kv_fp4, 1=comp_kv_e4m3, 2=index_k_fp4, 3=index_k_ue8m0
};

struct Dsv41RadixSlabLayout {
    int num_blocks = 0;
    size_t total_bytes = 0u;
    Dsv41RadixSliceDesc slices[kDsv41RadixSlices]{};
};

// 16-slice coalesced slab layout for a run of `num_blocks` blocks (clamped to 0..64).
// total_bytes == num_blocks * 113,920 and the slices cover every byte of every block
// exactly once, in the same field order the runtime uses for per-block staging.
inline Dsv41RadixSlabLayout dsv41_radix_slab_layout(int num_blocks) noexcept {
    Dsv41RadixSlabLayout lay{};
    if (num_blocks < 0) num_blocks = 0;
    if (num_blocks > kDsv41RadixMaxRunBlocks) num_blocks = kDsv41RadixMaxRunBlocks;
    lay.num_blocks = num_blocks;
    static constexpr size_t kFieldBytes[4] = {256u, 32u, 64u, 4u};
    size_t slab_off = 0u;
    size_t blk_off = 0u;
    int q = 0;
    for (int s = 0; s < kDsv41RadixBlockSlots; ++s) {
        const size_t n_slots = (s < 3) ? 64u : 128u;
        for (int f = 0; f < 4; ++f) {
            const size_t chunk = n_slots * kFieldBytes[f];
            lay.slices[q].slab_offset = slab_off;
            lay.slices[q].block_offset = blk_off;
            lay.slices[q].chunk_bytes = chunk;
            lay.slices[q].field_bytes = kFieldBytes[f];
            lay.slices[q].slot = s;
            lay.slices[q].field = f;
            slab_off += size_t(num_blocks) * chunk;
            blk_off += chunk;
            ++q;
        }
    }
    lay.total_bytes = slab_off;  // == num_blocks * 113,920
    return lay;
}

namespace detail_radix_slab {

inline void copy_bytes_scalar(uint8_t* dst, const uint8_t* src, size_t len) noexcept {
    size_t i = 0u;
    for (; i + 8u <= len; i += 8u) {
        uint64_t v = 0u;
        std::memcpy(&v, src + i, 8u);
        std::memcpy(dst + i, &v, 8u);
    }
    for (; i < len; ++i) dst[i] = src[i];
}

#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
// Runtime-dispatched AVX2 copy kernel (32 B loads/stores, 128 B unrolled). Marked with a
// target attribute so the standalone verifier can be built with plain -O3 (no -mavx2).
__attribute__((target("avx2")))
inline void copy_bytes_avx2(uint8_t* dst, const uint8_t* src, size_t len) noexcept {
    size_t i = 0u;
    for (; i + 128u <= len; i += 128u) {
        const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
        const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64u));
        const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96u));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), a1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 64u), a2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 96u), a3);
    }
    for (; i + 32u <= len; i += 32u) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), v);
    }
    for (; i < len; ++i) dst[i] = src[i];
}

inline bool cpu_has_avx2() noexcept {
    static const bool has = (__builtin_cpu_init(), __builtin_cpu_supports("avx2") not_eq 0);
    return has;
}
#else
inline bool cpu_has_avx2() noexcept { return false; }
#endif

inline void copy_bytes_dispatch(uint8_t* dst, const uint8_t* src, size_t len,
                                bool use_avx2) noexcept {
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    if (use_avx2) {
        copy_bytes_avx2(dst, src, len);
        return;
    }
#else
    (void)use_avx2;
#endif
    copy_bytes_scalar(dst, src, len);
}

}  // namespace detail_radix_slab

// Host-side coalesce: gather `num_blocks` (1..64) contiguous 113,920 B radix blocks
// (pointed to by blocks[0..num_blocks)) into the 16-slice pinned slab. Returns the
// number of slab bytes written, or 0 for an invalid run.
inline size_t dsv41_radix_coalesce_slab(uint8_t* slab, const uint8_t* const* blocks,
                                        int num_blocks) noexcept {
    if (slab == nullptr || blocks == nullptr || num_blocks < 1 ||
        num_blocks > kDsv41RadixMaxRunBlocks) {
        return 0u;
    }
    for (int k = 0; k < num_blocks; ++k) {
        if (blocks[k] == nullptr) return 0u;
    }
    const Dsv41RadixSlabLayout lay = dsv41_radix_slab_layout(num_blocks);
    const bool avx2 = detail_radix_slab::cpu_has_avx2();
    for (int q = 0; q < kDsv41RadixSlices; ++q) {
        const Dsv41RadixSliceDesc& d = lay.slices[q];
        uint8_t* dst = slab + d.slab_offset;
        for (int k = 0; k < num_blocks; ++k) {
            detail_radix_slab::copy_bytes_dispatch(dst + size_t(k) * d.chunk_bytes,
                                                   blocks[k] + d.block_offset,
                                                   d.chunk_bytes, avx2);
        }
    }
    return lay.total_bytes;
}

// Inverse of dsv41_radix_coalesce_slab: scatter a coalesced slab back into `num_blocks`
// 113,920 B host blocks. Returns the number of block bytes written, or 0 when invalid.
inline size_t dsv41_radix_scatter_slab(const uint8_t* slab, uint8_t* const* blocks,
                                       int num_blocks) noexcept {
    if (slab == nullptr || blocks == nullptr || num_blocks < 1 ||
        num_blocks > kDsv41RadixMaxRunBlocks) {
        return 0u;
    }
    for (int k = 0; k < num_blocks; ++k) {
        if (blocks[k] == nullptr) return 0u;
    }
    const Dsv41RadixSlabLayout lay = dsv41_radix_slab_layout(num_blocks);
    const bool avx2 = detail_radix_slab::cpu_has_avx2();
    for (int q = 0; q < kDsv41RadixSlices; ++q) {
        const Dsv41RadixSliceDesc& d = lay.slices[q];
        const uint8_t* src = slab + d.slab_offset;
        for (int k = 0; k < num_blocks; ++k) {
            detail_radix_slab::copy_bytes_dispatch(blocks[k] + d.block_offset,
                                                   src + size_t(k) * d.chunk_bytes,
                                                   d.chunk_bytes, avx2);
        }
    }
    return lay.total_bytes;
}

// Stage L (CA-24): Multi-threaded AVX2 slab coalesce / scatter for >= 30M tok/s DDR4 restore.
inline size_t dsv41_radix_coalesce_slab_mt(uint8_t* slab, const uint8_t* const* blocks,
                                           int num_blocks, int num_threads = 8) noexcept {
    if (slab == nullptr || blocks == nullptr || num_blocks < 1 ||
        num_blocks > kDsv41RadixMaxRunBlocks) {
        return 0u;
    }
    for (int k = 0; k < num_blocks; ++k) {
        if (blocks[k] == nullptr) return 0u;
    }
    if (num_blocks < 4 || num_threads <= 1) {
        return dsv41_radix_coalesce_slab(slab, blocks, num_blocks);
    }
    const Dsv41RadixSlabLayout lay = dsv41_radix_slab_layout(num_blocks);
    const bool avx2 = detail_radix_slab::cpu_has_avx2();
    const int nthr = std::min(num_threads, std::min(num_blocks, 16));
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) num_threads(nthr)
    for (int k = 0; k < num_blocks; ++k) {
        const uint8_t* bk = blocks[k];
        for (int q = 0; q < kDsv41RadixSlices; ++q) {
            const Dsv41RadixSliceDesc& d = lay.slices[q];
            detail_radix_slab::copy_bytes_dispatch(slab + d.slab_offset + size_t(k) * d.chunk_bytes,
                                                   bk + d.block_offset,
                                                   d.chunk_bytes, avx2);
        }
    }
#else
    std::vector<std::thread> workers;
    workers.reserve(size_t(nthr));
    for (int t = 0; t < nthr; ++t) {
        const int k0 = (t * num_blocks) / nthr;
        const int k1 = ((t + 1) * num_blocks) / nthr;
        workers.emplace_back([&, k0, k1]() noexcept {
            for (int k = k0; k < k1; ++k) {
                const uint8_t* bk = blocks[k];
                for (int q = 0; q < kDsv41RadixSlices; ++q) {
                    const Dsv41RadixSliceDesc& d = lay.slices[q];
                    detail_radix_slab::copy_bytes_dispatch(
                        slab + d.slab_offset + size_t(k) * d.chunk_bytes,
                        bk + d.block_offset,
                        d.chunk_bytes, avx2);
                }
            }
        });
    }
    for (auto& w : workers) w.join();
#endif
    return lay.total_bytes;
}

inline size_t dsv41_radix_scatter_slab_mt(const uint8_t* slab, uint8_t* const* blocks,
                                          int num_blocks, int num_threads = 8) noexcept {
    if (slab == nullptr || blocks == nullptr || num_blocks < 1 ||
        num_blocks > kDsv41RadixMaxRunBlocks) {
        return 0u;
    }
    for (int k = 0; k < num_blocks; ++k) {
        if (blocks[k] == nullptr) return 0u;
    }
    if (num_blocks < 4 || num_threads <= 1) {
        return dsv41_radix_scatter_slab(slab, blocks, num_blocks);
    }
    const Dsv41RadixSlabLayout lay = dsv41_radix_slab_layout(num_blocks);
    const bool avx2 = detail_radix_slab::cpu_has_avx2();
    const int nthr = std::min(num_threads, std::min(num_blocks, 16));
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) num_threads(nthr)
    for (int k = 0; k < num_blocks; ++k) {
        uint8_t* bk = blocks[k];
        for (int q = 0; q < kDsv41RadixSlices; ++q) {
            const Dsv41RadixSliceDesc& d = lay.slices[q];
            detail_radix_slab::copy_bytes_dispatch(
                bk + d.block_offset,
                slab + d.slab_offset + size_t(k) * d.chunk_bytes,
                d.chunk_bytes, avx2);
        }
    }
#else
    std::vector<std::thread> workers;
    workers.reserve(size_t(nthr));
    for (int t = 0; t < nthr; ++t) {
        const int k0 = (t * num_blocks) / nthr;
        const int k1 = ((t + 1) * num_blocks) / nthr;
        workers.emplace_back([&, k0, k1]() noexcept {
            for (int k = k0; k < k1; ++k) {
                uint8_t* bk = blocks[k];
                for (int q = 0; q < kDsv41RadixSlices; ++q) {
                    const Dsv41RadixSliceDesc& d = lay.slices[q];
                    detail_radix_slab::copy_bytes_dispatch(
                        bk + d.block_offset,
                        slab + d.slab_offset + size_t(k) * d.chunk_bytes,
                        d.chunk_bytes, avx2);
                }
            }
        });
    }
    for (auto& w : workers) w.join();
#endif
    return lay.total_bytes;
}

// Contiguous-run descriptor. `first` indexes the caller's block list; `arena_block`
// is the global arena block index (arena_block_base + first) used by the hot/ext split.
struct Dsv41RadixRun {
    int first = 0;
    int count = 0;
    int arena_block = 0;
};

// Tunable run-partition policy. Defaults are the production Stage K values:
// at most 64 blocks per run and a hard split at the arena hot/ext boundary (block 4096).
struct Dsv41RadixRunPolicy {
    int  max_blocks_per_run = kDsv41RadixMaxRunBlocks;
    int  hot_ext_boundary = kDsv41RadixArenaHotBlocks;  // 0 disables the hot/ext split
    bool ignore_clean_blocks = false;
};

// Partition blocks [0, num_blocks) into contiguous transfer runs. A run is a maximal
// sequence of blocks that (a) all need transfer (`needs_xfer[i]` non-zero; nullptr means
// every block is dirty), (b) do not cross the hot/ext arena boundary, and (c) fit within
// `policy.max_blocks_per_run` (default 64). Clean blocks break a run and are skipped.
inline std::vector<Dsv41RadixRun> dsv41_radix_plan_runs(
    const uint8_t* needs_xfer, int num_blocks, int arena_block_base = 0,
    const Dsv41RadixRunPolicy& policy = Dsv41RadixRunPolicy{}) noexcept {
    std::vector<Dsv41RadixRun> runs;
    if (num_blocks <= 0) return runs;
    int max_run = policy.max_blocks_per_run;
    if (max_run <= 0) max_run = 1;
    if (max_run > 1024) max_run = 1024;
    const int boundary = policy.hot_ext_boundary;
    int i = 0;
    while (i < num_blocks) {
        if (needs_xfer not_eq nullptr && needs_xfer[i] == 0u && not policy.ignore_clean_blocks) {
            ++i;
            continue;
        }
        const int g0 = arena_block_base + i;
        const bool hot0 = (g0 < kDsv41RadixArenaHotBlocks);
        Dsv41RadixRun r{};
        r.first = i;
        r.arena_block = g0;
        r.count = 0;
        while (i < num_blocks && r.count < max_run) {
            if (needs_xfer not_eq nullptr && needs_xfer[i] == 0u && not policy.ignore_clean_blocks) {
                break;
            }
            const int gi = arena_block_base + i;
            if (boundary > 0 && ((gi / boundary) not_eq (g0 / boundary))) break;
            if ((gi < kDsv41RadixArenaHotBlocks) not_eq hot0) break;
            ++r.count;
            ++i;
        }
        runs.push_back(r);
    }
    return runs;
}

// Injected DMA transport callbacks. `submit` issues the asynchronous copies for one
// coalesced run (all 16 slices; direction is HostToDevice or DeviceToHost) and MUST NOT
// fence. `fence` is invoked by the stager EXACTLY ONCE per run after `submit` returns.
using Dsv41RadixSubmitFn = bool (*)(void* user_ctx,
                                    const Dsv41RadixSlabLayout& layout,
                                    uint8_t* slab,
                                    const Dsv41RadixRun& run,
                                    int direction);
using Dsv41RadixFenceFn = void (*)(void* user_ctx, const Dsv41RadixRun& run);

// Stage L (CA-24): Fail-closed error-code DMA callbacks (`0` == hipSuccess, nonzero == error code).
// Zero exceptions across noexcept boundaries; ring_idx in {0, 1} enables ping-pong overlap.
using Dsv41RadixSubmitErrFn = int (*)(void* user_ctx,
                                      const Dsv41RadixSlabLayout& layout,
                                      uint8_t* slab,
                                      const Dsv41RadixRun& run,
                                      int direction,
                                      int ring_idx) noexcept;
using Dsv41RadixFenceErrFn = int (*)(void* user_ctx,
                                     const Dsv41RadixRun& run,
                                     int ring_idx) noexcept;

// Pinned AVX2 slab stager for coalesced contiguous-run radix DMA.
//   - Owns one or two 2 MiB-aligned, mlock-pinned (when permitted), MADV_HUGEPAGE-advised
//     slabs of kDsv41RadixSlabMaxBytes (7,290,880 B), or attaches existing pinned runtime slabs.
//   - stage_run:   host blocks -> AVX2 coalesce -> submit(H2D) -> ONE fence.
//   - extract_run: submit(D2H) -> ONE fence -> AVX2 scatter -> host blocks.
//   - stage_blocks_dual_ring: ping-pong overlap across 2 rings with [[nodiscard]] int status
//     and fail-closed counter accounting (0 silent corrupt radix insertions).
class Dsv41RadixSlabStager {
public:
    Dsv41RadixSlabStager() = default;
    ~Dsv41RadixSlabStager() { release(); }

    Dsv41RadixSlabStager(const Dsv41RadixSlabStager&) = delete;
    Dsv41RadixSlabStager& operator=(const Dsv41RadixSlabStager&) = delete;

    // Allocate the pinned AVX2 slab. Returns false only on allocation failure.
    bool init(bool use_hugepages = true) noexcept {
        release();
        const size_t align = size_t(2u) << 20;
        const size_t alloc = (kDsv41RadixSlabMaxBytes + align - 1u) & ~(align - 1u);  // 8 MiB
        void* raw = nullptr;
        if (::posix_memalign(&raw, align, alloc) not_eq 0) raw = nullptr;
        if (raw == nullptr) return false;
        slab_ = static_cast<uint8_t*>(raw);
        slab_ring_[0] = slab_;
        slab_ring_[1] = nullptr;
        slab_capacity_ = alloc;
        owned_ = true;
        dual_ring_ = false;
        hugepages_ = use_hugepages;
#if defined(__linux__)
        if (use_hugepages) (void)::madvise(slab_, alloc, MADV_HUGEPAGE);
        pinned_ = (::mlock(slab_, kDsv41RadixSlabMaxBytes) == 0);
#endif
        avx2_ = detail_radix_slab::cpu_has_avx2();
        return true;
    }

    // Stage L (CA-24): Allocate dual-ring ping-pong 2 MiB-aligned MADV_HUGEPAGE pinned slabs.
    bool init_dual_ring(bool use_hugepages = true) noexcept {
        release();
        const size_t align = size_t(2u) << 20;
        const size_t alloc = (kDsv41RadixSlabMaxBytes + align - 1u) & ~(align - 1u);  // 8 MiB
        void* raw0 = nullptr;
        void* raw1 = nullptr;
        if (::posix_memalign(&raw0, align, alloc) not_eq 0) raw0 = nullptr;
        if (raw0 == nullptr) return false;
        if (::posix_memalign(&raw1, align, alloc) not_eq 0) raw1 = nullptr;
        if (raw1 == nullptr) {
            ::free(raw0);
            return false;
        }
        slab_ring_[0] = static_cast<uint8_t*>(raw0);
        slab_ring_[1] = static_cast<uint8_t*>(raw1);
        slab_ = slab_ring_[0];
        slab_capacity_ = alloc;
        owned_ = true;
        dual_ring_ = true;
        hugepages_ = use_hugepages;
#if defined(__linux__)
        if (use_hugepages) {
            (void)::madvise(slab_ring_[0], alloc, MADV_HUGEPAGE);
            (void)::madvise(slab_ring_[1], alloc, MADV_HUGEPAGE);
        }
        const bool p0 = (::mlock(slab_ring_[0], kDsv41RadixSlabMaxBytes) == 0);
        const bool p1 = (::mlock(slab_ring_[1], kDsv41RadixSlabMaxBytes) == 0);
        pinned_ = (p0 && p1);
#endif
        avx2_ = detail_radix_slab::cpu_has_avx2();
        return true;
    }

    // Attach an existing pinned slab (e.g. runtime hipHostRegister h_radix_stage, >= 8 MiB).
    bool attach_slab(uint8_t* slab, size_t capacity) noexcept {
        release();
        if (slab == nullptr || capacity < kDsv41RadixSlabMaxBytes) return false;
        slab_ = slab;
        slab_ring_[0] = slab;
        slab_ring_[1] = nullptr;
        slab_capacity_ = capacity;
        owned_ = false;
        dual_ring_ = false;
        pinned_ = true;
        hugepages_ = false;
        avx2_ = detail_radix_slab::cpu_has_avx2();
        return true;
    }

    // Stage L (CA-24): Attach two existing pinned slabs for zero-copy ping-pong runtime DMA.
    bool attach_dual_slabs(uint8_t* slab0, uint8_t* slab1, size_t capacity) noexcept {
        release();
        if (slab0 == nullptr || slab1 == nullptr || capacity < kDsv41RadixSlabMaxBytes) {
            return false;
        }
        slab_ = slab0;
        slab_ring_[0] = slab0;
        slab_ring_[1] = slab1;
        slab_capacity_ = capacity;
        owned_ = false;
        dual_ring_ = true;
        pinned_ = true;
        hugepages_ = false;
        avx2_ = detail_radix_slab::cpu_has_avx2();
        return true;
    }

    void release() noexcept {
        if (owned_) {
            for (int r = 0; r < 2; ++r) {
                if (slab_ring_[r] not_eq nullptr) {
#if defined(__linux__)
                    (void)::munlock(slab_ring_[r], kDsv41RadixSlabMaxBytes);
#endif
                    ::free(slab_ring_[r]);
                    slab_ring_[r] = nullptr;
                }
            }
        } else {
            slab_ring_[0] = nullptr;
            slab_ring_[1] = nullptr;
        }
        slab_ = nullptr;
        slab_capacity_ = 0u;
        owned_ = false;
        dual_ring_ = false;
        pinned_ = false;
        hugepages_ = false;
    }

    void set_transport(Dsv41RadixSubmitFn submit, Dsv41RadixFenceFn fence,
                       void* user_ctx) noexcept {
        submit_ = submit;
        fence_ = fence;
        user_ctx_ = user_ctx;
    }
    void set_err_transport(Dsv41RadixSubmitErrFn submit_err, Dsv41RadixFenceErrFn fence_err,
                           void* user_ctx) noexcept {
        submit_err_ = submit_err;
        fence_err_ = fence_err;
        err_user_ctx_ = user_ctx;
    }
    void clear_transport() noexcept {
        submit_ = nullptr;
        fence_ = nullptr;
        user_ctx_ = nullptr;
        submit_err_ = nullptr;
        fence_err_ = nullptr;
        err_user_ctx_ = nullptr;
    }

    void reset_counters() noexcept {
        runs_ = 0u;
        fences_ = 0u;
        blocks_ = 0u;
        bytes_ = 0u;
        fail_closed_events_ = 0u;
    }

    bool ready() const noexcept {
        return slab_ not_eq nullptr && slab_capacity_ >= kDsv41RadixSlabMaxBytes;
    }
    bool dual_ring_ready() const noexcept {
        return dual_ring_ && slab_ring_[0] not_eq nullptr && slab_ring_[1] not_eq nullptr &&
               slab_capacity_ >= kDsv41RadixSlabMaxBytes;
    }
    bool transport_ready() const noexcept { return submit_ not_eq nullptr && fence_ not_eq nullptr; }
    bool err_transport_ready() const noexcept {
        return submit_err_ not_eq nullptr && fence_err_ not_eq nullptr;
    }

    uint8_t* slab(int ring_idx = 0) noexcept {
        return (ring_idx == 1 && slab_ring_[1] not_eq nullptr) ? slab_ring_[1] : slab_;
    }
    const uint8_t* slab(int ring_idx = 0) const noexcept {
        return (ring_idx == 1 && slab_ring_[1] not_eq nullptr) ? slab_ring_[1] : slab_;
    }
    size_t slab_capacity() const noexcept { return slab_capacity_; }
    bool pinned() const noexcept { return pinned_; }
    bool hugepages() const noexcept { return hugepages_; }
    bool avx2() const noexcept { return avx2_; }
    uint64_t runs() const noexcept { return runs_; }
    uint64_t fences() const noexcept { return fences_; }
    uint64_t blocks() const noexcept { return blocks_; }
    uint64_t bytes() const noexcept { return bytes_; }
    uint64_t fail_closed_events() const noexcept { return fail_closed_events_; }

    // Coalesce host blocks -> slab -> submit(H2D) -> ONE completion fence.
    bool stage_run(const uint8_t* const* host_blocks, const Dsv41RadixRun& run) noexcept {
        if (not ready() or not transport_ready() or host_blocks == nullptr) return false;
        if (run.count < 1 or run.count > kDsv41RadixMaxRunBlocks) return false;
        if (run.first < 0) return false;
        const Dsv41RadixSlabLayout lay = dsv41_radix_slab_layout(run.count);
        if (lay.total_bytes > slab_capacity_) return false;
        if (dsv41_radix_coalesce_slab(slab_, host_blocks + run.first, run.count) == 0u) {
            return false;
        }
        ++runs_;
        if (not submit_(user_ctx_, lay, slab_, run, kDsv41RadixHostToDevice)) return false;
        fence_(user_ctx_, run);
        ++fences_;
        blocks_ += uint64_t(run.count);
        bytes_ += uint64_t(lay.total_bytes);
        return true;
    }

    // submit(D2H) -> ONE completion fence -> scatter slab -> host blocks.
    bool extract_run(uint8_t* const* host_blocks, const Dsv41RadixRun& run) noexcept {
        if (not ready() or not transport_ready() or host_blocks == nullptr) return false;
        if (run.count < 1 or run.count > kDsv41RadixMaxRunBlocks) return false;
        if (run.first < 0) return false;
        const Dsv41RadixSlabLayout lay = dsv41_radix_slab_layout(run.count);
        if (lay.total_bytes > slab_capacity_) return false;
        ++runs_;
        if (not submit_(user_ctx_, lay, slab_, run, kDsv41RadixDeviceToHost)) return false;
        fence_(user_ctx_, run);
        ++fences_;
        if (dsv41_radix_scatter_slab(slab_, host_blocks + run.first, run.count) == 0u) {
            return false;
        }
        blocks_ += uint64_t(run.count);
        bytes_ += uint64_t(lay.total_bytes);
        return true;
    }

    // Stage L (CA-24): Fail-closed [[nodiscard]] int run staging (0 == success, nonzero == HIP error).
    [[nodiscard]] int stage_run_fail_closed(const uint8_t* const* host_blocks,
                                            const Dsv41RadixRun& run,
                                            int ring_idx = 0,
                                            int copy_threads = 8) noexcept {
        if (not ready() or not err_transport_ready() or host_blocks == nullptr) {
            ++fail_closed_events_;
            return 1;
        }
        if (run.count < 1 or run.count > kDsv41RadixMaxRunBlocks or run.first < 0) {
            ++fail_closed_events_;
            return 1;
        }
        const int r = (ring_idx == 1 && dual_ring_ready()) ? 1 : 0;
        uint8_t* dst_slab = slab_ring_[r];
        const Dsv41RadixSlabLayout lay = dsv41_radix_slab_layout(run.count);
        if (lay.total_bytes > slab_capacity_) {
            ++fail_closed_events_;
            return 1;
        }
        if (dsv41_radix_coalesce_slab_mt(dst_slab, host_blocks + run.first, run.count, copy_threads) == 0u) {
            ++fail_closed_events_;
            return 1;
        }
        ++runs_;
        const int st_sub = submit_err_(err_user_ctx_, lay, dst_slab, run, kDsv41RadixHostToDevice, r);
        if (st_sub not_eq 0) {
            ++fail_closed_events_;
            return st_sub;
        }
        const int st_f = fence_err_(err_user_ctx_, run, r);
        ++fences_;
        if (st_f not_eq 0) {
            ++fail_closed_events_;
            return st_f;
        }
        blocks_ += uint64_t(run.count);
        bytes_ += uint64_t(lay.total_bytes);
        return 0;
    }

    // Stage L (CA-24): Fail-closed [[nodiscard]] int run extraction (0 == success, nonzero == error).
    [[nodiscard]] int extract_run_fail_closed(uint8_t* const* host_blocks,
                                              const Dsv41RadixRun& run,
                                              int ring_idx = 0,
                                              int copy_threads = 8) noexcept {
        if (not ready() or not err_transport_ready() or host_blocks == nullptr) {
            ++fail_closed_events_;
            return 1;
        }
        if (run.count < 1 or run.count > kDsv41RadixMaxRunBlocks or run.first < 0) {
            ++fail_closed_events_;
            return 1;
        }
        const int r = (ring_idx == 1 && dual_ring_ready()) ? 1 : 0;
        uint8_t* src_slab = slab_ring_[r];
        const Dsv41RadixSlabLayout lay = dsv41_radix_slab_layout(run.count);
        if (lay.total_bytes > slab_capacity_) {
            ++fail_closed_events_;
            return 1;
        }
        ++runs_;
        const int st_sub = submit_err_(err_user_ctx_, lay, src_slab, run, kDsv41RadixDeviceToHost, r);
        if (st_sub not_eq 0) {
            ++fail_closed_events_;
            return st_sub;
        }
        const int st_f = fence_err_(err_user_ctx_, run, r);
        ++fences_;
        if (st_f not_eq 0) {
            ++fail_closed_events_;
            return st_f;
        }
        if (dsv41_radix_scatter_slab_mt(src_slab, host_blocks + run.first, run.count, copy_threads) == 0u) {
            ++fail_closed_events_;
            return 1;
        }
        blocks_ += uint64_t(run.count);
        bytes_ += uint64_t(lay.total_bytes);
        return 0;
    }

    // Stage L (CA-24): Ping-pong dual-ring H2D block staging overlapping AVX2 coalesce on ring (r^1)
    // with async PCIe Gen4 SDMA on ring r. Returns 0 on full success, nonzero on fail-closed error.
    [[nodiscard]] int stage_blocks_dual_ring(const uint8_t* const* host_blocks,
                                             const uint8_t* needs_xfer,
                                             int num_blocks,
                                             int arena_block_base = 0,
                                             int copy_threads = 8) noexcept {
        if (not ready() or not err_transport_ready() or host_blocks == nullptr) {
            ++fail_closed_events_;
            return 1;
        }
        const std::vector<Dsv41RadixRun> runs =
            dsv41_radix_plan_runs(needs_xfer, num_blocks, arena_block_base);
        if (runs.empty()) return 0;
        if (not dual_ring_ready()) {
            for (const Dsv41RadixRun& r : runs) {
                const int st = stage_run_fail_closed(host_blocks, r, 0, copy_threads);
                if (st not_eq 0) return st;
            }
            return 0;
        }
        bool in_flight[2] = {false, false};
        Dsv41RadixRun pending_run[2]{};
        size_t pending_bytes[2] = {0u, 0u};
        int cur_ring = 0;
        for (const Dsv41RadixRun& r : runs) {
            if (in_flight[cur_ring]) {
                const int st_f = fence_err_(err_user_ctx_, pending_run[cur_ring], cur_ring);
                ++fences_;
                in_flight[cur_ring] = false;
                if (st_f not_eq 0) {
                    ++fail_closed_events_;
                    return st_f;
                }
                blocks_ += uint64_t(pending_run[cur_ring].count);
                bytes_ += uint64_t(pending_bytes[cur_ring]);
            }
            const Dsv41RadixSlabLayout lay = dsv41_radix_slab_layout(r.count);
            if (lay.total_bytes > slab_capacity_) {
                ++fail_closed_events_;
                return 1;
            }
            if (dsv41_radix_coalesce_slab_mt(slab_ring_[cur_ring], host_blocks + r.first,
                                             r.count, copy_threads) == 0u) {
                ++fail_closed_events_;
                return 1;
            }
            ++runs_;
            const int st_sub = submit_err_(err_user_ctx_, lay, slab_ring_[cur_ring], r,
                                           kDsv41RadixHostToDevice, cur_ring);
            if (st_sub not_eq 0) {
                ++fail_closed_events_;
                return st_sub;
            }
            in_flight[cur_ring] = true;
            pending_run[cur_ring] = r;
            pending_bytes[cur_ring] = lay.total_bytes;
            cur_ring ^= 1;
        }
        for (int s = 0; s < 2; ++s) {
            const int r = (cur_ring + s) & 1;
            if (in_flight[r]) {
                const int st_f = fence_err_(err_user_ctx_, pending_run[r], r);
                ++fences_;
                in_flight[r] = false;
                if (st_f not_eq 0) {
                    ++fail_closed_events_;
                    return st_f;
                }
                blocks_ += uint64_t(pending_run[r].count);
                bytes_ += uint64_t(pending_bytes[r]);
            }
        }
        return 0;
    }

    // Plan contiguous runs (default policy) and stage/extract each with one fence per run.
    // Returns the number of runs completed, or -1 if a run failed.
    int stage_blocks(const uint8_t* const* host_blocks, const uint8_t* needs_xfer,
                     int num_blocks, int arena_block_base = 0) noexcept {
        if (not ready() or not transport_ready() or host_blocks == nullptr) return -1;
        const std::vector<Dsv41RadixRun> runs =
            dsv41_radix_plan_runs(needs_xfer, num_blocks, arena_block_base);
        int done = 0;
        for (const Dsv41RadixRun& r : runs) {
            if (not stage_run(host_blocks, r)) return -1;
            ++done;
        }
        return done;
    }
    int extract_blocks(uint8_t* const* host_blocks, const uint8_t* needs_xfer,
                       int num_blocks, int arena_block_base = 0) noexcept {
        if (not ready() or not transport_ready() or host_blocks == nullptr) return -1;
        const std::vector<Dsv41RadixRun> runs =
            dsv41_radix_plan_runs(needs_xfer, num_blocks, arena_block_base);
        int done = 0;
        for (const Dsv41RadixRun& r : runs) {
            if (not extract_run(host_blocks, r)) return -1;
            ++done;
        }
        return done;
    }

private:
    uint8_t* slab_ = nullptr;
    uint8_t* slab_ring_[2] = {nullptr, nullptr};
    size_t slab_capacity_ = 0u;
    bool owned_ = false;
    bool dual_ring_ = false;
    bool pinned_ = false;
    bool hugepages_ = false;
    bool avx2_ = false;
    Dsv41RadixSubmitFn submit_ = nullptr;
    Dsv41RadixFenceFn fence_ = nullptr;
    void* user_ctx_ = nullptr;
    Dsv41RadixSubmitErrFn submit_err_ = nullptr;
    Dsv41RadixFenceErrFn fence_err_ = nullptr;
    void* err_user_ctx_ = nullptr;
    uint64_t runs_ = 0u;
    uint64_t fences_ = 0u;
    uint64_t blocks_ = 0u;
    uint64_t bytes_ = 0u;
    uint64_t fail_closed_events_ = 0u;
};

}  // namespace dsv41

#ifndef DSV41_DDR4_AVX2_RADIX_ONLY

#include "../src/dsv41_hlut4_pack.hpp"
#include "../src/safetensors_mmap.hpp"

namespace dsv41 {

namespace stage_k {
class Tier0ExpertBlobCache;
}

struct Dsv41Ddr4ColdRoute {
    int32_t row = 0;         // token index in [0, M)
    int32_t local_slot = 0;  // index in [0, num_cold_per_layer)
    float   weight = 0.0f;   // scaled router weight (routed_scaling_factor * norm_prob)
};

// Forward-declared coherent host DDR4 slot from dsv41_hlut4_kernels.hpp (GPU[0] -> dev3/dev4/DDR4)
struct Hlut4OffloadSlot;

// Cache-line-aligned coherent pinned DDR4 output slot polled by GPU[0..2] inside
// k_host_ring_finish_f32_{mhc_fused,hc_post} (ZERO CPU syncs across all 40 decode layers)
struct Dsv41Ddr4FastSlot {
    alignas(64) uint32_t done_seq;
    uint32_t has_output;
    uint32_t pad[14];
    alignas(64) float y_out_f32[64u * 5120u];
};

class Dsv41Ddr4ColdEngine {
public:
    static constexpr int kNumLayers        = 40;
    static constexpr int kHidden           = 5120;
    static constexpr int kInter            = 2304;
    static constexpr int kHiddenTiles      = kHidden / 32;  // 160
    static constexpr int kInterTiles       = kInter / 32;   // 72
    static constexpr int kMaxColdPerLayer  = 384;
    static constexpr int kMaxBatchM        = 8192;
    static constexpr int kMaxRoutes        = 65536;
    static constexpr int kDefaultThreads   = 26;

    Dsv41Ddr4ColdEngine() = default;
    ~Dsv41Ddr4ColdEngine();

    Dsv41Ddr4ColdEngine(const Dsv41Ddr4ColdEngine&) = delete;
    Dsv41Ddr4ColdEngine& operator=(const Dsv41Ddr4ColdEngine&) = delete;

    // Load coldest `cold_eids_per_layer[l]` raw expert IDs for each backbone layer l in [0..39]
    // from `<experts_hlut4_dir>/layer_XX_hlut4.safetensors` into contiguous 2 MiB AnonHugePages DDR4.
    // Default core map: 26 physical EPYC 7542 cores {2..23, 28..31} (keeping 24..27 for P150A IPC).
    bool init(const std::string& experts_hlut4_dir,
              const std::array<std::vector<uint16_t>, kNumLayers>& cold_eids_per_layer,
              int num_threads = kDefaultThreads,
              bool use_hugepages = true);

    // Lightweight single-layer init for Gate-0/Gate-1 unit testing on any hlut4 .safetensors file.
    bool init_single_layer_test(const std::string& layer_safetensors_path,
                                int layer_idx,
                                const std::vector<uint16_t>& cold_eids,
                                int num_threads = kDefaultThreads,
                                bool use_hugepages = true);

    // Wave 12 / Stage H2: 100% Native Zero-HLUT4 E8-RANS4 (v2_wave64_fast) DDR4 AVX2 Tier-3 Engine.
    // Loads assigned cold experts directly from `<experts_e8_rans4_dir>/e8_rans4_layer_XX.safetensors`
    // into contiguous 2 MiB AnonHugePages with ZERO WHT128 rotation and ZERO HLUT4 tensors.
    bool init_e8_rans4(const std::string& experts_e8_rans4_dir,
                       const std::array<std::vector<uint16_t>, kNumLayers>& cold_eids_per_layer,
                       int num_threads = kDefaultThreads,
                       bool use_hugepages = true);

    bool init_e8_rans4_single_layer_test(const std::string& layer_safetensors_path,
                                         int layer_idx,
                                         const std::vector<uint16_t>& cold_eids,
                                         int num_threads = kDefaultThreads,
                                         bool use_hugepages = true);

    bool e8_rans4_mode() const noexcept { return e8_rans4_mode_; }

    // Non-blocking submit for backbone layer `layer_idx` (0..39).
    // x_rot_h_f32: [M, 5120] already WHT128-rotated with layer's signs_h.
    // y_out_f32:   [M, 5120] caller buffer (zeroed internally before accumulate).
    void submit_async(int layer_idx,
                      const float* x_rot_h_f32,
                      int M,
                      const Dsv41Ddr4ColdRoute* routes,
                      int n_routes,
                      float* y_out_f32);

    // Non-blocking submit taking FP16 rotated input [M, 5120] (converts to FP32 in parallel inside workers).
    void submit_async_f16(int layer_idx,
                          const uint16_t* x_rot_h_f16,
                          int M,
                          const Dsv41Ddr4ColdRoute* routes,
                          int n_routes,
                          float* y_out_f32);

    // Non-blocking submit taking raw unrotated BF16 input [M, 5120] (for Native Zero-HLUT4 E8-RANS4 mode).
    // Optional y_out_bf16: [M, 5120] barrier-free disjoint-tile RNE BF16 mirror (2x smaller PCIe H2D).
    void submit_async_bf16(int layer_idx,
                           const uint16_t* x_bf16,
                           int M,
                           const Dsv41Ddr4ColdRoute* routes,
                           int n_routes,
                           float* y_out_f32,
                           uint16_t* y_out_bf16 = nullptr);

    // Non-blocking submit reading zero-duplicate shared INT8-BLK128 prefill buffer [M, 5120] + [M, 40] FP16 scales
    void submit_async_int8_blk128(int layer_idx,
                                  const int8_t* x_rot_i8,
                                  const uint16_t* x_scales_f16,
                                  int M,
                                  const Dsv41Ddr4ColdRoute* routes,
                                  int n_routes,
                                  float* y_out_f32);

    double wait_done();

    void compute_sync(int layer_idx,
                      const float* x_rot_h_f32,
                      int M,
                      const Dsv41Ddr4ColdRoute* routes,
                      int n_routes,
                      float* y_out_f32) {
        submit_async(layer_idx, x_rot_h_f32, M, routes, n_routes, y_out_f32);
        (void)wait_done();
    }

    void shutdown();

    // Attach GPU-armed coherent ring watcher for zero-CPU-stall M<=64 decode overlap
    void attach_fast_ring(const Hlut4OffloadSlot* src_ring,
                          Dsv41Ddr4FastSlot* out_ring,
                          int ring_slots,
                          int exp_begin,
                          int exp_end);
    void detach_fast_ring();

    // Stage L Pass-2c: attach a live host-accessible Tier-0 hot-expert blob cache. The
    // dispatcher performs one deterministic lookup per activated expert and redirects
    // hits to the hot arena (byte-identical E8-RANS4 blob, 0 ULP). Hits are counted in
    // tier0_hits()/tier0_bytes_avoided() and reduce DDR4 arena reads.
    void attach_tier0_cache(stage_k::Tier0ExpertBlobCache* cache) noexcept { tier0_cache_ = cache; }
    void detach_tier0_cache() noexcept { tier0_cache_ = nullptr; }
    uint64_t tier0_hits() const noexcept;
    uint64_t tier0_misses() const noexcept;
    uint64_t tier0_bytes_avoided() const noexcept;

    bool active() const noexcept { return active_; }
    int  num_threads() const noexcept { return num_threads_; }
    size_t resident_bytes() const noexcept { return total_arena_bytes_; }
    uint64_t total_expert_evals() const noexcept { return total_evals_.load(std::memory_order_relaxed); }
    int last_unique_groups() const noexcept { return job_num_groups_; }
    int layer_cold_count(int l) const noexcept {
        return (l >= 0 && l < kNumLayers) ? layer_cold_cnt_[size_t(l)] : 0;
    }
    // Contiguous 1-DMA CA-21S 4.000 bpw D8-Coset per-expert layout inside 2 MiB AnonHugePages layer_arena_[l]
    // (Matches dsv41::e8_cold_layout byte-for-byte; 0 separate coset array, 0 separate out_items vector)
    static constexpr size_t kE8CCoeffBytes    = size_t(kInter) * 24u * sizeof(uint16_t);
    static constexpr size_t kE8D8WordsBytes   = (size_t(kInter) * size_t(kHidden) / 8u) * sizeof(uint32_t);
    static constexpr size_t kE8ScalesBytes    = (size_t(kInter) * size_t(kHidden)) / 32u;
    static constexpr size_t kE8GuRowMaxBytes  = size_t(kInter) * sizeof(float);
    static constexpr size_t kE8GuColRmsBytes  = size_t(kHidden) * sizeof(uint16_t);
    static constexpr size_t kE8GuOutOffBytes  = ((size_t(kInter) + 1u) * sizeof(uint32_t) + 63u) & ~63u;
    static constexpr size_t kE8GuProjBytes    = kE8D8WordsBytes + kE8ScalesBytes + kE8GuRowMaxBytes +
                                                kE8GuColRmsBytes + kE8GuOutOffBytes;
    static constexpr size_t kE8DnRowMaxBytes  = size_t(kHidden) * sizeof(float);
    static constexpr size_t kE8DnColRmsBytes  = size_t(kInter) * sizeof(uint16_t);
    static constexpr size_t kE8DnOutOffBytes  = ((size_t(kHidden) + 1u) * sizeof(uint32_t) + 63u) & ~63u;
    static constexpr size_t kE8DnProjBytes    = kE8D8WordsBytes + kE8ScalesBytes + kE8DnRowMaxBytes +
                                                kE8DnColRmsBytes + kE8DnOutOffBytes;
    static constexpr size_t kE8OffC1          = 0u;
    static constexpr size_t kE8OffC3          = kE8OffC1 + kE8CCoeffBytes;
    static constexpr size_t kE8OffC2          = kE8OffC3 + kE8CCoeffBytes;
    static constexpr size_t kE8OffW1          = kE8OffC2 + kE8CCoeffBytes;
    static constexpr size_t kE8OffW3          = kE8OffW1 + kE8GuProjBytes;
    static constexpr size_t kE8OffW2          = kE8OffW3 + kE8GuProjBytes;
    static constexpr size_t kE8OffOutBase     = kE8OffW2 + kE8DnProjBytes;
    static constexpr size_t kE8ProjOffD8      = 0u;
    static constexpr size_t kE8ProjOffScales  = kE8ProjOffD8 + kE8D8WordsBytes;
    static constexpr size_t kE8ProjOffRowMax  = kE8ProjOffScales + kE8ScalesBytes;
    static constexpr size_t kE8GuOffColRms    = kE8ProjOffRowMax + kE8GuRowMaxBytes;
    static constexpr size_t kE8GuOffOutOff    = kE8GuOffColRms + kE8GuColRmsBytes;
    static constexpr size_t kE8DnOffColRms    = kE8ProjOffRowMax + kE8DnRowMaxBytes;
    static constexpr size_t kE8DnOffOutOff    = kE8DnOffColRms + kE8DnColRmsBytes;
    static constexpr size_t kE8MaxExpertBytes = 20971520u; // 20.00 MiB SDMA slot cap

    struct E8ColdExpertMeta {
        size_t   arena_off_bytes  = 0u; // 64B-aligned byte offset inside layer_arena_[l]
        size_t   total_bytes      = 0u; // 64B-aligned total contiguous bytes (fixed + w1/w3/w2 outliers)
        uint32_t w1_out_off_bytes = 0u; // byte offset from expert base to w1 out_items
        uint32_t w3_out_off_bytes = 0u; // byte offset from expert base to w3 out_items
        uint32_t w2_out_off_bytes = 0u; // byte offset from expert base to w2 out_items
        uint32_t w1_out_cnt       = 0u;
        uint32_t w3_out_cnt       = 0u;
        uint32_t w2_out_cnt       = 0u;
    };

    struct E8Rans4Ddr4Layer {
        std::vector<float> u_w1_f32; // [5120 * 24]
        std::vector<float> u_w3_f32; // [5120 * 24]
        std::vector<float> u_w2_f32; // [5120 * 24]
        const uint8_t* arena_base = nullptr;
        std::vector<E8ColdExpertMeta> experts; // [cold_cnt]
        size_t total_outlier_bytes = 0u;
        bool loaded = false;
        bool arena_hip_pinned = false;

        const uint8_t* expert_blob(int slot) const noexcept {
            return arena_base + experts[size_t(slot)].arena_off_bytes;
        }
    };

    const uint8_t* layer_arena_ptr(int l) const noexcept {
        return (l >= 0 && l < kNumLayers) ? layer_arena_[size_t(l)] : nullptr;
    }
    uint8_t* layer_arena_mut_ptr(int l) noexcept {
        return (l >= 0 && l < kNumLayers) ? layer_arena_[size_t(l)] : nullptr;
    }
    size_t layer_arena_bytes(int l) const noexcept {
        return (l >= 0 && l < kNumLayers) ? layer_arena_bytes_[size_t(l)] : 0u;
    }
    const E8Rans4Ddr4Layer* e8_layer_ptr(int l) const noexcept {
        return (e8_rans4_mode_ && l >= 0 && l < kNumLayers && e8_layers_[size_t(l)].loaded)
            ? &e8_layers_[size_t(l)] : nullptr;
    }
    E8Rans4Ddr4Layer* e8_layer_mut_ptr(int l) noexcept {
        return (e8_rans4_mode_ && l >= 0 && l < kNumLayers && e8_layers_[size_t(l)].loaded)
            ? &e8_layers_[size_t(l)] : nullptr;
    }

    // Core AVX2+FMA+F16C WHT128-HLUT4 GEMV (dual-cache-line +0/+64 B prefetch)
    static void avx2_hlut4_gemv_rows(
        const float* x_rot,
        const Hlut4Tile32x32* tiles,
        const float levels8[8],
        int n_tile_begin,
        int n_tile_end,
        int kt,
        float* y_out) noexcept;

    // Fused multi-token (B = 1..4) AVX2+FMA WHT128-HLUT4 GEMM (reads weight tiles ONCE across B tokens)
    static void avx2_hlut4_gemm_b_rows(
        const float* const* x_ptrs,
        int B,
        const Hlut4Tile32x32* tiles,
        const float levels8[8],
        int n_tile_begin,
        int n_tile_end,
        int kt,
        float* const* y_ptrs) noexcept;

private:
    void start_workers(int num_threads);
    void worker_loop(int tid);
    void execute_job_slice(int tid);
    void execute_job_slice_e8_rans4(int tid);
    void lookup_tier0_groups();

    struct ExpertSlabPtrs {
        const Hlut4Tile32x32* w1 = nullptr;
        const Hlut4Tile32x32* w3 = nullptr;
        const Hlut4Tile32x32* w2 = nullptr;
    };

    inline ExpertSlabPtrs expert_ptrs(int layer_idx, int local_slot) const noexcept {
        const uint8_t* base = layer_arena_[size_t(layer_idx)] +
                              size_t(local_slot) * kDsv41Hlut4ExpertFullBytes;
        constexpr size_t kProjBytes = kDsv41Hlut4TilesPerProjFull * sizeof(Hlut4Tile32x32);
        return {
            reinterpret_cast<const Hlut4Tile32x32*>(base),
            reinterpret_cast<const Hlut4Tile32x32*>(base + kProjBytes),
            reinterpret_cast<const Hlut4Tile32x32*>(base + 2ULL * kProjBytes)
        };
    }

    bool active_ = false;
    bool e8_rans4_mode_ = false;
    int num_threads_ = 0;
    std::vector<int> pinned_cores_;

    // Native E8-RANS4 metadata & views into layer_arena_ when e8_rans4_mode_ == true
    static constexpr int kMaxPrecompXtildeRows = 512;
    static constexpr int kBmE8Prefill          = 64;
    struct E8PrefillTask {
        int32_t g  = 0;
        int32_t c0 = 0;
        int32_t B  = 0;
    };
    std::array<E8Rans4Ddr4Layer, kNumLayers> e8_layers_{};
    std::vector<float> e8_x_alpha_w1_; // [kMaxBatchM * 24]
    std::vector<float> e8_x_alpha_w3_; // [kMaxBatchM * 24]
    std::vector<float> e8_z_beta_;     // [kMaxRoutes * 24]
    std::vector<float> e8_z_blk_sum8_; // [kMaxRoutes * (kInter / 8)] (fused in Phase 1b)
    std::vector<float> e8_xt_w1_;      // [kMaxPrecompXtildeRows * kHidden] (decode single-pass prep_x_tilde)
    std::vector<float> e8_bs_w1_;      // [kMaxPrecompXtildeRows * (kHidden / 8)]
    std::vector<float> e8_xt_w3_;      // [kMaxPrecompXtildeRows * kHidden]
    std::vector<float> e8_bs_w3_;      // [kMaxPrecompXtildeRows * (kHidden / 8)]
    std::vector<float> e8_thr_xt_;     // [num_threads_ * kBmE8Prefill * kHidden] (prefill per-thread scratch)
    std::vector<float> e8_thr_bs_;     // [num_threads_ * kBmE8Prefill * (kHidden / 8)]
    std::vector<E8PrefillTask> e8_p1_tasks_;
    std::vector<int32_t> job_uniq_rows_;
    std::vector<uint8_t> job_row_seen_;
    bool job_use_uniq_rows_ = false;

    // Contiguous 2 MiB AnonHugePages slabs per layer: [cold_cnt, 3 * 11520 * 528 B]
    std::array<void*,    kNumLayers> layer_mmap_raw_{};
    std::array<size_t,   kNumLayers> layer_mmap_len_{};
    std::array<uint8_t*, kNumLayers> layer_arena_{};
    std::array<size_t,   kNumLayers> layer_arena_bytes_{};
    std::array<int,      kNumLayers> layer_cold_cnt_{};
    std::array<std::vector<uint64_t>, kNumLayers> signs_i_{};
    size_t total_arena_bytes_ = 0;
    float levels8_[8]{};

    struct UniqueColdGroup {
        int32_t local_slot = 0;
        int32_t count = 0;
        int32_t z_off = 0;
        const uint8_t* blob = nullptr;  // non-null -> read from Tier-0 hot arena
        int32_t rows[kMaxBatchM];
        float   weights[kMaxBatchM];
    };

    int job_layer_ = 0;
    int job_M_ = 0;
    int job_input_mode_ = 0; // 0=FP32, 1=FP16, 2=INT8_BLK128
    const float* job_x_rot_f32_ = nullptr;
    const uint16_t* job_x_rot_f16_ = nullptr;
    const int8_t* job_x_rot_i8_ = nullptr;
    const uint16_t* job_x_scales_f16_ = nullptr;
    float* job_y_out_ = nullptr;
    uint16_t* job_y_out_bf16_ = nullptr;
    int job_num_groups_ = 0;
    std::vector<UniqueColdGroup> job_groups_;
    std::vector<float> x_conv_f32_;     // [kMaxBatchM * kHidden]
    std::vector<float> z_rot_buf_;      // [kMaxRoutes * kInter]
    std::vector<float> y_group_buf_;    // [kMaxRoutes * kHidden]

    std::atomic<uint64_t> job_epoch_{0};
    std::atomic<int>      phase0_done_{0};
    std::atomic<int>      phase1_cursor_{0};
    std::atomic<int>      phase1_done_{0};
    std::atomic<int>      phase2_cursor_{0};
    std::atomic<int>      phase2_done_{0};
    std::atomic<bool>     stop_flag_{false};
    std::atomic<uint64_t> total_evals_{0};
    std::atomic<uint64_t> fast_ring_dispatches_{0};
    std::atomic<uint64_t> fast_ring_hits_{0};
    stage_k::Tier0ExpertBlobCache* tier0_cache_ = nullptr;
    std::atomic<const Hlut4OffloadSlot*> fast_src_ring_{nullptr};
    Dsv41Ddr4FastSlot* fast_out_ring_ = nullptr;
    int fast_ring_slots_ = 0;
    int fast_exp_begin_ = 266;
    int fast_exp_end_ = 384;
    uint32_t fast_next_seq_ = 1u;
    std::vector<std::thread> threads_;
    double last_us_ = 0.0;
    int64_t submit_t0_ns_ = 0;
    std::atomic<int64_t> phase2_end_ns_{0};
};

}  // namespace dsv41

#endif  // DSV41_DDR4_AVX2_RADIX_ONLY
