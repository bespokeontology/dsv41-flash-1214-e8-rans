// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Passive Quantum Memory Authors
// Copyright 2026 bespoke ontology (the kitchen)
//
// Stage K (CA-22S, branch stage-k-1m-flat-speed-spine):
//   Header-only Tier-0 FP8 hot-expert cache for the E8-RANS4 MoE decode spine.
//
// Purpose
// -------
// Multi-stream decode touches 24-32 unique routed experts per layer and re-runs the
// serial E8-RANS4 D8-coset unpack on every token. This cache holds the pre-unpacked
// E8-RANS4 -> E4M3 hot expert tiles (v_perm_b32-ready) plus their FP32 block scales in
// a bounded 8 MiB heap arena. A cache hit skips the E8-RANS4 unpack and feeds the
// branchless v_perm_b32 3-op E4M3 embedding directly.
//
// Exactness
// ---------
// The E8-RANS4 D8-coset alphabet is the set of half-integers in [-8.0, +7.5]
// (bias -8.0 or -7.5 on 4-bit nibbles plus a parity-derived 8th nibble). Every one of
// those 32 half-integers is exactly representable in E4M3 (3 mantissa bits cover
// k * 0.5 for k = 0..16). Therefore the pre-unpacked E4M3 tile is a lossless
// re-encoding of the D8-coset code: a cache hit reconstructs every weight bit-exactly
// (0 ULP) against a fresh E8-RANS4 unpack. The per-row FP32 block scale is
// `scale_u8 * (row_max * (1/255))` and the per-column norm is the BF16 `col_rms`,
// applied in the same operation order as the gfx906 kernel. Sparse even-delta outlier
// CSR items are carried verbatim so the full E8-RANS4 semantics are preserved.
//
// Determinism
// -----------
// All replacement decisions use a logical tick counter (no wall clock, no concurrency,
// no RNG). The eviction policy is CLOCK second-chance over a ring with LFU victim
// selection: a scan clears reference bits, and among the zero-reference candidates the
// least-frequently-used (oldest on tie) entry is evicted. Outputs are bit-identical
// across runs and across optimization/sanitizer builds.
//
// Heap backing
// ------------
// The constructor allocates exactly `kTier0CacheBudgetBytes` (8 MiB) on the heap and
// carves `capacity = budget / sizeof(Entry)` fixed-size entries out of it. No large
// stack object is created, so the header is safe under `ulimit -s 8192`.
//
// Zero-bang policy: this file intentionally contains no exclamation-mark characters;
// all negations use `not` / `not_eq` forms.

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <vector>

namespace dsv41 {
namespace stage_k {

// ============================================================================
// 0. Public constants
// ============================================================================
inline constexpr std::uint32_t kTier0CacheBudgetBytes = 8u * 1024u * 1024u;  // 8 MiB
inline constexpr std::uint32_t kTier0TileRows = 256u;
inline constexpr std::uint32_t kTier0TileCols = 256u;
inline constexpr std::uint32_t kTier0BlockCols = 32u;  // E8-RANS4 scale_u8 granularity
inline constexpr std::uint32_t kTier0TileWords = (kTier0TileRows * kTier0TileCols) / 4u;          // E4M3 words
inline constexpr std::uint32_t kTier0BlockScaleCount = kTier0TileRows * (kTier0TileCols / kTier0BlockCols);
inline constexpr std::uint32_t kTier0MaxOutliersPerTile = 1280u;
inline constexpr std::uint32_t kTier0FreqMax = 0x7FFFFFFFu;

// ============================================================================
// 1. Bit helpers and E4M3 / BF16 / v_perm_b32 primitives
// ============================================================================
inline std::uint32_t tier0_popcount32(std::uint32_t x) noexcept {
    x = x - ((x >> 1u) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2u) & 0x33333333u);
    x = (x + (x >> 4u)) & 0x0F0F0F0Fu;
    return (x * 0x01010101u) >> 24u;
}

inline std::uint32_t tier0_msb32(std::uint32_t x) noexcept {
    std::uint32_t b = 0u;
    while (x > 1u) {
        x >>= 1u;
        ++b;
    }
    return b;
}

inline std::uint32_t tier0_f32_bits(float x) noexcept {
    std::uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

inline float tier0_bits_f32(std::uint32_t u) noexcept {
    float x = 0.0f;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

// Encode a D8-coset code q2 = 2 * q (q a half-integer in [-8.0, +7.5]) as E4M3.
// The E4M3 value is exact for every q2 in [-16, 15].
inline std::uint8_t tier0_e4m3_encode_q2(std::int32_t q2) noexcept {
    if (q2 == 0) return 0x00u;
    const bool neg = q2 < 0;
    const std::uint32_t mag = static_cast<std::uint32_t>(neg ? -q2 : q2);
    const std::uint32_t b = tier0_msb32(mag);            // floor(log2(mag))
    const std::uint32_t e = b + 6u;                      // E4M3 exponent field (bias 7)
    const std::uint32_t m = ((mag << 3u) >> b) - 8u;     // 3-bit mantissa
    return static_cast<std::uint8_t>((neg ? 0x80u : 0x00u) | (e << 3u) | m);
}

// Exact E4M3 -> FP32 for the cached alphabet (all values are exact in FP32).
inline float tier0_e4m3_to_f32(std::uint8_t b) noexcept {
    const bool neg = (b & 0x80u) not_eq 0u;
    const std::uint32_t e = (static_cast<std::uint32_t>(b) >> 3u) & 0x0Fu;
    const std::uint32_t m = static_cast<std::uint32_t>(b) & 0x07u;
    float v = 0.0f;
    if (e == 0u) {
        v = static_cast<float>(m) * (1.0f / 512.0f);
    } else {
        v = static_cast<float>(8u + m) * std::ldexp(1.0f, static_cast<int>(e) - 10);
    }
    return neg ? -v : v;
}

inline float tier0_bf16_to_f32(std::uint16_t b) noexcept {
    const std::uint32_t u = static_cast<std::uint32_t>(b) << 16u;
    return tier0_bits_f32(u);
}

// Scalar model of the gfx906 3-op linear E4M3 -> FP16 bit embedding on a register whose
// E4M3 bytes occupy lanes 1 and 3. The result is the exact FP16 bit pattern of value/256.
inline std::uint32_t tier0_embed3_from_hi(std::uint32_t hi) noexcept {
    return (hi & 0x80008000u) | ((hi & 0x7F007F00u) >> 1u);
}

// Scalar model of v_perm_b32 (src1 supplies byte indices 0..3, src0 supplies 4..7).
inline std::uint32_t tier0_v_perm_b32(std::uint32_t src0, std::uint32_t src1, std::uint32_t sel) noexcept {
    std::uint32_t out = 0u;
    for (std::uint32_t i = 0u; i < 4u; ++i) {
        const std::uint32_t idx = (sel >> (8u * i)) & 0x7u;
        const std::uint32_t byte = (idx < 4u)
                                       ? ((src1 >> (8u * idx)) & 0xFFu)
                                       : ((src0 >> (8u * (idx - 4u))) & 0xFFu);
        out |= byte << (8u * i);
    }
    return out;
}

// Feed four E4M3 bytes packed in `word4` through v_perm_b32 + the 3-op embedding.
// low_pair selects bytes (0, 1); high_pair selects bytes (2, 3). The low 16 bits of the
// result are the FP16 pattern of value(byte_a)/256 and the high 16 bits of value(byte_b)/256.
inline std::uint32_t tier0_e4m3_pair_f16x2(std::uint32_t word4, bool high_pair) noexcept {
    const std::uint32_t sel = high_pair ? 0x03030202u : 0x01010000u;
    return tier0_embed3_from_hi(tier0_v_perm_b32(word4, word4, sel));
}

// General FP16 bit pattern -> FP32 (used to prove the v_perm_b32 embedding is exact).
inline float tier0_f16_bits_to_f32(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16u;
    const std::uint32_t exp = (static_cast<std::uint32_t>(h) >> 10u) & 0x1Fu;
    const std::uint32_t man = static_cast<std::uint32_t>(h) & 0x3FFu;
    std::uint32_t bits = 0u;
    if (exp == 0u) {
        if (man == 0u) {
            bits = sign;
        } else {
            std::uint32_t m = man;
            std::uint32_t k = 0u;
            while ((m & 0x400u) == 0u) {
                m <<= 1u;
                ++k;
            }
            bits = sign | ((103u + k) << 23u) | ((m & 0x3FFu) << 13u);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (man not_eq 0u ? 0x00400000u : 0u);
    } else {
        bits = sign | ((exp + 112u) << 23u) | (man << 13u);
    }
    return tier0_bits_f32(bits);
}

// ============================================================================
// 2. Cache keys, source tiles, views, policy and statistics
// ============================================================================
struct Tier0ExpertKey {
    std::uint32_t layer = 0u;
    std::uint32_t expert = 0u;
    std::uint32_t tile = 0u;
};

inline bool operator==(const Tier0ExpertKey& a, const Tier0ExpertKey& b) noexcept {
    return a.layer == b.layer and a.expert == b.expert and a.tile == b.tile;
}

// Packed E8-RANS4 source tile in the CA-21S D8-coset format:
//   d8_words[row * (cols/8) + w]   : 8 D8-coset values (4.000 bpw)
//   scales_u8[row * (cols/32) + b] : per-row, per-32-column U8 block scale
//   row_max[row]                   : per-row FP32 row maximum
//   col_rms_bf16[col]              : per-column BF16 norm
//   out_off[row]..out_off[row+1]   : sparse even-delta outlier CSR offsets
//   out_items[oi]                  : (code3 << 13) | col13
struct Tier0SourceTile {
    std::uint32_t rows = 0u;
    std::uint32_t cols = 0u;
    const std::uint32_t* d8_words = nullptr;
    const std::uint8_t* scales_u8 = nullptr;
    const float* row_max = nullptr;
    const std::uint16_t* col_rms_bf16 = nullptr;
    const std::uint32_t* out_off = nullptr;
    const std::uint16_t* out_items = nullptr;
    std::uint32_t n_outliers = 0u;
    // Stage L Pass-2c decode-side strided view: a 256x256 tile carved out of a full
    // row-major expert projection. Zero strides preserve the legacy contiguous layout.
    std::uint32_t d8_row_stride_words = 0u;  // 0 -> cols / 8
    std::uint32_t scales_row_stride = 0u;    // 0 -> cols / block_cols
    std::uint32_t col_begin = 0u;            // absolute first column of this tile
    bool filter_outliers_to_cols = false;    // keep only items in [col_begin, col_begin + cols)
};

// Read-only view into a cached pre-unpacked tile. Valid until the next cache mutation.
struct Tier0TileView {
    const std::uint32_t* e4m3_words = nullptr;   // rows * cols / 4 words, 4 E4M3 bytes each
    const float* block_scales = nullptr;         // rows * (cols / 32) FP32 block scales
    const std::uint16_t* col_rms_bf16 = nullptr; // cols BF16 column norms
    const std::uint32_t* out_off = nullptr;      // rows + 1 CSR offsets
    const std::uint16_t* out_items = nullptr;    // n_outliers CSR items
    std::uint32_t n_outliers = 0u;
    std::uint32_t rows = 0u;
    std::uint32_t cols = 0u;
};

// Mutation hooks. The production policy is the default all-false policy; the release
// verifier flips single fields to prove that each check kills its targeted fault.
struct Tier0CachePolicy {
    bool corrupt_coset_bias = false;     // ignore the D8 coset bit (always bias -8.0)
    bool corrupt_e4m3_rounding = false;  // drop the E4M3 mantissa LSB
    bool corrupt_block_scale = false;    // ignore scale_u8 (use 255)
    bool corrupt_outlier_sign = false;   // mirror outlier delta codes
    bool evict_hottest = false;          // LFU sign inverted (evict max frequency)
    bool bypass_cache = false;           // never retain entries (always miss)
};

struct Tier0CacheStats {
    std::uint64_t lookups = 0u;
    std::uint64_t hits = 0u;
    std::uint64_t misses = 0u;
    std::uint64_t inserts = 0u;
    std::uint64_t evictions = 0u;
    std::uint64_t invalid_sources = 0u;
    std::uint64_t clock_second_chances = 0u;
    std::uint64_t lfu_scans = 0u;
    std::uint64_t payload_bytes_served = 0u;
    std::uint64_t source_bytes_avoided = 0u;
};

// ============================================================================
// 3. Fixed-size cache entry (heap-carved)
// ============================================================================
struct Tier0CacheEntry {
    Tier0ExpertKey key{};
    std::uint32_t freq = 0u;
    std::uint64_t last_tick = 0u;
    std::uint8_t valid = 0u;
    std::uint8_t ref_bit = 0u;
    std::uint8_t pad0 = 0u;
    std::uint8_t pad1 = 0u;
    std::uint32_t n_outliers = 0u;
    std::uint32_t e4m3_words[kTier0TileWords];
    float block_scales[kTier0BlockScaleCount];
    std::uint16_t col_rms_bf16[kTier0TileCols];
    std::uint32_t out_off[kTier0TileRows + 1u];
    std::uint16_t out_items[kTier0MaxOutliersPerTile];
};

// ============================================================================
// 4. Tier-0 FP8 hot-expert cache
// ============================================================================
class Tier0Fp8ExpertCache {
public:
    explicit Tier0Fp8ExpertCache(const Tier0CachePolicy& policy = Tier0CachePolicy{})
        : policy_(policy) {
        owned_storage_.reset(new std::uint8_t[kTier0CacheBudgetBytes]);
        storage_ = owned_storage_.get();
        capacity_ = kTier0CacheBudgetBytes / static_cast<std::uint32_t>(sizeof(Tier0CacheEntry));
        entries_ = reinterpret_cast<Tier0CacheEntry*>(storage_);
        for (std::uint32_t i = 0u; i < capacity_; ++i) {
            new (entries_ + i) Tier0CacheEntry();
        }
        reset();
    }

    // Stage L Pass-2c: external-buffer (pinned host / slab-backed) arena. The caller owns
    // `external_storage`; the cache only placement-constructs entries inside it. Device HBM2
    // cannot be dereferenced by the CPU AVX2 decode engine, so the live host path passes a
    // host-accessible slab; a device slab may still be used as a GPU-side mirror.
    Tier0Fp8ExpertCache(void* external_storage, std::size_t external_bytes,
                        const Tier0CachePolicy& policy = Tier0CachePolicy{})
        : policy_(policy) {
        if (external_storage not_eq nullptr and external_bytes >= sizeof(Tier0CacheEntry)) {
            storage_ = static_cast<std::uint8_t*>(external_storage);
            external_ = true;
            capacity_ = static_cast<std::uint32_t>(external_bytes / sizeof(Tier0CacheEntry));
        } else {
            owned_storage_.reset(new std::uint8_t[kTier0CacheBudgetBytes]);
            storage_ = owned_storage_.get();
            external_ = false;
            capacity_ = kTier0CacheBudgetBytes / static_cast<std::uint32_t>(sizeof(Tier0CacheEntry));
        }
        entries_ = reinterpret_cast<Tier0CacheEntry*>(storage_);
        for (std::uint32_t i = 0u; i < capacity_; ++i) {
            new (entries_ + i) Tier0CacheEntry();
        }
        reset();
    }

    ~Tier0Fp8ExpertCache() {
        for (std::uint32_t i = 0u; i < capacity_; ++i) {
            entries_[i].~Tier0CacheEntry();
        }
    }

    Tier0Fp8ExpertCache(const Tier0Fp8ExpertCache&) = delete;
    Tier0Fp8ExpertCache& operator=(const Tier0Fp8ExpertCache&) = delete;
    Tier0Fp8ExpertCache(Tier0Fp8ExpertCache&&) = delete;
    Tier0Fp8ExpertCache& operator=(Tier0Fp8ExpertCache&&) = delete;

    void set_policy(const Tier0CachePolicy& policy) noexcept { policy_ = policy; }
    const Tier0CachePolicy& policy() const noexcept { return policy_; }

    static constexpr std::uint32_t budget_bytes() noexcept { return kTier0CacheBudgetBytes; }
    static constexpr std::uint32_t tile_rows() noexcept { return kTier0TileRows; }
    static constexpr std::uint32_t tile_cols() noexcept { return kTier0TileCols; }
    static constexpr std::uint32_t block_cols() noexcept { return kTier0BlockCols; }
    static constexpr std::uint32_t max_outliers_per_tile() noexcept { return kTier0MaxOutliersPerTile; }

    std::uint32_t capacity() const noexcept { return capacity_; }
    std::uint32_t heap_bytes_allocated() const noexcept {
        return external_ ? 0u : kTier0CacheBudgetBytes;
    }
    bool external_storage() const noexcept { return external_; }
    std::size_t storage_bytes() const noexcept {
        return external_ ? size_t(capacity_) * sizeof(Tier0CacheEntry) : size_t(kTier0CacheBudgetBytes);
    }
    std::uint32_t entry_bytes() const noexcept {
        return static_cast<std::uint32_t>(sizeof(Tier0CacheEntry));
    }
    std::uint64_t logical_clock() const noexcept { return tick_; }
    const Tier0CacheStats& stats() const noexcept { return stats_; }

    // Stage L Pass-2c: swap in a caller-owned external arena (host pinned or mapped slab).
    // Existing entries are discarded deterministically; returns false on an undersized buffer.
    bool attach_external_storage(void* buffer, std::size_t bytes) noexcept {
        if (buffer == nullptr or bytes < sizeof(Tier0CacheEntry)) return false;
        for (std::uint32_t i = 0u; i < capacity_; ++i) entries_[i].~Tier0CacheEntry();
        owned_storage_.reset();
        external_ = true;
        storage_ = static_cast<std::uint8_t*>(buffer);
        capacity_ = static_cast<std::uint32_t>(bytes / sizeof(Tier0CacheEntry));
        entries_ = reinterpret_cast<Tier0CacheEntry*>(storage_);
        for (std::uint32_t i = 0u; i < capacity_; ++i) new (entries_ + i) Tier0CacheEntry();
        reset();
        return true;
    }

    // Decode-side tile lookup: key is (layer, local expert slot, 256x256 tile index).
    bool lookup_decode(std::uint32_t layer, std::uint32_t expert, std::uint32_t tile,
                       const Tier0SourceTile& src, Tier0TileView& out) noexcept {
        return lookup(Tier0ExpertKey{layer, expert, tile}, src, out);
    }

    // Clears all entries and counters while keeping the heap arena.
    void reset() noexcept {
        for (std::uint32_t i = 0u; i < capacity_; ++i) {
            Tier0CacheEntry& e = entries_[i];
            e.valid = 0u;
            e.ref_bit = 0u;
            e.freq = 0u;
            e.last_tick = 0u;
            e.key = Tier0ExpertKey{};
            e.n_outliers = 0u;
        }
        stats_ = Tier0CacheStats{};
        tick_ = 0u;
        hand_ = 0u;
    }

    // Pure hit test; does not touch counters or reference bits.
    bool contains(const Tier0ExpertKey& key) const noexcept {
        for (std::uint32_t i = 0u; i < capacity_; ++i) {
            const Tier0CacheEntry& e = entries_[i];
            if (e.valid not_eq 0u and e.key == key) return true;
        }
        return false;
    }

    // Full lookup. On a hit `src` is not dereferenced; on a miss `src` must describe a
    // valid 256x256 E8-RANS4 tile, which is unpacked into the cache and returned through
    // `out`. Returns true on a hit and false on a miss.
    bool lookup(const Tier0ExpertKey& key, const Tier0SourceTile& src, Tier0TileView& out) noexcept {
        ++stats_.lookups;
        ++tick_;
        for (std::uint32_t i = 0u; i < capacity_; ++i) {
            Tier0CacheEntry& e = entries_[i];
            if (e.valid not_eq 0u and e.key == key) {
                ++stats_.hits;
                e.ref_bit = 1u;
                if (e.freq < kTier0FreqMax) ++e.freq;
                e.last_tick = tick_;
                stats_.payload_bytes_served += uint64_t(kTier0TileWords) * 4u +
                    uint64_t(kTier0BlockScaleCount) * 4u + uint64_t(e.n_outliers) * 2u;
                stats_.source_bytes_avoided += uint64_t(kTier0TileWords) * 2u;
                fill_view(e, out);
                return true;
            }
        }
        if (not valid_source(src)) {
            ++stats_.invalid_sources;
            return false;
        }
        ++stats_.misses;
        const std::uint32_t slot = choose_slot();
        Tier0CacheEntry& e = entries_[slot];
        const bool was_valid = (e.valid not_eq 0u);
        e.key = key;
        e.freq = 1u;
        e.last_tick = tick_;
        e.ref_bit = 1u;
        unpack_into(e, src);
        ++stats_.inserts;
        if (was_valid) ++stats_.evictions;
        if (policy_.bypass_cache) {
            e.valid = 0u;
        } else {
            e.valid = 1u;
        }
        fill_view(e, out);
        return false;
    }

    // Reconstruct one weight from a cached tile view with the exact E8-RANS4 operation
    // order: ((q * sf) * col_rms) plus any sparse even-delta outlier contribution.
    static float reconstruct_weight(const Tier0TileView& v, std::uint32_t row, std::uint32_t col) noexcept {
        const std::uint32_t words_per_row = v.cols / 4u;
        const std::uint32_t wi = row * words_per_row + (col >> 2u);
        const std::uint32_t eb = (v.e4m3_words[wi] >> (8u * (col & 3u))) & 0xFFu;
        const float q = tier0_e4m3_to_f32(static_cast<std::uint8_t>(eb));
        const float sf = v.block_scales[row * (v.cols / kTier0BlockCols) + (col >> 5u)];
        const float cr = tier0_bf16_to_f32(v.col_rms_bf16[col]);
        float w = (q * sf) * cr;
        const std::uint32_t ob = v.out_off[row];
        const std::uint32_t oe = v.out_off[row + 1u];
        for (std::uint32_t oi = ob; oi < oe; ++oi) {
            const std::uint32_t item = static_cast<std::uint32_t>(v.out_items[oi]);
            if ((item & 0x1FFFu) == col) {
                const std::uint32_t code = item >> 13u;
                const float delta = (code < 4u) ? static_cast<float>(static_cast<int>(code) * 2 - 8)
                                                : static_cast<float>(static_cast<int>(code) * 2 - 6);
                w = w + (delta * sf) * cr;
            }
        }
        return w;
    }

    // Fresh E8-RANS4 decode of one weight directly from the packed source tile. This is
    // the reference path the cache must match bit-exactly.
    static float decode_source_weight(const Tier0SourceTile& src, std::uint32_t row, std::uint32_t col) noexcept {
        const std::uint32_t d8_stride = (src.d8_row_stride_words == 0u) ? (src.cols / 8u) : src.d8_row_stride_words;
        const std::uint32_t sc_stride = (src.scales_row_stride == 0u) ? (src.cols / kTier0BlockCols) : src.scales_row_stride;
        const std::uint32_t w = src.d8_words[row * d8_stride + (col >> 3u)];
        const std::uint32_t lane = col & 7u;
        const bool coset = (w & 0x80000000u) not_eq 0u;
        const float bias = coset ? -7.5f : -8.0f;
        std::uint32_t nib = 0u;
        if (lane < 7u) {
            nib = (w >> (4u * lane)) & 0xFu;
        } else {
            const std::uint32_t p = tier0_popcount32(w & 0x01111111u) & 1u;
            nib = (((w >> 28u) & 7u) << 1u) | p;
        }
        const float rmax_inv255 = src.row_max[row] * (1.0f / 255.0f);
        const float sf = static_cast<float>(src.scales_u8[row * sc_stride + (col >> 5u)]) *
                         rmax_inv255;
        const float cr = tier0_bf16_to_f32(src.col_rms_bf16[col]);
        float val = (static_cast<float>(nib) + bias) * sf;
        val *= cr;
        const std::uint32_t ob = src.out_off[row];
        const std::uint32_t oe = src.out_off[row + 1u];
        for (std::uint32_t oi = ob; oi < oe; ++oi) {
            const std::uint32_t item = static_cast<std::uint32_t>(src.out_items[oi]);
            if ((item & 0x1FFFu) == col) {
                const std::uint32_t code = item >> 13u;
                const float delta = (code < 4u) ? static_cast<float>(static_cast<int>(code) * 2 - 8)
                                                : static_cast<float>(static_cast<int>(code) * 2 - 6);
                val = val + (delta * sf) * cr;
            }
        }
        return val;
    }

    // Independent fresh unpack of a whole source tile into E4M3 words and FP32 block
    // scales (no cache state touched). Used by the release verifier for parity.
    static void fresh_unpack(const Tier0SourceTile& src, std::uint32_t* e4m3_words_out,
                             float* block_scales_out) noexcept {
        const Tier0CachePolicy clean{};
        std::uint16_t col_rms[kTier0TileCols];
        std::uint32_t out_off[kTier0TileRows + 1u];
        std::uint16_t out_items[kTier0MaxOutliersPerTile];
        std::uint32_t n_out = 0u;
        unpack_tile_impl(src, clean, e4m3_words_out, block_scales_out, col_rms, out_off,
                         out_items, n_out);
    }

    // FNV-1a digest over the whole arena (keys, policy state and payloads). Deterministic.
    std::uint64_t state_digest() const noexcept {
        std::uint64_t h = 1469598103934665603ULL;
        auto mix = [&h](std::uint64_t v) noexcept {
            h ^= v;
            h *= 1099511628211ULL;
        };
        for (std::uint32_t i = 0u; i < capacity_; ++i) {
            const Tier0CacheEntry& e = entries_[i];
            mix(e.valid);
            mix(e.ref_bit);
            mix(e.key.layer);
            mix(e.key.expert);
            mix(e.key.tile);
            mix(e.freq);
            mix(e.last_tick);
            mix(e.n_outliers);
            if (e.valid not_eq 0u) {
                for (std::uint32_t w = 0u; w < kTier0TileWords; ++w) mix(e.e4m3_words[w]);
                for (std::uint32_t b = 0u; b < kTier0BlockScaleCount; ++b) {
                    mix(static_cast<std::uint64_t>(tier0_f32_bits(e.block_scales[b])));
                }
                for (std::uint32_t c = 0u; c < kTier0TileCols; ++c) mix(e.col_rms_bf16[c]);
                for (std::uint32_t o = 0u; o <= kTier0TileRows; ++o) mix(e.out_off[o]);
                for (std::uint32_t o = 0u; o < e.n_outliers; ++o) mix(e.out_items[o]);
            }
        }
        return h;
    }

private:
    static bool valid_source(const Tier0SourceTile& s) noexcept {
        if (s.rows not_eq kTier0TileRows or s.cols not_eq kTier0TileCols) return false;
        if (s.d8_words == nullptr or s.scales_u8 == nullptr or s.row_max == nullptr or
            s.col_rms_bf16 == nullptr or s.out_off == nullptr) {
            return false;
        }
        const std::uint32_t d8_stride = (s.d8_row_stride_words == 0u) ? (s.cols / 8u) : s.d8_row_stride_words;
        const std::uint32_t sc_stride = (s.scales_row_stride == 0u) ? (s.cols / kTier0BlockCols) : s.scales_row_stride;
        if (d8_stride < s.cols / 8u or sc_stride < s.cols / kTier0BlockCols) return false;
        const std::uint32_t ob = s.out_off[0];
        const std::uint32_t oe = s.out_off[s.rows];
        if (oe < ob) return false;
        const std::uint32_t raw_n = oe - ob;
        if (raw_n > 0u and s.out_items == nullptr) return false;
        if (s.filter_outliers_to_cols) {
            std::uint32_t kept = 0u;
            for (std::uint32_t oi = ob; oi < oe; ++oi) {
                const std::uint32_t col = static_cast<std::uint32_t>(s.out_items[oi]) & 0x1FFFu;
                if (col >= s.col_begin and col < s.col_begin + s.cols) ++kept;
            }
            if (kept > kTier0MaxOutliersPerTile) return false;
        } else {
            if (raw_n > kTier0MaxOutliersPerTile) return false;
            if (raw_n not_eq s.n_outliers) return false;
        }
        return true;
    }

    void fill_view(const Tier0CacheEntry& e, Tier0TileView& out) const noexcept {
        out.e4m3_words = e.e4m3_words;
        out.block_scales = e.block_scales;
        out.col_rms_bf16 = e.col_rms_bf16;
        out.out_off = e.out_off;
        out.out_items = e.out_items;
        out.n_outliers = e.n_outliers;
        out.rows = kTier0TileRows;
        out.cols = kTier0TileCols;
    }

    // Shared unpack kernel: E8-RANS4 D8-coset -> E4M3 + FP32 block scales + CSR outliers.
    static void unpack_tile_impl(const Tier0SourceTile& src, const Tier0CachePolicy& policy,
                                 std::uint32_t* e4m3_words, float* block_scales,
                                 std::uint16_t* col_rms, std::uint32_t* out_off,
                                 std::uint16_t* out_items, std::uint32_t& n_outliers) noexcept {
        const std::uint32_t words_per_row = kTier0TileCols / 8u;
        const std::uint32_t e4_words_per_row = kTier0TileCols / 4u;
        const std::uint32_t blocks_per_row = kTier0TileCols / kTier0BlockCols;
        const std::uint32_t d8_stride = (src.d8_row_stride_words == 0u) ? words_per_row : src.d8_row_stride_words;
        const std::uint32_t sc_stride = (src.scales_row_stride == 0u) ? blocks_per_row : src.scales_row_stride;
        for (std::uint32_t row = 0u; row < kTier0TileRows; ++row) {
            const float rmax_inv255 = src.row_max[row] * (1.0f / 255.0f);
            const std::uint32_t sc_base = row * blocks_per_row;
            for (std::uint32_t blk = 0u; blk < blocks_per_row; ++blk) {
                const float sc = policy.corrupt_block_scale
                                     ? 255.0f
                                     : static_cast<float>(src.scales_u8[row * sc_stride + blk]);
                block_scales[sc_base + blk] = sc * rmax_inv255;
            }
            for (std::uint32_t w = 0u; w < words_per_row; ++w) {
                const std::uint32_t packed = src.d8_words[row * d8_stride + w];
                const bool coset = (packed & 0x80000000u) not_eq 0u;
                // 2 * bias: coset 0 -> -16, coset 1 -> -15.
                const std::int32_t bias2 = (coset and not policy.corrupt_coset_bias) ? -15 : -16;
                const std::uint32_t p = tier0_popcount32(packed & 0x01111111u) & 1u;
                const std::uint32_t n7 = (((packed >> 28u) & 7u) << 1u) | p;
                for (std::uint32_t k = 0u; k < 8u; ++k) {
                    const std::uint32_t nib = (k < 7u) ? ((packed >> (4u * k)) & 0xFu) : n7;
                    const std::int32_t q2 = static_cast<std::int32_t>(2u * nib) + bias2;
                    std::uint8_t eb = tier0_e4m3_encode_q2(q2);
                    if (policy.corrupt_e4m3_rounding) eb = static_cast<std::uint8_t>(eb & 0xFEu);
                    const std::uint32_t col = w * 8u + k;
                    const std::uint32_t wi = row * e4_words_per_row + (col >> 2u);
                    const std::uint32_t sh = 8u * (col & 3u);
                    if ((col & 3u) == 0u) e4m3_words[wi] = 0u;
                    e4m3_words[wi] |= static_cast<std::uint32_t>(eb) << sh;
                }
            }
        }
        for (std::uint32_t c = 0u; c < kTier0TileCols; ++c) col_rms[c] = src.col_rms_bf16[c];
        // Normalize the per-row CSR into tile-local offsets. When the source is a strided
        // 256x256 window of a full projection, out_off values are absolute and outliers are
        // filtered to [col_begin, col_begin + cols) and re-based to tile-local columns.
        std::uint32_t out_idx = 0u;
        for (std::uint32_t r = 0u; r < kTier0TileRows; ++r) {
            out_off[r] = out_idx;
            const std::uint32_t row_ob = src.out_off[r];
            const std::uint32_t row_oe = src.out_off[r + 1u];
            for (std::uint32_t k = row_ob; k < row_oe; ++k) {
                std::uint32_t item = static_cast<std::uint32_t>(src.out_items[k]);
                if (src.filter_outliers_to_cols) {
                    const std::uint32_t col = item & 0x1FFFu;
                    if (col < src.col_begin or col >= src.col_begin + src.cols) continue;
                    item = (item & ~0x1FFFu) | ((col - src.col_begin) & 0x1FFFu);
                }
                if (policy.corrupt_outlier_sign) {
                    const std::uint32_t code = item >> 13u;
                    item = ((7u - code) << 13u) | (item & 0x1FFFu);
                }
                if (out_idx < kTier0MaxOutliersPerTile) out_items[out_idx++] = static_cast<std::uint16_t>(item);
            }
        }
        out_off[kTier0TileRows] = out_idx;
        n_outliers = out_idx;
    }

    void unpack_into(Tier0CacheEntry& e, const Tier0SourceTile& src) noexcept {
        unpack_tile_impl(src, policy_, e.e4m3_words, e.block_scales, e.col_rms_bf16,
                         e.out_off, e.out_items, e.n_outliers);
    }

    // CLOCK second-chance ring with LFU victim selection; free slots are taken first.
    std::uint32_t choose_slot() noexcept {
        for (std::uint32_t i = 0u; i < capacity_; ++i) {
            if (entries_[i].valid == 0u) return i;
        }
        ++stats_.lfu_scans;
        std::uint32_t victim = hand_;
        if (policy_.evict_hottest) {
            for (std::uint32_t step = 1u; step < capacity_; ++step) {
                const std::uint32_t idx = (hand_ + step) % capacity_;
                const Tier0CacheEntry& c = entries_[idx];
                const Tier0CacheEntry& b = entries_[victim];
                if (c.freq > b.freq or (c.freq == b.freq and c.last_tick > b.last_tick)) {
                    victim = idx;
                }
            }
        } else {
            std::uint32_t found = capacity_;
            for (int pass = 0; pass < 2 and found == capacity_; ++pass) {
                for (std::uint32_t step = 0u; step < capacity_; ++step) {
                    const std::uint32_t idx = (hand_ + step) % capacity_;
                    Tier0CacheEntry& c = entries_[idx];
                    if (c.ref_bit not_eq 0u) {
                        c.ref_bit = 0u;
                        ++stats_.clock_second_chances;
                        continue;
                    }
                    if (found == capacity_) {
                        found = idx;
                        continue;
                    }
                    const Tier0CacheEntry& b = entries_[found];
                    if (c.freq < b.freq or (c.freq == b.freq and c.last_tick < b.last_tick)) {
                        found = idx;
                    }
                }
            }
            victim = (found == capacity_) ? hand_ : found;
        }
        hand_ = (victim + 1u) % capacity_;
        return victim;
    }

    Tier0CachePolicy policy_{};
    std::unique_ptr<std::uint8_t[]> owned_storage_;
    std::uint8_t* storage_ = nullptr;
    bool external_ = false;
    Tier0CacheEntry* entries_ = nullptr;
    std::uint32_t capacity_ = 0u;
    std::uint32_t hand_ = 0u;
    std::uint64_t tick_ = 0u;
    Tier0CacheStats stats_{};
};

// ============================================================================
// 5. Tier-0 hot-expert raw blob cache (live decode, host-accessible external slab)
// ============================================================================
// The E8-RANS4 D8-coset expert blob is the exact 0-ULP source of truth. Caching the
// whole expert blob in a bounded external arena lets the 26-core AVX2 decode engine
// serve a hot (layer, local_slot) from the hot arena instead of the 118 GiB DDR4
// AnonHugePages arena. A hit is a byte-identical read (0 ULP, no reconstruction).
// Replacement is deterministic CLOCK second-chance + LFU over a logical tick counter.
struct Tier0BlobStats {
    std::uint64_t lookups = 0u;
    std::uint64_t hits = 0u;
    std::uint64_t misses = 0u;
    std::uint64_t inserts = 0u;
    std::uint64_t evictions = 0u;
    std::uint64_t bytes_served = 0u;
    std::uint64_t bytes_avoided = 0u;
};

class Tier0ExpertBlobCache {
public:
    static constexpr std::uint32_t kMaxExpertBlobBytes = 20u * 1024u * 1024u;

    Tier0ExpertBlobCache() = default;
    Tier0ExpertBlobCache(void* external_storage, std::size_t external_bytes) noexcept {
        (void)attach(external_storage, external_bytes);
    }

    bool attach(void* external_storage, std::size_t external_bytes) noexcept {
        base_ = nullptr;
        bytes_ = 0u;
        entries_.clear();
        probe_keys_.assign(kProbeSlots, 0ULL);
        tick_ = 0u;
        hand_ = 0u;
        stats_ = Tier0BlobStats{};
        if (external_storage == nullptr or external_bytes < kMaxExpertBlobBytes) return false;
        base_ = static_cast<std::uint8_t*>(external_storage);
        bytes_ = external_bytes;
        entries_.assign(external_bytes / kMaxExpertBlobBytes, Entry{});
        return true;
    }

    bool active() const noexcept { return base_ not_eq nullptr and not entries_.empty(); }
    std::uint32_t capacity() const noexcept { return static_cast<std::uint32_t>(entries_.size()); }
    std::size_t storage_bytes() const noexcept { return bytes_; }
    const Tier0BlobStats& stats() const noexcept { return stats_; }
    void reset() noexcept {
        for (auto& e : entries_) e = Entry{};
        for (auto& k : probe_keys_) k = 0ULL;
        stats_ = Tier0BlobStats{};
        tick_ = 0u;
        hand_ = 0u;
    }

    // Marks the start of one routed layer job.  Entries served or inserted during this job
    // are pinned so a later miss in the same job cannot evict a pointer already handed to a
    // worker.  Entries from the previous job become eviction candidates.
    void begin_job() noexcept {
        for (auto& e : entries_) e.pinned = 0u;
    }

    // Returns true on a hit and stores the cached blob pointer in `out_ptr`. On a miss the
    // blob is copied into the cache only after a second observation (two-hit admission), so
    // one-off cold experts do not pay a 20 MiB copy on every miss.  False is returned on a
    // miss so the caller reads the original arena exactly once for this step.
    bool lookup(std::uint32_t layer, std::uint32_t expert, const void* src_blob,
                std::uint32_t blob_bytes, const void** out_ptr) noexcept {
        ++stats_.lookups;
        ++tick_;
        if (out_ptr not_eq nullptr) *out_ptr = nullptr;
        if (not active() or src_blob == nullptr or blob_bytes == 0u or
            blob_bytes > kMaxExpertBlobBytes) {
            return false;
        }
        for (Entry& e : entries_) {
            if (e.valid not_eq 0u and e.layer == layer and e.expert == expert and
                e.bytes == blob_bytes) {
                ++stats_.hits;
                if (e.freq < kTier0FreqMax) ++e.freq;
                e.ref = 1u;
                e.pinned = 1u;
                e.last_tick = tick_;
                if (out_ptr not_eq nullptr) *out_ptr = base_ + size_t(e.slot) * kMaxExpertBlobBytes;
                stats_.bytes_served += blob_bytes;
                stats_.bytes_avoided += blob_bytes;
                return true;
            }
        }
        ++stats_.misses;
        // Two-hit admission: remember the key in a direct-mapped probe table on the first
        // miss; only copy the 18-20 MiB blob on the next miss for the same (layer, expert).
        const std::uint64_t key = (std::uint64_t(layer) << 32u) | std::uint64_t(expert);
        const std::uint64_t tag = key + 1ULL;
        const std::uint64_t mixed = (key ^ (key >> 33u)) * 0xFF51AFD7ED558CCDULL;
        const std::uint32_t probe_idx = static_cast<std::uint32_t>(mixed >> 48u) & (kProbeSlots - 1u);
        const bool admitted = (probe_keys_[probe_idx] == tag);
        if (not admitted) {
            probe_keys_[probe_idx] = tag;
            return false;
        }
        const std::uint32_t n = static_cast<std::uint32_t>(entries_.size());
        std::uint32_t slot = n;
        for (std::uint32_t i = 0u; i < n; ++i) {
            if (entries_[i].valid == 0u) { slot = i; break; }
        }
        if (slot == n) {
            std::uint32_t best = n;
            for (int pass = 0; pass < 2 and best == n; ++pass) {
                for (std::uint32_t step = 0u; step < n; ++step) {
                    const std::uint32_t idx = (hand_ + step) % n;
                    if (entries_[idx].pinned not_eq 0u) continue;
                    if (entries_[idx].ref not_eq 0u) {
                        entries_[idx].ref = 0u;
                        continue;
                    }
                    if (best == n or entries_[idx].freq < entries_[best].freq or
                        (entries_[idx].freq == entries_[best].freq and
                         entries_[idx].last_tick < entries_[best].last_tick)) {
                        best = idx;
                    }
                }
            }
            if (best == n) {
                for (std::uint32_t i = 0u; i < n; ++i) {
                    if (entries_[i].pinned not_eq 0u) continue;
                    if (best == n or entries_[i].freq < entries_[best].freq or
                        (entries_[i].freq == entries_[best].freq and
                         entries_[i].last_tick < entries_[best].last_tick)) {
                        best = i;
                    }
                }
            }
            if (best == n) return false;  // every cache slot is pinned by this job
            slot = best;
            hand_ = (slot + 1u) % n;
            if (entries_[slot].valid not_eq 0u) ++stats_.evictions;
        }
        std::memcpy(base_ + size_t(slot) * kMaxExpertBlobBytes, src_blob, blob_bytes);
        Entry& e = entries_[slot];
        e.valid = 1u;
        e.ref = 1u;
        e.pinned = 1u;
        e.layer = layer;
        e.expert = expert;
        e.bytes = blob_bytes;
        e.freq = 1u;
        e.last_tick = tick_;
        e.slot = slot;
        ++stats_.inserts;
        return false;
    }

private:
    struct Entry {
        std::uint32_t layer = 0u;
        std::uint32_t expert = 0u;
        std::uint32_t bytes = 0u;
        std::uint32_t freq = 0u;
        std::uint32_t slot = 0u;
        std::uint64_t last_tick = 0u;
        std::uint8_t valid = 0u;
        std::uint8_t ref = 0u;
        std::uint8_t pinned = 0u;
        std::uint8_t pad0 = 0u;
        std::uint16_t pad = 0u;
    };
    static constexpr std::uint32_t kProbeSlots = 8192u;
    std::uint8_t* base_ = nullptr;
    std::size_t bytes_ = 0u;
    std::vector<Entry> entries_;
    std::vector<std::uint64_t> probe_keys_;
    std::uint32_t hand_ = 0u;
    std::uint64_t tick_ = 0u;
    Tier0BlobStats stats_{};
};

}  // namespace stage_k
}  // namespace dsv41
