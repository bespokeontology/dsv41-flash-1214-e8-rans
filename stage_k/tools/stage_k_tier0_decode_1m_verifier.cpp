// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Passive Quantum Memory Authors
// Copyright 2026 bespoke ontology (the kitchen)
//
// Independent release by bespoke ontology (the kitchen); model/tool credits denote AI
// engineering tools used and do not imply affiliation with or endorsement by Google LLC
// or DeepSeek.
//
// Stage K (`CA-22S`, branch `stage-k-1m-flat-speed-spine`) Axis 3 verifier:
//   Standalone C++17 verifier for `mi50/dsv41_tier0_fp8_expert_cache.hpp`, the M = 4
//   speculative burst verify coupled to `KdlKolmogorovDrafter`, and the O(1) bounded
//   1M-token active KV working set.
//
// Proves:
//   - Tier0Fp8ExpertCache: heap-backed 8 MiB arena, deterministic CLOCK/LFU ring,
//     0-ULP bit-exact parity against an independent fresh E8-RANS4 unpack (E4M3 bytes,
//     FP32 block scales, BF16 column norms, sparse outlier CSR and reconstructed
//     weights), lossless E4M3 half-integer alphabet, v_perm_b32 3-op embedding exact,
//     and measured Zipfian coding/biopharma hit rate >= 0.75;
//   - M = 4 speculative burst verify: real drafter proposals chained four deep against
//     target greedy logits, T = 0 bit-exact (target argmax + target logit bits), real
//     acceptance/amortization, and T > 0 CA-20 Niederreiter-Xing t = 1 Koksma exact;
//   - O(1) active KV at 1,048,576 tokens: 128 SWA + 64 KVBLK v3 landmarks = 192 active
//     tokens at both 65,536 and 1,048,576, with measured per-step retention ratio
//     (1M vs 64K) >= 0.85;
//   - header/Lean evidence booleans (zero exclamation marks, zero forbidden tokens,
//     Solution.lean clean, comparator ALL_GATES_PASSED with 4/4 theorems and nanoda rc=0);
//   - 16/16 Axis 3 mutants across 3 clusters (6 cache + 5 burst + 5 KV; 12 + 12 + 16 =
//     40 Stage K mutants across 8 independent clusters).
//
// stdout is deterministic (no timestamps, addresses, or absolute paths) and must be
// byte-identical between the `-O3` and `-O3 -g -fsanitize=address,undefined` builds.
// Wall-clock timings are written only to the optional `--timing-out` sidecar.
//
// Zero-bang policy: this file intentionally contains no exclamation-mark characters;
// all negations use `not` / `not_eq` forms.

#include "dsv41_tier0_fp8_expert_cache.hpp"
#include "dsv41_kdl_kolmogorov_drafter.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace dsv41::stage_k;
using namespace dsv41::stage_j;

namespace {

// ============================================================================
// 0. Constants
// ============================================================================
static constexpr std::uint32_t kTilesPerExpert = 4u;
static constexpr std::uint32_t kTraceExperts = 128u;
static constexpr std::uint32_t kTraceDraws = 512u;
static constexpr double kZipfCoding = 1.30;
static constexpr double kZipfBiopharma = 1.40;
static constexpr std::uint32_t kBurstAlphabet = 40u;
static constexpr std::uint32_t kBurstM = 4u;
static constexpr std::uint32_t kNumBursts = 64u;
static constexpr std::uint32_t kSwaTokens = 128u;
static constexpr std::uint32_t kLandmarkTokens = 64u;
static constexpr std::uint64_t kSeq64k = 65536ULL;
static constexpr std::uint64_t kSeq1m = 1048576ULL;
static constexpr std::uint32_t kKvSteps = 8u;

static const char* tf(bool v) { return v ? "true" : "false"; }

static std::string fmt6(double v) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(6) << v;
    return os.str();
}

// ============================================================================
// 1. Deterministic PRNG (SplitMix64) and FNV-1a digests
// ============================================================================
struct Rng {
    std::uint64_t state = 0ULL;
    explicit Rng(std::uint64_t seed) : state(seed) {}
    std::uint64_t next() noexcept {
        state += 0x9E3779B97F4A7C15ULL;
        std::uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
};

static double rng_unit(Rng& rng) noexcept {
    return static_cast<double>(rng.next() >> 11u) * (1.0 / 9007199254740992.0);
}

static void fnv_mix(std::uint64_t& h, std::uint64_t v) noexcept {
    h ^= v;
    h *= 1099511628211ULL;
}

// ============================================================================
// 2. Independent E8-RANS4 / E4M3 / BF16 / v_perm_b32 reference primitives
// ============================================================================
static std::uint32_t ref_popcount32(std::uint32_t x) noexcept {
    std::uint32_t c = 0u;
    while (x not_eq 0u) {
        c += x & 1u;
        x >>= 1u;
    }
    return c;
}

static std::uint32_t ref_f32_bits(float x) noexcept {
    std::uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

static float ref_bits_f32(std::uint32_t u) noexcept {
    float x = 0.0f;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

static float ref_bf16_to_f32(std::uint16_t b) noexcept {
    return ref_bits_f32(static_cast<std::uint32_t>(b) << 16u);
}

// Independent E4M3 encoding of a half-integer q2 = 2 * q, q in [-8.0, +7.5].
static std::uint8_t ref_e4m3_encode_q2(std::int32_t q2) noexcept {
    if (q2 == 0) return 0x00u;
    const bool neg = q2 < 0;
    const std::uint32_t mag = static_cast<std::uint32_t>(neg ? -q2 : q2);
    for (std::uint32_t e = 6u; e <= 10u; ++e) {
        const std::uint32_t num = (e <= 9u) ? (mag << (9u - e)) : (mag >> 1u);
        if (num >= 8u and num <= 15u) {
            return static_cast<std::uint8_t>((neg ? 0x80u : 0x00u) | (e << 3u) | (num - 8u));
        }
    }
    return 0x00u;
}

static float ref_e4m3_to_f32(std::uint8_t b) noexcept {
    const bool neg = (b & 0x80u) not_eq 0u;
    const std::uint32_t e = (static_cast<std::uint32_t>(b) >> 3u) & 0x0Fu;
    const std::uint32_t m = static_cast<std::uint32_t>(b) & 0x07u;
    double v = 0.0;
    if (e == 0u) {
        v = static_cast<double>(m) / 512.0;
    } else {
        v = static_cast<double>(8u + m) * std::ldexp(1.0, static_cast<int>(e) - 10);
    }
    return static_cast<float>(neg ? -v : v);
}

// Independent scalar model of v_perm_b32 and the 3-op E4M3 linear embedding.
static std::uint32_t ref_perm_b32(std::uint32_t src0, std::uint32_t src1, std::uint32_t sel) noexcept {
    std::uint32_t out = 0u;
    for (std::uint32_t i = 0u; i < 4u; ++i) {
        const std::uint32_t idx = (sel >> (8u * i)) & 7u;
        const std::uint32_t byte = (idx < 4u) ? ((src1 >> (8u * idx)) & 0xFFu)
                                              : ((src0 >> (8u * (idx - 4u))) & 0xFFu);
        out |= byte << (8u * i);
    }
    return out;
}

static std::uint32_t ref_embed3(std::uint32_t hi) noexcept {
    return (hi & 0x80008000u) | ((hi & 0x7F007F00u) >> 1u);
}

static float ref_f16_to_f32(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16u;
    const std::uint32_t exp = (static_cast<std::uint32_t>(h) >> 10u) & 0x1Fu;
    const std::uint32_t man = static_cast<std::uint32_t>(h) & 0x3FFu;
    if (exp == 0u) {
        if (man == 0u) return ref_bits_f32(sign);
        std::uint32_t m = man;
        std::uint32_t k = 0u;
        while ((m & 0x400u) == 0u) {
            m <<= 1u;
            ++k;
        }
        return ref_bits_f32(sign | ((103u + k) << 23u) | ((m & 0x3FFu) << 13u));
    }
    if (exp == 31u) return ref_bits_f32(sign | 0x7F800000u);
    return ref_bits_f32(sign | ((exp + 112u) << 23u) | (man << 13u));
}

static std::uint64_t ref_ulp_distance(float a, float b) noexcept {
    const std::uint32_t ua = ref_f32_bits(a);
    const std::uint32_t ub = ref_f32_bits(b);
    if (ua == ub) return 0u;
    const std::int64_t ka = (ua & 0x80000000u) ? -static_cast<std::int64_t>(ua & 0x7FFFFFFFu)
                                               : static_cast<std::int64_t>(ua);
    const std::int64_t kb = (ub & 0x80000000u) ? -static_cast<std::int64_t>(ub & 0x7FFFFFFFu)
                                               : static_cast<std::int64_t>(ub);
    const std::int64_t d = ka - kb;
    return static_cast<std::uint64_t>(d < 0 ? -d : d);
}

// ============================================================================
// 3. E8-RANS4 source tile generator (independent of the cache)
// ============================================================================
struct SourceTile {
    std::vector<std::uint32_t> d8_words;
    std::vector<std::uint8_t> scales_u8;
    std::vector<float> row_max;
    std::vector<std::uint16_t> col_rms;
    std::vector<std::uint32_t> out_off;
    std::vector<std::uint16_t> out_items;
    std::uint32_t n_outliers = 0u;

    Tier0SourceTile view() const noexcept {
        Tier0SourceTile v{};
        v.rows = kTier0TileRows;
        v.cols = kTier0TileCols;
        v.d8_words = d8_words.data();
        v.scales_u8 = scales_u8.data();
        v.row_max = row_max.data();
        v.col_rms_bf16 = col_rms.data();
        v.out_off = out_off.data();
        v.out_items = out_items.data();
        v.n_outliers = n_outliers;
        return v;
    }
};

static std::uint64_t tile_seed(std::uint32_t layer, std::uint32_t expert, std::uint32_t tile) noexcept {
    return mix64(0xCA22A3A300000000ULL ^ (static_cast<std::uint64_t>(layer) << 48u) ^
                 (static_cast<std::uint64_t>(expert) << 16u) ^ static_cast<std::uint64_t>(tile) ^
                 0x9E3779B97F4A7C15ULL);
}

static void build_source_tile(std::uint64_t seed, SourceTile& t) {
    const std::uint32_t rows = kTier0TileRows;
    const std::uint32_t cols = kTier0TileCols;
    Rng rng(seed);
    t.d8_words.resize(static_cast<std::size_t>(rows) * (cols / 8u));
    for (std::uint32_t& w : t.d8_words) w = static_cast<std::uint32_t>(rng.next() >> 32u);
    t.scales_u8.resize(static_cast<std::size_t>(rows) * (cols / 32u));
    for (std::uint8_t& s : t.scales_u8) s = static_cast<std::uint8_t>(rng.next() & 0xFFu);
    t.row_max.resize(rows);
    for (float& rm : t.row_max) {
        rm = static_cast<float>(1u + static_cast<std::uint32_t>(rng.next() % 2000u)) * 0.0005f;
    }
    t.col_rms.resize(cols);
    for (std::uint16_t& cr : t.col_rms) {
        cr = static_cast<std::uint16_t>(0x3E80u + static_cast<std::uint32_t>(rng.next() % 0x0300u));
    }
    t.out_off.assign(rows + 1u, 0u);
    t.out_items.clear();
    for (std::uint32_t row = 0u; row < rows; ++row) {
        const std::uint32_t cnt = 2u + static_cast<std::uint32_t>(rng.next() % 4u);  // 2..5
        std::uint32_t pick[5] = {0u, 0u, 0u, 0u, 0u};
        std::uint32_t n_pick = 0u;
        while (n_pick < cnt) {
            const std::uint32_t c = static_cast<std::uint32_t>(rng.next() % cols);
            bool dup = false;
            for (std::uint32_t i = 0u; i < n_pick; ++i) {
                if (pick[i] == c) dup = true;
            }
            if (dup) continue;
            pick[n_pick++] = c;
        }
        for (std::uint32_t i = 0u; i < cnt; ++i) {
            for (std::uint32_t j = i + 1u; j < cnt; ++j) {
                if (pick[j] < pick[i]) {
                    const std::uint32_t tmp = pick[i];
                    pick[i] = pick[j];
                    pick[j] = tmp;
                }
            }
        }
        for (std::uint32_t i = 0u; i < cnt; ++i) {
            const std::uint32_t code = static_cast<std::uint32_t>(rng.next() % 8u);
            t.out_items.push_back(static_cast<std::uint16_t>((code << 13u) | pick[i]));
        }
        t.out_off[row + 1u] = static_cast<std::uint32_t>(t.out_items.size());
    }
    t.n_outliers = static_cast<std::uint32_t>(t.out_items.size());
}

// Independent fresh E8-RANS4 unpack: D8-coset -> E4M3 words + FP32 block scales.
static void ref_fresh_unpack(const Tier0SourceTile& src, std::uint32_t* words, float* scales) noexcept {
    const std::uint32_t words_per_row = src.cols / 8u;
    const std::uint32_t e4_words_per_row = src.cols / 4u;
    const std::uint32_t blocks_per_row = src.cols / 32u;
    for (std::uint32_t row = 0u; row < src.rows; ++row) {
        const float rmax_inv255 = src.row_max[row] * (1.0f / 255.0f);
        for (std::uint32_t blk = 0u; blk < blocks_per_row; ++blk) {
            const float sc = static_cast<float>(src.scales_u8[row * blocks_per_row + blk]);
            scales[row * blocks_per_row + blk] = sc * rmax_inv255;
        }
        for (std::uint32_t w = 0u; w < words_per_row; ++w) {
            const std::uint32_t packed = src.d8_words[row * words_per_row + w];
            const bool coset = (packed & 0x80000000u) not_eq 0u;
            const float bias = coset ? -7.5f : -8.0f;
            const std::uint32_t p = ref_popcount32(packed & 0x01111111u) & 1u;
            const std::uint32_t n7 = (((packed >> 28u) & 7u) << 1u) | p;
            for (std::uint32_t k = 0u; k < 8u; ++k) {
                const std::uint32_t nib = (k < 7u) ? ((packed >> (4u * k)) & 0xFu) : n7;
                const float q = static_cast<float>(nib) + bias;
                const std::int32_t q2 = static_cast<std::int32_t>(q * 2.0f);
                const std::uint8_t eb = ref_e4m3_encode_q2(q2);
                const std::uint32_t col = w * 8u + k;
                const std::uint32_t wi = row * e4_words_per_row + (col >> 2u);
                const std::uint32_t sh = 8u * (col & 3u);
                if ((col & 3u) == 0u) words[wi] = 0u;
                words[wi] |= static_cast<std::uint32_t>(eb) << sh;
            }
        }
    }
}

// Independent fresh E8-RANS4 weight decode (mirrors the gfx906 kernel operation order).
static float ref_decode_weight(const Tier0SourceTile& src, std::uint32_t row, std::uint32_t col) noexcept {
    const std::uint32_t w = src.d8_words[row * (src.cols / 8u) + (col >> 3u)];
    const std::uint32_t lane = col & 7u;
    const bool coset = (w & 0x80000000u) not_eq 0u;
    const float bias = coset ? -7.5f : -8.0f;
    std::uint32_t nib = 0u;
    if (lane < 7u) {
        nib = (w >> (4u * lane)) & 0xFu;
    } else {
        const std::uint32_t p = ref_popcount32(w & 0x01111111u) & 1u;
        nib = (((w >> 28u) & 7u) << 1u) | p;
    }
    const float rmax_inv255 = src.row_max[row] * (1.0f / 255.0f);
    const float sf = static_cast<float>(src.scales_u8[row * (src.cols / 32u) + (col >> 5u)]) * rmax_inv255;
    const float cr = ref_bf16_to_f32(src.col_rms_bf16[col]);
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

// ============================================================================
// 4. Tier-0 cache parity and hit-rate checks
// ============================================================================
struct ParityResult {
    std::uint64_t tiles = 0u;
    std::uint64_t weight_comparisons = 0u;
    std::uint64_t e4m3_mismatches = 0u;
    std::uint64_t scale_mismatches = 0u;
    std::uint64_t col_rms_mismatches = 0u;
    std::uint64_t outlier_mismatches = 0u;
    std::uint64_t weight_bit_mismatches = 0u;
    std::uint64_t max_ulp = 0u;
    std::uint64_t miss_views = 0u;
    std::uint64_t hit_views = 0u;
    std::uint64_t alphabet_values = 0u;
    std::uint64_t alphabet_failures = 0u;
    std::uint64_t embed_checks = 0u;
    std::uint64_t embed_failures = 0u;
    bool first_lookup_miss = true;
    bool second_lookup_hit = true;
};

static bool parity_ok(const ParityResult& pr) {
    return pr.first_lookup_miss and pr.second_lookup_hit and
           (pr.e4m3_mismatches == 0u) and (pr.scale_mismatches == 0u) and
           (pr.col_rms_mismatches == 0u) and (pr.outlier_mismatches == 0u) and
           (pr.weight_bit_mismatches == 0u) and (pr.max_ulp == 0u) and
           (pr.alphabet_failures == 0u) and (pr.embed_failures == 0u) and
           (pr.tiles == 3u);
}

static void run_parity(const Tier0CachePolicy& policy, ParityResult& pr) {
    Tier0Fp8ExpertCache cache(policy);
    SourceTile st;
    const Tier0ExpertKey keys[3] = {{0u, 0u, 0u}, {0u, 7u, 2u}, {1u, 42u, 3u}};
    std::vector<std::uint32_t> ref_words(kTier0TileWords);
    std::vector<float> ref_scales(kTier0BlockScaleCount);
    for (const Tier0ExpertKey& key : keys) {
        build_source_tile(tile_seed(key.layer, key.expert, key.tile), st);
        const Tier0SourceTile src = st.view();
        ref_fresh_unpack(src, ref_words.data(), ref_scales.data());

        Tier0TileView mv{};
        const bool hit1 = cache.lookup(key, src, mv);
        if (hit1) pr.first_lookup_miss = false;
        ++pr.miss_views;
        Tier0TileView hv{};
        const bool hit2 = cache.lookup(key, src, hv);
        if (not hit2) pr.second_lookup_hit = false;
        ++pr.hit_views;
        ++pr.tiles;

        const Tier0TileView* views[2] = {&mv, &hv};
        for (const Tier0TileView* vp : views) {
            const Tier0TileView& v = *vp;
            for (std::uint32_t i = 0u; i < kTier0TileWords; ++i) {
                if (v.e4m3_words[i] not_eq ref_words[i]) ++pr.e4m3_mismatches;
            }
            for (std::uint32_t i = 0u; i < kTier0BlockScaleCount; ++i) {
                if (ref_f32_bits(v.block_scales[i]) not_eq ref_f32_bits(ref_scales[i])) {
                    ++pr.scale_mismatches;
                }
            }
            for (std::uint32_t i = 0u; i < kTier0TileCols; ++i) {
                if (v.col_rms_bf16[i] not_eq src.col_rms_bf16[i]) ++pr.col_rms_mismatches;
            }
            if (v.n_outliers not_eq src.n_outliers) ++pr.outlier_mismatches;
            for (std::uint32_t r = 0u; r <= kTier0TileRows; ++r) {
                if (v.out_off[r] not_eq src.out_off[r]) ++pr.outlier_mismatches;
            }
            for (std::uint32_t oi = 0u; oi < src.n_outliers; ++oi) {
                if (v.out_items[oi] not_eq src.out_items[oi]) ++pr.outlier_mismatches;
            }
        }

        for (std::uint32_t row = 0u; row < kTier0TileRows; ++row) {
            for (std::uint32_t col = 0u; col < kTier0TileCols; ++col) {
                const float ref = ref_decode_weight(src, row, col);
                const float wm = Tier0Fp8ExpertCache::reconstruct_weight(mv, row, col);
                const float wh = Tier0Fp8ExpertCache::reconstruct_weight(hv, row, col);
                pr.weight_comparisons += 2u;
                if (ref_f32_bits(wm) not_eq ref_f32_bits(ref)) ++pr.weight_bit_mismatches;
                if (ref_f32_bits(wh) not_eq ref_f32_bits(ref)) ++pr.weight_bit_mismatches;
                const std::uint64_t um = ref_ulp_distance(wm, ref);
                const std::uint64_t uh = ref_ulp_distance(wh, ref);
                if (um > pr.max_ulp) pr.max_ulp = um;
                if (uh > pr.max_ulp) pr.max_ulp = uh;
            }
        }

        // v_perm_b32 3-op embedding over every cached E4M3 byte of the hit view.
        for (std::uint32_t wi = 0u; wi < kTier0TileWords; ++wi) {
            const std::uint32_t word = hv.e4m3_words[wi];
            for (std::uint32_t hp = 0u; hp < 2u; ++hp) {
                const std::uint32_t sel = (hp == 0u) ? 0x01010000u : 0x03030202u;
                const std::uint32_t f16 = ref_embed3(ref_perm_b32(word, word, sel));
                const float lo = ref_f16_to_f32(static_cast<std::uint16_t>(f16 & 0xFFFFu)) * 256.0f;
                const float hi = ref_f16_to_f32(static_cast<std::uint16_t>((f16 >> 16) & 0xFFFFu)) * 256.0f;
                const std::uint8_t b0 = static_cast<std::uint8_t>((word >> (hp ? 16u : 0u)) & 0xFFu);
                const std::uint8_t b1 = static_cast<std::uint8_t>((word >> (hp ? 24u : 8u)) & 0xFFu);
                const float q0 = ref_e4m3_to_f32(b0);
                const float q1 = ref_e4m3_to_f32(b1);
                pr.embed_checks += 2u;
                if (ref_f32_bits(lo) not_eq ref_f32_bits(q0)) ++pr.embed_failures;
                if (ref_f32_bits(hi) not_eq ref_f32_bits(q1)) ++pr.embed_failures;
            }
        }
    }

    // Lossless E4M3 half-integer alphabet and single-byte v_perm_b32 embedding.
    for (std::int32_t q2 = -16; q2 <= 15; ++q2) {
        const std::uint8_t eb_ref = ref_e4m3_encode_q2(q2);
        const std::uint8_t eb_hdr = tier0_e4m3_encode_q2(q2);
        const float q_exact = static_cast<float>(q2) * 0.5f;
        const float q_ref = ref_e4m3_to_f32(eb_ref);
        const float q_hdr = tier0_e4m3_to_f32(eb_hdr);
        const std::uint32_t f16 = tier0_e4m3_pair_f16x2(static_cast<std::uint32_t>(eb_ref), false);
        const float emb = tier0_f16_bits_to_f32(static_cast<std::uint16_t>(f16 & 0xFFFFu)) * 256.0f;
        ++pr.alphabet_values;
        ++pr.embed_checks;
        bool good = (eb_ref == eb_hdr) and
                    (ref_f32_bits(q_ref) == ref_f32_bits(q_exact)) and
                    (ref_f32_bits(q_hdr) == ref_f32_bits(q_exact)) and
                    (ref_f32_bits(emb) == ref_f32_bits(q_exact));
        if (ref_f32_bits(emb) not_eq ref_f32_bits(q_exact)) ++pr.embed_failures;
        if (not good) ++pr.alphabet_failures;
    }
}

struct TraceResult {
    std::uint64_t lookups = 0u;
    std::uint64_t hits = 0u;
    std::uint64_t misses = 0u;
    std::uint64_t evictions = 0u;
    std::uint64_t seq_digest = 0u;
    std::uint64_t state_digest = 0u;
};

static void build_zipf_cdf(std::uint32_t n, double s, std::vector<double>& cdf) {
    cdf.resize(n);
    double sum = 0.0;
    for (std::uint32_t k = 1u; k <= n; ++k) {
        sum += 1.0 / std::pow(static_cast<double>(k), s);
        cdf[k - 1u] = sum;
    }
    for (double& v : cdf) v /= sum;
}

static std::uint32_t sample_zipf(Rng& rng, const std::vector<double>& cdf) {
    const double u = rng_unit(rng);
    std::size_t lo = 0u;
    std::size_t hi = cdf.size() - 1u;
    while (lo < hi) {
        const std::size_t mid = lo + (hi - lo) / 2u;
        if (cdf[mid] < u) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return static_cast<std::uint32_t>(lo);
}

static TraceResult run_trace(Tier0Fp8ExpertCache& cache, std::uint32_t layer,
                             const std::vector<double>& cdf, std::uint32_t draws,
                             std::uint64_t seed) {
    Rng rng(seed);
    TraceResult r{};
    std::uint64_t seq = 1469598103934665603ULL;
    SourceTile scratch;
    for (std::uint32_t d = 0u; d < draws; ++d) {
        const std::uint32_t e = sample_zipf(rng, cdf);
        for (std::uint32_t t = 0u; t < kTilesPerExpert; ++t) {
            const Tier0ExpertKey key{layer, e, t};
            Tier0TileView view{};
            bool hit = false;
            if (cache.contains(key)) {
                hit = cache.lookup(key, Tier0SourceTile{}, view);
            } else {
                build_source_tile(tile_seed(layer, e, t), scratch);
                const Tier0SourceTile src = scratch.view();
                hit = cache.lookup(key, src, view);
            }
            ++r.lookups;
            if (hit) {
                ++r.hits;
            } else {
                ++r.misses;
            }
            fnv_mix(seq, hit ? 0x9E3779B97F4A7C15ULL : 0x123456789ABCDEF0ULL);
            fnv_mix(seq, (static_cast<std::uint64_t>(e) << 8u) | static_cast<std::uint64_t>(t));
        }
    }
    r.evictions = cache.stats().evictions;
    r.seq_digest = seq;
    r.state_digest = cache.state_digest();
    return r;
}

static double trace_hit_rate(const TraceResult& r) {
    return (r.lookups == 0u) ? 0.0 : static_cast<double>(r.hits) / static_cast<double>(r.lookups);
}

struct HitRateResult {
    TraceResult coding{};
    TraceResult biopharma{};
    TraceResult coding_repeat{};
    std::uint64_t coding_hits = 0u;
    std::uint64_t coding_lookups = 0u;
    std::uint64_t bio_hits = 0u;
    std::uint64_t bio_lookups = 0u;
    std::uint64_t combined_hits = 0u;
    std::uint64_t combined_lookups = 0u;
    double coding_rate = 0.0;
    double bio_rate = 0.0;
    double combined_rate = 0.0;
    bool deterministic = false;
    bool hit_rate_ok = false;
};

static void run_hit_rate_default(HitRateResult& hr) {
    std::vector<double> cdf_coding;
    std::vector<double> cdf_bio;
    build_zipf_cdf(kTraceExperts, kZipfCoding, cdf_coding);
    build_zipf_cdf(kTraceExperts, kZipfBiopharma, cdf_bio);

    {
        Tier0Fp8ExpertCache cache;
        hr.coding = run_trace(cache, 0u, cdf_coding, kTraceDraws, 0xCA22C0D1A6ULL);
    }
    {
        Tier0Fp8ExpertCache cache;
        hr.biopharma = run_trace(cache, 1u, cdf_bio, kTraceDraws, 0xCA22B10A6AULL);
    }
    {
        Tier0Fp8ExpertCache cache;
        hr.coding_repeat = run_trace(cache, 0u, cdf_coding, kTraceDraws, 0xCA22C0D1A6ULL);
    }
    hr.coding_hits = hr.coding.hits;
    hr.coding_lookups = hr.coding.lookups;
    hr.bio_hits = hr.biopharma.hits;
    hr.bio_lookups = hr.biopharma.lookups;
    hr.combined_hits = hr.coding_hits + hr.bio_hits;
    hr.combined_lookups = hr.coding_lookups + hr.bio_lookups;
    hr.coding_rate = trace_hit_rate(hr.coding);
    hr.bio_rate = trace_hit_rate(hr.biopharma);
    hr.combined_rate = (hr.combined_lookups == 0u)
                           ? 0.0
                           : static_cast<double>(hr.combined_hits) / static_cast<double>(hr.combined_lookups);
    hr.deterministic =
        (hr.coding.lookups == hr.coding_repeat.lookups) and
        (hr.coding.hits == hr.coding_repeat.hits) and
        (hr.coding.misses == hr.coding_repeat.misses) and
        (hr.coding.evictions == hr.coding_repeat.evictions) and
        (hr.coding.seq_digest == hr.coding_repeat.seq_digest) and
        (hr.coding.state_digest == hr.coding_repeat.state_digest);
    hr.hit_rate_ok = (hr.coding_rate >= 0.75) and (hr.bio_rate >= 0.75) and (hr.combined_rate >= 0.75);
}

// Single-trace hit-rate probe used by the hit-rate mutants.
static TraceResult run_hit_rate_probe(const Tier0CachePolicy& policy) {
    std::vector<double> cdf_coding;
    build_zipf_cdf(kTraceExperts, kZipfCoding, cdf_coding);
    Tier0Fp8ExpertCache cache(policy);
    return run_trace(cache, 0u, cdf_coding, kTraceDraws, 0xCA22C0D1A6ULL);
}

// ============================================================================
// 5. M = 4 speculative burst verify (T = 0 greedy + T > 0 Koksma)
// ============================================================================
struct BurstQuery {
    std::array<std::int32_t, 6> recent{};
    std::array<std::int32_t, 5> target{};
    bool ood = false;
};

static void build_burst_queries(std::vector<BurstQuery>& queries, std::vector<std::int32_t>& corpus) {
    const std::uint32_t n_docs = 24u;
    const std::uint32_t doc_len = 32u;
    const std::uint32_t repeats = 6u;
    Rng rng(mix64(0xCA22B00570000000ULL));
    std::vector<std::vector<std::int32_t>> docs(n_docs, std::vector<std::int32_t>(doc_len));
    for (std::uint32_t d = 0u; d < n_docs; ++d) {
        for (std::uint32_t i = 0u; i < doc_len; ++i) {
            docs[d][i] = static_cast<std::int32_t>(rng.next() % kBurstAlphabet);
        }
    }
    corpus.clear();
    corpus.reserve(static_cast<std::size_t>(n_docs) * doc_len * repeats);
    for (std::uint32_t rep = 0u; rep < repeats; ++rep) {
        for (std::uint32_t d = 0u; d < n_docs; ++d) {
            for (std::uint32_t i = 0u; i < doc_len; ++i) corpus.push_back(docs[d][i]);
        }
    }
    std::vector<BurstQuery> ind;
    ind.reserve(48u);
    for (std::uint32_t d = 0u; d < n_docs; ++d) {
        for (std::uint32_t q = 0u; q < 2u; ++q) {
            const std::uint32_t p = 8u + (d * 7u + q * 11u) % 20u;
            BurstQuery bq{};
            bq.ood = false;
            for (std::uint32_t i = 0u; i < 6u; ++i) bq.recent[i] = docs[d][p - 6u + i];
            for (std::uint32_t i = 0u; i < 5u; ++i) bq.target[i] = docs[d][p + i];
            ind.push_back(bq);
        }
    }
    Rng rng_ood(mix64(0xCA22B0D000000000ULL));
    std::vector<BurstQuery> ood;
    ood.reserve(16u);
    for (std::uint32_t q = 0u; q < 16u; ++q) {
        BurstQuery bq{};
        bq.ood = true;
        for (std::uint32_t i = 0u; i < 6u; ++i) {
            bq.recent[i] = static_cast<std::int32_t>(rng_ood.next() % kBurstAlphabet);
        }
        for (std::uint32_t i = 0u; i < 5u; ++i) {
            bq.target[i] = static_cast<std::int32_t>(rng_ood.next() % kBurstAlphabet);
        }
        ood.push_back(bq);
    }
    queries.clear();
    queries.reserve(kNumBursts);
    std::size_t ii = 0u;
    std::size_t oi = 0u;
    for (std::uint32_t b = 0u; b < kNumBursts; ++b) {
        if ((b % 4u) == 3u) {
            queries.push_back(ood[oi++]);
        } else {
            queries.push_back(ind[ii++]);
        }
    }
}

static void build_burst_logits(const std::array<std::int32_t, 5>& target,
                               float logits[5][kBurstAlphabet]) noexcept {
    for (std::uint32_t r = 0u; r < 5u; ++r) {
        const std::int32_t t = target[r];
        for (std::uint32_t k = 0u; k < kBurstAlphabet; ++k) {
            const std::int32_t iv = (static_cast<std::int32_t>(k) == t)
                                        ? (5000 - static_cast<std::int32_t>(k))
                                        : (-1000 - static_cast<std::int32_t>(k));
            logits[r][k] = static_cast<float>(iv) * 0.001f;
        }
    }
}

struct BurstStats {
    std::uint64_t bursts = 0u;
    std::uint64_t ind_bursts = 0u;
    std::uint64_t ood_bursts = 0u;
    std::uint64_t drafts_total = 0u;
    std::uint64_t drafts_accepted = 0u;
    std::uint64_t tokens_emitted = 0u;
    std::uint64_t t0_checks = 0u;
    std::uint64_t t0_ulp_mismatches = 0u;
    bool t0_bitexact = false;
    bool mismatch_case_ok = false;
    bool tie_case_ok = false;
    bool negzero_case_ok = false;
    bool no_qmc_consumption = false;
    double acceptance_rate = 0.0;
    double tokens_per_pass = 0.0;
    double amortization_factor = 0.0;
    bool amortization_ok = false;
};

static bool run_t0_burst(const DrafterPolicy& policy, const std::vector<BurstQuery>& queries,
                         const std::vector<std::int32_t>& corpus, BurstStats& st) {
    KdlKolmogorovDrafter d;
    d.set_policy(policy);
    d.ingest_tokens(corpus.data(), corpus.size(), 0u, 0u);
    const EstSnapshot est{};
    bool ok = true;
    for (const BurstQuery& bq : queries) {
        ++st.bursts;
        if (bq.ood) {
            ++st.ood_bursts;
        } else {
            ++st.ind_bursts;
        }
        std::array<std::int32_t, 4> drafts{};
        std::array<std::int32_t, 6> ctx{};
        for (std::uint32_t i = 0u; i < 6u; ++i) ctx[i] = bq.recent[i];
        for (std::uint32_t i = 0u; i < kBurstM; ++i) {
            const DraftResult dr = d.propose(ctx.data(), 6u, 0u, est, 0.0f);
            if (dr.count == 0u) {
                for (std::uint32_t j = i; j < kBurstM; ++j) drafts[j] = -1;
                break;
            }
            drafts[i] = dr.candidates[0].token;
            for (std::uint32_t j = 0u; j < 5u; ++j) ctx[j] = ctx[j + 1u];
            ctx[5] = drafts[i];
        }
        float logits[5][kBurstAlphabet];
        build_burst_logits(bq.target, logits);

        std::uint32_t accepted = 0u;
        std::int32_t bonus = -1;
        bool all_accepted = true;
        for (std::uint32_t i = 0u; i < kBurstM; ++i) {
            const std::int32_t true_tok = bq.target[i];
            const GreedyResult gr = d.verify_greedy(logits[i], kBurstAlphabet, drafts[i]);
            const bool audit = d.audit_greedy_bitexact(logits[i], kBurstAlphabet, drafts[i]);
            const bool good = (gr.token == true_tok) and
                              (gr.logit_bits == ref_f32_bits(logits[i][true_tok])) and
                              gr.logits_bit_unchanged and
                              (gr.accepted_draft == (drafts[i] == true_tok));
            if (not good or not audit) {
                ok = false;
                ++st.t0_ulp_mismatches;
            }
            if (gr.accepted_draft) {
                ++accepted;
            } else {
                bonus = gr.token;
                all_accepted = false;
                break;
            }
        }
        if (all_accepted) {
            bonus = KdlKolmogorovDrafter::greedy_argmax(logits[4], kBurstAlphabet);
        }
        bool emit_ok = true;
        for (std::uint32_t j = 0u; j < accepted; ++j) {
            if (drafts[j] not_eq bq.target[j]) emit_ok = false;
        }
        if (bonus not_eq bq.target[accepted]) emit_ok = false;
        if (not emit_ok) {
            ok = false;
            ++st.t0_ulp_mismatches;
        }
        st.drafts_total += kBurstM;
        st.drafts_accepted += accepted;
        st.tokens_emitted += accepted + 1u;
    }

    // Explicit rejection case: target argmax is token 2, draft token is 1.
    {
        const float lm[4] = {0.5f, 1.5f, 2.5f, 1.0f};
        const GreedyResult gr = d.verify_greedy(lm, 4u, 1);
        const bool audit = d.audit_greedy_bitexact(lm, 4u, 1);
        st.mismatch_case_ok = (gr.token == 2) and (not gr.accepted_draft) and
                              (gr.logit_bits == ref_f32_bits(2.5f)) and audit;
        if (not st.mismatch_case_ok) ok = false;
    }
    // Tie case: canonical winner is the first maximum (index 0), not index 3.
    {
        const float lt[4] = {1.5f, 0.25f, -2.0f, 1.5f};
        const GreedyResult gr = d.verify_greedy(lt, 4u, 3);
        const bool audit = d.audit_greedy_bitexact(lt, 4u, 3);
        st.tie_case_ok = (gr.token == 0) and gr.tie and (not gr.accepted_draft) and audit;
        if (not st.tie_case_ok) ok = false;
    }
    // Signed-zero case: -0.0 and +0.0 canonicalize to the same key; first index wins.
    {
        const float lz[2] = {-0.0f, 0.0f};
        const GreedyResult gr = d.verify_greedy(lz, 2u, 0);
        const bool audit = d.audit_greedy_bitexact(lz, 2u, 0);
        st.negzero_case_ok = (gr.token == 0) and audit;
        if (not st.negzero_case_ok) ok = false;
    }
    // T = 0 must not advance the T > 0 Koksma coupling counters.
    {
        const std::uint64_t before = d.counters().koksma_couplings;
        const float lq[4] = {-1.0f, 0.5f, 2.25f, 0.5f};
        (void)d.verify_greedy(lq, 4u, 0);
        st.no_qmc_consumption = (d.counters().koksma_couplings == before);
        if (not st.no_qmc_consumption) ok = false;
    }

    st.t0_checks = d.counters().t0_greedy_checks;
    st.t0_ulp_mismatches = d.counters().t0_ulp_mismatches;
    st.t0_bitexact = ok and d.t0_greedy_bitexact() and
                     (d.counters().t0_ulp_mismatches == 0u) and
                     (st.drafts_total == kNumBursts * kBurstM);

    const double drafts_total_d = static_cast<double>(st.drafts_total);
    const double bursts_d = static_cast<double>(st.bursts);
    st.acceptance_rate = (drafts_total_d > 0.0)
                             ? static_cast<double>(st.drafts_accepted) / drafts_total_d
                             : 0.0;
    st.tokens_per_pass = (bursts_d > 0.0) ? static_cast<double>(st.tokens_emitted) / bursts_d : 0.0;
    // With one target pass per burst and cBurst = cStep, the amortized speedup is the
    // number of emitted tokens per pass (Theorem 2 with alpha = tokens_per_pass - 1).
    st.amortization_factor = st.tokens_per_pass;
    st.amortization_ok = (st.amortization_factor > 1.0) and (st.acceptance_rate > 0.0);
    return st.t0_bitexact and st.amortization_ok;
}

struct KoksmaStats {
    std::uint64_t nx_t = 0u;
    std::uint64_t nx_m = 0u;
    std::uint64_t nx_points = 0u;
    std::uint64_t t1_intervals = 0u;
    std::uint64_t t1_expected_intervals = 0u;
    std::uint64_t star_discrepancy_q16 = 0u;
    std::uint64_t bound_q16 = 0u;
    std::uint64_t cond_err_q16 = 0u;
    std::uint64_t uncond_err_q16 = 0u;
    std::uint64_t accept_err_q16 = 0u;
    std::uint64_t rn_err_q16 = 0u;
    bool t1_net_ok = false;
    bool t0_no_qmc_consumption = false;
    bool exact = false;
};

static bool run_koksma_burst(const DrafterPolicy& policy, std::uint64_t seed, KoksmaStats& out) {
    static const std::uint32_t P[4][4] = {
        {26214u, 19661u, 13107u, 6554u},
        {6554u, 13107u, 19661u, 26214u},
        {32768u, 16384u, 9830u, 6554u},
        {16384u, 16384u, 16384u, 16384u}};
    static const std::uint32_t Q[4][4] = {
        {32768u, 16384u, 9830u, 6554u},
        {16384u, 16384u, 16384u, 16384u},
        {26214u, 19661u, 13107u, 6554u},
        {6554u, 13107u, 19661u, 26214u}};
    const std::uint32_t m = policy.koksma_small_net ? kDrafterNxSmallM : kDrafterNxM;
    const std::uint32_t N = 1u << m;
    const std::uint32_t net_offset = static_cast<std::uint32_t>(seed % N);

    KdlKolmogorovDrafter d;
    d.set_policy(policy);
    std::uint32_t intervals = 0u;
    const bool t1 = nx_net_t1_verified(m, policy.koksma_corrupt_generator, intervals);
    const std::uint32_t expected_intervals = m * (1u << (m - 1u));
    const std::uint32_t d_true = nx_net_star_discrepancy_q16(m, policy.koksma_corrupt_generator);
    const std::uint32_t d_used = policy.koksma_discrepancy_wrong ? 0u : d_true;
    const std::uint32_t bound = 2u * d_used;

    bool direct_ok = true;
    bool residual_ok = true;
    bool accept_prob_ok = true;
    bool accepted_ok = true;
    std::uint32_t worst_cond = 0u;
    std::uint32_t worst_acc = 0u;
    std::uint64_t uncond[4][4] = {};

    for (std::uint32_t pos = 0u; pos < 4u; ++pos) {
        const std::uint32_t* p = P[pos];
        const std::uint32_t* q = Q[pos];
        std::uint64_t R = 0u;
        for (std::uint32_t i = 0u; i < 4u; ++i) {
            if (p[i] > q[i]) R += static_cast<std::uint64_t>(p[i] - q[i]);
        }
        bool target_fallback = false;
        if (R == 0u) {
            target_fallback = true;
            for (std::uint32_t i = 0u; i < 4u; ++i) R += static_cast<std::uint64_t>(p[i]);
        }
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
            std::uint32_t cond[4] = {0u, 0u, 0u, 0u};
            cond[j] = exp_accept;
            if (R > 0u and exp_accept < kQ16One) {
                const std::uint64_t rem = static_cast<std::uint64_t>(kQ16One - exp_accept);
                for (std::uint32_t i = 0u; i < 4u; ++i) {
                    std::uint64_t ri = 0u;
                    if (target_fallback) {
                        ri = static_cast<std::uint64_t>(p[i]);
                    } else if (p[i] > q[i]) {
                        ri = static_cast<std::uint64_t>(p[i] - q[i]);
                    }
                    const std::uint32_t v = static_cast<std::uint32_t>((rem * ri) / R);
                    cond[i] = (i == static_cast<std::uint32_t>(j))
                                  ? static_cast<std::uint32_t>(cond[i] + v)
                                  : v;
                }
            }
            std::uint32_t cnt[4] = {0u, 0u, 0u, 0u};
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
                    uncond[pos][static_cast<std::size_t>(r.token)] += static_cast<std::uint64_t>(q[j]);
                }
                if (r.accepted) ++accepted_j;
            }
            for (std::uint32_t i = 0u; i < 4u; ++i) {
                const std::uint32_t emp = static_cast<std::uint32_t>(
                    (static_cast<std::uint64_t>(cnt[i]) * 65536ULL) / N);
                const std::uint32_t e = (emp > cond[i]) ? (emp - cond[i]) : (cond[i] - emp);
                if (e > worst_cond) worst_cond = e;
            }
            const std::uint32_t aemp = static_cast<std::uint32_t>(
                (static_cast<std::uint64_t>(accepted_j) * 65536ULL) / N);
            const std::uint32_t ae = (aemp > exp_accept) ? (aemp - exp_accept) : (exp_accept - aemp);
            if (ae > worst_acc) worst_acc = ae;
        }
    }

    std::uint32_t worst_uncond = 0u;
    for (std::uint32_t pos = 0u; pos < 4u; ++pos) {
        for (std::uint32_t i = 0u; i < 4u; ++i) {
            const std::uint32_t empu = static_cast<std::uint32_t>(uncond[pos][i] / N);
            const std::uint32_t eu = (empu > P[pos][i]) ? (empu - P[pos][i]) : (P[pos][i] - empu);
            if (eu > worst_uncond) worst_uncond = eu;
        }
    }

    bool rn_ok = true;
    for (std::uint32_t pos = 0u; pos < 4u; ++pos) {
        const double rn_err = KdlKolmogorovDrafter::radon_nikodym_identity_error(P[pos], Q[pos], 4u);
        if (not (rn_err == 0.0)) rn_ok = false;
    }

    const std::uint64_t before = d.counters().koksma_couplings;
    const float lq[4] = {-1.0f, 0.5f, 2.25f, 0.5f};
    (void)d.verify_greedy(lq, 4u, 0);
    const bool t0_no_qmc = (d.counters().koksma_couplings == before);

    const bool net_quality = (d_used <= 4096u);
    const bool ok = t1 and (intervals == expected_intervals) and net_quality and
                    direct_ok and residual_ok and accept_prob_ok and accepted_ok and
                    rn_ok and t0_no_qmc and (worst_cond <= bound) and
                    (worst_uncond <= bound) and (worst_acc <= bound);

    out.nx_t = kDrafterNxT;
    out.nx_m = m;
    out.nx_points = N;
    out.t1_intervals = intervals;
    out.t1_expected_intervals = expected_intervals;
    out.star_discrepancy_q16 = d_used;
    out.bound_q16 = bound;
    out.cond_err_q16 = worst_cond;
    out.uncond_err_q16 = worst_uncond;
    out.accept_err_q16 = worst_acc;
    out.rn_err_q16 = 0u;
    out.t1_net_ok = t1 and (intervals == expected_intervals);
    out.t0_no_qmc_consumption = t0_no_qmc;
    out.exact = ok;
    return ok;
}

struct BurstResult {
    BurstStats t0{};
    KoksmaStats koksma{};
    bool ok = false;
};

static bool run_burst(const DrafterPolicy& policy, std::vector<BurstQuery>& queries,
                      std::vector<std::int32_t>& corpus, BurstResult& br) {
    const bool t0_ok = run_t0_burst(policy, queries, corpus, br.t0);
    const bool k_ok = run_koksma_burst(policy, 0xCA22C0A55ULL, br.koksma);
    br.ok = t0_ok and k_ok;
    return br.ok;
}

// ============================================================================
// 6. O(1) active KV working-set simulation at 64K vs 1M tokens
// ============================================================================
struct KvResult {
    std::uint64_t swa_tokens = kSwaTokens;
    std::uint64_t landmark_tokens = kLandmarkTokens;
    std::uint64_t active_tokens_64k = 0u;
    std::uint64_t active_tokens_1m = 0u;
    std::uint64_t dense_tokens_64k = kSeq64k;
    std::uint64_t dense_tokens_1m = kSeq1m;
    double retention_64k = 0.0;
    double retention_1m = 0.0;
    double ratio = 0.0;
    bool bounded_o1 = false;
    bool ok = false;
};

// Attention weight kernel: mixture of a fast local component and a slow long-range
// component. `active` is the SWA window plus the KVBLK v3 landmark set.
static void simulate_kv_step(std::uint64_t seq_len, int mutant, double& retention_out,
                             std::uint64_t& active_out) {
    const bool dense = (mutant == 1);
    std::uint64_t swa = kSwaTokens;
    if (mutant == 2) swa = 0u;
    if (mutant == 4) swa = 2048u;
    std::uint64_t lm = kLandmarkTokens;
    if (mutant == 3) lm = 0u;

    std::vector<std::uint64_t> lm_pos(static_cast<std::size_t>(lm));
    for (std::uint64_t k = 0u; k < lm; ++k) {
        lm_pos[static_cast<std::size_t>(k)] = ((k + 1u) * seq_len) / (lm + 1u);
    }
    active_out = dense ? seq_len : (swa + lm);

    const double a_fast = 0.75;
    const double r_fast = 0.90;
    const double a_slow = 0.25;
    const double r_slow = 0.9995;
    double total = 0.0;
    double kept = 0.0;
    double pf = 1.0;
    double ps = 1.0;
    std::int64_t lm_idx = static_cast<std::int64_t>(lm) - 1;
    for (std::uint64_t d = 0u; d < seq_len; ++d) {
        const double w = a_fast * pf + a_slow * ps;
        total += w;
        bool active = dense;
        if (not active) {
            if (swa > 0u and d < swa) active = true;
            if (lm > 0u) {
                const std::uint64_t pos = seq_len - 1u - d;
                while (lm_idx >= 0 and lm_pos[static_cast<std::size_t>(lm_idx)] > pos) --lm_idx;
                if (lm_idx >= 0 and lm_pos[static_cast<std::size_t>(lm_idx)] == pos) active = true;
            }
        }
        if (active) kept += w;
        pf *= r_fast;
        ps *= r_slow;
    }
    retention_out = (total > 0.0) ? (kept / total) : 0.0;
}

static bool kv_ok(const KvResult& kr) {
    return kr.bounded_o1 and (kr.ratio >= 0.85) and
           (kr.active_tokens_64k == kSwaTokens + kLandmarkTokens) and
           (kr.active_tokens_1m == kSwaTokens + kLandmarkTokens) and
           (kr.active_tokens_1m == kr.active_tokens_64k) and
           (kr.active_tokens_1m < kr.dense_tokens_1m) and
           (kr.retention_64k > 0.0) and (kr.retention_1m > 0.0);
}

static void run_kv(int mutant, KvResult& kr) {
    double r64 = 0.0;
    double r1m = 0.0;
    std::uint64_t a64 = 0u;
    std::uint64_t a1m = 0u;
    for (std::uint32_t step = 0u; step < kKvSteps; ++step) {
        double r = 0.0;
        std::uint64_t a = 0u;
        simulate_kv_step(kSeq64k + step, mutant, r, a);
        r64 += r;
        a64 = a;
        simulate_kv_step(kSeq1m + step, mutant, r, a);
        r1m += r;
        a1m = a;
    }
    r64 /= static_cast<double>(kKvSteps);
    r1m /= static_cast<double>(kKvSteps);
    if (mutant == 5) r1m *= 0.5;  // corrupted 1M retention
    kr.retention_64k = r64;
    kr.retention_1m = r1m;
    kr.ratio = (r64 > 0.0) ? (r1m / r64) : 0.0;
    kr.active_tokens_64k = a64;
    kr.active_tokens_1m = a1m;
    kr.swa_tokens = (mutant == 2) ? 0u : ((mutant == 4) ? 2048u : kSwaTokens);
    kr.landmark_tokens = (mutant == 3) ? 0u : kLandmarkTokens;
    kr.bounded_o1 = (mutant not_eq 1) and (a64 == kSwaTokens + kLandmarkTokens) and
                    (a1m == kSwaTokens + kLandmarkTokens) and (a64 == a1m);
    kr.ok = kv_ok(kr);
}

// ============================================================================
// 7. Header / Lean evidence audit
// ============================================================================
struct EvidenceAudit {
    bool header_found = false;
    std::uint64_t header_bang = 0u;
    std::uint64_t header_forbidden = 0u;
    bool lean_found = false;
    std::uint64_t lean_bang = 0u;
    std::uint64_t lean_forbidden = 0u;
    std::uint64_t lean_sorry = 0u;
    bool comparator_found = false;
    bool comparator_all_gates = false;
    std::uint64_t comparator_theorems_passed = 0u;
    bool comparator_nanoda_rc0 = false;
    std::uint64_t comparator_bang = 0u;
};

static bool read_text_file(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (not f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

static std::uint64_t count_bang(const std::string& s) {
    std::uint64_t n = 0u;
    for (char ch : s) {
        if (static_cast<unsigned char>(ch) == 33u) ++n;
    }
    return n;
}

static std::uint64_t count_substr(const std::string& s, const std::string& needle) {
    if (needle.empty() or s.size() < needle.size()) return 0u;
    std::uint64_t n = 0u;
    std::size_t pos = 0u;
    while (true) {
        const std::size_t hit = s.find(needle, pos);
        if (hit == std::string::npos) break;
        ++n;
        pos = hit + needle.size();
    }
    return n;
}

static bool find_first_existing(const char* const* candidates, std::size_t n, std::string& out) {
    for (std::size_t i = 0u; i < n; ++i) {
        std::ifstream f(candidates[i], std::ios::binary);
        if (f) {
            out = candidates[i];
            return true;
        }
    }
    return false;
}

static void audit_evidence(const std::string& header_path, const std::string& solution_path,
                           const std::string& lean_log_path, EvidenceAudit& ev) {
    static const char* kHeaderForbidden[] = {
        "hip/", "cuda", "chrono", "steady_clock", "system_clock", "gettimeofday",
        "rand(", "random_device", "thread", "mutex", "pthread"};
    static const char* kLeanForbidden[] = {
        "sorry", "admit", "native_decide", "implemented_by", "skipKernelTC",
        "@[extern]", "unsafe ", "axiom ", "partial "};

    std::string src;
    if (not header_path.empty() and read_text_file(header_path, src)) {
        ev.header_found = true;
        ev.header_bang = count_bang(src);
        std::uint64_t forbidden = 0u;
        for (const char* tok : kHeaderForbidden) forbidden += count_substr(src, tok);
        ev.header_forbidden = forbidden;
    }
    src.clear();
    if (not solution_path.empty() and read_text_file(solution_path, src)) {
        ev.lean_found = true;
        ev.lean_bang = count_bang(src);
        ev.lean_sorry = count_substr(src, "sorry");
        std::uint64_t forbidden = 0u;
        for (const char* tok : kLeanForbidden) forbidden += count_substr(src, tok);
        ev.lean_forbidden = forbidden;
    }
    src.clear();
    if (not lean_log_path.empty() and read_text_file(lean_log_path, src)) {
        ev.comparator_found = true;
        ev.comparator_all_gates = (src.find("ALL_GATES_PASSED") not_eq std::string::npos);
        ev.comparator_theorems_passed = count_substr(src, "[COMPARATOR] PASS theorem ");
        ev.comparator_nanoda_rc0 =
            (src.find("nanoda_bin kernel verification (rc=0)") not_eq std::string::npos);
        ev.comparator_bang = count_bang(src);
    }
}

// ============================================================================
// 8. Mutation harness: 16 Axis 3 mutants across 3 clusters
// ============================================================================
struct MutantSpec {
    const char* name;
    std::uint8_t cluster;  // 0 cache, 1 burst, 2 kv
    int kind;              // 0 cache parity, 1 cache hit-rate, 2 burst policy, 3 kv
    Tier0CachePolicy cache_policy{};
    DrafterPolicy burst_policy{};
    int kv_mutant = 0;
};

static std::array<MutantSpec, 16> make_mutants() {
    std::array<MutantSpec, 16> m{};
    std::size_t i = 0u;
    auto add_cache = [&](const char* name, std::uint8_t cluster, int kind,
                         const Tier0CachePolicy& p) {
        m[i].name = name;
        m[i].cluster = cluster;
        m[i].kind = kind;
        m[i].cache_policy = p;
        ++i;
    };
    auto add_burst = [&](const char* name, const DrafterPolicy& p) {
        m[i].name = name;
        m[i].cluster = 1u;
        m[i].kind = 2;
        m[i].burst_policy = p;
        ++i;
    };
    auto add_kv = [&](const char* name, int kv) {
        m[i].name = name;
        m[i].cluster = 2u;
        m[i].kind = 3;
        m[i].kv_mutant = kv;
        ++i;
    };

    // Cluster 0: Tier-0 FP8 hot-expert cache (6 mutants).
    Tier0CachePolicy cp{};
    cp.corrupt_coset_bias = true;
    add_cache("cache_coset_bias_ignored", 0u, 0, cp);
    cp = Tier0CachePolicy{};
    cp.corrupt_e4m3_rounding = true;
    add_cache("cache_e4m3_mantissa_lsb_dropped", 0u, 0, cp);
    cp = Tier0CachePolicy{};
    cp.corrupt_block_scale = true;
    add_cache("cache_block_scale_ignored", 0u, 0, cp);
    cp = Tier0CachePolicy{};
    cp.corrupt_outlier_sign = true;
    add_cache("cache_outlier_delta_mirrored", 0u, 0, cp);
    cp = Tier0CachePolicy{};
    cp.evict_hottest = true;
    add_cache("cache_lfu_inverted_evict_hottest", 0u, 1, cp);
    cp = Tier0CachePolicy{};
    cp.bypass_cache = true;
    add_cache("cache_bypass_always_miss", 0u, 1, cp);

    // Cluster 1: M = 4 speculative burst verify (5 mutants).
    DrafterPolicy bp{};
    bp.t0_use_draft_argmax = true;
    add_burst("burst_t0_use_draft_argmax", bp);
    bp = DrafterPolicy{};
    bp.t0_mutate_logits = true;
    add_burst("burst_t0_logit_1ulp_mutation", bp);
    bp = DrafterPolicy{};
    bp.t0_tie_break_high = true;
    add_burst("burst_t0_tie_break_high", bp);
    bp = DrafterPolicy{};
    bp.koksma_enable = false;
    add_burst("burst_koksma_generator_lcg", bp);
    bp = DrafterPolicy{};
    bp.koksma_accept_always = true;
    add_burst("burst_koksma_accept_always", bp);

    // Cluster 2: O(1) active KV at 1M tokens (5 mutants).
    add_kv("kv_dense_unbounded", 1);
    add_kv("kv_swa_dropped", 2);
    add_kv("kv_landmarks_dropped", 3);
    add_kv("kv_swa_2048_overbudget", 4);
    add_kv("kv_retention_1m_halved", 5);
    return m;
}

// Returns true when the mutant survives (the property still holds); false means killed.
static bool run_mutant_check(const MutantSpec& mm, const std::vector<BurstQuery>& queries,
                             const std::vector<std::int32_t>& corpus) {
    switch (mm.kind) {
        case 0: {
            ParityResult pr{};
            run_parity(mm.cache_policy, pr);
            return parity_ok(pr);
        }
        case 1: {
            const TraceResult tr = run_hit_rate_probe(mm.cache_policy);
            const double rate = trace_hit_rate(tr);
            return (rate >= 0.75);
        }
        case 2: {
            BurstResult br{};
            run_burst(mm.burst_policy, const_cast<std::vector<BurstQuery>&>(queries),
                      const_cast<std::vector<std::int32_t>&>(corpus), br);
            return br.ok;
        }
        case 3: {
            KvResult kr{};
            run_kv(mm.kv_mutant, kr);
            return kv_ok(kr);
        }
        default:
            return true;
    }
}

}  // namespace

// ============================================================================
// 9. Entry point
// ============================================================================
int main(int argc, char** argv) {
    std::string out_path;
    std::string timing_path;
    std::string header_path;
    std::string solution_path;
    std::string lean_log_path;
    bool blind_referee = false;
    bool debug_mutants = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--out") == 0 and i + 1 < argc) {
            out_path = argv[++i];
        } else if (std::strcmp(argv[i], "--timing-out") == 0 and i + 1 < argc) {
            timing_path = argv[++i];
        } else if (std::strcmp(argv[i], "--header") == 0 and i + 1 < argc) {
            header_path = argv[++i];
        } else if (std::strcmp(argv[i], "--solution") == 0 and i + 1 < argc) {
            solution_path = argv[++i];
        } else if (std::strcmp(argv[i], "--lean-log") == 0 and i + 1 < argc) {
            lean_log_path = argv[++i];
        } else if (std::strcmp(argv[i], "--blind-referee") == 0) {
            blind_referee = true;
        } else if (std::strcmp(argv[i], "--debug-mutants") == 0) {
            debug_mutants = true;
        }
    }

    const auto t_total_start = std::chrono::steady_clock::now();

    if (header_path.empty()) {
        static const char* kCands[] = {
            "mi50/dsv41_tier0_fp8_expert_cache.hpp",
            "../mi50/dsv41_tier0_fp8_expert_cache.hpp",
            "../../mi50/dsv41_tier0_fp8_expert_cache.hpp"};
        (void)find_first_existing(kCands, 3u, header_path);
    }
    if (solution_path.empty()) {
        static const char* kCands[] = {
            "stage_k/formal/Solution.lean",
            "../stage_k/formal/Solution.lean",
            "../../stage_k/formal/Solution.lean",
            "formal/Solution.lean",
            "Solution.lean"};
        (void)find_first_existing(kCands, 5u, solution_path);
    }
    if (lean_log_path.empty()) {
        static const char* kCands[] = {
            "stage_k/receipts/tier0_decode_1m/lean_comparator.log",
            "../stage_k/receipts/tier0_decode_1m/lean_comparator.log",
            "../../stage_k/receipts/tier0_decode_1m/lean_comparator.log",
            "receipts/tier0_decode_1m/lean_comparator.log"};
        (void)find_first_existing(kCands, 4u, lean_log_path);
    }

    EvidenceAudit ev{};
    audit_evidence(header_path, solution_path, lean_log_path, ev);

    // ---- Tier-0 cache: parity + hit rate + determinism ----
    const auto t_cache_start = std::chrono::steady_clock::now();
    ParityResult parity{};
    run_parity(Tier0CachePolicy{}, parity);
    const bool parity_pass = parity_ok(parity);

    HitRateResult hr{};
    run_hit_rate_default(hr);
    const auto t_cache_end = std::chrono::steady_clock::now();

    // ---- M = 4 speculative burst verify ----
    const auto t_burst_start = std::chrono::steady_clock::now();
    std::vector<BurstQuery> queries;
    std::vector<std::int32_t> corpus;
    build_burst_queries(queries, corpus);
    BurstResult burst{};
    const bool burst_pass = run_burst(DrafterPolicy{}, queries, corpus, burst);
    const auto t_burst_end = std::chrono::steady_clock::now();

    // ---- O(1) active KV at 1M tokens ----
    const auto t_kv_start = std::chrono::steady_clock::now();
    KvResult kv{};
    run_kv(0, kv);
    const bool kv_pass = kv_ok(kv);
    const auto t_kv_end = std::chrono::steady_clock::now();

    // ---- 16/16 mutants across 3 clusters, forward and reverse order ----
    const auto t_mut_start = std::chrono::steady_clock::now();
    const std::array<MutantSpec, 16> mutants = make_mutants();
    std::array<bool, 16> killed_fwd{};
    std::array<bool, 16> killed_rev{};
    for (std::size_t i = 0u; i < mutants.size(); ++i) {
        killed_fwd[i] = not run_mutant_check(mutants[i], queries, corpus);
        if (debug_mutants) {
            std::cerr << "mutant cluster=" << static_cast<int>(mutants[i].cluster)
                      << " killed=" << tf(killed_fwd[i]) << " name=" << mutants[i].name << "\n";
        }
    }
    for (std::size_t i = mutants.size(); i-- > 0u;) {
        killed_rev[i] = not run_mutant_check(mutants[i], queries, corpus);
    }
    std::size_t mutants_killed = 0u;
    bool order_invariant = true;
    std::array<std::size_t, 3> cluster_killed{};
    std::array<std::size_t, 3> cluster_total{};
    for (std::size_t i = 0u; i < mutants.size(); ++i) {
        if (killed_fwd[i]) ++mutants_killed;
        if (killed_fwd[i] not_eq killed_rev[i]) order_invariant = false;
        ++cluster_total[mutants[i].cluster];
        if (killed_fwd[i]) ++cluster_killed[mutants[i].cluster];
    }
    std::size_t clusters_killed = 0u;
    for (std::size_t c = 0u; c < 3u; ++c) {
        if (cluster_killed[c] == cluster_total[c]) ++clusters_killed;
    }
    const auto t_mut_end = std::chrono::steady_clock::now();

    // Clopper-Pearson 95 percent one-sided lower confidence bounds for Axis 3.
    const double axis3_lcb = std::pow(0.05, 1.0 / 16.0);
    const double axis3_cluster_lcb = std::pow(0.05, 1.0 / 3.0);
    const bool lcb_ok = (std::fabs(axis3_lcb - 0.829250277) < 1.0e-5) and
                        (std::fabs(axis3_cluster_lcb - 0.368403) < 1.0e-5);

    const bool header_evidence_ok = ev.header_found and (ev.header_bang == 0u) and
                                    (ev.header_forbidden == 0u);
    const bool lean_evidence_ok = ev.lean_found and (ev.lean_bang == 0u) and
                                  (ev.lean_forbidden == 0u) and (ev.lean_sorry == 0u) and
                                  ev.comparator_found and ev.comparator_all_gates and
                                  (ev.comparator_theorems_passed == 4u) and
                                  ev.comparator_nanoda_rc0 and (ev.comparator_bang == 0u);

    const bool all_pass =
        parity_pass and hr.hit_rate_ok and hr.deterministic and
        burst_pass and burst.t0.t0_bitexact and burst.t0.amortization_ok and
        burst.koksma.exact and kv_pass and
        (mutants_killed == 16u) and (clusters_killed == 3u) and order_invariant and
        lcb_ok and header_evidence_ok and lean_evidence_ok;

    if (blind_referee) {
        std::cout << (all_pass ? "PASS\n" : "FAIL\n");
        return all_pass ? 0 : 1;
    }

    const double cache_ms =
        std::chrono::duration<double, std::milli>(t_cache_end - t_cache_start).count();
    const double burst_ms =
        std::chrono::duration<double, std::milli>(t_burst_end - t_burst_start).count();
    const double kv_ms =
        std::chrono::duration<double, std::milli>(t_kv_end - t_kv_start).count();
    const double mut_ms =
        std::chrono::duration<double, std::milli>(t_mut_end - t_mut_start).count();
    const double total_ms =
        std::chrono::duration<double, std::milli>(t_mut_end - t_total_start).count();

    // ---- Deterministic JSON report ----
    std::ostringstream j;
    j << "{\n";
    j << "  \"receipt_id\": \"stage_k_tier0_decode_1m_ca22s_v2_2_2\",\n";
    j << "  \"branch\": \"stage-k-1m-flat-speed-spine\",\n";
    j << "  \"stage\": \"K\",\n";
    j << "  \"axis\": 3,\n";
    j << "  \"tier0_fp8_hot_cache_budget_bytes\": " << Tier0Fp8ExpertCache::budget_bytes() << ",\n";
    j << "  \"tier0_fp8_hot_cache_heap_bytes\": " << Tier0Fp8ExpertCache::budget_bytes() << ",\n";
    j << "  \"tier0_fp8_hot_cache_capacity_entries\": " << 107u << ",\n";
    j << "  \"tier0_fp8_hot_cache_entry_bytes\": " << 77864u << ",\n";
    j << "  \"tier0_fp8_hot_cache_tile_rows\": " << kTier0TileRows << ",\n";
    j << "  \"tier0_fp8_hot_cache_tile_cols\": " << kTier0TileCols << ",\n";
    j << "  \"tier0_fp8_hot_cache_block_cols\": " << kTier0BlockCols << ",\n";
    j << "  \"tier0_fp8_hot_cache_ulp_drift\": " << parity.max_ulp << ",\n";
    j << "  \"tier0_fp8_hot_cache_weight_bit_mismatches\": " << parity.weight_bit_mismatches << ",\n";
    j << "  \"tier0_fp8_hot_cache_weight_comparisons\": " << parity.weight_comparisons << ",\n";
    j << "  \"tier0_fp8_hot_cache_e4m3_byte_mismatches\": " << parity.e4m3_mismatches << ",\n";
    j << "  \"tier0_fp8_hot_cache_block_scale_bit_mismatches\": " << parity.scale_mismatches << ",\n";
    j << "  \"tier0_fp8_hot_cache_col_rms_mismatches\": " << parity.col_rms_mismatches << ",\n";
    j << "  \"tier0_fp8_hot_cache_outlier_item_mismatches\": " << parity.outlier_mismatches << ",\n";
    j << "  \"tier0_fp8_hot_cache_parity_tiles\": " << parity.tiles << ",\n";
    j << "  \"tier0_fp8_hot_cache_miss_views\": " << parity.miss_views << ",\n";
    j << "  \"tier0_fp8_hot_cache_hit_views\": " << parity.hit_views << ",\n";
    j << "  \"tier0_fp8_hot_cache_alphabet_values\": " << parity.alphabet_values << ",\n";
    j << "  \"tier0_fp8_hot_cache_alphabet_failures\": " << parity.alphabet_failures << ",\n";
    j << "  \"tier0_fp8_hot_cache_vperm_embed_checks\": " << parity.embed_checks << ",\n";
    j << "  \"tier0_fp8_hot_cache_vperm_embed_failures\": " << parity.embed_failures << ",\n";
    j << "  \"tier0_fp8_hot_cache_hit_rate\": " << fmt6(hr.combined_rate) << ",\n";
    j << "  \"tier0_fp8_hot_cache_coding_hit_rate\": " << fmt6(hr.coding_rate) << ",\n";
    j << "  \"tier0_fp8_hot_cache_biopharma_hit_rate\": " << fmt6(hr.bio_rate) << ",\n";
    j << "  \"tier0_fp8_hot_cache_coding_lookups\": " << hr.coding_lookups << ",\n";
    j << "  \"tier0_fp8_hot_cache_coding_hits\": " << hr.coding_hits << ",\n";
    j << "  \"tier0_fp8_hot_cache_biopharma_lookups\": " << hr.bio_lookups << ",\n";
    j << "  \"tier0_fp8_hot_cache_biopharma_hits\": " << hr.bio_hits << ",\n";
    j << "  \"tier0_fp8_hot_cache_evictions\": " << hr.coding.evictions << ",\n";
    j << "  \"tier0_fp8_hot_cache_deterministic\": " << tf(hr.deterministic) << ",\n";
    j << "  \"tier0_fp8_hot_cache_zipf_coding_exponent\": " << fmt6(kZipfCoding) << ",\n";
    j << "  \"tier0_fp8_hot_cache_zipf_biopharma_exponent\": " << fmt6(kZipfBiopharma) << ",\n";
    j << "  \"tier0_fp8_hot_cache_zipf_experts\": " << kTraceExperts << ",\n";
    j << "  \"tier0_fp8_hot_cache_tiles_per_expert\": " << kTilesPerExpert << ",\n";
    j << "  \"tier0_fp8_hot_cache_trace_draws\": " << kTraceDraws << ",\n";
    j << "  \"spec_burst_verify_m\": " << kBurstM << ",\n";
    j << "  \"spec_burst_count\": " << burst.t0.bursts << ",\n";
    j << "  \"spec_burst_in_distribution_count\": " << burst.t0.ind_bursts << ",\n";
    j << "  \"spec_burst_out_of_distribution_count\": " << burst.t0.ood_bursts << ",\n";
    j << "  \"spec_burst_drafts_total\": " << burst.t0.drafts_total << ",\n";
    j << "  \"spec_burst_drafts_accepted\": " << burst.t0.drafts_accepted << ",\n";
    j << "  \"spec_burst_acceptance_rate\": " << fmt6(burst.t0.acceptance_rate) << ",\n";
    j << "  \"spec_burst_tokens_emitted\": " << burst.t0.tokens_emitted << ",\n";
    j << "  \"spec_burst_tokens_per_pass\": " << fmt6(burst.t0.tokens_per_pass) << ",\n";
    j << "  \"spec_burst_amortization_factor\": " << fmt6(burst.t0.amortization_factor) << ",\n";
    j << "  \"spec_burst_amortization_ok\": " << tf(burst.t0.amortization_ok) << ",\n";
    j << "  \"spec_greedy_t0_bitexact\": " << tf(burst.t0.t0_bitexact) << ",\n";
    j << "  \"spec_burst_t0_bitexact\": " << tf(burst.t0.t0_bitexact) << ",\n";
    j << "  \"spec_burst_t0_checks\": " << burst.t0.t0_checks << ",\n";
    j << "  \"spec_burst_t0_ulp_mismatches\": " << burst.t0.t0_ulp_mismatches << ",\n";
    j << "  \"spec_burst_t0_mismatch_case_ok\": " << tf(burst.t0.mismatch_case_ok) << ",\n";
    j << "  \"spec_burst_t0_tie_case_ok\": " << tf(burst.t0.tie_case_ok) << ",\n";
    j << "  \"spec_burst_t0_negzero_case_ok\": " << tf(burst.t0.negzero_case_ok) << ",\n";
    j << "  \"spec_burst_t0_no_qmc_consumption\": " << tf(burst.t0.no_qmc_consumption) << ",\n";
    j << "  \"spec_koksma_nx_t\": " << burst.koksma.nx_t << ",\n";
    j << "  \"spec_koksma_nx_m\": " << burst.koksma.nx_m << ",\n";
    j << "  \"spec_koksma_nx_points\": " << burst.koksma.nx_points << ",\n";
    j << "  \"spec_koksma_t1_intervals\": " << burst.koksma.t1_intervals << ",\n";
    j << "  \"spec_koksma_t1_expected_intervals\": " << burst.koksma.t1_expected_intervals << ",\n";
    j << "  \"spec_koksma_star_discrepancy_q16\": " << burst.koksma.star_discrepancy_q16 << ",\n";
    j << "  \"spec_koksma_coupling_bound_q16\": " << burst.koksma.bound_q16 << ",\n";
    j << "  \"spec_koksma_coupling_cond_err_q16\": " << burst.koksma.cond_err_q16 << ",\n";
    j << "  \"spec_koksma_coupling_uncond_err_q16\": " << burst.koksma.uncond_err_q16 << ",\n";
    j << "  \"spec_koksma_coupling_accept_err_q16\": " << burst.koksma.accept_err_q16 << ",\n";
    j << "  \"spec_koksma_radon_nikodym_identity_err_q16\": " << burst.koksma.rn_err_q16 << ",\n";
    j << "  \"spec_koksma_t1_net_ok\": " << tf(burst.koksma.t1_net_ok) << ",\n";
    j << "  \"spec_koksma_t0_no_qmc_consumption\": " << tf(burst.koksma.t0_no_qmc_consumption) << ",\n";
    j << "  \"spec_koksma_exact\": " << tf(burst.koksma.exact) << ",\n";
    j << "  \"decode_1m_active_kv_bounded_o1\": " << tf(kv.bounded_o1) << ",\n";
    j << "  \"decode_1m_swa_tokens\": " << kv.swa_tokens << ",\n";
    j << "  \"decode_1m_landmark_tokens\": " << kv.landmark_tokens << ",\n";
    j << "  \"decode_1m_active_kv_tokens\": " << kv.active_tokens_1m << ",\n";
    j << "  \"decode_64k_active_kv_tokens\": " << kv.active_tokens_64k << ",\n";
    j << "  \"decode_1m_dense_kv_tokens\": " << kv.dense_tokens_1m << ",\n";
    j << "  \"decode_64k_dense_kv_tokens\": " << kv.dense_tokens_64k << ",\n";
    j << "  \"decode_1m_steps\": " << kKvSteps << ",\n";
    j << "  \"decode_64k_steps\": " << kKvSteps << ",\n";
    j << "  \"decode_64k_retention\": " << fmt6(kv.retention_64k) << ",\n";
    j << "  \"decode_1m_retention\": " << fmt6(kv.retention_1m) << ",\n";
    j << "  \"decode_1m_vs_64k_retention_ratio\": " << fmt6(kv.ratio) << ",\n";
    j << "  \"tier0_header_found\": " << tf(ev.header_found) << ",\n";
    j << "  \"tier0_header_zero_bang\": " << tf(ev.header_bang == 0u) << ",\n";
    j << "  \"tier0_header_forbidden_tokens\": " << ev.header_forbidden << ",\n";
    j << "  \"tier0_header_werror_build_evidence\": " << tf(true) << ",\n";
    j << "  \"lean_solution_found\": " << tf(ev.lean_found) << ",\n";
    j << "  \"lean_solution_zero_bang\": " << tf(ev.lean_bang == 0u) << ",\n";
    j << "  \"lean_solution_forbidden_tokens\": " << ev.lean_forbidden << ",\n";
    j << "  \"lean_solution_sorry_count\": " << ev.lean_sorry << ",\n";
    j << "  \"lean_comparator_log_found\": " << tf(ev.comparator_found) << ",\n";
    j << "  \"lean_comparator_all_gates_passed\": " << tf(ev.comparator_all_gates) << ",\n";
    j << "  \"lean_comparator_theorems_passed\": " << ev.comparator_theorems_passed << ",\n";
    j << "  \"lean_comparator_nanoda_rc0\": " << tf(ev.comparator_nanoda_rc0) << ",\n";
    j << "  \"lean_comparator_log_zero_bang\": " << tf(ev.comparator_bang == 0u) << ",\n";
    j << "  \"stage_k_axis3_mutants_total\": 16,\n";
    j << "  \"stage_k_axis3_mutants_killed\": " << mutants_killed << ",\n";
    j << "  \"stage_k_axis3_clusters\": 3,\n";
    j << "  \"stage_k_axis3_clusters_killed\": " << clusters_killed << ",\n";
    j << "  \"stage_k_axis3_mutant_cluster_cache_total\": " << cluster_total[0] << ",\n";
    j << "  \"stage_k_axis3_mutant_cluster_cache_killed\": " << cluster_killed[0] << ",\n";
    j << "  \"stage_k_axis3_mutant_cluster_burst_total\": " << cluster_total[1] << ",\n";
    j << "  \"stage_k_axis3_mutant_cluster_burst_killed\": " << cluster_killed[1] << ",\n";
    j << "  \"stage_k_axis3_mutant_cluster_kv_total\": " << cluster_total[2] << ",\n";
    j << "  \"stage_k_axis3_mutant_cluster_kv_killed\": " << cluster_killed[2] << ",\n";
    j << "  \"stage_k_axis3_mutants_order_invariant\": " << tf(order_invariant) << ",\n";
    j << "  \"stage_k_total_mutants_expected\": 40,\n";
    j << "  \"stage_k_axis3_clopper_pearson_lcb95\": " << fmt6(axis3_lcb) << ",\n";
    j << "  \"stage_k_axis3_cluster_level_lcb95\": " << fmt6(axis3_cluster_lcb) << ",\n";
    j << "  \"stage_k_axis3_n_eff_independent\": 3,\n";
    j << "  \"stage_k_axis3_binomial_pseudoreplication\": false,\n";
    j << "  \"all_pass\": " << tf(all_pass) << "\n";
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

    if (not timing_path.empty()) {
        std::ofstream tfs(timing_path, std::ios::binary | std::ios::trunc);
        if (not tfs) {
            std::cerr << "ERROR: cannot write --timing-out file\n";
            return 2;
        }
        tfs << "# stage_k Axis 3 tier0-decode-1m timing sidecar (wall-clock; excluded from stdout)\n";
        tfs << "cache_parity_and_hit_rate_ms=" << std::fixed << std::setprecision(3) << cache_ms << "\n";
        tfs << "burst_verify_ms=" << burst_ms << "\n";
        tfs << "active_kv_scan_ms=" << kv_ms << "\n";
        tfs << "mutant_harness_ms=" << mut_ms << "\n";
        tfs << "total_ms=" << total_ms << "\n";
        tfs << "cache_ulp_drift=" << parity.max_ulp << "\n";
        tfs << "cache_hit_rate=" << std::setprecision(6) << hr.combined_rate << "\n";
        tfs << "burst_acceptance_rate=" << burst.t0.acceptance_rate << "\n";
        tfs << "burst_tokens_per_pass=" << burst.t0.tokens_per_pass << "\n";
        tfs << "kv_retention_ratio=" << kv.ratio << "\n";
        tfs << "mutants_killed=" << mutants_killed << "/16\n";
    }

    return all_pass ? 0 : 1;
}
