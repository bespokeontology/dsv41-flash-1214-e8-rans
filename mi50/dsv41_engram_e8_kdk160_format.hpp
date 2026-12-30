// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 bespoke ontology (the kitchen)
//
// Wave 15 Pass 5 (CA-25): Permanent On-Disk Two-Sided SO(256) + E8-KDK160
// Engram Binary Shard Format ("DS41EGK1", 4,096 B page-aligned header,
// 160 B/row = 5.000 bpw, 32-byte AVX2 / 16-byte GPU dwordx4 aligned).
//
// Zero-bang policy: intentionally contains zero 0x21 or 0x40 bytes.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace dsv41 {

static constexpr char     kEngramKdk160Magic[8] = {'D', 'S', '4', '1', 'E', 'G', 'K', '1'};
static constexpr uint32_t kEngramKdk160Version  = 1u;
static constexpr uint32_t kEngramKdk160RowBytes = 160u;
static constexpr size_t   kEngramKdk160HdrBytes = 4096u;
static constexpr size_t   kEngramKdk160RankTokBytes = 8u * 160u;  // 1,280 B/tok/rank (3.20x smaller than BF16)

struct alignas(32) EngramE8Kdk160Row {
    uint32_t d8_words[32];          // 128 B (offsets 0..127): 32 canonical w15 32-bit Gosset E8 coset words
    uint16_t subband_scale_f16[8];  //  16 B (offsets 128..143): 8 IEEE FP16 scales (1 per 32 rotated dims)
    uint16_t koksma_outliers[8];    //  16 B (offsets 144..159): lo=idx8 (0..255), hi=int8 q8 (-127..+127)
};
static_assert(sizeof(EngramE8Kdk160Row) == 160u, "EngramE8Kdk160Row must be exactly 160 bytes");
static_assert(offsetof(EngramE8Kdk160Row, d8_words) == 0u, "d8_words offset");
static_assert(offsetof(EngramE8Kdk160Row, subband_scale_f16) == 128u, "subband_scale_f16 offset");
static_assert(offsetof(EngramE8Kdk160Row, koksma_outliers) == 144u, "koksma_outliers offset");

struct EngramE8Kdk160Header {
    char     magic[8];              // "DS41EGK1"
    uint32_t version;               // 1
    uint32_t layer_id;              // 1 or 14
    uint64_t total_rows;            // 384006168 (L1) or 384016682 (L14)
    uint64_t row_start;             // starting global row in table
    uint64_t shard_rows;            // number of rows stored in this shard
    uint32_t row_bytes;             // 160
    uint32_t num_heads;             // 24
    uint32_t shard_index;           // 0..num_shards-1
    uint32_t num_shards;            // 6 (or 1 for monolithic)
    uint64_t head_offsets[24];      // 192 B: exact per-head global row offsets
    uint64_t head_primes[24];       // 192 B: exact per-head prime lengths
    double   min_head_sqnr_db;
    double   mean_head_sqnr_db;
    double   max_linf_err;
    double   mean_cosine;
    uint8_t  sha256_u_matrices[32]; // SHA-256 of 24 x 256 x 256 FP64 SO(256) gauge blob
    uint8_t  reserved[4096u - 504u];
};
static_assert(sizeof(EngramE8Kdk160Header) == 4096u, "EngramE8Kdk160Header must be exactly 4096 bytes");

inline bool is_valid_engram_kdk160_header(const EngramE8Kdk160Header& h) noexcept {
    return (std::memcmp(h.magic, kEngramKdk160Magic, 8u) == 0) and
           (h.version == kEngramKdk160Version) and
           (h.row_bytes == kEngramKdk160RowBytes) and
           (h.num_heads == 24u) and
           (h.shard_rows > 0ULL) and
           (h.row_start + h.shard_rows <= h.total_rows);
}

inline uint16_t kdk160_f32_to_fp16(float x) noexcept {
    if (x == 0.0f) return 0u;
    uint32_t u = 0u;
    std::memcpy(&u, &x, 4u);
    const uint32_t sgn = (u >> 16u) & 0x8000u;
    const int exp32 = static_cast<int>((u >> 23u) & 0xFFu) - 127;
    const uint32_t mant = u & 0x7FFFFFu;
    if (exp32 > 15) return static_cast<uint16_t>(sgn | 0x7BFFu);
    if (exp32 < -14) {
        const int shift = -14 - exp32;
        if (shift > 10) return static_cast<uint16_t>(sgn);
        const uint32_t sub = (0x800000u | mant) >> static_cast<unsigned>(13 + shift);
        return static_cast<uint16_t>(sgn | (sub & 0x3FFu));
    }
    uint32_t e16 = static_cast<uint32_t>(exp32 + 15);
    uint32_t m10 = (mant + 0xFFFu + ((mant >> 13u) & 1u)) >> 13u;
    if (m10 >= 0x400u) {
        m10 = 0u;
        ++e16;
        if (e16 >= 31u) return static_cast<uint16_t>(sgn | 0x7BFFu);
    }
    return static_cast<uint16_t>(sgn | (e16 << 10u) | m10);
}

inline float kdk160_fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sgn = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t e16 = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
    const uint32_t m10 = static_cast<uint32_t>(h) & 0x3FFu;
    uint32_t u = 0u;
    if (e16 == 0u) {
        if (m10 == 0u) {
            return 0.0f;
        }
        float v = static_cast<float>(m10) * (1.0f / 16777216.0f);
        return (sgn not_eq 0u) ? -v : v;
    } else if (e16 == 31u) {
        u = sgn | 0x7F800000u | (m10 << 13u);
    } else {
        u = sgn | ((e16 + 112u) << 23u) | (m10 << 13u);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
}

inline void kdk160_decode_row_f32(const EngramE8Kdk160Row& row, float out[256]) noexcept {
    float sb_sc[8];
    for (int sb = 0; sb < 8; ++sb) {
        sb_sc[sb] = kdk160_fp16_to_f32(row.subband_scale_f16[sb]);
    }
    for (int b = 0; b < 32; ++b) {
        const uint32_t w = row.d8_words[b];
        const float sc = sb_sc[b >> 2];
        const float base = ((w & 0x80000000u) not_eq 0u) ? -7.5f : -8.0f;
        uint32_t p7 = 0u;
        for (int i = 0; i < 7; ++i) {
            const uint32_t nib = (w >> static_cast<unsigned>(i * 4)) & 0xFu;
            p7 ^= (nib & 1u);
            const float v = (static_cast<float>(nib) + base) * sc;
            out[b * 8 + i] = (v == 0.0f) ? 0.0f : v;
        }
        const uint32_t n7 = (((w >> 28u) & 7u) << 1u) | (p7 & 1u);
        const float v7 = (static_cast<float>(n7) + base) * sc;
        out[b * 8 + 7] = (v7 == 0.0f) ? 0.0f : v7;
    }
    for (int k = 0; k < 8; ++k) {
        const uint16_t item = row.koksma_outliers[k];
        const int8_t q8 = static_cast<int8_t>(item >> 8u);
        if (q8 not_eq 0) {
            const uint32_t idx = static_cast<uint32_t>(item & 0xFFu);
            const float delta = static_cast<float>(q8) * (0.0625f * sb_sc[idx >> 5u]);
            const float v = out[idx] + delta;
            out[idx] = (v == 0.0f) ? 0.0f : v;
        }
    }
}

}  // namespace dsv41
