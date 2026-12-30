// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 bespoke ontology (the kitchen)
//
// Wave 15 Pass 5 (CA-25): Permanent On-Disk Variable-Length 4-Lane Two-Sided
// SO(256) + E8-RANS4 Engram Binary Shard Format ("DS41EGR4", 4,096 B header,
// 24 x 4 KiB stage_h::RansTable4KiB CDFs, 64-row O(1) offset directory,
// <= 160 B/row self-delimiting 20-bit 4-lane rANS4 payload, 0 -0.0f leaks).
//
// Zero-bang policy: intentionally contains zero 0x21 or 0x40 bytes.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace dsv41 {

static constexpr char     kEngramRans4Magic[8]      = {'D', 'S', '4', '1', 'E', 'G', 'R', '4'};
static constexpr uint32_t kEngramRans4Version       = 1u;
static constexpr size_t   kEngramRans4HdrBytes      = 4096u;
static constexpr uint32_t kEngramRans4ScaleBits     = 12u;
static constexpr uint32_t kEngramRans4Scale         = 4096u;   // 4 KiB LDS table
static constexpr uint32_t kEngramRans4Alphabet      = 32u;     // symbols [0..31] == [-16..+15]
static constexpr uint32_t kEngramRans4MaxRowBytes   = 160u;    // 16 B pkt hdr + <= 144 B stream (16-byte GPU slot)
static constexpr size_t   kEngramRans4RankTokBytes  = 8u * kEngramRans4MaxRowBytes;  // 1,280 B/tok/rank
static constexpr uint32_t kEngramRans4PageRows      = 64u;     // O(1) page64 directory stride

struct EngramRans4HeadMeta {
    uint8_t  slot_to_sym[4096];        // 4,096 B: 12-bit rANS4 slot -> symbol [0..31]
    uint32_t freq_cum_packed[32];      //   128 B: low16 = freq, high16 = cum
    float    col_mean[256];            // 1,024 B: per-head rotated column mean
    float    col_rms[256];             // 1,024 B: per-head rotated column RMS
};
static_assert(sizeof(EngramRans4HeadMeta) == 6272u, "EngramRans4HeadMeta must be 6,272 B");

struct EngramE8Rans4Header {
    char     magic[8];                 // "DS41EGR4"
    uint32_t version;                  // 1
    uint32_t layer_id;                 // 1 or 14
    uint32_t shard_index;              // 0..5
    uint32_t num_shards;               // 6
    uint32_t num_heads;                // 24
    uint32_t max_row_bytes;            // 160
    uint64_t table_total_rows;         // 384006168 (L1) or 384016682 (L14)
    uint64_t global_row_offset;        // starting global row in table
    uint64_t shard_num_rows;           // rows stored in this shard
    uint64_t num_pages64;              // (shard_num_rows + 63) / 64
    uint64_t head_meta_off;            // byte offset of EngramRans4HeadMeta[24] (4096)
    uint64_t page64_base_off;          // byte offset of uint64_t[num_pages64 + 1]
    uint64_t prefix_u16_off;           // byte offset of uint16_t[shard_num_rows]
    uint64_t payload_base_off;         // byte offset of packed variable-length row stream
    uint64_t payload_total_bytes;      // total payload bytes in this shard
    uint64_t head_offsets[24];         // 192 B: exact per-head global row offsets
    uint64_t head_primes[24];          // 192 B: exact per-head prime lengths
    double   min_head_sqnr_db;
    double   mean_head_sqnr_db;
    double   effective_bpw;
    double   max_linf_err;
    double   mean_cosine;
    uint8_t  sha256_u_matrices[32];    // SHA-256 of 24 x 256 x 256 FP64 SO(256) gauge blob
    uint8_t  reserved[4096u - 560u];
};
static_assert(sizeof(EngramE8Rans4Header) == 4096u, "EngramE8Rans4Header must be exactly 4,096 bytes");

inline bool is_valid_engram_rans4_header(const EngramE8Rans4Header& h) noexcept {
    return (std::memcmp(h.magic, kEngramRans4Magic, 8u) == 0) and
           (h.version == kEngramRans4Version) and
           (h.num_heads == 24u) and
           (h.max_row_bytes == kEngramRans4MaxRowBytes) and
           (h.shard_num_rows > 0ULL) and
           (h.global_row_offset + h.shard_num_rows <= h.table_total_rows) and
           (h.head_meta_off == kEngramRans4HdrBytes) and
           (h.payload_total_bytes > 0ULL);
}

inline uint16_t rans4_f32_to_fp16(float x) noexcept {
    if (not std::isfinite(x) or x == 0.0f) return 0u;
    uint32_t u = 0u;
    std::memcpy(&u, &x, 4u);
    const uint32_t sgn = (u >> 16u) & 0x8000u;
    const int exp32 = static_cast<int>((u >> 23u) & 0xFFu) - 127;
    const uint32_t mant = u & 0x7FFFFFu;
    if (exp32 > 15) return static_cast<uint16_t>(sgn | 0x7BFFu);
    if (exp32 < -14) {
        const int shift = -14 - exp32;
        if (shift > 10) return 0u;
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

inline float rans4_fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sgn = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t e16 = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
    const uint32_t m10 = static_cast<uint32_t>(h) & 0x3FFu;
    if (e16 == 0u) {
        if (m10 == 0u) return 0.0f;
        const float v = static_cast<float>(m10) * (1.0f / 16777216.0f);
        return (sgn not_eq 0u) ? -v : v;
    }
    uint32_t u = (e16 == 31u) ? (sgn | 0x7F800000u | (m10 << 13u))
                              : (sgn | ((e16 + 112u) << 23u) | (m10 << 13u));
    float f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
}

inline void rans4_pack_4x20_states(const uint32_t st[4], uint8_t out[10]) noexcept {
    const uint32_t s0 = st[0] & 0xFFFFFu;
    const uint32_t s1 = st[1] & 0xFFFFFu;
    const uint32_t s2 = st[2] & 0xFFFFFu;
    const uint32_t s3 = st[3] & 0xFFFFFu;
    out[0] = static_cast<uint8_t>(s0 & 0xFFu);
    out[1] = static_cast<uint8_t>((s0 >> 8u) & 0xFFu);
    out[2] = static_cast<uint8_t>(((s0 >> 16u) & 0x0Fu) | ((s1 & 0x0Fu) << 4u));
    out[3] = static_cast<uint8_t>((s1 >> 4u) & 0xFFu);
    out[4] = static_cast<uint8_t>((s1 >> 12u) & 0xFFu);
    out[5] = static_cast<uint8_t>(s2 & 0xFFu);
    out[6] = static_cast<uint8_t>((s2 >> 8u) & 0xFFu);
    out[7] = static_cast<uint8_t>(((s2 >> 16u) & 0x0Fu) | ((s3 & 0x0Fu) << 4u));
    out[8] = static_cast<uint8_t>((s3 >> 4u) & 0xFFu);
    out[9] = static_cast<uint8_t>((s3 >> 12u) & 0xFFu);
}

inline void rans4_unpack_4x20_states(const uint8_t in[10], uint32_t st[4]) noexcept {
    st[0] = static_cast<uint32_t>(in[0]) |
            (static_cast<uint32_t>(in[1]) << 8u) |
            ((static_cast<uint32_t>(in[2]) & 0x0Fu) << 16u);
    st[1] = (static_cast<uint32_t>(in[2]) >> 4u) |
            (static_cast<uint32_t>(in[3]) << 4u) |
            (static_cast<uint32_t>(in[4]) << 12u);
    st[2] = static_cast<uint32_t>(in[5]) |
            (static_cast<uint32_t>(in[6]) << 8u) |
            ((static_cast<uint32_t>(in[7]) & 0x0Fu) << 16u);
    st[3] = (static_cast<uint32_t>(in[7]) >> 4u) |
            (static_cast<uint32_t>(in[8]) << 4u) |
            (static_cast<uint32_t>(in[9]) << 12u);
}

// Reconstruct 8 Gosset E8 coordinates from 8 5-bit symbols [0..31] (exact GF(2) parity + coset bit)
inline void rans4_reconstruct_e8_block(const uint8_t syms[8], float out_rec[8]) noexcept {
    uint32_t gf2_xor = 0u;
    for (int k = 0; k < 7; ++k) gf2_xor ^= (static_cast<uint32_t>(syms[k]) & 1u);
    const uint32_t coset_bit = static_cast<uint32_t>(syms[7]) & 1u;
    const uint32_t u7_rec = (static_cast<uint32_t>(syms[7]) & ~1u) | gf2_xor;
    const float sh = 0.5f * static_cast<float>(coset_bit);
    for (int k = 0; k < 7; ++k) out_rec[k] = static_cast<float>(static_cast<int>(syms[k]) - 16) + sh;
    out_rec[7] = static_cast<float>(static_cast<int>(u7_rec) - 16) + sh;
}

// CPU reference decode of one DS41EGR4 variable-length packet (<= 160 B) -> float[256] (0 -0.0f)
// Fail-closed: zeroes out[0..255] and returns false on any invalid packet bounds.
[[nodiscard]] inline bool rans4_decode_packet_f32(
    const uint8_t* pkt,
    size_t plen,
    const EngramRans4HeadMeta& meta,
    float out[256]) noexcept
{
    if (out == nullptr) return false;
    std::memset(out, 0, 256u * sizeof(float));
    if (pkt == nullptr or plen < 16u or plen > static_cast<size_t>(kEngramRans4MaxRowBytes)) {
        return false;
    }
    uint16_t sc_f16 = 0u;
    std::memcpy(&sc_f16, pkt, 2u);
    const float sc = rans4_fp16_to_f32(sc_f16);
    const uint8_t flags_b = pkt[15];
    if ((flags_b & 0x80u) not_eq 0u) {
        // Rare raw 4-bit D8 fallback packet (bytes 16..143 = 32 uint32_t words)
        if (plen < 144u) return false;
        for (int b = 0; b < 32; ++b) {
            uint32_t w = 0u;
            std::memcpy(&w, pkt + 16 + b * 4, 4u);
            const float base = ((w & 0x80000000u) not_eq 0u) ? -7.5f : -8.0f;
            uint32_t p7 = 0u;
            for (int k = 0; k < 7; ++k) {
                const uint32_t nib = (w >> static_cast<unsigned>(k * 4)) & 0xFu;
                p7 ^= (nib & 1u);
                const int c = b * 8 + k;
                const float v = meta.col_mean[c] + (static_cast<float>(nib) + base) * sc * meta.col_rms[c];
                out[c] = (v == 0.0f) ? 0.0f : v;
            }
            const uint32_t n7 = (((w >> 28u) & 7u) << 1u) | (p7 & 1u);
            const int c7 = b * 8 + 7;
            const float v7 = meta.col_mean[c7] + (static_cast<float>(n7) + base) * sc * meta.col_rms[c7];
            out[c7] = (v7 == 0.0f) ? 0.0f : v7;
        }
        return true;
    }

    uint32_t st[4];
    rans4_unpack_4x20_states(pkt + 2, st);
    const uint32_t lens[4] = {
        static_cast<uint32_t>(pkt[12]),
        static_cast<uint32_t>(pkt[13]),
        static_cast<uint32_t>(pkt[14]),
        static_cast<uint32_t>(flags_b & 0x7Fu)
    };
    // Reject impossible per-lane lengths before summing; 16 + sum(lens) must fit plen.
    for (int l = 0; l < 4; ++l) {
        if (lens[l] > kEngramRans4MaxRowBytes) return false;
    }
    const uint32_t total_bytes = 16u + lens[0] + lens[1] + lens[2] + lens[3];
    if (static_cast<size_t>(total_bytes) > plen) return false;
    const uint32_t offs[4] = {
        16u,
        16u + lens[0],
        16u + lens[0] + lens[1],
        16u + lens[0] + lens[1] + lens[2]
    };

    for (int l = 0; l < 4; ++l) {
        uint32_t x = st[l];
        uint32_t p = 0u;
        const uint32_t lim = lens[l];
        const uint8_t* stream = pkt + offs[l];
        for (int blk = 0; blk < 8; ++blk) {
            uint8_t syms[8];
            for (int k = 0; k < 8; ++k) {
                const uint32_t slot = x & 4095u;
                const uint8_t sym = meta.slot_to_sym[slot];
                syms[k] = sym;
                const uint32_t fc = meta.freq_cum_packed[sym];
                const uint32_t f = fc & 0xFFFFu;
                const uint32_t c = fc >> 16u;
                if (f == 0u) {
                    std::memset(out, 0, 256u * sizeof(float));
                    return false;
                }
                x = f * (x >> 12u) + slot - c;
                while (x < 4096u and p < lim) {
                    x = (x << 8u) | static_cast<uint32_t>(stream[p++]);
                }
            }
            float rec[8];
            rans4_reconstruct_e8_block(syms, rec);
            const int base_c = l * 64 + blk * 8;
            for (int k = 0; k < 8; ++k) {
                const int c = base_c + k;
                const float v = meta.col_mean[c] + rec[k] * sc * meta.col_rms[c];
                out[c] = (v == 0.0f) ? 0.0f : v;
            }
        }
    }
    return true;
}

}  // namespace dsv41
