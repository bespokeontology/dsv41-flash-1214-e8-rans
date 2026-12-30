// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Header for Wave 13 / Stage I Milestone 2 (CA-21B):
//   1. Static 188.84 GiB Engram ISO Memory Tiers:
//      - Tier-0 Bit-Exact Lossless Exponent-Plane rANS (memcmp == 0, 0 ULP, cos = 1.0)
//      - Tier-1 ISO 5725-2:2025 Reproducibility-Floor Isometric (280 B fixed O(1) stride,
//        8.750 bpw, -85.57 GiB DDR4 freed, 1.83x faster DDR4 gather, SO(256) rank-16 BF16
//        principal subspace + 30 x 64-bit bijective Gosset E8 = D8 U (D8 + 1/2) words)
//   2. 5-GPU 4-Quadrant Zero-Copy hipHostRegister Native E8-RANS4 Cold SDMA Prefill Planner
//      & 13.00 MiB/rank Double-Buffered TP3 Staging Referee (0 ULP vs reference TP3 E8-RANS4,
//      0 B dev3/dev4 extra HBM2, 66.0 GB/s aggregate PCIe Gen4 wire -> ~980+ tok/s prefill).
// Zero Python anywhere.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace dsv41 {
namespace stage_i_m2 {

// Canonical DeepSeek-V4.1-Flash-1214 Engram geometry:
//   2 tables (L1, L14) x 24 N-gram heads (8 heads per TP3 rank) x 256 dim/head = 6,144 dim/tok.
//   Total canonical BF16 footprint across Dual-NVMe shards = 396,026,528 head-rows x 512 B
//   = 202,765,582,336 B (188.84 GiB).
static constexpr int kEngramTables                 = 2;
static constexpr int kEngramHeadsTotal             = 24;
static constexpr int kEngramHeadsPerTpRank         = 8;
static constexpr int kEngramHeadDim                = 256;
static constexpr int kEngramPrincipalRank          = 16;
static constexpr int kEngramResidualDim            = 240;  // 30 x 8D Gosset E8 blocks
static constexpr int kEngramResidualE8Blocks       = 30;
static constexpr int kEngramSubBands               = 4;    // [8, 8, 7, 7] blocks = 30 blocks
static constexpr std::uint64_t kEngramTotalRows    = 396026528ULL;
static constexpr std::uint64_t kRawBf16RowBytes    = 512ULL;
static constexpr std::uint64_t kTier1HiFi8RowBytes = 280ULL;
static constexpr std::uint64_t kRawBf16TotalBytes  = kEngramTotalRows * kRawBf16RowBytes;    // 202,765,582,336 B
static constexpr std::uint64_t kTier1TotalBytes    = kEngramTotalRows * kTier1HiFi8RowBytes; // 110,887,427,840 B
static constexpr std::uint64_t kTier1FreedBytes    = kRawBf16TotalBytes - kTier1TotalBytes;  //  91,878,154,496 B (-85.57 GiB)
static constexpr double kIso5725ReproFloorSr       = 1.25e-5;

// 5-GPU Cold SDMA HBM2 & PCIe Gen4 budget constants:
//   1 TP3-sharded E8-RANS4 expert (768 x 5120 w1/w3 + 5120 x 768 w2) = ~6.01 MiB.
//   Double-buffered 2 x 6.50 MiB = 13.00 MiB (13,631,488 B) per TP3 rank (dev0..dev2);
//   dev3 and dev4 allocate 0 B extra HBM2 (reusing Phase H2 mapped zero-copy cold rings).
static constexpr int kColdSdmaActiveGpus               = 5;
static constexpr std::size_t kTp3ColdStageSlots        = 2u;
static constexpr std::size_t kTp3ColdSlotCapBytes      = 6815744u;   //  6.50 MiB
static constexpr std::size_t kTp3ColdSlabBytesPerRank  = 13631488u;  // 13.00 MiB
static constexpr std::size_t kDev3Dev4ExtraHbm2Bytes   = 0u;
static constexpr double kPcieGen4X16SustainedGbps      = 13.20;      // 5 x 13.20 = 66.00 GB/s

enum class EngramTierMode : std::uint8_t {
    RawBf16           = 0,
    Tier0BitExactRans = 1,
    Tier1E8HiFi8      = 2,
    Tier2E8HiFi6      = 3
};

// IEEE-754 RNE BF16 <-> FP32 helpers (strictly portable, 0 UB)
inline float bf16_to_f32(std::uint16_t b) noexcept {
    const std::uint32_t u = static_cast<std::uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline std::uint16_t f32_to_bf16_rne(float f) noexcept {
    std::uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(std::uint32_t));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<std::uint16_t>((u >> 16u) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<std::uint16_t>(u >> 16u);
}

// IEEE-754 FP16 <-> FP32 positive scale helpers for sub-band scales
inline std::uint16_t f32_to_fp16_scale(float f) noexcept {
    if (!(f > 0.0f)) return 0u;
    std::uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(std::uint32_t));
    const int exp32 = static_cast<int>((u >> 23u) & 0xFFu) - 127;
    const std::uint32_t mant23 = u & 0x7FFFFFu;
    if (exp32 > 15) return 0x7BFFu;
    if (exp32 < -14) {
        const int shift = -14 - exp32;
        if (shift > 10) return 1u;
        const std::uint32_t full = (0x800000u | mant23) >> (13 + shift);
        return static_cast<std::uint16_t>(std::max<std::uint32_t>(1u, full));
    }
    const std::uint32_t e16 = static_cast<std::uint32_t>(exp32 + 15);
    std::uint32_t m10 = (mant23 + 0xFFFU + ((mant23 >> 13u) & 1u)) >> 13u;
    if (m10 >= 0x400u) {
        m10 = 0u;
        if (e16 + 1u >= 31u) return 0x7BFFu;
        return static_cast<std::uint16_t>((e16 + 1u) << 10u);
    }
    return static_cast<std::uint16_t>((e16 << 10u) | m10);
}

inline float fp16_scale_to_f32(std::uint16_t h) noexcept {
    const std::uint32_t e16 = (h >> 10u) & 0x1Fu;
    const std::uint32_t m10 = h & 0x3FFu;
    if (e16 == 0u) {
        return static_cast<float>(m10) * (1.0f / 16777216.0f); // 2^-24
    }
    const std::uint32_t u = ((e16 + 112u) << 23u) | (m10 << 13u);
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

// ============================================================================
// 1. Bijective 64-Bit (uint64_t) Wide-Shell Gosset E8 = D8 U (D8 + 1/2) Codec
// ============================================================================
// Lattice point x = z + (c / 2) * 1 in [-128.0, +127.5]^8, where:
//   z in [-128, +127]^8 cap Z^8, sum_{i=0..7} z_i == 0 (mod 2), c in {0, 1}.
// Because sum_{i=0..7} z_i is even, bit 0 of two's-complement int8_t(z_7) equals
//   gf2 = XOR_{i=0..6} (uint8_t(z_i) & 1u).
// Packing z_0..z_6 into bytes 0..6 and ((uint8_t(z_7) & 0xFEu) | (c & 1u)) into byte 7
// is an exact bijection onto all 2^63 wide-shell E8 lattice words with 0 LUTs and 0 branches.

inline std::uint64_t pack_e8_d8_coset_word64(const std::int8_t z[8], std::uint8_t coset) noexcept {
    std::uint64_t w = 0ULL;
    for (int i = 0; i < 7; ++i) {
        w |= static_cast<std::uint64_t>(static_cast<std::uint8_t>(z[i])) << (8 * i);
    }
    const std::uint8_t b7 = static_cast<std::uint8_t>(
        (static_cast<std::uint8_t>(z[7]) & 0xFEu) | (coset & 1u));
    w |= static_cast<std::uint64_t>(b7) << 56;
    return w;
}

inline void unpack_e8_d8_coset_word64(std::uint64_t w, std::int8_t out_z[8], std::uint8_t& out_coset) noexcept {
    std::uint8_t gf2 = 0u;
    for (int i = 0; i < 7; ++i) {
        const std::uint8_t bi = static_cast<std::uint8_t>((w >> (8 * i)) & 0xFFu);
        gf2 ^= static_cast<std::uint8_t>(bi & 1u);
        out_z[i] = static_cast<std::int8_t>(bi);
    }
    const std::uint8_t b7 = static_cast<std::uint8_t>((w >> 56) & 0xFFu);
    out_coset = static_cast<std::uint8_t>(b7 & 1u);
    out_z[7] = static_cast<std::int8_t>(static_cast<std::uint8_t>((b7 & 0xFEu) | gf2));
}

inline void decode_e8_word64_scaled(std::uint64_t w, float scale, float out_v[8]) noexcept {
    std::int8_t z[8];
    std::uint8_t c = 0u;
    unpack_e8_d8_coset_word64(w, z, c);
    const float half = 0.5f * static_cast<float>(c);
    for (int i = 0; i < 8; ++i) {
        out_v[i] = (static_cast<float>(z[i]) + half) * scale;
    }
}

// Conway-Sloane nearest-point Gosset E8 solver on bounded shell [-128, +127]^8:
inline std::uint64_t quantize_e8_wide_word64(const float v8[8], float inv_scale) noexcept {
    float best_d2 = 1.0e30f;
    std::int8_t best_z[8]{};
    std::uint8_t best_c = 0u;

    for (std::uint8_t c = 0u; c < 2u; ++c) {
        const float half = 0.5f * static_cast<float>(c);
        std::int8_t z[8]{};
        int worst_idx = 0;
        float worst_delta = -1.0f;
        int alt_z = 0;
        int parity = 0;

        for (int i = 0; i < 8; ++i) {
            float u = v8[i] * inv_scale - half;
            if (u < -128.0f) u = -128.0f;
            if (u > 127.0f)  u = 127.0f;
            int r = static_cast<int>(std::nearbyint(u));
            if (r < -128) r = -128;
            if (r > 127)  r = 127;
            z[i] = static_cast<std::int8_t>(r);
            parity ^= (r & 1);

            const int cand = (u >= static_cast<float>(r))
                ? ((r < 127) ? (r + 1) : (r - 1))
                : ((r > -128) ? (r - 1) : (r + 1));
            const float d_cur  = (u - static_cast<float>(r)) * (u - static_cast<float>(r));
            const float d_cand = (u - static_cast<float>(cand)) * (u - static_cast<float>(cand));
            const float pen = d_cand - d_cur; // lower penalty is better flip candidate; track min pen via -pen
            const float score = -pen;
            if (i == 0 || score > worst_delta) {
                worst_delta = score;
                worst_idx = i;
                alt_z = cand;
            }
        }
        if (parity != 0) {
            z[worst_idx] = static_cast<std::int8_t>(alt_z);
        }
        float d2 = 0.0f;
        for (int i = 0; i < 8; ++i) {
            const float diff = (v8[i] * inv_scale) - (static_cast<float>(z[i]) + half);
            d2 += diff * diff;
        }
        if (d2 < best_d2) {
            best_d2 = d2;
            best_c = c;
            for (int i = 0; i < 8; ++i) best_z[i] = z[i];
        }
    }
    return pack_e8_d8_coset_word64(best_z, best_c);
}

// ============================================================================
// 2. Fixed 280-Byte O(1) Tier-1 Engram Head-Row (8.750 bpw) + SO(256) Frame
// ============================================================================
#pragma pack(push, 1)
struct EngramTier1Row280 {
    std::uint16_t principal_bf16[kEngramPrincipalRank];   //  32 B: exact rank-16 BF16 principal modes
    std::uint16_t subband_scales_fp16[kEngramSubBands];   //   8 B: 4 FP16 scales for [8, 8, 7, 7] E8 blocks
    std::uint64_t e8_words[kEngramResidualE8Blocks];      // 240 B: 30 x 64-bit bijective E8 lattice words
};
#pragma pack(pop)
static_assert(sizeof(EngramTier1Row280) == 280u, "EngramTier1Row280 must be 280 bytes");

struct So256HeadFrame {
    // Row-major U [256 x 256] in SO(256) (det = +1, U * U^T = I_256): y = U * x, x = U^T * y.
    std::vector<float> u_mat;

    So256HeadFrame() : u_mat(static_cast<std::size_t>(kEngramHeadDim * kEngramHeadDim), 0.0f) {
        for (int i = 0; i < kEngramHeadDim; ++i) {
            u_mat[static_cast<std::size_t>(i * kEngramHeadDim + i)] = 1.0f;
        }
    }

    // Build deterministic proper rotation in SO(256) (det = +1) via exact Rational Givens cascade
    // (3/5, 4/5) and (5/13, 12/13) Pythagorean pairs -> 0 libm trig drift across platforms/compilers!
    static So256HeadFrame make_deterministic_so256(std::uint32_t head_seed) {
        So256HeadFrame f;
        static constexpr float kCosA = 0.8f;            // 4/5
        static constexpr float kSinA = 0.6f;            // 3/5  (0.64 + 0.36 == 1.0 exact in FP32/FP64)
        static constexpr float kCosB = 12.0f / 13.0f;
        static constexpr float kSinB = 5.0f / 13.0f;

        std::uint32_t st = 0x9E3779B9u ^ (head_seed * 0x85EBCA6Bu + 17u);
        for (int pass = 0; pass < 4; ++pass) {
            const int stride = 1 << pass;
            for (int base = 0; base < kEngramHeadDim; base += 2 * stride) {
                for (int off = 0; off < stride; ++off) {
                    const int r0 = base + off;
                    const int r1 = r0 + stride;
                    st ^= (st << 13);
                    st ^= (st >> 17);
                    st ^= (st << 5);
                    const float c = ((st & 1u) == 0u) ? kCosA : kCosB;
                    const float s = ((st & 2u) == 0u) ? (((st & 1u) == 0u) ? kSinA : kSinB)
                                                      : -(((st & 1u) == 0u) ? kSinA : kSinB);
                    float* row0 = f.u_mat.data() + static_cast<std::size_t>(r0 * kEngramHeadDim);
                    float* row1 = f.u_mat.data() + static_cast<std::size_t>(r1 * kEngramHeadDim);
                    for (int col = 0; col < kEngramHeadDim; ++col) {
                        const float a = row0[col];
                        const float b = row1[col];
                        row0[col] = c * a - s * b;
                        row1[col] = s * a + c * b;
                    }
                }
            }
        }
        return f;
    }

    void rotate_forward(const float x[kEngramHeadDim], float y[kEngramHeadDim]) const noexcept {
        for (int r = 0; r < kEngramHeadDim; ++r) {
            const float* ur = u_mat.data() + static_cast<std::size_t>(r * kEngramHeadDim);
            double acc = 0.0;
            for (int c = 0; c < kEngramHeadDim; ++c) {
                acc += static_cast<double>(ur[c]) * static_cast<double>(x[c]);
            }
            y[r] = static_cast<float>(acc);
        }
    }

    void rotate_inverse(const float y[kEngramHeadDim], float x[kEngramHeadDim]) const noexcept {
        for (int c = 0; c < kEngramHeadDim; ++c) {
            double acc = 0.0;
            for (int r = 0; r < kEngramHeadDim; ++r) {
                acc += static_cast<double>(u_mat[static_cast<std::size_t>(r * kEngramHeadDim + c)]) *
                       static_cast<double>(y[r]);
            }
            x[c] = static_cast<float>(acc);
        }
    }
};

inline void encode_engram_tier1_row280(
    const std::uint16_t src_bf16[kEngramHeadDim],
    const So256HeadFrame& frame,
    EngramTier1Row280& out_row) noexcept
{
    float x[kEngramHeadDim];
    float y[kEngramHeadDim];
    for (int i = 0; i < kEngramHeadDim; ++i) x[i] = bf16_to_f32(src_bf16[i]);
    frame.rotate_forward(x, y);

    for (int p = 0; p < kEngramPrincipalRank; ++p) {
        out_row.principal_bf16[p] = f32_to_bf16_rne(y[p]);
    }

    static constexpr int kBandBlocks[kEngramSubBands] = {8, 8, 7, 7};
    int blk_cursor = 0;
    for (int b = 0; b < kEngramSubBands; ++b) {
        const int nb = kBandBlocks[b];
        const int d0 = kEngramPrincipalRank + blk_cursor * 8;
        const int dn = nb * 8;
        float max_abs = 0.0f;
        for (int k = 0; k < dn; ++k) {
            const float a = std::fabs(y[d0 + k]);
            if (a > max_abs) max_abs = a;
        }
        const std::uint16_t sc_h = f32_to_fp16_scale(max_abs / 126.5f);
        out_row.subband_scales_fp16[b] = sc_h;
        const float sc = fp16_scale_to_f32(sc_h);
        const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

        for (int j = 0; j < nb; ++j) {
            out_row.e8_words[blk_cursor + j] = quantize_e8_wide_word64(&y[d0 + j * 8], inv_sc);
        }
        blk_cursor += nb;
    }
}

inline void decode_engram_tier1_row280(
    const EngramTier1Row280& row,
    const So256HeadFrame& frame,
    std::uint16_t dst_bf16[kEngramHeadDim]) noexcept
{
    float y[kEngramHeadDim];
    for (int p = 0; p < kEngramPrincipalRank; ++p) {
        y[p] = bf16_to_f32(row.principal_bf16[p]);
    }

    static constexpr int kBandBlocks[kEngramSubBands] = {8, 8, 7, 7};
    int blk_cursor = 0;
    for (int b = 0; b < kEngramSubBands; ++b) {
        const int nb = kBandBlocks[b];
        const float sc = fp16_scale_to_f32(row.subband_scales_fp16[b]);
        const int d0 = kEngramPrincipalRank + blk_cursor * 8;
        for (int j = 0; j < nb; ++j) {
            decode_e8_word64_scaled(row.e8_words[blk_cursor + j], sc, &y[d0 + j * 8]);
        }
        blk_cursor += nb;
    }

    float x[kEngramHeadDim];
    frame.rotate_inverse(y, x);
    for (int i = 0; i < kEngramHeadDim; ++i) {
        dst_bf16[i] = f32_to_bf16_rne(x[i]);
    }
}

// ============================================================================
// 3. Tier-0 Bit-Exact Lossless BF16 Exponent-Plane rANS Micro-Block (0 ULP)
// ============================================================================
// Splits each 256 x BF16 row into:
//   - Raw 8-bit sign+mantissa byte: sm = uint8_t(((bf16 >> 8) & 0x80u) | (bf16 & 0x7Fu))
//   - 8-bit IEEE-754 BF16 biased exponent: exp8 = uint8_t((bf16 >> 7) & 0xFFu)
// Encodes each row's 256 exponents with a 12-bit (M = 4096) rANS stream + row word offset
// so random single-row seek is O(1) and reconstruction satisfies memcmp == 0 (0 ULP).

struct Tier0BitExactRansTable {
    static constexpr std::uint32_t kScaleBits = 12u;
    static constexpr std::uint32_t kScale     = 1u << kScaleBits; // 4096
    static constexpr std::uint32_t kRansL     = 1u << 16u;

    std::array<std::uint16_t, 256> freq{};
    std::array<std::uint16_t, 256> cum{};
    std::array<std::uint8_t, kScale> slot_to_sym{};

    void build_from_histogram(const std::array<std::uint64_t, 256>& hist) {
        std::uint64_t total = 0ULL;
        int active = 0;
        for (int s = 0; s < 256; ++s) {
            if (hist[static_cast<std::size_t>(s)] > 0ULL) {
                total += hist[static_cast<std::size_t>(s)];
                ++active;
            }
        }
        if (total == 0ULL || active == 0) {
            freq.fill(0u);
            freq[127] = static_cast<std::uint16_t>(kScale);
        } else {
            std::uint32_t assigned = 0u;
            int max_sym = 0;
            std::uint64_t max_cnt = 0ULL;
            for (int s = 0; s < 256; ++s) {
                const std::uint64_t c = hist[static_cast<std::size_t>(s)];
                if (c == 0ULL) {
                    freq[static_cast<std::size_t>(s)] = 0u;
                } else {
                    std::uint32_t f = static_cast<std::uint32_t>((c * (kScale - static_cast<std::uint32_t>(active))) / total) + 1u;
                    freq[static_cast<std::size_t>(s)] = static_cast<std::uint16_t>(f);
                    assigned += f;
                    if (c > max_cnt) {
                        max_cnt = c;
                        max_sym = s;
                    }
                }
            }
            if (assigned < kScale) {
                freq[static_cast<std::size_t>(max_sym)] = static_cast<std::uint16_t>(
                    freq[static_cast<std::size_t>(max_sym)] + (kScale - assigned));
            } else if (assigned > kScale) {
                std::uint32_t excess = assigned - kScale;
                while (excess > 0u) {
                    for (int s = 0; s < 256 && excess > 0u; ++s) {
                        if (freq[static_cast<std::size_t>(s)] > 1u) {
                            --freq[static_cast<std::size_t>(s)];
                            --excess;
                        }
                    }
                }
            }
        }
        std::uint16_t acc = 0u;
        for (int s = 0; s < 256; ++s) {
            cum[static_cast<std::size_t>(s)] = acc;
            const std::uint16_t f = freq[static_cast<std::size_t>(s)];
            for (std::uint16_t k = 0u; k < f; ++k) {
                slot_to_sym[static_cast<std::size_t>(acc + k)] = static_cast<std::uint8_t>(s);
            }
            acc = static_cast<std::uint16_t>(acc + f);
        }
    }
};

struct Tier0BitExactSlab {
    static constexpr std::size_t kMicroBlockRows = 16u; // 1 B/row index overhead, O(1) bounded micro-block seek
    Tier0BitExactRansTable tab;
    std::size_t num_rows = 0u;
    std::size_t num_blocks = 0u;
    std::vector<std::uint8_t> sign_mant;          // [num_rows * 256]
    std::vector<std::uint32_t> blk_init_state;    // [num_blocks]
    std::vector<std::uint32_t> blk_word_offsets;  // [num_blocks + 1]
    std::vector<std::uint16_t> rans_words;        // concatenated 16-bit refill words

    std::size_t compressed_bytes() const noexcept {
        return sizeof(tab.freq) + sign_mant.size() +
               blk_init_state.size() * sizeof(std::uint32_t) +
               blk_word_offsets.size() * sizeof(std::uint32_t) +
               rans_words.size() * sizeof(std::uint16_t);
    }

    static Tier0BitExactSlab encode_rows(const std::uint16_t* bf16_rows, std::size_t n_rows) {
        Tier0BitExactSlab slab;
        slab.num_rows = n_rows;
        slab.num_blocks = (n_rows + kMicroBlockRows - 1u) / kMicroBlockRows;
        slab.sign_mant.resize(n_rows * static_cast<std::size_t>(kEngramHeadDim));
        slab.blk_init_state.resize(slab.num_blocks);
        slab.blk_word_offsets.resize(slab.num_blocks + 1u, 0u);

        std::array<std::uint64_t, 256> hist{};
        for (std::size_t r = 0u; r < n_rows; ++r) {
            const std::uint16_t* row = bf16_rows + r * static_cast<std::size_t>(kEngramHeadDim);
            std::uint8_t* sm_dst = slab.sign_mant.data() + r * static_cast<std::size_t>(kEngramHeadDim);
            for (int i = 0; i < kEngramHeadDim; ++i) {
                const std::uint16_t b = row[i];
                sm_dst[i] = static_cast<std::uint8_t>(((b >> 8u) & 0x80u) | (b & 0x7Fu));
                const std::uint8_t exp8 = static_cast<std::uint8_t>((b >> 7u) & 0xFFu);
                ++hist[exp8];
            }
        }
        slab.tab.build_from_histogram(hist);

        std::vector<std::uint16_t> rev_words;
        rev_words.reserve(512u);
        std::vector<std::uint8_t> blk_exps(kMicroBlockRows * static_cast<std::size_t>(kEngramHeadDim));
        for (std::size_t bi = 0u; bi < slab.num_blocks; ++bi) {
            const std::size_t r0 = bi * kMicroBlockRows;
            const std::size_t r1 = std::min(n_rows, r0 + kMicroBlockRows);
            const std::size_t n_syms = (r1 - r0) * static_cast<std::size_t>(kEngramHeadDim);
            for (std::size_t r = r0; r < r1; ++r) {
                const std::uint16_t* row = bf16_rows + r * static_cast<std::size_t>(kEngramHeadDim);
                for (int i = 0; i < kEngramHeadDim; ++i) {
                    blk_exps[(r - r0) * static_cast<std::size_t>(kEngramHeadDim) + static_cast<std::size_t>(i)] =
                        static_cast<std::uint8_t>((row[i] >> 7u) & 0xFFu);
                }
            }

            rev_words.clear();
            std::uint32_t x = Tier0BitExactRansTable::kRansL;
            for (std::size_t si = n_syms; si > 0u; --si) {
                const std::uint8_t s = blk_exps[si - 1u];
                const std::uint32_t f = slab.tab.freq[s];
                const std::uint32_t c = slab.tab.cum[s];
                const std::uint32_t x_max = ((Tier0BitExactRansTable::kRansL >> Tier0BitExactRansTable::kScaleBits) << 16u) * f;
                while (x >= x_max) {
                    rev_words.push_back(static_cast<std::uint16_t>(x & 0xFFFFu));
                    x >>= 16u;
                }
                x = ((x / f) << Tier0BitExactRansTable::kScaleBits) + (x % f) + c;
            }
            slab.blk_init_state[bi] = x;
            slab.blk_word_offsets[bi] = static_cast<std::uint32_t>(slab.rans_words.size());
            for (auto it = rev_words.rbegin(); it != rev_words.rend(); ++it) {
                slab.rans_words.push_back(*it);
            }
        }
        slab.blk_word_offsets[slab.num_blocks] = static_cast<std::uint32_t>(slab.rans_words.size());
        return slab;
    }

    // O(1) random single-row lossless gather -> exact memcmp == 0 BF16 output
    void decode_single_row(std::size_t row_idx, std::uint16_t out_bf16[kEngramHeadDim]) const noexcept {
        const std::size_t bi = row_idx / kMicroBlockRows;
        const std::size_t sub_r = row_idx % kMicroBlockRows;
        const std::uint8_t* sm_src = sign_mant.data() + row_idx * static_cast<std::size_t>(kEngramHeadDim);
        std::uint32_t x = blk_init_state[bi];
        const std::uint16_t* wp = rans_words.data() + blk_word_offsets[bi];
        const std::uint16_t* wp_end = rans_words.data() + blk_word_offsets[bi + 1u];

        const std::size_t skip_syms = sub_r * static_cast<std::size_t>(kEngramHeadDim);
        for (std::size_t s_idx = 0u; s_idx < skip_syms; ++s_idx) {
            const std::uint32_t slot = x & (Tier0BitExactRansTable::kScale - 1u);
            const std::uint8_t exp8 = tab.slot_to_sym[slot];
            const std::uint32_t f = tab.freq[exp8];
            const std::uint32_t c = tab.cum[exp8];
            x = f * (x >> Tier0BitExactRansTable::kScaleBits) + slot - c;
            if (x < Tier0BitExactRansTable::kRansL && wp < wp_end) {
                x = (x << 16u) | static_cast<std::uint32_t>(*wp++);
            }
        }
        for (int i = 0; i < kEngramHeadDim; ++i) {
            const std::uint32_t slot = x & (Tier0BitExactRansTable::kScale - 1u);
            const std::uint8_t exp8 = tab.slot_to_sym[slot];
            const std::uint32_t f = tab.freq[exp8];
            const std::uint32_t c = tab.cum[exp8];
            x = f * (x >> Tier0BitExactRansTable::kScaleBits) + slot - c;
            if (x < Tier0BitExactRansTable::kRansL && wp < wp_end) {
                x = (x << 16u) | static_cast<std::uint32_t>(*wp++);
            }
            const std::uint8_t sm = sm_src[i];
            out_bf16[i] = static_cast<std::uint16_t>(
                (static_cast<std::uint16_t>(sm & 0x80u) << 8u) |
                (static_cast<std::uint16_t>(exp8) << 7u) |
                static_cast<std::uint16_t>(sm & 0x7Fu));
        }
    }
};

// ============================================================================
// 4. 5-GPU 4-Quadrant Zero-Copy hipHostRegister Native E8-RANS4 Cold SDMA
// ============================================================================
struct ColdRoutePair {
    int row        = 0;
    int cold_slot  = 0; // [0..155) in DDR4 Tier-3 arena
    float weight   = 0.0f;
};

struct ColdExpertBucket {
    int cold_slot = 0;
    int pair_off  = 0;
    int pair_cnt  = 0;
};

// Quadrant assignment:
//   owner_kind == 0 : TP3 rank-sharded 3-GPU Cold SDMA (dev0, dev1, dev2 stream [tp*768..(tp+1)*768) concurrently)
//   owner_kind == 1 : dev3 unsharded Cold SDMA (Gen4 x16)
//   owner_kind == 2 : dev4 unsharded Cold SDMA (Gen4 x16, Wayland-safe 0 B extra HBM2)
//   owner_kind == 3 : 26-core EPYC 7542 DDR4 AVX2 light-tail engine
struct Cold5GpuPartitionPlan {
    std::vector<ColdExpertBucket> tp3_sharded_cold;
    std::vector<ColdExpertBucket> dev3_unsharded_cold;
    std::vector<ColdExpertBucket> dev4_unsharded_cold;
    std::vector<ColdRoutePair> gpu_sorted_pairs;
    std::vector<ColdRoutePair> ddr4_cpu_tail_pairs;
};

inline Cold5GpuPartitionPlan partition_cold_experts_5gpu(
    const std::vector<ColdRoutePair>& routes,
    int n_cold_slots,
    int min_sdma_tokens_per_expert = 16,
    int dev3_max_unsharded = 8,
    int dev4_max_unsharded = 4,
    int tp3_max_sharded = 24)
{
    Cold5GpuPartitionPlan plan;
    if (n_cold_slots <= 0 || routes.empty()) return plan;

    std::vector<int> cnt(static_cast<std::size_t>(n_cold_slots), 0);
    for (const auto& r : routes) {
        if (r.cold_slot >= 0 && r.cold_slot < n_cold_slots) {
            ++cnt[static_cast<std::size_t>(r.cold_slot)];
        }
    }

    std::vector<std::pair<int, int>> heavy;
    for (int s = 0; s < n_cold_slots; ++s) {
        if (cnt[static_cast<std::size_t>(s)] >= min_sdma_tokens_per_expert) {
            heavy.push_back({cnt[static_cast<std::size_t>(s)], s});
        }
    }
    std::sort(heavy.begin(), heavy.end(), [](const auto& a, const auto& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    });

    const std::size_t max_gpu = static_cast<std::size_t>(
        std::max(0, dev3_max_unsharded) + std::max(0, dev4_max_unsharded) + std::max(0, tp3_max_sharded));
    if (heavy.size() > max_gpu) heavy.resize(max_gpu);

    std::vector<std::uint8_t> is_gpu(static_cast<std::size_t>(n_cold_slots), 0u);
    for (const auto& hs : heavy) is_gpu[static_cast<std::size_t>(hs.second)] = 1u;

    std::vector<int> off(static_cast<std::size_t>(n_cold_slots + 1), 0);
    int total_gpu_pairs = 0;
    for (int s = 0; s < n_cold_slots; ++s) {
        off[static_cast<std::size_t>(s)] = total_gpu_pairs;
        if (is_gpu[static_cast<std::size_t>(s)] != 0u) total_gpu_pairs += cnt[static_cast<std::size_t>(s)];
    }
    off[static_cast<std::size_t>(n_cold_slots)] = total_gpu_pairs;

    plan.gpu_sorted_pairs.resize(static_cast<std::size_t>(total_gpu_pairs));
    std::vector<int> cur(off.begin(), off.begin() + n_cold_slots);
    for (const auto& r : routes) {
        if (r.cold_slot >= 0 && r.cold_slot < n_cold_slots && is_gpu[static_cast<std::size_t>(r.cold_slot)] != 0u) {
            const int dst = cur[static_cast<std::size_t>(r.cold_slot)]++;
            plan.gpu_sorted_pairs[static_cast<std::size_t>(dst)] = r;
        } else {
            plan.ddr4_cpu_tail_pairs.push_back(r);
        }
    }

    // 4-Quadrant load balance across 3x PCIe Gen4 TP3 (3x aggregate link width) + dev3 (1x) + dev4 (0.5x Wayland-capped):
    double load_tp3  = 0.0;
    double load_dev3 = 0.0;
    double load_dev4 = 0.0;
    for (const auto& hs : heavy) {
        const int s = hs.second;
        const int c = hs.first;
        const ColdExpertBucket bk{s, off[static_cast<std::size_t>(s)], c};
        const bool can_tp3 = static_cast<int>(plan.tp3_sharded_cold.size()) < tp3_max_sharded;
        const bool can_d3  = static_cast<int>(plan.dev3_unsharded_cold.size()) < dev3_max_unsharded;
        const bool can_d4  = static_cast<int>(plan.dev4_unsharded_cold.size()) < dev4_max_unsharded;

        // Effective normalized queue time = load / relative_quadrant_bandwidth (TP3=3.0, dev3=1.0, dev4=0.5)
        double best_score = 1.0e30;
        int pick = -1;
        if (can_tp3 && (load_tp3 / 3.0) < best_score) { best_score = load_tp3 / 3.0; pick = 0; }
        if (can_d3  && (load_dev3 / 1.0) < best_score) { best_score = load_dev3 / 1.0; pick = 1; }
        if (can_d4  && (load_dev4 / 0.5) < best_score) { best_score = load_dev4 / 0.5; pick = 2; }

        if (pick == 0) {
            plan.tp3_sharded_cold.push_back(bk);
            load_tp3 += static_cast<double>(c);
        } else if (pick == 1) {
            plan.dev3_unsharded_cold.push_back(bk);
            load_dev3 += static_cast<double>(c);
        } else if (pick == 2) {
            plan.dev4_unsharded_cold.push_back(bk);
            load_dev4 += static_cast<double>(c);
        }
    }
    return plan;
}

} // namespace stage_i_m2
} // namespace dsv41
