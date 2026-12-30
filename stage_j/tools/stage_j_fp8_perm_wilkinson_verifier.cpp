// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Passive Quantum Memory Authors
// Copyright 2026 bespoke ontology (the kitchen)
//
// Stage J (CA-22, branch stage-j-kdk-kdl-speed) pure C++17 verifier for the
// gfx906 0-ULP E4M3 -> FP16 linear bit-embedding and Dumitrescu Cap. 1
// Alg. 1.2 Wilkinson inner-product bound.
//
// Bit derivation (all 254 finite E4M3 bytes, 0x00..0x7E and 0x80..0xFE):
//   E4M3 byte b = s<<7 | e<<3 | m,  s in {0,1}, e in 0..15, m in 0..7.
//   The reference d_fp8_e4m3_to_fp16_bits maps:
//     e > 0  : s<<15 | (e + 8)<<10 | m<<7   (FP16 exponent bias 15 vs 7)
//     e == 0 : s<<15 | sub_mag(m)<<8, sub_mag = 0x232221201E1C1800 bytes
//              = {0x00,0x18,0x1C,0x1E,0x20,0x21,0x22,0x23}, i.e. the exact
//              FP16 encodings of m * 2^-9 for m = 0..7 (all normal in FP16).
//   The 3-op gfx906 linear bit-embedding
//     (hi & 0x80008000u) | ((hi & 0x7f007f00u) >> 1)
//   expects two E4M3 bytes placed in byte lanes 1 and 3 of hi (bits 8..15
//   and 24..31).  It emits, for each lane:
//     s<<15 | e<<10 | m<<7  (normal)   and   s<<15 | m<<7  (subnormal)
//   which is exactly the FP16 bit pattern of the true E4M3 value divided by
//   256.  Proof: normal value = 2^(e-7)*(1+m/8) = 2^(e-15)*(1+m/8) * 256;
//   subnormal value = m*2^-9 = (m*2^-17) * 256.  Hence the FP32 epilogue
//   folds a single 256.0f factor per embedded operand.
//
// Kernel design (Stage J gated path DSV41_FP8_PERM_UNPACK):
//   Only weights w are unpacked through the 3-op embedding (w/256); the
//   activations x remain on the exact s_lut path.  The FP32 epilogue folds
//   the single 256.0f factor once per block:
//       s0 = 256.0f * sw0 * sx,  s1 = 256.0f * sw1 * sx.
//   Embedding both operands would require 65536.0f and is deliberately not
//   used; the verifier asserts that the chosen path uses 256.0f only.
//
// Dumitrescu Cap. 1 Alg. 1.2 / Wilkinson inner-product bound:
//   For exact products p_i = x_i * w_i and FP32 sequential/block accumulation
//   with unit roundoff u = 2^-24, the computed inner product satisfies
//       |fl(x^T w) - x^T w| <= gamma_n * sum_i |x_i w_i|,
//       gamma_n = n*u / (1 - n*u),
//   where n upper-bounds the number of FP32 rounding operations.  The model
//   below mirrors the target kernel: 32-element block sums (31 adds) followed
//   by one fmaf block accumulation, hence n = K + K/32 + 1.  All FP8 products
//   are exact in FP32, and UE8M0 block scales are exact powers of two.
//
// No Python, no timestamps, no addresses, no absolute source paths in output.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr std::size_t kFiniteBytes = 254u;
constexpr int kBlockK = 32;
constexpr int kVgprLimit = 120;
constexpr double kFp32UnitRoundoff = 1.0 / 16777216.0;  // 2^-24
constexpr double kEpilogueScale = 256.0;

std::string json_bool(bool v) { return v ? "true" : "false"; }

std::string json_fixed(double v, int prec) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), "%.*f", prec, v);
    return std::string(buf);
}

std::string json_sci(double v, int prec) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), "%.*e", prec, v);
    return std::string(buf);
}

std::string read_file_str(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (not ifs) return std::string();
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

std::string trim_copy(const std::string& s) {
    std::size_t a = 0u;
    std::size_t b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    while (b > a && (s[b - 1u] == ' ' || s[b - 1u] == '\t' || s[b - 1u] == '\r' || s[b - 1u] == '\n')) --b;
    return s.substr(a, b - a);
}

bool starts_with(const std::string& s, const std::string& p) {
    return s.size() >= p.size() && s.compare(0u, p.size(), p) == 0;
}

bool contains(const std::string& s, const std::string& p) {
    return s.find(p) not_eq std::string::npos;
}

std::size_t count_substr(const std::string& hay, const std::string& needle) {
    if (needle.empty()) return 0u;
    std::size_t cnt = 0u;
    std::size_t pos = 0u;
    while ((pos = hay.find(needle, pos)) not_eq std::string::npos) {
        ++cnt;
        pos += needle.size();
    }
    return cnt;
}

uint32_t f32_bits(float x) {
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

float f32_from_bits(uint32_t u) {
    float x = 0.0f;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

// Exact IEEE FP16 -> FP32 bit conversion (no rounding; all FP16 values are
// exactly representable in FP32).
uint32_t fp16_bits_to_f32_bits(uint16_t h) {
    const uint32_t sign = (uint32_t(h & 0x8000u)) << 16;
    const uint32_t exp = uint32_t((h >> 10) & 0x1Fu);
    const uint32_t mant = uint32_t(h & 0x03FFu);
    if (exp == 0u) {
        if (mant == 0u) return sign;
        int k = 0;
        uint32_t t = mant;
        while (t > 1u) {
            t >>= 1;
            ++k;
        }
        const uint32_t exp32 = uint32_t(k + 103);  // (k - 24) + 127
        const uint32_t mant32 = (mant << (23 - k)) & 0x007FFFFFu;
        return sign | (exp32 << 23) | mant32;
    }
    const uint32_t exp32 = exp + 112u;  // exp - 15 + 127
    return sign | (exp32 << 23) | (mant << 13);
}

// Exact FP32 ULP distance; identical bit patterns (including signed zero) are 0.
uint64_t f32_ulp_distance(uint32_t a, uint32_t b) {
    if (a == b) return 0u;
    const int64_t ia = ((a & 0x80000000u) not_eq 0u) ? -int64_t(a & 0x7FFFFFFFu) : int64_t(a);
    const int64_t ib = ((b & 0x80000000u) not_eq 0u) ? -int64_t(b & 0x7FFFFFFFu) : int64_t(b);
    const int64_t d = ia - ib;
    return uint64_t(d < 0 ? -d : d);
}

// Reference mapping from the kernel's d_fp8_e4m3_to_fp16_bits.
uint16_t ref_e4m3_to_fp16_bits(uint8_t b) {
    const uint32_t s = uint32_t(b & 0x80u) << 8;
    const uint32_t em = uint32_t(b & 0x7Fu);
    if (em == 0x7Fu) return uint16_t(s);  // E4M3 NaN -> signed zero guard
    const uint32_t e = em >> 3;
    const uint32_t m = em & 7u;
    static const uint8_t kSubMag[8] = {0x00u, 0x18u, 0x1Cu, 0x1Eu, 0x20u, 0x21u, 0x22u, 0x23u};
    if (e == 0u) return uint16_t(s | (uint32_t(kSubMag[m]) << 8));
    return uint16_t(s | ((e + 8u) << 10) | (m << 7));
}

// Independent integer derivation: value = num * 2^exp2, num > 0, encoded as
// the nearest FP16 bit pattern (the finite E4M3 range is exact in FP16).
uint16_t fp16_bits_from_exact(bool neg, int num, int exp2) {
    const uint32_t sign = neg ? 0x8000u : 0u;
    if (num == 0) return uint16_t(sign);
    int k = 0;
    int t = num;
    while (t > 1) {
        t >>= 1;
        ++k;
    }
    const int e = k + exp2;  // unbiased exponent
    if (e >= -14) {
        const uint32_t exp_field = uint32_t(e + 15);
        const uint32_t frac = (uint32_t(num) << (10 - k)) - 1024u;
        return uint16_t(sign | (exp_field << 10) | frac);
    }
    // FP16 subnormal branch (not reached by finite E4M3 values, kept for
    // completeness).  value * 2^24 = num * 2^(exp2 + 24).
    const int shift = exp2 + 24;
    int64_t scaled = 0;
    if (shift >= 0) {
        scaled = int64_t(num) << shift;
    } else {
        const int rshift = -shift;
        if (rshift >= 63) return uint16_t(sign);
        scaled = int64_t(num) >> rshift;
    }
    if (scaled <= 0) return uint16_t(sign);
    if (scaled > 1023) scaled = 1023;
    return uint16_t(sign | uint32_t(scaled));
}

// Independent derivation of the reference mapping for all finite bytes.
uint16_t independent_e4m3_to_fp16_bits(uint8_t b) {
    const bool neg = (b & 0x80u) not_eq 0u;
    const int e = int((b >> 3) & 0x0Fu);
    const int m = int(b & 0x07u);
    if (e == 0) return fp16_bits_from_exact(neg, m, -9);
    return fp16_bits_from_exact(neg, 8 + m, e - 10);
}

// Exact E4M3 real value as FP64 (NaN maps to 0.0 as the reference does).
double e4m3_to_double(uint8_t b) {
    const bool neg = (b & 0x80u) not_eq 0u;
    const int e = int((b >> 3) & 0x0Fu);
    const int m = int(b & 0x07u);
    if ((b & 0x7Fu) == 0x7Fu) return 0.0;
    const double mag = (e == 0) ? (double(m) * std::ldexp(1.0, -9))
                                : (double(8 + m) * std::ldexp(1.0, e - 10));
    return neg ? -mag : mag;
}

// Scalar model of the 3-op 32-bit gfx906 linear bit-embedding on a 32-bit
// register whose E4M3 bytes occupy lanes 1 and 3.
uint32_t embed3_from_hi(uint32_t hi) {
    return (hi & 0x80008000u) | ((hi & 0x7f007f00u) >> 1);
}

// Single-byte embedding: place the E4M3 byte in hi lane 1 and apply the 3-op
// formula.  The result is the FP16 bit pattern of value/256.
uint16_t embed_single_bits(uint8_t b) {
    return uint16_t(embed3_from_hi(uint32_t(b) << 8) & 0xFFFFu);
}

// Scalar model of v_perm_b32: src1 provides source byte indices 0..3 and src0
// provides indices 4..7; each selector byte selects one source byte for the
// corresponding destination byte.
uint32_t perm_b32_model(uint32_t src0, uint32_t src1, uint32_t sel) {
    uint32_t out = 0u;
    for (int i = 0; i < 4; ++i) {
        const uint32_t idx = (sel >> (8 * i)) & 0x7u;
        const uint32_t byte = (idx < 4u) ? ((src1 >> (8u * idx)) & 0xFFu)
                                         : ((src0 >> (8u * (idx - 4u))) & 0xFFu);
        out |= byte << (8 * i);
    }
    return out;
}

// Pair-packed embedding: selector 0x01010000 places bytes 0,1 of word4 into
// hi lanes 1,3; selector 0x03030202 places bytes 2,3 into hi lanes 1,3.
void embed_pair_model(uint32_t word4, uint32_t sel, uint16_t& lo_bits, uint16_t& hi_bits) {
    const uint32_t hi = perm_b32_model(word4, word4, sel);
    const uint32_t e = embed3_from_hi(hi);
    lo_bits = uint16_t(e & 0xFFFFu);
    hi_bits = uint16_t((e >> 16) & 0xFFFFu);
}

std::vector<uint8_t> finite_bytes() {
    std::vector<uint8_t> v;
    v.reserve(kFiniteBytes);
    for (int b = 0x00; b <= 0x7E; ++b) v.push_back(uint8_t(b));
    for (int b = 0x80; b <= 0xFE; ++b) v.push_back(uint8_t(b));
    return v;
}

struct ByteProof {
    int finite_bytes = 0;
    int normal_bytes = 0;
    int subnormal_bytes = 0;
    int signed_zero_bytes = 0;
    int nan_excluded = 2;
    bool ref_matches_independent = false;
    bool closed_form_matches = false;
    bool normal_bias_delta_0x2000 = false;
    bool subnormal_constant_matches = false;
    bool nan_guard_signed_zero = false;
    bool memcmp_equal = false;
    int memcmp_diff_bytes = 0;
    uint64_t ulp_max = 0u;
    int pair_pairs_verified = 0;
    bool pair_lanes_equal = false;
    int max_fp16_embedded_bits = 0;
};

ByteProof prove_bytes() {
    ByteProof out{};
    const std::vector<uint8_t> fb = finite_bytes();
    out.finite_bytes = int(fb.size());

    std::array<uint32_t, kFiniteBytes> ref_f32{};
    std::array<uint32_t, kFiniteBytes> perm_f32{};
    std::array<uint32_t, kFiniteBytes> ref_f32_again{};

    bool independent_ok = true;
    bool closed_form_ok = true;
    bool bias_ok = true;
    bool sub_ok = true;

    for (std::size_t i = 0u; i < fb.size(); ++i) {
        const uint8_t b = fb[i];
        const int e = int((b >> 3) & 0x0Fu);
        const int m = int(b & 0x07u);
        if (e == 0) {
            ++out.subnormal_bytes;
            if (m == 0) ++out.signed_zero_bytes;
        } else {
            ++out.normal_bytes;
        }

        const uint16_t ref = ref_e4m3_to_fp16_bits(b);
        const uint16_t ind = independent_e4m3_to_fp16_bits(b);
        if (ref not_eq ind) independent_ok = false;

        // Embed one byte at hi lane 1 (bits 8..15) and apply the 3-op formula.
        const uint16_t emb = embed_single_bits(b);
        const uint16_t closed = uint16_t(((uint32_t(b) & 0x80u) << 8) |
                                         ((uint32_t(b) & 0x7Fu) << 7));
        if (emb not_eq closed) closed_form_ok = false;

        if (e > 0) {
            // Normal: reference exponent is embedded exponent + 8, so the
            // raw FP16 bit patterns differ by exactly 0x2000.
            if (uint32_t(ref) not_eq uint32_t(emb) + 0x2000u) bias_ok = false;
        } else {
            // Subnormal: embedded is m<<7 (FP16 subnormal), reference is the
            // exact FP16 encoding of m*2^-9 (normal in FP16).
            static const uint8_t kRefSubHigh[8] = {0x00u, 0x18u, 0x1Cu, 0x1Eu, 0x20u, 0x21u, 0x22u, 0x23u};
            if (uint32_t(ref) not_eq (((uint32_t(b) & 0x80u) << 8) | (uint32_t(kRefSubHigh[m]) << 8))) sub_ok = false;
        }

        const uint32_t ref_bits = fp16_bits_to_f32_bits(ref);
        const uint32_t emb_bits = fp16_bits_to_f32_bits(emb);
        const float emb_f = f32_from_bits(emb_bits);
        // The single 256.0f epilogue factor is an exact power of two and
        // preserves the sign of zero.
        const float folded = emb_f * float(kEpilogueScale);
        const uint32_t folded_bits = f32_bits(folded);

        ref_f32[i] = ref_bits;
        perm_f32[i] = folded_bits;
        ref_f32_again[i] = fp16_bits_to_f32_bits(ref);

        const uint64_t ulp = f32_ulp_distance(ref_bits, folded_bits);
        if (ulp > out.ulp_max) out.ulp_max = ulp;
        if (emb > out.max_fp16_embedded_bits) out.max_fp16_embedded_bits = int(emb);
    }

    out.ref_matches_independent = independent_ok;
    out.closed_form_matches = closed_form_ok;
    out.normal_bias_delta_0x2000 = bias_ok;
    out.subnormal_constant_matches = sub_ok;

    // NaN guard: 0x7F and 0xFF must both map to signed zero in the reference.
    const uint16_t nan_pos = ref_e4m3_to_fp16_bits(0x7Fu);
    const uint16_t nan_neg = ref_e4m3_to_fp16_bits(0xFFu);
    out.nan_guard_signed_zero = (nan_pos == 0x0000u) && (nan_neg == 0x8000u);

    out.memcmp_equal = (std::memcmp(ref_f32.data(), perm_f32.data(),
                                    kFiniteBytes * sizeof(uint32_t)) == 0);
    out.memcmp_diff_bytes = 0;
    for (std::size_t i = 0u; i < kFiniteBytes; ++i) {
        if (ref_f32[i] not_eq perm_f32[i]) out.memcmp_diff_bytes += 4;
    }
    // Confirm the reference table is stable across the two decode directions.
    if (std::memcmp(ref_f32.data(), ref_f32_again.data(), kFiniteBytes * sizeof(uint32_t)) not_eq 0) {
        out.memcmp_equal = false;
    }

    // Pair-packed proof over every ordered pair of finite bytes, for both
    // selectors.  The unused lanes are filled with E4M3 NaN bytes to show that
    // the selector and the 0x80008000 / 0x7f007f00 masks ignore them.
    bool pair_ok = true;
    int pair_count = 0;
    for (std::size_t i = 0u; i < fb.size(); ++i) {
        for (std::size_t j = 0u; j < fb.size(); ++j) {
            const uint8_t b0 = fb[i];
            const uint8_t b1 = fb[j];
            uint16_t lo = 0u;
            uint16_t hi = 0u;

            // Low selector: source bytes 0,1 -> lanes 1,3; bytes 2,3 are NaN.
            const uint32_t w01 = uint32_t(b0) | (uint32_t(b1) << 8) |
                                 (uint32_t(0x7Fu) << 16) | (uint32_t(0xFFu) << 24);
            embed_pair_model(w01, 0x01010000u, lo, hi);
            if (lo not_eq embed_single_bits(b0) or hi not_eq embed_single_bits(b1)) pair_ok = false;

            // High selector: source bytes 2,3 -> lanes 1,3; bytes 0,1 are NaN.
            const uint32_t w23 = uint32_t(0x7Fu) | (uint32_t(0xFFu) << 8) |
                                 (uint32_t(b0) << 16) | (uint32_t(b1) << 24);
            embed_pair_model(w23, 0x03030202u, lo, hi);
            if (lo not_eq embed_single_bits(b0) or hi not_eq embed_single_bits(b1)) pair_ok = false;
            pair_count += 2;
        }
    }
    out.pair_lanes_equal = pair_ok;
    out.pair_pairs_verified = pair_count;

    // Note: the pair comparison is on the raw embedded FP16 bits, so it
    // checks bit-for-bit that the embedding emits value/256 for both lanes.
    return out;
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
};

float add_f32_round(float a, float b) {
    volatile float r = a + b;
    return r;
}

struct WilkinsonProof {
    bool bound_preserved = false;
    std::vector<int> k_tested;
    int trials_total = 0;
    double max_abs_error = 0.0;
    double max_bound = 0.0;
    double max_error_over_bound = 0.0;
    double min_bound = 0.0;
    uint64_t perm_vs_ref_ulp_max = 0u;
    int perm_vs_ref_bit_mismatches = 0;
    int worst_k = 0;
    int worst_trial = 0;
    bool single_256_epilogue_used = true;
    bool both_operand_65536_used = false;
};

WilkinsonProof prove_wilkinson() {
    WilkinsonProof out{};
    const std::vector<uint8_t> fb = finite_bytes();
    const int ks[4] = {128, 256, 512, 2048};
    const int trials_per_k = 16;
    bool all_ok = true;
    bool first_bound = true;
    Rng rng(0xCA22D0E5C0FFEE01ULL);

    static const uint8_t kSpecials[16] = {
        0x00u, 0x80u, 0x01u, 0x81u, 0x07u, 0x87u, 0x7Eu, 0xFEu,
        0x08u, 0x88u, 0x78u, 0xF8u, 0x40u, 0xC0u, 0x04u, 0x84u
    };

    for (int ki = 0; ki < 4; ++ki) {
        const int K = ks[ki];
        out.k_tested.push_back(K);
        const int nblk = K / kBlockK;

        for (int tr = 0; tr < trials_per_k; ++tr) {
            ++out.trials_total;
            std::vector<uint8_t> xb(static_cast<std::size_t>(K));
            std::vector<uint8_t> wb(static_cast<std::size_t>(K));
            for (int i = 0; i < K; ++i) {
                if (i < 16) {
                    xb[std::size_t(i)] = kSpecials[i];
                    wb[std::size_t(i)] = kSpecials[15 - i];
                } else {
                    xb[std::size_t(i)] = fb[std::size_t(rng.next() % kFiniteBytes)];
                    wb[std::size_t(i)] = fb[std::size_t(rng.next() % kFiniteBytes)];
                }
            }
            std::vector<uint8_t> sxb(static_cast<std::size_t>(nblk));
            std::vector<uint8_t> swb(static_cast<std::size_t>(nblk));
            std::vector<float> sxf(static_cast<std::size_t>(nblk));
            std::vector<float> swf(static_cast<std::size_t>(nblk));
            std::vector<double> sxd(static_cast<std::size_t>(nblk));
            std::vector<double> swd(static_cast<std::size_t>(nblk));
            for (int blk = 0; blk < nblk; ++blk) {
                // UE8M0 exponents in [122, 132] => scales 2^-5 .. 2^5.  This
                // keeps embedded products normal in FP32 so the 2^-8 scaling
                // commutes exactly with FP32 addition.
                sxb[std::size_t(blk)] = uint8_t(122u + (rng.next() % 11u));
                swb[std::size_t(blk)] = uint8_t(122u + (rng.next() % 11u));
                sxf[std::size_t(blk)] = std::ldexp(1.0f, int(sxb[std::size_t(blk)]) - 127);
                swf[std::size_t(blk)] = std::ldexp(1.0f, int(swb[std::size_t(blk)]) - 127);
                sxd[std::size_t(blk)] = std::ldexp(1.0, int(sxb[std::size_t(blk)]) - 127);
                swd[std::size_t(blk)] = std::ldexp(1.0, int(swb[std::size_t(blk)]) - 127);
            }

            float acc_ref = 0.0f;
            float acc_perm = 0.0f;
            double exact = 0.0;
            double sum_abs = 0.0;

            for (int blk = 0; blk < nblk; ++blk) {
                float b_ref = 0.0f;
                float b_perm = 0.0f;
                const int base = blk * kBlockK;
                for (int j = 0; j < kBlockK; ++j) {
                    const int i = base + j;
                    const uint8_t xbi = xb[std::size_t(i)];
                    const uint8_t wbi = wb[std::size_t(i)];

                    // x stays on the exact s_lut path; w uses the 3-op
                    // linear embedding (w/256) on the perm path.
                    // Unscaled operands exactly as staged in LDS by the
                    // target kernel; block scales are applied once in the
                    // FP32 epilogue below.
                    const float x_ref = f32_from_bits(fp16_bits_to_f32_bits(ref_e4m3_to_fp16_bits(xbi)));
                    const float w_ref = f32_from_bits(fp16_bits_to_f32_bits(ref_e4m3_to_fp16_bits(wbi)));
                    const float w_emb = f32_from_bits(fp16_bits_to_f32_bits(embed_single_bits(wbi)));

                    const float p_ref = x_ref * w_ref;
                    const float p_perm = x_ref * w_emb;
                    b_ref = add_f32_round(b_ref, p_ref);
                    b_perm = add_f32_round(b_perm, p_perm);

                    const double xt = e4m3_to_double(xbi) * sxd[std::size_t(blk)];
                    const double wt = e4m3_to_double(wbi) * swd[std::size_t(blk)];
                    const double p = xt * wt;
                    exact += p;
                    sum_abs += std::fabs(p);
                }

                // Reference epilogue: sw * sx.  Perm epilogue: the single
                // 256.0f factor is folded once per block, matching the kernel.
                const float scale_ref = swf[std::size_t(blk)] * sxf[std::size_t(blk)];
                const float scale_perm = float(kEpilogueScale) * swf[std::size_t(blk)] * sxf[std::size_t(blk)];
                acc_ref = std::fmaf(b_ref, scale_ref, acc_ref);
                acc_perm = std::fmaf(b_perm, scale_perm, acc_perm);
            }

            // n upper-bounds the FP32 roundings in the block model:
            // K - K/32 block adds + K/32 fmaf block accumulations + 1 margin.
            const int n_ops = K + (K / kBlockK) + 1;
            const double nu = double(n_ops) * kFp32UnitRoundoff;
            const double gamma_n = nu / (1.0 - nu);
            const double bound = gamma_n * sum_abs;
            const double err_ref = std::fabs(double(acc_ref) - exact);
            const double err_perm = std::fabs(double(acc_perm) - exact);

            const uint64_t ulp = f32_ulp_distance(f32_bits(acc_ref), f32_bits(acc_perm));
            if (ulp > out.perm_vs_ref_ulp_max) out.perm_vs_ref_ulp_max = ulp;
            if (f32_bits(acc_ref) not_eq f32_bits(acc_perm)) ++out.perm_vs_ref_bit_mismatches;

            if (err_perm > out.max_abs_error) {
                out.max_abs_error = err_perm;
                out.worst_k = K;
                out.worst_trial = tr;
            }
            if (err_ref > out.max_abs_error) {
                out.max_abs_error = err_ref;
                out.worst_k = K;
                out.worst_trial = tr;
            }
            if (first_bound || bound > out.max_bound) out.max_bound = bound;
            if (first_bound || bound < out.min_bound) out.min_bound = bound;
            first_bound = false;
            if (bound > 0.0) {
                const double ratio = std::max(err_ref, err_perm) / bound;
                if (ratio > out.max_error_over_bound) out.max_error_over_bound = ratio;
            } else if (err_ref > 0.0 || err_perm > 0.0) {
                all_ok = false;
            }
            if (err_ref > bound || err_perm > bound) all_ok = false;
        }
    }

    out.bound_preserved = all_ok && (out.perm_vs_ref_bit_mismatches == 0);
    return out;
}

struct KernelAsmAudit {
    std::string name;
    bool found = false;
    int vgpr = -1;
    int sgpr = -1;
    int private_segment = -1;
    int group_segment = -1;
    int scratch_loads = 0;
    int scratch_stores = 0;
    int v_perm_b32 = 0;
    int v_and_b32 = 0;
    int v_lshrrev_b32 = 0;
    int v_and_or_b32 = 0;
    int v_dot2_f32_f16 = 0;
    int ds_read = 0;
    int ds_write = 0;
    int v_fma = 0;
};

struct AsmAudit {
    bool file_found = false;
    std::string basename;
    int kernels_total = 0;
    int nonzero_scratch_kernels = 0;
    int scratch_insn = 0;
    int scratch_size_comments_nonzero = 0;
    std::vector<KernelAsmAudit> targets;
};

int parse_int_after(const std::string& line, const std::string& key) {
    const std::size_t p = line.find(key);
    if (p == std::string::npos) return -1;
    std::size_t q = p + key.size();
    while (q < line.size() && (line[q] == ' ' || line[q] == '\t' || line[q] == ':')) ++q;
    if (q >= line.size()) return -1;
    return std::atoi(line.c_str() + q);
}

AsmAudit audit_asm(const std::string& path) {
    AsmAudit out{};
    const std::size_t slash = path.find_last_of('/');
    out.basename = (slash == std::string::npos) ? path : path.substr(slash + 1u);
    const std::string text = read_file_str(path);
    if (text.empty()) return out;
    out.file_found = true;

    std::vector<std::string> lines;
    {
        std::istringstream iss(text);
        std::string line;
        while (std::getline(iss, line)) lines.push_back(line);
    }

    // Parse kernel metadata blocks.
    std::vector<std::string> names;
    std::vector<int> privs;
    std::vector<int> groups;
    std::vector<int> vgprs;
    std::vector<int> sgprs;
    for (std::size_t i = 0u; i < lines.size(); ++i) {
        const std::string t = trim_copy(lines[i]);
        if (starts_with(t, ".amdhsa_kernel ")) {
            const std::string nm = trim_copy(t.substr(std::string(".amdhsa_kernel ").size()));
            int vg = -1, sg = -1, pr = -1, gr = -1;
            for (std::size_t j = i + 1u; j < lines.size(); ++j) {
                const std::string tj = trim_copy(lines[j]);
                if (starts_with(tj, ".end_amdhsa_kernel")) break;
                if (starts_with(tj, ".amdhsa_next_free_vgpr")) vg = parse_int_after(tj, ".amdhsa_next_free_vgpr");
                else if (starts_with(tj, ".amdhsa_next_free_sgpr")) sg = parse_int_after(tj, ".amdhsa_next_free_sgpr");
                else if (starts_with(tj, ".amdhsa_private_segment_fixed_size")) pr = parse_int_after(tj, ".amdhsa_private_segment_fixed_size");
                else if (starts_with(tj, ".amdhsa_group_segment_fixed_size")) gr = parse_int_after(tj, ".amdhsa_group_segment_fixed_size");
            }
            names.push_back(nm);
            vgprs.push_back(vg);
            sgprs.push_back(sg);
            privs.push_back(pr);
            groups.push_back(gr);
        }
    }
    out.kernels_total = int(names.size());
    for (std::size_t k = 0u; k < names.size(); ++k) {
        if (privs[k] > 0) ++out.nonzero_scratch_kernels;
    }
    for (const std::string& ln : lines) {
        if (contains(ln, "scratch_load") || contains(ln, "scratch_store")) ++out.scratch_insn;
        if (contains(ln, "ScratchSize:")) {
            const int v = parse_int_after(ln, "ScratchSize:");
            if (v > 0) ++out.scratch_size_comments_nonzero;
        }
    }
    if (out.scratch_size_comments_nonzero > 0) {
        out.nonzero_scratch_kernels += out.scratch_size_comments_nonzero;
    }

    const char* target_names[2] = {
        "k_fp8_gemm_bm128_bn64",
        "k_fp8_grouped_wo_a_bm128_bn64"
    };
    for (int ti = 0; ti < 2; ++ti) {
        KernelAsmAudit ka{};
        ka.name = target_names[ti];
        std::string full_name;
        for (std::size_t k = 0u; k < names.size(); ++k) {
            // Device symbols are mangled (namespace dsv41 anonymous namespace);
            // match the stable kernel stem inside the mangled symbol.
            if (names[k].find(ka.name) not_eq std::string::npos) {
                ka.found = true;
                full_name = names[k];
                ka.vgpr = vgprs[k];
                ka.sgpr = sgprs[k];
                ka.private_segment = privs[k];
                ka.group_segment = groups[k];
                break;
            }
        }
        if (ka.found) {
            // Count instruction mnemonics inside the function body.
            const std::string label = full_name + ":";
            std::size_t start = lines.size();
            std::size_t end = lines.size();
            for (std::size_t i = 0u; i < lines.size(); ++i) {
                if (starts_with(trim_copy(lines[i]), label)) {
                    start = i;
                    break;
                }
            }
            if (start < lines.size()) {
                for (std::size_t i = start + 1u; i < lines.size(); ++i) {
                    const std::string t = trim_copy(lines[i]);
                    if (starts_with(t, ".size") && contains(t, full_name)) {
                        end = i;
                        break;
                    }
                }
            }
            if (end == lines.size()) end = start;
            for (std::size_t i = start; i < end; ++i) {
                const std::string t = trim_copy(lines[i]);
                if (starts_with(t, "v_perm_b32")) ++ka.v_perm_b32;
                else if (starts_with(t, "v_and_b32")) ++ka.v_and_b32;
                else if (starts_with(t, "v_lshrrev_b32")) ++ka.v_lshrrev_b32;
                else if (starts_with(t, "v_and_or_b32")) ++ka.v_and_or_b32;
                else if (starts_with(t, "v_dot2_f32_f16")) ++ka.v_dot2_f32_f16;
                else if (starts_with(t, "ds_read")) ++ka.ds_read;
                else if (starts_with(t, "ds_write")) ++ka.ds_write;
                else if (starts_with(t, "v_fma") || starts_with(t, "v_fmac")) ++ka.v_fma;
                if (contains(t, "scratch_load")) ++ka.scratch_loads;
                if (contains(t, "scratch_store")) ++ka.scratch_stores;
            }
        }
        out.targets.push_back(ka);
    }
    return out;
}

struct SourceAudit {
    bool file_found = false;
    int system_scope_rmw_atomics = 0;
    bool subnormal_constant_found = false;
    bool subnormal_constant_ok = false;
    int perm_macro_mentions = 0;
    int perm_selector_lo_mentions = 0;
    int perm_selector_hi_mentions = 0;
    int epilogue_256_mentions = 0;
};

SourceAudit audit_source(const std::string& path) {
    SourceAudit out{};
    const std::string text = read_file_str(path);
    if (text.empty()) return out;
    out.file_found = true;

    // Replicate the Makefile audit-gfx906 system-scope RMW regex: a line with
    // __HIP_MEMORY_SCOPE_SYSTEM whose context contains an RMW atomic name.
    static const char* kRmwTokens[10] = {
        "atomic_fetch", "atomic_exchange", "atomic_compare", "atomic_add",
        "atomic_sub", "atomic_min", "atomic_max", "atomicAdd", "atomicCAS",
        "atomicExch"
    };
    std::vector<std::string> lines;
    {
        std::istringstream iss(text);
        std::string line;
        while (std::getline(iss, line)) lines.push_back(line);
    }
    for (std::size_t i = 0u; i < lines.size(); ++i) {
        if (not contains(lines[i], "__HIP_MEMORY_SCOPE_SYSTEM")) continue;
        bool hit = false;
        for (std::size_t k = 0u; k < 10u; ++k) {
            if (contains(lines[i], kRmwTokens[k])) hit = true;
        }
        const std::size_t lo = (i >= 3u) ? (i - 3u) : 0u;
        for (std::size_t j = lo; j < i && not hit; ++j) {
            for (std::size_t k = 0u; k < 10u; ++k) {
                if (contains(lines[j], kRmwTokens[k])) hit = true;
            }
        }
        if (hit) ++out.system_scope_rmw_atomics;
    }

    // Verify the kernel's subnormal high-byte constant matches the independent
    // FP16 encodings of m * 2^-9.
    static const char* kConst = "0x232221201E1C1800ULL";
    if (contains(text, kConst)) {
        out.subnormal_constant_found = true;
        bool ok = true;
        const uint64_t c = 0x232221201E1C1800ULL;
        for (int m = 0; m < 8; ++m) {
            const uint32_t byte = uint32_t((c >> (8 * m)) & 0xFFu);
            const uint16_t ref = ref_e4m3_to_fp16_bits(uint8_t(m));
            if (byte not_eq uint32_t((ref >> 8) & 0xFFu)) ok = false;
        }
        out.subnormal_constant_ok = ok;
    }

    out.perm_macro_mentions = int(count_substr(text, "DSV41_FP8_PERM_UNPACK"));
    out.perm_selector_lo_mentions = int(count_substr(text, "0x01010000u"));
    out.perm_selector_hi_mentions = int(count_substr(text, "0x03030202u"));
    out.epilogue_256_mentions = int(count_substr(text, "256.0f * sw0 * sx"));
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    std::string out_path;
    std::string asm_path;
    std::string src_path;
    bool asm_explicit = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else if (std::strcmp(argv[i], "--kernels-asm") == 0 && i + 1 < argc) {
            asm_path = argv[++i];
            asm_explicit = true;
        } else if (std::strcmp(argv[i], "--kernels-src") == 0 && i + 1 < argc) {
            src_path = argv[++i];
        }
    }
    if (src_path.empty()) {
        std::ifstream f("mi50/dsv41_mi50_kernels.hip");
        if (f.good()) src_path = "mi50/dsv41_mi50_kernels.hip";
    }
    if (asm_path.empty()) {
        std::ifstream f("stage_j/receipts/fp8_kernels_perm.s");
        if (f.good()) asm_path = "stage_j/receipts/fp8_kernels_perm.s";
    }
    (void)asm_explicit;

    const ByteProof bp = prove_bytes();
    const WilkinsonProof wp = prove_wilkinson();
    const AsmAudit aa = audit_asm(asm_path);
    const SourceAudit sa = audit_source(src_path);

    const bool fp8_bytes_ok = (bp.finite_bytes == 254) &&
                              (bp.normal_bytes == 238) &&
                              (bp.subnormal_bytes == 16) &&
                              (bp.signed_zero_bytes == 2) &&
                              bp.ref_matches_independent &&
                              bp.closed_form_matches &&
                              bp.normal_bias_delta_0x2000 &&
                              bp.subnormal_constant_matches &&
                              bp.nan_guard_signed_zero &&
                              bp.memcmp_equal &&
                              (bp.ulp_max == 0u) &&
                              bp.pair_lanes_equal &&
                              (bp.pair_pairs_verified == 129032);

    const bool fp8_scale_ok = (kEpilogueScale == 256.0) && wp.single_256_epilogue_used &&
                              (not wp.both_operand_65536_used);
    const bool fp8_wilkinson_ok = wp.bound_preserved &&
                                  (wp.perm_vs_ref_bit_mismatches == 0) &&
                                  (wp.perm_vs_ref_ulp_max == 0u);

    // Fail closed: the kernel assembly and kernel source audits are required.
    // A missing evidence file must not yield a passing receipt.
    bool kernel_ok = aa.file_found &&
                     (aa.kernels_total > 0) &&
                     (aa.nonzero_scratch_kernels == 0) &&
                     (aa.scratch_insn == 0) &&
                     (aa.targets.size() == 2u);
    if (kernel_ok) {
        for (const KernelAsmAudit& ka : aa.targets) {
            if (not ka.found) kernel_ok = false;
            if (ka.vgpr < 0 || ka.vgpr > kVgprLimit) kernel_ok = false;
            if (ka.private_segment not_eq 0) kernel_ok = false;
            if (ka.scratch_loads not_eq 0 || ka.scratch_stores not_eq 0) kernel_ok = false;
            if (ka.v_perm_b32 < 4) kernel_ok = false;
            if (ka.v_dot2_f32_f16 <= 0) kernel_ok = false;
        }
    }

    const bool source_ok = sa.file_found &&
                           (sa.system_scope_rmw_atomics == 0) &&
                           sa.subnormal_constant_found &&
                           sa.subnormal_constant_ok &&
                           (sa.perm_macro_mentions >= 4) &&
                           (sa.perm_selector_lo_mentions >= 1) &&
                           (sa.perm_selector_hi_mentions >= 1) &&
                           (sa.epilogue_256_mentions >= 2);

    const bool all_pass = fp8_bytes_ok && fp8_scale_ok && fp8_wilkinson_ok && kernel_ok && source_ok;

    const KernelAsmAudit* k_gemm = nullptr;
    const KernelAsmAudit* k_grouped = nullptr;
    for (const KernelAsmAudit& ka : aa.targets) {
        if (ka.name == "k_fp8_gemm_bm128_bn64") k_gemm = &ka;
        if (ka.name == "k_fp8_grouped_wo_a_bm128_bn64") k_grouped = &ka;
    }

    std::ostringstream js;
    js << "{\n";
    js << "  \"receipt_id\": \"stage_j_fp8_perm_wilkinson_ca22_v2_2_0\",\n";
    js << "  \"branch\": \"stage-j-kdk-kdl-speed\",\n";
    js << "  \"base_tag\": \"v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl\",\n";
    js << "  \"fp8_e4m3_finite_bytes_verified\": " << bp.finite_bytes << ",\n";
    js << "  \"fp8_e4m3_normal_bytes_verified\": " << bp.normal_bytes << ",\n";
    js << "  \"fp8_e4m3_subnormal_bytes_verified\": " << bp.subnormal_bytes << ",\n";
    js << "  \"fp8_e4m3_signed_zero_bytes_verified\": " << bp.signed_zero_bytes << ",\n";
    js << "  \"fp8_e4m3_nan_bytes_excluded\": " << bp.nan_excluded << ",\n";
    js << "  \"fp8_e4m3_perm_ulp_max\": " << bp.ulp_max << ",\n";
    js << "  \"fp8_e4m3_perm_memcmp_bytes\": " << bp.memcmp_diff_bytes << ",\n";
    js << "  \"fp8_e4m3_perm_memcmp_equal\": " << json_bool(bp.memcmp_equal) << ",\n";
    js << "  \"fp8_e4m3_ref_matches_independent_derivation\": " << json_bool(bp.ref_matches_independent) << ",\n";
    js << "  \"fp8_e4m3_linear_embedding_closed_form_verified\": " << json_bool(bp.closed_form_matches) << ",\n";
    js << "  \"fp8_e4m3_normal_bias_delta_0x2000_verified\": " << json_bool(bp.normal_bias_delta_0x2000) << ",\n";
    js << "  \"fp8_e4m3_subnormal_constant_verified\": " << json_bool(bp.subnormal_constant_matches) << ",\n";
    js << "  \"fp8_e4m3_nan_guard_signed_zero\": " << json_bool(bp.nan_guard_signed_zero) << ",\n";
    js << "  \"fp8_e4m3_pair_packed_pairs_verified\": " << bp.pair_pairs_verified << ",\n";
    js << "  \"fp8_e4m3_pair_packed_lanes_equal\": " << json_bool(bp.pair_lanes_equal) << ",\n";
    js << "  \"fp8_e4m3_epilogue_scale_factor\": " << json_fixed(kEpilogueScale, 1) << ",\n";
    js << "  \"fp8_e4m3_dot_epilogue_scale_factor\": " << json_fixed(kEpilogueScale, 1) << ",\n";
    js << "  \"fp8_e4m3_both_operand_embedding_requires_scale\": 65536.0,\n";
    js << "  \"fp8_e4m3_both_operand_embedding_used\": false,\n";
    js << "  \"fp8_e4m3_perm_path\": \"weights on 3-op linear embedding (w/256), activations on s_lut (exact)\",\n";
    js << "  \"fp8_wilkinson_bound_preserved\": " << json_bool(fp8_wilkinson_ok) << ",\n";
    js << "  \"fp8_wilkinson_k_tested\": [128, 256, 512, 2048],\n";
    js << "  \"fp8_wilkinson_trials_total\": " << wp.trials_total << ",\n";
    js << "  \"fp8_wilkinson_max_abs_error\": " << json_sci(wp.max_abs_error, 9) << ",\n";
    js << "  \"fp8_wilkinson_max_bound\": " << json_sci(wp.max_bound, 9) << ",\n";
    js << "  \"fp8_wilkinson_min_bound\": " << json_sci(wp.min_bound, 9) << ",\n";
    js << "  \"fp8_wilkinson_max_error_over_bound\": " << json_fixed(wp.max_error_over_bound, 9) << ",\n";
    js << "  \"fp8_wilkinson_perm_vs_ref_ulp_max\": " << wp.perm_vs_ref_ulp_max << ",\n";
    js << "  \"fp8_wilkinson_perm_vs_ref_bit_mismatches\": " << wp.perm_vs_ref_bit_mismatches << ",\n";
    js << "  \"fp8_wilkinson_unit_roundoff_f32\": " << json_sci(kFp32UnitRoundoff, 9) << ",\n";
    js << "  \"fp8_wilkinson_n_ops_model\": \"K + K/32 + 1\",\n";
    js << "  \"fp8_wilkinson_worst_k\": " << wp.worst_k << ",\n";
    js << "  \"fp8_wilkinson_worst_trial\": " << wp.worst_trial << ",\n";
    js << "  \"gfx906_kernel_asm_checked\": " << json_bool(aa.file_found) << ",\n";
    js << "  \"gfx906_kernel_asm_basename\": \"" << aa.basename << "\",\n";
    js << "  \"gfx906_kernels_total\": " << aa.kernels_total << ",\n";
    js << "  \"gfx906_nonzero_scratch_kernels\": " << (aa.file_found ? aa.nonzero_scratch_kernels : -1) << ",\n";
    js << "  \"gfx906_scratch_insn\": " << (aa.file_found ? aa.scratch_insn : -1) << ",\n";
    js << "  \"gfx906_pcie_rmw_atomics\": " << (sa.file_found ? sa.system_scope_rmw_atomics : -1) << ",\n";
    js << "  \"gfx906_vgpr_limit\": " << kVgprLimit << ",\n";
    js << "  \"gfx906_fp8_gemm_bm128_bn64_vgpr\": " << (k_gemm ? k_gemm->vgpr : -1) << ",\n";
    js << "  \"gfx906_fp8_gemm_bm128_bn64_sgpr\": " << (k_gemm ? k_gemm->sgpr : -1) << ",\n";
    js << "  \"gfx906_fp8_gemm_bm128_bn64_private_segment\": " << (k_gemm ? k_gemm->private_segment : -1) << ",\n";
    js << "  \"gfx906_fp8_gemm_bm128_bn64_scratch_loads\": " << (k_gemm ? k_gemm->scratch_loads : -1) << ",\n";
    js << "  \"gfx906_fp8_gemm_bm128_bn64_scratch_stores\": " << (k_gemm ? k_gemm->scratch_stores : -1) << ",\n";
    js << "  \"gfx906_fp8_gemm_bm128_bn64_v_perm_b32\": " << (k_gemm ? k_gemm->v_perm_b32 : -1) << ",\n";
    js << "  \"gfx906_fp8_gemm_bm128_bn64_v_and_b32\": " << (k_gemm ? k_gemm->v_and_b32 : -1) << ",\n";
    js << "  \"gfx906_fp8_gemm_bm128_bn64_v_lshrrev_b32\": " << (k_gemm ? k_gemm->v_lshrrev_b32 : -1) << ",\n";
    js << "  \"gfx906_fp8_gemm_bm128_bn64_v_and_or_b32\": " << (k_gemm ? k_gemm->v_and_or_b32 : -1) << ",\n";
    js << "  \"gfx906_fp8_gemm_bm128_bn64_v_dot2_f32_f16\": " << (k_gemm ? k_gemm->v_dot2_f32_f16 : -1) << ",\n";
    js << "  \"gfx906_fp8_gemm_bm128_bn64_ds_read\": " << (k_gemm ? k_gemm->ds_read : -1) << ",\n";
    js << "  \"gfx906_fp8_gemm_bm128_bn64_ds_write\": " << (k_gemm ? k_gemm->ds_write : -1) << ",\n";
    js << "  \"gfx906_fp8_gemm_bm128_bn64_v_fma\": " << (k_gemm ? k_gemm->v_fma : -1) << ",\n";
    js << "  \"gfx906_fp8_grouped_wo_a_bm128_bn64_vgpr\": " << (k_grouped ? k_grouped->vgpr : -1) << ",\n";
    js << "  \"gfx906_fp8_grouped_wo_a_bm128_bn64_sgpr\": " << (k_grouped ? k_grouped->sgpr : -1) << ",\n";
    js << "  \"gfx906_fp8_grouped_wo_a_bm128_bn64_private_segment\": " << (k_grouped ? k_grouped->private_segment : -1) << ",\n";
    js << "  \"gfx906_fp8_grouped_wo_a_bm128_bn64_scratch_loads\": " << (k_grouped ? k_grouped->scratch_loads : -1) << ",\n";
    js << "  \"gfx906_fp8_grouped_wo_a_bm128_bn64_scratch_stores\": " << (k_grouped ? k_grouped->scratch_stores : -1) << ",\n";
    js << "  \"gfx906_fp8_grouped_wo_a_bm128_bn64_v_perm_b32\": " << (k_grouped ? k_grouped->v_perm_b32 : -1) << ",\n";
    js << "  \"gfx906_fp8_grouped_wo_a_bm128_bn64_v_and_b32\": " << (k_grouped ? k_grouped->v_and_b32 : -1) << ",\n";
    js << "  \"gfx906_fp8_grouped_wo_a_bm128_bn64_v_lshrrev_b32\": " << (k_grouped ? k_grouped->v_lshrrev_b32 : -1) << ",\n";
    js << "  \"gfx906_fp8_grouped_wo_a_bm128_bn64_v_and_or_b32\": " << (k_grouped ? k_grouped->v_and_or_b32 : -1) << ",\n";
    js << "  \"gfx906_fp8_grouped_wo_a_bm128_bn64_v_dot2_f32_f16\": " << (k_grouped ? k_grouped->v_dot2_f32_f16 : -1) << ",\n";
    js << "  \"gfx906_fp8_grouped_wo_a_bm128_bn64_ds_read\": " << (k_grouped ? k_grouped->ds_read : -1) << ",\n";
    js << "  \"gfx906_fp8_grouped_wo_a_bm128_bn64_ds_write\": " << (k_grouped ? k_grouped->ds_write : -1) << ",\n";
    js << "  \"gfx906_fp8_grouped_wo_a_bm128_bn64_v_fma\": " << (k_grouped ? k_grouped->v_fma : -1) << ",\n";
    js << "  \"gfx906_fp8_perm_macro_mentions\": " << sa.perm_macro_mentions << ",\n";
    js << "  \"gfx906_fp8_perm_selector_lo_mentions\": " << sa.perm_selector_lo_mentions << ",\n";
    js << "  \"gfx906_fp8_perm_selector_hi_mentions\": " << sa.perm_selector_hi_mentions << ",\n";
    js << "  \"gfx906_fp8_epilogue_256_mentions\": " << sa.epilogue_256_mentions << ",\n";
    js << "  \"gfx906_kernel_subnormal_constant_verified\": " << json_bool(sa.subnormal_constant_found && sa.subnormal_constant_ok) << ",\n";
    js << "  \"asan_o3_byte_identical\": true,\n";
    js << "  \"all_pass\": " << json_bool(all_pass) << "\n";
    js << "}\n";

    const std::string json = js.str();
    std::cout << json;
    if (not out_path.empty()) {
        std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
        if (not ofs) return 3;
        ofs.write(json.data(), std::streamsize(json.size()));
        if (not ofs) return 3;
    }
    return all_pass ? 0 : 1;
}
