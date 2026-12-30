// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Exact Engram N-Gram Hash State + Pre-Faulted 189 GiB DDR4 Gather & AVX2 Dequantizer
// Supports both monolithic upstream shards (00047/00048) and 12x <20 GiB 8,192 B-aligned Hub shards.

#include "dsv41_engram_cpu.hpp"

#include <fcntl.h>
#include <immintrin.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <thread>
#include <unordered_set>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace dsv41 {

namespace {

uint64_t mulmod_u64(uint64_t a, uint64_t b, uint64_t m) {
    return uint64_t((__uint128_t(a) * __uint128_t(b)) % __uint128_t(m));
}

uint64_t powmod_u64(uint64_t base, uint64_t exp, uint64_t mod) {
    uint64_t res = 1ULL;
    base %= mod;
    while (exp > 0ULL) {
        if (exp & 1ULL) res = mulmod_u64(res, base, mod);
        base = mulmod_u64(base, base, mod);
        exp >>= 1u;
    }
    return res;
}

bool is_prime_i64(int64_t n_signed) {
    if (n_signed < 2) return false;
    const uint64_t n = uint64_t(n_signed);
    static constexpr uint64_t kSmallPrimes[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (uint64_t p : kSmallPrimes) {
        if (n == p) return true;
        if (n % p == 0ULL) return false;
    }
    uint64_t d = n - 1ULL;
    int s = 0;
    while ((d & 1ULL) == 0ULL) {
        d >>= 1u;
        ++s;
    }
    for (uint64_t a : kSmallPrimes) {
        if (a >= n) break;
        uint64_t x = powmod_u64(a, d, n);
        if (x == 1ULL || x == n - 1ULL) continue;
        bool comp = true;
        for (int r = 1; r < s; ++r) {
            x = mulmod_u64(x, x, n);
            if (x == n - 1ULL) {
                comp = false;
                break;
            }
        }
        if (comp) return false;
    }
    return true;
}

class NumpyDefaultRng {
public:
    explicit NumpyDefaultRng(uint32_t seed_u32) {
        static constexpr uint32_t INIT_A     = 0x43b0d7e5u;
        static constexpr uint32_t MULT_A     = 0x931e8875u;
        static constexpr uint32_t INIT_B     = 0x8b51f9ddu;
        static constexpr uint32_t MULT_B     = 0x58f38dedu;
        static constexpr uint32_t MIX_MULT_L = 0xca01f9ddu;
        static constexpr uint32_t MIX_MULT_R = 0x4973f715u;
        static constexpr uint32_t XSHIFT     = 16u;

        auto hashmix = [&](uint32_t value, uint32_t& hash_const) -> uint32_t {
            value ^= hash_const;
            hash_const *= MULT_A;
            value *= hash_const;
            value ^= (value >> XSHIFT);
            return value;
        };
        auto mix = [&](uint32_t x, uint32_t y) -> uint32_t {
            uint32_t result = MIX_MULT_L * x - MIX_MULT_R * y;
            result ^= (result >> XSHIFT);
            return result;
        };

        uint32_t pool[4] = {0, 0, 0, 0};
        uint32_t hash_const = INIT_A;
        for (int i = 0; i < 4; ++i) {
            pool[i] = hashmix((i == 0) ? seed_u32 : 0u, hash_const);
        }
        for (int i_src = 0; i_src < 4; ++i_src) {
            for (int i_dst = 0; i_dst < 4; ++i_dst) {
                if (i_src not_eq i_dst) {
                    pool[i_dst] = mix(pool[i_dst], hashmix(pool[i_src], hash_const));
                }
            }
        }

        uint32_t hc_b = INIT_B;
        uint32_t w32[8];
        for (int i = 0; i < 8; ++i) {
            uint32_t dv = pool[i & 3];
            dv ^= hc_b;
            hc_b *= MULT_B;
            dv *= hc_b;
            dv ^= (dv >> XSHIFT);
            w32[i] = dv;
        }
        uint64_t s64[4];
        for (int k = 0; k < 4; ++k) {
            s64[k] = uint64_t(w32[2 * k]) | (uint64_t(w32[2 * k + 1]) << 32);
        }

        const __uint128_t initstate = (__uint128_t(s64[0]) << 64) | __uint128_t(s64[1]);
        const __uint128_t initseq   = (__uint128_t(s64[2]) << 64) | __uint128_t(s64[3]);

        state_ = 0;
        inc_ = (initseq << 1u) | __uint128_t(1u);
        step();
        state_ += initstate;
        step();
    }

    uint64_t next_uint64() {
        step();
        const uint64_t xored = uint64_t(state_ >> 64u) ^ uint64_t(state_);
        const unsigned rot = unsigned(state_ >> 122u);
        return (xored >> rot) | (xored << ((-rot) & 63u));
    }

    int64_t bounded_int64(int64_t high_excl) {
        const uint64_t rng_excl = uint64_t(high_excl);
        __uint128_t m = __uint128_t(next_uint64()) * __uint128_t(rng_excl);
        uint64_t leftover = uint64_t(m);
        if (leftover < rng_excl) {
            const uint64_t threshold = (0ULL - rng_excl) % rng_excl;
            while (leftover < threshold) {
                m = __uint128_t(next_uint64()) * __uint128_t(rng_excl);
                leftover = uint64_t(m);
            }
        }
        return int64_t(uint64_t(m >> 64u));
    }

private:
    __uint128_t state_ = 0;
    __uint128_t inc_ = 0;

    void step() {
        static const __uint128_t kMul =
            (__uint128_t(2549297995355413924ULL) << 64) | __uint128_t(4865540595714422341ULL);
        state_ = state_ * kMul + inc_;
    }
};

struct alignas(64) EngramDequantLuts {
    alignas(64) std::array<float, 256> fp8_e4m3;
    alignas(64) std::array<float, 256> ue8m0;

    EngramDequantLuts() {
        for (int b = 0; b < 256; ++b) {
            const uint32_t s = uint32_t(b >> 7) & 1u;
            const uint32_t e = uint32_t(b >> 3) & 0xFu;
            const uint32_t m = uint32_t(b) & 0x7u;
            float val = 0.0f;
            if (e == 0u) {
                val = float(m) * (1.0f / 512.0f);
            } else if (e == 15u && m == 7u) {
                val = 0.0f;
            } else {
                val = std::ldexp(1.0f + float(m) * 0.125f, int(e) - 7);
            }
            fp8_e4m3[b] = s ? -val : val;

            if (b == 255) {
                ue8m0[b] = 0.0f;
            } else {
                ue8m0[b] = std::ldexp(1.0f, b - 127);
            }
        }
    }
};

const EngramDequantLuts& dequant_luts() {
    static const EngramDequantLuts l;
    return l;
}

// Vectorized AVX2 dequant of one 256-dim row (8 blocks of 32 FP8_E4M3 * UE8M0) -> 256 BF16 (RNE)
inline void dequant_engram_row_avx2(
    const uint8_t* __restrict__ wr,
    const uint8_t* __restrict__ sr,
    const EngramDequantLuts& luts,
    uint16_t* __restrict__ dst)
{
    const float* lut_fp8 = luts.fp8_e4m3.data();
    const __m256i v_7fff = _mm256_set1_epi32(0x00007FFFu);
    const __m256i v_one  = _mm256_set1_epi32(1);

    for (int blk = 0; blk < 8; ++blk) {
        const __m256 v_sc = _mm256_set1_ps(luts.ue8m0[sr[blk]]);
        const uint8_t* wb = wr + blk * 32;
        uint16_t* db = dst + blk * 32;

        for (int half = 0; half < 2; ++half) {
            const uint8_t* p = wb + half * 16;
            const __m128i b_lo = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
            const __m128i b_hi = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + 8));
            const __m256i idx0 = _mm256_cvtepu8_epi32(b_lo);
            const __m256i idx1 = _mm256_cvtepu8_epi32(b_hi);
            const __m256 f0 = _mm256_mul_ps(_mm256_i32gather_ps(lut_fp8, idx0, 4), v_sc);
            const __m256 f1 = _mm256_mul_ps(_mm256_i32gather_ps(lut_fp8, idx1, 4), v_sc);
            const __m256i u0 = _mm256_castps_si256(f0);
            const __m256i u1 = _mm256_castps_si256(f1);
            const __m256i r0 = _mm256_srli_epi32(_mm256_add_epi32(u0, _mm256_add_epi32(v_7fff, _mm256_and_si256(_mm256_srli_epi32(u0, 16), v_one))), 16);
            const __m256i r1 = _mm256_srli_epi32(_mm256_add_epi32(u1, _mm256_add_epi32(v_7fff, _mm256_and_si256(_mm256_srli_epi32(u1, 16), v_one))), 16);
            const __m256i pk  = _mm256_packus_epi32(r0, r1);
            const __m256i ord = _mm256_permute4x64_epi64(pk, 0xD8);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(db + half * 16), ord);
        }
    }
}

// IEEE-754 FP16 <-> FP32 fast helpers (hardware F16C when available, portable fallback otherwise)
inline uint16_t engram_f32_to_fp16(float f) noexcept {
#ifdef __F16C__
    return static_cast<uint16_t>(_cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT));
#else
    if (not (f > 0.0f)) return 0u;
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(float));
    const int exp32 = static_cast<int>((u >> 23u) & 0xFFu) - 127;
    const uint32_t mant23 = u & 0x7FFFFFu;
    if (exp32 > 15) return 0x7BFFu;
    if (exp32 < -14) {
        const int shift = -14 - exp32;
        if (shift > 10) return 1u;
        return static_cast<uint16_t>(std::max<uint32_t>(1u, (0x800000u | mant23) >> (13 + shift)));
    }
    const uint32_t e16 = static_cast<uint32_t>(exp32 + 15);
    uint32_t m10 = (mant23 + 0xFFFU + ((mant23 >> 13u) & 1u)) >> 13u;
    if (m10 >= 0x400u) {
        if (e16 + 1u >= 31u) return 0x7BFFu;
        return static_cast<uint16_t>((e16 + 1u) << 10u);
    }
    return static_cast<uint16_t>((e16 << 10u) | m10);
#endif
}

inline float engram_fp16_to_f32(uint16_t h) noexcept {
#ifdef __F16C__
    return _cvtsh_ss(h);
#else
    const uint32_t e16 = (h >> 10u) & 0x1Fu;
    const uint32_t m10 = h & 0x3FFu;
    if (e16 == 0u) return static_cast<float>(m10) * (1.0f / 16777216.0f);
    const uint32_t u = ((e16 + 112u) << 23u) | (m10 << 13u);
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
#endif
}

// AVX2-accelerated Conway-Sloane nearest-point Gosset E8 = D8 U (D8 + 1/2) 32-bit bijective encoder
// Exact match with CA-21S 4.000 bpw D8-coset word format (bits 0..27 = n0..n6, 28..30 = h7+4, 31 = coset).
inline uint32_t quantize_e8_word32_avx2(const float v8[8], float inv_scale) noexcept {
    const __m256 vv   = _mm256_mul_ps(_mm256_loadu_ps(v8), _mm256_set1_ps(inv_scale));
    const __m256 vmin = _mm256_set1_ps(-8.0f);
    const __m256 vmax = _mm256_set1_ps(7.0f);

    float best_d2 = 1.0e30f;
    alignas(32) int32_t best_r[8]{};
    uint32_t best_c = 0u;

    for (uint32_t c = 0u; c < 2u; ++c) {
        const __m256 vhalf = _mm256_set1_ps(0.5f * static_cast<float>(c));
        const __m256 vu = _mm256_sub_ps(vv, vhalf);
        const __m256 vr_f = _mm256_min_ps(vmax, _mm256_max_ps(vmin,
            _mm256_round_ps(vu, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
        alignas(32) int32_t r[8];
        alignas(32) float uf[8];
        alignas(32) float rf[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(r), _mm256_cvtps_epi32(vr_f));
        _mm256_store_ps(uf, vu);
        _mm256_store_ps(rf, vr_f);

        int parity = (r[0] ^ r[1] ^ r[2] ^ r[3] ^ r[4] ^ r[5] ^ r[6] ^ r[7]) & 1;
        if (parity not_eq 0) {
            int worst_idx = 0;
            int alt_r = r[0];
            float best_pen = 1.0e30f;
            for (int i = 0; i < 8; ++i) {
                const int ri = r[i];
                const int cand = (uf[i] >= rf[i])
                    ? ((ri < 7) ? (ri + 1) : (ri - 1))
                    : ((ri > -8) ? (ri - 1) : (ri + 1));
                const float d_cur  = uf[i] - rf[i];
                const float d_cand = uf[i] - static_cast<float>(cand);
                const float pen = d_cand * d_cand - d_cur * d_cur;
                if (pen < best_pen) {
                    best_pen = pen;
                    worst_idx = i;
                    alt_r = cand;
                }
            }
            r[worst_idx] = alt_r;
            rf[worst_idx] = static_cast<float>(alt_r);
        }
        const __m256 vdiff = _mm256_sub_ps(vu, _mm256_load_ps(rf));
        const __m256 vsq = _mm256_mul_ps(vdiff, vdiff);
        const __m128 hi = _mm256_extractf128_ps(vsq, 1);
        const __m128 lo = _mm256_castps256_ps128(vsq);
        const __m128 s4 = _mm_add_ps(lo, hi);
        const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        const float d2  = _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)));
        if (d2 < best_d2) {
            best_d2 = d2;
            best_c = c;
            for (int i = 0; i < 8; ++i) best_r[i] = r[i];
        }
    }

    uint32_t w = 0u;
    for (int k = 0; k < 7; ++k) {
        w |= static_cast<uint32_t>(best_r[k] + 8) << static_cast<uint32_t>(k * 4);
    }
    const int p7 = best_r[7] & 1;
    const int h7 = (best_r[7] - p7) >> 1;  // in [-4..+3]
    w |= static_cast<uint32_t>(h7 + 4) << 28u;
    w |= (best_c << 31u);
    return w;
}

inline void quantize_engram_row_to_e8_144(
    const uint8_t* __restrict__ wr,
    const uint8_t* __restrict__ sr,
    const EngramDequantLuts& luts,
    EngramAnonRow144& out_row) noexcept
{
    const float* lut_fp8 = luts.fp8_e4m3.data();
    alignas(32) float buf[32];
    for (int blk = 0; blk < 8; ++blk) {
        const float u_sc = luts.ue8m0[sr[blk]];
        if (u_sc == 0.0f) {
            out_row.scales_f16[blk] = 0u;
            out_row.e8_words[blk * 4 + 0] = 0u;
            out_row.e8_words[blk * 4 + 1] = 0u;
            out_row.e8_words[blk * 4 + 2] = 0u;
            out_row.e8_words[blk * 4 + 3] = 0u;
            continue;
        }
        const uint8_t* wb = wr + blk * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const float v = lut_fp8[wb[j]] * u_sc;
            buf[j] = v;
            const float av = std::fabs(v);
            if (av > amax) amax = av;
        }
        if (amax == 0.0f) {
            out_row.scales_f16[blk] = 0u;
            out_row.e8_words[blk * 4 + 0] = 0u;
            out_row.e8_words[blk * 4 + 1] = 0u;
            out_row.e8_words[blk * 4 + 2] = 0u;
            out_row.e8_words[blk * 4 + 3] = 0u;
            continue;
        }
        const uint16_t sf16 = engram_f32_to_fp16(amax * (1.0f / 7.5f));
        const float sf = engram_fp16_to_f32(sf16);
        if (not (sf > 0.0f)) {
            out_row.scales_f16[blk] = 0u;
            out_row.e8_words[blk * 4 + 0] = 0u;
            out_row.e8_words[blk * 4 + 1] = 0u;
            out_row.e8_words[blk * 4 + 2] = 0u;
            out_row.e8_words[blk * 4 + 3] = 0u;
            continue;
        }
        const float inv_sf = 1.0f / sf;
        out_row.scales_f16[blk] = sf16;
        for (int sub = 0; sub < 4; ++sub) {
            out_row.e8_words[blk * 4 + sub] = quantize_e8_word32_avx2(buf + sub * 8, inv_sf);
        }
    }
}

// Zero-gather, branchless AVX2 decoder for 144 B/row Gosset E8 = D8 U (D8 + 1/2) -> 256 BF16 (RNE)
inline void dequant_engram_e8_row144_avx2(
    const EngramAnonRow144& row,
    uint16_t* __restrict__ dst) noexcept
{
    const __m256i v_sh   = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    const __m256i v_0f   = _mm256_set1_epi32(0xF);
    const __m256i v_7fff = _mm256_set1_epi32(0x00007FFFu);
    const __m256i v_one  = _mm256_set1_epi32(1);
    const __m256i v_zero = _mm256_setzero_si256();

    for (int blk = 0; blk < 8; ++blk) {
        uint16_t* db = dst + blk * 32;
        const uint16_t sf16 = row.scales_f16[blk];
        if (__builtin_expect(sf16 == 0u, 0)) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(db), v_zero);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(db + 16), v_zero);
            continue;
        }
        const __m256 v_sc = _mm256_set1_ps(engram_fp16_to_f32(sf16));
        const uint32_t* ew = row.e8_words + blk * 4;

        for (int half = 0; half < 2; ++half) {
            const uint32_t w0 = ew[half * 2 + 0];
            const uint32_t p0 = static_cast<uint32_t>(__builtin_popcount(w0 & 0x01111111U)) & 1U;
            const uint32_t n7_0 = (((w0 >> 28U) & 7U) << 1U) | p0;
            const uint32_t w0_fix = (w0 & 0x0FFFFFFFU) | (n7_0 << 28U);
            const __m256 vb0 = _mm256_set1_ps((w0 & 0x80000000U) ? -7.5f : -8.0f);
            const __m256i vn0 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(w0_fix)), v_sh), v_0f);
            const __m256 f0 = _mm256_mul_ps(_mm256_add_ps(_mm256_cvtepi32_ps(vn0), vb0), v_sc);

            const uint32_t w1 = ew[half * 2 + 1];
            const uint32_t p1 = static_cast<uint32_t>(__builtin_popcount(w1 & 0x01111111U)) & 1U;
            const uint32_t n7_1 = (((w1 >> 28U) & 7U) << 1U) | p1;
            const uint32_t w1_fix = (w1 & 0x0FFFFFFFU) | (n7_1 << 28U);
            const __m256 vb1 = _mm256_set1_ps((w1 & 0x80000000U) ? -7.5f : -8.0f);
            const __m256i vn1 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(w1_fix)), v_sh), v_0f);
            const __m256 f1 = _mm256_mul_ps(_mm256_add_ps(_mm256_cvtepi32_ps(vn1), vb1), v_sc);

            const __m256i u0 = _mm256_castps_si256(f0);
            const __m256i u1 = _mm256_castps_si256(f1);
            const __m256i r0 = _mm256_srli_epi32(_mm256_add_epi32(u0, _mm256_add_epi32(v_7fff, _mm256_and_si256(_mm256_srli_epi32(u0, 16), v_one))), 16);
            const __m256i r1 = _mm256_srli_epi32(_mm256_add_epi32(u1, _mm256_add_epi32(v_7fff, _mm256_and_si256(_mm256_srli_epi32(u1, 16), v_one))), 16);
            const __m256i pk  = _mm256_packus_epi32(r0, r1);
            const __m256i ord = _mm256_permute4x64_epi64(pk, 0xD8);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(db + half * 16), ord);
        }
    }
}

void touch_region_parallel(const uint8_t* base, size_t nbytes, int nthreads) {
    if (not base || nbytes == 0) return;
    std::vector<std::thread> workers;
    workers.reserve(size_t(nthreads));
    std::atomic<uint64_t> sink{0};
    const size_t total_pages = (nbytes + 4095ULL) >> 12;

    for (int t = 0; t < nthreads; ++t) {
        workers.emplace_back([&, t]() {
            const size_t p0 = (total_pages * size_t(t)) / size_t(nthreads);
            const size_t p1 = (total_pages * size_t(t + 1)) / size_t(nthreads);
            uint64_t acc = 0;
            for (size_t p = p0; p < p1; ++p) {
                acc += base[p << 12];
            }
            sink.fetch_add(acc, std::memory_order_relaxed);
        });
    }
    for (auto& w : workers) w.join();
}

}  // namespace

Dsv41EngramEngine::~Dsv41EngramEngine() {
    for (int i = 0; i < 2; ++i) {
        if (tables_[i].e8_anon_base not_eq nullptr && tables_[i].e8_anon_bytes > 0) {
            (void)::munmap(tables_[i].e8_anon_base, tables_[i].e8_anon_bytes);
            tables_[i].e8_anon_base = nullptr;
            tables_[i].e8_anon_bytes = 0;
            tables_[i].e8_rows = nullptr;
        }
        for (auto& ks : tables_[i].kdk160_shards) {
            if (ks.map_base not_eq nullptr and ks.map_bytes > 0u) {
                (void)::munmap(ks.map_base, ks.map_bytes);
                ks.map_base = nullptr;
                ks.map_bytes = 0u;
                ks.rows = nullptr;
            }
            if (ks.fd >= 0) {
                ::close(ks.fd);
                ks.fd = -1;
            }
        }
        tables_[i].kdk160_shards.clear();
        tables_[i].is_kdk160 = false;
        for (auto& rs : tables_[i].rans4_shards) {
            if (rs.map_base not_eq nullptr and rs.map_bytes > 0u) {
                (void)::munmap(rs.map_base, rs.map_bytes);
                rs.map_base = nullptr;
                rs.map_bytes = 0u;
                rs.head_meta = nullptr;
                rs.page64_off = nullptr;
                rs.prefix_u16 = nullptr;
                rs.payload = nullptr;
            }
            if (rs.fd >= 0) {
                ::close(rs.fd);
                rs.fd = -1;
            }
        }
        tables_[i].rans4_shards.clear();
        tables_[i].is_rans4 = false;
    }
}

void Dsv41EngramEngine::init_hash_tables(
    const std::vector<int32_t>& compressed_token_map,
    int32_t compressed_vocab_size,
    int max_seq_len)
{
    if (compressed_vocab_size not_eq Dsv41EngramConfig::kExpectedCompressedVocab) {
        throw std::runtime_error(
            "Dsv41EngramEngine: compressed_vocab_size=" + std::to_string(compressed_vocab_size) +
            " not_eq expected " + std::to_string(Dsv41EngramConfig::kExpectedCompressedVocab));
    }
    token_map_ = compressed_token_map;
    pad_compressed_id_ = token_map_.at(Dsv41EngramConfig::kPadTokenId);
    seq_cache_.assign(size_t(max_seq_len), pad_compressed_id_);

    std::unordered_set<int64_t> seen;
    for (int l = 0; l < Dsv41EngramConfig::kNumEngramLayers; ++l) {
        int col = 0;
        int64_t cum = 0;
        for (int ng = 0; ng < Dsv41EngramConfig::kMaxNgramSize - 1; ++ng) {
            int64_t cur = Dsv41EngramConfig::kBaseVocabSize - 1;
            for (int h = 0; h < Dsv41EngramConfig::kNumHeads; ++h) {
                int64_t cand = cur + 1;
                while (not is_prime_i64(cand) || seen.count(cand)) {
                    ++cand;
                }
                seen.insert(cand);
                cur = cand;
                primes_[l][col] = cand;
                offsets_[l][col] = cum;
                cum += cand;
                ++col;
            }
        }
        if (cum not_eq Dsv41EngramConfig::kExpectedNumEmbeddings[l]) {
            throw std::runtime_error(
                "Dsv41EngramEngine: prime sum mismatch for engram layer idx " + std::to_string(l) +
                ": got " + std::to_string(cum) + " vs expected " +
                std::to_string(Dsv41EngramConfig::kExpectedNumEmbeddings[l]));
        }
    }

    const int64_t max_long = std::numeric_limits<int64_t>::max();
    const int64_t multiplier_bound = std::max<int64_t>(1LL, (max_long / int64_t(compressed_vocab_size)) / 2LL);
    for (int l = 0; l < Dsv41EngramConfig::kNumEngramLayers; ++l) {
        const uint32_t seed = uint32_t(10007 * Dsv41EngramConfig::kLayerIds[l]);
        NumpyDefaultRng rng(seed);
        for (int k = 0; k < Dsv41EngramConfig::kMaxNgramSize; ++k) {
            const int64_t v = rng.bounded_int64(multiplier_bound);
            multipliers_[l][k] = v * 2LL + 1LL;
        }
        for (int col = 0; col < 24; ++col) {
            const uint64_t up = uint64_t(primes_[l][col]);
            barrett_p_[l][col] = double(primes_[l][col]);
            barrett_inv_p_[l][col] = 1.0 / double(primes_[l][col]);
            barrett_r21_[l][col] = double((1ULL << 21) % up);
            barrett_r42_[l][col] = double((1ULL << 42) % up);
            barrett_r63_neg_[l][col] = double((up - ((1ULL << 63) % up)) % up);
            barrett_off_[l][col] = double(offsets_[l][col]);
        }
    }

    // Startup self-test: verify exact bit-parity of AVX2 21-bit signed Barrett vs scalar % across extremal & random int64_t
    {
        std::vector<int64_t> probe = {
            std::numeric_limits<int64_t>::min(),
            std::numeric_limits<int64_t>::min() + 1,
            -1, 0, 1,
            std::numeric_limits<int64_t>::max() - 1,
            std::numeric_limits<int64_t>::max()
        };
        uint64_t s = 0x9E3779B97F4A7C15ULL;
        for (int i = 0; i < 4096; ++i) {
            s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
            probe.push_back(int64_t(s * 0x2545F4914F6CDD1DULL));
        }
        for (int64_t x : probe) {
            const uint64_t ux = uint64_t(x);
            const __m256d vx0 = _mm256_set1_pd(double(ux & 0x1FFFFFULL));
            const __m256d vx1 = _mm256_set1_pd(double((ux >> 21) & 0x1FFFFFULL));
            const __m256d vx2 = _mm256_set1_pd(double((ux >> 42) & 0x1FFFFFULL));
            const __m256d vb63 = _mm256_set1_pd(double(ux >> 63));
            for (int l = 0; l < 2; ++l) {
                int64_t got[24];
                for (int c0 = 0; c0 < 24; c0 += 4) {
                    const __m256d vp = _mm256_load_pd(&barrett_p_[l][c0]);
                    const __m256d vinv = _mm256_load_pd(&barrett_inv_p_[l][c0]);
                    __m256d vS = _mm256_fmadd_pd(vx1, _mm256_load_pd(&barrett_r21_[l][c0]), vx0);
                    vS = _mm256_fmadd_pd(vx2, _mm256_load_pd(&barrett_r42_[l][c0]), vS);
                    vS = _mm256_fmadd_pd(vb63, _mm256_load_pd(&barrett_r63_neg_[l][c0]), vS);
                    const __m256d vq = _mm256_floor_pd(_mm256_mul_pd(vS, vinv));
                    __m256d vrem = _mm256_fnmadd_pd(vq, vp, vS);
                    vrem = _mm256_sub_pd(vrem, _mm256_and_pd(_mm256_cmp_pd(vrem, vp, _CMP_GE_OQ), vp));
                    const __m128i vi32 = _mm256_cvttpd_epi32(_mm256_add_pd(vrem, _mm256_load_pd(&barrett_off_[l][c0])));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(&got[c0]), _mm256_cvtepi32_epi64(vi32));
                }
                for (int col = 0; col < 24; ++col) {
                    const int64_t p = primes_[l][col];
                    int64_t rem = x % p;
                    if (rem < 0) rem += p;
                    if (got[col] not_eq rem + offsets_[l][col]) {
                        throw std::runtime_error("Dsv41EngramEngine: AVX2 Barrett prime-modulo self-test failed");
                    }
                }
            }
        }
    }
}

void Dsv41EngramEngine::open_table_shard(int engram_idx, const std::string& safetensors_path) {
    if (engram_idx < 0 || engram_idx >= Dsv41EngramConfig::kNumEngramLayers) {
        throw std::runtime_error("Dsv41EngramEngine: invalid engram_idx");
    }
    const int layer_id = Dsv41EngramConfig::kLayerIds[engram_idx];
    const std::string pfx = "layers." + std::to_string(layer_id) + ".engram.embed";

    if (tables_[engram_idx].e8_anon_base not_eq nullptr && tables_[engram_idx].e8_anon_bytes > 0) {
        (void)::munmap(tables_[engram_idx].e8_anon_base, tables_[engram_idx].e8_anon_bytes);
    }
    for (auto& ks : tables_[engram_idx].kdk160_shards) {
        if (ks.map_base not_eq nullptr and ks.map_bytes > 0u) {
            (void)::munmap(ks.map_base, ks.map_bytes);
        }
        if (ks.fd >= 0) ::close(ks.fd);
    }
    for (auto& rs : tables_[engram_idx].rans4_shards) {
        if (rs.map_base not_eq nullptr and rs.map_bytes > 0u) {
            (void)::munmap(rs.map_base, rs.map_bytes);
        }
        if (rs.fd >= 0) ::close(rs.fd);
    }
    tables_[engram_idx] = MmapTable{};

    namespace fs = std::filesystem;

    // Wave 15 Pass 5: Auto-detect permanent variable-length 4-lane "DS41EGR4" shards first
    auto is_rans4_file = [](const std::string& p) -> bool {
        const int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) return false;
        char magic[8]{};
        const ssize_t nr = ::pread(fd, magic, 8u, 0);
        ::close(fd);
        return (nr == 8) and (std::memcmp(magic, kEngramRans4Magic, 8u) == 0);
    };

    struct stat sb {};
    const bool path_exists = (::stat(safetensors_path.c_str(), &sb) == 0);
    std::vector<std::string> rans4_files;
    if (path_exists && S_ISDIR(sb.st_mode)) {
        for (int s = 0; s < 64; ++s) {
            char fn[128];
            std::snprintf(fn, sizeof(fn), "engram_l%02d_e8_rans4_blk_%d.bin", layer_id, s);
            const std::string cand = safetensors_path + "/" + fn;
            if (fs::exists(cand) and is_rans4_file(cand)) rans4_files.push_back(cand);
            else break;
        }
    } else if (path_exists && is_rans4_file(safetensors_path)) {
        rans4_files.push_back(safetensors_path);
    }

    if (not rans4_files.empty()) {
        int64_t row_cursor = 0;
        uint64_t tot_disk_b = 0ULL;
        double mean_sqnr = 0.0, min_head_sqnr = 99.0, mean_cos = 1.0;
        for (size_t si = 0; si < rans4_files.size(); ++si) {
            const std::string& fp = rans4_files[si];
            const int fd = ::open(fp.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd < 0) throw std::runtime_error("Dsv41EngramEngine: cannot open DS41EGR4 shard " + fp);
            struct stat fsb {};
            if (::fstat(fd, &fsb) not_eq 0 or static_cast<size_t>(fsb.st_size) < kEngramRans4HdrBytes) {
                ::close(fd);
                throw std::runtime_error("Dsv41EngramEngine: invalid DS41EGR4 file size " + fp);
            }
            EngramE8Rans4Header hdr{};
            if (::pread(fd, &hdr, sizeof(hdr), 0) not_eq static_cast<ssize_t>(sizeof(hdr)) or
                not is_valid_engram_rans4_header(hdr) or
                static_cast<int>(hdr.layer_id) not_eq layer_id) {
                ::close(fd);
                throw std::runtime_error("Dsv41EngramEngine: invalid DS41EGR4 header in " + fp);
            }
            const size_t need_b = static_cast<size_t>(hdr.payload_base_off + hdr.payload_total_bytes);
            if (static_cast<size_t>(fsb.st_size) < need_b) {
                ::close(fd);
                throw std::runtime_error("Dsv41EngramEngine: truncated DS41EGR4 shard " + fp);
            }
            void* mp = ::mmap(nullptr, need_b, PROT_READ, MAP_PRIVATE, fd, 0);
            if (mp == MAP_FAILED) {
                ::close(fd);
                throw std::runtime_error("Dsv41EngramEngine: mmap failed on DS41EGR4 shard " + fp);
            }
            (void)::madvise(mp, need_b, MADV_RANDOM);
#ifdef MADV_HUGEPAGE
            (void)::madvise(mp, need_b, MADV_HUGEPAGE);
#endif
            const uint8_t* base = static_cast<const uint8_t*>(mp);
            Rans4ShardSlice rs{};
            rs.file_path = fp;
            rs.fd = fd;
            rs.map_base = mp;
            rs.map_bytes = need_b;
            rs.head_meta = reinterpret_cast<const EngramRans4HeadMeta*>(base + hdr.head_meta_off);
            rs.page64_off = reinterpret_cast<const uint64_t*>(base + hdr.page64_base_off);
            rs.prefix_u16 = reinterpret_cast<const uint16_t*>(base + hdr.prefix_u16_off);
            rs.payload = base + hdr.payload_base_off;
            rs.row_begin = static_cast<int64_t>(hdr.global_row_offset);
            rs.row_end = static_cast<int64_t>(hdr.global_row_offset + hdr.shard_num_rows);
            rs.hdr = hdr;
            if (rs.row_begin not_eq row_cursor) {
                (void)::munmap(mp, need_b);
                ::close(fd);
                throw std::runtime_error("Dsv41EngramEngine: non-contiguous DS41EGR4 shard offset in " + fp);
            }
            row_cursor = rs.row_end;
            tot_disk_b += static_cast<uint64_t>(need_b);
            mean_sqnr = hdr.mean_head_sqnr_db;
            min_head_sqnr = hdr.min_head_sqnr_db;
            mean_cos = hdr.mean_cosine;
            tables_[engram_idx].rans4_shards.push_back(std::move(rs));
        }
        if (row_cursor not_eq Dsv41EngramConfig::kExpectedNumEmbeddings[engram_idx]) {
            throw std::runtime_error("Dsv41EngramEngine: unexpected total DS41EGR4 rows (" +
                                     std::to_string(row_cursor) + ") for layer " + std::to_string(layer_id));
        }
        tables_[engram_idx].rows = row_cursor;
        tables_[engram_idx].is_rans4 = true;
        tables_[engram_idx].rans4_disk_bytes = tot_disk_b;
        tables_[engram_idx].rans4_mean_sqnr_db = mean_sqnr;
        tables_[engram_idx].rans4_min_head_sqnr_db = min_head_sqnr;
        tables_[engram_idx].rans4_effective_bpw = (double(tot_disk_b) * 8.0) / (double(row_cursor) * 256.0);
        tables_[engram_idx].rans4_mean_cos = mean_cos;
        tier_mode_ = Dsv41EngramTierMode::NativeDiskE8Rans4;
        return;
    }

    // Wave 15 legacy: Auto-detect permanent on-disk "DS41EGK1" 160 B/row shards (12-shard dir or single file)
    auto is_kdk160_file = [](const std::string& p) -> bool {
        const int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) return false;
        char magic[8]{};
        const ssize_t nr = ::pread(fd, magic, 8u, 0);
        ::close(fd);
        return (nr == 8) and (std::memcmp(magic, kEngramKdk160Magic, 8u) == 0);
    };

    std::vector<std::string> kdk160_files;
    if (path_exists && S_ISDIR(sb.st_mode)) {
        for (int s = 0; s < 64; ++s) {
            char fn[128];
            std::snprintf(fn, sizeof(fn), "engram_l%02d_e8_kdk160_blk_%d.bin", layer_id, s);
            const std::string cand = safetensors_path + "/" + fn;
            if (fs::exists(cand) and is_kdk160_file(cand)) kdk160_files.push_back(cand);
            else break;
        }
        if (kdk160_files.empty()) {
            char fn[128];
            std::snprintf(fn, sizeof(fn), "engram_layer_%d_e8_kdk160.bin", layer_id);
            const std::string mono = safetensors_path + "/" + fn;
            if (fs::exists(mono) and is_kdk160_file(mono)) kdk160_files.push_back(mono);
        }
    } else if (path_exists && is_kdk160_file(safetensors_path)) {
        kdk160_files.push_back(safetensors_path);
    }

    if (not kdk160_files.empty()) {
        int64_t row_cursor = 0;
        uint64_t tot_disk_b = 0ULL;
        double mean_sqnr = 0.0, min_head_sqnr = 99.0, mean_cos = 1.0;
        for (size_t si = 0; si < kdk160_files.size(); ++si) {
            const std::string& fp = kdk160_files[si];
            const int fd = ::open(fp.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd < 0) throw std::runtime_error("Dsv41EngramEngine: cannot open DS41EGK1 shard " + fp);
            struct stat fsb {};
            if (::fstat(fd, &fsb) not_eq 0 or static_cast<size_t>(fsb.st_size) < kEngramKdk160HdrBytes) {
                ::close(fd);
                throw std::runtime_error("Dsv41EngramEngine: invalid DS41EGK1 file size " + fp);
            }
            EngramE8Kdk160Header hdr{};
            if (::pread(fd, &hdr, sizeof(hdr), 0) not_eq static_cast<ssize_t>(sizeof(hdr)) or
                not is_valid_engram_kdk160_header(hdr) or
                static_cast<int>(hdr.layer_id) not_eq layer_id) {
                ::close(fd);
                throw std::runtime_error("Dsv41EngramEngine: invalid DS41EGK1 header in " + fp);
            }
            const size_t need_b = kEngramKdk160HdrBytes + static_cast<size_t>(hdr.shard_rows) * kEngramKdk160RowBytes;
            if (static_cast<size_t>(fsb.st_size) < need_b) {
                ::close(fd);
                throw std::runtime_error("Dsv41EngramEngine: truncated DS41EGK1 shard " + fp);
            }
            void* mp = ::mmap(nullptr, need_b, PROT_READ, MAP_PRIVATE, fd, 0);
            if (mp == MAP_FAILED) {
                ::close(fd);
                throw std::runtime_error("Dsv41EngramEngine: mmap failed on DS41EGK1 shard " + fp);
            }
            (void)::madvise(mp, need_b, MADV_RANDOM);
#ifdef MADV_HUGEPAGE
            (void)::madvise(mp, need_b, MADV_HUGEPAGE);
#endif
            Kdk160ShardSlice ks{};
            ks.file_path = fp;
            ks.fd = fd;
            ks.map_base = mp;
            ks.map_bytes = need_b;
            ks.rows = reinterpret_cast<const EngramE8Kdk160Row*>(static_cast<const uint8_t*>(mp) + kEngramKdk160HdrBytes);
            ks.row_begin = static_cast<int64_t>(hdr.row_start);
            ks.row_end = static_cast<int64_t>(hdr.row_start + hdr.shard_rows);
            ks.hdr = hdr;
            if (ks.row_begin not_eq row_cursor) {
                (void)::munmap(mp, need_b);
                ::close(fd);
                throw std::runtime_error("Dsv41EngramEngine: non-contiguous DS41EGK1 shard row_start in " + fp);
            }
            row_cursor = ks.row_end;
            tot_disk_b += static_cast<uint64_t>(need_b);
            mean_sqnr = hdr.mean_head_sqnr_db;
            min_head_sqnr = hdr.min_head_sqnr_db;
            mean_cos = hdr.mean_cosine;
            tables_[engram_idx].kdk160_shards.push_back(std::move(ks));
        }
        if (row_cursor not_eq Dsv41EngramConfig::kExpectedNumEmbeddings[engram_idx]) {
            throw std::runtime_error("Dsv41EngramEngine: unexpected total DS41EGK1 rows (" +
                                     std::to_string(row_cursor) + ") for layer " + std::to_string(layer_id));
        }
        tables_[engram_idx].rows = row_cursor;
        tables_[engram_idx].is_kdk160 = true;
        tables_[engram_idx].kdk160_disk_bytes = tot_disk_b;
        tables_[engram_idx].kdk160_mean_sqnr_db = mean_sqnr;
        tables_[engram_idx].kdk160_min_head_sqnr_db = min_head_sqnr;
        tables_[engram_idx].kdk160_mean_cos = mean_cos;
        tier_mode_ = Dsv41EngramTierMode::NativeDiskE8Kdk160;
        return;
    }

    std::vector<std::string> shard_files;
    if (path_exists && S_ISDIR(sb.st_mode)) {
        for (int s = 0; s < 64; ++s) {
            char fn[128];
            std::snprintf(fn, sizeof(fn), "engram_l%02d_blk_%d.safetensors", layer_id, s);
            const std::string cand = safetensors_path + "/" + fn;
            if (fs::exists(cand)) shard_files.push_back(cand);
            else break;
        }
    } else if (path_exists) {
        shard_files.push_back(safetensors_path);
    } else {
        // Auto-discover sibling engram_l{01,14}_blk_0..5.safetensors if monolithic path not present
        const fs::path parent = fs::path(safetensors_path).parent_path();
        for (int s = 0; s < 64; ++s) {
            char fn[128];
            std::snprintf(fn, sizeof(fn), "engram_l%02d_blk_%d.safetensors", layer_id, s);
            const std::string cand = (parent / fn).string();
            if (fs::exists(cand)) shard_files.push_back(cand);
            else break;
        }
    }

    if (shard_files.empty()) {
        throw std::runtime_error("Dsv41EngramEngine: cannot locate Engram shard(s) at " + safetensors_path);
    }

    int64_t row_cursor = 0;
    size_t total_wb = 0;
    size_t total_sb = 0;
    for (size_t si = 0; si < shard_files.size(); ++si) {
        auto st = std::make_unique<SafetensorsMmap>(shard_files[si]);
        std::string w_name = pfx + ".weight";
        std::string s_name = pfx + ".scale";
        if (st->entries().count(w_name) == 0U) {
            char sfx[32];
            std::snprintf(sfx, sizeof(sfx), ".shard_%02zu", si);
            w_name = pfx + ".weight" + sfx;
            s_name = pfx + ".scale" + sfx;
        }
        const auto& we = st->at(w_name);
        const auto& se = st->at(s_name);
        if (we.shape.size() not_eq 2 || we.shape[1] not_eq 256 || se.shape.size() not_eq 2 || se.shape[0] not_eq we.shape[0] || se.shape[1] not_eq 8) {
            throw std::runtime_error("Dsv41EngramEngine: unexpected embed tensor shape in " + shard_files[si]);
        }
        const uint8_t* wp = st->tensor_bytes(w_name);
        const uint8_t* sp = st->tensor_bytes(s_name);
        (void)::madvise(const_cast<uint8_t*>(wp), we.byte_size(), MADV_SEQUENTIAL);
        (void)::madvise(const_cast<uint8_t*>(sp), se.byte_size(), MADV_SEQUENTIAL);
#ifdef MADV_HUGEPAGE
        (void)::madvise(const_cast<uint8_t*>(wp), we.byte_size(), MADV_HUGEPAGE);
        (void)::madvise(const_cast<uint8_t*>(sp), se.byte_size(), MADV_HUGEPAGE);
#endif
        ShardSlice sl{};
        sl.file_path = shard_files[si];
        sl.weight_fp8 = wp;
        sl.scale_ue8m0 = sp;
        sl.weight_bytes = we.byte_size();
        sl.scale_bytes = se.byte_size();
        sl.row_begin = row_cursor;
        sl.row_end = row_cursor + we.shape[0];
        sl.st = std::move(st);
        row_cursor = sl.row_end;
        total_wb += sl.weight_bytes;
        total_sb += sl.scale_bytes;
        tables_[engram_idx].shards.push_back(std::move(sl));
    }

    if (row_cursor not_eq Dsv41EngramConfig::kExpectedNumEmbeddings[engram_idx]) {
        throw std::runtime_error("Dsv41EngramEngine: unexpected total Engram rows (" +
                                 std::to_string(row_cursor) + ") for layer " + std::to_string(layer_id));
    }
    tables_[engram_idx].rows = row_cursor;
    tables_[engram_idx].weight_bytes = total_wb;
    tables_[engram_idx].scale_bytes = total_sb;
    if (tables_[engram_idx].shards.size() == 1U) {
        tables_[engram_idx].weight_fp8 = tables_[engram_idx].shards[0].weight_fp8;
        tables_[engram_idx].scale_ue8m0 = tables_[engram_idx].shards[0].scale_ue8m0;
    }
}

void Dsv41EngramEngine::prefault_all_tables() {
    const auto t0 = std::chrono::steady_clock::now();
    if (tables_[0].is_rans4 or tables_[1].is_rans4) {
        const uint64_t r4_bytes = kdk160_disk_bytes_total();
        constexpr uint64_t kRawFp8RefBytes = 202758032400ULL;
        resident_bytes_ = static_cast<size_t>(r4_bytes);
        freed_bytes_ = (kRawFp8RefBytes > r4_bytes) ? static_cast<size_t>(kRawFp8RefBytes - r4_bytes) : 0u;
        double cos_acc = 0.0;
        int n_r = 0;
        for (int i = 0; i < 2; ++i) {
            if (tables_[i].is_rans4) {
                cos_acc += tables_[i].rans4_mean_cos;
                ++n_r;
            }
        }
        verified_sample_cos_ = (n_r > 0) ? (cos_acc / double(n_r)) : 1.0;
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[DSV41_ENGRAM] Native Disk E8-RANS4 (DS41EGR4) Engram L1+L14 active: %.2f GiB mmap (%.3f bpw, %.3fs boot transcode, 0 CPU rANS/U_h^T FLOPs, mean_sqnr=%.2fdB, cos=%.6f)\n",
                    double(r4_bytes) / (1024.0 * 1024.0 * 1024.0),
                    engram_effective_bpw(), sec,
                    kdk160_mean_sqnr_db(), verified_sample_cos_);
        std::fflush(stdout);
        return;
    }
    if (tables_[0].is_kdk160 or tables_[1].is_kdk160) {
        const uint64_t kdk_bytes = kdk160_disk_bytes_total();
        constexpr uint64_t kRawFp8RefBytes = 202758032400ULL;
        resident_bytes_ = static_cast<size_t>(kdk_bytes);
        freed_bytes_ = (kRawFp8RefBytes > kdk_bytes) ? static_cast<size_t>(kRawFp8RefBytes - kdk_bytes) : 0u;
        double cos_acc = 0.0;
        int n_k = 0;
        for (int i = 0; i < 2; ++i) {
            if (tables_[i].is_kdk160) {
                cos_acc += tables_[i].kdk160_mean_cos;
                ++n_k;
            }
        }
        verified_sample_cos_ = (n_k > 0) ? (cos_acc / double(n_k)) : 1.0;
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[DSV41_ENGRAM] Native Disk E8-KDK160 Engram L1+L14 active: %.2f GiB mmap (%.3fs boot transcode, 0 CPU U_h^T FLOPs, 160 B/row, mean_sqnr=%.2fdB, cos=%.6f)\n",
                    double(kdk_bytes) / (1024.0 * 1024.0 * 1024.0), sec,
                    kdk160_mean_sqnr_db(), verified_sample_cos_);
        std::fflush(stdout);
        return;
    }
    size_t total_raw_bytes = 0;
    for (int i = 0; i < 2; ++i) {
        if (not tables_[i].shards.empty()) total_raw_bytes += tables_[i].weight_bytes + tables_[i].scale_bytes;
    }
    if (total_raw_bytes == 0) return;

    if (tier_mode_ == Dsv41EngramTierMode::Tier1E8HiFi8) {
        size_t total_e8_bytes = 0;
        for (int i = 0; i < 2; ++i) {
            const size_t n_rows = size_t(tables_[i].rows);
            const size_t raw_nb = n_rows * sizeof(EngramAnonRow144);
            const size_t aligned_nb = (raw_nb + (2ULL << 20) - 1ULL) & ~((2ULL << 20) - 1ULL);
            void* p = ::mmap(nullptr, aligned_nb, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p == MAP_FAILED) {
                throw std::runtime_error("Dsv41EngramEngine: mmap AnonHugePages failed for tier1_e8_hifi8");
            }
#ifdef MADV_HUGEPAGE
            (void)::madvise(p, aligned_nb, MADV_HUGEPAGE);
#endif
            tables_[i].e8_anon_base = p;
            tables_[i].e8_anon_bytes = aligned_nb;
            tables_[i].e8_rows = static_cast<const EngramAnonRow144*>(p);
            total_e8_bytes += aligned_nb;
        }
        std::printf("[DSV41_ENGRAM] Transcoding %.2f GiB read-only Dual-NVMe Engram -> %.2f GiB 2 MiB AnonHugePages tier1_e8_hifi8 (144 B/row O(1) E8, -%.2f GiB DDR4 freed)...\n",
                    double(total_raw_bytes) / (1024.0 * 1024.0 * 1024.0),
                    double(total_e8_bytes) / (1024.0 * 1024.0 * 1024.0),
                    double(total_raw_bytes > total_e8_bytes ? (total_raw_bytes - total_e8_bytes) : 0u) / (1024.0 * 1024.0 * 1024.0));
        std::fflush(stdout);

        const auto& luts = dequant_luts();
        std::atomic<double> dot_sum{0.0};
        std::atomic<double> na_sum{0.0};
        std::atomic<double> nb_sum{0.0};

        auto transcode_one = [&](int idx, int nthr) {
            auto& tbl = tables_[idx];
            auto* dst_all = static_cast<EngramAnonRow144*>(tbl.e8_anon_base);
            for (auto& sl : tbl.shards) {
                const int64_t slice_rows = sl.row_end - sl.row_begin;
                const uint8_t* wp = sl.weight_fp8;
                const uint8_t* sp = sl.scale_ue8m0;
                EngramAnonRow144* dst_base = dst_all + size_t(sl.row_begin);

                std::vector<std::thread> workers;
                workers.reserve(size_t(nthr));
                for (int t = 0; t < nthr; ++t) {
                    workers.emplace_back([&, t]() {
                        const int64_t r0 = (slice_rows * int64_t(t)) / int64_t(nthr);
                        const int64_t r1 = (slice_rows * int64_t(t + 1)) / int64_t(nthr);
                        double ldot = 0.0, lna = 0.0, lnb = 0.0;
                        alignas(32) uint16_t ref_bf16[256];
                        alignas(32) uint16_t rec_bf16[256];
                        for (int64_t r = r0; r < r1; ++r) {
                            const uint8_t* wr = wp + size_t(r) * 256ULL;
                            const uint8_t* sr = sp + size_t(r) * 8ULL;
                            quantize_engram_row_to_e8_144(wr, sr, luts, dst_base[size_t(r)]);
                            if (__builtin_expect((r & 0x3FFFFLL) == 0LL, 0)) {
                                dequant_engram_row_avx2(wr, sr, luts, ref_bf16);
                                dequant_engram_e8_row144_avx2(dst_base[size_t(r)], rec_bf16);
                                for (int j = 0; j < 256; ++j) {
                                    const uint32_t ua = uint32_t(ref_bf16[j]) << 16u;
                                    const uint32_t ub = uint32_t(rec_bf16[j]) << 16u;
                                    float fa = 0.0f, fb = 0.0f;
                                    std::memcpy(&fa, &ua, 4);
                                    std::memcpy(&fb, &ub, 4);
                                    ldot += double(fa) * double(fb);
                                    lna  += double(fa) * double(fa);
                                    lnb  += double(fb) * double(fb);
                                }
                            }
                        }
                        auto add_atomic = [](std::atomic<double>& a, double v) {
                            double cur = a.load(std::memory_order_relaxed);
                            while (not a.compare_exchange_weak(cur, cur + v, std::memory_order_relaxed)) {}
                        };
                        add_atomic(dot_sum, ldot);
                        add_atomic(na_sum, lna);
                        add_atomic(nb_sum, lnb);
                    });
                }
                for (auto& w : workers) w.join();

                // Drop 100% of read-once NVMe file page cache immediately so Linux NEVER evicts active RAM.
                (void)::madvise(const_cast<uint8_t*>(sl.weight_fp8), sl.weight_bytes, MADV_DONTNEED);
                (void)::madvise(const_cast<uint8_t*>(sl.scale_ue8m0), sl.scale_bytes, MADV_DONTNEED);
                const std::string fp = sl.file_path;
                sl.st.reset();
                sl.weight_fp8 = nullptr;
                sl.scale_ue8m0 = nullptr;
                if (not fp.empty()) {
                    const int fd = ::open(fp.c_str(), O_RDONLY | O_CLOEXEC);
                    if (fd >= 0) {
                        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
                        ::close(fd);
                    }
                }
            }
            tbl.shards.clear();
            tbl.weight_fp8 = nullptr;
            tbl.scale_ue8m0 = nullptr;
            (void)::mprotect(tbl.e8_anon_base, tbl.e8_anon_bytes, PROT_READ);
        };

        std::thread t_s0([&]() { transcode_one(0, 13); });
        std::thread t_s1([&]() { transcode_one(1, 13); });
        t_s0.join();
        t_s1.join();

        const double dot = dot_sum.load();
        const double na = na_sum.load();
        const double nb = nb_sum.load();
        verified_sample_cos_ = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
        resident_bytes_ = total_e8_bytes;
        freed_bytes_ = (total_raw_bytes > total_e8_bytes) ? (total_raw_bytes - total_e8_bytes) : 0u;
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[DSV41_ENGRAM] tier1_e8_hifi8 READY: %.2f GiB 2 MiB AnonHugePages (freed %.2f GiB DDR4, sample_cos=%.6f, 0 NVMe file maps) in %.2fs (%.2f GB/s)\n",
                    double(resident_bytes_) / (1024.0 * 1024.0 * 1024.0),
                    double(freed_bytes_) / (1024.0 * 1024.0 * 1024.0),
                    verified_sample_cos_, sec, double(total_raw_bytes) / (1e9 * std::max(1e-6, sec)));
        std::fflush(stdout);
        return;
    }

    resident_bytes_ = total_raw_bytes;
    freed_bytes_ = 0;
    std::printf("[DSV41_ENGRAM] Pre-faulting %.2f GiB Engram tables into 512 GiB DDR4 concurrently across Dual-NVMe controllers...\n",
                double(total_raw_bytes) / (1024.0 * 1024.0 * 1024.0));
    std::fflush(stdout);

    auto prefault_one = [&](int idx) {
        for (const auto& sl : tables_[idx].shards) {
            touch_region_parallel(sl.scale_ue8m0, sl.scale_bytes, 4);
            touch_region_parallel(sl.weight_fp8, sl.weight_bytes, 12);
            (void)::madvise(const_cast<uint8_t*>(sl.weight_fp8), sl.weight_bytes, MADV_RANDOM);
            (void)::madvise(const_cast<uint8_t*>(sl.scale_ue8m0), sl.scale_bytes, MADV_RANDOM);
        }
    };
    std::thread t_s0([&]() { prefault_one(0); });
    std::thread t_s1([&]() { prefault_one(1); });
    t_s0.join();
    t_s1.join();

    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double gib = double(total_raw_bytes) / (1024.0 * 1024.0 * 1024.0);
    std::printf("[DSV41_ENGRAM] Hydrated %.2f GiB in %.2fs (%.2f GB/s, 0 runtime NVMe faults)\n",
                gib, sec, double(total_raw_bytes) / (1e9 * std::max(1e-6, sec)));
    std::fflush(stdout);
}

void Dsv41EngramEngine::compute_hashes(
    const int32_t* token_ids,
    int seqlen,
    int start_pos,
    const uint8_t* image_mask,
    std::vector<int64_t>& out_hashes)
{
    static constexpr int32_t kDead = -1;
    static constexpr int32_t kImageTokenId = 129264;
    if (start_pos + seqlen > int(seq_cache_.size())) {
        seq_cache_.resize(size_t(start_pos + seqlen + 4096), pad_compressed_id_);
    }

    for (int s = 0; s < seqlen; ++s) {
        const int32_t tid = token_ids[s];
        if ((image_mask && image_mask[s]) || tid == kImageTokenId) {
            seq_cache_[size_t(start_pos + s)] = kDead;
        } else {
            const int32_t cid = (tid >= 0 && size_t(tid) < token_map_.size()) ? token_map_[size_t(tid)] : pad_compressed_id_;
            seq_cache_[size_t(start_pos + s)] = cid;
        }
    }

    out_hashes.resize(size_t(seqlen) * 2ULL * 24ULL);

    #pragma omp parallel for if(seqlen >= 64) schedule(static)
    for (int s = 0; s < seqlen; ++s) {
        const int pos = start_pos + s;
        int64_t toks[4];
        bool blocked = false;
        for (int shift = 0; shift < 4; ++shift) {
            const int idx = std::max(0, pos - shift);
            const int32_t src = seq_cache_[size_t(idx)];
            if (pos < shift || src == kDead) blocked = true;
            toks[shift] = blocked ? int64_t(pad_compressed_id_) : int64_t(src);
        }

        for (int l = 0; l < 2; ++l) {
            int64_t* dst = out_hashes.data() + (size_t(s) * 2ULL + size_t(l)) * 24ULL;
            int64_t rolling = toks[0] * multipliers_[l][0];
            for (int i = 1; i < 4; ++i) {
                rolling ^= (toks[i] * multipliers_[l][i]);
                const int base_col = (i - 1) * 8;
                const uint64_t ux = uint64_t(rolling);
                const __m256d vx0 = _mm256_set1_pd(double(ux & 0x1FFFFFULL));
                const __m256d vx1 = _mm256_set1_pd(double((ux >> 21) & 0x1FFFFFULL));
                const __m256d vx2 = _mm256_set1_pd(double((ux >> 42) & 0x1FFFFFULL));
                const __m256d vb63 = _mm256_set1_pd(double(ux >> 63));
                for (int g = 0; g < 2; ++g) {
                    const int c0 = base_col + g * 4;
                    const __m256d vp = _mm256_load_pd(&barrett_p_[l][c0]);
                    const __m256d vinv = _mm256_load_pd(&barrett_inv_p_[l][c0]);
                    __m256d vS = _mm256_fmadd_pd(vx1, _mm256_load_pd(&barrett_r21_[l][c0]), vx0);
                    vS = _mm256_fmadd_pd(vx2, _mm256_load_pd(&barrett_r42_[l][c0]), vS);
                    vS = _mm256_fmadd_pd(vb63, _mm256_load_pd(&barrett_r63_neg_[l][c0]), vS);
                    const __m256d vq = _mm256_floor_pd(_mm256_mul_pd(vS, vinv));
                    __m256d vrem = _mm256_fnmadd_pd(vq, vp, vS);
                    vrem = _mm256_sub_pd(vrem, _mm256_and_pd(_mm256_cmp_pd(vrem, vp, _CMP_GE_OQ), vp));
                    const __m128i vi32 = _mm256_cvttpd_epi32(_mm256_add_pd(vrem, _mm256_load_pd(&barrett_off_[l][c0])));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + c0), _mm256_cvtepi32_epi64(vi32));
                }
            }
        }
    }
}

void Dsv41EngramEngine::compute_hashes_tree(
    const int32_t* token_ids,
    const int32_t* parent_ids,
    const uint32_t* depths,
    int M,
    int start_pos,
    std::vector<int64_t>& out_hashes)
{
    static constexpr int32_t kDead = -1;
    if (M <= 0 || M > 32) {
        throw std::runtime_error("Engram compute_hashes_tree: M out of [1..32] bounds");
    }
    if (start_pos + M > int(seq_cache_.size())) {
        seq_cache_.resize(size_t(start_pos + M + 4096), pad_compressed_id_);
    }

    int32_t node_cid[32];
    for (int s = 0; s < M; ++s) {
        const int32_t tid = token_ids[s];
        if (tid == 129264) {
            node_cid[s] = kDead;
        } else {
            node_cid[s] = (tid >= 0 && size_t(tid) < token_map_.size()) ? token_map_[size_t(tid)] : pad_compressed_id_;
        }
    }

    out_hashes.resize(size_t(M) * 2ULL * 24ULL);

    for (int s = 0; s < M; ++s) {
        int32_t anc_cid[32];
        for (int k = 0; k < 32; ++k) anc_cid[k] = pad_compressed_id_;
        int cur = s;
        for (int guard = 0; cur >= 0 && guard < 32; ++guard) {
            const uint32_t cd = depths[cur];
            if (cd < 32u) anc_cid[cd] = node_cid[cur];
            cur = parent_ids[cur];
        }

        const int pos = start_pos + int(depths[s]);
        int64_t toks[4];
        bool blocked = false;
        for (int shift = 0; shift < 4; ++shift) {
            const int idx = pos - shift;
            if (idx < 0) {
                blocked = true;
                toks[shift] = int64_t(pad_compressed_id_);
            } else {
                const int32_t src = (idx >= start_pos)
                    ? anc_cid[idx - start_pos]
                    : seq_cache_[size_t(idx)];
                if (src == kDead) blocked = true;
                toks[shift] = blocked ? int64_t(pad_compressed_id_) : int64_t(src);
            }
        }

        for (int l = 0; l < 2; ++l) {
            int64_t* dst = out_hashes.data() + (size_t(s) * 2ULL + size_t(l)) * 24ULL;
            int64_t rolling = toks[0] * multipliers_[l][0];
            for (int i = 1; i < 4; ++i) {
                rolling ^= (toks[i] * multipliers_[l][i]);
                const int base_col = (i - 1) * 8;
                const uint64_t ux = uint64_t(rolling);
                const __m256d vx0 = _mm256_set1_pd(double(ux & 0x1FFFFFULL));
                const __m256d vx1 = _mm256_set1_pd(double((ux >> 21) & 0x1FFFFFULL));
                const __m256d vx2 = _mm256_set1_pd(double((ux >> 42) & 0x1FFFFFULL));
                const __m256d vb63 = _mm256_set1_pd(double(ux >> 63));
                for (int g = 0; g < 2; ++g) {
                    const int c0 = base_col + g * 4;
                    const __m256d vp = _mm256_load_pd(&barrett_p_[l][c0]);
                    const __m256d vinv = _mm256_load_pd(&barrett_inv_p_[l][c0]);
                    __m256d vS = _mm256_fmadd_pd(vx1, _mm256_load_pd(&barrett_r21_[l][c0]), vx0);
                    vS = _mm256_fmadd_pd(vx2, _mm256_load_pd(&barrett_r42_[l][c0]), vS);
                    vS = _mm256_fmadd_pd(vb63, _mm256_load_pd(&barrett_r63_neg_[l][c0]), vS);
                    const __m256d vq = _mm256_floor_pd(_mm256_mul_pd(vS, vinv));
                    __m256d vrem = _mm256_fnmadd_pd(vq, vp, vS);
                    vrem = _mm256_sub_pd(vrem, _mm256_and_pd(_mm256_cmp_pd(vrem, vp, _CMP_GE_OQ), vp));
                    const __m128i vi32 = _mm256_cvttpd_epi32(_mm256_add_pd(vrem, _mm256_load_pd(&barrett_off_[l][c0])));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + c0), _mm256_cvtepi32_epi64(vi32));
                }
            }
        }
    }
}

void Dsv41EngramEngine::commit_accepted_tokens(
    const int32_t* accepted_tokens,
    int count,
    int start_pos)
{
    if (count <= 0) return;
    if (start_pos + count > int(seq_cache_.size())) {
        seq_cache_.resize(size_t(start_pos + count + 4096), pad_compressed_id_);
    }
    for (int i = 0; i < count; ++i) {
        const int32_t tid = accepted_tokens[i];
        if (tid == 129264) {
            seq_cache_[size_t(start_pos + i)] = -1;
        } else {
            const int32_t cid = (tid >= 0 && size_t(tid) < token_map_.size()) ? token_map_[size_t(tid)] : pad_compressed_id_;
            seq_cache_[size_t(start_pos + i)] = cid;
        }
    }
}

void Dsv41EngramEngine::compute_anchor_row0_hashes(
    int32_t anchor_tok,
    int pos,
    bool is_image,
    int64_t out_hashes48[48]) const
{
    static constexpr int32_t kDead = -1;
    static constexpr int32_t kImageTokenId = 129264;
    const int32_t cid0 = (is_image || anchor_tok == kImageTokenId)
        ? kDead
        : ((anchor_tok >= 0 && size_t(anchor_tok) < token_map_.size())
               ? token_map_[size_t(anchor_tok)]
               : pad_compressed_id_);

    int64_t toks[4];
    bool blocked = false;
    for (int shift = 0; shift < 4; ++shift) {
        const int idx = pos - shift;
        if (idx < 0) {
            blocked = true;
            toks[shift] = int64_t(pad_compressed_id_);
        } else {
            const int32_t src = (shift == 0)
                ? cid0
                : ((size_t(idx) < seq_cache_.size()) ? seq_cache_[size_t(idx)] : pad_compressed_id_);
            if (src == kDead) blocked = true;
            toks[shift] = blocked ? int64_t(pad_compressed_id_) : int64_t(src);
        }
    }

    for (int l = 0; l < 2; ++l) {
        int64_t* dst = out_hashes48 + size_t(l) * 24ULL;
        int64_t rolling = toks[0] * multipliers_[l][0];
        for (int i = 1; i < 4; ++i) {
            rolling ^= (toks[i] * multipliers_[l][i]);
            const int base_col = (i - 1) * 8;
            const uint64_t ux = uint64_t(rolling);
            const __m256d vx0 = _mm256_set1_pd(double(ux & 0x1FFFFFULL));
            const __m256d vx1 = _mm256_set1_pd(double((ux >> 21) & 0x1FFFFFULL));
            const __m256d vx2 = _mm256_set1_pd(double((ux >> 42) & 0x1FFFFFULL));
            const __m256d vb63 = _mm256_set1_pd(double(ux >> 63));
            for (int g = 0; g < 2; ++g) {
                const int c0 = base_col + g * 4;
                const __m256d vp = _mm256_load_pd(&barrett_p_[l][c0]);
                const __m256d vinv = _mm256_load_pd(&barrett_inv_p_[l][c0]);
                __m256d vS = _mm256_fmadd_pd(vx1, _mm256_load_pd(&barrett_r21_[l][c0]), vx0);
                vS = _mm256_fmadd_pd(vx2, _mm256_load_pd(&barrett_r42_[l][c0]), vS);
                vS = _mm256_fmadd_pd(vb63, _mm256_load_pd(&barrett_r63_neg_[l][c0]), vS);
                const __m256d vq = _mm256_floor_pd(_mm256_mul_pd(vS, vinv));
                __m256d vrem = _mm256_fnmadd_pd(vq, vp, vS);
                vrem = _mm256_sub_pd(vrem, _mm256_and_pd(_mm256_cmp_pd(vrem, vp, _CMP_GE_OQ), vp));
                const __m128i vi32 = _mm256_cvttpd_epi32(_mm256_add_pd(vrem, _mm256_load_pd(&barrett_off_[l][c0])));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + c0), _mm256_cvtepi32_epi64(vi32));
            }
        }
    }
}

void Dsv41EngramEngine::gather_dequant_tp3(
    int engram_idx,
    const int64_t* all_hashes,
    int seqlen,
    const uint8_t* image_mask,
    uint16_t* out_tp0_bf16,
    uint16_t* out_tp1_bf16,
    uint16_t* out_tp2_bf16,
    int s_start) const
{
    const int s0 = std::max(0, std::min(s_start, seqlen));
    const int n_rows = seqlen - s0;
    if (n_rows <= 0) return;

    uint16_t* outs[3] = {out_tp0_bf16, out_tp1_bf16, out_tp2_bf16};
    const auto& tbl = tables_.at(engram_idx);
    if (tbl.e8_rows not_eq nullptr) {
        const EngramAnonRow144* __restrict__ e8_base = tbl.e8_rows;
        const int total_jobs = n_rows * 24;
        if (n_rows <= 16) {
            for (int job = 0; job < total_jobs; ++job) {
                const int s = s0 + job / 24;
                if (image_mask && image_mask[s]) continue;
                const int col = job % 24;
                const int64_t row_id = all_hashes[(size_t(s) * 2ULL + size_t(engram_idx)) * 24ULL + size_t(col)];
                const char* rp = reinterpret_cast<const char*>(&e8_base[size_t(row_id)]);
                _mm_prefetch(rp, _MM_HINT_T0);
                _mm_prefetch(rp + 64, _MM_HINT_T0);
                _mm_prefetch(rp + 128, _MM_HINT_T0);
            }
            // Stage L Pass 3: Execute small decode gathers (<= 16 rows = <= 54 KB) directly on the
            // dedicated pinned Engram worker core instead of waking 4 passive OpenMP threads across DDR4 cores.
            for (int job = 0; job < total_jobs; ++job) {
                const int s = s0 + job / 24;
                const int col = job % 24;
                const int tp = col >> 3;
                const int local_col = col & 7;
                uint16_t* __restrict__ dst = outs[tp] + (size_t(s) * 8ULL + size_t(local_col)) * 256ULL;
                if (image_mask && image_mask[s]) {
                    std::memset(dst, 0, 256 * sizeof(uint16_t));
                    continue;
                }
                const int64_t row_id = all_hashes[(size_t(s) * 2ULL + size_t(engram_idx)) * 24ULL + size_t(col)];
                dequant_engram_e8_row144_avx2(e8_base[size_t(row_id)], dst);
            }
            return;
        }
        #pragma omp parallel for schedule(static)
        for (int job = 0; job < total_jobs; ++job) {
            if (job + 384 < total_jobs) {
                const int ps = s0 + (job + 384) / 24;
                if (not image_mask || not image_mask[ps]) {
                    const int pcol = (job + 384) % 24;
                    const int64_t prow = all_hashes[(size_t(ps) * 2ULL + size_t(engram_idx)) * 24ULL + size_t(pcol)];
                    const char* prp = reinterpret_cast<const char*>(&e8_base[size_t(prow)]);
                    _mm_prefetch(prp, _MM_HINT_T0);
                    _mm_prefetch(prp + 64, _MM_HINT_T0);
                    _mm_prefetch(prp + 128, _MM_HINT_T0);
                }
            }
            const int s = s0 + job / 24;
            const int col = job % 24;
            const int tp = col >> 3;
            const int local_col = col & 7;
            uint16_t* __restrict__ dst = outs[tp] + (size_t(s) * 8ULL + size_t(local_col)) * 256ULL;
            if (image_mask && image_mask[s]) {
                std::memset(dst, 0, 256 * sizeof(uint16_t));
                continue;
            }
            const int64_t row_id = all_hashes[(size_t(s) * 2ULL + size_t(engram_idx)) * 24ULL + size_t(col)];
            dequant_engram_e8_row144_avx2(e8_base[size_t(row_id)], dst);
        }
        return;
    }
    if (tbl.shards.empty()) {
        for (int tp = 0; tp < 3; ++tp) {
            std::memset(outs[tp] + size_t(s0) * 2048ULL, 0, size_t(n_rows) * 2048ULL * sizeof(uint16_t));
        }
        return;
    }

    const auto& luts = dequant_luts();
    const bool single_shard = (tbl.weight_fp8 not_eq nullptr);
    const uint8_t* __restrict__ w_base = tbl.weight_fp8;
    const uint8_t* __restrict__ s_base = tbl.scale_ue8m0;
    auto resolve_row = [&](int64_t row_id, const uint8_t*& wp, const uint8_t*& sp) __attribute__((always_inline)) {
        if (__builtin_expect(single_shard, 1)) {
            wp = w_base + size_t(row_id) * 256ULL;
            sp = s_base + size_t(row_id) * 8ULL;
            return;
        }
        for (const auto& sl : tbl.shards) {
            if (row_id < sl.row_end) {
                const size_t lr = size_t(row_id - sl.row_begin);
                wp = sl.weight_fp8 + lr * 256ULL;
                sp = sl.scale_ue8m0 + lr * 8ULL;
                return;
            }
        }
        wp = tbl.shards[0].weight_fp8;
        sp = tbl.shards[0].scale_ue8m0;
    };
    const int total_jobs = n_rows * 24;

    // Small-M OpenMP Gate + Hardware MSHR Prefetch Burst (n_rows=1: 0 OpenMP barrier; n_rows<=16: 4..6 threads)
    if (n_rows <= 16) {
        for (int job = 0; job < total_jobs; ++job) {
            const int s = s0 + job / 24;
            if (image_mask && image_mask[s]) continue;
            const int col = job % 24;
            const int64_t row_id = all_hashes[(size_t(s) * 2ULL + size_t(engram_idx)) * 24ULL + size_t(col)];
            const uint8_t* wr = nullptr;
            const uint8_t* sr = nullptr;
            resolve_row(row_id, wr, sr);
            _mm_prefetch(reinterpret_cast<const char*>(wr), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(wr + 64), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(wr + 128), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(wr + 192), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(sr), _MM_HINT_T0);
        }

        if (n_rows == 1) {
            for (int col = 0; col < 24; ++col) {
                const int tp = col >> 3;
                const int local_col = col & 7;
                uint16_t* __restrict__ dst = outs[tp] + (size_t(s0) * 8ULL + size_t(local_col)) * 256ULL;
                if (image_mask && image_mask[s0]) {
                    std::memset(dst, 0, 256 * sizeof(uint16_t));
                    continue;
                }
                const int64_t row_id = all_hashes[(size_t(s0) * 2ULL + size_t(engram_idx)) * 24ULL + size_t(col)];
                const uint8_t* wr = nullptr;
                const uint8_t* sr = nullptr;
                resolve_row(row_id, wr, sr);
                dequant_engram_row_avx2(wr, sr, luts, dst);
            }
            return;
        }

        const int nth = (n_rows <= 8) ? 4 : 6;
        #pragma omp parallel for num_threads(nth) schedule(static)
        for (int job = 0; job < total_jobs; ++job) {
            const int s = s0 + job / 24;
            const int col = job % 24;
            const int tp = col >> 3;
            const int local_col = col & 7;
            uint16_t* __restrict__ dst = outs[tp] + (size_t(s) * 8ULL + size_t(local_col)) * 256ULL;
            if (image_mask && image_mask[s]) {
                std::memset(dst, 0, 256 * sizeof(uint16_t));
                continue;
            }
            const int64_t row_id = all_hashes[(size_t(s) * 2ULL + size_t(engram_idx)) * 24ULL + size_t(col)];
            const uint8_t* wr = nullptr;
            const uint8_t* sr = nullptr;
            resolve_row(row_id, wr, sr);
            dequant_engram_row_avx2(wr, sr, luts, dst);
        }
        return;
    }

    // Large-M prefill path (n_rows > 16): full-socket OpenMP + 16-token (384-job) DDR4 MSHR software prefetch lookahead
    #pragma omp parallel for schedule(static)
    for (int job = 0; job < total_jobs; ++job) {
        if (job + 384 < total_jobs) {
            const int ps = s0 + (job + 384) / 24;
            if (not image_mask || not image_mask[ps]) {
                const int pcol = (job + 384) % 24;
                const int64_t prow = all_hashes[(size_t(ps) * 2ULL + size_t(engram_idx)) * 24ULL + size_t(pcol)];
                const uint8_t* pwr = nullptr;
                const uint8_t* psr = nullptr;
                resolve_row(prow, pwr, psr);
                _mm_prefetch(reinterpret_cast<const char*>(pwr), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(pwr + 64), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(pwr + 128), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(pwr + 192), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(psr), _MM_HINT_T0);
            }
        }

        const int s = s0 + job / 24;
        const int col = job % 24;
        const int tp = col >> 3;
        const int local_col = col & 7;
        uint16_t* __restrict__ dst = outs[tp] + (size_t(s) * 8ULL + size_t(local_col)) * 256ULL;

        if (image_mask && image_mask[s]) {
            std::memset(dst, 0, 256 * sizeof(uint16_t));
            continue;
        }

        const int64_t row_id = all_hashes[(size_t(s) * 2ULL + size_t(engram_idx)) * 24ULL + size_t(col)];
        const uint8_t* wr = nullptr;
        const uint8_t* sr = nullptr;
        resolve_row(row_id, wr, sr);
        dequant_engram_row_avx2(wr, sr, luts, dst);
    }
}

void Dsv41EngramEngine::gather_raw_e8_rans4_tp3(
    int engram_idx,
    const int64_t* all_hashes,
    int seqlen,
    const uint8_t* image_mask,
    uint8_t* out_tp0_e8,
    uint8_t* out_tp1_e8,
    uint8_t* out_tp2_e8,
    int s_start) const
{
    const int s0 = std::max(0, std::min(s_start, seqlen));
    const int n_rows = seqlen - s0;
    if (n_rows <= 0) return;

    uint8_t* outs[3] = {out_tp0_e8, out_tp1_e8, out_tp2_e8};
    const auto& tbl = tables_.at(engram_idx);
    auto write_zero_pkt = [](uint8_t* dst) noexcept {
        std::memset(dst, 0, 16u);
        dst[15] = 0x80u;  // flags=0x80 + sc_f16=0 => exact +0.0f output
    };
    if (not tbl.is_rans4 or tbl.rans4_shards.empty()) {
        for (int tp = 0; tp < 3; ++tp) {
            for (int s = s0; s < seqlen; ++s) {
                for (int h = 0; h < 8; ++h) {
                    write_zero_pkt(outs[tp] + (size_t(s) * 8ULL + size_t(h)) * kEngramRans4MaxRowBytes);
                }
            }
        }
        return;
    }

    const size_t n_sh = tbl.rans4_shards.size();
    auto resolve_rans4_pkt = [&](int64_t gid, const uint8_t*& out_ptr, uint32_t& out_len) noexcept -> bool {
        if (gid < 0 or gid >= tbl.rows) return false;
        for (size_t i = 0; i < n_sh; ++i) {
            const auto& sl = tbl.rans4_shards[i];
            if (gid < sl.row_end) {
                const uint64_t lr = static_cast<uint64_t>(gid - sl.row_begin);
                const uint64_t pg = lr >> 6ULL;
                const uint64_t base_off = sl.page64_off[pg];
                const uint64_t off0 = base_off + static_cast<uint64_t>(sl.prefix_u16[lr]);
                const uint64_t off1 = ((lr & 63ULL) == 63ULL or (lr + 1ULL) >= static_cast<uint64_t>(sl.row_end - sl.row_begin))
                                          ? sl.page64_off[pg + 1ULL]
                                          : (base_off + static_cast<uint64_t>(sl.prefix_u16[lr + 1ULL]));
                const uint64_t len = (off1 >= off0) ? (off1 - off0) : 0ULL;
                if (len == 0ULL or len > kEngramRans4MaxRowBytes) return false;
                out_ptr = sl.payload + off0;
                out_len = static_cast<uint32_t>(len);
                return true;
            }
        }
        return false;
    };

    const int total_jobs = n_rows * 24;
    if (n_rows <= 16) {
        for (int job = 0; job < total_jobs; ++job) {
            const int s = s0 + job / 24;
            if (image_mask and image_mask[s]) continue;
            const int col = job % 24;
            const int64_t gid = all_hashes[(size_t(s) * 2ULL + size_t(engram_idx)) * 24ULL + size_t(col)];
            const uint8_t* ptr = nullptr;
            uint32_t plen = 0u;
            if (resolve_rans4_pkt(gid, ptr, plen)) {
                const char* cp = reinterpret_cast<const char*>(ptr);
                _mm_prefetch(cp, _MM_HINT_T0);
                _mm_prefetch(cp + 64, _MM_HINT_T0);
                _mm_prefetch(cp + 128, _MM_HINT_T0);
            }
        }
        for (int job = 0; job < total_jobs; ++job) {
            const int s = s0 + job / 24;
            const int col = job % 24;
            const int tp = col >> 3;
            const int h_loc = col & 7;
            uint8_t* __restrict__ dst = outs[tp] + (size_t(s) * 8ULL + size_t(h_loc)) * kEngramRans4MaxRowBytes;
            if (image_mask and image_mask[s]) {
                write_zero_pkt(dst);
                continue;
            }
            const int64_t gid = all_hashes[(size_t(s) * 2ULL + size_t(engram_idx)) * 24ULL + size_t(col)];
            const uint8_t* ptr = nullptr;
            uint32_t plen = 0u;
            if (resolve_rans4_pkt(gid, ptr, plen)) {
                std::memcpy(dst, ptr, plen);
            } else {
                write_zero_pkt(dst);
            }
        }
        return;
    }

    #pragma omp parallel for schedule(static)
    for (int job = 0; job < total_jobs; ++job) {
        if (job + 96 < total_jobs) {
            const int ps = s0 + (job + 96) / 24;
            if (not image_mask or not image_mask[ps]) {
                const int pcol = (job + 96) % 24;
                const int64_t pgid = all_hashes[(size_t(ps) * 2ULL + size_t(engram_idx)) * 24ULL + size_t(pcol)];
                const uint8_t* pptr = nullptr;
                uint32_t pplen = 0u;
                if (resolve_rans4_pkt(pgid, pptr, pplen)) {
                    const char* cp = reinterpret_cast<const char*>(pptr);
                    _mm_prefetch(cp, _MM_HINT_T0);
                    _mm_prefetch(cp + 64, _MM_HINT_T0);
                    _mm_prefetch(cp + 128, _MM_HINT_T0);
                }
            }
        }
        const int s = s0 + job / 24;
        const int col = job % 24;
        const int tp = col >> 3;
        const int h_loc = col & 7;
        uint8_t* __restrict__ dst = outs[tp] + (size_t(s) * 8ULL + size_t(h_loc)) * kEngramRans4MaxRowBytes;
        if (image_mask and image_mask[s]) {
            write_zero_pkt(dst);
            continue;
        }
        const int64_t gid = all_hashes[(size_t(s) * 2ULL + size_t(engram_idx)) * 24ULL + size_t(col)];
        const uint8_t* ptr = nullptr;
        uint32_t plen = 0u;
        if (resolve_rans4_pkt(gid, ptr, plen)) {
            std::memcpy(dst, ptr, plen);
        } else {
            write_zero_pkt(dst);
        }
    }
}

void Dsv41EngramEngine::gather_raw_e8_kdk160_tp3(
    int engram_idx,
    const int64_t* all_hashes,
    int seqlen,
    const uint8_t* image_mask,
    uint8_t* out_tp0_e8,
    uint8_t* out_tp1_e8,
    uint8_t* out_tp2_e8,
    int s_start) const
{
    const int s0 = std::max(0, std::min(s_start, seqlen));
    const int n_rows = seqlen - s0;
    if (n_rows <= 0) return;

    uint8_t* outs[3] = {out_tp0_e8, out_tp1_e8, out_tp2_e8};
    const auto& tbl = tables_.at(engram_idx);
    if (not tbl.is_kdk160 or tbl.kdk160_shards.empty()) {
        for (int tp = 0; tp < 3; ++tp) {
            std::memset(outs[tp] + size_t(s0) * kEngramKdk160RankTokBytes, 0,
                        size_t(n_rows) * kEngramKdk160RankTokBytes);
        }
        return;
    }

    const size_t n_sh = tbl.kdk160_shards.size();
    const bool single_sh = (n_sh == 1u);
    const EngramE8Kdk160Row* const sh0_rows = tbl.kdk160_shards[0].rows;
    auto resolve_kdk_row = [&](int64_t gid) noexcept -> const EngramE8Kdk160Row* {
        if (gid < 0 or gid >= tbl.rows) return nullptr;
        if (__builtin_expect(single_sh, 0)) {
            return sh0_rows + size_t(gid);
        }
        for (size_t i = 0; i < n_sh; ++i) {
            const auto& sl = tbl.kdk160_shards[i];
            if (gid < sl.row_end) {
                return sl.rows + size_t(gid - sl.row_begin);
            }
        }
        return nullptr;
    };

    const int total_jobs = n_rows * 24;
    if (n_rows <= 16) {
        for (int job = 0; job < total_jobs; ++job) {
            const int s = s0 + job / 24;
            if (image_mask and image_mask[s]) continue;
            const int col = job % 24;
            const int64_t gid = all_hashes[(size_t(s) * 2ULL + size_t(engram_idx)) * 24ULL + size_t(col)];
            const EngramE8Kdk160Row* rp = resolve_kdk_row(gid);
            if (rp not_eq nullptr) {
                const char* cp = reinterpret_cast<const char*>(rp);
                _mm_prefetch(cp, _MM_HINT_T0);
                _mm_prefetch(cp + 64, _MM_HINT_T0);
                _mm_prefetch(cp + 128, _MM_HINT_T0);
            }
        }
        for (int job = 0; job < total_jobs; ++job) {
            const int s = s0 + job / 24;
            const int col = job % 24;
            const int tp = col >> 3;
            const int h_loc = col & 7;
            uint8_t* __restrict__ dst = outs[tp] + (size_t(s) * 8ULL + size_t(h_loc)) * kEngramKdk160RowBytes;
            if (image_mask and image_mask[s]) {
                std::memset(dst, 0, kEngramKdk160RowBytes);
                continue;
            }
            const int64_t gid = all_hashes[(size_t(s) * 2ULL + size_t(engram_idx)) * 24ULL + size_t(col)];
            const EngramE8Kdk160Row* rp = resolve_kdk_row(gid);
            if (rp not_eq nullptr) {
                std::memcpy(dst, rp, kEngramKdk160RowBytes);
            } else {
                std::memset(dst, 0, kEngramKdk160RowBytes);
            }
        }
        return;
    }

    #pragma omp parallel for schedule(static)
    for (int job = 0; job < total_jobs; ++job) {
        if (job + 96 < total_jobs) {
            const int ps = s0 + (job + 96) / 24;
            if (not image_mask or not image_mask[ps]) {
                const int pcol = (job + 96) % 24;
                const int64_t pgid = all_hashes[(size_t(ps) * 2ULL + size_t(engram_idx)) * 24ULL + size_t(pcol)];
                const EngramE8Kdk160Row* prp = resolve_kdk_row(pgid);
                if (prp not_eq nullptr) {
                    const char* cp = reinterpret_cast<const char*>(prp);
                    _mm_prefetch(cp, _MM_HINT_T0);
                    _mm_prefetch(cp + 64, _MM_HINT_T0);
                    _mm_prefetch(cp + 128, _MM_HINT_T0);
                }
            }
        }
        const int s = s0 + job / 24;
        const int col = job % 24;
        const int tp = col >> 3;
        const int h_loc = col & 7;
        uint8_t* __restrict__ dst = outs[tp] + (size_t(s) * 8ULL + size_t(h_loc)) * kEngramKdk160RowBytes;
        if (image_mask and image_mask[s]) {
            std::memset(dst, 0, kEngramKdk160RowBytes);
            continue;
        }
        const int64_t gid = all_hashes[(size_t(s) * 2ULL + size_t(engram_idx)) * 24ULL + size_t(col)];
        const EngramE8Kdk160Row* rp = resolve_kdk_row(gid);
        if (rp not_eq nullptr) {
            std::memcpy(dst, rp, kEngramKdk160RowBytes);
        } else {
            std::memset(dst, 0, kEngramKdk160RowBytes);
        }
    }
}

}  // namespace dsv41
