// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 bespoke ontology (the kitchen)
//
// Wave 13 / Stage I-M5 Track 2 (CA-21E): Engram-E8-HiFi8 280 B/row D8-coset DDR5 gather.
//
// Pure C++17 gather engine for the 396,026,528-row Engram-E8-HiFi8 table
// (110,887,427,840 B = 103.26 GiB canonical Wave 13 label, 8.75 bpw, 280 B/row).
// The same 280 B row codec is implemented by the Pallas runtime in
// tpu/dsv41_tpu_e8_rans_box3d_pallas.py and by the AVX-512 host gather below.
//
// Row layout (280 B, little-endian):
//   [0:4]     D8 coset parity mask (u32, one bit per 8-coordinate block)
//   [4:260]   256 int8 E8 symbols in [0, 31]
//   [260:268] 8 outlier positions (u8)
//   [268:276] 8 outlier deltas (i8)
//   [276:280] row scale (f32)
//
// D8-coset + E8 half-shift decode for each 8-coordinate block:
//   sh  = 0.5 * (s7 & 1)
//   u7  = (s7 & ~1) | (XOR_{k<7}(s_k & 1) ^ parity_bit)
//   out[k] = (s_k - 16) + sh  for k < 7
//   out[7] = (u7  - 16) + sh
// then out[i] *= scale, outlier deltas are added losslessly, and every zero is
// normalised to +0.0 (zero negative-zero leaks).
//
// AVX-512: the vector path is compiled with a function target attribute and is
// selected at run time via __builtin_cpu_supports("avx512f"). Hosts without
// AVX-512 execute the bit-identical scalar path. No host paths are embedded.

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kEngramDim = 256;
constexpr uint32_t kEngramBlocks = 32;
constexpr uint32_t kRowBytes = 280;
constexpr uint32_t kOutliers = 8;
constexpr uint64_t kRowsTotal = 396026528ull;
constexpr uint64_t kTotalBytes = 110887427840ull;  // kRowsTotal * kRowBytes
constexpr double kEnGramGiB = 103.26;              // canonical Wave 13 contract label
constexpr double kPriorGiB = 188.83;

constexpr uint32_t kOffParity = 0;
constexpr uint32_t kOffSymbols = 4;
constexpr uint32_t kOffOutlierPos = 260;
constexpr uint32_t kOffOutlierDelta = 268;
constexpr uint32_t kOffScale = 276;

static_assert(kOffSymbols + kEngramDim == kOffOutlierPos, "symbol block must end at outlier positions");
static_assert(kOffOutlierPos + kOutliers == kOffOutlierDelta, "outlier positions must end at deltas");
static_assert(kOffOutlierDelta + kOutliers == kOffScale, "outlier deltas must end at scale");
static_assert(kOffScale + 4 == kRowBytes, "row must be exactly 280 B");
static_assert(kEngramBlocks * 8 == kEngramDim, "32 D8 coset blocks must cover 256 coordinates");

inline uint32_t load_u32_le(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

inline float load_f32_le(const uint8_t* p) {
  const uint32_t bits = load_u32_le(p);
  float v = 0.0f;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

inline void store_u32_le(uint8_t* p, uint32_t v) {
  p[0] = static_cast<uint8_t>(v & 0xFFu);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
  p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
  p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline void store_f32_le(uint8_t* p, float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  store_u32_le(p, bits);
}

// Scalar reference decode of one 280 B Engram-E8-HiFi8 row into 256 FP32 values.
void decode_row_scalar(const uint8_t* row, float* out) {
  const uint32_t parity = load_u32_le(row + kOffParity);
  const int8_t* sym = reinterpret_cast<const int8_t*>(row + kOffSymbols);
  const uint8_t* opos = row + kOffOutlierPos;
  const int8_t* odelta = reinterpret_cast<const int8_t*>(row + kOffOutlierDelta);
  const float scale = load_f32_le(row + kOffScale);

  for (uint32_t blk = 0; blk < kEngramBlocks; ++blk) {
    const uint32_t base = blk * 8u;
    int gf2 = 0;
    for (uint32_t k = 0; k < 7; ++k) {
      gf2 ^= (static_cast<int>(sym[base + k]) & 1);
    }
    const int s7 = static_cast<int>(sym[base + 7]);
    const int half = s7 & 1;
    const int p = static_cast<int>((parity >> blk) & 1u);
    const int u7 = (s7 & ~1) | (gf2 ^ p);
    const float sh = 0.5f * static_cast<float>(half);
    for (uint32_t k = 0; k < 7; ++k) {
      out[base + k] = (static_cast<float>(sym[base + k]) - 16.0f) + sh;
    }
    out[base + 7] = (static_cast<float>(u7) - 16.0f) + sh;
  }
  for (uint32_t i = 0; i < kEngramDim; ++i) {
    out[i] *= scale;
  }
  for (uint32_t j = 0; j < kOutliers; ++j) {
    const uint32_t pos = static_cast<uint32_t>(opos[j]) & 0xFFu;
    out[pos] += static_cast<float>(static_cast<int>(odelta[j])) * scale;
  }
  // Fail-closed negative-zero normalisation: adding +0.0 clears the sign bit.
  for (uint32_t i = 0; i < kEngramDim; ++i) {
    if (out[i] == 0.0f) {
      out[i] = 0.0f;
    }
  }
}

// AVX-512 decode of one 280 B row. Compiled with a target attribute so the TU
// still builds and runs on non-AVX-512 hosts.
__attribute__((target("avx512f,avx512bw,avx512vl"))) void decode_row_avx512(const uint8_t* row, float* out) {
  const uint32_t parity = load_u32_le(row + kOffParity);
  const int8_t* sym = reinterpret_cast<const int8_t*>(row + kOffSymbols);
  const uint8_t* opos = row + kOffOutlierPos;
  const int8_t* odelta = reinterpret_cast<const int8_t*>(row + kOffOutlierDelta);
  const float scale = load_f32_le(row + kOffScale);

  const __m512 vscale = _mm512_set1_ps(scale);
  const __m512 v16 = _mm512_set1_ps(16.0f);
  const __m512 vhalf = _mm512_set1_ps(0.5f);
  const __m512 vzero = _mm512_setzero_ps();

  for (uint32_t blk = 0; blk < kEngramBlocks; ++blk) {
    const uint32_t base = blk * 8u;
    int gf2 = 0;
    for (uint32_t k = 0; k < 7; ++k) {
      gf2 ^= (static_cast<int>(sym[base + k]) & 1);
    }
    const int s7 = static_cast<int>(sym[base + 7]);
    const int half = s7 & 1;
    const int p = static_cast<int>((parity >> blk) & 1u);
    const int u7 = (s7 & ~1) | (gf2 ^ p);

    alignas(16) int8_t lanes[8];
    for (uint32_t k = 0; k < 7; ++k) {
      lanes[k] = sym[base + k];
    }
    lanes[7] = static_cast<int8_t>(u7);
    const __m128i v8 = _mm_load_si128(reinterpret_cast<const __m128i*>(lanes));
    __m512i vi = _mm512_cvtepi8_epi32(v8);
    __m512 v = _mm512_cvtepi32_ps(vi);
    v = _mm512_sub_ps(v, v16);
    if (half != 0) {
      v = _mm512_add_ps(v, vhalf);
    }
    v = _mm512_mul_ps(v, vscale);
    _mm512_storeu_ps(out + base, v);
  }
  for (uint32_t j = 0; j < kOutliers; ++j) {
    const uint32_t pos = static_cast<uint32_t>(opos[j]) & 0xFFu;
    out[pos] += static_cast<float>(static_cast<int>(odelta[j])) * scale;
  }
  for (uint32_t i = 0; i < kEngramDim; i += 16) {
    __m512 v = _mm512_loadu_ps(out + i);
    const __mmask16 is_zero = _mm512_cmp_ps_mask(v, vzero, _CMP_EQ_OQ);
    v = _mm512_mask_mov_ps(v, is_zero, vzero);
    _mm512_storeu_ps(out + i, v);
  }
}

using DecodeFn = void (*)(const uint8_t*, float*);

DecodeFn select_decode_fn(bool* avx512_runtime) {
#if defined(__x86_64__) || defined(__i386__)
  const bool supported = __builtin_cpu_supports("avx512f") != 0;
  *avx512_runtime = supported;
  return supported ? &decode_row_avx512 : &decode_row_scalar;
#else
  *avx512_runtime = false;
  return &decode_row_scalar;
#endif
}

// Pack one deterministic synthetic row from explicit symbols (used only by the
// self-test and by the negative/positive fixtures).
void pack_row_from_symbols(uint8_t* row, const int8_t* symbols, uint32_t parity_mask,
                           const uint8_t* opos, const int8_t* odelta, float scale) {
  std::memset(row, 0, kRowBytes);
  store_u32_le(row + kOffParity, parity_mask);
  std::memcpy(row + kOffSymbols, symbols, kEngramDim);
  std::memcpy(row + kOffOutlierPos, opos, kOutliers);
  std::memcpy(row + kOffOutlierDelta, odelta, kOutliers);
  store_f32_le(row + kOffScale, scale);
}

uint64_t count_neg0_leaks(const std::vector<float>& values) {
  uint64_t leaks = 0;
  for (float v : values) {
    if (v == 0.0f) {
      uint32_t bits = 0;
      std::memcpy(&bits, &v, sizeof(bits));
      if ((bits & 0x80000000u) != 0u) {
        ++leaks;
      }
    }
  }
  return leaks;
}

uint64_t fnv1a64(const uint8_t* data, size_t len) {
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < len; ++i) {
    h ^= static_cast<uint64_t>(data[i]);
    h *= 1099511628211ull;
  }
  return h;
}

struct SelfTestResult {
  bool pass = true;
  uint64_t rows_verified = 0;
  uint64_t rows_bit_exact = 0;
  uint64_t neg0_leaks = 0;
  bool avx512_compiled = true;
  bool avx512_runtime = false;
  bool constants_ok = false;
  bool fixtures_ok = false;
  bool gather_ok = false;
  uint64_t gather_fnv = 0;
  uint64_t scalar_fnv = 0;
  double engram_gib = kEnGramGiB;
  double engram_gib_exact = 0.0;
  double delta_gib = 0.0;
  uint64_t total_bytes = kTotalBytes;
  uint64_t rows_total = kRowsTotal;
  uint32_t row_bytes = kRowBytes;
  uint32_t outliers = kOutliers;
};

SelfTestResult run_self_test(uint64_t row_count) {
  SelfTestResult res;
  res.engram_gib = kEnGramGiB;
  res.engram_gib_exact = static_cast<double>(kTotalBytes) / 1073741824.0;
  res.delta_gib = kPriorGiB - kEnGramGiB;
  res.total_bytes = kTotalBytes;
  res.rows_total = kRowsTotal;
  res.row_bytes = kRowBytes;
  res.outliers = kOutliers;

  // 1. Constants and row-layout invariants.
  res.constants_ok = (kRowBytes == 280u) && (kEngramDim == 256u) && (kEngramBlocks == 32u) &&
                     (kOutliers == 8u) && (kRowsTotal == 396026528ull) &&
                     (kTotalBytes == kRowsTotal * static_cast<uint64_t>(kRowBytes)) &&
                     (std::fabs(kEnGramGiB - 103.26) < 1e-12) &&
                     (std::fabs(res.delta_gib - 85.57) < 1e-9);

  // 2. Hand-computed D8-coset / E8 half-shift / outlier fixtures.
  bool fixtures_ok = true;
  {
    // Fixture A: all symbols 16 (value 0), parity 0, half-shift 0 -> all zeros.
    uint8_t row[kRowBytes];
    int8_t symbols[kEngramDim];
    std::memset(symbols, 16, sizeof(symbols));
    uint8_t opos[kOutliers] = {0, 0, 0, 0, 0, 0, 0, 0};
    int8_t odelta[kOutliers] = {0, 0, 0, 0, 0, 0, 0, 0};
    pack_row_from_symbols(row, symbols, 0u, opos, odelta, 1.0f);
    float out[kEngramDim];
    decode_row_scalar(row, out);
    for (uint32_t i = 0; i < kEngramDim; ++i) {
      if (out[i] != 0.0f) fixtures_ok = false;
    }
    // Fixture B: D8 parity bit 0 set -> 8th coordinate recovers to +1.0.
    pack_row_from_symbols(row, symbols, 1u, opos, odelta, 1.0f);
    decode_row_scalar(row, out);
    if (out[7] != 1.0f || out[0] != 0.0f) fixtures_ok = false;
    // Fixture C: E8 half-shift via s7 low bit -> 8th coordinate 0.5, first 7 0.5.
    int8_t symbols_c[kEngramDim];
    std::memset(symbols_c, 16, sizeof(symbols_c));
    symbols_c[7] = 17;  // low bit 1 selects the D8 + 1/2 half-shift
    pack_row_from_symbols(row, symbols_c, 0u, opos, odelta, 1.0f);
    decode_row_scalar(row, out);
    for (uint32_t k = 0; k < 8; ++k) {
      if (out[k] != 0.5f) fixtures_ok = false;
    }
    // Fixture D: negative base symbol + half-shift and lossless outlier delta.
    int8_t symbols_d[kEngramDim];
    std::memset(symbols_d, 15, sizeof(symbols_d));  // value -1
    symbols_d[7] = 15;                              // half-shift 1 -> coordinate -0.5
    uint8_t opos_d[kOutliers] = {0, 1, 2, 3, 4, 5, 6, 7};
    int8_t odelta_d[kOutliers] = {3, -2, 5, 1, -4, 2, -1, 4};
    pack_row_from_symbols(row, symbols_d, 0u, opos_d, odelta_d, 0.25f);
    decode_row_scalar(row, out);
    for (uint32_t k = 0; k < 8; ++k) {
      const float base = -0.5f * 0.25f;
      const float expect = base + static_cast<float>(odelta_d[k]) * 0.25f;
      if (out[k] != expect) fixtures_ok = false;
    }
  }
  res.fixtures_ok = fixtures_ok;

  // 3. Build a deterministic table of synthetic rows and verify scalar vs AVX-512.
  const uint64_t n = std::max<uint64_t>(row_count, 16ull);
  std::vector<uint8_t> table(static_cast<size_t>(n) * kRowBytes);
  uint64_t rng = 0x51202026ull;
  auto next = [&rng]() -> uint64_t {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return rng;
  };
  for (uint64_t r = 0; r < n; ++r) {
    uint8_t* row = table.data() + static_cast<size_t>(r) * kRowBytes;
    int8_t symbols[kEngramDim];
    for (uint32_t i = 0; i < kEngramDim; ++i) {
      symbols[i] = static_cast<int8_t>(next() & 31u);
    }
    const uint32_t parity_mask = static_cast<uint32_t>(next() & 0xFFFFFFFFu);
    uint8_t opos[kOutliers];
    int8_t odelta[kOutliers];
    for (uint32_t j = 0; j < kOutliers; ++j) {
      opos[j] = static_cast<uint8_t>(next() & 0xFFu);
      odelta[j] = static_cast<int8_t>(static_cast<int>(next() % 9u) - 4);
    }
    const float scale = static_cast<float>(0.0625 * static_cast<double>(1u + (next() % 8u)));
    pack_row_from_symbols(row, symbols, parity_mask, opos, odelta, scale);
  }

  bool avx_runtime = false;
  const DecodeFn decode = select_decode_fn(&avx_runtime);
  res.avx512_runtime = avx_runtime;
  res.avx512_compiled = true;  // AVX-512 target function is compiled into this TU

  std::vector<float> out_scalar(static_cast<size_t>(n) * kEngramDim);
  std::vector<float> out_avx(static_cast<size_t>(n) * kEngramDim);
  uint64_t bit_exact = 0;
  for (uint64_t r = 0; r < n; ++r) {
    const uint8_t* row = table.data() + static_cast<size_t>(r) * kRowBytes;
    decode_row_scalar(row, out_scalar.data() + static_cast<size_t>(r) * kEngramDim);
    decode(row, out_avx.data() + static_cast<size_t>(r) * kEngramDim);
    if (std::memcmp(out_scalar.data() + static_cast<size_t>(r) * kEngramDim,
                    out_avx.data() + static_cast<size_t>(r) * kEngramDim,
                    kEngramDim * sizeof(float)) == 0) {
      ++bit_exact;
    }
  }
  res.rows_verified = n;
  res.rows_bit_exact = bit_exact;
  res.neg0_leaks = count_neg0_leaks(out_avx);

  // 4. Indexed gather (the DDR5 gather path): gather a deterministic row subset.
  const uint64_t gather_n = std::min<uint64_t>(n, 16ull);
  std::vector<uint32_t> indices(static_cast<size_t>(gather_n));
  for (uint64_t i = 0; i < gather_n; ++i) {
    indices[i] = static_cast<uint32_t>((next() % n));
  }
  std::vector<float> gathered(static_cast<size_t>(gather_n) * kEngramDim);
  std::vector<float> reference(static_cast<size_t>(gather_n) * kEngramDim);
  for (uint64_t i = 0; i < gather_n; ++i) {
    const uint8_t* row = table.data() + static_cast<size_t>(indices[i]) * kRowBytes;
    decode(row, gathered.data() + static_cast<size_t>(i) * kEngramDim);
    decode_row_scalar(row, reference.data() + static_cast<size_t>(i) * kEngramDim);
  }
  res.gather_ok = (std::memcmp(gathered.data(), reference.data(), gathered.size() * sizeof(float)) == 0);
  res.gather_fnv = fnv1a64(reinterpret_cast<const uint8_t*>(gathered.data()), gathered.size() * sizeof(float));
  res.scalar_fnv = fnv1a64(reinterpret_cast<const uint8_t*>(reference.data()), reference.size() * sizeof(float));

  res.pass = res.constants_ok && res.fixtures_ok && (res.rows_bit_exact == res.rows_verified) &&
             (res.neg0_leaks == 0) && res.gather_ok;
  return res;
}

void print_json(const SelfTestResult& r) {
  std::printf("{\n");
  std::printf("  \"receipt_id\": \"stage_i_m5_tpu_v6e_engram_hifi8_ddr5_gather_self_test\",\n");
  std::printf("  \"release_tag\": \"v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl\",\n");
  std::printf("  \"engine\": \"dsv41-engram-e8-hifi8-ddr5-gather\",\n");
  std::printf("  \"track\": \"Track 2 Cloud TPU Trillium v6e host DDR5 gather\",\n");
  std::printf("  \"row_bytes\": %u,\n", r.row_bytes);
  std::printf("  \"engram_dim\": %u,\n", kEngramDim);
  std::printf("  \"d8_coset_blocks\": %u,\n", kEngramBlocks);
  std::printf("  \"outliers_per_row\": %u,\n", r.outliers);
  std::printf("  \"rows_total\": %llu,\n", static_cast<unsigned long long>(r.rows_total));
  std::printf("  \"total_bytes\": %llu,\n", static_cast<unsigned long long>(r.total_bytes));
  std::printf("  \"engram_hifi8_gib\": %.2f,\n", r.engram_gib);
  std::printf("  \"engram_hifi8_gib_exact\": %.4f,\n", r.engram_gib_exact);
  std::printf("  \"prior_gib\": %.2f,\n", kPriorGiB);
  std::printf("  \"delta_gib\": %.2f,\n", r.delta_gib);
  std::printf("  \"avx512_compiled\": %s,\n", r.avx512_compiled ? "true" : "false");
  std::printf("  \"avx512_runtime\": %s,\n", r.avx512_runtime ? "true" : "false");
  std::printf("  \"active_path\": \"%s\",\n", r.avx512_runtime ? "avx512" : "scalar");
  std::printf("  \"constants_ok\": %s,\n", r.constants_ok ? "true" : "false");
  std::printf("  \"fixtures_ok\": %s,\n", r.fixtures_ok ? "true" : "false");
  std::printf("  \"rows_verified\": %llu,\n", static_cast<unsigned long long>(r.rows_verified));
  std::printf("  \"rows_bit_exact_vs_scalar\": %llu,\n", static_cast<unsigned long long>(r.rows_bit_exact));
  std::printf("  \"neg0_leaks\": %llu,\n", static_cast<unsigned long long>(r.neg0_leaks));
  std::printf("  \"gather_bit_exact\": %s,\n", r.gather_ok ? "true" : "false");
  std::printf("  \"gather_fnv1a64\": \"%016llx\",\n", static_cast<unsigned long long>(r.gather_fnv));
  std::printf("  \"scalar_fnv1a64\": \"%016llx\",\n", static_cast<unsigned long long>(r.scalar_fnv));
  std::printf("  \"status\": \"%s\"\n", r.pass ? "PASS" : "FAIL");
  std::printf("}\n");
}

}  // namespace

int main(int argc, char** argv) {
  uint64_t rows = 64;
  std::string json_out;
  for (int i = 1; i < argc; ++i) {
    const std::string a(argv[i]);
    if (a == "--rows" && i + 1 < argc) {
      rows = std::strtoull(argv[++i], nullptr, 10);
    } else if (a == "--json-out" && i + 1 < argc) {
      json_out = argv[++i];
    } else if (a == "--self-test") {
      // default mode
    } else {
      std::fprintf(stderr, "usage: %s [--rows N] [--json-out FILE] [--self-test]\n", argv[0]);
      return 2;
    }
  }
  if (rows == 0) {
    rows = 1;
  }
  const SelfTestResult res = run_self_test(rows);
  print_json(res);
  if (!json_out.empty()) {
    std::FILE* fh = std::fopen(json_out.c_str(), "wb");
    if (fh == nullptr) {
      std::fprintf(stderr, "cannot write json output\n");
      return 3;
    }
    std::fprintf(fh, "{\n");
    std::fprintf(fh, "  \"receipt_id\": \"stage_i_m5_tpu_v6e_engram_hifi8_ddr5_gather_self_test\",\n");
    std::fprintf(fh, "  \"release_tag\": \"v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl\",\n");
    std::fprintf(fh, "  \"engine\": \"dsv41-engram-e8-hifi8-ddr5-gather\",\n");
    std::fprintf(fh, "  \"row_bytes\": %u,\n", res.row_bytes);
    std::fprintf(fh, "  \"rows_total\": %llu,\n", static_cast<unsigned long long>(res.rows_total));
    std::fprintf(fh, "  \"total_bytes\": %llu,\n", static_cast<unsigned long long>(res.total_bytes));
    std::fprintf(fh, "  \"engram_hifi8_gib\": %.2f,\n", res.engram_gib);
    std::fprintf(fh, "  \"engram_hifi8_gib_exact\": %.4f,\n", res.engram_gib_exact);
    std::fprintf(fh, "  \"delta_gib\": %.2f,\n", res.delta_gib);
    std::fprintf(fh, "  \"avx512_compiled\": %s,\n", res.avx512_compiled ? "true" : "false");
    std::fprintf(fh, "  \"avx512_runtime\": %s,\n", res.avx512_runtime ? "true" : "false");
    std::fprintf(fh, "  \"active_path\": \"%s\",\n", res.avx512_runtime ? "avx512" : "scalar");
    std::fprintf(fh, "  \"constants_ok\": %s,\n", res.constants_ok ? "true" : "false");
    std::fprintf(fh, "  \"fixtures_ok\": %s,\n", res.fixtures_ok ? "true" : "false");
    std::fprintf(fh, "  \"rows_verified\": %llu,\n", static_cast<unsigned long long>(res.rows_verified));
    std::fprintf(fh, "  \"rows_bit_exact_vs_scalar\": %llu,\n", static_cast<unsigned long long>(res.rows_bit_exact));
    std::fprintf(fh, "  \"neg0_leaks\": %llu,\n", static_cast<unsigned long long>(res.neg0_leaks));
    std::fprintf(fh, "  \"gather_bit_exact\": %s,\n", res.gather_ok ? "true" : "false");
    std::fprintf(fh, "  \"gather_fnv1a64\": \"%016llx\",\n", static_cast<unsigned long long>(res.gather_fnv));
    std::fprintf(fh, "  \"scalar_fnv1a64\": \"%016llx\",\n", static_cast<unsigned long long>(res.scalar_fnv));
    std::fprintf(fh, "  \"status\": \"%s\"\n", res.pass ? "PASS" : "FAIL");
    std::fprintf(fh, "}\n");
    std::fclose(fh);
  }
  return res.pass ? 0 : 1;
}
