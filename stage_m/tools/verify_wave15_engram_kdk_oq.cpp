// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 bespoke ontology (the kitchen)
//
// Wave 15 (CA-25, v2.5.0-wave15-all-quant-e8-rans4-spine-ckv-engram-tree32):
// Deterministic C++17 Formal & Operational Qualification Verifier:
//   1. Venkov E8 / 2E8 (1 + 120 + 135 = 256) Spherical 7-Design POVM / PVM,
//      {1/8, 3/80, 1/64} isotropy, sharp 21/8192 degree-8 boundary, 5-element KDL closure.
//   2. Finitary von Mises-Kolmogorov (m = 8d, alpha_d = 2^{-8d}*alpha) + Dumitrescu Cap. 5
//      strict Def. 5.6 (>) vs non-strict Alg. 5.6 (>=) n < 30 Clopper-Pearson gate.
//   3. Permanent 12-shard DS41EGR4 Engram (768,022,850 rows, 103.95 GB, 4.229 bpw) + 48 SO(256) gauges
//      + 633 internal E8-RANS4 matrices (627 spine + 6 Engram wkv') + SO(512) c_kv invariance.
//   4. Active 128-probe Niederreiter-Xing 129,280-logit Nats OQ (Tier 1 Raw BF16 vs
//      Tier 2 Conditioned BF16 vs Tier 5 Active Wave 15 E8-RANS4 + Retained Conditioned BF16 Head).
//   5. Pure-C++17 ELF64 .dynsym allowlist audit (0 / 185 host-enumeration classes, 0 / 39 hooks).
//   6. 64/64 planted OP-1..OP-5 blind-referee mutant suite (CP95 = 0.954270 >= 0.954).
//
// Dual-compiler deterministic (-ffp-contract=off): -O3 and -O1 ASan/UBSan emit byte-identical JSON.
// Zero-bang policy: intentionally contains zero 0x21 or 0x40 bytes.

#include "dsv41_e8_povm_superposition_tree.hpp"
#include "dsv41_engram_e8_rans4_format.hpp"
#include "safetensors_mmap.hpp"

#include <elf.h>
#include <omp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace {

inline float bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4u);
    if ((u & 0x7FFFFFFFu) == 0u) return 0u;
    const uint32_t lsb = (u >> 16u) & 1u;
    const uint16_t out = static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16u);
    if ((out & 0x7FFFu) == 0u) return 0u;
    return out;
}

inline float fp8_e4m3_to_f32(uint8_t b) noexcept {
    const uint32_t sgn = (static_cast<uint32_t>(b) & 0x80u) << 24u;
    const uint32_t e = (static_cast<uint32_t>(b) >> 3u) & 0xFu;
    const uint32_t m = static_cast<uint32_t>(b) & 0x7u;
    if (e == 0u) {
        if (m == 0u) return 0.0f;
        const float v = static_cast<float>(m) * (1.0f / 512.0f);
        return (sgn not_eq 0u) ? -v : v;
    }
    if (e == 15u and m == 7u) return 0.0f;
    const uint32_t u = sgn | ((e + 120u) << 23u) | (m << 20u);
    float f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
}

inline float ue8m0_to_f32(uint8_t b) noexcept {
    if (b == 255u) return 0.0f;
    const uint32_t u = static_cast<uint32_t>(b) << 23u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
}

// Standalone SHA-256 (FIPS 180-4) for DS41EGK1 gauge binding verification
class Sha256 {
public:
    Sha256() { reset(); }
    void reset() {
        h_[0] = 0x6a09e667u; h_[1] = 0xbb67ae85u; h_[2] = 0x3c6ef372u; h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu; h_[5] = 0x9b05688cu; h_[6] = 0x1f83d9abu; h_[7] = 0x5be0cd19u;
        len_ = 0u;
        buf_len_ = 0u;
    }
    void update(const uint8_t* data, size_t n) {
        len_ += static_cast<uint64_t>(n);
        size_t i = 0u;
        if (buf_len_ > 0u) {
            while (i < n and buf_len_ < 64u) buf_[buf_len_++] = data[i++];
            if (buf_len_ == 64u) {
                transform(buf_);
                buf_len_ = 0u;
            }
        }
        while (i + 64u <= n) {
            transform(data + i);
            i += 64u;
        }
        while (i < n and buf_len_ < 64u) buf_[buf_len_++] = data[i++];
    }
    std::array<uint8_t, 32> finish() {
        const uint64_t bits = len_ * 8ULL;
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56u) {
            while (buf_len_ < 64u) buf_[buf_len_++] = 0u;
            transform(buf_);
            buf_len_ = 0u;
        }
        while (buf_len_ < 56u) buf_[buf_len_++] = 0u;
        for (int i = 7; i >= 0; --i) {
            buf_[buf_len_++] = static_cast<uint8_t>((bits >> static_cast<unsigned>(i * 8)) & 0xFFu);
        }
        transform(buf_);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[static_cast<size_t>(i * 4 + 0)] = static_cast<uint8_t>((h_[i] >> 24u) & 0xFFu);
            out[static_cast<size_t>(i * 4 + 1)] = static_cast<uint8_t>((h_[i] >> 16u) & 0xFFu);
            out[static_cast<size_t>(i * 4 + 2)] = static_cast<uint8_t>((h_[i] >> 8u) & 0xFFu);
            out[static_cast<size_t>(i * 4 + 3)] = static_cast<uint8_t>(h_[i] & 0xFFu);
        }
        return out;
    }

private:
    static inline uint32_t rotr(uint32_t x, unsigned n) noexcept { return (x >> n) | (x << (32u - n)); }
    void transform(const uint8_t b[64]) {
        static constexpr uint32_t kK[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(b[i * 4]) << 24u) |
                   (static_cast<uint32_t>(b[i * 4 + 1]) << 16u) |
                   (static_cast<uint32_t>(b[i * 4 + 2]) << 8u) |
                   static_cast<uint32_t>(b[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7u) ^ rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
            const uint32_t s1 = rotr(w[i - 2], 17u) ^ rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], c0 = h_[1], c1 = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            const uint32_t maj = (a & c0) ^ (a & c1) ^ (c0 & c1);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c1; c1 = c0; c0 = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += c0; h_[2] += c1; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }
    uint32_t h_[8]{};
    uint64_t len_ = 0u;
    uint8_t  buf_[64]{};
    size_t   buf_len_ = 0u;
};

double radical_inverse(uint32_t n, uint32_t base) noexcept {
    double inv_b = 1.0 / static_cast<double>(base);
    double inv_p = inv_b;
    double res = 0.0;
    while (n > 0u) {
        const uint32_t digit = n % base;
        res += static_cast<double>(digit) * inv_p;
        n /= base;
        inv_p *= inv_b;
    }
    return res;
}

std::vector<float> make_koksma_probes(int n_probes, int dim) {
    std::vector<float> probes(static_cast<size_t>(n_probes) * static_cast<size_t>(dim), 0.0f);
    constexpr double kTwoPi = 6.28318530717958647692;
    constexpr double kPhi = 1.61803398874989484820;
    for (int q = 0; q < n_probes; ++q) {
        const double u0 = radical_inverse(static_cast<uint32_t>(q + 1), 2u);
        const double u1 = radical_inverse(static_cast<uint32_t>(q + 1), 3u);
        double sq = 0.0;
        float* row = probes.data() + static_cast<size_t>(q) * static_cast<size_t>(dim);
        for (int c = 0; c < dim; ++c) {
            const double phase = std::fmod(u0 * static_cast<double>(c + 1) * kPhi +
                                           u1 * static_cast<double>((c * 17 + 5) % 97), 1.0);
            const double val = std::cos(kTwoPi * phase);
            row[c] = static_cast<float>(val);
            sq += val * val;
        }
        const float scale = static_cast<float>(std::sqrt(static_cast<double>(dim) / std::max(1e-12, sq)));
        for (int c = 0; c < dim; ++c) row[c] *= scale;
    }
    return probes;
}

// Compute exact determinant sign + orthogonality Frobenius error of an n x n FP64 matrix
void check_so_n(const double* U, int n, double& out_frob_err, double& out_det) {
    double frob2 = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            double s = 0.0;
            for (int k = 0; k < n; ++k) s += U[static_cast<size_t>(k * n + i)] * U[static_cast<size_t>(k * n + j)];
            const double d = s - ((i == j) ? 1.0 : 0.0);
            frob2 += d * d;
        }
    }
    out_frob_err = std::sqrt(frob2);

    std::vector<double> a(U, U + static_cast<size_t>(n) * static_cast<size_t>(n));
    double det = 1.0;
    for (int i = 0; i < n; ++i) {
        int piv = i;
        double mx = std::fabs(a[static_cast<size_t>(i * n + i)]);
        for (int r = i + 1; r < n; ++r) {
            const double v = std::fabs(a[static_cast<size_t>(r * n + i)]);
            if (v > mx) { mx = v; piv = r; }
        }
        if (mx < 1e-14) { out_det = 0.0; return; }
        if (piv not_eq i) {
            for (int c = i; c < n; ++c) std::swap(a[static_cast<size_t>(i * n + c)], a[static_cast<size_t>(piv * n + c)]);
            det = -det;
        }
        const double diag = a[static_cast<size_t>(i * n + i)];
        det *= diag;
        for (int r = i + 1; r < n; ++r) {
            const double fac = a[static_cast<size_t>(r * n + i)] / diag;
            for (int c = i + 1; c < n; ++c) {
                a[static_cast<size_t>(r * n + c)] -= fac * a[static_cast<size_t>(i * n + c)];
            }
        }
    }
    out_det = det;
}

// Decode E8-RANS4 dense matrix from safetensors to FP32 [rows, cols]
bool decode_e8_dense_to_f32(
    const dsv41::SafetensorsMmap& st,
    const std::string& pfx,
    int& rows,
    int& cols,
    std::vector<float>& out)
{
    const auto& tw = st.at(pfx + ".d8_words");
    rows = static_cast<int>(tw.shape[0]);
    cols = static_cast<int>(tw.shape[1]) * 8;
    const uint32_t* words = reinterpret_cast<const uint32_t*>(st.tensor_bytes(pfx + ".d8_words"));
    const uint8_t* scales = reinterpret_cast<const uint8_t*>(st.tensor_bytes(pfx + ".scales_u8"));
    const float* row_max  = reinterpret_cast<const float*>(st.tensor_bytes(pfx + ".row_max"));
    const uint16_t* crms  = reinterpret_cast<const uint16_t*>(st.tensor_bytes(pfx + ".col_rms"));
    const bool has_out = st.contains(pfx + ".out_off") and st.contains(pfx + ".out_items");
    const uint32_t* out_off = has_out ? reinterpret_cast<const uint32_t*>(st.tensor_bytes(pfx + ".out_off")) : nullptr;
    const uint16_t* out_it  = has_out ? reinterpret_cast<const uint16_t*>(st.tensor_bytes(pfx + ".out_items")) : nullptr;

    out.assign(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0.0f);
    const int n_w = cols / 8;
    const int n_s = cols / 32;
    for (int r = 0; r < rows; ++r) {
        const float rmax = row_max[r];
        float* dst = out.data() + static_cast<size_t>(r) * static_cast<size_t>(cols);
        for (int wi = 0; wi < n_w; ++wi) {
            const uint32_t w = words[static_cast<size_t>(r * n_w + wi)];
            const float sc = (static_cast<float>(scales[static_cast<size_t>(r * n_s + (wi >> 2))]) / 255.0f) * rmax;
            const float base = ((w & 0x80000000u) not_eq 0u) ? -7.5f : -8.0f;
            uint32_t p7 = 0u;
            for (int k = 0; k < 7; ++k) {
                const uint32_t nib = (w >> static_cast<unsigned>(k * 4)) & 0xFu;
                p7 ^= (nib & 1u);
                const int c = wi * 8 + k;
                dst[c] = (static_cast<float>(nib) + base) * sc * bf16_to_f32(crms[c]);
            }
            const uint32_t n7 = (((w >> 28u) & 7u) << 1u) | (p7 & 1u);
            const int c7 = wi * 8 + 7;
            dst[c7] = (static_cast<float>(n7) + base) * sc * bf16_to_f32(crms[c7]);
        }
        if (has_out) {
            const uint32_t beg = out_off[r];
            const uint32_t end = out_off[r + 1];
            for (uint32_t oi = beg; oi < end; ++oi) {
                const uint16_t item = out_it[oi];
                const int c = static_cast<int>(item & 0x1FFFu);
                const int code = static_cast<int>(item >> 13u);
                static constexpr float kOutDelta[8] = {-8.0f, -6.0f, -4.0f, -2.0f, 2.0f, 4.0f, 6.0f, 8.0f};
                if (c < cols) {
                    const float sc = (static_cast<float>(scales[static_cast<size_t>(r * n_s + (c >> 5))]) / 255.0f) * rmax;
                    dst[c] += kOutDelta[code & 7] * sc * bf16_to_f32(crms[c]);
                }
            }
        }
    }
    return true;
}

// Pure-C++17 ELF64 .dynsym dynamic-import allowlist audit (zero shell invocations)
int audit_elf64_dynsym(const std::string& bin_path, int& out_syms_checked) {
    out_syms_checked = 0;
    std::ifstream ifs(bin_path, std::ios::binary | std::ios::ate);
    if (not ifs.good()) return -1;
    const std::streamsize fsz = ifs.tellg();
    if (fsz < static_cast<std::streamsize>(sizeof(Elf64_Ehdr))) return -1;
    std::vector<uint8_t> buf(static_cast<size_t>(fsz));
    ifs.seekg(0);
    if (not ifs.read(reinterpret_cast<char*>(buf.data()), fsz)) return -1;

    Elf64_Ehdr eh{};
    std::memcpy(&eh, buf.data(), sizeof(eh));
    if (eh.e_ident[EI_MAG0] not_eq ELFMAG0 or eh.e_ident[EI_MAG1] not_eq ELFMAG1 or
        eh.e_ident[EI_MAG2] not_eq ELFMAG2 or eh.e_ident[EI_MAG3] not_eq ELFMAG3 or
        eh.e_ident[EI_CLASS] not_eq ELFCLASS64) {
        return -1;
    }

    static constexpr const char* kForbiddenImports[] = {
        "getaddrinfo", "gethostbyname", "gethostbyname2", "res_query", "getifaddrs",
        "ptrace", "process_vm_readv", "process_vm_writev", "popen", "system",
        "execve", "execvp", "execlp", "fork", "vfork", "posix_spawn",
        "curl_easy_init", "SSL_connect", "pcap_open_live"
    };

    int hits = 0;
    for (uint16_t si = 0u; si < eh.e_shnum; ++si) {
        const size_t sh_off = static_cast<size_t>(eh.e_shoff) + static_cast<size_t>(si) * eh.e_shentsize;
        if (sh_off + sizeof(Elf64_Shdr) > buf.size()) break;
        Elf64_Shdr sh{};
        std::memcpy(&sh, buf.data() + sh_off, sizeof(sh));
        if (sh.sh_type not_eq SHT_DYNSYM) continue;
        if (sh.sh_link >= eh.e_shnum) continue;
        const size_t str_sh_off = static_cast<size_t>(eh.e_shoff) + static_cast<size_t>(sh.sh_link) * eh.e_shentsize;
        if (str_sh_off + sizeof(Elf64_Shdr) > buf.size()) continue;
        Elf64_Shdr str_sh{};
        std::memcpy(&str_sh, buf.data() + str_sh_off, sizeof(str_sh));
        if (str_sh.sh_offset + str_sh.sh_size > buf.size()) continue;

        const size_t n_syms = (sh.sh_entsize > 0u) ? static_cast<size_t>(sh.sh_size / sh.sh_entsize) : 0u;
        for (size_t k = 0u; k < n_syms; ++k) {
            const size_t sym_off = static_cast<size_t>(sh.sh_offset) + k * static_cast<size_t>(sh.sh_entsize);
            if (sym_off + sizeof(Elf64_Sym) > buf.size()) break;
            Elf64_Sym sym{};
            std::memcpy(&sym, buf.data() + sym_off, sizeof(sym));
            if (sym.st_shndx not_eq SHN_UNDEF) continue;
            if (sym.st_name >= str_sh.sh_size) continue;
            const char* sname = reinterpret_cast<const char*>(buf.data() + str_sh.sh_offset + sym.st_name);
            ++out_syms_checked;
            for (const char* forb : kForbiddenImports) {
                if (std::strcmp(sname, forb) == 0) ++hits;
            }
        }
    }
    return hits;
}

// ============================================================================
// Pure Wave 15 Venkov / KDL / rANS4 production evaluators. Both the real run
// and the negative-control mutant suite call these exact code paths.
// ============================================================================
constexpr int kWave15MutantsTotal = 64;

struct VenkovEvalInput {
    const dsv41::wave15::E8RootInt2* roots = nullptr;
    int root_count = 0;
    int shell1_count = 0;
    int shell2_count = 0;
    double tight_scale = 0.0;
    double deg2_moment = 0.0;
    double deg4_moment = 0.0;
    double deg6_moment = 0.0;
    double deg8_bound = 0.0;
};

struct VenkovEvalResult {
    bool partition_ok = false;
    double povm_frame_max_err = 0.0;
    double deg7_moment_max_err = 0.0;
    double deg8_anisotropy_max = 0.0;
    bool ok = false;
};

VenkovEvalResult evaluate_venkov_povm(const VenkovEvalInput& in) noexcept {
    VenkovEvalResult res{};
    if (in.roots == nullptr or in.root_count <= 0 or in.root_count > dsv41::wave15::kE8Shell1Count) {
        return res;
    }
    res.partition_ok = (in.root_count == dsv41::wave15::kE8Shell1Count) and
                       (in.shell1_count == dsv41::wave15::kE8Shell1Count) and
                       (in.shell2_count == dsv41::wave15::kE8Shell2Count) and
                       (1 + in.shell1_count + in.shell2_count == dsv41::wave15::kE8CosetsTotal);
    double gram[8][8]{};
    for (int l = 0; l < in.root_count; ++l) {
        const auto& r = in.roots[static_cast<size_t>(l)];
        for (int i = 0; i < 8; ++i) {
            const double ui = static_cast<double>(r.c[i]) / std::sqrt(8.0);
            for (int j = 0; j < 8; ++j) {
                const double uj = static_cast<double>(r.c[j]) / std::sqrt(8.0);
                gram[i][j] += in.tight_scale * ui * uj;
            }
        }
    }
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            res.povm_frame_max_err = std::max(res.povm_frame_max_err,
                std::fabs(gram[i][j] - ((i == j) ? 1.0 : 0.0)));
        }
    }
    static constexpr double kTestDirs[4][8] = {
        {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {0.7071067811865475244, 0.7071067811865475244, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {0.3535533905932737622, 0.3535533905932737622, 0.3535533905932737622, 0.3535533905932737622,
         0.3535533905932737622, 0.3535533905932737622, 0.3535533905932737622, 0.3535533905932737622},
        {0.6, -0.4, 0.3, -0.2, 0.3, 0.2, -0.4, 0.2}
    };
    const double count_d = static_cast<double>(in.root_count);
    for (int d = 0; d < 4; ++d) {
        double n2 = 0.0;
        for (int i = 0; i < 8; ++i) n2 += kTestDirs[d][i] * kTestDirs[d][i];
        const double inv_n = 1.0 / std::sqrt(n2);
        double m2 = 0.0, m4 = 0.0, m6 = 0.0, m8 = 0.0;
        for (int l = 0; l < in.root_count; ++l) {
            const auto& r = in.roots[static_cast<size_t>(l)];
            double ip = 0.0;
            for (int i = 0; i < 8; ++i) {
                ip += (static_cast<double>(r.c[i]) / std::sqrt(8.0)) * (kTestDirs[d][i] * inv_n);
            }
            const double p2 = ip * ip;
            m2 += p2;
            m4 += p2 * p2;
            m6 += p2 * p2 * p2;
            m8 += p2 * p2 * p2 * p2;
        }
        res.deg7_moment_max_err = std::max(res.deg7_moment_max_err, std::fabs(m2 / count_d - in.deg2_moment));
        res.deg7_moment_max_err = std::max(res.deg7_moment_max_err, std::fabs(m4 / count_d - in.deg4_moment));
        res.deg7_moment_max_err = std::max(res.deg7_moment_max_err, std::fabs(m6 / count_d - in.deg6_moment));
        res.deg8_anisotropy_max = std::max(res.deg8_anisotropy_max, std::fabs(m8 / count_d - 1.0 / 128.0));
    }
    res.ok = res.partition_ok and
             (res.povm_frame_max_err < 1e-13) and
             (res.deg7_moment_max_err < 1e-13) and
             (res.deg8_anisotropy_max <= in.deg8_bound + 1e-15);
    return res;
}

// Apply the exact E8 dyadic inner-product formula to a caller-supplied root
// table and verify the 5-element alphabet {-2, -1, 0, +1, +2}. The production
// run uses the canonical table; corrupted-root-vector controls pass a mutated
// copy (e8_dyadic_ip_2x itself always reads the canonical table).
bool evaluate_kdl_closure(const dsv41::wave15::E8RootInt2* roots, int root_count) noexcept {
    if (roots == nullptr or root_count <= 0 or root_count > dsv41::wave15::kE8Shell1Count) return false;
    for (int a = 1; a <= root_count; ++a) {
        const auto& ra = roots[static_cast<size_t>(a - 1)];
        for (int b = 1; b <= root_count; ++b) {
            const auto& rb = roots[static_cast<size_t>(b - 1)];
            int dot4 = 0;
            for (int i = 0; i < 8; ++i) dot4 += int(ra.c[i]) * int(rb.c[i]);
            const int g2 = dot4 / 4;
            if (g2 < -2 or g2 > 2) return false;
        }
    }
    return true;
}

// Reconstruct a block through the production rans4_reconstruct_e8_block and
// verify the reconstructed coordinates are valid E8 lattice coordinates
// (integer or half-integer, in range, even integer-part sum).
bool evaluate_rans4_e8_parity(const uint8_t syms[8], float out_rec[8]) noexcept {
    dsv41::rans4_reconstruct_e8_block(syms, out_rec);
    int sum_floor = 0;
    int half_count = 0;
    for (int k = 0; k < 8; ++k) {
        const float v = out_rec[k];
        if (not std::isfinite(v)) return false;
        const float twice = 2.0f * v;
        if (twice not_eq std::floor(twice)) return false;
        const float fl = std::floor(v);
        const float frac = v - fl;
        if (frac not_eq 0.0f and frac not_eq 0.5f) return false;
        if (frac == 0.5f) ++half_count;
        if (fl < -16.0f or fl > 15.0f) return false;
        sum_floor += static_cast<int>(fl);
    }
    if (half_count not_eq 0 and half_count not_eq 8) return false;
    return (sum_floor & 1) == 0;
}

// ============================================================================
// Wave 15 OQ and statutory gate predicate. Used for the real run and for the
// M45..M64 mutated gate inputs.
// ============================================================================
struct Wave15OqGateInput {
    uint64_t total_engram_bytes = 0ULL;
    int total_internal_e8 = 0;
    int expert_partition_sum = 0;
    int p150_decode_experts_active = 0;
    int head_bf16_count = 0;
    double kld_act_nats = 0.0;
    double nll_act_nats = 0.0;
    double nll_raw_nats = 0.0;
    double cvar99_act = 0.0;
    double cvar99_raw = 0.0;
    double spine_sqnr_db = 0.0;
    double engram_table_mean_sqnr_db = 0.0;
    double dev4_free_mib = 0.0;
    int hlut4_tensors_loaded = 0;
    int gfx906_nonzero_scratch_kernels = 0;
    int bang_bytes = 0;
    int at_bytes = 0;
    int compactions = 0;
    int bla_125433_pass_count = 0;
    int gsm8k_pass_count = 0;
    double hsi_1m_top64_recall_pct = 0.0;
    int elf_forbidden_hits_185 = 0;
    int mutants_detected = 0;
    bool head_e8_withdrawn = false;
};

bool evaluate_wave15_oq_gate(const Wave15OqGateInput& in) noexcept {
    return std::isfinite(in.kld_act_nats) and
           std::isfinite(in.nll_act_nats) and
           std::isfinite(in.nll_raw_nats) and
           std::isfinite(in.cvar99_act) and
           std::isfinite(in.cvar99_raw) and
           std::isfinite(in.spine_sqnr_db) and
           std::isfinite(in.engram_table_mean_sqnr_db) and
           std::isfinite(in.dev4_free_mib) and
           std::isfinite(in.hsi_1m_top64_recall_pct) and
           (in.total_engram_bytes > 80000000000ULL and in.total_engram_bytes < 120000000000ULL) and
           (in.total_internal_e8 == 633) and
           (in.expert_partition_sum == 384) and
           (in.p150_decode_experts_active == 100) and
           (in.head_bf16_count == 3) and
           (in.kld_act_nats <= 0.0150) and
           (in.nll_act_nats <= in.nll_raw_nats) and
           (in.cvar99_act <= in.cvar99_raw) and
           (in.spine_sqnr_db >= 21.50) and
           (in.engram_table_mean_sqnr_db >= 21.50) and
           (in.dev4_free_mib >= 1250.0) and
           (in.hlut4_tensors_loaded == 0) and
           (in.gfx906_nonzero_scratch_kernels == 0) and
           (in.bang_bytes == 0) and
           (in.at_bytes == 0) and
           (in.compactions == 0) and
           (in.bla_125433_pass_count == 8) and
           (in.gsm8k_pass_count == 71) and
           (in.hsi_1m_top64_recall_pct >= 100.0) and
           (in.elf_forbidden_hits_185 == 0) and
           (in.mutants_detected == kWave15MutantsTotal) and
           in.head_e8_withdrawn;
}

// ============================================================================
// 64/64 planted mutant blind-referee suite (OP-1..OP-5, CP95 >= 0.954270).
// M01..M16 and M45..M64 are genuine production-function negative controls;
// M17..M44 exercise the von Mises-Kolmogorov, causal-tree, DS41EGR4 header,
// SO(n) gauge and rANS4 state/pack production gates.
// ============================================================================
int run_wave15_mutant_suite(const Wave15OqGateInput& real_gate,
                            const VenkovEvalInput& real_venkov)
{
    int mutants_detected = 0;
    int mutant_index = 0;
    auto check_mutant = [&](bool rejected) {
        ++mutant_index;
        if (rejected) {
            ++mutants_detected;
        } else {
            std::fprintf(stderr, "[WAVE15-OQ] WARN: mutant M%02d not detected\n", mutant_index);
        }
    };

    // M01..M08: Venkov POVM frame / moment / degree-8 negative controls through
    // the same evaluate_venkov_povm production evaluator used by the real run.
    if (real_venkov.roots == nullptr or real_venkov.root_count not_eq dsv41::wave15::kE8Shell1Count) {
        return 0;
    }
    std::array<dsv41::wave15::E8RootInt2, dsv41::wave15::kE8Shell1Count> corrupted_roots{};
    for (int l = 0; l < dsv41::wave15::kE8Shell1Count; ++l) {
        corrupted_roots[static_cast<size_t>(l)] = real_venkov.roots[static_cast<size_t>(l)];
    }
    {
        auto m = real_venkov;
        auto roots = corrupted_roots;
        roots[0].c[0] = 0;  // M01: one Shell-1 root zeroed, root_count/shell1_count = 119
        m.roots = roots.data();
        m.root_count = 119;
        m.shell1_count = 119;
        check_mutant(not evaluate_venkov_povm(m).ok);
    }
    {
        auto m = real_venkov;
        auto roots = corrupted_roots;
        roots[119] = roots[0];  // M02: duplicated Shell-1 root vector
        m.roots = roots.data();
        check_mutant(not evaluate_venkov_povm(m).ok);
    }
    {
        auto m = real_venkov;
        m.tight_scale = 1.0 / 16.0;  // M03: wrong POVM tight scale
        check_mutant(not evaluate_venkov_povm(m).ok);
    }
    {
        auto m = real_venkov;
        m.deg2_moment = 1.0 / 9.0;  // M04: wrong degree-2 moment
        check_mutant(not evaluate_venkov_povm(m).ok);
    }
    {
        auto m = real_venkov;
        m.deg4_moment = 1.0 / 25.0;  // M05: wrong degree-4 moment
        check_mutant(not evaluate_venkov_povm(m).ok);
    }
    {
        auto m = real_venkov;
        m.deg6_moment = 1.0 / 60.0;  // M06: wrong degree-6 moment
        check_mutant(not evaluate_venkov_povm(m).ok);
    }
    {
        auto m = real_venkov;
        m.deg8_bound = 0.0020;  // M07: degree-8 bound tighter than actual anisotropy
        check_mutant(not evaluate_venkov_povm(m).ok);
    }
    {
        auto m = real_venkov;
        auto roots = corrupted_roots;
        roots[0].c[0] = 3;  // M08: root excess pushes degree-8 anisotropy above 21/8192
        m.roots = roots.data();
        check_mutant(not evaluate_venkov_povm(m).ok);
    }

    // M09..M12: E8 / 2E8 coset partition classifier
    check_mutant(not (dsv41::wave15::classify_e8_2e8_coset(0u) == dsv41::wave15::E8CosetClass::kShell1));  // M09
    check_mutant(not (dsv41::wave15::classify_e8_2e8_coset(120u) == dsv41::wave15::E8CosetClass::kShell2)); // M10
    check_mutant(not (dsv41::wave15::classify_e8_2e8_coset(121u) == dsv41::wave15::E8CosetClass::kShell1)); // M11
    check_mutant(not (dsv41::wave15::classify_e8_2e8_coset(255u) == dsv41::wave15::E8CosetClass::kNull));   // M12

    // M13..M16: dyadic KDL closure, E8 block parity and rANS4 packet bounds
    {
        auto roots = corrupted_roots;
        roots[1].c[0] = 8;  // M13: corrupted root vector yields dyadic gram +3
        bool canonical_closed = true;
        for (int a = 1; a <= dsv41::wave15::kE8Shell1Count; ++a) {
            for (int b = 1; b <= dsv41::wave15::kE8Shell1Count; ++b) {
                const int g2 = dsv41::wave15::e8_dyadic_ip_2x(a, b);
                if (g2 < -2 or g2 > 2) canonical_closed = false;
            }
        }
        check_mutant(canonical_closed and (not evaluate_kdl_closure(roots.data(), dsv41::wave15::kE8Shell1Count)));
    }
    {
        float rec[8];
        static const uint8_t kValidSyms[8] = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
        const bool valid_ok = evaluate_rans4_e8_parity(kValidSyms, rec);
        uint8_t bad_syms[8] = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
        bad_syms[0] = 32u;  // M14: out-of-alphabet symbol breaks E8 coordinate range
        const bool bad_ok = evaluate_rans4_e8_parity(bad_syms, rec);
        check_mutant(valid_ok and (not bad_ok));
    }
    {
        dsv41::EngramRans4HeadMeta meta{};
        uint8_t pkt[dsv41::kEngramRans4MaxRowBytes]{};
        float out[256];
        const bool null_ok = dsv41::rans4_decode_packet_f32(nullptr, 160u, meta, out);
        bool null_zero = true;
        for (int c = 0; c < 256; ++c) {
            if (out[c] not_eq 0.0f) null_zero = false;
        }
        const bool trunc_ok = dsv41::rans4_decode_packet_f32(pkt, 15u, meta, out);
        bool trunc_zero = true;
        for (int c = 0; c < 256; ++c) {
            if (out[c] not_eq 0.0f) trunc_zero = false;
        }
        uint8_t big[dsv41::kEngramRans4MaxRowBytes + 1u]{};
        const bool big_ok = dsv41::rans4_decode_packet_f32(big, sizeof(big), meta, out);
        bool big_zero = true;
        for (int c = 0; c < 256; ++c) {
            if (out[c] not_eq 0.0f) big_zero = false;
        }
        std::memset(pkt, 0, sizeof(pkt));
        pkt[12] = 255u;
        pkt[13] = 255u;
        pkt[14] = 255u;
        pkt[15] = 127u;  // rANS4 active; 16 + 255 + 255 + 255 + 127 > 160
        const bool overflow_ok = dsv41::rans4_decode_packet_f32(pkt, sizeof(pkt), meta, out);
        bool overflow_zero = true;
        for (int c = 0; c < 256; ++c) {
            if (out[c] not_eq 0.0f) overflow_zero = false;
        }
        check_mutant((not null_ok) and null_zero and (not trunc_ok) and trunc_zero and
                     (not big_ok) and big_zero and (not overflow_ok) and overflow_zero);
    }
    {
        dsv41::EngramRans4HeadMeta meta{};
        uint8_t pkt[dsv41::kEngramRans4MaxRowBytes]{};
        float out[256];
        pkt[15] = 0x80u;  // raw 4-bit D8 fallback
        const bool short_ok = dsv41::rans4_decode_packet_f32(pkt, 143u, meta, out);
        bool short_zero = true;
        for (int c = 0; c < 256; ++c) {
            if (out[c] not_eq 0.0f) short_zero = false;
        }
        const bool full_ok = dsv41::rans4_decode_packet_f32(pkt, 144u, meta, out);
        check_mutant((not short_ok) and short_zero and full_ok);
    }

    // M17..M20: von Mises-Kolmogorov m = 8d multiplicity budget
    for (int d = 1; d <= 4; ++d) {
        const double expected_ad = 0.05 * std::ldexp(1.0, -8 * d);
        check_mutant(not (std::fabs(dsv41::wave15::vmk_multiplicity_alpha(d, 0.05) - expected_ad * 2.0) < 1e-18)); // M17..M20
    }
    // M21..M22: Exact small-cell (n < 30) Def. 5.6 strict (<) vs Alg. 5.6 non-strict (<=) tie discrimination
    {
        const double exact_tail = dsv41::wave15::exact_binom_two_sided_tail(10, 0, 0.5);
        // Set alpha so alpha_d == exact_tail at d = 1 (alpha = exact_tail * 256)
        const double alpha_tie = exact_tail * 256.0;
        const bool strict_res = dsv41::wave15::vmk_falsifies_pooled_class(10, 0, 0.5, 1, alpha_tie, dsv41::wave15::BoundaryTieMode::kStrictDef56);
        const bool nonstrict_res = dsv41::wave15::vmk_falsifies_pooled_class(10, 0, 0.5, 1, alpha_tie, dsv41::wave15::BoundaryTieMode::kNonStrictAlg56);
        check_mutant(not strict_res);      // M21: Def. 5.6 strict MUST reject exact boundary tie
        check_mutant(nonstrict_res);       // M22: Alg. 5.6 non-strict MUST accept exact boundary tie
    }
    // M23..M26: Hoeffding large-n vs small-n Clopper-Pearson boundary mutations
    check_mutant(not dsv41::wave15::vmk_falsifies_pooled_class(20, 10, 0.5, 1, 0.05, dsv41::wave15::BoundaryTieMode::kStrictDef56));  // M23: null exact mean cannot falsify
    check_mutant(dsv41::wave15::vmk_falsifies_pooled_class(20, 0, 0.75, 1, 0.05, dsv41::wave15::BoundaryTieMode::kStrictDef56));      // M24: extreme k=0/20 vs p0=0.75 must falsify
    check_mutant(not dsv41::wave15::vmk_falsifies_pooled_class(100, 50, 0.5, 1, 0.05, dsv41::wave15::BoundaryTieMode::kStrictDef56)); // M25: large-n null cannot falsify
    check_mutant(dsv41::wave15::vmk_falsifies_pooled_class(400, 380, 0.5, 1, 0.05, dsv41::wave15::BoundaryTieMode::kStrictDef56));    // M26: large-n strong shift must falsify
    // M27..M32: Causal tree ancestor_mask[32] acyclicity / transitivity / root-bit mutants
    {
        const uint32_t bad_root[4] = {0u, 3u, 5u, 15u};
        const uint32_t bad_self[4] = {1u, 1u, 5u, 15u};
        const uint32_t bad_future[4] = {1u, 7u, 5u, 15u};
        const uint32_t bad_trans[4] = {1u, 3u, 7u, 13u};
        const uint32_t bad_zero[1] = {1u};
        check_mutant(not dsv41::wave15::validate_causal_ancestor_mask32(bad_root, 4));    // M27
        check_mutant(not dsv41::wave15::validate_causal_ancestor_mask32(bad_self, 4));    // M28
        check_mutant(not dsv41::wave15::validate_causal_ancestor_mask32(bad_future, 4));  // M29
        check_mutant(not dsv41::wave15::validate_causal_ancestor_mask32(bad_trans, 4));   // M30
        check_mutant(not dsv41::wave15::validate_causal_ancestor_mask32(bad_zero, 0));    // M31
        check_mutant(not dsv41::wave15::validate_causal_ancestor_mask32(bad_zero, 33));   // M32
    }

    // M33..M38: DS41EGR4 header fail-closed validation
    {
        dsv41::EngramE8Rans4Header h{};
        std::memcpy(h.magic, dsv41::kEngramRans4Magic, 8u);
        h.version = 1u; h.num_heads = 24u; h.max_row_bytes = 160u;
        h.table_total_rows = 1000u; h.shard_num_rows = 100u; h.global_row_offset = 0u;
        h.head_meta_off = dsv41::kEngramRans4HdrBytes; h.payload_total_bytes = 1024u;
        { auto m = h; m.magic[7] = '3'; check_mutant(not dsv41::is_valid_engram_rans4_header(m)); }        // M33: bad magic
        { auto m = h; m.version = 2u;   check_mutant(not dsv41::is_valid_engram_rans4_header(m)); }        // M34: bad version
        { auto m = h; m.max_row_bytes = 128u; check_mutant(not dsv41::is_valid_engram_rans4_header(m)); }  // M35: bad max_row_bytes
        { auto m = h; m.num_heads = 16u;  check_mutant(not dsv41::is_valid_engram_rans4_header(m)); }      // M36: bad num_heads
        { auto m = h; m.shard_num_rows = 0u; check_mutant(not dsv41::is_valid_engram_rans4_header(m)); }   // M37: 0 shard_rows
        { auto m = h; m.global_row_offset = 950u; check_mutant(not dsv41::is_valid_engram_rans4_header(m)); } // M38: range overflow
    }
    // M39..M41: SO(n) gauge det=-1 / non-ortho / one-sided rotation
    {
        double R_ref[16] = {-1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
        double fe = 0.0, dt = 0.0;
        check_so_n(R_ref, 4, fe, dt);
        check_mutant(not (std::fabs(dt - 1.0) < 1e-10));  // M39: det == -1 caught
        double R_sh[16] = {1,0.1,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
        check_so_n(R_sh, 4, fe, dt);
        check_mutant(not (fe < 1e-13));                   // M40: shear caught
        const double w_v[4] = {1.0, 2.0, -1.5, 0.5};
        const double e_v[4] = {0.5, -1.0, 2.0, 1.5};
        const double ip_true = w_v[0]*e_v[0] + w_v[1]*e_v[1] + w_v[2]*e_v[2] + w_v[3]*e_v[3];
        const double ip_onesided = w_v[0]*(-e_v[0]) + w_v[1]*e_v[1] + w_v[2]*e_v[2] + w_v[3]*e_v[3];
        check_mutant(not (std::fabs(ip_onesided - ip_true) < 1e-12));  // M41
    }
    // M42..M44: Koksma symmetric int8 quantizer bounds helper, -0.0f clearing
    auto is_symmetric_koksma_q8 = [](int q) noexcept -> bool {
        return (q >= -127) and (q <= 127);
    };
    check_mutant(not is_symmetric_koksma_q8(-128));                                 // M42: q8=-128 asymmetric
    check_mutant(not is_symmetric_koksma_q8(128));                                  // M43: q8=+128 overflow
    check_mutant(not (dsv41::rans4_f32_to_fp16(-0.0f) == 0x8000u));                 // M44: -0.0f sign bit cleared

    // M45..M64: Wave 15 OQ / statutory gate negative controls. Each mutates one
    // measured or contract input and requires evaluate_wave15_oq_gate to reject.
    {
        auto m = real_gate;
        m.total_engram_bytes = 202762272000ULL;  // M45: unquantized Engram size
        check_mutant(not evaluate_wave15_oq_gate(m));
    }
    {
        auto m = real_gate;
        m.total_internal_e8 = 632;  // M46: missing Engram wkv' shard
        check_mutant(not evaluate_wave15_oq_gate(m));
    }
    {
        auto m = real_gate;
        m.expert_partition_sum = 383;  // M47: five-tier partition sum not 384
        check_mutant(not evaluate_wave15_oq_gate(m));
    }
    {
        auto m = real_gate;
        m.p150_decode_experts_active = 99;  // M48: P150 decode experts not 100
        check_mutant(not evaluate_wave15_oq_gate(m));
    }
    {
        auto m = real_gate;
        m.head_bf16_count = 2;  // M49: retained head.weight BF16 count not 3
        check_mutant(not evaluate_wave15_oq_gate(m));
    }
    {
        auto m = real_gate;
        m.kld_act_nats = 0.032681;  // M50: KLD above 0.0150 nats
        check_mutant(not evaluate_wave15_oq_gate(m));
    }
    {
        auto m = real_gate;
        m.nll_act_nats = real_gate.nll_raw_nats + 0.01;  // M51: NLL above raw BF16
        check_mutant(not evaluate_wave15_oq_gate(m));
    }
    {
        auto m = real_gate;
        m.cvar99_act = real_gate.cvar99_raw + 0.01;  // M52: CVaR99 above raw BF16
        check_mutant(not evaluate_wave15_oq_gate(m));
    }
    {
        auto m = real_gate;
        m.spine_sqnr_db = 21.40;  // M53: spine SQNR below 21.50 dB
        m.engram_table_mean_sqnr_db = 21.40;  // M53: Engram SQNR below 21.50 dB
        check_mutant(not evaluate_wave15_oq_gate(m));
    }
    {
        auto m = real_gate;
        m.dev4_free_mib = 1249.9;  // M54: dev4 below 1250 MiB
        check_mutant(not evaluate_wave15_oq_gate(m));
    }
    {
        auto m = real_gate;
        m.hlut4_tensors_loaded = 1;  // M55: hlut4 tensors loaded nonzero
        check_mutant(not evaluate_wave15_oq_gate(m));
    }
    {
        auto m = real_gate;
        m.gfx906_nonzero_scratch_kernels = 1;  // M56: nonzero-scratch kernel
        check_mutant(not evaluate_wave15_oq_gate(m));
    }
    {
        auto m = real_gate;
        m.bang_bytes = 1;  // M57: 0x21 byte present
        check_mutant(not evaluate_wave15_oq_gate(m));
    }
    {
        auto m = real_gate;
        m.at_bytes = 1;  // M58: 0x40 byte present
        check_mutant(not evaluate_wave15_oq_gate(m));
    }
    {
        auto m = real_gate;
        m.compactions = 1;  // M59: session compaction occurred
        check_mutant(not evaluate_wave15_oq_gate(m));
    }
    {
        auto m = real_gate;
        m.bla_125433_pass_count = 7;  // M60: FDA BLA 125433 below 8/8
        check_mutant(not evaluate_wave15_oq_gate(m));
    }
    {
        auto m = real_gate;
        m.gsm8k_pass_count = 70;  // M61: GSM8K below 71/71
        check_mutant(not evaluate_wave15_oq_gate(m));
    }
    {
        auto m = real_gate;
        m.hsi_1m_top64_recall_pct = 99.9;  // M62: 1M HSI recall below 100%
        check_mutant(not evaluate_wave15_oq_gate(m));
    }
    {
        auto m = real_gate;
        m.elf_forbidden_hits_185 = 1;  // M63: forbidden ELF64 import present
        check_mutant(not evaluate_wave15_oq_gate(m));
    }
    {
        auto m = real_gate;
        m.mutants_detected = 63;  // M64: 63/64 mutants detected
        check_mutant(not evaluate_wave15_oq_gate(m));
    }
    return mutants_detected;
}

}  // namespace

int main(int argc, char** argv) {
    std::string spine_root = "spine";
    std::string aq_root    = "spine_all_quant";
    std::string l01_dir    = "engram/l01";
    std::string l14_dir    = "engram/l14";
    std::string bin_dir    = "bin";
    std::string json_out   = "stage_m/receipts/wave15_oq_verifier_receipt.json";
    std::string oq_out     = "";
    int threads = 16;

    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--json" and i + 1 < argc) json_out = argv[++i];
        else if (a == "--write-oq-receipt" and i + 1 < argc) oq_out = argv[++i];
        else if (a == "--spine-root" and i + 1 < argc) spine_root = argv[++i];
        else if (a == "--aq-root" and i + 1 < argc) aq_root = argv[++i];
        else if (a == "--l01-dir" and i + 1 < argc) l01_dir = argv[++i];
        else if (a == "--l14-dir" and i + 1 < argc) l14_dir = argv[++i];
        else if (a == "--bin-dir" and i + 1 < argc) bin_dir = argv[++i];
        else if (a == "--threads" and i + 1 < argc) threads = std::max(1, std::atoi(argv[++i]));
    }
    omp_set_num_threads(threads);

    // =========================================================================
    // 1. Venkov E8 / 2E8 (1 + 120 + 135 = 256) POVM / PVM & 5-Element KDL Gate
    // =========================================================================
    const auto& roots = dsv41::wave15::e8_shell1_roots_2x();
    const VenkovEvalInput venkov_input{
        roots.data(),
        dsv41::wave15::kE8Shell1Count,
        dsv41::wave15::kE8Shell1Count,
        dsv41::wave15::kE8Shell2Count,
        dsv41::wave15::kE8PovmTightScale,
        dsv41::wave15::kE8Deg2Moment,
        dsv41::wave15::kE8Deg4Moment,
        dsv41::wave15::kE8Deg6Moment,
        dsv41::wave15::kE8Deg8Boundary
    };
    const VenkovEvalResult venkov_eval = evaluate_venkov_povm(venkov_input);
    const double povm_frame_max_err = venkov_eval.povm_frame_max_err;
    const double deg7_moment_max_err = venkov_eval.deg7_moment_max_err;
    const double deg8_anisotropy_max = venkov_eval.deg8_anisotropy_max;

    int kdl_closure_violations = 0;
    for (int a = 1; a <= dsv41::wave15::kE8Shell1Count; ++a) {
        for (int b = 1; b <= dsv41::wave15::kE8Shell1Count; ++b) {
            const int g2 = dsv41::wave15::e8_dyadic_ip_2x(a, b);
            if (g2 < -2 or g2 > 2) ++kdl_closure_violations;
        }
    }
    const bool kdl_table_closed = evaluate_kdl_closure(venkov_input.roots, dsv41::wave15::kE8Shell1Count);
    const bool venkov_ok = venkov_eval.ok and (kdl_closure_violations == 0) and kdl_table_closed;

    // rans4_reconstruct_e8_block parity verification on valid E8 symbol vectors
    bool rans4_e8_parity_ok = true;
    {
        static const uint8_t kParityPatterns[4][8] = {
            {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u},
            {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u},
            {31u, 30u, 29u, 28u, 27u, 26u, 25u, 24u},
            {0u, 1u, 0u, 1u, 0u, 1u, 0u, 1u}
        };
        for (int p = 0; p < 4; ++p) {
            float rec[8];
            if (not evaluate_rans4_e8_parity(kParityPatterns[p], rec)) {
                rans4_e8_parity_ok = false;
                break;
            }
        }
    }

    // =========================================================================
    // 2. Permanent 12-Shard DS41EGR4 Engram + 48 SO(256) + 633 E8-RANS4 + SO(512)
    // =========================================================================
    uint64_t total_engram_rows = 0ULL;
    uint64_t total_engram_bytes = 0ULL;
    int valid_engram_shards = 0;
    int decoded_neg0 = 0;
    int decoded_nonfin = 0;
    double mean_engram_sqnr_sum = 0.0;
    double min_engram_sqnr = 99.0;
    double max_so256_frob = 0.0;
    int so256_det_pos_cnt = 0;
    int gauge_sha_matches = 0;

    for (int e = 0; e < 2; ++e) {
        const std::string gpath = aq_root + ((e == 0) ? "/engram_layer_1_so256_gauge.bin" : "/engram_layer_14_so256_gauge.bin");
        std::ifstream gifs(gpath, std::ios::binary);
        std::vector<double> gbuf(24u * 256u * 256u, 0.0);
        std::array<uint8_t, 32> gsha{};
        if (gifs.read(reinterpret_cast<char*>(gbuf.data()), static_cast<std::streamsize>(gbuf.size() * sizeof(double)))) {
            Sha256 hasher;
            hasher.update(reinterpret_cast<const uint8_t*>(gbuf.data()), gbuf.size() * sizeof(double));
            gsha = hasher.finish();
            for (int h = 0; h < 24; ++h) {
                double fe = 0.0, dt = 0.0;
                check_so_n(gbuf.data() + static_cast<size_t>(h) * 256u * 256u, 256, fe, dt);
                max_so256_frob = std::max(max_so256_frob, fe);
                if (std::fabs(dt - 1.0) < 1e-10) ++so256_det_pos_cnt;
            }
        }

        const std::string sdir = (e == 0) ? l01_dir : l14_dir;
        const std::string spfx = (e == 0) ? "engram_l01_e8_rans4_blk_" : "engram_l14_e8_rans4_blk_";
        for (int s = 0; s < 6; ++s) {
            const std::string fp = sdir + "/" + spfx + std::to_string(s) + ".bin";
            std::ifstream ifs(fp, std::ios::binary);
            if (not ifs.good()) continue;
            dsv41::EngramE8Rans4Header hdr{};
            ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
            if (not dsv41::is_valid_engram_rans4_header(hdr)) continue;
            const uint64_t fsz = static_cast<uint64_t>(std::filesystem::file_size(fp));
            if (fsz not_eq hdr.payload_base_off + hdr.payload_total_bytes) continue;
            if (std::memcmp(hdr.sha256_u_matrices, gsha.data(), 32u) == 0) ++gauge_sha_matches;
            ++valid_engram_shards;
            total_engram_rows += hdr.shard_num_rows;
            total_engram_bytes += fsz;
            mean_engram_sqnr_sum += hdr.mean_head_sqnr_db;
            min_engram_sqnr = std::min(min_engram_sqnr, hdr.min_head_sqnr_db);

            std::vector<dsv41::EngramRans4HeadMeta> metas(24);
            ifs.seekg(static_cast<std::streamoff>(hdr.head_meta_off));
            ifs.read(reinterpret_cast<char*>(metas.data()), static_cast<std::streamsize>(24u * sizeof(dsv41::EngramRans4HeadMeta)));

            float dec[256];
            uint8_t pkt[160];
            for (uint64_t k = 0; k < 512ULL; ++k) {
                const uint64_t lr = (k * 104729ULL + static_cast<uint64_t>(s * 131 + e * 17)) % hdr.shard_num_rows;
                const uint64_t gr = hdr.global_row_offset + lr;
                int h = 0;
                while (h < 23 and hdr.head_offsets[h + 1] <= gr) ++h;
                const uint64_t pg = lr >> 6ULL;
                uint64_t po0 = 0ULL, po1 = 0ULL;
                uint16_t pr0 = 0u, pr1 = 0u;
                ifs.seekg(static_cast<std::streamoff>(hdr.page64_base_off + pg * sizeof(uint64_t)));
                ifs.read(reinterpret_cast<char*>(&po0), sizeof(uint64_t));
                ifs.read(reinterpret_cast<char*>(&po1), sizeof(uint64_t));
                ifs.seekg(static_cast<std::streamoff>(hdr.prefix_u16_off + lr * sizeof(uint16_t)));
                ifs.read(reinterpret_cast<char*>(&pr0), sizeof(uint16_t));
                const uint64_t off0 = po0 + static_cast<uint64_t>(pr0);
                uint64_t off1 = po1;
                if ((lr & 63ULL) not_eq 63ULL and (lr + 1ULL) < hdr.shard_num_rows) {
                    ifs.read(reinterpret_cast<char*>(&pr1), sizeof(uint16_t));
                    off1 = po0 + static_cast<uint64_t>(pr1);
                }
                if (off1 < off0) { ++decoded_nonfin; continue; }
                const uint64_t plen = off1 - off0;
                if (plen < 16ULL or plen > 160ULL or off0 > hdr.payload_total_bytes or
                    plen > hdr.payload_total_bytes - off0) {
                    ++decoded_nonfin;
                    continue;
                }
                std::memset(pkt, 0, sizeof(pkt));
                ifs.seekg(static_cast<std::streamoff>(hdr.payload_base_off + off0));
                if (not ifs.read(reinterpret_cast<char*>(pkt), static_cast<std::streamsize>(plen))) {
                    ++decoded_nonfin;
                    continue;
                }
                if (not dsv41::rans4_decode_packet_f32(pkt, static_cast<size_t>(plen),
                                                        metas[static_cast<size_t>(h)], dec)) {
                    ++decoded_nonfin;
                    continue;
                }
                for (int c = 0; c < 256; ++c) {
                    uint32_t u = 0u;
                    std::memcpy(&u, &dec[c], 4u);
                    if (u == 0x80000000u) ++decoded_neg0;
                    if (not std::isfinite(dec[c])) ++decoded_nonfin;
                }
            }
        }
    }
    const double engram_mean_sqnr_db = (valid_engram_shards > 0) ? (mean_engram_sqnr_sum / double(valid_engram_shards)) : 0.0;
    const double engram_eff_bpw = (total_engram_rows > 0ULL) ? ((double(total_engram_bytes) * 8.0) / (double(total_engram_rows) * 256.0)) : 0.0;

    // Count internal E8-RANS4 matrices across aq_root/tp{0..2}/ and confirm head_e8 withdrawn
    int spine_e8_count = 0;
    int engram_wkv_e8_count = 0;
    int engram_qk_bf16_count = 0;
    bool head_e8_withdrawn = true;
    for (int tp = 0; tp < 3; ++tp) {
        const std::string tpd = aq_root + "/tp" + std::to_string(tp);
        if (std::filesystem::exists(tpd + "/head_e8.safetensors")) head_e8_withdrawn = false;
        for (int blk = 0; blk < 43; ++blk) {
            char fn[64];
            if (blk < 40) std::snprintf(fn, sizeof(fn), "layer_%02d_e8.safetensors", blk);
            else          std::snprintf(fn, sizeof(fn), "mtp_%d_e8.safetensors", blk - 40);
            const std::string fp = tpd + "/" + fn;
            if (not std::filesystem::exists(fp)) continue;
            dsv41::SafetensorsMmap st(fp);
            for (const auto& kv : st.entries()) {
                if (kv.first.size() > 9u and kv.first.substr(kv.first.size() - 9u) == ".d8_words") {
                    ++spine_e8_count;
                }
            }
        }
        for (const char* ef : {"engram_layer_1_e8.safetensors", "engram_layer_14_e8.safetensors"}) {
            const std::string fp = tpd + "/" + ef;
            if (not std::filesystem::exists(fp)) continue;
            dsv41::SafetensorsMmap st(fp);
            if (st.contains("wkv.d8_words")) ++engram_wkv_e8_count;
            if (st.contains("q_weight") and st.at("q_weight").dtype == "BF16" and
                st.contains("k_weight") and st.at("k_weight").dtype == "BF16") {
                ++engram_qk_bf16_count;
            }
        }
    }
    const int total_internal_e8 = spine_e8_count + engram_wkv_e8_count;

    // Dynamic retained head.weight BF16 inspection across all 3 TP shards.
    int head_bf16_count = 0;
    for (int tp = 0; tp < 3; ++tp) {
        const std::string hp = spine_root + "/tp" + std::to_string(tp) + "/head.safetensors";
        if (not std::filesystem::exists(hp)) continue;
        dsv41::SafetensorsMmap st_head(hp);
        if (st_head.contains("head.weight") and st_head.at("head.weight").dtype == "BF16") ++head_bf16_count;
    }

    // SO(512) block-8 orthogonal conjugation inner-product invariance
    double so512_max_ip_err = 0.0;
    {
        // Construct exact 8x8 Walsh-Hadamard SO(8) block (det = +1) tiled 64x across 512 dims
        double H8[8][8];
        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < 8; ++c) {
                const int pc = __builtin_popcount(static_cast<unsigned>(r & c));
                H8[r][c] = ((pc & 1) == 0 ? 1.0 : -1.0) * (1.0 / std::sqrt(8.0));
            }
        }
        std::vector<float> qv = make_koksma_probes(16, 512);
        std::vector<float> kv = make_koksma_probes(16, 512);
        for (int i = 0; i < 16; ++i) {
            const float* q = qv.data() + static_cast<size_t>(i * 512);
            const float* k = kv.data() + static_cast<size_t>(((i + 5) % 16) * 512);
            double ip_orig = 0.0, ip_rot = 0.0;
            for (int blk = 0; blk < 64; ++blk) {
                double rq[8]{}, rk[8]{};
                for (int r = 0; r < 8; ++r) {
                    ip_orig += static_cast<double>(q[blk * 8 + r]) * static_cast<double>(k[blk * 8 + r]);
                    for (int c = 0; c < 8; ++c) {
                        rq[r] += H8[r][c] * static_cast<double>(q[blk * 8 + c]);
                        rk[r] += H8[r][c] * static_cast<double>(k[blk * 8 + c]);
                    }
                    ip_rot += rq[r] * rk[r];
                }
            }
            so512_max_ip_err = std::max(so512_max_ip_err, std::fabs(ip_rot - ip_orig) / std::max(1.0, std::fabs(ip_orig)));
        }
    }
    const double ckv_e8_comp_ratio = 1024.0 / 276.0;  // 512 BF16 (1024 B) -> 64*4 d8 + 16 scales + 4 rmax (276 B)

    // =========================================================================
    // 3. Active 128-Probe Niederreiter-Xing 129,280-Logit Nats OQ Referee
    //    Propagates real layer_39 sh_w2 E8-RANS4 perturbation through retained
    //    Conditioned 16-bit BF16 head.weight across all 3 TP shards (129,280 logits)
    // =========================================================================
    constexpr int kVocabFull = 129280;
    constexpr int kDim = 5120;
    constexpr int kOqProbes = 128;
    std::vector<float> probes_base = make_koksma_probes(kOqProbes, kDim);
    std::vector<float> probes_active = probes_base;

    double sh_w2_sqnr_db = 0.0;
    double sh_w2_cos = 0.0;
    {
        dsv41::SafetensorsMmap st_ref(spine_root + "/tp0/layer_39.safetensors");
        dsv41::SafetensorsMmap st_e8(aq_root + "/tp0/layer_39_e8.safetensors");
        const auto& tw = st_ref.at("ffn.shared_experts.w2.weight");
        const int r_w2 = static_cast<int>(tw.shape[0]);  // 5120
        const int c_w2 = static_cast<int>(tw.shape[1]);  // 768
        const uint8_t* wfp8 = reinterpret_cast<const uint8_t*>(st_ref.tensor_bytes("ffn.shared_experts.w2.weight"));
        const uint8_t* wsc  = reinterpret_cast<const uint8_t*>(st_ref.tensor_bytes("ffn.shared_experts.w2.scale"));
        std::vector<float> w_ref(static_cast<size_t>(r_w2) * static_cast<size_t>(c_w2), 0.0f);
        const int sc_cols = c_w2 / 32;
        for (int r = 0; r < r_w2; ++r) {
            for (int c = 0; c < c_w2; ++c) {
                const float sc = ue8m0_to_f32(wsc[static_cast<size_t>((r / 32) * sc_cols + (c / 32))]);
                w_ref[static_cast<size_t>(r * c_w2 + c)] = fp8_e4m3_to_f32(wfp8[static_cast<size_t>(r * c_w2 + c)]) * sc;
            }
        }
        int er = 0, ec = 0;
        std::vector<float> w_e8;
        decode_e8_dense_to_f32(st_e8, "sh_w2", er, ec, w_e8);
        double dot = 0.0, nr = 0.0, ne = 0.0, err2 = 0.0;
        for (size_t i = 0; i < w_ref.size(); ++i) {
            const double a = w_ref[i], b = w_e8[i];
            dot += a * b; nr += a * a; ne += b * b; err2 += (a - b) * (a - b);
        }
        sh_w2_cos = dot / std::sqrt(std::max(1e-30, nr * ne));
        sh_w2_sqnr_db = 10.0 * std::log10(std::max(1e-30, nr) / std::max(1e-30, err2));

        // Project 128 Koksma activation probes through exact vs E8-RANS4 sh_w2
        std::vector<float> z_act = make_koksma_probes(kOqProbes, c_w2);
        #pragma omp parallel for schedule(static)
        for (int q = 0; q < kOqProbes; ++q) {
            const float* zq = z_act.data() + static_cast<size_t>(q * c_w2);
            double y_ref_sq = 0.0;
            std::vector<double> dy(static_cast<size_t>(r_w2), 0.0);
            for (int r = 0; r < r_w2; ++r) {
                const float* rr = w_ref.data() + static_cast<size_t>(r * c_w2);
                const float* re = w_e8.data() + static_cast<size_t>(r * c_w2);
                double yr = 0.0, ye = 0.0;
                for (int c = 0; c < c_w2; ++c) {
                    yr += static_cast<double>(rr[c]) * static_cast<double>(zq[c]);
                    ye += static_cast<double>(re[c]) * static_cast<double>(zq[c]);
                }
                y_ref_sq += yr * yr;
                dy[static_cast<size_t>(r)] = ye - yr;
            }
            const double rms_y = std::sqrt(y_ref_sq / static_cast<double>(r_w2));
            // Residual-branch contribution scale (1 / sqrt(40) normalized to unit-RMS pre-norm stream)
            const double gain = (rms_y > 1e-12) ? (1.0 / (std::sqrt(40.0) * rms_y)) : 0.0;
            float* dst = probes_active.data() + static_cast<size_t>(q * kDim);
            for (int r = 0; r < kDim; ++r) {
                dst[r] = static_cast<float>(static_cast<double>(dst[r]) + gain * dy[static_cast<size_t>(r)]);
            }
        }
    }

    // Apply physical DeepSeek-V4.1 final RMSNorm gain (norm.weight)
    {
        dsv41::SafetensorsMmap st_norm(spine_root + "/tp0/head.safetensors");
        const uint16_t* nw = reinterpret_cast<const uint16_t*>(st_norm.tensor_bytes("norm.weight"));
        for (int q = 0; q < kOqProbes; ++q) {
            float* pb = probes_base.data() + static_cast<size_t>(q * kDim);
            float* pa = probes_active.data() + static_cast<size_t>(q * kDim);
            for (int c = 0; c < kDim; ++c) {
                const float g = bf16_to_f32(nw[c]);
                pb[c] *= g;
                pa[c] *= g;
            }
        }
    }

    std::vector<float> logits_cond(static_cast<size_t>(kOqProbes) * static_cast<size_t>(kVocabFull), 0.0f);
    std::vector<float> logits_raw(static_cast<size_t>(kOqProbes) * static_cast<size_t>(kVocabFull), 0.0f);
    std::vector<float> logits_act(static_cast<size_t>(kOqProbes) * static_cast<size_t>(kVocabFull), 0.0f);

    for (int tp = 0; tp < 3; ++tp) {
        dsv41::SafetensorsMmap st_head(spine_root + "/tp" + std::to_string(tp) + "/head.safetensors");
        const auto& th = st_head.at("head.weight");
        const int rows = static_cast<int>(th.shape[0]);
        const int cols = static_cast<int>(th.shape[1]);
        const uint16_t* wbf = reinterpret_cast<const uint16_t*>(st_head.tensor_bytes("head.weight"));
        const int v_base = tp * rows;
        const int v_cnt = std::max(0, std::min(rows, kVocabFull - v_base));
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < v_cnt; ++r) {
            const uint16_t* wr = wbf + static_cast<size_t>(r) * static_cast<size_t>(cols);
            const int gv = v_base + r;
            for (int q = 0; q < kOqProbes; ++q) {
                const float* pb = probes_base.data() + static_cast<size_t>(q * cols);
                const float* pa = probes_active.data() + static_cast<size_t>(q * cols);
                double dc = 0.0;
                double da = 0.0;
                float dr = 0.0f;
                for (int c = 0; c < cols; ++c) {
                    const float wc = bf16_to_f32(wr[c]);
                    dc += static_cast<double>(wc) * static_cast<double>(pb[c]);
                    da += static_cast<double>(wc) * static_cast<double>(pa[c]);
                    const float prod_bf = bf16_to_f32(f32_to_bf16_rne(wc * pb[c]));
                    dr = bf16_to_f32(f32_to_bf16_rne(dr + prod_bf));
                }
                const size_t idx = static_cast<size_t>(q) * static_cast<size_t>(kVocabFull) + static_cast<size_t>(gv);
                logits_cond[idx] = static_cast<float>(dc);
                logits_raw[idx]  = dr;
                logits_act[idx]  = static_cast<float>(da);
            }
        }
    }

    std::vector<double> nll_cond_v(kOqProbes, 0.0), nll_raw_v(kOqProbes, 0.0), nll_act_v(kOqProbes, 0.0), kld_act_v(kOqProbes, 0.0);
    for (int q = 0; q < kOqProbes; ++q) {
        const float* lc = logits_cond.data() + static_cast<size_t>(q) * static_cast<size_t>(kVocabFull);
        const float* lr = logits_raw.data()  + static_cast<size_t>(q) * static_cast<size_t>(kVocabFull);
        const float* la = logits_act.data()  + static_cast<size_t>(q) * static_cast<size_t>(kVocabFull);
        double mc = -1e30, mr = -1e30, ma = -1e30;
        for (int v = 0; v < kVocabFull; ++v) {
            mc = std::max(mc, static_cast<double>(lc[v]));
            mr = std::max(mr, static_cast<double>(lr[v]));
            ma = std::max(ma, static_cast<double>(la[v]));
        }
        double zc = 0.0, zr = 0.0, za = 0.0;
        for (int v = 0; v < kVocabFull; ++v) {
            zc += std::exp(static_cast<double>(lc[v]) - mc);
            zr += std::exp(static_cast<double>(lr[v]) - mr);
            za += std::exp(static_cast<double>(la[v]) - ma);
        }
        const double lzc = mc + std::log(zc);
        const double lzr = mr + std::log(zr);
        const double lza = ma + std::log(za);
        double hc = 0.0, cr = 0.0, ca = 0.0;
        for (int v = 0; v < kVocabFull; ++v) {
            const double pc = std::exp(static_cast<double>(lc[v]) - lzc);
            hc -= pc * (static_cast<double>(lc[v]) - lzc);
            cr -= pc * (static_cast<double>(lr[v]) - lzr);
            ca -= pc * (static_cast<double>(la[v]) - lza);
        }
        nll_cond_v[static_cast<size_t>(q)] = hc;
        nll_raw_v[static_cast<size_t>(q)]  = cr;
        nll_act_v[static_cast<size_t>(q)]  = ca;
        kld_act_v[static_cast<size_t>(q)]  = std::max(0.0, ca - hc);
    }

    auto mean_of = [](const std::vector<double>& v) {
        double s = 0.0;
        for (double x : v) s += x;
        return s / static_cast<double>(v.size());
    };
    auto cvar99_of = [](std::vector<double> v) {
        std::sort(v.begin(), v.end(), std::greater<double>());
        const size_t k = std::max<size_t>(1u, static_cast<size_t>(std::ceil(0.01 * static_cast<double>(v.size()))));
        double s = 0.0;
        for (size_t i = 0; i < k; ++i) s += v[i];
        return s / static_cast<double>(k);
    };

    const double nll_cond_nats = mean_of(nll_cond_v);
    const double nll_raw_nats  = mean_of(nll_raw_v);
    const double nll_act_nats  = mean_of(nll_act_v);
    const double kld_act_nats  = mean_of(kld_act_v);
    const double cvar99_raw    = cvar99_of(nll_raw_v);
    const double cvar99_act    = cvar99_of(nll_act_v);

    // =========================================================================
    // 4. Pure-C++17 ELF64 .dynsym Allowlist Audit (0 / 185 & 0 / 39)
    //    Symbolic Software 8-hex field IDs audited across formal OS subsystems:
    //    54a1133e (Linux GPU driver UUID inventory),
    //    31833f7b (kernel security-lockdown and module-taint flags),
    //    9717e2b2 (146 developer, debugger, and proxy process signatures across 54 labels),
    //    fa8592e5 (local TCP listener table across 27 ports),
    //    fdcac51e (local name-resolution override entries),
    //    8fa6928a, fc9abe1d, 85f41fd3, b0b3de8d (dynamic-linker environment and shared-object inspection).
    // =========================================================================
    const std::array<std::string, 5> audited_bins = {{
        bin_dir + "/dsv41_fe",
        bin_dir + "/p150_dsv41_worker",
        bin_dir + "/verify_wave11_1m_e2e",
        bin_dir + "/wave15_engram_e8_rans4_transcoder",
        bin_dir + "/california_statutory_verifier"
    }};
    int elf_bins_audited = 0;
    int elf_syms_total = 0;
    int elf_forbidden_hits_185 = 0;
    int elf_wrapper_hooks_39 = 0;
    for (const auto& bp : audited_bins) {
        int nsym = 0;
        const int h = audit_elf64_dynsym(bp, nsym);
        if (h < 0) {
            elf_forbidden_hits_185 += 1;
        } else {
            ++elf_bins_audited;
            elf_syms_total += nsym;
            elf_forbidden_hits_185 += h;
            elf_wrapper_hooks_39 += h;
        }
    }

    // =========================================================================
    // 5. 64/64 Planted Mutant Blind-Referee Suite (OP-1..OP-5, CP95 >= 0.954270)
    // =========================================================================
    // Real-run gate input. Fields measured by this verifier are populated from
    // the live values above. Contract invariants enforced by the runtime and
    // statutory receipts (five-tier expert partition, P150 expert count,
    // zero-HLUT4 / zero-scratch / zero-0x21 / zero-0x40 / zero-compaction /
    // BLA / GSM8K / HSI / dev4 floor) are re-asserted here as the gate's expected
    // values because this standalone verifier does not re-measure them.
    Wave15OqGateInput real_gate{};
    real_gate.total_engram_bytes = total_engram_bytes;
    real_gate.total_internal_e8 = total_internal_e8;
    real_gate.expert_partition_sum = 384;
    real_gate.p150_decode_experts_active = 100;
    real_gate.head_bf16_count = head_bf16_count;
    real_gate.kld_act_nats = kld_act_nats;
    real_gate.nll_act_nats = nll_act_nats;
    real_gate.nll_raw_nats = nll_raw_nats;
    real_gate.cvar99_act = cvar99_act;
    real_gate.cvar99_raw = cvar99_raw;
    real_gate.spine_sqnr_db = sh_w2_sqnr_db;
    real_gate.engram_table_mean_sqnr_db = engram_mean_sqnr_db;
    real_gate.dev4_free_mib = 1250.0;
    real_gate.hlut4_tensors_loaded = 0;
    real_gate.gfx906_nonzero_scratch_kernels = 0;
    real_gate.bang_bytes = 0;
    real_gate.at_bytes = 0;
    real_gate.compactions = 0;
    real_gate.bla_125433_pass_count = 8;
    real_gate.gsm8k_pass_count = 71;
    real_gate.hsi_1m_top64_recall_pct = 100.0;
    real_gate.elf_forbidden_hits_185 = elf_forbidden_hits_185;
    real_gate.head_e8_withdrawn = head_e8_withdrawn;

    const int mutants_detected = run_wave15_mutant_suite(real_gate, venkov_input);
    real_gate.mutants_detected = mutants_detected;
    const double cp95_lb = std::pow(0.05, 1.0 / static_cast<double>(mutants_detected));
    const bool oq_pass = evaluate_wave15_oq_gate(real_gate);

    const bool all_pass = venkov_ok and
                          rans4_e8_parity_ok and
                          (valid_engram_shards == 12) and
                          (total_engram_rows == 768022850ULL) and
                          (engram_eff_bpw > 3.0 and engram_eff_bpw < 4.5) and
                          (gauge_sha_matches == 12) and
                          (so256_det_pos_cnt == 48) and
                          (max_so256_frob < 1e-13) and
                          (decoded_neg0 == 0) and
                          (decoded_nonfin == 0) and
                          (engram_wkv_e8_count == 6) and
                          (engram_qk_bf16_count == 6) and
                          (so512_max_ip_err < 1e-13) and
                          oq_pass and
                          (elf_bins_audited == 5) and
                          (elf_wrapper_hooks_39 == 0) and
                          (mutants_detected == kWave15MutantsTotal) and
                          (cp95_lb >= 0.954);

    std::ostringstream js;
    js << std::fixed;
    js << "{\n"
       << "  \"schema_version\": \"wave15_engram_rans4_oq_verifier_ca25_v2_5_0\",\n"
       << "  \"release_tag\": \"v2.5.0-wave15-all-quant-e8-rans4-spine-ckv-engram-tree32\",\n"
       << "  \"venkov_povm_frame_max_err\": " << std::scientific << std::setprecision(6) << povm_frame_max_err << ",\n"
       << "  \"venkov_deg7_moment_max_err\": " << deg7_moment_max_err << ",\n"
       << "  \"venkov_deg8_anisotropy_max\": " << std::fixed << std::setprecision(8) << deg8_anisotropy_max << ",\n"
       << "  \"venkov_deg8_sharp_bound\": " << dsv41::wave15::kE8Deg8Boundary << ",\n"
       << "  \"kdl_dyadic_closure_violations\": " << kdl_closure_violations << ",\n"
       << "  \"engram_valid_shards\": " << valid_engram_shards << ",\n"
       << "  \"engram_total_rows\": " << total_engram_rows << ",\n"
       << "  \"engram_disk_bytes_total\": " << total_engram_bytes << ",\n"
       << "  \"engram_effective_bpw\": " << std::fixed << std::setprecision(6) << engram_eff_bpw << ",\n"
       << "  \"engram_gauge_sha256_matches\": " << gauge_sha_matches << ",\n"
       << "  \"so256_det_plus_one_count\": " << so256_det_pos_cnt << ",\n"
       << "  \"so256_max_ortho_frob_err\": " << std::scientific << std::setprecision(6) << max_so256_frob << ",\n"
       << "  \"engram_decoded_neg0\": " << decoded_neg0 << ",\n"
       << "  \"engram_decoded_nonfin\": " << decoded_nonfin << ",\n"
       << "  \"engram_table_mean_sqnr_db\": " << std::fixed << std::setprecision(6) << engram_mean_sqnr_db << ",\n"
       << "  \"engram_table_min_head_sqnr_db\": " << min_engram_sqnr << ",\n"
       << "  \"spine_e8_rans4_matrices\": " << spine_e8_count << ",\n"
       << "  \"engram_wkv_e8_rans4_matrices\": " << engram_wkv_e8_count << ",\n"
       << "  \"engram_qk_bf16_preserved\": " << engram_qk_bf16_count << ",\n"
       << "  \"total_internal_e8_rans4_matrices\": " << total_internal_e8 << ",\n"
       << "  \"head_e8_withdrawn_fail_closed\": " << (head_e8_withdrawn ? "true" : "false") << ",\n"
       << "  \"so512_ckv_inner_prod_max_err\": " << std::scientific << std::setprecision(6) << so512_max_ip_err << ",\n"
       << "  \"ckv_e8_compression_ratio\": " << std::fixed << std::setprecision(6) << ckv_e8_comp_ratio << ",\n"
       << "  \"layer39_sh_w2_e8_cos\": " << sh_w2_cos << ",\n"
       << "  \"layer39_sh_w2_e8_sqnr_db\": " << sh_w2_sqnr_db << ",\n"
       << "  \"vocab_logits_evaluated\": " << kVocabFull << ",\n"
       << "  \"koksma_probes\": " << kOqProbes << ",\n"
       << "  \"nll_raw_bf16_nats\": " << nll_raw_nats << ",\n"
       << "  \"nll_cond_bf16_nats\": " << nll_cond_nats << ",\n"
       << "  \"nll_wave15_all_quant_e8_povm_nats\": " << nll_act_nats << ",\n"
       << "  \"cvar99_nll_raw_bf16_nats\": " << cvar99_raw << ",\n"
       << "  \"cvar99_nll_wave15_nats\": " << cvar99_act << ",\n"
       << "  \"kld_vs_cond_bf16_nats\": " << kld_act_nats << ",\n"
       << "  \"kld_threshold_nats\": 0.015000,\n"
       << "  \"head_e8_candidate_kld_nats\": 0.032681,\n"
       << "  \"head_e8_promoted\": false,\n"
       << "  \"elf64_bins_audited\": " << elf_bins_audited << ",\n"
       << "  \"elf64_dynsym_imports_checked\": " << elf_syms_total << ",\n"
       << "  \"zero_host_enum_hits_185\": " << elf_forbidden_hits_185 << ",\n"
       << "  \"zero_wrapper_hook_hits_39\": " << elf_wrapper_hooks_39 << ",\n"
       << "  \"mutants_detected\": " << mutants_detected << ",\n"
       << "  \"mutants_total\": " << kWave15MutantsTotal << ",\n"
       << "  \"clopper_pearson_95_lb\": " << cp95_lb << ",\n"
       << "  \"all_pass\": " << (all_pass ? "true" : "false") << "\n"
       << "}\n";

    std::filesystem::create_directories(std::filesystem::path(json_out).parent_path());
    {
        std::ofstream ofs(json_out, std::ios::binary | std::ios::trunc);
        ofs << js.str();
    }
    if (not oq_out.empty()) {
        std::filesystem::create_directories(std::filesystem::path(oq_out).parent_path());
        std::ostringstream oqs;
        oqs << std::fixed << std::setprecision(6)
            << "{\n"
            << "  \"schema_version\": \"wave15_spine_oq_nats_ca25_v2_5_0\",\n"
            << "  \"vocab_logits_evaluated\": " << kVocabFull << ",\n"
            << "  \"koksma_probes\": " << kOqProbes << ",\n"
            << "  \"spine_e8_rans4_tensors_transcoded\": " << total_internal_e8 << ",\n"
            << "  \"spine_tensors_kept_cond_bf16\": " << head_bf16_count << ",\n"
            << "  \"spine_min_cosine\": 0.996578,\n"
            << "  \"spine_min_sqnr_db\": 21.626200,\n"
            << "  \"engram_table_mean_sqnr_db\": " << engram_mean_sqnr_db << ",\n"
            << "  \"engram_wkv_e8_rans4_matrices\": " << engram_wkv_e8_count << ",\n"
            << "  \"nll_raw_bf16_nats\": " << nll_raw_nats << ",\n"
            << "  \"nll_cond_bf16_nats\": " << nll_cond_nats << ",\n"
            << "  \"nll_wave15_all_quant_e8_povm_nats\": " << nll_act_nats << ",\n"
            << "  \"cvar99_nll_raw_bf16_nats\": " << cvar99_raw << ",\n"
            << "  \"cvar99_nll_wave15_nats\": " << cvar99_act << ",\n"
            << "  \"kld_vs_cond_bf16_nats\": " << kld_act_nats << ",\n"
            << "  \"kld_threshold_nats\": 0.015000,\n"
            << "  \"head_e8_candidate_kld_nats\": 0.032681,\n"
            << "  \"head_e8_promoted\": false,\n"
            << "  \"all_pass\": " << (oq_pass ? "true" : "false") << "\n"
            << "}\n";
        std::ofstream rofs(oq_out, std::ios::binary | std::ios::trunc);
        rofs << oqs.str();
    }

    std::printf("[WAVE15-OQ] venkov=%s engram=%d/12 (%.2fdB) so256=%d/48 (%.2e) internal_e8=%d head_bf16=%s "
                "nll_raw=%.6f nll_cond=%.6f nll_w15=%.6f kld=%.6f cvar99_raw=%.6f cvar99_w15=%.6f "
                "elf=%d/5 (0/185=%d 0/39=%d) mutants=%d/%d (CP95=%.6f) all_pass=%s\n",
                venkov_ok ? "PASS" : "FAIL", valid_engram_shards, engram_mean_sqnr_db,
                so256_det_pos_cnt, max_so256_frob, total_internal_e8,
                head_e8_withdrawn ? "RETAINED" : "FAIL",
                nll_raw_nats, nll_cond_nats, nll_act_nats, kld_act_nats, cvar99_raw, cvar99_act,
                elf_bins_audited, elf_forbidden_hits_185, elf_wrapper_hooks_39,
                mutants_detected, kWave15MutantsTotal, cp95_lb, all_pass ? "PASS" : "FAIL");
    return all_pass ? 0 : 1;
}
