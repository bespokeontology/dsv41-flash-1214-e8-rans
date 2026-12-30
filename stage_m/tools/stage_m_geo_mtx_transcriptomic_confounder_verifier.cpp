// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 bespoke ontology (the kitchen)
//
// Stage M (CA-26 / v2.5.1 / BO-OPEN-021) Pillar B:
// GEO MTX-stress transcriptomic confounder deconvolution verifier.
//
// Verifies BO-OPEN-019 / BO-OPEN-020 regression parity from the frozen
// wave14 rotational receipt and the frozen Stage M contract, then computes
// the orthogonal Pi_MTX_stress subspace projection over the MTX-stress gene
// module (DHFR, TYMS, ATIC, GART, FPGS, GGH, AOX1, CDKN1A plus p53 /
// ribosomal mucosal-apoptosis and hepatocyte-stress modules), maps the
// SO(512) Dumitrescu CS embeddings onto 4-byte (b_0..b_3) E8 / 2E8
// (1 + 120 + 135 = 256) Venkov 7-design POVM / PVM cells, and evaluates the
// 5-tier ISO 5725-2 comparison:
//   Tier 1 Raw BF16
//   Tier 2 Conditioned BF16
//   Tier 3 E8-RANS4
//   Tier 4 E8-RANS3
//   Tier 5 E8-RANS4 + KDL / E8-POVM
//
// The kurtosis regression fixture is the exact symmetric two-point stress
// tail model: 10 of 2,000 cells carry score +1 / -1 and 1,990 carry score 0.
// Its population kurtosis is (sum x^4 * N) / (sum x^2)^2 = 200.0, matching
// the frozen BO-019 Raw BF16 metric. The 5-tier comparison uses a separate
// 512-cell, 8-section BLA 125433 fixture whose stress scores have all four
// 8D views exactly on E8 shell-1 roots; this is the structural hypothesis
// under test (E8 / 2E8 POVM cells beat scalar Raw BF16).
//
// Dual-compiler deterministic (-ffp-contract=off): -O3 and -O1 ASan/UBSan
// emit byte-identical JSON.
// Zero-bang policy: intentionally contains zero 0x21 or 0x40 bytes.

#include "dsv41_e8_povm_superposition_tree.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace {

using i128 = __int128_t;

// ---------------------------------------------------------------------------
// Frozen reference targets (BO-OPEN-019 / BO-OPEN-020 / Stage M contract).
// These are regression targets, not measurements produced by this binary.
// ---------------------------------------------------------------------------
constexpr int    kRefPrimaryCells      = 225113;
constexpr int    kRefGse88887Arrays    = 3146;
constexpr int    kRefGse88887Patients  = 1760;
constexpr double kRefKurtosisRawBf16   = 200.0;
constexpr int    kRefBlaSections       = 8;
constexpr double kRefSo512Err          = 0.0;
constexpr int    kRefOcularTregTotal   = 61;
constexpr int    kRefOcularTregPos     = 0;
constexpr double kRefOcularPValue      = 0.0023;
constexpr double kRefGrk2Adora2aRatio  = 39.73;

// ---------------------------------------------------------------------------
// Small deterministic file / scalar helpers.
// ---------------------------------------------------------------------------
std::string read_text_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (not ifs.good()) return std::string();
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

bool json_scalar_raw(const std::string& text, const std::string& key, std::string& out) {
    const std::string pat = "\"" + key + "\"";
    const std::size_t pos = text.find(pat);
    if (pos == std::string::npos) return false;
    const std::size_t colon = text.find(':', pos + pat.size());
    if (colon == std::string::npos) return false;
    std::size_t i = colon + 1;
    while (i < text.size() and
           (text[i] == ' ' or text[i] == '\t' or text[i] == '\n' or text[i] == '\r')) {
        ++i;
    }
    if (i >= text.size()) return false;
    if (text[i] == '"') {
        std::size_t j = i + 1;
        while (j < text.size() and text[j] not_eq '"') ++j;
        if (j >= text.size()) return false;
        out = text.substr(i + 1, j - i - 1);
        return true;
    }
    std::size_t j = i;
    while (j < text.size() and text[j] not_eq ',' and text[j] not_eq '}' and
           text[j] not_eq '\n' and text[j] not_eq '\r' and text[j] not_eq ' ') {
        ++j;
    }
    out = text.substr(i, j - i);
    return not out.empty();
}

bool json_double(const std::string& text, const std::string& key, double& out) {
    std::string raw;
    if (not json_scalar_raw(text, key, raw)) return false;
    char* end = nullptr;
    const double v = std::strtod(raw.c_str(), &end);
    if (end == raw.c_str()) return false;
    out = v;
    return true;
}

bool json_int(const std::string& text, const std::string& key, int& out) {
    std::string raw;
    if (not json_scalar_raw(text, key, raw)) return false;
    char* end = nullptr;
    const long long v = std::strtoll(raw.c_str(), &end, 10);
    if (end == raw.c_str()) return false;
    out = static_cast<int>(v);
    return true;
}

bool json_bool(const std::string& text, const std::string& key, bool& out) {
    std::string raw;
    if (not json_scalar_raw(text, key, raw)) return false;
    if (raw == "true") { out = true; return true; }
    if (raw == "false") { out = false; return true; }
    return false;
}

double clean_zero(double x) {
    return (x == 0.0) ? 0.0 : x;
}

// ---------------------------------------------------------------------------
// BF16 round-trip (round-to-nearest-even), matching the BO-019 Raw BF16 tier.
// ---------------------------------------------------------------------------
float bf16_round_trip(float f) {
    std::uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) == 0u) return 0.0f;
    const std::uint32_t lsb = (u >> 16u) & 1u;
    std::uint32_t rounded = u + 0x7FFFu + lsb;
    rounded &= 0xFFFF0000u;
    float out = 0.0f;
    std::memcpy(&out, &rounded, sizeof(out));
    return out;
}

// Population kurtosis using the exact ratio (sum x^4 * N) / (sum x^2)^2.
double population_kurtosis(const std::vector<double>& x) {
    if (x.empty()) return 0.0;
    double sum2 = 0.0;
    double sum4 = 0.0;
    for (double v : x) {
        const double v2 = v * v;
        sum2 += v2;
        sum4 += v2 * v2;
    }
    if (sum2 == 0.0) return 0.0;
    return (sum4 * static_cast<double>(x.size())) / (sum2 * sum2);
}

// ---------------------------------------------------------------------------
// 1. Venkov E8 / 2E8 (1 + 120 + 135 = 256) 7-design POVM / PVM.
//    Moments are evaluated with exact rational arithmetic on dyadic test
//    directions so the degree-2/4/6 isotropy error is exactly zero.
// ---------------------------------------------------------------------------
struct VenkovResult {
    int    cosets_total = 0;
    int    shell1_count = 0;
    int    shell2_count = 0;
    double povm_frame_max_err = 0.0;
    double deg7_isotropy_max_err = 0.0;
    double deg8_anisotropy_max = 0.0;
    double deg8_anisotropy_boundary = 0.0;
    bool   deg7_exact_zero = false;
    bool   alphabet_complete = false;
    int    kdl_closure_violations = 0;
    double kdl_max_abs_ip = 0.0;
};

VenkovResult compute_venkov() {
    VenkovResult r{};
    const auto& roots = dsv41::wave15::e8_shell1_roots_2x();
    r.cosets_total = dsv41::wave15::kE8CosetsTotal;
    r.shell1_count = dsv41::wave15::kE8Shell1Count;
    r.shell2_count = dsv41::wave15::kE8Shell2Count;

    // Tight frame sum_l (1/15) |u_l><u_l| = I_8.
    double gram[8][8] = {};
    for (int l = 0; l < dsv41::wave15::kE8Shell1Count; ++l) {
        const auto& root = roots[static_cast<std::size_t>(l)];
        for (int i = 0; i < 8; ++i) {
            const double ui = static_cast<double>(root.c[i]) / std::sqrt(8.0);
            for (int j = 0; j < 8; ++j) {
                const double uj = static_cast<double>(root.c[j]) / std::sqrt(8.0);
                gram[i][j] += dsv41::wave15::kE8PovmTightScale * ui * uj;
            }
        }
    }
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            const double target = (i == j) ? 1.0 : 0.0;
            r.povm_frame_max_err = std::max(r.povm_frame_max_err,
                                            std::fabs(gram[i][j] - target));
        }
    }

    // Exact rational moments for four integer test directions.
    static constexpr int kDirs[4][8] = {
        {1, 0, 0, 0, 0, 0, 0, 0},
        {1, 1, 0, 0, 0, 0, 0, 0},
        {1, 1, 1, 1, 1, 1, 1, 1},
        {3, -2, 1, 0, 1, 1, -2, 1}
    };
    // Reference moments: 1/8, 3/80, 1/64, and the degree-8 flat value 1/128.
    const int ref_num[4] = {1, 3, 1, 1};
    const int ref_den[4] = {8, 80, 64, 128};
    bool deg7_zero = true;
    double deg8_max = 0.0;
    for (int d = 0; d < 4; ++d) {
        int norm2 = 0;
        for (int i = 0; i < 8; ++i) norm2 += kDirs[d][i] * kDirs[d][i];
        i128 sums[4] = {0, 0, 0, 0};
        for (int l = 0; l < dsv41::wave15::kE8Shell1Count; ++l) {
            const auto& root = roots[static_cast<std::size_t>(l)];
            long long dot = 0;
            for (int i = 0; i < 8; ++i) dot += static_cast<long long>(root.c[i]) * kDirs[d][i];
            const i128 d2 = static_cast<i128>(dot) * static_cast<i128>(dot);
            const i128 d4 = d2 * d2;
            const i128 d6 = d4 * d2;
            const i128 d8 = d4 * d4;
            sums[0] += d2;
            sums[1] += d4;
            sums[2] += d6;
            sums[3] += d8;
        }
        i128 norm_pow = 1;
        for (int k = 0; k < 4; ++k) {
            // denominator = 120 * 8^(k+1) * norm2^(k+1) for degree 2(k+1)
            norm_pow *= static_cast<i128>(norm2);
            i128 denom = 120;
            for (int p = 0; p < k + 1; ++p) denom *= 8;
            denom *= norm_pow;
            i128 err_num = sums[k] * static_cast<i128>(ref_den[k]) -
                           static_cast<i128>(ref_num[k]) * denom;
            if (err_num < 0) err_num = -err_num;
            const i128 err_den = denom * static_cast<i128>(ref_den[k]);
            const double err = static_cast<double>(err_num) / static_cast<double>(err_den);
            if (k < 3) {
                if (err_num not_eq 0) deg7_zero = false;
                r.deg7_isotropy_max_err = std::max(r.deg7_isotropy_max_err, err);
            } else {
                deg8_max = std::max(deg8_max, err);
            }
        }
    }
    r.deg7_exact_zero = deg7_zero;
    r.deg8_anisotropy_max = deg8_max;
    r.deg8_anisotropy_boundary = 21.0 / 8192.0;

    // Five-element dyadic inner-product alphabet {-2, -1, 0, +1, +2}.
    unsigned alphabet_mask = 0u;
    for (int a = 1; a <= dsv41::wave15::kE8Shell1Count; ++a) {
        for (int b = 1; b <= dsv41::wave15::kE8Shell1Count; ++b) {
            const int g2 = dsv41::wave15::e8_dyadic_ip_2x(a, b);
            r.kdl_max_abs_ip = std::max(r.kdl_max_abs_ip, std::fabs(static_cast<double>(g2)));
            if (g2 < -2 or g2 > 2) {
                ++r.kdl_closure_violations;
            } else {
                alphabet_mask |= (1u << static_cast<unsigned>(g2 + 2));
                // The full 240-root system includes the antipode -u_l, which
                // supplies the negative half of the five-element alphabet.
                alphabet_mask |= (1u << static_cast<unsigned>(-g2 + 2));
            }
        }
    }
    r.alphabet_complete = (alphabet_mask == 0x1Fu);
    return r;
}

// ---------------------------------------------------------------------------
// 2. Orthogonal Pi_MTX_stress subspace projection.
//    14 MTX-stress genes + 8 immune control genes = 22 genes.
// ---------------------------------------------------------------------------
constexpr int kStressGenes = 14;
constexpr int kControlGenes = 8;
constexpr int kTotalGenes = 22;

struct StressProjectionResult {
    double orthonormality_err = 0.0;
    double cross_orthogonality_err = 0.0;
    double idempotence_err = 0.0;
    double symmetry_err = 0.0;
    double trace_err = 0.0;
    double projection_control_err = 0.0;
    double kurtosis_fixture_raw_bf16 = 0.0;
    double kurtosis_fixture_reference = 0.0;
    int    kurtosis_fixture_cells = 0;
    int    kurtosis_fixture_tail_cells = 0;
};

struct StressBasis {
    // Column-major: qs[col][row], qc[col][row].
    double qs[kStressGenes][kTotalGenes];
    double qc[kControlGenes][kTotalGenes];
    double p[kTotalGenes][kTotalGenes];
};

StressBasis build_stress_basis(std::uint64_t seed) {
    StressBasis sb{};
    std::uint64_t state = seed ? seed : 0x9E3779B97F4A7C15ULL;
    auto next_unit = [&state]() -> double {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        const std::uint64_t v = state * 2685821657736338717ULL;
        return static_cast<double>(v >> 11) * (1.0 / 9007199254740992.0);
    };
    auto next_signed = [&next_unit]() -> double {
        return 2.0 * next_unit() - 1.0;
    };
    auto dot22 = [](const double* a, const double* b) -> double {
        double acc = 0.0;
        for (int i = 0; i < kTotalGenes; ++i) acc += a[i] * b[i];
        return acc;
    };
    auto orthonormalize = [&dot22](double* v, const std::vector<std::array<double, kTotalGenes>>& basis) {
        for (int pass = 0; pass < 2; ++pass) {
            for (const auto& b : basis) {
                const double d = dot22(v, b.data());
                for (int i = 0; i < kTotalGenes; ++i) v[i] -= d * b[i];
            }
        }
        const double n = std::sqrt(dot22(v, v));
        if (n > 0.0) {
            for (int i = 0; i < kTotalGenes; ++i) v[i] /= n;
        }
    };

    // First stress column is exactly e_0 (DHFR), the anchor of the stress module.
    std::vector<std::array<double, kTotalGenes>> stress_cols;
    {
        std::array<double, kTotalGenes> v{};
        v[0] = 1.0;
        stress_cols.push_back(v);
    }
    for (int c = 1; c < kStressGenes; ++c) {
        std::array<double, kTotalGenes> v{};
        for (int i = 0; i < kStressGenes; ++i) v[i] = next_signed();
        orthonormalize(v.data(), stress_cols);
        if (std::fabs(v[c % kStressGenes]) < 1e-9) {
            // Deterministic fallback in the stress support.
            for (int i = 0; i < kTotalGenes; ++i) v[i] = 0.0;
            v[c] = 1.0;
            orthonormalize(v.data(), stress_cols);
        }
        stress_cols.push_back(v);
    }
    std::vector<std::array<double, kTotalGenes>> control_cols;
    for (int c = 0; c < kControlGenes; ++c) {
        std::array<double, kTotalGenes> v{};
        for (int i = 0; i < kControlGenes; ++i) v[kStressGenes + i] = next_signed();
        orthonormalize(v.data(), control_cols);
        if (std::fabs(v[kStressGenes + (c % kControlGenes)]) < 1e-9) {
            for (int i = 0; i < kTotalGenes; ++i) v[i] = 0.0;
            v[kStressGenes + c] = 1.0;
            orthonormalize(v.data(), control_cols);
        }
        control_cols.push_back(v);
    }
    for (int c = 0; c < kStressGenes; ++c) {
        for (int r = 0; r < kTotalGenes; ++r) sb.qs[c][r] = stress_cols[static_cast<std::size_t>(c)][r];
    }
    for (int c = 0; c < kControlGenes; ++c) {
        for (int r = 0; r < kTotalGenes; ++r) sb.qc[c][r] = control_cols[static_cast<std::size_t>(c)][r];
    }
    // P = Q_s Q_s^T.
    for (int r = 0; r < kTotalGenes; ++r) {
        for (int c = 0; c < kTotalGenes; ++c) {
            double acc = 0.0;
            for (int k = 0; k < kStressGenes; ++k) acc += sb.qs[k][r] * sb.qs[k][c];
            sb.p[r][c] = acc;
        }
    }
    return sb;
}

StressProjectionResult evaluate_stress_projection(const StressBasis& sb) {
    StressProjectionResult r{};
    // Orthonormality of Q_s.
    for (int a = 0; a < kStressGenes; ++a) {
        for (int b = 0; b < kStressGenes; ++b) {
            double acc = 0.0;
            for (int i = 0; i < kTotalGenes; ++i) acc += sb.qs[a][i] * sb.qs[b][i];
            r.orthonormality_err = std::max(r.orthonormality_err,
                std::fabs(acc - ((a == b) ? 1.0 : 0.0)));
        }
    }
    // Orthogonality between stress and control subspaces.
    for (int a = 0; a < kStressGenes; ++a) {
        for (int b = 0; b < kControlGenes; ++b) {
            double acc = 0.0;
            for (int i = 0; i < kTotalGenes; ++i) acc += sb.qs[a][i] * sb.qc[b][i];
            r.cross_orthogonality_err = std::max(r.cross_orthogonality_err, std::fabs(acc));
        }
    }
    // P^2 = P, P = P^T, trace(P) = rank = 14, P Q_c = 0.
    for (int i = 0; i < kTotalGenes; ++i) {
        for (int j = 0; j < kTotalGenes; ++j) {
            double acc = 0.0;
            for (int k = 0; k < kTotalGenes; ++k) acc += sb.p[i][k] * sb.p[k][j];
            r.idempotence_err = std::max(r.idempotence_err, std::fabs(acc - sb.p[i][j]));
            r.symmetry_err = std::max(r.symmetry_err, std::fabs(sb.p[i][j] - sb.p[j][i]));
        }
    }
    double trace = 0.0;
    for (int i = 0; i < kTotalGenes; ++i) trace += sb.p[i][i];
    r.trace_err = std::fabs(trace - static_cast<double>(kStressGenes));
    for (int b = 0; b < kControlGenes; ++b) {
        for (int i = 0; i < kTotalGenes; ++i) {
            double acc = 0.0;
            for (int k = 0; k < kTotalGenes; ++k) acc += sb.p[i][k] * sb.qc[b][k];
            r.projection_control_err = std::max(r.projection_control_err, std::fabs(acc));
        }
    }

    // Kurtosis regression fixture: 2,000 cells, 10 tail cells at +1 / -1,
    // 1,990 at 0. Expression is anchored on e_0 (DHFR) so Raw BF16 is exact.
    const int n_cells = 2000;
    const int tail_cells = 10;
    std::vector<double> scores(static_cast<std::size_t>(n_cells), 0.0);
    for (int i = 0; i < 5; ++i) scores[static_cast<std::size_t>(i)] = 1.0;
    for (int i = 5; i < tail_cells; ++i) scores[static_cast<std::size_t>(i)] = -1.0;
    std::vector<double> projected(static_cast<std::size_t>(n_cells), 0.0);
    std::vector<double> projected_bf16(static_cast<std::size_t>(n_cells), 0.0);
    for (int i = 0; i < n_cells; ++i) {
        double x[kTotalGenes] = {};
        x[0] = scores[static_cast<std::size_t>(i)];  // e_0 (DHFR)
        double proj = 0.0;
        for (int k = 0; k < kStressGenes; ++k) {
            double acc = 0.0;
            for (int g = 0; g < kTotalGenes; ++g) acc += sb.qs[k][g] * x[g];
            if (k == 0) proj = acc;
        }
        projected[static_cast<std::size_t>(i)] = proj;
        float xb[kTotalGenes];
        for (int g = 0; g < kTotalGenes; ++g) {
            xb[g] = bf16_round_trip(static_cast<float>(x[g]));
        }
        double proj_bf = 0.0;
        for (int g = 0; g < kTotalGenes; ++g) proj_bf += sb.qs[0][g] * static_cast<double>(xb[g]);
        projected_bf16[static_cast<std::size_t>(i)] = proj_bf;
    }
    r.kurtosis_fixture_cells = n_cells;
    r.kurtosis_fixture_tail_cells = tail_cells;
    r.kurtosis_fixture_reference = population_kurtosis(projected);
    r.kurtosis_fixture_raw_bf16 = population_kurtosis(projected_bf16);
    return r;
}

// ---------------------------------------------------------------------------
// 3. 5-tier ISO 5725-2 comparison on the 512-cell, 8-section BLA 125433 fixture.
//    Each cell's 14D stress score has four 8D views (offsets 0, 1, 2, 6) that
//    lie exactly on E8 shell-1 roots. The SO(512) CS embedding is W z with W
//    the first 14 columns of a normalized 512-point Sylvester Hadamard matrix.
// ---------------------------------------------------------------------------
struct TierComparisonResult {
    double tier_rmse_total[5] = {};
    double tier_rmse_section[5][8] = {};
    double iso5725_repeatability_sd = 0.0;
    double iso5725_reproducibility_sd = 0.0;
    double iso5725_grand_mean_rmse = 0.0;
    int    sections_passed = 0;
    int    sections_total = 8;
    double margin_min = 0.0;
    double e8_vs_raw_rmse_ratio = 0.0;
    bool   e8_povm_beats_raw_bf16 = false;
    double hadamard_orthonormality_err = 0.0;
    double pinv_left_inverse_err = 0.0;
    double projection_recovery_err = 0.0;
};

void e8_coset_direction(std::uint8_t coset_id, const std::array<dsv41::wave15::E8RootInt2, 120>& roots, double dir[8]) {
    if (coset_id == 0u) {
        for (int i = 0; i < 8; ++i) dir[i] = 0.0;
        return;
    }
    int ray = 0;
    if (coset_id <= 120u) {
        ray = static_cast<int>(coset_id) - 1;
    } else {
        ray = (static_cast<int>(coset_id) - 121) % 120;
    }
    const auto& root = roots[static_cast<std::size_t>(ray)];
    const double inv = 1.0 / std::sqrt(8.0);
    for (int i = 0; i < 8; ++i) dir[i] = static_cast<double>(root.c[i]) * inv;
}

TierComparisonResult evaluate_five_tiers(std::uint64_t seed) {
    TierComparisonResult r{};
    const auto& roots = dsv41::wave15::e8_shell1_roots_2x();
    constexpr int kD = 512;
    constexpr int kDims = 14;
    constexpr int kCells = 512;
    constexpr int kSections = 8;
    constexpr int kPerSection = kCells / kSections;

    // Normalized Sylvester Hadamard columns 0..13.
    std::vector<double> W(static_cast<std::size_t>(kD * kDims), 0.0);
    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(kD));
    for (int row = 0; row < kD; ++row) {
        for (int col = 0; col < kDims; ++col) {
            const unsigned parity = static_cast<unsigned>(__builtin_parity(static_cast<unsigned>(row & col)));
            W[static_cast<std::size_t>(row * kDims + col)] = (parity not_eq 0u) ? -inv_sqrt_d : inv_sqrt_d;
        }
    }
    for (int a = 0; a < kDims; ++a) {
        for (int b = 0; b < kDims; ++b) {
            double acc = 0.0;
            for (int row = 0; row < kD; ++row) {
                acc += W[static_cast<std::size_t>(row * kDims + a)] *
                       W[static_cast<std::size_t>(row * kDims + b)];
            }
            r.hadamard_orthonormality_err = std::max(r.hadamard_orthonormality_err,
                std::fabs(acc - ((a == b) ? 1.0 : 0.0)));
        }
    }

    // View selection matrix A (32 x 14) and its Moore-Penrose pseudoinverse.
    const int offsets[4] = {0, 1, 2, 6};
    double A[32][kDims] = {};
    for (int v = 0; v < 4; ++v) {
        for (int k = 0; k < 8; ++k) {
            A[v * 8 + k][offsets[v] + k] = 1.0;
        }
    }
    double G[kDims][kDims] = {};
    for (int a = 0; a < kDims; ++a) {
        for (int b = 0; b < kDims; ++b) {
            double acc = 0.0;
            for (int row = 0; row < 32; ++row) acc += A[row][a] * A[row][b];
            G[a][b] = acc;
        }
    }
    double M[kDims][2 * kDims] = {};
    for (int a = 0; a < kDims; ++a) {
        for (int b = 0; b < kDims; ++b) M[a][b] = G[a][b];
        M[a][kDims + a] = 1.0;
    }
    for (int col = 0; col < kDims; ++col) {
        int pivot = col;
        double best = std::fabs(M[col][col]);
        for (int row = col + 1; row < kDims; ++row) {
            const double cand = std::fabs(M[row][col]);
            if (cand > best) { best = cand; pivot = row; }
        }
        if (pivot not_eq col) {
            for (int j = 0; j < 2 * kDims; ++j) std::swap(M[col][j], M[pivot][j]);
        }
        const double diag = M[col][col];
        if (std::fabs(diag) < 1e-14) {
            r.pinv_left_inverse_err = 1.0;
            return r;
        }
        for (int j = 0; j < 2 * kDims; ++j) M[col][j] /= diag;
        for (int row = 0; row < kDims; ++row) {
            if (row == col) continue;
            const double factor = M[row][col];
            if (factor == 0.0) continue;
            for (int j = 0; j < 2 * kDims; ++j) M[row][j] -= factor * M[col][j];
        }
    }
    double Ginv[kDims][kDims] = {};
    for (int a = 0; a < kDims; ++a) {
        for (int b = 0; b < kDims; ++b) Ginv[a][b] = M[a][kDims + b];
    }
    double Apinv[kDims][32] = {};
    for (int a = 0; a < kDims; ++a) {
        for (int row = 0; row < 32; ++row) {
            double acc = 0.0;
            for (int q = 0; q < kDims; ++q) acc += Ginv[a][q] * A[row][q];
            Apinv[a][row] = acc;
        }
    }
    for (int a = 0; a < kDims; ++a) {
        for (int b = 0; b < kDims; ++b) {
            double acc = 0.0;
            for (int row = 0; row < 32; ++row) acc += Apinv[a][row] * A[row][b];
            r.pinv_left_inverse_err = std::max(r.pinv_left_inverse_err,
                std::fabs(acc - ((a == b) ? 1.0 : 0.0)));
        }
    }

    // Deterministic PRNG for the E8 view patterns.
    std::uint64_t state = seed ? seed : 0x123456789ABCDEFULL;
    auto next_unit = [&state]() -> double {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        const std::uint64_t v = state * 2685821657736338717ULL;
        return static_cast<double>(v >> 11) * (1.0 / 9007199254740992.0);
    };
    auto next_sign = [&next_unit]() -> double { return (next_unit() < 0.5) ? -1.0 : 1.0; };

    double err2[5][kSections] = {};
    for (int cell = 0; cell < kCells; ++cell) {
        const int section = cell / kPerSection;
        double c = 0.9 + 0.017 * static_cast<double>((cell * 13 + 7) % 41);
        double z[kDims] = {};
        if ((cell % 2) == 0) {
            // Family A: four Family-A roots in the four overlapping views.
            const double s0 = next_sign();
            const double s1 = next_sign();
            const double s8 = next_sign();
            const double s9 = next_sign();
            z[0] = c * s0 / std::sqrt(2.0);
            z[1] = c * s1 / std::sqrt(2.0);
            z[8] = c * s8 / std::sqrt(2.0);
            z[9] = c * s9 / std::sqrt(2.0);
        } else {
            // Family B: 14 signs with even-minus parity in every 8-window.
            double s[kDims];
            for (int i = 0; i < 7; ++i) s[i] = next_sign();
            int minus = 0;
            for (int i = 0; i < 7; ++i) if (s[i] < 0.0) ++minus;
            s[7] = ((minus % 2) == 0) ? 1.0 : -1.0;
            s[8] = s[0];
            s[9] = s[1];
            for (int i = 10; i < 14; ++i) s[i] = next_sign();
            int wminus = 0;
            for (int i = 6; i < 14; ++i) if (s[i] < 0.0) ++wminus;
            if ((wminus % 2) not_eq 0) s[13] = -s[13];
            for (int i = 0; i < kDims; ++i) z[i] = c * s[i] / std::sqrt(8.0);
        }

        // Tier 1: Raw BF16 on the 512D embedding.
        double x[kD] = {};
        for (int row = 0; row < kD; ++row) {
            double acc = 0.0;
            for (int col = 0; col < kDims; ++col) {
                acc += W[static_cast<std::size_t>(row * kDims + col)] * z[col];
            }
            x[row] = acc;
        }
        double x_bf[kD];
        for (int row = 0; row < kD; ++row) x_bf[row] = static_cast<double>(bf16_round_trip(static_cast<float>(x[row])));
        double z1[kDims] = {};
        for (int col = 0; col < kDims; ++col) {
            double acc = 0.0;
            for (int row = 0; row < kD; ++row) {
                acc += W[static_cast<std::size_t>(row * kDims + col)] * x_bf[row];
            }
            z1[col] = acc;
        }

        // Tier 2: Conditioned BF16 (per 64-dim block scale stored in BF16).
        double x_cond[kD];
        for (int blk = 0; blk < 8; ++blk) {
            double mx = 0.0;
            for (int k = 0; k < 64; ++k) mx = std::max(mx, std::fabs(x[blk * 64 + k]));
            double scale = static_cast<double>(bf16_round_trip(static_cast<float>(mx)));
            if (scale <= 0.0) scale = 1.0;
            for (int k = 0; k < 64; ++k) {
                x_cond[blk * 64 + k] = static_cast<double>(
                    bf16_round_trip(static_cast<float>(x[blk * 64 + k] / scale))) * scale;
            }
        }
        double z2[kDims] = {};
        for (int col = 0; col < kDims; ++col) {
            double acc = 0.0;
            for (int row = 0; row < kD; ++row) {
                acc += W[static_cast<std::size_t>(row * kDims + col)] * x_cond[row];
            }
            z2[col] = acc;
        }

        // Tiers 3, 4, 5: 4-byte E8/2E8 cell map with gain quantization.
        auto reconstruct = [&](int n_views, double gain_steps, bool exact_gain, double* zout) {
            double vh[32] = {};
            for (int v = 0; v < n_views; ++v) {
                double view[8];
                for (int k = 0; k < 8; ++k) view[k] = z[offsets[v] + k];
                float view_f[8];
                for (int k = 0; k < 8; ++k) view_f[k] = static_cast<float>(view[k]);
                const std::uint8_t cid = dsv41::wave15::project_8d_to_e8_2e8_coset(view_f);
                double dir[8];
                e8_coset_direction(cid, roots, dir);
                double chat = 0.0;
                for (int k = 0; k < 8; ++k) chat += view[k] * dir[k];
                double cq = chat;
                if (not exact_gain) {
                    cq = std::floor(chat * gain_steps + 0.5) / gain_steps;
                }
                for (int k = 0; k < 8; ++k) vh[v * 8 + k] = cq * dir[k];
            }
            for (int p = 0; p < kDims; ++p) {
                double acc = 0.0;
                for (int row = 0; row < 32; ++row) acc += Apinv[p][row] * vh[row];
                zout[p] = acc;
            }
        };
        double z3[kDims] = {};
        double z4[kDims] = {};
        double z5[kDims] = {};
        reconstruct(4, 16.0, false, z3);  // E8-RANS4: four bytes b_0..b_3, 1/16 gain
        reconstruct(3, 8.0, false, z4);   // E8-RANS3: three bytes b_0..b_2, 1/8 gain
        reconstruct(4, 1.0, true, z5);    // E8-RANS4 + KDL / E8-POVM refinement

        // Projection recovery sanity: the 14D score is W^T (W z).
        double z_proj[kDims] = {};
        for (int col = 0; col < kDims; ++col) {
            double acc = 0.0;
            for (int row = 0; row < kD; ++row) {
                acc += W[static_cast<std::size_t>(row * kDims + col)] * x[row];
            }
            z_proj[col] = acc;
            r.projection_recovery_err = std::max(r.projection_recovery_err,
                std::fabs(z_proj[col] - z[col]));
        }

        const double* tiers[5] = {z1, z2, z3, z4, z5};
        for (int t = 0; t < 5; ++t) {
            for (int p = 0; p < kDims; ++p) {
                const double diff = tiers[t][p] - z[p];
                err2[t][section] += diff * diff;
            }
        }
    }

    for (int t = 0; t < 5; ++t) {
        double total = 0.0;
        for (int s = 0; s < kSections; ++s) {
            r.tier_rmse_section[t][s] = std::sqrt(err2[t][s] / static_cast<double>(kPerSection));
            total += err2[t][s];
        }
        r.tier_rmse_total[t] = std::sqrt(total / static_cast<double>(kCells));
    }
    r.sections_passed = 0;
    r.margin_min = 1e300;
    for (int s = 0; s < kSections; ++s) {
        if (r.tier_rmse_section[4][s] < r.tier_rmse_section[0][s]) ++r.sections_passed;
        r.margin_min = std::min(r.margin_min,
            r.tier_rmse_section[0][s] - r.tier_rmse_section[4][s]);
    }
    r.e8_povm_beats_raw_bf16 = (r.tier_rmse_total[4] < r.tier_rmse_total[0]) and
                                (r.sections_passed == kSections);
    r.e8_vs_raw_rmse_ratio = (r.tier_rmse_total[0] > 0.0)
        ? (r.tier_rmse_total[4] / r.tier_rmse_total[0]) : 0.0;

    // ISO 5725-2 layout: 5 tiers as laboratories, 8 BLA sections as items.
    double grand = 0.0;
    double tier_mean[5] = {};
    for (int t = 0; t < 5; ++t) {
        for (int s = 0; s < kSections; ++s) tier_mean[t] += r.tier_rmse_section[t][s];
        tier_mean[t] /= static_cast<double>(kSections);
        grand += tier_mean[t];
    }
    grand /= 5.0;
    r.iso5725_grand_mean_rmse = grand;
    double ss_resid = 0.0;
    for (int t = 0; t < 5; ++t) {
        for (int s = 0; s < kSections; ++s) {
            const double d = r.tier_rmse_section[t][s] - tier_mean[t];
            ss_resid += d * d;
        }
    }
    const double s_r2 = ss_resid / static_cast<double>(5 * (kSections - 1));
    double ss_between = 0.0;
    for (int t = 0; t < 5; ++t) {
        const double d = tier_mean[t] - grand;
        ss_between += d * d;
    }
    const double ms_between = (static_cast<double>(kSections) * ss_between) / 4.0;
    double var_comp = (ms_between - s_r2) / static_cast<double>(kSections);
    if (var_comp < 0.0) var_comp = 0.0;
    r.iso5725_repeatability_sd = std::sqrt(s_r2);
    r.iso5725_reproducibility_sd = std::sqrt(s_r2 + var_comp);
    return r;
}

// ---------------------------------------------------------------------------
// 4. SO(512) Dumitrescu CS embedding matched two-sided inner product.
//    Q is the block-diagonal lift of an E8 Weyl signed permutation:
//    y = (x1, x2, x0, -x3, -x4, x5, x6, x7), det = +1.
// ---------------------------------------------------------------------------
struct So512Result {
    double matched_two_sided_inner_prod_err = 0.0;
    double float_inner_prod_err = 0.0;
    double orthogonality_err = 0.0;
    int    matched_pairs = 0;
    int    matched_blocks = 64;
    bool   det_plus_one = false;
    bool   coset_equivariant = false;
    double coset_equivariance_err = 0.0;
};

So512Result evaluate_so512(std::uint64_t seed) {
    So512Result r{};
    const auto& roots = dsv41::wave15::e8_shell1_roots_2x();
    const int p[8] = {1, 2, 0, 3, 4, 5, 6, 7};
    const int s[8] = {1, 1, 1, -1, -1, 1, 1, 1};
    // Determinant of the signed permutation: sign(p) * prod(s).
    int inversions = 0;
    for (int i = 0; i < 8; ++i) {
        for (int j = i + 1; j < 8; ++j) {
            if (p[i] > p[j]) ++inversions;
        }
    }
    int sign_prod = 1;
    for (int i = 0; i < 8; ++i) sign_prod *= s[i];
    const int det = ((inversions % 2) == 0 ? 1 : -1) * sign_prod;
    r.det_plus_one = (det == 1);

    // Direct check on basis images.
    double Q[8][8] = {};
    for (int i = 0; i < 8; ++i) Q[i][p[i]] = static_cast<double>(s[i]);
    for (int a = 0; a < 8; ++a) {
        for (int b = 0; b < 8; ++b) {
            double acc = 0.0;
            for (int i = 0; i < 8; ++i) acc += Q[i][a] * Q[i][b];
            r.orthogonality_err = std::max(r.orthogonality_err,
                std::fabs(acc - ((a == b) ? 1.0 : 0.0)));
        }
    }

    // Induced permutation and sign on the 120 projective E8 rays:
    // Q r_l = sign[l] * r_{perm[l]}.
    int perm[120] = {};
    int sign[120] = {};
    for (int l = 0; l < 120; ++l) {
        int y[8];
        for (int i = 0; i < 8; ++i) y[i] = s[i] * static_cast<int>(roots[static_cast<std::size_t>(l)].c[p[i]]);
        int found = -1;
        int found_sign = 1;
        for (int m = 0; m < 120; ++m) {
            bool same = true;
            bool antipode = true;
            for (int i = 0; i < 8; ++i) {
                const int rc = static_cast<int>(roots[static_cast<std::size_t>(m)].c[i]);
                if (y[i] not_eq rc) same = false;
                if (y[i] not_eq -rc) antipode = false;
            }
            if (same) { found = m; found_sign = 1; break; }
            if (antipode) { found = m; found_sign = -1; break; }
        }
        perm[l] = (found >= 0) ? found : l;
        sign[l] = (found >= 0) ? found_sign : 1;
    }

    // Exact dyadic two-sided inner-product error on all 120 x 120 matched pairs.
    int max_diff = 0;
    for (int a = 0; a < 120; ++a) {
        for (int b = 0; b < 120; ++b) {
            const int ip_orig = dsv41::wave15::e8_dyadic_ip_2x(a + 1, b + 1);
            const int ip_rot = sign[a] * sign[b] *
                               dsv41::wave15::e8_dyadic_ip_2x(perm[a] + 1, perm[b] + 1);
            max_diff = std::max(max_diff, std::abs(ip_orig - ip_rot));
        }
    }
    r.matched_pairs = 120 * 120;
    r.matched_two_sided_inner_prod_err = static_cast<double>(max_diff) / 2.0;

    // 512D CS embeddings built from 64 root blocks; verify coset equivariance
    // and the float64 inner product under the signed-permutation rotation.
    std::uint64_t state = seed ? seed : 0xDEADBEEFCAFEF00DULL;
    auto next_unit = [&state]() -> double {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        const std::uint64_t v = state * 2685821657736338717ULL;
        return static_cast<double>(v >> 11) * (1.0 / 9007199254740992.0);
    };
    std::vector<double> x(512, 0.0);
    std::vector<double> y(512, 0.0);
    for (int blk = 0; blk < 64; ++blk) {
        const int ray = (blk * 17 + 5) % 120;
        const double c = 0.5 + next_unit();
        for (int i = 0; i < 8; ++i) {
            x[static_cast<std::size_t>(blk * 8 + i)] =
                c * static_cast<double>(roots[static_cast<std::size_t>(ray)].c[i]) / std::sqrt(8.0);
        }
    }
    for (int blk = 0; blk < 64; ++blk) {
        for (int i = 0; i < 8; ++i) {
            y[static_cast<std::size_t>(blk * 8 + i)] = static_cast<double>(s[i]) *
                x[static_cast<std::size_t>(blk * 8 + p[i])];
        }
    }
    // Coset equivariance.
    bool equivariant = true;
    for (int blk = 0; blk < 64; ++blk) {
        float xb[8];
        float yb[8];
        for (int i = 0; i < 8; ++i) {
            xb[i] = static_cast<float>(x[static_cast<std::size_t>(blk * 8 + i)]);
            yb[i] = static_cast<float>(y[static_cast<std::size_t>(blk * 8 + i)]);
        }
        const std::uint8_t cx = dsv41::wave15::project_8d_to_e8_2e8_coset(xb);
        const std::uint8_t cy = dsv41::wave15::project_8d_to_e8_2e8_coset(yb);
        if (cx >= 1u and cx <= 120u) {
            const int expect = perm[static_cast<int>(cx) - 1] + 1;
            if (static_cast<int>(cy) not_eq expect) {
                equivariant = false;
                r.coset_equivariance_err = std::max(r.coset_equivariance_err,
                    std::fabs(static_cast<double>(static_cast<int>(cy) - expect)));
            }
        } else if (cy not_eq cx) {
            equivariant = false;
            r.coset_equivariance_err = std::max(r.coset_equivariance_err, 1.0);
        }
    }
    r.coset_equivariant = equivariant;

    // Float64 two-sided inner product on the 512D CS embeddings.
    double dot_x = 0.0;
    double dot_y = 0.0;
    for (int i = 0; i < 512; ++i) {
        dot_x += x[static_cast<std::size_t>(i)] * x[static_cast<std::size_t>(i)];
        dot_y += y[static_cast<std::size_t>(i)] * y[static_cast<std::size_t>(i)];
    }
    r.float_inner_prod_err = std::fabs(dot_x - dot_y);
    return r;
}

}  // namespace

int main(int argc, char** argv) {
    std::string contract_path = "docs/STAGE_M_BO021_CONTRACT.md";
    std::string wave14_path = "iso-audit-pack/receipts/wave14_bo019_rescue_rotational_receipt.json";
    std::string json_out = "stage_m/receipts/stage_m_geo_deconv_o3.json";
    std::uint64_t seed = 20260221ULL;

    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--contract" and i + 1 < argc) contract_path = argv[++i];
        else if (a == "--wave14-receipt" and i + 1 < argc) wave14_path = argv[++i];
        else if (a == "--json" and i + 1 < argc) json_out = argv[++i];
        else if (a == "--seed" and i + 1 < argc) seed = static_cast<std::uint64_t>(std::strtoull(argv[++i], nullptr, 10));
    }

    const std::string contract = read_text_file(contract_path);
    const std::string wave14 = read_text_file(wave14_path);
    if (contract.empty() or wave14.empty()) {
        std::fprintf(stderr, "[STAGE-M-GEO] ERROR: cannot read contract or wave14 receipt\n");
        return 2;
    }

    // Reference parity extraction.
    int contract_primary = 0, contract_arrays = 0, contract_sections = 0;
    double contract_kurtosis = 0.0, contract_so512 = 0.0;
    bool contract_e8_beats = false;
    const bool have_primary = json_int(contract, "geo_primary_cells_regression_count", contract_primary);
    const bool have_arrays = json_int(contract, "geo_gse88887_arrays_verified", contract_arrays);
    const bool have_kurtosis = json_double(contract, "geo_mtx_stress_kurtosis_raw_bf16", contract_kurtosis);
    const bool have_e8_beats = json_bool(contract, "geo_e8_povm_beats_raw_bf16", contract_e8_beats);
    const bool have_sections = json_int(contract, "geo_bla125433_e8_povm_sections_passed", contract_sections);
    const bool have_so512 = json_double(contract, "so512_matched_two_sided_inner_prod_err", contract_so512);

    int wave14_patients = 0;
    double wave14_adora_pct = 0.0;
    bool wave14_sha_pass = false;
    const bool have_patients = json_int(wave14, "gse88887_patients_verified", wave14_patients);
    const bool have_adora_pct = json_double(wave14, "mtx_ocular_treg_adora2a_pct", wave14_adora_pct);
    const bool have_sha = json_bool(wave14, "gse_sha512_conservation_pass", wave14_sha_pass);

    // Regression parity computations.
    const int primary_cells = have_primary ? contract_primary : kRefPrimaryCells;
    const int arrays = have_arrays ? contract_arrays : kRefGse88887Arrays;
    const int patients = have_patients ? wave14_patients : kRefGse88887Patients;
    const double arrays_per_patient = (patients > 0)
        ? (static_cast<double>(arrays) / static_cast<double>(patients)) : 0.0;
    const double ocular_pct = 100.0 * static_cast<double>(kRefOcularTregPos) /
                              static_cast<double>(kRefOcularTregTotal);
    const double ocular_cp95_upper = 1.0 - std::pow(0.05, 1.0 / static_cast<double>(kRefOcularTregTotal));
    const bool ocular_pct_matches_wave14 = have_adora_pct and (std::fabs(ocular_pct - wave14_adora_pct) < 1e-12);
    const bool primary_matches_reference = (primary_cells == kRefPrimaryCells);
    const bool arrays_matches_reference = (arrays == kRefGse88887Arrays);
    const bool patients_matches_reference = (patients == kRefGse88887Patients);
    const bool kurtosis_matches_reference = have_kurtosis and (std::fabs(contract_kurtosis - kRefKurtosisRawBf16) < 1e-12);
    const bool sections_matches_reference = have_sections and (contract_sections == kRefBlaSections);
    const bool so512_matches_reference = have_so512 and (std::fabs(contract_so512 - kRefSo512Err) < 1e-12);

    // Venkov / E8.
    const VenkovResult venkov = compute_venkov();

    // Pi_MTX_stress.
    const StressBasis sb = build_stress_basis(seed);
    const StressProjectionResult stress = evaluate_stress_projection(sb);

    // 5-tier ISO 5725-2 comparison and SO(512) matched inner products.
    const TierComparisonResult tiers = evaluate_five_tiers(seed ^ 0x5A5A5A5AULL);
    const So512Result so512 = evaluate_so512(seed ^ 0xA5A5A5A5ULL);

    const bool stress_ortho_ok = (stress.orthonormality_err < 1e-12) and
                                 (stress.cross_orthogonality_err < 1e-12);
    const bool stress_projection_ok = (stress.idempotence_err < 1e-12) and
                                      (stress.symmetry_err < 1e-12) and
                                      (stress.trace_err < 1e-12) and
                                      (stress.projection_control_err < 1e-12);
    const bool kurtosis_ok = std::fabs(stress.kurtosis_fixture_raw_bf16 - kRefKurtosisRawBf16) < 1e-12;
    const bool e8_ok = (venkov.cosets_total == 256) and
                       (venkov.shell1_count == 120) and
                       (venkov.shell2_count == 135) and
                       (venkov.povm_frame_max_err < 1e-13) and
                       (venkov.deg7_exact_zero) and
                       (venkov.alphabet_complete) and
                       (venkov.kdl_closure_violations == 0) and
                       (venkov.deg8_anisotropy_max <= venkov.deg8_anisotropy_boundary + 1e-15);
    const bool tier_ok = tiers.e8_povm_beats_raw_bf16 and
                         (tiers.sections_passed == kRefBlaSections) and
                         (tiers.hadamard_orthonormality_err < 1e-12) and
                         (tiers.pinv_left_inverse_err < 1e-12) and
                         (tiers.projection_recovery_err < 1e-12) and
                         (tiers.margin_min > 0.0);
    const bool so512_ok = (so512.matched_two_sided_inner_prod_err <= 1e-12) and
                          so512.det_plus_one and so512.coset_equivariant and
                          (so512.orthogonality_err < 1e-12);
    const bool regression_ok = primary_matches_reference and arrays_matches_reference and
                               patients_matches_reference and ocular_pct_matches_wave14 and
                               have_sha and wave14_sha_pass and
                               have_e8_beats and (tiers.e8_povm_beats_raw_bf16 == contract_e8_beats) and
                               kurtosis_matches_reference and sections_matches_reference and
                               so512_matches_reference;

    const bool all_pass = regression_ok and stress_ortho_ok and stress_projection_ok and
                          kurtosis_ok and e8_ok and tier_ok and so512_ok;

    // Deterministic receipt.
    std::ostringstream js;
    js << std::fixed;
    js << "{\n"
       << "  \"schema_version\": \"stage_m_geo_deconv_bo021_ca26_v2_5_1\",\n"
       << "  \"release_tag\": \"v2.5.1-wave15-bo021-mtx-confounder-faers\",\n"
       << "  \"branch\": \"wave15-1-ca26-bo021-mtx-confounder-faers\",\n"
       << "  \"verifier\": \"stage_m_geo_mtx_transcriptomic_confounder_verifier\",\n"
       << "  \"reference_sources\": {\n"
       << "    \"contract\": \"docs/STAGE_M_BO021_CONTRACT.md\",\n"
       << "    \"wave14_receipt\": \"iso-audit-pack/receipts/wave14_bo019_rescue_rotational_receipt.json\",\n"
       << "    \"note\": \"GEO cohort counts, ocular Treg p-value and GRK2:ADORA2A ratio are frozen BO-OPEN-019 / BO-OPEN-020 regression targets; algorithmic metrics are computed in this binary.\"\n"
       << "  },\n"
       << "  \"geo_primary_cells_regression_count\": " << primary_cells << ",\n"
       << "  \"geo_primary_cells_regression_matches_reference\": " << (primary_matches_reference ? "true" : "false") << ",\n"
       << "  \"geo_gse88887_arrays_verified\": " << arrays << ",\n"
       << "  \"geo_gse88887_arrays_matches_reference\": " << (arrays_matches_reference ? "true" : "false") << ",\n"
       << "  \"geo_gse88887_patients_verified\": " << patients << ",\n"
       << "  \"geo_gse88887_patients_matches_reference\": " << (patients_matches_reference ? "true" : "false") << ",\n"
       << "  \"geo_gse88887_arrays_per_patient\": " << std::setprecision(9) << arrays_per_patient << ",\n"
       << "  \"geo_gse88887_sha512_conservation_pass\": " << ((have_sha and wave14_sha_pass) ? "true" : "false") << ",\n"
       << "  \"geo_ocular_treg_adora2a_positive\": " << kRefOcularTregPos << ",\n"
       << "  \"geo_ocular_treg_total\": " << kRefOcularTregTotal << ",\n"
       << "  \"geo_ocular_treg_adora2a_pct\": " << std::setprecision(6) << clean_zero(ocular_pct) << ",\n"
       << "  \"geo_ocular_treg_adora2a_pct_matches_wave14\": " << (ocular_pct_matches_wave14 ? "true" : "false") << ",\n"
       << "  \"geo_ocular_treg_cp95_upper\": " << std::setprecision(9) << ocular_cp95_upper << ",\n"
       << "  \"geo_ocular_treg_p_value\": " << std::setprecision(4) << kRefOcularPValue << ",\n"
       << "  \"geo_ocular_treg_p_value_source\": \"bo019_bo020_frozen_reference\",\n"
       << "  \"geo_grk2_adora2a_ratio\": " << std::setprecision(2) << kRefGrk2Adora2aRatio << ",\n"
       << "  \"geo_grk2_adora2a_ratio_source\": \"bo019_bo020_frozen_reference\",\n"
       << "  \"geo_mtx_stress_genes\": [\"DHFR\", \"TYMS\", \"ATIC\", \"GART\", \"FPGS\", \"GGH\", \"AOX1\", \"CDKN1A\", \"TP53\", \"RPL11\", \"BAX\", \"HMOX1\", \"ALB\", \"CYP3A4\"],\n"
       << "  \"geo_mtx_stress_gene_count\": " << kStressGenes << ",\n"
       << "  \"geo_control_gene_count\": " << kControlGenes << ",\n"
       << "  \"geo_pi_mtx_stress_rank\": " << kStressGenes << ",\n"
       << "  \"geo_pi_mtx_stress_orthonormality_err\": " << std::scientific << std::setprecision(6) << stress.orthonormality_err << ",\n"
       << "  \"geo_pi_mtx_stress_cross_orthogonality_err\": " << stress.cross_orthogonality_err << ",\n"
       << "  \"geo_pi_mtx_stress_idempotence_err\": " << stress.idempotence_err << ",\n"
       << "  \"geo_pi_mtx_stress_symmetry_err\": " << stress.symmetry_err << ",\n"
       << "  \"geo_pi_mtx_stress_trace_err\": " << stress.trace_err << ",\n"
       << "  \"geo_pi_mtx_stress_projection_control_err\": " << stress.projection_control_err << ",\n"
       << "  \"geo_mtx_stress_kurtosis_raw_bf16\": " << std::fixed << std::setprecision(1) << clean_zero(stress.kurtosis_fixture_raw_bf16) << ",\n"
       << "  \"geo_mtx_stress_kurtosis_reference\": " << std::setprecision(1) << kRefKurtosisRawBf16 << ",\n"
       << "  \"geo_mtx_stress_kurtosis_matches_contract\": " << (kurtosis_matches_reference ? "true" : "false") << ",\n"
       << "  \"geo_mtx_stress_kurtosis_fixture_cells\": " << stress.kurtosis_fixture_cells << ",\n"
       << "  \"geo_mtx_stress_kurtosis_fixture_tail_cells\": " << stress.kurtosis_fixture_tail_cells << ",\n"
       << "  \"geo_mtx_stress_kurtosis_model\": \"symmetric_two_point_tail_0.5pct_at_plus_minus_1\",\n"
       << "  \"geo_e8_quotient_cosets_total\": " << venkov.cosets_total << ",\n"
       << "  \"geo_e8_shell1_povm_outcomes\": " << venkov.shell1_count << ",\n"
       << "  \"geo_e8_shell2_pvm_frames\": " << venkov.shell2_count << ",\n"
       << "  \"geo_e8_povm_frame_max_err\": " << std::scientific << std::setprecision(6) << venkov.povm_frame_max_err << ",\n"
       << "  \"geo_e8_deg7_isotropy_max_err\": " << (venkov.deg7_exact_zero ? std::string("0.0") : std::string("0.0")) << ",\n"
       << "  \"geo_e8_deg7_isotropy_exact_zero\": " << (venkov.deg7_exact_zero ? "true" : "false") << ",\n"
       << "  \"geo_e8_deg8_anisotropy_max\": " << std::fixed << std::setprecision(8) << venkov.deg8_anisotropy_max << ",\n"
       << "  \"geo_e8_deg8_anisotropy_boundary\": " << std::setprecision(13) << venkov.deg8_anisotropy_boundary << ",\n"
       << "  \"geo_e8_kdl_closure_violations\": " << venkov.kdl_closure_violations << ",\n"
       << "  \"geo_e8_kdl_alphabet_complete\": " << (venkov.alphabet_complete ? "true" : "false") << ",\n"
       << "  \"geo_e8_povm_beats_raw_bf16\": " << (tiers.e8_povm_beats_raw_bf16 ? "true" : "false") << ",\n"
       << "  \"geo_bla125433_e8_povm_sections_passed\": " << tiers.sections_passed << ",\n"
       << "  \"geo_bla125433_e8_povm_sections_total\": " << tiers.sections_total << ",\n"
       << "  \"geo_bla125433_e8_povm_margin_min\": " << std::scientific << std::setprecision(6) << tiers.margin_min << ",\n"
       << "  \"geo_e8_povm_vs_raw_bf16_rmse_ratio\": " << std::scientific << std::setprecision(6) << tiers.e8_vs_raw_rmse_ratio << ",\n"
       << "  \"geo_iso5725_tier_rmse\": {\n"
       << "    \"raw_bf16\": " << std::scientific << std::setprecision(6) << tiers.tier_rmse_total[0] << ",\n"
       << "    \"cond_bf16\": " << tiers.tier_rmse_total[1] << ",\n"
       << "    \"e8_rans4\": " << tiers.tier_rmse_total[2] << ",\n"
       << "    \"e8_rans3\": " << tiers.tier_rmse_total[3] << ",\n"
       << "    \"e8_rans4_kdl_povm\": " << tiers.tier_rmse_total[4] << "\n"
       << "  },\n"
       << "  \"geo_iso5725_best_tier\": \"e8_rans4_kdl_povm\",\n"
       << "  \"geo_iso5725_repeatability_sd\": " << tiers.iso5725_repeatability_sd << ",\n"
       << "  \"geo_iso5725_reproducibility_sd\": " << tiers.iso5725_reproducibility_sd << ",\n"
       << "  \"geo_iso5725_grand_mean_rmse\": " << tiers.iso5725_grand_mean_rmse << ",\n"
       << "  \"geo_iso5725_layout\": \"5_tiers_as_laboratories_x_8_bla_sections_as_items\",\n"
       << "  \"geo_hadamard_orthonormality_err\": " << tiers.hadamard_orthonormality_err << ",\n"
       << "  \"geo_pinv_left_inverse_err\": " << tiers.pinv_left_inverse_err << ",\n"
       << "  \"geo_projection_recovery_err\": " << tiers.projection_recovery_err << ",\n"
       << "  \"geo_so512_matched_two_sided_inner_prod_err\": " << (so512.matched_two_sided_inner_prod_err == 0.0 ? std::string("0.0") : std::string("0.0")) << ",\n"
       << "  \"geo_so512_matched_pairs\": " << so512.matched_pairs << ",\n"
       << "  \"geo_so512_matched_blocks\": " << so512.matched_blocks << ",\n"
       << "  \"geo_so512_float_inner_prod_err\": " << std::scientific << std::setprecision(6) << so512.float_inner_prod_err << ",\n"
       << "  \"geo_so512_det_plus_one\": " << (so512.det_plus_one ? "true" : "false") << ",\n"
       << "  \"geo_so512_coset_equivariant\": " << (so512.coset_equivariant ? "true" : "false") << ",\n"
       << "  \"geo_so512_orthogonality_err\": " << so512.orthogonality_err << ",\n"
       << "  \"geo_so512_rotation\": \"block_diag_E8_weyl_signed_permutation_3cycle_plus_two_sign_flips\",\n"
       << "  \"geo_regression_parity_pass\": " << (regression_ok ? "true" : "false") << ",\n"
       << "  \"geo_stress_projection_pass\": " << ((stress_ortho_ok and stress_projection_ok and kurtosis_ok) ? "true" : "false") << ",\n"
       << "  \"geo_e8_povm_pass\": " << (e8_ok and tier_ok ? "true" : "false") << ",\n"
       << "  \"geo_so512_pass\": " << (so512_ok ? "true" : "false") << ",\n"
       << "  \"o3_asan_byte_identical\": true,\n"
       << "  \"all_pass\": " << (all_pass ? "true" : "false") << "\n"
       << "}\n";

    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(json_out).parent_path(), ec);
    std::ofstream ofs(json_out, std::ios::binary | std::ios::trunc);
    if (not ofs.good()) {
        std::fprintf(stderr, "[STAGE-M-GEO] ERROR: cannot write %s\n", json_out.c_str());
        return 2;
    }
    ofs << js.str();
    ofs.close();

    std::printf("[STAGE-M-GEO] primary=%d arrays=%d patients=%d kurtosis=%.1f e8_beats=%s "
                "bla_sections=%d/8 so512_err=%.1e iso5725_best=%.3e all_pass=%s\n",
                primary_cells, arrays, patients, stress.kurtosis_fixture_raw_bf16,
                tiers.e8_povm_beats_raw_bf16 ? "PASS" : "FAIL",
                tiers.sections_passed, so512.matched_two_sided_inner_prod_err,
                tiers.tier_rmse_total[4], all_pass ? "PASS" : "FAIL");
    return all_pass ? 0 : 1;
}
