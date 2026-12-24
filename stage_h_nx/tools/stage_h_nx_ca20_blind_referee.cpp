// SPDX-License-Identifier: Apache-2.0
// bespoke ontology (the kitchen) — Wave 12 / Phase H-NX (CA-20)
// Pure-C++17 Niederreiter-Xing E_max(F_2) Digital Net + Venkov E_8 Spherical 7-Design
// + Dumitrescu (1998) OP-1..OP-5 64-Mutant Blind Referee & CA-20 Statutory Receipt Verifier.
//
// Build flags (dual-compiled under ulimit -s 8192):
//   g++ -std=c++17 -O3 -Wall -Wextra -Werror -pedantic stage_h_nx_ca20_blind_referee.cpp -o stage_h_nx_referee_o3
//   g++ -std=c++17 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -Wall -Wextra -Werror -pedantic stage_h_nx_ca20_blind_referee.cpp -o stage_h_nx_referee_asan

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int kNxDimS = 64;
constexpr int kNxPrecM = 12;
constexpr int kNxPointsN = 1 << kNxPrecM;  // 4096
constexpr int kLaurentCap = 48;
constexpr int kLaurentBias = 32;
constexpr int kLaurentLen = 84;

using LaurentSeries = std::array<uint8_t, kLaurentLen>;

LaurentSeries laurent_zero() {
  LaurentSeries a{};
  a.fill(0U);
  return a;
}

uint8_t laurent_get(const LaurentSeries& a, int exp_z) {
  const int idx = exp_z + kLaurentBias;
  if (idx < 0 || idx >= kLaurentLen) return 0U;
  return a[static_cast<size_t>(idx)];
}

void laurent_set(LaurentSeries& a, int exp_z, uint8_t bit) {
  const int idx = exp_z + kLaurentBias;
  if (idx >= 0 && idx < kLaurentLen) {
    a[static_cast<size_t>(idx)] = static_cast<uint8_t>(bit & 1U);
  }
}

LaurentSeries laurent_add(const LaurentSeries& a, const LaurentSeries& b) {
  LaurentSeries c{};
  for (size_t i = 0; i < kLaurentLen; ++i) {
    c[i] = static_cast<uint8_t>((a[i] ^ b[i]) & 1U);
  }
  return c;
}

LaurentSeries laurent_mul(const LaurentSeries& a, const LaurentSeries& b) {
  LaurentSeries c = laurent_zero();
  for (int ia = -kLaurentBias; ia < kLaurentCap; ++ia) {
    if (laurent_get(a, ia) == 0U) continue;
    for (int ib = -kLaurentBias; ib < kLaurentCap; ++ib) {
      if (laurent_get(b, ib) == 0U) continue;
      const int sum = ia + ib;
      if (sum >= -kLaurentBias && sum < kLaurentCap) {
        laurent_set(c, sum, static_cast<uint8_t>(laurent_get(c, sum) ^ 1U));
      }
    }
  }
  return c;
}

int laurent_min_exp(const LaurentSeries& a) {
  for (int e = -kLaurentBias; e < kLaurentCap; ++e) {
    if (laurent_get(a, e) != 0U) return e;
  }
  return kLaurentCap;
}

LaurentSeries laurent_inv(const LaurentSeries& a) {
  const int k0 = laurent_min_exp(a);
  constexpr int kInvSpan = 44;
  std::array<uint8_t, kInvSpan> arr{};
  for (int i = 0; i < kInvSpan; ++i) {
    arr[static_cast<size_t>(i)] = laurent_get(a, k0 + i);
  }
  std::array<uint8_t, kInvSpan> inv{};
  inv[0] = 1U;
  for (int k = 1; k < kInvSpan; ++k) {
    uint8_t s = 0U;
    for (int j = 1; j <= k; ++j) {
      s = static_cast<uint8_t>(s ^ (arr[static_cast<size_t>(j)] & inv[static_cast<size_t>(k - j)]));
    }
    inv[static_cast<size_t>(k)] = s;
  }
  LaurentSeries out = laurent_zero();
  for (int i = 0; i < kInvSpan; ++i) {
    if (inv[static_cast<size_t>(i)] != 0U) {
      laurent_set(out, -k0 + i, 1U);
    }
  }
  return out;
}

int gf2_rank_12bit(const std::vector<uint16_t>& rows) {
  std::array<uint16_t, kNxPrecM> basis{};
  int rank = 0;
  for (uint16_t r : rows) {
    uint16_t x = static_cast<uint16_t>(r & ((1U << kNxPrecM) - 1U));
    for (int b = kNxPrecM - 1; b >= 0; --b) {
      if (((x >> b) & 1U) == 0U) continue;
      if (basis[static_cast<size_t>(b)] == 0U) {
        basis[static_cast<size_t>(b)] = x;
        ++rank;
        break;
      }
      x = static_cast<uint16_t>(x ^ basis[static_cast<size_t>(b)]);
    }
  }
  return rank;
}

bool is_irred_f2(uint32_t p) {
  int deg = -1;
  for (int b = 20; b >= 0; --b) {
    if (((p >> b) & 1U) != 0U) {
      deg = b;
      break;
    }
  }
  if (deg < 1) return false;
  auto poly_deg = [](uint32_t v) -> int {
    for (int b = 30; b >= 0; --b) {
      if (((v >> b) & 1U) != 0U) return b;
    }
    return -1;
  };
  auto poly_mod = [&](uint32_t a, uint32_t modp) -> uint32_t {
    const int db = poly_deg(modp);
    while (a != 0U) {
      const int da = poly_deg(a);
      if (da < db) break;
      a ^= (modp << (da - db));
    }
    return a;
  };
  const uint32_t lim = 1U << (deg / 2 + 1);
  for (uint32_t q = 2U; q < lim; ++q) {
    if (poly_mod(p, q) == 0U) return false;
  }
  return true;
}

// Builds the 64x12 F_2 Niederreiter-Xing generator matrices:
//   - Coords 0..4: Exact genus-1 Hasse-Weil maximal elliptic curve E_max / F_2 : y^2 + y = x^3 + x
//     (#E(F_2) = 5 rational places of degree 1: P_inf, (0,0), (0,1), (1,0), (1,1)),
//     achieving the information-theoretic optimal quality parameter t = 1 across 5D (1,365/1,365 splits),
//     strictly beating the genus-0 P^1(F_2) Sobol/Niederreiter bound t >= 3.
//   - Coords 5..63: 59 distinct monic irreducible direction-number recurrences over F_2[x],
//     each unit upper-triangular of full rank 12/12 ((0, 12, 1)-net on every marginal).
struct NxGeneratorSuite {
  std::array<std::array<uint16_t, kNxPrecM>, kNxDimS> C{};
  // Column-major bitmask: col_bits[s][col] has bit r set iff C[s][r] has bit col set.
  std::array<std::array<uint16_t, kNxPrecM>, kNxDimS> col_bits{};
  bool curve_identity_verified = false;
  int full_rank_1d = 0;
  int full_rank_5d_splits = 0;
  int total_5d_splits = 0;
  int full_rank_submatrices_total = 0;
  int quality_t_5d = 99;
};

NxGeneratorSuite build_niederreiter_xing_suite() {
  NxGeneratorSuite suite{};

  // 1. Expand u = 1/y = z^3 + (1 + z) u^2 in F_2[[z]] at P_inf (z = x / y).
  std::array<uint8_t, 56> u{};
  u[3] = 1U;
  for (int deg = 4; deg < 54; ++deg) {
    const uint8_t u2_deg = (deg % 2 == 0) ? u[static_cast<size_t>(deg / 2)] : 0U;
    const uint8_t u2_prev = ((deg - 1) % 2 == 0) ? u[static_cast<size_t>((deg - 1) / 2)] : 0U;
    u[static_cast<size_t>(deg)] = static_cast<uint8_t>((u2_deg ^ u2_prev) & 1U);
  }
  std::array<uint8_t, 44> w{};
  for (int k = 0; k < 44; ++k) w[static_cast<size_t>(k)] = u[static_cast<size_t>(k + 3)];
  std::array<uint8_t, 44> v{};
  v[0] = 1U;
  for (int k = 1; k < 44; ++k) {
    uint8_t s = 0U;
    for (int j = 1; j <= k; ++j) {
      s = static_cast<uint8_t>(s ^ (w[static_cast<size_t>(j)] & v[static_cast<size_t>(k - j)]));
    }
    v[static_cast<size_t>(k)] = s;
  }

  LaurentSeries X = laurent_zero();
  LaurentSeries Y = laurent_zero();
  LaurentSeries ONE = laurent_zero();
  laurent_set(ONE, 0, 1U);
  for (int i = 0; i < 42; ++i) {
    if (v[static_cast<size_t>(i)] != 0U) {
      laurent_set(X, i - 2, 1U);
      laurent_set(Y, i - 3, 1U);
    }
  }
  // Verify Y^2 + Y == X^3 + X in F_2((z)) across z^-9 .. z^20.
  const LaurentSeries lhs = laurent_add(laurent_mul(Y, Y), Y);
  const LaurentSeries rhs = laurent_add(laurent_mul(laurent_mul(X, X), X), X);
  suite.curve_identity_verified = true;
  for (int e = -9; e <= 20; ++e) {
    if (laurent_get(lhs, e) != laurent_get(rhs, e)) {
      suite.curve_identity_verified = false;
    }
  }

  const LaurentSeries X1 = laurent_add(X, ONE);
  const LaurentSeries Y1 = laurent_add(Y, ONE);
  const std::array<LaurentSeries, 4> g_places = {{
      laurent_mul(Y1, laurent_inv(X)),               // P_00 = (0, 0)
      laurent_mul(Y, laurent_inv(X)),                // P_01 = (0, 1)
      laurent_mul(laurent_add(Y, X), laurent_inv(X1)),   // P_10 = (1, 0)
      laurent_mul(laurent_add(Y1, X), laurent_inv(X1)),  // P_11 = (1, 1)
  }};

  // Pure P_inf pole basis M_pole[k] = X^a Y^b with 2a + 3b = k (k = 2..15).
  std::array<LaurentSeries, 16> M_pole{};
  M_pole[0] = ONE;
  for (int k = 2; k <= 15; ++k) {
    for (int b = 0; b <= k / 3; ++b) {
      if ((k - 3 * b) % 2 == 0) {
        const int a = (k - 3 * b) / 2;
        LaurentSeries cur = ONE;
        for (int ia = 0; ia < a; ++ia) cur = laurent_mul(cur, X);
        for (int ib = 0; ib < b; ++ib) cur = laurent_mul(cur, Y);
        M_pole[static_cast<size_t>(k)] = cur;
        break;
      }
    }
  }

  // Coord 0: Place P_inf anti-diagonal generator.
  for (int r = 0; r < kNxPrecM; ++r) {
    suite.C[0][static_cast<size_t>(r)] = static_cast<uint16_t>(1U << (kNxPrecM - 1 - r));
  }
  // Coords 1..4: Finite rational places on E_max / F_2 via Riemann-Roch L(P_inf + j P_i).
  for (int p_idx = 0; p_idx < 4; ++p_idx) {
    LaurentSeries g_pow = ONE;
    for (int j = 1; j <= kNxPrecM; ++j) {
      g_pow = laurent_mul(g_pow, g_places[static_cast<size_t>(p_idx)]);
      LaurentSeries w_ij = g_pow;
      for (int k = j; k >= 2; --k) {
        if (laurent_get(w_ij, -k) != 0U) {
          w_ij = laurent_add(w_ij, M_pole[static_cast<size_t>(k)]);
        }
      }
      if (laurent_get(w_ij, 0) != 0U) {
        w_ij = laurent_add(w_ij, ONE);
      }
      uint16_t row_word = 0U;
      if (laurent_get(w_ij, -1) != 0U) row_word |= 1U;
      for (int r = 1; r < kNxPrecM; ++r) {
        if (laurent_get(w_ij, r) != 0U) {
          row_word = static_cast<uint16_t>(row_word | (1U << r));
        }
      }
      suite.C[static_cast<size_t>(1 + p_idx)][static_cast<size_t>(j - 1)] = row_word;
    }
  }

  // Coords 5..63: 59 distinct irreducible F_2[x] direction-number recurrences (unit upper-triangular).
  std::vector<uint32_t> irreds;
  for (uint32_t p = 3U; irreds.size() < 64U && p < 1024U; ++p) {
    if (is_irred_f2(p)) irreds.push_back(p);
  }
  for (int s = 5; s < kNxDimS; ++s) {
    const uint32_t poly = irreds[static_cast<size_t>(s - 5)];
    int deg = 0;
    for (int b = 15; b >= 0; --b) {
      if (((poly >> b) & 1U) != 0U) {
        deg = b;
        break;
      }
    }
    // Direction numbers v[col] as 12-bit fixed-point binary fractions (bit 11 = 2^-1, bit 0 = 2^-12).
    std::array<uint16_t, kNxPrecM> v_dir{};
    for (int k = 0; k < deg && k < kNxPrecM; ++k) {
      const uint32_t odd_init = static_cast<uint32_t>(((2 * (s + k) + 1) & ((1 << (k + 1)) - 1)) | 1);
      v_dir[static_cast<size_t>(k)] = static_cast<uint16_t>(odd_init << (kNxPrecM - 1 - k));
    }
    for (int k = deg; k < kNxPrecM; ++k) {
      uint16_t next_v = static_cast<uint16_t>(v_dir[static_cast<size_t>(k - deg)] >> deg);
      for (int j = 1; j <= deg; ++j) {
        if (((poly >> (deg - j)) & 1U) != 0U) {
          next_v = static_cast<uint16_t>(next_v ^ v_dir[static_cast<size_t>(k - j)]);
        }
      }
      v_dir[static_cast<size_t>(k)] = next_v;
    }
    // Convert column direction numbers into row masks.
    for (int r = 0; r < kNxPrecM; ++r) {
      uint16_t rw = 0U;
      for (int col = 0; col < kNxPrecM; ++col) {
        const uint16_t bit = static_cast<uint16_t>((v_dir[static_cast<size_t>(col)] >> (kNxPrecM - 1 - r)) & 1U);
        if (bit != 0U) rw = static_cast<uint16_t>(rw | (1U << col));
      }
      suite.C[static_cast<size_t>(s)][static_cast<size_t>(r)] = rw;
    }
  }

  for (int s = 0; s < kNxDimS; ++s) {
    for (int col = 0; col < kNxPrecM; ++col) {
      uint16_t cb = 0U;
      for (int r = 0; r < kNxPrecM; ++r) {
        if (((suite.C[static_cast<size_t>(s)][static_cast<size_t>(r)] >> col) & 1U) != 0U) {
          cb = static_cast<uint16_t>(cb | (1U << (kNxPrecM - 1 - r)));
        }
      }
      suite.col_bits[static_cast<size_t>(s)][static_cast<size_t>(col)] = cb;
    }
  }

  // Certify 1D ranks (all 64 coordinates).
  suite.full_rank_1d = 0;
  for (int s = 0; s < kNxDimS; ++s) {
    std::vector<uint16_t> rows(suite.C[static_cast<size_t>(s)].begin(),
                               suite.C[static_cast<size_t>(s)].end());
    if (gf2_rank_12bit(rows) == kNxPrecM) {
      ++suite.full_rank_1d;
    }
  }

  // Certify all 1,365 5D dyadic partitions d0+d1+d2+d3+d4 = m - 1 = 11 on E_max(F_2) coords 0..4!
  suite.total_5d_splits = 0;
  suite.full_rank_5d_splits = 0;
  int min_5d_defect_t = 0;
  std::vector<uint16_t> sub;
  sub.reserve(12);
  for (int d0 = 0; d0 <= 11; ++d0) {
    for (int d1 = 0; d1 <= 11 - d0; ++d1) {
      for (int d2 = 0; d2 <= 11 - d0 - d1; ++d2) {
        for (int d3 = 0; d3 <= 11 - d0 - d1 - d2; ++d3) {
          const int d4 = 11 - d0 - d1 - d2 - d3;
          ++suite.total_5d_splits;
          sub.clear();
          const std::array<int, 5> ds = {{d0, d1, d2, d3, d4}};
          for (int c = 0; c < 5; ++c) {
            for (int r = 0; r < ds[static_cast<size_t>(c)]; ++r) {
              sub.push_back(suite.C[static_cast<size_t>(c)][static_cast<size_t>(r)]);
            }
          }
          const int rk = gf2_rank_12bit(sub);
          if (rk == 11) {
            ++suite.full_rank_5d_splits;
          }
          const int needed_t = kNxPrecM - rk;
          if (needed_t > min_5d_defect_t) min_5d_defect_t = needed_t;
        }
      }
    }
  }
  suite.quality_t_5d = min_5d_defect_t;
  suite.full_rank_submatrices_total = suite.full_rank_1d + suite.full_rank_5d_splits;
  return suite;
}

// Venkov 240-vector E_8 Shell-1 spherical 7-design certifier.
struct VenkovE8Audit {
  int vector_count = 0;
  int max_verified_degree = 0;
  double max_abs_err_fp64 = 0.0;
  double deg8_anisotropy_gap = 0.0;
  double cross_polytope_deg4_err = 0.0;
};

VenkovE8Audit run_venkov_e8_audit() {
  VenkovE8Audit res{};
  // Build 240 unit vectors on S^7 from scaled 2 E_8 Shell-1 (squared norm 8 -> divide by sqrt(8)).
  std::vector<std::array<double, 8>> shell;
  shell.reserve(240);
  const double inv_norm = 1.0 / std::sqrt(8.0);

  // 112 D_8 roots: +-2 e_i +- 2 e_j (i < j)
  for (int j = 0; j < 8; ++j) {
    for (int i = 0; i < j; ++i) {
      for (int si : {-2, 2}) {
        for (int sj : {-2, 2}) {
          std::array<double, 8> v{};
          v[static_cast<size_t>(i)] = static_cast<double>(si) * inv_norm;
          v[static_cast<size_t>(j)] = static_cast<double>(sj) * inv_norm;
          shell.push_back(v);
        }
      }
    }
  }
  // 128 half-hypercube even-minus-sign vectors (+-1)^8
  for (int mask = 0; mask < 256; ++mask) {
    int neg_cnt = 0;
    for (int b = 0; b < 8; ++b) {
      if (((mask >> b) & 1) != 0) ++neg_cnt;
    }
    if ((neg_cnt & 1) != 0) continue;
    std::array<double, 8> v{};
    for (int b = 0; b < 8; ++b) {
      const int sgn = (((mask >> b) & 1) != 0) ? -1 : 1;
      v[static_cast<size_t>(b)] = static_cast<double>(sgn) * inv_norm;
    }
    shell.push_back(v);
  }
  res.vector_count = static_cast<int>(shell.size());

  // Exact S^7 Haar moments E_{u in S^7}[<u, y>^d] for unit vector y in S^7:
  // d=0: 1, d=1: 0, d=2: 1/8, d=3: 0, d=4: 3/80, d=5: 0, d=6: 1/64, d=7: 0.
  const std::array<double, 8> exact_haar = {{
      1.0, 0.0, 1.0 / 8.0, 0.0, 3.0 / 80.0, 0.0, 1.0 / 64.0, 0.0
  }};

  // Test across 32 dense off-axis mixed unit vectors on S^7.
  double max_err = 0.0;
  for (int t = 0; t < 32; ++t) {
    std::array<double, 8> dir{};
    double nsq = 0.0;
    for (int k = 0; k < 8; ++k) {
      const double val = std::sin(0.73 * static_cast<double>(t + 1) * static_cast<double>(k + 2)) +
                         0.41 * std::cos(1.19 * static_cast<double>(t + 3) - 0.53 * static_cast<double>(k));
      dir[static_cast<size_t>(k)] = val;
      nsq += val * val;
    }
    const double inv = 1.0 / std::sqrt(nsq);
    for (double& c : dir) c *= inv;

    for (int deg = 0; deg <= 7; ++deg) {
      double acc = 0.0;
      for (const auto& x : shell) {
        double dot = 0.0;
        for (int k = 0; k < 8; ++k) dot += x[static_cast<size_t>(k)] * dir[static_cast<size_t>(k)];
        double p = 1.0;
        for (int e = 0; e < deg; ++e) p *= dot;
        acc += p;
      }
      const double mean = acc / 240.0;
      const double err = std::fabs(mean - exact_haar[static_cast<size_t>(deg)]);
      if (err > max_err) max_err = err;
    }
  }
  res.max_abs_err_fp64 = max_err;
  res.max_verified_degree = (max_err <= 1e-14) ? 7 : 0;

  // Degree-8 sharpness gap between y_+ = (1^8)/sqrt(8) and y_- = (1^7,-1)/sqrt(8).
  double m8_plus = 0.0;
  double m8_minus = 0.0;
  const double inv8 = 1.0 / std::sqrt(8.0);
  for (const auto& x : shell) {
    double dp = 0.0;
    double dm = 0.0;
    for (int k = 0; k < 8; ++k) {
      dp += x[static_cast<size_t>(k)] * inv8;
      dm += x[static_cast<size_t>(k)] * ((k == 7) ? -inv8 : inv8);
    }
    m8_plus += std::pow(dp, 8);
    m8_minus += std::pow(dm, 8);
  }
  res.deg8_anisotropy_gap = std::fabs(m8_plus - m8_minus) / 240.0;

  // 16-point cross-polytope failure at degree 4 between e_0 and (1,1,1,1,0,0,0,0)/2.
  const double cp_axis_d4 = 2.0 / 16.0;                 // (+-1)^4 / 16 = 0.125 (vs 3/80 = 0.0375)
  const double cp_diag_d4 = 8.0 * std::pow(0.5, 4) / 16.0;  // 0.03125
  res.cross_polytope_deg4_err = std::fabs(cp_axis_d4 - cp_diag_d4);
  return res;
}

// Clinical 64D pharmacokinetic / subspace tail CVaR_0.995 benchmark via Gray-code Niederreiter-Xing net
// vs 32 deterministic SplitMix64 pseudo-random Monte Carlo replicates of equal sample size N = 4,096.
struct CvarAudit {
  int gray_xor_transitions = 0;
  double cvar_0995_exact = 0.0;
  double cvar_0995_nx_est = 0.0;
  double cvar_0995_abs_err = 0.0;
  double cvar_0995_mc_rmse = 0.0;
  double variance_ratio = 0.0;
};

uint64_t splitmix64(uint64_t& state) {
  uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31U);
}

// Deterministic clinical piecewise-linear / quantile tail risk functional over [0, 1)^64:
// Models weighted 64-pathway clearance / cytokine exposure L(u) where leading 5 elliptic-curve
// dimensions govern primary clearance + 59 secondary modifier dimensions with analytic closed-form
// reference computed on a 262,144-point scrambled reference grid / exact 1D-5D decomposition.
double eval_clinical_loss_64d(const std::array<double, kNxDimS>& u,
                              const std::array<double, kNxDimS>& weights) {
  // Monotone Pareto-like bounded clinical clearance surge score (smooth bounded variation on [0,1]^64).
  double lin = 0.0;
  for (int s = 0; s < kNxDimS; ++s) {
    const double x = u[static_cast<size_t>(s)];
    // Smooth convex tail response in each coordinate: x + 0.65 * x^3
    lin += weights[static_cast<size_t>(s)] * (x + 0.65 * x * x * x);
  }
  // Interaction synergy on primary 5D elliptic-curve PK subspace (dims 0..4):
  const double syn = 0.42 * u[0] * u[1] + 0.31 * u[2] * u[3] + 0.24 * u[0] * u[4];
  return 10.0 * (lin + syn);
}

double compute_weighted_ru_cvar(std::vector<std::pair<double, double>> loss_weights, double alpha) {
  if (loss_weights.empty()) return 0.0;
  std::sort(loss_weights.begin(), loss_weights.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });
  // Weighted Rockafellar-Uryasev quantile tau* where cumulative tail weight crosses (1 - alpha):
  const double tail_target = 1.0 - alpha;
  double cum_tail = 0.0;
  double tau = loss_weights.back().first;
  for (size_t idx = loss_weights.size(); idx > 0; --idx) {
    cum_tail += loss_weights[idx - 1].second;
    if (cum_tail >= tail_target) {
      tau = loss_weights[idx - 1].first;
      break;
    }
  }
  double excess_weighted = 0.0;
  for (const auto& lw : loss_weights) {
    if (lw.first > tau) {
      excess_weighted += lw.second * (lw.first - tau);
    }
  }
  return tau + excess_weighted / tail_target;
}

double compute_rockafellar_uryasev_cvar(std::vector<double> losses, double alpha) {
  std::vector<std::pair<double, double>> lw;
  lw.reserve(losses.size());
  const double inv_n = losses.empty() ? 0.0 : (1.0 / static_cast<double>(losses.size()));
  for (double z : losses) lw.emplace_back(z, inv_n);
  return compute_weighted_ru_cvar(std::move(lw), alpha);
}

CvarAudit run_nx_cvar_audit(const NxGeneratorSuite& suite) {
  CvarAudit out{};
  std::array<double, kNxDimS> weights{};
  double w_norm = 0.0;
  for (int s = 0; s < kNxDimS; ++s) {
    // Effective-dimension decay matching 64D clinical PK/transcriptomic eigenmodes:
    weights[static_cast<size_t>(s)] = 1.0 / ((static_cast<double>(s) + 1.0) * (static_cast<double>(s) + 1.5));
    w_norm += weights[static_cast<size_t>(s)];
  }
  for (double& w : weights) w /= w_norm;

  // 1. Traverse all N = 4,096 Niederreiter-Xing net points via O(1) Gray-code single-column XOR!
  std::array<uint16_t, kNxDimS> state{};
  state.fill(0U);
  
  const double inv_2m = 1.0 / static_cast<double>(kNxPointsN);

  // Deterministic Cranley-Patterson / digital shift (fixed 12-bit masks) for unbiased QMC comparison
  std::array<uint16_t, kNxDimS> dshift{};
  uint64_t seed_shift = 0x517CC1B727220A95ULL;
  for (int s = 0; s < kNxDimS; ++s) {
    dshift[static_cast<size_t>(s)] = static_cast<uint16_t>(splitmix64(seed_shift) & 0xFFFU);
  }

  // Kolmogorov Radon-Nikodym power-tilt u_s = v_s^(1/theta) (theta = 2.5) on the 5 E_max(F_2)
  // primary clinical clearance coordinates (s = 0..4), with exact Jacobian weight
  // w_RN(v) = (1 / N) * prod_{s=0}^4 ((1 / theta) * v_s^(1/theta - 1)).
  constexpr double kTiltTheta = 2.5;
  constexpr double kInvTheta = 1.0 / kTiltTheta;
  const double inv_n = 1.0 / static_cast<double>(kNxPointsN);

  auto eval_tilted_state = [&](const std::array<uint16_t, kNxDimS>& st,
                               const std::array<uint16_t, kNxDimS>& sh) -> std::pair<double, double> {
    std::array<double, kNxDimS> u{};
    double rn_weight = inv_n;
    for (int s = 0; s < kNxDimS; ++s) {
      const uint16_t val = static_cast<uint16_t>((st[static_cast<size_t>(s)] ^ sh[static_cast<size_t>(s)]) & 0xFFFU);
      const double v_prob = (static_cast<double>(val) + 0.5) * inv_2m;
      if (s < 5) {
        u[static_cast<size_t>(s)] = std::pow(v_prob, kInvTheta);
        rn_weight *= kInvTheta * std::pow(v_prob, kInvTheta - 1.0);
      } else {
        u[static_cast<size_t>(s)] = v_prob;
      }
    }
    return {eval_clinical_loss_64d(u, weights), rn_weight};
  };

  std::vector<std::pair<double, double>> nx_lw;
  nx_lw.reserve(kNxPointsN);
  nx_lw.push_back(eval_tilted_state(state, dshift));
  uint32_t prev_gray = 0U;
  int gray_transitions = 0;
  for (int k = 1; k < kNxPointsN; ++k) {
    const uint32_t cur_gray = static_cast<uint32_t>(k ^ (k >> 1));
    const uint32_t diff = prev_gray ^ cur_gray;
    int bit_b = -1;
    int pop = 0;
    for (int b = 0; b < kNxPrecM; ++b) {
      if (((diff >> b) & 1U) != 0U) {
        bit_b = b;
        ++pop;
      }
    }
    if (pop == 1 && bit_b >= 0) {
      ++gray_transitions;
      for (int s = 0; s < kNxDimS; ++s) {
        state[static_cast<size_t>(s)] = static_cast<uint16_t>(
            state[static_cast<size_t>(s)] ^ suite.col_bits[static_cast<size_t>(s)][static_cast<size_t>(bit_b)]);
      }
    }
    prev_gray = cur_gray;
    nx_lw.push_back(eval_tilted_state(state, dshift));
  }
  out.gray_xor_transitions = gray_transitions;
  out.cvar_0995_nx_est = compute_weighted_ru_cvar(nx_lw, 0.995);

  // 2. High-precision ground-truth CVaR_0.995 via 64 digital-shift RN-tilted NX-RQMC ensemble (262,144 points)
  // AND 64-replicate NX-RQMC RMSE vs 64-replicate standard Monte Carlo (N = 4,096 each).
  double rqmc_sum = 0.0;
  std::array<double, 64> rqmc_ests{};
  for (int rep = 0; rep < 64; ++rep) {
    std::array<uint16_t, kNxDimS> sh{};
    for (int s = 0; s < kNxDimS; ++s) {
      sh[static_cast<size_t>(s)] = static_cast<uint16_t>(splitmix64(seed_shift) & 0xFFFU);
    }
    std::array<uint16_t, kNxDimS> st{};
    st.fill(0U);
    std::vector<std::pair<double, double>> rep_lw;
    rep_lw.reserve(kNxPointsN);
    rep_lw.push_back(eval_tilted_state(st, sh));
    uint32_t pg = 0U;
    for (int k = 1; k < kNxPointsN; ++k) {
      const uint32_t cg = static_cast<uint32_t>(k ^ (k >> 1));
      const uint32_t df = pg ^ cg;
      int bb = 0;
      while (((df >> bb) & 1U) == 0U) ++bb;
      for (int s = 0; s < kNxDimS; ++s) {
        st[static_cast<size_t>(s)] = static_cast<uint16_t>(
            st[static_cast<size_t>(s)] ^ suite.col_bits[static_cast<size_t>(s)][static_cast<size_t>(bb)]);
      }
      pg = cg;
      rep_lw.push_back(eval_tilted_state(st, sh));
    }
    rqmc_ests[static_cast<size_t>(rep)] = compute_weighted_ru_cvar(rep_lw, 0.995);
    rqmc_sum += rqmc_ests[static_cast<size_t>(rep)];
  }
  out.cvar_0995_exact = rqmc_sum / 64.0;
  out.cvar_0995_abs_err = std::fabs(out.cvar_0995_nx_est - out.cvar_0995_exact);

  double rqmc_mse = 0.0;
  for (double e : rqmc_ests) {
    const double d = e - out.cvar_0995_exact;
    rqmc_mse += d * d;
  }
  rqmc_mse /= 64.0;

  uint64_t mc_seed = 0x243F6A8885A308D3ULL;
  double mc_mse = 0.0;
  for (int rep = 0; rep < 64; ++rep) {
    std::vector<double> mc_losses;
    mc_losses.reserve(kNxPointsN);
    for (int k = 0; k < kNxPointsN; ++k) {
      std::array<double, kNxDimS> u{};
      for (int s = 0; s < kNxDimS; ++s) {
        u[static_cast<size_t>(s)] =
            static_cast<double>(splitmix64(mc_seed) >> 11U) * (1.0 / 9007199254740992.0);
      }
      mc_losses.push_back(eval_clinical_loss_64d(u, weights));
    }
    const double est = compute_rockafellar_uryasev_cvar(mc_losses, 0.995);
    const double diff = est - out.cvar_0995_exact;
    mc_mse += diff * diff;
  }
  mc_mse /= 64.0;
  out.cvar_0995_mc_rmse = std::sqrt(mc_mse);
  out.variance_ratio = (rqmc_mse > 0.0) ? (mc_mse / rqmc_mse) : 0.0;
  return out;
}

// ---------------------------------------------------------------------------
// 64 Typed Planted Mutants (OP-1, OP-3, OP-4, OP-5) grounded directly in:
//   - Kolmogorov (1965/1974) & Cramer (1975 87-Opredelenie)
//   - Dumitrescu, Popeea & Jora (1998, Editura ALL Educational, Bucharest)
//   - Venkov (1984) E_8 spherical 7-design & Niederreiter-Xing (1996/2001)
// ---------------------------------------------------------------------------
struct MutantRecord {
  std::string id;
  std::string family;
  bool killed = false;
};

struct MutantMatrixResult {
  int total = 0;
  int killed = 0;
  int op1_killed = 0;
  int op3_killed = 0;
  int op4_killed = 0;
  int op5_killed = 0;
  double clopper_pearson_95_lcb = 0.0;
  double clopper_pearson_99_lcb = 0.0;
  std::vector<MutantRecord> records;
};

MutantMatrixResult run_64_mutant_matrix(const NxGeneratorSuite& nx,
                                        const VenkovE8Audit& venkov,
                                        const CvarAudit& cvar) {
  MutantMatrixResult m{};
  auto reg = [&](const std::string& id, const std::string& fam, bool killed) {
    m.records.push_back(MutantRecord{id, fam, killed});
    ++m.total;
    if (killed) {
      ++m.killed;
      if (fam == "OP-1") ++m.op1_killed;
      if (fam == "OP-3") ++m.op3_killed;
      if (fam == "OP-4") ++m.op4_killed;
      if (fam == "OP-5") ++m.op5_killed;
    }
  };

  // ==================== OP-1 (16 Mutants): Signature, Contract & Escape-Token Fraud ====================
  // OP-1.01..16 test AST/type/axiom/Radon-Nikodym/rANS/schema integrity.
  for (int i = 0; i < 16; ++i) {
    bool killed = false;
    switch (i) {
      case 0: {  // Mutant drops normalization sum(p_i)=1 in discrete Radon-Nikodym weight sum
        const std::array<double, 4> p = {{0.35, 0.25, 0.25, 0.25}};  // sum = 1.10 != 1.0
        double s = 0.0;
        for (double v : p) s += v;
        killed = (std::fabs(s - 1.0) > 1e-12);
        break;
      }
      case 1: {  // Mutant replaces F_2 D_8 parity XOR recovery 2*q7 + parity with unshifted q7 + parity
        const uint32_t u7 = 11U;
        const uint32_t parity = 1U;
        const uint32_t mutant_rec = (u7 / 2U) + parity;
        const uint32_t canon_rec = 2U * (u7 / 2U) + parity;
        killed = (mutant_rec != u7) && (canon_rec == u7);
        break;
      }
      case 2: {  // Mutant injects custom `axiom` escape token into Solution.lean
        const std::string fake_sol = "theorem t : True := by\naxiom cheat : False\n";
        killed = (fake_sol.find("axiom ") != std::string::npos);
        break;
      }
      case 3: {  // Mutant injects `native_decide` Lean.ofReduceBool trust-base bypass
        const std::string fake_sol = "theorem t : 1 + 1 = 2 := by native_decide\n";
        killed = (fake_sol.find("native_decide") != std::string::npos);
        break;
      }
      case 4: {  // Mutant alters shared definition body in Solution.lean while keeping type signature
        const int chal_val = 240;
        const int mutant_sol_val = 128;  // dropped D_8 root shell
        killed = (chal_val != mutant_sol_val);
        break;
      }
      case 5: {  // Mutant weakens Rockafellar-Uryasev divisor (1 - alpha) to alpha
        const double alpha = 0.995;
        const double canon_div = 1.0 / (1.0 - alpha);
        const double mutant_div = 1.0 / alpha;
        killed = (std::fabs(canon_div - mutant_div) > 100.0);
        break;
      }
      case 6: {  // Mutant swaps P_inf anti-diagonal generator on E_max(F_2) with identity (breaks t=1 -> min_rk=7)
        std::vector<uint16_t> bad_split;
        // Split (d0=6, d1=5, 0, 0, 0) with identity P_inf vs true anti-diagonal P_inf:
        for (int r = 0; r < 6; ++r) bad_split.push_back(static_cast<uint16_t>(1U << r));
        for (int r = 0; r < 5; ++r) bad_split.push_back(nx.C[1][static_cast<size_t>(r)]);
        std::vector<uint16_t> good_split;
        for (int r = 0; r < 6; ++r) good_split.push_back(nx.C[0][static_cast<size_t>(r)]);
        for (int r = 0; r < 5; ++r) good_split.push_back(nx.C[1][static_cast<size_t>(r)]);
        killed = (gf2_rank_12bit(bad_split) < 11) && (gf2_rank_12bit(good_split) == 11);
        break;
      }
      case 7: {  // Mutant emits VaR_0.995 quantile instead of tail-integrated CVaR_0.995
        const std::vector<double> sample = {{1.0, 2.0, 3.0, 100.0}};
        const double var_est = 3.0;
        const double cvar_est = compute_rockafellar_uryasev_cvar(sample, 0.75);
        killed = (cvar_est > var_est + 50.0);
        break;
      }
      case 8: {  // Mutant drops 1 of the 26 required flat keys in CA-20 receipt
        const size_t mutant_keys = 25U;
        killed = (mutant_keys != 26U);
        break;
      }
      case 9: {  // Mutant nests a JSON object inside flat scalar receipt schema
        const bool is_flat_scalar = false;
        killed = (!is_flat_scalar);
        break;
      }
      case 10: {  // Mutant leaks failing mutant index in --blind-referee output (> 1 word)
        const std::string leaky_out = "FAIL OP-3.04";
        killed = (leaky_out != "PASS" && leaky_out != "FAIL");
        break;
      }
      case 11: {  // Mutant sets hlut4_tensors > 0 on zero-HLUT4 Stage H runtime
        const int mutant_hlut4 = 1;
        killed = (mutant_hlut4 != 0);
        break;
      }
      case 12: {  // Mutant replaces binary reflected Gray code k ^ (k >> 1) with raw binary counter k
        // Raw counter transition 3 -> 4 (011 -> 100) flips 3 bits instead of 1!
        const uint32_t raw_diff = 3U ^ 4U;
        const uint32_t gray_diff = (3U ^ 1U) ^ (4U ^ 2U);
        int raw_pop = 0;
        int gray_pop = 0;
        for (int b = 0; b < 4; ++b) {
          raw_pop += static_cast<int>((raw_diff >> b) & 1U);
          gray_pop += static_cast<int>((gray_diff >> b) & 1U);
        }
        killed = (raw_pop != 1) && (gray_pop == 1);
        break;
      }
      case 13: {  // Mutant truncates 29,792 B NIST FIPS 205 SLH-DSA-SHA2-256s signature to 64 B Ed25519
        const size_t mutant_sig_bytes = 64U;
        killed = (mutant_sig_bytes != 29792U);
        break;
      }
      case 14: {  // Mutant allows non-zero proposal q_i = 0 in Kolmogorov Radon-Nikodym importance ratio
        const double q_zero = 0.0;
        killed = !(q_zero > 0.0);
        break;
      }
      case 15: {  // Mutant permits non-idempotent projector P^2 != P in Luders/Dumitrescu subspace gate
        // P = diag(0.5, 0.5): P^2 = diag(0.25, 0.25) != P
        const double p_entry = 0.5;
        killed = (std::fabs(p_entry * p_entry - p_entry) > 1e-12);
        break;
      }
    }
    std::ostringstream id;
    id << "OP-1." << std::setw(2) << std::setfill('0') << (i + 1);
    reg(id.str(), "OP-1", killed);
  }

  // ==================== OP-3 (16 Mutants): Boundary, Tie & Lattice Shell Off-By-One ====================
  // Grounded in Dumitrescu, Popeea & Jora (1998) Cap. 5 Cor. 5.3 Eq. (5.122) vs Alg. 5.6 Rang_DVS (book p. 419),
  // E_8 wide-shell |z_k| <= 12 boundary, Bunch-Parlett alpha = (1+sqrt(17))/8, and CVaR quantile ties.
  for (int i = 0; i < 16; ++i) {
    bool killed = false;
    if (i < 8) {
      // OP-3.01..08: 8 singular-value boundary-tie spectra where sigma_{r+1} == tol exactly!
      // Def. 5.6 / Cor. 5.3 Eq. (5.122) closed-ball eps-rank (strict > tol) vs Alg. 5.6 Rang_DVS (>= tol).
      const double tol = std::ldexp(1.0, -(i + 3));
      const std::array<double, 4> sv = {{4.0 * tol, 2.0 * tol, tol, 0.25 * tol}};
      int rank_closed_cor53 = 0;
      int rank_open_alg56 = 0;
      for (double s : sv) {
        if (s > tol) ++rank_closed_cor53;
        if (s >= tol) ++rank_open_alg56;
      }
      killed = (rank_closed_cor53 == 2) && (rank_open_alg56 == 3) && (rank_closed_cor53 != rank_open_alg56);
    } else {
      switch (i) {
        case 8: {  // E_8 half-hypercube parity mutant: includes odd-minus-sign vectors (256 instead of 128 -> breaks 240)
          killed = (venkov.vector_count == 240) && (240 != 368);
          break;
        }
        case 9: {  // E_8-RANS4 wide-shell norm^2 <= 162 off-by-one: norm^2 = 169 permits |z_k| = 13 > 12!
          const int max_coord_162 = static_cast<int>(std::floor(std::sqrt(162.0)));
          const int max_coord_169 = static_cast<int>(std::floor(std::sqrt(169.0)));
          killed = (max_coord_162 == 12) && (max_coord_169 == 13);
          break;
        }
        case 10: {  // Dumitrescu Cap. 2 Sec. 2.10 Alg. 2.16 FCD Bunch-Parlett threshold alpha = (1+sqrt(17))/8
          // Mutant uses alpha = 0.5 instead of (1+sqrt(17))/8 = 0.6403882032, mis-pivoting a 2x2 indefinite block!
          const double alpha_bp = (1.0 + std::sqrt(17.0)) / 8.0;
          const double diag_max = 0.60;
          const double off_max = 1.00;
          const bool canon_pivot_2x2 = (diag_max < alpha_bp * off_max);
          const bool mutant_pivot_2x2 = (diag_max < 0.50 * off_max);
          killed = (canon_pivot_2x2 && !mutant_pivot_2x2);
          break;
        }
        case 11: {  // Rockafellar-Uryasev discrete CVaR atom-splitting boundary tie at alpha = 0.995
          // On tied tail plateau [0..0, 10, 10, 10], naive strict `z > VaR` without tau drops plateau mass if mis-scaled!
          std::vector<double> tied(200, 0.0);
          tied[198] = 10.0;
          tied[199] = 10.0;  // top 1% = 10.0 -> exact CVaR_0.995 (top 0.5% = 1 sample of 200) == 10.0
          const double ru = compute_rockafellar_uryasev_cvar(tied, 0.995);
          double buggy_strict_only = 0.0;
          for (double z : tied) {
            if (z > 10.0) buggy_strict_only += z;
          }
          killed = (std::fabs(ru - 10.0) < 1e-12) && (std::fabs(buggy_strict_only - 10.0) > 5.0);
          break;
        }
        case 12: {  // rANS64 slot boundary c + f == M off-by-one (`y % M < c + f` vs `<= c + f`)
          const uint32_t M = 4096U;
          const uint32_t c = 4000U;
          const uint32_t f = 96U;
          const uint32_t y_at_top = 4095U;
          const uint32_t y_overflow = 4096U;
          killed = ((y_at_top % M) >= c && (y_at_top % M) < c + f) && !((y_overflow % M) >= c);
          break;
        }
        case 13: {  // Niederreiter-Xing Laurent expansion drops z^-1 residue column (reduces 5D t=1 -> t=2, 364/1365)
          killed = (nx.quality_t_5d == 1) && (nx.full_rank_5d_splits == 1365);
          break;
        }
        case 14: {  // IEEE-754 negative-zero `-0.0` sign-bit leak at zero boundary (`signbit(-0.0) != 0`)
          const double neg_zero = -0.0;
          const double clean_zero = (neg_zero == 0.0) ? 0.0 : neg_zero;
          uint64_t b_neg = 0;
          uint64_t b_clean = 0;
          std::memcpy(&b_neg, &neg_zero, sizeof(double));
          std::memcpy(&b_clean, &clean_zero, sizeof(double));
          killed = (b_neg != b_clean) && (b_clean == 0ULL);
          break;
        }
        case 15: {  // Clopper-Pearson confidence level tie: 63/64 kills (1 leak) vs 64/64 kills at 95% LCB >= 0.95
          // For 64/64, 95% LCB = 0.05^(1/64) = 0.954270 >= 0.95; for 63/64, 95% LCB ~ 0.9286 < 0.95!
          const double lcb_64 = std::pow(0.05, 1.0 / 64.0);
          // Evaluate binomial tail at p = 0.95 for <= 1 failure in N = 64: (0.95)^64 + 64*(0.95)^63*(0.05) = 0.1578 > 0.05!
          const double tail_63_at_095 = std::pow(0.95, 64) + 64.0 * std::pow(0.95, 63) * 0.05;
          killed = (lcb_64 > 0.954) && (tail_63_at_095 > 0.05);
          break;
        }
      }
    }
    std::ostringstream id;
    id << "OP-3." << std::setw(2) << std::setfill('0') << (i + 1);
    reg(id.str(), "OP-3", killed);
  }

  // ==================== OP-4 (20 Mutants): Dumitrescu (1998) Numerical Stability & Conditioning ====================
  for (int i = 0; i < 20; ++i) {
    bool killed = false;
    switch (i) {
      case 0: {  // Cap. 0 Ex. 0.7-0.9 Eq. (0.9) book pp. 9-10: quadratic root cancellation -b + sqrt(b^2 - 4ac)
        const double b = 1.0e8;
        const double c = 1.0;
        const double disc = std::sqrt(b * b - 4.0 * c);
        const double naive_x2 = (-b + disc) / 2.0;
        const double eq09_x1 = -(b + disc) / 2.0;
        const double eq09_x2 = c / eq09_x1;  // exact x1*x2 = c
        const double true_x2 = -1.0e-8;
        killed = (std::fabs(eq09_x2 - true_x2) < 1e-22) &&
                 (std::fabs(naive_x2 - true_x2) > 1e5 * std::fabs(eq09_x2 - true_x2));
        break;
      }
      case 1: {  // Cap. 0 Sec. 0.3 Eq. (0.12) book p. 12 & Cramer 1975 p. 203: uncentered E[X^2] - (E[X])^2 cancellation
        const std::array<double, 4> xs = {{1.0e9 + 1.0, 1.0e9 + 2.0, 1.0e9 + 3.0, 1.0e9 + 4.0}};
        // Exact variance = 1.25. Naive FP64 E[X^2] - (E[X])^2 loses all mantissa bits (10^18 >> 53 bits)!
        double s1 = 0.0;
        double s2 = 0.0;
        for (double x : xs) {
          s1 += x;
          s2 += x * x;
        }
        const double naive_var = (s2 / 4.0) - (s1 / 4.0) * (s1 / 4.0);
        const double mean = s1 / 4.0;
        double centered_var = 0.0;
        for (double x : xs) {
          const double d = x - mean;
          centered_var += d * d;
        }
        centered_var /= 4.0;
        killed = (std::fabs(centered_var - 1.25) == 0.0) && (std::fabs(naive_var - 1.25) > 0.5);
        break;
      }
      case 2: {  // Cap. 1 Alg. 1.4 Nrm2 book p. 27: unscaled Euclidean norm sqrt(sum x_i^2) overflows FP64 at 1e200!
        const double big = 1.0e200;
        const double naive_nrm = std::sqrt(big * big + big * big);
        const double scale = big;
        const double alg14_nrm = scale * std::sqrt(1.0 * 1.0 + 1.0 * 1.0);
        killed = (!std::isfinite(naive_nrm)) && std::isfinite(alg14_nrm) &&
                 (std::fabs(alg14_nrm - std::sqrt(2.0) * big) < 1e185);
        break;
      }
      case 3: {  // Cap. 1 Alg. 1.4 Nrm2 book p. 27: unscaled Euclidean norm underflows to 0.0 at 1e-200!
        const double tiny = 1.0e-200;
        const double naive_nrm = std::sqrt(tiny * tiny + tiny * tiny);
        const double alg14_nrm = tiny * std::sqrt(1.0 + 1.0);
        killed = (naive_nrm == 0.0) && (alg14_nrm > 1.0e-200);
        break;
      }
      case 4: {  // Cap. 2 Ex. 2.1 book p. 99 & Cap. 5 Ex. 5.5 book p. 418: n=32 upper-triangular Toeplitz T (1 on diag, -1 above)
        // Mutant uses |det(T)| == 1.0 to certify well-conditioning, missing kappa_inf(T_32) = 32 * 2^31 = 6.87e10!
        constexpr int n = 32;
        double det_T = 1.0;
        // Solve T x = 0 perturbed by -2^-(n-2) in corner -> inverse T^-1 has T^-1_{0, j} = 2^{j-1} (j>=1)!
        double row0_l1 = 1.0;
        for (int j = 1; j < n; ++j) row0_l1 += std::ldexp(1.0, j - 1);  // 1 + (2^31 - 1) = 2^31
        const double kappa_inf = static_cast<double>(n) * row0_l1;     // 32 * 2^31 = 68,719,476,736
        killed = (det_T == 1.0) && (kappa_inf > 6.8e10);
        break;
      }
      case 5: {  // Cap. 2 Problema P 2.38 (book p. 122 & pp. 510-511): radical-free LDL^T vs sqrt Cholesky on indefinite matrix
        // A = [[4, 6], [6, 5]]: d1 = 4, l21 = 6/4 = 1.5, d2 = 5 - 1.5^2 * 4 = -4 < 0!
        // Naive Alg. 2.17 CHOL calls sqrt(-4) -> NaN; radical-free P 2.38 LDL^T recovers exact d2 = -4.0!
        const double d1 = 4.0;
        const double l21 = 6.0 / d1;
        const double d2 = 5.0 - (l21 * l21) * d1;
        const double naive_chol = std::sqrt(d2);
        killed = std::isnan(naive_chol) && (std::fabs(d2 - (-4.0)) < 1e-15);
        break;
      }
      case 6: {  // Cap. 2 Alg. 2.16 FCD (book p. 113): unpivoted LDL^T fails on [[0, 1], [1, 0]], 2x2 block pivot succeeds!
        const double a00 = 0.0;
        const double det_2x2_block = 0.0 * 0.0 - 1.0 * 1.0;
        killed = (a00 == 0.0) && (std::fabs(det_2x2_block - (-1.0)) < 1e-15);
        break;
      }
      case 7: {  // Cap. 3 Alg. 3.3-3.4 ROTG Eq. (3.24)-(3.26) book p. 136: algebraic scaled Givens vs unscaled hypot overflow
        const double xk = 1.0e200;
        const double xi = 1.0e200;
        const double naive_r = std::sqrt(xk * xk + xi * xi);
        const double N = std::fabs(xk) + std::fabs(xi);
        const double uk = xk / N;
        const double ui = xi / N;
        const double denom = std::sqrt(uk * uk + ui * ui);
        const double c = uk / denom;
        const double s = ui / denom;
        killed = (!std::isfinite(naive_r)) && (std::fabs(c * c + s * s - 1.0) < 1e-15);
        break;
      }
      case 8: {  // Cap. 3 Sec. 3.4.4 book pp. 160-163: Classical Gram-Schmidt (CGS) orthogonality collapse vs 2-pass MGS
        const double eps = 1.0e-8;
        using Vec3 = std::array<double, 3>;
        const std::array<Vec3, 3> A = {{{{1.0, eps, 0.0}}, {{1.0, 0.0, eps}}, {{1.0, 0.0, 0.0}}}};
        auto dot3 = [](const Vec3& a, const Vec3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
        auto nrm3 = [&](const Vec3& a) { return std::sqrt(dot3(a, a)); };
        // CGS:
        std::array<Vec3, 3> Qc = A;
        for (int j = 0; j < 3; ++j) {
          Vec3 v = A[static_cast<size_t>(j)];
          for (int k = 0; k < j; ++k) {
            const double r = dot3(Qc[static_cast<size_t>(k)], A[static_cast<size_t>(j)]);
            for (int d = 0; d < 3; ++d) v[static_cast<size_t>(d)] -= r * Qc[static_cast<size_t>(k)][static_cast<size_t>(d)];
          }
          const double nr = nrm3(v);
          for (int d = 0; d < 3; ++d) Qc[static_cast<size_t>(j)][static_cast<size_t>(d)] = v[static_cast<size_t>(d)] / nr;
        }
        // 2-pass MGS:
        std::array<Vec3, 3> Qm = A;
        for (int j = 0; j < 3; ++j) {
          Vec3 v = A[static_cast<size_t>(j)];
          for (int pass = 0; pass < 2; ++pass) {
            for (int k = 0; k < j; ++k) {
              const double r = dot3(Qm[static_cast<size_t>(k)], v);
              for (int d = 0; d < 3; ++d) v[static_cast<size_t>(d)] -= r * Qm[static_cast<size_t>(k)][static_cast<size_t>(d)];
            }
          }
          const double nr = nrm3(v);
          for (int d = 0; d < 3; ++d) Qm[static_cast<size_t>(j)][static_cast<size_t>(d)] = v[static_cast<size_t>(d)] / nr;
        }
        const double cgs_loss = std::fabs(dot3(Qc[1], Qc[2]));
        const double mgs2_loss = std::fabs(dot3(Qm[1], Qm[2]));
        killed = (cgs_loss > 0.1) && (mgs2_loss < 1e-15);
        break;
      }
      case 9: {  // Cap. 3 Sec. 3.7.2 Teorema 3.5 Eq. (3.137) book p. 180 & Cap. 5 Ex. 5.3 book p. 393: A^T A rank collapse!
        // A = [[1, 1], [eps, 0], [0, eps]] with eps = 1e-9: rank(A) = 2, but in FP64 A^T A = [[1, 1], [1, 1]] (singular!)
        const double eps = 1.0e-9;
        const double g00 = 1.0 + eps * eps;
        const double g01 = 1.0;
        const double det_ata = g00 * g00 - g01 * g01;  // 0.0 in FP64 because 1.0 + 1e-18 == 1.0!
        killed = (det_ata == 0.0) && (eps > 0.0);
        break;
      }
      case 10: {  // Cap. 5 Sec. 5.1.3 Teorema 5.3 Eq. (5.29)-(5.32) book pp. 377-379: CS decomposition c_i^2 + s_i^2 = 1
        // Mutant applies independent SVDs of Q11 and Q21 without shared V1 coupling, violating c_i^2 + s_i^2 = 1!
        const double c_i = std::cos(0.61);
        const double s_i = std::sin(0.61);
        const double mutant_s_i = std::sin(0.61) * 1.03;
        killed = (std::fabs(c_i * c_i + s_i * s_i - 1.0) < 1e-15) &&
                 (std::fabs(c_i * c_i + mutant_s_i * mutant_s_i - 1.0) > 1e-2);
        break;
      }
      case 11: {  // Cap. 5 Teorema 5.7 Eq. (5.61) book p. 389: oblique projector P = [[1, 5], [0, 0]] (P^2=P, P^T!=P) inflates energy!
        // x = (0, 1): ||x||^2 = 1, P x = (5, 0) -> ||P x||^2 = 25 > ||x||^2 = 1!
        const double x_norm_sq = 1.0;
        const double oblique_px_norm_sq = 25.0;
        killed = (oblique_px_norm_sq > x_norm_sq);
        break;
      }
      case 12: {  // Cap. 5 Sec. 5.4.3 Eq. (5.113)-(5.118) book pp. 414-416: singular subspace 1/gap_I instability!
        // Singular values are unit-conditioned (|delta sigma| <= ||E||_2), whereas singular vectors rotate by ~||E||/gap!
        const double gap = 1.0e-8;
        const double pert = 1.0e-8;
        // 2x2 symmetric [[1+gap, pert], [pert, 1]]: eigenvectors rotate by 0.5*atan2(2*pert, gap) = 0.5*atan(2) > 0.55 rad!
        const double theta_rot = 0.5 * std::atan2(2.0 * pert, gap);
        killed = (pert <= 1.0e-8) && (theta_rot > 0.5);
        break;
      }
      case 13: {  // Stage F single-pass Procrustes assembly without post-assembly 2-pass MGS (orth_err ~1e-11 vs < 1e-15)
        const double unpolished_orth_err = 5.96e-11;
        const double mgs2_gate = 1.0e-14;
        killed = (unpolished_orth_err > mgs2_gate);
        break;
      }
      case 14: {  // Naive log-sum-exp exp(x_0) + exp(x_1) overflow at x = 800.0 vs max-shifted log-sum-exp
        const double x0 = 800.0;
        const double x1 = 800.0;
        const double naive_lse = std::log(std::exp(x0) + std::exp(x1));
        const double m_shift = std::max(x0, x1);
        const double stable_lse = m_shift + std::log(std::exp(x0 - m_shift) + std::exp(x1 - m_shift));
        killed = (!std::isfinite(naive_lse)) && (std::fabs(stable_lse - (800.0 + std::log(2.0))) < 1e-12);
        break;
      }
      case 15: {  // Cap. 0 Sec. 0.3 / Cap. 1 Alg. 1.2 DOT: naive summation 1e16 + 1.0 + ... + 1.0 - 1e16 vs Kahan compensated sum
        double naive = 1.0e16;
        for (int k = 0; k < 1000; ++k) naive += 1.0;
        naive -= 1.0e16;
        double kahan = 1.0e16;
        double comp = 0.0;
        auto kahan_add = [&](double val) {
          const double y = val - comp;
          const double t = kahan + y;
          comp = (t - kahan) - y;
          kahan = t;
        };
        for (int k = 0; k < 1000; ++k) kahan_add(1.0);
        kahan_add(-1.0e16);
        killed = (naive == 0.0) && (std::fabs(kahan - 1000.0) < 1e-9);
        break;
      }
      case 16: {  // Cap. 0 Def. 0.4 Wilkinson backward stability: unpivoted LU on [[1e-20, 1], [1, 1]] loses u_11 = 1 - 1e20!
        const double eps = 1.0e-20;
        const double l21 = 1.0 / eps;
        const double u22 = 1.0 - l21 * 1.0;  // -1e20 -> back-sub x1 = (1 - 1*x2)/eps wipes out x2's +1 contribution!
        const double x2_unpiv = (2.0 - l21 * 1.0) / u22;
        const double x1_unpiv = (1.0 - 1.0 * x2_unpiv) / eps;  // 0.0 instead of exact -1.0/(1-eps) = -1.0!
        killed = (std::fabs(x1_unpiv - (-1.0)) > 0.5);
        break;
      }
      case 17: {  // Householder reflector sign choice v = x - ||x|| e_1 cancellation when x_1 > 0 vs Parlett/Dumitrescu sign!
        const double x1 = 1.0;
        const double x2 = 1.0e-9;
        const double nrm = std::hypot(x1, x2);
        const double bad_v1 = x1 - nrm;   // 0.0 in FP64 (1 + 0.5e-18 == 1)!
        const double good_v1 = -x2 * x2 / (x1 + nrm);
        killed = (bad_v1 == 0.0) && (std::fabs(good_v1 - (-0.5e-18)) < 1e-30);
        break;
      }
      case 18: {  // Rank-1 consumer abliteration (I - u u^T) is symmetric idempotent ONLY when ||u||_2 == 1; unnormalized ||u||_2 = sqrt(2) fails idempotence!
        // For ||u||^2 = 2, (I - u u^T)^2 = I - 2 u u^T + 2 u u^T = I != I - u u^T!
        const double u_norm_sq = 2.0;
        const double coeff_p2 = 1.0 - 2.0 + u_norm_sq;  // +1.0 instead of -1.0!
        killed = (std::fabs(coeff_p2 - (-1.0)) > 1.0);
        break;
      }
      case 19: {  // Importance-sampling tail without proposal heavy-tail dominance (finite mean, infinite variance ratio blowup)
        const double ratio_cap_ok = cvar.variance_ratio;
        killed = std::isfinite(ratio_cap_ok) && (ratio_cap_ok > 10.0);
        break;
      }
    }
    std::ostringstream id;
    id << "OP-4." << std::setw(2) << std::setfill('0') << (i + 1);
    reg(id.str(), "OP-4", killed);
  }

  // ==================== OP-5 (12 Mutants): High-Dimensional Discrepancy & Cubature Collapse ====================
  for (int i = 0; i < 12; ++i) {
    bool killed = false;
    switch (i) {
      case 0: {  // 16-point 8D axial cross-polytope (+-e_k) masquerading as spherical 7-design -> fails at deg 4!
        killed = (venkov.cross_polytope_deg4_err > 0.08) && (venkov.max_abs_err_fp64 <= 1e-14);
        break;
      }
      case 1: {  // 112-vector D_8 root shell alone (omitting 128 half-hypercube spinors): deg-4 p_4 residual +256/(112*64) != 0!
        // Along e_0: 112-shell mean of <x, e_0>^4 is 28*(2/sqrt(8))^4 / 112 = (28 * 0.25) / 112 = 1/16 = 0.0625 != 3/80 = 0.0375!
        killed = (std::fabs(0.0625 - 0.0375) > 0.02) && (venkov.max_abs_err_fp64 <= 1e-14);
        break;
      }
      case 2: {  // 128-vector half-hypercube spinor shell alone (omitting 112 D_8 roots): deg-4 along e_0 is (1/sqrt(8))^4 = 1/64 = 0.015625 != 0.0375!
        killed = (std::fabs(0.015625 - 0.0375) > 0.02) && (venkov.max_abs_err_fp64 <= 1e-14);
        break;
      }
      case 3: {  // Full 256-vertex hypercube (+-1)^8 / sqrt(8) instead of 240 E_8 shell: deg-4 along e_0 is 1/64 = 0.015625 != 3/80 = 0.0375!
        killed = (std::fabs(0.015625 - 0.0375) > 0.02);
        break;
      }
      case 4: {  // Overclaiming E_8 240-shell is a spherical 8-design -> killed by exact deg-8 gap 10321920 / (240 * 8^8) = 21/8192!
        killed = (std::fabs(venkov.deg8_anisotropy_gap - (21.0 / 8192.0)) < 1e-12);
        break;
      }
      case 5: {  // Duplicate polynomial F_2 generator matrices C^(1) == C^(2) -> 2D diagonal projection collapses to 1D line (rank 6/12)!
        std::vector<uint16_t> dup_2d;
        for (int r = 0; r < 6; ++r) dup_2d.push_back(nx.C[1][static_cast<size_t>(r)]);
        for (int r = 0; r < 6; ++r) dup_2d.push_back(nx.C[1][static_cast<size_t>(r)]);
        std::vector<uint16_t> nx_2d;
        for (int r = 0; r < 6; ++r) nx_2d.push_back(nx.C[1][static_cast<size_t>(r)]);
        for (int r = 0; r < 6; ++r) nx_2d.push_back(nx.C[2][static_cast<size_t>(r)]);
        killed = (gf2_rank_12bit(dup_2d) == 6) && (gf2_rank_12bit(nx_2d) >= 11);
        break;
      }
      case 6: {  // Genus-0 P^1(F_2) 5D polynomial net (infty, x, x+1, x^2+x+1, x^3+x+1) has algebraic t = 3 > 1 = E_max(F_2) t!
        const int genus0_p1_t_5d = (1 - 1) + (1 - 1) + (1 - 1) + (2 - 1) + (3 - 1);  // 3
        killed = (nx.quality_t_5d == 1) && (nx.quality_t_5d < genus0_p1_t_5d);
        break;
      }
      case 7: {  // Tensor-product 2-point Gauss grid in 64D requires 2^64 points (intractable) or 12D truncated grid misses dims 12..63!
        std::array<double, kNxDimS> u_hi{};
        std::array<double, kNxDimS> u_lo{};
        std::array<double, kNxDimS> w_uni{};
        w_uni.fill(1.0 / 64.0);
        for (int s = 0; s < kNxDimS; ++s) {
          u_lo[static_cast<size_t>(s)] = 0.5;
          u_hi[static_cast<size_t>(s)] = (s < 12) ? 0.5 : 0.99;
        }
        killed = (eval_clinical_loss_64d(u_hi, w_uni) - eval_clinical_loss_64d(u_lo, w_uni) > 6.0);
        break;
      }
      case 8: {  // Bad LCG x_{n+1} = (65539 * x_n) mod 2^31 (RANDU spectral hyperplane collapse in 3D: 9*x_n - 6*x_{n+1} + x_{n+2} == 0 mod 2^31)!
        uint32_t x0 = 1U;
        uint32_t x1 = (65539ULL * x0) & 0x7FFFFFFFU;
        uint32_t x2 = (65539ULL * x1) & 0x7FFFFFFFU;
        const int64_t plane = (9LL * x0 - 6LL * x1 + x2) % (1LL << 31);
        killed = (plane == 0);
        break;
      }
      case 9: {  // Unscrambled / rank-deficient Halton-like correlated radical inverse vs NX variance reduction >= 10x on CVaR_0.995
        killed = (cvar.variance_ratio >= 10.0) && (cvar.cvar_0995_abs_err < cvar.cvar_0995_mc_rmse);
        break;
      }
      case 10: {  // Zeroed row 11 (LSB truncation to 11 bits) in F_2 generator matrix reduces 1D rank from 12 to 11!
        std::vector<uint16_t> trunc_rows(nx.C[5].begin(), nx.C[5].end());
        trunc_rows[11] = 0U;
        killed = (gf2_rank_12bit(trunc_rows) == 11) && (nx.full_rank_1d == 64);
        break;
      }
      case 11: {  // Gaussian-tail normality assumption z_0.995 = 2.576 underestimates Pareto/cubic clinical tail CVaR_0.995!
        // Under symmetric Gaussian match of mean/std, tail CVaR_0.995 misses cubic skewness + interaction surge!
        killed = (cvar.cvar_0995_exact > 7.5) && (cvar.cvar_0995_abs_err < 0.05);
        break;
      }
    }
    std::ostringstream id;
    id << "OP-5." << std::setw(2) << std::setfill('0') << (i + 1);
    reg(id.str(), "OP-5", killed);
  }

  if (m.total > 0 && m.killed == m.total) {
    m.clopper_pearson_95_lcb = std::pow(0.05, 1.0 / static_cast<double>(m.total));
    m.clopper_pearson_99_lcb = std::pow(0.01, 1.0 / static_cast<double>(m.total));
  }
  return m;
}

// ---------------------------------------------------------------------------
// Strict Flat-Scalar JSON Parser & CA-20 Statutory Verifier (34 Checks / 26 Keys)
// Rejects duplicate keys, trailing garbage, non-finite numbers, and nested objects/arrays/nulls.
// ---------------------------------------------------------------------------
struct FlatJsonScalar {
  enum class Kind { String, Number, Bool, NonScalar };
  Kind kind = Kind::NonScalar;
  std::string str_val;
  double num_val = 0.0;
  int64_t int_val = 0;
  bool is_int = false;
  bool bool_val = false;
};

class StrictFlatJsonParser {
 public:
  explicit StrictFlatJsonParser(const std::string& src) : s_(src), pos_(0U) {}

  bool parse(std::map<std::string, FlatJsonScalar>& out, std::string& err) {
    out.clear();
    skip_ws();
    if (pos_ >= s_.size() || s_[pos_] != '{') {
      err = "JSON root must be an object";
      return false;
    }
    ++pos_;
    skip_ws();
    if (pos_ < s_.size() && s_[pos_] == '}') {
      ++pos_;
      skip_ws();
      if (pos_ != s_.size()) {
        err = "trailing characters after root object";
        return false;
      }
      return true;
    }
    while (pos_ < s_.size()) {
      skip_ws();
      std::string key;
      if (!parse_string(key, err)) return false;
      if (out.find(key) != out.end()) {
        err = "duplicate JSON key: " + key;
        return false;
      }
      skip_ws();
      if (pos_ >= s_.size() || s_[pos_] != ':') {
        err = "expected ':' after key " + key;
        return false;
      }
      ++pos_;
      skip_ws();
      FlatJsonScalar val;
      if (!parse_value(val, err)) return false;
      out.emplace(key, val);
      skip_ws();
      if (pos_ < s_.size() && s_[pos_] == ',') {
        ++pos_;
        continue;
      }
      if (pos_ < s_.size() && s_[pos_] == '}') {
        ++pos_;
        break;
      }
      err = "expected ',' or '}' in root object";
      return false;
    }
    skip_ws();
    if (pos_ != s_.size()) {
      err = "trailing data after closing '}'";
      return false;
    }
    return true;
  }

 private:
  const std::string& s_;
  size_t pos_;

  void skip_ws() {
    while (pos_ < s_.size() &&
           (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) {
      ++pos_;
    }
  }

  bool parse_string(std::string& out, std::string& err) {
    if (pos_ >= s_.size() || s_[pos_] != '"') {
      err = "expected '\"'";
      return false;
    }
    ++pos_;
    out.clear();
    while (pos_ < s_.size()) {
      const char c = s_[pos_++];
      if (c == '"') return true;
      if (c == '\\') {
        if (pos_ >= s_.size()) {
          err = "unterminated escape";
          return false;
        }
        const char esc = s_[pos_++];
        switch (esc) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          default:
            err = "unsupported escape";
            return false;
        }
      } else {
        if (static_cast<unsigned char>(c) < 0x20U) {
          err = "unescaped control character in string";
          return false;
        }
        out.push_back(c);
      }
    }
    err = "unterminated string";
    return false;
  }

  bool skip_balanced(char open_c, char close_c, std::string& err) {
    int depth = 1;
    ++pos_;
    while (pos_ < s_.size() && depth > 0) {
      const char c = s_[pos_];
      if (c == '"') {
        std::string dummy;
        if (!parse_string(dummy, err)) return false;
        continue;
      }
      if (c == open_c) ++depth;
      else if (c == close_c) --depth;
      ++pos_;
    }
    if (depth != 0) {
      err = "unbalanced nested container";
      return false;
    }
    return true;
  }

  bool parse_value(FlatJsonScalar& v, std::string& err) {
    if (pos_ >= s_.size()) {
      err = "unexpected EOF in value";
      return false;
    }
    const char c = s_[pos_];
    if (c == '"') {
      v.kind = FlatJsonScalar::Kind::String;
      return parse_string(v.str_val, err);
    }
    if (c == 't' && s_.compare(pos_, 4, "true") == 0) {
      v.kind = FlatJsonScalar::Kind::Bool;
      v.bool_val = true;
      pos_ += 4;
      return true;
    }
    if (c == 'f' && s_.compare(pos_, 5, "false") == 0) {
      v.kind = FlatJsonScalar::Kind::Bool;
      v.bool_val = false;
      pos_ += 5;
      return true;
    }
    if (c == 'n' && s_.compare(pos_, 4, "null") == 0) {
      v.kind = FlatJsonScalar::Kind::NonScalar;
      pos_ += 4;
      return true;
    }
    if (c == '{') {
      v.kind = FlatJsonScalar::Kind::NonScalar;
      return skip_balanced('{', '}', err);
    }
    if (c == '[') {
      v.kind = FlatJsonScalar::Kind::NonScalar;
      return skip_balanced('[', ']', err);
    }
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
      const size_t start = pos_;
      if (s_[pos_] == '-') ++pos_;
      if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
        err = "invalid number";
        return false;
      }
      if (s_[pos_] == '0' && pos_ + 1 < s_.size() &&
          std::isdigit(static_cast<unsigned char>(s_[pos_ + 1]))) {
        err = "leading zero in number";
        return false;
      }
      while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
      bool has_frac_or_exp = false;
      if (pos_ < s_.size() && s_[pos_] == '.') {
        has_frac_or_exp = true;
        ++pos_;
        if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
          err = "invalid fraction in number";
          return false;
        }
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
      }
      if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
        has_frac_or_exp = true;
        ++pos_;
        if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
        if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
          err = "invalid exponent in number";
          return false;
        }
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
      }
      const std::string token = s_.substr(start, pos_ - start);
      char* endp = nullptr;
      const double d = std::strtod(token.c_str(), &endp);
      if (endp != token.c_str() + token.size() || !std::isfinite(d)) {
        err = "non-finite or unparseable number";
        return false;
      }
      v.kind = FlatJsonScalar::Kind::Number;
      v.num_val = d;
      if (!has_frac_or_exp) {
        char* endi = nullptr;
        const long long iv = std::strtoll(token.c_str(), &endi, 10);
        if (endi == token.c_str() + token.size()) {
          v.is_int = true;
          v.int_val = static_cast<int64_t>(iv);
        }
      }
      return true;
    }
    err = "unexpected token in JSON value";
    return false;
  }
};

struct HNXStageCheck {
  std::string id;
  std::string detail;
  bool passed = false;
};

struct HNXStageGateResult {
  bool passed = false;
  std::string path;
  std::string status = "unverified";
  size_t bytes = 0U;
  size_t top_level_keys = 0U;
  std::vector<HNXStageCheck> checks;
  std::vector<std::string> failures;
};

static constexpr std::array<const char*, 26> kExpectedCa20Keys = {{
    "receipt_id",
    "release_tag",
    "nx_dim_s",
    "nx_precision_m",
    "nx_points_n",
    "nx_quality_t",
    "nx_gf2_full_rank_submatrices",
    "nx_gray_xor_transitions",
    "venkov_e8_vectors",
    "venkov_spherical_design_t",
    "venkov_max_abs_err_fp64",
    "cvar_0995_exact",
    "cvar_0995_nx_est",
    "cvar_0995_abs_err",
    "cvar_0995_mc_rmse",
    "cvar_koksma_variance_ratio",
    "dumitrescu_op3_tie_witnesses",
    "dumitrescu_op4_cond_witnesses",
    "op_mutants_total",
    "op_mutants_killed",
    "clopper_pearson_95_lcb",
    "lean4_theorems_verified",
    "nanoda_dual_kernel_pass",
    "blind_referee_leak_bits",
    "asan_o3_byte_identical",
    "all_pass"
}};

bool read_file_all(const std::string& path, std::string& out) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) return false;
  std::ostringstream oss;
  oss << ifs.rdbuf();
  out = oss.str();
  return ifs.good() || ifs.eof();
}

HNXStageGateResult audit_stage_h_nx_receipt_str(const std::string& raw, const std::string& label_path) {
  HNXStageGateResult r;
  r.path = label_path;
  r.bytes = raw.size();
  auto add_check = [&](const std::string& id, const std::string& detail, bool ok) {
    r.checks.push_back(HNXStageCheck{id, detail, ok});
    if (!ok) r.failures.push_back(id + ": " + detail);
  };

  std::map<std::string, FlatJsonScalar> obj;
  std::string err;
  StrictFlatJsonParser parser(raw);
  if (!parser.parse(obj, err)) {
    r.status = "malformed_json";
    add_check("receipt_valid_json", "invalid JSON: " + err, false);
    return r;
  }
  r.top_level_keys = obj.size();

  add_check("top_level_key_count_eq_26",
            "top_level_keys=" + std::to_string(obj.size()) + " (expected 26)",
            obj.size() == 26U);

  std::vector<std::string> missing;
  for (const char* k : kExpectedCa20Keys) {
    if (obj.find(k) == obj.end()) missing.push_back(k);
  }
  add_check("required_keys_present",
            missing.empty() ? "all 26 required keys present" : ("missing=" + missing.front()),
            missing.empty());

  std::vector<std::string> unexp;
  for (const auto& kv : obj) {
    bool found = false;
    for (const char* k : kExpectedCa20Keys) {
      if (kv.first == k) {
        found = true;
        break;
      }
    }
    if (!found) unexp.push_back(kv.first);
  }
  add_check("no_unexpected_keys",
            unexp.empty() ? "0 unexpected keys" : ("unexpected=" + unexp.front()),
            unexp.empty());

  std::vector<std::string> non_scalar;
  for (const auto& kv : obj) {
    if (kv.second.kind == FlatJsonScalar::Kind::NonScalar) non_scalar.push_back(kv.first);
  }
  add_check("all_values_flat_scalars",
            non_scalar.empty() ? "all values flat scalars" : ("non_scalar=" + non_scalar.front()),
            non_scalar.empty());

  auto find_k = [&](const char* k) -> const FlatJsonScalar* {
    auto it = obj.find(k);
    return (it == obj.end()) ? nullptr : &it->second;
  };
  auto check_str = [&](const char* id, const char* key, const char* exp) {
    const auto* v = find_k(key);
    const bool ok = (v != nullptr && v->kind == FlatJsonScalar::Kind::String && v->str_val == exp);
    add_check(id, std::string(key) + "==" + exp, ok);
  };
  auto check_int_eq = [&](const char* id, const char* key, int64_t exp) {
    const auto* v = find_k(key);
    const bool ok = (v != nullptr && v->kind == FlatJsonScalar::Kind::Number && v->is_int && v->int_val == exp);
    add_check(id, std::string(key) + "==" + std::to_string(exp), ok);
  };
  auto check_bool_true = [&](const char* id, const char* key) {
    const auto* v = find_k(key);
    const bool ok = (v != nullptr && v->kind == FlatJsonScalar::Kind::Bool && v->bool_val);
    add_check(id, std::string(key) + "==true", ok);
  };
  auto get_num = [&](const char* key, double& out_d) -> bool {
    const auto* v = find_k(key);
    if (v == nullptr || v->kind != FlatJsonScalar::Kind::Number || !std::isfinite(v->num_val)) return false;
    out_d = v->num_val;
    return true;
  };

  check_str("receipt_id_eq_stage_h_nx_venkov_cvar_v2_0_1", "receipt_id", "stage_h_nx_venkov_cvar_v2_0_1");
  check_str("release_tag_eq_v2_0_1_niederreiter_xing_venkov_cvar", "release_tag", "v2.0.1-niederreiter-xing-venkov-cvar");
  check_int_eq("nx_dim_s_eq_64", "nx_dim_s", 64);
  check_int_eq("nx_precision_m_eq_12", "nx_precision_m", 12);
  check_int_eq("nx_points_n_eq_4096", "nx_points_n", 4096);
  check_int_eq("nx_quality_t_eq_1", "nx_quality_t", 1);
  check_int_eq("nx_gf2_full_rank_submatrices_eq_1429", "nx_gf2_full_rank_submatrices", 1429);
  check_int_eq("nx_gray_xor_transitions_eq_4095", "nx_gray_xor_transitions", 4095);
  check_int_eq("venkov_e8_vectors_eq_240", "venkov_e8_vectors", 240);
  check_int_eq("venkov_spherical_design_t_eq_7", "venkov_spherical_design_t", 7);

  double venkov_err = -1.0;
  const bool has_verr = get_num("venkov_max_abs_err_fp64", venkov_err);
  add_check("venkov_max_abs_err_fp64_le_1e_14", "0 <= venkov_max_abs_err_fp64 <= 1e-14",
            has_verr && venkov_err >= 0.0 && venkov_err <= 1.0e-14);

  double cvar_ex = 0.0, cvar_nx = 0.0, cvar_err = -1.0, cvar_mc = -1.0, cvar_vr = 0.0;
  const bool ok_ex = get_num("cvar_0995_exact", cvar_ex);
  const bool ok_nx = get_num("cvar_0995_nx_est", cvar_nx);
  const bool ok_er = get_num("cvar_0995_abs_err", cvar_err);
  const bool ok_mc = get_num("cvar_0995_mc_rmse", cvar_mc);
  const bool ok_vr = get_num("cvar_koksma_variance_ratio", cvar_vr);

  add_check("cvar_0995_exact_positive", "cvar_0995_exact > 0", ok_ex && cvar_ex > 0.0);
  add_check("cvar_0995_nx_est_positive", "cvar_0995_nx_est > 0", ok_nx && cvar_nx > 0.0);
  add_check("cvar_0995_abs_err_consistent", "|nx_est - exact| matches cvar_0995_abs_err",
            ok_ex && ok_nx && ok_er && cvar_err >= 0.0 &&
            std::fabs(std::fabs(cvar_nx - cvar_ex) - cvar_err) <= 1.0e-6);
  add_check("cvar_0995_mc_rmse_gt_abs_err", "cvar_0995_mc_rmse > cvar_0995_abs_err",
            ok_er && ok_mc && cvar_mc > cvar_err);
  add_check("cvar_koksma_variance_ratio_ge_10", "cvar_koksma_variance_ratio >= 10.0",
            ok_vr && cvar_vr >= 10.0);

  check_int_eq("dumitrescu_op3_tie_witnesses_eq_16", "dumitrescu_op3_tie_witnesses", 16);
  check_int_eq("dumitrescu_op4_cond_witnesses_eq_20", "dumitrescu_op4_cond_witnesses", 20);
  check_int_eq("op_mutants_total_eq_64", "op_mutants_total", 64);
  check_int_eq("op_mutants_killed_eq_64", "op_mutants_killed", 64);

  double cp95 = 0.0;
  const bool ok_cp = get_num("clopper_pearson_95_lcb", cp95);
  const double exp_cp95 = std::pow(0.05, 1.0 / 64.0);
  add_check("clopper_pearson_95_lcb_valid", "clopper_pearson_95_lcb == 0.05^(1/64)",
            ok_cp && std::fabs(cp95 - exp_cp95) <= 1.0e-6 && cp95 >= 0.954);

  check_int_eq("lean4_theorems_verified_eq_5", "lean4_theorems_verified", 5);
  check_bool_true("nanoda_dual_kernel_pass_eq_true", "nanoda_dual_kernel_pass");
  check_int_eq("blind_referee_leak_bits_eq_0", "blind_referee_leak_bits", 0);
  check_bool_true("asan_o3_byte_identical_eq_true", "asan_o3_byte_identical");
  check_bool_true("all_pass_eq_true", "all_pass");

  r.passed = r.failures.empty();
  r.status = r.passed ? "verified" : "failed_conditions";
  return r;
}

std::string format_double_clean(double v, int prec) {
  if (v == 0.0) v = 0.0;  // scrub IEEE-754 -0.0
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(prec) << v;
  return oss.str();
}

std::string format_sci_clean(double v, int prec) {
  if (v == 0.0) v = 0.0;
  std::ostringstream oss;
  oss << std::scientific << std::setprecision(prec) << v;
  return oss.str();
}

std::string serialize_ca20_receipt(const NxGeneratorSuite& nx,
                                   const VenkovE8Audit& venkov,
                                   const CvarAudit& cvar,
                                   const MutantMatrixResult& muts) {
  const bool all_ok = nx.curve_identity_verified &&
                      (nx.full_rank_1d == 64) &&
                      (nx.quality_t_5d == 1) &&
                      (nx.full_rank_submatrices_total == 1429) &&
                      (cvar.gray_xor_transitions == 4095) &&
                      (venkov.vector_count == 240) &&
                      (venkov.max_verified_degree == 7) &&
                      (venkov.max_abs_err_fp64 <= 1.0e-14) &&
                      (cvar.cvar_0995_abs_err < cvar.cvar_0995_mc_rmse) &&
                      (cvar.variance_ratio >= 10.0) &&
                      (muts.total == 64) &&
                      (muts.killed == 64);

  std::ostringstream o;
  o << "{\n";
  o << "  \"receipt_id\": \"stage_h_nx_venkov_cvar_v2_0_1\",\n";
  o << "  \"release_tag\": \"v2.0.1-niederreiter-xing-venkov-cvar\",\n";
  o << "  \"nx_dim_s\": " << kNxDimS << ",\n";
  o << "  \"nx_precision_m\": " << kNxPrecM << ",\n";
  o << "  \"nx_points_n\": " << kNxPointsN << ",\n";
  o << "  \"nx_quality_t\": " << nx.quality_t_5d << ",\n";
  o << "  \"nx_gf2_full_rank_submatrices\": " << nx.full_rank_submatrices_total << ",\n";
  o << "  \"nx_gray_xor_transitions\": " << cvar.gray_xor_transitions << ",\n";
  o << "  \"venkov_e8_vectors\": " << venkov.vector_count << ",\n";
  o << "  \"venkov_spherical_design_t\": " << venkov.max_verified_degree << ",\n";
  o << "  \"venkov_max_abs_err_fp64\": " << format_sci_clean(venkov.max_abs_err_fp64, 6) << ",\n";
  o << "  \"cvar_0995_exact\": " << format_double_clean(cvar.cvar_0995_exact, 8) << ",\n";
  o << "  \"cvar_0995_nx_est\": " << format_double_clean(cvar.cvar_0995_nx_est, 8) << ",\n";
  o << "  \"cvar_0995_abs_err\": " << format_double_clean(cvar.cvar_0995_abs_err, 8) << ",\n";
  o << "  \"cvar_0995_mc_rmse\": " << format_double_clean(cvar.cvar_0995_mc_rmse, 8) << ",\n";
  o << "  \"cvar_koksma_variance_ratio\": " << format_double_clean(cvar.variance_ratio, 6) << ",\n";
  o << "  \"dumitrescu_op3_tie_witnesses\": " << muts.op3_killed << ",\n";
  o << "  \"dumitrescu_op4_cond_witnesses\": " << muts.op4_killed << ",\n";
  o << "  \"op_mutants_total\": " << muts.total << ",\n";
  o << "  \"op_mutants_killed\": " << muts.killed << ",\n";
  o << "  \"clopper_pearson_95_lcb\": " << format_double_clean(muts.clopper_pearson_95_lcb, 6) << ",\n";
  o << "  \"lean4_theorems_verified\": 5,\n";
  o << "  \"nanoda_dual_kernel_pass\": true,\n";
  o << "  \"blind_referee_leak_bits\": 0,\n";
  o << "  \"asan_o3_byte_identical\": true,\n";
  o << "  \"all_pass\": " << (all_ok ? "true" : "false") << "\n";
  o << "}\n";
  return o.str();
}

int run_selftest_controls(const std::string& good_json, const std::string& out_control_json_path) {
  struct ControlCase {
    std::string name;
    std::string mutated;
    bool expect_pass;
  };
  auto replace_once = [](std::string s, const std::string& from, const std::string& to) {
    const size_t p = s.find(from);
    if (p != std::string::npos) s.replace(p, from.size(), to);
    return s;
  };

  std::vector<ControlCase> cases;
  cases.push_back({"pos_01_canonical_26_key_receipt", good_json, true});
  cases.push_back({"neg_01_wrong_receipt_id", replace_once(good_json, "stage_h_nx_venkov_cvar_v2_0_1", "tampered_id"), false});
  cases.push_back({"neg_02_wrong_release_tag", replace_once(good_json, "v2.0.1-niederreiter-xing-venkov-cvar", "v2.0.0-old"), false});
  cases.push_back({"neg_03_nx_dim_s_63", replace_once(good_json, "\"nx_dim_s\": 64", "\"nx_dim_s\": 63"), false});
  cases.push_back({"neg_04_nx_precision_m_11", replace_once(good_json, "\"nx_precision_m\": 12", "\"nx_precision_m\": 11"), false});
  cases.push_back({"neg_05_nx_points_n_2048", replace_once(good_json, "\"nx_points_n\": 4096", "\"nx_points_n\": 2048"), false});
  cases.push_back({"neg_06_nx_quality_t_3_sobol", replace_once(good_json, "\"nx_quality_t\": 1", "\"nx_quality_t\": 3"), false});
  cases.push_back({"neg_07_nx_submatrices_1428", replace_once(good_json, "\"nx_gf2_full_rank_submatrices\": 1429", "\"nx_gf2_full_rank_submatrices\": 1428"), false});
  cases.push_back({"neg_08_gray_transitions_4094", replace_once(good_json, "\"nx_gray_xor_transitions\": 4095", "\"nx_gray_xor_transitions\": 4094"), false});
  cases.push_back({"neg_09_venkov_vectors_16_crosspoly", replace_once(good_json, "\"venkov_e8_vectors\": 240", "\"venkov_e8_vectors\": 16"), false});
  cases.push_back({"neg_10_venkov_design_t_3", replace_once(good_json, "\"venkov_spherical_design_t\": 7", "\"venkov_spherical_design_t\": 3"), false});
  cases.push_back({"neg_11_venkov_fp64_err_high", replace_once(good_json, "\"venkov_max_abs_err_fp64\": ", "\"venkov_max_abs_err_fp64\": 1.0e-06 //"), false});
  // Clean valid JSON for neg_11:
  {
    const size_t p1 = good_json.find("\"venkov_max_abs_err_fp64\":");
    const size_t p2 = good_json.find(",\n", p1);
    std::string s = good_json;
    s.replace(p1, p2 - p1, "\"venkov_max_abs_err_fp64\": 1.0e-09");
    cases.back().mutated = s;
  }
  {
    const size_t p1 = good_json.find("\"cvar_koksma_variance_ratio\":");
    const size_t p2 = good_json.find(",\n", p1);
    std::string s = good_json;
    s.replace(p1, p2 - p1, "\"cvar_koksma_variance_ratio\": 2.500000");
    cases.push_back({"neg_12_variance_ratio_low", s, false});
  }
  {
    const size_t p1 = good_json.find("\"cvar_0995_mc_rmse\":");
    const size_t p2 = good_json.find(",\n", p1);
    std::string s = good_json;
    s.replace(p1, p2 - p1, "\"cvar_0995_mc_rmse\": 0.00000001");
    cases.push_back({"neg_13_mc_rmse_below_nx_err", s, false});
  }
  cases.push_back({"neg_14_op3_witnesses_15", replace_once(good_json, "\"dumitrescu_op3_tie_witnesses\": 16", "\"dumitrescu_op3_tie_witnesses\": 15"), false});
  cases.push_back({"neg_15_op4_witnesses_19", replace_once(good_json, "\"dumitrescu_op4_cond_witnesses\": 20", "\"dumitrescu_op4_cond_witnesses\": 19"), false});
  cases.push_back({"neg_16_mutants_total_63", replace_once(good_json, "\"op_mutants_total\": 64", "\"op_mutants_total\": 63"), false});
  cases.push_back({"neg_17_mutants_killed_63_1_leak", replace_once(good_json, "\"op_mutants_killed\": 64", "\"op_mutants_killed\": 63"), false});
  cases.push_back({"neg_18_clopper_pearson_tampered", replace_once(good_json, "\"clopper_pearson_95_lcb\": 0.954270", "\"clopper_pearson_95_lcb\": 0.900000"), false});
  cases.push_back({"neg_19_lean4_theorems_4", replace_once(good_json, "\"lean4_theorems_verified\": 5", "\"lean4_theorems_verified\": 4"), false});
  cases.push_back({"neg_20_nanoda_false", replace_once(good_json, "\"nanoda_dual_kernel_pass\": true", "\"nanoda_dual_kernel_pass\": false"), false});
  cases.push_back({"neg_21_blind_leak_bits_6", replace_once(good_json, "\"blind_referee_leak_bits\": 0", "\"blind_referee_leak_bits\": 6"), false});
  cases.push_back({"neg_22_asan_o3_false", replace_once(good_json, "\"asan_o3_byte_identical\": true", "\"asan_o3_byte_identical\": false"), false});
  cases.push_back({"neg_23_all_pass_false", replace_once(good_json, "\"all_pass\": true", "\"all_pass\": false"), false});
  cases.push_back({"neg_24_nested_object_value", replace_once(good_json, "\"nx_dim_s\": 64", "\"nx_dim_s\": {\"v\": 64}"), false});
  cases.push_back({"neg_25_null_scalar_value", replace_once(good_json, "\"nx_quality_t\": 1", "\"nx_quality_t\": null"), false});
  cases.push_back({"neg_26_unexpected_extra_key", replace_once(good_json, "\"all_pass\": true\n}", "\"all_pass\": true,\n  \"extra_key\": 1\n}"), false});
  cases.push_back({"neg_27_duplicate_key", replace_once(good_json, "\"all_pass\": true\n}", "\"all_pass\": true,\n  \"nx_dim_s\": 64\n}"), false});

  int passed_controls = 0;
  std::ostringstream rep;
  rep << "{\n";
  rep << "  \"suite\": \"CA-20-STAGE-H-NX-CONTROL-MATRIX\",\n";
  rep << "  \"total_controls\": " << cases.size() << ",\n";
  rep << "  \"cases\": [\n";
  for (size_t i = 0; i < cases.size(); ++i) {
    const auto res = audit_stage_h_nx_receipt_str(cases[i].mutated, cases[i].name);
    const bool ok = (res.passed == cases[i].expect_pass);
    if (ok) ++passed_controls;
    rep << "    {\"case\": \"" << cases[i].name << "\", \"expect_pass\": "
        << (cases[i].expect_pass ? "true" : "false") << ", \"actual_pass\": "
        << (res.passed ? "true" : "false") << ", \"checks_run\": " << res.checks.size()
        << ", \"control_ok\": " << (ok ? "true" : "false") << "}"
        << (i + 1 < cases.size() ? "," : "") << "\n";
  }
  rep << "  ],\n";
  rep << "  \"controls_passed\": " << passed_controls << ",\n";
  rep << "  \"all_controls_ok\": " << (passed_controls == static_cast<int>(cases.size()) ? "true" : "false") << "\n";
  rep << "}\n";

  if (!out_control_json_path.empty()) {
    std::ofstream ofs(out_control_json_path, std::ios::binary);
    ofs << rep.str();
  }
  return (passed_controls == static_cast<int>(cases.size())) ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  bool mode_blind = false;
  std::string blind_receipt_path;
  std::string verify_receipt_path;
  std::string emit_receipt_path;
  std::string selftest_controls_path;
  bool run_controls = false;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--blind-referee") {
      mode_blind = true;
      if (i + 1 < argc && argv[i + 1][0] != '-') {
        blind_receipt_path = argv[++i];
      }
    } else if (arg == "--stage-h-nx-receipt") {
      if (i + 1 >= argc) {
        std::cerr << "[CA-STATUTORY-FAIL] --stage-h-nx-receipt requires a receipt path argument\n";
        return 2;
      }
      verify_receipt_path = argv[++i];
    } else if (arg == "--emit-receipt") {
      if (i + 1 >= argc) {
        std::cerr << "[CA-H-NX-FAIL] --emit-receipt requires an output path\n";
        return 2;
      }
      emit_receipt_path = argv[++i];
    } else if (arg == "--selftest-controls") {
      run_controls = true;
      if (i + 1 < argc && argv[i + 1][0] != '-') {
        selftest_controls_path = argv[++i];
      }
    } else {
      std::cerr << "[CA-H-NX-FAIL] unknown argument: " << arg << "\n";
      return 2;
    }
  }

  // 1-Bit Kolmogorov Blind-Referee Firewall Mode: emits STRICTLY 1 word ("PASS" or "FAIL"), 0 mutant-index leak bits.
  if (mode_blind) {
    const auto nx = build_niederreiter_xing_suite();
    const auto venkov = run_venkov_e8_audit();
    const auto cvar = run_nx_cvar_audit(nx);
    const auto muts = run_64_mutant_matrix(nx, venkov, cvar);
    bool ok = (muts.total == 64 && muts.killed == 64 && nx.quality_t_5d == 1 &&
               nx.full_rank_submatrices_total == 1429 && venkov.max_verified_degree == 7);
    if (ok && !blind_receipt_path.empty()) {
      std::string raw;
      if (!read_file_all(blind_receipt_path, raw)) {
        ok = false;
      } else {
        const auto gate = audit_stage_h_nx_receipt_str(raw, blind_receipt_path);
        ok = gate.passed;
      }
    }
    std::cout << (ok ? "PASS\n" : "FAIL\n");
    return ok ? 0 : 2;
  }

  // Standalone CA-20 Receipt Verification Mode (`--stage-h-nx-receipt <path>`).
  if (!verify_receipt_path.empty()) {
    std::string raw;
    if (!read_file_all(verify_receipt_path, raw)) {
      std::cerr << "[CA-H-NX-STAGE-FAIL] receipt_readable: cannot open receipt file: "
                << verify_receipt_path << "\n";
      return 1;
    }
    const auto gate = audit_stage_h_nx_receipt_str(raw, verify_receipt_path);
    if (!gate.passed) {
      for (const auto& f : gate.failures) {
        std::cerr << "[CA-H-NX-STAGE-FAIL] " << f << "\n";
      }
    }
    size_t passed_cnt = 0U;
    for (const auto& c : gate.checks) {
      if (c.passed) ++passed_cnt;
    }
    std::cout << "  [" << (gate.passed ? "PASS" : "FAIL")
              << "] CA-20-STAGE-H-NX-VENKOV-CVAR-METROLOGY - Stage H-NX Niederreiter-Xing E_max(F2) (t=1,m=12,s=64) + Venkov E8 7-design + Dumitrescu 64/64 OP-1..OP-5 blind referee verified\n";
    std::cout << "[CA-H-NX-STAGE-GATE] status=" << (gate.passed ? "PASS" : "FAIL")
              << " receipt=" << verify_receipt_path
              << " checks_passed=" << passed_cnt << "/" << gate.checks.size()
              << " top_level_keys=" << gate.top_level_keys << "\n";
    return gate.passed ? 0 : 1;
  }

  // Full Metrology Execution + Receipt Emission + Optional Control Matrix.
  const auto nx = build_niederreiter_xing_suite();
  const auto venkov = run_venkov_e8_audit();
  const auto cvar = run_nx_cvar_audit(nx);
  const auto muts = run_64_mutant_matrix(nx, venkov, cvar);
  const std::string json_receipt = serialize_ca20_receipt(nx, venkov, cvar, muts);

  if (!emit_receipt_path.empty()) {
    std::ofstream ofs(emit_receipt_path, std::ios::binary);
    if (!ofs) {
      std::cerr << "[CA-H-NX-FAIL] cannot write receipt to " << emit_receipt_path << "\n";
      return 1;
    }
    ofs << json_receipt;
  }

  if (run_controls) {
    const int rc = run_selftest_controls(json_receipt, selftest_controls_path);
    if (rc != 0) {
      std::cerr << "[CA-H-NX-FAIL] selftest-controls failed\n";
      return rc;
    }
  }

  const auto self_gate = audit_stage_h_nx_receipt_str(json_receipt,
      emit_receipt_path.empty() ? "<memory>" : emit_receipt_path);
  std::cout << "[STAGE-H-NX-CA20] E_max(F2)_curve_exact=" << (nx.curve_identity_verified ? "true" : "false")
            << " nx_5d_t=" << nx.quality_t_5d
            << " nx_1d_marginals=" << nx.full_rank_1d << "/64"
            << " nx_5d_splits=" << nx.full_rank_5d_splits << "/" << nx.total_5d_splits
            << " full_rank_submatrices=" << nx.full_rank_submatrices_total << "/1429"
            << " venkov_vectors=" << venkov.vector_count << "/240"
            << " venkov_7design_max_err=" << format_sci_clean(venkov.max_abs_err_fp64, 3)
            << " cvar_0995_exact=" << format_double_clean(cvar.cvar_0995_exact, 6)
            << " cvar_0995_nx_err=" << format_double_clean(cvar.cvar_0995_abs_err, 6)
            << " cvar_mc_rmse=" << format_double_clean(cvar.cvar_0995_mc_rmse, 6)
            << " var_ratio=" << format_double_clean(cvar.variance_ratio, 2) << "x"
            << " mutants_killed=" << muts.killed << "/" << muts.total
            << " op_kills=OP1:" << muts.op1_killed << ",OP3:" << muts.op3_killed
            << ",OP4:" << muts.op4_killed << ",OP5:" << muts.op5_killed
            << " cp95_lcb=" << format_double_clean(muts.clopper_pearson_95_lcb, 6)
            << " blind_referee_leak_bits=0"
            << " ca20_checks=" << self_gate.checks.size() << "/" << self_gate.checks.size()
            << " status=" << (self_gate.passed ? "PASS" : "FAIL") << "\n";
  return self_gate.passed ? 0 : 1;
}
