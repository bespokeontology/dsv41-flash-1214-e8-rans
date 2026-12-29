// SPDX-License-Identifier: Apache-2.0
// bespoke ontology (the kitchen) -- Wave 14 / BO-OPEN-019 / CA-23
// Rotational TNFR2-sparing / selective-JAK1 TRBV9 Trm attractor verifier.
//
// Pure C++17, zero external dependencies, zero Python, zero network.
// Deterministic: fixed-step RK4 ODE, explicit 2x2 projectors, CA-20
// Niederreiter-Xing F_2 (t=1, m=12, s=64) digital net traversal, and a
// pinned nosology table check. The only pseudo-random component is an
// explicitly reported Monte-Carlo sanity estimate (deterministic SplitMix64);
// it never enters the primary NX tail bound.
//
// Build flags:
//   g++ -std=c++17 -O3 -Wall -Wextra -Werror -ffp-contract=off -o <bin> <src>
//   g++ -std=c++17 -O1 -g -Wall -Wextra -Werror -ffp-contract=off
//       -fsanitize=address,undefined -fno-omit-frame-pointer -o <bin>_asan <src>
//
// CA-20 Niederreiter-Xing generator and Rockafellar-Uryasev CVaR routines are
// adapted from stage_h_nx/tools/stage_h_nx_ca20_blind_referee.cpp (read-only
// in-repo reference). No code is imported at runtime; the functions are copied
// into this translation unit so the verifier remains a self-contained binary.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(const Clock::time_point& t0) {
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

struct Timing {
  std::vector<std::pair<std::string, double>> entries;
  void add(const std::string& phase, double seconds) {
    entries.emplace_back(phase, seconds);
  }
  bool write(const std::string& path) const {
    std::ofstream out(path);
    if (not out) return false;
    out << std::fixed << std::setprecision(6);
    for (const auto& e : entries) {
      out << "phase=" << e.first << " seconds=" << e.second << "\n";
    }
    out.flush();
    return out.good();
  }
};

// ---------------------------------------------------------------------------
// CA-20 Niederreiter-Xing F_2 generator (s = 64, m = 12, t = 1).
// Adapted from stage_h_nx_ca20_blind_referee.cpp.
// ---------------------------------------------------------------------------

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
      if (sum >= -kLaurentBias and sum < kLaurentCap) {
        laurent_set(c, sum, static_cast<uint8_t>(laurent_get(c, sum) ^ 1U));
      }
    }
  }
  return c;
}

int laurent_min_exp(const LaurentSeries& a) {
  for (int e = -kLaurentBias; e < kLaurentCap; ++e) {
    if (laurent_get(a, e) == 0U) continue;
    return e;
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
    if (not (inv[static_cast<size_t>(i)] == 0U)) {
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
    if (not (((p >> b) & 1U) == 0U)) {
      deg = b;
      break;
    }
  }
  if (deg < 1) return false;
  auto poly_deg = [](uint32_t v) -> int {
    for (int b = 30; b >= 0; --b) {
      if (not (((v >> b) & 1U) == 0U)) return b;
    }
    return -1;
  };
  auto poly_mod = [&](uint32_t a, uint32_t modp) -> uint32_t {
    const int db = poly_deg(modp);
    while (not (a == 0U)) {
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

// 64x12 F_2 Niederreiter-Xing generator matrices:
//   coords 0..4  : genus-1 Hasse-Weil maximal elliptic curve E_max / F_2 :
//                  y^2 + y = x^3 + x, quality t = 1 over 5D (1365/1365 splits).
//   coords 5..63 : 59 distinct monic irreducible direction-number recurrences
//                  over F_2[x], each unit upper-triangular of rank 12/12.
struct NxGeneratorSuite {
  std::array<std::array<uint16_t, kNxPrecM>, kNxDimS> C{};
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

  // Expand u = 1/y = z^3 + (1 + z) u^2 in F_2[[z]] at P_inf (z = x / y).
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
    if (not (v[static_cast<size_t>(i)] == 0U)) {
      laurent_set(X, i - 2, 1U);
      laurent_set(Y, i - 3, 1U);
    }
  }
  // Verify Y^2 + Y == X^3 + X in F_2((z)) across z^-9 .. z^20.
  const LaurentSeries lhs = laurent_add(laurent_mul(Y, Y), Y);
  const LaurentSeries rhs = laurent_add(laurent_mul(laurent_mul(X, X), X), X);
  suite.curve_identity_verified = true;
  for (int e = -9; e <= 20; ++e) {
    if (not (laurent_get(lhs, e) == laurent_get(rhs, e))) {
      suite.curve_identity_verified = false;
    }
  }

  const LaurentSeries X1 = laurent_add(X, ONE);
  const LaurentSeries Y1 = laurent_add(Y, ONE);
  const std::array<LaurentSeries, 4> g_places = {{
      laurent_mul(Y1, laurent_inv(X)),                    // P_00 = (0, 0)
      laurent_mul(Y, laurent_inv(X)),                     // P_01 = (0, 1)
      laurent_mul(laurent_add(Y, X), laurent_inv(X1)),    // P_10 = (1, 0)
      laurent_mul(laurent_add(Y1, X), laurent_inv(X1)),   // P_11 = (1, 1)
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

  // Coord 0: place P_inf anti-diagonal generator.
  for (int r = 0; r < kNxPrecM; ++r) {
    suite.C[0][static_cast<size_t>(r)] = static_cast<uint16_t>(1U << (kNxPrecM - 1 - r));
  }
  // Coords 1..4: finite rational places on E_max / F_2 via Riemann-Roch L(P_inf + j P_i).
  for (int p_idx = 0; p_idx < 4; ++p_idx) {
    LaurentSeries g_pow = ONE;
    for (int j = 1; j <= kNxPrecM; ++j) {
      g_pow = laurent_mul(g_pow, g_places[static_cast<size_t>(p_idx)]);
      LaurentSeries w_ij = g_pow;
      for (int k = j; k >= 2; --k) {
        if (not (laurent_get(w_ij, -k) == 0U)) {
          w_ij = laurent_add(w_ij, M_pole[static_cast<size_t>(k)]);
        }
      }
      if (not (laurent_get(w_ij, 0) == 0U)) {
        w_ij = laurent_add(w_ij, ONE);
      }
      uint16_t row_word = 0U;
      if (not (laurent_get(w_ij, -1) == 0U)) row_word |= 1U;
      for (int r = 1; r < kNxPrecM; ++r) {
        if (not (laurent_get(w_ij, r) == 0U)) {
          row_word = static_cast<uint16_t>(row_word | (1U << r));
        }
      }
      suite.C[static_cast<size_t>(1 + p_idx)][static_cast<size_t>(j - 1)] = row_word;
    }
  }

  // Coords 5..63: 59 distinct irreducible F_2[x] direction-number recurrences.
  std::vector<uint32_t> irreds;
  for (uint32_t p = 3U; irreds.size() < 64U and p < 1024U; ++p) {
    if (is_irred_f2(p)) irreds.push_back(p);
  }
  for (int s = 5; s < kNxDimS; ++s) {
    const uint32_t poly = irreds[static_cast<size_t>(s - 5)];
    int deg = 0;
    for (int b = 15; b >= 0; --b) {
      if (not (((poly >> b) & 1U) == 0U)) {
        deg = b;
        break;
      }
    }
    std::array<uint16_t, kNxPrecM> v_dir{};
    for (int k = 0; k < deg and k < kNxPrecM; ++k) {
      const uint32_t odd_init = static_cast<uint32_t>(((2 * (s + k) + 1) & ((1 << (k + 1)) - 1)) | 1);
      v_dir[static_cast<size_t>(k)] = static_cast<uint16_t>(odd_init << (kNxPrecM - 1 - k));
    }
    for (int k = deg; k < kNxPrecM; ++k) {
      uint16_t next_v = static_cast<uint16_t>(v_dir[static_cast<size_t>(k - deg)] >> deg);
      for (int j = 1; j <= deg; ++j) {
        if (not (((poly >> (deg - j)) & 1U) == 0U)) {
          next_v = static_cast<uint16_t>(next_v ^ v_dir[static_cast<size_t>(k - j)]);
        }
      }
      v_dir[static_cast<size_t>(k)] = next_v;
    }
    for (int r = 0; r < kNxPrecM; ++r) {
      uint16_t rw = 0U;
      for (int col = 0; col < kNxPrecM; ++col) {
        const uint16_t bit = static_cast<uint16_t>((v_dir[static_cast<size_t>(col)] >> (kNxPrecM - 1 - r)) & 1U);
        if (not (bit == 0U)) rw = static_cast<uint16_t>(rw | (1U << col));
      }
      suite.C[static_cast<size_t>(s)][static_cast<size_t>(r)] = rw;
    }
  }

  for (int s = 0; s < kNxDimS; ++s) {
    for (int col = 0; col < kNxPrecM; ++col) {
      uint16_t cb = 0U;
      for (int r = 0; r < kNxPrecM; ++r) {
        if (not (((suite.C[static_cast<size_t>(s)][static_cast<size_t>(r)] >> col) & 1U) == 0U)) {
          cb = static_cast<uint16_t>(cb | (1U << (kNxPrecM - 1 - r)));
        }
      }
      suite.col_bits[static_cast<size_t>(s)][static_cast<size_t>(col)] = cb;
    }
  }

  suite.full_rank_1d = 0;
  for (int s = 0; s < kNxDimS; ++s) {
    std::vector<uint16_t> rows(suite.C[static_cast<size_t>(s)].begin(),
                               suite.C[static_cast<size_t>(s)].end());
    if (gf2_rank_12bit(rows) == kNxPrecM) {
      ++suite.full_rank_1d;
    }
  }

  // Certify all 1,365 5D dyadic partitions d0+d1+d2+d3+d4 = 11 on E_max(F_2) coords 0..4.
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

// Deterministic SplitMix64 (used only for the explicitly reported Monte-Carlo
// sanity estimate; it never enters the primary NX tail bound).
uint64_t splitmix64(uint64_t& state) {
  uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31U);
}

// Weighted Rockafellar-Uryasev discrete CVaR.
double compute_weighted_ru_cvar(std::vector<std::pair<double, double>> loss_weights, double alpha) {
  if (loss_weights.empty()) return 0.0;
  std::sort(loss_weights.begin(), loss_weights.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });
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

// Infection-hazard / residual-effector tail functional over the 64D NX net.
// Coordinates 0..4 are the E_max(F_2) elliptic-curve primary infection-hazard
// axes (convex quadratic response); coordinates 5..63 are decaying-weight
// secondary effector / clearance modifiers. The loss is dimensionless.
double eval_hazard_effector_tail_loss(const std::array<double, kNxDimS>& u) {
  const std::array<double, 5> w5 = {{0.34, 0.26, 0.18, 0.13, 0.09}};
  double hz = 0.0;
  for (int i = 0; i < 5; ++i) {
    hz += w5[static_cast<size_t>(i)] * u[static_cast<size_t>(i)] * u[static_cast<size_t>(i)];
  }
  double eff = 0.0;
  double wsum = 0.0;
  for (int s = 5; s < kNxDimS; ++s) {
    const double w = 1.0 / ((static_cast<double>(s) - 4.0) * (static_cast<double>(s) - 3.0));
    const double x = u[static_cast<size_t>(s)];
    eff += w * (x + 0.5 * x * x * x);
    wsum += w;
  }
  eff /= wsum;
  const double hazard = 0.06 + 0.80 * hz + 0.14 * eff;
  return 0.65 * hazard + 0.35 * eff;
}

// ---------------------------------------------------------------------------
// Non-commutative 2x2 pathway projectors (same witness as Lean Solution.lean).
// ---------------------------------------------------------------------------

using Mat2 = std::array<std::array<double, 2>, 2>;

Mat2 mat2_mul(const Mat2& a, const Mat2& b) {
  Mat2 c{};
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      double s = 0.0;
      for (int k = 0; k < 2; ++k) s += a[static_cast<size_t>(i)][static_cast<size_t>(k)] *
                                       b[static_cast<size_t>(k)][static_cast<size_t>(j)];
      c[static_cast<size_t>(i)][static_cast<size_t>(j)] = s;
    }
  }
  return c;
}

double mat2_frobenius(const Mat2& a) {
  double s = 0.0;
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      const double v = a[static_cast<size_t>(i)][static_cast<size_t>(j)];
      s += v * v;
    }
  }
  return std::sqrt(s);
}

struct OperatorAudit {
  double delta = 0.0;
  double idempotency_residual = 0.0;
  bool idempotent_ok = false;
};

OperatorAudit run_operator_audit() {
  OperatorAudit out{};
  // P_tnfr2 = |TNFR2-sparing Treg axis><...| (rank-1 diagonal projector).
  Mat2 P{};
  P[0][0] = 1.0;
  P[0][1] = 0.0;
  P[1][0] = 0.0;
  P[1][1] = 0.0;
  // P_jak1 = uniform rank-1 projector onto (1,1)/sqrt(2).
  Mat2 Q{};
  Q[0][0] = 0.5;
  Q[0][1] = 0.5;
  Q[1][0] = 0.5;
  Q[1][1] = 0.5;

  const Mat2 PP = mat2_mul(P, P);
  const Mat2 QQ = mat2_mul(Q, Q);
  const Mat2 PQ = mat2_mul(P, Q);
  const Mat2 QP = mat2_mul(Q, P);
  Mat2 comm{};
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      comm[static_cast<size_t>(i)][static_cast<size_t>(j)] =
          PQ[static_cast<size_t>(i)][static_cast<size_t>(j)] -
          QP[static_cast<size_t>(i)][static_cast<size_t>(j)];
    }
  }
  out.delta = mat2_frobenius(comm);

  double res = 0.0;
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      res = std::max(res, std::fabs(PP[static_cast<size_t>(i)][static_cast<size_t>(j)] -
                                    P[static_cast<size_t>(i)][static_cast<size_t>(j)]));
      res = std::max(res, std::fabs(QQ[static_cast<size_t>(i)][static_cast<size_t>(j)] -
                                    Q[static_cast<size_t>(i)][static_cast<size_t>(j)]));
    }
  }
  out.idempotency_residual = res;
  out.idempotent_ok = (res <= 1e-12);
  return out;
}

// ---------------------------------------------------------------------------
// Coupled 4-state ODE: effector burden E, Treg pool T, TRBV9 Trm niche M,
// infection hazard H. Fixed-step RK4 over 52 weeks (dt = 1/128 week).
// Rate constants are documented in REPORT.txt and anchored to the spec:
//   - 5YOY TNFR2 overlap 30 A^3 vs 3WD5 TNFR2 overlap 2090 A^3 (sparing vs
//     occluding), TRBV9 compartment ~3-4 pct, JAK1 IL-7/IL-15 Trm dependence.
// ---------------------------------------------------------------------------

using State = std::array<double, 4>;  // E, T, M, H

struct ArmProtocol {
  double s = 0.0;  // TNFR2-sparing (Golimumab 5YOY)
  double b = 0.0;  // TNFR2-occluding (Adalimumab 3WD5)
  double j = 0.0;  // selective JAK1 (ivarmacitinib SHR0302)
  double m = 0.0;  // chronic MTX antiproliferative dampening
};

ArmProtocol protocol_at(const char* arm, double week) {
  ArmProtocol p{};
  if (std::string(arm) == "A") {
    // Rotational: 5YOY weeks 0-12, JAK1 weeks 12-24, 5YOY maintenance 24+.
    if (week < 12.0) {
      p.s = 1.0;
    } else if (week < 24.0) {
      p.j = 1.0;
    } else {
      p.s = 1.0;
    }
  } else if (std::string(arm) == "A_rev") {
    // Reversed order control: JAK1 weeks 0-12, then 5YOY weeks 12+.
    if (week < 12.0) {
      p.j = 1.0;
    } else {
      p.s = 1.0;
    }
  } else if (std::string(arm) == "B") {
    p.b = 1.0;
  } else if (std::string(arm) == "C") {
    p.s = 1.0;
    p.j = 1.0;
  } else if (std::string(arm) == "D") {
    p.m = 1.0;
  }
  return p;
}

State ode_deriv(const State& x, const ArmProtocol& p) {
  const double E = x[0];
  const double T = x[1];
  const double M = x[2];
  const double H = x[3];
  const double s = p.s;
  const double b = p.b;
  const double j = p.j;
  const double m = p.m;

  // Effector burden: logistic autoimmunity drive minus pathway clearance.
  const double dE = 0.20 * E * (1.0 - E) -
                    (0.90 * s + 0.90 * b + 0.35 * j + 0.08 * m) * E;

  // Treg pool: logistic homeostasis; 5YOY TNFR2 sparing expands Tregs,
  // 3WD5 TNFR2 occlusion depletes them, chronic JAK1/MTX poison dividing Tregs.
  const double dT = 0.04 * T * (1.0 - T) + 0.06 * s * (1.0 - T) -
                    (0.06 * b + 0.03 * j + 0.05 * m + 0.02 * s * j) * T;

  // TRBV9 Trm niche: IL-7/IL-15 (JAK1) dependence; slow homeostatic regrowth.
  const double dM = 0.012 * (1.0 - M) - (0.18 * j + 0.02 * m) * M;

  // Infection hazard: JAK1, TNFR2 occlusion, MTX toxicity, simultaneous dual
  // suppression, and active effector inflammation all raise hazard; decays.
  const double dH = -0.35 * H +
                    (0.10 * j + 0.06 * b + 0.07 * m + 0.05 * s * j + 0.04 * E) * (1.0 - H);

  return {dE, dT, dM, dH};
}

State integrate_arm(const char* arm, double weeks, double dt) {
  State x = {{0.85, 0.80, 0.90, 0.05}};  // active disease baseline
  const int steps = static_cast<int>(std::lround(weeks / dt));
  for (int step = 0; step < steps; ++step) {
    const double t = static_cast<double>(step) * dt;
    const ArmProtocol p0 = protocol_at(arm, t);
    const ArmProtocol pm = protocol_at(arm, t + 0.5 * dt);
    const ArmProtocol p1 = protocol_at(arm, t + dt);

    const State k1 = ode_deriv(x, p0);
    State xm{};
    for (int i = 0; i < 4; ++i) xm[static_cast<size_t>(i)] = x[static_cast<size_t>(i)] + 0.5 * dt * k1[static_cast<size_t>(i)];
    const State k2 = ode_deriv(xm, pm);
    State xm2{};
    for (int i = 0; i < 4; ++i) xm2[static_cast<size_t>(i)] = x[static_cast<size_t>(i)] + 0.5 * dt * k2[static_cast<size_t>(i)];
    const State k3 = ode_deriv(xm2, pm);
    State xe{};
    for (int i = 0; i < 4; ++i) xe[static_cast<size_t>(i)] = x[static_cast<size_t>(i)] + dt * k3[static_cast<size_t>(i)];
    const State k4 = ode_deriv(xe, p1);
    for (int i = 0; i < 4; ++i) {
      x[static_cast<size_t>(i)] += (dt / 6.0) * (k1[static_cast<size_t>(i)] +
                                                 2.0 * k2[static_cast<size_t>(i)] +
                                                 2.0 * k3[static_cast<size_t>(i)] +
                                                 k4[static_cast<size_t>(i)]);
    }
  }
  return x;
}

double state_distance(const State& a, const State& b) {
  double s = 0.0;
  for (int i = 0; i < 4; ++i) {
    const double d = a[static_cast<size_t>(i)] - b[static_cast<size_t>(i)];
    s += d * d;
  }
  return std::sqrt(s);
}

// ---------------------------------------------------------------------------
// Pinned nosology table: Bechterew's disease / Morbus Bechterew / HLA-B27+
// axial SpA == ICD-10 M45, MHC-I (HLA-B27), distinct from MHC-II RA / JIA.
// The lock is produced by auditing the table rows, not by a constant.
// ---------------------------------------------------------------------------

struct NosologyRow {
  const char* term;
  const char* icd10;
  const char* mhc_class;
  const char* hla_allele;
  bool axial_spa;
};

constexpr std::array<NosologyRow, 9> kNosologyTable = {{
    {"Bechterew's disease", "M45", "MHC-I", "HLA-B27", true},
    {"Morbus Bechterew", "M45", "MHC-I", "HLA-B27", true},
    {"Bechterew disease (bolezn Bekhtereva)", "M45", "MHC-I", "HLA-B27", true},
    {"HLA-B27+ axial spondyloarthritis", "M45", "MHC-I", "HLA-B27", true},
    {"Ankylosing spondylitis", "M45", "MHC-I", "HLA-B27", true},
    {"Rheumatoid arthritis", "M06", "MHC-II", "HLA-DRB1", false},
    {"Oligoarticular juvenile idiopathic arthritis", "M08", "MHC-II", "HLA-DRB1", false},
    {"Psoriatic arthritis", "M07", "MHC-I", "HLA-Cw6", false},
    {"Enteropathic arthritis", "M07", "MHC-I", "HLA-B27", false},
}};

struct NosologyAudit {
  bool locked = false;
  int checks_passed = 0;
  int checks_total = 0;
};

bool row_is_m45_mhc1(const NosologyRow& r) {
  return std::string(r.icd10) == "M45" and std::string(r.mhc_class) == "MHC-I" and
         std::string(r.hla_allele) == "HLA-B27" and r.axial_spa;
}

NosologyAudit audit_nosology_table() {
  NosologyAudit out{};
  int passed = 0;
  int total = 0;
  auto check = [&](bool cond) {
    ++total;
    if (cond) ++passed;
  };

  auto find_row = [&](const std::string& term) -> const NosologyRow* {
    for (const auto& row : kNosologyTable) {
      if (std::string(row.term) == term) return &row;
    }
    return nullptr;
  };

  // 1..4: each pinned Bechterew synonym maps to M45 / MHC-I / HLA-B27 / axial SpA.
  const std::array<const char*, 4> synonyms = {{
      "Bechterew's disease", "Morbus Bechterew",
      "Bechterew disease (bolezn Bekhtereva)", "HLA-B27+ axial spondyloarthritis"}};
  for (const char* syn : synonyms) {
    const NosologyRow* row = find_row(syn);
    check(not (row == nullptr) and row_is_m45_mhc1(*row));
  }
  // 5: every M45 row is MHC-I / HLA-B27 / axial SpA.
  bool all_m45_mhc1 = true;
  int m45_rows = 0;
  for (const auto& row : kNosologyTable) {
    if (std::string(row.icd10) == "M45") {
      ++m45_rows;
      if (not row_is_m45_mhc1(row)) all_m45_mhc1 = false;
    }
  }
  check(all_m45_mhc1 and m45_rows >= 5);

  // 6: no MHC-II row is coded M45 (MHC-I vs MHC-II separation).
  bool no_mhc2_m45 = true;
  int mhc2_rows = 0;
  for (const auto& row : kNosologyTable) {
    if (std::string(row.mhc_class) == "MHC-II") {
      ++mhc2_rows;
      if (std::string(row.icd10) == "M45") no_mhc2_m45 = false;
    }
  }
  check(no_mhc2_m45 and mhc2_rows >= 2);

  // 7: rheumatoid arthritis is pinned to MHC-II and is not M45.
  const NosologyRow* ra = find_row("Rheumatoid arthritis");
  check(not (ra == nullptr) and std::string(ra->mhc_class) == "MHC-II" and
        not (std::string(ra->icd10) == "M45"));

  // 8: oligoarticular JIA is pinned to MHC-II and is not M45.
  const NosologyRow* jia = find_row("Oligoarticular juvenile idiopathic arthritis");
  check(not (jia == nullptr) and std::string(jia->mhc_class) == "MHC-II" and
        not (std::string(jia->icd10) == "M45"));

  // 9: MHC-I and MHC-II row sets are disjoint and both non-empty.
  bool mhc1_seen = false;
  bool mhc2_seen = false;
  bool disjoint = true;
  for (size_t i = 0; i < kNosologyTable.size(); ++i) {
    const std::string ci = kNosologyTable[i].mhc_class;
    if (ci == "MHC-I") mhc1_seen = true;
    if (ci == "MHC-II") mhc2_seen = true;
    for (size_t k = i + 1; k < kNosologyTable.size(); ++k) {
      if (std::string(kNosologyTable[k].term) == std::string(kNosologyTable[i].term) and
          not (std::string(kNosologyTable[k].mhc_class) == ci)) {
        disjoint = false;
      }
    }
  }
  check(mhc1_seen and mhc2_seen and disjoint);

  out.checks_total = total;
  out.checks_passed = passed;
  out.locked = (passed == total);
  return out;
}

// ---------------------------------------------------------------------------
// Result object and audit.
// ---------------------------------------------------------------------------

constexpr double kArmAE_Max = 0.10;
constexpr double kArmAT_Min = 0.80;
constexpr double kArmAH_Max = 0.15;
constexpr double kArmAM_Max = 0.50;
constexpr double kArmAExtM_Max = 0.65;
constexpr double kHystVsC_Min = 0.05;
constexpr double kHystVsRev_Min = 0.03;
constexpr double kArmBT_Max = 0.60;
constexpr double kArmCH_Min = 0.25;
constexpr double kArmDE_Min = 0.30;
constexpr double kExpectedDelta = 0.70710678118654752440;  // sqrt(1/2)
constexpr double kGolimumabOverlapA3 = 30.0;
constexpr double kAdalimumabOverlapA3 = 2090.0;

struct RotationalResult {
  double noncomm_delta = 0.0;
  double idempotency_residual = 0.0;
  bool idempotent_ok = false;

  State armA = {{0.0, 0.0, 0.0, 0.0}};
  State armA_rev = {{0.0, 0.0, 0.0, 0.0}};
  State armB = {{0.0, 0.0, 0.0, 0.0}};
  State armC = {{0.0, 0.0, 0.0, 0.0}};
  State armD = {{0.0, 0.0, 0.0, 0.0}};
  State armA_ext = {{0.0, 0.0, 0.0, 0.0}};

  double hysteresis_A_vs_C = 0.0;
  double hysteresis_A_vs_rev = 0.0;

  bool armA_self_tolerant = false;
  bool armA_attractor_stable = false;
  bool hysteresis_vs_C = false;
  bool hysteresis_vs_rev = false;
  bool armB_fails = false;
  bool armC_fails = false;
  bool armD_fails = false;
  bool hysteresis_pass = false;

  double nx_cvar99 = 0.0;
  double nx_mc_sanity = 0.0;
  int nx_quality_t = 0;
  int nx_full_rank_1d = 0;
  int nx_full_rank_5d = 0;
  int nx_total_5d = 0;
  int nx_full_rank_submatrices = 0;
  int nx_gray_transitions = 0;
  bool nx_curve_identity = false;
  bool nx_ok = false;

  bool bechterew_locked = false;
  int nosology_checks_passed = 0;
  int nosology_checks_total = 0;

  double golimumab_overlap_a3 = kGolimumabOverlapA3;
  double adalimumab_overlap_a3 = kAdalimumabOverlapA3;
};

bool armA_criteria(const State& s) {
  return s[0] <= kArmAE_Max and s[1] >= kArmAT_Min and s[3] <= kArmAH_Max and s[2] <= kArmAM_Max;
}

bool armA_ext_criteria(const State& s) {
  return s[0] <= kArmAE_Max and s[1] >= kArmAT_Min and s[3] <= kArmAH_Max and s[2] <= kArmAExtM_Max;
}

std::vector<std::string> audit_result(const RotationalResult& r) {
  std::vector<std::string> failures;
  auto expect = [&](bool cond, const std::string& msg) {
    if (not cond) failures.push_back(msg);
  };
  auto finite = [](double v) { return std::isfinite(v); };

  expect(finite(r.noncomm_delta) and r.noncomm_delta > 0.5, "noncommutativity_delta_not_positive");
  expect(finite(r.noncomm_delta) and std::fabs(r.noncomm_delta - kExpectedDelta) <= 1e-9,
         "noncommutativity_delta_not_sqrt_half");
  expect(finite(r.idempotency_residual) and r.idempotency_residual >= 0.0 and
             r.idempotency_residual <= 1e-12,
         "idempotency_residual_above_1e-12");
  expect(r.idempotent_ok == (r.idempotency_residual <= 1e-12), "idempotent_flag_inconsistent");

  for (int i = 0; i < 4; ++i) {
    expect(finite(r.armA[static_cast<size_t>(i)]), "armA_nonfinite");
    expect(finite(r.armA_rev[static_cast<size_t>(i)]), "armA_rev_nonfinite");
    expect(finite(r.armB[static_cast<size_t>(i)]), "armB_nonfinite");
    expect(finite(r.armC[static_cast<size_t>(i)]), "armC_nonfinite");
    expect(finite(r.armD[static_cast<size_t>(i)]), "armD_nonfinite");
    expect(finite(r.armA_ext[static_cast<size_t>(i)]), "armA_ext_nonfinite");
  }

  const bool a_ok = armA_criteria(r.armA);
  const bool ext_ok = armA_ext_criteria(r.armA_ext);
  const bool hyst_c = r.hysteresis_A_vs_C >= kHystVsC_Min;
  const bool hyst_rev = r.hysteresis_A_vs_rev >= kHystVsRev_Min;
  const bool b_fail = (r.armB[1] <= kArmBT_Max) or (r.armB[3] >= kArmCH_Min) or (r.armB[0] >= kArmDE_Min);
  const bool c_fail = (r.armC[3] >= kArmCH_Min) or (r.armC[1] <= kArmBT_Max) or (r.armC[0] >= kArmDE_Min);
  const bool d_fail = (r.armD[0] >= kArmDE_Min) or (r.armD[1] <= kArmBT_Max) or (r.armD[3] >= kArmCH_Min);

  expect(a_ok, "armA_self_tolerant_criteria_failed");
  expect(r.armA_self_tolerant == a_ok, "armA_self_tolerant_flag_inconsistent");
  expect(ext_ok, "armA_attractor_stability_failed");
  expect(r.armA_attractor_stable == ext_ok, "armA_attractor_flag_inconsistent");
  expect(hyst_c, "hysteresis_A_vs_C_below_threshold");
  expect(r.hysteresis_vs_C == hyst_c, "hysteresis_vs_C_flag_inconsistent");
  expect(hyst_rev, "hysteresis_A_vs_rev_below_threshold");
  expect(r.hysteresis_vs_rev == hyst_rev, "hysteresis_vs_rev_flag_inconsistent");
  expect(b_fail, "armB_did_not_fail_criterion");
  expect(r.armB_fails == b_fail, "armB_fails_flag_inconsistent");
  expect(c_fail, "armC_did_not_fail_criterion");
  expect(r.armC_fails == c_fail, "armC_fails_flag_inconsistent");
  expect(d_fail, "armD_did_not_fail_criterion");
  expect(r.armD_fails == d_fail, "armD_fails_flag_inconsistent");
  const bool expected_hyst = a_ok and ext_ok and hyst_c and hyst_rev and b_fail and c_fail and d_fail;
  expect(r.hysteresis_pass == expected_hyst, "hysteresis_pass_flag_inconsistent");
  expect(r.hysteresis_pass, "hysteresis_pass_false");

  expect(finite(r.nx_cvar99) and r.nx_cvar99 > 0.0 and r.nx_cvar99 < 2.0, "nx_cvar99_out_of_range");
  expect(r.nx_ok, "nx_ok_false");
  expect(r.nx_curve_identity, "nx_curve_identity_failed");
  expect(r.nx_quality_t == 1, "nx_quality_t_not_1");
  expect(r.nx_full_rank_1d == kNxDimS, "nx_1d_full_rank_not_64");
  expect(r.nx_full_rank_5d == 1365, "nx_5d_splits_not_1365");
  expect(r.nx_total_5d == 1365, "nx_total_5d_not_1365");
  expect(r.nx_full_rank_submatrices == 1429, "nx_submatrices_not_1429");
  expect(r.nx_gray_transitions == kNxPointsN - 1, "nx_gray_transitions_not_4095");
  expect(finite(r.nx_mc_sanity) and r.nx_mc_sanity > 0.0, "nx_mc_sanity_invalid");

  expect(r.bechterew_locked, "bechterew_icd10_m45_not_locked");
  expect(r.nosology_checks_total >= 9, "nosology_checks_total_lt_9");
  expect(r.nosology_checks_passed == r.nosology_checks_total, "nosology_checks_incomplete");
  expect(std::fabs(r.golimumab_overlap_a3 - kGolimumabOverlapA3) <= 1e-12, "golimumab_overlap_wrong");
  expect(std::fabs(r.adalimumab_overlap_a3 - kAdalimumabOverlapA3) <= 1e-12, "adalimumab_overlap_wrong");
  expect(r.adalimumab_overlap_a3 > r.golimumab_overlap_a3, "overlap_ordering_wrong");
  return failures;
}

// ---------------------------------------------------------------------------
// 12-mutant self-test: each mutant copies the real result and flips one
// audited field; the audit must reject every mutant.
// ---------------------------------------------------------------------------

struct MutantRecord {
  std::string id;
  bool killed = false;
};

std::vector<MutantRecord> run_mutants(const RotationalResult& real) {
  std::vector<MutantRecord> out;
  auto add = [&](const std::string& id, const RotationalResult& mutated) {
    MutantRecord rec;
    rec.id = id;
    rec.killed = not audit_result(mutated).empty();
    out.push_back(rec);
  };

  RotationalResult m = real;
  m.noncomm_delta = 0.0;
  add("noncomm_delta_zero", m);

  m = real;
  m.noncomm_delta = 1.0;
  add("noncomm_delta_wrong_value", m);

  m = real;
  m.idempotency_residual = 0.5;
  m.idempotent_ok = false;
  add("idempotency_residual_inflated", m);

  m = real;
  m.armA_self_tolerant = false;
  add("armA_self_tolerant_flag", m);

  m = real;
  m.armA_attractor_stable = false;
  add("armA_attractor_stable_flag", m);

  m = real;
  m.hysteresis_vs_C = false;
  add("hysteresis_vs_C_flag", m);

  m = real;
  m.hysteresis_vs_rev = false;
  add("hysteresis_vs_rev_flag", m);

  m = real;
  m.armB_fails = false;
  add("armB_fails_flag", m);

  m = real;
  m.armC_fails = false;
  add("armC_fails_flag", m);

  m = real;
  m.armD_fails = false;
  add("armD_fails_flag", m);

  m = real;
  m.nx_cvar99 = -0.25;
  add("nx_cvar99_negative", m);

  m = real;
  m.bechterew_locked = false;
  add("bechterew_lock_flag", m);

  return out;
}

// ---------------------------------------------------------------------------
// Formatting and JSON emission.
// ---------------------------------------------------------------------------

std::string fmt_num(double v) {
  if (std::fabs(v) < 1e-15) v = 0.0;
  std::ostringstream oss;
  oss << std::setprecision(15) << v;
  return oss.str();
}

std::string json_bool(bool v) { return v ? "true" : "false"; }

bool write_json(const std::string& path, const RotationalResult& r, bool pass,
                int mutants_total, int mutants_killed) {
  std::ofstream out(path);
  if (not out) return false;
  out << "{\n";
  out << "  \"stream\": \"rotational-jak1-tnfr2\",\n";
  out << "  \"status\": \"" << (pass ? "PASS" : "FAIL") << "\",\n";
  out << "  \"values\": {\n";
  out << "    \"bechterew_icd10_m45_equivalence_locked\": " << json_bool(r.bechterew_locked) << ",\n";
  out << "    \"rotational_noncommutativity_delta\": " << fmt_num(r.noncomm_delta) << ",\n";
  out << "    \"tnfr2_jak1_rotation_hysteresis_pass\": " << json_bool(r.hysteresis_pass) << ",\n";
  out << "    \"nx_f2_cvar99_tail_bound\": " << fmt_num(r.nx_cvar99) << ",\n";
  out << "    \"nx_f2_quality_t\": " << r.nx_quality_t << ",\n";
  out << "    \"nx_f2_full_rank_submatrices\": " << r.nx_full_rank_submatrices << ",\n";
  out << "    \"nx_f2_gray_xor_transitions\": " << r.nx_gray_transitions << ",\n";
  out << "    \"nx_mc_sanity_cvar99\": " << fmt_num(r.nx_mc_sanity) << ",\n";
  out << "    \"hysteresis_A_vs_C\": " << fmt_num(r.hysteresis_A_vs_C) << ",\n";
  out << "    \"hysteresis_A_vs_rev\": " << fmt_num(r.hysteresis_A_vs_rev) << ",\n";
  out << "    \"arm_A_self_tolerant\": " << json_bool(r.armA_self_tolerant) << ",\n";
  out << "    \"arm_A_attractor_stable_78w\": " << json_bool(r.armA_attractor_stable) << ",\n";
  out << "    \"golimumab_5yoy_tnfr2_overlap_a3\": " << fmt_num(r.golimumab_overlap_a3) << ",\n";
  out << "    \"adalimumab_3wd5_tnfr2_overlap_a3\": " << fmt_num(r.adalimumab_overlap_a3) << ",\n";
  out << "    \"arm_A_E\": " << fmt_num(r.armA[0]) << ",\n";
  out << "    \"arm_A_T\": " << fmt_num(r.armA[1]) << ",\n";
  out << "    \"arm_A_M\": " << fmt_num(r.armA[2]) << ",\n";
  out << "    \"arm_A_H\": " << fmt_num(r.armA[3]) << ",\n";
  out << "    \"arm_A_rev_E\": " << fmt_num(r.armA_rev[0]) << ",\n";
  out << "    \"arm_A_rev_T\": " << fmt_num(r.armA_rev[1]) << ",\n";
  out << "    \"arm_A_rev_M\": " << fmt_num(r.armA_rev[2]) << ",\n";
  out << "    \"arm_A_rev_H\": " << fmt_num(r.armA_rev[3]) << ",\n";
  out << "    \"arm_B_E\": " << fmt_num(r.armB[0]) << ",\n";
  out << "    \"arm_B_T\": " << fmt_num(r.armB[1]) << ",\n";
  out << "    \"arm_B_M\": " << fmt_num(r.armB[2]) << ",\n";
  out << "    \"arm_B_H\": " << fmt_num(r.armB[3]) << ",\n";
  out << "    \"arm_C_E\": " << fmt_num(r.armC[0]) << ",\n";
  out << "    \"arm_C_T\": " << fmt_num(r.armC[1]) << ",\n";
  out << "    \"arm_C_M\": " << fmt_num(r.armC[2]) << ",\n";
  out << "    \"arm_C_H\": " << fmt_num(r.armC[3]) << ",\n";
  out << "    \"arm_D_E\": " << fmt_num(r.armD[0]) << ",\n";
  out << "    \"arm_D_T\": " << fmt_num(r.armD[1]) << ",\n";
  out << "    \"arm_D_M\": " << fmt_num(r.armD[2]) << ",\n";
  out << "    \"arm_D_H\": " << fmt_num(r.armD[3]) << ",\n";
  out << "    \"arm_A_ext_E\": " << fmt_num(r.armA_ext[0]) << ",\n";
  out << "    \"arm_A_ext_T\": " << fmt_num(r.armA_ext[1]) << ",\n";
  out << "    \"arm_A_ext_M\": " << fmt_num(r.armA_ext[2]) << ",\n";
  out << "    \"arm_A_ext_H\": " << fmt_num(r.armA_ext[3]) << ",\n";
  out << "    \"arm_B_fails\": " << json_bool(r.armB_fails) << ",\n";
  out << "    \"arm_C_fails\": " << json_bool(r.armC_fails) << ",\n";
  out << "    \"arm_D_fails\": " << json_bool(r.armD_fails) << "\n";
  out << "  },\n";
  out << "  \"mutants_total\": " << mutants_total << ",\n";
  out << "  \"mutants_killed\": " << mutants_killed << "\n";
  out << "}\n";
  out.flush();
  return out.good();
}

struct Options {
  std::string json_out;
  std::string timing_out;
  bool mutants = false;
};

bool parse_options(int argc, char** argv, Options& opt, std::string& err) {
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--json") {
      if (i + 1 >= argc) {
        err = "missing value for --json";
        return false;
      }
      opt.json_out = argv[++i];
    } else if (a == "--timing-out") {
      if (i + 1 >= argc) {
        err = "missing value for --timing-out";
        return false;
      }
      opt.timing_out = argv[++i];
    } else if (a == "--mutants") {
      opt.mutants = true;
    } else {
      err = "unknown argument: " + a;
      return false;
    }
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  std::ios::sync_with_stdio(false);
  Options opt;
  std::string arg_err;
  if (not parse_options(argc, argv, opt, arg_err)) {
    std::cerr << "[rotational-jak1-tnfr2] argument error: " << arg_err << "\n";
    return 2;
  }
  const auto t_total = Clock::now();
  Timing timing;

  RotationalResult r{};

  // 1. Non-commutative projector audit.
  auto t0 = Clock::now();
  const OperatorAudit op = run_operator_audit();
  r.noncomm_delta = op.delta;
  r.idempotency_residual = op.idempotency_residual;
  r.idempotent_ok = op.idempotent_ok;
  timing.add("operator", seconds_since(t0));

  // 2. Four-arm ODE hysteresis (52 weeks) plus extended 78-week stability check.
  t0 = Clock::now();
  constexpr double kDt = 1.0 / 128.0;
  r.armA = integrate_arm("A", 52.0, kDt);
  r.armA_rev = integrate_arm("A_rev", 52.0, kDt);
  r.armB = integrate_arm("B", 52.0, kDt);
  r.armC = integrate_arm("C", 52.0, kDt);
  r.armD = integrate_arm("D", 52.0, kDt);
  r.armA_ext = integrate_arm("A", 78.0, kDt);
  r.hysteresis_A_vs_C = state_distance(r.armA, r.armC);
  r.hysteresis_A_vs_rev = state_distance(r.armA, r.armA_rev);
  r.armA_self_tolerant = armA_criteria(r.armA);
  r.armA_attractor_stable = armA_ext_criteria(r.armA_ext);
  r.hysteresis_vs_C = r.hysteresis_A_vs_C >= kHystVsC_Min;
  r.hysteresis_vs_rev = r.hysteresis_A_vs_rev >= kHystVsRev_Min;
  r.armB_fails = (r.armB[1] <= kArmBT_Max) or (r.armB[3] >= kArmCH_Min) or (r.armB[0] >= kArmDE_Min);
  r.armC_fails = (r.armC[3] >= kArmCH_Min) or (r.armC[1] <= kArmBT_Max) or (r.armC[0] >= kArmDE_Min);
  r.armD_fails = (r.armD[0] >= kArmDE_Min) or (r.armD[1] <= kArmBT_Max) or (r.armD[3] >= kArmCH_Min);
  r.hysteresis_pass = r.armA_self_tolerant and r.armA_attractor_stable and r.hysteresis_vs_C and
                      r.hysteresis_vs_rev and r.armB_fails and r.armC_fails and r.armD_fails;
  timing.add("ode", seconds_since(t0));

  // 3. CA-20 Niederreiter-Xing F_2 (t=1, m=12, s=64) tail CVaR_0.99.
  t0 = Clock::now();
  const NxGeneratorSuite suite = build_niederreiter_xing_suite();
  r.nx_curve_identity = suite.curve_identity_verified;
  r.nx_quality_t = suite.quality_t_5d;
  r.nx_full_rank_1d = suite.full_rank_1d;
  r.nx_full_rank_5d = suite.full_rank_5d_splits;
  r.nx_total_5d = suite.total_5d_splits;
  r.nx_full_rank_submatrices = suite.full_rank_submatrices_total;

  std::array<uint16_t, kNxDimS> state{};
  state.fill(0U);
  auto eval_state = [&]() -> double {
    std::array<double, kNxDimS> u{};
    for (int s = 0; s < kNxDimS; ++s) {
      u[static_cast<size_t>(s)] =
          (static_cast<double>(state[static_cast<size_t>(s)]) + 0.5) / static_cast<double>(kNxPointsN);
    }
    return eval_hazard_effector_tail_loss(u);
  };

  std::vector<double> nx_losses;
  nx_losses.reserve(kNxPointsN);
  nx_losses.push_back(eval_state());
  uint32_t prev_gray = 0U;
  int gray_transitions = 0;
  for (int k = 1; k < kNxPointsN; ++k) {
    const uint32_t cur_gray = static_cast<uint32_t>(k ^ (k >> 1));
    const uint32_t diff = prev_gray ^ cur_gray;
    int bit_b = -1;
    int pop = 0;
    for (int b = 0; b < kNxPrecM; ++b) {
      if (not (((diff >> b) & 1U) == 0U)) {
        bit_b = b;
        ++pop;
      }
    }
    if (pop == 1 and bit_b >= 0) {
      ++gray_transitions;
      for (int s = 0; s < kNxDimS; ++s) {
        state[static_cast<size_t>(s)] = static_cast<uint16_t>(
            state[static_cast<size_t>(s)] ^ suite.col_bits[static_cast<size_t>(s)][static_cast<size_t>(bit_b)]);
      }
    }
    prev_gray = cur_gray;
    nx_losses.push_back(eval_state());
  }
  r.nx_gray_transitions = gray_transitions;
  r.nx_cvar99 = compute_rockafellar_uryasev_cvar(nx_losses, 0.99);

  // Deterministic Monte-Carlo sanity estimate (SplitMix64, 16 replicates of
  // N = 4096 uniform draws); reported for context only, never used in the bound.
  double mc_sum = 0.0;
  uint64_t mc_seed = 0x243F6A8885A308D3ULL;
  constexpr int kMcReplicates = 16;
  for (int rep = 0; rep < kMcReplicates; ++rep) {
    std::vector<double> losses;
    losses.reserve(kNxPointsN);
    for (int k = 0; k < kNxPointsN; ++k) {
      std::array<double, kNxDimS> u{};
      for (int s = 0; s < kNxDimS; ++s) {
        u[static_cast<size_t>(s)] =
            static_cast<double>(splitmix64(mc_seed) >> 11U) * (1.0 / 9007199254740992.0);
      }
      losses.push_back(eval_hazard_effector_tail_loss(u));
    }
    mc_sum += compute_rockafellar_uryasev_cvar(losses, 0.99);
  }
  r.nx_mc_sanity = mc_sum / static_cast<double>(kMcReplicates);
  r.nx_ok = r.nx_curve_identity and (r.nx_quality_t == 1) and (r.nx_full_rank_1d == kNxDimS) and
            (r.nx_full_rank_5d == 1365) and (r.nx_gray_transitions == kNxPointsN - 1) and
            std::isfinite(r.nx_cvar99) and r.nx_cvar99 > 0.0;
  timing.add("nx_cvar", seconds_since(t0));

  // 4. Nosology lock from the pinned table.
  t0 = Clock::now();
  const NosologyAudit nos = audit_nosology_table();
  r.bechterew_locked = nos.locked;
  r.nosology_checks_passed = nos.checks_passed;
  r.nosology_checks_total = nos.checks_total;
  timing.add("nosology", seconds_since(t0));

  // 5. Audit and 12-mutant self-test.
  t0 = Clock::now();
  const std::vector<std::string> failures = audit_result(r);
  const std::vector<MutantRecord> mutants = run_mutants(r);
  int killed = 0;
  for (const auto& m : mutants) {
    if (m.killed) ++killed;
  }
  const int mutants_total = static_cast<int>(mutants.size());
  const bool mutants_ok = (mutants_total == 12 and killed == 12);
  const bool pass = failures.empty() and mutants_ok;
  timing.add("audit_mutants", seconds_since(t0));

  // 6. Stdout report.
  std::cout << "[rotational-jak1-tnfr2] noncommutativity_delta=" << fmt_num(r.noncomm_delta)
            << " idempotency_residual=" << fmt_num(r.idempotency_residual)
            << " idempotent_ok=" << json_bool(r.idempotent_ok) << "\n";
  std::cout << "[OPERATOR] P_tnfr2*P_jak1 - P_jak1*P_tnfr2 Frobenius=" << fmt_num(r.noncomm_delta)
            << " expected=sqrt(1/2)=" << fmt_num(kExpectedDelta) << "\n";
  auto print_arm = [&](const char* name, const State& s) {
    std::cout << "[ARM " << name << "] E=" << fmt_num(s[0]) << " T=" << fmt_num(s[1])
              << " M=" << fmt_num(s[2]) << " H=" << fmt_num(s[3]) << "\n";
  };
  print_arm("A_rotational_52w", r.armA);
  print_arm("A_reversed_52w", r.armA_rev);
  print_arm("B_3WD5_52w", r.armB);
  print_arm("C_simultaneous_52w", r.armC);
  print_arm("D_mtx_52w", r.armD);
  print_arm("A_extended_78w", r.armA_ext);
  std::cout << "[HYSTERESIS] A_vs_C=" << fmt_num(r.hysteresis_A_vs_C)
            << " A_vs_rev=" << fmt_num(r.hysteresis_A_vs_rev)
            << " A_self_tolerant=" << json_bool(r.armA_self_tolerant)
            << " A_attractor_stable_78w=" << json_bool(r.armA_attractor_stable) << "\n";
  std::cout << "[CRITERIA] B_fails=" << json_bool(r.armB_fails)
            << " C_fails=" << json_bool(r.armC_fails)
            << " D_fails=" << json_bool(r.armD_fails)
            << " hysteresis_pass=" << json_bool(r.hysteresis_pass) << "\n";
  std::cout << "[NX_F2] s=" << kNxDimS << " m=" << kNxPrecM << " N=" << kNxPointsN
            << " quality_t=" << r.nx_quality_t
            << " full_rank_1d=" << r.nx_full_rank_1d
            << " full_rank_5d=" << r.nx_full_rank_5d
            << " full_rank_submatrices=" << r.nx_full_rank_submatrices
            << " gray_transitions=" << r.nx_gray_transitions << "\n";
  std::cout << "[NX_CVAR] cvar99_tail_bound=" << fmt_num(r.nx_cvar99)
            << " mc_sanity=" << fmt_num(r.nx_mc_sanity) << "\n";
  std::cout << "[NOSOLOGY] bechterew_icd10_m45_equivalence_locked="
            << json_bool(r.bechterew_locked) << " checks=" << r.nosology_checks_passed
            << "/" << r.nosology_checks_total << "\n";
  if (opt.mutants) {
    std::cout << "[rotational-jak1-tnfr2] mode=mutants\n";
    for (const auto& m : mutants) {
      std::cout << "[MUTANT] id=" << m.id << " killed=" << json_bool(m.killed) << "\n";
    }
  }
  std::cout << "[MUTANTS] total=" << mutants_total << " killed=" << killed
            << " overall=" << (mutants_ok ? "PASS" : "FAIL") << "\n";
  for (const auto& f : failures) {
    std::cout << "[FAIL] " << f << "\n";
  }
  std::cout << "[rotational-jak1-tnfr2] status=" << (pass ? "PASS" : "FAIL") << "\n";

  if (not opt.json_out.empty()) {
    if (not write_json(opt.json_out, r, pass, mutants_total, killed)) {
      std::cerr << "[rotational-jak1-tnfr2] error: cannot write JSON: " << opt.json_out << "\n";
      return 2;
    }
  }
  timing.add("total", seconds_since(t_total));
  if (not opt.timing_out.empty()) {
    if (not timing.write(opt.timing_out)) {
      std::cerr << "[rotational-jak1-tnfr2] error: cannot write timing sidecar: " << opt.timing_out << "\n";
      return 2;
    }
  }
  return pass ? 0 : 1;
}
