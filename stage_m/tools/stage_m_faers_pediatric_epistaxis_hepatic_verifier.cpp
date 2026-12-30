// Stage M BO-OPEN-021 Pillar A: ClinicalTrials.gov MTX-confounder deconvolution verifier.
// Pure C++17. Reads frozen ClinicalTrials.gov v2 JSON records and the frozen SHA-512 manifest.
// Emits a deterministic JSON receipt. No network, no Python, no external libraries.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

// ---------------------------------------------------------------------------
// Minimal ordered JSON value model and writer (deterministic key order).
// ---------------------------------------------------------------------------

struct JVal {
  enum Kind { KNull, KBool, KNum, KStr, KArr, KObj };
  Kind kind = KNull;
  bool b = false;
  double num = 0.0;
  std::string str;
  std::vector<JVal> arr;
  std::vector<std::pair<std::string, JVal>> obj;
};

static JVal jnull() { return JVal(); }

static JVal jbool(bool v) {
  JVal j;
  j.kind = JVal::KBool;
  j.b = v;
  return j;
}

static JVal jnum(double v) {
  JVal j;
  j.kind = JVal::KNum;
  j.num = v;
  return j;
}

static JVal jint(long long v) {
  JVal j;
  j.kind = JVal::KNum;
  j.num = static_cast<double>(v);
  return j;
}

static JVal jstr(const std::string& v) {
  JVal j;
  j.kind = JVal::KStr;
  j.str = v;
  return j;
}

static JVal jarr(std::vector<JVal> v) {
  JVal j;
  j.kind = JVal::KArr;
  j.arr = std::move(v);
  return j;
}

static JVal jobj(std::vector<std::pair<std::string, JVal>> v) {
  JVal j;
  j.kind = JVal::KObj;
  j.obj = std::move(v);
  return j;
}

static std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
          out += buf;
        } else if (c == 0x21) {
          out += "\\u0021";
        } else if (c == 0x40) {
          out += "\\u0040";
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  return out;
}

static std::string num_text(double v) {
  if (v == 0.0) {
    return "0";
  }
  if (std::isnan(v)) {
    return "null";
  }
  if (std::isinf(v)) {
    return v > 0.0 ? "1e999" : "-1e999";
  }
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.17g", v);
  return std::string(buf);
}

static void json_dump_into(const JVal& v, int indent, std::string& out) {
  const std::string pad(static_cast<std::size_t>(indent) * 2, ' ');
  const std::string pad2(static_cast<std::size_t>(indent + 1) * 2, ' ');
  switch (v.kind) {
    case JVal::KNull: out += "null"; break;
    case JVal::KBool: out += v.b ? "true" : "false"; break;
    case JVal::KNum: out += num_text(v.num); break;
    case JVal::KStr: out += "\"" + json_escape(v.str) + "\""; break;
    case JVal::KArr: {
      if (v.arr.empty()) {
        out += "[]";
        break;
      }
      out += "[\n";
      for (std::size_t i = 0; i < v.arr.size(); ++i) {
        out += pad2;
        json_dump_into(v.arr[i], indent + 1, out);
        if (i + 1 < v.arr.size()) {
          out += ",";
        }
        out += "\n";
      }
      out += pad + "]";
      break;
    }
    case JVal::KObj: {
      if (v.obj.empty()) {
        out += "{}";
        break;
      }
      out += "{\n";
      for (std::size_t i = 0; i < v.obj.size(); ++i) {
        out += pad2 + "\"" + json_escape(v.obj[i].first) + "\": ";
        json_dump_into(v.obj[i].second, indent + 1, out);
        if (i + 1 < v.obj.size()) {
          out += ",";
        }
        out += "\n";
      }
      out += pad + "}";
      break;
    }
  }
}

static std::string json_dump(const JVal& v) {
  std::string out;
  json_dump_into(v, 0, out);
  out += "\n";
  return out;
}

// ---------------------------------------------------------------------------
// Minimal JSON parser (RFC 8259 subset sufficient for ClinicalTrials.gov v2).
// ---------------------------------------------------------------------------

class JsonParser {
 public:
  explicit JsonParser(const std::string& text) : s_(text) {}

  JVal parse() {
    skip_ws();
    JVal v = parse_value();
    skip_ws();
    if (pos_ not_eq s_.size()) {
      fail("trailing characters after JSON value");
    }
    return v;
  }

 private:
  const std::string& s_;
  std::size_t pos_ = 0;

  [[noreturn]] void fail(const std::string& msg) const {
    throw std::runtime_error("JSON parse error at byte " + std::to_string(pos_) + ": " + msg);
  }

  void skip_ws() {
    while (pos_ < s_.size()) {
      char c = s_[pos_];
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
        ++pos_;
      } else {
        break;
      }
    }
  }

  char peek() const {
    if (pos_ >= s_.size()) {
      fail("unexpected end of input");
    }
    return s_[pos_];
  }

  JVal parse_value() {
    skip_ws();
    char c = peek();
    if (c == '{') {
      return parse_object();
    }
    if (c == '[') {
      return parse_array();
    }
    if (c == '"') {
      return jstr(parse_string());
    }
    if (c == 't') {
      expect_literal("true");
      return jbool(true);
    }
    if (c == 'f') {
      expect_literal("false");
      return jbool(false);
    }
    if (c == 'n') {
      expect_literal("null");
      return jnull();
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
      return parse_number();
    }
    fail("unexpected value start");
  }

  void expect_literal(const char* lit) {
    std::size_t n = std::strlen(lit);
    if (pos_ + n > s_.size() || s_.compare(pos_, n, lit) not_eq 0) {
      fail(std::string("expected literal ") + lit);
    }
    pos_ += n;
  }

  JVal parse_object() {
    ++pos_;
    JVal v;
    v.kind = JVal::KObj;
    skip_ws();
    if (peek() == '}') {
      ++pos_;
      return v;
    }
    while (true) {
      skip_ws();
      if (peek() not_eq '"') {
        fail("expected object key string");
      }
      std::string key = parse_string();
      skip_ws();
      if (peek() not_eq ':') {
        fail("expected colon after object key");
      }
      ++pos_;
      JVal val = parse_value();
      v.obj.emplace_back(std::move(key), std::move(val));
      skip_ws();
      char c = peek();
      if (c == ',') {
        ++pos_;
        continue;
      }
      if (c == '}') {
        ++pos_;
        break;
      }
      fail("expected comma or closing brace");
    }
    return v;
  }

  JVal parse_array() {
    ++pos_;
    JVal v;
    v.kind = JVal::KArr;
    skip_ws();
    if (peek() == ']') {
      ++pos_;
      return v;
    }
    while (true) {
      v.arr.push_back(parse_value());
      skip_ws();
      char c = peek();
      if (c == ',') {
        ++pos_;
        continue;
      }
      if (c == ']') {
        ++pos_;
        break;
      }
      fail("expected comma or closing bracket");
    }
    return v;
  }

  static int hex_value(char c) {
    if (c >= '0' && c <= '9') {
      return c - '0';
    }
    if (c >= 'a' && c <= 'f') {
      return c - 'a' + 10;
    }
    if (c >= 'A' && c <= 'F') {
      return c - 'A' + 10;
    }
    return -1;
  }

  static void append_utf8(std::string& out, unsigned int cp) {
    if (cp <= 0x7F) {
      out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
      out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
      out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
      out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
  }

  unsigned int parse_hex4() {
    if (pos_ + 4 > s_.size()) {
      fail("truncated unicode escape");
    }
    unsigned int cp = 0;
    for (int i = 0; i < 4; ++i) {
      int hv = hex_value(s_[pos_ + static_cast<std::size_t>(i)]);
      if (hv < 0) {
        fail("bad unicode escape digit");
      }
      cp = (cp << 4) | static_cast<unsigned int>(hv);
    }
    pos_ += 4;
    return cp;
  }

  std::string parse_string() {
    if (peek() not_eq '"') {
      fail("expected string");
    }
    ++pos_;
    std::string out;
    while (true) {
      if (pos_ >= s_.size()) {
        fail("unterminated string");
      }
      unsigned char c = static_cast<unsigned char>(s_[pos_]);
      ++pos_;
      if (c == '"') {
        break;
      }
      if (c == '\\') {
        if (pos_ >= s_.size()) {
          fail("unterminated escape");
        }
        char e = s_[pos_++];
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            unsigned int cp = parse_hex4();
            if (cp >= 0xD800 && cp <= 0xDBFF && pos_ + 2 <= s_.size() && s_[pos_] == '\\' &&
                s_[pos_ + 1] == 'u') {
              pos_ += 2;
              unsigned int lo = parse_hex4();
              if (lo >= 0xDC00 && lo <= 0xDFFF) {
                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
              } else {
                append_utf8(out, cp);
                cp = lo;
              }
            }
            append_utf8(out, cp);
            break;
          }
          default:
            fail("bad escape sequence");
        }
        continue;
      }
      out.push_back(static_cast<char>(c));
    }
    return out;
  }

  JVal parse_number() {
    std::size_t start = pos_;
    if (s_[pos_] == '-') {
      ++pos_;
    }
    while (pos_ < s_.size()) {
      char c = s_[pos_];
      if ((c >= '0' && c <= '9') || c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-') {
        ++pos_;
      } else {
        break;
      }
    }
    std::string tok = s_.substr(start, pos_ - start);
    char* end = nullptr;
    double d = std::strtod(tok.c_str(), &end);
    if (end == tok.c_str() || *end not_eq '\0') {
      fail("bad number token");
    }
    return jnum(d);
  }
};

// ---------------------------------------------------------------------------
// SHA-512 (FIPS 180-4), used to verify frozen input digests.
// ---------------------------------------------------------------------------

class Sha512 {
 public:
  Sha512() {
    h_ = {0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL,
          0xa54ff53a5f1d36f1ULL, 0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
          0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL};
    len_lo_ = 0;
    len_hi_ = 0;
    buf_len_ = 0;
  }

  void update(const unsigned char* data, std::size_t len) {
    std::size_t i = 0;
    while (i < len) {
      std::size_t take = 128 - buf_len_;
      if (take > len - i) {
        take = len - i;
      }
      std::memcpy(buf_ + buf_len_, data + i, take);
      buf_len_ += take;
      i += take;
      add_len(take);
      if (buf_len_ == 128) {
        compress(buf_);
        buf_len_ = 0;
      }
    }
  }

  std::string hex() {
    unsigned long long bits_lo = len_lo_ << 3;
    unsigned long long bits_hi = (len_hi_ << 3) | (len_lo_ >> 61);
    unsigned char pad = 0x80;
    update(&pad, 1);
    unsigned char zero = 0;
    while (buf_len_ not_eq 112) {
      update(&zero, 1);
    }
    unsigned char lenbuf[16];
    for (int i = 0; i < 8; ++i) {
      lenbuf[i] = static_cast<unsigned char>((bits_hi >> (56 - 8 * i)) & 0xFF);
      lenbuf[8 + i] = static_cast<unsigned char>((bits_lo >> (56 - 8 * i)) & 0xFF);
    }
    update(lenbuf, 16);
    std::string out;
    out.reserve(128);
    static const char* hexd = "0123456789abcdef";
    for (int i = 0; i < 8; ++i) {
      for (int j = 15; j >= 0; --j) {
        out.push_back(hexd[(h_[static_cast<std::size_t>(i)] >> (4 * j)) & 0xF]);
      }
    }
    return out;
  }

 private:
  std::array<unsigned long long, 8> h_{};
  unsigned char buf_[128]{};
  std::size_t buf_len_ = 0;
  unsigned long long len_lo_ = 0;
  unsigned long long len_hi_ = 0;

  void add_len(std::size_t n) {
    unsigned long long old = len_lo_;
    len_lo_ += static_cast<unsigned long long>(n);
    if (len_lo_ < old) {
      ++len_hi_;
    }
  }

  static unsigned long long rotr(unsigned long long x, int n) {
    return (x >> n) | (x << (64 - n));
  }

  void compress(const unsigned char* block) {
    static const unsigned long long K[80] = {
        0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL, 0xb5c0fbcfec4d3b2fULL, 0xe9b5dba58189dbbcULL,
        0x3956c25bf348b538ULL, 0x59f111f1b605d019ULL, 0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL,
        0xd807aa98a3030242ULL, 0x12835b0145706fbeULL, 0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL,
        0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL, 0x9bdc06a725c71235ULL, 0xc19bf174cf692694ULL,
        0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL, 0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL,
        0x2de92c6f592b0275ULL, 0x4a7484aa6ea6e483ULL, 0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL,
        0x983e5152ee66dfabULL, 0xa831c66d2db43210ULL, 0xb00327c898fb213fULL, 0xbf597fc7beef0ee4ULL,
        0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL, 0x06ca6351e003826fULL, 0x142929670a0e6e70ULL,
        0x27b70a8546d22ffcULL, 0x2e1b21385c26c926ULL, 0x4d2c6dfc5ac42aedULL, 0x53380d139d95b3dfULL,
        0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL, 0x81c2c92e47edaee6ULL, 0x92722c851482353bULL,
        0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL, 0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL,
        0xd192e819d6ef5218ULL, 0xd69906245565a910ULL, 0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL,
        0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL, 0x2748774cdf8eeb99ULL, 0x34b0bcb5e19b48a8ULL,
        0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL, 0x5b9cca4f7763e373ULL, 0x682e6ff3d6b2b8a3ULL,
        0x748f82ee5defb2fcULL, 0x78a5636f43172f60ULL, 0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL,
        0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL, 0xbef9a3f7b2c67915ULL, 0xc67178f2e372532bULL,
        0xca273eceea26619cULL, 0xd186b8c721c0c207ULL, 0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL,
        0x06f067aa72176fbaULL, 0x0a637dc5a2c898a6ULL, 0x113f9804bef90daeULL, 0x1b710b35131c471bULL,
        0x28db77f523047d84ULL, 0x32caab7b40c72493ULL, 0x3c9ebe0a15c9bebcULL, 0x431d67c49c100d4cULL,
        0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL, 0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL};
    unsigned long long w[80];
    for (int i = 0; i < 16; ++i) {
      unsigned long long x = 0;
      for (int j = 0; j < 8; ++j) {
        x = (x << 8) | static_cast<unsigned long long>(block[i * 8 + j]);
      }
      w[i] = x;
    }
    for (int i = 16; i < 80; ++i) {
      unsigned long long s0 = rotr(w[i - 15], 1) ^ rotr(w[i - 15], 8) ^ (w[i - 15] >> 7);
      unsigned long long s1 = rotr(w[i - 2], 19) ^ rotr(w[i - 2], 61) ^ (w[i - 2] >> 6);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    unsigned long long a = h_[0], b = h_[1], c = h_[2], d = h_[3];
    unsigned long long e = h_[4], f = h_[5], g = h_[6], h = h_[7];
    for (int i = 0; i < 80; ++i) {
      unsigned long long S1 = rotr(e, 14) ^ rotr(e, 18) ^ rotr(e, 41);
      unsigned long long ch = (e & f) ^ ((~e) & g);
      unsigned long long temp1 = h + S1 + ch + K[i] + w[i];
      unsigned long long S0 = rotr(a, 28) ^ rotr(a, 34) ^ rotr(a, 39);
      unsigned long long maj = (a & b) ^ (a & c) ^ (b & c);
      unsigned long long temp2 = S0 + maj;
      h = g;
      g = f;
      f = e;
      e = d + temp1;
      d = c;
      c = b;
      b = a;
      a = temp1 + temp2;
    }
    h_[0] += a;
    h_[1] += b;
    h_[2] += c;
    h_[3] += d;
    h_[4] += e;
    h_[5] += f;
    h_[6] += g;
    h_[7] += h;
  }
};

static std::string sha512_hex(const std::string& data) {
  Sha512 h;
  h.update(reinterpret_cast<const unsigned char*>(data.data()), data.size());
  return h.hex();
}

// ---------------------------------------------------------------------------
// Exact statistics: Clopper-Pearson, Fisher-Irwin, Hoeffding, normal power.
// ---------------------------------------------------------------------------

[[maybe_unused]] static double norm_cdf(double x) {
  return 0.5 * (1.0 + std::erf(x / std::sqrt(2.0)));
}

static double beta_cf(double a, double b, double x) {
  const int maxit = 300;
  const double eps = 3.0e-14;
  const double fpmin = 1.0e-300;
  double qab = a + b;
  double qap = a + 1.0;
  double qam = a - 1.0;
  double c = 1.0;
  double d = 1.0 - qab * x / qap;
  if (std::fabs(d) < fpmin) {
    d = fpmin;
  }
  d = 1.0 / d;
  double h = d;
  for (int m = 1; m <= maxit; ++m) {
    int m2 = 2 * m;
    double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
    d = 1.0 + aa * d;
    if (std::fabs(d) < fpmin) {
      d = fpmin;
    }
    c = 1.0 + aa / c;
    if (std::fabs(c) < fpmin) {
      c = fpmin;
    }
    d = 1.0 / d;
    h *= d * c;
    aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
    d = 1.0 + aa * d;
    if (std::fabs(d) < fpmin) {
      d = fpmin;
    }
    c = 1.0 + aa / c;
    if (std::fabs(c) < fpmin) {
      c = fpmin;
    }
    d = 1.0 / d;
    double del = d * c;
    h *= del;
    if (std::fabs(del - 1.0) < eps) {
      break;
    }
  }
  return h;
}

static double betainc(double a, double b, double x) {
  if (x <= 0.0) {
    return 0.0;
  }
  if (x >= 1.0) {
    return 1.0;
  }
  double bt = std::exp(std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) + a * std::log(x) +
                       b * std::log(1.0 - x));
  if (x < (a + 1.0) / (a + b + 2.0)) {
    return bt * beta_cf(a, b, x) / a;
  }
  return 1.0 - bt * beta_cf(b, a, 1.0 - x) / b;
}

static double beta_quantile(double p, double a, double b) {
  if (p <= 0.0) {
    return 0.0;
  }
  if (p >= 1.0) {
    return 1.0;
  }
  double lo = 0.0;
  double hi = 1.0;
  for (int i = 0; i < 200; ++i) {
    double mid = 0.5 * (lo + hi);
    if (betainc(a, b, mid) < p) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return 0.5 * (lo + hi);
}

struct Interval {
  double lo = 0.0;
  double hi = 1.0;
};

static Interval clopper_pearson(int k, int n, double alpha) {
  Interval iv;
  if (n <= 0) {
    return iv;
  }
  iv.lo = (k <= 0) ? 0.0 : beta_quantile(alpha / 2.0, static_cast<double>(k), static_cast<double>(n - k + 1));
  iv.hi = (k >= n) ? 1.0 : beta_quantile(1.0 - alpha / 2.0, static_cast<double>(k + 1), static_cast<double>(n - k));
  return iv;
}

static double log_binom_pmf(int k, int n, double p) {
  if (k < 0 || k > n) {
    return -std::numeric_limits<double>::infinity();
  }
  if (p <= 0.0) {
    return k == 0 ? 0.0 : -std::numeric_limits<double>::infinity();
  }
  if (p >= 1.0) {
    return k == n ? 0.0 : -std::numeric_limits<double>::infinity();
  }
  return std::lgamma(static_cast<double>(n) + 1.0) - std::lgamma(static_cast<double>(k) + 1.0) -
         std::lgamma(static_cast<double>(n - k) + 1.0) + k * std::log(p) + (n - k) * std::log(1.0 - p);
}

static double fisher_irwin_two_sided(int k, int n, double p0) {
  if (n <= 0) {
    return 1.0;
  }
  double obs = log_binom_pmf(k, n, p0);
  if (not std::isfinite(obs)) {
    return 0.0;
  }
  double sum = 0.0;
  for (int j = 0; j <= n; ++j) {
    double lp = log_binom_pmf(j, n, p0);
    if (lp <= obs + 1.0e-12) {
      sum += std::exp(lp);
    }
  }
  if (sum > 1.0) {
    sum = 1.0;
  }
  return sum;
}

[[maybe_unused]] static double hoeffding_epsilon(int n, int d, double alpha) {
  if (n <= 0 || d <= 0 || alpha <= 0.0 || alpha >= 1.0) {
    return 1.0;
  }
  double val = (8.0 * static_cast<double>(d) * std::log(2.0) + std::log(2.0 / alpha)) /
               (2.0 * static_cast<double>(n));
  return std::sqrt(val);
}

[[maybe_unused]] static double two_proportion_power(double p1, double p2, double n_per_arm, double alpha) {
  if (n_per_arm <= 0.0) {
    return 0.0;
  }
  double delta = std::fabs(p2 - p1);
  double pbar = 0.5 * (p1 + p2);
  double se0 = std::sqrt(2.0 * pbar * (1.0 - pbar) / n_per_arm);
  double se1 = std::sqrt((p1 * (1.0 - p1) + p2 * (1.0 - p2)) / n_per_arm);
  if (se1 <= 0.0) {
    return delta > 0.0 ? 1.0 : 0.0;
  }
  // Normal quantile for alpha/2 (two-sided). alpha is fixed at 0.05 in this verifier.
  double zcrit = 1.959963984540054;
  if (alpha not_eq 0.05) {
    // Bisection on the standard normal CDF, deterministic and build-independent.
    double lo = 0.0;
    double hi = 10.0;
    for (int i = 0; i < 200; ++i) {
      double mid = 0.5 * (lo + hi);
      if (norm_cdf(mid) < 1.0 - alpha / 2.0) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    zcrit = 0.5 * (lo + hi);
  }
  double z1 = (delta - zcrit * se0) / se1;
  double z2 = (-delta - zcrit * se0) / se1;
  return norm_cdf(z1) + norm_cdf(z2);
}


static std::string lower_copy(const std::string& s) {
  std::string out = s;
  for (char& c : out) {
    if (c >= 'A' && c <= 'Z') {
      c = static_cast<char>(c - 'A' + 'a');
    }
  }
  return out;
}

[[maybe_unused]] static bool contains_ci(const std::string& haystack, const std::string& needle) {
  return lower_copy(haystack).find(lower_copy(needle)) not_eq std::string::npos;
}

static const JVal* find_key(const JVal& obj, const std::string& key) {
  if (obj.kind not_eq JVal::KObj) {
    return nullptr;
  }
  for (const auto& kv : obj.obj) {
    if (kv.first == key) {
      return &kv.second;
    }
  }
  return nullptr;
}

static const JVal* path(const JVal& root, std::initializer_list<const char*> keys) {
  const JVal* cur = &root;
  for (const char* k : keys) {
    cur = find_key(*cur, k);
    if (cur == nullptr) {
      return nullptr;
    }
  }
  return cur;
}

[[maybe_unused]] static std::string jstring_or_empty(const JVal* v) {
  if (v not_eq nullptr && v->kind == JVal::KStr) {
    return v->str;
  }
  return std::string();
}

static std::string read_file(const fs::path& p) {
  std::ifstream in(p, std::ios::binary);
  if (not in) {
    throw std::runtime_error("cannot open file: " + p.string());
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  if (not in.good() and not in.eof()) {
    throw std::runtime_error("read error: " + p.string());
  }
  return ss.str();
}

struct ManifestEntry {
  std::string digest;
  std::string relpath;
};

static std::vector<ManifestEntry> read_manifest(const fs::path& p) {
  std::string text = read_file(p);
  std::vector<ManifestEntry> out;
  std::istringstream in(text);
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty()) {
      continue;
    }
    std::size_t sp = line.find("  ");
    if (sp == std::string::npos) {
      continue;
    }
    ManifestEntry e;
    e.digest = line.substr(0, sp);
    e.relpath = line.substr(sp + 2);
    out.push_back(e);
  }
  return out;
}

static std::string basename_of(const std::string& p) {
  std::size_t slash = p.find_last_of('/');
  if (slash == std::string::npos) {
    return p;
  }
  return p.substr(slash + 1);
}

static std::vector<std::string> list_json_files(const fs::path& dir) {
  std::vector<std::string> names;
  if (not fs::exists(dir) or not fs::is_directory(dir)) {
    throw std::runtime_error("input directory missing: " + dir.string());
  }
  for (const auto& entry : fs::directory_iterator(dir)) {
    if (not entry.is_regular_file()) {
      continue;
    }
    std::string name = entry.path().filename().string();
    if (name.size() > 5 and name.substr(name.size() - 5) == ".json") {
      names.push_back(name);
    }
  }
  std::sort(names.begin(), names.end());
  return names;
}

static JVal vec_str(const std::vector<std::string>& v) {
  std::vector<JVal> a;
  a.reserve(v.size());
  for (const auto& s : v) {
    a.push_back(jstr(s));
  }
  return jarr(std::move(a));
}

[[maybe_unused]] static JVal vec_num(const std::vector<double>& v) {
  std::vector<JVal> a;
  a.reserve(v.size());
  for (double x : v) {
    a.push_back(jnum(x));
  }
  return jarr(std::move(a));
}

// FAERS Pillar C: pediatric epistaxis, hepatic/ALT disproportionality, and Omega_12
// dual-immunosuppression interaction verifier. Pure C++17, deterministic JSON receipt.

static double hypergeom_pmf(int x, int r1, int r2, int c1) {
  int n = r1 + r2;
  if (x < 0 or x > r1 or c1 - x < 0 or c1 - x > r2) {
    return 0.0;
  }
  double lp = std::lgamma(static_cast<double>(r1) + 1.0) - std::lgamma(static_cast<double>(x) + 1.0) -
              std::lgamma(static_cast<double>(r1 - x) + 1.0) +
              std::lgamma(static_cast<double>(r2) + 1.0) - std::lgamma(static_cast<double>(c1 - x) + 1.0) -
              std::lgamma(static_cast<double>(r2 - c1 + x) + 1.0) -
              (std::lgamma(static_cast<double>(n) + 1.0) - std::lgamma(static_cast<double>(c1) + 1.0) -
               std::lgamma(static_cast<double>(n - c1) + 1.0));
  return std::exp(lp);
}

static double fisher_exact_2x2(int a, int b, int c, int d) {
  int r1 = a + b;
  int r2 = c + d;
  int c1 = a + c;
  double obs = hypergeom_pmf(a, r1, r2, c1);
  double sum = 0.0;
  int lo = std::max(0, c1 - r2);
  int hi = std::min(r1, c1);
  for (int x = lo; x <= hi; ++x) {
    double p = hypergeom_pmf(x, r1, r2, c1);
    if (p <= obs * (1.0 + 1.0e-12)) {
      sum += p;
    }
  }
  if (sum > 1.0) {
    sum = 1.0;
  }
  return sum;
}

static std::string stem_of(const std::string& name) {
  if (name.size() > 5 and name.substr(name.size() - 5) == ".json") {
    return name.substr(0, name.size() - 5);
  }
  return name;
}

struct ReactionFile {
  std::string stem;
  std::map<std::string, long long> counts;
  long long census_sum = 0;
  long long cutoff = 0;
  int rows = 0;
  bool has_term(const std::string& t) const { return counts.find(t) not_eq counts.end(); }
  long long get(const std::string& t) const {
    auto it = counts.find(t);
    return it == counts.end() ? 0 : it->second;
  }
};

static long long sum_terms(const ReactionFile& rf, const std::vector<std::string>& terms,
                           std::vector<std::pair<std::string, long long>>& detail) {
  long long s = 0;
  for (const auto& t : terms) {
    long long c = rf.get(t);
    if (c > 0) {
      s += c;
      detail.emplace_back(t, c);
    }
  }
  return s;
}

static const ReactionFile& require_reaction(const std::map<std::string, ReactionFile>& m, const std::string& k) {
  auto it = m.find(k);
  if (it == m.end()) {
    throw std::runtime_error("missing reaction file: " + k);
  }
  return it->second;
}

static long long require_meta(const std::map<std::string, long long>& m, const std::string& k) {
  auto it = m.find(k);
  if (it == m.end()) {
    throw std::runtime_error("missing meta total: " + k);
  }
  return it->second;
}

static JVal detail_array(const std::vector<std::pair<std::string, long long>>& detail) {
  std::vector<JVal> a;
  for (const auto& kv : detail) {
    a.push_back(jobj({{"term", jstr(kv.first)}, {"count", jint(kv.second)}}));
  }
  return jarr(std::move(a));
}

struct CliC {
  std::string faers_dir = "stage_m_raw_registries/faers";
  std::string ctgov_dir = "stage_m_raw_registries/ctgov";
  std::string manifest = "stage_m_raw_registries/STAGE_M_RAW_REGISTRIES.sha512";
  std::string out = "stage_m/receipts/stage_m_faers_epistaxis_o3.json";
};

static CliC parse_cli_c(int argc, char** argv) {
  CliC cli;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto need = [&](const char* flag) -> std::string {
      if (i + 1 >= argc) {
        throw std::runtime_error(std::string("missing value for ") + flag);
      }
      return std::string(argv[++i]);
    };
    if (a == "--faers-dir") {
      cli.faers_dir = need("--faers-dir");
    } else if (a == "--ctgov-dir") {
      cli.ctgov_dir = need("--ctgov-dir");
    } else if (a == "--registries-sha512") {
      cli.manifest = need("--registries-sha512");
    } else if (a == "--out") {
      cli.out = need("--out");
    } else if (a == "--help" or a == "-h") {
      std::cout << "usage: stage_m_faers_pediatric_epistaxis_hepatic_verifier --faers-dir DIR "
                   "--registries-sha512 FILE --out FILE\n";
      std::exit(0);
    } else {
      throw std::runtime_error("unknown argument: " + a);
    }
  }
  return cli;
}

int main(int argc, char** argv) {
  try {
    CliC cli = parse_cli_c(argc, argv);

    // ---- Input inventory and SHA-512 verification -------------------------
    std::vector<std::string> files = list_json_files(cli.faers_dir);
    std::vector<ManifestEntry> manifest = read_manifest(cli.manifest);
    std::map<std::string, std::string> digest_by_name;
    int manifest_faers_entries = 0;
    for (const auto& e : manifest) {
      if (e.relpath.rfind("faers/", 0) == 0) {
        digest_by_name[basename_of(e.relpath)] = e.digest;
        ++manifest_faers_entries;
      }
    }

    std::vector<std::string> hash_ok_names;
    std::vector<std::string> hash_mismatch_names;
    std::vector<std::string> hash_missing_manifest_names;
    std::vector<std::string> parse_errors;
    std::map<std::string, long long> meta_totals;
    std::map<std::string, ReactionFile> reactions;
    int meta_files = 0;
    int reaction_files = 0;
    int reaction_rows_total = 0;
    int meta_totals_present = 0;
    std::vector<std::string> meta_file_names;
    std::vector<std::string> reaction_file_names;

    for (const std::string& name : files) {
      fs::path fp = fs::path(cli.faers_dir) / name;
      std::string raw = read_file(fp);
      std::string digest = sha512_hex(raw);
      auto it = digest_by_name.find(name);
      if (it == digest_by_name.end()) {
        hash_missing_manifest_names.push_back(name);
      } else if (it->second == digest) {
        hash_ok_names.push_back(name);
      } else {
        hash_mismatch_names.push_back(name);
      }

      JVal root;
      try {
        JsonParser parser(raw);
        root = parser.parse();
      } catch (const std::exception& ex) {
        parse_errors.push_back(name + ": " + ex.what());
        continue;
      }

      std::string stem = stem_of(name);
      bool is_meta = (stem.size() >= 5 and stem.substr(stem.size() - 5) == "_meta");
      if (is_meta) {
        ++meta_files;
        meta_file_names.push_back(stem);
        const JVal* total = path(root, {"meta", "results", "total"});
        if (total not_eq nullptr and total->kind == JVal::KNum and std::isfinite(total->num)) {
          meta_totals[stem] = static_cast<long long>(std::llround(total->num));
          ++meta_totals_present;
        } else {
          parse_errors.push_back(name + ": missing meta.results.total");
        }
      } else {
        ++reaction_files;
        reaction_file_names.push_back(stem);
        ReactionFile rf;
        rf.stem = stem;
        const JVal* results = find_key(root, "results");
        if (results == nullptr or results->kind not_eq JVal::KArr) {
          parse_errors.push_back(name + ": missing results array");
          continue;
        }
        rf.rows = static_cast<int>(results->arr.size());
        reaction_rows_total += rf.rows;
        bool first = true;
        long long min_count = 0;
        for (const JVal& item : results->arr) {
          std::string term = jstring_or_empty(find_key(item, "term"));
          const JVal* cnt = find_key(item, "count");
          if (term.empty() or cnt == nullptr or cnt->kind not_eq JVal::KNum or not std::isfinite(cnt->num) or
              cnt->num < 0.0) {
            parse_errors.push_back(name + ": malformed results entry");
            continue;
          }
          long long c = static_cast<long long>(std::llround(cnt->num));
          rf.counts[term] = c;
          rf.census_sum += c;
          if (first or c < min_count) {
            min_count = c;
            first = false;
          }
        }
        rf.cutoff = first ? 0 : min_count;
        reactions[stem] = std::move(rf);
      }
    }

    std::sort(meta_file_names.begin(), meta_file_names.end());
    std::sort(reaction_file_names.begin(), reaction_file_names.end());

    // ---- Meta totals ------------------------------------------------------
    const long long faers_all_total = require_meta(meta_totals, "faers_all_total_meta");
    const long long faers_pediatric_total = require_meta(meta_totals, "faers_pediatric_total_meta");
    const long long mtx_all_total = require_meta(meta_totals, "mtx_all_total_meta");
    const long long mtx_pediatric_total = require_meta(meta_totals, "mtx_pediatric_total_meta");
    const long long mtx_epistaxis_total = require_meta(meta_totals, "mtx_epistaxis_total_meta");
    const long long mtx_epistaxis_thrombo = require_meta(meta_totals, "mtx_epistaxis_with_thrombocytopenia_meta");
    const long long mtx_pediatric_epistaxis_total = require_meta(meta_totals, "mtx_pediatric_epistaxis_total_meta");
    const long long mtx_pediatric_epistaxis_thrombo =
        require_meta(meta_totals, "mtx_pediatric_epistaxis_with_thrombocytopenia_meta");

    // ---- Epistaxis fraction (exact integer arithmetic) --------------------
    long long peds_normal_num = mtx_pediatric_epistaxis_total - mtx_pediatric_epistaxis_thrombo;
    long long peds_den = mtx_pediatric_epistaxis_total;
    long long all_normal_num = mtx_epistaxis_total - mtx_epistaxis_thrombo;
    long long all_den = mtx_epistaxis_total;
    double peds_normal_fraction = (peds_den > 0) ? (static_cast<double>(peds_normal_num) / peds_den) : 0.0;
    double all_normal_fraction = (all_den > 0) ? (static_cast<double>(all_normal_num) / all_den) : 0.0;
    double peds_thrombo_fraction = (peds_den > 0) ? (static_cast<double>(mtx_pediatric_epistaxis_thrombo) / peds_den) : 0.0;
    double all_thrombo_fraction = (all_den > 0) ? (static_cast<double>(mtx_epistaxis_thrombo) / all_den) : 0.0;
    Interval peds_cp = clopper_pearson(static_cast<int>(peds_normal_num), static_cast<int>(peds_den), 0.05);
    Interval all_cp = clopper_pearson(static_cast<int>(all_normal_num), static_cast<int>(all_den), 0.05);
    double peds_fisher_0p5 = fisher_irwin_two_sided(static_cast<int>(peds_normal_num), static_cast<int>(peds_den), 0.5);
    const double contract_expected = 0.5;
    bool contract_match = std::fabs(peds_normal_fraction - contract_expected) < 1.0e-12;
    double contract_mismatch_abs = std::fabs(peds_normal_fraction - contract_expected);

    // ---- Pediatric ALT/AST transaminase disproportionality ---------------
    const ReactionFile& mtx_peds_rx = require_reaction(reactions, "mtx_pediatric_reactions_top100");
    const ReactionFile& bg_peds_rx = require_reaction(reactions, "faers_pediatric_background_reactions_top100");
    const std::string term_alt = "ALANINE AMINOTRANSFERASE INCREASED";
    const std::string term_ast = "ASPARTATE AMINOTRANSFERASE INCREASED";
    long long a_alt = mtx_peds_rx.get(term_alt);
    long long a_ast = mtx_peds_rx.get(term_ast);
    bool bg_alt_present = bg_peds_rx.has_term(term_alt);
    bool bg_ast_present = bg_peds_rx.has_term(term_ast);
    long long bg_cutoff = bg_peds_rx.cutoff;
    long long bg_alt_upper = bg_alt_present ? bg_peds_rx.get(term_alt) : bg_cutoff;
    long long bg_ast_upper = bg_ast_present ? bg_peds_rx.get(term_ast) : bg_cutoff;
    long long n_mtx_peds = mtx_pediatric_total;
    long long n_non_mtx_peds = faers_pediatric_total - mtx_pediatric_total;
    long long c_alt_non_upper = std::max(0LL, bg_alt_upper - a_alt);
    long long c_ast_non_upper = std::max(0LL, bg_ast_upper - a_ast);
    double p1_alt = static_cast<double>(a_alt) / static_cast<double>(n_mtx_peds);
    double p2_alt = static_cast<double>(c_alt_non_upper) / static_cast<double>(n_non_mtx_peds);
    double p1_ast = static_cast<double>(a_ast) / static_cast<double>(n_mtx_peds);
    double p2_ast = static_cast<double>(c_ast_non_upper) / static_cast<double>(n_non_mtx_peds);
    double prr_alt = p1_alt / p2_alt;
    double prr_ast = p1_ast / p2_ast;
    double ror_alt = (static_cast<double>(a_alt) / static_cast<double>(n_mtx_peds - a_alt)) /
                     (static_cast<double>(c_alt_non_upper) / static_cast<double>(n_non_mtx_peds - c_alt_non_upper));
    double ror_ast = (static_cast<double>(a_ast) / static_cast<double>(n_mtx_peds - a_ast)) /
                     (static_cast<double>(c_ast_non_upper) / static_cast<double>(n_non_mtx_peds - c_ast_non_upper));
    Interval cp_p1_alt = clopper_pearson(static_cast<int>(a_alt), static_cast<int>(n_mtx_peds), 0.05);
    Interval cp_p2_alt = clopper_pearson(static_cast<int>(c_alt_non_upper), static_cast<int>(n_non_mtx_peds), 0.05);
    Interval cp_p1_ast = clopper_pearson(static_cast<int>(a_ast), static_cast<int>(n_mtx_peds), 0.05);
    Interval cp_p2_ast = clopper_pearson(static_cast<int>(c_ast_non_upper), static_cast<int>(n_non_mtx_peds), 0.05);
    double prr_alt_lo = cp_p1_alt.lo / cp_p2_alt.hi;
    double prr_alt_hi = cp_p1_alt.hi / cp_p2_alt.lo;
    double prr_ast_lo = cp_p1_ast.lo / cp_p2_ast.hi;
    double prr_ast_hi = cp_p1_ast.hi / cp_p2_ast.lo;
    double fisher_alt = fisher_exact_2x2(static_cast<int>(a_alt), static_cast<int>(n_mtx_peds - a_alt),
                                         static_cast<int>(c_alt_non_upper),
                                         static_cast<int>(n_non_mtx_peds - c_alt_non_upper));
    double fisher_ast = fisher_exact_2x2(static_cast<int>(a_ast), static_cast<int>(n_mtx_peds - a_ast),
                                         static_cast<int>(c_ast_non_upper),
                                         static_cast<int>(n_non_mtx_peds - c_ast_non_upper));
    bool alt_confirmed = (prr_alt > 1.0 and prr_ast > 1.0 and prr_alt_lo > 1.0 and prr_ast_lo > 1.0 and
                          fisher_alt < 0.05 and fisher_ast < 0.05);

    // ---- Omega_12 dual-immunosuppression interaction ----------------------
    const std::vector<std::string> infection_terms = {
        "SEPTIC SHOCK", "SEPSIS", "TUBERCULOSIS", "HERPES ZOSTER", "CYTOMEGALOVIRUS INFECTION",
        "CYTOMEGALOVIRUS COLITIS", "CYTOMEGALOVIRUS VIRAEMIA", "CLOSTRIDIUM DIFFICILE INFECTION",
        "PNEUMOCYSTIS JIROVECI PNEUMONIA", "FUNGAL INFECTION", "ASPERGILLUS INFECTION",
        "OPPORTUNISTIC INFECTION", "MENINGITIS", "ENDOCARDITIS", "OSTEOMYELITIS",
        "OSTEOMYELITIS CHRONIC", "BACTERIAL INFECTION"};
    const std::vector<std::string> pneumonia_terms = {"PNEUMONIA"};
    const std::vector<std::string> malignancy_terms = {
        "CLEAR CELL RENAL CELL CARCINOMA", "NEOPLASM MALIGNANT", "MALIGNANT NEOPLASM", "LYMPHOMA",
        "LEUKAEMIA", "LEUKEMIA", "CANCER", "TUMOUR MALIGNANT", "TUMOR MALIGNANT", "METASTATIC NEOPLASM"};
    const std::vector<std::string> benign_excluded_terms = {"HAIR FOLLICLE TUMOUR BENIGN"};
    const std::vector<std::string> drugs = {"adalimumab", "etanercept", "golimumab", "infliximab"};

    struct StratumRow {
      std::string drug;
      std::string stratum;
      std::string combo_stem;
      std::string mono_stem;
      long long n_combo = 0;
      long long n_mono = 0;
      long long a_inf = 0;
      long long c_inf = 0;
      long long a_mal = 0;
      long long c_mal = 0;
      long long a_comp = 0;
      long long c_comp = 0;
      double log_or = 0.0;
      double var = 0.0;
      double or_value = 0.0;
      double ci_lo = 0.0;
      double ci_hi = 0.0;
      std::vector<std::pair<std::string, long long>> combo_inf_detail;
      std::vector<std::pair<std::string, long long>> mono_inf_detail;
      std::vector<std::pair<std::string, long long>> combo_mal_detail;
      std::vector<std::pair<std::string, long long>> mono_mal_detail;
    };

    auto build_stratum = [&](const std::string& drug, const std::string& stratum, const std::string& combo_stem,
                             const std::string& mono_stem) -> StratumRow {
      StratumRow r;
      r.drug = drug;
      r.stratum = stratum;
      r.combo_stem = combo_stem;
      r.mono_stem = mono_stem;
      const ReactionFile& combo = require_reaction(reactions, combo_stem);
      const ReactionFile& mono = require_reaction(reactions, mono_stem);
      r.n_combo = combo.census_sum;
      r.n_mono = mono.census_sum;
      r.a_inf = sum_terms(combo, infection_terms, r.combo_inf_detail);
      r.c_inf = sum_terms(mono, infection_terms, r.mono_inf_detail);
      r.a_mal = sum_terms(combo, malignancy_terms, r.combo_mal_detail);
      r.c_mal = sum_terms(mono, malignancy_terms, r.mono_mal_detail);
      r.a_comp = r.a_inf + r.a_mal;
      r.c_comp = r.c_inf + r.c_mal;
      double a = static_cast<double>(r.a_comp) + 0.5;
      double b = static_cast<double>(r.n_combo - r.a_comp) + 0.5;
      double c = static_cast<double>(r.c_comp) + 0.5;
      double d = static_cast<double>(r.n_mono - r.c_comp) + 0.5;
      r.log_or = std::log((a * d) / (b * c));
      r.var = 1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d;
      r.or_value = std::exp(r.log_or);
      r.ci_lo = std::exp(r.log_or - 1.959963984540054 * std::sqrt(r.var));
      r.ci_hi = std::exp(r.log_or + 1.959963984540054 * std::sqrt(r.var));
      return r;
    };

    std::vector<StratumRow> peds_rows;
    std::vector<StratumRow> adult_rows;
    for (const std::string& drug : drugs) {
      peds_rows.push_back(build_stratum(drug, "pediatric", drug + "_pediatric_plus_mtx_reactions",
                                        drug + "_pediatric_no_mtx_reactions"));
      adult_rows.push_back(build_stratum(drug, "adult", drug + "_plus_mtx_reactions", drug + "_no_mtx_reactions"));
    }

    auto pool_log_or = [](const std::vector<StratumRow>& rows, double& out_log_or, double& out_se, double& out_or,
                          double& out_lo, double& out_hi) {
      double sw = 0.0;
      double swl = 0.0;
      for (const auto& r : rows) {
        double w = 1.0 / r.var;
        sw += w;
        swl += w * r.log_or;
      }
      out_log_or = (sw > 0.0) ? (swl / sw) : 0.0;
      out_se = (sw > 0.0) ? (1.0 / std::sqrt(sw)) : 0.0;
      out_or = std::exp(out_log_or);
      out_lo = std::exp(out_log_or - 1.959963984540054 * out_se);
      out_hi = std::exp(out_log_or + 1.959963984540054 * out_se);
    };

    double omega_log = 0.0, omega_se = 0.0, omega_or = 0.0, omega_lo = 0.0, omega_hi = 0.0;
    pool_log_or(peds_rows, omega_log, omega_se, omega_or, omega_lo, omega_hi);
    bool omega_positive = (omega_log > 0.0 and omega_lo > 0.0);

    // Mantel-Haenszel OR on the Haldane-corrected 2x2 tables.
    double mh_num = 0.0;
    double mh_den = 0.0;
    for (const auto& r : peds_rows) {
      double a = static_cast<double>(r.a_comp) + 0.5;
      double b = static_cast<double>(r.n_combo - r.a_comp) + 0.5;
      double c = static_cast<double>(r.c_comp) + 0.5;
      double d = static_cast<double>(r.n_mono - r.c_comp) + 0.5;
      double n = a + b + c + d;
      mh_num += a * d / n;
      mh_den += b * c / n;
    }
    double mh_or = (mh_den > 0.0) ? (mh_num / mh_den) : 0.0;

    // Infection-only and malignancy-only pooled log ORs (pediatric).
    double inf_log = 0.0, inf_se = 0.0, inf_or = 0.0, inf_lo = 0.0, inf_hi = 0.0;
    double mal_log = 0.0, mal_se = 0.0, mal_or = 0.0, mal_lo = 0.0, mal_hi = 0.0;
    {
      std::vector<StratumRow> inf_rows = peds_rows;
      std::vector<StratumRow> mal_rows = peds_rows;
      for (auto& r : inf_rows) {
        double a = static_cast<double>(r.a_inf) + 0.5;
        double b = static_cast<double>(r.n_combo - r.a_inf) + 0.5;
        double c = static_cast<double>(r.c_inf) + 0.5;
        double d = static_cast<double>(r.n_mono - r.c_inf) + 0.5;
        r.log_or = std::log((a * d) / (b * c));
        r.var = 1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d;
      }
      for (auto& r : mal_rows) {
        double a = static_cast<double>(r.a_mal) + 0.5;
        double b = static_cast<double>(r.n_combo - r.a_mal) + 0.5;
        double c = static_cast<double>(r.c_mal) + 0.5;
        double d = static_cast<double>(r.n_mono - r.c_mal) + 0.5;
        r.log_or = std::log((a * d) / (b * c));
        r.var = 1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d;
      }
      pool_log_or(inf_rows, inf_log, inf_se, inf_or, inf_lo, inf_hi);
      pool_log_or(mal_rows, mal_log, mal_se, mal_or, mal_lo, mal_hi);
    }

    // Sensitivity including common pneumonia in the infection endpoint.
    double pneu_log = 0.0, pneu_se = 0.0, pneu_or = 0.0, pneu_lo = 0.0, pneu_hi = 0.0;
    {
      std::vector<StratumRow> rows = peds_rows;
      for (auto& r : rows) {
        std::vector<std::pair<std::string, long long>> d1;
        std::vector<std::pair<std::string, long long>> d2;
        const ReactionFile& combo = require_reaction(reactions, r.combo_stem);
        const ReactionFile& mono = require_reaction(reactions, r.mono_stem);
        long long a_inf = sum_terms(combo, infection_terms, d1) + sum_terms(combo, pneumonia_terms, d1);
        long long c_inf = sum_terms(mono, infection_terms, d2) + sum_terms(mono, pneumonia_terms, d2);
        double a = static_cast<double>(a_inf + r.a_mal) + 0.5;
        double b = static_cast<double>(r.n_combo - (a_inf + r.a_mal)) + 0.5;
        double c = static_cast<double>(c_inf + r.c_mal) + 0.5;
        double d = static_cast<double>(r.n_mono - (c_inf + r.c_mal)) + 0.5;
        r.log_or = std::log((a * d) / (b * c));
        r.var = 1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d;
      }
      pool_log_or(rows, pneu_log, pneu_se, pneu_or, pneu_lo, pneu_hi);
    }

    double adult_log = 0.0, adult_se = 0.0, adult_or = 0.0, adult_lo = 0.0, adult_hi = 0.0;
    pool_log_or(adult_rows, adult_log, adult_se, adult_or, adult_lo, adult_hi);

    auto stratum_json = [](const StratumRow& r) {
      return jobj({{"drug", jstr(r.drug)},
                   {"stratum", jstr(r.stratum)},
                   {"combo_file", jstr(r.combo_stem)},
                   {"mono_file", jstr(r.mono_stem)},
                   {"census_combo", jint(r.n_combo)},
                   {"census_mono", jint(r.n_mono)},
                   {"serious_opportunistic_infection_combo", jint(r.a_inf)},
                   {"serious_opportunistic_infection_mono", jint(r.c_inf)},
                   {"pediatric_malignancy_combo", jint(r.a_mal)},
                   {"pediatric_malignancy_mono", jint(r.c_mal)},
                   {"composite_combo", jint(r.a_comp)},
                   {"composite_mono", jint(r.c_comp)},
                   {"combo_infection_terms", detail_array(r.combo_inf_detail)},
                   {"mono_infection_terms", detail_array(r.mono_inf_detail)},
                   {"combo_malignancy_terms", detail_array(r.combo_mal_detail)},
                   {"mono_malignancy_terms", detail_array(r.mono_mal_detail)},
                   {"shrinkage_log_odds_ratio", jnum(r.log_or)},
                   {"shrinkage_odds_ratio", jnum(r.or_value)},
                   {"shrinkage_or_ci95", jarr({jnum(r.ci_lo), jnum(r.ci_hi)})},
                   {"shrinkage_variance", jnum(r.var)}});
    };

    // ---- Term extraction matrix across all required slices ----------------
    std::vector<std::string> matrix_stems = {
        "mtx_all_reactions_top100", "mtx_oral_reactions_top100", "mtx_sc_reactions_top100",
        "mtx_pediatric_reactions_top100", "mtx_pediatric_0_5_reactions", "mtx_pediatric_6_11_reactions",
        "mtx_pediatric_12_17_reactions", "faers_pediatric_background_reactions_top100",
        "adalimumab_plus_mtx_reactions", "adalimumab_no_mtx_reactions",
        "adalimumab_pediatric_plus_mtx_reactions", "adalimumab_pediatric_no_mtx_reactions",
        "etanercept_plus_mtx_reactions", "etanercept_no_mtx_reactions",
        "etanercept_pediatric_plus_mtx_reactions", "etanercept_pediatric_no_mtx_reactions",
        "golimumab_plus_mtx_reactions", "golimumab_no_mtx_reactions",
        "golimumab_pediatric_plus_mtx_reactions", "golimumab_pediatric_no_mtx_reactions",
        "infliximab_plus_mtx_reactions", "infliximab_no_mtx_reactions",
        "infliximab_pediatric_plus_mtx_reactions", "infliximab_pediatric_no_mtx_reactions"};
    std::vector<std::string> matrix_terms = {
        "EPISTAXIS", "THROMBOCYTOPENIA", "ALANINE AMINOTRANSFERASE INCREASED",
        "ASPARTATE AMINOTRANSFERASE INCREASED", "HEPATIC ENZYME INCREASED", "HEPATOTOXICITY",
        "HEPATIC FUNCTION ABNORMAL", "SEPTIC SHOCK", "PNEUMONIA", "HERPES ZOSTER",
        "CLOSTRIDIUM DIFFICILE INFECTION", "CLEAR CELL RENAL CELL CARCINOMA"};
    std::vector<JVal> matrix_rows;
    for (const std::string& stem : matrix_stems) {
      const ReactionFile& rf = require_reaction(reactions, stem);
      std::vector<JVal> term_rows;
      for (const std::string& term : matrix_terms) {
        term_rows.push_back(jobj({{"term", jstr(term)},
                                  {"count", jint(rf.get(term))},
                                  {"present_in_top100", jbool(rf.has_term(term))}}));
      }
      matrix_rows.push_back(jobj({{"file", jstr(stem)},
                                  {"rows_extracted", jint(rf.rows)},
                                  {"census_sum", jint(rf.census_sum)},
                                  {"top100_cutoff", jint(rf.cutoff)},
                                  {"terms", jarr(term_rows)}}));
    }

    // ---- Assemble receipt --------------------------------------------------
    bool hash_all_ok = (hash_ok_names.size() == files.size()) and hash_mismatch_names.empty() and
                       hash_missing_manifest_names.empty();
    bool input_ok = (files.size() == 32 and manifest_faers_entries == 32 and parse_errors.empty() and
                     meta_files == 8 and reaction_files == 24 and meta_totals_present == 8 and
                     reaction_rows_total == 2400);
    bool core_ok = (files.size() == 32 and meta_files == 8 and reaction_files == 24 and parse_errors.empty() and
                    meta_totals_present == 8 and reaction_rows_total == 2400 and peds_den > 0 and all_den > 0);

    std::vector<std::string> contract_mismatches;
    if (not contract_match) {
      contract_mismatches.push_back("faers_pediatric_normal_plt_epistaxis_fraction_expected_0.5_derived_134_of_174");
    }
    if (not hash_all_ok) {
      contract_mismatches.push_back("faers_sha512_manifest_mismatch");
    }
    if (not core_ok) {
      contract_mismatches.push_back("faers_input_inventory_incomplete");
    }

    JVal receipt = jobj({
        {"receipt_id", jstr("stage_m_faers_epistaxis_v1")},
        {"pillar", jstr("C")},
        {"program", jstr("stage_m_faers_pediatric_epistaxis_hepatic_verifier")},
        {"schema_version", jint(1)},
        {"faers_input_files", jint(static_cast<long long>(files.size()))},
        {"faers_meta_files", jint(meta_files)},
        {"faers_reaction_files", jint(reaction_files)},
        {"faers_pediatric_normal_plt_epistaxis_fraction", jnum(peds_normal_fraction)},
        {"faers_pediatric_normal_plt_epistaxis_contract_expected", jnum(contract_expected)},
        {"faers_pediatric_normal_plt_epistaxis_contract_match", jbool(contract_match)},
        {"faers_pediatric_normal_plt_epistaxis_contract_mismatch_abs", jnum(contract_mismatch_abs)},
        {"faers_pediatric_normal_plt_epistaxis_numerator", jint(peds_normal_num)},
        {"faers_pediatric_normal_plt_epistaxis_denominator", jint(peds_den)},
        {"faers_pediatric_normal_plt_epistaxis_exact_fraction", jstr(std::to_string(peds_normal_num) + "/" + std::to_string(peds_den))},
        {"faers_pediatric_alt_disproportionality_confirmed", jbool(alt_confirmed)},
        {"faers_dual_immunosupp_infection_omega12_positive", jbool(omega_positive)},
        {"faers_input_verification",
         jobj({{"files_discovered", jint(static_cast<long long>(files.size()))},
               {"manifest_faers_entries", jint(manifest_faers_entries)},
               {"sha512_verified_count", jint(static_cast<long long>(hash_ok_names.size()))},
               {"sha512_mismatch_count", jint(static_cast<long long>(hash_mismatch_names.size()))},
               {"sha512_mismatches", vec_str(hash_mismatch_names)},
               {"sha512_missing_from_manifest", vec_str(hash_missing_manifest_names)},
               {"parse_error_count", jint(static_cast<long long>(parse_errors.size()))},
               {"parse_errors", vec_str(parse_errors)},
               {"meta_files", jint(meta_files)},
               {"reaction_files", jint(reaction_files)},
               {"meta_totals_present", jint(meta_totals_present)},
               {"reaction_rows_total", jint(reaction_rows_total)},
               {"meta_file_names", vec_str(meta_file_names)},
               {"reaction_file_names", vec_str(reaction_file_names)},
               {"sha512_all_verified", jbool(hash_all_ok)},
               {"input_verification_pass", jbool(input_ok)}})},
        {"faers_meta_totals",
         jobj({{"faers_all_total", jint(faers_all_total)},
               {"faers_pediatric_total", jint(faers_pediatric_total)},
               {"mtx_all_total", jint(mtx_all_total)},
               {"mtx_pediatric_total", jint(mtx_pediatric_total)},
               {"mtx_epistaxis_total", jint(mtx_epistaxis_total)},
               {"mtx_epistaxis_with_thrombocytopenia", jint(mtx_epistaxis_thrombo)},
               {"mtx_pediatric_epistaxis_total", jint(mtx_pediatric_epistaxis_total)},
               {"mtx_pediatric_epistaxis_with_thrombocytopenia", jint(mtx_pediatric_epistaxis_thrombo)}})},
        {"faers_epistaxis",
         jobj({{"pediatric_normal_plt",
                jobj({{"numerator", jint(peds_normal_num)},
                      {"denominator", jint(peds_den)},
                      {"exact_fraction", jstr(std::to_string(peds_normal_num) + "/" + std::to_string(peds_den))},
                      {"fraction", jnum(peds_normal_fraction)},
                      {"clopper_pearson_95_ci", jarr({jnum(peds_cp.lo), jnum(peds_cp.hi)})},
                      {"fisher_irwin_two_sided_p_vs_0p5", jnum(peds_fisher_0p5)},
                      {"contract_expected", jnum(contract_expected)},
                      {"contract_match", jbool(contract_match)}})},
               {"pediatric_with_thrombocytopenia",
                jobj({{"numerator", jint(mtx_pediatric_epistaxis_thrombo)},
                      {"denominator", jint(peds_den)},
                      {"fraction", jnum(peds_thrombo_fraction)}})},
               {"all_age_normal_plt",
                jobj({{"numerator", jint(all_normal_num)},
                      {"denominator", jint(all_den)},
                      {"exact_fraction", jstr(std::to_string(all_normal_num) + "/" + std::to_string(all_den))},
                      {"fraction", jnum(all_normal_fraction)},
                      {"clopper_pearson_95_ci", jarr({jnum(all_cp.lo), jnum(all_cp.hi)})}})},
               {"all_age_with_thrombocytopenia",
                jobj({{"numerator", jint(mtx_epistaxis_thrombo)},
                      {"denominator", jint(all_den)},
                      {"fraction", jnum(all_thrombo_fraction)}})},
               {"derivation", jstr("numerator = meta.results.total(epistaxis) - meta.results.total(epistaxis with thrombocytopenia); denominator = meta.results.total(epistaxis); exact integer subtraction")}})},
        {"faers_hepatic_disproportionality",
         jobj({{"statistic", jstr("PRR (proportional reporting ratio) and ROR; background event count upper-bounded by the top-100 cutoff because the term is absent from the frozen background top-100 file")},
               {"mtx_pediatric_total_reports", jint(n_mtx_peds)},
               {"non_mtx_pediatric_total_reports", jint(n_non_mtx_peds)},
               {"background_pediatric_total_reports", jint(faers_pediatric_total)},
               {"background_top100_cutoff", jint(bg_cutoff)},
               {"alt",
                jobj({{"term", jstr(term_alt)},
                      {"mtx_pediatric_count", jint(a_alt)},
                      {"background_term_present", jbool(bg_alt_present)},
                      {"background_count_upper_bound", jint(bg_alt_upper)},
                      {"non_mtx_background_count_upper_bound", jint(c_alt_non_upper)},
                      {"mtx_rate", jnum(p1_alt)},
                      {"non_mtx_background_rate_upper_bound", jnum(p2_alt)},
                      {"prr", jnum(prr_alt)},
                      {"prr_95_ci_lower_bound", jnum(prr_alt_lo)},
                      {"prr_95_ci_upper_bound", jnum(prr_alt_hi)},
                      {"ror", jnum(ror_alt)},
                      {"fisher_irwin_two_sided_p", jnum(fisher_alt)},
                      {"cp95_mtx_rate", jarr({jnum(cp_p1_alt.lo), jnum(cp_p1_alt.hi)})},
                      {"cp95_non_mtx_background_rate", jarr({jnum(cp_p2_alt.lo), jnum(cp_p2_alt.hi)})}})},
               {"ast",
                jobj({{"term", jstr(term_ast)},
                      {"mtx_pediatric_count", jint(a_ast)},
                      {"background_term_present", jbool(bg_ast_present)},
                      {"background_count_upper_bound", jint(bg_ast_upper)},
                      {"non_mtx_background_count_upper_bound", jint(c_ast_non_upper)},
                      {"mtx_rate", jnum(p1_ast)},
                      {"non_mtx_background_rate_upper_bound", jnum(p2_ast)},
                      {"prr", jnum(prr_ast)},
                      {"prr_95_ci_lower_bound", jnum(prr_ast_lo)},
                      {"prr_95_ci_upper_bound", jnum(prr_ast_hi)},
                      {"ror", jnum(ror_ast)},
                      {"fisher_irwin_two_sided_p", jnum(fisher_ast)},
                      {"cp95_mtx_rate", jarr({jnum(cp_p1_ast.lo), jnum(cp_p1_ast.hi)})},
                      {"cp95_non_mtx_background_rate", jarr({jnum(cp_p2_ast.lo), jnum(cp_p2_ast.hi)})}})},
               {"confirmation_rule", jstr("PRR > 1 for both ALT and AST, lower 95 percent bound > 1 for both, and Fisher-Irwin exact two-sided p < 0.05 for both")},
               {"faers_pediatric_alt_disproportionality_confirmed", jbool(alt_confirmed)}})},
        {"faers_omega12",
         jobj({{"definition", jstr("Omega_12 = inverse-variance pooled log odds ratio (Haldane-Anscombe 0.5 shrinkage for zero cells) for the composite of serious/opportunistic infection and pediatric malignancy, anti-TNF + MTX versus anti-TNF monotherapy, in the four pediatric drug strata")},
               {"serious_opportunistic_infection_terms", vec_str(infection_terms)},
               {"pediatric_malignancy_terms", vec_str(malignancy_terms)},
               {"benign_tumour_terms_excluded", vec_str(benign_excluded_terms)},
               {"pneumonia_included_in_primary", jbool(false)},
               {"census_denominator_note", jstr("per-stratum reaction files omit meta.results.total; the sum of the 100 extracted reaction counts is used as a transparent census denominator proxy; event counts are top-100 censored")},
               {"pediatric_strata", jarr([&peds_rows, &stratum_json]() {
                  std::vector<JVal> a;
                  for (const auto& r : peds_rows) {
                    a.push_back(stratum_json(r));
                  }
                  return a;
                }())},
               {"adult_strata_sensitivity", jarr([&adult_rows, &stratum_json]() {
                  std::vector<JVal> a;
                  for (const auto& r : adult_rows) {
                    a.push_back(stratum_json(r));
                  }
                  return a;
                }())},
               {"omega_12", jnum(omega_log)},
               {"omega_12_se", jnum(omega_se)},
               {"omega_12_odds_ratio", jnum(omega_or)},
               {"omega_12_odds_ratio_ci95", jarr({jnum(omega_lo), jnum(omega_hi)})},
               {"omega_12_positive", jbool(omega_positive)},
               {"mantel_haenszel_odds_ratio_shrunk", jnum(mh_or)},
               {"infection_only_log_odds_ratio", jnum(inf_log)},
               {"infection_only_odds_ratio", jnum(inf_or)},
               {"infection_only_ci95", jarr({jnum(inf_lo), jnum(inf_hi)})},
               {"malignancy_only_log_odds_ratio", jnum(mal_log)},
               {"malignancy_only_odds_ratio", jnum(mal_or)},
               {"malignancy_only_ci95", jarr({jnum(mal_lo), jnum(mal_hi)})},
               {"sensitivity_with_pneumonia_log_odds_ratio", jnum(pneu_log)},
               {"sensitivity_with_pneumonia_odds_ratio", jnum(pneu_or)},
               {"sensitivity_with_pneumonia_ci95", jarr({jnum(pneu_lo), jnum(pneu_hi)})},
               {"adult_sensitivity_log_odds_ratio", jnum(adult_log)},
               {"adult_sensitivity_odds_ratio", jnum(adult_or)},
               {"adult_sensitivity_ci95", jarr({jnum(adult_lo), jnum(adult_hi)})},
               {"confirmation_rule", jstr("Omega_12 > 0 and lower 95 percent confidence bound > 0")},
               {"faers_dual_immunosupp_infection_omega12_positive", jbool(omega_positive)}})},
        {"faers_term_extraction_matrix", jarr(matrix_rows)},
        {"contract_mismatches", vec_str(contract_mismatches)},
        {"faers_core_verification_pass", jbool(core_ok)},
        {"faers_all_checks_pass", jbool(core_ok and hash_all_ok)},
    });

    fs::path outp(cli.out);
    if (outp.has_parent_path()) {
      std::error_code ec;
      fs::create_directories(outp.parent_path(), ec);
    }
    std::ofstream os(outp, std::ios::binary | std::ios::trunc);
    if (not os) {
      throw std::runtime_error("cannot open output: " + outp.string());
    }
    os << json_dump(receipt);
    os.flush();
    if (not os) {
      throw std::runtime_error("write error: " + outp.string());
    }

    std::cout << "faers_files=" << files.size() << " meta=" << meta_files << " reactions=" << reaction_files
              << " rows=" << reaction_rows_total << " sha512_verified=" << hash_ok_names.size() << "\n";
    std::cout << "peds_normal_plt_epistaxis=" << peds_normal_num << "/" << peds_den << "="
              << num_text(peds_normal_fraction) << " contract_expected=" << num_text(contract_expected)
              << " match=" << (contract_match ? "true" : "false") << "\n";
    std::cout << "alt_prr=" << num_text(prr_alt) << " ast_prr=" << num_text(prr_ast)
              << " alt_confirmed=" << (alt_confirmed ? "true" : "false") << "\n";
    std::cout << "omega_12=" << num_text(omega_log) << " OR=" << num_text(omega_or)
              << " CI=[" << num_text(omega_lo) << "," << num_text(omega_hi)
              << "] positive=" << (omega_positive ? "true" : "false") << "\n";
    std::cout << "out=" << cli.out << "\n";
    return core_ok ? 0 : 1;
  } catch (const std::exception& ex) {
    std::cerr << "stage_m_faers_pediatric_epistaxis_hepatic_verifier: " << ex.what() << "\n";
    return 2;
  }
}

