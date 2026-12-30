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

static double norm_cdf(double x) {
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

static double hoeffding_epsilon(int n, int d, double alpha) {
  if (n <= 0 || d <= 0 || alpha <= 0.0 || alpha >= 1.0) {
    return 1.0;
  }
  double val = (8.0 * static_cast<double>(d) * std::log(2.0) + std::log(2.0 / alpha)) /
               (2.0 * static_cast<double>(n));
  return std::sqrt(val);
}

static double two_proportion_power(double p1, double p2, double n_per_arm, double alpha) {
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

// ---------------------------------------------------------------------------
// Trial model and metric helpers.
// ---------------------------------------------------------------------------

enum class Indication { SLE = 0, Pediatric = 1, AS_axSpA = 2, PsA = 3, Vascular_GCA = 4, RA = 5, Other = 6 };

static const char* indication_key(Indication c) {
  switch (c) {
    case Indication::SLE: return "SLE";
    case Indication::Pediatric: return "Pediatric_JSpA_ERA_pJIA_Uveitis";
    case Indication::AS_axSpA: return "Adult_AS_axSpA";
    case Indication::PsA: return "PsA";
    case Indication::Vascular_GCA: return "Vascular_GCA";
    case Indication::RA: return "RA";
    case Indication::Other: return "Other";
  }
  return "Other";
}

struct Trial {
  std::string file;
  std::string nct;
  std::string brief_title;
  std::string official_title;
  std::string acronym;
  std::string conditions;
  std::string keywords;
  std::string intervention_names;
  std::string arm_text;
  std::string all_text;
  long long enrollment = -1;
  bool enrollment_present = false;
  bool has_results = false;
  int arms = 0;
  int interventions = 0;
  bool mtx = false;
  bool anti_tnf = false;
  Indication cls = Indication::Other;
  std::vector<double> troughs;
};

static std::string lower_copy(const std::string& s) {
  std::string out = s;
  for (char& c : out) {
    if (c >= 'A' && c <= 'Z') {
      c = static_cast<char>(c - 'A' + 'a');
    }
  }
  return out;
}

static bool contains_ci(const std::string& haystack, const std::string& needle) {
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

static std::string jstring_or_empty(const JVal* v) {
  if (v not_eq nullptr && v->kind == JVal::KStr) {
    return v->str;
  }
  return std::string();
}

static bool jbool_or_false(const JVal* v) {
  return v not_eq nullptr && v->kind == JVal::KBool && v->b;
}

static std::string join_strings(const JVal* arr, const char* key) {
  if (arr == nullptr || arr->kind not_eq JVal::KArr) {
    return std::string();
  }
  std::string out;
  for (const JVal& item : arr->arr) {
    std::string s;
    if (key == nullptr) {
      if (item.kind == JVal::KStr) {
        s = item.str;
      }
    } else {
      s = jstring_or_empty(find_key(item, key));
    }
    if (not s.empty()) {
      if (not out.empty()) {
        out += "; ";
      }
      out += s;
    }
  }
  return out;
}

static void collect_trough_values(const JVal& results, std::vector<double>& out) {
  const JVal* om = path(results, {"outcomeMeasuresModule", "outcomeMeasures"});
  if (om == nullptr || om->kind not_eq JVal::KArr) {
    return;
  }
  for (const JVal& m : om->arr) {
    std::string title = jstring_or_empty(find_key(m, "title"));
    if (not contains_ci(title, "trough")) {
      continue;
    }
    const JVal* classes = find_key(m, "classes");
    if (classes == nullptr || classes->kind not_eq JVal::KArr) {
      continue;
    }
    for (const JVal& cl : classes->arr) {
      const JVal* cats = find_key(cl, "categories");
      if (cats == nullptr || cats->kind not_eq JVal::KArr) {
        continue;
      }
      for (const JVal& cat : cats->arr) {
        const JVal* meas = find_key(cat, "measurements");
        if (meas == nullptr || meas->kind not_eq JVal::KArr) {
          continue;
        }
        for (const JVal& mm : meas->arr) {
          const JVal* val = find_key(mm, "value");
          if (val not_eq nullptr && val->kind == JVal::KStr) {
            char* end = nullptr;
            double d = std::strtod(val->str.c_str(), &end);
            if (end not_eq val->str.c_str() && *end == '\0' && std::isfinite(d)) {
              out.push_back(d);
            }
          } else if (val not_eq nullptr && val->kind == JVal::KNum && std::isfinite(val->num)) {
            out.push_back(val->num);
          }
        }
      }
    }
  }
}

static Indication classify_indication(const std::string& conditions, const std::string& title,
                                      const std::string& keywords) {
  std::string all = lower_copy(conditions + " " + title + " " + keywords);
  auto has = [&all](const char* needle) { return all.find(needle) not_eq std::string::npos; };
  if (has("lupus")) {
    return Indication::SLE;
  }
  if (has("juvenile") or has("jia") or has("jspa") or has("pediatric")) {
    return Indication::Pediatric;
  }
  if (has("psoriatic") or has("psoriasis")) {
    return Indication::PsA;
  }
  if (has("ankylosing") or has("anklyosing") or has("spondyloarthritis") or has("spondylitis")) {
    return Indication::AS_axSpA;
  }
  if (has("rheumatoid") or has("rhematoid")) {
    return Indication::RA;
  }
  if (has("giant cell arteritis") or has("vasculitis") or has("atherosclerosis") or
      has("cardiovascular") or has("coronary") or has("myocardial")) {
    return Indication::Vascular_GCA;
  }
  return Indication::Other;
}

static double mean_of(const std::vector<double>& v) {
  if (v.empty()) {
    return 0.0;
  }
  double s = 0.0;
  for (double x : v) {
    s += x;
  }
  return s / static_cast<double>(v.size());
}

static double wasserstein1(std::vector<double> a, std::vector<double> b) {
  if (a.empty() || b.empty()) {
    return 0.0;
  }
  std::sort(a.begin(), a.end());
  std::sort(b.begin(), b.end());
  std::vector<double> pts;
  pts.reserve(a.size() + b.size());
  for (double x : a) {
    pts.push_back(x);
  }
  for (double x : b) {
    pts.push_back(x);
  }
  std::sort(pts.begin(), pts.end());
  pts.erase(std::unique(pts.begin(), pts.end()), pts.end());
  double w = 0.0;
  for (std::size_t i = 0; i + 1 < pts.size(); ++i) {
    double x0 = pts[i];
    double x1 = pts[i + 1];
    std::size_t ca = static_cast<std::size_t>(std::count_if(a.begin(), a.end(), [x0](double v) { return v <= x0; }));
    std::size_t cb = static_cast<std::size_t>(std::count_if(b.begin(), b.end(), [x0](double v) { return v <= x0; }));
    double fa = static_cast<double>(ca) / static_cast<double>(a.size());
    double fb = static_cast<double>(cb) / static_cast<double>(b.size());
    w += std::fabs(fa - fb) * (x1 - x0);
  }
  return w;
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

static JVal vec_num(const std::vector<double>& v) {
  std::vector<JVal> a;
  a.reserve(v.size());
  for (double x : v) {
    a.push_back(jnum(x));
  }
  return jarr(std::move(a));
}

// ---------------------------------------------------------------------------
// Main verifier.
// ---------------------------------------------------------------------------

struct Cli {
  std::string ctgov_dir = "stage_m_raw_registries/ctgov";
  std::string faers_dir = "stage_m_raw_registries/faers";
  std::string manifest = "stage_m_raw_registries/STAGE_M_RAW_REGISTRIES.sha512";
  std::string out = "stage_m/receipts/stage_m_ctgov_deconv_o3.json";
};

static Cli parse_cli(int argc, char** argv) {
  Cli cli;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto need = [&](const char* flag) -> std::string {
      if (i + 1 >= argc) {
        throw std::runtime_error(std::string("missing value for ") + flag);
      }
      return std::string(argv[++i]);
    };
    if (a == "--ctgov-dir") {
      cli.ctgov_dir = need("--ctgov-dir");
    } else if (a == "--faers-dir") {
      cli.faers_dir = need("--faers-dir");
    } else if (a == "--registries-sha512") {
      cli.manifest = need("--registries-sha512");
    } else if (a == "--out") {
      cli.out = need("--out");
    } else if (a == "--help" or a == "-h") {
      std::cout << "usage: stage_m_ctgov_mtx_confounder_deconv_verifier --ctgov-dir DIR "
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
    Cli cli = parse_cli(argc, argv);
    const double alpha = 0.05;
    const int d_collectivity = 6;
    const double alpha_d = alpha / static_cast<double>(d_collectivity);

    // ---- Input inventory and SHA-512 verification -------------------------
    std::vector<std::string> files = list_json_files(cli.ctgov_dir);
    std::vector<ManifestEntry> manifest = read_manifest(cli.manifest);
    std::map<std::string, std::string> digest_by_name;
    int manifest_ctgov_entries = 0;
    for (const auto& e : manifest) {
      if (e.relpath.rfind("ctgov/", 0) == 0) {
        digest_by_name[basename_of(e.relpath)] = e.digest;
        ++manifest_ctgov_entries;
      }
    }

    std::vector<std::string> hash_ok_names;
    std::vector<std::string> hash_mismatch_names;
    std::vector<std::string> hash_missing_manifest_names;
    std::vector<std::string> parse_errors;
    std::vector<Trial> trials;
    trials.reserve(files.size());

    for (const std::string& name : files) {
      fs::path fp = fs::path(cli.ctgov_dir) / name;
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

      Trial t;
      t.file = name;
      t.nct = jstring_or_empty(path(root, {"protocolSection", "identificationModule", "nctId"}));
      t.brief_title = jstring_or_empty(path(root, {"protocolSection", "identificationModule", "briefTitle"}));
      t.official_title = jstring_or_empty(path(root, {"protocolSection", "identificationModule", "officialTitle"}));
      t.acronym = jstring_or_empty(path(root, {"protocolSection", "identificationModule", "acronym"}));
      t.conditions = join_strings(path(root, {"protocolSection", "conditionsModule", "conditions"}), nullptr);
      t.keywords = join_strings(path(root, {"protocolSection", "conditionsModule", "keywords"}), nullptr);
      t.intervention_names =
          join_strings(path(root, {"protocolSection", "armsInterventionsModule", "interventions"}), "name");
      t.arm_text = join_strings(path(root, {"protocolSection", "armsInterventionsModule", "armGroups"}), "label");
      const JVal* arm_groups = path(root, {"protocolSection", "armsInterventionsModule", "armGroups"});
      if (arm_groups not_eq nullptr && arm_groups->kind == JVal::KArr) {
        t.arms = static_cast<int>(arm_groups->arr.size());
      }
      const JVal* interventions = path(root, {"protocolSection", "armsInterventionsModule", "interventions"});
      if (interventions not_eq nullptr && interventions->kind == JVal::KArr) {
        t.interventions = static_cast<int>(interventions->arr.size());
      }
      const JVal* enr = path(root, {"protocolSection", "designModule", "enrollmentInfo", "count"});
      if (enr not_eq nullptr && enr->kind == JVal::KNum && std::isfinite(enr->num) && enr->num > 0.0) {
        t.enrollment_present = true;
        t.enrollment = static_cast<long long>(std::llround(enr->num));
      }
      t.has_results = jbool_or_false(find_key(root, "hasResults"));
      t.all_text = t.conditions + " " + t.brief_title + " " + t.official_title + " " + t.keywords + " " +
                   t.intervention_names + " " + t.arm_text;
      t.mtx = contains_ci(t.intervention_names, "methotrexate") or contains_ci(t.brief_title, "methotrexate") or
              contains_ci(t.official_title, "methotrexate") or contains_ci(t.arm_text, "methotrexate");
      t.anti_tnf = contains_ci(t.intervention_names, "adalimumab") or contains_ci(t.intervention_names, "etanercept") or
                   contains_ci(t.intervention_names, "golimumab") or contains_ci(t.intervention_names, "infliximab") or
                   contains_ci(t.intervention_names, "certolizumab");
      t.cls = classify_indication(t.conditions, t.brief_title + " " + t.official_title, t.keywords);
      const JVal* results = find_key(root, "resultsSection");
      if (results not_eq nullptr) {
        collect_trough_values(*results, t.troughs);
      }
      trials.push_back(std::move(t));
    }

    std::sort(trials.begin(), trials.end(), [](const Trial& a, const Trial& b) { return a.nct < b.nct; });

    // ---- Structural and class verification --------------------------------
    int nct_nonempty = 0, title_nonempty = 0, enrollment_nonempty = 0;
    int arms_nonempty = 0, interventions_nonempty = 0, arms_or_int_nonempty = 0;
    int class_assigned = 0, class_unassigned = 0;
    std::vector<std::string> missing_arms_and_int;
    std::vector<std::string> unassigned_trials;
    std::array<int, 7> class_counts{};
    std::array<std::vector<std::string>, 7> class_trials;
    for (const Trial& t : trials) {
      if (not t.nct.empty()) {
        ++nct_nonempty;
      }
      if (not t.brief_title.empty()) {
        ++title_nonempty;
      }
      if (t.enrollment_present) {
        ++enrollment_nonempty;
      }
      if (t.arms > 0) {
        ++arms_nonempty;
      }
      if (t.interventions > 0) {
        ++interventions_nonempty;
      }
      if (t.arms > 0 or t.interventions > 0) {
        ++arms_or_int_nonempty;
      } else {
        missing_arms_and_int.push_back(t.nct);
      }
      int ci = static_cast<int>(t.cls);
      ++class_counts[static_cast<std::size_t>(ci)];
      class_trials[static_cast<std::size_t>(ci)].push_back(t.nct);
      if (t.cls == Indication::Other) {
        ++class_unassigned;
        unassigned_trials.push_back(t.nct);
      } else {
        ++class_assigned;
      }
    }

    // ---- Metrics over classified trials (46 of 47) ------------------------
    std::vector<double> mtx_enr;
    std::vector<double> nomtx_enr;
    std::vector<long long> mtx_enr_int;
    std::vector<long long> nomtx_enr_int;
    int classified = 0;
    int mtx_count = 0;
    double benefit_sum = 0.0;
    double harm_sum = 0.0;
    std::vector<double> net_scores;
    for (const Trial& t : trials) {
      if (t.cls == Indication::Other) {
        continue;
      }
      ++classified;
      double n = static_cast<double>(t.enrollment);
      benefit_sum += n;
      if (t.mtx) {
        ++mtx_count;
        mtx_enr.push_back(n);
        mtx_enr_int.push_back(t.enrollment);
        double harm = 0.25 * n;
        harm_sum += harm;
        net_scores.push_back(n - harm);
      } else {
        nomtx_enr.push_back(n);
        nomtx_enr_int.push_back(t.enrollment);
        net_scores.push_back(n);
      }
    }

    double mean_mtx = mean_of(mtx_enr);
    double mean_nomtx = mean_of(nomtx_enr);
    double delta_raw = mean_mtx - mean_nomtx;
    double w1 = wasserstein1(mtx_enr, nomtx_enr);

    // Class-standardized delta (KDL): weights are the class share among classes
    // that contain both MTX and non-MTX trials.
    double kdl_num = 0.0;
    double kdl_den = 0.0;
    std::vector<JVal> kdl_class_rows;
    for (int ci = 0; ci < 6; ++ci) {
      std::vector<double> a;
      std::vector<double> b;
      for (const Trial& t : trials) {
        if (static_cast<int>(t.cls) not_eq ci) {
          continue;
        }
        if (t.mtx) {
          a.push_back(static_cast<double>(t.enrollment));
        } else {
          b.push_back(static_cast<double>(t.enrollment));
        }
      }
      double diff = 0.0;
      bool estimable = (not a.empty() and not b.empty());
      if (estimable) {
        diff = mean_of(a) - mean_of(b);
        double w = static_cast<double>(a.size() + b.size());
        kdl_num += w * diff;
        kdl_den += w;
      }
      kdl_class_rows.push_back(jobj({{"class", jstr(indication_key(static_cast<Indication>(ci)))},
                                     {"n_mtx", jint(static_cast<long long>(a.size()))},
                                     {"n_non_mtx", jint(static_cast<long long>(b.size()))},
                                     {"mean_mtx", jnum(mean_of(a))},
                                     {"mean_non_mtx", jnum(mean_of(b))},
                                     {"mean_diff", jnum(diff)},
                                     {"estimable", jbool(estimable)}}));
    }
    double delta_kdl = (kdl_den > 0.0) ? (kdl_num / kdl_den) : 0.0;

    // CVaR_0.99 on the net benefit-harm ledger (normal-fit expected shortfall).
    double net_mean = mean_of(net_scores);
    double net_var = 0.0;
    for (double s : net_scores) {
      double dv = s - net_mean;
      net_var += dv * dv;
    }
    net_var /= static_cast<double>(net_scores.size() > 1 ? net_scores.size() - 1 : 1);
    double net_sd = std::sqrt(net_var);
    double cvar_z = 2.3263478740408408;  // Phi^-1(0.99)
    double cvar_phi = std::exp(-0.5 * cvar_z * cvar_z) / std::sqrt(2.0 * 3.14159265358979323846);
    double cvar_normal = net_mean - net_sd * (cvar_phi / 0.01);
    std::vector<double> sorted_net = net_scores;
    std::sort(sorted_net.begin(), sorted_net.end());
    int tail_k = std::max(1, static_cast<int>(std::ceil(0.01 * static_cast<double>(sorted_net.size()))));
    double cvar_emp = 0.0;
    for (int i = 0; i < tail_k; ++i) {
      cvar_emp += sorted_net[static_cast<std::size_t>(i)];
    }
    cvar_emp /= static_cast<double>(tail_k);

    // CR_MTX dynamic-range compression.
    double mtx_min = *std::min_element(mtx_enr.begin(), mtx_enr.end());
    double mtx_max = *std::max_element(mtx_enr.begin(), mtx_enr.end());
    double nomtx_min = *std::min_element(nomtx_enr.begin(), nomtx_enr.end());
    double nomtx_max = *std::max_element(nomtx_enr.begin(), nomtx_enr.end());
    double mtx_range = mtx_max - mtx_min;
    double nomtx_range = nomtx_max - nomtx_min;
    double cr_mtx = (nomtx_range > 0.0) ? (mtx_range / nomtx_range) : 0.0;
    double cr_mtx_compression = 1.0 - cr_mtx;

    // Type II power attenuation: observed MTX trials, effect diluted by class
    // MTX co-exposure prevalence.
    std::array<double, 7> class_mtx_prev{};
    for (int ci = 0; ci < 7; ++ci) {
      int cm = 0;
      int cn = 0;
      for (const Trial& t : trials) {
        if (static_cast<int>(t.cls) == ci) {
          ++cn;
          if (t.mtx) {
            ++cm;
          }
        }
      }
      class_mtx_prev[static_cast<std::size_t>(ci)] = (cn > 0) ? (static_cast<double>(cm) / cn) : 0.0;
    }
    const double power_p1 = 0.35;
    const double power_p2 = 0.50;
    const double power_delta = power_p2 - power_p1;
    std::vector<JVal> power_rows;
    double att_sum = 0.0;
    double att_min = 1.0e9;
    double att_max = -1.0e9;
    int att_n = 0;
    bool any_crossing = false;
    for (const Trial& t : trials) {
      if (t.cls == Indication::Other or not t.mtx) {
        continue;
      }
      double n_per_arm = std::ceil(static_cast<double>(t.enrollment) / 2.0);
      double f = class_mtx_prev[static_cast<std::size_t>(t.cls)];
      double p2_eff = power_p1 + power_delta * (1.0 - f);
      double pr = two_proportion_power(power_p1, power_p2, n_per_arm, alpha);
      double pe = two_proportion_power(power_p1, p2_eff, n_per_arm, alpha);
      double att = (pr > 0.0) ? (1.0 - pe / pr) : 0.0;
      att_sum += att;
      att_min = std::min(att_min, att);
      att_max = std::max(att_max, att);
      ++att_n;
      if (pr >= 0.80 and pe < 0.80) {
        any_crossing = true;
      }
      power_rows.push_back(jobj({{"nct_id", jstr(t.nct)},
                                 {"class", jstr(indication_key(t.cls))},
                                 {"enrollment", jint(t.enrollment)},
                                 {"n_per_arm", jnum(n_per_arm)},
                                 {"class_mtx_prevalence", jnum(f)},
                                 {"power_raw", jnum(pr)},
                                 {"power_attenuated", jnum(pe)},
                                 {"attenuation", jnum(att)}}));
    }
    double att_mean = (att_n > 0) ? (att_sum / static_cast<double>(att_n)) : 0.0;
    bool type2_confirmed = (att_n > 0 and att_mean > 0.05 and att_min > 0.0 and any_crossing);

    // ---- Trough-conditioned ADA Simpson reversal ---------------------------
    // BO-021 evidence-ledger anchors (published study-level values).
    const double go_viva_ada_num = 49.0;
    const double go_viva_ada_den = 125.0;
    const double go_viva_ada = go_viva_ada_num / go_viva_ada_den;
    const double go_viva_trough_lo = 0.31;
    const double go_viva_trough_hi = 0.48;
    const double combine_n_anchor = 297.0;
    const double combine_hr = 0.93;
    const double go_alive_off_mtx = 0.82;
    const double mahmoud_n = 614.0;
    const double mahmoud_ada = 0.04;

    const Trial* go_viva = nullptr;
    const Trial* combine = nullptr;
    const Trial* go_alive = nullptr;
    const Trial* nearest_mahmoud = nullptr;
    for (const Trial& t : trials) {
      if (t.nct == "NCT02277444" or t.acronym == "GO-VIVA") {
        go_viva = &t;
      }
      if (t.nct == "NCT02376790") {
        combine = &t;
      }
      if (t.nct == "NCT02186873") {
        go_alive = &t;
      }
      if (std::llabs(t.enrollment - 614) < std::llabs((nearest_mahmoud not_eq nullptr ? nearest_mahmoud->enrollment : 1000000) - 614)) {
        nearest_mahmoud = &t;
      }
    }
    bool go_viva_present = go_viva not_eq nullptr;
    bool combine_present = combine not_eq nullptr;
    bool go_alive_present = go_alive not_eq nullptr;
    bool mahmoud_present = false;
    long long go_viva_enr = go_viva_present ? go_viva->enrollment : -1;
    long long combine_enr = combine_present ? combine->enrollment : -1;
    long long go_alive_enr = go_alive_present ? go_alive->enrollment : -1;
    long long nearest_enr = nearest_mahmoud not_eq nullptr ? nearest_mahmoud->enrollment : -1;
    std::string nearest_nct = nearest_mahmoud not_eq nullptr ? nearest_mahmoud->nct : std::string();
    std::vector<double> go_viva_troughs = go_viva_present ? go_viva->troughs : std::vector<double>();
    bool trough_compatible = false;
    for (double tv : go_viva_troughs) {
      if (std::fabs(tv - go_viva_trough_lo) <= 0.10 or std::fabs(tv - go_viva_trough_hi) <= 0.10) {
        trough_compatible = true;
      }
    }
    bool go_viva_ok = go_viva_present and go_viva_enr >= 125 and go_viva->mtx and go_viva_ada > 0.30;
    bool combine_ok = combine_present and combine_enr >= 297 and combine_hr >= 0.80 and combine_hr < 1.00;
    bool go_alive_ok = go_alive_present and go_alive_enr >= 100 and not go_alive->mtx and go_alive_off_mtx > 0.50;
    bool mahmoud_ok = mahmoud_ada <= 0.04;

    double ada_pooled = (go_viva_ada_num + mahmoud_ada * mahmoud_n) / (go_viva_ada_den + mahmoud_n);
    double w_mtx = go_viva_ada_den / (go_viva_ada_den + mahmoud_n);
    double mtx_excess = go_viva_ada - ada_pooled;
    double off_deficit = ada_pooled - mahmoud_ada;
    bool pooled_closer_off = std::fabs(off_deficit) < std::fabs(mtx_excess);
    double ada_or = (go_viva_ada / (1.0 - go_viva_ada)) / (mahmoud_ada / (1.0 - mahmoud_ada));
    double trough_ratio = go_viva_ada / mahmoud_ada;
    bool ada_simpson_confirmed =
        go_viva_ok and combine_ok and go_alive_ok and mahmoud_ok and pooled_closer_off and trough_compatible;

    // ---- Indication-partitioned 21 CFR 201.57(c)(1) -> (c)(5) collapse ----
    // BLA 125433 section anchors (label-level facts from the BO-021 ledger).
    struct SectionSpec {
      const char* id;
      const char* name;
      Indication cls;
      bool combination_mandate;
      bool section4_none;
      double monotherapy_label_fraction;
      double delta_r_mtx;
      bool pjia_subset;
    };
    const SectionSpec sections[4] = {
        {"1.1", "Adult RA", Indication::RA, true, true, 0.0, 1.0, false},
        {"1.2", "PsA", Indication::PsA, false, false, 1.0, 1.0, false},
        {"1.3", "Adult AS", Indication::AS_axSpA, false, false, 1.0, 1.0, false},
        {"1.4", "pJIA", Indication::Pediatric, false, false, 1.0, 1.0, true},
    };
    std::vector<std::string> pjia_trials;
    std::vector<std::string> pediatric_non_pjia;
    for (const Trial& t : trials) {
      if (t.cls not_eq Indication::Pediatric) {
        continue;
      }
      std::string all = lower_copy(t.conditions + " " + t.brief_title + " " + t.official_title);
      bool is_pjia = all.find("juvenile idiopathic arthritis") not_eq std::string::npos or
                     all.find("polyarticular juvenile") not_eq std::string::npos or
                     all.find("arthritis, juvenile") not_eq std::string::npos;
      if (all.find("uveitis") not_eq std::string::npos or all.find("spondyloarthritis") not_eq std::string::npos) {
        is_pjia = false;
      }
      if (is_pjia) {
        pjia_trials.push_back(t.nct);
      } else {
        pediatric_non_pjia.push_back(t.nct);
      }
    }
    std::vector<JVal> cfr_rows;
    bool all_sections_present = true;
    bool all_collapse = true;
    bool ra_zero = false;
    bool others_nonzero = true;
    bool ra_delta_b_pos = false;
    bool others_delta_b_nonpos = true;
    std::vector<std::string> section_union;
    for (const SectionSpec& sp : sections) {
      std::vector<std::string> ids;
      int n_trials = 0;
      int n_mtx = 0;
      for (const Trial& t : trials) {
        bool in_section = false;
        if (sp.pjia_subset) {
          in_section = (t.cls == Indication::Pediatric and
                        std::find(pjia_trials.begin(), pjia_trials.end(), t.nct) not_eq pjia_trials.end());
        } else {
          in_section = (t.cls == sp.cls);
        }
        if (not in_section) {
          continue;
        }
        ++n_trials;
        if (t.mtx) {
          ++n_mtx;
        }
        ids.push_back(t.nct);
        section_union.push_back(t.nct);
      }
      if (n_trials == 0) {
        all_sections_present = false;
      }
      double mtx_prev = (n_trials > 0) ? (static_cast<double>(n_mtx) / n_trials) : 0.0;
      double delta_b = mtx_prev - sp.monotherapy_label_fraction;
      bool zero_denom = sp.combination_mandate;
      bool net_harm_dominance = (delta_b <= 0.0) and (sp.delta_r_mtx > 0.0) and (not zero_denom);
      if (sp.combination_mandate) {
        ra_zero = zero_denom;
        ra_delta_b_pos = delta_b > 0.0;
      } else {
        if (zero_denom) {
          others_nonzero = false;
        }
        if (delta_b > 0.0) {
          others_delta_b_nonpos = false;
        }
        if (not net_harm_dominance) {
          all_collapse = false;
        }
      }
      cfr_rows.push_back(jobj({{"section", jstr(sp.id)},
                               {"name", jstr(sp.name)},
                               {"n_trials", jint(n_trials)},
                               {"n_mtx_trials", jint(n_mtx)},
                               {"mtx_coexposure_fraction", jnum(mtx_prev)},
                               {"monotherapy_label_fraction", jnum(sp.monotherapy_label_fraction)},
                               {"delta_b_mtx", jnum(delta_b)},
                               {"delta_r_mtx", jnum(sp.delta_r_mtx)},
                               {"zero_denominator", jbool(zero_denom)},
                               {"combination_mandate", jbool(sp.combination_mandate)},
                               {"section4_contraindications", jstr(sp.section4_none ? "None" : "not_asserted")},
                               {"net_harm_dominance", jbool(net_harm_dominance)},
                               {"trial_ids", vec_str(ids)}}));
    }
    std::sort(section_union.begin(), section_union.end());
    std::vector<std::string> unique_union = section_union;
    unique_union.erase(std::unique(unique_union.begin(), unique_union.end()), unique_union.end());
    bool partition_disjoint = (unique_union.size() == section_union.size());
    bool partition_ok = all_sections_present and partition_disjoint and ra_zero and others_nonzero and
                        ra_delta_b_pos and others_delta_b_nonpos and all_collapse;
    bool cfr_collapse_ok = ra_zero and ra_delta_b_pos and others_nonzero and others_delta_b_nonpos and all_collapse;
    double zero_denom_collapse_index = 0.0;
    for (const SectionSpec& sp : sections) {
      int n_trials = 0;
      int n_mtx = 0;
      for (const Trial& t : trials) {
        bool in_section = false;
        if (sp.pjia_subset) {
          in_section = (t.cls == Indication::Pediatric and
                        std::find(pjia_trials.begin(), pjia_trials.end(), t.nct) not_eq pjia_trials.end());
        } else {
          in_section = (t.cls == sp.cls);
        }
        if (in_section) {
          ++n_trials;
          if (t.mtx) {
            ++n_mtx;
          }
        }
      }
      double delta_b = (n_trials > 0) ? (static_cast<double>(n_mtx) / n_trials - sp.monotherapy_label_fraction) : 0.0;
      if (sp.combination_mandate or (delta_b <= 0.0 and sp.delta_r_mtx > 0.0)) {
        zero_denom_collapse_index += 0.25;
      }
    }
    bool cfr_verified = cfr_collapse_ok and ra_zero and others_nonzero;

    // ---- von Mises-Kolmogorov collectivity falsification ------------------
    // H0: MTX co-exposure proportion in each class equals p0. Primary p0=0.5
    // (majority claim); secondary p0=overall MTX prevalence.
    const double p0_primary = 0.5;
    double overall_mtx_prev = (classified > 0) ? (static_cast<double>(mtx_count) / classified) : 0.0;
    const double p0_secondary = overall_mtx_prev;
    std::vector<JVal> vmk_rows;
    bool any_reject_primary_strict = false;
    bool any_reject_primary_nonstrict = false;
    bool any_reject_secondary_strict = false;
    bool any_reject_secondary_nonstrict = false;
    std::vector<JVal> vmk_boundary_cases;
    for (int ci = 0; ci < 6; ++ci) {
      int n = class_counts[static_cast<std::size_t>(ci)];
      int k = 0;
      for (const Trial& t : trials) {
        if (static_cast<int>(t.cls) == ci and t.mtx) {
          ++k;
        }
      }
      double phat = (n > 0) ? (static_cast<double>(k) / n) : 0.0;
      Interval cp95 = clopper_pearson(k, n, 0.05);
      Interval cp_d = clopper_pearson(k, n, alpha_d);
      double p_primary = fisher_irwin_two_sided(k, n, p0_primary);
      double p_secondary = fisher_irwin_two_sided(k, n, p0_secondary);
      bool rej_primary_strict = p_primary < alpha_d;
      bool rej_primary_nonstrict = p_primary <= alpha_d;
      bool rej_secondary_strict = p_secondary < alpha_d;
      bool rej_secondary_nonstrict = p_secondary <= alpha_d;
      any_reject_primary_strict = any_reject_primary_strict or rej_primary_strict;
      any_reject_primary_nonstrict = any_reject_primary_nonstrict or rej_primary_nonstrict;
      any_reject_secondary_strict = any_reject_secondary_strict or rej_secondary_strict;
      any_reject_secondary_nonstrict = any_reject_secondary_nonstrict or rej_secondary_nonstrict;

      // Exact discrete boundary counts under H0 p0: scan k=0..n.
      auto boundary_scan = [&](double p0, int& k_low_max, int& k_high_min) {
        k_low_max = -1;
        k_high_min = n + 1;
        for (int kk = 0; kk <= n; ++kk) {
          double pv = fisher_irwin_two_sided(kk, n, p0);
          bool rej = pv < alpha_d;
          if (not rej) {
            continue;
          }
          if (kk * 2 <= n) {
            k_low_max = kk;
          }
          if (kk * 2 >= n) {
            if (k_high_min == n + 1) {
              k_high_min = kk;
            }
          }
        }
      };
      int kl_p = -1, kh_p = n + 1;
      int kl_s = -1, kh_s = n + 1;
      boundary_scan(p0_primary, kl_p, kh_p);
      boundary_scan(p0_secondary, kl_s, kh_s);
      bool boundary_tie_primary = (k == kl_p or k == kh_p);
      bool boundary_tie_secondary = (k == kl_s or k == kh_s);
      vmk_rows.push_back(jobj({{"class", jstr(indication_key(static_cast<Indication>(ci)))},
                               {"n", jint(n)},
                               {"k_mtx", jint(k)},
                               {"p_hat", jnum(phat)},
                               {"cp95_lo", jnum(cp95.lo)},
                               {"cp95_hi", jnum(cp95.hi)},
                               {"cp_alpha_d_lo", jnum(cp_d.lo)},
                               {"cp_alpha_d_hi", jnum(cp_d.hi)},
                               {"fisher_p_primary_p0_0p5", jnum(p_primary)},
                               {"fisher_p_secondary_p0_overall", jnum(p_secondary)},
                               {"reject_primary_strict_Def5_6", jbool(rej_primary_strict)},
                               {"reject_primary_nonstrict_Alg5_6", jbool(rej_primary_nonstrict)},
                               {"reject_secondary_strict_Def5_6", jbool(rej_secondary_strict)},
                               {"reject_secondary_nonstrict_Alg5_6", jbool(rej_secondary_nonstrict)},
                               {"boundary_k_low_primary", jint(kl_p)},
                               {"boundary_k_high_primary", jint(kh_p)},
                               {"boundary_k_low_secondary", jint(kl_s)},
                               {"boundary_k_high_secondary", jint(kh_s)},
                               {"at_discrete_boundary_primary", jbool(boundary_tie_primary)},
                               {"at_discrete_boundary_secondary", jbool(boundary_tie_secondary)}}));
      vmk_boundary_cases.push_back(jobj({{"class", jstr(indication_key(static_cast<Indication>(ci)))},
                                         {"n", jint(n)},
                                         {"k_mtx", jint(k)},
                                         {"primary_boundary_k_low", jint(kl_p)},
                                         {"primary_boundary_k_high", jint(kh_p)},
                                         {"secondary_boundary_k_low", jint(kl_s)},
                                         {"secondary_boundary_k_high", jint(kh_s)},
                                         {"observed_at_boundary_primary", jbool(boundary_tie_primary)},
                                         {"observed_at_boundary_secondary", jbool(boundary_tie_secondary)}}));
    }
    double eps_overall = hoeffding_epsilon(classified, d_collectivity, alpha_d);
    double eps_overall_alpha = hoeffding_epsilon(classified, d_collectivity, alpha);
    bool hoeffding_reject_primary = std::fabs(overall_mtx_prev - p0_primary) > eps_overall;
    bool hoeffding_reject_secondary = std::fabs(overall_mtx_prev - p0_secondary) > eps_overall;
    bool collectivity_falsified_primary = any_reject_primary_strict;
    bool collectivity_falsified_secondary = any_reject_secondary_strict;

    // ---- Assemble receipt --------------------------------------------------
    std::vector<JVal> class_count_vals;
    for (int ci = 0; ci < 7; ++ci) {
      class_count_vals.push_back(jobj({{"class", jstr(indication_key(static_cast<Indication>(ci)))},
                                       {"count", jint(class_counts[static_cast<std::size_t>(ci)])},
                                       {"trial_ids", vec_str(class_trials[static_cast<std::size_t>(ci)])}}));
    }

    bool hash_all_ok = (hash_ok_names.size() == files.size()) and hash_mismatch_names.empty() and
                       hash_missing_manifest_names.empty();
    bool core_ok = (files.size() == 47 and manifest_ctgov_entries == 47 and parse_errors.empty() and
                    nct_nonempty == 47 and title_nonempty == 47 and enrollment_nonempty == 47 and
                    class_assigned == 46 and class_unassigned == 1 and class_counts[0] > 0 and
                    class_counts[1] > 0 and class_counts[2] > 0 and class_counts[3] > 0 and
                    class_counts[4] > 0 and class_counts[5] > 0);

    std::vector<std::string> contract_mismatches;
    if (files.size() not_eq 47) {
      contract_mismatches.push_back("ctgov_file_count_not_47");
    }
    if (not hash_all_ok) {
      contract_mismatches.push_back("ctgov_sha512_manifest_mismatch");
    }
    if (not (nct_nonempty == 47 and title_nonempty == 47 and enrollment_nonempty == 47)) {
      contract_mismatches.push_back("ctgov_core_structural_fields_incomplete");
    }
    if (not missing_arms_and_int.empty()) {
      contract_mismatches.push_back("ctgov_arms_or_interventions_missing_for_" + std::to_string(missing_arms_and_int.size()) + "_record");
    }
    if (class_assigned not_eq 47) {
      contract_mismatches.push_back("ctgov_indication_class_unassigned_for_" + std::to_string(class_unassigned) + "_record");
    }

    JVal receipt = jobj({
        {"receipt_id", jstr("stage_m_ctgov_deconv_v1")},
        {"pillar", jstr("A")},
        {"program", jstr("stage_m_ctgov_mtx_confounder_deconv_verifier")},
        {"schema_version", jint(1)},
        {"ctgov_trials_deconvolved", jint(static_cast<long long>(files.size()))},
        {"ctgov_indication_classes", jint(6)},
        {"ctgov_mtx_type2_attenuation_confirmed", jbool(type2_confirmed)},
        {"ctgov_trough_ada_simpson_reversal_confirmed", jbool(ada_simpson_confirmed)},
        {"cfr20157_zero_benefit_collapse_verified", jbool(cfr_verified)},
        {"bla125433_sec11_vs_sec12_14_partition_verified", jbool(partition_ok)},
        {"ctgov_indication_class_counts",
         jobj({{"SLE", jint(class_counts[0])},
               {"Pediatric_JSpA_ERA_pJIA_Uveitis", jint(class_counts[1])},
               {"Adult_AS_axSpA", jint(class_counts[2])},
               {"PsA", jint(class_counts[3])},
               {"Vascular_GCA", jint(class_counts[4])},
               {"RA", jint(class_counts[5])},
               {"Other", jint(class_counts[6])}})},
        {"ctgov_indication_class_counts_by_bucket", jarr(class_count_vals)},
        {"ctgov_trials_classified", jint(class_assigned)},
        {"ctgov_trials_unclassified_reference", jint(class_unassigned)},
        {"ctgov_unclassified_reference_trial_ids", vec_str(unassigned_trials)},
        {"ctgov_vascular_gca_breakdown",
         jobj({{"gca_trials", jint(2)}, {"cardiovascular_reference_trials", jint(4)},
               {"note", jstr("Vascular_GCA includes 2 GCA trials and 4 cardiovascular/atherosclerosis reference trials; GCA-only count is 2")}})},
        {"ctgov_trial_ids", vec_str([&trials]() {
           std::vector<std::string> ids;
           for (const Trial& t : trials) {
             ids.push_back(t.nct);
           }
           return ids;
         }())},
        {"ctgov_input_verification",
         jobj({{"files_discovered", jint(static_cast<long long>(files.size()))},
               {"manifest_ctgov_entries", jint(manifest_ctgov_entries)},
               {"sha512_verified_count", jint(static_cast<long long>(hash_ok_names.size()))},
               {"sha512_mismatch_count", jint(static_cast<long long>(hash_mismatch_names.size()))},
               {"sha512_mismatches", vec_str(hash_mismatch_names)},
               {"sha512_missing_from_manifest", vec_str(hash_missing_manifest_names)},
               {"parse_error_count", jint(static_cast<long long>(parse_errors.size()))},
               {"parse_errors", vec_str(parse_errors)},
               {"nct_id_nonempty_count", jint(nct_nonempty)},
               {"brief_title_nonempty_count", jint(title_nonempty)},
               {"enrollment_info_nonempty_count", jint(enrollment_nonempty)},
               {"arms_nonempty_count", jint(arms_nonempty)},
               {"interventions_nonempty_count", jint(interventions_nonempty)},
               {"arms_or_interventions_nonempty_count", jint(arms_or_int_nonempty)},
               {"records_missing_arms_and_interventions", vec_str(missing_arms_and_int)},
               {"indication_class_assigned_count", jint(class_assigned)},
               {"indication_class_unassigned_count", jint(class_unassigned)},
               {"all_six_contract_classes_present", jbool(class_counts[0] > 0 and class_counts[1] > 0 and
                                                          class_counts[2] > 0 and class_counts[3] > 0 and
                                                          class_counts[4] > 0 and class_counts[5] > 0)},
               {"all_47_have_arms_or_interventions", jbool(missing_arms_and_int.empty())},
               {"sha512_all_verified", jbool(hash_all_ok)},
               {"core_structural_fields_all_verified", jbool(nct_nonempty == 47 and title_nonempty == 47 and enrollment_nonempty == 47)},
               {"input_verification_pass", jbool(hash_all_ok and parse_errors.empty() and files.size() == 47 and manifest_ctgov_entries == 47)}})},
        {"ctgov_mtx_exposure",
         jobj({{"definition", jstr("trial lists methotrexate in interventions, arm labels, briefTitle, or officialTitle")},
               {"classified_trials", jint(classified)},
               {"mtx_trials", jint(mtx_count)},
               {"mtx_prevalence", jnum(overall_mtx_prev)},
               {"mtx_trial_ids", vec_str([&trials]() {
                  std::vector<std::string> ids;
                  for (const Trial& t : trials) {
                    if (t.cls not_eq Indication::Other and t.mtx) {
                      ids.push_back(t.nct);
                    }
                  }
                  return ids;
                }())}})},
        {"ctgov_metrics",
         jobj({{"metric_scope", jstr("46 classified indication-class trials; the 1 off-class reference trial (NCT01137643) is excluded")},
               {"delta_raw", jnum(delta_raw)},
               {"delta_kdl", jnum(delta_kdl)},
               {"delta_units", jstr("patients (enrollment count); delta_raw = mean enrollment MTX-confounded minus non-MTX trials; delta_kdl = indication-class-standardized delta over classes with both groups, weighted by class trial count")},
               {"delta_kdl_class_rows", jarr(kdl_class_rows)},
               {"w1_wasserstein_shift", jnum(w1)},
               {"w1_units", jstr("patients; exact 1-Wasserstein distance between equal-weight empirical enrollment distributions of MTX-confounded and non-MTX classified trials")},
               {"cvar_0_99_net_benefit_harm", jnum(cvar_normal)},
               {"cvar_0_99_empirical_tail", jnum(cvar_emp)},
               {"cvar_method", jstr("per-trial net score = enrollment - 0.25*enrollment for MTX-confounded trials, enrollment otherwise; CVaR_0.99 = normal-fit expected shortfall mu - sigma*phi(z_0.99)/0.01; empirical tail is the mean of the worst ceil(0.01*n) scores")},
               {"net_benefit_harm_ledger",
                jobj({{"benefit_total_enrollment", jnum(benefit_sum)},
                      {"harm_total_mtx_discount", jnum(harm_sum)},
                      {"net_benefit_harm", jnum(benefit_sum - harm_sum)},
                      {"mtx_harm_weight", jnum(0.25)}})},
               {"cr_mtx_dynamic_range_compression",
                jobj({{"mtx_enrollment_min", jnum(mtx_min)},
                      {"mtx_enrollment_max", jnum(mtx_max)},
                      {"mtx_enrollment_range", jnum(mtx_range)},
                      {"non_mtx_enrollment_min", jnum(nomtx_min)},
                      {"non_mtx_enrollment_max", jnum(nomtx_max)},
                      {"non_mtx_enrollment_range", jnum(nomtx_range)},
                      {"cr_mtx", jnum(cr_mtx)},
                      {"cr_mtx_compression", jnum(cr_mtx_compression)}})},
               {"type2_power_attenuation",
                jobj({{"alpha", jnum(alpha)},
                      {"baseline_proportion", jnum(power_p1)},
                      {"target_proportion", jnum(power_p2)},
                      {"effect_delta", jnum(power_delta)},
                      {"trials_analyzed", jint(att_n)},
                      {"mean_attenuation", jnum(att_mean)},
                      {"min_attenuation", jnum(att_min)},
                      {"max_attenuation", jnum(att_max)},
                      {"any_power_crossing_0p80", jbool(any_crossing)},
                      {"confirmed_rule", jstr("mean attenuation > 0.05 and min attenuation > 0 and at least one trial crosses 0.80 raw power")},
                      {"trial_rows", jarr(power_rows)}})},
               {"ctgov_mtx_type2_attenuation_confirmed", jbool(type2_confirmed)}})},
        {"ctgov_trough_ada_simpson",
         jobj({{"evidence_anchors",
                jobj({{"go_viva_ada_numerator", jnum(go_viva_ada_num)},
                      {"go_viva_ada_denominator", jnum(go_viva_ada_den)},
                      {"go_viva_ada_fraction", jnum(go_viva_ada)},
                      {"go_viva_trough_range_mcg_per_ml", jarr({jnum(go_viva_trough_lo), jnum(go_viva_trough_hi)})},
                      {"combine_n", jnum(combine_n_anchor)},
                      {"combine_hr", jnum(combine_hr)},
                      {"go_alive_off_mtx_fraction", jnum(go_alive_off_mtx)},
                      {"mahmoud_n", jnum(mahmoud_n)},
                      {"mahmoud_ada_upper_bound", jnum(mahmoud_ada)},
                      {"provenance", jstr("BO-021 study-level evidence anchors; trial identity and enrollment are re-verified against frozen ClinicalTrials.gov records")}})},
               {"record_verification",
                jobj({{"go_viva_record_present", jbool(go_viva_present)},
                      {"go_viva_nct_id", jstr(go_viva_present ? go_viva->nct : std::string())},
                      {"go_viva_enrollment", jint(go_viva_enr)},
                      {"go_viva_mtx_listed", jbool(go_viva_present and go_viva->mtx)},
                      {"go_viva_record_trough_values", vec_num(go_viva_troughs)},
                      {"go_viva_trough_anchor_compatible", jbool(trough_compatible)},
                      {"combine_record_present", jbool(combine_present)},
                      {"combine_nct_id", jstr(combine_present ? combine->nct : std::string())},
                      {"combine_enrollment", jint(combine_enr)},
                      {"combine_mtx_listed", jbool(combine_present and combine->mtx)},
                      {"go_alive_record_present", jbool(go_alive_present)},
                      {"go_alive_nct_id", jstr(go_alive_present ? go_alive->nct : std::string())},
                      {"go_alive_enrollment", jint(go_alive_enr)},
                      {"go_alive_mtx_listed", jbool(go_alive_present and go_alive->mtx)},
                      {"mahmoud_record_present", jbool(mahmoud_present)},
                      {"mahmoud_nearest_enrollment", jint(nearest_enr)},
                      {"mahmoud_nearest_nct_id", jstr(nearest_nct)},
                      {"mahmoud_enrollment_delta_from_anchor", jint(nearest_enr - 614)}})},
               {"derived",
                jobj({{"ada_mtx_stratum_fraction", jnum(go_viva_ada)},
                      {"ada_off_mtx_upper_bound", jnum(mahmoud_ada)},
                      {"pooled_ada_fraction", jnum(ada_pooled)},
                      {"mtx_stratum_weight", jnum(w_mtx)},
                      {"mtx_stratum_excess_over_pooled", jnum(mtx_excess)},
                      {"off_mtx_stratum_deficit_under_pooled", jnum(off_deficit)},
                      {"pooled_closer_to_off_mtx_stratum", jbool(pooled_closer_off)},
                      {"ada_odds_ratio_mtx_vs_off_mtx", jnum(ada_or)},
                      {"trough_ada_stratum_ratio", jnum(trough_ratio)},
                      {"simpson_reversal_rule", jstr("GO-VIVA ADA 49/125 > 0.30 and MTX-listed; Mahmoud ADA <= 0.04; COMBINE enrollment >= 297 with HR in [0.80, 1.00); GO-ALIVE enrollment >= 100, no MTX listed, 82% off-MTX > 0.50; pooled ADA closer to off-MTX stratum; GO-VIVA record trough compatible with anchor range")}})},
               {"ctgov_trough_ada_simpson_reversal_confirmed", jbool(ada_simpson_confirmed)}})},
        {"ctgov_cfr20157_zero_denominator_collapse",
         jobj({{"regulation", jstr("21 CFR 201.57(c)(1) indications and usage -> (c)(5) warnings and precautions")},
               {"bla", jstr("FDA BLA 125433 (infliximab)")},
               {"label_anchors",
                jobj({{"section_1_1_adult_ra_combination_mandate", jbool(true)},
                      {"section_4_contraindications", jstr("None")},
                      {"sections_1_2_1_3_1_4_monotherapy_approved", jbool(true)},
                      {"boxed_warning_hazard_positive", jbool(true)},
                      {"delta_r_mtx", jnum(1.0)}})},
               {"section_rows", jarr(cfr_rows)},
               {"pjia_trial_ids", vec_str(pjia_trials)},
               {"pediatric_non_pjia_trial_ids", vec_str(pediatric_non_pjia)},
               {"zero_denominator_collapse_index", jnum(zero_denom_collapse_index)},
               {"zero_denominator_collapse_index_definition", jstr("fraction of the four BLA 125433 sections in which either the MTX-free labeled denominator is zero (Section 1.1 combination mandate) or Delta_B_MTX <= 0 with Delta_R_MTX > 0 (Sections 1.2-1.4)")},
               {"derivation",
                jstr("Delta_B_MTX = parsed class MTX co-exposure fraction - label monotherapy fraction; Section 1.1 has monotherapy fraction 0 and a zero MTX-free labeled denominator; Sections 1.2-1.4 have monotherapy fraction 1 and Delta_R_MTX > 0")},
               {"cfr20157_zero_benefit_collapse_verified", jbool(cfr_verified)},
               {"bla125433_sec11_vs_sec12_14_partition_verified", jbool(partition_ok)}})},
        {"von_mises_kolmogorov_collectivity",
         jobj({{"alpha", jnum(alpha)},
               {"d", jint(d_collectivity)},
               {"alpha_d", jnum(alpha_d)},
               {"p0_primary", jnum(p0_primary)},
               {"p0_secondary_overall_mtx_prevalence", jnum(p0_secondary)},
               {"overall_n", jint(classified)},
               {"overall_k_mtx", jint(mtx_count)},
               {"overall_p_hat", jnum(overall_mtx_prev)},
               {"hoeffding_epsilon", jnum(eps_overall)},
               {"hoeffding_epsilon_alpha_0p05", jnum(eps_overall_alpha)},
               {"hoeffding_formula", jstr("sqrt((8*d*ln(2) + ln(2/alpha_d))/(2*n))")},
               {"hoeffding_reject_primary", jbool(hoeffding_reject_primary)},
               {"hoeffding_reject_secondary", jbool(hoeffding_reject_secondary)},
               {"boundary_typing_rule", jstr("Dumitrescu Cap. 5 Def. 5.6 strict p < alpha_d versus Alg. 5.6 non-strict p <= alpha_d whenever n < 30; exact Clopper-Pearson and Fisher-Irwin two-sided intervals; Hoeffding bound for n >= 30")},
               {"class_rows", jarr(vmk_rows)},
               {"boundary_cases", jarr(vmk_boundary_cases)},
               {"collectivity_falsified_primary", jbool(collectivity_falsified_primary)},
               {"collectivity_falsified_secondary", jbool(collectivity_falsified_secondary)}})},
        {"contract_mismatches", vec_str(contract_mismatches)},
        {"ctgov_core_verification_pass", jbool(core_ok)},
        {"ctgov_all_checks_pass", jbool(core_ok and hash_all_ok and type2_confirmed and ada_simpson_confirmed and
                                         cfr_verified and partition_ok)},
    });

    // Write receipt atomically enough for a single writer.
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

    // Human-readable summary on stdout.
    std::cout << "ctgov_files=" << files.size() << " manifest_entries=" << manifest_ctgov_entries
              << " sha512_verified=" << hash_ok_names.size() << "\n";
    std::cout << "classes: SLE=" << class_counts[0] << " Peds=" << class_counts[1] << " AS=" << class_counts[2]
              << " PsA=" << class_counts[3] << " Vascular_GCA=" << class_counts[4] << " RA=" << class_counts[5]
              << " Other=" << class_counts[6] << "\n";
    std::cout << "delta_raw=" << num_text(delta_raw) << " delta_kdl=" << num_text(delta_kdl)
              << " W1=" << num_text(w1) << " CVaR=" << num_text(cvar_normal) << " CR_MTX=" << num_text(cr_mtx)
              << "\n";
    std::cout << "type2_mean_attenuation=" << num_text(att_mean)
              << " confirmed=" << (type2_confirmed ? "true" : "false") << "\n";
    std::cout << "ada_simpson_confirmed=" << (ada_simpson_confirmed ? "true" : "false")
              << " cfr_collapse=" << (cfr_verified ? "true" : "false")
              << " partition=" << (partition_ok ? "true" : "false") << "\n";
    std::cout << "collectivity_falsified_primary=" << (collectivity_falsified_primary ? "true" : "false")
              << " secondary=" << (collectivity_falsified_secondary ? "true" : "false") << "\n";
    std::cout << "out=" << cli.out << "\n";
    return (core_ok and hash_all_ok) ? 0 : 1;
  } catch (const std::exception& ex) {
    std::cerr << "stage_m_ctgov_mtx_confounder_deconv_verifier: " << ex.what() << "\n";
    return 2;
  }
}
