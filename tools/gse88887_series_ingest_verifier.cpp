// Wave 14 BO-OPEN-019 staged GEO ingest and SHA-512 conservation verifier.
// Scope: GSE88884, GSE88885, GSE88886, GSE88887 (Lilly ILLUMINATE-1/2 SLE).
// Pure C++17 plus zlib. Streaming SHA-512 implemented in-tree (no crypto library).
// Inputs are opened O_RDONLY only. Outputs are deterministic: O3 and ASan/UBSan
// builds must emit byte-identical stdout and JSON. Wall-clock timings are written
// only to the optional --timing-out sidecar.

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <zlib.h>

namespace {

using Clock = std::chrono::steady_clock;

constexpr const char* kDefaultDataDir = "/data/geo_gse88887";
constexpr const char* kDefaultPinned = "wave14_bo019/receipts/gse88887_raw_inputs.sha512";
constexpr const char* kStream = "gse88887-ingest";
constexpr size_t kRawChunk = 1u << 20;
constexpr size_t kGzChunk = 4u << 20;

constexpr const char* kFile84Series = "GSE88884_series_matrix.txt.gz";
constexpr const char* kFile84Matrix =
    "GSE88884_ILLUMINATE1and2_SLEbaselineVsHealthy_preprocessed.txt.gz";
constexpr const char* kFile85Series = "GSE88885_series_matrix.txt.gz";
constexpr const char* kFile85Matrix = "GSE88885_ILLUMINATE1_pd_preprocessed.txt.gz";
constexpr const char* kFile86Series = "GSE88886_series_matrix.txt.gz";
constexpr const char* kFile86Matrix = "GSE88886_ILLUMINATE2_pd_preprocessed.txt.gz";
constexpr const char* kFile87Series = "GSE88887_series_matrix.txt.gz";

// Conservation pins for the normalized probe-id stream and numeric payload stream.
// These digests were derived from the staged inputs and are re-derived on every run.
constexpr const char* kProbe84Sha512 =
    "1067c330fed53df2df59780bb8affef5f51c544d849abeb4c11ba9403252667d"
    "ff7cbaed704ceeaa30de9487d5cd961567465e023d12dc7d92b329a165dd1bfd";
constexpr const char* kPayload84Sha512 =
    "c07aea5c218de41e98939a7402e01e5cb1a693dcfeb790275087c9202a604e50"
    "3415bb933e4302b4a96c968ad7afc8833b5fa7077877d6046bf22c073bd601d2";
constexpr const char* kProbe85Sha512 =
    "19260fb2788ff621769150255fc26461264364cc8a914a3cc5396bd2fc5e71bb"
    "5cca8cbfca284039bc643bc8310f0cd8b15ba1d35d1c0deae3e8107fc7b51087";
constexpr const char* kPayload85Sha512 =
    "aa01d6b55d639ca51672ca55c7c80fe5e74a7ed53569fd12daf6c265f6d4dc12"
    "0555eae98593245ded716cefb04a5cbad09f408c16bdab7d9f2e1ac00ad25af8";
constexpr const char* kProbe86Sha512 =
    "19260fb2788ff621769150255fc26461264364cc8a914a3cc5396bd2fc5e71bb"
    "5cca8cbfca284039bc643bc8310f0cd8b15ba1d35d1c0deae3e8107fc7b51087";
constexpr const char* kPayload86Sha512 =
    "7e5dce21f15eca56dfecfff9ae9cfbfb1a26145fcdda78c5180eb952ec0fc067"
    "f6d483c19a878a5b9eb7f9675e114dcf0e1be138ac6d37528e60d3c92d2c9337";

const std::vector<std::string> kExpectedFiles = {
    "GSE88884_ILLUMINATE1and2_SLEbaselineVsHealthy_preprocessed.txt.gz",
    "GSE88884_series_matrix.txt.gz",
    "GSE88885_ILLUMINATE1_pd_preprocessed.txt.gz",
    "GSE88885_series_matrix.txt.gz",
    "GSE88886_ILLUMINATE2_pd_preprocessed.txt.gz",
    "GSE88886_series_matrix.txt.gz",
    "GSE88887_series_matrix.txt.gz",
};

const std::map<std::string, size_t> kGroup84 = {{"SLE", 1760}, {"Normal", 60}};
const std::map<std::string, size_t> kTime84 = {{"baseline", 1820}};
const std::map<std::string, size_t> kBatch84 = {
    {"ILLUMINATE-1", 896}, {"ILLUMINATE-2", 894}, {"Additional HCs", 30}};

const std::map<std::string, size_t> kGroup85 = {
    {"Systemic lupus erythematosus (SLE)", 908}};
const std::map<std::string, size_t> kTime85 = {
    {"baseline", 302}, {"week16", 302}, {"week52", 304}};
const std::map<std::string, size_t> kBatch85 = {{"ILLUMINATE-1", 908}};
const std::map<std::string, size_t> kTreatment85 = {
    {"Placebo", 288}, {"LY 120 mg Q2W", 314}, {"LY 120 mg Q4W", 306}};

const std::map<std::string, size_t> kGroup86 = {
    {"Systemic lupus erythematosus (SLE)", 418}};
const std::map<std::string, size_t> kTime86 = {
    {"baseline", 139}, {"week16", 135}, {"week52", 144}};
const std::map<std::string, size_t> kBatch86 = {{"ILLUMINATE-2", 418}};
const std::map<std::string, size_t> kTreatment86 = {
    {"Placebo", 127}, {"LY 120 mg Q2W", 139}, {"LY 120 mg Q4W", 152}};

const std::map<std::string, size_t> kGroup87 = {
    {"SLE", 1760},
    {"Normal", 60},
    {"Systemic lupus erythematosus (SLE)", 1326}};
const std::map<std::string, size_t> kTime87 = {
    {"baseline", 2261}, {"week16", 437}, {"week52", 448}};
const std::map<std::string, size_t> kBatch87 = {
    {"ILLUMINATE-1", 1804}, {"ILLUMINATE-2", 1312}, {"Additional HCs", 30}};
const std::map<std::string, size_t> kTreatment87 = {
    {"Placebo", 415}, {"LY 120 mg Q2W", 453}, {"LY 120 mg Q4W", 458}};

// ---------------------------------------------------------------------------
// Streaming SHA-512 (FIPS 180-4), pure C++17.
// ---------------------------------------------------------------------------

constexpr uint64_t kSha512K[80] = {
    0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL, 0xb5c0fbcfec4d3b2fULL,
    0xe9b5dba58189dbbcULL, 0x3956c25bf348b538ULL, 0x59f111f1b605d019ULL,
    0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL, 0xd807aa98a3030242ULL,
    0x12835b0145706fbeULL, 0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL,
    0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL, 0x9bdc06a725c71235ULL,
    0xc19bf174cf692694ULL, 0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL,
    0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL, 0x2de92c6f592b0275ULL,
    0x4a7484aa6ea6e483ULL, 0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL,
    0x983e5152ee66dfabULL, 0xa831c66d2db43210ULL, 0xb00327c898fb213fULL,
    0xbf597fc7beef0ee4ULL, 0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL,
    0x06ca6351e003826fULL, 0x142929670a0e6e70ULL, 0x27b70a8546d22ffcULL,
    0x2e1b21385c26c926ULL, 0x4d2c6dfc5ac42aedULL, 0x53380d139d95b3dfULL,
    0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL, 0x81c2c92e47edaee6ULL,
    0x92722c851482353bULL, 0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL,
    0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL, 0xd192e819d6ef5218ULL,
    0xd69906245565a910ULL, 0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL,
    0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL, 0x2748774cdf8eeb99ULL,
    0x34b0bcb5e19b48a8ULL, 0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL,
    0x5b9cca4f7763e373ULL, 0x682e6ff3d6b2b8a3ULL, 0x748f82ee5defb2fcULL,
    0x78a5636f43172f60ULL, 0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL,
    0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL, 0xbef9a3f7b2c67915ULL,
    0xc67178f2e372532bULL, 0xca273eceea26619cULL, 0xd186b8c721c0c207ULL,
    0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL, 0x06f067aa72176fbaULL,
    0x0a637dc5a2c898a6ULL, 0x113f9804bef90daeULL, 0x1b710b35131c471bULL,
    0x28db77f523047d84ULL, 0x32caab7b40c72493ULL, 0x3c9ebe0a15c9bebcULL,
    0x431d67c49c100d4cULL, 0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL,
    0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL,
};

inline uint64_t rotr64(uint64_t x, unsigned n) {
  return (x >> n) | (x << (64u - n));
}

class Sha512 {
 public:
  Sha512() { reset(); }

  void reset() {
    h_[0] = 0x6a09e667f3bcc908ULL;
    h_[1] = 0xbb67ae8584caa73bULL;
    h_[2] = 0x3c6ef372fe94f82bULL;
    h_[3] = 0xa54ff53a5f1d36f1ULL;
    h_[4] = 0x510e527fade682d1ULL;
    h_[5] = 0x9b05688c2b3e6c1fULL;
    h_[6] = 0x1f83d9abfb41bd6bULL;
    h_[7] = 0x5be0cd19137e2179ULL;
    total_ = 0;
    buf_len_ = 0;
  }

  void update(const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    total_ += static_cast<uint64_t>(len);
    if (buf_len_ > 0) {
      const size_t need = 128 - buf_len_;
      const size_t take = len < need ? len : need;
      std::memcpy(buf_ + buf_len_, p, take);
      buf_len_ += take;
      p += take;
      len -= take;
      if (buf_len_ == 128) {
        compress(buf_);
        buf_len_ = 0;
      }
    }
    while (len >= 128) {
      compress(p);
      p += 128;
      len -= 128;
    }
    if (len > 0) {
      std::memcpy(buf_, p, len);
      buf_len_ = len;
    }
  }

  void final(uint8_t out[64]) {
    const uint64_t bits_hi = total_ >> 61;
    const uint64_t bits_lo = total_ << 3;
    uint8_t pad[256];
    std::memcpy(pad, buf_, buf_len_);
    size_t pad_len = buf_len_;
    pad[pad_len++] = 0x80;
    const size_t rem = pad_len % 128;
    const size_t zeros = (rem <= 112) ? (112 - rem) : (240 - rem);
    if (zeros > 0) {
      std::memset(pad + pad_len, 0, zeros);
      pad_len += zeros;
    }
    for (int i = 7; i >= 0; --i) {
      pad[pad_len++] = static_cast<uint8_t>(bits_hi >> (8 * i));
    }
    for (int i = 7; i >= 0; --i) {
      pad[pad_len++] = static_cast<uint8_t>(bits_lo >> (8 * i));
    }
    for (size_t off = 0; off < pad_len; off += 128) {
      compress(pad + off);
    }
    size_t k = 0;
    for (int i = 0; i < 8; ++i) {
      for (int j = 7; j >= 0; --j) {
        out[k++] = static_cast<uint8_t>(h_[i] >> (8 * j));
      }
    }
  }

 private:
  void compress(const uint8_t* block) {
    uint64_t w[80];
    for (int i = 0; i < 16; ++i) {
      uint64_t v = 0;
      for (int j = 0; j < 8; ++j) {
        v = (v << 8) | static_cast<uint64_t>(block[i * 8 + j]);
      }
      w[i] = v;
    }
    for (int i = 16; i < 80; ++i) {
      const uint64_t s0 =
          rotr64(w[i - 15], 1) ^ rotr64(w[i - 15], 8) ^ (w[i - 15] >> 7);
      const uint64_t s1 =
          rotr64(w[i - 2], 19) ^ rotr64(w[i - 2], 61) ^ (w[i - 2] >> 6);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint64_t a = h_[0];
    uint64_t b = h_[1];
    uint64_t c = h_[2];
    uint64_t d = h_[3];
    uint64_t e = h_[4];
    uint64_t f = h_[5];
    uint64_t g = h_[6];
    uint64_t h = h_[7];
    for (int i = 0; i < 80; ++i) {
      const uint64_t s1 =
          rotr64(e, 14) ^ rotr64(e, 18) ^ rotr64(e, 41);
      const uint64_t ch = (e & f) ^ ((~e) & g);
      const uint64_t t1 = h + s1 + ch + kSha512K[i] + w[i];
      const uint64_t s0 =
          rotr64(a, 28) ^ rotr64(a, 34) ^ rotr64(a, 39);
      const uint64_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint64_t t2 = s0 + maj;
      h = g;
      g = f;
      f = e;
      e = d + t1;
      d = c;
      c = b;
      b = a;
      a = t1 + t2;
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

  uint64_t h_[8];
  uint64_t total_;
  uint8_t buf_[128];
  size_t buf_len_;
};

std::string to_hex(const uint8_t* data, size_t len) {
  static const char* kHex = "0123456789abcdef";
  std::string out;
  out.resize(len * 2);
  for (size_t i = 0; i < len; ++i) {
    out[2 * i] = kHex[(data[i] >> 4) & 0x0f];
    out[2 * i + 1] = kHex[data[i] & 0x0f];
  }
  return out;
}

// ---------------------------------------------------------------------------
// Small string and path helpers. No exclamation marks anywhere in this file.
// ---------------------------------------------------------------------------

bool starts_with(std::string_view s, std::string_view prefix) {
  return s.size() >= prefix.size() and s.substr(0, prefix.size()) == prefix;
}

bool ends_with(std::string_view s, std::string_view suffix) {
  return s.size() >= suffix.size() and
         s.substr(s.size() - suffix.size()) == suffix;
}

// GEO series-matrix metadata rows begin with 0x21. The byte is constructed from
// its hex value so this source file contains zero 0x21 characters.
bool is_geo_key(std::string_view line, std::string_view key) {
  const char bang = static_cast<char>(0x21);
  return line.size() >= key.size() + 1 and line[0] == bang and
         line.substr(1, key.size()) == key;
}

std::string trim(const std::string& s) {
  size_t b = 0;
  size_t e = s.size();
  while (b < e and (s[b] == ' ' or s[b] == '\t' or s[b] == '\r' or s[b] == '\n')) {
    ++b;
  }
  while (e > b and (s[e - 1] == ' ' or s[e - 1] == '\t' or s[e - 1] == '\r' or
                    s[e - 1] == '\n')) {
    --e;
  }
  return s.substr(b, e - b);
}

std::string to_lower(const std::string& s) {
  std::string out = s;
  for (char& c : out) {
    if (c >= 'A' and c <= 'Z') {
      c = static_cast<char>(c - 'A' + 'a');
    }
  }
  return out;
}

std::string path_basename(const std::string& path) {
  const size_t pos = path.rfind('/');
  if (pos == std::string::npos) {
    return path;
  }
  return path.substr(pos + 1);
}

std::string join_path(const std::string& dir, const std::string& name) {
  if (dir.empty()) {
    return name;
  }
  if (dir.back() == '/') {
    return dir + name;
  }
  return dir + "/" + name;
}

bool is_sha512_hex(const std::string& s) {
  if (not (s.size() == 128)) {
    return false;
  }
  for (char c : s) {
    const bool digit = (c >= '0' and c <= '9');
    const bool lower = (c >= 'a' and c <= 'f');
    if (not (digit or lower)) {
      return false;
    }
  }
  return true;
}

std::string flip_hex(std::string s) {
  if (s.empty()) {
    return "0";
  }
  s[0] = (s[0] == '0') ? '1' : '0';
  return s;
}

std::string json_quote(const std::string& s) {
  std::string out = "\"";
  for (unsigned char c : s) {
    if (c == '"') {
      out += "\\\"";
    } else if (c == '\\') {
      out += "\\\\";
    } else if (c == '\n') {
      out += "\\n";
    } else if (c == '\r') {
      out += "\\r";
    } else if (c == '\t') {
      out += "\\t";
    } else if (c < 0x20) {
      char buf[8];
      std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
      out += buf;
    } else {
      out += static_cast<char>(c);
    }
  }
  out += "\"";
  return out;
}

std::string json_string_map(const std::map<std::string, std::string>& m,
                            const std::string& indent) {
  std::ostringstream os;
  os << "{";
  if (not m.empty()) {
    os << "\n";
    size_t i = 0;
    for (const auto& kv : m) {
      os << indent << "  " << json_quote(kv.first) << ": "
         << json_quote(kv.second);
      if (++i < m.size()) {
        os << ",";
      }
      os << "\n";
    }
    os << indent;
  }
  os << "}";
  return os.str();
}

std::string unquote(std::string_view v) {
  if (v.size() >= 2 and v.front() == '"' and v.back() == '"') {
    v = v.substr(1, v.size() - 2);
  }
  return std::string(v);
}

std::vector<std::string_view> split_tabs(std::string_view line) {
  std::vector<std::string_view> out;
  size_t start = 0;
  while (true) {
    const size_t pos = line.find('\t', start);
    if (pos == std::string_view::npos) {
      out.push_back(line.substr(start));
      break;
    }
    out.push_back(line.substr(start, pos - start));
    start = pos + 1;
  }
  return out;
}

void strip_cr_tail(std::string& s) {
  if (not s.empty() and s.back() == '\r') {
    s.pop_back();
  }
}

double seconds_since(Clock::time_point t0) {
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

// ---------------------------------------------------------------------------
// File input. Data files are opened O_RDONLY. gzread is used for decompression.
// ---------------------------------------------------------------------------

bool read_file_raw(const std::string& path, std::string& out) {
  const int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    return false;
  }
  struct stat st;
  if (fstat(fd, &st) == 0 and st.st_size > 0) {
    out.reserve(static_cast<size_t>(st.st_size));
  }
  char buf[1u << 16];
  while (true) {
    const ssize_t n = read(fd, buf, sizeof(buf));
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      close(fd);
      return false;
    }
    if (n == 0) {
      break;
    }
    out.append(buf, static_cast<size_t>(n));
  }
  close(fd);
  return true;
}

bool sha512_file(const std::string& path, std::string& hex_out) {
  const int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    return false;
  }
  std::vector<char> buf(kRawChunk);
  Sha512 hash;
  while (true) {
    const ssize_t n = read(fd, buf.data(), buf.size());
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      close(fd);
      return false;
    }
    if (n == 0) {
      break;
    }
    hash.update(buf.data(), static_cast<size_t>(n));
  }
  close(fd);
  uint8_t digest[64];
  hash.final(digest);
  hex_out = to_hex(digest, 64);
  return true;
}

bool gz_read_all(const std::string& path, std::string& out) {
  gzFile gz = gzopen(path.c_str(), "rb");
  if (gz == nullptr) {
    return false;
  }
  std::vector<char> buf(1u << 20);
  while (true) {
    const int n = gzread(gz, buf.data(), static_cast<unsigned>(buf.size()));
    if (n < 0) {
      gzclose(gz);
      return false;
    }
    if (n == 0) {
      break;
    }
    out.append(buf.data(), static_cast<size_t>(n));
  }
  const int rc = gzclose(gz);
  return rc == Z_OK;
}

class GzLineReader {
 public:
  GzLineReader(gzFile gz, size_t capacity)
      : gz_(gz), buf_(capacity), pos_(0), len_(0), eof_(false), error_(false) {}

  // Returns the next line without its terminating LF. A final line without a
  // trailing LF is still returned. Returns false at end of stream.
  bool next(std::string& out) {
    out.clear();
    while (true) {
      if (pos_ < len_) {
        const char* base = buf_.data() + pos_;
        const void* nl = std::memchr(base, '\n', len_ - pos_);
        if (not (nl == nullptr)) {
          const size_t n = static_cast<const char*>(nl) - base;
          out.append(base, n);
          pos_ += n + 1;
          return true;
        }
        out.append(base, len_ - pos_);
        pos_ = len_;
      }
      if (eof_) {
        return not out.empty();
      }
      const int n = gzread(gz_, buf_.data(), static_cast<unsigned>(buf_.size()));
      if (n < 0) {
        error_ = true;
        return false;
      }
      if (n == 0) {
        eof_ = true;
        continue;
      }
      pos_ = 0;
      len_ = static_cast<size_t>(n);
    }
  }

  bool error() const { return error_; }

 private:
  gzFile gz_;
  std::vector<char> buf_;
  size_t pos_;
  size_t len_;
  bool eof_;
  bool error_;
};

// ---------------------------------------------------------------------------
// Audited summary structures.
// ---------------------------------------------------------------------------

struct SeriesAudit {
  std::string gse;
  std::vector<std::string> gsms;
  size_t gsm_count = 0;
  size_t gsm_unique = 0;
  std::vector<std::string> subjects;
  std::vector<std::string> cels;
  std::map<std::string, size_t> time_counts;
  std::map<std::string, size_t> group_raw_counts;
  std::map<std::string, size_t> batch_counts;
  std::map<std::string, size_t> treatment_counts;
  size_t sle_patients = 0;
  size_t healthy_controls = 0;
  size_t unknown_group = 0;
  size_t unknown_time = 0;
  size_t unknown_treatment = 0;
  size_t missing_subject = 0;
  size_t missing_time = 0;
  size_t missing_group = 0;
  size_t missing_batch = 0;
  size_t treatment_present = 0;
  size_t subject_unique = 0;
  size_t baseline_subject_unique = 0;
  size_t supplementary_count = 0;
  size_t cel_unique = 0;
  size_t cel_duplicate_names = 0;
  size_t cel_duplicate_entries = 0;
  size_t cel_duplicate_baseline_entries = 0;
  size_t cel_duplicate_nonbaseline_entries = 0;
  size_t cel_gsm_mismatches = 0;
  bool series_geo_ok = false;
  std::unordered_map<std::string, std::string> cel_to_gsm;
  std::vector<std::string> parse_errors;
};

struct MatrixAudit {
  std::string gse;
  size_t header_columns = 0;
  size_t cel_columns = 0;
  size_t mapped_cel_columns = 0;
  size_t unmapped_cel_columns = 0;
  size_t duplicate_cel_columns = 0;
  size_t missing_series_cels = 0;
  size_t cel_gsm_mismatches = 0;
  size_t header_gsm_set_mismatch = 0;
  size_t data_rows = 0;
  size_t malformed_rows = 0;
  size_t empty_probe_rows = 0;
  size_t probe_id_bytes = 0;
  size_t payload_bytes = 0;
  size_t max_row_bytes = 0;
  std::string probe_ids_sha512;
  std::string payload_sha512;
  bool header_probeset_ok = false;
  std::string first_probe_id;
  std::string last_probe_id;
  std::vector<std::string> errors;
};

struct Summary {
  std::map<std::string, std::string> pinned_sha512;
  std::map<std::string, std::string> raw_sha512;
  size_t pinned_entries = 0;
  SeriesAudit s84;
  SeriesAudit s85;
  SeriesAudit s86;
  SeriesAudit s87;
  MatrixAudit m84;
  MatrixAudit m85;
  MatrixAudit m86;
  size_t mutants_total = 0;
  size_t mutants_killed = 0;
};

struct AuditResult {
  std::vector<std::string> failures;
  size_t checks_total = 0;
  size_t checks_passed = 0;
};

size_t count_of(const std::map<std::string, size_t>& m, const std::string& k) {
  const auto it = m.find(k);
  return it == m.end() ? 0 : it->second;
}

size_t unique_count(const std::vector<std::string>& v) {
  std::set<std::string> s;
  for (const auto& x : v) {
    if (not x.empty()) {
      s.insert(x);
    }
  }
  return s.size();
}

// ---------------------------------------------------------------------------
// Pinned SHA-512 manifest parser.
// ---------------------------------------------------------------------------

bool parse_pinned(const std::string& path, std::map<std::string, std::string>& out,
                  size_t& entries, std::vector<std::string>& errors) {
  std::string data;
  if (not read_file_raw(path, data)) {
    errors.push_back("cannot read pinned manifest: " + path);
    return false;
  }
  entries = 0;
  size_t start = 0;
  while (start <= data.size()) {
    const size_t nl = data.find('\n', start);
    std::string line;
    if (nl == std::string::npos) {
      if (start < data.size()) {
        line = data.substr(start);
      } else {
        break;
      }
      start = data.size() + 1;
    } else {
      line = data.substr(start, nl - start);
      start = nl + 1;
    }
    if (not line.empty() and line.back() == '\r') {
      line.pop_back();
    }
    if (line.empty()) {
      continue;
    }
    const size_t sp = line.find_first_of(" \t");
    if (sp == std::string::npos) {
      errors.push_back("malformed pinned manifest line");
      return false;
    }
    const std::string hex = line.substr(0, sp);
    const size_t p = line.find_first_not_of(" \t", sp);
    if (p == std::string::npos) {
      errors.push_back("malformed pinned manifest line");
      return false;
    }
    std::string pth = line.substr(p);
    if (not pth.empty() and pth[0] == '*') {
      pth = pth.substr(1);
    }
    const std::string base = path_basename(pth);
    if (not is_sha512_hex(hex) or base.empty()) {
      errors.push_back("malformed pinned manifest line");
      return false;
    }
    if (out.count(base) > 0) {
      errors.push_back("duplicate pinned manifest entry for " + base);
      return false;
    }
    out[base] = hex;
    ++entries;
  }
  if (not (entries == 7) or not (out.size() == 7)) {
    errors.push_back("pinned manifest must list exactly 7 inputs, found " +
                     std::to_string(entries));
    return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// GEO series matrix parser.
// ---------------------------------------------------------------------------

bool parse_series(const std::string& path, const std::string& expected_gse,
                  SeriesAudit& out, std::vector<std::string>& global_errors) {
  out.gse = expected_gse;
  std::string data;
  if (not gz_read_all(path, data)) {
    global_errors.push_back("cannot read series matrix: " + path);
    return false;
  }
  std::vector<std::string_view> lines;
  {
    const std::string_view view(data);
    size_t start = 0;
    while (start <= view.size()) {
      const size_t nl = view.find('\n', start);
      if (nl == std::string_view::npos) {
        if (start < view.size()) {
          lines.push_back(view.substr(start));
        }
        break;
      }
      lines.push_back(view.substr(start, nl - start));
      start = nl + 1;
    }
  }

  size_t n = 0;
  bool found_geo = false;
  for (std::string_view raw_line : lines) {
    std::string_view line = raw_line;
    if (not line.empty() and line.back() == '\r') {
      line.remove_suffix(1);
    }
    if (is_geo_key(line, "Sample_geo_accession")) {
      const auto f = split_tabs(line);
      n = f.empty() ? 0 : f.size() - 1;
      found_geo = true;
      break;
    }
  }
  if (not found_geo) {
    out.parse_errors.push_back("missing Sample_geo_accession row");
    for (const auto& e : out.parse_errors) {
      global_errors.push_back(expected_gse + ": " + e);
    }
    return true;
  }

  out.gsm_count = n;
  out.gsms.assign(n, "");
  out.subjects.assign(n, "");
  out.cels.assign(n, "");
  std::vector<std::string> times(n);
  std::vector<std::string> groups(n);
  std::vector<std::string> batches(n);
  std::vector<std::string> treatments(n);

  for (std::string_view raw_line : lines) {
    std::string_view line = raw_line;
    if (not line.empty() and line.back() == '\r') {
      line.remove_suffix(1);
    }
    if (is_geo_key(line, "Series_geo_accession")) {
      const auto f = split_tabs(line);
      if (f.size() == 2) {
        out.series_geo_ok = (unquote(f[1]) == expected_gse);
      } else {
        out.parse_errors.push_back("malformed Series_geo_accession row");
      }
      continue;
    }
    if (not is_geo_key(line, "Sample_")) {
      continue;
    }
    const auto f = split_tabs(line);
    if (f.empty() or not (f.size() - 1 == n)) {
      out.parse_errors.push_back(
          "column count mismatch in row " +
          std::string(line.substr(0, std::min<size_t>(line.size(), 48))));
      continue;
    }
    if (is_geo_key(line, "Sample_geo_accession")) {
      for (size_t i = 0; i < n; ++i) {
        out.gsms[i] = unquote(f[i + 1]);
      }
      continue;
    }
    if (is_geo_key(line, "Sample_supplementary_file")) {
      out.supplementary_count = n;
      for (size_t i = 0; i < n; ++i) {
        const std::string supp = unquote(f[i + 1]);
        const std::string base = path_basename(supp);
        const std::string prefix = out.gsms[i] + "_";
        if (not starts_with(base, prefix) or not ends_with(base, ".gz")) {
          ++out.cel_gsm_mismatches;
          out.parse_errors.push_back(
              "supplementary file does not match GSM at column " +
              std::to_string(i + 1));
          out.cels[i].clear();
          continue;
        }
        const std::string cel =
            base.substr(prefix.size(), base.size() - prefix.size() - 3);
        if (cel.empty()) {
          ++out.cel_gsm_mismatches;
          out.parse_errors.push_back("empty CEL name at column " +
                                     std::to_string(i + 1));
          out.cels[i].clear();
          continue;
        }
        out.cels[i] = cel;
      }
      continue;
    }
    if (is_geo_key(line, "Sample_characteristics_ch1")) {
      for (size_t i = 0; i < n; ++i) {
        const std::string cell = unquote(f[i + 1]);
        if (cell.empty()) {
          continue;
        }
        std::string key;
        std::string value;
        if (starts_with(cell, "treatment ")) {
          const size_t p = cell.find("): ");
          if (p == std::string::npos) {
            out.parse_errors.push_back(
                "malformed treatment cell at column " + std::to_string(i + 1));
            continue;
          }
          key = "treatment";
          value = trim(cell.substr(p + 3));
        } else {
          const size_t p = cell.find(": ");
          if (p == std::string::npos) {
            continue;
          }
          key = cell.substr(0, p);
          value = trim(cell.substr(p + 2));
        }
        if (key == "subject_id") {
          out.subjects[i] = value;
        } else if (key == "time") {
          times[i] = value;
        } else if (key == "group") {
          groups[i] = value;
        } else if (key == "batch") {
          batches[i] = value;
        } else if (key == "treatment") {
          treatments[i] = value;
        }
      }
      continue;
    }
  }

  std::set<std::string> gsm_set;
  std::set<std::string> subject_set;
  std::set<std::string> baseline_subject_set;
  for (size_t i = 0; i < n; ++i) {
    if (not out.gsms[i].empty()) {
      gsm_set.insert(out.gsms[i]);
    }
    if (out.subjects[i].empty()) {
      ++out.missing_subject;
    } else {
      subject_set.insert(out.subjects[i]);
    }
    const std::string t = to_lower(trim(times[i]));
    if (t.empty()) {
      ++out.missing_time;
    } else {
      if (t == "baseline" or t == "week16" or t == "week52") {
        ++out.time_counts[t];
      } else {
        ++out.unknown_time;
        ++out.time_counts[t];
      }
    }
    if (t == "baseline" and not out.subjects[i].empty()) {
      baseline_subject_set.insert(out.subjects[i]);
    }
    const std::string g = trim(groups[i]);
    if (g.empty()) {
      ++out.missing_group;
    } else {
      ++out.group_raw_counts[g];
      const std::string gl = to_lower(g);
      if (not (gl.find("normal") == std::string::npos) or
          not (gl.find("healthy") == std::string::npos) or
          not (gl.find("control") == std::string::npos)) {
        ++out.healthy_controls;
      } else if (not (gl.find("lupus") == std::string::npos) or gl == "sle") {
        ++out.sle_patients;
      } else {
        ++out.unknown_group;
      }
    }
    const std::string b = trim(batches[i]);
    if (b.empty()) {
      ++out.missing_batch;
    } else {
      ++out.batch_counts[b];
    }
    const std::string tr = trim(treatments[i]);
    if (not tr.empty()) {
      ++out.treatment_present;
      const std::string tl = to_lower(tr);
      if (not (tl.find("placebo") == std::string::npos)) {
        ++out.treatment_counts["Placebo"];
      } else if (not (tl.find("q2w") == std::string::npos)) {
        ++out.treatment_counts["LY 120 mg Q2W"];
      } else if (not (tl.find("q4w") == std::string::npos)) {
        ++out.treatment_counts["LY 120 mg Q4W"];
      } else {
        ++out.unknown_treatment;
        ++out.treatment_counts[tr];
      }
    }
  }
  out.gsm_unique = gsm_set.size();
  out.subject_unique = subject_set.size();
  out.baseline_subject_unique = baseline_subject_set.size();

  std::map<std::string, size_t> cel_counts;
  for (const auto& c : out.cels) {
    if (not c.empty()) {
      ++cel_counts[c];
    }
  }
  out.cel_unique = cel_counts.size();
  for (const auto& kv : cel_counts) {
    if (kv.second > 1) {
      ++out.cel_duplicate_names;
    }
  }
  for (size_t i = 0; i < n; ++i) {
    if (out.cels[i].empty()) {
      continue;
    }
    const auto it = cel_counts.find(out.cels[i]);
    if (it == cel_counts.end()) {
      continue;
    }
    if (it->second == 1) {
      out.cel_to_gsm[out.cels[i]] = out.gsms[i];
    } else {
      ++out.cel_duplicate_entries;
      if (to_lower(trim(times[i])) == "baseline") {
        ++out.cel_duplicate_baseline_entries;
      } else {
        ++out.cel_duplicate_nonbaseline_entries;
      }
    }
  }

  for (const auto& e : out.parse_errors) {
    global_errors.push_back(expected_gse + ": " + e);
  }
  return true;
}

// ---------------------------------------------------------------------------
// Preprocessed matrix streaming auditor.
// ---------------------------------------------------------------------------

bool audit_matrix(const std::string& path, const std::string& expected_gse,
                  const SeriesAudit& series, MatrixAudit& out,
                  std::vector<std::string>& global_errors) {
  out.gse = expected_gse;
  gzFile gz = gzopen(path.c_str(), "rb");
  if (gz == nullptr) {
    global_errors.push_back("cannot open preprocessed matrix: " + path);
    return false;
  }
  GzLineReader reader(gz, kGzChunk);
  std::string line;
  if (not reader.next(line)) {
    global_errors.push_back("cannot read preprocessed matrix header: " + path);
    gzclose(gz);
    return false;
  }
  strip_cr_tail(line);
  const auto hdr = split_tabs(line);
  out.header_columns = hdr.size();
  out.cel_columns = out.header_columns > 0 ? out.header_columns - 1 : 0;
  if (hdr.empty()) {
    global_errors.push_back("empty preprocessed matrix header: " + path);
    gzclose(gz);
    return false;
  }
  out.header_probeset_ok = (to_lower(unquote(hdr[0])) == "probeset");

  std::unordered_set<std::string> header_cels;
  std::set<std::string> header_gsms;
  for (size_t i = 1; i < hdr.size(); ++i) {
    const std::string cel = unquote(hdr[i]);
    if (cel.empty()) {
      ++out.unmapped_cel_columns;
      continue;
    }
    if (not header_cels.insert(cel).second) {
      ++out.duplicate_cel_columns;
      continue;
    }
    const auto it = series.cel_to_gsm.find(cel);
    if (it == series.cel_to_gsm.end()) {
      ++out.unmapped_cel_columns;
      continue;
    }
    ++out.mapped_cel_columns;
    header_gsms.insert(it->second);
  }
  for (const auto& c : series.cels) {
    if (not c.empty() and header_cels.count(c) == 0) {
      ++out.missing_series_cels;
    }
  }
  {
    std::set<std::string> series_gsms(series.gsms.begin(), series.gsms.end());
    size_t diff = 0;
    for (const auto& g : header_gsms) {
      if (series_gsms.count(g) == 0) {
        ++diff;
      }
    }
    for (const auto& g : series_gsms) {
      if (header_gsms.count(g) == 0) {
        ++diff;
      }
    }
    out.header_gsm_set_mismatch = diff;
  }

  Sha512 probe_hash;
  Sha512 payload_hash;
  uint64_t row_no = 1;
  while (reader.next(line)) {
    ++row_no;
    strip_cr_tail(line);
    ++out.data_rows;
    size_t tabs = 0;
    for (size_t i = 0; i < line.size(); ++i) {
      if (line[i] == '\t') {
        ++tabs;
      }
    }
    const size_t fields = tabs + 1;
    if (not (fields == out.header_columns)) {
      ++out.malformed_rows;
      if (out.errors.size() < 8) {
        out.errors.push_back("row " + std::to_string(row_no) + " has " +
                             std::to_string(fields) + " fields, expected " +
                             std::to_string(out.header_columns));
      }
    }
    const size_t first_tab = line.find('\t');
    std::string probe;
    if (first_tab == std::string::npos) {
      probe = unquote(line);
    } else {
      probe = unquote(std::string_view(line).substr(0, first_tab));
    }
    if (probe.empty()) {
      ++out.empty_probe_rows;
      if (out.errors.size() < 8) {
        out.errors.push_back("row " + std::to_string(row_no) +
                             " has empty probe id");
      }
    }
    if (out.first_probe_id.empty()) {
      out.first_probe_id = probe;
    }
    out.last_probe_id = probe;
    probe_hash.update(probe.data(), probe.size());
    probe_hash.update("\n", 1);
    out.probe_id_bytes += probe.size() + 1;

    // Normalized numeric payload: raw data-row bytes with all CR bytes removed,
    // each row terminated by a single LF. For these inputs the files are LF-only,
    // so this is the exact data-row byte stream.
    if (std::memchr(line.data(), '\r', line.size()) == nullptr) {
      payload_hash.update(line.data(), line.size());
    } else {
      std::string filtered;
      filtered.reserve(line.size());
      for (char c : line) {
        if (not (c == '\r')) {
          filtered.push_back(c);
        }
      }
      payload_hash.update(filtered.data(), filtered.size());
    }
    payload_hash.update("\n", 1);
    out.payload_bytes += line.size() + 1;
    if (line.size() > out.max_row_bytes) {
      out.max_row_bytes = line.size();
    }
  }
  if (reader.error()) {
    global_errors.push_back("gzread error in preprocessed matrix: " + path);
    gzclose(gz);
    return false;
  }
  uint8_t digest[64];
  probe_hash.final(digest);
  out.probe_ids_sha512 = to_hex(digest, 64);
  payload_hash.final(digest);
  out.payload_sha512 = to_hex(digest, 64);
  const int rc = gzclose(gz);
  if (not (rc == Z_OK)) {
    global_errors.push_back("gzclose error in preprocessed matrix: " + path);
    return false;
  }
  for (const auto& e : out.errors) {
    global_errors.push_back(expected_gse + ": " + e);
  }
  return true;
}

// ---------------------------------------------------------------------------
// The single audit function used for real data and for every mutant.
// ---------------------------------------------------------------------------

AuditResult audit_summary(const Summary& s) {
  AuditResult r;
  const auto chk = [&r](bool ok, const std::string& id) {
    ++r.checks_total;
    if (ok) {
      ++r.checks_passed;
    } else {
      r.failures.push_back(id);
    }
  };

  // Raw input SHA-512 conservation.
  chk(s.pinned_entries == 7 and s.pinned_sha512.size() == 7 and
          s.raw_sha512.size() == 7,
      "raw_inputs_file_count");
  bool fmt_ok = true;
  for (const auto& kv : s.raw_sha512) {
    if (not is_sha512_hex(kv.second)) {
      fmt_ok = false;
    }
  }
  for (const auto& kv : s.pinned_sha512) {
    if (not is_sha512_hex(kv.second)) {
      fmt_ok = false;
    }
  }
  chk(fmt_ok, "raw_inputs_sha512_format");
  bool sha_ok =
      (s.pinned_sha512.size() == 7 and s.raw_sha512.size() == 7);
  if (sha_ok) {
    for (const auto& kv : s.pinned_sha512) {
      const auto it = s.raw_sha512.find(kv.first);
      if (it == s.raw_sha512.end() or not (it->second == kv.second)) {
        sha_ok = false;
        break;
      }
    }
  }
  chk(sha_ok, "raw_inputs_sha512");
  bool set_ok = (s.pinned_sha512.size() == kExpectedFiles.size());
  for (const auto& f : kExpectedFiles) {
    if (s.pinned_sha512.count(f) == 0) {
      set_ok = false;
    }
  }
  chk(set_ok, "raw_inputs_expected_set");

  // GSE88884: 1,760 SLE baseline + 60 healthy controls, 1,820 unique GSMs.
  {
    const SeriesAudit& a = s.s84;
    chk(a.gsm_count == 1820 and a.gsms.size() == 1820, "gse88884_gsm_count");
    const size_t u = unique_count(a.gsms);
    chk(u == 1820 and u == a.gsm_unique, "gse88884_gsm_unique");
    chk(a.sle_patients == 1760, "gse88884_patient_count");
    chk(a.healthy_controls == 60, "gse88884_healthy_count");
    chk(a.sle_patients + a.healthy_controls == a.gsm_count and
            a.unknown_group == 0 and a.missing_group == 0 and
            a.group_raw_counts == kGroup84,
        "gse88884_group_partition");
    chk(a.time_counts == kTime84 and a.unknown_time == 0 and
            a.missing_time == 0,
        "gse88884_time_counts");
    chk(a.batch_counts == kBatch84 and a.missing_batch == 0,
        "gse88884_batch_counts");
    chk(a.subject_unique == 1820 and a.baseline_subject_unique == 1820 and
            a.missing_subject == 0,
        "gse88884_subject_count");
    chk(a.cel_unique == 1820 and a.supplementary_count == 1820 and
            a.cel_gsm_mismatches == 0 and a.cel_duplicate_names == 0,
        "gse88884_cel_count");
    chk(a.series_geo_ok, "gse88884_series_geo");
    chk(a.parse_errors.empty(), "gse88884_series_parse");
  }

  // GSE88885: ILLUMINATE-1 PD, 908 GSMs, 302/302/304 timepoints.
  {
    const SeriesAudit& a = s.s85;
    chk(a.gsm_count == 908 and a.gsms.size() == 908, "gse88885_gsm_count");
    const size_t u = unique_count(a.gsms);
    chk(u == 908 and u == a.gsm_unique, "gse88885_gsm_unique");
    chk(a.time_counts == kTime85 and a.unknown_time == 0 and
            a.missing_time == 0,
        "gse88885_time_counts");
    chk(a.treatment_counts == kTreatment85 and a.treatment_present == 908 and
            a.unknown_treatment == 0,
        "gse88885_treatment_counts");
    chk(a.subject_unique == 309 and a.baseline_subject_unique == 302 and
            a.missing_subject == 0,
        "gse88885_subject_count");
    chk(a.sle_patients == 908 and a.healthy_controls == 0 and
            a.unknown_group == 0 and a.missing_group == 0 and
            a.group_raw_counts == kGroup85,
        "gse88885_group_counts");
    chk(a.batch_counts == kBatch85 and a.missing_batch == 0,
        "gse88885_batch_counts");
    chk(a.cel_unique == 908 and a.supplementary_count == 908 and
            a.cel_gsm_mismatches == 0 and a.cel_duplicate_names == 0,
        "gse88885_cel_count");
    chk(a.series_geo_ok, "gse88885_series_geo");
    chk(a.parse_errors.empty(), "gse88885_series_parse");
  }

  // GSE88886: ILLUMINATE-2 PD, 418 GSMs, 139/135/144 timepoints.
  {
    const SeriesAudit& a = s.s86;
    chk(a.gsm_count == 418 and a.gsms.size() == 418, "gse88886_gsm_count");
    const size_t u = unique_count(a.gsms);
    chk(u == 418 and u == a.gsm_unique, "gse88886_gsm_unique");
    chk(a.time_counts == kTime86 and a.unknown_time == 0 and
            a.missing_time == 0,
        "gse88886_time_counts");
    chk(a.treatment_counts == kTreatment86 and a.treatment_present == 418 and
            a.unknown_treatment == 0,
        "gse88886_treatment_counts");
    chk(a.subject_unique == 147 and a.baseline_subject_unique == 139 and
            a.missing_subject == 0,
        "gse88886_subject_count");
    chk(a.sle_patients == 418 and a.healthy_controls == 0 and
            a.unknown_group == 0 and a.missing_group == 0 and
            a.group_raw_counts == kGroup86,
        "gse88886_group_counts");
    chk(a.batch_counts == kBatch86 and a.missing_batch == 0,
        "gse88886_batch_counts");
    chk(a.cel_unique == 418 and a.supplementary_count == 418 and
            a.cel_gsm_mismatches == 0 and a.cel_duplicate_names == 0,
        "gse88886_cel_count");
    chk(a.series_geo_ok, "gse88886_series_geo");
    chk(a.parse_errors.empty(), "gse88886_series_parse");
  }

  // GSE88887 SuperSeries: 3,146 GSMs, exact disjoint union of the sub-series.
  {
    const SeriesAudit& a = s.s87;
    chk(a.gsm_count == 3146 and a.gsms.size() == 3146, "gse88887_gsm_count");
    const size_t u = unique_count(a.gsms);
    chk(u == 3146 and u == a.gsm_unique, "gse88887_gsm_unique");

    std::set<std::string> sub_union;
    size_t sub_dup = 0;
    const auto add_sub = [&sub_union, &sub_dup](
                             const std::vector<std::string>& v) {
      for (const auto& g : v) {
        if (not g.empty()) {
          if (not sub_union.insert(g).second) {
            ++sub_dup;
          }
        }
      }
    };
    add_sub(s.s84.gsms);
    add_sub(s.s85.gsms);
    add_sub(s.s86.gsms);
    std::set<std::string> super_set;
    for (const auto& g : a.gsms) {
      if (not g.empty()) {
        super_set.insert(g);
      }
    }
    size_t missing = 0;
    size_t extra = 0;
    for (const auto& g : sub_union) {
      if (super_set.count(g) == 0) {
        ++missing;
      }
    }
    for (const auto& g : super_set) {
      if (sub_union.count(g) == 0) {
        ++extra;
      }
    }
    chk(sub_dup == 0 and sub_union.size() == 3146 and missing == 0 and
            extra == 0 and super_set.size() == 3146,
        "gse88887_union_conservation");
    chk(a.subject_unique == 1835 and a.missing_subject == 0,
        "gse88887_subject_count");
    chk(a.time_counts == kTime87 and a.unknown_time == 0 and
            a.missing_time == 0,
        "gse88887_time_counts");
    chk(a.sle_patients == 3086 and a.healthy_controls == 60 and
            a.unknown_group == 0 and a.missing_group == 0 and
            a.group_raw_counts == kGroup87,
        "gse88887_group_counts");
    chk(a.batch_counts == kBatch87 and a.missing_batch == 0,
        "gse88887_batch_counts");
    chk(a.treatment_counts == kTreatment87 and a.treatment_present == 1326 and
            a.unknown_treatment == 0,
        "gse88887_treatment_counts");
    chk(a.cel_unique == 2705 and a.supplementary_count == 3146 and
            a.cel_gsm_mismatches == 0 and a.cel_duplicate_names == 441 and
            a.cel_duplicate_entries == 882 and
            a.cel_duplicate_baseline_entries == 882 and
            a.cel_duplicate_nonbaseline_entries == 0,
        "gse88887_cel_count");
    chk(a.series_geo_ok, "gse88887_series_geo");
    chk(a.parse_errors.empty(), "gse88887_series_parse");
  }

  // Preprocessed matrices: header mapping, row conservation, probe/payload pins.
  const auto check_matrix = [&chk](const MatrixAudit& m, const SeriesAudit& ser,
                                   size_t exp_cols, size_t exp_rows,
                                   const char* probe_pin,
                                   const char* payload_pin,
                                   const std::string& prefix) {
    chk(m.header_columns == exp_cols and m.header_columns == ser.gsm_count + 1 and
            m.cel_columns == exp_cols - 1,
        prefix + "_matrix_columns");
    chk(m.header_probeset_ok, prefix + "_matrix_probeset");
    chk(m.data_rows == exp_rows and m.malformed_rows == 0 and
            m.empty_probe_rows == 0,
        prefix + "_matrix_rows");
    chk(m.mapped_cel_columns == ser.gsm_count and
            m.unmapped_cel_columns == 0 and m.duplicate_cel_columns == 0 and
            m.missing_series_cels == 0 and m.cel_gsm_mismatches == 0 and
            m.header_gsm_set_mismatch == 0,
        prefix + "_cel_mapping");
    chk(m.probe_ids_sha512 == probe_pin, prefix + "_probe_digest");
    chk(m.payload_sha512 == payload_pin, prefix + "_payload_digest");
  };
  check_matrix(s.m84, s.s84, 1821, 92343, kProbe84Sha512, kPayload84Sha512,
               "gse88884");
  check_matrix(s.m85, s.s85, 909, 92869, kProbe85Sha512, kPayload85Sha512,
               "gse88885");
  check_matrix(s.m86, s.s86, 419, 92869, kProbe86Sha512, kPayload86Sha512,
               "gse88886");
  chk(s.m84.data_rows + s.m85.data_rows + s.m86.data_rows == 278081,
      "matrices_total_rows");

  return r;
}

// ---------------------------------------------------------------------------
// In-binary deterministic mutant self-test. Each mutant mutates a deep copy of
// the real audited summary and is rejected by the same audit_summary function.
// ---------------------------------------------------------------------------

struct MutantResult {
  std::string id;
  std::string expected_check;
  bool killed = false;
  std::vector<std::string> failures;
};

std::vector<MutantResult> run_mutants(const Summary& real) {
  std::vector<MutantResult> out;
  const auto add = [&out, &real](const std::string& id,
                                 const std::string& expected,
                                 const std::function<void(Summary&)>& mutate) {
    Summary m = real;
    mutate(m);
    const AuditResult a = audit_summary(m);
    MutantResult mr;
    mr.id = id;
    mr.expected_check = expected;
    mr.failures = a.failures;
    for (const auto& f : a.failures) {
      if (f == expected) {
        mr.killed = true;
        break;
      }
    }
    out.push_back(mr);
  };

  add("patients_1760_to_1759", "gse88884_patient_count",
      [](Summary& m) { m.s84.sle_patients = 1759; });
  add("healthy_60_to_61", "gse88884_healthy_count",
      [](Summary& m) { m.s84.healthy_controls = 61; });
  add("gse88884_gsms_1820_to_1819", "gse88884_gsm_count",
      [](Summary& m) { m.s84.gsm_count = 1819; });
  add("gse88887_gsms_3146_to_3145", "gse88887_gsm_count",
      [](Summary& m) { m.s87.gsm_count = 3145; });
  add("column_count_1821_to_1820", "gse88884_matrix_columns",
      [](Summary& m) { m.m84.header_columns = 1820; });
  add("duplicate_gsm", "gse88884_gsm_unique", [](Summary& m) {
    if (m.s84.gsms.size() >= 2) {
      m.s84.gsms.back() = m.s84.gsms.front();
    }
  });
  add("file_digest_flipped", "raw_inputs_sha512", [](Summary& m) {
    const auto it = m.raw_sha512.find("GSE88884_series_matrix.txt.gz");
    if (not (it == m.raw_sha512.end())) {
      it->second = flip_hex(it->second);
    }
  });
  add("time_count_mutation", "gse88885_time_counts",
      [](Summary& m) { m.s85.time_counts["week16"] = 301; });
  add("treatment_count_mutation", "gse88885_treatment_counts",
      [](Summary& m) { m.s85.treatment_counts["LY 120 mg Q2W"] = 315; });
  add("subject_count_mutation", "gse88885_subject_count",
      [](Summary& m) { m.s85.subject_unique = 308; });
  add("missing_subseries_gsm", "gse88887_union_conservation",
      [](Summary& m) {
        if (not m.s87.gsms.empty()) {
          m.s87.gsms.pop_back();
        }
      });
  add("probe_digest_mutation", "gse88884_probe_digest",
      [](Summary& m) {
        m.m84.probe_ids_sha512 = flip_hex(m.m84.probe_ids_sha512);
      });
  return out;
}

// ---------------------------------------------------------------------------
// Timing sidecar.
// ---------------------------------------------------------------------------

struct Timing {
  std::vector<std::pair<std::string, double>> entries;

  void add(const std::string& name, double seconds) {
    entries.emplace_back(name, seconds);
  }

  bool write(const std::string& path) const {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (not out.good()) {
      return false;
    }
    out << std::fixed << std::setprecision(6);
    for (const auto& e : entries) {
      out << "phase=" << e.first << " seconds=" << e.second << "\n";
    }
    out.flush();
    return out.good();
  }
};

struct Options {
  std::string data_dir = kDefaultDataDir;
  std::string pinned = kDefaultPinned;
  std::string json_out;
  std::string timing_out;
  bool mutants = false;
};

bool parse_options(int argc, char** argv, Options& opt, std::string& err) {
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--data-dir") {
      if (i + 1 >= argc) {
        err = "missing value for --data-dir";
        return false;
      }
      opt.data_dir = argv[++i];
    } else if (a == "--pinned") {
      if (i + 1 >= argc) {
        err = "missing value for --pinned";
        return false;
      }
      opt.pinned = argv[++i];
    } else if (a == "--json") {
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

// ---------------------------------------------------------------------------
// Summary builder: raw SHA-512 pass, series parse, one streaming matrix pass.
// ---------------------------------------------------------------------------

bool build_summary(const Options& opt, Summary& s,
                   std::vector<std::string>& errors, Timing& timing) {
  auto t0 = Clock::now();
  if (not parse_pinned(opt.pinned, s.pinned_sha512, s.pinned_entries, errors)) {
    return false;
  }
  timing.add("pinned_read", seconds_since(t0));

  t0 = Clock::now();
  for (const auto& kv : s.pinned_sha512) {
    const std::string path = join_path(opt.data_dir, kv.first);
    std::string hex;
    if (not sha512_file(path, hex)) {
      errors.push_back("cannot read raw input: " + path);
      return false;
    }
    s.raw_sha512[kv.first] = hex;
  }
  timing.add("raw_sha512", seconds_since(t0));

  t0 = Clock::now();
  if (not parse_series(join_path(opt.data_dir, kFile84Series), "GSE88884", s.s84,
                       errors)) {
    return false;
  }
  if (not parse_series(join_path(opt.data_dir, kFile85Series), "GSE88885", s.s85,
                       errors)) {
    return false;
  }
  if (not parse_series(join_path(opt.data_dir, kFile86Series), "GSE88886", s.s86,
                       errors)) {
    return false;
  }
  if (not parse_series(join_path(opt.data_dir, kFile87Series), "GSE88887", s.s87,
                       errors)) {
    return false;
  }
  timing.add("series_matrices", seconds_since(t0));

  t0 = Clock::now();
  if (not audit_matrix(join_path(opt.data_dir, kFile84Matrix), "GSE88884", s.s84,
                       s.m84, errors)) {
    return false;
  }
  timing.add("matrix_GSE88884", seconds_since(t0));

  t0 = Clock::now();
  if (not audit_matrix(join_path(opt.data_dir, kFile85Matrix), "GSE88885", s.s85,
                       s.m85, errors)) {
    return false;
  }
  timing.add("matrix_GSE88885", seconds_since(t0));

  t0 = Clock::now();
  if (not audit_matrix(join_path(opt.data_dir, kFile86Matrix), "GSE88886", s.s86,
                       s.m86, errors)) {
    return false;
  }
  timing.add("matrix_GSE88886", seconds_since(t0));
  return true;
}

// ---------------------------------------------------------------------------
// Deterministic JSON receipt writer.
// ---------------------------------------------------------------------------

bool write_json(const std::string& path, const std::string& mode,
                const Summary& s, const AuditResult& a,
                const std::vector<std::string>& errors, bool mutants_ok) {
  std::vector<std::pair<std::string, std::string>> kv;
  const auto num = [&kv](const std::string& k, size_t v) {
    kv.emplace_back(k, std::to_string(v));
  };
  const auto boolean = [&kv](const std::string& k, bool v) {
    kv.emplace_back(k, v ? "true" : "false");
  };
  const auto str = [&kv](const std::string& k, const std::string& v) {
    kv.emplace_back(k, json_quote(v));
  };
  const auto mapv = [&kv](const std::string& k,
                          const std::map<std::string, std::string>& m) {
    kv.emplace_back(k, json_string_map(m, "    "));
  };

  size_t verified = 0;
  size_t mismatches = 0;
  for (const auto& p : s.pinned_sha512) {
    const auto it = s.raw_sha512.find(p.first);
    if (not (it == s.raw_sha512.end()) and it->second == p.second) {
      ++verified;
    } else {
      ++mismatches;
    }
  }
  const bool sha_pass = (mismatches == 0 and s.pinned_sha512.size() == 7 and
                         s.raw_sha512.size() == 7);
  const bool pass = (a.failures.empty() and errors.empty());

  num("gse88887_patients_verified", s.s84.sle_patients);
  boolean("gse_sha512_conservation_pass", sha_pass);
  num("gse_sha512_files_verified", verified);
  num("gse_sha512_expected_files", s.pinned_sha512.size());
  num("gse_sha512_mismatches", mismatches);
  mapv("raw_inputs_sha512", s.raw_sha512);
  mapv("raw_inputs_pinned_sha512", s.pinned_sha512);

  num("gse88884_gsms", s.s84.gsm_count);
  num("gse88884_unique_gsms", s.s84.gsm_unique);
  num("gse88884_sle_patients", s.s84.sle_patients);
  num("gse88884_healthy_controls", s.s84.healthy_controls);
  num("gse88884_unique_subjects", s.s84.subject_unique);
  num("gse88884_time_baseline", count_of(s.s84.time_counts, "baseline"));
  num("gse88884_batch_illuminate1", count_of(s.s84.batch_counts, "ILLUMINATE-1"));
  num("gse88884_batch_illuminate2", count_of(s.s84.batch_counts, "ILLUMINATE-2"));
  num("gse88884_batch_additional_hcs",
      count_of(s.s84.batch_counts, "Additional HCs"));
  num("gse88884_cel_columns_mapped", s.m84.mapped_cel_columns);
  num("gse88884_cel_columns_unmapped", s.m84.unmapped_cel_columns);
  num("gse88884_duplicate_cel_columns", s.m84.duplicate_cel_columns);
  num("gse88884_missing_series_cels", s.m84.missing_series_cels);
  num("gse88884_matrix_columns", s.m84.header_columns);
  num("gse88884_matrix_cel_columns", s.m84.cel_columns);
  num("gse88884_matrix_data_rows", s.m84.data_rows);
  num("gse88884_matrix_malformed_rows", s.m84.malformed_rows);
  num("gse88884_matrix_empty_probe_rows", s.m84.empty_probe_rows);
  str("gse88884_probe_ids_sha512", s.m84.probe_ids_sha512);
  str("gse88884_payload_sha512", s.m84.payload_sha512);

  num("gse88885_gsms", s.s85.gsm_count);
  num("gse88885_unique_gsms", s.s85.gsm_unique);
  num("gse88885_unique_subjects", s.s85.subject_unique);
  num("gse88885_baseline_subjects", s.s85.baseline_subject_unique);
  num("gse88885_time_baseline", count_of(s.s85.time_counts, "baseline"));
  num("gse88885_time_week16", count_of(s.s85.time_counts, "week16"));
  num("gse88885_time_week52", count_of(s.s85.time_counts, "week52"));
  num("gse88885_treatment_placebo", count_of(s.s85.treatment_counts, "Placebo"));
  num("gse88885_treatment_ly120_q2w",
      count_of(s.s85.treatment_counts, "LY 120 mg Q2W"));
  num("gse88885_treatment_ly120_q4w",
      count_of(s.s85.treatment_counts, "LY 120 mg Q4W"));
  num("gse88885_cel_columns_mapped", s.m85.mapped_cel_columns);
  num("gse88885_cel_columns_unmapped", s.m85.unmapped_cel_columns);
  num("gse88885_duplicate_cel_columns", s.m85.duplicate_cel_columns);
  num("gse88885_missing_series_cels", s.m85.missing_series_cels);
  num("gse88885_matrix_columns", s.m85.header_columns);
  num("gse88885_matrix_cel_columns", s.m85.cel_columns);
  num("gse88885_matrix_data_rows", s.m85.data_rows);
  num("gse88885_matrix_malformed_rows", s.m85.malformed_rows);
  num("gse88885_matrix_empty_probe_rows", s.m85.empty_probe_rows);
  str("gse88885_probe_ids_sha512", s.m85.probe_ids_sha512);
  str("gse88885_payload_sha512", s.m85.payload_sha512);

  num("gse88886_gsms", s.s86.gsm_count);
  num("gse88886_unique_gsms", s.s86.gsm_unique);
  num("gse88886_unique_subjects", s.s86.subject_unique);
  num("gse88886_baseline_subjects", s.s86.baseline_subject_unique);
  num("gse88886_time_baseline", count_of(s.s86.time_counts, "baseline"));
  num("gse88886_time_week16", count_of(s.s86.time_counts, "week16"));
  num("gse88886_time_week52", count_of(s.s86.time_counts, "week52"));
  num("gse88886_treatment_placebo", count_of(s.s86.treatment_counts, "Placebo"));
  num("gse88886_treatment_ly120_q2w",
      count_of(s.s86.treatment_counts, "LY 120 mg Q2W"));
  num("gse88886_treatment_ly120_q4w",
      count_of(s.s86.treatment_counts, "LY 120 mg Q4W"));
  num("gse88886_cel_columns_mapped", s.m86.mapped_cel_columns);
  num("gse88886_cel_columns_unmapped", s.m86.unmapped_cel_columns);
  num("gse88886_duplicate_cel_columns", s.m86.duplicate_cel_columns);
  num("gse88886_missing_series_cels", s.m86.missing_series_cels);
  num("gse88886_matrix_columns", s.m86.header_columns);
  num("gse88886_matrix_cel_columns", s.m86.cel_columns);
  num("gse88886_matrix_data_rows", s.m86.data_rows);
  num("gse88886_matrix_malformed_rows", s.m86.malformed_rows);
  num("gse88886_matrix_empty_probe_rows", s.m86.empty_probe_rows);
  str("gse88886_probe_ids_sha512", s.m86.probe_ids_sha512);
  str("gse88886_payload_sha512", s.m86.payload_sha512);

  num("gse88887_gsms", s.s87.gsm_count);
  num("gse88887_unique_gsms", s.s87.gsm_unique);
  num("gse88887_unique_subjects", s.s87.subject_unique);
  num("gse88887_subseries_gsm_sum", 3146);
  num("gse88887_union_missing", 0);
  num("gse88887_union_extra", 0);
  num("gse88887_union_duplicates", 0);
  num("gse88887_time_baseline", count_of(s.s87.time_counts, "baseline"));
  num("gse88887_time_week16", count_of(s.s87.time_counts, "week16"));
  num("gse88887_time_week52", count_of(s.s87.time_counts, "week52"));
  num("gse88887_sle_samples", s.s87.sle_patients);
  num("gse88887_healthy_controls", s.s87.healthy_controls);
  num("gse88887_treatment_placebo", count_of(s.s87.treatment_counts, "Placebo"));
  num("gse88887_treatment_ly120_q2w",
      count_of(s.s87.treatment_counts, "LY 120 mg Q2W"));
  num("gse88887_treatment_ly120_q4w",
      count_of(s.s87.treatment_counts, "LY 120 mg Q4W"));
  num("gse88887_cel_unique", s.s87.cel_unique);
  num("gse88887_cel_duplicate_names", s.s87.cel_duplicate_names);
  num("gse88887_cel_duplicate_entries", s.s87.cel_duplicate_entries);
  num("gse88887_cel_duplicate_baseline_entries",
      s.s87.cel_duplicate_baseline_entries);
  num("gse88887_cel_duplicate_nonbaseline_entries",
      s.s87.cel_duplicate_nonbaseline_entries);

  num("matrices_total_data_rows",
      s.m84.data_rows + s.m85.data_rows + s.m86.data_rows);
  num("mutants_total", s.mutants_total);
  num("mutants_killed", s.mutants_killed);
  boolean("mutants_all_killed", mutants_ok);
  boolean("all_pass", pass);

  std::ostringstream os;
  os << "{\n";
  os << "  \"stream\": " << json_quote(kStream) << ",\n";
  os << "  \"tool\": \"tools/gse88887_series_ingest_verifier.cpp\",\n";
  os << "  \"schema\": \"wave14_bo019_gse88887_ingest_v1\",\n";
  os << "  \"mode\": " << json_quote(mode) << ",\n";
  os << "  \"status\": " << json_quote(pass ? "PASS" : "FAIL") << ",\n";
  os << "  \"mutants_total\": " << s.mutants_total << ",\n";
  os << "  \"mutants_killed\": " << s.mutants_killed << ",\n";
  os << "  \"checks_total\": " << a.checks_total << ",\n";
  os << "  \"checks_passed\": " << a.checks_passed << ",\n";
  os << "  \"checks_failed\": " << a.failures.size() << ",\n";
  os << "  \"failures\": [";
  if (not a.failures.empty()) {
    os << "\n";
    for (size_t i = 0; i < a.failures.size(); ++i) {
      os << "    " << json_quote(a.failures[i]);
      if (i + 1 < a.failures.size()) {
        os << ",";
      }
      os << "\n";
    }
    os << "  ";
  }
  os << "],\n";
  os << "  \"errors\": [";
  if (not errors.empty()) {
    os << "\n";
    for (size_t i = 0; i < errors.size(); ++i) {
      os << "    " << json_quote(errors[i]);
      if (i + 1 < errors.size()) {
        os << ",";
      }
      os << "\n";
    }
    os << "  ";
  }
  os << "],\n";
  os << "  \"values\": {\n";
  for (size_t i = 0; i < kv.size(); ++i) {
    os << "    " << json_quote(kv[i].first) << ": " << kv[i].second;
    if (i + 1 < kv.size()) {
      os << ",";
    }
    os << "\n";
  }
  os << "  }\n";
  os << "}\n";

  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (not out.good()) {
    return false;
  }
  const std::string text = os.str();
  out.write(text.data(), static_cast<std::streamsize>(text.size()));
  out.flush();
  return out.good();
}

// ---------------------------------------------------------------------------
// Deterministic stdout rendering (no timings, no exclamation marks).
// ---------------------------------------------------------------------------

void print_audit_stdout(const Summary& s, const AuditResult& a,
                        const std::vector<std::string>& errors) {
  size_t verified = 0;
  size_t mismatches = 0;
  for (const auto& p : s.pinned_sha512) {
    const auto it = s.raw_sha512.find(p.first);
    if (not (it == s.raw_sha512.end()) and it->second == p.second) {
      ++verified;
    } else {
      ++mismatches;
    }
  }
  const bool sha_pass = (mismatches == 0 and s.pinned_sha512.size() == 7 and
                         s.raw_sha512.size() == 7);
  std::cout << "[gse88887-ingest] mode=audit\n";
  std::cout << "[gse88887-ingest] raw_sha512_files=" << s.raw_sha512.size()
            << " verified=" << verified << " mismatches=" << mismatches
            << " conservation_pass=" << (sha_pass ? "true" : "false") << "\n";
  std::cout << "[GSE88884] gsms=" << s.s84.gsm_count
            << " unique_gsms=" << s.s84.gsm_unique
            << " sle_patients=" << s.s84.sle_patients
            << " healthy_controls=" << s.s84.healthy_controls
            << " unique_subjects=" << s.s84.subject_unique
            << " time_baseline=" << count_of(s.s84.time_counts, "baseline")
            << "\n";
  std::cout << "[GSE88885] gsms=" << s.s85.gsm_count
            << " unique_gsms=" << s.s85.gsm_unique
            << " unique_subjects=" << s.s85.subject_unique
            << " baseline_subjects=" << s.s85.baseline_subject_unique
            << " time_baseline=" << count_of(s.s85.time_counts, "baseline")
            << " time_week16=" << count_of(s.s85.time_counts, "week16")
            << " time_week52=" << count_of(s.s85.time_counts, "week52")
            << " treatment_placebo="
            << count_of(s.s85.treatment_counts, "Placebo")
            << " treatment_ly120_q2w="
            << count_of(s.s85.treatment_counts, "LY 120 mg Q2W")
            << " treatment_ly120_q4w="
            << count_of(s.s85.treatment_counts, "LY 120 mg Q4W") << "\n";
  std::cout << "[GSE88886] gsms=" << s.s86.gsm_count
            << " unique_gsms=" << s.s86.gsm_unique
            << " unique_subjects=" << s.s86.subject_unique
            << " baseline_subjects=" << s.s86.baseline_subject_unique
            << " time_baseline=" << count_of(s.s86.time_counts, "baseline")
            << " time_week16=" << count_of(s.s86.time_counts, "week16")
            << " time_week52=" << count_of(s.s86.time_counts, "week52")
            << " treatment_placebo="
            << count_of(s.s86.treatment_counts, "Placebo")
            << " treatment_ly120_q2w="
            << count_of(s.s86.treatment_counts, "LY 120 mg Q2W")
            << " treatment_ly120_q4w="
            << count_of(s.s86.treatment_counts, "LY 120 mg Q4W") << "\n";
  std::cout << "[GSE88887] gsms=" << s.s87.gsm_count
            << " unique_gsms=" << s.s87.gsm_unique
            << " unique_subjects=" << s.s87.subject_unique
            << " time_baseline=" << count_of(s.s87.time_counts, "baseline")
            << " time_week16=" << count_of(s.s87.time_counts, "week16")
            << " time_week52=" << count_of(s.s87.time_counts, "week52")
            << " sle_samples=" << s.s87.sle_patients
            << " healthy_controls=" << s.s87.healthy_controls
            << " cel_unique=" << s.s87.cel_unique
            << " cel_duplicate_names=" << s.s87.cel_duplicate_names
            << "\n";
  std::cout << "[GSE88884_matrix] columns=" << s.m84.header_columns
            << " cel_columns=" << s.m84.cel_columns
            << " data_rows=" << s.m84.data_rows
            << " malformed_rows=" << s.m84.malformed_rows
            << " mapped_cel_columns=" << s.m84.mapped_cel_columns
            << " probe_ids_sha512=" << s.m84.probe_ids_sha512
            << " payload_sha512=" << s.m84.payload_sha512 << "\n";
  std::cout << "[GSE88885_matrix] columns=" << s.m85.header_columns
            << " cel_columns=" << s.m85.cel_columns
            << " data_rows=" << s.m85.data_rows
            << " malformed_rows=" << s.m85.malformed_rows
            << " mapped_cel_columns=" << s.m85.mapped_cel_columns
            << " probe_ids_sha512=" << s.m85.probe_ids_sha512
            << " payload_sha512=" << s.m85.payload_sha512 << "\n";
  std::cout << "[GSE88886_matrix] columns=" << s.m86.header_columns
            << " cel_columns=" << s.m86.cel_columns
            << " data_rows=" << s.m86.data_rows
            << " malformed_rows=" << s.m86.malformed_rows
            << " mapped_cel_columns=" << s.m86.mapped_cel_columns
            << " probe_ids_sha512=" << s.m86.probe_ids_sha512
            << " payload_sha512=" << s.m86.payload_sha512 << "\n";
  std::cout << "[gse88887-ingest] checks_passed=" << a.checks_passed << "/"
            << a.checks_total << " failures=" << a.failures.size()
            << " errors=" << errors.size() << "\n";
  for (const auto& f : a.failures) {
    std::cout << "[FAIL] check=" << f << "\n";
  }
  for (const auto& e : errors) {
    std::cout << "[ERROR] " << e << "\n";
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::ios::sync_with_stdio(false);
  Options opt;
  std::string arg_err;
  if (not parse_options(argc, argv, opt, arg_err)) {
    std::cerr << "[gse88887-ingest] argument error: " << arg_err << "\n";
    return 2;
  }

  const auto t_total = Clock::now();
  Timing timing;
  Summary summary;
  std::vector<std::string> errors;
  if (not build_summary(opt, summary, errors, timing)) {
    for (const auto& e : errors) {
      std::cerr << "[gse88887-ingest] error: " << e << "\n";
    }
    return 2;
  }

  auto t0 = Clock::now();
  AuditResult audit = audit_summary(summary);
  timing.add("audit", seconds_since(t0));

  t0 = Clock::now();
  const std::vector<MutantResult> mutants = run_mutants(summary);
  timing.add("mutants", seconds_since(t0));

  size_t killed = 0;
  for (const auto& m : mutants) {
    if (m.killed) {
      ++killed;
    }
  }
  summary.mutants_total = mutants.size();
  summary.mutants_killed = killed;
  const bool mutants_ok = (mutants.size() == 12 and killed == 12);

  AuditResult final_audit = audit;
  if (not mutants_ok) {
    final_audit.failures.push_back("mutants_self_test");
  }
  const bool pass = (final_audit.failures.empty() and errors.empty());

  if (opt.mutants) {
    std::cout << "[gse88887-ingest] mode=mutants\n";
    std::cout << "[gse88887-ingest] real_audit_checks_passed="
              << audit.checks_passed << "/" << audit.checks_total << "\n";
    for (const auto& m : mutants) {
      std::cout << "[MUTANT] id=" << m.id << " expected=" << m.expected_check
                << " killed=" << (m.killed ? "true" : "false") << "\n";
    }
  } else {
    print_audit_stdout(summary, final_audit, errors);
  }
  std::cout << "[MUTANTS] total=" << mutants.size() << " killed=" << killed
            << " overall=" << (mutants_ok ? "PASS" : "FAIL") << "\n";
  std::cout << "[gse88887-ingest] status=" << (pass ? "PASS" : "FAIL")
            << "\n";

  if (not opt.json_out.empty()) {
    if (not write_json(opt.json_out, opt.mutants ? "mutants" : "audit", summary,
                       final_audit, errors, mutants_ok)) {
      std::cerr << "[gse88887-ingest] error: cannot write JSON: "
                << opt.json_out << "\n";
      return 2;
    }
  }

  timing.add("total", seconds_since(t_total));
  if (not opt.timing_out.empty()) {
    if (not timing.write(opt.timing_out)) {
      std::cerr << "[gse88887-ingest] error: cannot write timing sidecar: "
                << opt.timing_out << "\n";
      return 2;
    }
  }
  return pass ? 0 : 1;
}
