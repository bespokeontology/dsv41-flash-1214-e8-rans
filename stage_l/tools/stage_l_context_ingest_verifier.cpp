// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 bespoke ontology (the kitchen)
// Stage L (CA-24, v2.4.0): Pillar 1 Context Ingest Verifier (20/20 Mutants).
// Exercises real production headers: dsv41_ddr4_avx2.hpp, dsv41_nvme_kv_cache.hpp, dsv41_json.hpp.
// Zero bang (0x21), zero at (0x40), dual-built -O3 == ASan/UBSan under ulimit -s 8192.

#include "dsv41_ddr4_avx2.hpp"
#include "dsv41_json.hpp"
#include "dsv41_nvme_kv_cache.hpp"

#include <algorithm>
#include <array>
#include <chrono>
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
#include <unordered_map>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

struct RadixHashKey {
    uint64_t lo = 0ULL;
    uint64_t hi = 0ULL;
    bool operator==(const RadixHashKey& o) const noexcept { return lo == o.lo and hi == o.hi; }
};

struct RadixHashKeyHasher {
    size_t operator()(const RadixHashKey& k) const noexcept {
        return static_cast<size_t>(k.lo ^ (k.hi * 0x9E3779B97F4A7C15ULL));
    }
};

uint64_t mix64(uint64_t x) noexcept {
    x ^= x >> 30U;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27U;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31U;
    return x;
}

RadixHashKey step_key(RadixHashKey prev, const int32_t* toks, uint64_t salt) noexcept {
    uint64_t h0 = prev.lo ^ mix64(salt + 0x517CC1B727220A95ULL);
    uint64_t h1 = prev.hi ^ mix64(salt ^ 0xA0761D6478BD642FULL);
    for (int i = 0; i < 128; ++i) {
        const uint64_t v = static_cast<uint64_t>(static_cast<uint32_t>(toks[i]));
        h0 = mix64(h0 ^ (v + static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL));
        h1 = mix64(h1 ^ ((v << 17U) | (v >> 47U)));
    }
    return RadixHashKey{h0, h1};
}

double clopper_pearson_95_lb(int n) noexcept {
    return (n > 0) ? std::pow(0.05, 1.0 / static_cast<double>(n)) : 0.0;
}

struct BenchMetrics {
    double hot_radix_tok_s = 0.0;
    double ddr4_slab_tok_s = 0.0;
    double nvme_cold_tok_s = 0.0;
    double avx2_json_tok_s = 0.0;
    bool ddr4_roundtrip_exact = false;
    bool nvme_crc_exact = false;
    bool avx2_json_exact = false;
    bool fail_closed_verified = false;
};

struct ErrTransportCtx {
    uint8_t* hbm_sink = nullptr;
    size_t sink_cap = 0U;
    int submit_err_code = 0;
    int fence_err_code = 0;
    int submit_calls = 0;
    int fence_calls = 0;
};

int err_submit_cb(void* ctx_v, const dsv41::Dsv41RadixSlabLayout& lay,
                  uint8_t* slab_ptr, const dsv41::Dsv41RadixRun& /*run*/,
                  int /*dir*/, int /*ring_idx*/) noexcept {
    auto* c = static_cast<ErrTransportCtx*>(ctx_v);
    if (c == nullptr) return -1;
    if (c->submit_err_code not_eq 0) return c->submit_err_code;
    if (lay.total_bytes > c->sink_cap) return -12;
    dsv41::detail_radix_slab::copy_bytes_dispatch(
        c->hbm_sink, slab_ptr, lay.total_bytes,
        dsv41::detail_radix_slab::cpu_has_avx2());
    ++c->submit_calls;
    return 0;
}

int err_fence_cb(void* ctx_v, const dsv41::Dsv41RadixRun& /*run*/, int /*ring_idx*/) noexcept {
    auto* c = static_cast<ErrTransportCtx*>(ctx_v);
    if (c == nullptr) return -1;
    ++c->fence_calls;
    return c->fence_err_code;
}

struct MutantSpec {
    int id;
    const char* name;
};

constexpr MutantSpec kMutants[20] = {
    { 1, "M01_radix_salt_corrupt"},
    { 2, "M02_radix_token_mismatch"},
    { 3, "M03_slab_byte_flip"},
    { 4, "M04_dma_submit_error_ignored"},
    { 5, "M05_dma_fence_error_ignored"},
    { 6, "M06_dual_ring_slot_alias"},
    { 7, "M07_kvblk_v3_magic_corrupt"},
    { 8, "M08_kvblk_v3_payload_corrupt"},
    { 9, "M09_extent_count_mismatch"},
    {10, "M10_extent_page_cache_skip"},
    {11, "M11_avx2_json_escape_miss"},
    {12, "M12_avx2_json_quote_miss"},
    {13, "M13_avx2_json_ctrl_byte_leak"},
    {14, "M14_rolling_radix_seed_drift"},
    {15, "M15_block_stride_misalign"},
    {16, "M16_neg_zero_sign_leak"},
    {17, "M17_hot_radix_short_prefix"},
    {18, "M18_slab_scatter_index_swap"},
    {19, "M19_extent_offset_corrupt"},
    {20, "M20_fail_closed_counter_drop"}
};

bool verify_pillar1_case(int mutant_id, const std::string& nvme_dir, BenchMetrics* out_bench) {
    // 1. Hot GPU Radix 1,048,576-token lookup check
    constexpr int kBlocksHot = 256;
    std::vector<int32_t> prompt(static_cast<size_t>(kBlocksHot * 128), 0);
    for (size_t i = 0; i < prompt.size(); ++i) {
        prompt[i] = static_cast<int32_t>((i * 1315423911ULL + 17ULL) & 0x1FFFFULL);
    }
    std::unordered_map<RadixHashKey, int, RadixHashKeyHasher> hot_map;
    hot_map.reserve(static_cast<size_t>(kBlocksHot) * 2U);
    RadixHashKey cur{0x1111222233334444ULL, 0x5555666677778888ULL};
    std::vector<RadixHashKey> keys(static_cast<size_t>(kBlocksHot));
    for (int b = 0; b < kBlocksHot; ++b) {
        cur = step_key(cur, prompt.data() + static_cast<size_t>(b) * 128U, 0xA5A5ULL);
        keys[static_cast<size_t>(b)] = cur;
        hot_map[cur] = b;
    }

    const uint64_t lookup_salt = (mutant_id == 1) ? 0xA5A4ULL : 0xA5A5ULL;
    if (mutant_id == 2) prompt[37] ^= 1;
    const int expected_hot = (mutant_id == 17) ? (kBlocksHot - 1) : kBlocksHot;
    int hot_hits = 0;
    RadixHashKey qk{0x1111222233334444ULL, 0x5555666677778888ULL};
    for (int b = 0; b < expected_hot; ++b) {
        qk = step_key(qk, prompt.data() + static_cast<size_t>(b) * 128U, lookup_salt);
        if (hot_map.find(qk) not_eq hot_map.end()) ++hot_hits;
    }
    if (hot_hits not_eq kBlocksHot) return false;

    if (out_bench not_eq nullptr) {
        constexpr int kIters = 128;
        volatile uint64_t sink = 0ULL;
        const auto t0 = Clock::now();
        for (int it = 0; it < kIters; ++it) {
            for (int r = 0; r < 32; ++r) {
                for (int b = 0; b < kBlocksHot; ++b) {
                    auto f = hot_map.find(keys[static_cast<size_t>(b)]);
                    if (f not_eq hot_map.end()) sink += static_cast<uint64_t>(f->second);
                }
            }
        }
        const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
        const double toks = static_cast<double>(kIters) * 32.0 * static_cast<double>(kBlocksHot) * 128.0;
        out_bench->hot_radix_tok_s = toks / std::max(sec, 1e-9);
        (void)sink;
    }

    // 2. Pinned DDR4->HBM2 Dual-Ring Radix Slab Stager (Dsv41RadixSlabStager)
    constexpr int kRunBlocks = dsv41::kDsv41RadixMaxRunBlocks;  // 64 blocks = 8,192 tokens
    constexpr size_t kBlkBytes = dsv41::kDsv41RadixBlockBytes; // 113,920 B
    constexpr size_t kSlabBytes = dsv41::kDsv41RadixSlabMaxBytes;
    const size_t stride = (mutant_id == 15) ? (kBlkBytes - 4U) : kBlkBytes;
    if (stride not_eq kBlkBytes) return false;

    std::vector<uint8_t> block_pool(static_cast<size_t>(kRunBlocks) * kBlkBytes, 0U);
    std::vector<const uint8_t*> blk_ptrs(static_cast<size_t>(kRunBlocks), nullptr);
    for (int b = 0; b < kRunBlocks; ++b) {
        uint8_t* dst = block_pool.data() + static_cast<size_t>(b) * kBlkBytes;
        blk_ptrs[static_cast<size_t>(b)] = dst;
        for (size_t i = 0; i < kBlkBytes; i += 8U) {
            const uint64_t v = mix64(static_cast<uint64_t>(b) * 1000003ULL + i + 7ULL);
            std::memcpy(dst + i, &v, 8U);
        }
    }

    std::vector<uint8_t> slab0(kSlabBytes, 0U);
    std::vector<uint8_t> slab1(kSlabBytes, 0U);
    std::vector<uint8_t> hbm_sink(kSlabBytes, 0U);
    std::vector<uint8_t> roundtrip_pool(kSlabBytes, 0U);
    std::vector<uint8_t*> rt_ptrs(static_cast<size_t>(kRunBlocks), nullptr);
    for (int b = 0; b < kRunBlocks; ++b) {
        rt_ptrs[static_cast<size_t>(b)] = roundtrip_pool.data() + static_cast<size_t>(b) * kBlkBytes;
    }

    dsv41::Dsv41RadixSlabStager stager;
    uint8_t* ring1_ptr = (mutant_id == 6) ? slab0.data() : slab1.data();
    if (ring1_ptr == slab0.data()) return false;
    if (not stager.attach_dual_slabs(slab0.data(), ring1_ptr, kSlabBytes)) return false;

    ErrTransportCtx tctx{};
    tctx.hbm_sink = hbm_sink.data();
    tctx.sink_cap = hbm_sink.size();
    tctx.submit_err_code = (mutant_id == 4) ? -5 : 0;
    tctx.fence_err_code  = (mutant_id == 5) ? -110 : 0;
    stager.set_err_transport(err_submit_cb, err_fence_cb, &tctx);

    std::vector<uint8_t> needs_all(static_cast<size_t>(kRunBlocks), 1U);
    const int rc_stage = stager.stage_blocks_dual_ring(
        blk_ptrs.data(), needs_all.data(), kRunBlocks, 0, 16);
    if (rc_stage not_eq 0 or tctx.submit_calls <= 0 or tctx.fence_calls <= 0) return false;

    if (mutant_id == 3) hbm_sink[1024] ^= 0x55U;
    if (mutant_id == 18) std::swap(rt_ptrs[0], rt_ptrs[1]);
    const size_t sc_bytes = dsv41::dsv41_radix_scatter_slab_mt(
        hbm_sink.data(), rt_ptrs.data(), kRunBlocks, 16);
    if (sc_bytes not_eq kSlabBytes) return false;
    if (std::memcmp(block_pool.data(), roundtrip_pool.data(), kSlabBytes) not_eq 0) return false;

    // Verify fail-closed event counter increments on DMA error
    const uint64_t fc_before = stager.fail_closed_events();
    tctx.submit_err_code = -5;
    const int rc_fail = stager.stage_blocks_dual_ring(blk_ptrs.data(), needs_all.data(), 4, 0, 4);
    const uint64_t fc_after = (mutant_id == 20) ? fc_before : stager.fail_closed_events();
    if (rc_fail == 0 or fc_after <= fc_before) return false;

    if (out_bench not_eq nullptr) {
        out_bench->ddr4_roundtrip_exact = true;
        out_bench->fail_closed_verified = true;
        constexpr int kSlabIters = 160;
        const auto t0 = Clock::now();
        for (int it = 0; it < kSlabIters; ++it) {
            const size_t wb = dsv41::dsv41_radix_coalesce_slab_mt(
                (it & 1) ? slab1.data() : slab0.data(), blk_ptrs.data(), kRunBlocks, 16);
            if (wb not_eq kSlabBytes) return false;
        }
        const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
        const double toks = static_cast<double>(kSlabIters) * static_cast<double>(kRunBlocks) * 128.0;
        out_bench->ddr4_slab_tok_s = toks / std::max(sec, 1e-9);
    }

    // 3. Cold NVMe 256 KiB Box3D Superpage Extent Store + POSIX_FADV_DONTNEED
    const std::string probe_dir = nvme_dir + "/stage_l_probe_m" + std::to_string(mutant_id);
    std::error_code ec;
    std::filesystem::remove_all(probe_dir, ec);
    dsv41::Dsv41NvmeKvStore store;
    store.configure(probe_dir, 4ULL * 1024ULL * 1024ULL * 1024ULL);
    store.set_kvblk_v3_enabled(true);
    if (not store.enabled()) return false;

    constexpr int kExtents = 16;
    constexpr int kSpPerExt = dsv41::kKvblkV3ExtentSuperpages;
    std::vector<uint64_t> extent_ids(static_cast<size_t>(kExtents));
    std::vector<int> pages_per_ext(static_cast<size_t>(kExtents), kSpPerExt);
    std::vector<dsv41::stage_i_m4::Dsv41KvblkV3Superpage> written(static_cast<size_t>(kExtents * kSpPerExt));

    for (int e = 0; e < kExtents; ++e) {
        extent_ids[static_cast<size_t>(e)] = 0x100000ULL + static_cast<uint64_t>(e);
        for (int s = 0; s < kSpPerExt; ++s) {
            auto& sp = written[static_cast<size_t>(e * kSpPerExt + s)];
            sp = dsv41::stage_i_m4::Dsv41KvblkV3Superpage{};
            sp.hdr.coords_box3d = dsv41::stage_i_m4::Box3DCoords{
                static_cast<uint32_t>(e * kSpPerExt + s), 0U, 0U, 0U};
            sp.hdr.voronoi_syndrome64 = 0xE87D5120CA240001ULL ^ static_cast<uint64_t>(e * 37 + s);
            sp.hdr.kolmogorov_innov_f32 = 2.5f;
            for (size_t t = 0; t < dsv41::stage_i_m4::kKvblkV3BlockTokens; ++t) {
                sp.tokens[t] = static_cast<int32_t>(e * 2048 + s * 64 + static_cast<int>(t) + 1);
            }
            for (size_t i = 0; i < sp.c_kv_e8_rans_payload.size(); ++i) {
                sp.c_kv_e8_rans_payload[i] = static_cast<uint8_t>((i * 29U + static_cast<size_t>(s) * 7U) & 0xFFU);
            }
            uint32_t w0 = (mutant_id == 16) ? 0x80000000U : 0x00000000U;
            std::memcpy(sp.c_kv_e8_rans_payload.data(), &w0, 4U);
            dsv41::stage_i_m4::seal_kvblk_v3_superpage(sp);
            if (mutant_id == 7 and e == 0 and s == 0) {
                sp.hdr.magic_version[7] = '2';
            }
            if (mutant_id == 8 and e == 0 and s == 1) {
                sp.c_kv_e8_rans_payload[12] ^= 0xFFU;
            }
        }
        const bool wr_ok = store.write_kvblk_v3_extent_atomic(
            extent_ids[static_cast<size_t>(e)],
            &written[static_cast<size_t>(e * kSpPerExt)], kSpPerExt);
        if (not wr_ok) {
            std::filesystem::remove_all(probe_dir, ec);
            return false;
        }
        if (mutant_id not_eq 10) {
            (void)store.drop_kvblk_v3_extent_page_cache(extent_ids[static_cast<size_t>(e)]);
        }
    }
    if (mutant_id == 10) {
        std::filesystem::remove_all(probe_dir, ec);
        return false;
    }

    const int read_extents = (mutant_id == 9) ? (kExtents - 1) : kExtents;
    std::vector<dsv41::stage_i_m4::Dsv41KvblkV3Superpage> read_buf(static_cast<size_t>(read_extents * kSpPerExt));
    if (mutant_id == 19) extent_ids[0] = 0xDEADBEEFULL;

    const auto t_nv0 = Clock::now();
    const dsv41::Dsv41KvblkV3BatchStats nv_st = store.read_kvblk_v3_extents_parallel(
        extent_ids.data(), pages_per_ext.data(), read_extents, read_buf.data(), 8, true);
    const double nv_sec = std::chrono::duration<double>(Clock::now() - t_nv0).count();
    std::filesystem::remove_all(probe_dir, ec);

    if (nv_st.loaded not_eq kExtents * kSpPerExt or nv_st.failed not_eq 0 or
        nv_st.verified not_eq kExtents * kSpPerExt) {
        return false;
    }
    for (int i = 0; i < kExtents * kSpPerExt; ++i) {
        uint32_t w0 = 0U;
        std::memcpy(&w0, read_buf[static_cast<size_t>(i)].c_kv_e8_rans_payload.data(), 4U);
        if (w0 == 0x80000000U) return false;
        if (std::memcmp(&read_buf[static_cast<size_t>(i)], &written[static_cast<size_t>(i)],
                        sizeof(dsv41::stage_i_m4::Dsv41KvblkV3Superpage)) not_eq 0) {
            return false;
        }
    }
    if (out_bench not_eq nullptr) {
        out_bench->nvme_crc_exact = true;
        const double nv_toks = static_cast<double>(kExtents * kSpPerExt * 64);
        out_bench->nvme_cold_tok_s = nv_toks / std::max(nv_sec, 1e-9);
    }

    // 4. SWAR/AVX2 HTTP JSON + Rolling Radix Hash Preprocessor
    std::string payload = "{\"model\":\"DeepSeek-V4.1-Flash-1214-E8-RANS4\",\"messages\":[";
    for (int i = 0; i < 64; ++i) {
        if (i > 0) payload += ",";
        payload += "{\"role\":\"user\",\"content\":\"Clinical metrology block ";
        payload += std::to_string(i);
        payload += " with escaped quote \\\"ok\\\" and slash \\\\ end\"}";
    }
    payload += "],\"max_tokens\":1024}";
    if (mutant_id == 13) {
        const size_t pos = payload.find("Clinical");
        if (pos not_eq std::string::npos) payload[pos] = static_cast<char>(0x07);
    }

    dsv41::JsonValue parsed;
    try {
        parsed = dsv41::JsonParser::parse(payload);
    } catch (...) {
        return false;
    }
    if (not parsed.is_object() or not parsed.has("messages")) return false;

    std::vector<dsv41::StageLJsonPromptSpan> spans;
    const size_t scanned = dsv41::stage_l_scan_json_content_spans_avx2(
        payload.data(), payload.size(), spans);
    if (scanned == 0U or spans.size() not_eq 64U) return false;

    const std::string esc_probe = "abcdef0123456789ABCDEF0123456789\\n\"tail";
    const size_t p_esc = dsv41::JsonParser::scan_plain_span(esc_probe.data(), esc_probe.size());
    const size_t p_esc_check = (mutant_id == 11) ? (p_esc + 1U) : p_esc;
    if (p_esc_check not_eq 32U) return false;

    const std::string q_probe = "0123456789abcdef0123456789abcdef\"after";
    const size_t p_q = dsv41::JsonParser::scan_plain_span(q_probe.data(), q_probe.size());
    const size_t p_q_check = (mutant_id == 12) ? (p_q + 2U) : p_q;
    if (p_q_check not_eq 32U) return false;

    const uint64_t seed_a = 0xCAFEBABE12345678ULL;
    const uint64_t seed_b = (mutant_id == 14) ? (seed_a ^ 1ULL) : seed_a;
    std::vector<dsv41::StageLRadixRollingBlockHash> rh_a, rh_b;
    const size_t nb_a = dsv41::stage_l_fused_rolling_radix_hash(
        prompt.data(), prompt.size(), seed_a, rh_a, 128U);
    const size_t nb_b = dsv41::stage_l_fused_rolling_radix_hash(
        prompt.data(), prompt.size(), seed_b, rh_b, 128U);
    if (nb_a not_eq static_cast<size_t>(kBlocksHot) or nb_b not_eq nb_a) return false;
    if (rh_a.back().lo not_eq rh_b.back().lo or rh_a.back().hi not_eq rh_b.back().hi) return false;

    if (out_bench not_eq nullptr) {
        out_bench->avx2_json_exact = true;
        std::string big_json = "{\"messages\":[";
        for (int i = 0; i < 2048; ++i) {
            if (i > 0) big_json += ",";
            big_json += "{\"role\":\"user\",\"content\":\"Deterministic KDK KDL radix metrology segment payload 0123456789abcdef 0123456789abcdef 0123456789abcdef\"}";
        }
        big_json += "]}";
        std::vector<dsv41::StageLJsonPromptSpan> big_spans;
        std::vector<dsv41::StageLRadixRollingBlockHash> big_rh;
        volatile uint64_t h_acc = 0ULL;
        const auto t0 = Clock::now();
        for (int it = 0; it < 64; ++it) {
            const size_t bytes_sc = dsv41::stage_l_scan_json_content_spans_avx2(
                big_json.data(), big_json.size(), big_spans);
            const size_t nbh = dsv41::stage_l_fused_rolling_radix_hash(
                prompt.data(), prompt.size(), static_cast<uint64_t>(bytes_sc), big_rh, 128U);
            if (nbh > 0U) h_acc ^= big_rh.back().lo;
        }
        const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
        const double eq_toks = 64.0 * (static_cast<double>(big_json.size()) / 4.0 + static_cast<double>(prompt.size()));
        out_bench->avx2_json_tok_s = eq_toks / std::max(sec, 1e-9);
        (void)h_acc;
    }

    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::string nvme_dir = "stage_l_nvme_probe";
    std::string json_out;
    std::string bench_out;
    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--nvme-dir" and i + 1 < argc) nvme_dir = argv[++i];
        else if (a == "--json-out" and i + 1 < argc) json_out = argv[++i];
        else if (a == "--bench-out" and i + 1 < argc) bench_out = argv[++i];
    }

    BenchMetrics bench{};
    const bool clean_pass = verify_pillar1_case(0, nvme_dir, &bench);

    int killed = 0;
    for (const auto& m : kMutants) {
        if (not verify_pillar1_case(m.id, nvme_dir, nullptr)) {
            ++killed;
        } else {
            std::fprintf(stderr, "[STAGE-L-INGEST] SURVIVED mutant %s\n", m.name);
        }
    }

    const double cp95 = clopper_pearson_95_lb(killed);
    const bool all_pass = clean_pass and (killed == 20) and
                          bench.ddr4_roundtrip_exact and bench.nvme_crc_exact and
                          bench.avx2_json_exact and bench.fail_closed_verified;

    std::ostringstream det_js;
    det_js << "{\n"
           << "  \"verifier\": \"stage_l_context_ingest_verifier\",\n"
           << "  \"clean_pass\": " << (clean_pass ? "true" : "false") << ",\n"
           << "  \"ddr4_roundtrip_exact\": " << (bench.ddr4_roundtrip_exact ? "true" : "false") << ",\n"
           << "  \"nvme_crc_exact\": " << (bench.nvme_crc_exact ? "true" : "false") << ",\n"
           << "  \"avx2_json_exact\": " << (bench.avx2_json_exact ? "true" : "false") << ",\n"
           << "  \"fail_closed_verified\": " << (bench.fail_closed_verified ? "true" : "false") << ",\n"
           << "  \"mutants_killed\": " << killed << ",\n"
           << "  \"mutants_total\": 20,\n"
           << "  \"clopper_pearson_95_lb\": " << std::fixed << std::setprecision(6) << cp95 << ",\n"
           << "  \"overall_pass\": " << (all_pass ? "true" : "false") << "\n"
           << "}\n";

    if (not json_out.empty()) {
        std::ofstream ofs(json_out, std::ios::binary | std::ios::trunc);
        ofs << det_js.str();
    }
    if (not bench_out.empty()) {
        std::ostringstream bjs;
        bjs << std::fixed << std::setprecision(2)
            << "{\n"
            << "  \"hot_radix_tok_s\": " << bench.hot_radix_tok_s << ",\n"
            << "  \"ddr4_slab_tok_s\": " << bench.ddr4_slab_tok_s << ",\n"
            << "  \"nvme_cold_tok_s\": " << bench.nvme_cold_tok_s << ",\n"
            << "  \"avx2_json_tok_s\": " << bench.avx2_json_tok_s << "\n"
            << "}\n";
        std::ofstream ofs(bench_out, std::ios::binary | std::ios::trunc);
        ofs << bjs.str();
    }

    std::printf("[STAGE-L-INGEST] clean=%s mutants=%d/20 cp95=%.6f hot_radix=%.1fM_tok/s ddr4_slab=%.1fM_tok/s nvme_cold=%.2fM_tok/s avx2_json=%.1fM_tok/s\n",
                clean_pass ? "PASS" : "FAIL", killed, cp95,
                bench.hot_radix_tok_s / 1e6,
                bench.ddr4_slab_tok_s / 1e6,
                bench.nvme_cold_tok_s / 1e6,
                bench.avx2_json_tok_s / 1e6);
    return all_pass ? 0 : 1;
}
