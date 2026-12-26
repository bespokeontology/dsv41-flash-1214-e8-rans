// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Passive Quantum Memory Authors
// Copyright 2026 bespoke ontology (the kitchen)
//
// Independent release by bespoke ontology (the kitchen); model/tool credits denote AI
// engineering tools used and do not imply affiliation with or endorsement by Google LLC
// or DeepSeek.
//
// Wave 14 / Stage K (CA-22S, branch `stage-k-1m-flat-speed-spine`):
//   Standalone pure-C++17 verifier for Stage K Axis 2 (`prefill-wave-slice`):
//     * `-DDSV41_FP8_PERM_UNPACK=1` remains the default in the root `Makefile`
//       `audit-gfx906` target and in `mi50/Makefile` `HIPFLAGS`;
//     * `K = 4` (`4 x 2,048 = 8,192`-token) encoder wave default and the `512`-row fair
//       decode-yield slice are locked in `mi50/dsv41_runtime.{hpp,cpp}` and wired into
//       `step_prefill_chunk_locked` (yield between slices, never after the last slice);
//     * a deterministic host fair-yield scheduler model measures the sibling decode stall
//       against the unsliced 1,048,576-token control (`<= 250.0 ms` vs `> 100,000 ms`);
//     * 12/12 behavioral mutants across 2 independent clusters of 6 are killed;
//     * stdout is deterministic and byte-identical between the `-O3` and ASan/UBSan builds.
//
// Zero Python. Zero exclamation marks in this file. No model inference, no GPU kernels, no
// live daemon contact. The scheduler timing is a deterministic host model (integer
// microsecond virtual clock), not a live MI50 silicon measurement; the live runtime tracks
// the wall-clock sibling stall separately in `prefill_sibling_stall_live_max_ms`.

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Locked Stage K (CA-22S) Axis 2 contract constants.
// ---------------------------------------------------------------------------
constexpr int kExpectedWaveK = 4;
constexpr int kExpectedWaveChunkTokens = 2048;
constexpr int kExpectedWaveSpanTokens = 8192;
constexpr int kExpectedYieldSliceRows = 512;
constexpr double kExpectedStallBudgetMs = 250.0;
constexpr int kExpectedModelTokPerS = 2560;
constexpr int kExpectedDispatchOverheadUs = 2000;
constexpr int kExpectedModelContextTokens = 1048576;
constexpr int kExpectedSlicesPerWave = 16;
constexpr int kMinWaveTokens = 4096;
constexpr std::uint64_t kUnslicedControlFloorUs = 100000000ULL;  // 100,000.0 ms
constexpr int kMutantsPerCluster = 6;
constexpr int kClusterCount = 2;

// ---------------------------------------------------------------------------
// Small file / text helpers.
// ---------------------------------------------------------------------------
static bool read_file(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (not f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

static bool read_first_existing(const std::vector<std::string>& candidates, std::string& out) {
    for (const auto& p : candidates) {
        if (read_file(p, out)) return true;
    }
    return false;
}

static bool extract_int_const(const std::string& src, const std::string& name, int& out) {
    const std::string key = name + " =";
    const std::size_t p = src.find(key);
    if (p == std::string::npos) return false;
    std::size_t i = p + key.size();
    while (i < src.size() and (src[i] == ' ' or src[i] == '\t')) ++i;
    std::size_t e = i;
    while (e < src.size() and src[e] >= '0' and src[e] <= '9') ++e;
    if (e == i) return false;
    out = std::stoi(src.substr(i, e - i));
    return true;
}

static bool extract_double_const(const std::string& src, const std::string& name, double& out) {
    const std::string key = name + " =";
    const std::size_t p = src.find(key);
    if (p == std::string::npos) return false;
    std::size_t i = p + key.size();
    while (i < src.size() and (src[i] == ' ' or src[i] == '\t')) ++i;
    std::size_t e = i;
    while (e < src.size() and
           ((src[e] >= '0' and src[e] <= '9') or src[e] == '.')) {
        ++e;
    }
    if (e == i) return false;
    out = std::stod(src.substr(i, e - i));
    return true;
}

// True when `flag` appears inside the recipe/variable body that starts at `target`, before
// the next blank line (Makefile targets and variable blocks are separated by blank lines).
static bool has_flag_in_target(const std::string& src, const std::string& target,
                               const std::string& flag) {
    const std::size_t t = src.find(target);
    if (t == std::string::npos) return false;
    const std::size_t f = src.find(flag, t);
    if (f == std::string::npos) return false;
    const std::string between = src.substr(t, f - t);
    return between.find("\n\n") == std::string::npos;
}

static std::string format_ms(std::uint64_t us) {
    std::ostringstream oss;
    oss << (us / 1000ULL) << "." << std::setw(3) << std::setfill('0') << (us % 1000ULL);
    return oss.str();
}

// ---------------------------------------------------------------------------
// Source audit: lock the runtime constants and wiring against the contract.
// ---------------------------------------------------------------------------
struct RuntimeContract {
    bool header_read = false;
    bool cpp_read = false;
    bool root_makefile_read = false;
    bool mi50_makefile_read = false;
    bool verifier_self_read = false;
    std::uint64_t verifier_bang_count = 0;
    int wave_k = 0;
    int wave_chunk_tokens = 0;
    int wave_span_tokens = 0;
    int yield_slice_rows = 0;
    double stall_budget_ms = 0.0;
    int model_tok_per_s = 0;
    int dispatch_overhead_us = 0;
    int model_context_tokens = 0;
    bool constants_locked = false;
    bool cpp_locks_wave = false;
    bool cpp_yield_wired = false;
    bool cpp_self_check_wired = false;
    bool cpp_slice_timing_excludes_yield = false;
    bool fp8_perm_root_makefile = false;
    bool fp8_perm_mi50_makefile = false;
};

static RuntimeContract audit_runtime_sources() {
    RuntimeContract c;
    std::string hpp;
    std::string cpp;
    std::string root_mk;
    std::string mi50_mk;
    std::string self_src;
    c.header_read = read_first_existing(
        {"mi50/dsv41_runtime.hpp", "../mi50/dsv41_runtime.hpp", "../../mi50/dsv41_runtime.hpp"},
        hpp);
    c.cpp_read = read_first_existing(
        {"mi50/dsv41_runtime.cpp", "../mi50/dsv41_runtime.cpp", "../../mi50/dsv41_runtime.cpp"},
        cpp);
    c.root_makefile_read =
        read_first_existing({"Makefile", "../Makefile", "../../Makefile"}, root_mk);
    c.mi50_makefile_read = read_first_existing(
        {"mi50/Makefile", "../mi50/Makefile", "../../mi50/Makefile"}, mi50_mk);
    c.verifier_self_read = read_first_existing(
        {"stage_k/tools/stage_k_prefill_wave_slice_verifier.cpp",
         "../tools/stage_k_prefill_wave_slice_verifier.cpp",
         "../../stage_k/tools/stage_k_prefill_wave_slice_verifier.cpp",
         "stage_k_prefill_wave_slice_verifier.cpp"},
        self_src);
    if (c.verifier_self_read) {
        // Exclamation mark is built from its byte value so this source stays at zero.
        const char bang = static_cast<char>(33);
        for (const char ch : self_src) {
            if (ch == bang) ++c.verifier_bang_count;
        }
    }
    if (c.header_read) {
        (void)extract_int_const(hpp, "kPrefillWaveKDefault", c.wave_k);
        (void)extract_int_const(hpp, "kPrefillWaveSpanTokens", c.wave_span_tokens);
        (void)extract_int_const(hpp, "kPrefillWaveChunkTokens", c.wave_chunk_tokens);
        (void)extract_int_const(hpp, "kPrefillYieldSliceRows", c.yield_slice_rows);
        (void)extract_double_const(hpp, "kPrefillSiblingStallBudgetMs", c.stall_budget_ms);
        (void)extract_int_const(hpp, "kPrefillWaveModelTokPerS", c.model_tok_per_s);
        (void)extract_int_const(hpp, "kPrefillYieldDispatchOverheadUs", c.dispatch_overhead_us);
        (void)extract_int_const(hpp, "kPrefillModelContextTokens", c.model_context_tokens);
        c.constants_locked =
            (c.wave_k == kExpectedWaveK) and
            (c.wave_chunk_tokens == kExpectedWaveChunkTokens) and
            (c.wave_span_tokens == kExpectedWaveSpanTokens) and
            (c.yield_slice_rows == kExpectedYieldSliceRows) and
            (c.stall_budget_ms == kExpectedStallBudgetMs) and
            (c.model_tok_per_s == kExpectedModelTokPerS) and
            (c.dispatch_overhead_us == kExpectedDispatchOverheadUs) and
            (c.model_context_tokens == kExpectedModelContextTokens);
    }
    if (c.cpp_read) {
        c.cpp_locks_wave =
            (cpp.find("kEncoderWaveMaxW = kPrefillWaveKDefault") not_eq std::string::npos) and
            (cpp.find("kEncoderWaveMaxTokens = kPrefillWaveSpanTokens") not_eq std::string::npos) and
            (cpp.find("kMaxBatchPrefillRows = kPrefillYieldSliceRows") not_eq std::string::npos) and
            (cpp.find("kBatchPrefillChunkTokens = kPrefillWaveChunkTokens") not_eq std::string::npos);
        const std::size_t prefill_fn = cpp.find("int step_prefill_chunk_locked(");
        const std::size_t yield_fn = cpp.find("int yield_decode_step_for_siblings(");
        c.cpp_yield_wired = (prefill_fn not_eq std::string::npos) and
                            (yield_fn not_eq std::string::npos) and (yield_fn < prefill_fn);
        if (c.cpp_yield_wired) {
            const std::string helper_body = cpp.substr(yield_fn, prefill_fn - yield_fn);
            const std::string body = cpp.substr(prefill_fn);
            c.cpp_yield_wired =
                (body.find("yield_decode_step_for_siblings(") not_eq std::string::npos) and
                (body.find("prefill_yield_enabled.load(") not_eq std::string::npos) and
                (helper_body.find("step_decode_coalesced_locked(sibs.data()") not_eq
                 std::string::npos);
        }
        c.cpp_self_check_wired =
            (cpp.find("bool Dsv41Runtime::run_stage_k_prefill_wave_self_check(") not_eq
             std::string::npos) and
            (cpp.find("run_prefill_yield_model(") not_eq std::string::npos);
        c.cpp_slice_timing_excludes_yield =
            (cpp.find("const auto sub_t0 = std::chrono::steady_clock::now();") not_eq
             std::string::npos) and
            (cpp.find("std::chrono::steady_clock::now() - sub_t0).count()") not_eq
             std::string::npos) and
            (cpp.find("std::chrono::steady_clock::now() - t0).count() - chunk_ms") ==
             std::string::npos);
    }
    if (c.root_makefile_read) {
        c.fp8_perm_root_makefile =
            has_flag_in_target(root_mk, "audit-gfx906:", "-DDSV41_FP8_PERM_UNPACK=1");
    }
    if (c.mi50_makefile_read) {
        c.fp8_perm_mi50_makefile =
            has_flag_in_target(mi50_mk, "HIPFLAGS", "-DDSV41_FP8_PERM_UNPACK=1");
    }
    return c;
}

// ---------------------------------------------------------------------------
// Deterministic host fair-yield scheduler model (integer microsecond clock).
// ---------------------------------------------------------------------------
struct PrefillPolicy {
    int wave_k = 0;
    int wave_chunk_tokens = 0;
    int wave_span_tokens = 0;
    int yield_slice_rows = 0;
    double stall_budget_ms = 0.0;
    int wave_min_tokens = kMinWaveTokens;
    bool fp8_perm_default = true;
    int model_tok_per_s = 0;
    int dispatch_overhead_us = 0;
    int prompt_tokens = 0;
    bool yield_enabled = true;
    bool yield_between_slices = true;
    bool yield_to_siblings = true;
    int yield_only_every_n_slices = 1;
    bool slice_timing_excludes_yield = true;
};

static PrefillPolicy default_policy(const RuntimeContract& c) {
    PrefillPolicy p;
    p.wave_k = c.wave_k;
    p.wave_chunk_tokens = c.wave_chunk_tokens;
    p.wave_span_tokens = c.wave_span_tokens;
    p.yield_slice_rows = c.yield_slice_rows;
    p.stall_budget_ms = c.stall_budget_ms;
    p.fp8_perm_default = c.fp8_perm_root_makefile and c.fp8_perm_mi50_makefile;
    p.model_tok_per_s = c.model_tok_per_s;
    p.dispatch_overhead_us = c.dispatch_overhead_us;
    p.prompt_tokens = c.model_context_tokens;
    p.slice_timing_excludes_yield = c.cpp_slice_timing_excludes_yield;
    return p;
}

struct ModelResult {
    std::uint64_t slices = 0;
    std::uint64_t slices_yielded = 0;
    std::uint64_t decode_steps = 0;
    std::uint64_t slice_rows_max = 0;
    std::uint64_t stall_max_us = 0;
    std::uint64_t unsliced_control_us = 0;
};

static ModelResult run_model(const PrefillPolicy& p) {
    ModelResult r;
    const int slice_rows = std::max(1, p.yield_slice_rows);
    const int rows = std::max(1, p.prompt_tokens);
    const int tok_per_s = std::max(1, p.model_tok_per_s);
    const int total_slices = (rows + slice_rows - 1) / slice_rows;
    std::uint64_t now_us = 0;
    std::uint64_t last_decode_us = 0;
    const bool sibling_ready = p.yield_to_siblings;
    for (int s = 0; s < total_slices; ++s) {
        const int this_rows = std::min(slice_rows, rows - s * slice_rows);
        const std::uint64_t slice_us =
            (static_cast<std::uint64_t>(this_rows) * 1000000ULL) /
            static_cast<std::uint64_t>(tok_per_s);
        now_us += slice_us;
        r.slices += 1ULL;
        r.slice_rows_max = std::max<std::uint64_t>(
            r.slice_rows_max, static_cast<std::uint64_t>(this_rows));
        const bool more = ((s + 1) < total_slices);
        const bool yield_now =
            p.yield_enabled and p.yield_between_slices and more and sibling_ready and
            (((s + 1) % std::max(1, p.yield_only_every_n_slices)) == 0);
        if (yield_now) {
            now_us += static_cast<std::uint64_t>(std::max(0, p.dispatch_overhead_us));
            r.stall_max_us = std::max<std::uint64_t>(r.stall_max_us, now_us - last_decode_us);
            last_decode_us = now_us;
            r.slices_yielded += 1ULL;
            r.decode_steps += 1ULL;
        }
    }
    if (r.decode_steps == 0ULL) {
        // No yield was granted: the sibling is blocked for the entire prompt prefill.
        r.stall_max_us = now_us;
    } else {
        // Tail after the final yield until prefill completes and the end-of-tick decode runs.
        r.stall_max_us = std::max<std::uint64_t>(r.stall_max_us, now_us - last_decode_us);
    }
    r.unsliced_control_us =
        (static_cast<std::uint64_t>(rows) * 1000000ULL) / static_cast<std::uint64_t>(tok_per_s);
    return r;
}

// Mirrors plan_encoder_wave_mode() in mi50/dsv41_runtime.cpp.
static bool wave_plan_eligible(const PrefillPolicy& p, int enc_unprefilled_tokens,
                               int enc_chunk_cap) {
    const int max_w = std::clamp(p.wave_k, 1, kExpectedWaveK);
    const int chunk = std::clamp(p.wave_chunk_tokens, 256, kExpectedWaveChunkTokens);
    const bool mode_enabled = (max_w >= 2);
    const bool threshold_ok = (enc_unprefilled_tokens >= p.wave_min_tokens);
    const bool tiling_ok = (enc_chunk_cap == chunk);
    return mode_enabled and threshold_ok and tiling_ok;
}

// ---------------------------------------------------------------------------
// Cluster 0: locked wave / slice / FP8 contract.
// ---------------------------------------------------------------------------
static bool check_wave_contract(const PrefillPolicy& p) {
    const int span = p.wave_k * p.wave_chunk_tokens;
    const bool k_ok = (p.wave_k == kExpectedWaveK);
    const bool chunk_ok = (p.wave_chunk_tokens == kExpectedWaveChunkTokens);
    const bool span_ok =
        (p.wave_span_tokens == kExpectedWaveSpanTokens) and (span == kExpectedWaveSpanTokens);
    const bool slice_ok = (p.yield_slice_rows == kExpectedYieldSliceRows);
    const bool budget_ok = (p.stall_budget_ms == kExpectedStallBudgetMs);
    const bool fp8_ok = p.fp8_perm_default;
    const bool planner_ok =
        wave_plan_eligible(p, kExpectedWaveSpanTokens, p.wave_chunk_tokens) and
        wave_plan_eligible(p, kMinWaveTokens, p.wave_chunk_tokens) and
        (not wave_plan_eligible(p, kMinWaveTokens - 1, p.wave_chunk_tokens)) and
        (not wave_plan_eligible(p, kExpectedWaveSpanTokens, 1024));
    const int slices_per_wave =
        (p.yield_slice_rows > 0) ? ((span + p.yield_slice_rows - 1) / p.yield_slice_rows) : 0;
    const bool slices_ok = (slices_per_wave == kExpectedSlicesPerWave);
    return k_ok and chunk_ok and span_ok and slice_ok and budget_ok and fp8_ok and
           planner_ok and slices_ok;
}

// ---------------------------------------------------------------------------
// Cluster 1: fair decode-yield behavior (measured stall vs unsliced control).
// ---------------------------------------------------------------------------
static bool check_fair_yield(const PrefillPolicy& p) {
    const ModelResult sliced = run_model(p);
    PrefillPolicy control_policy = p;
    control_policy.yield_enabled = false;
    const ModelResult control = run_model(control_policy);
    const std::uint64_t budget_us = static_cast<std::uint64_t>(p.stall_budget_ms * 1000.0);
    const bool stall_ok =
        (sliced.stall_max_us <= budget_us) and (sliced.stall_max_us <= 250000ULL);
    const bool control_ok =
        (control.stall_max_us > kUnslicedControlFloorUs) and
        (control.stall_max_us == control.unsliced_control_us);
    const bool slice_bound_ok =
        (p.yield_slice_rows == kExpectedYieldSliceRows) and
        (sliced.slice_rows_max == static_cast<std::uint64_t>(kExpectedYieldSliceRows));
    const bool yields_ok =
        (sliced.decode_steps > 0ULL) and (sliced.slices_yielded == sliced.slices - 1ULL) and
        (sliced.decode_steps == sliced.slices_yielded);
    const bool fairness_ok = (sliced.stall_max_us * 1000ULL < control.stall_max_us);
    const bool control_ungranted = (control.decode_steps == 0ULL);
    return stall_ok and control_ok and slice_bound_ok and yields_ok and fairness_ok and
           control_ungranted and p.slice_timing_excludes_yield;
}

static bool run_cluster_check(int cluster, const PrefillPolicy& p) {
    if (cluster == 0) return check_wave_contract(p);
    if (cluster == 1) return check_fair_yield(p);
    return false;
}

// ---------------------------------------------------------------------------
// 12/12 mutants: 2 independent clusters of 6.
// ---------------------------------------------------------------------------
struct MutantSpec {
    const char* name;
    int cluster;
    PrefillPolicy policy;
};

static std::vector<MutantSpec> make_mutants(const PrefillPolicy& base) {
    std::vector<MutantSpec> m;
    auto add = [&](const char* name, int cluster, const PrefillPolicy& p) {
        m.push_back(MutantSpec{name, cluster, p});
    };
    // Cluster 0: wave / slice / FP8 contract.
    {
        PrefillPolicy p = base;
        p.wave_k = 3;
        add("wave_k_3", 0, p);
    }
    {
        PrefillPolicy p = base;
        p.wave_chunk_tokens = 4096;
        add("wave_chunk_4096", 0, p);
    }
    {
        PrefillPolicy p = base;
        p.wave_span_tokens = 4096;
        add("wave_span_4096", 0, p);
    }
    {
        PrefillPolicy p = base;
        p.yield_slice_rows = 256;
        add("yield_slice_256", 0, p);
    }
    {
        PrefillPolicy p = base;
        p.stall_budget_ms = 300.0;
        add("stall_budget_300", 0, p);
    }
    {
        PrefillPolicy p = base;
        p.fp8_perm_default = false;
        add("fp8_perm_default_off", 0, p);
    }
    // Cluster 1: fair decode-yield behavior.
    {
        PrefillPolicy p = base;
        p.yield_enabled = false;
        add("yield_disabled", 1, p);
    }
    {
        PrefillPolicy p = base;
        p.yield_between_slices = false;
        add("yield_only_after_chunk", 1, p);
    }
    {
        PrefillPolicy p = base;
        p.yield_only_every_n_slices = 4;
        add("yield_every_4_slices", 1, p);
    }
    {
        PrefillPolicy p = base;
        p.yield_slice_rows = 1024;
        add("yield_slice_1024", 1, p);
    }
    {
        PrefillPolicy p = base;
        p.yield_slice_rows = 2048;
        add("yield_slice_2048", 1, p);
    }
    {
        PrefillPolicy p = base;
        p.yield_to_siblings = false;
        add("yield_to_siblings_off", 1, p);
    }
    return m;
}

static const char* tf(bool v) { return v ? "true" : "false"; }

}  // namespace

// ============================================================================
// Entry point
// ============================================================================
int main(int argc, char** argv) {
    std::string out_path;
    bool blind_referee = false;
    bool debug_mutants = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--out" and (i + 1) < argc) {
            out_path = argv[++i];
        } else if (std::string(argv[i]) == "--blind-referee") {
            blind_referee = true;
        } else if (std::string(argv[i]) == "--debug-mutants") {
            debug_mutants = true;
        }
    }

    const RuntimeContract contract = audit_runtime_sources();
    const PrefillPolicy base = default_policy(contract);
    const bool default_wave_ok = check_wave_contract(base);
    const bool default_yield_ok = check_fair_yield(base);

    const ModelResult sliced = run_model(base);
    PrefillPolicy control_policy = base;
    control_policy.yield_enabled = false;
    const ModelResult control = run_model(control_policy);
    const std::uint64_t budget_us =
        static_cast<std::uint64_t>(base.stall_budget_ms * 1000.0);
    const bool stall_within_budget =
        (sliced.stall_max_us <= budget_us) and (sliced.stall_max_us <= 250000ULL);
    const bool control_over_100000_ms = (control.stall_max_us > kUnslicedControlFloorUs);
    const std::uint64_t reduction_x1000 =
        (sliced.stall_max_us > 0ULL)
            ? ((control.stall_max_us * 1000ULL) / sliced.stall_max_us)
            : 0ULL;
    const int slices_per_wave =
        (base.yield_slice_rows > 0)
            ? ((base.wave_span_tokens + base.yield_slice_rows - 1) / base.yield_slice_rows)
            : 0;

    // 12/12 blind-referee mutation harness, run forward and in reverse to prove
    // cluster-order invariance.
    const std::vector<MutantSpec> mutants = make_mutants(base);
    std::vector<bool> killed_fwd(mutants.size(), false);
    std::vector<bool> killed_rev(mutants.size(), false);
    for (std::size_t i = 0; i < mutants.size(); ++i) {
        killed_fwd[i] = not run_cluster_check(mutants[i].cluster, mutants[i].policy);
        if (debug_mutants) {
            std::cerr << "mutant cluster=" << mutants[i].cluster
                      << " killed=" << tf(killed_fwd[i]) << " name=" << mutants[i].name
                      << "\n";
        }
    }
    for (std::size_t i = mutants.size(); i-- > 0;) {
        killed_rev[i] = not run_cluster_check(mutants[i].cluster, mutants[i].policy);
    }
    std::size_t mutants_killed = 0U;
    bool order_invariant = true;
    std::array<std::size_t, kClusterCount> cluster_killed{};
    for (std::size_t i = 0; i < mutants.size(); ++i) {
        if (killed_fwd[i]) ++mutants_killed;
        if (killed_fwd[i] not_eq killed_rev[i]) order_invariant = false;
        if (mutants[i].cluster >= 0 and mutants[i].cluster < kClusterCount and killed_fwd[i]) {
            ++cluster_killed[static_cast<std::size_t>(mutants[i].cluster)];
        }
    }
    std::size_t clusters_killed = 0U;
    for (int c = 0; c < kClusterCount; ++c) {
        if (cluster_killed[static_cast<std::size_t>(c)] ==
            static_cast<std::size_t>(kMutantsPerCluster)) {
            ++clusters_killed;
        }
    }

    const bool source_audit_ok =
        contract.header_read and contract.cpp_read and contract.root_makefile_read and
        contract.mi50_makefile_read and contract.verifier_self_read and
        contract.constants_locked and contract.cpp_locks_wave and contract.cpp_yield_wired and
        contract.cpp_self_check_wired and contract.cpp_slice_timing_excludes_yield and
        contract.fp8_perm_root_makefile and contract.fp8_perm_mi50_makefile and
        (contract.verifier_bang_count == 0ULL);
    const bool fp8_perm_default_enabled =
        contract.fp8_perm_root_makefile and contract.fp8_perm_mi50_makefile;
    const bool all_pass =
        source_audit_ok and default_wave_ok and default_yield_ok and
        (mutants_killed == 12U) and (clusters_killed == static_cast<std::size_t>(kClusterCount)) and
        order_invariant and stall_within_budget and control_over_100000_ms and
        (slices_per_wave == kExpectedSlicesPerWave) and (sliced.decode_steps > 0ULL) and
        (sliced.slice_rows_max == static_cast<std::uint64_t>(kExpectedYieldSliceRows)) and
        (base.wave_k == kExpectedWaveK) and
        (base.wave_span_tokens == kExpectedWaveSpanTokens) and
        (base.yield_slice_rows == kExpectedYieldSliceRows);

    if (blind_referee) {
        std::cout << (all_pass ? "PASS\n" : "FAIL\n");
        return all_pass ? 0 : 1;
    }

    std::ostringstream j;
    j << "{\n";
    j << "  \"receipt_id\": \"stage_k_prefill_wave_slice_ca22s_v2_2_1\",\n";
    j << "  \"branch\": \"stage-k-1m-flat-speed-spine\",\n";
    j << "  \"base_branch\": \"stage-j-kdk-kdl-speed\",\n";
    j << "  \"fp8_perm_unpack_default_enabled\": " << tf(fp8_perm_default_enabled) << ",\n";
    j << "  \"fp8_perm_in_root_makefile_audit_gfx906\": "
      << tf(contract.fp8_perm_root_makefile) << ",\n";
    j << "  \"fp8_perm_in_mi50_makefile_hipflags\": "
      << tf(contract.fp8_perm_mi50_makefile) << ",\n";
    j << "  \"prefill_wave_k_default\": " << base.wave_k << ",\n";
    j << "  \"prefill_wave_chunk_tokens\": " << base.wave_chunk_tokens << ",\n";
    j << "  \"prefill_wave_span_tokens\": " << base.wave_span_tokens << ",\n";
    j << "  \"prefill_wave_slices_per_wave\": " << slices_per_wave << ",\n";
    j << "  \"prefill_yield_slice_rows\": " << base.yield_slice_rows << ",\n";
    j << "  \"prefill_sibling_stall_budget_ms\": " << format_ms(budget_us) << ",\n";
    j << "  \"prefill_sibling_stall_max_ms\": " << format_ms(sliced.stall_max_us) << ",\n";
    j << "  \"prefill_sibling_stall_unsliced_control_ms\": "
      << format_ms(control.stall_max_us) << ",\n";
    j << "  \"prefill_sibling_stall_within_budget\": " << tf(stall_within_budget) << ",\n";
    j << "  \"prefill_unsliced_control_over_100000_ms\": "
      << tf(control_over_100000_ms) << ",\n";
    j << "  \"prefill_sibling_stall_reduction_x1000\": " << reduction_x1000 << ",\n";
    j << "  \"prefill_wave_model_tok_per_s\": " << base.model_tok_per_s << ",\n";
    j << "  \"prefill_yield_dispatch_overhead_us\": " << base.dispatch_overhead_us << ",\n";
    j << "  \"prefill_model_context_tokens\": " << base.prompt_tokens << ",\n";
    j << "  \"prefill_slices_simulated\": " << sliced.slices << ",\n";
    j << "  \"prefill_slices_yielded_simulated\": " << sliced.slices_yielded << ",\n";
    j << "  \"prefill_yield_decode_steps_simulated\": " << sliced.decode_steps << ",\n";
    j << "  \"prefill_slice_rows_max\": " << sliced.slice_rows_max << ",\n";
    j << "  \"prefill_unsliced_control_decode_steps\": " << control.decode_steps << ",\n";
    j << "  \"runtime_constants_locked\": " << tf(contract.constants_locked) << ",\n";
    j << "  \"runtime_wave_constants_linked\": " << tf(contract.cpp_locks_wave) << ",\n";
    j << "  \"runtime_yield_wired_in_prefill\": " << tf(contract.cpp_yield_wired) << ",\n";
    j << "  \"runtime_self_check_wired\": " << tf(contract.cpp_self_check_wired) << ",\n";
    j << "  \"runtime_slice_timing_excludes_yield\": "
      << tf(contract.cpp_slice_timing_excludes_yield) << ",\n";
    j << "  \"verifier_source_read\": " << tf(contract.verifier_self_read) << ",\n";
    j << "  \"verifier_exclamation_mark_count\": " << contract.verifier_bang_count << ",\n";
    j << "  \"source_audit_ok\": " << tf(source_audit_ok) << ",\n";
    j << "  \"default_wave_contract_ok\": " << tf(default_wave_ok) << ",\n";
    j << "  \"default_fair_yield_ok\": " << tf(default_yield_ok) << ",\n";
    j << "  \"mutants_total\": " << mutants.size() << ",\n";
    j << "  \"mutants_killed\": " << mutants_killed << ",\n";
    j << "  \"mutant_clusters\": " << kClusterCount << ",\n";
    j << "  \"mutants_per_cluster\": " << kMutantsPerCluster << ",\n";
    j << "  \"mutant_clusters_killed\": " << clusters_killed << ",\n";
    j << "  \"mutant_cluster_order_invariant\": " << tf(order_invariant) << ",\n";
    j << "  \"mutants\": [\n";
    for (std::size_t i = 0; i < mutants.size(); ++i) {
        j << "    {\"name\": \"" << mutants[i].name << "\", \"cluster\": "
          << mutants[i].cluster << ", \"killed\": " << tf(killed_fwd[i]) << "}"
          << (i + 1U < mutants.size() ? "," : "") << "\n";
    }
    j << "  ],\n";
    j << "  \"all_pass\": " << tf(all_pass) << "\n";
    j << "}\n";

    const std::string report = j.str();
    std::cout << report;
    if (not out_path.empty()) {
        std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
        if (not ofs) {
            std::cerr << "ERROR: cannot write --out file\n";
            return 2;
        }
        ofs.write(report.data(), static_cast<std::streamsize>(report.size()));
        if (not ofs) return 2;
    }
    return all_pass ? 0 : 1;
}
