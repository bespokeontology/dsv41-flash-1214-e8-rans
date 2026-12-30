// SPDX-License-Identifier: Apache-2.0
#pragma once
// Pure-C++17 Heterogeneous Inference Runtime for DeepSeek-V4.1-Flash-1214 (Wave 11 — 100% WHT128-HLUT4)
//   - Tier 1 (5x AMD Instinct MI50, 128 GiB HBM2):
//       * GPU[0..2] (32G TP3): Lossless Spine + 1M CSA2 KV + DeepSeek-ViT + 105/L HLUT4 [0..105)
//       * GPU[3]    (16G c9:00.0): 21/L unsharded HLUT4 [105..126) = 840 experts
//       * GPU[4]    (16G 04:00.0): 384/384 DSpark MTP HLUT4 + 10/L HLUT4 [126..136) + Wayland reserve
//   - Tier 2 (3x Tenstorrent Blackhole P150A, 96 GiB GDDR6, 1x3 FABRIC_1D TP3):
//       * 130/L = 5,200 HLUT4 experts [136..266) + 17..18 hot L1 shards/card + exact SwiGLU10 HiFi2+FP32acc
//   - Tier 3 (26-core EPYC 7542 AVX2+FMA+F16C, 512 GiB 8-ch DDR4-3200 AnonHugePages):
//       * Coldest 118/L = 4,720 HLUT4 experts [266..384) (80.21 GiB) + Pre-Faulted 189 GiB Engram
// Zero Python anywhere.

#include "dsv41_engram_cpu.hpp"
#include "dsv41_mi50_kernels.hpp"
#include "dsv41_tokenizer_dsml.hpp"
#include "dsv41_vit.hpp"
#include "../p150/dsv41_p150_shm.hpp"
#include "../stage_i_m1/include/dsv41_continuous_batch_scheduler.hpp"

#include <array>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <vector>

namespace dsv41 {

struct Dsv41GenParams {
    int max_new_tokens = 8192;
    float temperature = 1.0f;
    float top_p = 0.95f;
    float repetition_penalty = 1.0f;
    bool enable_dspark = true;
    bool enable_think_loop_guard = true;
    uint64_t seed = 0;
};

struct Dsv41GenStats {
    int prompt_tokens = 0;
    int cached_prefix_tokens = 0;
    int radix_hit_tokens = 0;
    int nvme_hit_tokens = 0;
    int swa_replay_tokens = 0;
    int prefilled_tokens = 0;
    int completion_tokens = 0;
    int images_encoded = 0;
    double vit_encode_ms = 0.0;
    double nvme_hydrate_ms = 0.0;
    double prefix_reuse_ms = 0.0;
    double fresh_prefill_ms = 0.0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double dec_dspark_ms = 0.0;
    double dec_backbone_ms = 0.0;
    double dec_p150_dev_ms = 0.0;
    double dec_sample_ms = 0.0;
    double t_attn_ms = 0.0;
    double t_hsi_index_ms = 0.0;
    double t_mi50_moe_ms = 0.0;
    double t_p150_wait_ms = 0.0;
    double t_d34_wait_ms = 0.0;
    double t_ddr4_wait_ms = 0.0;
    double t_allreduce_ms = 0.0;
    double t_engram_wait_ms = 0.0;
    double overlap_saved_ms = 0.0;
    uint64_t dspark_steps = 0;
    uint64_t dspark_drafted = 0;
    uint64_t dspark_accepted = 0;
    uint64_t dspark_tree_steps = 0;
    uint64_t dspark_tree_accepted = 0;
    uint64_t dspark_tree_dyn8_steps = 0;
    uint64_t dspark_tree_dyn8_accepted = 0;
    uint64_t dspark_tree16_steps = 0;
    uint64_t dspark_tree16_accepted = 0;
    // Stage J (CA-22): encoder 8K layer-major wave selection observed by this request.
    int encoder_wave_k = 0;
    int encoder_wave_tokens = 0;
    int encoder_wave_unprefilled_tokens = 0;
    bool encoder_wave_selected = false;
    // Stage J (CA-22): KDL-Koksma drafter observation counters for this request.
    uint64_t kdl_drafter_proposals = 0;
    uint64_t kdl_drafter_accepted = 0;
    bool think_guard_triggered = false;
    uint32_t think_guard_period = 0;
    uint32_t think_guard_rewound = 0;
};

// Stage K (CA-22S) Axis 2 locks: default K = 4 encoder wave over 8,192 tokens with a
// 512-row fair decode-yield slice. A decode-ready sibling slot is granted one batched
// decode step between prefill slices so it never waits for the whole chunk/wave; the
// sibling stall budget is 250.0 ms.
inline constexpr int kPrefillWaveKDefault = 4;
inline constexpr int kPrefillWaveSpanTokens = 8192;
inline constexpr int kPrefillYieldSliceRows = 512;
inline constexpr double kPrefillSiblingStallBudgetMs = 250.0;
// Stage K (CA-22S) wave tiling and host fair-yield scheduler model calibration.
// The model advances a virtual clock in integer microseconds: one `slice_rows` prefill
// slice costs `slice_rows * 1,000,000 / kPrefillWaveModelTokPerS` us and each yield
// dispatch adds `kPrefillYieldDispatchOverheadUs`. The unsliced control is the full
// `kPrefillModelContextTokens` (1,048,576-token) prefill at the same service rate.
inline constexpr int kPrefillWaveChunkTokens = 2048;
inline constexpr int kPrefillWaveModelTokPerS = 2560;
inline constexpr int kPrefillYieldDispatchOverheadUs = 2000;
inline constexpr int kPrefillModelContextTokens = 1048576;

using TokenStreamCallback = std::function<bool(int32_t token_id)>;

// Wave 13 / Stage I-M1 (CA-21A) Continuous B=4..8 Decode Batching public API.
// A request is admitted into a Box3D arena lease slot; the scheduler worker interleaves
// <= 512-token prefill chunks with coalesced decode ticks and streams emitted tokens through
// the per-ticket token deque + condition variable.
struct Dsv41BatchRequest {
    std::uint64_t request_id = 0;
    std::vector<int32_t> prompt_ids;
    Dsv41GenParams params;
    std::vector<Dsv41ImageSource> images;
};

struct Dsv41BatchTicket {
    std::uint64_t ticket_id = 0;
    std::uint64_t request_id = 0;
    std::mutex mtx;
    std::condition_variable cv;
    std::deque<int32_t> tokens;
    bool done = false;
    bool ok = false;
    bool cancelled = false;
    Dsv41GenStats stats;
};

struct Dsv41BatchTelemetry {
    int active_slots = 0;
    int b_max_slots = 0;
    std::uint64_t coalesced_steps = 0;
    double mean_width = 0.0;
    int arena_cap_tok = 0;
    // Stage J (CA-22): B=4 arena radix export + compact140 batch prefill telemetry.
    std::uint64_t exported_radix_blocks = 0;
    std::uint64_t radix_reused_tokens = 0;
    std::uint64_t re_prefill_tokens = 0;
    std::uint64_t total_prompt_tokens = 0;
    double radix_reuse_ratio = 0.0;
    int prefill_chunk_tokens = 0;
    // Stage K (CA-22S): 512-row fair decode yield counters (live, atomically observed).
    std::uint64_t prefill_slices = 0;
    std::uint64_t prefill_yield_decode_steps = 0;
    double prefill_sibling_stall_live_max_ms = 0.0;
};

// Stage J (CA-22) speed-path telemetry: encoder 8K wave, B=4 arena radix export
// + CED compact140 batch prefill, and the guarded KDL-Koksma drafter counters.
// Every value is observed at runtime (atomically) from the live paths; none is a
// hardcoded receipt constant. `batch_radix_reuse_ratio` is measured from actual
// radix-chain hits (batch self-check) or live batch prefill reuse.
struct Dsv41StageJSpeedTelemetry {
    // (a) Encoder layer-major wave (L0..L19 + L20 compressor, 4096..8192 tokens).
    bool encoder_wave_enabled = false;
    bool encoder_wave_selected = false;
    int encoder_wave_max_w = 4;
    int encoder_wave_chunk_tokens = 2048;
    int encoder_wave_last_k = 0;
    int encoder_wave_last_tokens = 0;
    int encoder_wave_last_unprefilled_tokens = 0;
    int encoder_wave_total_fresh_tokens = 0;
    std::uint64_t encoder_wave_calls = 0;
    std::uint64_t encoder_wave_tokens = 0;
    std::uint64_t encoder_wave_layer_major_layers = 0;
    std::uint64_t encoder_wave_skipped_below_threshold = 0;
    std::uint64_t encoder_wave_skipped_disabled = 0;
    // (b) B=4 batch-arena radix export (.kvblk v3 with v2 fallback) + compact140.
    bool batch_radix_v3_export_wired = false;
    bool batch_ced_compact140_wired = false;
    bool batch_radix_v3_enabled = false;
    bool batch_radix_v2_fallback_preserved = true;
    std::uint64_t batch_exported_radix_blocks = 0;
    std::uint64_t batch_radix_export_calls = 0;
    std::uint64_t batch_radix_reused_tokens = 0;
    std::uint64_t batch_total_prompt_tokens = 0;
    std::uint64_t batch_re_prefill_tokens = 0;
    double batch_radix_reuse_ratio = 0.0;
    int batch_prefill_chunk_tokens = 0;
    std::uint64_t batch_compact140_chunks = 0;
    // (c) KDL-Koksma drafter (guarded include; 0 B GPU VRAM).
    bool kdl_drafter_available = false;
    bool kdl_drafter_enabled = false;
    std::uint32_t kdl_drafter_gpu_vram_bytes = 0;
    std::uint64_t kdl_drafter_taint_exec_leaks = 0;
    bool kdl_drafter_deflated_suppression_ok = false;
    bool kdl_drafter_greedy_t0_bitexact = false;
    std::uint32_t kdl_drafter_koksma_nx_t = 0;
    double kdl_drafter_lookup_us_max = 0.0;
    std::uint64_t kdl_drafter_lookup_calls = 0;
    std::uint64_t kdl_drafter_lookup_probes = 0;
    std::uint64_t kdl_drafter_drafts_proposed = 0;
    std::uint64_t kdl_drafter_drafts_accepted = 0;
    std::uint64_t kdl_drafter_drafts_rejected = 0;
    std::uint64_t kdl_drafter_taint_suppressed_entries = 0;
    std::uint64_t kdl_drafter_anchor_shared_hits = 0;
    std::uint64_t kdl_drafter_foreign_private_blocked = 0;
    std::uint64_t kdl_drafter_koksma_couplings = 0;
    std::uint64_t kdl_drafter_koksma_points = 0;
    std::uint64_t kdl_drafter_ingest_superpages = 0;
    std::uint64_t kdl_drafter_t0_greedy_checks = 0;
    std::uint64_t kdl_drafter_t0_ulp_mismatches = 0;
};

// Stage K (CA-22S) Axis 2 telemetry: locked K=4 (8,192-token) encoder wave defaults,
// 512-row fair decode-yield counters observed from step_prefill_chunk_locked, and the
// deterministic host fair-yield scheduler self-check measurements (O3 == ASan).
struct Dsv41StageKPrefillTelemetry {
    // Locked contract constants (observed from the live config and the self-check model).
    int prefill_wave_k_default = kPrefillWaveKDefault;
    int prefill_wave_span_tokens = kPrefillWaveSpanTokens;
    int prefill_wave_chunk_tokens = kPrefillWaveChunkTokens;
    int prefill_yield_slice_rows = kPrefillYieldSliceRows;
    double prefill_sibling_stall_budget_ms = kPrefillSiblingStallBudgetMs;
    // Live wiring and counters observed from step_prefill_chunk_locked.
    bool prefill_yield_wired = false;
    bool prefill_yield_enabled = true;
    int prefill_wave_max_w = 0;
    std::uint64_t prefill_slices = 0;
    std::uint64_t prefill_slices_yielded = 0;
    std::uint64_t prefill_yield_decode_steps = 0;
    std::uint64_t prefill_yield_decode_slots = 0;
    std::uint64_t prefill_slice_rows_max = 0;
    double prefill_sibling_stall_live_max_ms = 0.0;
    // Host fair-yield scheduler self-check measurements (deterministic, O3 == ASan).
    bool prefill_wave_self_check_pass = false;
    int prefill_wave_selected_k = 0;
    int prefill_wave_selected_span_tokens = 0;
    std::uint64_t prefill_wave_slices_per_wave = 0;
    std::uint64_t prefill_slices_simulated = 0;
    std::uint64_t prefill_yield_decode_steps_simulated = 0;
    double prefill_sibling_stall_max_ms = 0.0;
    double prefill_sibling_stall_unsliced_control_ms = 0.0;
    bool prefill_sibling_stall_within_budget = false;
    bool prefill_unsliced_control_over_100000_ms = false;
};

// Manual step-granular sequence handle (also used internally by the scheduler worker).
// `history` holds only committed tokens [0 .. pos); `request.prompt_ids` is the immutable prompt.
struct Dsv41BatchSequenceHandle {
    int slot_id = -1;
    int arena_base_tok = 0;
    int arena_cap_tok = 0;
    int swa_floor = 0;
    std::uint64_t request_id = 0;
    Dsv41BatchRequest request;
    std::shared_ptr<Dsv41BatchTicket> ticket;
    std::vector<int32_t> history;
    std::vector<uint64_t> block_salts;
    int pos = 0;
    int prompt_prefill_cursor = 0;
    int win_valid_from_20_39 = 0;
    int exported_radix_blocks = 0;
    std::uint64_t exported_radix_lo = 0;
    std::uint64_t exported_radix_hi = 0;
    bool mtp_window_seeded = false;
    int32_t cur_anchor = -1;
    bool has_anchor = false;
    bool prefill_done = false;
    bool finished = false;
    bool cancelled = false;
    bool failed = false;
    std::uint64_t rng_seed = 0;
    std::mt19937_64 rng;
    std::array<int32_t, 4> engram_tail{{0, 0, 0, 0}};
    int engram_tail_len = 0;
    Dsv41GenStats stats;
    int generated_tokens = 0;
    // Stage K (CA-22S): decode-ready timestamp and last decode completion (steady_clock ns)
    // used to measure the live sibling stall between fair decode yields.
    std::int64_t decode_ready_since_ns = 0;
    std::int64_t last_decode_end_ns = 0;
};

enum class Dsv41ProgressPhase : uint8_t {
    PrefixDone = 0,
    PrefillChunk = 1,
};

struct Dsv41ProgressUpdate {
    Dsv41ProgressPhase phase = Dsv41ProgressPhase::PrefixDone;
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int fresh_tokens_done = 0;
    int chunk_tokens = 0;
    double chunk_ms = 0.0;
    int64_t begin_ns = 0;
    int64_t end_ns = 0;
};

using ProgressCallback = std::function<bool(const Dsv41ProgressUpdate&)>;

struct Dsv41GpuMemMargin {
    double free_mib[3]{0.0, 0.0, 0.0};
    double total_mib[3]{0.0, 0.0, 0.0};
    double dev3_free_mib = 0.0;
    double dev3_total_mib = 0.0;
    bool dev3_active = false;
    double dev4_free_mib = 0.0;
    double dev4_total_mib = 0.0;
    bool dev4_active = false;
    bool ddr4_active = false;
    double ddr4_resident_gib = 0.0;
    uint64_t ddr4_evals = 0;
    bool pointer_audit_64bit_ok = false;
    size_t max_comp_slots[4]{};
    size_t hot_comp_slots[4]{};
    size_t ext_comp_slots[4]{};
};

struct Dsv41StageBreakdown {
    double att_qkv_ms = 0.0;
    double att_hsi_ms = 0.0;
    double att_sparse_ms = 0.0;
    double att_wo_ms = 0.0;
    double att_ar_ms = 0.0;
    double moe_router_ms = 0.0;
    double moe_shared_ms = 0.0;
    double moe_tp3_hlut2_ms = 0.0;
    double moe_tp3_hlut3_ms = 0.0;
    double moe_dev3_wait_ms = 0.0;
    double moe_dev4_wait_ms = 0.0;
    double moe_ddr4_wait_ms = 0.0;
    double moe_p150_wait_ms = 0.0;
    double moe_ar_ms = 0.0;
    double mhc_ms = 0.0;
    double commit_ms = 0.0;
    double engram_wait_ms = 0.0;
    double p150_dev_ms = 0.0;
    double dev3_dev_busy_ms = 0.0;
    uint64_t dev3_dispatches = 0;
    double dev4_dev_busy_ms = 0.0;
    uint64_t dev4_dispatches = 0;
};

struct Dsv411MDecodeBurstRow {
    int burst_idx = 0;
    int pos_start = 0;
    int pos_end = 0;
    int accepted_tokens = 0;
    double step_ms = 0.0;
    double tok_s = 0.0;
    double attn_ms = 0.0;
    double hsi_ms = 0.0;
    double moe_ms = 0.0;
    double p150w_ms = 0.0;
    double d34w_ms = 0.0;
    double ddr4w_ms = 0.0;
    double hsi_gpu_ms = 0.0;
    double ar_ms = 0.0;
    double dsp_ms = 0.0;
    double smp_ms = 0.0;
    double egw_ms = 0.0;
};

struct Dsv411MGateReceipt {
    Dsv41GpuMemMargin mem_margin{};
    bool engram_prefetch_overlap_m512_ok = false;
    bool engram_prefetch_overlap_m1024_ok = false;
    double engram_prefetch_wait_m512_ms = 0.0;
    double engram_prefetch_wait_m1024_ms = 0.0;
    double engram_prefetch_cos = 0.0;
    double engram_prefetch_max_abs = 0.0;
    double engram_repeat_cos = 0.0;
    double engram_repeat_max_abs = 0.0;
    double populate_1m_s = 0.0;
    double prefill_tail_ms = 0.0;
    int prefill_tail_tokens = 0;
    uint64_t nonfinite_count = 0;
    bool int32_overflow_free = false;
    double hsi_top64_overlap_pct = 0.0;
    bool needle_128_retrieved = false;
    bool needle_524288_retrieved = false;
    bool needle_900000_retrieved = false;
    double csa2_vdot2_vs_fp32_cos = 0.0;
    double csa2_vdot2_vs_fp32_max_abs = 0.0;
    int decode_bursts_completed = 0;
    int decode_final_pos = 0;
    int decode_total_emitted = 0;
    double decode_mean_step_ms = 0.0;
    double decode_agg_tok_s = 0.0;
    std::vector<Dsv411MDecodeBurstRow> bursts;
    int nvme_blocks_flushed = 0;
    size_t nvme_block_bytes = 0;
    size_t nvme_swa_disk_bytes = 0;
    bool nvme_crc32c_ok = false;
    double nvme_cold_hydrate_ms = 0.0;
    int nvme_swa_replay_tokens = 0;
    double nvme_enc_cos = 0.0;
    double nvme_enc_max_abs = 0.0;
    double nvme_dec_cos = 0.0;
    double nvme_dec_max_abs = 0.0;
    // Wave 11 Stage C (Cuts C-1, C-2, C-4, C-6): IkSubAabb128 skip/exactness + DeepSeek-ViT numeric parity + M=2048 prefill
    double aabb_skip_pct[4]{0.0, 0.0, 0.0, 0.0};
    bool   aabb_exact_128k_ok = false;
    bool   aabb_exact_1m_ok = false;
    double vit_parity_cos = 0.0;
    double vit_parity_max_abs = 0.0;
    double vit_repeat_cos = 0.0;
    double vit_encode_ms = 0.0;
    int    vit_tensor_count = 0;
    double prefill_2048_tok_s = 0.0;
    double prefill_2048_ms = 0.0;
};

class Dsv41Runtime {
public:
    Dsv41Runtime();
    ~Dsv41Runtime();

    Dsv41Runtime(const Dsv41Runtime&) = delete;
    Dsv41Runtime& operator=(const Dsv41Runtime&) = delete;

    void init(
        const std::string& mi50_packed_root,
        const std::string& tokenizer_json_path,
        const std::string& p150_shm_name = "/dsv41_p150_ipc",
        int max_seq_len = 524288,
        const std::string& rarebal_overlay_path = "",
        const std::string& capture_rarebal_dir = "",
        const std::string& vit_weights_path = "");

    bool ready() const noexcept { return ready_; }
    bool vision_ready() const noexcept;
    const Dsv41Tokenizer& tokenizer() const { return tokenizer_; }

    void reset_session_cache();
    void set_sync_timers(bool enable);
    void set_dual_stream_overlap(bool enable);
    void set_fused_mhc_norm(bool enable);
    bool fused_mhc_norm() const noexcept;
    void set_fused_dspark_epilogue(bool enable);
    bool fused_dspark_epilogue() const noexcept;
    void set_prefill_superchunk_m(int super_m);
    void set_draft_cold_coalesce_thresh(float thresh);
    void set_ced_prefill_exact(bool exact);
    void set_dspark_tree_width(int width_mode);  // 0 = auto, 8 = fixed M=8, 16 = fixed M=16
    void set_dspark_tree16_max_context(int max_ctx);
    void set_dspark_static_m8(bool enable);
    void set_dspark_dyn8_max_depth(int max_depth);
    void set_expert_perm_overlay(const std::string& overlay_path);
    // Opt-in Wave-9 HLUT3 MTP overlay: load 400 B/tile HLUT3 tile planes for DSpark MTP blocks
    // 40..42 only when --hlut3-mtp-overlay <path> is supplied. When unset, the default production
    // 2.125 bpw HLUT2 MTP footprint is byte-identical and 0 B extra HBM2 is allocated.
    void set_hlut3_mtp_overlay(const std::string& overlay_path);
    // Wave 9.2 SB-M4-P2-176G asymmetric 4x MI50 + 2x P150A WHT128-HLUT3 overlays:
    //   --hlut3-dev3-overlay: 384 unsharded MTP + up to 720 unsharded backbone experts on hlut3_dev=3 (0000:85:00.0)
    //   --hlut3-tp3-overlay : 600+ TP3-sharded backbone experts promoted in-place on tp=0,1,2 (C7/88/03)
    void set_hlut3_dev3_overlay(const std::string& overlay_path, int dev_id = 3);
    void set_hlut3_dev4_overlay(const std::string& overlay_path, int dev_id = 4);
    void set_hlut3_tp3_overlay(const std::string& overlay_path);
    // Wave 11 100% Uniform WHT128-HLUT4 5-Tier Configuration:
    void set_experts_hlut4_dir(const std::string& dir_path);
    // Wave 12 / Stage H2 100% Native Zero-HLUT4 E8-RANS4 5-Tier Configuration (--experts-e8-rans4-dir <dir>):
    // When non-empty, loads ALL 15,744 routed experts (40L x 384 + 3 MTP x 128) strictly from clean-upstream
    // v2_wave64_fast e8_rans4_*.safetensors shards (hlut4_tensors_loaded == 0, wht128_tensors_loaded == 0).
    void set_experts_e8_rans4_dir(const std::string& dir_path);
    // Wave 15 (CA-25): All-Quant E8-RANS4 spine directory (--all-quant-spine-dir),
    // secondary static TP3 expert slice [226..226+sec_cnt) carved out of DDR4 without
    // reloading warm P150A (base=126), and coherent pinned DDR4 embed.weight.
    void set_all_quant_spine_dir(const std::string& dir_path);
    void set_tp3_secondary_experts(int sec_cnt);
    void set_pin_embed_ddr4(bool enable);
    uint32_t all_quant_spine_matrices_active() const noexcept;
    bool engram_native_disk_e8_rans4() const noexcept;
    bool engram_native_disk_e8_kdk160() const noexcept;
    uint64_t engram_disk_bytes_total() const noexcept;
    double engram_effective_bpw() const noexcept;
    uint32_t engram_wkv_e8_rans4_matrices() const noexcept;
    double engram_kdk160_mean_sqnr_db() const noexcept;
    bool stage_l_hip_graph_m8_m16() const noexcept;
    uint64_t stage_l_hip_graph_m8_m16_launches() const noexcept;
    // Stage I-M2 / Wave 15 Engram memory tier mode (--engram-mode raw_bf16 | tier1_e8_hifi8 | native_disk_e8_kdk160):
    void set_engram_mode(const std::string& mode);
    const char* engram_mode() const noexcept;
    double engram_resident_gib() const noexcept;
    double engram_freed_gib() const noexcept;
    // Stage G.1 E8-RANS4 live output-head overlay (--e8-rans4-overlay <path>).
    // Loads the 8,192 B DMA-aligned overlay onto the MI50 TP0 context and dispatches the
    // zero-scratch gfx906 Wave64 8,192 B LDS rANS64 + E8 GEMV kernel for the overlay-covered
    // output-head rows during live decode/prefill. Empty path keeps the legacy WHT128-HLUT4 path.
    void set_e8_rans4_overlay(const std::string& overlay_path);
    bool e8_rans4_active() const noexcept;
    bool e8_rans4_moe_layers_all() const noexcept;
    uint32_t hlut4_tensors_loaded() const noexcept;
    uint32_t wht128_tensors_loaded() const noexcept;
    uint32_t e8_rans4_tensors_active() const noexcept;
    uint64_t e8_rans4_live_calls() const noexcept;
    uint32_t bf16_spine_tensors() const noexcept;
    void set_router_perm_path(const std::string& perm_bin_path);
    void set_wave11_tiers(int tp3_cnt = 105, int dev3_cnt = 21, int dev4_cnt = 10,
                          int p150_cnt = 130, int ddr4_cnt = 118, int ddr4_threads = 26);
    void set_p150_decode_experts(int p150_decode_cnt);
    void set_dump_router_stats(const std::string& stats_json_path, const std::string& out_perm_bin_path = "");
    bool flush_router_stats();
    void set_rocblas_prefill(bool enable);
    void set_rocblas_expert_thresh(int thresh);
    void set_rocblas_hlut2_thresh(int thresh);
    void set_dspark_tree8_conf_thresh(float thresh);
    void set_dspark_chain_max_b(int max_b);
    void set_csa2_shared_tree8(bool enable);
    void set_nvme_kv_cache(const std::string& cache_dir, double max_gb = 32.0);
    void flush_nvme_kv_cache();
    void set_applied_ontology_digest(uint64_t op_lo, uint64_t op_hi);
    void clear_all_caches();
    std::vector<float> last_logits_row0() const;
    // Stage D Layer D-2 & Real 129,280-Vocab Metrology: captures L36..L38 residual states,
    // L39 final RMSNorm hidden state (exact input to 129,280-vocab head.weight), and FP32 logits.
    bool eval_prompt_hidden_and_logits(
        const std::vector<int32_t>& prompt_ids,
        std::array<std::vector<float>, 4>& out_l36_39_hidden,
        std::vector<float>& out_logits_129280);
    bool capture_rarebal_corpus(const std::vector<int32_t>& corpus_ids);
    bool capture_rarebal_multimodal(
        const std::vector<int32_t>& raw_prompt_ids,
        const std::vector<Dsv41ImageSource>& images);
    Dsv41GpuMemMargin query_gpu_mem_margin();
    Dsv41StageBreakdown query_stage_breakdown() const;
    void reset_stage_breakdown();
    void seed_synthetic_context_for_profile(int ctx_len);
    Dsv411MGateReceipt run_wave8_5_1m_e2e_gate(const std::string& nvme_tmp_dir);
    double run_profile_prefill_2048(Dsv41StageBreakdown* out_bd = nullptr, bool sync_profile = true);

    // Wave 13 / Stage I-M1 (CA-21A) Continuous B=4..8 Decode Batching entry points.
    // configure_continuous_batch starts the scheduler worker only when max_batch_slots > 1.
    void configure_continuous_batch(int max_batch_slots, bool allow_microspec2 = true);
    bool continuous_batch_enabled() const noexcept;
    std::shared_ptr<Dsv41BatchTicket> submit_batch_request(const Dsv41BatchRequest& req);
    void cancel_batch_request(const std::shared_ptr<Dsv41BatchTicket>& ticket);
    Dsv41BatchTelemetry batch_telemetry() const;
    // Stage J (CA-22): deterministic encoder-wave mode selection. The layer-major
    // L0..L19 wave engages only when the encoder region has >= 4096 unprefilled
    // tokens, --prefill-chunk tiling is 2048, and W is in 2..4 (4096..8192 tokens).
    // `max_w` is clamped to [1..4]; 1 disables the wave. Env DSV41_ENCODER_WAVE=0
    // disables it; DSV41_PREFILL_WAVE_K=1..4 overrides max_w for legacy runs.
    void set_encoder_wave_mode(bool enable, int max_w = 4, int chunk_tokens = 2048);
    // Stage J (CA-22): KDL-Koksma drafter observation enable flag (guarded include).
    void set_kdl_drafter(bool enable);
    bool kdl_drafter_enabled() const noexcept;
    // Stage J (CA-22): live wave / batch-radix / drafter telemetry snapshot.
    Dsv41StageJSpeedTelemetry stage_j_speed_telemetry() const;
    // Stage J (CA-22): deterministic host-only B-slot shared-prefix radix self-check.
    // Uses the real BatchArenaLeaseTable and radix chain hashing/lookup to measure
    // radix reuse, re-prefill tokens and exported blocks for B concurrent requests
    // sharing a prefix; asserts reuse >= 0.995 when the prefix is large enough.
    // Returns true only when the measured ratio meets the 99.5% contract.
    bool run_stage_j_batch_radix_self_check(int b_slots, int shared_prefix_tokens,
                                            int suffix_tokens,
                                            Dsv41StageJSpeedTelemetry& out_telemetry);
    // Stage J (CA-22): deterministic host-only encoder-wave selection self-check.
    // Exercises the same planner used by generate(): >=4096 encoder-unprefilled tokens
    // selects W=4 over 2048-token chunks; <4096, disabled config, DSV41_ENCODER_WAVE=0,
    // DSV41_PREFILL_WAVE_K=1 and non-2048 tiling all stay on the per-chunk path.
    bool run_stage_j_encoder_wave_self_check(Dsv41StageJSpeedTelemetry& out_telemetry);
    // Stage J (CA-22): deterministic host-only KDL-Koksma drafter hook self-check.
    // Exercises the observe-only prefill/decode hook (T=0 greedy bit-exactness + T>0
    // Koksma coupling) and asserts the counters become observable with 0 B GPU VRAM.
    bool run_stage_j_drafter_self_check(Dsv41StageJSpeedTelemetry& out_telemetry);
    // Stage K (CA-22S): 512-row fair decode yield enable flag (default on). When disabled,
    // step_prefill_chunk_locked processes the full chunk without yielding to siblings.
    void set_prefill_yield(bool enable);
    // Stage K (CA-22S): live K=4 / 8,192-token wave + 512-row yield telemetry snapshot.
    Dsv41StageKPrefillTelemetry stage_k_prefill_telemetry() const;
    // Stage L (CA-24): silicon speed configuration and live runtime telemetry.
    struct Dsv41StageLSpeedTelemetry {
        bool prefill_csr_grouped_gemm = true;
        bool prefill_async_tail_dma = true;
        bool prefill_solo_fastpath = true;
        bool radix_slab_stager_dual_dma = true;
        bool hip_graph_decode_enabled = false;
        int nvme_prefetch_workers = 8;
        int spec_burst_verify_m = 5;
        int p150_decode_experts_active = 100;
        double dev4_free_mib_live = 0.0;
        std::uint64_t tier0_hbm2_cache_bytes = 0u;
        std::uint64_t tier1_ddr4_hugepage_bytes = 0u;
        std::uint64_t radix_dma_fail_closed_events = 0u;
        std::uint64_t prefill_solo_fastpath_chunks = 0u;
        std::uint64_t fused_decode_moe_calls = 0u;
        std::uint64_t grouped_prefill_gemm_calls = 0u;
        std::uint64_t hip_graph_launches = 0u;
        std::uint64_t tier0_cache_hits = 0u;
        std::uint64_t tier0_bytes_avoided = 0u;
        std::uint64_t radix_stager_dual_runs = 0u;
        std::uint64_t nvme_prefetch_runs = 0u;
        std::uint64_t avx2_json_spans_scanned = 0u;
        std::uint64_t kdl_est_cache_hits = 0u;
        std::uint64_t kdl_est_uploads = 0u;
    };
    void set_stage_l_options(bool prefill_csr_grouped,
                             bool prefill_async_tail_dma,
                             bool prefill_solo_fastpath,
                             int nvme_prefetch_workers,
                             bool radix_dual_dma,
                             int tier0_hbm2_mb,
                             int tier1_ddr4_gb,
                             bool hip_graph_decode,
                             int microspec_m);
    void record_avx2_json_spans(std::uint64_t spans, std::uint64_t rolling_blocks = 0u);
    Dsv41StageLSpeedTelemetry stage_l_speed_telemetry() const;
    // Stage K (CA-22S): deterministic host-only fair-yield scheduler self-check. Verifies
    // the locked K=4 / 8,192-token wave default and the 512-row slice yield, then measures
    // the sibling stall in the host fair-yield model (<= 250.0 ms) against the unsliced
    // 1,048,576-token control (> 100,000 ms). Returns true only when every check passes.
    bool run_stage_k_prefill_wave_self_check(Dsv41StageKPrefillTelemetry& out_telemetry);
    Dsv41BatchSequenceHandle begin_sequence(const Dsv41BatchRequest& req);
    int step_prefill_chunk(Dsv41BatchSequenceHandle& handle, int max_chunk_tokens = 2048);
    void step_decode_coalesced(Dsv41BatchSequenceHandle* const* active_handles, int b_active,
                               bool allow_microspec2 = true);
    void finish_sequence(Dsv41BatchSequenceHandle& handle);

    // Thread-safe generation with multi-tier KV prefix reuse, strict CED prefill, and 3-stage DSpark (M=6)
    std::vector<int32_t> generate(
        const std::vector<int32_t>& prompt_ids,
        const Dsv41GenParams& params,
        TokenStreamCallback on_token,
        Dsv41GenStats& out_stats,
        ProgressCallback on_progress = nullptr,
        const std::vector<Dsv41ImageSource>* images = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    Dsv41Tokenizer tokenizer_;
    std::mutex gen_mtx_;
    bool ready_ = false;
};

}  // namespace dsv41
