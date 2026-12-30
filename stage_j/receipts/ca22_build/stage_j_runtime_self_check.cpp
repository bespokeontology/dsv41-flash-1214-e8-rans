// SPDX-License-Identifier: Apache-2.0
// Stage J (CA-22) host-only runtime self-check for encoder-wave mode selection,
// B=4 batch-arena radix reuse (99.5% contract), and guarded KDL-Koksma drafter telemetry.
// Zero Python. No model inference, no GPU kernels, no live :8042 / P150 IPC contact.
#include "dsv41_runtime.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

int main() {
    dsv41::Dsv41Runtime rt;
    bool ok = true;

    // (a) Deterministic encoder-wave mode selection.
    dsv41::Dsv41StageJSpeedTelemetry wave_tele{};
    const bool wave_ok = rt.run_stage_j_encoder_wave_self_check(wave_tele);
    ok = ok && wave_ok;
    std::printf("WAVE_SELECTION_SELF_CHECK=%s max_w=%d chunk_tokens=%d window=4096..8192\n",
                wave_ok ? "PASS" : "FAIL", wave_tele.encoder_wave_max_w,
                wave_tele.encoder_wave_chunk_tokens);

    // (b) B=4 shared-prefix radix reuse measured through the real batch arena + radix chain.
    dsv41::Dsv41StageJSpeedTelemetry b4_tele{};
    const int b_slots = 4;
    const int prefix = 65536;
    const int suffix = 16;
    const bool b4_ok = rt.run_stage_j_batch_radix_self_check(b_slots, prefix, suffix, b4_tele);
    ok = ok && b4_ok;
    std::printf("B4_RADIX_SELF_CHECK=%s slots=%d prefix=%d suffix=%d "
                "reuse_ratio=%.6f reused_tokens=%llu re_prefill_tokens=%llu "
                "exported_radix_blocks=%llu total_prompt_tokens=%llu\n",
                b4_ok ? "PASS" : "FAIL", b_slots, prefix, suffix,
                b4_tele.batch_radix_reuse_ratio,
                static_cast<unsigned long long>(b4_tele.batch_radix_reused_tokens),
                static_cast<unsigned long long>(b4_tele.batch_re_prefill_tokens),
                static_cast<unsigned long long>(b4_tele.batch_exported_radix_blocks),
                static_cast<unsigned long long>(b4_tele.batch_total_prompt_tokens));

    // Negative measurement control: a short shared prefix must NOT meet 99.5% (KEEP_TOKENS=140
    // forces >=140 re-prefill tokens per request, so the ratio must be measured, not hardcoded).
    dsv41::Dsv41StageJSpeedTelemetry short_tele{};
    const bool short_ok = rt.run_stage_j_batch_radix_self_check(4, 4096, 16, short_tele);
    const bool short_control_ok = (!short_ok) && (short_tele.batch_radix_reuse_ratio < 0.995);
    ok = ok && short_control_ok;
    std::printf("B4_SHORT_PREFIX_CONTROL=%s reuse_ratio=%.6f re_prefill_tokens=%llu "
                "(expected below 0.995)\n",
                short_control_ok ? "PASS" : "FAIL", short_tele.batch_radix_reuse_ratio,
                static_cast<unsigned long long>(short_tele.batch_re_prefill_tokens));

    // (c) Guarded KDL-Koksma drafter availability and telemetry wiring.
    rt.set_kdl_drafter(true);
    const dsv41::Dsv41StageJSpeedTelemetry dr_tele = rt.stage_j_speed_telemetry();
    const bool drafter_ok = dr_tele.kdl_drafter_enabled && dr_tele.kdl_drafter_available &&
                            dr_tele.kdl_drafter_gpu_vram_bytes == 0u &&
                            dr_tele.kdl_drafter_koksma_nx_t == 1u &&
                            dr_tele.kdl_drafter_taint_exec_leaks == 0ULL;
    ok = ok && drafter_ok;
    std::printf("KDL_DRAFTER_WIRING=%s available=%d enabled=%d gpu_vram_bytes=%u "
                "koksma_nx_t=%u taint_exec_leaks=%llu lookup_us_max=%.3f\n",
                drafter_ok ? "PASS" : "FAIL", dr_tele.kdl_drafter_available ? 1 : 0,
                dr_tele.kdl_drafter_enabled ? 1 : 0, dr_tele.kdl_drafter_gpu_vram_bytes,
                dr_tele.kdl_drafter_koksma_nx_t,
                static_cast<unsigned long long>(dr_tele.kdl_drafter_taint_exec_leaks),
                dr_tele.kdl_drafter_lookup_us_max);

    // Observe-only hook self-check: T=0 greedy bit-exactness + T>0 Koksma coupling counters.
    dsv41::Dsv41StageJSpeedTelemetry hook_tele{};
    const bool hook_ok = rt.run_stage_j_drafter_self_check(hook_tele);
    ok = ok && hook_ok;
    std::printf("KDL_DRAFTER_HOOK=%s proposals=%llu t0_greedy_checks=%llu t0_ulp_mismatches=%llu "
                "koksma_couplings=%llu lookup_calls=%llu lookup_us_max=%.3f "
                "greedy_t0_bitexact=%d\n",
                hook_ok ? "PASS" : "FAIL",
                static_cast<unsigned long long>(hook_tele.kdl_drafter_drafts_proposed),
                static_cast<unsigned long long>(hook_tele.kdl_drafter_t0_greedy_checks),
                static_cast<unsigned long long>(hook_tele.kdl_drafter_t0_ulp_mismatches),
                static_cast<unsigned long long>(hook_tele.kdl_drafter_koksma_couplings),
                static_cast<unsigned long long>(hook_tele.kdl_drafter_lookup_calls),
                hook_tele.kdl_drafter_lookup_us_max,
                hook_tele.kdl_drafter_greedy_t0_bitexact ? 1 : 0);

    std::printf("STAGE_J_RUNTIME_SELF_CHECK=%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
