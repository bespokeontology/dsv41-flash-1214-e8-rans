// SPDX-License-Identifier: Apache-2.0
// Stage K (CA-22S) host-only runtime self-check for the locked K=4 / 8,192-token
// encoder wave default and the 512-row fair decode yield, plus Stage J regression
// checks. Zero Python. No model inference, no GPU kernels, no live daemon contact.
#include "dsv41_runtime.hpp"

#include <cstdio>
#include <string>

int main() {
    dsv41::Dsv41Runtime rt;
    bool ok = true;

    // (a) Stage K locked K=4 / 8,192-token wave + 512-row fair decode-yield self-check.
    dsv41::Dsv41StageKPrefillTelemetry tele{};
    const bool k_ok = rt.run_stage_k_prefill_wave_self_check(tele);
    ok = ok && k_ok;
    std::printf("PREFILL_WAVE_SELF_CHECK=%s k=%d span=%d chunk=%d slices_per_wave=%llu "
                "slice_rows=%d slices=%llu decode_steps=%llu stall_max_ms=%.3f "
                "unsliced_control_ms=%.3f budget_ms=%.3f within_budget=%d control_over_100000=%d\n",
                k_ok ? "PASS" : "FAIL", tele.prefill_wave_selected_k,
                tele.prefill_wave_selected_span_tokens, tele.prefill_wave_chunk_tokens,
                static_cast<unsigned long long>(tele.prefill_wave_slices_per_wave),
                tele.prefill_yield_slice_rows,
                static_cast<unsigned long long>(tele.prefill_slices_simulated),
                static_cast<unsigned long long>(tele.prefill_yield_decode_steps_simulated),
                tele.prefill_sibling_stall_max_ms,
                tele.prefill_sibling_stall_unsliced_control_ms,
                tele.prefill_sibling_stall_budget_ms,
                tele.prefill_sibling_stall_within_budget ? 1 : 0,
                tele.prefill_unsliced_control_over_100000_ms ? 1 : 0);

    // (b) Live wiring telemetry: constants + yield flag observed from the runtime.
    const dsv41::Dsv41StageKPrefillTelemetry live = rt.stage_k_prefill_telemetry();
    const bool live_ok = live.prefill_yield_wired && live.prefill_yield_enabled &&
                         live.prefill_wave_k_default == 4 &&
                         live.prefill_wave_span_tokens == 8192 &&
                         live.prefill_yield_slice_rows == 512 &&
                         live.prefill_sibling_stall_budget_ms == 250.0 &&
                         live.prefill_wave_max_w == 4;
    ok = ok && live_ok;
    std::printf("PREFILL_WAVE_WIRING=%s wired=%d enabled=%d k=%d span=%d slice_rows=%d "
                "budget_ms=%.3f wave_max_w=%d live_stall_max_ms=%.3f\n",
                live_ok ? "PASS" : "FAIL", live.prefill_yield_wired ? 1 : 0,
                live.prefill_yield_enabled ? 1 : 0, live.prefill_wave_k_default,
                live.prefill_wave_span_tokens, live.prefill_yield_slice_rows,
                live.prefill_sibling_stall_budget_ms, live.prefill_wave_max_w,
                live.prefill_sibling_stall_live_max_ms);

    // (c) Yield enable/disable toggle control.
    rt.set_prefill_yield(false);
    const dsv41::Dsv41StageKPrefillTelemetry off = rt.stage_k_prefill_telemetry();
    rt.set_prefill_yield(true);
    const dsv41::Dsv41StageKPrefillTelemetry on = rt.stage_k_prefill_telemetry();
    const bool toggle_ok = (not off.prefill_yield_enabled) && on.prefill_yield_enabled;
    ok = ok && toggle_ok;
    std::printf("PREFILL_YIELD_TOGGLE=%s disabled_seen=%d reenabled_seen=%d\n",
                toggle_ok ? "PASS" : "FAIL", off.prefill_yield_enabled ? 1 : 0,
                on.prefill_yield_enabled ? 1 : 0);

    // (d) Stage J regression: wave selection, B=4 radix reuse, KDL drafter hook.
    dsv41::Dsv41StageJSpeedTelemetry wave_tele{};
    const bool wave_ok = rt.run_stage_j_encoder_wave_self_check(wave_tele);
    ok = ok && wave_ok;
    std::printf("STAGE_J_WAVE_SELECTION=%s max_w=%d chunk_tokens=%d\n",
                wave_ok ? "PASS" : "FAIL", wave_tele.encoder_wave_max_w,
                wave_tele.encoder_wave_chunk_tokens);

    dsv41::Dsv41StageJSpeedTelemetry b4_tele{};
    const bool b4_ok = rt.run_stage_j_batch_radix_self_check(4, 65536, 16, b4_tele);
    ok = ok && b4_ok;
    std::printf("STAGE_J_B4_RADIX=%s slots=4 prefix=65536 suffix=16 reuse_ratio=%.6f "
                "reused_tokens=%llu re_prefill_tokens=%llu exported_radix_blocks=%llu\n",
                b4_ok ? "PASS" : "FAIL", b4_tele.batch_radix_reuse_ratio,
                static_cast<unsigned long long>(b4_tele.batch_radix_reused_tokens),
                static_cast<unsigned long long>(b4_tele.batch_re_prefill_tokens),
                static_cast<unsigned long long>(b4_tele.batch_exported_radix_blocks));

    rt.set_kdl_drafter(true);
    dsv41::Dsv41StageJSpeedTelemetry dr_tele{};
    const bool dr_ok = rt.run_stage_j_drafter_self_check(dr_tele);
    ok = ok && dr_ok;
    std::printf("STAGE_J_KDL_DRAFTER_HOOK=%s proposals=%llu t0_greedy_checks=%llu "
                "t0_ulp_mismatches=%llu koksma_couplings=%llu greedy_t0_bitexact=%d\n",
                dr_ok ? "PASS" : "FAIL",
                static_cast<unsigned long long>(dr_tele.kdl_drafter_drafts_proposed),
                static_cast<unsigned long long>(dr_tele.kdl_drafter_t0_greedy_checks),
                static_cast<unsigned long long>(dr_tele.kdl_drafter_t0_ulp_mismatches),
                static_cast<unsigned long long>(dr_tele.kdl_drafter_koksma_couplings),
                dr_tele.kdl_drafter_greedy_t0_bitexact ? 1 : 0);

    std::printf("STAGE_J_REGRESSION=%s\n", (wave_ok && b4_ok && dr_ok) ? "PASS" : "FAIL");
    std::printf("STAGE_K_RUNTIME_SELF_CHECK=%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
