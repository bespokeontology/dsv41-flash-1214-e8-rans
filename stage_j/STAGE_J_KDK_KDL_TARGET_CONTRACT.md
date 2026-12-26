# STAGE J TARGET CONTRACT (0444 <= 2 KB)
# Branch stage-j-kdk-kdl-speed: KDL-Koksma Drafter, 0-ULP v_perm_b32 FP8 & 8K Wave (CA-22)

## 1. Scope
- Above immutable `v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl` (`0d83d40`); 100% 4-bit `E8-RANS4` (`hlut4=0`, `wht128=0`, `8/8` `BLA 125433`, `23-ISO`, cluster-level `N_clusters` independence).

## 2. 28-Key Schema (`iso-audit-pack/receipts/stage_j_kdk_kdl_speed_receipt.json`)
receipt_id("stage_j_kdk_kdl_speed_ca22_v2_2_0"), branch("stage-j-kdk-kdl-speed"), base_tag("v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl"), kdl_drafter_gpu_vram_bytes(0), kdl_drafter_taint_exec_leaks(0), kdl_drafter_deflated_suppression_ok(true), kdl_drafter_greedy_t0_bitexact(true), kdl_drafter_koksma_nx_t(1), kdl_drafter_lookup_us_max(15.0), kdl_drafter_mutants_total(40), kdl_drafter_mutants_killed(40), kdl_drafter_clopper_pearson_lcb95(0.927842), fp8_e4m3_finite_bytes_verified(254), fp8_e4m3_perm_ulp_max(0), fp8_e4m3_epilogue_scale_factor(256.0), fp8_wilkinson_bound_preserved(true), encoder_wave_max_w(4), encoder_wave_chunk_tokens(2048), batch_radix_v3_export_wired(true), batch_ced_compact140_wired(true), gfx906_nonzero_scratch_kernels(0), gfx906_pcie_rmw_atomics(0), lean4_theorems_proved(4), lean4_sorry_count(0), nanoda_independent_replay_pass(true), fda_bla125433_positive_sections(8), asan_o3_byte_identical(true), all_pass(true).

## 3. Streams
1. `lead`: receipt, `audit-gfx906`, `iso-evidence` (`27/27`), `10/10` gate, `FIPS 205`.
2. `kdl-koksma-drafter`: `dsv41_kdl_kolmogorov_drafter.hpp`, `Solution.lean` + `nanoda`, `stage_j_kdl_koksma_drafter_verifier.cpp` (`40/40`).
3. `fp8-perm-dumitrescu`: `stage_j_fp8_perm_wilkinson_verifier.cpp`, `dsv41_mi50_kernels.hip` (`v_perm_b32`, `ScratchSize==0`).
4. `encoder-wave-ca22`: `dsv41_runtime.{hpp,cpp}` (`8K` wave + `B=4` radix export + `CED`), `california_statutory_verifier.cpp` (`CA-22`).
