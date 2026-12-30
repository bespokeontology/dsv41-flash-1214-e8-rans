# STAGE I-M2B TARGET CONTRACT (0444 ANCHOR <= 2 KB)
# Wave 13 I-M2B: CA-21S D8/mHC & CA-21A.1 B=4..8 Arena (CA-21S-A1)

## 1. Ground Truth
- Post-I-M2 `<REPO_ROOT>` on `SB-M5-P3-224G` (`--prefill-chunk 2048`, `100%` 4-bit `E8-RANS4`).
- Seal `CA-21S` (`d_d8_words` `4.0 bpw` + CSR `0` ULP + `BLA 125433` `8/8` `SEC_1_1_1_4>0` + `L4793` `mhc_fused`) & `CA-21A.1` (`arena_base_tok` CSA2/AABB128/HSI + `M=B_active` + Radix).

## 2. Literal 28-Key Schema (`iso-audit-pack/receipts/stage_i_m2b_ca21s_ca21a1_receipt.json`)
receipt_id("stage_i_m2b_ca21s_d8_coset_ca21a1_b4_arena_v2_1_0"), release_tag("v2.1.0-stage-i-m2b-ca21s-d8-coset-ca21a1-b4"), ca21s_d8_word_bits(32), ca21s_flat_plane_bpw(4.000000), ca21s_w1_w3_steps_per_lane(20), ca21s_w2_steps_per_lane(24), ca21s_vs_rans4_max_ulp_diff(0), ca21s_neg_zero_leaks(0), ca21s_mhc_pre_moe_fused_pass(true), fda_bla125433_sections_total(8), fda_bla125433_sections_positive(8), fda_bla125433_sec_1_1_1_4_margin(>=0.000480), fda_bla125433_d8_vs_rans4_max_ulp(0), venkov_e8_7design_shell1_vectors(240), ca21a1_b_max_slots(8), ca21a1_global_arena_tokens(1048576), ca21a1_csa2_cross_slot_collisions(0), ca21a1_aabb128_page_bleed_count(0), ca21a1_single_sweep_b1_vs_b4_ulp(0), ca21a1_single_sweep_b1_vs_b8_ulp(0), ca21a1_radix_prefix_restore_ulp(0), gfx906_zero_scratch_kernels_min(224), mutants_total(40), mutants_killed(40), clopper_pearson_95_lcb(0.927842), blind_referee_leak_bits(0), asan_o3_byte_identical(true), all_pass(true).

## 3. Scopes
1. `lead`: `stage_i_m2b_ca21s_ca21a1_verifier.cpp` (`-O3 == ASan`, `--blind-referee`) + `make audit-gfx906`.
2. `kernels-csa2-arena`: `mi50/dsv41_mi50_kernels.{hpp,hip}` (`arena_base_tok` CSA2/AABB128/HSI).
3. `runtime-b4-mhc`: `mi50/dsv41_runtime.{hpp,cpp}` (`L4793` `mhc_fused`, `M=B_active`, Radix) & `B=4` script.
4. `verifier`: `tools/california_statutory_verifier.cpp` (`--stage-i-m2b-receipt`, `CA-21S-A1`).
- `wait_agent(3600000)`, `bash` `"description"`, `0 todo_write`, `0 .py`, `0` bang, `0 PII`.
