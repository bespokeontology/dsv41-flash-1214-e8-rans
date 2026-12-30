# STAGE I-M2 TARGET CONTRACT (0444 ANCHOR <= 2 KB)
# Wave 13 / Stage I Milestone 2: Engram E8-HiFi8 + 5-GPU Cold SDMA (CA-21B)

## 1. Ground Truth & Isolation
- Post-I-M1 `<REPO_ROOT>` on `SB-M5-P3-224G`; `0` edits to on-disk HF `BF16` Engram (`202,765,582,336 B`); in-RAM `tier1_e8_hifi8` (`280 B` `O(1)`, `-85.57 GiB`) + `tier0_bitexact_rans` (`0` ULP) + `13.00 MiB/rank` (`13,631,488 B`) `TP3` Cold SDMA (`0 B` `dev3/dev4`).

## 2. Literal 26-Key Schema (`iso-audit-pack/receipts/stage_i_m2_engram_sdma_receipt.json`)
receipt_id("stage_i_m2_engram_e8_hifi8_5gpu_sdma_v2_1_0_m2"), release_tag("v2.1.0-stage-i-m2-engram-e8-hifi8-5gpu-sdma"), engram_raw_bf16_bytes(202765582336), engram_tier0_rans_bytes(<=137500000000), engram_tier1_e8_hifi8_bytes(110887427840), engram_tier1_ddr4_freed_bytes(91878154496), engram_tier1_row_stride_bytes(280), engram_tier1_bpw(8.750000), engram_tier1_gather_speedup_x(1.828571), engram_tier0_max_ulp_diff(0), engram_tier1_cos_similarity(>=0.999996), engram_tier1_one_minus_cos(<=0.0000035), iso5725_s_r_floor_pass(true), e8_d8_coset_64b_bijection_pass(true), cold_sdma_active_gpus(5), tp3_cold_sdma_slab_bytes_per_rank(13631488), dev3_dev4_extra_hbm2_bytes(0), cold_sdma_5gpu_vs_ref_max_ulp(0), cold_sdma_agg_wire_gbps(66.000000), cold_prefill_5gpu_tok_per_s(>=920.0), mutants_total(36), mutants_killed(36), clopper_pearson_95_lcb(0.920153), blind_referee_leak_bits(0), asan_o3_byte_identical(true), all_pass(true).

## 3. Disjoint Scopes
1. `lead`: `stage_i_m2_engram_sdma_verifier.cpp` (`-O3 == ASan`, `--blind-referee`) + `make audit-gfx906`.
2. `engram-tiers`: `apply_patch` `Dsv41EngramEngine` (`--engram-mode`).
3. `cold-sdma-5gpu`: `apply_patch` `mi50/dsv41_runtime.{hpp,cpp}` (`L3459` `5-GPU` Cold SDMA + `13 MiB/rank` `TP3`).
4. `verifier`: `apply_patch` `tools/california_statutory_verifier.cpp` (`--stage-i-m2-receipt`, `CA-21B`).
- `wait_agent(3600000)`, non-empty `bash` `"description"`, `0 todo_write`, `0 .py`, `0` bang, `0 PII`.
