# STAGE I-M1 TARGET CONTRACT (0444 ANCHOR <= 2 KB)
# Wave 13 / Stage I Milestone 1: B=4..8 Continuous Decode Batching (CA-21A)

## 1. Ground Truth & Isolation
- Target: post-H-NX `<REPO_ROOT>` on `SB-M5-P3-224G` (`5x MI50` + `3x P150A` + `26c EPYC 7542 DDR4`).
- `0` edits to `dsv41_ddr4_avx2.cpp` or `dsv41_hlut4_offload_ipc.hpp` (`1<=M<=64` native); `1,048,576`-tok global KV sliced into `256`-tok `Box3D` leases (`+37.79 MiB/rank` `TP3` SWA+r2 bank; `0 B` `dev3/dev4` delta).

## 2. Literal 24-Key Flat JSON Schema (`iso-audit-pack/receipts/stage_i_m1_continuous_batch_receipt.json`)
receipt_id("stage_i_m1_continuous_batch_v2_1_0_m1"), release_tag("v2.1.0-stage-i-m1-b4-b8-continuous-batch"), b_max_slots(8), active_arena_tokens_total(1048576), b4_per_slot_max_context(262144), b8_per_slot_max_context(131072), tp3_extra_hbm2_bytes_per_rank(39624704), dev3_dev4_extra_hbm2_bytes(0), cross_slot_page_overlaps(0), b1_vs_b4_max_ulp_diff(0), b1_vs_b8_max_ulp_diff(0), permutation_invariance_max_ulp(0), engram_4gram_isolation_pass(true), five_tier_moe_single_sweep_pass(true), fifo_b1_wait_to_service_ratio(>=3.0), batched_b4_wait_to_service_ratio(<=1.08), batched_b4_wall_speedup_x(>=2.90), batched_b4_agg_tok_per_s(>=90.0), batched_b4_microspec2_agg_tok_per_s(>=125.0), mutants_total(32), mutants_killed(32), clopper_pearson_95_lcb(0.910632), asan_o3_byte_identical(true), all_pass(true).

## 3. Disjoint Scopes & Rules
1. `lead`: `stage_i_m1/tools/stage_i_m1_batch_scheduler_verifier.cpp` (`-O3 == ASan/UBSan`, `ulimit -s 8192`) + `make audit-gfx906` (`220/220`).
2. `runtime-attn`: `apply_patch` `mi50/dsv41_runtime.{hpp,cpp}` (`BatchDecodeSlotDesc[8]`, SWA/r2 banks, `compute_hashes_batched`).
3. `scheduler-fe`: `apply_patch` `mi50/dsv41_fe.cpp` (`Dsv41ContinuousBatchScheduler` replacing request-lifetime `gen_mtx_`).
4. `verifier`: `apply_patch` `tools/california_statutory_verifier.cpp` (`--stage-i-m1-receipt`, `CA-21A`).
- `wait_agent(3600000)`, non-empty `bash` `"description"`, `0 todo_write`, `0 .py`, `0` bang, `0 PII`.
