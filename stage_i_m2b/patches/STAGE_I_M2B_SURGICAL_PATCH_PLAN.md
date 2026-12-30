# Surgical `apply_patch` Implementation Plan: Wave 13 / Stage I Milestone 2B (`CA-21S-A1`)

## Invariant 0 — Protected Files & Runtime Safety Rules
- Leave `mi50/dsv41_e8_rans4_moe_kernels.hpp`, `mi50/dsv41_e8_rans4_moe_kernels.hip` (`CA-21S` commit `e8e3e10`), `mi50/dsv41_ddr4_avx2.{hpp,cpp}`, and `mi50/dsv41_hlut4_offload_ipc.hpp` untouched unless a `const` getter is strictly required.
- Preserve `--prefill-chunk 2048` (never `4096`, per `GEMINI.md v2.7` Section 1.2) in `scripts/start_dsv41_stage_h2_native_e8_rans4_fe.sh`.
- Maintain `ScratchSize == 0` (`VGPR <= 256`, `SGPR <= 102`, `0` dynamic stack arrays, `0` PCIe RMW atomics) across all `>= 224` `gfx906` HIP kernels (`make audit-gfx906`).
- Do not overwrite `bin/dsv41_fe` or restart `:8042` while the `:3081` turn is active; link to `/dev/shm/dsv41_fe_stage_i_m2b` during verification so Neon performs the clean between-turn hot-swap.

## Hunk Group 1 (`kernels-csa2-arena` Scope) — `mi50/dsv41_mi50_kernels.hpp` & `mi50/dsv41_mi50_kernels.hip`

### 1A. Per-Row `BatchDecodeSlotDesc` Pointer on RoPE, CSA2 Compressor, Indexer-K, AABB128, & Sparse Attention Launchers
- Forward-declare or include `"../stage_i_m1/include/dsv41_continuous_batch_scheduler.hpp"` (`dsv41::batch::BatchDecodeSlotDesc`) in `mi50/dsv41_mi50_kernels.hpp`.
- Append defaulted `const dsv41::batch::BatchDecodeSlotDesc* d_slot_desc = nullptr` to:
  1. `launch_split_qkv_norm_rope_quant` & `launch_rope_tail64_bf16` & `launch_inv_rope_tail64_quant_ue8m0_32`: when `d_slot_desc not_eq nullptr`, row `m` reads logical RoPE position `d_slot_desc[m].pos` instead of `start_pos + m`.
  2. `r=2` (`l in {2, 8, 14}`) and `r=1` (`l == 20`) global compressed-KV write kernels, `d_index_k` quant/store kernels, and incremental `AABB128` (`128` compressed slots/page) min/max update kernels: when `d_slot_desc not_eq nullptr`, row `m` reads `g_tok = d_slot_desc[m].arena_base_tok + d_slot_desc[m].pos`, reads/updates `d_comp_kv_state_slot[d_slot_desc[m].slot_id][r2_idx]`, and writes global slot `g_tok / ratio` and page `(g_tok / ratio) / 128`.
  3. `HSI 32-Head Top-512` page scorer (`k_ik_score_pages_32h_fast` / `k_ik_score_pages_32h_direct`) and `launch_sparse_attn` + `write_ring_window_gpu`: when `d_slot_desc not_eq nullptr`, restrict row `m`'s candidate `AABB128` page scan strictly to `[ (desc[m].arena_base_tok / ratio) / 128, ((desc[m].arena_base_tok + desc[m].pos + 1) / ratio + 127) / 128 )` and bind SWA reads/writes to `d_win_kv_slot[desc[m].slot_id][l]` with `swa_floor = desc[m].swa_floor`.
- Verify `hipcc` compilation to `/dev/shm/dsv41_mi50_kernels_m2b.o` (`exit 0`, `0` warnings) and confirm `ScratchSize == 0` across every kernel.

## Hunk Group 2 (`runtime-b4-mhc` Scope) — `mi50/dsv41_runtime.{hpp,cpp}`, `mi50/dsv41_fe.cpp`, & `scripts/start_dsv41_stage_h2_native_e8_rans4_fe.sh`

### 2A. Re-Enable Fused Pre-MoE Input Conditioning (`dsv41_runtime.cpp:L4793`)
- At the attention-to-MoE handoff (`launch_all_reduce_tp3_f32_mhc_fused`), remove the `e8_rans4_moe_layers_all ? nullptr : ...` bypass so `use_mhc_fuse` fuses pre-MoE RMSNorm conditioning directly into the `TP3` `AllReduce + mHC` kernel for `E8-RANS4` / `CA-21S` layers (`0` standalone pre-MoE conditioning launches, `0 ULP` BF16 RNE parity).

### 2B. Wire `c.d_batch_slot_desc` & True Single-Sweep `M = B_active` in `step_decode_coalesced_locked`
- Pass `batch_active_descs_on_device ? c.d_batch_slot_desc : nullptr` into `forward_backbone_attention` (`dsv41_runtime.cpp:L2237-L2738`).
- In `step_decode_coalesced_locked`, replace the per-row `M = 1` loop with a single batched `M = B_active` (`1 <= M <= 8`) forward pass (and `2`-token per-slot micro-speculation verify `M = 2 * B_active <= 8` when `allow_microspec2 && B_active <= 4`), gathering per-slot `4`-gram `Engram` hashes in one `24 * M` batch and sampling each active slot independently.

### 2C. Per-Slot Radix / NVMe `.kvblk` Prefix Restore & `B = 4` Startup Script
- In `begin_sequence_locked`, look up matching `128`-token Radix / NVMe `.kvblk` prefix blocks and restore global CSA2 compressed KV + `d_index_k` + `AABB128` pages into `[handle.arena_base_tok, handle.arena_base_tok + prefix_toks)` and SWA tail into `d_win_kv_slot[handle.slot_id]` (`0` cross-slot invalidation when `slot_id > 0`).
- Update `scripts/start_dsv41_stage_h2_native_e8_rans4_fe.sh` default batch flag from `--max-batch-size 1` to `--max-batch-size ${DSV41_MAX_BATCH_SIZE:-4} --batch-microspec2 ${DSV41_BATCH_MICROSPEC2:-1}` while keeping `--prefill-chunk 2048` intact.

## Hunk Group 3 (`verifier` Scope) — `tools/california_statutory_verifier.cpp`

### 3A. Add `--stage-i-m2b-receipt <path>` & Gate `CA-21S-A1-STAGE-I-M2B-D8-ARENA`
- Add strict flat `28`-key `JsonReader` audit `audit_stage_i_m2b_receipt()` checking all `28` scalar keys (`34` checks total: schema bounds, `ca21s_vs_rans4_max_ulp_diff == 0`, `ca21s_neg_zero_leaks == 0`, `ca21s_mhc_pre_moe_fused_pass == true`, `fda_bla125433_sections_positive == 8`, `fda_bla125433_sec_1_1_1_4_margin >= 0.000480`, `fda_bla125433_d8_vs_rans4_max_ulp == 0`, `venkov_e8_7design_shell1_vectors == 240`, `ca21a1_csa2_cross_slot_collisions == 0`, `ca21a1_aabb128_page_bleed_count == 0`, `ca21a1_single_sweep_b1_vs_b4_ulp == 0`, `ca21a1_single_sweep_b1_vs_b8_ulp == 0`, `ca21a1_radix_prefix_restore_ulp == 0`, `gfx906_zero_scratch_kernels_min >= 224`, `mutants_total == 40`, `mutants_killed == 40`, `clopper_pearson_95_lcb`, `blind_referee_leak_bits == 0`, `asan_o3_byte_identical == true`, `all_pass == true`).
- Generate `12` tampered control receipts under `stage_i_m2b/receipts/verifier/controls/` and verify all `12/12` fail closed with `exit 1` (`missing arg` -> `exit 2`, backward-compatible `0`-diff output when `--stage-i-m2b-receipt` is omitted).
