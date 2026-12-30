# Surgical `apply_patch` Implementation Plan: Wave 13 / Stage I Milestone 1 (`B=4..8` Continuous Decode Batching)

## Invariant 0 — Files Left Completely Untouched (`0` Diffs)
- `mi50/dsv41_ddr4_avx2.cpp` & `mi50/dsv41_ddr4_avx2.hpp`: `Dsv41Ddr4ColdEngine` already reads `M = int(s->rows)` (`1 <= M <= 64`) and deduplicates `UniqueColdGroup` across all `M * 6` routed pairs (`L1538-L1612`, `L1805-L1920`).
- `mi50/dsv41_hlut4_offload_ipc.hpp`: `Hlut4OffloadEngine::process_fast_slot` (`L1032-L1121`) already services `1 <= M <= 64` rows on `dev3` and `dev4` with `0 B` extra HBM2.
- `mi50/dsv41_e8_rans4_moe_kernels.hpp`: `launch_e8_rans4_moe_grouped` (`L57-L78`) already groups `M` rows in `[4096, 24]` pre-allocated scratch.

## Hunk Group 1 (`runtime-attn` Scope) — `mi50/dsv41_runtime.hpp` & `mi50/dsv41_runtime.cpp`

### 1A. `TpRankContext` Banked SWA + `r=2` State & `160 B` `BatchDecodeSlotDesc` (`dsv41_runtime.cpp:L382-L407`, `L1684-L1712`)
- Include `"../stage_i_m1/include/dsv41_continuous_batch_scheduler.hpp"`.
- In `TpRankContext`:
  - Add `uint16_t* d_win_kv_bank_slab = nullptr;` (`7 * kWinKvSlabElems` `BF16` for slots `1..7`; slot `0` aliases existing `d_win_kv_slab`).
  - Add `uint16_t* d_win_kv_slot[batch::kMaxBatchSlots][kTotalBlocks]{};`.
  - Add `float* d_comp_kv_state_bank_slab = nullptr;` (`7 * kCompStateSlabElems` `F32` for slots `1..7`; slot `0` aliases existing `d_comp_kv_state_slab`).
  - Add `batch::BatchDecodeSlotDesc* d_batch_slot_desc = nullptr;` (`8` descriptors = `160 B` in HBM2).
- Keep all `220/220` existing `gfx906` kernels at `ScratchSize == 0` (`VGPR <= 256`, `SGPR <= 102`, `0` dynamic stack arrays).

### 1B. Per-Slot `4`-Gram Engram Hash Gather (`dsv41_runtime.cpp:L4529-L4557`)
- When `batch_slot_descs not_eq nullptr` (`B_active in 1..8`), invoke `batch::EngramBatch4GramPacker::extract_from_history` per active slot `m in 0..B_active-1` and populate `engram_hashes_buf[m * 24 + h]` via `engram_cpu.compute_hashes_from_4grams(...)`, bypassing the single-sequence `engram_anchor_pos` shortcut when `B_active > 1`.

### 1C. Batched Arena-Isolated `forward_backbone_attention` (`dsv41_runtime.cpp:L2236-L2738`)
- Keep `qkv_a`, `wq_b`, `wo_a`, `wo_b`, and `all_reduce_tp3_f32_mhc_fused` (`M = B_active <= 8`) running as a **single** batched `M`-row launch across `TP3`.
- When `d_batch_slot_desc not_eq nullptr`:
  1. `launch_split_qkv_norm_rope_quant` & `launch_inv_rope_tail64_quant_ue8m0_32` read `pos = d_batch_slot_desc[m].pos` per row `m` instead of `start_pos + m`.
  2. `r=2` (`l in {2, 8, 14}`) and `r=1` (`l == 20`) compressor / `d_index_k` / `AABB128` updates address `arena_slot = (desc[m].arena_base_tok + desc[m].pos) / ratio` and `d_comp_kv_state_slot[desc[m].slot_id][r2_idx]`.
  3. `HSI 32-Head Top-512` restricts row `m`'s candidate `AABB128` pages strictly to `[arena_page_begin(m), arena_page_begin(m) + valid_pages(m))`, and `launch_sparse_attn` + `write_ring_window_gpu` bind row `m` to `d_win_kv_slot[desc[m].slot_id][l]` with `swa_floor = desc[m].swa_floor`.

### 1D. Step-Granular Runtime Entry Points (`dsv41_runtime.hpp` & `dsv41_runtime.cpp:L9646`)
- Expose `BatchSequenceHandle begin_sequence(...)`, `int step_prefill_chunk(BatchSequenceHandle&, int max_chunk_tokens = 512)`, `void step_decode_coalesced(BatchSequenceHandle* const* active_handles, int b_active, bool allow_micro_spec2)`, and `void finish_sequence(BatchSequenceHandle&)`.
- Preserve `Dsv41Runtime::generate(...)` as a backwards-compatible wrapper that submits a single `BatchSeqTicket` through `Dsv41ContinuousBatchScheduler` so CLI benchmarks and `dsv41_fe` share one codepath.

## Hunk Group 2 (`scheduler-fe` Scope) — `mi50/dsv41_fe.cpp`
- Instantiate `Dsv41ContinuousBatchScheduler` (`--max-batch-size 4` default for `262,144`-tok per-stream `:3081` Agent Teamwork arenas, `--max-batch-size 8` opt-in for `131,072`-tok `8`-stream arenas, `--batch-microspec2 1` default).
- In `/v1/chat/completions`, enqueue a `BatchSeqTicket` with the stream's non-blocking SSE chunk queue and wait on the per-ticket `std::condition_variable` (never locking `gen_mtx_` in HTTP worker threads), streaming SSE chunks as each coalesced `M = B_active` decode tick completes and releasing the `BatchArenaLeaseTable` slot in an RAII guard on `kEos`, `max_tokens`, or socket close.
- Expose live batch telemetry counters (`batch_active_slots`, `batch_coalesced_steps`, `batch_mean_width`, `batch_arena_cap_tok`) in `/health` and `[FE-REQ-DONE]`.

## Hunk Group 3 (`verifier` Scope) — `tools/california_statutory_verifier.cpp`
- Add `--stage-i-m1-receipt` (`CA-21A`) verifying all `24/24` keys of `iso-audit-pack/receipts/stage_i_m1_continuous_batch_receipt.json` (`cross_slot_page_overlaps == 0`, `b1_vs_b4_max_ulp_diff == 0`, `b1_vs_b8_max_ulp_diff == 0`, `permutation_invariance_max_ulp == 0`, `mutants_killed == 32`, `clopper_pearson_95_lcb >= 0.9106`, `asan_o3_byte_identical == true`, `all_pass == true`).
