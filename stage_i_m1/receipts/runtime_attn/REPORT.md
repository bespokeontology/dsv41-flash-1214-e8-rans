# Wave 13 / Stage I-M1 (CA-21A) runtime-attn receipt

## Scope
- Changed only `mi50/dsv41_runtime.hpp` and `mi50/dsv41_runtime.cpp`.
- 26 surgical source `apply_patch` calls (final diff: 21 hunks total, 3 in the header, 18 in the cpp).
- No edits to `mi50/dsv41_fe.cpp`, `tools/california_statutory_verifier.cpp`, `mi50/Makefile`,
  `mi50/dsv41_ddr4_avx2.*`, `mi50/dsv41_hlut4_offload_ipc.hpp`, or any kernel file.
- `git diff --name-only` also lists `mi50/dsv41_fe.cpp` and `tools/california_statutory_verifier.cpp`;
  those are teammate edits, not runtime-attn edits.

## Compile check
- Command: `g++ -O3 -std=c++17 -march=znver2 -mavx2 -mfma -mf16c -fopenmp -pthread -fPIE
  -Wall -Wextra -Werror -Wno-unused-parameter -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include
  -Imi50 -Isrc -Ip150 -I. -c dsv41_runtime.cpp -o /dev/shm/runtime_attn.o` from `mi50/`.
- Exit code: 0. Log: `stage_i_m1/receipts/runtime_attn/compile.log`.
- Syntax-only pass with the same flags: exit 0, log `syntax.log`.

## Public symbols added in `dsv41_runtime.hpp`
- `Dsv41BatchRequest`, `Dsv41BatchTicket`, `Dsv41BatchTelemetry`, `Dsv41BatchSequenceHandle`.
- `Dsv41Runtime::configure_continuous_batch`, `continuous_batch_enabled`,
  `submit_batch_request`, `cancel_batch_request`, `batch_telemetry`,
  `begin_sequence`, `step_prefill_chunk`, `step_decode_coalesced`, `finish_sequence`.
- Includes `../stage_i_m1/include/dsv41_continuous_batch_scheduler.hpp`, `<deque>`,
  `<condition_variable>`, `<array>`, `<random>`.

## Memory math (per TP3 rank, TP0..TP2 only)
- 7 additional SWA banks: `7 * 43 * 128 * 512 * 2 = 39,452,672 B`.
- 7 additional r=2 state banks: `7 * 3 * 4 * 512 * 4 = 172,032 B`.
- Bank total: `39,624,704 B` (matches `tp3_extra_hbm2_bytes_per_rank`).
- 8 decode descriptors: `8 * 20 B = 160 B`.
- Grand total new TP3 HBM2: `39,624,864 B`; dev3/dev4 delta: `0 B`.
- Slot 0 aliases existing `d_win_kv_slab` and `d_comp_kv_state_slab`.
- All new buffers use `alloc_gpu_buf` and are freed by the existing `device_allocs` teardown.

## Implemented at the runtime/state layer
- Per-slot SWA bank selection (`d_win_kv_slot[slot][l]`) in sparse attention and
  `write_ring_window_gpu`; per-slot r=2 compressor state selection in
  `forward_backbone_attention`.
- 160 B per-row descriptor upload (`pos`, `arena_base_tok`, `arena_cap_tok`, `swa_floor`, `slot_id`).
- `BatchArenaLeaseTable` driven by `--max-batch-size` (supports b_max 1, 2, 4, 8; 4 and 8 are the
  contract targets).
- Scheduler worker thread started only for `max_batch_slots > 1`; admission queue, per-ticket cv,
  <= 512-token prefill chunks, coalesced decode ticks, cancellation, slot release, telemetry.
- Per-slot `cached_tokens`, `win_valid_from_20_39`, `mtp_window_seeded`, radix export key, and
  engram 4-gram tail snapshot/restore around each row.
- Per-slot 4-gram isolation: for B_active > 1, `EngramBatch4GramPacker::extract_from_history` +
  `compute_hashes_batched` compute the per-row packer hashes in `step_decode_coalesced_locked` and
  the M=1 no-table engram hash branch consumes those hashes; when Engram tables are resident the
  exact `Dsv41EngramEngine::compute_hashes` path runs with the per-slot seq_cache tail restored.
  B_active == 1 keeps the legacy engram hash path.
- `generate()` keeps its existing B=1 codepath and additionally takes `batch_exec_mtx` so a
  concurrent scheduler tick cannot mutate GPU state underneath it.

## Deferred / honest limitations
- Global CSA2 compressed KV / Indexer K / AABB128 arena base addressing still uses logical
  `start_pos`; shifting those kernels to `arena_base_tok` requires kernel changes that are out of
  scope for Hunk Group 1. Cross-slot global-KV isolation is therefore not yet enforced by the
  compressor/indexer kernels. The per-slot SWA banks, r=2 state banks, descriptors, and lease table
  are in place for the follow-on kernel pass.
- `step_decode_coalesced` calls `select_per_slot_verify_rows` for the adaptive wave budget but
  executes the existing M=1 forward machinery once per row inside one coalesced tick. Kernel-level
  single-sweep M-row execution and per-slot micro-speculation (DSpark/LZ verify) are deferred.
- Batch requests are text-only; multimodal requests are rejected by `begin_sequence` and
  `submit_batch_request` returns nullptr so FE falls back to `generate()`.
- Multi-tier radix/NVMe prefix reuse is not used by the batch path; batch ticks invalidate the
  legacy single-sequence prefix state because global KV/SWA bank 0 are shared.

## Risks
- If a slot is admitted at logical position 0 while another slot holds a different sequence at the
  same logical positions, the shared global CSA2 KV slots collide until kernel-level arena offset
  addressing lands. B=1 parity is preserved by construction because each row executes the same M=1
  forward path; B>1 global-KV isolation is the main deferred risk.
- `reset_session_cache` and `clear_all_caches` no-op while batch slots are active to avoid tearing
  down shared GPU KV under live slots.
