# Surgical `apply_patch` Implementation Plan: Wave 13 / Stage I Milestone 2 (`CA-21B`)

## Invariant 0 — Untouched Assets (`0` Mutations)
- Canonical on-disk Dual-NVMe `BF16` Engram shards (`engram_layer_1`, `engram_layer_14`) remain read-only (`O_RDONLY`, `0` disk writes).
- `dev3` and `dev4` HBM2 allocations in `mi50/dsv41_hlut4_offload_ipc.hpp` remain untouched (`0 B` extra HBM2 on `16 GiB` cards).
- All `220/220` existing `gfx906` HIP kernels keep `ScratchSize == 0` (`0` dynamic stack arrays, `0` PCIe RMW atomics).

## Hunk Group 1 (`engram-tiers` Scope) — `Dsv41EngramEngine` & CLI `--engram-mode`

### 1A. CLI & Env Selector (`raw_bf16` | `tier0_bitexact_rans` | `tier1_e8_hifi8` | `tier2_e8_hifi6`)
- Include `"../stage_i_m2/include/dsv41_engram_e8_tiers_and_5gpu_sdma.hpp"`.
- Parse `--engram-mode` (or `DSV41_ENGRAM_MODE`, defaulting in Stage I-M2 to `tier1_e8_hifi8`, with instant `raw_bf16` and `tier0_bitexact_rans` switches).
- During `open_table_shard` / `prefault_all_tables` (`dsv41_runtime.cpp:L7480, L7581`), stream-transcode the read-only `mmap` `BF16` table across all `26` EPYC worker threads into `2 MiB AnonHugePages` (`280 B` `EngramTier1Row280` slabs for `tier1_e8_hifi8`, or `Tier0BitExactSlab` micro-blocks for `tier0_bitexact_rans`), then `posix_fadvise(..., POSIX_FADV_DONTNEED)` and `munmap` the raw `BF16` file mapping so host RAM drops immediately from `188.84 GiB` to `103.27 GiB` (`-85.57 GiB` freed).

### 1B. `O(1)` Vectorized `gather_dequant_tp3` (`dsv41_runtime.cpp:L1051-L1075`)
- In `Dsv41EngramEngine::gather_dequant_tp3`:
  - `RawBf16`: existing `512 B` `memcpy` path.
  - `Tier0BitExactRans`: `O(1)` `row_word_offsets[row]` seek + `12-bit` `rANS` exponent unpack + sign/mantissa merge (`0` ULP).
  - `Tier1E8HiFi8`: `O(1)` `row * 280ULL` byte address (`4.375` cache lines), AVX2 `unpack_e8_d8_coset_word64` (`(b7 & 0xFEu) | gf2`) across `30` `uint64_t` words + `16` `BF16` principal modes, rotated back through L2-resident per-head `U_h^T` (`256 KiB/head`) into `h_dst[0..2]`.

## Hunk Group 2 (`cold-sdma-5gpu` Scope) — `mi50/dsv41_runtime.{hpp,cpp}` & `mi50/dsv41_ddr4_avx2.{hpp,cpp}`

### 2A. `13.00 MiB/rank` Double-Buffered `TP3` `E8-RANS4` Cold SDMA Slab
- In `TpRankContext`: allocate double-buffered `uint8_t* d_cold_e8_slab[2]` backed by `2 x 6,815,744 B` (`13,631,488 B` = `13.00 MiB/rank` total) in HBM2 on `dev0..dev2` (`0 B` on `dev3/dev4`), streaming the already-unpacked `nib4 + coset + scales_u8 + sparse uint16_t outliers` TP3 sub-slice descriptors (`E8ColdSdmaProjDevice`: `rows_local = 768` for `w1/w3`, `cols_local = 768` / `n_halves = 1` for `w2`) into `launch_e8_unpacked_nib4_to_f16` + `c.rb_prefill` (matching `dev3`/`dev4` zero-copy SDMA in `mi50/dsv41_hlut4_offload_ipc.hpp`, leaving `mi50/dsv41_e8_rans4_moe_kernels.{hpp,hip}` untouched!).
- Pin `Dsv41Ddr4ColdEngine` `e8_layers_[0..39]` `2 MiB AnonHugePages` arenas once with `hipHostRegister(..., hipHostRegisterMapped | hipHostRegisterPortable)` (already active on `40/40` layers) and expose `TP3`-rank sub-slice descriptors (`rows_local = 768` for `w1/w3`, `cols_local = 768` for `w2`).

### 2B. Unlock `e8_rans4_moe_layers_all` at `dsv41_runtime.cpp:L3567` & `L3980`
- Replace `!e8_rans4_moe_layers_all` guard at `L3567` (`allow_tp3_cold_overflow`) with native `E8-RANS4` `5-GPU` Cold SDMA routing via `stage_i_m2::partition_cold_experts_5gpu(...)` when `M >= 64`.
- Dispatch `plan.dev3_unsharded_cold` and `plan.dev4_unsharded_cold` to `dev3_engine` / `dev4_engine` zero-copy `E8-RANS4` Cold SDMA, `plan.ddr4_cpu_tail_pairs` to `ddr4_engine.submit_async_bf16`, and wave-interleave `plan.tp3_sharded_cold` across `c.cold_h2d_stream` (`slot = idx & 1`) + `launch_e8_unpacked_nib4_to_f16` + `c.rb_prefill` accumulating directly into `c.d_moe_part_f32` (`0` extra `AllReduce`, `0` ULP drift).

## Hunk Group 3 (`verifier` Scope) — `tools/california_statutory_verifier.cpp` (`CA-21B`)
- Add `--stage-i-m2-receipt <path>` verifying all `26` literal `CA-21B` keys (`engram_tier1_row_stride_bytes == 280`, `engram_tier1_ddr4_freed_bytes == 91878154496`, `engram_tier0_max_ulp_diff == 0`, `iso5725_s_r_floor_pass == true`, `cold_sdma_active_gpus == 5`, `tp3_cold_sdma_slab_bytes_per_rank == 13631488`, `dev3_dev4_extra_hbm2_bytes == 0`, `cold_sdma_5gpu_vs_ref_max_ulp == 0`, `cold_prefill_5gpu_tok_per_s >= 920.0`, `mutants_killed == 36`, `blind_referee_leak_bits == 0`, `all_pass == true`).
