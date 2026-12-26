# STAGE K TARGET CONTRACT (0444 <= 2 KB)
# Branch stage-k-1m-flat-speed-spine: 1M+ Ingest, Prefill & Decode Speed Spine (CA-22S)

## 1. Locks
- Above `stage-j-kdk-kdl-speed` (`CA-22`) on `SB-M5-P3-224G`; `0` `.py`, `-std=c++17 -Wall -Wextra -Werror -ffp-contract=off`, `-O3 == ASan/UBSan` (`ulimit -s 8192`), `E8-RANS4` (`hlut4=0`, `wht128=0`, `8/8` `BLA 125433`, `23-ISO`).
- `lead` parks on `wait_agent(3600000)` (`0` `bash` polling).

## 2. 28-Key Schema (`iso-audit-pack/receipts/stage_k_1m_flat_speed_spine_receipt.json`)
receipt_id("stage_k_1m_flat_speed_spine_ca22s_v2_2_1"), branch("stage-k-1m-flat-speed-spine"), base_branch("stage-j-kdk-kdl-speed"), fp8_perm_unpack_default_enabled(true), radix_burst_coalesced_max_blocks(64), radix_per_run_fences_only(true), radix_roundtrip_bit_diffs(0), context_ingest_ddr4_tok_per_s(double), context_ingest_nvme_tok_per_s(double), prefill_wave_k_default(4), prefill_wave_span_tokens(8192), prefill_yield_slice_rows(512), prefill_sibling_stall_max_ms(double), tier0_fp8_hot_cache_ulp_drift(0), tier0_fp8_hot_cache_hit_rate(double), spec_burst_verify_m(4), spec_greedy_t0_bitexact(true), decode_1m_active_kv_bounded_o1(true), decode_1m_vs_64k_retention_ratio(double), lead_zero_polling_wait_agent(true), gfx906_nonzero_scratch_kernels(0), gfx906_pcie_rmw_atomics(0), lean4_theorems_proved(4), lean4_sorry_count(0), nanoda_independent_replay_pass(true), k_mutants_killed_40_of_40(true), asan_o3_byte_identical(true), all_pass(true).

## 3. Streams
1. `lead`: `0`-poll `wait_agent`, receipt, `audit-gfx906`, `CA-22S` (`28/28`), `10/10` ISO, `FIPS 205`.
2. `radix-ingest-dma`: `64`-blk (`8K`-tok) AVX2/SDMA radix & `.kvblk` v3 DMA + verifier.
3. `prefill-wave-slice`: `-DDSV41_FP8_PERM_UNPACK=1`, `8K` wave, `512`-row yield + `CA-22S`.
4. `tier0-decode-1m`: Tier-0 `FP8` hot-expert cache, `M=4` burst verify, `O(1)` `1M` KV, `Lean 4`.
