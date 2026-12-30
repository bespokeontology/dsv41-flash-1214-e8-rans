# STAGE I-M3 TARGET CONTRACT (0444 ANCHOR <= 2 KB)
# Wave 13 / Stage I Milestone 3: 360-Core P150A ETH Dispatch & Watchdog (CA-21C)

## 1. Ground Truth
- Post-I-M2 `<REPO_ROOT>` on `SB-M5-P3-224G`; `3x P150A` `DispatchCoreConfig{DispatchCoreType::ETH}` (`120` Tensix/card = `360` cores, `540 MiB` L1, `10` hot shards/card = `139,211,520 B` + `15.00 MiB` `EST`, `0 B` spill, `{0,1,2,25}` `0` SMT) + `2,000 ms` `s_memrealtime` & BAR0 watchdog.

## 2. Literal 26-Key Schema (`iso-audit-pack/receipts/stage_i_m3_p150a_eth_watchdog_receipt.json`)
receipt_id("stage_i_m3_p150a_eth_360core_watchdog_v2_1_0_m3"), release_tag("v2.1.0-stage-i-m3-p150a-eth-360core-watchdog"), p150a_cards_active(3), tensix_cores_per_card_eth(120), tensix_cores_total_active(360), active_l1_sram_total_bytes(566231040), allocatable_user_l1_per_core_bytes(1499136), hot_l1_shards_per_card(10), hot_l1_shards_bytes_per_card(139211520), kdl_est_l1_reserve_total_bytes(15728640), per_core_l1_free_margin_bytes(87792), brisc_stack_spill_bytes(0), spatial_throughput_gain_pct(9.090909), eth_vs_worker_dispatch_max_ulp(0), pinned_physical_cores_valid(true), smt_sibling_overlap_count(0), post_p150_tt_open_fds(0), watchdog_timeout_ms(2000), gfx906_s_memrealtime_ticks_2s(50000000), bar_zero_fault_detected_cleanly(true), mutants_total(36), mutants_killed(36), clopper_pearson_95_lcb(0.920153), blind_referee_leak_bits(0), asan_o3_byte_identical(true), all_pass(true).

## 3. Scopes
1. `lead`: `stage_i_m3_p150a_eth_watchdog_verifier.cpp` (`-O3 == ASan`, `--blind-referee`) + `make audit-gfx906`.
2. `p150-eth-daemon`: `p150a` daemon (`DispatchCoreType::ETH`, `10` L1 shards, `{0,1,2,25}`).
3. `ipc-watchdog`: `dsv41_mi50_kernels.hip` (`L7648,L8090,L8416` `s_memrealtime`) & `dsv41_runtime.cpp` (`8` waits).
4. `verifier`: `california_statutory_verifier.cpp` (`--stage-i-m3-receipt`, `CA-21C`).
- `wait_agent(3600000)`, non-empty `bash` `"description"`, `0 todo_write`, `0 .py`, `0` bang, `0 PII`.
