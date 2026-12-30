# Surgical `apply_patch` Implementation Plan: Wave 13 / Stage I Milestone 3 (`CA-21C`)

## Invariant 0 — Zero-Regression Guarantees
- `0` Python and `0` `ttnn` dependencies added to `p150a` C++17 worker (`TT-Metal` bare-metal API only).
- All `220/220` `gfx906` HIP kernels remain at `ScratchSize == 0` (`VGPR <= 256`, `SGPR <= 102`, `0` dynamic stack arrays).
- `POST_P150_TT_FDS == 0` after clean worker shutdown.

## Hunk Group 1 (`p150-eth-daemon` Scope) — `p150a` `TT-Metal` Daemon (`p150a_e8_int4_daemon` / `p150_dsv41_worker`)

### 1A. `DispatchCoreConfig{DispatchCoreType::ETH}` & `120`-Core Worker Grid
- Include `"../stage_i_m3/include/dsv41_p150a_eth_dispatch_and_watchdog.hpp"`.
- Replace default `CreateDevices(device_ids, /*num_hw_cqs=*/1, ...)` call with explicit `tt::tt_metal::DispatchCoreConfig{tt::tt_metal::DispatchCoreType::ETH}` (honoring `DSV41_P150_WORKER_DISPATCH=1` fallback only if explicitly requested for A/B benchmarking).
- Query `device->compute_with_storage_grid_size()` and assert `grid_x * grid_y == 120` (`360` cores across `3` cards) when `ETH` dispatch is active.

### 1B. `8 -> 10` Hot `E8-Int4+Rank24` L1 Shards/Card + `15.00 MiB` `KDL` `EST` L1 Carveout
- Bump default `kDefaultHotL1ShardsPerCard` from `8` (`106.21 MiB/card`) to `10` (`139,211,520 B` = `132.76 MiB/card`), pre-reserving `5,242,880 B/card` (`15.00 MiB` total across `3x P150A`) in static L1 for the Stage I-M4 `KDL` `EST` + passive `Box3D` cleaner (`87,792 B/core` free L1 margin remaining).
- Enforce `pthread_setaffinity_np` on `{0, 1, 2, 25}` and verify `validate_p150_epyc_affinity` (`smt_sibling_overlaps == 0`) at daemon startup.

## Hunk Group 2 (`ipc-watchdog` Scope) — `mi50/dsv41_mi50_kernels.hip` & `mi50/dsv41_runtime.{hpp,cpp}`

### 2A. `gfx906` `25 MHz` `s_memrealtime()` Loop Guard (`dsv41_mi50_kernels.hip:L7648, L8090, L8416`)
- Add `uint32_t p150_watchdog_tripped;` to `Dsv41GpuStageRtc`.
- In `k_host_ring_finish_f32_hc_post` (`L7648`), `k_host_ring_finish_f32_mhc_fused` (`L8090`), and `k_w11_mega_mhc_fused` (`L8416`):
  - Add `__shared__ uint32_t s_p150_timed_out;` initialized to `0u` by `tid == 0`.
  - Bound the `d_p150_resp_seq` loop with `(__builtin_amdgcn_s_memrealtime() - t_p150_wait0) < 50000000ULL` (`2.000 s`); on expiry, store `s_p150_timed_out = 1u` and `__hip_atomic_store(&rtc->p150_watchdog_tripped, p150_req_seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM)`, and gate the `d_p150_bf16` accumulate on `s_p150_timed_out == 0u`.

### 2B. Host Bounded Wait & Sysfs PCIe BAR0 Zeroing Classifier (`dsv41_runtime.cpp`)
- Replace all `8` unbounded `while (shm->resp_seq.load(...) not_eq seq)` loops (`L3984, L4050, L4153, L4198, L4252, L4272, L7778, L8375`) and post-chunk `rtc->p150_watchdog_tripped` check (`L4860`) with `wait_p150_or_throw(...)`, reading `/sys/bus/pci/devices/0000:{41,42,43}:00.0/resource` on timeout to report `kP150ErrPcieBarZeroed (-7102)` with the exact faulted bus mask.

## Hunk Group 3 (`verifier` Scope) — `tools/california_statutory_verifier.cpp` (`CA-21C`)
- Add `--stage-i-m3-receipt <path>` verifying all `26` literal `CA-21C` keys (`tensix_cores_total_active == 360`, `hot_l1_shards_per_card == 10`, `kdl_est_l1_reserve_total_bytes == 15728640`, `brisc_stack_spill_bytes == 0`, `eth_vs_worker_dispatch_max_ulp == 0`, `smt_sibling_overlap_count == 0`, `post_p150_tt_open_fds == 0`, `bar_zero_fault_detected_cleanly == true`, `mutants_killed == 36`, `all_pass == true`).
