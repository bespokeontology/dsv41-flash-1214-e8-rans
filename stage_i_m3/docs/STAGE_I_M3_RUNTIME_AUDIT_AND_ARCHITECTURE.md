# Offline Source Audit & Pure-C++17 Architecture: Wave 13 / Stage I Milestone 3 (`CA-21C`)
# `360`-Core `Blackhole P150A` `DispatchCoreType::ETH` L1 Upgrade & Dual-Side Bounded `p150_ipc` Watchdog

## 1. Executive Summary of Offline Source Audit (`dsv41_mi50_kernels.hip`, `dsv41_runtime.cpp`, `p150a` Worker)

Auditing the staged C++17 / HIP codebase surfaces both the `330 -> 360` Tensix spatial capacity unlock on `3x Blackhole P150A` and the exact GPU-plus-host spin-wait deadlock path encountered during transient PCIe `RxErr` BAR-zeroing events:

1. **Reclaiming `+30` Tensix Cores & `+45 MiB` L1 SRAM via On-Die `ETH` RISC-V CQ Dispatch (`WAVE13_STAGE_I_MANDATE.md` Section 5.1):**
   - Default `TT-Metalium` `DispatchCoreType::WORKER` reserves one `10`-core Tensix column (`15.00 MiB` physical L1/card) for host FastDispatch Command Queues, capping each `Blackhole P150A` at `110/120` worker cores (`330` cores = `495.00 MiB` active L1 across `3x P150A`).
   - Because `SB-M5-P3-224G` drives its `4.8 Tbps` `K_3` `FABRIC_1D_RING` over host `6x 800G QSFP-DD` NICs, all on-die `P150A` Ethernet RISC-V cores sit completely idle.
   - Passing `tt::tt_metal::DispatchCoreConfig{tt::tt_metal::DispatchCoreType::ETH}` into `tt::tt_metal::CreateDevices` (`0` Python, `0` `ttnn`) moves CQ dispatch onto those idle `ETH` RISC-V cores, activating all **`120` Tensix worker cores/card = `360` Tensix cores (`540.00 MiB` = `566,231,040 B` active physical L1, `+9.09%` spatial throughput)**.
   - **Exact Per-Core L1 Proof (`1,499,136 B` Allocatable User L1 Cap):**
     - On `110` cores (`WORKER` dispatch), `10` hot `E8-Int4+Rank24` shards (`139.21 MB`) + `5.00 MiB/card` `KDL` `EST` + `23.75 MiB/card` `CB0..CB6` require `1,539,696 B/core > 1,499,136 B`, overflowing L1 by `+40,560 B/core`.
     - On `120` cores (`ETH` dispatch), per-core usage drops to `1,160,096 B` (`10` hot shards = `139,211,520 B/card` = `132.76 MiB/card`, up from `8` shards = `106.21 MiB/card`) + `43,696 B` (`5.00 MiB/card` = `15.00 MiB` total `< 16.0 MiB` `KDL` `EST` & `Box3D` cleaner reserve) + `207,552 B` (`CB0..CB6`) = **`1,411,344 B/core <= 1,499,136 B`**, leaving **`87,792 B/core` (`10.05 MiB/card`) free L1 safety margin** with **`0 B` BRISC stack spill**.
   - **Strict Physical EPYC 7542 Core Pinning:** Pins `P150A` CQ + main worker threads strictly to physical cores `{0, 1, 2, 25}`, disjoint from `dev3` (`24`), `dev4` (`26`), the `26`-core DDR4 Tier-3 pool (`{3..23, 27..31}`, `dsv41_ddr4_avx2.cpp:L72-L75`), and all SMT siblings `{32, 33, 34, 57}` (`0` CFS/SMT jitter).

2. **Eliminating Infinite `gfx906` CU & Host Spin-Waits on `p150_ipc` Stalls (`dsv41_mi50_kernels.hip` & `dsv41_runtime.cpp`):**
   - **GPU Fast Path (`M <= 64`):** `k_host_ring_finish_f32_hc_post` (`dsv41_mi50_kernels.hip:L7648-L7651`), `k_host_ring_finish_f32_mhc_fused` (`L8090-L8093`), and `k_w11_mega_mhc_fused` (`L8416-L8419`) poll `d_p150_resp_seq` inside an unbounded `while ((int32_t)(load(d_p150_resp_seq) - p150_req_seq) < 0)` loop. Note that all three kernels **already read `__builtin_amdgcn_s_memrealtime()`** (`25 MHz` Vega 20 SOC real-time clock, `40 ns/tick`) nine lines earlier (`L7639`) for `rtc->mi50_moe_ticks`.
   - **Host Path (`8` Call Sites):** `dsv41_runtime.cpp:L3984, L4050, L4153, L4198, L4252, L4272, L7778, L8375` spin unboundedly on `while (shm->resp_seq.load(acquire) not_eq posted_p150_seq)`.
   - **Dual-Side `2,000 ms` (`50,000,000` Ticks) Watchdog + BAR0 Fault Classifier:**
     - On `gfx906`, `tid == 0` stamps `t_w0 = __builtin_amdgcn_s_memrealtime()` before the `d_p150_resp_seq` wait; if `(__builtin_amdgcn_s_memrealtime() - t_w0) >= 50000000ULL` (`2.000 s`), `tid == 0` sets `s_p150_aborted = 1u` in LDS + `rtc->p150_watchdog_tripped = p150_req_seq`, skips reading `d_p150_bf16` (`ScratchSize == 0` preserved), and lets all `3` `TP3` `MI50` streams drain cleanly without wedging `amdgpu`.
     - On the host, `wait_p150_bounded(...)` enforces the matching `2,000 ms` (`DSV41_P150_WATCHDOG_MS`) deadline and reads PCIe `resource` files for `0000:41:00.0`, `0000:42:00.0`, and `0000:43:00.0` to classify BAR-zeroed `RxErr` drops (`kP150ErrPcieBarZeroed = -7102`, naming the exact faulted bus mask for zero-reboot `remove`/`rescan` recovery) vs dead worker PID (`-7103`) vs pure timeout (`-7101`).
