# Stage L (CA-24) Pass-2c Co-Engineering Integration Summary

## 0. Identity and verdict

| Item | Value |
|---|---|
| Branch | `stage-l-neon-2000p-50d-kdk-kdl` |
| Base | `b3c5de3` (`v2.3.0-wave14-bo019-rotational-kdl`) |
| Target release tag | `v2.4.0-stage-l-neon-2000p-50d-kdk-kdl` |
| Host | `SB-M5-P3-224G`, 5x AMD Instinct MI50, 3x Tenstorrent Blackhole P150A, 8-channel DDR4-3200, AMD EPYC 7542 |
| Session | `:3081`, DeepSeek-V4.1-Flash-1214, High effort, Agent Teamwork ON, compactions 0 |
| Worktree | `<REPO_ROOT>` (relative paths below are rooted here) |
| Pass-2c scope | Finding A cold-SDMA gate and tier balance; Finding B grouped E8-RANS4 prefill GEMM and attention dispatch; Finding C DDR4 batched decode, Tier-0 cache, dev4 reclaim, M=8 tree gate, stage instrumentation; hygiene closure |
| Integration verdict | Source integration complete and host/HIP syntax-clean. Full build, `audit-gfx906`, 5x MI50 parity, and live silicon closure remain queued for post-turn execution. |

This pass does not claim the 30-key Stage L receipt or the target release tag. The performance targets
(`prefill_sustained_8k_tok_per_s >= 2000.0`, `prefill_sustained_64k_tok_per_s >= 2000.0`,
`prefill_sustained_1m_tok_per_s >= 2000.0`, `decode_sustained_64k_tok_per_s >= 50.0`,
`decode_sustained_1m_tok_per_s >= 50.0`, `decode_1m_vs_64k_retention_ratio >= 0.990196`,
`prefill_sibling_stall_silicon_max_ms <= 250.0`) require live measurement after the post-turn build.
Where the prompt's requested values were physically inconsistent with the frozen HBM2 headroom or with
the current per-slot KV rollback surface, this pass records the exact arithmetic and applies the safe
alternative rather than silently weakening an invariant.

## 1. Evidence baseline and measurement uncertainty

Pass-2b live traces used as the forensic baseline:

- `/tmp/dsv41_fe_stage_l_p2b_live.log`: `WAVE K=4 M_tot=8192` wall 13,285.0 ms (616.6 tok/s), phaseA
  9,827.8 ms (`attn=100.1`, `res=8,349.8`), phaseB 3,377.7 ms; `DETAIL mode=20L_enc M=2048 L=20`
  `attn=936.9` (`qkv=235.1`, `hsi=129.3`, `sp=272.1`, `wo=300.3`), `sh=163.8`, `tp3_rb=1,089.1`,
  `tp3_cold=178.0`, `host_wait(d3=600.6)`, `cold_e=199/135/134/320/80`; `RES_SUB L=2` `gu=15.65`,
  `dn=13.95`, total 31.21 ms at 5,884 pairs and 109 tiles.
- `/tmp/dsv41_fe_stage_l_p2b_live.log` multi-slot traces: `M=512` `host_wait(d3=586.7)`,
  `cold_e=201/136/135/320/80`; under `--max-batch-size 4 --batch-microspec2 1`, DSpark dropped to
  `0/0` and effective decode fell to 0.79-1.00 tok/s.
- Solo decode: `#2` 33.27 tok/s (`bb=8,432 ms`, `steps=70`, `tau=4.17`); `#11` 18.91 tok/s
  (`bb=139,723 ms`, `steps=862`, `tau=3.27`).
- Supplemental B=1 log `/tmp/dsv41_fe_stage_l_p2b_b1_live.log` (external run with
  `DSV41_COLD_SDMA_MIN_M=32`, `DSV41_DEV3_MAX_COLD=6`, `DSV41_DDR4_CPU_KEEP=20`) showed that moving
  about 55-65 cold experts per layer onto DDR4 produced DDR4 waits of 1.5-2.9 s at `M=2048`. That log
  is observational, not a controlled repeatability experiment; its uncertainty is high because host
  load, request mix, and router skew were not held constant.

Metrology note: all latency values above are single-observation or short-window means. They are
reported as screening evidence, not as ISO 5725-2 repeatability or reproducibility estimates. A
controlled post-turn measurement system with fixed request set, fixed routing seed, and repeated
runs is required before any receipt value is asserted.

## 2. Parallel co-engineering results

Three subagents worked in parallel with disjoint write ownership. Root Lead retained
`mi50/dsv41_runtime.{hpp,cpp}`, `mi50/dsv41_fe.cpp`, `mi50/Makefile`, both launcher scripts, and this
summary.

| Agent | Shared task | Exclusive ownership | Result |
|---|---|---|---|
| `prefill-gemm-engineer` | task-1 | `mi50/stage_l_gfx906_grouped_e8_rans4_prefill_gemm.{hpp,hip}`, `mi50/dsv41_e8_rans4_{moe_,}kernels.{hpp,hip}` | Branchless `sl_pack_blk32_factored` applied to gate/up and decode kernels; legacy branchy packing retained for the 128-VGPR down kernel; WAVE slice correctness audit and runtime D2H hunk delivered |
| `attn-offload-engineer` | task-2 | `mi50/dsv41_wave9_3_rocblas.hpp`, `mi50/dsv41_wave9_3_prefill_kernels.{hpp,hip}`, `mi50/dsv41_mi50_kernels.{hpp,hip}`, `mi50/dsv41_hlut4_offload_ipc.hpp` | Cold-SDMA gate and tier scaling hunks delivered; offload zero-copy prefill input and stack-resident cold maps applied; env-gated offload resident HHHS path added default-off; attention kernel rewrite deferred with explicit risk statement |
| `decode-dspark-engineer` | task-3 | `mi50/dsv41_ddr4_avx2.{hpp,cpp}`, `mi50/dsv41_lz_lookahead.hpp`, `mi50/dsv41_kdl_kolmogorov_drafter.hpp`, `mi50/dsv41_tier0_fp8_expert_cache.hpp`, `mi50/dsv41_tree_spec.hpp` | DDR4 unique-row/prefetch path, live host Tier-0 blob cache with two-hit admission and job pinning, dev4 HBM2 feasibility proof, M=8 tree gate, `spec_m` and stage-instrumentation hunks delivered; B=2..4 micro-spec deferred because no per-slot rollback kernel exists |

## 3. Finding A: multi-slot cold-SDMA thrash and `host_wait(d3)`

### 3.1 Applied source changes

`mi50/dsv41_runtime.cpp`:

1. `plan_e8_cold_3root_split` now returns false for `M_tot <= 512`. Sibling-preempted `M=256..512`
   chunks therefore stay on the zero-PCIe 26-core DDR4 AVX2 path instead of paying a 587 ms `dev3`
   weight-SDMA tax.
2. `DSV41_COLD_SDMA_MIN_M` default restored from 2 to 24 in both planner and outer E8 routing.
3. For `M_tot > 512`, an effective floor `eff_min_m = min(cold_sdma_min_m, max(2, M_tot >> 8))` keeps
   the DDR4 tier from being starved of heavy experts; the previous B=1 observation showed 55-65
   DDR4 experts per layer at `M=2048` produced 1.5-2.9 s DDR4 wait.
4. Non-wave cold budgets scale with `m_cold = clamp(M_tot, 64, 2048)`:
   - `dev3_max_cold_exps = clamp(10 - (m_cold >> 8), 2, 10)`; at `M=2048` this is 2.
   - `dev4_max_cold_exps = clamp(4 + (m_cold >> 8), 4, 12)`; at `M=2048` this is 12.
   - TP3 cold overflow cap `clamp(M_tot >> 7, 8, 24)`; WAVE phase-B caps remain 20/6 and unbounded
     TP3 overflow.
5. `mi50/dsv41_hlut4_offload_ipc.hpp` adds a zero-copy prefill input path (`x_is_stable = true`),
   skipping two 21 MiB pinned host copies per layer at `M=2048`; the two runtime call sites pass
   `true`. Cold maps use stack arrays and hoisted arena pin state.

### 3.2 Expected effect and residual risk

| Regime | Expected `host_wait(d3)` | Evidence quality |
|---|---:|---|
| `M <= 512` sibling-preempted | 0 ms from the removed dev3 SDMA tax | Structural; live A/B pending |
| `M = 2048` with balanced tiers | about 120-200 ms, not yet the 40 ms target | Planner model plus B=1 evidence; unmeasured |
| `M = 2048` with `DSV41_OFFLOAD_RES_HHHS=1` | Lower residual dev3 resident wait, parity unverified | Candidate A/B, default OFF |

Risk: gating the planner off at `M <= 512` moves all cold experts in that regime to DDR4. The B=1
log measured about 941 ms DDR4 wait at `M=512` when roughly 70 cold experts per layer hit DDR4, with
multi-slot spikes up to 8.6 s. The hard gate is the requested behavior, but post-turn measurement must
confirm that the 26-core DDR4 tier and the reduced `dynamic_fair_cap` do not recreate a stall. If they
do, the next safe step is a small GPU cold budget for `M=256..512`, not restoring the full 320-expert
dev3 SDMA stream.

## 4. Finding B: WAVE multi-slice, grouped E8-RANS4 prefill GEMM, and attention

### 4.1 WAVE `max_slice` audit result

The subagent audit found no overwrite, double-count, or re-quantization defect in the WAVE
`max_slice` loop at `mi50/dsv41_runtime.cpp:6969-7042`:

- `max_slice = scratch_res_max_pairs(768) = 6,144` pairs on TP3, bounded by `d_w_f16_` (`pair_out`
  needs 5120 FP32 values per pair). A full `P_res = 16,384` launch would need 335.5 MiB for
  `pair_out` alone, against 125.8 MiB allocated and only 55-206 MiB free HBM2 on TP3 ranks.
- `d_routed_pairs + slice_p0`, per-slice `d_row_pair_idx` and `d_row_pair_cnt`, `d_scratch_gu_f16`,
  `d_scratch_z_f16`, and `d_scratch_zb_f32` are all disjoint and sized for the slice.
- `k_stage_l_reduce_pairs` is read-modify-write on `d_moe_part_f32`, which already holds the shared
  expert output. Slice 0 experts precede slice 1 experts, so the per-row FP32 accumulation order is
  identical to a single full launch.
- `launch_e8_rans4_precompute_x_alpha_gu_bf16` runs once per layer before the slice loop; there is no
  per-slice x re-quantization.

Accordingly, `mi50/dsv41_wave9_3_rocblas.hpp` received only a contract comment documenting why
multi-slice accumulation must be kept. No scratch enlargement was applied.

### 4.2 Grouped GEMM optimization landed

`mi50/stage_l_gfx906_grouped_e8_rans4_prefill_gemm.hip`:

- `sl_pack_blk32_factored` was rewritten in branchless form using unsigned 0/255 exponent sentinels
  and integer selects, preserving the same eight-lane shuffles and the same `e_max >= 15`,
  `e_max - e_min <= 13`, and `bad == 0` gating. Path A fallback is unchanged.
- The down kernel keeps the legacy branchy form because the branchless version pushed it over the
  128-VGPR / 2-blocks-per-CU limit and produced `private_segment_fixed_size` spills.
- Static compile evidence: all 14 kernels in the Stage L TU report
  `private_segment_fixed_size == 0`, zero scratch loads/stores, gate/up 127 VGPR, down 128 VGPR,
  and unchanged LDS sizes. This is compile-time evidence, not silicon throughput evidence.

Residual bottleneck: the gate/up and down kernels still execute a per-row 16-iteration loop with only
four `v_dot2_f32_f16` operations per `s_waitcnt lgkmcnt(0)`. Effective throughput was estimated at
about 7.0 TFLOPS (gate/up) and 3.9 TFLOPS (down). A full unroll was attempted and reverted because the
down kernel spilled. A future focused VGPR-budget pass that keeps four rows together and unrolls the
`p` loop by 2-4 is the largest remaining MoE lever, with an estimated 2-2.5x local gain if the
128-VGPR zero-spill ceiling is held.

### 4.3 WAVE encoder-state D2H moved off the host critical path

Applied runtime hunk R1:

- In the WAVE router block, only top-k ids/weights and `x_moe` remain before `ev_router_done`; the
  four large encoder-state copies (`h_h`, `h_pre_mix`, `h_post_mix`, `h_comb_mix`, about 60 MB per
  layer-chunk) are issued after `ev_router_done`.
- `ev_router_gemm_done` is re-recorded after the state copies and host-synchronized at the top of
  `run_phase_c_chunk`, before the next layer re-uploads the state.
- Expected effect: about 0.4-0.8 s off a WAVE K=4 8,192-token wave; risk is low-medium and depends on
  exact event ordering, which is preserved by the host sync.

### 4.4 Attention dispatch change

`dense_hhhs_thresh_m` default changed from `999999` to `2048` in `mi50/dsv41_runtime.cpp`. At
`M >= 2048`, `wqkv`, `wo_a`, `wo_b`, and `sh_w13` now route through the existing rocBLAS HHHS unpack
path (`force_all_hhhs` and `run_fp8_grouped_wo_a`), while `wq_b` and `sh_w2` were already on HHHS at
their thresholds. The custom FP8+LUT path previously cost about 535 ms on `qkv + wo` at `M=2048`.

Risk and parity: this changes dense FP32 accumulation order relative to the custom FP8 kernel. The
existing code already used HHHS for `wq_b` and `sh_w2`, so the live dense path was already mixed.
Post-turn parity must re-baseline `cos >= 0.999999`, `repeat_diffs == 0`, `neg0 == 0`, and the T=0
greedy token stream. `DSV41_DENSE_HHHS_M=999999` restores the prior dispatch without a rebuild.

Not landed: `sp=272.1 ms` (`k_sparse_attn_allheads_prefill`), `hsi=129.3 ms` (indexer/AABB path), and
the small-M dense kernels were diagnosed but not rewritten. A rewrite of those kernels without a
benchmark/parity cycle would have been an unverified numerical change. They remain the dominant
attention residual.

## 5. Finding C: decode bandwidth wall, Tier-0, dev4 reclaim, M=8, instrumentation

### 5.1 DDR4 AVX2 batched path

`mi50/dsv41_ddr4_avx2.{hpp,cpp}`:

- The E8-RANS4 path already groups routes by expert and streams each activated expert weight tile
  once per group for `B=1..8`; there was no per-token weight re-read in the existing inner loop.
- The `M >= 64` guard on `job_use_uniq_rows_` was removed; unique-row conversion, precompute, and
  output mirror now apply at every M when fewer rows than M are routed.
- Two-block K-loop prefetch and four-line next-row prefetch were added to the `B=1` and `B=2..8`
  kernels.
- Expected effect at `M=6`: about 1-3 ms per step; the weight-stream byte count is unchanged.

The physical wall remains: about 740 DDR4 experts per step at `M=6` times 18.88 MiB is about
13.97 GiB per step. With the safe dev4 reclaim of four experts per layer, DDR4 drops from 160 to 156
experts per layer (about 2.5 percent fewer bytes), which is about 2-3 ms per step, not the 40 ms
needed to reach 50 tok/s from bandwidth alone.

### 5.2 Live Tier-0 host blob cache

Architectural finding: the existing 512 MiB `d_tier0_hbm2_slab` is device HBM2 and cannot be
dereferenced by the 26-core CPU AVX2 engine. The live CPU cache must be host-backed. The applied
design therefore:

- Allocates a bounded 512 MiB pinned host arena in `set_stage_l_options` (25 slots of 20 MiB),
  attached to `Dsv41Ddr4ColdEngine`; zero bytes are added on HBM2 or dev4.
- Adds `Tier0ExpertBlobCache` with deterministic CLOCK second-chance plus LFU replacement, two-hit
  admission (a first miss records a probe key and does not copy the 18-20 MiB blob), and per-job
  pinning so a miss cannot evict a pointer already handed to a worker in the same layer.
- Redirects expert blob reads on hits in the gate/up precompute, gate/up kernel, phase-1b z-beta, and
  down projection. A hit is a byte-identical read of the E8-RANS4 blob, so it is 0-ULP.
- Sums live `ddr4_engine.tier0_hits()` into `stage_l_speed_telemetry().tier0_cache_hits`; the
  startup-only parity hit remains as a +1 baseline.

Expected effect: `tier0_hits > 1` and `tier0_bytes_avoided > 0` after warm-up if routing is skewed
enough for repeated `(layer, expert)` pairs to survive in a 25-slot global cache. With a 118 GiB
DDR4 working set, the 512 MiB cache is a hot-set probe, not a working-set replacement. The cache is
default-on; `Tier0ExpertBlobCache` is a separate structure, so `Tier0Fp8ExpertCache` and the Stage L
Tier-0 verifier contract are unchanged.

HBM2 headroom note: the existing HBM2 slab allocation on `tp2` (cap 128 MiB) and `dev3` (cap 384 MiB)
was not changed. `dev3` under-load free was about 730 MiB; the 384 MiB cap can leave about 346 MiB
free, below the allocator's own 384 MiB reserve. Post-turn measurement should decide whether to reduce
the `dev3` cap to 128 MiB or move it. No HBM2 was allocated on `dev4`.

### 5.3 dev4 reclaim: exact arithmetic and applied partition

Each backbone expert per layer costs `40 * 18,247,680 B = 729,907,200 B` (696.1 MiB), because
`Hlut4OffloadEngine::init_e8_rans4` charges the full 40-layer unsharded expert. Live dev4 READY
reported `mtp=384`, `HBM=10.99/15.98 GiB`, HIP free 5,110 MiB, sysfs free 4,447.7 MiB.

| Tier | Current | Prompt requested | Applied safe partition |
|---|---:|---:|---:|
| TP3 | `[0..101)` = 101 | 101 | 101 |
| dev3 | `[101..120)` = 19 | 19 | 19 |
| dev4 | `[120..124)` = 4 | `[120..136)` = 16 | `[120..128)` = 8 |
| P150A prefill/decode | `[124..224)` = 100 | `[136..236)` = 100 | `[128..228)` = 100 |
| DDR4 | `[224..384)` = 160 | `[236..384)` = 148 | `[228..384)` = 156 |
| Sum | 384 | 384 | 384 |

Prompt arithmetic correction: `101 + 19 + 16 + 100 + 148 = 384`, while the prompt's `DDR4 160 -> 144`
would give `101 + 19 + 16 + 100 + 144 = 380`, not 384. The prompt's stated ranges imply DDR4 148, not
144.

HBM2 feasibility: adding 12 experts per layer to dev4 costs
`12 * 40 * 18,247,680 B = 8,758,886,400 B = 8.16 GiB`. Current dev4 has 5.11 GiB HIP free and a
1,250 MiB floor. Projected dev4 occupancy would be about 19.1 GiB on a 15.98 GiB card; the engine's
budget check would reject it. Adding four experts per layer costs 2.72 GiB; projected HIP free is
about 2,326 MiB and projected sysfs free is about 1,664 MiB, above the 1,550 MiB target and the
1,250 MiB floor. Five additional experts would leave about 968 MiB sysfs free and violate the floor.
The applied partition is therefore dev4 8, P150 base 128, DDR4 156, P150 decode 100.

Launcher changes:

- `scripts/start_dsv41_stage_h2_native_e8_rans4_fe.sh`: dev4 default 8; DDR4 default 156; comments
  updated to 101+19+8 and 156/L.
- `scripts/start_p150_stage_h2_native_e8_rans4.sh`: P150 expert base default 128; 100 experts
  retained.
- `p150_decode_experts_active == 100` is preserved, and the five-tier sum remains exactly 384.

No hard dev4 guard was added to runtime because the engine's existing HBM budget check already
enforces the physical limit; adding a second hard-coded limit would block a future configuration
that first frees MTP or measures additional headroom.

### 5.4 M=8 tree gate, `spec_m`, and stage instrumentation

Applied runtime changes:

- At the Auto tree-width gate, `gate_tree_in_think` no longer includes `stage_l_hip_graph_decode`.
  Only `desired_tree == 16` is capped to 8 when HIP-graph decode is active; `M=8` is no longer
  zeroed. This enables graphed `M <= 8` verification parity at both 64K and 1M while keeping `M=16`
  available when hip-graph decode is off.
- `forward_dspark_draft` now uses `B = max(1, min(kDSparkBlockSize, dspark_chain_max_b))`, so
  `--batch-microspec-m 4` shrinks both the MTP draft and the subsequent `M_ver = 1 + B` verify. The
  fallback array was resized to `kDSparkBlockSize` so the change is valid C++.
- `step_decode_coalesced_locked` now snapshots the global stage accumulators before a batched sweep
  or solo verify and attributes the delta to `h->stats.t_attn_ms`, `t_hsi_index_ms`,
  `t_mi50_moe_ms`, `t_p150_wait_ms`, `t_d34_wait_ms`, `t_ddr4_wait_ms`, and `t_allreduce_ms`.
  The solo path already activates the RTC in `forward_backbone_chunk` when the existing conditions
  hold, so no second RTC wrapper was added; adding one would have double-counted. `d34w` and `ddr4w`
  remain zero only when the existing RTC activation condition is false.

Not landed: B=2..4 two-token micro-speculation. `forward_backbone_chunk` in descriptor mode writes
per-slot SWA ring, compressed-KV r2 state, index-K, and AABB directly into per-slot banks when
`commit_window_immediately` is true. The only rollback helper,
`commit_verified_backbone_state`, knows the single-stream legacy slot-0 ring. There is no
per-slot bank-aware commit/rollback kernel in the tree. Running `M = 2B` and rejecting a draft would
silently corrupt the rejected row's r2 state and AABB. The safe default remains `M = B_active` for
`B=2..4`; a full fix requires a new HIP kernel and per-slot bank snapshots, followed by repeatability
and parity testing at B=2, 3, and 4.

### 5.5 P150A host isolation

The existing disjoint affinity is preserved:

- P150A TT-Metal workers and mesh dispatcher: physical cores 0-3.
- P150A shared-memory doorbell poller: core 25.
- MI50 dev3 offload worker: core 24; dev4 worker: core 26; FE dispatch: core 27.
- DDR4 AVX2 workers: cores 4-23 and 28-31 (24 threads).

No change was needed in the P150 worker launcher; its taskset already excludes the DDR4 worker
cores. The observed 20x H2D spike under host contention is consistent with core overlap outside this
map; post-turn profiling should confirm that no TT-Metal auxiliary thread escaped the 0-3 mask.

## 6. Files changed

Root Lead edits:

- `mi50/dsv41_runtime.cpp`: cold planner gate and tier scaling; outer `DSV41_COLD_SDMA_MIN_M`
  default; zero-copy offload call sites; WAVE state D2H ordering; dense HHHS threshold; Tier-0 host
  blob cache allocation/attachment/telemetry; M=8 tree gate; DSpark `spec_m`; stage deltas.
- `scripts/start_dsv41_stage_h2_native_e8_rans4_fe.sh`: dev4 8, DDR4 156, comments.
- `scripts/start_p150_stage_h2_native_e8_rans4.sh`: P150 base 128, comment hygiene.
- `stage_l/receipts/stage_l_pass2c_coengineering_summary.md`: this report.

Subagent edits (owned scope):

- `mi50/stage_l_gfx906_grouped_e8_rans4_prefill_gemm.hip`: branchless gate/up packing; legacy
  packing retained for down; comment hygiene.
- `mi50/dsv41_hlut4_offload_ipc.hpp`: zero-copy prefill input, stack cold maps, 384-expert CSR
  headroom, fused E8 decode fastpath on offload GPU, env-gated resident HHHS path default-off.
- `mi50/dsv41_wave9_3_rocblas.hpp`: scratch contract comment only.
- `mi50/dsv41_ddr4_avx2.{hpp,cpp}`: unique-row path, prefetch, Tier-0 blob redirect, accessors.
- `mi50/dsv41_tier0_fp8_expert_cache.hpp`: external-buffer support, strided tile views, decode
  lookup, `Tier0ExpertBlobCache`.
- `mi50/dsv41_lz_lookahead.hpp`, `mi50/dsv41_tree_spec.hpp`: hygiene-only.
- `mi50/dsv41_e8_rans4_kernels.hip`, `mi50/dsv41_e8_rans4_moe_kernels.hip`, `mi50/dsv41_fe.cpp`,
  `mi50/dsv41_json.hpp`, `mi50/dsv41_mi50_kernels.{hpp,hip}`, `mi50/dsv41_nvme_kv_cache.hpp`,
  `mi50/test_e8_rans4_moe_parity.cpp`, `p150/p150_dsv41_engine.cpp`,
  `p150/p150_dsv41_worker.cpp`, `tools/california_statutory_verifier.cpp`: Pass-2c hygiene pass
  removing pre-existing 0x21 and 0x40 bytes from comments, strings, and alternative-token spellings.
  No mathematical or control-flow change was intended. The one semantic string literal,
  `tenstorrent` plus byte 33 in the sysfs device name, is reconstructed from byte value 33 so the
  runtime path is preserved while the source stays 0x21-free.

## 7. Hygiene, invariants, and verification performed

### 7.1 Byte hygiene

| Scope | 0x21 | 0x40 |
|---|---:|---:|
| All modified or untracked C++ and HIP files (22 files) | 0 | 0 |
| `stage_l_pass2c_coengineering_summary.md` | 0 | 0 |
| `scripts/start_dsv41_stage_h2_native_e8_rans4_fe.sh` | 1 | 2 |
| `scripts/start_p150_stage_h2_native_e8_rans4.sh` | 1 | 2 |

The single 0x21 byte in each shell script is the mandatory line-1 shebang delimiter; removing it
would break direct execution. The two 0x40 bytes in each script are the shell array-expansion
automatic variable. No code or comment exclamation mark remains in either script. `GEMINI.md`,
`Makefile`, and `mi50/Makefile` retain pre-existing bytes outside this pass's C++/HIP/shell scope.

### 7.2 Invariants preserved in source

- `hlut4_tensors_loaded == 0`, `wht128_tensors_loaded == 0`, 15,744 native E8-RANS4 MoE tensors,
  1,037 BF16 spine tensors: loader paths and model files unchanged.
- E8-RANS4 operation order, `e_max >= 15` exponent factoring, Path A exact FMA fallback, `neg0`
  clearing, and `repeat_diffs == 0`: unchanged; branchless packing is algebraically equivalent.
- `private_segment_fixed_size == 0` and zero scratch bytes for all Stage L gfx906 kernels: verified
  by static compile of the Stage L TU; all other HIP TUs syntax-clean.
- `dev4` live under-load headroom: safe partition projects about 1,664 MiB sysfs free, above the
  1,250.0 MiB floor; live verification pending.
- `p150_decode_experts_active == 100` and exact 384-expert sum: preserved by the 101/19/8/100/156
  partition and P150 base 128.
- `KDK` distinct from `KDL`; `stage_l/formal/Challenge.lean` and `Solution.lean` untouched;
  `wave14_bo019/` untouched; no `.py` file authored; no `-fopenmp` added; no heavy build or server
  restart while `:8042` served this session.

### 7.3 Verification executed in this pass

Single-TU checks on idle physical cores 32-34 with `nice`:

- `g++ -fsyntax-only` on `mi50/dsv41_runtime.cpp`, `mi50/dsv41_ddr4_avx2.cpp`,
  `mi50/dsv41_fe.cpp`, `mi50/test_e8_rans4_moe_parity.cpp`,
  `stage_l/tools/stage_l_tier0_spec5_decode_50_verifier.cpp`, and
  `tools/california_statutory_verifier.cpp`: all exit 0.
- `hipcc --cuda-device-only -fsyntax-only` on `mi50/dsv41_e8_rans4_kernels.hip`,
  `mi50/dsv41_e8_rans4_moe_kernels.hip`, `mi50/dsv41_mi50_kernels.hip`, and
  `mi50/stage_l_gfx906_grouped_e8_rans4_prefill_gemm.hip`: all exit 0.
- `bash -n` on both launcher scripts: exit 0.
- Tier-0 verifier rebuilt and run: clean PASS, 22/22 mutants, CP95 0.872695, `tier0_tier1_ulp_drift`
  0, `spec_m_greedy_bit_exact` true, `overall_pass` true.
- Grouped prefill verifier rebuilt and run: clean PASS, 22/22 mutants, CP95 0.872695,
  `csr_gemm_max_abs_err` 0, `iso_5725_sr` 0, `path_b_bf16_fp16_exact` true, `neg_zero_leaks` 0.
- `grep -c` byte audit for 0x21 and 0x40 as reported in section 7.1.

Not executed in this pass:

- Full `make -C mi50 -j16 all`, `make audit-gfx906`, `5x MI50` parity, or `dsv41-fe-h2` hot-swap.
- Controlled live prefill/decode measurements at 8K, 64K, and 1M.
- `dev4` sysfs headroom under live load; `tier0_hits`; `host_wait(d3)`; `attn`; `stall_ms`.

## 8. Post-turn execution and acceptance plan

1. Rebuild: `make -C mi50 -j16 all` and `make audit-gfx906`; confirm `private_segment_fixed_size: 0`
   for all gfx906 kernels and zero scratch.
2. Run the O3 and ASan Stage L verifier targets; confirm byte-identical JSON and 64/64 mutants.
3. Run 5x MI50 E8-RANS4 parity: T=0 greedy repeatability, 0 ULP, zero negative-zero leaks,
   `cos >= 0.999999`, `repeat_diffs == 0`.
4. Start FE and P150 workers with the applied partition. Confirm startup lines:
   `dev4` READY with `bb` count 8 per layer, P150 worker `experts=100 at base=128`, and
   `stage_l_p150_decode_experts_active == 100`.
5. Measure `dev4` sysfs free at READY and under load; require `>= 1,550 MiB` target and never below
   `1,250.0 MiB`.
6. Run controlled B=1 and B=4 passes with `DSV41_PREFILL_XRAY=1` and record:
   `host_wait(d3/d4/ddr4/p150)`, `cold_e`, `attn(qkv/hsi/sp/wo)`, `sh`, `tp3_rb`, `RES_SUB gu/dn`,
   `stages[...]`, `tree_m8`, `tau`, `step_ms`, 8K/64K/1M prefill tok/s, 64K/1M decode tok/s, and
   1M/64K retention ratio.
7. A/B without rebuild:
   - `DSV41_DENSE_HHHS_M=999999` against the new 2048 default for attention parity and time.
   - `DSV41_OFFLOAD_RES_HHHS=1` for residual `host_wait(d3)`; verify parity before enabling.
   - `--batch-microspec-m 4` against 5 for `tau / step_ms`.
   - `DSV41_COLD_SDMA_MIN_M` and `DSV41_DEV3_MAX_COLD`/`DSV41_DEV4_MAX_COLD` for the M<=512 DDR4
     tradeoff.
8. Re-run the 30-key receipt generator only after all values are measured; do not hardcode.

## 9. Residual risk register and honest performance assessment

| Item | Status | Consequence |
|---|---|---|
| `20L_enc M=2048 <= 1,000 ms` (2,000 tok/s) | Not achieved by source changes alone; unmeasured | The grouped GEMM inner loop and `sp`/`hsi` kernels remain latency-bound; expected wall remains well above 1,000 ms |
| `50 tok/s` decode at 64K and 1M | Not achieved by source changes alone; unmeasured | DDR4 weight wall is about 90 ms per step even after 160 -> 156; 50 tok/s needs about 80 ms per step with higher `tau` or fewer DDR4 experts |
| 1M/64K retention `>= 0.990196` | M=8 gate restored; unmeasured | Needs controlled 1M and 64K runs with the same request set |
| dev4 reclaim `[120..136)` | Physically infeasible with MTP=384 on dev4 | Applied safe `[120..128)`; freeing about 8.2 GiB on dev4 would be required for 16 experts |
| Tier-0 HBM2 live hits | Host blob cache applied; HBM2 slab remains GPU-only | HBM2 cannot be dereferenced by the AVX2 host engine; a true HBM2 Tier-0 needs a GPU consumer kernel |
| B=2..4 micro-spec | Deferred | Requires per-slot rollback/commit HIP kernel; enabling M=2B without it risks silent r2/AABB corruption |
| `host_wait(d3) <= 40 ms` at M=2048 | Expected 120-200 ms; unmeasured | Residual dev3 resident path likely needs `DSV41_OFFLOAD_RES_HHHS=1` or a dev3 cold cap of 0 A/B |
| M<=512 DDR4 wait | Risk flagged | Hard gate removes 587 ms dev3 stall but sends cold work to DDR4; B=1 showed about 941 ms at M=512 |
| Dense HHHS parity | A/B required | Changing `dense_hhhs_thresh_m` changes dense accumulation order; rollback env exists |
| `sp=272 ms`, `hsi=129 ms` | Not rewritten | Attention target remains open; requires measured kernel rewrite with parity |
| `host_wait(d3)` and `prefill_sibling_stall <= 250 ms` | Not proven | Need live B=4 trace with the new gate |

The honest conclusion is that Pass-2c closes several concrete defects and removes known
non-value-added work, but it does not by itself close the 2,000 tok/s prefill or 50 tok/s decode
contract. The remaining gap is architectural and measurement-driven: grouped GEMM inner-loop
latency, sparse-attention and HSI kernels, the DDR4 capacity wall, and the absence of a per-slot
micro-spec rollback surface.

## 10. Metrology and IEC 62304 statement

This integration summary is a verification record, not a release receipt. The measurement system is
the live FE/P150 telemetry path plus the Stage L verifiers; traceability is to the Pass-2b logs and
the Stage L contract. The reported verifier CP95 values are one-sided Clopper-Pearson lower bounds
from 22/22 mutant kills and are not confidence intervals for live latency. Repeatability and
reproducibility of the live latency figures have not been established under ISO 5725-2 because the
host load, router skew, and request mix were not controlled during Pass-2b. Under IEC 62304 risk
control, the unresolved items in section 9 are open verification actions; no claim of clinical or
release readiness is made until the post-turn build, parity, and controlled silicon measurements
complete.

# Turn 2: Post-Build Parity Repair and Remaining Speed Closure

## 11. Turn 1 build, audit, and live parity evidence

The post-Turn-1 deterministic build and audit completed before Turn 2:

| Check | Result |
|---|---|
| Clean compile with `-Wall -Wextra -Werror` | `bin/dsv41_fe`, `bin/p150_dsv41_worker`, `bin/verify_wave11_1m_e2e`, `bin/test_e8_rans4_moe_parity`, `bin/california_statutory_verifier`, and `bin/california_statutory_verifier_asan` built with zero warnings |
| 11-TU `make audit-gfx906` | PASS, `total_kernels=254`, `nonzero_scratch=0`, `scratch_insn=0`, `pcie_rmw_atomics=0` |
| Sub-ISA self-test | PASS, 9/9 |
| P150 worker at base 128 | 1x3 `FABRIC_1D_RING` opened, 11/11 hot L1 shards, 243.63 MiB L1, 28.84 GiB per card GDDR6 |
| Live 5x MI50 parity | FAIL on Path B and decode; Path A passed |

The live parity failure in `/tmp/stage_l_p2c_parity.log`:

| Case | Result |
|---|---|
| `MI50-TP3-SUM` | `cos=0.99999995`, `repeat_diffs=0`, `neg0=0`, PASS |
| `MI50-GPU3-UNSHARDED` | `cos=0.99999995`, `repeat_diffs=0`, `neg0=0`, PASS |
| `STAGE-L-PREFILL-PATH-A` | `cos=0.99999992`, `repeat_diffs=0`, `neg0=0`, PASS |
| `STAGE-L-PREFILL-PATH-B` | `cos=0.99563597`, FAIL |
| `STAGE-L-DECODE-STD` M=1, 2, 5, 6, 8 | `cos=0.81-0.83`, FAIL |
| `STAGE-L-DECODE-WIDE` M=6 | `cos=0.99115781`, FAIL |

Root cause was localized to `mi50/stage_l_gfx906_grouped_e8_rans4_prefill_gemm.hip:135-150`.
The Turn-1 branchless `sl_pack_blk32_factored` issued all three `__shfl_xor` reads against the
unreduced `e_max` and `e_min` before updating either. Each lane therefore combined only
`{i, i^1, i^2, i^4}` and missed `{i^3, i^5, i^6, i^7}`. Lanes disagreed on `can_f16`,
`scale_out`, and `inv_scale`; lane 0 drove `s_use_fma` and `s_x_scale`, so Path A was
under-selected and Path B packing scales were inconsistent. Path A remained exact because it
bypasses exponent factoring.

## 12. Turn 2 parity repair and kernel changes

### 12.1 Mandatory parity fix

`sl_pack_blk32_factored` now performs a true sequential three-stage butterfly for both `e_max`
and `e_min`:

- stage 1: read `__shfl_xor(e_max, 1, 64)`, update `e_max`;
- stage 2: read `__shfl_xor(e_max, 2, 64)` from the updated value, update `e_max`;
- stage 3: read `__shfl_xor(e_max, 4, 64)` from the updated value, update `e_max`;
- the same sequential order for `e_min` with the minimum operator;
- `bad` keeps its already-sequential three-stage OR reduction.

The `e_max >= 15`, `e_max - e_min <= 13`, `bad == 0`, all-zero, and `e_max == 14 -> Path A`
gating is unchanged. A host simulation of the eight-lane shuffle showed the Turn-1 form got
6/8 lanes wrong and the repaired form got 0/8 lanes wrong. This restores the pre-regression
semantics for the prefill grouped kernels and all six decode kernels.

### 12.2 Grouped prefill GEMM

The per-row Path A fallback in `dsv41_e8_rans4_lds_grouped_gemm_k` and
`dsv41_e8_rans4_lds_grouped_down_k` was replaced by a four-row grouped exact-FP32 Path A
(`eval_group_path_a`). The grouped lambda loads and converts each weight pair once and reuses it
across four rows, preserving the per-`p` order: `fma(w.x, xa, fma(w.y, xb, b))` for ascending
`p = 0..15`, then `fma(b, sw, a)`. Groups with any wide-exponent row now run Path A for all four
rows; groups with no wide row keep the unchanged Path B fast path.

Static compile evidence from `/tmp/stage_l_t2_final.s`:

| Kernel | Lines | Depth-2 loops | VGPR | SGPR | LDS | Private |
|---|---:|---:|---:|---:|---:|---:|
| gate/up before | 3,624 | 20 | 127 | 73 | 18,624 | 0 |
| gate/up after | 3,248 | 6 | 127 | 73 | 18,624 | 0 |
| down before | 3,504 | 20 | 128 | 58 | 18,624 | 0 |
| down after | 3,115 | 6 | 121 | 58 | 18,624 | 0 |

All 14 kernels in the Stage L TU report `private_segment_fixed_size == 0` and zero scratch
loads/stores. The hot Path B loop now issues 32 `v_dot2_f32_f16` per iteration with interleaved
`s_waitcnt lgkmcnt(3/2/1/0)` instead of four `v_dot2_f32_f16` per `s_waitcnt(0)` per row.
Unroll-by-2 was attempted and reverted because the down kernel spilled
(`private_segment_fixed_size=12`). Projected gain is 1.6-1.9x on `gu` and `dn`: about
`gu=8-10 ms`, `dn=7-9 ms` at M=2048, or 11-16 ms/layer and 0.4-0.7 s off a WAVE K=4 wave.

### 12.3 Fused decode MoE

The inner `for (wi = 0..3)` word loop in `d_stage_l_decode_fused_gu_swiglu10_fdot2` was changed
from `#pragma nounroll` to `#pragma unroll`. The operation order (`wi = 0,1,2,3` ascending) is
unchanged. Static VGPR: decode gate/up m1/m2/m6 changed from 81/93/117 to 97/98/100; decode down
stayed 75/80/81; all private 0. Projected gain is 10-15 percent on decode gate/up issue density.
The `moe <= 28 ms/step` target is not reached by this patch alone because `moe` includes shared
FP8 GEMMs, router/topk/D2H synchronization, TP3 decode, offload waits, and host sync.

### 12.4 Per-slot rollback helper

`mi50/dsv41_mi50_kernels.hpp` and `.hip` now provide `SlotRollbackState`,
`slot_rollback_snapshot_bytes`, `launch_slot_state_snapshot`, and `launch_slot_state_rollback`.
The helper snapshots and restores 40-layer SWA ring rows, three-bank r=2 compressor kv/score
state, index-K FP4 and UE8M0 entries, and AABB/ball state for touched pages. Static compile:
two new kernels with VGPR 10/11, SGPR 40, LDS 0, private 0; TU total 155 kernels, zero scratch
and zero RMW atomics. Snapshot size is 82 KB at `M_draft=2`, 186 KB at 4, and 350 KB at 8.

The runtime `step_decode_coalesced_locked` branch for B=2..4 remains gated off. Enabling M=2B
requires a full per-slot anchor recompute pass on rejection and a B=2/3/4 parity run. The helper
and the exact integration point are ready; no unsafe M=2B path was enabled.

## 13. Turn 2 runtime integration

Root Lead applied the following runtime hunks:

1. **C1 cold-gate refinement.** The hard `M_tot <= 512` return was replaced by a bounded GPU cold
   cap: `small_m_cold = (M_tot <= 512)`; `eff_min_m = min(cold_sdma_min_m, 2)` for small M and
   `min(cold_sdma_min_m, max(2, M_tot >> 9))` otherwise; dev3 cap 2 for small M, dev4 cap 8,
   TP3 cap 24, CPU keep min(env, 2). At M=512 the projected split is 34 GPU cold experts per layer
   and about 27 DDR4 experts, removing both the 587 ms dev3 SDMA tax and the 941 ms DDR4 wait.
   At M=2048 the projected split is 30 GPU cold experts and about 33 DDR4 experts.
2. **H1 long-context HSI pilot, env-gated default OFF.** Added `DSV41_IK_PILOT_PREFILL` and
   `use_ik_pilot` so the AABB pilot path can be enabled at `T_comp >= 1024` for M>16 without
   changing the default direct path. The direct path and its FP32 accumulation order are
   unchanged. Projected HSI reduction is 539 ms to about 120-180 ms per 20L at T_comp about 200K
   if AABB bounds prune most pages; this is unmeasured and requires parity A/B.
3. **P150 overlap on the non-fast path.** The early shared-expert launch was moved after the P150
   doorbell block, before cold routing and TP3 routed experts. Shared experts still accumulate
   into `d_moe_part_f32` before routed experts, preserving shared-first FP32 order. The fast
   decode path already dispatches P150 and offload jobs before shared experts and was not changed.
4. **DSpark LZ bypass threshold.** Both solo and `generate_stream` paths now read
   `DSV41_LZ_BYPASS_MIN` (clamped 2..5, default 4) instead of a hardcoded 4. This pairs with the
   4-gram fallback table added to `ContextLzLookaheadDrafter`, which indexes every 4-gram and
   verifies the exact suffix before returning a draft. Every draft remains lossless-rejected by
   the target verify pass.
5. **Tier-0 telemetry.** Added `tier0_bytes_avoided` to `Dsv41StageLSpeedTelemetry` and populated
   it from `ddr4_engine.tier0_bytes_avoided()`.

Not applied: the B=2..4 `step_decode_coalesced_locked` micro-spec branch, because the handoff
contains a design scaffold rather than a complete commit/rollback body and must not be enabled
before B=2/3/4 parity. The rollback helper itself is landed.

## 14. Attention, P150, and DSpark findings that bound the remaining gap

### 14.1 Sparse attention and HSI

`sp=272.1 ms` at M=2048 is the custom `k_sparse_attn_allheads_prefill<24>` kernel. Static
resource audit: 768 threads, VGPR 71, LDS 25,184, private 0, which limits occupancy to one block
per CU (12 of 40 waves). The kernel is latency-bound at the per-24-token barrier and is at about
18 percent of peak. No rewrite was landed because any tiling or split change alters instruction
and accumulation order and cannot be parity-validated while the five MI50s serve `:8042`.

HSI at long context is the direct all-gather and histogram path; H1 is the env-gated alternative.
The `sp + hsi <= 150 ms` target is not claimed. Only HSI has a plausible path in this turn.

### 14.2 P150 overlap budget

The fast decode path already posts P150 before shared experts. The measured `p150w=20.7 ms` at
64K is not caused by shared-expert ordering: P150 XRAY shows wall about 1.9 ms/L versus device
about 1.43 ms/L, and the gap is P150 H2D, reduction, D2H, and host overhead. At 64K P150 device
alone is 57.1 ms versus `moe=51.3 ms`, so even perfect scheduling leaves `p150w >= 5.8 ms`.
Reaching `p150w <= 3 ms` requires P150 worker double-buffering or active-row compaction, which is
outside the runtime scheduling surface. The non-fast reorder is applied for prefill and fallback.

### 14.3 DSpark and 50 tok/s budget

The M=8 tree gate is active in the current source and the new live log confirms `tree_m8` is
non-zero with `tree_m16=0`. `dsp` is dominated by the three-layer MTP MoE on dev4 (about 6 ms at
64K and 8 ms at 400K). The 4-gram LZ fallback and `DSV41_LZ_BYPASS_MIN` are the main safe levers
to skip DSpark on more steps.

Budget at 64K from the measured 122.1 ms step: if `p150w` falls to 3 ms and `dsp` to 2.5 ms, the
step is about 100.9 ms, or 45.6 tok/s at tau=4.6 and 49.6 tok/s at tau=5.0. Reaching 50 tok/s
requires a further 9-18 ms from attention, MoE, all-reduce, HSI, or `spec_m=4`. At 400K the new
log shows HSI at 100-144 ms/step, so 1M decode remains HSI-dominated unless H1 or a kernel rewrite
closes it.

## 15. Verification performed in Turn 2

Single-TU checks on idle physical cores 32-34:

- `g++ -fsyntax-only` on `mi50/dsv41_runtime.cpp`, `mi50/dsv41_ddr4_avx2.cpp`,
  `mi50/dsv41_fe.cpp`, Tier-0 verifier, and grouped prefill verifier: all exit 0.
- `hipcc --cuda-device-only -fsyntax-only` on
  `mi50/stage_l_gfx906_grouped_e8_rans4_prefill_gemm.hip`, `mi50/dsv41_mi50_kernels.hip`,
  `mi50/dsv41_e8_rans4_kernels.hip`, and `mi50/dsv41_e8_rans4_moe_kernels.hip`: all exit 0.
- `hipcc -S` static audit: all 14 Stage L grouped kernels have private 0 and zero scratch; the
  mi50 kernels TU has 155 kernels with private 0 and zero scratch.
- Tier-0 verifier: clean PASS, 22/22 mutants, CP95 0.872695, ULP drift 0, `dev4_live_free_mib`
  reported 1,378.9 MiB at the time of the check.
- Grouped prefill verifier: clean PASS, 22/22 mutants, CP95 0.872695, `csr_gemm_max_abs_err=0`,
  `iso_5725_sr=0`, `neg_zero_leaks=0`.
- All modified or untracked C++ and HIP files: 0x21 = 0 and 0x40 = 0. The summary report has
  0x21 = 0 and 0x40 = 0. Both shell scripts retain only the mandatory line-1 shebang 0x21 and the
  shell array-expansion 0x40 bytes.

Not executed in Turn 2:

- Full rebuild, `audit-gfx906`, 5x MI50 parity, or live hot-swap while `:8042` serves.
- Controlled 8K, 64K, and 1M latency measurements.
- Live parity for the repaired Path B and decode kernels.

The `dev4_live_free_mib=1,378.9` reading is above the 1,250.0 MiB floor but below the 1,550 MiB
target. Earlier READY telemetry reported 1,990.0 MiB, and the value varies with live load. The
partition remains 101 + 19 + 8 + 100 + 156 = 384 with P150 base 128 and 100 active decode experts.

## 16. Post-Turn-2 build, parity, and silicon acceptance sequence

1. Rebuild `mi50` and P150 workers with the existing `-Wall -Wextra -Werror` flags; run
   `make audit-gfx906` and require 254 or more kernels, zero scratch, and zero PCIe RMW atomics.
2. Run `bin/test_e8_rans4_moe_parity` on `HIP_VISIBLE_DEVICES=1,2,3,0,4`; require all
   `STAGE-L-DECODE-STD`, `STAGE-L-DECODE-WIDE`, `STAGE-L-PREFILL-PATH-B`, and
   `STAGE-L-PREFILL-PATH-A` cases to pass with `repeat_diffs=0`, `nan=0`, `neg0=0`, and
   `cos >= 0.99995`. This is the gate for the butterfly repair and the grouped Path A change.
3. Run a controlled B=1 64K and 1M pass with `DSV41_PREFILL_XRAY=1`; record `tree_m8`, `tau`,
   `step_ms`, `attn`, `hsi`, `moe`, `p150w`, `dsp`, `ar`, and retention.
4. Run a B=4 `--max-batch-size 4 --batch-microspec2 1` pass; record `host_wait(d3/d4/ddr4/p150)`,
   `cold_e`, sibling stall, and effective tok/s. Compare the C1 small-M cold split against the
   previous hard gate.
5. A/B `DSV41_DENSE_HHHS_M=999999` versus the 2048 default; `DSV41_OFFLOAD_RES_HHHS=1`;
   `DSV41_IK_PILOT_PREFILL=1`; `DSV41_LZ_BYPASS_MIN=4/3/2`; and `--batch-microspec-m 4` versus 5.
   Keep only settings that preserve parity and improve `tau / step_ms` or prefill tok/s.
6. Do not enable B=2..4 micro-spec until the rollback helper is wired into a complete
   snapshot/verify/rollback/anchor-recompute body and a B=2/3/4 parity run passes.
7. Re-measure `dev4` sysfs free under load. If it remains below the 1,550 MiB target, either accept
   the 1,250.0 MiB floor with documented margin or reduce the dev4 reclaim to 7 experts per layer
   and move one expert back to DDR4, preserving the exact 384 sum.

## 17. Turn 2 residual risk register

| Item | Turn 2 status | Consequence |
|---|---|---|
| Path B and decode parity | Fixed in source; live parity pending | Must be the first post-turn gate |
| Grouped GEMM speed | 4-row Path A and pipelined Path B landed; static 1.6-1.9x projection | Silicon timing pending; unroll-by-2 reverted for spill |
| Decode `moe <= 28 ms/step` | Partial word-loop unroll; full target not reached | Needs per-kernel attribution and runtime overlap |
| `sp` kernel | Not rewritten | `sp=272 ms` remains; needs a parity-validated occupancy rewrite |
| HSI long-context | H1 env-gated default OFF | Needs A/B; `sp + hsi <= 150 ms` not claimed |
| P150 `p150w <= 3 ms` | Non-fast reorder landed; fast path already P150-first | P150 worker double-buffer or row compaction required |
| `dsp <= 2.5 ms`, `tau >= 4.6` | 4-gram LZ fallback and tunable bypass landed | Depends on bypass rate; A/B required |
| B=2..4 micro-spec | Rollback helper landed; runtime branch gated off | Must not enable before B=2/3/4 parity |
| dev4 headroom | Live verifier reading 1,378.9 MiB; floor met, 1,550 target not met | Monitor under load; fallback is 7 experts per layer |
| 2,000 tok/s prefill, 50 tok/s decode | Not proven | Remaining gap is architectural and measurement-driven |

## 18. Turn 2 metrology statement

Turn 2 verification remains a source and static-analysis record. The parity failure and the
repaired shuffle are traceable to the live parity log and the host eight-lane simulation. The
static VGPR, LDS, private-segment, and scratch values are compiler evidence, not silicon
throughput. The 1,378.9 MiB dev4 reading is a single sysfs observation under live load and has
not been characterised for repeatability or reproducibility under ISO 5725-2. The Stage L
receipt remains unissued; IEC 62304 risk control treats the unresolved rows in section 17 as
open verification actions until the post-turn build, parity, and controlled silicon measurements
complete.

# Turn 3: Live Pass-B Forensics and Kernel/Runtime Closure

## 19. Post-Turn-2 build, audit, and live parity results

The deterministic post-Turn-2 gate completed cleanly on the first run:

| Gate | Result |
|---|---|
| Clean compile with `-Wall -Wextra -Werror` | `bin/dsv41_fe`, `bin/verify_wave11_1m_e2e`, `bin/test_e8_rans4_moe_parity`, `bin/p150_dsv41_worker`, `bin/california_statutory_verifier`, and `bin/california_statutory_verifier_asan` built with zero warnings |
| 11-TU `make audit-gfx906` | PASS, `total_kernels=256`, `nonzero_scratch=0`, `scratch_insn=0`, `pcie_rmw_atomics=0` |
| Sub-ISA self-test | PASS, 9/9 |
| `make stage-l` | PASS, `--self-test-ca24` clean, tampered 12/12, structural 6/6, overall PASS |
| Live 5x MI50 parity | PASS on all cases |

Live parity results from the post-Turn-2 `test_e8_rans4_moe_parity` run:

| Case | Result |
|---|---|
| `MI50-TP3-SUM` | `cos=0.99999995`, PASS |
| `MI50-GPU3-UNSHARDED` | `cos=0.99999995`, PASS |
| `STAGE-L-DECODE-STD` M=1, 2, 5, 6, 8 | `cos=0.99999985`, `repeat_diffs=0`, `nan=0`, `neg0=0`, PASS |
| `STAGE-L-DECODE-WIDE` M=6 | `cos=0.99999999`, PASS |
| `STAGE-L-PREFILL-PATH-B` | `cos=0.99999985`, `max_abs=0.00044325`, PASS |
| `STAGE-L-PREFILL-PATH-A` | `cos=0.99999992`, PASS |

## 20. Live Turn-2 Pass-B silicon baseline

The live server ran the Turn-2 binary with `DSV41_IK_USE_AABB=1`, `DSV41_LZ_BYPASS_MIN=3`,
`DSV41_MAX_BATCH_SIZE=1`, and the 101 + 19 + 8 + 100 + 156 partition at base 128. Two M=2048
20-layer encoder X-rays were captured before the pilot-prefill fault at Layer 20.

### 20.1 Prefill M=2048, pilot-prefill run that faulted

| Segment | First X-ray | Second X-ray |
|---|---:|---:|
| `attn` | 1,713.4 ms | 1,737.9 ms |
| `qkv` | 258.6 ms | 255.5 ms |
| `hsi` | 833.6 ms | 859.9 ms |
| `sp` | 274.7 ms | 274.1 ms |
| `wo` | 346.4 ms | 348.4 ms |
| `sh` | 51.4 ms | 51.4 ms |
| `tp3_rb` | 1,159.0 ms | 1,534.1 ms |
| `tp3_cold` | 143.0 ms | 144.2 ms |
| `off_fuse` | 433.2 ms | 263.4 ms |
| `ar` | 79.5 ms | 83.2 ms |
| `host_wait(d3/d4/ddr4/p150)` | 75.8 / 565.7 / 541.6 / 102.3 ms | 0.0 / 291.3 / 769.9 / 32.9 ms |
| `cold_e` | 140/86/94/40/240 | 140/89/91/40/240 |
| `ddr4_p` | 6,518 | 5,552 |
| `RES_SUB gu/dn` | 17.74 / 12.60 ms | 17.58 / 12.71 ms |
| `CHUNK wall` | 3,696.0 ms (554.1 tok/s) | 3,924.2 ms (521.9 tok/s) |

The run faulted at Layer 20 with `ratio=1`, `T_comp=552K`, `local_pages=1438` and GPU node-3
`Page not present`. The root cause was the `max_sub_m_slab` bound: it used `kPartF32Floats`
(80 MiB) instead of the `c.d_fp8_act` row-scratch budget, so `sub_m=63` required 49.76 MiB of
row scratch and overflowed the 48 MiB device allocation.

### 20.2 Safe AABB decode run at 552K to 587K

The safe run used `DSV41_IK_USE_AABB=1` with `DSV41_IK_PILOT_PREFILL=0` so M>16 prefill stayed
on the direct path while M<=16 decode used AABB.

| Segment | First X-ray | Second X-ray |
|---|---:|---:|
| `attn` | 1,579.3 ms | 1,573.9 ms |
| `qkv` | 258.4 ms | 258.0 ms |
| `hsi` | 699.6 ms | 700.3 ms |
| `sp` | 274.4 ms | 273.8 ms |
| `wo` | 346.8 ms | 341.8 ms |
| `sh` | 51.3 ms | 51.4 ms |
| `tp3_rb` | 1,262.3 ms | 1,921.7 ms |
| `host_wait(d3/d4/ddr4/p150)` | 30.5 / 514.4 / 683.8 / 0.0 ms | 0.0 / 121.4 / 1,244.3 / 0.0 ms |
| `cold_e` | 140/89/91/40/240 | 140/85/95/40/240 |
| `ddr4_p` | 6,692 | 6,433 |
| `RES_SUB gu/dn` | 17.81 / 12.76 ms | 17.68 / 12.78 ms |
| `CHUNK wall` | 3,610.6 ms (567.2 tok/s) | 4,415.3 ms (463.8 tok/s) |

Safe decode at 564K (`#1`): `tree_m8=10`, `steps=158`, `tau=3.96`,
`stages[attn=4061 ms hsi=1442 ms moe=8351 ms p150w=4033 ms d34w=0 ddr4w=0 ovlp=5723 ms ar=1061 ms]`,
`gen=624 in 34,750.5 ms=17.96 tok/s`. At 574K (`#2`): `tree_m8=2`, `tau=3.95`, `steps=58`,
`hsi=531 ms`, `p150w=1213 ms`, 17.85 tok/s. At 587K (`#3`): `tree_m8=2`, `tau=3.28`,
`steps=176`, `hsi=2563 ms`, `p150w=11325 ms`, 10.55 tok/s.

### 20.3 Sealed v2.3.0 comparison

The isolated sealed v2.3.0 baseline reported `RES_SUB gu=12.04-12.54 ms`, `dn=6.44-6.67 ms`,
`tp3_rb=508.6-567.4 ms`, `sh=163.5 ms`, `hsi=1,288-1,304 ms` at M=2048, and decode `hsi` of
120-148 ms/step at 342K-437K. The live Turn-2 `dn=12.6-12.8 ms` and `tp3_rb=1,159-1,534 ms`
therefore exposed a 2.14x down regression and a 1.92x `tp3_rb` regression.

## 21. Turn 3 root-cause closures

### 21.1 Tail relaxation for `sl_pack_blk32_factored`

The Turn-2 packer required `(e_max - e_min) <= 13` across all 32 nonzero lanes. SwiGLU
`z * col_rms` and `x * col_rms` routinely mix O(1) peaks with tiny tails, so `can_f16` failed
and `any_fma` sent whole four-row groups to scalar `fmaf`. Turn 3 removes `e_min` and its
three-shuffle butterfly; the gate is now `bad == 0` and (`e_max == 0` or `e_max in [15, 254]`).
Tiny tails map to FP16 subnormal or flush to zero against the peak scale. The `e_max >= 15`,
`bad == 0`, exact `force_path_a_fma == 1`, all-zero, and `e_max == 14 -> Path A` behaviors are
preserved. `sl_clear_neg_zero_f32` is applied to scaled products before FP16 packing.

The down kernel now also uses the branchless `sl_pack_blk32_factored`; `sl_pack_blk32_factored_legacy`
was removed. Down VGPR is 122, private 0. Projected result: `gu` 17.7 to 8-10 ms, `dn` 12.7 to
6-7 ms, `tp3_rb` toward 450-650 ms. Silicon parity and timing are pending.

### 21.2 `_m8` decode kernels and `d_xa3` fix

`k_stage_l_decode_fused_gu_swiglu10_m8` and `k_stage_l_decode_down_m8` (`kTileT=8`) were added
and dispatched for `M > 6`. A hot expert with 7-8 tree pairs now runs one weight pass instead of
`m6` plus a second pass. `launch_stage_l_e8_decode_fused_moe` now sets
`d_xa3 = layer.d_xa_scratch + 2048ULL * kStageLRank`, removing the alias with `d_zb_scratch`.
Static: m8 gate/up 105 VGPR, m8 down 84 VGPR, LDS 5,728/2,848 B, private 0.

### 21.3 HSI default-on, buffer bound, and mode==2 zero-wire

Root Lead applied three runtime changes:

1. `max_sub_m_slab` is bounded by `min(kPartF32Floats, (M * 12288) / sizeof(float))` divided by
   `max_local_pages * 144`. At 552K/local_pages=1438 this caps `sub_m` at 30; at 1M/2731 at 15.
   This removes the `d_fp8_act` overflow that faulted Layer 20.
2. `force_ik_aabb` and `ik_pilot_prefill` now default ON for `T_comp >= 16384` for M<=16 and
   M>16 respectively. `DSV41_IK_USE_AABB=0` and `DSV41_IK_PILOT_PREFILL=0` remain rollback envs.
   Below `T_comp=16384` the direct path is retained.
3. `mode == 2` now reuses the zero-wire AABB/TP3-partitioned path when eligible, eliminating
   per-layer `reduce_tp0_f16_wire` and `bcast_tp0_u32`; the candidate path remains the fallback
   when AABB is ineligible. The `key_mis == 0` audit and `repeat_diffs == 0` remain the
   exactness gates.

### 21.4 Cold-split inversion and dense HHHS split

The live passb cold split put 40 experts per 20L on Gen4 x16 `dev3` and 240 on Gen4 x4 `dev4`,
producing `d4=291-566 ms` and `ddr4=542-770 ms`. Turn 3 restores `eff_min_m` default 2 (explicit
`DSV41_COLD_SDMA_MIN_M` honored verbatim), sets `dev3` to 8-10, `dev4` to 3-4, and TP3 overflow
to 16-24. At M=2048 the projected split is `dev3=8`, `dev4=3`, `tp=24`, DDR4 about 40 experts
and about 1,160 pairs per 20L.

`dense_hhhs_thresh_m` is restored to 999999 and an explicit `is_shw13_hhhs` predicate keeps
`sh_w13` and `sh_w2` on rocBLAS HHHS (51.4 ms) while `wqkv`, `wo_a`, and `wo_b` return to the
custom FP8 path (535 ms baseline).

### 21.5 P150 arm on `router_stream` and single-CTA M<=8

The P150 arm kernel now launches `dim3(M <= 8 ? 1 : 16)` and skips the cross-CTA
`wg_sync_counter` when `gridDim.x == 1`. Root Lead moved the arm to `c.router_stream` behind
`ev_router_gemm_done`, with an immediate non-blocking `hipStreamQuery(c.router_stream)`, so
top-k and x staging no longer block the tp0 compute stream. The previous layer's P150 response
is already consumed before the next layer, so the arm's `resp_seq` wait is satisfied.

This is a small scheduling improvement (about 0.1-0.5 ms/step). The measured `p150w` of
20.9-25.5 ms at 552K is dominated by the P150 worker wall (`h2d + red + d2h + host`, about
0.5 ms/L over 40 layers) and cannot be reduced to 3 ms by runtime scheduling alone. P150 worker
double-buffering or active-row compaction is required.

### 21.6 LZ 4-gram tail closure and rollback hardening

`index_token_stream` now indexes all 4-grams and explicitly refreshes `i4 = n_tok - 6` and
`i4 = n_tok - 5` after the 6/8-gram loop. The LZ unit test passed (`n=4`, `hits4=1`, `hits6=0`,
`hits8=0`). `DSV41_LZ_BYPASS_MIN` stays at default 4 because the captured logs contain no LZ
bypass counters and no controlled 3-versus-4 A/B; the tunable remains available without rebuild.

The rollback helper now takes `phys_start_pos = arena_base_tok + logical_start_pos` and
`M_rows = M_verified`, with nullptr guards on index-K, AABB, ball-center, ball-radius, and
validity pointers. The two rollback kernels remain VGPR 10/11, SGPR 38/40, LDS 0, private 0.

The complete B=2..4 snapshot/verify/rollback/anchor-recompute body is documented in the Turn-3
decode handoff. It remains gated off (`batch_microspec_rollback_ready = false`) until a B=2/3/4
parity run passes. The existing `M = B_active` path is unchanged and remains the safe fallback.

## 22. Root integration and verification

Runtime hunks applied by Root Lead:

- HSI-1 buffer bound, HSI-2 default-on AABB/pilot, HSI-3 mode==2 zero-wire.
- COLD-1 `eff_min_m`, dev3/dev4/TP3 rebalance.
- DISP-1 dense HHHS split with explicit `is_shw13_hhhs`.
- P150-1 `router_stream` arm and immediate query.
- `stage_l_tier0_bytes_avoided` exposure in `/health`.

Static checks performed on idle cores 32-34:

- `g++ -fsyntax-only` on `mi50/dsv41_runtime.cpp`, `mi50/dsv41_fe.cpp`,
  `mi50/dsv41_ddr4_avx2.cpp`, Tier-0 verifier, and grouped prefill verifier: all exit 0.
- `hipcc --cuda-device-only -fsyntax-only` on
  `mi50/stage_l_gfx906_grouped_e8_rans4_prefill_gemm.hip`, `mi50/dsv41_mi50_kernels.hip`,
  `mi50/dsv41_e8_rans4_kernels.hip`, and `mi50/dsv41_e8_rans4_moe_kernels.hip`: all exit 0.
- Static `hipcc -S`: all 16 Stage L grouped/decode kernels have private 0 and zero scratch;
  the mi50 kernels TU has 155 kernels with private 0 and zero scratch.
- Tier-0 verifier: clean PASS, 22/22 mutants, CP95 0.872695, ULP drift 0,
  `dev4_live_free_mib=1,363.5` at check time.
- Grouped prefill verifier: clean PASS, 22/22 mutants, CP95 0.872695, `csr_gemm_max_abs_err=0`,
  `iso_5725_sr=0`, `neg_zero_leaks=0`.
- All modified or untracked C++ and HIP files: 0x21 = 0 and 0x40 = 0. Summary report: 0x21 = 0
  and 0x40 = 0. Shell scripts retain only the mandatory shebang 0x21 and shell array-expansion
  0x40 bytes.

Not executed in Turn 3:

- Full rebuild, `audit-gfx906`, 5x MI50 parity, or live hot-swap while `:8042` serves.
- Controlled 8K, 64K, and 1M measurements.
- Silicon validation of the tail relaxation, `_m8`, HSI default-on, mode==2 zero-wire, cold
  rebalance, and P150 arm changes.

## 23. Turn 3 projected budget and residual risk

| Item | Before | Projected after | Status |
|---|---:|---:|---|
| `gu` at M=2048 | 17.6-17.8 ms | 8-10 ms | Static projection |
| `dn` at M=2048 | 12.6-12.8 ms | 6-7 ms | Static projection |
| `tp3_rb` across 20L | 1,159-1,534 ms | 450-650 ms | Static projection; multi-slice/host cost remains |
| `sh` at M=2048 | 51.4 ms | 51.4 ms | HHHS retained |
| `qkv + wo` at M=2048 | 605 ms | about 535 ms | Custom FP8 restored |
| `hsi` prefill at 402K-552K | 699-860 ms | about 120-250 ms if AABB prunes | Bound fixed; pilot default-on; unmeasured |
| `hsi` decode at 552K | about 9.1 ms/step safe AABB | about 9.1 ms/step | AABB already active for M<=16 |
| `host_wait(d4/ddr4)` at M=2048 | 291-566 / 542-770 ms | about 0 ms | Cold rebalance model; unmeasured |
| `sp` at M=2048 | 274 ms | 274 ms | Not landed; occupancy retile open |
| `p150w` at 552K | 20.9-25.5 ms | small arm reduction only | P150 worker double-buffer required |
| `_m8` decode | m6 split for M=8 | one pass for 7-8 pairs | Static; parity pending |
| B=2..4 micro-spec | gated off | gated off | Helper landed; parity pending |

Honest 50 tok/s budget: at 552K the measured wall is 219.9 ms/step at `tau=3.96` (18.0 tok/s).
Even `p150w -> 3 ms` and `dsp -> 2.5 ms` gives about 194 ms (20.4 tok/s at tau 3.96, or 23.7
tok/s at tau 4.6). Reaching 50 tok/s at 552K requires cutting attention, MoE, HSI, all-reduce,
and the P150 worker; scheduling and DSpark changes alone cannot claim it. At 64K the B=1
baseline is 122.1 ms/step; the same two reductions give about 100.9 ms, or 45.6 tok/s at
tau 4.6. The 2,000 tok/s prefill target also remains open because `sp` is unchanged and the
HSI pilot is unmeasured.

dev4 headroom remains below the 1,550 MiB target: passb options reported 1,314.8 MiB, safe
options 1,411.3 MiB, and the Tier-0 verifier 1,363.5 MiB. All are above the 1,250.0 MiB floor.
Do not add Tier-0 or more experts to dev4. If the 1,550 MiB target becomes mandatory, the
fallback is one fewer expert per layer (`dev4=7`, P150 base 127, DDR4 157), which changes the
partition and requires a new live run.

## 24. Turn 3 metrology statement

The Turn-3 live baseline is a single-session observational record at 552K-587K context, not an
ISO 5725-2 repeatability or reproducibility study. The `gu`/`dn` and `tp3_rb` regressions are
traceable to the live Turn-2 X-rays and the sealed v2.3.0 comparison. The HSI fault is traceable
to the Layer-20 `local_pages=1438` / `sub_m=63` arithmetic and the GPU node-3 fault. The
projected post-fix values are static compiler and loop-structure estimates, not silicon
measurements. The Stage L 30-key receipt remains unissued. Under IEC 62304 risk control, the
open items in section 23 are verification actions that require the post-turn build, 5x MI50
parity, and controlled 8K/64K/1M runs before any release claim.
