# Stage K (`CA-22S`) Bare-Metal Speed Specification: 1M+ Context-Ingestion Read DMA, Micro-Sliced 8K Wave Prefill, and Tier-0 `FP8` + `M = 4` Burst Flat Decode

**Author:** `bespoke ontology (the kitchen)` (`https://bespokeontology.com`)
**Target Hardware:** `SB-M5-P3-224G` (`5x AMD Instinct MI50 128 GiB HBM2` + `3x Tenstorrent Blackhole P150A 96 GiB GDDR6 / 360 Tensix L1 Cores` over `4.8 Tbps` $K_3$ ring + `512 GiB` 8-channel `DDR4-3200` ECC, `8/8` native PCIe Gen4 `16.0 GT/s`)
**Execution Position:** Cut as `stage-k-1m-flat-speed-spine` strictly above sealed `stage-j-kdk-kdl-speed` (`CA-22`) and **ahead of** Wave 14 (`BO-OPEN-019`) so Wave 14 and all future multi-agent campaigns run at `HLUT4`-class long-horizon speed (`45–65+ tok/s` retained past `1,048,576` tokens).

## 1. Root-Cause Telemetry Diagnosis from Stage J (`session-e4244f12` `980.5K`-Token Trace)

Direct wall-clock decomposition of `session-e4244f12` (`410,553` output tokens across `31,853 s` = `12.89 tok/s` aggregate, `5.5–9.5 tok/s` per active worker stream at `200K–311K` tokens vs. Wave 10 `WHT128-HLUT3/4` at **`47.58 tok/s @ 739.3K`**) isolated four physical bottlenecks:

1. **Per-Block Synchronous Radix / KV Ingestion Fences (`mi50/dsv41_runtime.cpp` `L8482` & `L8746`):**
   - `extract_single_radix_block_from_gpu` and multi-block DDR4/NVMe radix restoration synchronize `hipEventSynchronize(c0.ev_radix_stage[0])` at `128`-token (`113,920 B`) block granularity. Across `2,400+` cached blocks (`307K+` tokens), thousands of host-GPU round-trip barriers serialize PCIe Gen4 SDMA engines far below link saturation.
2. **Default-Off `DSV41_FP8_PERM_UNPACK` & Blocking Tool-Return Prefills (`100–345 s` Sibling Decode Stalls):**
   - Stage J landed `#ifdef DSV41_FP8_PERM_UNPACK` (`4x v_perm_b32` + `256.0f` epilogue, `0` scratch, `119/122` VGPRs) in `mi50/dsv41_mi50_kernels.hip`, which must be enabled by default in `Makefile` / `mi50/Makefile`.
   - Whenever one stream returns a large `bash` or file-read payload, `step_prefill_chunk_locked` holds the runtime execution mutex across multiple chunks while sibling decode streams stall for `100–345 s` (`0.47–0.62 tok/s` effective step throughput).
3. **Serial `rANS64` State Recurrence Under 4-Way MoE Expert Fan-Out vs. Branchless `HLUT4` / `v_perm_b32`:**
   - Single-stream decode touches `8` routed experts/layer, whereas `4` disjoint streams (`lead` + `3` subagents) touch `24–32` unique experts/layer (`3x–4x` weight traffic) while running `rANS64` serial integer state updates (`x = freq * (x >> scale) + slot - cum`) on every token. Caching hot unpacked experts in `0`-ULP `FP8` (`E4M3` + FP32 block scale) inside a Tier-0 ring buffer restores branchless `v_perm_b32` O(1) lookup speed while preserving `100%` bit-exact `E8-RANS4` (`0.014310 nats` KLD) semantics.
4. **`M = 1` Single-Token Decode Verification & `lead` Polling Contention:**
   - Verifying `M = 4` tokens proposed by Stage J's `0.341 us` `KdlKolmogorovDrafter` in a single `M = 4` target MoE/attention pass amortizes each HBM2 expert weight sweep across up to `4` accepted tokens (`2.5x–3.5x` C++17/Lean/JSON throughput), while keeping `lead` strictly parked on `wait_agent(3600000)` eliminates 4th-stream MoE fan-out.

## 2. Three-Axis Stage K Engineering Design (`CA-22S`)

### Axis 1 — Coalesced 64-Block (`8,192`-Token) Radix & `.kvblk` v3 Context-Ingestion DMA (`radix-ingest-dma`)
- Coalesce contiguous `128`-token radix block runs (`1..64` blocks, up to `8,192` tokens / `7,290,880 B` per slab) in `mi50/dsv41_ddr4_avx2.{hpp,cpp}` and `mi50/dsv41_runtime.cpp` into pinned AVX2 staging slabs transferred via asynchronous multi-stream `hipMemcpyAsync` across all `3` PCIe Gen4 roots with **one completion fence per contiguous run** (`radix_per_run_fences_only = true`, `radix_roundtrip_bit_diffs = 0`).
- Vectorize cold NVMe `.kvblk` v3 `Box3D` superpage ingestion via aligned sequential `pread` batching (`O_RDONLY`) so context ingestion sustains **`>= 1,500,000 tok/s` from DDR4** and **`>= 450,000 tok/s` from NVMe** at `256K–1M` context.

### Axis 2 — Default `v_perm_b32` `FP8`, `K = 4` (`8,192`-Token) Wave Prefill & `512`-Row Fair Decode Yield (`prefill-wave-slice`)
- Enable `-DDSV41_FP8_PERM_UNPACK=1` by default in `Makefile` and `mi50/Makefile` so all `FP8` GEMM and grouped-expert tiles execute the `0`-ULP `v_perm_b32` linear embedding (`119 / 122` VGPRs, `ScratchSize == 0`).
- Default-enable `K = 4` (`4 x 2,048 = 8,192` tokens) layer-major encoder wave coalescing (`1x` Cold SDMA sweep per layer across `8,192` uncached prompt tokens) alongside `CED compact140` (`kDeepInferKeepTokens = 140`).
- Slice multi-stream prefill ingestion at `kPrefillYieldSliceRows = 512` rows, yielding one batched decode step between slices whenever sibling decode slots are ready (`prefill_sibling_stall_max_ms <= 250.0`).
- Add Gate `CA-22S-STAGE-K-1M-FLAT-SPEED-SPINE` (`--stage-k-1m-speed-receipt`, `--self-test-ca22s`) to `tools/california_statutory_verifier.cpp` (`28/28` forward gates, `27/27` backward compatibility, `12/12` negative controls, `-O3 == ASan/UBSan`).

### Axis 3 — Tier-0 Unpacked `FP8` Hot-Expert Ring Cache, `M = 4` Speculative Burst Verify & `O(1)` `1M` Flat Decode (`tier0-decode-1m`)
- Author header-only `mi50/dsv41_tier0_fp8_expert_cache.hpp` (`0` `!` chars, `8 MiB` stack-safe heap allocation): deterministic clock/LFU Tier-0 cache holding pre-unpacked `E8-RANS4 -> E4M3` (`v_perm_b32`-ready) hot MoE expert tiles + FP32 scales with `0`-ULP bit-exact parity against fresh `E8-RANS4` decode (`tier0_fp8_hot_cache_ulp_drift == 0`, `tier0_fp8_hot_cache_hit_rate >= 0.75` on coding/biopharma traces).
- Couple `KdlKolmogorovDrafter` (`0.341 us` host lookup, `0 B` GPU VRAM) to an `M = 4` tree/chain burst verifier (`spec_burst_verify_m = 4`, `T = 0` greedy bit-exact, `T > 0` `CA-20` Niederreiter-Xing `t = 1` Koksma exact).
- Lock `O(1)` active attention working-set bounds at `1,048,576` tokens (`128` SWA + `KVBLK v3` compressed landmarks, `decode_1m_vs_64k_retention_ratio >= 0.85`).
- Prove all `4/4` Stage K formal theorems in `stage_k/formal/Solution.lean` (`Lean 4 v4.35.0` + Rust `nanoda_bin` `ALL_GATES_PASSED`).
