# Stage K (`CA-22S`) Surgical Execution Plan & Disjoint File Ownership

## Hard Concurrency & Hygiene Rules
- **`lead` Zero-Polling Lock:** After Step-1 pre-flight and `3` subagent spawns, `lead` MUST immediately invoke `wait_agent(timeout_ms=3600000)` with `0` intermediate `bash` polling calls.
- **Disjoint File Matrix (Zero Cross-Stream Edit Collisions):**
  - `radix-ingest-dma` owns: `mi50/dsv41_ddr4_avx2.hpp`, `mi50/dsv41_ddr4_avx2.cpp`, `mi50/dsv41_nvme_kv_cache.hpp`, and `stage_k/tools/stage_k_radix_ingest_dma_verifier.cpp`.
  - `prefill-wave-slice` owns: `Makefile`, `mi50/Makefile`, `mi50/dsv41_runtime.hpp`, `mi50/dsv41_runtime.cpp`, `tools/california_statutory_verifier.cpp`, and `stage_k/tools/stage_k_prefill_wave_slice_verifier.cpp`.
  - `tier0-decode-1m` owns: `mi50/dsv41_tier0_fp8_expert_cache.hpp`, `stage_k/formal/Solution.lean`, and `stage_k/tools/stage_k_tier0_decode_1m_verifier.cpp` (plus sends exact 15-line runtime include/call snippet via `send_message` to `prefill-wave-slice` if runtime hook glue is needed).
  - `lead` owns: `iso-audit-pack/receipts/stage_k_1m_flat_speed_spine_receipt.json`, post-patch `make audit-gfx906`, `CA-22S` `28/28` + `12/12` controls replay, `bin/iso_release_gate` (`10/10`), and root `SHA512SUMS.txt.slhdsa` (`29,792 B`).

## Per-Stream Verifier & Gate Targets
1. **`radix-ingest-dma` (`stage_k/tools/stage_k_radix_ingest_dma_verifier.cpp`):**
   - Benchmark & verify `1..64`-block (`128..8,192`-token) contiguous radix slab coalescing (`1` completion fence per contiguous run, `0` bit diffs across all `4` KV slots x `113,920 B`), DDR4 AVX2 throughput `>= 1,500,000 tok/s`, NVMe `.kvblk` v3 sequential batch read `>= 450,000 tok/s`, and `12/12` cluster-independent mutation checks (`3` clusters x `4` mutants, `-O3 == ASan/UBSan` `cmp == 0` with timing sidecar separated from stdout JSON).
2. **`prefill-wave-slice` (`stage_k/tools/stage_k_prefill_wave_slice_verifier.cpp` & `tools/california_statutory_verifier.cpp`):**
   - Enable `-DDSV41_FP8_PERM_UNPACK=1` in `Makefile` / `mi50/Makefile`; lock `K = 4` (`8,192`-token) encoder wave default + `512`-row prefill fair decode yield (`prefill_sibling_stall_max_ms <= 250.0` vs. `>100,000 ms` un-sliced stall); verify `12/12` mutation checks (`2` clusters x `6` mutants, `-O3 == ASan/UBSan` `cmp == 0`).
   - Add `--stage-k-1m-speed-receipt` and `--self-test-ca22s` (`Gate CA-22S-STAGE-K-1M-FLAT-SPEED-SPINE`) to `tools/california_statutory_verifier.cpp`, preserving `27/27` backward compatibility when omitted and rejecting `12/12` tampered CLI negative controls (`exit = 1`) on both `-O3` and `ASan/UBSan`.
3. **`tier0-decode-1m` (`mi50/dsv41_tier0_fp8_expert_cache.hpp`, `stage_k/formal/Solution.lean`, `stage_k/tools/stage_k_tier0_decode_1m_verifier.cpp`):**
   - Implement `Tier0Fp8ExpertCache` (heap-backed for `8 MiB` `RLIMIT_STACK`, `0` `!` chars): deterministic clock-probed ring cache storing unpacked `E4M3` weights + FP32 block scales from `E8-RANS4` experts (`0` ULP drift vs. uncached unpack, `>= 0.75` hit rate on Zipfian coding/biopharma expert traces).
   - Verify `M = 4` speculative burst verification on `KdlKolmogorovDrafter` (`T = 0` bit-exact, `T > 0` `CA-20` NX `t = 1` Koksma exact) and `O(1)` bounded active KV working set at `1,048,576` tokens (`decode_1m_vs_64k_retention_ratio >= 0.85`), killing `16/16` mutants across `3` clusters (`12 + 12 + 16 = 40/40` Stage K mutants across `8/8` independent clusters, `LCB95 = 0.927842`).
   - Prove all `4/4` theorems in `stage_k/formal/Solution.lean` and pass `lake env .lake/build/bin/comparator --nanoda $NANODA --solution Solution.lean` (`ALL_GATES_PASSED`).
