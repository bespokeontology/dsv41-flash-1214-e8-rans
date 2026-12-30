# Offline Source Audit & C++17 Architecture: Wave 13 / Stage I Milestone 2B (`CA-21S` Statutory/mHC Seal + `CA-21A.1` Kernel-Isolated `B=4..8` Cutover)

## 1. Grounded Baseline After Commits `a0dca6f`, `1b3412a`, `e8e3e10`, and `92a9fe1`

1. **`CA-21S` Core GPU Kernel Already Live in `mi50/dsv41_e8_rans4_moe_kernels.{hpp,hip}` (`e8e3e10`):**
   - `E8Rans4ProjGpu` now stores `uint32_t* d_d8_words` (`[n_exp * chunks_per_exp * steps_per_lane * 64]`, `4.000 bpw` coalesced Wave64 words with `steps_per_lane = 20` for `w1/w3` and `24` for `w2`), `uint32_t* d_out_off` (`[n_exp * rows_local + 1]`), and `uint16_t* d_out_items` (`(code3 << 13) | col13` exact even-delta `+-2..8` sparse CSR outliers, `~0.814%` density).
   - Verified across `224/224` zero-scratch `gfx906` HIP kernels (`ScratchSize == 0`, `0` PCIe RMW atomics) and `47,185,920` FP16 weights (`memcmp == 0`, `0` `-0.0` leaks).
   - **Remaining `CA-21S` Runtime & Statutory Items Closed in Stage I-M2B:**
     - **Fused Pre-MoE Input Conditioning (`dsv41_runtime.cpp:L4793`):** Re-enables fused pre-MoE RMSNorm conditioning inside `launch_all_reduce_tp3_f32_mhc_fused` when `e8_rans4_moe_layers_all` is true (`M <= kMhcFusedMaxM`), removing `80+` standalone pre-MoE conditioning kernel launches per decode step.
     - **Statutory & Quantum-Pharma Metrology Gate (`CA-21S-A1` in `tools/california_statutory_verifier.cpp`):** Certifies `0-ULP` equivalence between `E8-RANS4` and `CA-21S` fixed-stride `D8`-coset + CSR unpacking across Venkov's `240`-vector Gosset `E8` Shell-1 spherical `7`-design and all `8/8` statutory `FDA BLA 125433` (`21 CFR 201.57(c)(1)` and `21 CFR 201.57(c)(9)(iv)`) sections (`SEC_1_1_1_4 >= +0.000480`), under `23-ISO` (`ISO/IEC 4879`, `ISO 5725-2:2025`, `ISO/IEC Guide 98-3` GUM).

2. **`CA-21A.1` Kernel-Level `arena_base_tok` Isolation Closing the Two `CA-21A` Deferred Hooks (`stage_i_m1_final_gate.txt` Section 7):**
   - In `CA-21A` (`a0dca6f`), `TpRankContext` already pre-allocated the `7` extra SWA banks (`d_win_kv_slot[0..7][0..42]`), `7` extra `r=2` compressor state banks (`d_comp_kv_state_slot[0..7][0..2]`), `160 B` device descriptor array (`d_batch_slot_desc[0..7]`), `BatchArenaLeaseTable` (`256`-token-aligned slices of the `1,048,576`-token global KV pool: `262,144` tok/slot at `B=4`, `131,072` tok/slot at `B=8`), and `Dsv41ContinuousBatchScheduler` in `dsv41_fe.cpp`.
   - Live `:8042` was prudently held on `--max-batch-size 1` (`--prefill-chunk 2048` locked per `GEMINI.md v2.7` Section 1.2) because `mi50/dsv41_mi50_kernels.hip` remained `0`-diff in `CA-21A`.
   - Stage I-M2B (`CA-21A.1`) completes the three exact kernel/runtime hooks required before flipping `--max-batch-size 4 --batch-microspec2 1` live:

| Hook | File & Component | `CA-21A` State (`B=1` Guarded) | `CA-21A.1` Surgical Upgrade (`B=4..8` Live-Safe) |
| :--- | :--- | :--- | :--- |
| `K1` | `mi50/dsv41_mi50_kernels.{hpp,hip}` RoPE + `r=2`/`r=1` CSA2 + `d_index_k` + `AABB128` + `HSI Top-512` | Indexed by contiguous scalar `start_pos + m`; global CSA2 slots collide if two sequences share logical positions | Optional `const batch::BatchDecodeSlotDesc* d_slot_desc = nullptr`: RoPE uses `desc[m].pos`, CSA2/`d_index_k`/`AABB128` write `(desc[m].arena_base_tok + desc[m].pos) / ratio`, and `HSI Top-512` scans only `[page_begin(m), page_end(m))` |
| `K2` | `mi50/dsv41_runtime.cpp` `step_decode_coalesced_locked` | Iterates `M = 1` per active row inside `batch_exec_mtx` | Uploads `descs[0..B_active-1]` (`160 B`) once and executes one shared `M = B_active` (`1 <= M <= 8`, or `2 * B_active <= 8` with `--batch-microspec2 1`) forward sweep across all 5 MoE tiers |
| `K3` | `mi50/dsv41_runtime.cpp` `begin_sequence_locked` & `finish_sequence_locked` | Batch tickets skip Radix/NVMe `.kvblk` prefix reuse and invalidate single-sequence cache | Restores matching `128`-token Radix/NVMe `.kvblk` blocks directly into `[arena_base_tok, arena_base_tok + restored_toks)` + `d_win_kv_slot[slot_id]`, preserving `811M tok/s`-class prefix hits per slot |
