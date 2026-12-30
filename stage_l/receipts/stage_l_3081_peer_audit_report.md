# Stage L (CA-24) Independent Systems-Engineering Verification and Live Silicon Telemetry Audit

## 0. Audit identity and verdict

| Item | Value |
|---|---|
| Repository | current working tree |
| Branch | `stage-l-neon-2000p-50d-kdk-kdl` |
| HEAD | `b3c5de3` (`v2.3.0-wave14-bo019-rotational-kdl`) |
| Target release tag | `v2.4.0-stage-l-neon-2000p-50d-kdk-kdl` |
| Target tag state | ABSENT |
| Commits since base | 0 |
| Stage L tree state | uncommitted; `stage_l/` untracked |
| Runtime boundaries | read-only; no writes to `mi50/`, `p150/`, or live weights; no server restart, stop, or HTTP query on port 8042; no heavy OpenMP batch calibrators; no Python files authored |
| Evidence snapshot | FE Stage L log 305,962 B / 1,264 lines; P150 Stage L log 1,091,263 B / 8,260 lines; later live tail 382,752 B / 1,551 lines and 1,625,995 B / 12,311 lines; logs were still growing during the audit |

**Overall verdict: NOT RELEASE-READY.** The Lean 4 formal gate and the standalone verifier execution gate pass, but the Stage L release receipt, release tag, Stage L DHF archive, current FIPS 205 seal, CA-24 gate count, and live performance targets do not pass. The live silicon measurements are far below the contract: maximum observed prefill is 736.8 tok/s against 2000 tok/s, and aggregate decode is 12.93 tok/s against 50 tok/s. Several headline Stage L mechanisms are dead, verifier-only, or telemetry-only.

| Gate | Required | Observed | Verdict |
|---|---|---|---|
| Lean 4 build, 4 theorems | 4/4, 0 `sorry` | clean rebuild 1,282 jobs; 4/4 theorem PASS | PASS |
| Comparator and Rust nanoda replay | 10/10 AST, 4/4 theorems, permitted axioms only, rc=0 | `ALL_GATES_PASSED`; 9,181 declarations typechecked; rc=0 | PASS |
| Stage L verifier mutants | 64/64, aggregate CP95 >= 0.954 | 20/20 + 22/22 + 22/22 = 64/64; one-sided CP95 0.954270 | PASS with caveats |
| O3 versus ASan deterministic JSON | byte-identical | three pairs byte-identical; no sanitizer reports | PASS |
| CA-24 self-test controls | 12 tampered + 6 structural rejected | 12/12 + 6/6, O3 and ASan | PASS |
| 30-key Stage L receipt | present, valid, <= 2 KB | ABSENT; no generator found | FAIL |
| CA-24 30/30 | 30/30 | current CA receipt 29/29; 30/30 only with synthetic receipt | FAIL |
| Stage L DHF archive | present and verified | ABSENT; wave14 archive used as fallback | FAIL |
| FIPS 205 29,792 B seal | valid over current tree | signature over old manifest; verify FAIL at `Makefile`; 0 Stage L entries | FAIL |
| Live prefill at 8K, 64K, 1M | >= 2000 tok/s | max 736.8 tok/s; 0/324 entries >= 2000; no 8K or 1M measurement | FAIL |
| Live decode at 64K, 1M | >= 50 tok/s | aggregate 12.93 tok/s; max 32.15; 0/235 >= 50; no 1M measurement | FAIL |
| 1M versus 64K decode retention | >= 0.990196 | no 1M measurement; observed context range 13,903 to 276,741 tokens | FAIL |
| `dev4 >= 1250 MiB` Wayland headroom | preserved | 1,340 MiB at READY; 662 to 732 MiB live under load | FAIL under load |
| `p150_decode_experts_active = 100` | 100 | 72; forcing 100 breaks expert-sum invariant | FAIL |
| `spec_mean_accepted_tokens >= 2.5` | >= 2.5 | aggregate 2.45; per-request mean 2.79 | FAIL or definition-dependent |
| `gfx906_nonzero_scratch_kernels = 0` | 0 | new TU 12 kernels, 0 scratch; 11-TU audit 249 kernels, 0 scratch | PASS with audit caveat |
| `neg_zero_leaks = 0` | 0 | new decode clears outputs; old prefill path does not; verifier field hardcoded | NOT PROVEN |
| KDK/KDL/clinical zero drift | zero drift | no direct live numeric evidence; only model and verifier evidence | NOT PROVEN |
| Stage L option claims | active behavior | only two options consumed; six telemetry-only | FAIL |

## 1. Scope, method, and provenance

This audit was performed independently against the live working tree and the running Stage L process. It did not modify `mi50/`, `p150/`, live weight checkpoints, or the inference server. It did not issue an HTTP request to port 8042. Verifier runs used `taskset -c 32-34,57`, `nice -n 10`, and `ulimit -s 8192` so that the live server cores were not intentionally disturbed.

The evidence base has four parts:

1. Source and artifact inspection of `stage_l/`, the Stage L diff from `b3c5de3`, and the running process command line.
2. A clean Lean 4 v4.35.0 rebuild and comparator run with Rust `nanoda_bin`.
3. Sequential O3 and ASan/UBSan execution of the three Stage L verifiers and CA-24 self-tests, with byte-level JSON comparisons.
4. A fixed-snapshot and live-tail parse of the FE Stage L log and P150 Stage L log, including per-entry prefill/decode tables and P150 decode XRAY windows.

The logs were still growing during the audit. Prefill and decode figures below are a fixed snapshot plus a live-tail check; they are not a controlled benchmark. The live server was running with `batch_enabled=0`, `batch_slots=0`, `hip_graph=0`, `tree_m16=0`, and `p150_decode_experts=72`.

## 2. Formal verification: Lean 4 and nanoda

### 2.1 Build and replay

The toolchain is Lean 4 v4.35.0 with Lake 5.0.0 and Mathlib pinned to v4.35.0. The audit deleted only the generated `Challenge`, `Solution`, and `Comparator` build artifacts and rebuilt from source:

```text
lake build
BUILD_EXIT=0
Build completed successfully (1282 jobs).
```

The comparator was then run with the independent Rust nanoda kernel checker:

```text
lake env .lake/build/bin/comparator --nanoda <nanoda_bin> --solution Solution.lean
```

Observed result:

```text
[COMPARATOR] 10/10 shared definition/prop kernel ASTs identical (Challenge == Solution)
[COMPARATOR] PASS theorem BespokeOntology.StageL.thm_csr_grouped_gemm_algebraic_equivalence : BespokeOntology.StageL.Prop_CsrGroupedGemmAlgebraicEquivalence | axioms=[]
[COMPARATOR] PASS theorem BespokeOntology.StageL.thm_exponent_factored_bf16_to_fp16_lossless : BespokeOntology.StageL.Prop_ExponentFactoredBf16ToFp16Lossless | axioms=[Classical.choice]
[COMPARATOR] PASS theorem BespokeOntology.StageL.thm_double_buffered_dma_no_aliasing : BespokeOntology.StageL.Prop_DoubleBufferedDmaNoAliasing | axioms=[]
[COMPARATOR] PASS theorem BespokeOntology.StageL.thm_spec_m_greedy_and_kdl_radon_nikodym_exactness : BespokeOntology.StageL.Prop_SpecMGreedyAndKdlRadonNikodymExactness | axioms=[Classical.choice]
[COMPARATOR] PASS Solution.lean escape audit (0 forbidden tokens)
[COMPARATOR] PASS independent Rust nanoda_bin kernel verification (rc=0)
[COMPARATOR] ALL_GATES_PASSED
```

The comparator exit code was 0. The saved `stage_l/receipts/lean_comparator.log` is byte-identical to the fresh comparator output.

The direct nanoda run reported:

```text
NANODA_DIRECT_EXIT=0
Checked 9181 declarations with no typechecker errors, 1 pretty printer errors: [
    "Unable to print axioms",
]
```

The pretty-printer error is post-check noise: `print_axioms` defaults true while no pretty-printer destination is configured. The typechecker ran first and accepted all 9,181 declarations. The export contains real proof terms for all four theorems, not only theorem statements.

### 2.2 Axiom closures and escape hatches

The comparator's printed `axioms=` column is not the full proof-body closure. In Lean 4.35, imported theorem declarations have `value? = none` in the environment built by `importModules`; the comparator's DFS therefore walks only the statement closure. Independent `#print axioms` gives the real closures:

| Theorem | Actual axiom closure | Permitted |
|---|---|---|
| `thm_csr_grouped_gemm_algebraic_equivalence` | `propext`, `Classical.choice`, `Quot.sound` | yes |
| `thm_exponent_factored_bf16_to_fp16_lossless` | `propext`, `Classical.choice`, `Quot.sound` | yes |
| `thm_double_buffered_dma_no_aliasing` | `propext`, `Quot.sound` | yes |
| `thm_spec_m_greedy_and_kdl_radon_nikodym_exactness` | `propext`, `Classical.choice`, `Quot.sound` | yes |

No `sorryAx`, `Lean.trustCompiler`, `ofReduceBool`, custom axiom, `unsafe`, or `partial` appears in the four-theorem closure. No `sorry`, `admit`, `native_decide`, `implemented_by`, `skipKernelTC`, or extern-attribute token appears in `Challenge.lean` or `Solution.lean`. The comparator imports with `trustLevel := 0`, and nanoda independently rechecks the exported terms.

### 2.3 Theorem fidelity

| Theorem | Sound | Fidelity assessment |
|---|---|---|
| CSR-grouped GEMM algebraic equivalence | yes | Sound but abstract. It cancels a full token permutation and an orthogonal matrix `Q` with `Q^T Q = 1`; it does not model E8/RANS4 decompression, routed subsets, top-k weights, CSR offsets, SwiGLU, or numerical error. `Q^T Q = 1` permits reflections, so the `SO(d)` label is stronger than the statement. |
| Exponent-factored BF16 to FP16 lossless | yes | Faithful to the C++ BF16-to-FP16 conversion rule: exponent identity, bias offset 29, `m << 3`, and exponent range are correct. It is real-number equality, not IEEE bit packing; it excludes zero/subnormal inputs and the Path A fallback. It does not prove the kernel's FP32-product-to-FP16 step. |
| Double-buffered DMA non-aliasing | yes | Faithful ordering abstraction: parity models ping-pong slots and the hypotheses match the intended event ordering. It has no addresses, buffers, or event objects; it is conditional on the ordering inequalities and does not prove that the event protocol enforces them. |
| Spec-M greedy plus KDL Radon-Nikodym | yes | The Radon-Nikodym marginal identity is algebraically faithful. The greedy prefix theorem is tautological: `draft` does not appear in the conclusion, and the acceptance convention is shifted (`draft (k+1) = targetArgmax k`, with `draft 0` never read). It mirrors the C++ verifier convention but is weaker than a full speculative acceptance and halting proof. |

### 2.4 Comparator and formal-gate weaknesses

1. The comparator's own axiom DFS under-reports proof-body axioms. Independent `#print axioms` and nanoda are required to establish the permitted closures.
2. Nanoda replay is optional. `comparator.json` says `require_nanoda_replay: true`, but `Comparator.lean` never reads that file and still prints `ALL_GATES_PASSED` when `--nanoda` is omitted.
3. The 10/10 shared-AST check is vacuous by import design: `Solution.lean` imports `Challenge` and does not redeclare the ten names, so the two environments literally share the constants.
4. The forbidden-token scan reads only the `--solution` file, not `Challenge.lean` or `Comparator.lean`. Independent scanning found no forbidden tokens in those files; the only hits in `Comparator.lean` are the token list and its own `partial` DFS helper.
5. `comparator.json`'s `max_loc_per_theorem: 220` is not enforced. All four proofs are well under 220 lines.

**Formal verdict: PASS for soundness and kernel replay; qualified for fidelity.** The four theorems are kernel-checked and use only permitted axioms, but they do not establish the 30-key performance, telemetry, E8-RANS4, or KDK/KDL clinical claims.

## 3. Verifier execution, CA-24, and release artifacts

### 3.1 O3 and ASan/UBSan runs

All three prebuilt O3 binaries and their ASan/UBSan counterparts ran clean with exit code 0 under `ulimit -s 8192` and the constrained core set. No `SURVIVED mutant` line and no sanitizer report appeared.

| Run | Exit | Mutants | Deterministic result |
|---|---:|---|---|
| `bin/stage_l_context_ingest_verifier` (O3) | 0 | 20/20 | `clean=PASS`, CP95 0.860892 |
| `build/stage_l/stage_l_context_ingest_verifier_asan` | 0 | 20/20 | same deterministic JSON |
| `bin/stage_l_grouped_prefill_2000_verifier` (O3) | 0 | 22/22 | `clean=PASS`, max_abs 0.000e+00, sr 0.000e+00 |
| `build/stage_l/stage_l_grouped_prefill_2000_verifier_asan` | 0 | 22/22 | same deterministic JSON |
| `bin/stage_l_tier0_spec5_decode_50_verifier` (O3) | 0 | 22/22 | `clean=PASS`, rn_max_err 0.000e+00 |
| `build/stage_l/stage_l_tier0_spec5_decode_50_verifier_asan` | 0 | 22/22 | same deterministic JSON |

The three O3/ASan JSON pairs are byte-identical, and they match the committed `stage_l/receipts/*_o3.json` copies and the pre-existing ASan JSON files. The context-ingest stdout differs only in benchmark rates, which are timing-sensitive.

**Mutant and CP95 details.** Total mutants killed are 20 + 22 + 22 = 64/64. The one-sided 95 percent Clopper-Pearson lower bound for 64/64 is `0.05^(1/64) = 0.954270`, which meets `>= 0.954` with margin 0.000270. The individual CP95 values are 0.860892 and 0.872695 and do not meet 0.954. The two-sided 95 percent lower bound for 64/64 is 0.943991, which does not meet 0.954; the claim only holds for the one-sided bound used by the code. The CA-24 gate does not read verifier JSON; it parses the receipt string `mutants_killed == "64/64"` and recomputes `0.05^(1/64)` from that string.

**Mutant semantics.** Each verifier contains built-in `if (mutant_id == X)` fault branches inside a host-side model. A mutant is "killed" if the whole model function returns false. There is no per-mutant expected-check attribution. The 64 verifier mutants are separate from the 12 tampered and 6 structural CA-24 self-test controls.

**Hardcoded verifier fields.** The grouped prefill verifier hardcodes `path_b_bf16_fp16_exact: true`, `dma_double_buffer_non_aliasing: true`, and `neg_zero_leaks: 0` in its JSON. The tier0 verifier hardcodes `tier0_tier1_ulp_drift: 0` and `spec_m_greedy_bit_exact: true`. `clean_pass` and the early checks enforce some underlying conditions, but these receipt fields are not independently measured from the production kernels.

### 3.2 CA-24 self-test and gate count

`bin/california_statutory_verifier --self-test-ca24` and `build/stage_l/california_statutory_verifier_asan --self-test-ca24` both exit 0 with identical stdout:

```text
[CA-24-SELF-TEST] clean=PASS tampered=12/12 structural=6/6 overall=PASS
```

The 12 tampered controls mutate receipt_id, base_commit, prefill_8k, prefill_1m, decode_64k, decode_1m, retention, sibling_stall, tier0_ulp, hlut4, gfx906, and mutants_killed. The 6 structural controls are missing key, unexpected key, duplicate key, malformed JSON, wrong type, and oversized receipt. The self-test calls the same `audit_stage_l_text` function used by `--stage-l-neon-speed-receipt`, but it operates only on an in-binary 30-key fixture. It never opens the real receipt file.

**CA-24 count semantics.** The contract's "30/30" is ambiguous. The validator executes 36 checks on a valid 30-key receipt (7 unconditional checks plus 29 `req_*` checks), and the receipt has 30 top-level keys. The self-test has 18 controls. The 30/30 figure is consistent only as the overall California statutory gate count: 29 pre-existing gates plus CA-24. In the actual repository state, the CA receipt says `gates_passed: 29`, `gates_total: 29`; the CA-24 gate is only added if `--stage-l-neon-speed-receipt` is supplied. The Makefile supplies it only if the receipt file exists, so a missing receipt silently drops the gate and the audit still exits PASS. This is fail-open.

A full CA audit with a synthetic clean 30-key fixture and all existing receipts produced `gates_passed: 30`, `gates_total: 30`, `stage_l_gate_checks_passed: 36`, `stage_l_gate_checks_total: 36`, and `overall_pass: true`. Without the Stage L receipt it produced 29/29. The synthetic fixture's values (prefill 2180.5/2120.4/2045.8, decode 54.2/53.8, retention 0.992620, spec mean 4.4, p150 100, sibling stall 199.7 ms) are fabricated for the self-test and are not measurements.

### 3.3 Missing and stale release artifacts

| Artifact | State | Evidence |
|---|---|---|
| `iso-audit-pack/receipts/stage_l_neon_2000_prefill_50_decode_receipt.json` | ABSENT | No file anywhere; no generator; Makefile and CA verifier only consume it if present |
| `iso-audit-pack/dhf/dsh-session-dsv41-1214-stage-l-neon-2000p-50d-sanitized.zip` | ABSENT | No Stage L zip; Makefile falls back to the wave14 zip |
| `iso-audit-pack/receipts/california_statutory_conformity_receipt.json` | STALE 29/29 | Predates Stage L; no `stage_l_*` keys |
| `SHA512SUMS.txt.slhdsa` | STALE 29,792 B | Signature valid over old manifest; `stage_g_fips205_signer --verify --dir .` exits 1 with `sig_ok=PASS files=6/2899 UNSIGNED_COUNT=999 STATUS=FAIL`; verification stops at modified `Makefile` |
| `SHA512SUMS.txt` | 0 Stage L entries | Both root and `iso-audit-pack/receipts` manifests have 0 `stage_l` or `stage-l` entries |
| `bin/california_statutory_verifier_asan` | STALE | Contains no `self-test-ca24`; silently ignores the flag; only `build/stage_l/california_statutory_verifier_asan` is current |
| Stage L verifier build rules | ABSENT | No Makefile rules for the three Stage L verifiers; O3 flags are not embedded in the O3 binaries; ASan builds are `-O1` |
| README, statutory doc, SHA manifests | NOT UPDATED | No Stage L/CA-24 entries; CA receipt and manifests predate the Stage L changes |

The FIPS 205 file is exactly 29,792 B and the signature over the old manifest is valid, but the manifest does not cover any Stage L file and fails on the first modified entry. The Stage L work has not been committed, so a valid release seal cannot be produced yet.

### 3.4 Benchmark reproducibility and contract rates

The context-ingest benchmark is environment-sensitive. Under the constrained four-core run, the committed `context_ingest_bench.json` rates were not reproducible:

| Metric | Committed bench | Constrained O3 run | Constrained ASan run | Contract threshold |
|---|---:|---:|---:|---:|
| Hot radix | 7,990,604,005 tok/s | 8,436,099,019 tok/s | 2,427,000,000 tok/s | >= 750,000,000 |
| DDR4 slab | 173,538,779 tok/s | 4,823,951 tok/s | 10,100,000 tok/s | >= 30,000,000 |
| NVMe cold | 7,728,285 tok/s | 3,638,676 tok/s | 890,000 tok/s | >= 2,000,000 |
| AVX2 JSON | 1,031,411,005 tok/s | 1,026,872,300 tok/s | 190,800,000 tok/s | >= 80,000,000 |

A second constrained run produced DDR4 7.1M tok/s and NVMe 1.99M tok/s. The DDR4 result is far below the 30M threshold under concurrent live load; NVMe is near or below the 2M threshold depending on run. The committed bench values may be valid from an unconstrained clean run, but they cannot be reproduced under the audit's core restriction. No clean-room measurement artifact exists.

The Stage L verifier JSONs contain no prefill, decode, retention, or 8K/64K/1M measurements. The only Stage L measurement artifact committed under `stage_l/receipts` is the context-ingest bench. No repository artifact writes a Stage L receipt containing `prefill_sustained_8k_tok_per_s`, `prefill_sustained_64k_tok_per_s`, `prefill_sustained_1m_tok_per_s`, `decode_sustained_64k_tok_per_s`, `decode_sustained_1m_tok_per_s`, `decode_1m_vs_64k_retention_ratio`, `spec_mean_accepted_tokens`, or `p150_decode_experts_active`.

## 4. gfx906 HIP translation-unit audit

### 4.1 Compile and resource evidence

`mi50/stage_l_gfx906_grouped_e8_rans4_prefill_gemm.hip` compiles cleanly for gfx906 with the audit flags (`-O3 -std=c++17 --offload-arch=gfx906 -fno-gpu-rdc -DDSV41_FP8_PERM_UNPACK=1 --cuda-device-only -S`) and also with `-Wall -Wextra -Werror`. The TU contains 12 kernels. The full 11-TU audit found 249 kernels, 0 nonzero scratch, 0 `scratch_load`/`scratch_store`, and 0 source-detected system-scope RMW atomics.

| Kernel | Live in current runtime | VGPR | SGPR | LDS bytes | Spills |
|---|---|---:|---:|---:|---:|
| `dsv41_moe_build_csr_k` | yes, decode M<=8 | 14 | 48 | 3,072 | 0 |
| `dsv41_e8_rans4_lds_grouped_gemm_k` | no, dead | 101 | 61 | 14,400 | 0 |
| `k_stage_l_decode_fused_gu_swiglu10_m1` | yes | 61 | 60 | 1,572 | 0 |
| `k_stage_l_decode_fused_gu_swiglu10_m2` | yes | 62 | 64 | 2,120 | 0 |
| `k_stage_l_decode_fused_gu_swiglu10_m6` | yes | 77 | 72 | 4,312 | 0 |
| `k_stage_l_decode_down_m1` | yes | 53 | 52 | 784 | 0 |
| `k_stage_l_decode_down_m2` | yes | 80 | 64 | 1,056 | 0 |
| `k_stage_l_decode_down_m6` | yes | 57 | 71 | 2,144 | 0 |
| `k_stage_l_z_beta` | yes | 16 | 26 | 16 | 0 |
| `k_stage_l_build_row_pair_map` | yes | 8 | 16 | 0 | 0 |
| `k_stage_l_reduce_pairs` | yes | 9 | 14 | 0 | 0 |
| `k_stage_l_swiglu10_gu` | no, dead | 10 | 14 | 0 | 0 |

All kernels are wave64. There is no MFMA. `private_segment_fixed_size` is 0 and `ScratchSize` is 0 for all 12. Max VGPR is 101 and max LDS is 14,400 B, both compatible with two blocks per CU on gfx906. The RMW check is a source-pattern grep around `__HIP_MEMORY_SCOPE_SYSTEM`, not a binary dataflow proof. The prior `gfx906_zero_scratch_188_audit.log` is stale and covers only 3 TUs / 188 kernels; no new sealed Stage L audit receipt exists.

### 4.2 High-severity finding: the prefill grouped GEMM is dead and incomplete

`launch_stage_l_e8_rans4_lds_grouped_gemm` is defined at `mi50/stage_l_gfx906_grouped_e8_rans4_prefill_gemm.hip:1077` and has no caller anywhere in the repository. The live prefill path labelled "Stage L (CA-24)" at `mi50/dsv41_runtime.cpp:6796` actually calls the pre-existing `launch_e8_rans4_res_grouped_lds_vgpr_moe` at `mi50/dsv41_runtime.cpp:6869`. Only the M<=8 decode fastpath is live, through `mi50/dsv41_runtime.cpp:4093`, `:4294`, `mi50/dsv41_hlut4_offload_ipc.hpp:783`, and `:1340`.

The dead launcher is also incomplete: it launches the gate/up grouped GEMM and `k_stage_l_swiglu10_gu`, then explicitly ignores `d_scratch_zb_f32`, `d_pair_out_f32`, row maps, and `d_out_accum_f32` at `mi50/stage_l_gfx906_grouped_e8_rans4_prefill_gemm.hip:1129-1133`. It has no down projection and no row reduction. The header comment claims "Pillar 2" zero-scratch CSR-grouped prefill GEMM, but the production path does not use it and the function is not a complete MoE.

The Stage L grouped verifier is a host-side model (`kM=130`, `kE=8`, `kD=16`) that does not call any HIP kernel. It models float32 GEMM and BF16-to-FP16 conversion and hardcodes `path_b_bf16_fp16_exact`, `dma_double_buffer_non_aliasing`, and `neg_zero_leaks` in its JSON at `stage_l/tools/stage_l_grouped_prefill_2000_verifier.cpp:412-414`. The GPU parity test calls the old `launch_e8_rans4_moe_grouped`, not the Stage L fused decode kernel. No test in the repository invokes any Stage L kernel.

### 4.3 Numerical exactness findings

1. **Path B is not exact for the actual kernel operation.** The theorem and verifier prove BF16-to-FP16 losslessness for a BF16 normal value. The kernel first computes `x_bf16 * col_rms_bf16` as an FP32 product with up to 16 significant bits, then packs that product to FP16 with RTZ at `mi50/stage_l_gfx906_grouped_e8_rans4_prefill_gemm.hip:298-306`. FP16 has 11 significant bits. For example, `x = 1 + 2^-7` and `col_rms = 1 + 2^-7` produce an FP32 product with a `2^-14` term that FP16 RTZ drops. The exponent factoring itself is exact; the lossy step is the product-to-FP16 conversion.
2. **Path A is less precise than Path B and is not exact against the FP32 reference.** Path A stores `bf16(x * col_rms)` at `mi50/stage_l_gfx906_grouped_e8_rans4_prefill_gemm.hip:287-291` and performs f32 FMA with the f16 weight. This truncates the product to an 8-bit significand, whereas the legacy reference keeps the full FP32 product before the weight multiply.
3. **Path selection is per four-row group, not per row.** `any_fma = s_use_fma[r0] | s_use_fma[r1] | s_use_fma[r2] | s_use_fma[r3]` at `mi50/stage_l_gfx906_grouped_e8_rans4_prefill_gemm.hip:350` drags a Path-B-capable row into Path A if any of the other three rows in the same tile needs FMA. The same token can receive different precision depending on tile composition.
4. **`e_max == 14` produces a zero scale.** `scale_out = __uint_as_float(uint32_t(e_max - 14) << 23U)` at `mi50/stage_l_gfx906_grouped_e8_rans4_prefill_gemm.hip:301-302` is `0.0f` when `e_max == 14`, because the exponent field is zero. The theorem and verifier explicitly include `e_max = 14` with scale `2^-127`. This is a real counterexample to the claim, though practically unreachable for normal activations. The fix is to require `e_max >= 15` or compute the scale with `ldexpf(1.0f, e_max - 141)`.
5. **Subnormal and zero handling is incomplete.** `e_max`/`e_min` only consider `0 < exp8 < 255` at `mi50/stage_l_gfx906_grouped_e8_rans4_prefill_gemm.hip:292-296`. If all products are zero or subnormal, `e_max = -1` and Path B is chosen with scale 1; subnormals flush to FP16 zero. If `e_max = 254`, `inv_scale = 2^-113`, and a subnormal product can underflow to signed zero.
6. **NaN/Inf is clamped, not propagated.** `sl_f32_to_f16` uses `fminf`/`fmaxf`, which suppress NaN, at `mi50/stage_l_gfx906_grouped_e8_rans4_prefill_gemm.hip:46-49`. In decode, `sl_pack_f16x2_clamp_rtz` clamps a NaN `x*col_rms` to 65504 before the dot at `:58-61`. This matches the old reference conversion, so it is a caveat to "exactness" rather than a regression.
7. **Accumulation order differs from the reference.** Path B accumulates 16 fdot2 operations per 32-column block and then `a = fmaf(b, sw*sx, a)` across 160 blocks. The legacy reference accumulates per 8-column block directly into `acc`. Even where both use FP16, last-bit differences are expected.

### 4.4 Live decode fastpath precision regression

The live M<=8 decode path packs `x * col_rms` and `z * col_rms` directly to FP16 with `sl_pack_f16x2_clamp_rtz` at `mi50/stage_l_gfx906_grouped_e8_rans4_prefill_gemm.hip:547-548` and `:816`, with no exponent factoring and no Path A fallback. The prior `launch_e8_rans4_moe_grouped` path uses full FP32 FMA at `mi50/dsv41_e8_rans4_moe_kernels.hip:381` and `:668`. For products below `2^-14`, the new path enters FP16 subnormal precision; below `2^-24` it flushes to zero; above 65504 it saturates. This affects both the gate/up and down dot products.

No silicon parity test exists for this path. The existing parity test calls `launch_e8_rans4_moe_grouped`, not `launch_stage_l_e8_decode_fused_moe`. Whether cosine and max-abs still meet the prior `cos >= 0.99995` gate requires a real-weight GPU test with M=1, 2, 5, 6, and 8, including wide-exponent rows and outlier-heavy experts.

### 4.5 CSR bucketing, determinism, and bounds

Verified correct in the dead prefill kernel and live decode CSR:

- Row is `idx / top_k`; local expert is `eid - exp_begin`; zero-weight entries are filtered; active experts are compacted; `csr_offsets[n_act] = p_off`; inactive entries are set to -1; inverse scatter writes each pair once.
- Tiles are only emitted for `c > 0`; `mc = min(64, c - o)`; the grouped kernel guards `m_cnt`; M<=0 and invalid ranges early-return.
- The E8 D8 unpack is byte-identical to the reference; outlier code mapping is the exact inverse of the loader; outlier lists are sorted by column and `out_off` is cumulative, so `[grow]` and `[grow+1]` are valid even at the last row.
- The w1/w3 and w2 index mappings match the loader's flat layout, including TP3 `col_tiles_local == 1` and unsharded `col_tiles_local == 3`.
- Buffers are large enough for the live calls: `d_q_bf16` as pair output has 25,165,824 floats versus at most 48 x 5,120 needed; `d_hlut4_inter_f16` has 1.57M uint16 versus at most 36,864; `d_active_experts` has 256 entries versus a default TP3 range of 101.

Findings:

- **Determinism risk.** CSR pair placement uses shared-memory `atomicAdd` at `mi50/stage_l_gfx906_grouped_e8_rans4_prefill_gemm.hip:144` and `:185`. Within-expert pair order is scheduling-dependent. The prior `k_hlut4_build_ranged_csr` was single-thread deterministic. Pair order feeds FP32 reduction order, so bitwise repeatability is not guaranteed by construction.
- **Expert-count mismatch.** The header and kernel advertise up to 384 experts (`kStageLMaxExp = 384` at `:26`), but runtime buffers are `d_active_experts[256]` and `d_csr_offsets[257]` at `mi50/dsv41_runtime.cpp:2535-2536`. For `n_exp` in (256, 384], the `-1` padding loop at `:172-174` writes out of bounds. The default TP3 range is 101, so the live run is safe, but `w11_tp3_cnt` is user-settable and only clamped to >=0.
- **Launcher early-return staleness.** Invalid arguments at `:1069-1070` return without writing `d_num_act`; a subsequent reader could see a stale count.

### 4.6 Negative zero

The new decode helpers clear negative zero at inputs and outputs: `sl_clear_neg_zero_f32` at `:38-40`, `sl_clear_neg_zero_bf16` at `:34-36`, `sl_f32_to_f16` at `:46-49`, SwiGLU at `:84-88`, decode down at `:896`, and reduce at `:1034`. No output path in the new TU was found that can emit `-0.0`.

However, the live prefill path still uses old kernels whose `d_f32_to_f16` does not clear `-0.0` at `mi50/dsv41_e8_rans4_moe_kernels.hip:43-46`, and whose `d_swiglu10` does not clear it at `:78-81`. `k_e8_res_swiglu10_f16` writes that result directly. The verifier's `neg_zero_leaks: 0` is a literal, and no runtime scan exists. The contract's global "0 `-0.0`" claim is therefore not proven for the live prefill path.

### 4.7 Pinned DMA and stream ordering

The Stage L TU itself has zero DMA, zero `hipMemcpyAsync`, zero events, and zero pinned-memory access. The runtime decode hook is device-only and ordered on `c.stream` after `launch_moe_gate`. The `d_xa3` and `z_beta` alias on `layer.d_zb_scratch` is safe because the gate/up kernel completes before `k_stage_l_z_beta` writes on the same stream.

The live prefill hook uses the reference path, not the Stage L kernel. It uses a single pinned `ctx[0].h_routed_pairs` and a 64-slot pinned metadata ring whose device destination aliases `d_zrot_f16_`. `hipEventSynchronize(ctx[0].ev_router_done)` gates the top-k D2H before host pair filling. No explicit event was found guarding reuse of `h_routed_pairs` across slices/chunks; correctness relies on the next chunk's attention all-reduce acting as an implicit TP barrier. This is outside the Stage L TU but relevant to the "double-buffered DMA" claim.

### 4.8 gfx906 microarchitecture observations

- All kernels are wave64 and use no MFMA. The grouped kernel uses `v_dot2_f32_f16`, `v_fmac_f32`, `v_fma_mix_f32`, `v_cvt_pkrtz_f16_f32`, `v_exp_f32`, and a full division sequence for SwiGLU.
- `v_dot2_f32_f16` is supported on gfx906. Its accumulation rounding is hardware-defined and is not equivalent to two separate IEEE f32 FMAs. Path B scales into normal range to avoid f16 subnormal inputs; the live decode kernels can still produce f16 subnormals for small `x * col_rms`.
- The grouped kernel is at 101 VGPRs and 14,400 B LDS, which fits two blocks per CU. The decode m6 kernels are at 77 VGPRs and 4,312 B LDS. The CSR kernel is at 14 VGPRs and 3,072 B LDS. There is no LDS capacity pressure.
- Decode weight loads are `uint4` per thread with four threads per row: 64 B contiguous per row and 16 rows per wave. The old reference uses 256 B wave reads. This is fully utilized but less contiguous than the reference.

## 5. Runtime and host-path audit

### 5.1 Stage L option wiring

Only two of the nine Stage L options are consumed:

| Option | Consumed | Evidence |
|---|---|---|
| `--prefill-csr-grouped-gemm` | yes, gates `use_wave_grouped_lds` | `mi50/dsv41_runtime.cpp:6790` |
| `--prefill-solo-fastpath` | yes, 2048 versus 512 row slice cap | `mi50/dsv41_runtime.cpp:9930-9934` |
| `--prefill-async-tail-dma` | no, stored and reported only | `mi50/dsv41_runtime.cpp:1058`, `:11067`, `:11100` |
| `--radix-slab-stager-dual-dma` | no | `mi50/dsv41_runtime.cpp:1060`, `:11070`, `:11102` |
| `--nvme-prefetch-workers` | no | `mi50/dsv41_runtime.cpp:1062`, `:11069`, `:11104` |
| `--batch-microspec-m` | no | `mi50/dsv41_runtime.cpp:1063`, `:11074`, `:11105` |
| `--tier0-hbm2-cache-mb` | budget computation only; never allocated | `mi50/dsv41_runtime.cpp:11076-11085` |
| `--tier1-ddr4-hugepage-gb` | no | `mi50/dsv41_runtime.cpp:1065`, `:11072`, `:11092` |
| `--hip-graph-decode` | no | `mi50/dsv41_runtime.cpp:1061`, `:11073`, `:11103` |

The start script passes all of them at `scripts/start_dsv41_stage_h2_native_e8_rans4_fe.sh:51-56`, and the live log prints `async_tail=1 ... dual_dma=1 ... spec_m=5` at FE log line 30. Those fields echo stored flags, not active behavior. The `/health` additions at `mi50/dsv41_fe.cpp:692-698` expose only six Stage L keys; most 30-key receipt fields are not observable from the server.

### 5.2 Tier-0 HBM2 cache is not implemented

`mi50/dsv41_tier0_fp8_expert_cache.hpp` is included at `mi50/dsv41_runtime.cpp:25` but never instantiated. `Tier0Fp8ExpertCache` appears only in Stage K/L verifiers. `stage_l_tier0_hbm2_bytes` is computed from post-init `hipMemGetInfo` minus reserves at `mi50/dsv41_runtime.cpp:11076-11085`, stored, printed, and returned in telemetry, but never used to allocate anything. The header's cache is an 8 MiB heap arena, not the 1,360 MiB HBM budget that the receipt implies.

`tier1_ddr4_hugepage_bytes` is just `ddr4_engine.resident_bytes()` at `mi50/dsv41_runtime.cpp:11108`. The live value is 135.01 GiB AnonHugePages, not the requested 168 GiB. It is pre-existing Stage I/II memory, not a Stage L allocation.

The receipt key `tier0_hbm2_cache_bytes(>0)` would be satisfied by a computed number only. This is a claim-integrity failure.

### 5.3 `dev4` headroom and `tier0_avail_mb`

At READY, FE log line 18 reports dev4 free = 1,340.0 MiB (HBM 14.68/15.98 GiB), which is >= 1,250 MiB with 90 MiB margin. The engine's hard cap is 15,104 MiB and its minimum reserve is 1,250 MiB at `mi50/dsv41_hlut4_offload_ipc.hpp:698`.

Under live load, sysfs for `0000:04:00.0` showed free memory between 662 and 732 MiB (used 15.29 to 15.34 GiB) over the audit window. That is 518 to 588 MiB below the 1,250 MiB floor. The FE log never re-measures HBM after startup. The contract's `dev4 >= 1250 MiB` claim is true only at READY and is not preserved under load.

`tier0_avail_mb=1360` is not dev4 free. It is the aggregate of `free - reserve` across all five devices with reserves 128 MiB for tp0 through dev3 and 1,350 MiB for dev4 at `mi50/dsv41_runtime.cpp:11078-11083`. Using READY values, dev4 contributes 0 because 1,340 < 1,350. The 1,360 MiB is TP3 plus dev3 headroom, not dev4. The Stage L tier0 verifier hardcodes `dev4_free_mib = 1340` at `stage_l/tools/stage_l_tier0_spec5_decode_50_verifier.cpp:98-99`; it is not a measurement.

`set_stage_l_options` runs before `configure_continuous_batch` at `mi50/dsv41_fe.cpp:1860` versus `:1872`, so the computed budget ignores later tp0 through tp2 batch allocations. With the default `max-batch-size=4`, the budget would be stale. The live run uses `max-batch-size=1`, so the batch path is skipped.

### 5.4 `p150_decode_experts_active = 100` is unattainable with the shipped script

The start script default is `--p150-decode-experts "${DSV41_P150_DECODE_EXPERTS:-72}"` at `scripts/start_dsv41_stage_h2_native_e8_rans4_fe.sh:45`, with `--ddr4-experts 183` and `--p150-experts 100`. The live command line and environment confirm 72, and the plan log says `P150A_dec=[129..201)` at FE log line 7. `eff_p150_decode_cnt()` returns 72 at `mi50/dsv41_runtime.cpp:815-818`, and telemetry reports 72 at `:11106`.

Forcing 100 breaks startup: the expert-sum invariant requires `tp3 + dev3 + dev4 + p150_decode + ddr4 == 384` at `mi50/dsv41_runtime.cpp:2167-2170`. With 101 + 19 + 9 + 100 + 183 = 412, `init()` throws. To reach 100, the script must also reduce DDR4 to 155 or rebalance another tier. The receipt key `p150_decode_experts_active=100` is unsubstantiated and currently unattainable from the shipped start script.

### 5.5 KDL EST pinned cache

Implementation is at `mi50/dsv41_runtime.cpp:985-1030`, with cache-hit logic at `:990-997`, pinned allocation at `:1008`, uploads at `:1013-1021`, arrays at `:1043-1052`, and generation bump only on NVMe KVBLK superpage write at `:1685`.

Verified: the pinned buffer is allocated through `alloc_pinned` at `:1820-1827` and freed through `ctx[0].host_allocs` at `:1615-1617`; a cache hit skips the mutex and copy; `kTotalBlocks=43` makes the layer clamp safe. Forwards are serialized, so the non-atomic cache arrays are not concurrently accessed by normal paths.

Risks:

- **Single shared pinned buffer, no event.** Each cache miss reuses the same 32 KiB buffer and enqueues async H2D on all three streams. There is no explicit `hipEventRecord` or wait around it. Correctness relies on an implicit per-layer host/stream barrier. The contract's "0 synchronous flushes" claim makes this reliance worth flagging.
- **Cache key is only `(layer, generation, n_pages)`.** If a taint bit changes without `n_pages` changing, or if `T_comp` shrinks, a cached mask may be reused or over-taint. The taint mask is 32-bit repeating in `p150/dsv41_kdl_est_sync.hpp:269-286`.
- **Inactive-to-active transition.** The inactive path sets `uploaded_pages=16384` and `gen=cur_gen` at `:1001-1006`. If the EST later becomes active without a generation bump, the layer stays cached as not-ready.
- **`out_beta_ready` is set true even if all `d_ik_est_beta_f16` pointers were null.** The upload loop `continue`s at `:1012` but the ready flag is still set at `:1024`.
- No KDL cache hit or upload values appear in the live log; only `/health` exposes them.

### 5.6 NVMe extent and parallel prefetch are verifier-only

New `kvblk_v3_extent_path`, `write_kvblk_v3_extent_atomic`, `drop_kvblk_v3_extent_page_cache`, and `read_kvblk_v3_extents_parallel` are at `mi50/dsv41_nvme_kv_cache.hpp:1174-1315`. They are used only by `stage_l/tools/stage_l_context_ingest_verifier.cpp:295-316`. No runtime caller exists.

The batch-read parallelization at `mi50/dsv41_nvme_kv_cache.hpp:1061-1160` and its options at `:505-507` are used only by the Stage K radix ingest verifier. The runtime still uses `read_block_pread` and `read_kvblk_v3_superpage_pread` at `mi50/dsv41_runtime.cpp:9229` and `:9243`. Therefore `--nvme-prefetch-workers 8` has zero effect in the server.

Neither new path uses pinned memory or async DMA. Both allocate with `posix_memalign` (extent worker 256 KiB at `:1259`, batch buffer at `:1078`) and call the fence after threads join. Calling this "pinned DMA" would be inaccurate; it is verifier-only blocking `pread`.

Defects: a worker `posix_memalign` failure returns silently without incrementing `ext_failed[e]`, so `requested > loaded + failed` at `:1259-1261`; the `noexcept` `process_slice` lambda constructs `std::string` and can `std::terminate` on allocation failure at `:1090-1091`; a fresh `std::thread` set is spawned per run.

### 5.7 DDR4 dual-ring and multi-thread staging are verifier-only

New `dsv41_radix_coalesce_slab_mt`, `dsv41_radix_scatter_slab_mt`, `init_dual_ring`, `attach_dual_slabs`, `stage_blocks_dual_ring`, and fail-closed transport are at `mi50/dsv41_ddr4_avx2.hpp:220-310`, `:437-470`, and `:620-790`. They are used only by `stage_l/tools/stage_l_context_ingest_verifier.cpp:212-246`. The runtime has no `Dsv41RadixSlabStager` instance; `--radix-slab-stager-dual-dma` is dead.

Runtime slab staging remains at `mi50/dsv41_runtime.cpp:9048-9160`: synchronize all three `ev_radix_stage[ping]` at `:9060-9065`, use the shared `ctx[0]` buffer at `:9066-9068`, copy with AVX2/OpenMP at `:9093-9101`, async H2D from the shared buffer at `:9107-9140`, record events at `:9148`, and toggle ping at `:9156`. Because both `h_radix_stage` and `h_radix_stage2` are allocated for every rank at `:2582-2583`, ping-pong is real and the shared-buffer change is safe in isolation (max 64 blocks is about 5.0 MB, below 8 MiB).

Aliasing hazard: `ctx[0].h_radix_stage` and `ev_radix_stage[0]` are also used by the encoder ring at `:7197`, `:7251`, `:7319` and by encoder-state export at `:8936-8967`. Both sync event 0 before overwrite, so current ordering appears safe, but there is no ownership separation. Any new async user would corrupt TP1/TP2 staging.

Pinned accounting: 2 x 8 MiB x 3 ranks = 48 MiB pinned; only `ctx[0]`'s 16 MiB is now used for slab staging, while the others are still used by the encoder path. No leak; freed in cleanup.

### 5.8 Solo fastpath and sibling stall

`ready_sibs` is sampled only at the top of each sub-sweep at `mi50/dsv41_runtime.cpp:9909-9935`. The yield hook runs only after a sub-sweep completes at `:10009-10015`. A decode-ready sibling arriving during a 2,048-row solo sub-sweep waits for the remainder. Live chunk walls are 2,448 to 3,072 ms, far above the 250 ms contract and the "<= 205 ms" comment. The new logic does not preempt an in-flight 2,048-row sweep. The contract's `prefill_sibling_stall_silicon_max_ms <= 250` is not substantiated; the self-test's 199.7 ms is a hardcoded fixture.

### 5.9 Device-state leak

`set_stage_l_options` loops `hipSetDevice(0..4)` for `hipMemGetInfo` at `mi50/dsv41_runtime.cpp:11076-11083` and never restores device 0. In the live run `max_batch_size=1`, so `configure_continuous_batch`, which restores device 0, is skipped at `mi50/dsv41_fe.cpp:1872`. The process is left on device 4 after option setup. This is a low-risk state leak but should be fixed with `hipSetDevice(0)` at the end of the function.

### 5.10 P150 spin doorbell

The P150 worker implements `--spin-doorbell-us` at `p150/p150_dsv41_worker.cpp:53`, `:116-121`, and `:240-272`. Default is 500 microseconds; live environment is `DSV41_P150_SPIN_US=500`, and the start script passes it at `scripts/start_p150_stage_h2_native_e8_rans4.sh:47`. The worker busy-spins up to 500 microseconds and then sleeps 50 microseconds. Polling semantics are correct, but `std::stoul` is uncaught and the cast to `uint32_t` happens before the clamp; negative or huge values wrap. `--selfcheck` is now an explicit no-op at `:119-121`; actual `selfcheck_layer(0)` still runs at `:219-220` when layers load.

### 5.11 Hygiene and contract locks

- New standalone Stage L files (HIP, HPP, Lean, verifiers, contract, receipts) have 0 `0x21` bytes and 0 `0x40` bytes. `stage_l/STAGE_L_2000_PREFILL_50_DECODE_CONTRACT.md`, `Challenge.lean`, `Solution.lean`, `Comparator.lean`, and the three verifier JSONs also have 0 absolute host paths.
- The Stage L change set adds 14 lines containing `0x21` in `mi50/dsv41_runtime.cpp` (mostly not-equal operators, plus comments with exclamation marks), 1 line in `p150/p150_dsv41_worker.cpp`, and 1 line with a Makefile automatic target variable in `mi50/Makefile`. The modified legacy files already contain many `0x21` and `0x40` bytes. If the contract's `0x21 == 0` and `0x40 == 0` locks are interpreted as all touched lines, the Stage L diff fails; if they apply only to new standalone Stage L files, those files pass.
- `stage_l/tools/stage_l_context_ingest_verifier.cpp:418` has a default NVMe probe path under the temporary directory. It is not a host home path or workspace prefix, but it is an absolute temporary path.
- No Stage L-authored Python file exists. The repository contains two pre-existing ignored Python files under `hf_meta/encoding/`.

## 6. Live silicon telemetry and bottleneck analysis

### 6.1 Prefill

The prefill telemetry covers 324 `DETAIL`/`CHUNK` entries and 23 `WAVE` entries at the fixed snapshot, with later live-tail entries. The 2000 tok/s target is not met anywhere.

| Metric | Observed |
|---|---|
| CHUNK tok/s, 324 entries | min 214.0, average 563.1, median 622.1, max 736.8 |
| Entries at or above 2000 tok/s | 0/324 |
| Entries at or above 1000 tok/s | 0/324 |
| Entries at or above 750 tok/s | 0/324 |
| WAVE max | 717.4 tok/s |
| Fresh prefill aggregate | 467.0 tok/s; max 662.0 |
| Prompt range | 13,903 to 276,741 tokens |
| 8K measurement | absent |
| 64K exact measurement | absent |
| 1M measurement | absent |

Selected per-M averages at the snapshot:

| M | n | Wall ms | Tok/s | attn | qkv | hsi | sp | wo | sh | tp3_rb | tp3_cold | off_fuse | ar | d3 wait | d4 wait | ddr4 wait | p150 wait |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 19 | 1,653 | 319.9 | 302 | 71 | 58 | 74 | 98 | 45 | 321 | 19 | 907 | 24 | 262 | 611 | 214 | 24 |
| 640 | 15 | 2,046 | 326.8 | 373 | 90 | 79 | 91 | 114 | 54 | 343 | 27 | 1,179 | 29 | 270 | 776 | 357 | 6 |
| 768 | 15 | 2,042 | 383.5 | 428 | 103 | 92 | 107 | 126 | 67 | 366 | 39 | 1,060 | 36 | 284 | 808 | 215 | 25 |
| 896 | 11 | 2,038 | 441.1 | 455 | 119 | 68 | 123 | 144 | 75 | 416 | 45 | 949 | 42 | 274 | 871 | 80 | 17 |
| 1,024 | 14 | 2,301 | 448.0 | 567 | 131 | 131 | 147 | 157 | 85 | 433 | 61 | 1,043 | 48 | 290 | 924 | 151 | 14 |
| 1,152 | 12 | 2,414 | 481.8 | 613 | 151 | 128 | 162 | 172 | 91 | 484 | 72 | 1,029 | 54 | 280 | 941 | 151 | 8 |
| 1,280 | 11 | 2,535 | 509.0 | 679 | 162 | 150 | 176 | 190 | 100 | 494 | 80 | 1,042 | 62 | 297 | 957 | 137 | 13 |
| 1,536 | 14 | 2,753 | 560.2 | 779 | 189 | 162 | 205 | 222 | 119 | 547 | 99 | 1,041 | 73 | 305 | 996 | 126 | 39 |
| 1,792 | 8 | 3,043 | 595.9 | 910 | 217 | 199 | 235 | 260 | 135 | 577 | 139 | 1,089 | 85 | 332 | 1,012 | 214 | 46 |
| 2,048 | 175 | 3,178 | 648.7 | 1,026 | 244 | 212 | 272 | 297 | 164 | 632 | 169 | 961 | 102 | 333 | 1,032 | 121 | 35 |

All-entry averages (n=324, milliseconds): attn 828.9 (qkv 198.2, hsi 172.9, sp 217.8, wo_ar 239.9); sh 129.7; tp3_rb 551.5; tp3_tail 0.1; tp3_cold 123.5; off_fuse 998.1; ar 79.5; host waits d3 314.2, d4 963.6, ddr4 152.1, p150 29.0. `tail_e` and `tail_p` are 0 in all 324 entries. Cold caps are saturated: dev3 cap 120 is hit in 307/324 entries; dev4 cap 400 is hit in 168/324. `ddr4_p` averages 1,612.9.

At M=2048 (n=175, wall 3,178 ms, GPU segments 96.1 percent of wall), the critical path is:

| Segment | ms | Share |
|---|---:|---:|
| Attention total | 1,025.5 | 32.3 percent |
| off_fuse | 961.3 | 30.2 percent |
| tp3_rb | 632.4 | 19.9 percent |
| cold | 168.6 | 5.3 percent |
| shared MoE | 163.5 | 5.1 percent |
| ar | 101.6 | 3.2 percent |
| residual | 125.1 | 3.9 percent |

Host waits d4 1,032 ms, d3 333 ms, ddr4 121 ms, and p150 35 ms are mostly hidden behind GPU work, except for DDR4 spikes. `off_fuse` fits `839.1 + 1.01 * ddr4` with correlation 0.89 at M=2048. Twenty-one of 324 entries have ddr4 wait above 500 ms; six are at M=2048. The worst spike is ddr4 1,783.8 ms, off_fuse 2,614.6 ms, wall 4,733.1 ms (432.7 tok/s).

Context scaling is dominated by HSI. At M=2048, correlation between HSI and the next prompt length is 0.93. HSI average rises from 73.9 ms below 40K tokens to 193.2 ms at 40K to 80K, 243.1 ms at 80K to 150K, and 315.0 ms at 150K to 250K. QKV, sparse attention, and wo are flat at 244, 271, and 290 ms. Fresh prefill aggregate by prompt bin degrades from 462.4 tok/s below 20K to 413.5 tok/s at 150K to 250K. Extrapolating HSI to 1M would dominate prefill; there is no 1M data.

WAVE entries show phase A resident MoE dominates: for example, at K=4, M_tot=8192, phase A is 7,960 ms with `res=7,063 ms` and `attn=78 ms`; phase B is 3,379 ms with p150 wait 0 ms. Phase B P150 wait spikes to 1,313.7 ms at line 1018, 1,098.6 ms at line 579, and 569.3 ms at line 418. The Stage L prefill kernel is not used; the resident path is the old `launch_e8_rans4_res_grouped_lds_vgpr_moe`.

### 6.2 Decode

The decode telemetry covers 235 `stream OK` entries at the snapshot and 305 at the live tail. The 50 tok/s target is not met.

| Metric | Observed |
|---|---|
| Aggregate decode | 12.93 tok/s (296,787 tokens / 22,954,842 ms) |
| Per-request average | 17.06 tok/s |
| Per-request median | 16.82 tok/s |
| Per-request range | 7.41 to 32.15 tok/s |
| Entries at or above 50 tok/s | 0/235 |
| Entries at or above 40 tok/s | 0/235 |
| Entries at or above 30 tok/s | 2/235 |
| Shortfall versus 50 tok/s | 3.87x aggregate; 1.56x versus best |
| Millisecond per token | 77.3 ms; target 20.0 ms |
| Steps | 86,032 |
| Mean tokens per step | 3.45 |
| Mean step time | 266.8 ms |

Per-step decomposition (milliseconds): p150 device 110.4 (41.4 percent of generation), p150 residual wait 88.4 (33.1 percent of generation, 34.3 percent of backbone), unattributed backbone 104.0 (40.4 percent of backbone), MoE 32.0, attention 24.8, all-reduce 7.0, DSpark 7.3, sample 1.9, HSI 1.2, Engram 0.1. `ovlp = p150 - p150w` exactly; only 19.9 percent of P150 device time is hidden. `d34w` and `ddr4w` are 0 for all 235 entries.

The 104.0 ms per step unattributed bucket is a caveat and a target. Stage timings are GPU RTC stamps inside selected kernels, accumulated at `mi50/dsv41_runtime.cpp:6405-6420`. Inter-kernel gaps, non-stamped operations, launch overhead, and synchronization are not counted. The printed stages are not 100 percent of the step.

DSpark at the snapshot: accepted 210,877 of 344,955 drafts, 61.13 percent; accepted per step 2.45 aggregate; per-request mean 2.79 (range 2.04 to 4.58); aggregate tau 3.45; per-request tau mean 3.79 (range 3.00 to 5.62). Tree M=8 was used for 185 of 235 requests; tree M=16 was used 0 times. The contract's `spec_mean_accepted_tokens >= 2.5` is marginally below on the aggregate definition and passes on the unweighted per-request mean; the definition must be locked.

Context bins for decode:

| Prompt bin | Aggregate tok/s | ms/step | p150 wait/step | p150 device/step | attn/step | tau |
|---|---:|---:|---:|---:|---:|---:|
| below 20K | 23.61 | 182.6 | 60.8 | 85.5 | 26.2 | 4.32 |
| 20K to 40K | 15.30 | 235.1 | 78.9 | 100.5 | 25.1 | 3.60 |
| 40K to 60K | 14.23 | 238.7 | 74.8 | 96.3 | 24.5 | 3.40 |
| 60K to 80K | 14.00 | 241.0 | 80.5 | 102.1 | 24.6 | 3.38 |
| 80K to 100K | 14.19 | 254.5 | 79.6 | 102.7 | 25.0 | 3.61 |
| 100K to 150K | 12.54 | 271.0 | 89.7 | 111.9 | 24.8 | 3.40 |
| 150K to 250K | 11.58 | 294.2 | 101.0 | 122.6 | 24.7 | 3.41 |

Attention per step is flat at 24.5 to 26.2 ms from 14K to 232K. The degradation is P150 per-step time plus unattributed work, not attention. No 8K, exact 64K, or 1M measurement exists. The live tail at 220K to 276K is worse: request 305 reports 9.46 tok/s with p150 60,441 ms. The latest prefill at 18:58Z is 434.6 tok/s at M=2048 with hsi 401.4 ms and off_fuse 2,332.7 ms; an M=512 entry is 179.3 tok/s with off_fuse 2,102.3 ms.

### 6.3 P150 decode XRAY

The snapshot contains 8,171 P150 decode XRAY lines. One call is one layer MoE over `rows` tokens; `rows` is the last call's chunk rows in the 400-call window, not an average. `h2d` is host enqueue of x, slot, and weights; `dev+red+d2h` is compute plus all-reduce plus D2H; `wall` is the whole `forward_moe`; `slots` is the average distinct active experts; `traced` is MeshTrace replay.

Overall: rows average 5.09 (6 rows: 3,898 windows; 4 rows: 1,751; 5 rows: 1,502; 3 rows: 823; 8 rows: 142; 2 rows: 55); h2d 0.11 to 5.09 ms per layer (average 1.05, median 0.92); device 1.05 to 3.67 (average 1.76); wall 1.20 to 8.35 (average 2.90, median 2.81); slots average 3.57 (2.4 to 7.1); trace buffer 11.5 to 28.6 MiB (cap 256).

The hot L1 shards are pinned 11/11 at startup (243.63 MiB aggregate) and no re-pin occurred during serving. Selfchecks pass (`l1_vs_dram_cos=1.0000000`, `nonfinite=0`, `stale=0`, `row0_exact=1`). The h2d/wall oscillation is therefore not L1 cold loading and not trace capture once trace buffer reaches 28.6 MiB; it is host enqueue, queue backpressure, and CPU/memory contention. Slow blocks show h2d 2.29 to 2.35 ms per layer (wall 4.82 to 4.92), and the late tail reaches h2d 3.89, device 3.23, wall 7.14. Warm blocks show h2d 0.14 to 0.17, wall 1.27 to 1.41.

P150 is the largest exposed decode stage: p150 wait 88.4 ms per step (33.1 percent of generation), p150 device 110.4 ms per step (41.4 percent), 80.1 percent exposed. Forty layers at 2.90 ms per layer is about 116 ms per step, matching the FE p150 110.4 ms. But P150 alone is not sufficient: setting p150 wait to zero leaves 178.4 ms per step, which is 19.3 tok/s. The 104.0 ms per step unattributed bucket is larger than p150 wait.

### 6.4 Overlap and critical path

Decode critical path per step is approximately p150 wait 88.4 + unattributed 104.0 + MoE 32.0 + attention 24.8 + all-reduce 7.0 + DSpark 7.3 + sample 1.9 + HSI 1.2 = 266.6 ms. The 50 tok/s target is 69.0 ms per step at tau 3.45, or 112.4 ms per step at the maximum tau 5.62. Even setting p150 wait to zero and halving unattributed work gives 126.4 ms per step, which is 27.3 tok/s at tau 3.45 and 39.6 tok/s at tau 5.0.

Prefill critical path at M=2048 is attention 32.3 percent, off_fuse 30.2 percent, tp3_rb 19.9 percent, cold 5.3 percent, shared MoE 5.1 percent, and all-reduce 3.2 percent. `tp3_tail` is 0.1 ms with `tail_e=0` and `tail_p=0`; the async tail path is effectively free, though the option itself is not consumed.

### 6.5 `dev4` live headroom

| Item | Value | Evidence |
|---|---|---|
| dev4 startup | 14.68/15.98 GiB used; free 1,340.0 MiB | FE log line 18 |
| Stage L `tier0_avail_mb` | 1,360 MiB | FE log line 30; aggregate TP3 plus dev3, not dev4 |
| dev4 live under load | free 662 to 732 MiB; used 15.29 to 15.34 GiB | sysfs `0000:04:00.0` during audit |
| dev3 live | free 730 MiB | sysfs `0000:c9:00.0` |
| 32 GiB cards | free 56, 443, 55 MiB | sysfs `0000:85:00.0`, `0000:88:00.0`, `0000:cc:00.0` |

The startup claim holds: 1,340 MiB is above 1,250 MiB. The live claim does not: under-load free memory is 518 to 588 MiB below the floor. The FE log never re-measures HBM after startup. There is no headroom to move cold experts to dev4.

### 6.6 Contract flag evidence

| Item | Evidence | Status |
|---|---|---|
| `hlut4=0`, `wht128=0` | FE log 7 and 31: `hlut4_tensors_loaded=0`, 15,744 E8-RANS4 active | PASS |
| `spec M=5` | FE log 30 `spec_m=5`; `kDSparkBlockSize=5` at `mi50/dsv41_runtime.cpp:122`; P150 rows=6 dominant; selfcheck M=6 PASS | PASS |
| CSR grouped | FE log 30 `csr_grouped=1`; grouped verifier `csr_gemm_max_abs_err=0`; comparator PASS | PASS in verifier; no runtime CSR counter |
| Async tail | FE log 30 `async_tail=1`; tail 0.1 ms; `tail_e=tail_p=0` in all 324 | configured; option unused |
| Solo fastpath | FE log 30 `solo_fast=1` | configured; mid-sweep stall risk |
| Dual DMA | FE log 30 `dual_dma=1` | configured; option unused |
| NVMe workers | FE log 30 `nvme_w=8`; NVMe hit only request 1 | configured; option unused |
| P150 decode experts | live 72; contract 100 | FAIL |
| KDK/KDL/clinical drift | no direct numeric lines in live log; only verifier/model evidence | NOT PROVEN |
| Errors and warnings | FE no errors; P150 3 startup platform warnings, 4 selfcheck PASS; no runtime failures | PASS for runtime stability |
| Batch and tree16 | `batch_enabled=0`, `batch_slots=0`, `tree16=0` all | disabled or unused |

### 6.7 Freshness and anomalies

- The logs were still growing at the end of the audit. The live tail is worse than the snapshot: prefill at 220K to 276K drops to 179 to 435 tok/s, and decode drops to 9.46 tok/s at request 305.
- Request 12 reports `reuse=82437`, `radix=0`, `nvme_hit=0`, `swa_rep=0`, `reuse_ms=0.13`, and 648.6M tok/s. That is an accounting artifact, not a valid reuse measurement. For 234 of 235 requests, `radix == reuse`; for all 235, `prompt == reuse + fresh`.
- The P150 `rows` field is the last call's chunk rows, not an average. `trace_mib` plateaus at 28.6 MiB while h2d/wall still oscillate, so slow phases are not new trace captures.
- `e8_rans4_live_calls=0` is a startup-only field; it is not a live counter. The Stage K health JSON is a stale artifact for Stage L.
- No line timestamps exist in the FE or P150 telemetry. Ordering is the only time axis.
- No duplicate decode rows were found.

## 7. Highest-leverage gfx906 and P150A optimizations

The measured gaps are 2.71x for prefill (best 736.8 versus 2000 tok/s) and 3.87x aggregate for decode (12.93 versus 50 tok/s; 1.56x versus the best request). Tuning alone is unlikely to close the gap; the following are ordered by measured leverage.

### 7.1 Prefill

1. **Wire the Stage L prefill kernel or remove the claim.** The new grouped GEMM is dead and incomplete. Either complete the down projection and reduction, then wire `launch_stage_l_e8_rans4_lds_grouped_gemm` into the prefill slice loop, or delete the dead Path A/B code and stop labelling the old `launch_e8_rans4_res_grouped_lds_vgpr_moe` path as Stage L. The live phase A resident MoE is 7,063 ms of 7,960 ms at K=4, M=8192; that is the largest single prefill lever. Expected impact is unknown until measured; the current 101-VGPR, 14,400 B LDS kernel has headroom for two blocks per CU.
2. **Kill DDR4 wait spikes.** DDR4 wait averages 152 ms, p99 is about 1.36 s, and max is 1,783.8 ms. `off_fuse` is about 839 + 1.01 x ddr4 with correlation 0.89. Twenty-one of 324 chunks exceed 500 ms; walls reach 4.73 s. Fix by isolating and pinning the 26 AVX2 cores, giving the DDR4 ring priority over host workers, pre-issuing or double-buffering the ring, and moving the hottest DDR4 experts to P150A prefill. Expected: 1 to 1.8 s saved on spike chunks (30 to 40 percent of those walls), 50 to 100 ms median (2 to 3 percent). Risk: CPU isolation can starve host workers; routing changes affect cold capacity.
3. **Cut residual dev4 wait.** The `off_fuse` baseline is 839 ms and d4 wait is 1,032 ms. dev4 HBM is already below 1,250 MiB under load, so do not add experts there. Move 3 to 5 dev4 experts to P150A prefill or DDR4 if the contract allows, post and wait dev4 around attention, and fuse the add into all-reduce. Expected: 200 to 400 ms per chunk if d4 residual halves, reaching about 720 to 820 tok/s. Risk: dev4 carries MTP; rebalancing affects speculative and cold capacity.
4. **Reduce attention cost.** Attention is 1,025 ms (32.3 percent) at M=2048: qkv 244, sparse attention 271, wo and all-reduce 297, HSI 74 to 315. Fuse QKV GEMM with FP16/BF16 rocBLAS and FP32 accumulation, use split-K or online-softmax sparse attention, and cache HSI top-k indices or improve CSA2 sh8. Expected: 200 to 300 ms (8 to 10 percent). Risk: bit-exact drift; HSI cache invalidation; 1M HSI extrapolates badly.
5. **Reduce tp3 resident overhead.** tp3_rb is 632 ms (19.9 percent) while the RES_SUB resident kernel is only 18.2 ms per layer. The slice loop and launch overhead dominate: about 130 tiles and 5,085 pairs per layer. Use larger `max_slice`, fewer slices, HIP graphs or persistent launches, and tune VGPR/LDS occupancy. Expected: 95 to 160 ms. Risk: gfx906 occupancy cliffs; cold skew.
6. **Cold, shared, and all-reduce.** Cold 169 ms, shared 164 ms, all-reduce 102 ms. dev3/dev4 cold caps are saturated (120 in 307/324, 400 in 168/324), with overflow on TP3. Expected: 50 to 120 ms. Risk: HBM pressure.
7. **Architectural reality.** Fixes 1 through 6 may land near 1,000 to 1,200 tok/s, not 2000. Reaching 2000 needs roughly 3x on the whole stream: more prefill MoE on P150A (phase B p150 wait is 0 to 46 ms in many waves, so P150A is under-used in phase B), fused flash attention, and removal of per-layer host waits.

### 7.2 Decode

1. **Attribute and cut the 104 ms per step unattributed backbone.** This is 40.4 percent of backbone time. Instrument RTC gaps and enable HIP graphs; `hip_graph=0` is off. Likely sources are launch and synchronization overhead plus non-stamped operations. Expected: 30 to 50 ms per step (12 to 19 percent). Risk: dynamic-shape graph capture; KV and Engram side effects.
2. **Cut exposed P150 wait and h2d spikes.** P150 wait is 88.4 ms per step and 80.1 percent exposed; h2d averages 1.04 ms per layer and spikes to 2.35 to 3.89; wall averages 2.90 and reaches 7.14. Pipeline P150 layer l+1 during attention for layer l, isolate and pin the P150 worker and host tiling, keep slot buckets pre-captured, and avoid queue backpressure. Expected: p150 wait 88 to 35 or 45 ms per step. Risk: four fast-slot depth; the contract wants 100 P150 decode experts, while the live configuration is 72, and raising to 100 adds work per layer.
3. **Raise speculative acceptance.** Aggregate tau is 3.45 and accepted per step is 2.45; tree16 is unused. A tau of 4.5 to 5.0 cuts steps by 25 to 30 percent, adding 30 to 45 percent throughput. Risk: greedy bit-exact contract; wider trees increase verify M and P150 rows.
4. **Trim MoE and attention.** MoE 32.0 ms and attention 24.8 ms per step. Attention is flat to 232K; 1M is unproven. Fuse router and top-k, tune grouped kernels, and validate 1M KV/SWA. Expected: 6 to 11 ms per step. Risk: 1M KV and SWA.
5. **Batch is off.** `batch_enabled=0` and `batch_slots=0`. B=2 to 4 amortizes weights for aggregate throughput, not single-stream 50 tok/s. Risk: latency and HBM.
6. **Trajectory.** Fixes 1 through 3 give a step near 182 ms; at tau 4.5 that is about 24.7 tok/s. Reaching 50 at tau 5.0 needs a step at or below 100 ms, which is a further 45 percent cut. This is not reachable by tuning alone on the current telemetry.

## 8. Findings summary

| ID | Severity | Finding | Evidence |
|---|---|---|---|
| F1 | Critical | Live prefill and decode miss contract targets by 2.71x and 3.87x; no 8K or 1M measurements | FE log 324 prefill entries, 235 decode entries; snapshot and live tail |
| F2 | Critical | 30-key Stage L receipt absent; CA-24 gate silently skipped; CA receipt 29/29 | No receipt file; CA receipt 29/29; Makefile conditional |
| F3 | Critical | Target release tag absent; Stage L uncommitted; 0 commits since base | git state |
| F4 | High | New prefill grouped GEMM is dead and incomplete; live prefill uses old kernel | `mi50/stage_l_gfx906_grouped_e8_rans4_prefill_gemm.hip:1077`, `mi50/dsv41_runtime.cpp:6869` |
| F5 | High | Six Stage L options are telemetry-only; Tier-0 HBM cache not implemented; NVMe and DDR4 optimizations verifier-only | `mi50/dsv41_runtime.cpp:1056-1065`, `:11056-11093`; `mi50/dsv41_nvme_kv_cache.hpp:1174-1315`; `mi50/dsv41_ddr4_avx2.hpp:220-790` |
| F6 | High | Live decode fastpath packs `x*col_rms` to FP16 without exponent factoring; precision regression versus FP32 reference; no parity test | `mi50/stage_l_gfx906_grouped_e8_rans4_prefill_gemm.hip:547-548`, `:816`; `mi50/dsv41_e8_rans4_moe_kernels.hip:381` |
| F7 | High | `dev4` headroom is 662 to 732 MiB under load, below 1,250 MiB; startup 1,340 MiB only | sysfs `0000:04:00.0`; FE log line 18 |
| F8 | High | `p150_decode_experts_active=100` is unattainable with the shipped script; live 72; forcing 100 breaks expert sum | script line 45; `mi50/dsv41_runtime.cpp:2167-2170` |
| F9 | High | Stage L DHF absent; FIPS 205 seal stale and fails verification; 0 Stage L manifest entries | `iso-audit-pack/dhf`; `SHA512SUMS.txt.slhdsa`; verify rc=1 |
| F10 | High | `e_max == 14` Path B scale is `0.0f`, contradicting theorem and verifier | `mi50/stage_l_gfx906_grouped_e8_rans4_prefill_gemm.hip:301-302` |
| F11 | High | Solo fastpath does not preempt an in-flight 2,048-row sweep; live chunk walls 2.4 to 3.1 s; sibling stall <= 250 ms unsubstantiated | `mi50/dsv41_runtime.cpp:9909-9935`, `:10009-10015` |
| F12 | Medium | Path B product-to-FP16 is lossy; Path A BF16 product is less precise; per-four-row Path coupling | `mi50/stage_l_gfx906_grouped_e8_rans4_prefill_gemm.hip:287-306`, `:350` |
| F13 | Medium | CSR pair order uses shared atomics; repeatability not guaranteed | `mi50/stage_l_gfx906_grouped_e8_rans4_prefill_gemm.hip:144`, `:185` |
| F14 | Medium | Kernel advertises 384 experts but runtime buffers are 256/257; out-of-bounds padding for n_exp > 256 | `mi50/stage_l_gfx906_grouped_e8_rans4_prefill_gemm.hip:26`, `:172-174`; `mi50/dsv41_runtime.cpp:2535-2536` |
| F15 | Medium | Global zero `-0.0` claim not proven: old prefill kernels do not clear negative zero; verifier field is literal | `mi50/dsv41_e8_rans4_moe_kernels.hip:43-46`, `:78-81`; verifier JSON |
| F16 | Medium | KDL EST cache has no event around shared pinned buffer; cache key ignores taint changes and shrink; inactive-to-active stale risk | `mi50/dsv41_runtime.cpp:985-1030` |
| F17 | Medium | Stage L verifiers are host models; hardcoded receipt fields; no test invokes any Stage L kernel | verifier sources; parity test |
| F18 | Medium | CA-24 self-test is synthetic; CA validator is 36 checks, not 30; CA gate trusts receipt string | `tools/california_statutory_verifier.cpp:5006-5229`, `:5249-5412` |
| F19 | Medium | Context-ingest bench not reproducible under constrained cores; DDR4 below 30M threshold | bench JSON; constrained runs |
| F20 | Medium | FIPS 205 verification fails; CA receipt and manifests stale | `stage_g_fips205_signer --verify` rc=1; CA receipt 29/29 |
| F21 | Low | `set_stage_l_options` leaves device 4 active; budget computed before batch allocation | `mi50/dsv41_runtime.cpp:11076-11083`; `mi50/dsv41_fe.cpp:1860`, `:1872` |
| F22 | Low | P150 spin doorbell `std::stoul` uncaught and cast before clamp; `--selfcheck` no-op | `p150/p150_dsv41_worker.cpp:116-121`, `:240-272` |
| F23 | Low | Stage L diff adds `0x21` and Makefile automatic-variable bytes in legacy files; new standalone files clean | diff counts |
| F24 | Low | `bin/california_statutory_verifier_asan` is stale; Stage L verifiers have no Makefile rules; ASan builds are `-O1` | binary inspection; Makefile |
| F25 | Low | Final CA stdout omits `stage_l_stage`; JSON-only field | `tools/california_statutory_verifier.cpp:6622-6644` |

## 9. Recommendations and release conditions

1. Do not create the target tag or claim CA-24 until the 30-key receipt and Stage L DHF exist, the CA audit runs to 30/30 with a real receipt, and the FIPS 205 seal is regenerated after commit.
2. Correct the contract or the runtime so that the 30-key receipt values are measured, not hardcoded. The self-test fixture is not evidence for a release receipt.
3. Resolve the Stage L option wiring: either implement `async_tail`, `dual_dma`, `nvme_workers`, `spec_m`, `tier1_ddr4_gb`, and `hip_graph`, or stop reporting them as active. Do not print telemetry-only flags as if they were behavior.
4. Implement or remove the Tier-0 HBM cache. `tier0_avail_mb=1360` is not a cache and is not dev4 headroom.
5. Fix `p150_decode_experts_active`: either rebalance DDR4 when setting 100, or change the contract and receipt to 72.
6. Fix the `e_max == 14` scale bug and either wire a complete prefill grouped GEMM with a down/reduce path or delete the dead code and relabel the live path.
7. Add a real GPU parity test for the live fused decode fastpath against the FP32 reference, covering M=1, 2, 5, 6, and 8, wide-exponent rows, outlier-heavy experts, negative zero, and repeatability.
8. Address the solo-fastpath mid-sweep sibling stall, or measure and document the actual stall against the 250 ms contract.
9. Fix the KDL EST cache invalidation and event safety, and add `hipSetDevice(0)` at the end of `set_stage_l_options`.
10. Rebuild the stale CA ASan binary, add Makefile targets for the Stage L verifiers, and embed or document the O3 build flags.
11. Commit the Stage L work, regenerate the CA receipt, update the DHF archive, and re-seal FIPS 205. The current tree cannot produce a valid release seal because the manifest is already stale.
12. Treat the live performance gap as an architectural problem, not a tuning problem. The current path is about 3x short on prefill and about 4x short on aggregate decode. The highest-leverage work is phase A resident MoE, P150A utilization in phase B, attention and HSI scaling, DDR4 wait spikes, unattributed decode overhead, and speculative acceptance.

## 10. Evidence index

| Evidence | Location |
|---|---|
| Stage L contract | `stage_l/STAGE_L_2000_PREFILL_50_DECODE_CONTRACT.md` |
| Formal specification | `stage_l/formal/Challenge.lean` |
| Formal proofs | `stage_l/formal/Solution.lean` |
| Comparator | `stage_l/formal/Comparator.lean`, `stage_l/formal/comparator.json` |
| Comparator log | `stage_l/receipts/lean_comparator.log` |
| Verifier outputs | `stage_l/receipts/context_ingest_o3.json`, `grouped_prefill_o3.json`, `tier0_decode_o3.json`, `context_ingest_bench.json` |
| Verifier sources | `stage_l/tools/stage_l_context_ingest_verifier.cpp`, `stage_l/tools/stage_l_grouped_prefill_2000_verifier.cpp`, `stage_l/tools/stage_l_tier0_spec5_decode_50_verifier.cpp` |
| New gfx906 TU | `mi50/stage_l_gfx906_grouped_e8_rans4_prefill_gemm.hip`, `mi50/stage_l_gfx906_grouped_e8_rans4_prefill_gemm.hpp` |
| Stage L runtime diff | `mi50/dsv41_runtime.cpp`, `mi50/dsv41_runtime.hpp`, `mi50/dsv41_ddr4_avx2.hpp`, `mi50/dsv41_nvme_kv_cache.hpp`, `mi50/dsv41_json.hpp`, `mi50/dsv41_hlut4_offload_ipc.hpp`, `mi50/dsv41_fe.cpp` |
| P150 diff | `p150/p150_dsv41_worker.cpp` |
| CA-24 gate | `tools/california_statutory_verifier.cpp` |
| Start scripts | `scripts/start_dsv41_stage_h2_native_e8_rans4_fe.sh`, `scripts/start_p150_stage_h2_native_e8_rans4.sh` |
| Build wiring | `Makefile`, `mi50/Makefile` |
| Existing CA receipt | `iso-audit-pack/receipts/california_statutory_conformity_receipt.json` |
| Existing gfx906 audit | `iso-audit-pack/receipts/gfx906_zero_scratch_188_audit.log` |
| FIPS 205 seal | `SHA512SUMS.txt.slhdsa`, `SHA512SUMS.txt` |
| Live FE log | FE Stage L log, captured outside the repository |
| Live P150 log | P150 Stage L log, captured outside the repository |

## 11. Audit hygiene statement

This report contains zero `0x21` bytes, zero `0x40` bytes, zero host home paths, and zero absolute workspace prefixes. It is pure Markdown. No Python file was authored. The audit did not modify `mi50/`, `p150/`, live weight checkpoints, or the inference server. The only authored repository file from this turn is this report.
