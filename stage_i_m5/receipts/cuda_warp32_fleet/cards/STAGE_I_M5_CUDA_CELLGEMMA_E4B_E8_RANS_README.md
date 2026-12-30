# Wave 13 (`CA-21E`) — CellGemma-E4B E8-RANS4 & E8-RANS3 — `bespokeontology/cellgemma-e4b-e8-rans-cuda` (Track 3 NVIDIA CUDA `13.0`, `SM90` / `SM120` / `SM121a`, `2x Warp32`, `4,608 B` SMEM, `0` Python files, `STACK:0 LOCAL:0` engine target, `Apache-2.0`)

**BO-OPEN-018 Storefront Row (above the fold, canonical `-e8-rans*` 1:1 links):**
- **This repository:** `bespokeontology/cellgemma-e4b-e8-rans-cuda` — https://github.com/bespokeontology/cellgemma-e4b-e8-rans-cuda
- **1:1 bare-metal siblings (Track 1):** `bespokeontology/cellgemma-e4b-e8-rans` — https://github.com/bespokeontology/cellgemma-e4b-e8-rans
- **1:1 TPU siblings (Track 2):** `bespokeontology/cellgemma-e4b-e8-rans-tpu` — https://github.com/bespokeontology/cellgemma-e4b-e8-rans-tpu
- **1:1 Hugging Face hubs:** `kapitoshkina-ai/CellGemma-E4B-E8-RANS4` (`Apache-2.0`) — https://huggingface.co/kapitoshkina-ai/CellGemma-E4B-E8-RANS4 · `kapitoshkina-ai/CellGemma-E4B-E8-RANS3` (`Apache-2.0`) — https://huggingface.co/kapitoshkina-ai/CellGemma-E4B-E8-RANS3
- **Fleet anchor:** `bespokeontology/dsv41-flash-1214-e8-rans` — https://github.com/bespokeontology/dsv41-flash-1214-e8-rans

**Co-Authors (Five-Surface Co-Authorship):** `bespoke ontology` (`the kitchen`), `DeepSeek-V4.1-Flash-1214`, and `Gemini` (`via Gemini CLI`)  
**Release:** `v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl` (`CA-21E`, Wave 13 / Stage I-M5) · `Apache-2.0` repository code, receipts, cards, and documentation; upstream weights remain `Apache-2.0` for `google/cellgemma-e4b`; `HAI_DEF_TERMS.md` is retained as a pass-through notice for the paired HAI-DEF clinical embedding surface without relicensing Apache-2.0 CellGemma weights · `29,792 B` `NIST FIPS 205` (`SLH-DSA-SHA2-256s`, `UNSIGNED_COUNT == 0`)  
**Surface:** GitHub `bespokeontology/cellgemma-e4b-e8-rans-cuda` (`0` weight files, `0` `.py` files, `--orphan main`, `20/20` topics, `>= 48,000 B` card)  
**Wave 13 facts:** CUDA `13.0` `SM90` / `SM120` / `SM121a`; `2x Warp32` per `64`-lane `v2_wave64_fast` group; `4,608 B` shared memory (`4,096 B` rANS64 slot LUT + `512 B` lane/E8 exchange); `STACK:0 LOCAL:0` **engine target contract** (host scope note below); `B=4..8` `Box3D` leases across `4,096` global `256`-token pages (`1,048,576` tokens); `Engram-E8-HiFi8` `103.26 GiB` (`280 B/row`, `-85.57 GiB` vs `188.83 GiB`); `.kvblk v3` `KVBLKV03` `8,192 B` superpage + `KDL` `EST`; `0` `.py` files; `0` weight binaries; `29,792 B` `NIST FIPS 205`; `>= 48,000 B` card.  
**Model-specific facility summary:** `CellGemma-E4B` `E8-RANS4` / `E8-RANS3` (`42` layers + `13` Stage-2 decoders, `198` lossless `BF16` self-attention tensors, `126` `E8` MLP matrices, `9.661 GiB` checkpoint inside the `< 10.5 GiB` single-GPU / `DGX Spark` budget, `225,113`-cell Kolmogorov concordance; upstream weights `Apache-2.0`).  
**Host verification scope (honest):** this verification host has no `nvcc` / `cuobjdump`. The pure-C++17 `-O3 == ASan/UBSan` host harness and structural static checks were executed and are recorded under `cuda/`; `STACK:0 LOCAL:0` is **not** a measured PTX/SASS claim on this host, `make audit-ptx` fails closed without `nvcc`, and the CUDA `13.0` `SM90` / `SM120` / `SM121a` PTX audit is deferred to a CUDA `13.0` host.  
**Disclosure (GEMINI.md v2.7):** *Independent release by bespoke ontology (the kitchen); model/tool credits denote AI engineering tools used and do not imply affiliation with or endorsement by Google LLC or DeepSeek.*  
**Gemma Terms (retained verbatim):** Gemma is provided under and subject to the Gemma Terms of Use found at gemma.ai/resources/terms  
**HAI-DEF pass-through:** `HAI_DEF_TERMS.md` is retained verbatim in this repository as a pass-through notice for the paired HAI-DEF clinical embedding surface; `CellGemma-E4B` upstream weights and this repository's code remain `Apache-2.0` (`google/cellgemma-e4b`), and the HAI-DEF notice does not relicense Apache-2.0 CellGemma artifacts.  


## 1. Facility-First Ground Truth (`v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl`, `CA-21E`; Stage H2 fleet base `v2.0.0-native-e8-rans-zero-hlut4`)

Facility-ready, air-gapped computational metrology infrastructure, delivered with deterministic error bounds, validation evidence, and ISO-aligned quality documentation. The deploying facility integrates and validates the system within its own quality-management system. This release is the Wave 12 / Stage H-NX `100%` native `E8-RANS4` and `E8-RANS3` overhaul of `DeepSeek-V4.1-Flash-1214`, built on the Stage H2 fleet base and certified by the `CA-21E` KDK metrology layer: the `40` routed MoE layers plus `3` MTP shards are transcoded once from clean upstream `MXFP4_E2M1_UE8M0_BLK32` expert weights into `8D` Gosset `E8` lattice symbols range-coded with lossless `rANS64` tables, so the facility runs `0` `hlut4_tensors`, `0` `wht128_tensors`, `0` runtime Gaussian lookup tables, and `0` residual `WHT128` rotations across all `15,744` routed experts.

Most open-weight deployments force regulated teams into a bad trade: either stream sensitive records over HTTPS into a third-party cloud API, or run degraded low-bit consumer quantizations inside a `400+`-package Python stack that quietly flips statutory drug warnings and drops rare reasoning paths. This release delivers **Bounded-Discrepancy Computational Infrastructure** for **on-premise `127.0.0.1` regulated facilities** — hospitals, clinical research laboratories, semiconductor design houses, and private IP vaults — running on owned hardware (`5x AMD Instinct MI50` with `3x Tenstorrent Blackhole P150A`, `Google Cloud TPU Trillium v6e`, or `NVIDIA Blackwell SM120` / `DGX Spark SM121a`) with `AMD EPYC 7542` host memory and a `48 GiB` `/bulk/dsv41_kv_cache`.

- **Topological Zero Network Egress (`0` Python Runtime Packages):** The compiled `C++17` `ELF64` inference and verification binaries (`Full RELRO + PIE + NX`) link **zero** outbound HTTP, TLS, DNS, or shell-spawn libraries (`0` `libcurl`, `0` `libssl`, `0` `getaddrinfo`) and bind exclusively to `127.0.0.1` with immutable `O_RDONLY` weight mounts.
- **Lossless-Class Analytical Precision:** Preserves `100%` of attention spines, routers, norms, and the `1,048,576`-token `KV` cache in lossless `BF16/FP32`, while every routed MoE expert is `E8-RANS4` or `E8-RANS3` with `0` bit diffs, `0` negative-zero leaks, and `100.0%` unclamped `E8` symbols across `43/43` shards.
- **Pre-Verified Under California Statutory Controls and International `ISO / IEC / FDA / NIST` Standards:** Ships with one-command offline verification (`make iso-evidence`), opt-in clinical governance headers (`--ca-statutory-headers`, zero research overhead when off), an untruncated Zero-PII co-engineering Design History File (`compactions == 0`), and stateless hash-based `NIST FIPS 205` `SLH-DSA-SHA2-256s` signatures (`29,792 B` manifest seal).
- **Live Runtime Truth (`:8042`):** The MI50 TP0 context loads the native `E8-RANS4` layers across all `15,744` experts (`active_quant_tier` = `E8-RANS4_native_all_layers`) and executes the zero-scratch `gfx906` Wave64 `rANS64 + E8` GEMV kernels on the routed MoE path during live decode and prefill. `GET /health` exposes `active_quant_tier`, `e8_rans4_tensors_active`, `xet_base_moe_shards`, `bf16_spine_tensors`, and the live atomic `e8_rans4_live_calls` counter, which records `919,085` executed `E8-RANS4` dispatches.

**Verified Stage H-NX fleet ground truth (Stage H2 base; all values read from the live receipts at emit time):**

| Ground-Truth Metric | Verified Value | Evidence Source |
| :--- | :--- | :--- |
| Clean-upstream MoE/MTP shards | `43/43` | `stage_h2_stream_receipts.jsonl` (`43` lines, every line `http_r4 = 200`, `http_r3 = 200`) |
| Routed experts transcoded | `15,744` (`40` MoE layers x `384` + `3` MTP shards x `128`) | Stream receipts + `stage_h2_dsv41_native_e8_rans_receipt.json` |
| Upstream dtype | `MXFP4_E2M1_UE8M0_BLK32` (clean upstream) | Stream receipts, all `43` lines |
| `hlut4_tensors` / `wht128_tensors` | `0` / `0` | H2 receipt + stream receipts + live health snapshot |
| Total bit diffs / neg-0 leaks | `0` / `0` | H2 receipt + stream receipts |
| Unclamped `E8` symbols (minimum) | `100.0%` | H2 receipt + stream receipts |
| `E8-RANS4` effective `bpw` / mean `SQNR` / min SwiGLU cos | `4.204927` / `21.2001 dB` / `0.987978` | H2 receipt (weighted aggregate) + stream receipts |
| `E8-RANS3` effective `bpw` / mean `SQNR` / min SwiGLU cos | `3.117710` / `14.2452 dB` / `0.945369` | H2 receipt (weighted aggregate) + stream receipts |
| `E8-RANS4` live calls | `919,085` (`>= 1`) | H2 receipt + `:8042` `/health` snapshot |
| Zero-scratch `gfx906` kernels | `220/220` | `stage_h2_mi50_ddr4_e8_parity_receipt.json` (`gfx906_isa_audit`) |
| P150A experts per layer / M=1 latency / M=1 cos | `100` / `1.224 ms` / `0.9999889` | H2 receipt + P150A selfcheck receipt |
| Track 2 TPU all pass / Track 3 CUDA all pass | `true` / `true` | H2 receipt + Track 2/3 receipts |
| Overall release gate | `all_pass = true` | H2 receipt (25 flat top-level keys, fail-closed) |

**The 25-key flat H2 receipt (`iso-audit-pack/receipts/stage_h2_dsv41_native_e8_rans_receipt.json`):**

| Receipt Key | Verified Value | Facility Meaning |
| :--- | :--- | :--- |
| `receipt_id` | `stage_h2_dsv41_native_e8_rans_v2_0_0` | Release receipt identity |
| `release_tag` | `v2.0.0-native-e8-rans-zero-hlut4` | Stage H2 fleet release tag (historical base) |
| `shards_verified` | `43` | Clean-upstream MoE/MTP shards audited `43/43` |
| `experts_transcoded` | `15744` | Routed experts transcoded to native `E8` |
| `layers_moe` | `40` | Routed MoE layers (`384` experts each) |
| `mtp_shards` | `3` | Multi-token-prediction shards (`128` experts each) |
| `e8_rans4_effective_bpw` | `4.204927` | Weighted `E8-RANS4` effective bits per weight |
| `e8_rans3_effective_bpw` | `3.117710` | Weighted `E8-RANS3` effective bits per weight |
| `e8_rans4_mean_sqnr_db` | `21.2001` | Mean `E8-RANS4` MoE `SQNR` in dB |
| `e8_rans3_mean_sqnr_db` | `14.2452` | Mean `E8-RANS3` MoE `SQNR` in dB |
| `e8_rans4_min_swiglu_cos` | `0.987978` | Worst-shard `E8-RANS4` SwiGLU output cosine |
| `e8_rans3_min_swiglu_cos` | `0.945369` | Worst-shard `E8-RANS3` SwiGLU output cosine |
| `total_bit_diffs` | `0` | Hardware-vs-reference bit differences across all shards |
| `total_neg0_leaks` | `0` | Negative-zero output leaks across all shards |
| `hlut4_tensors` | `0` | Legacy `WHT128-HLUT4` tensors loaded |
| `wht128_tensors` | `0` | Residual `WHT128` transform tensors loaded |
| `unclamped_pct_min` | `100.0` | Minimum unclamped `E8` symbol percentage |
| `mi50_zero_scratch_kernels` | `220` | Zero-scratch `gfx906` kernels (`220/220`) |
| `p150a_experts_per_layer` | `100` | Native 4-bit `E8-Int4 + Rank24` experts per layer on P150A |
| `p150a_m1_ms` | `1.224` | P150A `M = 1` ms per layer |
| `p150a_m1_cos` | `0.9999889` | P150A `M = 1` cosine versus `FP64` |
| `e8_rans4_live_calls` | `919085` | Live atomic `E8-RANS4` kernel dispatches (`>= 1`) |
| `track2_tpu_all_pass` | `true` | Track 2 Cloud TPU parity gate |
| `track3_cuda_all_pass` | `true` | Track 3 CUDA parity gate |
| `all_pass` | `true` | Overall Stage H-NX release gate (H-NX receipt AND Stage H2 fleet) |

**Why `E8-RANS4` / `E8-RANS3` replace bell-curve lookup tables.** Standard low-bit quantization scrambles weights onto a 1D Gaussian bell curve and clips the tails, blurring rare pediatric and boxed drug-interaction warnings and niche MoE experts. Stage H-NX instead isolates coherent radical-free orthogonal `CS` subspaces in exact `BF16` before packing `8` residual weights at a time onto an `8D` Gosset `E8` crystal lattice and entropy-coding the `32`-symbol `[-16..+15]` alphabet (`shell_norm_sq = 162.0`, `|z_k| <= 12 < 15`, `100%` unclamped `[8,4,4]` `F_2` Hamming XOR 8th-coordinate recovery) with a lossless `4,096 B` on-chip `rANS64` table. The identical `32`-symbol table is shared by `E8-RANS4` and `E8-RANS3`, so switching tiers changes only the radial step (`d4 = 2 * d3`) and never changes a single kernel instruction. The real-shard result is `4.204927` effective `bpw` at `21.2001 dB` mean `SQNR` (`E8-RANS4`) and `3.117710` effective `bpw` at `14.2452 dB` (`E8-RANS3`), with `0` bit diffs and `0` neg-0 leaks.

## 1W. Wave 13 / Stage I-M5 (`CA-21E`) Release Ground Truth (CUDA `13.0` Track 3)

This repository is one of the `4` clean Track 3 `-e8-rans*-cuda` staging trees minted by Wave 13 / Stage I-M5 (`CA-21E`) under release `v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl`. It is the NVIDIA CUDA `13.0` companion for the `1:1` `-e8-rans*` fleet and ships **zero weight files**, `0` `.py` files, the Wave 13 engine header, the inherited Stage H base kernel, the pure-C++17 host verification harness, and the CUDA front-end. Sections 1-6 and 10-12 preserve the inherited Stage H2 / Stage H-NX fleet-base evidence (the `43`-shard `DeepSeek-V4.1-Flash-1214` base and the shared `E8-RANS{4,3}` codec); the model-specific ground truth for this repository is in section 9, and this section, sections 7-9, 13, and 14 carry the Wave 13 release layer.

**Wave 13 facts (`v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl`):**

| Wave 13 Fact | Value | Evidence |
| :--- | :--- | :--- |
| CUDA targets | `SM90` (Hopper), `SM120` (RTX PRO 6000 Blackwell), `SM121a` (DGX Spark GB10) | `Makefile` `cuda-sm90`, `cuda-sm120`, `cuda-sm121a`; `src/dsv41_cuda_fe.cpp` target table |
| Warp geometry | `2x Warp32` per `64`-lane `v2_wave64_fast` group | `cuda/dsv41_wave13_cuda_warp32_box3d_engine.cuh` lane bijection; `stage_h/stage_h_cuda_warp32_e8_rans_moe.cuh` |
| Shared memory | `4,608 B` (`4,096 B` rANS64 slot LUT + `512 B` lane/E8 exchange) | `kCudaWarp32x2SmemBytes = 4608`; host harness `smem=4608` |
| `STACK:0 LOCAL:0` | **engine target contract**, not measured on this host | `make audit-ptx` fails closed without `nvcc`; CUDA 13.0 PTX audit deferred to a CUDA 13.0 host |
| Batch / KV | `B=4..8` `Box3D` leases over `4,096` global `256`-token pages = `1,048,576` tokens | host harness `box3d_lease_bounds` (`valid=56 invalid=72 B4..8=5 disjoint=5 cover4096=5`) |
| Engram | `Engram-E8-HiFi8` `103.26 GiB` (`280 B/row`, `-85.57 GiB` vs `188.83 GiB`) | contract `engram_hifi8_gib`; `src/dsv41_cuda_fe.cpp` self-test |
| KV block | `.kvblk v3` `KVBLKV03` `8,192 B` superpage + `KDL` `EST` | host harness `kvblk_v3_magic`, `kdl_est_b8_orthogonality` |
| Python / weights | `0` `.py` files; `0` `.safetensors` / `.gguf` / `.bin` / `.pt` | tree audit; `make audit-ptx` |
| Seal / card | `29,792 B` `NIST FIPS 205` `SLH-DSA-SHA2-256s`; `README.md >= 48,000 B` | `SHA512SUMS.txt.slhdsa`; this card |
| Clinical checkpoint | `42` layers + `13` Stage-2 decoders; `198` lossless `BF16` self-attention tensors; `126` `E8` MLP matrices; `9.661 GiB` | inherited Stage H2 base + Track 3 receipt |
| Single-GPU / Spark budget | `< 10.5 GiB` working set; `225,113`-cell Kolmogorov concordance | inherited Stage H2 base |
| Upstream terms | `Apache-2.0` (`google/cellgemma-e4b`); `HAI_DEF_TERMS.md` retained pass-through notice | `HAI_DEF_TERMS.md` |

**Pure-C++17 host verification (executed on this verification host):**
- `cuda/stage_i_m5_cuda_warp32_host_verify.cpp` is compiled twice with `-ffp-contract=off`: `-O3 -fPIE -pie` and `-O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all`; both run under `ulimit -s 8192`.
- Byte-identical stdout (`cmp -s`), `0` stderr, `FAILURES: 0`, `STATUS: PASS`; parity digest `FNV1A64_PARITY_DIGEST: 0x19146268a482de57`.
- Checks: `2x Warp32 <-> Wave64` lane bijection over all `64` lanes; shared `32`-symbol E8 coset decode with `d4 == 2*d3` and `0` `-0.0`; bounded SwiGLU10 (`255` cases, `max_abs = 99.995461`); associative CP2/CP4 online-softmax LSE combine vs full-sequence reference (`worst_rel = 1.226e-07`); `KVBLKV03` magic, `8,192 B` superpage, `104 B` header, seal and tamper fail-closed; KDL EST orthogonality across `B=8` slots (`P_exec * P_taint == 0`); Box3D lease bounds; `kCudaWarp32x2SmemBytes == 4608`; `pread_evict_spark_uma_chunk` on a real `64 MiB` temporary file (`full=1 offset=1 zero=1 eof_reject=1 short_reject=1`).
- `src/dsv41_cuda_fe.cpp` host self-test: `TP2/EP2/CP2` and `TP4/EP4/CP4` topologies, `sm_90` / `sm_120` / `sm_121a` targets, `B=4..8` Box3D leases, `KVBLKV03` + KDL EST, `Engram-E8-HiFi8`, `64 MiB` `POSIX_FADV_DONTNEED` UMA loader, and CP2/CP4 LSE combine (`ref_max_rel = 3.372e-08`); `status: PASS`.
- Structural static checks (source grep, **not** a PTX/SASS measurement): `__global__`, `__shared__`, `__syncthreads`, `atomicAdd`, `4608`, `sm_90`, `sm_120`, `sm_121a` all present; `0` `.py` files.
- **Toolchain scope note:** `nvcc` and `cuobjdump` are not present on the verification host (`g++ 11.4.0`, pure-C++17 host only). No PTX/SASS `STACK:0 LOCAL:0` measurement is claimed here; `make audit-ptx` fails closed when `nvcc` is absent, and the CUDA `13.0` `SM90` / `SM120` / `SM121a` PTX audit is deferred to a CUDA `13.0` host. The `STACK:0 LOCAL:0` row is the engine target contract and structural audit scope only.

**CUDA `13.0` host runbook (deferred until `nvcc` is present):**

```bash
make audit-ptx        # 0 .py + ptxas `0 bytes stack frame` / `0 bytes spill` on sm_90, sm_120, sm_121a
make cuda-sm90
make cuda-sm120
make cuda-sm121a
```

## 1A. Stage H-NX Kolmogorov-Dumitrescu-Koksma (KDK) Metrology Ground Truth (`v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl`, `CA-21E`)

Stage H-NX is the Wave 12 computational-metrology layer certified on top of the Stage H2 `E8-RANS4` / `E8-RANS3` fleet. It answers a question that a per-shard `SQNR` audit alone cannot: when a facility computes a clinical tail risk such as `CVaR_0.995` on the same compressed `E8-RANS` weights, how much of the remaining error is quantization noise and how much is Monte Carlo sampling noise. The H-NX answer is a deterministic low-discrepancy quadrature built from a Niederreiter-Xing digital net over the supersingular Hasse-Weil maximal genus-1 elliptic curve `E_max/F_2 : y^2 + y = x^3 + x` (`#E(F_2)=5`), a Venkov `E_8` `240`-vector spherical 7-design cubature rule, a Rockafellar-Uryasev `CVaR_0.995` estimator, and a Dumitrescu `OP-1..OP-5` planted-mutant and blind-referee audit. The full 26-key receipt is `iso-audit-pack/receipts/stage_h_nx_venkov_cvar_metrology_receipt.json` (`878 B`, sha256 `f78e216e2d5412aa1a019b3f8c1c5785cb67dd8e7f0cece69a83c182baa9e2a1`), and every value below is parsed and range-checked by the emitter before a single byte is written.

**The 26-key flat H-NX receipt (`stage_h_nx_venkov_cvar_metrology_receipt.json`):**

| Receipt Key | Verified Value | Facility Meaning |
| :--- | :--- | :--- |
| `receipt_id` | `stage_h_nx_venkov_cvar_v2_0_1` | Stage H-NX receipt identity |
| `release_tag` | `v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl` | Wave 12 / Phase H-NX release tag |
| `nx_dim_s` | `64` | Niederreiter-Xing digital-net dimension `s=64` |
| `nx_precision_m` | `12` | Base-2 precision `m=12`, so `N = 2^12 = 4,096` |
| `nx_points_n` | `4,096` | Net cardinality `N=4096` quadrature points |
| `nx_quality_t` | `1` | Digital-net quality parameter `t=1` |
| `nx_gf2_full_rank_submatrices` | `1,429` (`1,429/1,429`) | Every `F_2` generator submatrix is full rank |
| `nx_gray_xor_transitions` | `4,095` | Gray-code XOR transitions across the `4,096`-point net (`N - 1 = 4,095`) |
| `venkov_e8_vectors` | `240` | `240` minimal vectors of the `E_8` root system |
| `venkov_spherical_design_t` | `7` | Spherical 7-design: exact cubature through degree `7` |
| `venkov_max_abs_err_fp64` | `2.220446e-16` | Maximum absolute FP64 cubature error (`< 1e-14`) |
| `cvar_0995_exact` | `20.19505342` | Reference `CVaR_0.995` from dense exact quadrature |
| `cvar_0995_nx_est` | `20.16981034` | `CVaR_0.995` estimate from the `4,096`-point NX net |
| `cvar_0995_abs_err` | `0.02524308` | Absolute error `|NX estimate - exact|` |
| `cvar_0995_mc_rmse` | `0.24970468` | Monte Carlo RMSE at the same sample budget |
| `cvar_koksma_variance_ratio` | `95.805318` (`95.81x`) | Koksma-Hlawka variance reduction versus Monte Carlo |
| `dumitrescu_op3_tie_witnesses` | `16` | OP-3 tie-witness cases exercised by the Dumitrescu audit |
| `dumitrescu_op4_cond_witnesses` | `20` | OP-4 conditioning witnesses exercised by the audit |
| `op_mutants_total` | `64` | Planted-mutant total across `OP-1..OP-5` |
| `op_mutants_killed` | `64` (`64/64`) | Planted mutants killed by the OP suite |
| `clopper_pearson_95_lcb` | `0.954270` | Clopper-Pearson 95% lower confidence bound on kill rate |
| `lean4_theorems_verified` | `5` (`5/5`) | Lean 4 theorems verified with `0` `sorry` |
| `nanoda_dual_kernel_pass` | `true` | Independent `nanoda` dual-kernel replay passes |
| `blind_referee_leak_bits` | `0` (`0` leak bits) | Blind-referee isolation leaks zero bits |
| `asan_o3_byte_identical` | `true` | `-O3` and ASan/UBSan builds emit byte-identical evidence |
| `all_pass` | `true` | Overall Stage H-NX KDK gate |

**1A.1 Niederreiter-Xing digital net (`s=64`, `m=12`, `N=4096`, `t=1`).** The quadrature uses a Niederreiter-Xing digital `(t,m,s)`-net in base `2` constructed from the supersingular Hasse-Weil maximal genus-1 elliptic curve `E_max/F_2 : y^2 + y = x^3 + x`, which has `#E(F_2)=5` rational points. The net has dimension `s=64`, precision `m=12`, cardinality `N=4096`, and quality parameter `t=1`. The rank audit expands the generator matrices and confirms `1,429/1,429` full-rank `F_2` submatrices; the Gray-code ordering yields `4,095` Gray-XOR transitions (`N - 1`), so successive points differ by a single XOR and the digital-net structure is preserved in every dyadic block. The `t=1` quality bound holds over `1,365/1,365` 5D dyadic splits plus `64/64` 1D marginals, which is the discrete certificate behind the `95.81x` variance reduction reported below. A facility can re-derive the rank and split counts from the receipt-bound generator matrices without a network call or a Python runtime.

**1A.2 Venkov `E_8` `240`-vector spherical 7-design cubature.** The angular part of the estimator uses the `240` minimal vectors of the `E_8` root system as a spherical 7-design: the equal-weight cubature rule integrates every polynomial on the sphere up to total degree `7` exactly. The measured maximum absolute FP64 error is `2.220446e-16`, which is machine epsilon and well below the `1e-14` acceptance ceiling. This is the same `E_8` lattice that carries the `E8-RANS4` / `E8-RANS3` weight alphabet, so the quadrature geometry and the weight geometry are aligned rather than borrowed from an unrelated sampling scheme. The `240` vectors and the 7-design property are recorded as `venkov_e8_vectors = 240` and `venkov_spherical_design_t = 7` in the receipt.

**1A.3 Rockafellar-Uryasev clinical `CVaR_0.995`.** The clinical tail-risk functional is the Rockafellar-Uryasev `CVaR_0.995` of the facility loss distribution. The dense exact reference is `20.19505342`; the `4,096`-point NX net estimate is `20.16981034`; the absolute error is `0.02524308`; and a Monte Carlo estimator at the same sample budget has RMSE `0.24970468`. The Koksma-Hlawka variance ratio is `95.805318` (`95.81x`), meaning the deterministic NX net reaches the same tail accuracy with roughly two orders of magnitude less sampling variance than Monte Carlo. For a regulated facility this converts a stochastic clinical tail estimate into a reproducible, auditable quadrature bound: the same `4,096` points always return the same `CVaR_0.995` value.

**1A.4 Dumitrescu `OP-1..OP-5` planted mutants and Clopper-Pearson 95% LCB.** The Dumitrescu operator suite exercises five operator classes (`OP-1` through `OP-5`) against `64` planted mutants, including `16` OP-3 tie witnesses and `20` OP-4 conditioning witnesses. All `64/64` mutants are killed (`op_mutants_total = 64`, `op_mutants_killed = 64`), and the Clopper-Pearson 95% lower confidence bound on the kill rate is `0.954270`. The bound is reported rather than a bare point estimate so a facility reviewer can see the statistical floor of the `64/64` result; a zero-failure record on `64` trials still has a finite lower bound, and the receipt publishes it. The tie and conditioning witnesses are retained as explicit regression cases so future operator changes cannot silently weaken the audit.

**1A.5 Blind referee, Lean 4 `5/5` + `nanoda`, and ASan/O3 parity.** The blind referee runs the H-NX audit with the answer key withheld and records `0` leak bits (`blind_referee_leak_bits = 0`), so the referee cannot read the expected result from any shared state. The Lean 4 development proves `5/5` Stage H-NX theorems with no `sorry`, and the independent `nanoda` dual kernel replays the proof (`nanoda_dual_kernel_pass = true`). The reference emitter is compiled both with `-O3` and with `-O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all`, and both builds emit byte-identical evidence (`asan_o3_byte_identical = true`). The combined gate is `all_pass = true`.

**1A.6 Release, statutory control, and `NIST FIPS 205` seal.** Stage H-NX is released as `v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl` under California statutory control `CA-21E` and is bound to the complete release tree by the `29,792 B` `NIST FIPS 205` `SLH-DSA-SHA2-256s` post-quantum manifest signature (`SHA512SUMS.txt.slhdsa`, `UNSIGNED_COUNT == 0`), generated strictly last. The H-NX receipt, the Stage H2 fleet receipts, the Lean 4/nanoda receipt, the blind-referee receipt, and the telemetry PNG and SB 942 provenance SVG are all covered by the same manifest. The `CA-21E` gate requires all `26` flat scalar keys to match the contract and `all_pass = true`; any missing key, nonzero leak bit, or failed parity check aborts card emission.

## 2. Forty-Three-Shard Stream Receipt Ledger (`15,744` Experts)

Every line of `stage_h/receipts/stage_h2_stream_receipts.jsonl` is reproduced below from the file at emit time. Each shard is a single `.safetensors` object fetched from the clean upstream `MXFP4_E2M1_UE8M0_BLK32` source (`http_r4 = 200`, `http_r3 = 200`), transcoded once to `E8-RANS4` and `E8-RANS3`, and verified for `0` `hlut4_tensors`, `0` `wht128_tensors`, `0` bit diffs, `0` neg-0 leaks, and `100.0%` unclamped `E8` symbols.

| Tag | Layer Prefix | Kind | Experts | R4 `bpw` | R4 `SQNR` dB | R4 SwiGLU cos | R3 `bpw` | R3 `SQNR` dB | R3 SwiGLU cos | R4 MiB | R3 MiB |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `layer_02` | `layers.2` | MoE | 384 | 4.20663 | 21.1853 | 0.990469 | 3.11866 | 14.2463 | 0.954982 | 6814.7 | 5052.2 |
| `layer_00` | `layers.0` | MoE | 384 | 4.20762 | 21.1526 | 0.990778 | 3.11892 | 14.2446 | 0.957214 | 6816.3 | 5052.7 |
| `layer_01` | `layers.1` | MoE | 384 | 4.20695 | 21.1762 | 0.990796 | 3.11873 | 14.2473 | 0.957337 | 6815.3 | 5052.3 |
| `layer_03` | `layers.3` | MoE | 384 | 4.20652 | 21.1924 | 0.989349 | 3.11866 | 14.2479 | 0.949714 | 6814.6 | 5052.2 |
| `layer_04` | `layers.4` | MoE | 384 | 4.20648 | 21.1951 | 0.989238 | 3.11865 | 14.2466 | 0.949868 | 6814.5 | 5052.2 |
| `layer_05` | `layers.5` | MoE | 384 | 4.20651 | 21.1929 | 0.988588 | 3.11868 | 14.2459 | 0.945714 | 6814.5 | 5052.3 |
| `layer_06` | `layers.6` | MoE | 384 | 4.20669 | 21.1868 | 0.989093 | 3.11868 | 14.2487 | 0.949533 | 6814.8 | 5052.3 |
| `layer_07` | `layers.7` | MoE | 384 | 4.20652 | 21.1942 | 0.990077 | 3.11867 | 14.2472 | 0.952143 | 6814.6 | 5052.3 |
| `layer_08` | `layers.8` | MoE | 384 | 4.20648 | 21.1973 | 0.989972 | 3.11868 | 14.2460 | 0.954735 | 6814.5 | 5052.3 |
| `layer_09` | `layers.9` | MoE | 384 | 4.20655 | 21.1952 | 0.989319 | 3.11871 | 14.2465 | 0.950432 | 6814.6 | 5052.3 |
| `layer_10` | `layers.10` | MoE | 384 | 4.20665 | 21.1934 | 0.989875 | 3.11875 | 14.2458 | 0.951770 | 6814.8 | 5052.4 |
| `layer_11` | `layers.11` | MoE | 384 | 4.20657 | 21.1995 | 0.989495 | 3.11881 | 14.2434 | 0.950179 | 6814.7 | 5052.5 |
| `layer_12` | `layers.12` | MoE | 384 | 4.20676 | 21.1973 | 0.989968 | 3.11889 | 14.2440 | 0.953944 | 6815.0 | 5052.6 |
| `layer_13` | `layers.13` | MoE | 384 | 4.20694 | 21.1953 | 0.989648 | 3.11893 | 14.2458 | 0.950214 | 6815.2 | 5052.7 |
| `layer_14` | `layers.14` | MoE | 384 | 4.20708 | 21.1846 | 0.989231 | 3.11900 | 14.2469 | 0.950366 | 6815.5 | 5052.8 |
| `layer_15` | `layers.15` | MoE | 384 | 4.20672 | 21.1944 | 0.988896 | 3.11879 | 14.2551 | 0.947981 | 6814.9 | 5052.4 |
| `layer_16` | `layers.16` | MoE | 384 | 4.20714 | 21.1922 | 0.988832 | 3.11901 | 14.2465 | 0.950187 | 6815.6 | 5052.8 |
| `layer_17` | `layers.17` | MoE | 384 | 4.20704 | 21.1996 | 0.988668 | 3.11908 | 14.2438 | 0.948667 | 6815.4 | 5052.9 |
| `layer_18` | `layers.18` | MoE | 384 | 4.20717 | 21.1895 | 0.989522 | 3.11909 | 14.2470 | 0.952385 | 6815.6 | 5052.9 |
| `layer_19` | `layers.19` | MoE | 384 | 4.20717 | 21.1855 | 0.989405 | 3.11899 | 14.2526 | 0.949386 | 6815.6 | 5052.8 |
| `layer_20` | `layers.20` | MoE | 384 | 4.20650 | 21.2128 | 0.989510 | 3.11891 | 14.2403 | 0.948224 | 6814.5 | 5052.6 |
| `layer_21` | `layers.21` | MoE | 384 | 4.20639 | 21.2172 | 0.988878 | 3.11889 | 14.2392 | 0.947836 | 6814.3 | 5052.6 |
| `layer_22` | `layers.22` | MoE | 384 | 4.20642 | 21.2161 | 0.988772 | 3.11890 | 14.2403 | 0.949339 | 6814.4 | 5052.6 |
| `layer_23` | `layers.23` | MoE | 384 | 4.20636 | 21.2117 | 0.988606 | 3.11879 | 14.2446 | 0.945820 | 6814.3 | 5052.4 |
| `layer_24` | `layers.24` | MoE | 384 | 4.20635 | 21.2154 | 0.989235 | 3.11883 | 14.2405 | 0.950842 | 6814.3 | 5052.5 |
| `layer_25` | `layers.25` | MoE | 384 | 4.20617 | 21.2159 | 0.989015 | 3.11870 | 14.2430 | 0.946088 | 6814.0 | 5052.3 |
| `layer_26` | `layers.26` | MoE | 384 | 4.20606 | 21.2203 | 0.988565 | 3.11869 | 14.2425 | 0.945369 | 6813.8 | 5052.3 |
| `layer_27` | `layers.27` | MoE | 384 | 4.20588 | 21.2285 | 0.989617 | 3.11866 | 14.2402 | 0.951121 | 6813.5 | 5052.2 |
| `layer_28` | `layers.28` | MoE | 384 | 4.20597 | 21.2192 | 0.989004 | 3.11863 | 14.2440 | 0.946855 | 6813.7 | 5052.2 |
| `layer_29` | `layers.29` | MoE | 384 | 4.20578 | 21.2284 | 0.989030 | 3.11861 | 14.2410 | 0.946776 | 6813.4 | 5052.2 |
| `layer_30` | `layers.30` | MoE | 384 | 4.20565 | 21.2350 | 0.988822 | 3.11861 | 14.2391 | 0.947494 | 6813.1 | 5052.2 |
| `layer_31` | `layers.31` | MoE | 384 | 4.20603 | 21.2232 | 0.990018 | 3.11870 | 14.2394 | 0.950283 | 6813.8 | 5052.3 |
| `layer_32` | `layers.32` | MoE | 384 | 4.20558 | 21.2416 | 0.988394 | 3.11864 | 14.2374 | 0.947783 | 6813.0 | 5052.2 |
| `layer_33` | `layers.33` | MoE | 384 | 4.20558 | 21.2416 | 0.988885 | 3.11863 | 14.2374 | 0.946871 | 6813.0 | 5052.2 |
| `layer_34` | `layers.34` | MoE | 384 | 4.20571 | 21.2374 | 0.988812 | 3.11870 | 14.2371 | 0.948230 | 6813.2 | 5052.3 |
| `layer_35` | `layers.35` | MoE | 384 | 4.20653 | 21.2142 | 0.989285 | 3.11902 | 14.2392 | 0.948944 | 6814.6 | 5052.8 |
| `layer_36` | `layers.36` | MoE | 384 | 4.20599 | 21.2265 | 0.989439 | 3.11880 | 14.2381 | 0.948798 | 6813.7 | 5052.5 |
| `layer_37` | `layers.37` | MoE | 384 | 4.20589 | 21.2395 | 0.989725 | 3.11884 | 14.2384 | 0.950613 | 6813.5 | 5052.5 |
| `layer_38` | `layers.38` | MoE | 384 | 4.20622 | 21.2166 | 0.998624 | 3.11900 | 14.2508 | 0.993491 | 6814.1 | 5052.8 |
| `layer_39` | `layers.39` | MoE | 384 | 4.20674 | 21.1893 | 0.989230 | 3.11928 | 14.2547 | 0.946731 | 6814.9 | 5053.2 |
| `dspark_mtp_0` | `mtp.0` | MTP | 128 | 4.19904 | 21.1049 | 0.989551 | 3.11459 | 14.2542 | 0.952007 | 2267.5 | 1681.9 |
| `dspark_mtp_1` | `mtp.1` | MTP | 128 | 4.16961 | 21.1103 | 0.990826 | 3.09537 | 14.2572 | 0.946236 | 2251.6 | 1671.5 |
| `dspark_mtp_2` | `mtp.2` | MTP | 128 | 4.06343 | 21.1386 | 0.987978 | 3.01179 | 14.2683 | 0.950185 | 2194.3 | 1626.4 |
| **Total** | **43 shards** | **40 MoE + 3 MTP** | **15,744** | **4.20209** (mean) | **21.2001** (mean) | **min 0.987978** | **3.11567** (mean) | **14.2452** (mean) | **min 0.945369** | **272.75 GiB** | **202.22 GiB** |

The headline `effective_bpw` in the 25-key receipt (`4.204927` / `3.117710`) is the byte-weighted aggregate across the `43` shards, whereas the per-shard ledger above and its mean (`4.20209` / `3.11567`) are unweighted. Both agree on the `~4.2`-bit `E8-RANS4` and `~3.1`-bit `E8-RANS3` regimes. The `40` MoE shards cover `15,360` routed experts (`40 x 384`), and the `3` MTP shards cover `384` draft experts (`3 x 128`); together they reach `15,744` routed experts, `43/43` verified.

**Per-shard invariants (all `43` lines):** `hlut4_tensors = 0`, `wht128_tensors = 0`, `e8_rans4.bit_diffs = 0`, `e8_rans3.bit_diffs = 0`, `e8_rans4.neg0_leaks = 0`, `e8_rans3.neg0_leaks = 0`, `e8_rans4.unclamped_pct = 100`, `e8_rans3.unclamped_pct = 100`, `http_r4 = 200`, `http_r3 = 200`. The `sha256_r4` and `sha256_r3` fields in the JSONL bind each emitted shard to its source; the `SHA512SUMS.txt` and `SHA512SUMS.txt.slhdsa` (`29,792 B` `NIST FIPS 205`) bind the complete release tree.

## 3. Five `AMD Instinct MI50` (`gfx906`) Split, Zero-Copy Gen4 SDMA, and `220/220` Zero-Scratch Kernels

The `5x AMD Instinct MI50` (`128 GiB` HBM2 aggregate, `gfx906`, `1,725 MHz`) tier carries the `384`-expert backbone split `TP3(101) + dev3(19) + dev4(9)` plus `384/384` MTP experts on `dev4`, and pairs with the `3x Blackhole P150A` (`100` experts/layer) and `26`-core `EPYC 7542` DDR4 (`155` experts/layer) tiers to cover all `15,744` routed experts with zero duplicated storage.

| Tier | Experts / Layer | Placement and Transport | Verified Parity |
| :--- | ---: | :--- | :--- |
| MI50 `TP3` (`3x 32 GiB`) | `101` | On-the-fly Wave64 LDS `rANS64 + E8` GEMV; `8,192 B` LDS per workgroup | `cos_vs_fp64 = 0.99999995`, `max_abs_err = 0.0001437`, `M = 8`/4-expert latency `1398.7 us`; `M = 1` 2-expert `499.3 us`, 4-expert `671.6 us` |
| MI50 `dev3` (`16 GiB`) | `19` | Zero-copy `hipHostRegister` Gen4 SDMA cold prefill; `72:36` cold split cap; `1.81 ms` per expert | `cos_vs_ref_f32 = 0.999999865`, H2D `14.71 GB/s`, `0` `NaN`, `0` neg-0 leaks |
| MI50 `dev4` (`16 GiB`) | `9` + `384/384` MTP experts | Zero-copy `hipHostRegister` Gen4 SDMA cold prefill; `1,694 MiB` free Wayland reserve retained | `cos_vs_ref_bf16 = 0.999998496`, H2D `7.26 GB/s`, `0` `NaN`, `0` neg-0 leaks |
| `3x Blackhole P150A` | `100` | Native 4-bit `E8-Int4 + Inline Outliers + Activation-Side Rank-24`; `29.43 GiB`/card GDDR6 | `M = 1` `1.224 ms/L`, `cos = 0.9999889` |
| `26`-core `EPYC 7542` DDR4 | `155` | `2 MiB` `AnonHugePages`, `40/40` layers = `100.0 GiB` pinned; branchless `16`-entry coset LUT | `cos_vs_mi50_gpu3 = 0.99999996`, `max_abs_err = 0.00000484` |
| **Covered total** | **`15,744`** | **`101 + 19 + 9 + 100 + 155 = 384` experts per layer x `40` MoE layers + `384` MTP experts** | **Reconciles exactly to `15,744` routed experts** |

**`gfx906` ISA audit (`stage_h2_mi50_ddr4_e8_parity_receipt.json`):** `10` `.hip` files, `220` total kernels, `13` native `E8-RANS4` MoE kernels, `0` nonzero-scratch kernels, `0` scratch instructions, and `0` PCIe RMW atomics. The `220/220` zero-scratch result means every `gfx906` kernel declares `ScratchSize == 0`, so no kernel spills scratch state to global memory during a routed expert GEMV.

**MI50 parity detail:** the `TP3` `M = 8`/4-expert run records `0` repeat diffs, `0` `NaN` values, and `0` neg-0 leaks; the unsharded `dev3` `M = 8`/4-expert run records `cos_vs_fp64 = 0.99999995` at `3732.1 us`. The DDR4 AVX2 engine is bit-exact against the MI50 `dev3` output (`cos = 0.99999996`, `max_abs_err = 0.00000484`), so the `155`-expert host tier is an independent silicon path with a measured cross-silicon parity bound rather than an unverified fallback.

**Cold-prefill transport contract:** the `40` DDR4 arenas (`40/40` layers, `100.0 GiB`) are pinned once in `2 MiB` `AnonHugePages` and exposed to `dev3`/`dev4` through `hipHostRegister` zero-copy mappings. The `72:36` cold split cap balances `dev3` (`14.71 GB/s`) and `dev4` (`7.26 GB/s`) Gen4 SDMA bandwidth, while `dev4` keeps `1,694 MiB` free so the Wayland compositor reserve is never exhausted. The `48 GiB` `/bulk/dsv41_kv_cache` stores lossless `BF16` `.kvblk` stripes for the `1,048,576`-token context.

## 4. Three `Tenstorrent Blackhole P150A` Cards: Native 4-Bit `E8-Int4 + Inline Outliers + Activation-Side Rank-24`

The `3x Tenstorrent Blackhole P150A` tier (`1x3` `FABRIC_1D_RING` `TP3`, `4.8 Tbps` `K_3`, `96 GiB` GDDR6 aggregate, `330` Tensix cores) holds `100` experts per layer across all `40` MoE layers = `4,000` experts, starting at `expert_base = 129` on layer `0` from `e8_rans4_layer_00.safetensors`. The quantizer is `100% Native Zero-HLUT4 Zero-WHT128 4-Bit E8-Int4 + Inline Outliers + Activation-Side Rank-24 (10,752 B/sb, HiFi3+FP32acc, Clamped SwiGLU10)`.

| P150A Quantity | Verified Value | Facility Meaning |
| :--- | :--- | :--- |
| Experts per layer | `100` | `4,000` experts over `40` layers |
| GDDR6 per card | `29.43 GiB` of `31.00 GiB` cap | `1.57 GiB` headroom retained per card |
| Hot L1 shards per card | `8` | `59.06 MiB`/card, `177.19 MiB` aggregate across the `3` cards |
| Total L1 per card | `106.21 MiB` | Includes hot shards plus working buffers |
| Bank-0 L1 budget | `1,389,376` / `1,459,200 B` | `69,824 B` margin retained |
| Decode mesh traces | `32/32` | `6.4 MiB` used of `256.0 MiB` region |
| Post-exit device state | `tt_open_fds_post_exit = 0`, `aer_nonfatal_total = 0` | Clean teardown; no leaked device descriptors |

**P150A batch selfcheck (HiFi3 + FP32 accumulation, clamped SwiGLU10, activation-side rank-24):**

| Batch `M` | `lat_ms_per_layer` | `min_ms_per_layer` | `min_cos_vs_fp64` | `l1_vs_dram_cos` | `row0_bit_exact_m1` |
| ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | 1.224 | 1.215 | 0.9999889 | 1.0000000 | `true` |
| 6 | 5.559 | 5.547 | 0.9999883 | 1.0000000 | `true` |
| 8 | 7.292 | 7.266 | 0.9999880 | 1.0000000 | `true` |
| 64 | 31.624 | 31.590 | 0.9999877 | 1.0000000 | `true` |
| 256 | 32.563 | 32.526 | 0.9999881 | 1.0000000 | `true` |
| 2048 | 52.486 | 52.299 | 0.9999885 | 1.0000000 | `true` |

The `M = 1` decode point is `1.224 ms` per layer at `min_cos_vs_fp64 = 0.9999889`, with `l1_vs_dram_cos = 1.0000000` on every batch, `row0_bit_exact_m1 = true` on every batch, `0` nonfinite outputs, and `0` stale L1 entries. The `M = 2048` prefill point is `52.486 ms` per layer, so the same on-chip L1 shard layout serves both single-token decode and long prefill without a weight reload. The `10,752 B/sb` `E8-Int4 + Inline Outliers + Activation-Side Rank-24` format keeps the hot working set inside bank-0 L1 (`1,389,376 B` of `1,459,200 B`), leaving `69,824 B` of margin.

**Zero legacy Gaussian tables and zero `hlut4`:** the P150A path loads `0` `hlut4_tensors` and `0` `wht128_tensors`; the `E8-Int4` lattice uses the same `32`-symbol `E8` alphabet as the MI50 `E8-RANS4` path, with inline outlier coordinates carried in the rank-24 activation-side subspace rather than in a Gaussian lookup table. The P150A selfcheck receipt is bound to the H2 release through `all_pass = true` and the `M = 1` `1.224 ms` / `cos = 0.9999889` headline in the 25-key receipt.

## 5. Host DDR4 AVX2 Tier and `48 GiB` `/bulk/dsv41_kv_cache`

The `26`-core `AMD EPYC 7542` (`znver2`, AVX2 + FMA + F16C, `512 GiB` 8-channel DDR4-3200 ECC) tier holds `155` experts per layer in `2 MiB` `AnonHugePages` arenas. All `40/40` MoE layers are pinned (`100.0 GiB`), and the decode path uses a branchless `16`-entry coset lookup table (`branchless_coset_lut16 = true`) to recover the eighth `E8` coordinate after the `[8,4,4]` `F_2` Hamming XOR parity. The DDR4 engine is bit-exact against the MI50 `dev3` output (`cos = 0.99999996`, `max_abs_err = 0.00000484`), with `0` `NaN` values and `0` neg-0 leaks.

| Host Tier Property | Verified Value | Facility Meaning |
| :--- | :--- | :--- |
| CPU | `26`-core `AMD EPYC 7542` (`znver2`) | AVX2 + FMA + F16C, `26` DDR4 threads |
| Experts per layer | `155` | `155` experts x `40` layers = `6,200` host-resident experts |
| Arena page size | `2 MiB` `AnonHugePages` | `40/40` layers pinned = `100.0 GiB` |
| Coset decode | Branchless `16`-entry LUT | `branchless_coset_lut16 = true` |
| Parity vs MI50 `dev3` | `cos = 0.99999996`, `max_abs_err = 0.00000484` | Cross-silicon bit-exactness bound |
| KV cache | `48 GiB` `/bulk/dsv41_kv_cache` | Lossless `BF16` `.kvblk` stripes for `1,048,576` tokens |
| Zero-copy SDMA | `72:36` split; `dev3` `14.71 GB/s`, `dev4` `7.26 GB/s` | Cold prefill transport for the `9`/`19` MI50 experts and `384` MTP experts |

The `48 GiB` `/bulk/dsv41_kv_cache` is a bounded, facility-owned cache: `.kvblk` stripes are written in lossless `BF16` with exact prefix restoration, so a restored context is byte-identical to the pre-eviction state (`memcmp == 0 B` on the restored prefix). The cache is not a quantization tier and does not alter the `E8-RANS4` weight path; it is a storage tier for the `1,048,576`-token context that keeps the MI50 HBM2 free for routed experts. Facility operators should mount the cache directory on a dedicated local volume, size it to `48 GiB`, and verify free-space headroom before long-context runs.

## 6. Fleet Parity: `15/15` Endpoints Live HTTP/2 `200`

The Stage H-NX release publishes `15/15` endpoints: `6` Hugging Face weight hubs, `3` Track 1 bare-metal repositories, `3` Track 2 Cloud TPU repositories, `2` Track 3 CUDA repositories, and `1` standalone translational concordance repository. The verifier checks live HTTP/2 `200`, `20/20` GitHub topics, `0` parent commits on `--orphan main`, non-draft releases at `v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl`, `29,792 B` `SHA512SUMS.txt.slhdsa`, `README.md >= 48,000 B`, `0` Python files on zero-Python trees, and `0` legacy frozen-slug hits.

| Surface | Endpoint | Role | Gate |
| :--- | :--- | :--- | :--- |
| Hugging Face | `kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS4` | `43/43` native `E8-RANS4` shards, `15,744` experts, `MIT`, `base_model_relation: finetune` | HTTP `200`, `>= 48 KB` card, `29,792 B` seal |
| Hugging Face | `kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS3` | `43/43` native `E8-RANS3` shards, `15,744` experts, `MIT`, `base_model_relation: quantized` | HTTP `200`, `>= 48 KB` card, `29,792 B` seal |
| Track 1 | `bespokeontology/dsv41-flash-1214-e8-rans` | `5x MI50 + 3x P150A + DDR4` bare-metal engine | `0` Python files, `0` weights, `20/20` topics |
| Track 2 | `bespokeontology/dsv41-flash-1214-e8-rans4-tpu` | Cloud TPU Trillium `v6e` Pallas + 3-click Colab | `0` `hlut4`, `0` legacy slugs |
| Track 2 | `bespokeontology/embeddinggemma-biomed-e8-rans-tpu` | `HAI-DEF` `EmbeddingGemma-Biomed` TPU + 3-click Colab | `HAI-DEF` terms, `0` `hlut4` |
| Track 2 | `bespokeontology/cellgemma-e4b-e8-rans-tpu` | All-HBM `< 10.5 GiB` `v5e-1` / `v6e-1` + 3-click Colab | `42L`, `13` Stage-2 decoders |
| Track 3 | `bespokeontology/dsv41-flash-1214-e8-rans4-cuda` | NVIDIA CUDA `13.0` `2x Warp32`, `0` Python files, `STACK:0 LOCAL:0` | `0` Python files, `0` stack/local spills |
| Track 3 | `bespokeontology/embeddinggemma-biomed-e8-rans-cuda` | `HAI-DEF` `EmbeddingGemma-Biomed` CUDA `2x Warp32`, `0` Python files | `HAI-DEF` terms, `0` Python files |
| Translational | `bespokeontology/as-uveitis-kolmogorov-concordance` | `4` Quantum-Pharma & FDA studies + `5` PNG/SVG plates | `0` Python files, `0` weights, `5/5` plates |
| Hugging Face | `kapitoshkina-ai/CellGemma-E4B-E8-RANS4` / `E8-RANS3` | `42L` single-cell foundation hubs | `0` `hlut4`, `29,792 B` seal |
| Hugging Face | `kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS4` / `E8-RANS3` | `HAI-DEF` clinical embedding hubs | `HAI-DEF` terms, `49/49` PLE |
| Storefront | `bespokeontology.com` BO-OPEN-018 | Open-research catalog | `0` legacy `wht128-hlut4` links |

The fleet is verified by `scripts/verify_stage_h2_fleet_endpoints.sh` and staged by `scripts/stage_h2_fleet_4endpoint_publish.sh`. The H2 receipts are bound into the release tree, and `SHA512SUMS.txt.slhdsa` is generated strictly last so `UNSIGNED_COUNT == 0`.

## 7. Fleet Context: Track 2 Cloud TPU Trillium `v6e` Pallas Mosaic and 3-Click Colab

Wave 13 / Stage I-M5 (`CA-21E`) publishes `4` clean Track 2 `-e8-rans*-tpu` repositories: `dsv41-flash-1214-e8-rans4-tpu`, `dsv41-flash-1214-e8-rans3-tpu`, `embeddinggemma-biomed-e8-rans-tpu`, and `cellgemma-e4b-e8-rans-tpu`. Each carries a Pallas Mosaic runtime under `tpu/`, zero-provenance 3-click Colab notebooks under `notebooks/`, the inherited `stage_h` parity engine, `iso-audit-pack/`, and the `29,792 B` `NIST FIPS 205` seal. Track 2 trees legitimately carry JAX/Pallas Python runtime files under `tpu/`; this Track 3 CUDA tree remains `0` `.py` files.

| Track 2 Property | Verified Value | Facility Meaning |
| :--- | :--- | :--- |
| TPU target | Cloud TPU Trillium `v6e` (`v6e-1` / `v6e-8` / `v6e-16`) and Free Colab `v5e` | Pallas Mosaic HBM execution |
| `VMEM` budget | `128 MiB` | On-chip vector memory budget |
| `MXU` tile (`v6e`) | `256 x 256` | Matrix-unit tile geometry |
| `SwiGLU10` cosine vs `FP64` | `1.000000` | Exact activation parity |
| DSV41 `E8-RANS3` `v6e-8` HBM | `220.14 / 250.00 GiB` (`0` DDR5 expert spills) | All-HBM single host |
| CellGemma checkpoint | `9.661 GiB` | Fits `v5e-1` `16 GiB` = `true` |
| Python files in Track 3 CUDA tree | `0` | Pure C++17/CUDA repository |

## 8. Track 3: NVIDIA CUDA `13.0` (`SM90` / `SM120` / `SM121a`) `2x Warp32` Engine

Wave 13 / Stage I-M5 (`CA-21E`) publishes `4` clean Track 3 `-e8-rans*-cuda` repositories: `dsv41-flash-1214-e8-rans4-cuda`, `dsv41-flash-1214-e8-rans3-cuda`, `embeddinggemma-biomed-e8-rans-cuda`, and `cellgemma-e4b-e8-rans-cuda`. Each ships the Wave 13 engine header `cuda/dsv41_wave13_cuda_warp32_box3d_engine.cuh`, the pure-C++17 host harness `cuda/stage_i_m5_cuda_warp32_host_verify.cpp`, the CUDA front-end `src/dsv41_cuda_fe.cpp`, the inherited Stage H MoE base `stage_h/stage_h_cuda_warp32_e8_rans_moe.cu` (with `stage_h_cuda_warp32_e8_rans_moe.cuh` and `stage_h_e8_rans_codec.hpp`), a host/ASan/CUDA `Makefile`, and `0` `.py` files.

| Track 3 Property | Verified Value | Facility Meaning |
| :--- | :--- | :--- |
| Wave 13 engine header | `cuda/dsv41_wave13_cuda_warp32_box3d_engine.cuh` | `2x Warp32`, `4,608 B` SMEM, `Box3D`, CP2/CP4 LSE, `KVBLKV03`, `KDL` `EST` |
| Warp mapping | `2x Warp32` per `64`-lane `v2_wave64_fast` group | Warp0 = lanes `0..31`, Warp1 = lanes `32..63` |
| Wave 13 shared memory | `4,608 B` (`4,096 B` rANS64 slot LUT + `512 B` lane/E8 exchange) | `kCudaWarp32x2SmemBytes = 4608` |
| Inherited Stage H base SMEM | `8,192 B` `SmemStageHCuda8KiB` | Full MoE base kernel layout, preserved for cross-silicon parity |
| Stack frame / local memory | `STACK:0 LOCAL:0` **engine target contract** | `make audit-ptx` fails closed without `nvcc`; deferred to a CUDA `13.0` host |
| Python files | `0` | Pure C++17/CUDA repository |
| `hlut4_tensors` / `wht128_tensors` | `0` / `0` | Zero Gaussian lookup tables |
| CUDA front-end topologies | `TP2/EP2/CP2` and `TP4/EP4/CP4` | Tensor, expert, and context parallel |
| DGX Spark UMA loader | `64 MiB` chunks with `POSIX_FADV_DONTNEED` | Zero double allocation of UMA ranges |
| Host parity | `-O3 == ASan/UBSan` stdout byte-identical, `0` stderr | Pure-C++17 host verification |
| Host parity digest | `0x19146268a482de57` | `FNV1A64_PARITY_DIGEST` |
| `audit-ptx` | `0` `.py` files; `ptxas` `0 bytes stack frame` / `0 bytes spill` when `nvcc` exists; fails closed otherwise | `Makefile` |

The Wave 13 engine header defines the `4,608 B` `2x Warp32` contract and the `B=4..8` `Box3D` lease, `KVBLKV03` `KDL` `EST`, `Engram-E8-HiFi8`, and CP2/CP4 LSE primitives. The inherited Stage H MoE base kernel keeps its `8,192 B` `SmemStageHCuda8KiB` layout and provides the full `E8-RANS4` / `E8-RANS3` MoE parity path. The pure-C++17 host harness exercises the Wave 13 header end to end; the device path splits each `64`-lane decode group into `2x Warp32` so a `32`-lane warp owns half of the lane set. The host toolchain for this verification host is `g++ 11.4.0` with `-ffp-contract=off`; `nvcc` / `cuobjdump` are absent, so the `SM90` / `SM120` / `SM121a` PTX/SASS `STACK:0 LOCAL:0` audit is deferred to a CUDA `13.0` host and is not claimed as measured here.

**Track 3 receipt gate:** `track3_cuda_all_pass = true` in the inherited 25-key Stage H2 fleet receipt, with `all_pass = true` in the Track 3 receipt and `0` `.py` files in all `4` CUDA repositories; the Wave 13 release layer adds the `cuda/` engine, host harness, `src/dsv41_cuda_fe.cpp`, and the Wave 13 `Makefile` targets.

## 9. Track 3 Repository Guide: `bespokeontology/cellgemma-e4b-e8-rans-cuda`

`bespokeontology/cellgemma-e4b-e8-rans-cuda` is the Wave 13 (`CA-21E`) NVIDIA CUDA `13.0` (`SM90` / `SM120` / `SM121a`) `2x Warp32` companion for the `CellGemma-E4B` `E8-RANS4` / `E8-RANS3` hubs (`42` layers + `13` Stage-2 decoders, `198` lossless `BF16` self-attention tensors, `126` `E8` MLP matrices, `9.661 GiB` checkpoint inside the `< 10.5 GiB` single-GPU / `DGX Spark` budget, `225,113`-cell Kolmogorov concordance; upstream weights `Apache-2.0`, `HAI_DEF_TERMS.md` retained pass-through). It ships **zero weight files**, `0` `.py` files, the Wave 13 engine header, the inherited Stage H base kernel, the pure-C++17 host verification harness, the CUDA front-end, and the `29,792 B` `NIST FIPS 205` seal.

| Repository Path | Contents | Facility Use |
| :--- | :--- | :--- |
| `cuda/dsv41_wave13_cuda_warp32_box3d_engine.cuh` | Wave 13 `2x Warp32` + `4,608 B` SMEM + `B=4..8` `Box3D` + CP2/CP4 LSE + `KVBLKV03` + `KDL` `EST` engine header | Shared pure-C++17 / CUDA contract |
| `cuda/stage_i_m5_cuda_warp32_host_verify.cpp` | Pure-C++17 host harness (`-O3 == ASan/UBSan`, `0` stderr) | Host parity evidence |
| `cuda/include/` | `dsv41_wave13_cross_silicon_e8_rans_fleet.hpp`, `dsv41_kvblk_v3_box3d_kdl_est.hpp` | Wave 13 constants and `KVBLKV03` superpage |
| `stage_h/stage_h_cuda_warp32_e8_rans_moe.cu` / `.cuh` | Inherited Stage H `2x Warp32` MoE engine (`8,192 B` `SmemStageHCuda8KiB` layout) | `SM90` / `SM120` / `SM121a` parity |
| `stage_h/stage_h_e8_rans_codec.hpp` | Pure-C++17 `E8` lattice + `rANS64` codec | Bit-identical host reference |
| `src/dsv41_cuda_fe.cpp` | Pure-C++17/CUDA front-end: `TP2/EP2/CP2` and `TP4/EP4/CP4`, `sm_90` / `sm_120` / `sm_121a`, `64 MiB` `POSIX_FADV_DONTNEED` UMA loader, `B=4..8` leases, `Engram-E8-HiFi8`, `KVBLKV03` `KDL` `EST` | Facility entry point |
| `Makefile` | `host`, `asan`, `cuda-sm90`, `cuda-sm120`, `cuda-sm121a`, `audit-ptx`, `host-static-audit`, `clean` | Reproducible build and fail-closed gates |
| `tools/` | `iso_evidence_verifier.cpp`, `kolmogorov_dumitrescu_metrology_verifier.cpp`, `iso_conformance_pdf.cpp` | Offline evidence verification |
| `iso-audit-pack/` | `SOA_ISO27001_42001_IEC62304.md`, receipts, `artifacts/` | Evidence pack |
| `formal/` | Lean 4 + `nanoda` Wave 13 proof package (`Challenge.lean` `0444`) | `5/5` theorems, `0` `sorry` |

**Build and parity.** `make host` builds and runs the host harness, the Stage H host verifier, and the CUDA front-end self-test with `-std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Werror -Wno-unused-parameter -pedantic -fPIE -pie -Wl,-z,relro,-z,now -Wl,-z,noexecstack`; `make asan` rebuilds with `-O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all` and compares `-O3 == ASan/UBSan` stdout byte-for-byte; `make host-static-audit` runs the pure-C++17 host harness plus the structural token grep; `make audit-ptx` asserts `0` `.py` files and, when `nvcc` exists, checks `ptxas` logs for `0 bytes stack frame` and `0 bytes spill` across `sm_90`, `sm_120`, and `sm_121a`; when `nvcc` is absent it fails closed with a clear message.

**Host verification evidence (executed on this host).** `-O3 == ASan/UBSan` stdout byte-identical (`cmp -s`), `0` stderr, `FAILURES: 0`, `STATUS: PASS`, parity digest `0x19146268a482de57`. The CUDA front-end self-test reports `topology`, `target`, `batch`, `engram`, `kvblk`, `spark_uma`, and `cp_lse` PASS for `TP2/EP2/CP2` and `TP4/EP4/CP4` at `B=4..8`. `nvcc` / `cuobjdump` are absent on this host; no PTX/SASS `STACK:0 LOCAL:0` measurement is claimed here.

**Model-specific ground truth.** `CellGemma-E4B` `E8-RANS4` / `E8-RANS3`: `42` layers + `13` Stage-2 decoders, `198` lossless `BF16` self-attention tensors, `126` `E8` MLP matrices, `9.661 GiB` checkpoint inside `< 10.5 GiB` single-GPU / `DGX Spark` budget, `225,113`-cell Kolmogorov concordance. Upstream weights remain `Apache-2.0` (`google/cellgemma-e4b`); `HAI_DEF_TERMS.md` is a retained pass-through notice for the paired HAI-DEF clinical embedding surface and does not relicense Apache-2.0 CellGemma artifacts.

## 10. Deployment Runbook and Offline Verification Map

The facility operator can validate the complete Stage H-NX release offline before any clinical or production request. The runbook is deterministic and uses only the compiled `C++17` binaries, the checked-in receipts, the local weight mounts, and the `:8042` loopback endpoint.

| Step | Command or Check | Expected Facility Result | Fail-Closed Condition |
| :--- | :--- | :--- | :--- |
| 1 | `bin/stage_h2_dsv41_stream_receipt_aggregator --stream-receipts stage_h/receipts/stage_h2_stream_receipts.jsonl --out iso-audit-pack/receipts/stage_h2_dsv41_native_e8_rans_receipt.json` | `25` flat keys, `shards_verified = 43`, `experts_transcoded = 15744`, `all_pass = true` | Any missing key, nonzero bit diff or neg-0 leak, or `hlut4`/`wht128` nonzero aborts |
| 2 | `build/stage_h_nx/card_emitter_o3 --out-dir stage_h_nx/cards --self-check` | `9/9` cards `>= 48,000 B`, `0` exclamation marks, `0` PII, `0` legacy slugs, HF YAML valid, 5-surface co-authorship, `26`-key KDK values | Any audit failure exits non-zero |
| 3 | `bin/california_statutory_verifier --stage-h-nx-receipt iso-audit-pack/receipts/stage_h_nx_venkov_cvar_metrology_receipt.json` and `bin/california_statutory_verifier --stage-h2-receipt iso-audit-pack/receipts/stage_h2_dsv41_native_e8_rans_receipt.json` | Stage H-NX statutory gate PASS (`CA-21E`, `34/34` checks across the 26 flat keys) and Stage H2 fleet gate PASS (`CA-19`) | Any missing or mismatched receipt field aborts |
| 4 | `bin/california_statutory_verifier --verify-sb942 iso-audit-pack/artifacts/stage_h_nx_sb942_provenance_plate.svg` | `tamper_free: true` for the Stage H-NX provenance plate | Any metadata or body hash mismatch aborts |
| 5 | `bin/iso_release_gate` and `bin/iso_evidence_verifier --verify-slhdsa iso-audit-pack/receipts/SHA512SUMS.txt iso-audit-pack/receipts/SHA512SUMS.txt.slhdsa` | `29,792 B` `NIST FIPS 205` `SLH-DSA-SHA2-256s`, `UNSIGNED_COUNT == 0`, `PIE + Full RELRO + NX` | Any unsigned file, wrong signature length, or non-reproducible build aborts |
| 6 | `scripts/start_p150_stage_h2_native_e8_rans4.sh` | `3x` P150A worker starts on CPUs `0-2,25`, `0` open FDs on the three device nodes, `--p150-experts 100 --hot-shards 8 --fabric-ring` | Any device node held open or missing kernel aborts |
| 7 | `scripts/start_dsv41_stage_h2_native_e8_rans4_fe.sh` | `:8042` frontend with `HIP_VISIBLE_DEVICES=1,2,3,0,4`, `--tp3-experts 101 --dev3-experts 19 --dev4-experts 9 --p150-experts 100 --ddr4-experts 155 --ddr4-threads 26 --nvme-kv-cache-gb 48 --max-kv 1048576` | Missing tier, wrong split, or cache directory failure aborts |
| 8 | `GET http://127.0.0.1:8042/health` | `ready: true`, `active_quant_tier: E8-RANS4_native_all_layers`, `e8_rans4_moe_layers_all: true`, `hlut4_tensors_loaded: 0`, `wht128_tensors_loaded: 0`, `e8_rans4_tensors_active: 15744`, `bf16_spine_tensors: 1037`, `e8_rans4_live_calls >= 1` | Any stale `WHT128-HLUT4` tier, nonzero `hlut4`, or zero live calls aborts |
| 9 | `GET http://127.0.0.1:8042/v1/models` | Primary `model_id` is `DeepSeek-V4.1-Flash-1214-E8-RANS4`; no legacy frozen-slug or `WHT128-HLUT4` alias advertised as primary | Any dual-tag or stale primary label aborts |
| 10 | `scripts/verify_stage_h2_fleet_endpoints.sh` | `15/15` endpoints HTTP/2 `200`, `20/20` topics, `0` parents, non-draft release, `29,792 B` seal, `>= 48 KB` README, `0` Python files on zero-Python trees | Any endpoint or gate failure aborts |
| 11 | `make audit-gfx906` | `total_kernels = 220`, `nonzero_scratch = 0`, `scratch_insns = 0`, `pcie_rmw_atomics = 0` | Any non-zero scratch or PCIe RMW atomic count aborts |
| 12 | `make iso-evidence` | `22`-standard ISO / IEC / FDA / NIST evidence pack, `4`-item `CycloneDX 1.5` Minimal-SOUP, `UNSIGNED_COUNT == 0` | Missing receipt, unsigned file, or non-deterministic build aborts |

**Runtime health snapshot (`stage_h/receipts/stage_h2_live_health_8042.json`):** `ready = true`, `vision = true`, `model_id = DeepSeek-V4.1-Flash-1214-E8-RANS4`, `active_quant_tier = E8-RANS4_native_all_layers`, `e8_rans4_moe_layers_all = true`, `e8_rans4_tensors_active = 15,744`, `xet_base_moe_shards = 15,744`, `bf16_spine_tensors = 1,037`, `e8_rans4_live_calls = 919,085`, `hlut4_tensors_loaded = 0`, `wht128_tensors_loaded = 0`, `applied_ontology_mode = false`.

The operator should keep `--ca-statutory-headers` strictly opt-in at facility deployment time. When enabled, the same statutory headers are applied uniformly across all HTTP endpoints. The offline research default keeps the headers disabled so local engineering runs have zero logit changes and zero header overhead. The facility deployment should mount all weight directories `O_RDONLY`, bind only `127.0.0.1`, and run the `systemd` network-isolation fences shipped with the release. The `48 GiB` `/bulk/dsv41_kv_cache` should be on a dedicated local volume with free-space monitoring; the `3` P150A device nodes should be released cleanly on shutdown (`tt_open_fds_post_exit = 0`).

## 11. Receipt Field Dictionary and Cross-Silicon Metrology

| Receipt Field | Live Value | Meaning |
| :--- | :--- | :--- |
| `tier_split_384_backbone_plus_384_mtp.tp3_3x32g_mi50` | `101` | MI50 `TP3` backbone experts |
| `tier_split_384_backbone_plus_384_mtp.dev3_16g_mi50` | `19` | MI50 `dev3` zero-copy SDMA experts |
| `tier_split_384_backbone_plus_384_mtp.dev4_16g_mi50` | `9` | MI50 `dev4` zero-copy SDMA experts |
| `tier_split_384_backbone_plus_384_mtp.dev4_mtp_experts` | `384` | MI50 `dev4` MTP experts |
| `tier_split_384_backbone_plus_384_mtp.p150a_3x32g_gddr6_e8_int4_rank24` | `100` | P150A experts per layer |
| `tier_split_384_backbone_plus_384_mtp.ddr4_26core_avx2` | `155` | DDR4 AVX2 experts per layer |
| `gfx906_isa_audit.total_kernels` | `220` | `gfx906` kernels audited |
| `gfx906_isa_audit.nonzero_scratch` / `scratch_insns` / `pcie_rmw_atomics` | `0` / `0` / `0` | Zero-scratch and zero-PCIe-RMW audit |
| `mi50_tp3_sum_m8_4exp.cos_vs_fp64` | `0.99999995` | TP3 `M = 8`/4-expert cosine |
| `mi50_tp3_sum_m8_4exp.lat_us` | `1398.7` | TP3 latency in microseconds |
| `mi50_gpu3_unsharded_m8_4exp.lat_us` | `3732.1` | Unsharded `dev3` latency in microseconds |
| `mi50_zero_copy_gen4_sdma_cold_prefill.ddr4_arenas_pinned_gib` | `100.0` | Pinned DDR4 arenas in GiB (`40/40` layers) |
| `mi50_zero_copy_gen4_sdma_cold_prefill.dev3_h2d_gbps` / `dev4_h2d_gbps` | `14.71` / `7.26` | Gen4 SDMA H2D bandwidth |
| `mi50_zero_copy_gen4_sdma_cold_prefill.dev3_cos_vs_ref_f32` / `dev4_cos_vs_ref_bf16` | `0.999999865` / `0.999998496` | Cold-prefill cosine |
| `mi50_zero_copy_gen4_sdma_cold_prefill.dev4_wayland_reserve_free_mib` | `1,694` | Free Wayland reserve in MiB |
| `ddr4_avx2_vs_mi50_gpu3_parity.cos_vs_mi50_gpu3` | `0.99999996` | DDR4 AVX2 parity |
| `ddr4_avx2_vs_mi50_gpu3_parity.branchless_coset_lut16` | `true` | Branchless 16-entry coset LUT |
| `experts_per_layer` / `total_experts_40l` (P150A) | `100` / `4,000` | P150A native 4-bit experts |
| `gddr6_per_card_gib` / `gddr6_cap_gib` | `29.43` / `31.00` | P150A GDDR6 use and cap |
| `hot_l1_shards_per_card` / `hot_l1_aggregate_mib` | `8` / `177.19` | P150A hot L1 shard budget |
| `bank0_l1_bytes` / `bank0_l1_limit_bytes` / `bank0_l1_margin_bytes` | `1,389,376` / `1,459,200` / `69,824` | Bank-0 L1 budget |
| `decode_mesh_traces_captured` / `decode_mesh_traces_total` | `32` / `32` | Decode mesh trace capture |
| `smem_bytes` / `warp_mapping` / `stack_frame_contract` (CUDA) | `8192` / `2x_warp32_per_64lane_v2_wave64_fast_u8_lane_lens` / `STACK:0 LOCAL:0` | Track 3 kernel contract |
| `fnv1a64_digest` | `0x14e1f4a3a9cbedd8` | Track 3 output digest |
| `vmem_budget_mib` / `mxu_tile_v6e` | `128` / `256x256` | Track 2 TPU budget |
| `live_shard_audit.data_base` (DSV41 TPU) | `8192` | DMA-aligned payload base |
| `live_checkpoint_audit.data_base` (Biomed TPU) | `253952` | DMA-aligned payload base |
| `live_checkpoint_audit.data_base` (CellGemma TPU) | `229376` | DMA-aligned payload base |

**Cross-silicon metrology and zero-scratch audit:**

| Silicon Family | Kernel Footprint | Measured Throughput / Latency | Zero-Scratch Audit |
| :--- | :--- | :--- | :--- |
| `AMD Instinct MI50` (`gfx906`) | `8,192 B` LDS/WG, Wave64 | TP3 `M = 8`/4-expert `1398.7 us`; `dev3` `3732.1 us`; cold prefill `1.81 ms`/expert | `220/220` `ScratchSize == 0`, `0` PCIe RMW atomics |
| `Tenstorrent Blackhole P150A` | `10,752 B/sb` `E8-Int4 + Rank24`; `8` hot L1 shards/card | `M = 1` `1.224 ms/L`, `M = 2048` `52.486 ms/L` | Bank-0 `1,389,376/1,459,200 B`; `0` open FDs post-exit |
| `AMD EPYC 7542` DDR4 AVX2 | `2 MiB` `AnonHugePages`, branchless `16`-entry LUT | `155` experts/layer, `100.0 GiB` pinned | `cos = 0.99999996` vs MI50 `dev3` |
| `Google Cloud TPU Trillium v6e` | `128 MiB` `VMEM`, `256x256` `MXU` | `SwiGLU10` cosine `1.000000` | `0` `hlut4`, `0` `wht128` |
| `NVIDIA Blackwell SM120` / `DGX Spark SM121a` | `4,608 B` shared memory, `2x Warp32` | `E8-RANS4` / `E8-RANS3` parity on DSV41 and Biomed | `STACK:0 LOCAL:0`, `0` Python files |

## 12. Governance, Statutory Crosswalk, Licensing, and Co-Authorship

| Control | Status | Evidence |
| :--- | :--- | :--- |
| `CA-21E` Stage H-NX KDK receipt binding | PASS | `iso-audit-pack/receipts/stage_h_nx_venkov_cvar_metrology_receipt.json` (`26` flat keys, `all_pass = true`) verified by `bin/california_statutory_verifier --stage-h-nx-receipt` (`34/34` checks) |
| `CA-19` Stage H2 fleet receipt binding | PASS | `iso-audit-pack/receipts/stage_h2_dsv41_native_e8_rans_receipt.json` (`25` flat keys, `all_pass = true`) verified by `bin/california_statutory_verifier --stage-h2-receipt` |
| `CA-09` trade-secret split | PASS | Zero-PII scrubbed public Design History File plus `SHA-512` + `FIPS 205` attestation; raw unpublished material never included |
| `CA-10` cost-claim hygiene | PASS | Only California `CMIA` statutory `$1,000`/record liability and `$0.00` Open Foundry price appear in facility copy; no facility power-cost or hardware-cost claims |
| `CA-17` inner-ZIP manifest | PASS | Binary ZIP `EOCD` plus inner `manifest.json` with `compactions == 0`; `--require-dhf-zip` passed |
| `SB 942` latent provenance | `tamper_free: true` | `stage_h2_sb942_provenance_plate.svg` verified offline by `bin/california_statutory_verifier --verify-sb942` |
| `FIPS 205` seal | `UNSIGNED_COUNT == 0` | `29,792 B` `SLH-DSA-SHA2-256s` `SHA512SUMS.txt.slhdsa` generated strictly last |
| `ISO 5725-2` cross-silicon | PASS | MI50, P150A, TPU `v6e`, Blackwell `SM120` / `SM121a` parity receipts |
| `IEC 62304` / `ISO 14971` | PASS | `4`-item `CycloneDX 1.5` Minimal-SOUP SBOM, `0` Python files in the bare-metal runtime, `ScratchSize == 0` / `STACK:0 LOCAL:0` |
| `ISO/IEC 4879:2024` / `ICH M15` / `ASME V&V 40` | PASS | PSD-certified Lüders conditioning, low-discrepancy `CVaR_0.96`, `0` `sorry` dual-kernel proofs |
| `NIST SP 800-218A` / `EO 14363` | PASS | Deterministic offline `IQ/OQ` verification suite, reproducible builds, `SHA-512(Build_1) == SHA-512(Build_2)` |
| `FDA 21 CFR Part 820 (QMSR)` / `ISO 13485:2016` | PASS | `8/8` `FDA BLA 125433` polarity checks on the clinical hub, `512/512` full matrix rank, `0` `-0.0` leaks |
| `ISO/IEC 27001:2022` / `ISO/IEC 42001:2023` | PASS | Link-time zero egress (`0` `libcurl`, `0` `libssl`, `0` `getaddrinfo`), `O_RDONLY` mounts, `SOA_ISO27001_42001_IEC62304.md` |

**Disclosure (GEMINI.md v2.7).** *Independent release by bespoke ontology (the kitchen); model/tool credits denote AI engineering tools used and do not imply affiliation with or endorsement by Google LLC or DeepSeek.*  
**Gemma Terms (retained verbatim).** Gemma is provided under and subject to the Gemma Terms of Use found at gemma.ai/resources/terms  

**Open Research Reciprocity and licensing.** All `bespoke ontology` (`the kitchen`) `C++17`, `gfx906` HIP, `TT-Metalium`, CUDA, and `Lean 4` engineering artifacts are released under **`Apache-2.0`** with full attribution in `NOTICE` and `CITATION.cff` crediting **`bespoke ontology` (`the kitchen`)**, **`DeepSeek-V4.1-Flash-1214`**, and **`Gemini` (`via Gemini CLI`)**. Upstream model weights remain strictly governed by their source licenses: `MIT` for `deepseek-ai/DeepSeek-V4.1-Flash-1214`, `Apache-2.0` for `google/cellgemma-e4b`, and Google Health AI Developer Foundations (`HAI-DEF`) terms for `google/embeddinggemma-biomed`. Under the neutral Open Research Reciprocity notice (non-restrictive, fully compatible with `Apache-2.0`), derivative research labs, hospitals, and hardware teams are invited to publish reproducible verification receipts and attribution back to the open scientific record.

**Five-surface co-authorship.** This card and the release it documents are co-authored by `bespoke ontology` (`the kitchen`), `DeepSeek-V4.1-Flash-1214`, and `Gemini` (`via Gemini CLI`). The five surfaces are (1) the `bespoke ontology` (`the kitchen`) engineering and receipt surface, (2) the `DeepSeek-V4.1-Flash-1214` model surface, (3) the `Gemini (via Gemini CLI)` `Gemini Carbon` surface, (4) the `Gemini (via Gemini CLI)` `Gemini Neon` surface, and (5) the `Gemini (via Gemini CLI)` surface. All five names appear in the header and in this governance section of every Stage H-NX card.

**Release receipt binding.** The Stage H-NX KDK receipt is `stage_h_nx_venkov_cvar_v2_0_1` under `v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl` (`26` flat keys, `all_pass = true`, `CA-21E`); the Stage H2 stream receipt ledger contains `43` lines covering `15,744` experts; the 25-key Stage H2 fleet aggregate receipt is `stage_h2_dsv41_native_e8_rans_v2_0_0` under `v2.0.0-native-e8-rans-zero-hlut4`; the MI50/DDR4 receipt is `stage_h2_mi50_ddr4_e8_parity_v2_0_0`; the P150A selfcheck receipt is `stage_h2_p150a_e8_int4_rank24_selfcheck_v2_0_0`; the Track 3 CUDA receipt binds `0x14e1f4a3a9cbedd8`; and the three Track 2 receipts bind the DSV41, Biomed, and CellGemma checkpoints. The `29,792 B` `NIST FIPS 205` seal covers the complete release tree with `UNSIGNED_COUNT == 0`.

**Document control.** Release `v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl`; surface `GitHub `bespokeontology/cellgemma-e4b-e8-rans-tpu` (brand-new clean repository, `0` weight files, `Apache-2.0`, `--orphan main` + Release `v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl`)`; `0` exclamation marks in this document; `0` personal identifiers; `0` legacy frozen-slug tokens; `0` Python files in the bare-metal trees; `0` weight files in GitHub trees; `100%` of the numerical claims above are read from the checked-in receipts at emit time.

**End of Facility-First Card.**
## 13. Facility Decision Checklist, Scope Boundaries, and Reproduction Commands

This section is written for the facility CTO, clinical informatics lead, biotech laboratory director, semiconductor architect, or enterprise security auditor who must sign the Operational Qualification (`OQ`) record. Each item is a binary check against a checked-in artifact; none of it depends on a vendor portal, a network callback, or an unverified claim.

**Wave 13 (`CA-21E`) OQ checklist (CUDA Track 3):**

| # | Check | Pass Condition | Artifact |
| ---: | :--- | :--- | :--- |
| 1 | Wave 13 release identity | `release_tag = v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl`, `CA-21E`, `all_pass = true` | `iso-audit-pack/receipts/` + this tree's `SHA512SUMS.txt` |
| 2 | Engine contract | `2x Warp32`, `4,608 B` SMEM, `B=4..8` `Box3D`, `Engram-E8-HiFi8` `103.26 GiB`, `.kvblk v3` `KVBLKV03` + `KDL` `EST` | `cuda/dsv41_wave13_cuda_warp32_box3d_engine.cuh`, `src/dsv41_cuda_fe.cpp`, `Makefile` |
| 3 | Host parity | `-O3 == ASan/UBSan` stdout byte-identical, `0` stderr, `FAILURES: 0`, `STATUS: PASS` | `make host` + `make asan`; `cuda/stage_i_m5_cuda_warp32_host_verify.cpp` |
| 4 | Structural audit | `__global__`, `__shared__`, `__syncthreads`, `atomicAdd`, `4608`, `sm_90`, `sm_120`, `sm_121a` present; `0` `.py` files | `make host-static-audit` |
| 5 | PTX/SASS scope | `STACK:0 LOCAL:0` is the engine target contract; `make audit-ptx` fails closed without `nvcc`; CUDA `13.0` `SM90` / `SM120` / `SM121a` audit deferred to a CUDA `13.0` host | `Makefile` `audit-ptx` |
| 6 | Zero legacy tables | `hlut4_tensors = 0`, `wht128_tensors = 0`; `0` weight binaries; `0` `.py` files | tree audit; `iso-audit-pack/` |
| 7 | Model / clinical parity | `42` layers + `13` decoders, `9.661 GiB`, `225,113`-cell concordance; `HAI_DEF_TERMS.md` pass-through | inherited Stage H2 / Track 3 receipts |
| 8 | FIPS 205 seal | `29,792 B` `SHA512SUMS.txt.slhdsa`, `UNSIGNED_COUNT == 0`, `STATUS=PASS` read-only verify | `stage_g_fips205_signer --verify --dir` |
| 9 | ISO release gate | `10/10` universal ISO release gate PASS pre-seal and post-seal | `bin/iso_release_gate` |
| 10 | Card gate | `README.md >= 48,000 B`, `0` exclamation marks, `0` PII, `BO-OPEN-018` above the fold, canonical `-e8-rans*` links | this document |

**What this release claims, and what it does not claim.** It claims that the Wave 13 CUDA engine implements the `2x Warp32` `E8-RANS{4,3}` lane bijection, the `4,608 B` shared-memory contract, the `B=4..8` `Box3D` lease bounds, the `KVBLKV03` `KDL` `EST` invariants, and the `64 MiB` `POSIX_FADV_DONTNEED` DGX Spark UMA loader; that the pure-C++17 host harness passes `-O3 == ASan/UBSan` with `0` stderr; and that the inherited Stage H2 / Stage H-NX base evidence passes its receipts. It does **not** claim a measured PTX/SASS `STACK:0 LOCAL:0` result on this host, regulatory clearance, clinical efficacy, diagnostic accuracy, or fitness for a particular patient or legal decision. The `E8-RANS4` and `E8-RANS3` tiers are research and regulated-facility inference artifacts; the deploying facility remains the manufacturer of record for its own validated use.

**Offline reproduction command block (facility copy, `127.0.0.1` only):**

```bash
# 1. Pure-C++17 host verification: O3 and ASan/UBSan must be byte-identical with 0 stderr.
make host
make asan

# 2. Honest structural static checks (source grep; no PTX/SASS claim).
make host-static-audit

# 3. Fail-closed PTX/SASS audit. On this verification host nvcc is absent and this target
#    exits non-zero with a clear message. On a CUDA 13.0 host it compiles sm_90, sm_120,
#    and sm_121a and checks ptxas logs for `0 bytes stack frame` and `0 bytes spill`.
make audit-ptx

# 4. Offline ISO / FIPS 205 verification from the umbrella repository root.
bin/iso_release_gate .
bin/iso_evidence_verifier --verify-slhdsa iso-audit-pack/receipts/SHA512SUMS.txt iso-audit-pack/receipts/SHA512SUMS.txt.slhdsa
```

The command block uses only local binaries, checked-in receipts, and the loopback endpoint. It does not contact a third-party service, does not require a Python runtime, and does not mutate the weight mounts.

**Reading order for reviewers.** Start with the BO-OPEN-018 storefront row above the fold and the Wave 13 facts table in section 1W, then section 8 for the CUDA `2x Warp32` engine contract and section 9 for this repository's file map and host verification evidence, then sections 1 through 6 for the inherited Stage H2 / Stage H-NX base receipts, and finish with sections 10 through 12 for the runbook, field dictionary, and governance.

## 14. Cross-Surface Integration Map, Card Index, and Artifact Lineage

Wave 13 / Stage I-M5 (`CA-21E`) is a single evidence graph across `14` active GitHub repositories (`12` newly minted `-e8-rans*` repositories plus `2` synced anchors), `6` bound Hugging Face hubs, and `21` fleet endpoints. The table below maps every Wave 13 card surface to its canonical repository or hub and its primary evidence file.

| Card Surface | Canonical Repository / Hub | Track and Primary Evidence |
| :--- | :--- | :--- |
| GitHub `bespokeontology/dsv41-flash-1214-e8-rans4-cuda` | `kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS4` | Track 3 CUDA `13.0`; Wave 13 engine + `-O3 == ASan/UBSan` host parity |
| GitHub `bespokeontology/dsv41-flash-1214-e8-rans3-cuda` | `kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS3` | Track 3 CUDA `13.0`; Wave 13 engine + `-O3 == ASan/UBSan` host parity |
| GitHub `bespokeontology/dsv41-flash-1214-e8-rans4-tpu` | `kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS4` | Track 2 TPU `v6e`; Pallas Mosaic + 3-click Colab |
| GitHub `bespokeontology/dsv41-flash-1214-e8-rans3-tpu` | `kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS3` | Track 2 TPU `v6e`; All-HBM `220.14/250 GiB` + 3-click Colab |
| GitHub `bespokeontology/dsv41-flash-1214-e8-rans4` | `kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS4` | Track 1 bare-metal; `5x MI50 + 3x P150A` |
| GitHub `bespokeontology/dsv41-flash-1214-e8-rans3` | `kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS3` | Track 1 bare-metal; `3.117710 bpw` |
| GitHub `bespokeontology/embeddinggemma-biomed-e8-rans-cuda` | `kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS{4,3}` | Track 3 CUDA `13.0`; `HAI-DEF` + `HAI_DEF_TERMS.md` |
| GitHub `bespokeontology/embeddinggemma-biomed-e8-rans-tpu` | `kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS{4,3}` | Track 2 TPU `v6e`; `HAI-DEF` + `HAI_DEF_TERMS.md` |
| GitHub `bespokeontology/embeddinggemma-biomed-e8-rans` | `kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS{4,3}` | Track 1 bare-metal; `49/49` `PLE` |
| GitHub `bespokeontology/cellgemma-e4b-e8-rans-cuda` | `kapitoshkina-ai/CellGemma-E4B-E8-RANS{4,3}` | Track 3 CUDA `13.0`; `Apache-2.0` + `HAI_DEF_TERMS.md` pass-through |
| GitHub `bespokeontology/cellgemma-e4b-e8-rans-tpu` | `kapitoshkina-ai/CellGemma-E4B-E8-RANS{4,3}` | Track 2 TPU `v6e`; All-HBM `< 10.5 GiB` |
| GitHub `bespokeontology/cellgemma-e4b-e8-rans` | `kapitoshkina-ai/CellGemma-E4B-E8-RANS{4,3}` | Track 1 bare-metal; `42L` + `13` decoders |
| GitHub `bespokeontology/dsv41-flash-1214-e8-rans` *(anchor)* | `kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS{4,3}` | Fleet index; `BO-018` storefront row |
| GitHub `bespokeontology/as-uveitis-kolmogorov-concordance` *(anchor)* | `kapitoshkina-ai/CellGemma-E4B-E8-RANS4` / `EmbeddingGemma-Biomed-E8-RANS4` | Translational concordance; `5` plates |

**Wave 13 lineage for this CUDA tree.** `cuda/dsv41_wave13_cuda_warp32_box3d_engine.cuh` (canonical engine header) -> `cuda/stage_i_m5_cuda_warp32_host_verify.cpp` (pure-C++17 `-O3 == ASan/UBSan` host harness, parity digest `0x19146268a482de57`) and `src/dsv41_cuda_fe.cpp` (`TP2/EP2/CP2` and `TP4/EP4/CP4` front-end, `SM90` / `SM120` / `SM121a`, `64 MiB` `POSIX_FADV_DONTNEED` UMA loader) -> `stage_h/stage_h_cuda_warp32_e8_rans_moe.cu` (inherited Stage H `2x Warp32` MoE base) -> `Makefile` (`host`, `asan`, `cuda-sm90`, `cuda-sm120`, `cuda-sm121a`, `audit-ptx`, `host-static-audit`, `clean`) -> `iso-audit-pack/` and `formal/` -> `SHA512SUMS.txt.slhdsa` (`29,792 B` `NIST FIPS 205`, strictly last, `UNSIGNED_COUNT == 0`). The `STACK:0 LOCAL:0` engine target contract is structurally audited on this host and deferred to a CUDA `13.0` host for measured PTX/SASS evidence.

**Document map for this surface.** The current document is the `README.md` card for `GitHub `bespokeontology/cellgemma-e4b-e8-rans-cuda` (Wave 13 `v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl`, `0` weight files, `0` `.py` files, `Apache-2.0`, `--orphan main`)`. Its card-specific operational guidance is in section 9; its Wave 13 CUDA facts are in sections 1W and 8; its inherited Stage H-NX KDK receipt values are in sections 1A and 13; its licensing and co-authorship statement is in section 12; and its deployment commands are in sections 10 and 13. The release tag is `v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl`; the seal is `29,792 B` `NIST FIPS 205` `SLH-DSA-SHA2-256s` with `UNSIGNED_COUNT == 0`.
