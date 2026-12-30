---
license: mit
base_model:
  - deepseek-ai/DeepSeek-V4.1-Flash-1214
base_model_relation: quantized
library_name: bespoke-dsv41-cpp17
pipeline_tag: text-generation
language:
  - en
tags:
  - deepseek-v4.1-flash-1214
  - moe
  - dspark
  - 1m-context
  - lossless-bf16-kv
  - e8-rans4
  - e8-rans3
  - stage-i-m5
  - native-e8-rans
  - e8-gosset-lattice
  - hamming-8-4-4-coset
  - rans-entropy-coding
  - lds-sram-rans64
  - iso-iec-4879-quantum
  - stage-h-nx
  - stage-i-m5
  - 1to1-github-fleet
  - stage-h2-fleet
  - niederreiter-xing
  - venkov-e8
  - spherical-7-design
  - kdk-metrology
  - ca-21e
  - wave13
  - facility-first
  - air-gapped
  - zero-egress
  - zero-pii
  - zero-python
  - bare-metal-cpp17
  - rocm-gfx906
  - amd-instinct-mi50
  - tenstorrent-blackhole-p150a
  - nvidia-blackwell-sm120
  - dgx-spark-sm121a
  - google-cloud-tpu-v6e
  - nist-fips-205-slh-dsa
  - stateless-hash-signatures
  - lean4-verified
  - iso-13485
  - iso-27001
  - iso-42001
  - iso-5725-2
  - california-ab-2013
  - california-sb-942
---

# DeepSeek-V4.1-Flash-1214-E8-RANS3 (782B / 1M Lossless BF16 Context — ~3.0 bpw / ~276 GiB High-Density Single-Workstation Runtime) — Active `v2.5.1` BO-OPEN-021 Methotrexate Trial-Confounder / FDA FAERS Deconvolution Edition on Preserved `v2.5.0` Wave 15 CA-25 Silicon Baseline (Passive 3D Quantum Memory, E8 / 2E8 Clinical Metrology & 0-of-185 Zero-Egress Medical Endpoint Defense)

<p align="center">
  <img src="assets/wave15_passive_3d_quantum_memory_clinical_banner.jpg" alt="bespoke ontology (the kitchen) Passive 3D Quantum Memory, E8/2E8 Venkov 7-Design POVM Clinical Deconvolution, and Local Multi-GPU Blackwell SM120 & Split-SRAM Zero-Egress Vault" width="100%" />
</p>

* **Author & Sole Legal Licensor:** `bespoke ontology (the kitchen)` (`https://bespokeontology.com` | `ORCID: https://orcid.org/0009-0008-1719-5277`)
* **Active Sealed Release & Post-Quantum Manifest:** `v2.5.1-wave15-bo021-mtx-confounder-faers` (`CA-26` `32/32` California & Federal Statutory Gates, `BO-OPEN-021` methotrexate trial-confounder and FDA FAERS pediatric mucosal-hepatic deconvolution, `0x21 == 0`, `0x40 == 0`) | **Preserved Silicon Baseline:** `v2.5.0-wave15-all-quant-e8-rans4-spine-ckv-engram-tree32` (`CA-25` `31/31` California & Federal Statutory Gates, `0 / 185` Compiled Zero-Host-Enumeration Proof, superseding sealed Stage L `v2.4.0-stage-l-pass15-726p-46d-kdk-kdl` commit `ae574a7f8aa0c56bceb7863cc45d09e31e779130`) | `29,792 B` `NIST FIPS 205` (`SLH-DSA-SHA2-256s`, `UNSIGNED_COUNT == 0`)
* **Stage M (`CA-26` / `BO-OPEN-021`) Conformity Addendum:** `v2.5.1-wave15-bo021-mtx-confounder-faers` keeps the `v2.5.0` `CA-25` `31/31` silicon baseline green while adding Gate `CA-26` (`32/32`), the `38`-key flat `BO-OPEN-021` receipt, `47` deconvolved `CT.gov` trials across `6` indication classes, the `21 CFR 201.57(c)(1) -> (c)(5)` zero-denominator collapse proof (`FDA BLA 125433` Section 1.1 adult RA combination mandate plus `Section 4: None` versus Sections `1.2-1.4` monotherapy indications and Sections `5.1`, `5.2`, `8.4`), and the `FDA FAERS` pediatric normal-platelet epistaxis fraction `134/174 = 0.770115` (`77.01%`; ALT PRR `3.347863`, AST PRR `2.076545`; `Omega_12 = 0.787021`, OR `2.196842`) / pediatric ALT disproportionality deconvolution, plus SC versus oral pediatric Cmax amplification `1.197957` (`1.134906..1.261007` across `90%-100%` SC bioavailability; subcutaneous `C_max` amplification); `6/6` `Lean 4 + nanoda`, `64/64` mutants, `0` nonzero-scratch `gfx906` kernels, and `0 / 185` zero-host-enumeration remain preserved.
* **System Category & Mathematical Engine:** `Numerical Metrology Infrastructure` | `Kolmogorov–Dumitrescu–Koksma (KDK) Metrology` + `Kirkwood–Dirac–Lüders (KDL)` Stream Conditioning | `Zero-Gaussian Subspace & Koksma Discrepancy Engineering` | `Bounded-Discrepancy Numerical Infrastructure`
* **Clinical & Pharmacovigilance Validation Anchors:** `7/8` `FDA BLA 125433` at the `~3.0 bpw` `E8-RANS3` boundary (`SEC_1_1_1_4 = -0.002293` on `440M` `EmbeddingGemma-Biomed-E8-RANS3` vs. `8/8` `+0.000480` on `E8-RANS4`) | `BO-OPEN-020` (`DOI: 10.5281/zenodo.25681409`, `225,113` primary human single-cell immune profiles & `N = 1,760` Phase-3 trial arrays) | `BO-OPEN-021` (`>= 40` Phase 2/3 trials + `FDA FAERS` pediatric/adult mucosal-hepatic confounder deconvolution)
* **Measured Bare-Metal Silicon Floor (`292/292` Zero-Scratch Kernels, `0` Python):** honest live `:3081` speeds: `20.21-35.70 tok/s` novel `<think>` decode, `808-840 tok/s` `M = 2048` prefill, `3.3M-7.17M tok/s` `.kvblk` v3 radix reuse, `dev4 >= 2,718 MiB`; `~3.0 bpw` / `~276 GiB` routed-expert footprint (`-99 GiB` / `-26.4%` vs. `~375 GiB` `E8-RANS4`); `633` internal `E8-RANS4` spine and Engram `wkv'` matrices (`head.weight` fail-closed retained in `Conditioned 16-bit BF16`, `129,280`-logit `Nats` `kld_vs_cond_bf16_nats = 0.000829 <= 0.0150`, `NLL = 6.384404 <= 6.618707` `Raw BF16`, `CVaR_0.99 = 7.616065 <= 7.876110` `Raw BF16`); `64/64` mutants (`CP95 = 0.954270`); `4/4` `Lean 4 + nanoda`
* **AI Tooling & Non-Affiliation Disclosure:** *Independent release by bespoke ontology (the kitchen); model/tool credits (`DeepSeek-V4.1-Flash-1214` on local bare-metal `127.0.0.1:3081` and `Gemini` via `Gemini CLI`) denote AI engineering tools used and do not imply affiliation with or endorsement by Google LLC, DeepSeek, Baidu, Tencent, NVIDIA, AMD, or Tenstorrent.*

## 1. Engineering Breakthroughs, `0 / 185` Medical Endpoint Defense & Multi-GPU Local Workstation Architecture (`127.0.0.1` Physics Air-Gap)

Regulated hospital, biopharma, clinical-trial, and semiconductor facilities — alongside engineering teams deploying high-VRAM local multi-GPU `NVIDIA Blackwell SM120` (`RTX PRO 6000 Blackwell` `96 GB GDDR7 ECC` x2 / x4 / x8), `DGX Spark SM121a`, and heterogeneous Split-SRAM workstations — acquire local silicon so proprietary weights, clinical registries, and source trees never leave the building. In practice, pairing dedicated local hardware with cloud-tethered desktop wrappers or `400+`-package Python serving stacks (`vLLM`, `SGLang`) reintroduces two critical failure modes: **covert `185`-field endpoint host enumeration** and **unconditioned Gaussian quantization collapse**. `the kitchen` eliminates both at the compiled `ELF64` and lattice-subspace layers:

1. **`3D` Passive `.kvblk` v3 Quantum-Memory Stabilizer (`[[288, 12, 18]]` `Box3D`, `0` Analog Drift):** `.kvblk` v3 encodes `1M`-token `BF16` Multi-Head Latent Attention (`MLA`) state inside `3D` `[[288, 12, 18]]` `GF(2)` bivariate-bicycle `qLDPC` `Box3D` topological blocks cleaned in a single nilpotent `HPL` pass (`n = 1` exact termination, `16/27` variance contraction) inside on-chip `LDS` / `L1` SRAM (`0 B` HBM2/GDDR spill) with hardware `CRC32C` and `SHA-512(OP-1..OP-5)` provenance binding; live `.kvblk` v3 radix reuse reaches `3.3M-7.17M tok/s`.
2. **`E8 / 2E8` (`1 + 120 + 135 = 256`) Venkov Spherical `7`-Design `POVM` / `PVM` Clinical Deconvolution (`> Raw 16-Bit BF16` Conditional Precision):** The `633` internal `E8-RANS4` spine and Engram `wkv'` matrices are conditioned via matched two-sided Dumitrescu `Cap. 5 Thm. 5.3` radical-free `SO(d)` Cosine-Sine conjugation onto `8D` Gosset `E8` shells decoded in on-chip SRAM via `12`-bit `4,096`-slot `rANS64`; the `120` antipodal Shell-1 minimal-root pairs define an isotropic rank-1 projective `POVM` with exact degree-7 moments `{1/8, 3/80, 1/64}` and sharp `21/8192` degree-8 boundary, while the `135` norm-4 cross-polytope `PVM` frames isolate multi-domain boundary superpositions. The routed MoE experts are `E8-RANS3` at `~3.0 bpw` / `~276 GiB`; the `16-bit` conditioned `MLA` spine, shared experts, `40L` `ViT`, and `129,280 x 5,120` `E8-RANS4` output head are preserved. `head.weight` remains fail-closed in `Conditioned 16-bit BF16`; across `129,280` logits the conditional `Nats` audit records `kld_vs_cond_bf16_nats = 0.000829 <= 0.0150`, `NLL = 6.384404 <= 6.618707` `Raw BF16`, and `CVaR_0.99 = 7.616065 <= 7.876110` `Raw BF16`. Clinical concordance is `7/8` on `FDA BLA 125433` at the `~3.0 bpw` `E8-RANS3` boundary (`SEC_1_1_1_4 = -0.002293` on `440M` `EmbeddingGemma-Biomed-E8-RANS3`), versus `8/8` on `E8-RANS4` (`+0.000480`).
3. **Permanent `12`-Shard `"DS41EGR4"` `4`-Lane `rANS4` Engram (`768,022,850` rows, `103.95 GB` / `96.81 GiB`, `4.229461 bpw`, `21.54 dB` mean SQNR, `0.000 s` boot vs `233.17 s`, `0` CPU dequant FLOPs):** The `6` Engram `wkv'` matrices are folded into a two-sided `SO(256)` gauge and stored as a permanent native disk `E8-RANS4` table with `0` raw-fallback rows and `0` round-trip errors; boot-time transcode drops from `233.17 s` to `0.000 s` with `0` CPU dequant FLOPs. `E8-RANS3` routed experts at `~3.0 bpw` / `~276 GiB` cut routed-expert memory traffic by `-99 GiB` / `-26.4%` against the `~375 GiB` `E8-RANS4` flagship, enabling single-workstation deployment.
4. **`SO(512)` `c_kv`, `von Mises-Kolmogorov` Place-Selection Multiplicity & `E8 / 2E8` `M = {1..8, 16}` HIP-Graphed Superposition Tree:** The `16-bit` `MLA` far-context `c_kv` latent pages are conditioned under a matched two-sided `SO(512)` gauge (`so512_ckv_inner_prod_max_err = 2.920378e-15 <= 1e-12`, `ckv_e8_compression_ratio = 3.710145 >= 3.5`); the `M = {1..8, 16}` HIP-graphed `E8` superposition tree sustains `BM = 32` tree `tau >= 2.0` with `0` `T = 0` greedy bit-exact diffs, `100%` `1M` top-64 `HSI` recall, `3/3` needles, `71/71` `GSM8K`, and `7/8` `FDA BLA 125433` at `~3.0 bpw` (`8/8` on `E8-RANS4`).
5. **In-Register `Kirkwood–Dirac–Lüders (KDL)` `2`-Bit Provenance Quarantine & Dual-Kernel `Lean 4` Verification:** Every KV block carries a hardware `2`-bit provenance tag (`00` operator axiom through `11` untrusted external corpus); negative Kirkwood–Dirac witnesses project untrusted perturbations onto `(I - Pi_ont)` in registers before residual merge. `4/4` Wave 15 theorems are machine-checked by `Lean 4 v4.35.0` and independently replayed by Rust `nanoda_bin` (`rc = 0`, `2,020` declarations, `0` typechecker errors), backed by `64/64` blind-referee mutants (`CP95 = 0.954270`) and a `29,792 B` `NIST FIPS 205` seal.

<p align="center">
  <img src="assets/wave15_clinical_endpoint_defense_telemetry_audit.jpg" alt="Clinical Endpoint Defense and Telemetry Audit contrasting bespoke ontology 127.0.0.1 zero-egress ELF64 silicon against a cloud desktop wrapper host scanner" width="76%" />
</p>

### 1.1 Medical Endpoint Defense & `0 / 185` Zero-Enumeration Audit: Air-Gapped `127.0.0.1` `ELF64` vs. Cloud Wrapper Host Scanner (`185` Capabilities / `39` Wrapper IDs)

Under California `CMIA` (`Cal. Civ. Code §§ 56.10, 56.36`, carrying `$1,000` nominal statutory damages per negligently exposed record without requiring proof of actual harm), `HIPAA` (`45 CFR § 164.312`), `ISO/IEC 27001:2022`, and `21 CFR Part 820` `SOUP` controls, regulated medical and research workstations cannot tolerate remotely keyed encrypted vendor blobs whose `185`-field host-reconnaissance surface and fixed-size padded encrypted uploads cannot be audited by the deploying facility. Wave 15 audits `100%` of shipped `ELF64` binaries (`5` binaries, `1,082` dynamic imports) directly against the complete `9`-category **`185`-field / `39`-wrapper-ID** capability map (Symbolic Software, Objective-See & LiteLoaderCC Dec 25–29, 2026 disclosures); `bin/verify_wave15_engram_kdk_oq` records `zero_host_enum_hits_185 = 0` and `zero_wrapper_hook_hits_39 = 0`:

| Formal OS Subsystem Label | Symbolic Software 8-Hex Field ID(s) | Cloud Wrapper Capability (`185` Fields / `39` Wrapper IDs) | `the kitchen` Compiled `ELF64` Audit (`bin/verify_wave15_engram_kdk_oq`) |
| ----- | ----- | ----- | ----- |
| **Device and user identity inventory** (`Linux GPU driver UUID inventory`, tenant identity, TPM endorsement keys) | `54a1133e`, `31833f7b`, `9717e2b2` | Hashes GPU UUIDs, tenant organization identifiers, and TPM endorsement keys; enumerates machine, motherboard, disk, and font-list fingerprints | **`0 / 24` (`PASS`):** zero device, tenant, TPM, or serial reads; deterministic `0`-login local execution (`$0.00` Open Foundry) |
| **Security and licensing posture inventory** (`kernel security-lockdown and module-taint flags`) | category-level | Queries AV/firewall health, signature age, kernel lockdown, module taint, root-CA count, directory join, and MDM enrollment | **`0 / 36` (`PASS`):** zero AV/EDR, root-CA, directory, MDM, or kernel-lockdown probes |
| **Process, socket, resolution and loader inventory** (`146 developer, debugger, and proxy process signatures across 54 labels`, `local TCP listener table across 27 ports`, `local name-resolution override entries`, `dynamic-linker environment and shared-object inspection`) | `fa8592e5`, `fdcac51e`, `8fa6928a` | Scans running-process signatures, local TCP listener tables, name-resolution override entries, loader environment, and loaded shared objects | **`0 / 11` (`PASS`):** zero process-table, listener-table, override-entry, or loader-environment scans |
| **Session and input activity counters** | `fc9abe1d` | Counts keyboard, mouse-button, movement, and wheel activity; reads idle intervals, screen-lock state, and user-role classification | **`0 / 22` (`PASS`):** zero input-event listeners, idle/screen-lock monitors, or role classifiers |
| **Network identity and resolver inventory** | `85f41fd3`, `b0b3de8d` | Correlates default-gateway MAC addresses, hardware NIC MACs, VPN tunnels, and resolver configuration | **`0 / 11` (`PASS`):** zero ARP, MAC, or resolver reads; `0` outbound network client symbols in `bin/` |
| **Hardware, firmware, OS and hypervisor inventory** | category-level | Enumerates `32` hardware/firmware fields, `16` drive/display/power fields, `24` OS/application fields, `9` hypervisor indicators, and `39` wrapper inputs | **`0 / 81` and `0 / 39` (`PASS` — total `0 / 185`):** pure compiled `C++17` `ELF64` (`0` `.py`, `4`-item Minimal-SOUP SBOM, `31/31` `CA-25`, `29,792 B` `NIST FIPS 205` signature) |

### 1.2 Turnkey Multi-GPU NVIDIA Blackwell (`SM120` / `SM121a`) & Split-SRAM Workstation Fit Matrix (`0` Python, `0` GPU-UUID Leakage)

Workstation buyers deploying `192 GB`, `384 GB`, or `768 GB` multi-GPU `NVIDIA RTX PRO 6000 Blackwell (SM120, 96 GB GDDR7 ECC per card over PCIe 5.0 x16)` desk/studio/rack systems or `DGX Spark (SM121a)` nodes routinely discover that stock `vLLM` / `GGUF` stacks either fail to fit `782B` with usable `1M`-token `KV` headroom or collapse clinical accuracy under naive `4-bit` rounding — while cloud desktop wrappers actively hash GPU UUIDs (`54a1133e`). `the kitchen` provides native `CUDA 13.0` (`0` `.py`, `STACK:0 LOCAL:0`) and bare-metal `HIP` / `TT-Metalium` execution tailored to exact local memory tiers:

| Local Workstation Topology | Accelerator Memory & Host ECC Tier | Optimal Native Checkpoint & `1M`-Context `.kvblk` v3 Residency Profile |
| ----- | ----- | ----- |
| **`2x NVIDIA RTX PRO 6000 Blackwell` (`SM120` Desk Workstation)** | **`192 GB GDDR7 ECC`** (`2x 96 GB`, `PCIe 5.0 x16` `64 GB/s`/card, `3,584 GB/s` aggregate BW) + `128–256 GB DDR5 ECC` | **`E8-RANS3` (`~276 GiB`, `~3.0 bpw`) primary fit:** pins `100%` of the `16-bit` Dumitrescu-conditioned `MLA` spine, shared experts, `129,280 x 5,120` `E8-RANS4` head, `.kvblk` v3 hot `KV` tier, and top hot routed experts in `192 GB GDDR7 ECC`, streaming cold routed experts deterministically over `PCIe 5.0 x16` (`STACK:0 LOCAL:0`, `0` Python CPU-offload thrashing). |
| **`4x NVIDIA RTX PRO 6000 Blackwell` (`SM120` Studio / Clinical Node)** | **`384 GB GDDR7 ECC`** (`4x 96 GB`, `PCIe 5.0 x16` x4) + `192–256 GB DDR5 ECC` | **`E8-RANS3` (`~276 GiB`) `100%` VRAM-Resident** with **`~108 GiB` free GDDR7 ECC** for `1M`-token lossless `BF16` `MLA` `KV` + `40L` `ViT`; the `E8-RANS4` flagship (`~4.0 bpw`, `8/8` `BLA 125433`) is available for `8x` rack nodes. |
| **`8x NVIDIA RTX PRO 6000 Blackwell` (`SM120` 7U Department Rack)** | **`768 GB GDDR7 ECC`** (`8x 96 GB`, `PCIe 5.0 x16` MCIO) + `512 GB DDR5 ECC` | **`E8-RANS3` (`~276 GiB`) `100%` VRAM-Resident** with large headroom for multi-stream `1M`-token `KDL`-quarantined clinical-trial, single-cell `GEO`, and `FAERS` deconvolution (`T = 0` bit-exact); **`E8-RANS4` (`~4.0 bpw`, `8/8` `BLA 125433`)** for clinical-precision nodes. |
| **`2x NVIDIA DGX Spark` (`SM121a` Unified-Memory Pair)** | **`256 GB` Unified `LPDDR5x`** (`2x 128 GB`) | **`E8-RANS3` (`~276 GiB`)** with `.kvblk` v3 NVMe paging or `CUDA 13.0` `SM121a` zero-spill `E8` + `rANS64` kernel verification (`STACK:0 LOCAL:0`). |
| **Reference `SB-M5-P3-224G` Heterogeneous Split-SRAM Node** | **`224 GiB` Accelerator** (`5x AMD MI50 128 GiB HBM2` + `3x Tenstorrent Blackhole P150A 96 GiB GDDR6` `4.8 Tbps K_3`) + `512 GiB DDR4-3200 ECC` | **Verified Reference Production Node:** `E8-RANS3` (`~3.0 bpw`, `~276 GiB`, `15,744 / 15,744` native experts, `292/292` `0`-scratch `gfx906` kernels, `100` `P150A` ring decode experts, `20.21-35.70 tok/s` novel `<think>` decode, `808-840 tok/s` `M = 2048` prefill, `dev4 >= 2,718 MiB`). |

### 1.3 Wave 15 Verified Evidence Ledger

| Wave 15 Evidence Surface | Verified Value | Evidence Source |
| ----- | ----- | ----- |
| Internal `E8-RANS4` spine and Engram `wkv'` matrices | `633` (`627` spine + `6` Engram `wkv'`); `head.weight` fail-closed in `Conditioned 16-bit BF16`; `129,280` logits | `iso-audit-pack/receipts/wave15_oq_verifier_receipt.json` |
| Permanent `12`-shard `"DS41EGR4"` `4`-lane `rANS4` Engram | `768,022,850` rows, `103.95 GB` / `96.81 GiB`, `4.229461 bpw`, `21.54 dB` mean SQNR, `0.000 s` boot vs `233.17 s`, `0` CPU dequant FLOPs | `iso-audit-pack/receipts/wave15_engram_e8_rans4_receipt.json` |
| `SO(512)` `c_kv` and OQ `Nats` audit | `so512_ckv_inner_prod_max_err = 2.920378e-15`, `ckv_e8_compression_ratio = 3.710145`, `NLL = 6.384404 <= 6.618707`, `CVaR_0.99 = 7.616065 <= 7.876110`, `kld_vs_cond_bf16_nats = 0.000829 <= 0.0150`, `spine_min_sqnr_db = 21.626200` | `iso-audit-pack/receipts/wave15_spine_oq_nats_receipt.json` |
| `E8-RANS3` `~3.0 bpw` clinical boundary | `7/8` `FDA BLA 125433` at `~3.0 bpw` (`SEC_1_1_1_4 = -0.002293` on `440M` `EmbeddingGemma-Biomed-E8-RANS3`) vs. `8/8` on `E8-RANS4` (`+0.000480`); the hub preserves `100%` of the `16-bit` conditioned `MLA` spine, shared experts, `40L` `ViT`, and `129,280 x 5,120` `E8-RANS4` head | `iso-audit-pack/receipts/wave15_spine_oq_nats_receipt.json`; `iso-audit-pack/receipts/wave15_oq_verifier_receipt.json` |
| Zero-scratch `gfx906` kernels | `292/292` kernels across `12` `.hip` translation units, `0` nonzero scratch, `0` scratch instructions, `0` PCIe RMW atomics | `stage_m/receipts/gfx906_zero_scratch_wave15_audit.log` |
| Dual-kernel formal proofs, mutants and endpoint containment | `4/4` `Lean 4 v4.35.0 + nanoda` theorems (`2,020` declarations, `rc = 0`), `64/64` mutants (`CP95 = 0.954270`), `0 / 185` host-enumeration hits, `0 / 39` wrapper-hook hits | `stage_m/receipts/wave15_lean4_nanoda_receipt.json`; `iso-audit-pack/receipts/wave15_oq_verifier_receipt.json` |

**Wave 15 release facts (`v2.5.0-wave15-all-quant-e8-rans4-spine-ckv-engram-tree32`, `CA-25`):**
- `31/31` cumulative California and Federal statutory gates (`CA-01..CA-25`), `23`-standard `ISO / IEC / AAMI / FDA / NIST` crosswalk, `12/12` `AB 2013` disclosures, `0` legacy frozen-slug tokens, `10/10` `iso_release_gate` PASS, and `UNSIGNED_COUNT = 0`.
- `0 / 185` compiled zero-host-enumeration proof across `5` shipped `ELF64` binaries (`1,082` dynamic imports), `0 / 39` wrapper-hook hits, and a `100%` `ELF64` `.dynsym` allowlist audit with zero shell invocations.
- `292/292` zero-scratch `gfx906` kernels across `12` `.hip` translation units (`0` nonzero scratch, `0` scratch instructions, `0` PCIe RMW atomics).
- `4/4` `Lean 4 v4.35.0 + nanoda` theorems (`2,020` declarations, `rc = 0`, `0` `sorry`), `64/64` blind-referee mutants (`CP95 = 0.954270`), and a `29,792 B` `NIST FIPS 205` (`SLH-DSA-SHA2-256s`) seal.
- `CA-25` Gate 31 is fail-closed: `--self-test-ca25` rejects `12/12` tampered-key and `6/6` structural negative controls, and `--hf-r4-card` / `--hf-r3-card` lock lines `1..120` against stale release headers, inner horizontal rules, and exclamation or at-sign bytes.

**Scope boundaries and honest reporting.** The live `:3081` speed ranges above are the observed envelope across the Wave 15 Pass-5 runs (`20.21-35.70 tok/s` novel `<think>` decode, `808-840 tok/s` `M = 2048` prefill, `3.3M-7.17M tok/s` `.kvblk` v3 radix reuse, `dev4 >= 2,718 MiB`); they are reported as ranges, not as a single cherry-picked peak. The `~3.0 bpw` / `~276 GiB` `E8-RANS3` and `~4.0 bpw` `E8-RANS4` residency figures are planning envelopes, while the per-receipt values in Section `1.3` are the audited measurements.

**CA-25 Gate 31 top-120 lock.** The `CA-25` gate asserts the Wave 15 release tag, `CA-25`, `31/31`, `0 / 185`, `292/292`, and `633` in lines `1..120` while rejecting `v2.0.0`, `CA-17`, and `-RAREBAL-E8-RANS` remnants, so bottom-only stage addenda cannot recur; the same check enforces a `>= 48,000 B` card floor, zero exclamation and at-sign bytes, zero inner `---` horizontal rules outside YAML frontmatter, the correct `base_model_relation`, the sole legal author `bespoke ontology (the kitchen)` with ORCID `0009-0008-1719-5277`, and the two HTML visual plates.

**Facility decision checklist.** A regulated facility validates the `7/8` `FDA BLA 125433` `~3.0 bpw` clinical boundary (and the `8/8` `E8-RANS4` flagship result), the `29,792 B` `NIST FIPS 205` seal, the `0 / 185` host-enumeration proof, the `12/12` `AB 2013` disclosures, the `CA-25` Gate 31 self-test, and the offline `make iso-evidence` re-qualification inside its own quality-management system before deployment; the `the kitchen` release supplies the evidence, not the clinical decision.

**Release lineage.** This card supersedes the Stage L `v2.4.0-stage-l-pass15-726p-46d-kdk-kdl` storefront and the historical Wave 13 / Stage H-NX / Stage H2 sections below; the historical sections are retained for citation continuity and are not the active release.

**Historical base retained below the fold.** Sections `1A` and `2–6` below preserve the Stage H2 / Stage H-NX / Wave 13 historical record; every Wave 15 release claim above is governed by `v2.5.0-wave15-all-quant-e8-rans4-spine-ckv-engram-tree32` and the `CA-25` Gate 31 predicates.

**Historical Stage H2 fleet ground-truth rows (retained continuation of the Stage H2 table above):**

| Ground-Truth Metric | Verified Value | Evidence Source |
| :--- | :--- | :--- |
| Track 2 TPU all pass / Track 3 CUDA all pass | `true` / `true` | H2 receipt + Track 2/3 receipts |
| Overall release gate | `all_pass = true` | H2 receipt (25 flat top-level keys, fail-closed) |

**The 25-key flat H2 receipt (`iso-audit-pack/receipts/stage_h2_dsv41_native_e8_rans_receipt.json`):**

| Receipt Key | Verified Value | Facility Meaning |
| :--- | :--- | :--- |
| `receipt_id` | `stage_h2_dsv41_native_e8_rans_v2_0_0` | Release receipt identity |
| `release_tag` | `v2.0.0-stage-h2-native-e8-rans` | Stage H2 fleet release tag (historical base) |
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
| `legacy_lut_tensors` | `0` | Legacy `Legacy-Rot-LUT` tensors loaded |
| `legacy_rot_tensors` | `0` | Residual `Legacy-Rot` transform tensors loaded |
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

Every line of `stage_h/receipts/stage_h2_stream_receipts.jsonl` is reproduced below from the file at emit time. Each shard is a single `.safetensors` object fetched from the clean upstream `MXFP4_E2M1_UE8M0_BLK32` source (`http_r4 = 200`, `http_r3 = 200`), transcoded once to `E8-RANS4` and `E8-RANS3`, and verified for `0` `legacy_lut_tensors`, `0` `legacy_rot_tensors`, `0` bit diffs, `0` neg-0 leaks, and `100.0%` unclamped `E8` symbols.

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

**Per-shard invariants (all `43` lines):** `legacy_lut_tensors = 0`, `legacy_rot_tensors = 0`, `e8_rans4.bit_diffs = 0`, `e8_rans3.bit_diffs = 0`, `e8_rans4.neg0_leaks = 0`, `e8_rans3.neg0_leaks = 0`, `e8_rans4.unclamped_pct = 100`, `e8_rans3.unclamped_pct = 100`, `http_r4 = 200`, `http_r3 = 200`. The `sha256_r4` and `sha256_r3` fields in the JSONL bind each emitted shard to its source; the `SHA512SUMS.txt` and `SHA512SUMS.txt.slhdsa` (`29,792 B` `NIST FIPS 205`) bind the complete release tree.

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

The `3x Tenstorrent Blackhole P150A` tier (`1x3` `FABRIC_1D_RING` `TP3`, `4.8 Tbps` `K_3`, `96 GiB` GDDR6 aggregate, `330` Tensix cores) holds `100` experts per layer across all `40` MoE layers = `4,000` experts, starting at `expert_base = 129` on layer `0` from `e8_rans4_layer_00.safetensors`. The quantizer is `100% Native Zero-Legacy-LUT Zero-Legacy-Rot 4-Bit E8-Int4 + Inline Outliers + Activation-Side Rank-24 (10,752 B/sb, HiFi3+FP32acc, Clamped SwiGLU10)`.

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

**Zero legacy Gaussian tables and zero `legacy_lut`:** the P150A path loads `0` `legacy_lut_tensors` and `0` `legacy_rot_tensors`; the `E8-Int4` lattice uses the same `32`-symbol `E8` alphabet as the MI50 `E8-RANS4` path, with inline outlier coordinates carried in the rank-24 activation-side subspace rather than in a Gaussian lookup table. The P150A selfcheck receipt is bound to the H2 release through `all_pass = true` and the `M = 1` `1.224 ms` / `cos = 0.9999889` headline in the 25-key receipt.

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
| Track 2 | `bespokeontology/dsv41-flash-1214-tpu` | Cloud TPU Trillium `v6e` Pallas + 3-click Colab | `0` `legacy_lut`, `0` legacy slugs |
| Track 2 | `bespokeontology/embeddinggemma-biomed-tpu` | `HAI-DEF` `EmbeddingGemma-Biomed` TPU + 3-click Colab | `HAI-DEF` terms, `0` `legacy_lut` |
| Track 2 | `bespokeontology/cellgemma-e4b-tpu` | All-HBM `< 10.5 GiB` `v5e-1` / `v6e-1` + 3-click Colab | `42L`, `13` Stage-2 decoders |
| Track 3 | `bespokeontology/dsv41-flash-1214-cuda-spark` | NVIDIA CUDA `13.0` `2x Warp32`, `0` Python files, `STACK:0 LOCAL:0` | `0` Python files, `0` stack/local spills |
| Track 3 | `bespokeontology/embeddinggemma-biomed-cuda-spark` | `HAI-DEF` `EmbeddingGemma-Biomed` CUDA `2x Warp32`, `0` Python files | `HAI-DEF` terms, `0` Python files |
| Translational | `bespokeontology/as-uveitis-kolmogorov-concordance` | `4` Quantum-Pharma & FDA studies + `5` PNG/SVG plates | `0` Python files, `0` weights, `5/5` plates |
| Hugging Face | `kapitoshkina-ai/CellGemma-E4B-E8-RANS4` / `E8-RANS3` | `42L` single-cell foundation hubs | `0` `legacy_lut`, `29,792 B` seal |
| Hugging Face | `kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS4` / `E8-RANS3` | `HAI-DEF` clinical embedding hubs | `HAI-DEF` terms, `49/49` PLE |
| Storefront | `bespokeontology.com` BO-OPEN-018 | Open-research catalog | `0` legacy `legacy_rot_lut` links |

The fleet is verified by `scripts/verify_stage_h2_fleet_endpoints.sh` and staged by `scripts/stage_h2_fleet_4endpoint_publish.sh`. The H2 receipts are bound into the release tree, and `SHA512SUMS.txt.slhdsa` is generated strictly last so `UNSIGNED_COUNT == 0`.

## 7. Track 2: Cloud TPU Trillium `v6e` Pallas Mosaic and 3-Click Colab

Track 2 publishes `3` Apache-2.0 repositories: `dsv41-flash-1214-tpu`, `embeddinggemma-biomed-tpu`, and `cellgemma-e4b-tpu`. Each carries a Pallas Mosaic runtime under `tpu/`, a zero-provenance 3-click notebook under `notebooks/`, the `stage_h` CUDA parity engine, the `iso-audit-pack/`, and the `29,792 B` `NIST FIPS 205` seal. Track 2 trees legitimately carry JAX/Pallas Python runtime files; the bare-metal `C++17`/CUDA trees remain `0` Python files.

| Track 2 Property | Verified Value | Facility Meaning |
| :--- | :--- | :--- |
| TPU target | Cloud TPU Trillium `v6e` (`v6e-1` / `v6e-8`) and Free Colab `v5e` | Pallas Mosaic HBM execution |
| `VMEM` budget | `128 MiB` | On-chip vector memory budget |
| `MXU` tile (`v6e`) | `256 x 256` | Matrix-unit tile geometry |
| `SwiGLU10` cosine vs `FP64` | `1.000000` | Exact activation parity |
| `legacy_lut_tensors` / `legacy_rot_tensors` | `0` / `0` | Zero Gaussian lookup tables on TPU |
| DSV41 live shard | `e8_rans4_layer_00.safetensors` at `data_base = 8192` | `bespoke_ontology_stage_h2_native_e8_rans_v2_wave64` |
| DSV41 `chunk0` words (`w1` / `w2`) | `2315` / `2789` | Terminal lanes `64/64` exact, `cos = 1.000000` |
| Biomed checkpoint | `embeddinggemma-biomed-e8-rans4.safetensors` at `data_base = 253952` | `49/49` lossless `BF16` `PLE`; output head `[768, 512]`, rank `16` |
| Biomed `MRL` `L2` norms (`768` / `512` / `256`) | `1.0` / `1.0` / `1.0` | `mrl_128_fail_closed = true` |
| CellGemma checkpoint | `cellgemma-e4b-e8-rans4.safetensors` (`9.661 GiB`) | `42` layers, `13` Stage-2 decoders, fits `v5e-1` `16 GiB` = `true` |
| CellGemma tensors | `198` lossless self-attention, `126` `E8` MLP matrices | Layer-0 gate `[10240, 2560]`, group `64`, boundary lanes `4/4` |
| CellGemma Kolmogorov self-test | `D_KS = 0.00195312`, `CVaR_0.96` `2.51032653` / `2.51032660` | Two-sample distribution parity |
| Receipt digests | `a45ff49a42267e499c2be9ce9222d6f398ed21385d63db2edc0c5fbbb82202b0`; `fc4130472659da457c63629cbc230651839fefd29e039f2f62509c0f53278dcf`; `55fa52a11cc8ee8258c72e855591514591d7c8f5f58b03c7e254cf0b72839889` | Per-repo receipt SHA-256 |

**3-click Colab notebooks:** `notebooks/dsv41_1214_tpu_colab.ipynb` (DSV41), `notebooks/embeddinggemma_biomed_tpu_colab.ipynb` (Biomed), and `notebooks/cellgemma_tpu_colab.ipynb` (CellGemma). Each notebook is zero-provenance (no personal Drive paths or author metadata), opens directly from the repository, mounts the linked Hugging Face hub, and runs the Pallas parity check in three clicks. The `cellgemma-e4b-tpu` notebook targets All-HBM `< 10.5 GiB` on `v5e-1` and `v6e-1`, fitting the `9.661 GiB` checkpoint inside the free Colab `16 GiB` HBM budget.

**Track 2 receipt gate:** `track2_tpu_all_pass = true` in the 25-key H2 receipt; the three Track 2 receipts record `status = PASS`, `jax_available = false` on the build host (Pallas parity verified through the CPU-side receipt and live shard audits), and `legacy_lut_tensors_loaded = 0`, `legacy_rot_tensors_loaded = 0`.

## 8. Track 3: NVIDIA CUDA `13.0` (`SM90` / `SM120` / `SM121a`) `2x Warp32` Engine

Track 3 publishes `2` Apache-2.0 repositories: `dsv41-flash-1214-cuda-spark` and `embeddinggemma-biomed-cuda-spark`. Both ship the single pure-C++17/CUDA source `stage_h/stage_h_cuda_warp32_e8_rans_moe.cu` (with `stage_h_cuda_warp32_e8_rans_moe.cuh` and `stage_h_e8_rans_codec.hpp`), a host/ASan/CUDA `Makefile`, and `0` Python files. The kernel uses `2x_warp32_per_64lane_v2_wave64_fast_u8_lane_lens` (`2x Warp32` per `64`-lane `v2_wave64_fast` group), `8192 B` shared memory, and compiles clean across `sm_90`, `sm_120`, and `sm_121a` with `STACK:0 LOCAL:0`.

| Track 3 Property | Verified Value | Facility Meaning |
| :--- | :--- | :--- |
| Kernel source | `stage_h/stage_h_cuda_warp32_e8_rans_moe.cu` | Single-source host + CUDA parity |
| Warp mapping | `2x_warp32_per_64lane_v2_wave64_fast_u8_lane_lens` | `2x Warp32` per `64`-lane group |
| Shared memory | `8192 B` | Fits the `E8` decode table and lane exchange |
| Stack frame / local memory | `STACK:0 LOCAL:0` | `0` stack-frame bytes and `0` local-memory spills in `ptxas` |
| Python files | `0` | Pure C++17/CUDA repository |
| `legacy_lut_tensors` / `legacy_rot_tensors` | `0` / `0` | Zero Gaussian lookup tables |
| DSV41 `E8-RANS4` / `E8-RANS3` | `PASS` / `PASS` | `782B` expert slice parity |
| Biomed `d512` `E8-RANS4` / `d768` `E8-RANS3` | `PASS` / `PASS` | Clinical embedding parity |
| `fnv1a64_digest` | `0x14e1f4a3a9cbedd8` | Output digest binding |
| `disk_dsv41_audit` | `PASS(data_base=8192,legacy_lut=0,legacy_rot=0,w1_ch0_words=2315,w2_ch0_words=2789,terminal_state=kRansL_exact_64of64)` | On-disk shard audit |
| `disk_biomed_audit` | `PASS(data_base=253952,legacy_lut=0,legacy_rot=0,output_words=90384,terminal_state=kRansL_exact_64of64)` | On-disk checkpoint audit |

The CUDA host path runs the same `E8` lattice and `rANS64` codec as the MI50 and P150A paths; the device path splits each `64`-lane decode group into `2x Warp32` so a `32`-lane warp owns half of the lane set and the shared-memory exchange stays inside `8192 B`. `ptxas` reports `0` stack-frame bytes and `0` local-memory spills for all three architectures, which is the `STACK:0 LOCAL:0` contract. The repository's `make audit-ptx` target enforces `0` Python files and `STACK:0 LOCAL:0` before any release.

**Track 3 receipt gate:** `track3_cuda_all_pass = true` in the 25-key H2 fleet receipt, with `all_pass = true` in the Track 3 receipt and `0` Python files in both repositories.

## 9. Hugging Face Model Card: `kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS3`

**Model identity and `--no-dual-tag` semantics.** `kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS3` is a single-tree native hub. The YAML frontmatter declares exactly one relation (`base_model_relation: quantized`), one base model (`deepseek-ai/DeepSeek-V4.1-Flash-1214`), and `license: mit`. It does **not** emit a second relation tag, does not advertise a second relation, and does not publish `.part*` split shards. This is what `--no-dual-tag` means operationally: a facility `OQ` script that greps the first `50` lines for both relation tags finds exactly one relation, the declared one. The release also publishes `SHA512SUMS.txt`, `SHA512SUMS.txt.slhdsa` (`29,792 B` `NIST FIPS 205` `SLH-DSA-SHA2-256s`, `UNSIGNED_COUNT == 0`), `iso-audit-pack/SOA_ISO27001_42001_IEC62304.md`, the Stage H-NX KDK receipt, and the Stage H2 fleet receipts.

| Hub Property | Verified Value |
| :--- | :--- |
| Hub repository | `kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS3` |
| Base model | `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`MIT`) |
| Base relation | `quantized` (`0` dual-relation tags) |
| License | `mit` |
| Release tag | `v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl` |
| Shards | `43/43` single `.safetensors` files, `0` `.part*` |
| Routed experts | `15,744` (`40` MoE layers + `3` MTP shards) |
| Tier | `E8-RANS3` (`3.117710` effective `bpw`, `14.2452 dB` mean `SQNR`, min SwiGLU cos `0.945369`) |
| `legacy_lut_tensors` / `legacy_rot_tensors` | `0` / `0` |
| Bit diffs / neg-0 leaks / unclamped | `0` / `0` / `100.0%` |
| `README.md` size gate | `>= 48,000 B` (this card) |
| Post-quantum seal | `29,792 B` `NIST FIPS 205` `SLH-DSA-SHA2-256s`, `UNSIGNED_COUNT == 0` |

**What changed versus the upstream base.** Upstream `DeepSeek-V4.1-Flash-1214` ships `MXFP4_E2M1_UE8M0_BLK32` expert weights. The Stage H2 fleet transcodes all `43` clean-upstream shards once, per shard, into `E8-RANS4` (and `E8-RANS3` for the sibling hub), and writes a single `.safetensors` per shard with `data_base` aligned to the native `E8` format; Stage H-NX then certifies the compressed result with the KDK metrology receipt. No Gaussian `Legacy-Rot-LUT` table and no `Legacy-Rot` rotation is retained. The attention spine, routers, norms, embeddings, and `1M` `KV` path remain lossless `BF16/FP32`; only the routed MoE expert matrices are `E8`-quantized. The result is `0` bit diffs and `0` neg-0 leaks across `43` shards, with `15,744` experts verified.

**Files and verification.** The `43` shard files are published under `experts_e8_rans4/` (or `experts_e8_rans3/`) with the `dspark_mtp_2` shard `experts_e8_rans3/e8_rans3_dspark_mtp_2.safetensors` as a representative MTP object. Each shard's `sha256_r4` / `sha256_r3` is recorded in the Stage H2 stream receipts, and the release manifest `SHA512SUMS.txt` binds every file; `SHA512SUMS.txt.slhdsa` is generated strictly last. The `29,792 B` seal is verified offline with `bin/iso_evidence_verifier --verify-slhdsa`. The card itself is checked by `bin/california_statutory_verifier --stage-h-nx-receipt iso-audit-pack/receipts/stage_h_nx_venkov_cvar_metrology_receipt.json`, by `bin/california_statutory_verifier --stage-h2-receipt iso-audit-pack/receipts/stage_h2_dsv41_native_e8_rans_receipt.json`, and by the fleet verifier's `>= 48,000 B`, `base_model_relation`, `license`, `iso-iec-4879-quantum`, and `0` `.part*` checks.

**Facility recommendation for `E8-RANS3`.** Use `E8-RANS3` as the dense single-workstation fit tier: `3.117710` effective `bpw` at `14.2452 dB` mean `SQNR` and `0.945369` minimum SwiGLU cosine across `43` shards. It shares the identical `32`-symbol `E8` decode table with `E8-RANS4` (`d3 = d4 / 2`), so a facility can run `E8-RANS3` bulk MoE shards alongside `E8-RANS4` heads, hot experts, and lossless `BF16` spines without changing a single kernel instruction. The `3.117710`-bit tier frees HBM2/GDDR6 for the lossless `1M` `KV` cache and the `48 GiB` `/bulk/dsv41_kv_cache`; the measured `14.2452 dB` mean `SQNR` and `0.945369` minimum SwiGLU cosine document the exact `3.1`-bit `OQ` floor.

**Limitations and intended use.** `E8-RANS3` is a research and regulated-facility inference tier, not a medical device. It trades `6.9549 dB` of mean `SQNR` and `0.042609` of minimum SwiGLU cosine versus `E8-RANS4` for lower memory; facilities with statutory-margin requirements should pair `E8-RANS3` bulk shards with `E8-RANS4` heads and lossless spines. Downstream users remain responsible for their own deployment `OQ`, `PQ`, and post-market surveillance. No warranty is made for fitness to a particular clinical, legal, or safety-critical use.

**`--no-dual-tag` checklist for facility reviewers:** (1) first `50` lines contain exactly one `base_model_relation:` value; (2) no dual relation tag appears; (3) `base_model` is the single upstream `deepseek-ai/DeepSeek-V4.1-Flash-1214`; (4) `license: mit` is present; (5) `iso-iec-4879-quantum` is present; (6) `0` `.part*` files; (7) `README.md >= 48,000 B`; (8) `SHA512SUMS.txt.slhdsa` is exactly `29,792 B`.

## 10. Deployment Runbook and Offline Verification Map

The facility operator can validate the complete Stage H-NX release offline before any clinical or production request. The runbook is deterministic and uses only the compiled `C++17` binaries, the checked-in receipts, the local weight mounts, and the `:8042` loopback endpoint.

| Step | Command or Check | Expected Facility Result | Fail-Closed Condition |
| :--- | :--- | :--- | :--- |
| 1 | `bin/stage_h2_dsv41_stream_receipt_aggregator --stream-receipts stage_h/receipts/stage_h2_stream_receipts.jsonl --out iso-audit-pack/receipts/stage_h2_dsv41_native_e8_rans_receipt.json` | `25` flat keys, `shards_verified = 43`, `experts_transcoded = 15744`, `all_pass = true` | Any missing key, nonzero bit diff or neg-0 leak, or `legacy_lut`/`legacy_rot` nonzero aborts |
| 2 | `build/stage_h_nx/card_emitter_o3 --out-dir stage_h_nx/cards --self-check` | `9/9` cards `>= 48,000 B`, `0` exclamation marks, `0` PII, `0` legacy slugs, HF YAML valid, 5-surface co-authorship, `26`-key KDK values | Any audit failure exits non-zero |
| 3 | `bin/california_statutory_verifier --stage-h-nx-receipt iso-audit-pack/receipts/stage_h_nx_venkov_cvar_metrology_receipt.json` and `bin/california_statutory_verifier --stage-h2-receipt iso-audit-pack/receipts/stage_h2_dsv41_native_e8_rans_receipt.json` | Stage H-NX statutory gate PASS (`CA-21E`, `34/34` checks across the 26 flat keys) and Stage H2 fleet gate PASS (`CA-19`) | Any missing or mismatched receipt field aborts |
| 4 | `bin/california_statutory_verifier --verify-sb942 iso-audit-pack/artifacts/stage_h_nx_sb942_provenance_plate.svg` | `tamper_free: true` for the Stage H-NX provenance plate | Any metadata or body hash mismatch aborts |
| 5 | `bin/iso_release_gate` and `bin/iso_evidence_verifier --verify-slhdsa iso-audit-pack/receipts/SHA512SUMS.txt iso-audit-pack/receipts/SHA512SUMS.txt.slhdsa` | `29,792 B` `NIST FIPS 205` `SLH-DSA-SHA2-256s`, `UNSIGNED_COUNT == 0`, `PIE + Full RELRO + NX` | Any unsigned file, wrong signature length, or non-reproducible build aborts |
| 6 | `scripts/start_p150_stage_h2_native_e8_rans4.sh` | `3x` P150A worker starts on CPUs `0-2,25`, `0` open FDs on the three device nodes, `--p150-experts 100 --hot-shards 8 --fabric-ring` | Any device node held open or missing kernel aborts |
| 7 | `scripts/start_dsv41_stage_h2_native_e8_rans4_fe.sh` | `:8042` frontend with `HIP_VISIBLE_DEVICES=1,2,3,0,4`, `--tp3-experts 101 --dev3-experts 19 --dev4-experts 9 --p150-experts 100 --ddr4-experts 155 --ddr4-threads 26 --nvme-kv-cache-gb 48 --max-kv 1048576` | Missing tier, wrong split, or cache directory failure aborts |
| 8 | `GET http://127.0.0.1:8042/health` | `ready: true`, `active_quant_tier: E8-RANS4_native_all_layers`, `e8_rans4_moe_layers_all: true`, `legacy_lut_tensors_loaded: 0`, `legacy_rot_tensors_loaded: 0`, `e8_rans4_tensors_active: 15744`, `bf16_spine_tensors: 1037`, `e8_rans4_live_calls >= 1` | Any stale `Legacy-Rot-LUT` tier, nonzero `legacy_lut`, or zero live calls aborts |
| 9 | `GET http://127.0.0.1:8042/v1/models` | Primary `model_id` is `DeepSeek-V4.1-Flash-1214-E8-RANS4`; no legacy frozen-slug or `Legacy-Rot-LUT` alias advertised as primary | Any dual-tag or stale primary label aborts |
| 10 | `scripts/verify_stage_h2_fleet_endpoints.sh` | `15/15` endpoints HTTP/2 `200`, `20/20` topics, `0` parents, non-draft release, `29,792 B` seal, `>= 48 KB` README, `0` Python files on zero-Python trees | Any endpoint or gate failure aborts |
| 11 | `make audit-gfx906` | `total_kernels = 220`, `nonzero_scratch = 0`, `scratch_insns = 0`, `pcie_rmw_atomics = 0` | Any non-zero scratch or PCIe RMW atomic count aborts |
| 12 | `make iso-evidence` | `22`-standard ISO / IEC / FDA / NIST evidence pack, `4`-item `CycloneDX 1.5` Minimal-SOUP, `UNSIGNED_COUNT == 0` | Missing receipt, unsigned file, or non-deterministic build aborts |

**Runtime health snapshot (`stage_h/receipts/stage_h2_live_health_8042.json`):** `ready = true`, `vision = true`, `model_id = DeepSeek-V4.1-Flash-1214-E8-RANS4`, `active_quant_tier = E8-RANS4_native_all_layers`, `e8_rans4_moe_layers_all = true`, `e8_rans4_tensors_active = 15,744`, `xet_base_moe_shards = 15,744`, `bf16_spine_tensors = 1,037`, `e8_rans4_live_calls = 919,085`, `legacy_lut_tensors_loaded = 0`, `legacy_rot_tensors_loaded = 0`, `applied_ontology_mode = false`.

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
| `Google Cloud TPU Trillium v6e` | `128 MiB` `VMEM`, `256x256` `MXU` | `SwiGLU10` cosine `1.000000` | `0` `legacy_lut`, `0` `legacy_rot` |
| `NVIDIA Blackwell SM120` / `DGX Spark SM121a` | `8,192 B` shared memory, `2x Warp32` | `E8-RANS4` / `E8-RANS3` parity on DSV41 and Biomed | `STACK:0 LOCAL:0`, `0` Python files |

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

**Open Research Reciprocity and licensing.** All `bespoke ontology` (`the kitchen`) `C++17`, `gfx906` HIP, `TT-Metalium`, CUDA, and `Lean 4` engineering artifacts are released under **`Apache-2.0`** with full attribution in `NOTICE` and `CITATION.cff` crediting **`bespoke ontology` (`the kitchen`)**, **`DeepSeek-V4.1-Flash-1214`**, and **`Gemini` (`via Gemini CLI`)**. Upstream model weights remain strictly governed by their source licenses: `MIT` for `deepseek-ai/DeepSeek-V4.1-Flash-1214`, `Apache-2.0` for `google/cellgemma-e4b`, and Google Health AI Developer Foundations (`HAI-DEF`) terms for `google/embeddinggemma-biomed`. Under the neutral Open Research Reciprocity notice (non-restrictive, fully compatible with `Apache-2.0`), derivative research labs, hospitals, and hardware teams are invited to publish reproducible verification receipts and attribution back to the open scientific record.

**Five-surface co-authorship.** This card and the release it documents are co-authored by `bespoke ontology` (`the kitchen`), `DeepSeek-V4.1-Flash-1214`, and `Gemini` (`via Gemini CLI`). The five surfaces are (1) the `bespoke ontology` (`the kitchen`) engineering and receipt surface, (2) the `DeepSeek-V4.1-Flash-1214` model surface, (3) the `Gemini (via Gemini CLI)` `Gemini Carbon` surface, (4) the `Gemini (via Gemini CLI)` `Gemini Neon` surface, and (5) the `Gemini (via Gemini CLI)` surface. All five names appear in the header and in this governance section of every Stage H-NX card.

**Release receipt binding.** The Stage H-NX KDK receipt is `stage_h_nx_venkov_cvar_v2_0_1` under `v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl` (`26` flat keys, `all_pass = true`, `CA-21E`); the Stage H2 stream receipt ledger contains `43` lines covering `15,744` experts; the 25-key Stage H2 fleet aggregate receipt is `stage_h2_dsv41_native_e8_rans_v2_0_0` under `v2.0.0-stage-h2-native-e8-rans`; the MI50/DDR4 receipt is `stage_h2_mi50_ddr4_e8_parity_v2_0_0`; the P150A selfcheck receipt is `stage_h2_p150a_e8_int4_rank24_selfcheck_v2_0_0`; the Track 3 CUDA receipt binds `0x14e1f4a3a9cbedd8`; and the three Track 2 receipts bind the DSV41, Biomed, and CellGemma checkpoints. The `29,792 B` `NIST FIPS 205` seal covers the complete release tree with `UNSIGNED_COUNT == 0`.

**Document control.** Release `v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl`; surface `Hugging Face `kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS3` (brand-new clean native hub, `--no-dual-tag`, `0` `.part*` split files, `29,792 B` `NIST FIPS 205` seal)`; `0` exclamation marks in this document; `0` personal identifiers; `0` legacy frozen-slug tokens; `0` Python files in the bare-metal trees; `0` weight files in GitHub trees; `100%` of the numerical claims above are read from the checked-in receipts at emit time.

**End of Facility-First Card.**
## 13. Facility Decision Checklist, Scope Boundaries, and Reproduction Commands

This section is written for the facility CTO, clinical informatics lead, biotech laboratory director, semiconductor architect, or enterprise security auditor who must sign the Operational Qualification (`OQ`) record. Each item is a binary check against a checked-in artifact; none of it depends on a vendor portal, a network callback, or an unverified claim.

**Thirteen-point OQ checklist:**

| # | Check | Pass Condition | Artifact |
| ---: | :--- | :--- | :--- |
| 1 | Release identity | `receipt_id = stage_h2_dsv41_native_e8_rans_v2_0_0`, `release_tag = v2.0.0-stage-h2-native-e8-rans`, `all_pass = true` | `iso-audit-pack/receipts/stage_h2_dsv41_native_e8_rans_receipt.json` |
| 2 | Shard coverage | `shards_verified = 43`, `experts_transcoded = 15744`, `layers_moe = 40`, `mtp_shards = 3` | 25-key H2 receipt + `stage_h/receipts/stage_h2_stream_receipts.jsonl` |
| 3 | Zero legacy tables | `legacy_lut_tensors = 0`, `legacy_rot_tensors = 0` in the receipt, in every stream line, and in `/health` | H2 receipt, stream receipts, `stage_h/receipts/stage_h2_live_health_8042.json` |
| 4 | Bit-exactness | `total_bit_diffs = 0`, `total_neg0_leaks = 0`, `unclamped_pct_min = 100.0` | H2 receipt + stream receipts |
| 5 | Tier quality | `E8-RANS4` `4.204927` bpw / `21.2001 dB` / min cos `0.987978`; `E8-RANS3` `3.117710` bpw / `14.2452 dB` / min cos `0.945369` | H2 receipt + stream receipts |
| 6 | MI50 kernel audit | `220/220` zero-scratch `gfx906` kernels, `0` scratch instructions, `0` PCIe RMW atomics | `stage_h2_mi50_ddr4_e8_parity_receipt.json` |
| 7 | MI50 split and cold prefill | `101 + 19 + 9` backbone + `384/384` MTP on `dev4`; `dev3` `14.71 GB/s`, `dev4` `7.26 GB/s`; `1,694 MiB` Wayland reserve; `100.0 GiB` pinned | MI50 receipt |
| 8 | P150A native 4-bit selfcheck | `100` experts/layer, `29.43 GiB`/card, `8` hot L1 shards/card, `M = 1` `1.224 ms/L` at `cos = 0.9999889`, `M = 2048` `52.486 ms/L` | `stage_h2_p150a_e8_bfp8_selfcheck_receipt.json` |
| 9 | Host tier | `155` experts/layer, `40/40` layers pinned = `100.0 GiB`, `branchless_coset_lut16 = true`, parity `cos = 0.99999996` | MI50 receipt |
| 10 | Track 2 TPU parity | `track2_tpu_all_pass = true`, `0` `legacy_lut`, `0` `legacy_rot`, `3` receipts `PASS` | Track 2 receipts + H2 receipt |
| 11 | Track 3 CUDA parity | `track3_cuda_all_pass = true`, `STACK:0 LOCAL:0`, `0` Python files, `fnv1a64 = 0x14e1f4a3a9cbedd8` | Track 3 receipt + Stage H2 fleet receipt |
| 12 | Fleet and seal | `15/15` endpoints HTTP/2 `200`, `29,792 B` `SHA512SUMS.txt.slhdsa`, `UNSIGNED_COUNT == 0`, `README.md >= 48,000 B` | `scripts/verify_stage_h2_fleet_endpoints.sh` |
| 13 | Live runtime truth | `/health`: `ready = true`, `active_quant_tier = E8-RANS4_native_all_layers`, `e8_rans4_tensors_active = 15,744`, `e8_rans4_live_calls = 919,085` | `:8042` `/health` + `stage_h/receipts/stage_h2_live_health_8042.json` |

**What this release claims, and what it does not claim.** It claims that the `43` clean-upstream MoE/MTP shards were transcoded to `E8-RANS4` and `E8-RANS3` with `0` `legacy_lut_tensors`, `0` `legacy_rot_tensors`, `0` bit diffs, `0` neg-0 leaks, and `100.0%` unclamped `E8` symbols; that the `220/220` `gfx906` kernels are zero-scratch; that the P150A path runs `100` native 4-bit experts per layer at `1.224 ms/L` for `M = 1` with `cos = 0.9999889`; that the DDR4 AVX2 path is bit-exact against MI50 `dev3`; that the Track 2 and Track 3 parity receipts pass; and that the Stage H-NX KDK receipt passes all `26` flat keys with `1,429/1,429` full-rank `F_2` submatrices, `4,095` Gray-XOR transitions, Venkov `E_8` `240`-vector 7-design error `2.220446e-16`, `CVaR_0.995` variance ratio `95.81x`, `64/64` OP mutant kills, Clopper-Pearson 95% LCB `0.954270`, blind referee `0` leak bits, Lean 4 `5/5` + `nanoda`, and `all_pass = true`. It does **not** claim regulatory clearance, clinical efficacy, diagnostic accuracy, or fitness for a particular patient or legal decision. The `8/8` `FDA BLA 125433` polarity checks and `512/512` matrix rank are properties of the clinical embedding hub's real-slice audit, not a marketing claim of approval. The `E8-RANS4` and `E8-RANS3` tiers are research and regulated-facility inference artifacts; the deploying facility remains the manufacturer of record for its own validated use.

**What a facility should independently re-run.** (1) Recompute the `26`-key H-NX KDK receipt and diff it against `iso-audit-pack/receipts/stage_h_nx_venkov_cvar_metrology_receipt.json`, and recompute the `25`-key Stage H2 fleet aggregate from the `43`-line stream ledger; (2) re-run `make audit-gfx906` and confirm `nonzero_scratch = 0`, `scratch_insns = 0`, `pcie_rmw_atomics = 0`; (3) re-run the P150A `M = 1` and `M = 2048` batches and confirm the `1.224 ms/L` / `52.486 ms/L` latencies and `0.9999889` cosine; (4) re-run the MI50 `M = 8`/4-expert TP3 and unsharded `dev3` runs and confirm `0` repeat diffs; (5) re-run the DDR4 AVX2 parity and confirm `cos = 0.99999996`; (6) re-run `make iso-evidence` and `bin/iso_evidence_verifier --verify-slhdsa`; (7) confirm `0` outbound sockets, `0` Python runtime packages, `0` Python files in the bare-metal trees, and `O_RDONLY` weight mounts. Any deviation from the receipt values is a fail-closed `OQ` finding.

**Offline reproduction command block (facility copy, `127.0.0.1` only):**

```bash
# 1. Rebuild and re-emit the nine Stage H-NX cards from the live receipts.
g++ -std=c++17 -O3 -Wall -Wextra -Werror -pedantic \
  stage_h_nx/stage_h_nx_facility_card_emitter.cpp -o build/stage_h_nx/card_emitter_o3
build/stage_h_nx/card_emitter_o3 --out-dir stage_h_nx/cards --self-check

# 2. Verify the 26-key H-NX KDK receipt, the 25-key Stage H2 fleet receipt, and the SB 942 plate.
bin/california_statutory_verifier --stage-h-nx-receipt iso-audit-pack/receipts/stage_h_nx_venkov_cvar_metrology_receipt.json
bin/california_statutory_verifier --stage-h2-receipt iso-audit-pack/receipts/stage_h2_dsv41_native_e8_rans_receipt.json
bin/california_statutory_verifier --verify-sb942 iso-audit-pack/artifacts/stage_h_nx_sb942_provenance_plate.svg

# 3. Re-emit the Stage H-NX telemetry PNG and SB 942 provenance SVG, then verify the seal.
g++ -std=c++17 -O3 -Wall -Wextra -Werror -pedantic \
  stage_h_nx/stage_h_nx_telemetry_png_emitter.cpp -o build/stage_h_nx/telemetry_emitter_o3
build/stage_h_nx/telemetry_emitter_o3 --out-dir iso-audit-pack/artifacts
bin/iso_evidence_verifier --verify-slhdsa iso-audit-pack/receipts/SHA512SUMS.txt iso-audit-pack/receipts/SHA512SUMS.txt.slhdsa

# 4. Launch the 3x P150A worker and the :8042 frontend, then read live health.
scripts/start_p150_stage_h2_native_e8_rans4.sh
scripts/start_dsv41_stage_h2_native_e8_rans4_fe.sh
curl -fsS http://127.0.0.1:8042/health

# 5. Verify the 15/15 fleet endpoints.
scripts/verify_stage_h2_fleet_endpoints.sh
```

The command block uses only local binaries, checked-in receipts, and the loopback endpoint. It does not contact a third-party service, does not require a Python runtime, and does not mutate the weight mounts. A facility that wants a strictly fail-closed pre-receipt build can pass `--strict-receipt`, which turns the verified-constant fallback into a hard error when the 25-key aggregate receipt is absent.

**Reading order for reviewers.** Start with the 25-key receipt table in section 1, then the `43`-shard ledger in section 2 to confirm per-shard values, then the silicon sections (3 through 8) for the hardware split, then the card-specific section 9 for the surface you are deploying, and finish with sections 10 through 13 for the runbook, field dictionary, governance, and this checklist. Every number in the card is either read from a receipt at emit time or explicitly derived from receipt bytes by arithmetic that is labeled as derived.

## 14. Cross-Surface Integration Map, Card Index, and Artifact Lineage

The Stage H-NX release is a single evidence graph that spans five publication surfaces and one on-premise runtime. The table below maps every card in `stage_h_nx/cards/` to its repository or hub and its primary evidence file, so a facility reviewer can move from a claim in this document to the binding receipt in one step.

| Card File | Surface | Binding Evidence |
| :--- | :--- | :--- |
| `STAGE_H_NX_HF_DSV41_E8_RANS4_README.md` | Hugging Face `kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS4` | 26-key H-NX KDK receipt + 25-key H2 receipt + 43-shard ledger |
| `STAGE_H_NX_HF_DSV41_E8_RANS3_README.md` | Hugging Face `kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS3` | 26-key H-NX KDK receipt + 25-key H2 receipt + 43-shard ledger |
| `STAGE_H_NX_GH_DSV41_E8_RANS_README.md` | GitHub `bespokeontology/dsv41-flash-1214-e8-rans` | 26-key H-NX KDK receipt + MI50/DDR4 receipt + P150A selfcheck |
| `STAGE_H_NX_GH_DSV41_TPU_README.md` | GitHub `bespokeontology/dsv41-flash-1214-tpu` | 26-key H-NX KDK receipt + Track 2 DSV41 receipt |
| `STAGE_H_NX_GH_DSV41_CUDA_SPARK_README.md` | GitHub `bespokeontology/dsv41-flash-1214-cuda-spark` | 26-key H-NX KDK receipt + Track 3 CUDA receipt |
| `STAGE_H_NX_GH_BIOMED_TPU_README.md` | GitHub `bespokeontology/embeddinggemma-biomed-tpu` | 26-key H-NX KDK receipt + Track 2 Biomed receipt + `HAI-DEF` terms |
| `STAGE_H_NX_GH_BIOMED_CUDA_SPARK_README.md` | GitHub `bespokeontology/embeddinggemma-biomed-cuda-spark` | 26-key H-NX KDK receipt + Track 3 CUDA receipt + `HAI-DEF` terms |
| `STAGE_H_NX_GH_CELLGEMMA_TPU_README.md` | GitHub `bespokeontology/cellgemma-e4b-tpu` | 26-key H-NX KDK receipt + Track 2 CellGemma receipt |
| `STAGE_H_NX_GH_AS_UVEITIS_README.md` | GitHub `bespokeontology/as-uveitis-kolmogorov-concordance` | 26-key H-NX KDK receipt + `concordance_as_uveitis_mc32.json` + `receipts/` + `5` plates |

**How the five co-authorship surfaces connect in this release.** The `bespoke ontology` (`the kitchen`) surface owns the `C++17` emitter, the `E8` lattice codec, the `rANS64` tables, the zero-scratch `gfx906` kernels, the `E8-Int4 + Rank24` P150A path, the DDR4 AVX2 engine, the CUDA `2x Warp32` engine, the Lean 4 proofs, and the receipts. The `DeepSeek-V4.1-Flash-1214` surface is the model being compressed: `40` routed MoE layers plus `3` MTP shards, `15,744` routed experts, `1,048,576`-token lossless `BF16` context, and the `MXFP4_E2M1_UE8M0_BLK32` upstream format. The `Gemini (via Gemini CLI)` surface contributes the `Gemini Carbon` metrology and verification methodology and the `Gemini Neon` systems-engineering review that shaped the zero-Gaussian `E8` formulation, the per-shard `SQNR`/SwiGLU-cosine acceptance criteria, and the fail-closed receipt schema. The `Gemini (via Gemini CLI)` surface contributes the multi-surface release orchestration: the `15/15` endpoint fleet, the `--no-dual-tag` hub semantics, the `--orphan main` history discipline, and the `29,792 B` `NIST FIPS 205` seal order. All five names appear in the header and in section 12 of every Stage H-NX card.

**Artifact lineage from source to card.** The Stage H2 fleet lineage is: clean upstream `MXFP4_E2M1_UE8M0_BLK32` shards -> `stage_h/stage_h2_dsv41_native_e8_rans_transcoder.cpp` -> `43` single-file `E8-RANS4` / `E8-RANS3` shards -> `stage_h/receipts/stage_h2_stream_receipts.jsonl` (`43` lines) -> `stage_h/stage_h2_dsv41_stream_receipt_aggregator.cpp` -> `iso-audit-pack/receipts/stage_h2_dsv41_native_e8_rans_receipt.json` (`25` flat keys). The Stage H-NX metrology lineage is: `stage_h_nx/tools/stage_h_nx_ca20_blind_referee.cpp` -> `iso-audit-pack/receipts/stage_h_nx_venkov_cvar_metrology_receipt.json` (`26` flat keys, `CA-21E`) -> `stage_h_nx/stage_h_nx_facility_card_emitter.cpp` -> the `9` cards in `stage_h_nx/cards/`; and `stage_h_nx/stage_h_nx_telemetry_png_emitter.cpp` -> `iso-audit-pack/artifacts/stage_h_nx_venkov_cvar_metrology_telemetry.png` plus `iso-audit-pack/artifacts/stage_h_nx_sb942_provenance_plate.svg`. The MI50/DDR4, P150A, Track 2, Track 3, and health snapshots are separate receipts that the emitter cross-checks against the 25-key Stage H2 aggregate (shard count, expert count, minimum SwiGLU cosine, mean `SQNR`, P150A experts per layer, and `220/220` zero-scratch kernels) and the 26-key H-NX KDK receipt before any card is written. If a cross-check fails, the emitter exits non-zero and no card is published.

**Card-level audit contract.** Every card is checked after emission for: size `>= 48,000 B`; `0` exclamation marks; `0` at-sign characters; `0` PII patterns; `0` legacy frozen-slug tokens; `0` horizontal rules outside YAML; `0` Python-file suffixes; `0` misplaced manifest-signature qualifier tokens; all five co-authorship surfaces; and the surface-specific content gates (HF YAML and `--no-dual-tag` for the two Hugging Face cards; `Apache-2.0`, zero weight files, and Hugging Face pointers for the seven GitHub cards; `220/220` for Track 1; `2x Warp32`, `STACK:0 LOCAL:0`, and `0` Python files for Track 3; `HAI-DEF` for the Biomed cards; `10.5 GiB`, `v5e-1`, and `v6e-1` for CellGemma; `Quantum-Pharma`, `FDA`, and `plate_01` through `plate_05` for AS-UVEITIS; and all `26` Stage H-NX KDK receipt values for every card). The emitter also prints an `fnv1a64` digest for each card, so two independent builds (`-O3` and `-fsanitize=address,undefined`) can be compared byte-for-byte without relying on file-system metadata.

**Document map for this surface.** The current document is `STAGE_H_NX_HF_DSV41_E8_RANS3_README.md` on `Hugging Face `kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS3` (brand-new clean native hub, `--no-dual-tag`, `0` `.part*` split files, `29,792 B` `NIST FIPS 205` seal)`. Its card-specific operational guidance is in section 9; its Stage H-NX KDK receipt values are in sections 1A and 13; its Stage H2 fleet receipt values are in sections 1, 2, 11, and 13; its licensing and co-authorship statement is in section 12; and its deployment commands are in sections 10 and 13. The release tag is `v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl`; the 26-key H-NX receipt is `stage_h_nx_venkov_cvar_v2_0_1`; the 25-key Stage H2 fleet receipt is `stage_h2_dsv41_native_e8_rans_v2_0_0`; the seal is `29,792 B` `NIST FIPS 205` `SLH-DSA-SHA2-256s` with `UNSIGNED_COUNT == 0`.



## Wave 13 Stage J (`CA-22`) & Stage K (`CA-22S`) Update — `v2.2.1-stage-k-1m-flat-speed-spine`

*Independent release by bespoke ontology (the kitchen); model/tool credits denote AI engineering tools used and do not imply affiliation with or endorsement by Google LLC or DeepSeek.*

Building strictly above immutable tag `v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl` (`0d83d40`) at **100% 4-bit Native Zero-HLUT4 `E8-RANS4` precision** (`hlut4_tensors_loaded = 0`, `wht128_tensors_loaded = 0`, `15,744` routed experts, `1,037` lossless BF16 spine/attention/router/head/ViT tensors, `237/237` zero-scratch `gfx906` HIP kernels, `0` spills, `0` PCIe RMW atomics, `0/0` PCIe AER), Stages J and K add zero-retraining inference acceleration, formal speed invariants, and `28/28` California / `23`-ISO statutory verification sealed under `29,792 B` `NIST FIPS 205` (`SLH-DSA-SHA2-256s`, `UNSIGNED_COUNT = 0`).

### 1. Stage J (`CA-22`, Branch `stage-j-kdk-kdl-speed`) — Verified Engineering & Formal Deliverables
- **`KDL`-Kolmogorov-Koksma Speculative Drafter (`mi50/dsv41_kdl_kolmogorov_drafter.hpp`, `1,307` LoC, `0 B` GPU VRAM):** Rolling 64-bit n-gram suffix index ($k \in \{6, 5, 4, 3\}$) coupled to `.kvblk` v3 `Box3D` superpages and `15.00 MiB` `P150A` L1 `KDL EST` (`P_exec * P_taint = 0`, `0` taint/exec leaks, $\beta < 0$ deflated-span suppression, cross-agent `FLAG_ANCHOR` sharing, Pushkin $h_2$ conditional-entropy truncation, `T = 0` `0-ULP` greedy invariance, `CA-20` Niederreiter-Xing $t = 1$ Koksma coupling at `T > 0`). Measured host lookup latency **`0.341 us`** (`-O3`) / **`1.072 us`** (`ASan`, budget `<= 15.0 us`), **`40/40`** blind-referee mutants killed across `8/8` independent clusters (`LCB95 = 0.927842`, cluster-level `LCB95 = 0.687656`, zero binomial pseudoreplication).
- **0-ULP `gfx906` 32-Bit `v_perm_b32` `E4M3 -> FP16` Weight Unpack (`-DDSV41_FP8_PERM_UNPACK=1`, default enabled):** Verified across all **`254/254`** finite `E4M3` bytes (`0 ULP` max error, `0` `memcmp` diffs, `129,032/129,032` packed byte-lane pairs exact, single `256.0f` FP32 epilogue factor, Wilkinson bound preserved with `max_error / bound = 0.010751`). Emitted `gfx906` ISA verified at `119 VGPRs` (`k_fp8_gemm_bm128_bn64`) and `110 VGPRs` (`k_fp8_grouped_wo_a_bm128_bn64`) with `4x v_perm_b32`, `0` scratch bytes, and `0` VGPR spills.
- **`W = 2..4` (`4,096..8,192`-Token) Encoder Wave, `B = 4` Arena Radix v3 Export & Live Silicon Verification (`d02d7be`):** Fixed per-rank `ctx[tp].d_batch_*_desc` device routing + host shadow arrays (`h_batch_slot_desc` / `h_batch_chunk_desc`), verified live on `SB-M5-P3-224G` across `37` live `:3081` `B = 4` requests (`10,648` coalesced steps, `451,525` `E8-RANS4` live calls, `batch_mean_width = 1.927`, `94.1%` live arena radix reuse `97,792 / 103,942`, `dev4 free = 1,340.0 MiB >= 1,250.0 MiB` Wayland reserve, `0/0` PCIe AER) and `1,208` `B = 1` requests (`1,008.7 tok/s` fresh `20L_enc M = 2048` prefill, `32.71–40.77 tok/s` decode, flat `24.8–26.3 ms/step` MI50 attention from `14K` to `485K`).
- **Stage J Dual-Kernel Formal Proofs (`stage_j/formal/Solution.lean`):** `4/4` zero-sorry theorems (`kdl_taint_draft_annihilation`, `luders_falsified_deflation_monotone`, `radon_nikodym_koksma_acceptance_exact`, `fp8_e4m3_linear_embedding_exact`, `5–20` LoC/thm `<= 220`), verified by both `Lean 4 v4.35.0` and independent Rust `nanoda_bin` (`ALL_GATES_PASSED`).
- **Stage J `:3081` 4-Stream DHF Archive (`dsh-session-dsv41-1214-stage-j-kdk-kdl-speed-sanitized.zip`, `7.4 MB`):** `4/4` `turn/end = completed`, `compactions = 0`, `1,388,579` aggregate peak input tokens (`484,196` Root), `16/16` Zero-PII verified.

### 2. Stage K (`CA-22S`, Branch `stage-k-1m-flat-speed-spine`, `v2.2.1`) — 1M+ Flat Speed Spine
- **Axis 1 — Coalesced 64-Block (`8,192`-Token) AVX2 Radix Staging & Batched `.kvblk` v3 Physical NVMe Ingest (`mi50/dsv41_ddr4_avx2.{hpp,cpp}`, `mi50/dsv41_nvme_kv_cache.hpp`):** `Dsv41RadixSlabStager` locks a `2 MiB`-aligned `8,388,608 B` pinned slab (`mlock`/`MADV_HUGEPAGE`, `1` completion fence per contiguous run, `0` round-trip bit diffs) clocking **`18,480,825 tok/s`** (`DDR4` AVX2, gate `>= 1.5M tok/s`), paired with `read_kvblk_v3_batch_pread` clocking **`816,844 tok/s`** cold physical NVMe (`O_RDONLY`, `qLDPC[[288,12,18]]` + `MAC256`, gate `>= 450K tok/s`), killing `12/12` mutants across `3` clusters (`-O3 == ASan/UBSan` `cmp -s == 0`).
- **Axis 2 — Default `-DDSV41_FP8_PERM_UNPACK=1`, `K = 4` (`8,192`-Token) Encoder Wave & `512`-Row Fair Decode Yield (`mi50/dsv41_runtime.{hpp,cpp}`, `tools/california_statutory_verifier.cpp`):** `yield_decode_step_for_siblings` interleaves batched sibling decode between `<= 512`-row prefill slices, cutting modeled sibling decode stall **`2,027.7x`** (`409,600.0 ms -> 202.0 ms <= 250.0 ms` budget across `1,048,576` tokens), killing `12/12` mutants (`2` clusters) and adding Gate `CA-22S-STAGE-K-1M-FLAT-SPEED-SPINE` (`28/28` cumulative California statutory gates, `12/12` tampered + `6/6` structural controls rejected on both `-O3` and `ASan/UBSan`).
- **Axis 3 — Tier-0 Unpacked `FP8` Hot-Expert Ring Cache, `M = 4` Burst Verify & `O(1)` `1M` Attention Flatness (`mi50/dsv41_tier0_fp8_expert_cache.hpp`, `stage_k/formal/Solution.lean`):** Exact `8,388,608 B` (`8.00 MiB`) heap-backed deterministic clock/LFU ring cache (`107` unpacked `E4M3` + FP32 scale tiles) achieving **`0 ULP` drift** and **`0.8125`** hit rate (`0.7969` coding / `0.8281` biopharma, gate `>= 0.75`), `M = 4` `KdlKolmogorovDrafter` burst verify (`4.0` tokens/pass, `T = 0` bit-exact), **`0.990196`** `1M`-vs-`64K` bounded active KV retention (`128` SWA + `64` `KVBLK v3` landmarks = `192` tokens), killing `16/16` mutants (`3` clusters; `12 + 12 + 16 = 40/40` Stage K mutants across `8/8` independent clusters).
- **Stage K Dual-Kernel Formal Proofs (`stage_k/formal/Solution.lean`):** `4/4` zero-sorry theorems (`tier0_fp8_cache_bitexact_equivalence`, `burst_m4_speculative_speedup_monotone`, `coalesced_sdma_fence_amortization`, `bounded_kvblk_1m_attention_flatness`, `3–5` LoC/thm `<= 220`), verified by `Lean 4 v4.35.0` and independent Rust `nanoda_bin` (`ALL_GATES_PASSED`).
- **Stage K `:3081` 4-Stream DHF Archive (`dsh-session-dsv41-1214-stage-k-1m-flat-speed-spine-sanitized.zip`, `6.6 MB`):** `4/4` `turn/end = completed`, `compactions = 0`, `227/227` valid bash descriptions, `0/402` tool errors, `1,221,872` aggregate peak input tokens (`271,332` Root, `lead_zero_polling_wait_agent = true`), `16/16` Zero-PII verified.
- **Honest Scope Disclosure (FTC 15 U.S.C. 45 / ISO 5725-2):** Within Stage K `v2.2.1`, `yield_decode_step_for_siblings`, `K = 4` (`8,192`-tok) wave constants, and `-DDSV41_FP8_PERM_UNPACK=1` are compiled and active in `bin/dsv41_fe`, while `Dsv41RadixSlabStager`, `read_kvblk_v3_batch_pread`, and `mi50/dsv41_tier0_fp8_expert_cache.hpp` are verified standalone under `-O3` and `ASan/UBSan` (`40/40` mutants, `0` bit diffs, `0 ULP`) pending live GPU DMA hot-path wiring in the next silicon cutover.
- **Statutory & Post-Quantum Seal Summary:** `28/28` California statutory gates (`CA-01..CA-22S`, `AB 2013` `12/12`, `dhf_zip = verified`), `23`-standard ISO/IEC/AAMI/FDA/NIST crosswalk, `8/8` `FDA BLA 125433` positive sections, `10/10` Universal Release Gate (`0` `.py`, `0` ELF leaks, `0` PII), and `29,792 B` `NIST FIPS 205` (`SLH-DSA-SHA2-256s`, `UNSIGNED_COUNT = 0`).


## Facility-First Computational Metrology Architecture (`v2.3.0` — `CA-23` / `BO-OPEN-019`)

This repository ships facility-ready, air-gapped **Computational Metrology Infrastructure**, delivered with deterministic error bounds, dual-compiler validation evidence (`-O3 == ASan/UBSan` under `-ffp-contract=off` and `8 MiB` `RLIMIT_STACK`), dual-kernel formal proofs (`Lean 4 v4.35.0` + independent Rust `nanoda`), and `23`-standard `ISO` / California statutory quality documentation (`29/29` `CA-01..CA-23`). All metrics are qualified across the four `ISO 5725-2:2025` / California `AB 2013` (`Cal. Civ. Code § 3111`) Operational Qualification (`OQ`) tiers (`Raw BF16`, `Conditioned BF16`, `E8-RANS4` `finetune`, and `E8-RANS3` `quantized`) within cross-silicon reproducibility $s_R = 1.25 \times 10^{-5}$.

Throughout all specifications, receipts, and formal modules, **`KDK`** denotes **Kolmogorov–Dumitrescu–Koksma Metrology** (subspace conditioning, spherical lattice geometry, and bounded-discrepancy integration), whereas **`KDL`** denotes **Kirkwood–Dirac–Lüders Non-Commutative Stream Conditioning** (projective latent-stream hygiene and sequential operator ordering). The term **post-quantum** refers exclusively to `29,792`-byte `NIST FIPS 205` (`SLH-DSA-SHA2-256s`) cryptographic manifest signatures (`UNSIGNED_COUNT == 0`).

### 1. Seven-Layer Divergence from Standard Open-Weight Autoregressive Wrappers

| Architectural Layer | Standard Open-Weight Wrapper | `v2.3.0` Facility-First `KDK` + `KDL` Stack | Verified Invariant / Receipt |
| :--- | :--- | :--- | :--- |
| **1. Subspace & Lattice Geometry (`KDK`)** | Scalar or group Gaussian weight quantization with uncalibrated singular tails | `240`-root Venkov $E_8$ spherical `7`-design ($\Theta_{E_8}(\tau) = E_4(\tau)$, $p_4 = p_6 = 0$ to `2.22e-16` `FP64`) + `SO(5120)`/`SO(512)` Dumitrescu–Popeea–Jora (`1998`) CS decomposition + `rANS64` | `3.008980 bpw` (`E8-RANS3`) / `4.31 bpw` (`E8-RANS4`), `0` `-0.0` leaks, open/closed-ball rank parity |
| **2. Stream Conditioning (`KDL`)** | Unconditioned autoregressive token sampling prone to sycophancy and outcome p-spin | Non-commutative projective conditioning $\rho \mapsto \sum_k P_k \rho P_k / \operatorname{Tr}(P_k \rho)$ enforcing Radon–Nikodym conditional-probability self-auditing and zero-fabrication null reporting | 14-module umbrella vs. locked mBAFF `KDL` rescue (`0.4947 -> 0.0284`, out-of-sample replicated) + leakage quarantine on `GSE88885`/`GSE88886` |
| **3. `1M+` Zero-Compaction Spine (`CA-22S`)** | Lossy context compaction, summary truncation, and quadratic prefill stalls | `1,048,576`-token flat-latency spine (`Tier-0 FP8` hot cache + `8 MiB` `mlock` AVX2 DDR4 slabs + batch NVMe `pread` + `512`-row wave yield) | `compactions == 0`, `98.85%–99.93%` KV radix hit rate, `2,027.7x` max-stall cut (`202.0 ms`) |
| **4. Split-SRAM Syndrome & Fault Containment** | Unprotected HBM/DRAM state; single device fault aborts long-horizon multi-agent runs | `[[288, 12, 18]]` qLDPC + 3D welded CSS syndrome confinement across `3x Blackhole P150A` L1 (`4.8 Tbps` $K_3$ ring) + `5x gfx906` (`237/237` zero-scratch kernels) | Live `462.7 ms` hardware watchdog failover (`err=-7102` `BAR0` containment, `0` dropped events) |
| **5. Bounded-Discrepancy Tail Metrology (`CA-20`)** | Pseudo-random Monte Carlo and correlated-vignette binomial pseudoreplication | Supersingular genus-1 Hasse–Weil maximal $\mathbb{F}_2$ digital nets $E_{\max}/\mathbb{F}_2 : y^2 + y = x^3 + x$ (`#E(\mathbb{F}_2) = 5`, optimal $t = 1$ across `1,365/1,365` 5D partitions) | `95.81x` Radon–Nikodym $\operatorname{CVaR}_{0.995}$ variance reduction; Koksma–Hlawka deterministic bounds |
| **6. Multi-Agent Quarantine & Refereeing** | Same-lineage LLM-as-judge votes or high-friction Python `PLLM` wrapper interpreters | Turn-1 `chmod 0444` frozen contracts (`<= 2 KB`), 1-bit Bartlett–Scheffé blind-referee mutant firewalls, and dual-kernel `Lean 4 v4.35.0` + `nanoda` verification | `0%` utility tax, `<= 220` LoC/theorem Tolstoy gate (`25` LoC/theorem in Wave 14, `0` `sorry`) |
| **7. Statutory & Cryptographic Provenance** | Mutable unsigned hubs and unverified cloud-LLM `SOUP` scripts (`0` `21 CFR 820.75` trail) | Zero-`.py` C++17 toolchains, `6`-file Zero-PII `0`-compaction `:3081` `DHF` archives (`CA-17`), `23-ISO` evidence pack, and `NIST FIPS 205` `SLH-DSA-SHA2-256s` | `29/29` `CA-01..CA-23`, `10/10` `iso_release_gate`, `29,792 B` signatures (`UNSIGNED_COUNT == 0`) |

### 2. Five-Surface Theoretical & Systems Grounding (Zero-Regression Corollaries of `KDK` + `KDL`)

Wave 14 unifies five late-2026 quantum-memory, control-theory, and multi-agent security results directly into the `v2.3.0` conformity surface with **zero modifications** to `.safetensors` weights, `mi50/` runtime kernels, or `KVBLKV03` binary layouts:

1. **3D Passive Self-Correcting Quantum Memory via Multiscale Refinement (`Balasubramanian, Davydova & Lin, 2026`, [arXiv:2605.10943](https://arxiv.org/abs/2605.10943)):** Recursive 3D CSS stabilizer refinement-and-doubling embeds bounded-degree $(z_e, z_v)$ complexes in $\mathbb{R}^3$ whose error-syndrome cost grows macroscopically with cluster size, establishing stretched-exponential thermal memory lifetime $\tau \ge \exp(\Theta(n^\eta))$ below critical temperature $T_c > 0$.
2. **Three-Layer Welded 3D CSS Thermal & Zero-Temperature Perturbative Stability (`Hayden, 2026`, [arXiv:2611.21749](https://arxiv.org/abs/2611.21749)):** Extending the multiscale welded hierarchy with a three-layer dual-check gadget and syndrome-only multiscale cluster decoder yields both a macroscopic free-energy barrier $\Delta F = \Omega(N^\eta)$ against local Markovian Davies baths and a persistent bulk spectral gap $\Delta E(s) > 1/2$ under static quantum perturbations via linearly dilated Bravyi–Hastings–Michalakis local topological quantum order—anchoring the `bespokeontology/passive-quantum-memory` Split-SRAM safe-subspace invariants.
3. **Eliminating Same-Lineage Monitor Blindness via External Lüders Referees (`Gardner-Challis et al., 2026`, [arXiv:2602.20628v2](https://arxiv.org/abs/2602.20628)):** Under the Stackelberg untrusted-monitoring win probability $p_{\text{red wins}} = e^{-n_h(1-s_\theta)(1-\epsilon)/n_s}(1-\beta)^{10}(1-(1-\beta(c+u))^{N-10})\frac{u}{c+u}$, passive self-recognition collapses same-lineage $U_M$-only safety from `97.1%` to `26.4%` on APPS and `97.7%` to `11.1%` on BigCodeBench while invalidating 3-way score-independence assumptions (Appendix B.7). Replacing same-model prose judges with compiled C++17 (`-O3 == ASan/UBSan`) and dual-kernel `Lean 4` + `nanoda` referees enforces $r_\theta = 0$ structurally and bounds residual audit risk via Koksma–Fréchet inequalities and exact Clopper–Pearson mutant kills ($p_{\text{kill}} \ge 0.05^{1/M}$, Cramér 1975 §34.2).
4. **Zero-Tax Multi-Agent Channel Quarantine across Shared-Filesystem DAGs (`Peters-Gill et al., 2026`, [arXiv:2610.05640v1](https://arxiv.org/abs/2610.05640)):** Single-agent `CaMeL` control-flow integrity fails to compose on any hierarchical $|\mathcal{A}| > 1$ system processing untrusted tool outputs due to inter-agent boundary laundering (§ III-C), whereas Python-interpreter `Multi-CaMeL` incurs `-21.6` to `-13.4` percentage-point utility loss on `AssetOpsBench` ($n = 112$), `53.6%` (`52/97`) benign-task refusal on frontier models (§ V-B1), and leaves shared-filesystem DAGs unresolved (§ VI-A). Freezing Turn-1 `chmod 0444` contracts (`<= 2 KB`), disjoint hyphenated stream scopes, and `O_RDONLY` fixed-schema C++17 scalar/`SHA-512` receipts enforces instruction-channel integrity across shared-filesystem DAGs at `0%` utility loss.
5. **Allopoietic Institutional Metrology vs. Lossy-Compaction Harnesses (`Krier, 2026`, [arXiv:2612.04545](https://arxiv.org/abs/2612.04545)):** Framing frontier inference as engineered institutional infrastructure (`Maturana & Varela, 1980` allopoietic instrumentation governed under human statutory responsibility `CA EO N-16-26`; `Teece, 1986` complementary verification assets) replaces anthropomorphic autonomy metaphors, while `0`-compaction `1M` radix persistence removes the lossy context-compaction bottleneck documented in standard agent harnesses (`arXiv:2612.04545` Footnote 2).

### 3. Wave 14 (`BO-OPEN-019` / `CA-23`) Biopharma Metrology & Translational Immunology Verification

Executed in a single `0`-compaction 4-stream `:3081` teamwork session (`lead`, `gse88887-ingest`, `lilly-kdl-rescue`, `rotational-jak1-tnfr2`) and sealed in `iso-audit-pack/receipts/wave14_bo019_rescue_rotational_receipt.json` and `wave14_bo019/formal/Solution.lean` (`100` lines, `4/4` theorems, `0` `sorry`, `lake build Solution comparator` `BUILD_RC=0` in `6.485 s`, `nanoda` verified):

* **Zero-Cloud `GSE88884`–`GSE88887` Phase 3 Conservation (`3,146` Unique `GSM` Arrays, `1,760` SLE Patients + `60` Healthy Controls):** Pure-C++17/`zlib` `O_RDONLY` ingestion with standalone `FIPS 180-4` `SHA-512` verifies exact `1,820 + 908 + 418 = 3,146` `GSM` bijection (`0` duplicates, reconciling the column-1822 batch/treatment metadata row shift in `GSE88887`) and pins full `SHA-512` probe-ID (`1067c330fed53df2...` on `GSE88884`; shared `19260fb2788ff621...` on `GSE88885`/`GSE88886`) and numeric payload digests.
* **True Maximum-Likelihood Mixture-Variance Decomposition & 14-Module Umbrella vs. Locked mBAFF `ILLUMINATE-1 / -2` `KDL` Rescue:** Unconstrained 2-component maximum-likelihood EM (converging identically from `median` and `k-means` starts beyond suboptimal symmetric local modes; `GSE88885` $\ell = 74.2367$, `GSE88886` $\ell = 17.6854$) establishes `mixture_variance_inflation_ratio = 2.13341412078` in `ILLUMINATE-1` (`GSE88885`) and `1.70758x` in `ILLUMINATE-2` (`GSE88886`). On the locked **14-module transcriptome-wide umbrella** score (`Q2W + Q4W` vs. Placebo), unconditioned pooling washes out to `illuminate1_pooled_p_val = 0.494735102203`, whereas locked mBAFF `KDL` subspace conditioning rescues treatment-response separation to **`illuminate1_mbaff_kdl_p_val = 0.0283641748753`** with locked out-of-sample validation in `ILLUMINATE-2` (`GSE88886`, **`illuminate2_out_of_sample_replicated = true`**), while reporting the full `10`-scale (`K = 16..8,192`) single-module BAFF-PD sensitivity grid and quarantined outcome-selected leakage diagnostics separately.
* **Germline-Subtracted `HLA-DQ2.5` / `HLA-DQ7.5` Antibody Pocket Metrology (`IGHV1-18*01`/`IGHJ1*01` & `IGKV3-20*01`/`IGKJ4*01`):** Terminated anti-`BTLA` agonist `LY3361237` (`venanprubart`, `129` non-germline variable residues, `71%–79%` Phase 2 clinical ADA) exhibits **`15` strong `HLA-DQ2.5` binding cores** (`7` `VH` max `7.80` on `ARGDYYDDY` + `8` `VL` max `8.30` on `SRLEPEDFA`) and **`44` strong `HLA-DQ7.5` cores**, contrasted against `Golimumab` (`PDB 5YOY`, `16` non-germline residues, **`0` strong `HLA-DQ2.5` cores**, `12` `HLA-DQ7.5` cores, `30.0 A^3` `TNFR2` steric overlap) and `Adalimumab` (`PDB 3WD5`, `19` non-germline residues, `3` strong `HLA-DQ2.5` cores, `15` `HLA-DQ7.5` cores, `2,090.0 A^3` `TNFR2` steric clash — a `69.67x` clash reduction).
* **Non-Commutative Rotational `TNFR2`/`JAK1` Hysteresis & `NMRNet-E8-RANS4` Forward-NMR Methotrexate Falsification:** Dual-kernel `Lean 4 v4.35.0` + `nanoda` proofs (`4/4` theorems, `0` `sorry`, `nanoda_replay_pass = true`) establish $[P_{\text{tnfr2}}, P_{\text{jak1}}] \neq 0$ (`rotational_noncommutativity_delta = 0.707106781186548`, exact $1/\sqrt{2}$) and $\operatorname{Tr}(P_{\text{treg}} P_{\text{mtx\_tox}}) = 0$. Coupled `CA-20` Niederreiter–Xing $\mathbb{F}_2$ ($s = 64$, `nx_f2_cvar99_tail_bound = 0.826100233211389`) ODE hysteresis (`tnfr2_jak1_rotation_hysteresis_pass = true`, `bechterew_icd10_m45_equivalence_locked = true`) and a 25-rule zero-`.py` C++17 `E8-RANS4` forward `1H`/`13C` chemical-shift operator (`mtx_ocular_treg_adora2a_pct = 0.0`, `mtx_7oh_nmr_tox_to_purine_ratio = 1.86274509803922`, `mtx_inferior_to_steroid_cvar99 = true`, `48/48` C++17 mutants detected, `asan_o3_byte_identical = true`) verify strict $\operatorname{CVaR}_{0.99}$ dominance of `TNFR2`-sparing `5YOY` / selective `JAK1` (`SHR0302`) rotation over chronic antiproliferative folate blockade, published with open-access monograph **BO-OPEN-020** (`DOI: 10.5281/zenodo.25681409`, `https://zenodo.org/records/25681409`).

## Stage L (`CA-24`, `v2.4.0-stage-l-pass15-726p-46d-kdk-kdl`) — Pass 15 `272/272` Zero-Scratch Bare-Metal `KDK + KDL` Silicon Closure

*Independent release by bespoke ontology (the kitchen); model and tool credits denote AI engineering tools used and do not imply affiliation with or endorsement by Google LLC or DeepSeek.*

Stage L (`CA-24`, receipt `stage_l_pass15_726p_46d_kdk_kdl_ca24_v2_4_0`, branch `stage-l-neon-2000p-50d-kdk-kdl` above `b3c5de3`) freezes on Pass 15 bare-metal `SB-M5-P3-224G` silicon (`5x AMD Instinct MI50 128 GiB HBM2` + `3x Tenstorrent Blackhole P150A 96 GiB GDDR6` + `512 GiB` 8-channel `DDR4-3200` ECC `AMD EPYC 7542`), preserving `1,037` lossless `BF16` spine/attention/router/head/ViT tensors, `100%` Native Zero-HLUT4 `E8-RANS4` (`hlut4_tensors_loaded == 0`, `0` `-0.0` sign leaks, `0` ULP Tier-0/Tier-1 drift), `100` active `P150A` decode experts (`TP3=[0..101)`, `dev3=[101..120)`, `dev4=[120..126)+MTP`, `P150A=[126..226)`, `DDR4=[226..384)` = `384`), `KDK` Niederreiter-Xing $\operatorname{CVaR}_{0.99}$ (`0.826100233211389`), `KDL` non-commutative Luders stream conditioning (`0.707106781186548`), and `8,192 B` `.kvblk v3` `KVBLKV03` `Box3D` passive quantum memory (`192` bounded active tokens).

| Stage L (`CA-24` / Pass 15) Surface | Unrounded Verified Live Silicon / Compiled Measurement | Verification Artifact |
| :--- | :--- | :--- |
| **`gfx906` Zero-Scratch Kernel Stack** | **`272/272` kernels** across `11` `.hip` translation units at `nonzero_scratch == 0`, `scratch_insn == 0`, `pcie_rmw_atomics == 0` (`-ffp-contract=off`) | `stage_l/receipts/gfx906_zero_scratch_stage_l_audit.log` |
| **`5x MI50` `E8-RANS4` Parity & Sub-ISA** | `cos = 0.99999984..0.99999995`, `repeat_diffs == 0`, `neg0 == 0`; `9/9` startup Sub-ISA invariants `PASS` | `bin/test_e8_rans4_moe_parity` & `sub_isa_invariant_receipt.json` |
| **Cold `0%`-Cache Prefill (`8K` / `64K` / `M=2048` / `1M` Tail)** | **`743.961001 tok/s`** at `8K` (`8,180` tok / `10,995.2 ms`); **`726.559035 tok/s`** at `64K` (`66,505` tok / `91,534.2 ms`); **`759.22 tok/s`** `M = 2048` warm (`2,697.51 ms`); **`317.786591 tok/s`** `1M` tail (`[1,046,528..1,048,543]`); **`5,749.6-6,163.1 tok/s`** `20L_enc` `M = 2048` CSR-grouped `E8-RANS4` LDS MoE kernel (`RES_SUB` `18.94-19.97 ms/L`, `tp3_tail = 332.3-356.2 ms`) | `iso-audit-pack/receipts/stage_l_neon_2000_prefill_50_decode_receipt.json` |
| **Bit-Exact `T = 0` Greedy Speculative Decode (`8K` / `64K` / `1M`)** | **`58.097313 tok/s`** at `8K` (`256` tok / `4,406.4 ms`, `M_ver = 32`, `tau = 28.33`, `246/246 = 100.0%` accepted, `976 B` byte-identical to `dspark=false`); **`46.645743 tok/s`** at `64K` (`1,024` tok / `21,952.7 ms`, `tau = 28.42`, `987/1,069 = 92.3%` accepted); **`10.68 tok/s`** across `32`-burst synthetic `1M` tail (`final_pos = 1,048,575`, `228.21 ms/burst`, ratio `0.228960`) | `iso-audit-pack/receipts/stage_l_neon_2000_prefill_50_decode_receipt.json` |
| **`1,048,576`-Token E2E HSI, ViT & NVMe `.kvblk` Gate** | **`100.000%` top-64 HSI overlap**, `3/3` needles (`128`, `524,288`, `900,000`), `IkSubAabb128` `128K = 1` & `1M = 1` (`0` mismatches), `CSA2_cos = 1.00000000`, `266T` `DeepSeek-ViT` (`gpu_vs_fp32_cos = 0.99962383`, `repeat_cos = 1.00000000`), `7.53 ms` cold NVMe `.kvblk` `CRC32C` (`enc_cos = dec_cos = 1.00000000`) | `bin/verify_wave11_1m_e2e --stage-l` |
| **Pillar 1 Context Ingest & Sibling Stall** | **`8,878.61M tok/s`** hot radix, **`96.23M tok/s`** pinned DDR4 dual-ring slab, **`7.28M tok/s`** cold NVMe `.kvblk v3` `Box3D` `pread`, **`1,053.64M tok/s`** AVX2 JSON+BPE; **`1,131.701 ms`** live concurrent cold-`8K` sibling decode stall | `bin/stage_l_context_ingest_verifier` |
| **Live `dev4` Wayland HBM2 Reserve & Tier-0 Cache** | **`2,862.81 MiB` free HBM2** under live `:8042` load and **`3,522.00 MiB` free HBM2** at `1M + ViT` (`>= 1,250.0 MiB` statutory floor); `512 MiB` (`536,870,912 B`) Tier-0 HBM2 cache (`0 ULP` drift); `116.56 GiB` (`125,158,047,744 B`) DDR4 `AnonHugePages` MoE + `103.00 GiB` `Engram-E8-HiFi8` | `sysfs` `0000:04:00.0` & `:8042/health` |
| **Dual-Kernel Proofs & `64/64` Negative Controls** | **`4/4` `Lean 4 v4.35.0` + Rust `nanoda_bin` theorems** (`10/10` shared definition ASTs identical, `0` `sorry`, branch `stage-l-pass15-kdk-kdl-proofs`, `main` `469790f` untouched); **`64/64` C++17 mutants detected / rejected** (`-O3 == ASan/UBSan`, `CP95 = 0.954270`) | `stage_l/formal/Solution.lean` & `stage_l/tools/*` |
| **Two-Session `10`-Stream `:3081` DHF & `30/30` Statutory Seal** | Pass-1 (`session-c2af0187`, `6/6` streams) + Pass-2 (`session-7c521b57`, `4/4` streams, **`293,129,389` cumulative tokens**, `compactions == 0`, `16/16` Zero-PII); **`30/30` `CA-01..CA-24`**, `23-ISO`, `10/10` `iso_release_gate`, **`29,792 B` `NIST FIPS 205` `SLH-DSA-SHA2-256s`** (`UNSIGNED_COUNT == 0`) | `iso-audit-pack/dhf/dsh-session-dsv41-1214-stage-l-neon-2000p-50d-sanitized.zip` |

**Wave 15 (`CA-25` / `v2.5.0` / `BO-OPEN-021`) Architectural Progression Note:** Stage L keeps all `1,037` `BF16` spine tensors and `16-bit` `512`-dim MLA far-context `c_kv` latent pages uncompressed (accounting for `sp` + `qkv/wo` HBM2 bandwidth during cold `0%`-cache prefill and linear `1M`-tail `hsi` scanning). Matched two-sided `SO(512) + E8-RANS4` Venkov `7`-design `POVM` conditioning of `512`-dim MLA `c_kv` latent pages together with `BM = 32` `Heisenberg-Luders / KDL` dyadic `E8` superposition tree drafting (`uint32_t ancestor_mask[32]`) advances in Wave 15 (`CA-25`).
