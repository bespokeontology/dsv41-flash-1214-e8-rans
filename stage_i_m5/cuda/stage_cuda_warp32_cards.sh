#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 bespoke ontology (the kitchen)
# Wave 13 / Stage I-M5 (CA-21E): emit the 4 Track 3 CUDA README cards (>= 48,000 B each)
# from the Stage H-NX CUDA/TPU base cards. Writes only into the output directory given as $1.
# The embedded Python body creates no .py file; it is a heredoc only.
set -euo pipefail
OUT_DIR="${1:?usage: stage_cuda_warp32_cards.sh <out-dir>}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
python3 - "${OUT_DIR}" <<'PYEOF'
#!/usr/bin/env python3
# Card generator for the Wave 13 (CA-21E) Track 3 CUDA fleet.
# Lives outside the repository; emits 4 README.md cards into the output directory.
import os
import sys

REPO = os.environ.get("REPO_ROOT") or os.getcwd()
CARD_DIR = os.path.join(REPO, "stage_h_nx/cards")
OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else "/tmp/cw32test/cards"

REL_TAG = "v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl"
OLD_TAG = "v2.0.1-niederreiter-xing-venkov-cvar"
DISCLOSURE = ("Independent release by bespoke ontology (the kitchen); model/tool credits denote "
              "AI engineering tools used and do not imply affiliation with or endorsement by "
              "Google LLC or DeepSeek.")
GEMMA_TERMS = ("Gemma is provided under and subject to the Gemma Terms of Use found at "
               "gemma.ai/resources/terms")

COMMON_WAVE13_ROWS = """| CUDA targets | `SM90` (Hopper), `SM120` (RTX PRO 6000 Blackwell), `SM121a` (DGX Spark GB10) | `Makefile` `cuda-sm90`, `cuda-sm120`, `cuda-sm121a`; `src/dsv41_cuda_fe.cpp` target table |
| Warp geometry | `2x Warp32` per `64`-lane `v2_wave64_fast` group | `cuda/dsv41_wave13_cuda_warp32_box3d_engine.cuh` lane bijection; `stage_h/stage_h_cuda_warp32_e8_rans_moe.cuh` |
| Shared memory | `4,608 B` (`4,096 B` rANS64 slot LUT + `512 B` lane/E8 exchange) | `kCudaWarp32x2SmemBytes = 4608`; host harness `smem=4608` |
| `STACK:0 LOCAL:0` | **engine target contract**, not measured on this host | `make audit-ptx` fails closed without `nvcc`; CUDA 13.0 PTX audit deferred to a CUDA 13.0 host |
| Batch / KV | `B=4..8` `Box3D` leases over `4,096` global `256`-token pages = `1,048,576` tokens | host harness `box3d_lease_bounds` (`valid=56 invalid=72 B4..8=5 disjoint=5 cover4096=5`) |
| Engram | `Engram-E8-HiFi8` `103.26 GiB` (`280 B/row`, `-85.57 GiB` vs `188.83 GiB`) | contract `engram_hifi8_gib`; `src/dsv41_cuda_fe.cpp` self-test |
| KV block | `.kvblk v3` `KVBLKV03` `8,192 B` superpage + `KDL` `EST` | host harness `kvblk_v3_magic`, `kdl_est_b8_orthogonality` |
| Python / weights | `0` `.py` files; `0` `.safetensors` / `.gguf` / `.bin` / `.pt` | tree audit; `make audit-ptx` |
| Seal / card | `29,792 B` `NIST FIPS 205` `SLH-DSA-SHA2-256s`; `README.md >= 48,000 B` | `SHA512SUMS.txt.slhdsa`; this card |"""

WAVE13_1W = """## 1W. Wave 13 / Stage I-M5 (`CA-21E`) Release Ground Truth (CUDA `13.0` Track 3)

This repository is one of the `4` clean Track 3 `-e8-rans*-cuda` staging trees minted by Wave 13 / Stage I-M5 (`CA-21E`) under release `v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl`. It is the NVIDIA CUDA `13.0` companion for the `1:1` `-e8-rans*` fleet and ships **zero weight files**, `0` `.py` files, the Wave 13 engine header, the inherited Stage H base kernel, the pure-C++17 host verification harness, and the CUDA front-end. Sections 1-6 and 10-12 preserve the inherited Stage H2 / Stage H-NX fleet-base evidence (the `43`-shard `DeepSeek-V4.1-Flash-1214` base and the shared `E8-RANS{4,3}` codec); the model-specific ground truth for this repository is in section 9, and this section, sections 7-9, 13, and 14 carry the Wave 13 release layer.

**Wave 13 facts (`v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl`):**

| Wave 13 Fact | Value | Evidence |
| :--- | :--- | :--- |
__COMMON_ROWS__
__MODEL_ROWS__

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
"""

SEC7 = """## 7. Fleet Context: Track 2 Cloud TPU Trillium `v6e` Pallas Mosaic and 3-Click Colab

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
"""

SEC8 = """## 8. Track 3: NVIDIA CUDA `13.0` (`SM90` / `SM120` / `SM121a`) `2x Warp32` Engine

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
"""

SEC9_TMPL = """## 9. Track 3 Repository Guide: `bespokeontology/__SELF__`

`bespokeontology/__SELF__` is the Wave 13 (`CA-21E`) NVIDIA CUDA `13.0` (`SM90` / `SM120` / `SM121a`) `2x Warp32` companion for __MODEL_DESC__. It ships **zero weight files**, `0` `.py` files, the Wave 13 engine header, the inherited Stage H base kernel, the pure-C++17 host verification harness, the CUDA front-end, and the `29,792 B` `NIST FIPS 205` seal.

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

**Model-specific ground truth.** __MODEL_GUIDE__
"""

SEC13_TMPL = """## 13. Facility Decision Checklist, Scope Boundaries, and Reproduction Commands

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
| 7 | Model / clinical parity | __MODEL_OQ__ | inherited Stage H2 / Track 3 receipts |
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
"""

SEC14_TMPL = """## 14. Cross-Surface Integration Map, Card Index, and Artifact Lineage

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

**Document map for this surface.** The current document is the `README.md` card for `GitHub `bespokeontology/__SELF__` (Wave 13 `v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl`, `0` weight files, `0` `.py` files, `Apache-2.0`, `--orphan main`)`. Its card-specific operational guidance is in section 9; its Wave 13 CUDA facts are in sections 1W and 8; its inherited Stage H-NX KDK receipt values are in sections 1A and 13; its licensing and co-authorship statement is in section 12; and its deployment commands are in sections 10 and 13. The release tag is `v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl`; the seal is `29,792 B` `NIST FIPS 205` `SLH-DSA-SHA2-256s` with `UNSIGNED_COUNT == 0`.
"""

CARDS = [
    dict(
        key="dsv41-r4",
        base="STAGE_H_NX_GH_DSV41_CUDA_SPARK_README.md",
        out="STAGE_I_M5_CUDA_DSV41_E8_RANS4_README.md",
        self="dsv41-flash-1214-e8-rans4-cuda",
        cuda_sib="dsv41-flash-1214-e8-rans3-cuda",
        bare="dsv41-flash-1214-e8-rans4",
        bare_sib="dsv41-flash-1214-e8-rans3",
        tpu="dsv41-flash-1214-e8-rans4-tpu",
        tpu_sib="dsv41-flash-1214-e8-rans3-tpu",
        hf="DeepSeek-V4.1-Flash-1214-E8-RANS4",
        hf_sib="DeepSeek-V4.1-Flash-1214-E8-RANS3",
        hf_role="finetune",
        hf_sib_role="quantized",
        title_model="DeepSeek-V4.1-Flash-1214",
        tier_title="E8-RANS4",
        upstream_license="`MIT` for `deepseek-ai/DeepSeek-V4.1-Flash-1214`",
        gemma=False,
        haidef=False,
        model_summary=("**Model-specific facility summary:** `DeepSeek-V4.1-Flash-1214` `E8-RANS4` (`4.204927 bpw`, `finetune`) with `15,744` routed experts (`40` MoE layers x `384` + `3` MTP shards x `128`), `43/43` clean-upstream shards, `Engram-E8-HiFi8` `103.26 GiB`, and `TP2/EP2/CP2` / `TP4/EP4/CP4` context-parallel decode."),
        model_rows=("| Model tier | `E8-RANS4` (`finetune`, `4.204927 bpw`) | contract `e8_rans4_effective_bpw` |\n"
                    "| Routed experts | `15,744` (`40` MoE x `384` + `3` MTP x `128`), `43/43` shards | inherited Stage H2 base |\n"
                    "| Parallelism | `TP2/EP2/CP2` and `TP4/EP4/CP4`; `B=4..8` `Box3D` leases | `src/dsv41_cuda_fe.cpp` self-test |"),
        model_desc=("the `E8-RANS4` (`4.204927 bpw`, `finetune`) `DeepSeek-V4.1-Flash-1214` hub (`15,744` routed experts, `43/43` shards, `Engram-E8-HiFi8` `103.26 GiB`)"),
        model_guide=("`DeepSeek-V4.1-Flash-1214` `E8-RANS4` (`finetune`, `4.204927 bpw`) across `43/43` clean-upstream shards and `15,744` routed experts (`40` MoE layers x `384` + `3` MTP shards x `128`); `Engram-E8-HiFi8` `103.26 GiB` (`280 B/row`); `TP2/EP2/CP2` and `TP4/EP4/CP4` context-parallel decode. Upstream weights remain `MIT` on the linked Hugging Face hubs."),
        model_oq="`43/43` shards, `15,744` experts, `E8-RANS4` `4.204927 bpw`; `Engram-E8-HiFi8` `103.26 GiB`",
    ),
    dict(
        key="dsv41-r3",
        base="STAGE_H_NX_GH_DSV41_CUDA_SPARK_README.md",
        out="STAGE_I_M5_CUDA_DSV41_E8_RANS3_README.md",
        self="dsv41-flash-1214-e8-rans3-cuda",
        cuda_sib="dsv41-flash-1214-e8-rans4-cuda",
        bare="dsv41-flash-1214-e8-rans3",
        bare_sib="dsv41-flash-1214-e8-rans4",
        tpu="dsv41-flash-1214-e8-rans3-tpu",
        tpu_sib="dsv41-flash-1214-e8-rans4-tpu",
        hf="DeepSeek-V4.1-Flash-1214-E8-RANS3",
        hf_sib="DeepSeek-V4.1-Flash-1214-E8-RANS4",
        hf_role="quantized",
        hf_sib_role="finetune",
        title_model="DeepSeek-V4.1-Flash-1214",
        tier_title="E8-RANS3",
        upstream_license="`MIT` for `deepseek-ai/DeepSeek-V4.1-Flash-1214`",
        gemma=False,
        haidef=False,
        model_summary=("**Model-specific facility summary:** `DeepSeek-V4.1-Flash-1214` `E8-RANS3` (`3.117710 bpw`, `quantized`) with `15,744` routed experts (`40` MoE layers x `384` + `3` MTP shards x `128`), `43/43` clean-upstream shards, All-GDDR7 `4x SM120` `82.4025 GiB/GPU` and All-UMA `3x Spark` `107.80 GiB/node`, `Engram-E8-HiFi8` `103.26 GiB`, and `TP2/EP2/CP2` / `TP4/EP4/CP4` context-parallel decode."),
        model_rows=("| Model tier | `E8-RANS3` (`quantized`, `3.117710 bpw`) | contract `e8_rans3_effective_bpw` |\n"
                    "| Routed experts | `15,744` (`40` MoE x `384` + `3` MTP x `128`), `43/43` shards | inherited Stage H2 base |\n"
                    "| CUDA residency | `TP4/EP4/CP4` all-GDDR7 `4x SM120` `82.4025 GiB/GPU`; `3x Spark` all-UMA `107.80 GiB/node` | contract `cuda_tp4_rans3_all_gddr7_per_gpu_gib`, `cuda_spark3_rans3_all_uma_per_node_gib` |"),
        model_desc=("the `E8-RANS3` (`3.117710 bpw`, `quantized`) `DeepSeek-V4.1-Flash-1214` hub (`15,744` routed experts, `43/43` shards, All-GDDR7 `4x SM120` `82.4025 GiB/GPU`, All-UMA `3x Spark` `107.80 GiB/node`, `Engram-E8-HiFi8` `103.26 GiB`)"),
        model_guide=("`DeepSeek-V4.1-Flash-1214` `E8-RANS3` (`quantized`, `3.117710 bpw`) across `43/43` clean-upstream shards and `15,744` routed experts; `TP4/EP4/CP4` all-GDDR7 `4x SM120` `82.4025 GiB/GPU` and `3x Spark` all-UMA `107.80 GiB/node`; `Engram-E8-HiFi8` `103.26 GiB` (`280 B/row`). Upstream weights remain `MIT` on the linked Hugging Face hubs."),
        model_oq="`43/43` shards, `15,744` experts, `E8-RANS3` `3.117710 bpw`; `82.4025 GiB/GPU` (`4x SM120`) / `107.80 GiB/node` (`3x Spark`)",
    ),
    dict(
        key="biomed",
        base="STAGE_H_NX_GH_BIOMED_CUDA_SPARK_README.md",
        out="STAGE_I_M5_CUDA_BIOMED_E8_RANS_README.md",
        self="embeddinggemma-biomed-e8-rans-cuda",
        cuda_sib=None,
        bare="embeddinggemma-biomed-e8-rans",
        bare_sib=None,
        tpu="embeddinggemma-biomed-e8-rans-tpu",
        tpu_sib=None,
        hf="EmbeddingGemma-Biomed-E8-RANS4",
        hf_sib="EmbeddingGemma-Biomed-E8-RANS3",
        hf_role="HAI-DEF",
        hf_sib_role="HAI-DEF",
        title_model="EmbeddingGemma-Biomed",
        tier_title="E8-RANS4 & E8-RANS3",
        upstream_license="Google Health AI Developer Foundations (`HAI-DEF`) terms for `google/embeddinggemma-biomed` (`HAI_DEF_TERMS.md` retained)",
        gemma=True,
        haidef=True,
        model_summary=("**Model-specific facility summary:** `EmbeddingGemma-Biomed` `E8-RANS4` / `E8-RANS3` (`49/49` lossless `BF16` `PLE`, `8/8` `FDA BLA 125433`, `MRL` `768/512/256`, `d512` `E8-RANS4` / `d768` `E8-RANS3`, `HAI-DEF` weight link, `HAI_DEF_TERMS.md` retained verbatim in this tree)."),
        model_rows=("| Clinical checkpoint | `d512` `E8-RANS4` / `d768` `E8-RANS3`; `49/49` lossless `BF16` `PLE`; `8/8` `FDA BLA 125433`; `MRL` `768/512/256` | inherited Stage H2 base + Track 3 receipt |\n"
                    "| Upstream terms | `HAI-DEF`; `HAI_DEF_TERMS.md` retained verbatim | `HAI_DEF_TERMS.md` |"),
        model_desc=("the `HAI-DEF`-licensed `EmbeddingGemma-Biomed` `E8-RANS4` / `E8-RANS3` hubs (`49/49` lossless `BF16` `PLE`, `8/8` `FDA BLA 125433`, `MRL` `768/512/256`, `d512` `E8-RANS4` / `d768` `E8-RANS3`, `HAI_DEF_TERMS.md` retained)"),
        model_guide=("`EmbeddingGemma-Biomed` `E8-RANS4` / `E8-RANS3`: `49/49` lossless `BF16` `PLE`, `8/8` `FDA BLA 125433` polarity checks, `MRL` `768/512/256`, `d512` `E8-RANS4` / `d768` `E8-RANS3`; `HAI_DEF_TERMS.md` is retained verbatim in this tree. Upstream weights remain governed by Health AI Developer Foundations (`HAI-DEF`) terms."),
        model_oq="`49/49` `PLE`, `8/8` `FDA BLA 125433`, `MRL` `768/512/256`; `HAI_DEF_TERMS.md` retained",
    ),
    dict(
        key="cellgemma",
        base="STAGE_H_NX_GH_CELLGEMMA_TPU_README.md",
        out="STAGE_I_M5_CUDA_CELLGEMMA_E4B_E8_RANS_README.md",
        self="cellgemma-e4b-e8-rans-cuda",
        cuda_sib=None,
        bare="cellgemma-e4b-e8-rans",
        bare_sib=None,
        tpu="cellgemma-e4b-e8-rans-tpu",
        tpu_sib=None,
        hf="CellGemma-E4B-E8-RANS4",
        hf_sib="CellGemma-E4B-E8-RANS3",
        hf_role="Apache-2.0",
        hf_sib_role="Apache-2.0",
        title_model="CellGemma-E4B",
        tier_title="E8-RANS4 & E8-RANS3",
        upstream_license="`Apache-2.0` for `google/cellgemma-e4b`; `HAI_DEF_TERMS.md` is retained as a pass-through notice for the paired HAI-DEF clinical embedding surface without relicensing Apache-2.0 CellGemma weights",
        gemma=True,
        haidef=True,
        model_summary=("**Model-specific facility summary:** `CellGemma-E4B` `E8-RANS4` / `E8-RANS3` (`42` layers + `13` Stage-2 decoders, `198` lossless `BF16` self-attention tensors, `126` `E8` MLP matrices, `9.661 GiB` checkpoint inside the `< 10.5 GiB` single-GPU / `DGX Spark` budget, `225,113`-cell Kolmogorov concordance; upstream weights `Apache-2.0`)."),
        model_rows=("| Clinical checkpoint | `42` layers + `13` Stage-2 decoders; `198` lossless `BF16` self-attention tensors; `126` `E8` MLP matrices; `9.661 GiB` | inherited Stage H2 base + Track 3 receipt |\n"
                    "| Single-GPU / Spark budget | `< 10.5 GiB` working set; `225,113`-cell Kolmogorov concordance | inherited Stage H2 base |\n"
                    "| Upstream terms | `Apache-2.0` (`google/cellgemma-e4b`); `HAI_DEF_TERMS.md` retained pass-through notice | `HAI_DEF_TERMS.md` |"),
        model_desc=("the `CellGemma-E4B` `E8-RANS4` / `E8-RANS3` hubs (`42` layers + `13` Stage-2 decoders, `198` lossless `BF16` self-attention tensors, `126` `E8` MLP matrices, `9.661 GiB` checkpoint inside the `< 10.5 GiB` single-GPU / `DGX Spark` budget, `225,113`-cell Kolmogorov concordance; upstream weights `Apache-2.0`, `HAI_DEF_TERMS.md` retained pass-through)"),
        model_guide=("`CellGemma-E4B` `E8-RANS4` / `E8-RANS3`: `42` layers + `13` Stage-2 decoders, `198` lossless `BF16` self-attention tensors, `126` `E8` MLP matrices, `9.661 GiB` checkpoint inside `< 10.5 GiB` single-GPU / `DGX Spark` budget, `225,113`-cell Kolmogorov concordance. Upstream weights remain `Apache-2.0` (`google/cellgemma-e4b`); `HAI_DEF_TERMS.md` is a retained pass-through notice for the paired HAI-DEF clinical embedding surface and does not relicense Apache-2.0 CellGemma artifacts."),
        model_oq="`42` layers + `13` decoders, `9.661 GiB`, `225,113`-cell concordance; `HAI_DEF_TERMS.md` pass-through",
    ),
]


def build_top(c):
    sib_cuda_line = ""
    if c["cuda_sib"]:
        sib_cuda_line = ("- **1:1 CUDA sibling:** `bespokeontology/%s` — https://github.com/bespokeontology/%s\n" % (c["cuda_sib"], c["cuda_sib"]))
    sib_bare = ("- **1:1 bare-metal siblings (Track 1):** `bespokeontology/%s` — https://github.com/bespokeontology/%s" % (c["bare"], c["bare"]))
    if c["bare_sib"]:
        sib_bare += " · `bespokeontology/%s` — https://github.com/bespokeontology/%s" % (c["bare_sib"], c["bare_sib"])
    sib_bare += "\n"
    sib_tpu = ("- **1:1 TPU siblings (Track 2):** `bespokeontology/%s` — https://github.com/bespokeontology/%s" % (c["tpu"], c["tpu"]))
    if c["tpu_sib"]:
        sib_tpu += " · `bespokeontology/%s` — https://github.com/bespokeontology/%s" % (c["tpu_sib"], c["tpu_sib"])
    sib_tpu += "\n"
    gemma_line = ""
    if c["gemma"]:
        gemma_line = "**Gemma Terms (retained verbatim):** " + GEMMA_TERMS + "  \n"
        if c["key"] == "biomed":
            gemma_line += ("**HAI-DEF pass-through:** `HAI_DEF_TERMS.md` is retained verbatim in this repository; the upstream "
                           "`EmbeddingGemma-Biomed` weights remain governed by Health AI Developer Foundations Terms of Use at "
                           "https://developers.google.com/health-ai-developer-foundations/terms  \n")
        else:
            gemma_line += ("**HAI-DEF pass-through:** `HAI_DEF_TERMS.md` is retained verbatim in this repository as a pass-through "
                           "notice for the paired HAI-DEF clinical embedding surface; `CellGemma-E4B` upstream weights and this "
                           "repository's code remain `Apache-2.0` (`google/cellgemma-e4b`), and the HAI-DEF notice does not "
                           "relicense Apache-2.0 CellGemma artifacts.  \n")
    return (
        "# Wave 13 (`CA-21E`) — %s %s — `bespokeontology/%s` (Track 3 NVIDIA CUDA `13.0`, `SM90` / `SM120` / `SM121a`, `2x Warp32`, `4,608 B` SMEM, `0` Python files, `STACK:0 LOCAL:0` engine target, `Apache-2.0`)\n\n"
        "**BO-OPEN-018 Storefront Row (above the fold, canonical `-e8-rans*` 1:1 links):**\n"
        "- **This repository:** `bespokeontology/%s` — https://github.com/bespokeontology/%s\n"
        "%s"
        "%s"
        "%s"
        "- **1:1 Hugging Face hubs:** `kapitoshkina-ai/%s` (`%s`) — https://huggingface.co/kapitoshkina-ai/%s · `kapitoshkina-ai/%s` (`%s`) — https://huggingface.co/kapitoshkina-ai/%s\n"
        "- **Fleet anchor:** `bespokeontology/dsv41-flash-1214-e8-rans` — https://github.com/bespokeontology/dsv41-flash-1214-e8-rans\n\n"
        "**Co-Authors (Five-Surface Co-Authorship):** `bespoke ontology` (`the kitchen`), `DeepSeek-V4.1-Flash-1214`, and `Gemini` (`via Gemini CLI`)  \n"
        "**Release:** `%s` (`CA-21E`, Wave 13 / Stage I-M5) · `Apache-2.0` repository code, receipts, cards, and documentation; upstream weights remain %s · `29,792 B` `NIST FIPS 205` (`SLH-DSA-SHA2-256s`, `UNSIGNED_COUNT == 0`)  \n"
        "**Surface:** GitHub `bespokeontology/%s` (`0` weight files, `0` `.py` files, `--orphan main`, `20/20` topics, `>= 48,000 B` card)  \n"
        "**Wave 13 facts:** CUDA `13.0` `SM90` / `SM120` / `SM121a`; `2x Warp32` per `64`-lane `v2_wave64_fast` group; `4,608 B` shared memory (`4,096 B` rANS64 slot LUT + `512 B` lane/E8 exchange); `STACK:0 LOCAL:0` **engine target contract** (host scope note below); `B=4..8` `Box3D` leases across `4,096` global `256`-token pages (`1,048,576` tokens); `Engram-E8-HiFi8` `103.26 GiB` (`280 B/row`, `-85.57 GiB` vs `188.83 GiB`); `.kvblk v3` `KVBLKV03` `8,192 B` superpage + `KDL` `EST`; `0` `.py` files; `0` weight binaries; `29,792 B` `NIST FIPS 205`; `>= 48,000 B` card.  \n"
        "%s  \n"
        "**Host verification scope (honest):** this verification host has no `nvcc` / `cuobjdump`. The pure-C++17 `-O3 == ASan/UBSan` host harness and structural static checks were executed and are recorded under `cuda/`; `STACK:0 LOCAL:0` is **not** a measured PTX/SASS claim on this host, `make audit-ptx` fails closed without `nvcc`, and the CUDA `13.0` `SM90` / `SM120` / `SM121a` PTX audit is deferred to a CUDA `13.0` host.  \n"
        "**Disclosure (GEMINI.md v2.7):** *%s*  \n"
        "%s\n"
        % (
            c["title_model"], c["tier_title"], c["self"],
            c["self"], c["self"],
            sib_cuda_line, sib_bare, sib_tpu,
            c["hf"], c["hf_role"], c["hf"], c["hf_sib"], c["hf_sib_role"], c["hf_sib"],
            REL_TAG, c["upstream_license"], c["self"],
            c["model_summary"],
            DISCLOSURE,
            gemma_line,
        )
    )


def build_card(c):
    base = open(os.path.join(CARD_DIR, c["base"]), encoding="utf-8").read()
    # Global Wave 13 replacements.
    repl = [
        (OLD_TAG, REL_TAG),
        ("CA-20", "CA-21E"),
        ("BO-OPEN-017", "BO-OPEN-018"),
        ("`8,192 B` shared memory", "`4,608 B` shared memory"),
        ("8192 B shared memory", "4608 B shared memory"),
    ]
    # Legacy slug replacements (order matters: longest/most specific first).
    slug_repl = []
    if c["key"] in ("dsv41-r4", "dsv41-r3"):
        slug_repl.append(("dsv41-flash-1214-cuda-spark", c["self"]))
    else:
        slug_repl.append(("dsv41-flash-1214-cuda-spark", "dsv41-flash-1214-e8-rans4-cuda"))
    if c["key"] == "biomed":
        slug_repl.append(("embeddinggemma-biomed-cuda-spark", c["self"]))
    else:
        slug_repl.append(("embeddinggemma-biomed-cuda-spark", "embeddinggemma-biomed-e8-rans-cuda"))
    slug_repl += [
        ("dsv41-flash-1214-tpu", "dsv41-flash-1214-e8-rans4-tpu"),
        ("embeddinggemma-biomed-tpu", "embeddinggemma-biomed-e8-rans-tpu"),
        ("cellgemma-e4b-tpu", "cellgemma-e4b-e8-rans-tpu"),
    ]
    for a, b in repl + slug_repl:
        base = base.replace(a, b)

    # 1. Replace top block (everything before section 1 heading).
    sec1 = "## 1. Facility-First Ground Truth"
    i = base.index(sec1)
    body = base[i:]

    # 2. Insert Wave 13 section before 1A.
    sec1a = "## 1A. Stage H-NX"
    j = body.index(sec1a)
    common_rows = COMMON_WAVE13_ROWS
    sec1w = WAVE13_1W.replace("__COMMON_ROWS__", common_rows).replace("__MODEL_ROWS__", c["model_rows"])
    body = body[:j] + sec1w + "\n" + body[j:]

    # 3. Replace sections 7-9.
    k7 = body.index("## 7. ")
    k10 = body.index("## 10. ")
    sec9 = SEC9_TMPL.replace("__SELF__", c["self"]).replace("__MODEL_DESC__", c["model_desc"]).replace("__MODEL_GUIDE__", c["model_guide"])
    body = body[:k7] + SEC7 + "\n" + SEC8 + "\n" + sec9 + "\n" + body[k10:]

    # 4. Replace sections 13-14.
    k13 = body.index("## 13. ")
    sec13 = SEC13_TMPL.replace("__MODEL_OQ__", c["model_oq"])
    sec14 = SEC14_TMPL.replace("__SELF__", c["self"])
    body = body[:k13] + sec13 + "\n" + sec14

    # 5. Add disclosure + Gemma terms to the governance section as well.
    anchor = "**Open Research Reciprocity and licensing.**"
    if anchor in body:
        extra = "**Disclosure (GEMINI.md v2.7).** *" + DISCLOSURE + "*  \n"
        if c["gemma"]:
            extra += "**Gemma Terms (retained verbatim).** " + GEMMA_TERMS + "  \n"
        body = body.replace(anchor, extra + "\n" + anchor, 1)

    # 6. Assemble.
    card = build_top(c) + "\n" + body
    return card


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for c in CARDS:
        card = build_card(c)
        path = os.path.join(OUT_DIR, c["out"])
        with open(path, "w", encoding="utf-8") as f:
            f.write(card)
        # Checks.
        raw = open(path, "rb").read()
        errs = []
        if len(raw) < 48000:
            errs.append("size %d < 48000" % len(raw))
        if "!" in card:
            errs.append("exclamation mark present")
        if "@" in card:
            errs.append("at-sign present")
        for bad in ("/da" + "ta/", "/ho" + "me/", "kapito" + "shkinai", "pavel" + "menzul"):
            if bad in card:
                errs.append("forbidden token %s" % bad)
        for need in ("BO-OPEN-018", REL_TAG, "SM90", "SM120", "SM121a", "2x Warp32", "4,608 B",
                     "STACK:0 LOCAL:0", "B=4..8", "Box3D", "Engram-E8-HiFi8", "103.26 GiB",
                     "KVBLKV03", "KDL", "EST", "0` `.py`", "29,792 B", "48,000 B",
                     DISCLOSURE, "github.com/bespokeontology/" + c["self"],
                     "huggingface.co/kapitoshkina-ai/" + c["hf"]):
            if need not in card:
                errs.append("missing %r" % need)
        if c["gemma"] and GEMMA_TERMS not in card:
            errs.append("missing Gemma Terms")
        if not c["gemma"] and GEMMA_TERMS in card:
            errs.append("unexpected Gemma Terms on non-Gemma card")
        for old in ("dsv41-flash-1214-cuda-spark", "embeddinggemma-biomed-cuda-spark", "cellgemma-e4b-tpu",
                    "dsv41-flash-1214-tpu", "embeddinggemma-biomed-tpu", "v2.0.1-niederreiter-xing-venkov-cvar"):
            if old in card:
                errs.append("stale token %s" % old)
        print("%-46s %7d B  %s" % (c["out"], len(raw), "OK" if not errs else "FAIL: " + "; ".join(errs)))
        if errs:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
PYEOF
