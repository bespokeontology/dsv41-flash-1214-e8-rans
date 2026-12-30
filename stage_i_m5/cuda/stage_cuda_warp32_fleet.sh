#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 bespoke ontology (the kitchen)
# Wave 13 / Stage I-M5 (CA-21E): stage, verify, and seal the 4 Track 3 CUDA trees.
# Ownership: cuda-warp32-fleet. Does not commit, push, or touch other streams' trees.
#
# Deliverables:
#   - pure-C++17 host harness -O3 == ASan/UBSan parity evidence
#   - 4 README.md cards >= 48,000 B (BO-OPEN-018 above the fold, Wave 13 CUDA facts)
#   - 4 sealed trees under ${TREE_ROOT} with 10/10 iso_release_gate and 29,792 B FIPS 205
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
TREE_ROOT="${TREE_ROOT:-/dev/shm/stage_i_m5_trees}"
M5_LOG_DIR="${M5_LOG_DIR:-${TREE_ROOT}/.logs}"
RECEIPTS="${REPO_ROOT}/stage_i_m5/receipts/cuda_warp32_fleet"
CUDA_DIR="${REPO_ROOT}/stage_i_m5/cuda"
BUILD_DIR="${RECEIPTS}/build"

export REPO_ROOT TREE_ROOT M5_LOG_DIR
mkdir -p "${TREE_ROOT}" "${M5_LOG_DIR}" "${RECEIPTS}/cards" "${BUILD_DIR}"

# shellcheck source=/dev/null
source "${REPO_ROOT}/stage_i_m5/scripts/stage_m5_tree_common.sh"
m5_require_tools

cd "${REPO_ROOT}"

echo "=== [1/5] Pure-C++17 host verification (-O3 == ASan/UBSan, -ffp-contract=off) ==="
PREFIX_MAP="-ffile-prefix-map=${REPO_ROOT}=. -fmacro-prefix-map=${REPO_ROOT}=."
HOST_SRC="${CUDA_DIR}/stage_i_m5_cuda_warp32_host_verify.cpp"
g++ -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Werror -Wno-unused-parameter \
  ${PREFIX_MAP} -fPIE -pie "${HOST_SRC}" -o "${BUILD_DIR}/host_verify_o3" \
  > "${RECEIPTS}/host_verify_o3.build.log" 2>&1
g++ -std=c++17 -O1 -g -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all \
  -Wall -Wextra -Werror -Wno-unused-parameter ${PREFIX_MAP} -fPIE -pie "${HOST_SRC}" \
  -o "${BUILD_DIR}/host_verify_asan" > "${RECEIPTS}/host_verify_asan.build.log" 2>&1

set +e
( ulimit -s 8192; "${BUILD_DIR}/host_verify_o3" > "${RECEIPTS}/host_verify_o3.stdout.txt" 2> "${RECEIPTS}/host_verify_o3.stderr.txt" )
O3_RC=$?
( ulimit -s 8192; "${BUILD_DIR}/host_verify_asan" > "${RECEIPTS}/host_verify_asan.stdout.txt" 2> "${RECEIPTS}/host_verify_asan.stderr.txt" )
ASAN_RC=$?
set -e

O3_ERR_BYTES="$(wc -c < "${RECEIPTS}/host_verify_o3.stderr.txt" | tr -d ' ')"
ASAN_ERR_BYTES="$(wc -c < "${RECEIPTS}/host_verify_asan.stderr.txt" | tr -d ' ')"
if cmp -s "${RECEIPTS}/host_verify_o3.stdout.txt" "${RECEIPTS}/host_verify_asan.stdout.txt"; then CMP="IDENTICAL"; else CMP="DIFF"; fi
PARITY_DIGEST="$(grep -F 'FNV1A64_PARITY_DIGEST:' "${RECEIPTS}/host_verify_o3.stdout.txt" | awk '{print $2}')"
test "${O3_RC}" -eq 0 || { echo "[FAIL] -O3 harness exit ${O3_RC}"; exit 1; }
test "${ASAN_RC}" -eq 0 || { echo "[FAIL] ASan/UBSan harness exit ${ASAN_RC}"; exit 1; }
test "${O3_ERR_BYTES}" -eq 0 || { echo "[FAIL] -O3 harness stderr non-empty"; exit 1; }
test "${ASAN_ERR_BYTES}" -eq 0 || { echo "[FAIL] ASan/UBSan harness stderr non-empty"; exit 1; }
test "${CMP}" = "IDENTICAL" || { echo "[FAIL] -O3 and ASan/UBSan stdout differ"; exit 1; }
grep -Fq "FAILURES: 0" "${RECEIPTS}/host_verify_o3.stdout.txt" || { echo "[FAIL] harness failures non-zero"; exit 1; }
grep -Fq "STATUS: PASS" "${RECEIPTS}/host_verify_o3.stdout.txt" || { echo "[FAIL] harness status not PASS"; exit 1; }
printf 'o3_exit=%s asan_exit=%s o3_stderr_bytes=%s asan_stderr_bytes=%s stdout_cmp=%s parity_digest=%s\n' \
  "${O3_RC}" "${ASAN_RC}" "${O3_ERR_BYTES}" "${ASAN_ERR_BYTES}" "${CMP}" "${PARITY_DIGEST}" \
  > "${RECEIPTS}/host_verify_parity.txt"
echo "[PASS] host harness: o3_exit=${O3_RC} asan_exit=${ASAN_RC} stderr=0/0 cmp=${CMP} digest=${PARITY_DIGEST}"

echo "=== [2/5] Generate 4 Wave 13 README cards (>= 48,000 B) ==="
bash "${CUDA_DIR}/stage_cuda_warp32_cards.sh" "${RECEIPTS}/cards" > "${RECEIPTS}/cards_generate.log" 2>&1
cat "${RECEIPTS}/cards_generate.log"
(
  cd "${RECEIPTS}/cards"
  for f in STAGE_I_M5_CUDA_*.md; do
    printf '%s %s\n' "$(wc -c < "$f" | tr -d ' ')" "$f"
  done
) > "${RECEIPTS}/cards_sizes.txt"
cat "${RECEIPTS}/cards_sizes.txt"

stage_tree() {
  local slug="$1" card="$2" haidef="$3"
  local dst="${TREE_ROOT}/${slug}"
  echo "=== staging ${slug} ==="
  rm -rf "${dst}"
  m5_copy_governance "${dst}" "${card}" "${haidef}"
  mkdir -p "${dst}/tools" "${dst}/cuda/include" "${dst}/src" "${dst}/stage_h"
  cp -a "${REPO_ROOT}/tools/iso_evidence_verifier.cpp" \
        "${REPO_ROOT}/tools/kolmogorov_dumitrescu_metrology_verifier.cpp" \
        "${REPO_ROOT}/tools/iso_conformance_pdf.cpp" "${dst}/tools/"
  cp -a "${CUDA_DIR}/dsv41_wave13_cuda_warp32_box3d_engine.cuh" "${dst}/cuda/"
  cp -a "${CUDA_DIR}/stage_i_m5_cuda_warp32_host_verify.cpp" "${dst}/cuda/"
  cp -a "${CUDA_DIR}/include/dsv41_wave13_cross_silicon_e8_rans_fleet.hpp" \
        "${CUDA_DIR}/include/dsv41_kvblk_v3_box3d_kdl_est.hpp" "${dst}/cuda/include/"
  cp -a "${REPO_ROOT}/stage_h/stage_h_cuda_warp32_e8_rans_moe.cu" \
        "${REPO_ROOT}/stage_h/stage_h_cuda_warp32_e8_rans_moe.cuh" \
        "${REPO_ROOT}/stage_h/stage_h_e8_rans_codec.hpp" "${dst}/stage_h/"
  cp -a "${CUDA_DIR}/dsv41_cuda_fe.cpp" "${dst}/src/"
  cp -a "${CUDA_DIR}/Makefile.cuda_tree" "${dst}/Makefile"
  chmod 0644 "${dst}/Makefile" "${dst}/tools/"*.cpp
  m5_copy_iso_pack "${dst}"
  m5_copy_formal "${dst}"
}

verify_tree() {
  local slug="$1"
  local dst="${TREE_ROOT}/${slug}"
  local log="${RECEIPTS}/tree_${slug}_verify.log"
  echo "=== verifying ${slug} (host, asan, host-static-audit, audit-ptx fail-closed) ==="
  {
    echo "=== ${slug} tree verification (host scope; nvcc absent on this host) ==="
    ( cd "${dst}" && make clean >/dev/null 2>&1 || true )
    echo "--- make host ---"
    ( cd "${dst}" && make host )
    echo "--- make asan ---"
    ( cd "${dst}" && make asan )
    echo "--- make host-static-audit ---"
    ( cd "${dst}" && make host-static-audit )
    echo "--- make audit-ptx (fail-closed probe: nvcc is absent on this host) ---"
    set +e
    ( cd "${dst}" && make audit-ptx ); PTX_RC=$?
    set -e
    echo "audit_ptx_exit=${PTX_RC}"
    test "${PTX_RC}" -ne 0 || { echo "[FAIL] audit-ptx unexpectedly succeeded without nvcc"; exit 1; }
    ( cd "${dst}" && make clean )
  } > "${log}" 2>&1
  grep -Fq "STATUS: PASS" "${log}" || { echo "[FAIL] ${slug} host harness not PASS"; exit 1; }
  grep -Fq "[PASS] -O3 == ASan/UBSan" "${log}" || { echo "[FAIL] ${slug} O3/ASan parity not PASS"; exit 1; }
  grep -Fq "[host-static-audit] PASS" "${log}" || { echo "[FAIL] ${slug} host-static-audit not PASS"; exit 1; }
  grep -Eq 'audit_ptx_exit=[1-9]' "${log}" || { echo "[FAIL] ${slug} audit-ptx did not fail closed with exit 1"; exit 1; }
  grep -Fq "nvcc not found on this host" "${log}" || { echo "[FAIL] ${slug} audit-ptx message missing"; exit 1; }
  echo "[PASS] ${slug} tree verification (host + asan + host-static-audit + audit-ptx fail-closed)"
}

echo "=== [3/5] Stage 4 Track 3 CUDA trees ==="
stage_tree "dsv41-flash-1214-e8-rans4-cuda" "${RECEIPTS}/cards/STAGE_I_M5_CUDA_DSV41_E8_RANS4_README.md" 0
stage_tree "dsv41-flash-1214-e8-rans3-cuda" "${RECEIPTS}/cards/STAGE_I_M5_CUDA_DSV41_E8_RANS3_README.md" 0
stage_tree "embeddinggemma-biomed-e8-rans-cuda" "${RECEIPTS}/cards/STAGE_I_M5_CUDA_BIOMED_E8_RANS_README.md" 1
stage_tree "cellgemma-e4b-e8-rans-cuda" "${RECEIPTS}/cards/STAGE_I_M5_CUDA_CELLGEMMA_E4B_E8_RANS_README.md" 1

echo "=== [4/5] Verify and seal 4 trees ==="
for slug in dsv41-flash-1214-e8-rans4-cuda dsv41-flash-1214-e8-rans3-cuda embeddinggemma-biomed-e8-rans-cuda cellgemma-e4b-e8-rans-cuda; do
  verify_tree "${slug}"
  dst="${TREE_ROOT}/${slug}"
  m5_seal_and_verify "${dst}" 0 "bespokeontology/${slug}"
  cp -a "${M5_LOG_DIR}/bespokeontology_${slug}.log" "${RECEIPTS}/seal_${slug}.log"
done

echo "=== [5/5] Post-seal read-only checks and digests ==="
: > "${RECEIPTS}/postseal_summary.txt"
: > "${RECEIPTS}/file_digests.txt"
for slug in dsv41-flash-1214-e8-rans4-cuda dsv41-flash-1214-e8-rans3-cuda embeddinggemma-biomed-e8-rans-cuda cellgemma-e4b-e8-rans-cuda; do
  dst="${TREE_ROOT}/${slug}"
  rb="$(wc -c < "${dst}/README.md" | tr -d ' ')"
  sb="$(wc -c < "${dst}/SHA512SUMS.txt.slhdsa" | tr -d ' ')"
  pyc="$(find "${dst}" -type f -name '*.py' | wc -l | tr -d ' ')"
  wc_count="$(find "${dst}" -type f \( -name '*.safetensors' -o -name '*.gguf' -o -name '*.bin' -o -name '*.pt' \) | wc -l | tr -d ' ')"
  bang="$( { grep -o '!' "${dst}/README.md" || true; } | wc -l | tr -d ' ')"
  at="$( { grep -o '@' "${dst}/README.md" || true; } | wc -l | tr -d ' ')"
  challenge_mode="$(stat -c '%a' "${dst}/formal/Challenge.lean")"
  seal_log="${RECEIPTS}/seal_${slug}.log"
  gate_pre="$(grep -c '10/10 PASS' "${seal_log}" || true)"
  unsigned="$(grep -c 'UNSIGNED_COUNT=0' "${seal_log}" || true)"
  fips_pass="$(grep -c 'STATUS=PASS' "${seal_log}" || true)"
  {
    echo "tree=${slug}"
    echo "readme_bytes=${rb}"
    echo "seal_bytes=${sb}"
    echo "py_files=${pyc}"
    echo "weight_binaries=${wc_count}"
    echo "readme_exclamation_marks=${bang}"
    echo "readme_at_signs=${at}"
    echo "challenge_lean_mode=${challenge_mode}"
    echo "gate_10_of_10_pass_lines=${gate_pre}"
    echo "unsigned_count_zero_lines=${unsigned}"
    echo "fips_verify_status_pass_lines=${fips_pass}"
  } >> "${RECEIPTS}/postseal_summary.txt"
  test "${rb}" -ge 48000 || { echo "[FAIL] ${slug} README ${rb} B < 48000 B"; exit 1; }
  test "${sb}" -eq 29792 || { echo "[FAIL] ${slug} seal ${sb} B != 29792 B"; exit 1; }
  test "${pyc}" -eq 0 || { echo "[FAIL] ${slug} has ${pyc} .py files"; exit 1; }
  test "${wc_count}" -eq 0 || { echo "[FAIL] ${slug} has ${wc_count} weight binaries"; exit 1; }
  test "${bang}" -eq 0 || { echo "[FAIL] ${slug} README has ${bang} exclamation marks"; exit 1; }
  test "${challenge_mode}" = "444" || { echo "[FAIL] ${slug} Challenge.lean mode ${challenge_mode}"; exit 1; }
  test "${gate_pre}" -ge 2 || { echo "[FAIL] ${slug} pre/post 10/10 PASS count ${gate_pre}"; exit 1; }
  test "${unsigned}" -ge 1 || { echo "[FAIL] ${slug} UNSIGNED_COUNT=0 missing"; exit 1; }
  test "${fips_pass}" -ge 1 || { echo "[FAIL] ${slug} FIPS STATUS=PASS missing"; exit 1; }
  for rel in README.md Makefile SHA256SUMS.txt SHA512SUMS.txt SHA512SUMS.txt.slhdsa \
             cuda/dsv41_wave13_cuda_warp32_box3d_engine.cuh \
             cuda/stage_i_m5_cuda_warp32_host_verify.cpp \
             cuda/include/dsv41_wave13_cross_silicon_e8_rans_fleet.hpp \
             cuda/include/dsv41_kvblk_v3_box3d_kdl_est.hpp \
             src/dsv41_cuda_fe.cpp stage_h/stage_h_cuda_warp32_e8_rans_moe.cu \
             stage_h/stage_h_cuda_warp32_e8_rans_moe.cuh stage_h/stage_h_e8_rans_codec.hpp \
             formal/Challenge.lean formal/Solution.lean GEMINI.md LICENSE NOTICE CITATION.cff; do
    ( cd "${TREE_ROOT}" && sha256sum "${slug}/${rel}" ) >> "${RECEIPTS}/file_digests.txt"
  done
  if [ "${slug}" = "embeddinggemma-biomed-e8-rans-cuda" ] || [ "${slug}" = "cellgemma-e4b-e8-rans-cuda" ]; then
    ( cd "${TREE_ROOT}" && sha256sum "${slug}/HAI_DEF_TERMS.md" ) >> "${RECEIPTS}/file_digests.txt"
  fi
  echo "[PASS] post-seal ${slug}: README=${rb} B seal=${sb} B py=0 weights=0 bang=0 gate=${gate_pre}x10/10 unsigned=0 fips=PASS"
done

echo "=== [DONE] 4 Track 3 CUDA trees sealed (no commit, no push) ==="
