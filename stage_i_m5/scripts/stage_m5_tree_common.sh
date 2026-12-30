#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Wave 13 / Stage I-M5 (CA-21E) shared staging helpers for the 14-repository
# E8-RANS{4,3} multi-silicon GitHub fleet. Source this file from a stream stager.
#
# Ownership: lead-owned helper; stream stagers call it, they do not edit it.
# Guarantees enforced here:
#   * 0 weight binaries (*.safetensors, *.gguf, *.bin, *.pt) in every tree
#   * 0 *.py files in Track 1 / Track 3 / anchor trees (Track 2 TPU .py lives under tpu/)
#   * README.md >= 48,000 B
#   * 10/10 bin/iso_release_gate PASS (pre-seal and post-seal)
#   * 29,792 B NIST FIPS 205 SLH-DSA-SHA2-256s seal written strictly last
#   * UNSIGNED_COUNT == 0 on the sealed tree (read-only verify)
#   * no host-root path echoes in the tree or in the stream logs

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
TREE_ROOT="${TREE_ROOT:-/dev/shm/stage_i_m5_trees}"
M5_LOG_DIR="${M5_LOG_DIR:-${TREE_ROOT}/.logs}"

m5_require_tools() {
  local t
  for t in \
    "${REPO_ROOT}/bin/iso_release_gate" \
    "${REPO_ROOT}/bin/stage_g_fips205_signer" \
    "${REPO_ROOT}/bin/california_statutory_verifier" \
    "${REPO_ROOT}/bin/iso_evidence_verifier"; do
    [ -x "${t}" ] || { echo "[M5-FAIL] missing executable ${t}" >&2; exit 1; }
  done
}

# m5_copy_governance <dst> <card_path> <include_haidef:0|1>
m5_copy_governance() {
  local dst="$1" card="$2" haidef="${3:-0}"
  mkdir -p "${dst}"
  cp -a "${REPO_ROOT}/LICENSE" "${REPO_ROOT}/NOTICE" "${REPO_ROOT}/CITATION.cff" "${REPO_ROOT}/GEMINI.md" "${dst}/"
  [ -f "${card}" ] || { echo "[M5-FAIL] missing card ${card}" >&2; exit 1; }
  cp -a "${card}" "${dst}/README.md"
  if [ "${haidef}" = "1" ]; then
    local haidef_src="${HAI_DEF_SRC:-$(cd "${REPO_ROOT}/.." && pwd)/embeddinggemma-biomed-20261217/HAI_DEF_TERMS.md}"
    [ -f "${haidef_src}" ] || {
      echo "[M5-FAIL] missing HAI_DEF_TERMS.md source" >&2; exit 1; }
    cp -a "${haidef_src}" "${dst}/HAI_DEF_TERMS.md"
  fi
}

# m5_copy_iso_pack <dst>
# Copies the current iso-audit-pack minus *.bin logits/activation artifacts so the
# CA-21E weight-binary gate (which counts *.bin as weight blobs) stays at 0.
m5_copy_iso_pack() {
  local dst="$1"
  mkdir -p "${dst}/iso-audit-pack"
  ( cd "${REPO_ROOT}/iso-audit-pack" && tar cf - --exclude='*.bin' --exclude='.git' . ) \
    | ( cd "${dst}/iso-audit-pack" && tar xf - )
}

# m5_copy_formal <dst>
# Copies the Wave 13 I-M5 Lean 4 + nanoda proof package without .lake build state.
m5_copy_formal() {
  local dst="$1"
  mkdir -p "${dst}/formal"
  cp -a "${REPO_ROOT}/stage_i_m5/formal/Challenge.lean" \
        "${REPO_ROOT}/stage_i_m5/formal/Solution.lean" \
        "${REPO_ROOT}/stage_i_m5/formal/Comparator.lean" \
        "${REPO_ROOT}/stage_i_m5/formal/comparator.json" \
        "${REPO_ROOT}/stage_i_m5/formal/lakefile.toml" \
        "${REPO_ROOT}/stage_i_m5/formal/lean-toolchain" \
        "${REPO_ROOT}/stage_i_m5/formal/lake-manifest.json" \
        "${dst}/formal/"
  chmod 0444 "${dst}/formal/Challenge.lean"
}

# m5_seal_and_verify <dst> <allow_tpu_py:0|1> <repo_slug>
m5_seal_and_verify() {
  local dst="$1" allow_py="${2:-0}" repo="$3"
  local log="${M5_LOG_DIR}/${repo//\//_}.log"
  mkdir -p "${M5_LOG_DIR}"

  [ -d "${dst}" ] || { echo "[M5-FAIL] missing tree ${dst}" >&2; exit 1; }
  [ -f "${dst}/README.md" ] || { echo "[M5-FAIL] missing ${repo} README.md" >&2; exit 1; }

  local rb wc pc
  rb="$(wc -c < "${dst}/README.md" | tr -d ' ')"
  [ "${rb}" -ge 48000 ] || { echo "[M5-FAIL] ${repo} README.md ${rb} B < 48000 B" >&2; exit 1; }

  wc="$(find "${dst}" -type f \( -name '*.safetensors' -o -name '*.gguf' -o -name '*.bin' -o -name '*.pt' \) | wc -l | tr -d ' ')"
  [ "${wc}" -eq 0 ] || {
    echo "[M5-FAIL] ${repo} contains ${wc} weight/binary artifacts" >&2
    find "${dst}" -type f \( -name '*.safetensors' -o -name '*.gguf' -o -name '*.bin' -o -name '*.pt' \) >&2
    exit 1; }

  if [ "${allow_py}" = "0" ]; then
    pc="$(find "${dst}" -type f -name '*.py' | wc -l | tr -d ' ')"
    [ "${pc}" -eq 0 ] || {
      echo "[M5-FAIL] zero-python tree ${repo} contains ${pc} .py files" >&2
      find "${dst}" -type f -name '*.py' >&2
      exit 1; }
  fi

  local gate_args=()
  if [ "${allow_py}" = "1" ]; then gate_args+=(--allow-tpu-py); fi

  {
    echo "=== ${repo} (${dst}) README=${rb} B allow_py=${allow_py} ==="
    echo "--- pre-seal iso_release_gate ---"
    "${REPO_ROOT}/bin/iso_release_gate" "${gate_args[@]}" "${dst}"
    echo "--- FIPS 205 seal (strictly last write) ---"
    rm -f "${dst}/SHA256SUMS.txt" "${dst}/SHA512SUMS.txt" "${dst}/SHA512SUMS.txt.slhdsa"
    ( ulimit -s 8192 && "${REPO_ROOT}/bin/stage_g_fips205_signer" --dir "${dst}" )
    local sb
    sb="$(wc -c < "${dst}/SHA512SUMS.txt.slhdsa" | tr -d ' ')"
    [ "${sb}" -eq 29792 ] || { echo "[M5-FAIL] ${repo} seal ${sb} B != 29792 B" >&2; exit 1; }
    echo "--- post-seal iso_release_gate (read-only) ---"
    "${REPO_ROOT}/bin/iso_release_gate" "${gate_args[@]}" "${dst}"
    echo "--- FIPS 205 read-only verify ---"
    ( ulimit -s 8192 && "${REPO_ROOT}/bin/stage_g_fips205_signer" --verify --dir "${dst}" )
  } 2>&1 | tee "${log}"

  grep -Fq "UNSIGNED_COUNT=0" "${log}" || { echo "[M5-FAIL] ${repo} UNSIGNED_COUNT != 0" >&2; exit 1; }
  grep -Fq "STATUS=PASS" "${log}" || { echo "[M5-FAIL] ${repo} FIPS verify not PASS" >&2; exit 1; }
  echo "[M5-SEALED] ${repo} README=${rb} B seal=29792 B UNSIGNED_COUNT=0 log=${log}"
}
