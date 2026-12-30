#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Wave 13 / Stage I-M5 (CA-21E): stage and seal the 5 Track 1 bare-metal trees plus
# the as-uveitis-kolmogorov-concordance anchor tree under /dev/shm/stage_i_m5_trees.
# Uses the lead-owned helper stage_m5_tree_common.sh (sourced, not edited).
# Run with: bash stage_i_m5/receipts/cards_github_fleet/stage_track1_trees.sh
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$HERE/../../.." && pwd)"
export REPO_ROOT
export TREE_ROOT="${TREE_ROOT:-/dev/shm/stage_i_m5_trees}"
# shellcheck source=/dev/null
source "${REPO_ROOT}/stage_i_m5/scripts/stage_m5_tree_common.sh"

CARDS="${REPO_ROOT}/stage_i_m5/receipts/cards_github_fleet/tree_cards"
mkdir -p "${TREE_ROOT}"

copy_track1_stack() {
  local dst="$1"
  cp -a "${REPO_ROOT}/src" "${REPO_ROOT}/mi50" "${REPO_ROOT}/p150" \
        "${REPO_ROOT}/benchmarks" "${REPO_ROOT}/config" "${dst}/"
  cp -a "${REPO_ROOT}/Makefile" "${dst}/Makefile"
  # tools: skip the sanitizer source (contains a host-path literal) and two Wave 8/11
  # tools that carry host staging paths; the three Layer-10 verifier sources stay.
  mkdir -p "${dst}/tools"
  ( cd "${REPO_ROOT}/tools" && tar cf - \
      --exclude='ernie55_sanitize_session.cpp' \
      --exclude='stage_f_cs_qac_real_weights.cpp' \
      --exclude='golimumab_5yoy_vs_adalimumab_3wd5_hladq_scorer.cpp' \
      . ) | ( cd "${dst}/tools" && tar xf - )

  # scripts: skip the Wave 12 publish script that carries host-root staging paths
  mkdir -p "${dst}/scripts"
  ( cd "${REPO_ROOT}/scripts" && tar cf - --exclude='stage_h2_fleet_4endpoint_publish.sh' . ) \
    | ( cd "${dst}/scripts" && tar xf - )

  # stage_h: source/evidence only; no 20 GiB checkpoints, no historical cards, no weights,
  # no files carrying host-root staging paths
  mkdir -p "${dst}/stage_h"
  ( cd "${REPO_ROOT}/stage_h" && tar cf - \
      --exclude='checkpoints' --exclude='cards' \
      --exclude='*.safetensors' --exclude='*.bin' --exclude='*.gguf' --exclude='*.pt' \
      --exclude='p150a_h1_live_3die.txt' \
      --exclude='stage_h1_p06_cs_so512_calibration_receipt.json' \
      --exclude='stage_h1_packed_mi50_silicon_verifier.hip' \
      --exclude='stage_h1_p06_cs_so512_emitter.cpp' \
      --exclude='stage_h2_dsv41_facility_card_emitter.cpp' \
      --exclude='stage_h_biomed_e8_encoder.hpp' \
      --exclude='STAGE_H2_TARGET_CONTRACT.md' \
      --exclude='stage_h1_p150a_l1_verify.sh' \
      --exclude='run_stage_h1_study4_cellgemma_mi50.sh' \
      --exclude='stage_h1_native_clinical_transcoder.cpp' \
      --exclude='stage_h_clinical_study_triad_runner.cpp' \
      --exclude='publish_stage_h1_6_endpoints.sh' \
      --exclude='stage_h1_cellgemma_e8_eval_prep.cpp' \
      . ) | ( cd "${dst}/stage_h" && tar xf - )

  # stage_i_m5: Wave 13 fleet engine sources + evidence; no Track 2 .py runtime,
  # no .lake build state, no other-stream CUDA evidence/build binaries, no host-path scripts
  mkdir -p "${dst}/stage_i_m5"
  ( cd "${REPO_ROOT}/stage_i_m5" && tar cf - \
      --exclude='tpu' --exclude='formal/.lake' \
      --exclude='cuda/stage_cuda_warp32_fleet.sh' \
      --exclude='cuda/stage_cuda_warp32_cards.sh' \
      --exclude='scripts/stage_m5_tree_common.sh' \
      --exclude='receipts/cuda_warp32_fleet' \
      --exclude='receipts/cards_github_fleet' \
      --exclude='__pycache__' --exclude='*.py' --exclude='*.pyc' \
      . ) | ( cd "${dst}/stage_i_m5" && tar xf - )

  # stage_i_m4: historical Wave 13 M4 proof/engine stack (no .lake)
  mkdir -p "${dst}/stage_i_m4"
  ( cd "${REPO_ROOT}/stage_i_m4" && tar cf - --exclude='.lake' --exclude='__pycache__' . ) \
    | ( cd "${dst}/stage_i_m4" && tar xf - )
}

copy_as_stack() {
  local dst="$1"
  local src="${UV_SRC:-$(cd "${REPO_ROOT}/.." && pwd)/uveitis-as-zero-pii-20261203}"
  mkdir -p "${dst}/src" "${dst}/plates" "${dst}/tools" "${dst}/receipts"
  cp -a "${src}/Makefile" "${src}/as_uveitis_concordance_kolmogorov_study.pdf" \
        "${src}/concordance_as_uveitis_mc32.json" "${dst}/"
  cp -a "${src}"/*.cpp "${dst}/"
  cp -a "${src}/src"/*.hpp "${dst}/src/"
  cp -a "${src}/plates"/* "${dst}/plates/"
  cp -a "${src}/tools"/*.cpp "${dst}/tools/"
  cp -a "${src}/receipts"/* "${dst}/receipts/"
}

preflight_tree() {
  local dst="$1" repo="$2"
  local py wc hh rb hpat upat
  py="$(find "${dst}" -type f -name '*.py' | wc -l | tr -d ' ')"
  wc="$(find "${dst}" -type f \( -name '*.safetensors' -o -name '*.gguf' -o -name '*.bin' -o -name '*.pt' \) | wc -l | tr -d ' ')"
  hpat="/ho""me/"; upat="kapito""shkinai"
  hh="$( { grep -rIl "${hpat}\|${upat}\|/Users/" "${dst}" 2>/dev/null || true; } | wc -l | tr -d ' ')"
  rb="$(wc -c < "${dst}/README.md" | tr -d ' ')"
  echo "[PREFLIGHT] ${repo}: py=${py} weights=${wc} home_or_user_files=${hh} README=${rb} B"
  [ "${py}" -eq 0 ] || { echo "[M5-FAIL] ${repo} has ${py} .py files" >&2; exit 1; }
  [ "${wc}" -eq 0 ] || { echo "[M5-FAIL] ${repo} has ${wc} weight binaries" >&2; exit 1; }
  [ "${hh}" -eq 0 ] || { echo "[M5-FAIL] ${repo} has ${hh} files with /home or username" >&2; exit 1; }
  [ "${rb}" -ge 48000 ] || { echo "[M5-FAIL] ${repo} README ${rb} B < 48000 B" >&2; exit 1; }
}

stage_track1() {
  local repo="$1" haidef="$2"
  local dst="${TREE_ROOT}/${repo}"
  echo "=== staging Track 1 tree ${repo} ==="
  rm -rf "${dst}"
  m5_copy_governance "${dst}" "${CARDS}/${repo}.md" "${haidef}"
  m5_copy_iso_pack "${dst}"
  m5_copy_formal "${dst}"
  copy_track1_stack "${dst}"
  preflight_tree "${dst}" "${repo}"
  m5_seal_and_verify "${dst}" 0 "${repo}"
}

stage_as() {
  local repo="as-uveitis-kolmogorov-concordance"
  local dst="${TREE_ROOT}/${repo}"
  echo "=== staging anchor tree ${repo} ==="
  rm -rf "${dst}"
  m5_copy_governance "${dst}" "${CARDS}/${repo}.md" "0"
  m5_copy_iso_pack "${dst}"
  m5_copy_formal "${dst}"
  copy_as_stack "${dst}"
  # Wave 13 fleet evidence + M4 historical proof stack for the anchor tree
  mkdir -p "${dst}/stage_i_m5" "${dst}/stage_i_m4"
  ( cd "${REPO_ROOT}/stage_i_m5" && tar cf - \
      --exclude='tpu' --exclude='formal/.lake' \
      --exclude='cuda/stage_cuda_warp32_fleet.sh' \
      --exclude='cuda/stage_cuda_warp32_cards.sh' \
      --exclude='scripts/stage_m5_tree_common.sh' \
      --exclude='receipts/cuda_warp32_fleet' \
      --exclude='receipts/cards_github_fleet' \
      --exclude='__pycache__' --exclude='*.py' --exclude='*.pyc' \
      . ) | ( cd "${dst}/stage_i_m5" && tar xf - )
  ( cd "${REPO_ROOT}/stage_i_m4" && tar cf - --exclude='.lake' --exclude='__pycache__' . ) \
    | ( cd "${dst}/stage_i_m4" && tar xf - )
  preflight_tree "${dst}" "${repo}"
  m5_seal_and_verify "${dst}" 0 "${repo}"
}

if [ -n "${M5_STAGE_ONLY:-}" ]; then
  case "${M5_STAGE_ONLY}" in
    dsv41-flash-1214-e8-rans4) stage_track1 "dsv41-flash-1214-e8-rans4" 0 ;;
    dsv41-flash-1214-e8-rans3) stage_track1 "dsv41-flash-1214-e8-rans3" 0 ;;
    embeddinggemma-biomed-e8-rans) stage_track1 "embeddinggemma-biomed-e8-rans" 1 ;;
    cellgemma-e4b-e8-rans) stage_track1 "cellgemma-e4b-e8-rans" 1 ;;
    dsv41-flash-1214-e8-rans) stage_track1 "dsv41-flash-1214-e8-rans" 0 ;;
    as-uveitis-kolmogorov-concordance) stage_as ;;
    *) echo "unknown M5_STAGE_ONLY=${M5_STAGE_ONLY}" >&2; exit 2 ;;
  esac
else
  stage_track1 "dsv41-flash-1214-e8-rans4" 0
  stage_track1 "dsv41-flash-1214-e8-rans3" 0
  stage_track1 "embeddinggemma-biomed-e8-rans" 1
  stage_track1 "cellgemma-e4b-e8-rans" 1
  stage_track1 "dsv41-flash-1214-e8-rans" 0
  stage_as
fi

echo "[TREES-DONE] Track 1 + anchor trees staged"
