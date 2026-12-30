#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Wave 13 / Stage I-M5 (CA-21E) Track 2 Cloud TPU Trillium v6e fleet stager.
#
# Stages and seals the four -e8-rans*-tpu trees under /dev/shm/stage_i_m5_trees/:
#   dsv41-flash-1214-e8-rans4-tpu
#   dsv41-flash-1214-e8-rans3-tpu
#   embeddinggemma-biomed-e8-rans-tpu
#   cellgemma-e4b-e8-rans-tpu
#
# Usage: stage_tpu_fleet.sh [tree-slug ...]
# The helper stage_m5_tree_common.sh is sourced, never edited.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
TREE_ROOT="${TREE_ROOT:-/dev/shm/stage_i_m5_trees}"
export REPO_ROOT TREE_ROOT

# shellcheck source=../scripts/stage_m5_tree_common.sh
source "${REPO_ROOT}/stage_i_m5/scripts/stage_m5_tree_common.sh"

m5_require_tools

TPU_DIR="${REPO_ROOT}/stage_i_m5/tpu"
CARD_DIR="${TPU_DIR}/cards"
NB_DIR="${TPU_DIR}/notebooks"
HAI_DEF_SRC="${HAI_DEF_SRC:-$(dirname "${REPO_ROOT}")/embeddinggemma-biomed-20261217/HAI_DEF_TERMS.md}"

# Repository 0-.py invariant: the Pallas / FE / generator Python sources live
# outside the repository (and in every Track 2 tree under tpu/). The repository
# keeps a byte-identical .py.snapshot record under stage_i_m5/tpu/source_snapshot/
# so the stager can be reproduced from the commit alone.
TPU_PY_DIR="${TPU_PY_DIR:-/dev/shm/stage_i_m5_tpu_src}"
if [ ! -f "${TPU_PY_DIR}/dsv41_tpu_e8_rans_box3d_pallas.py" ]; then
  TPU_PY_DIR="$(mktemp -d /dev/shm/m5_tpu_py.XXXXXX)"
  for snap in "${TPU_DIR}"/source_snapshot/*.py.snapshot; do
    [ -f "${snap}" ] || continue
    cp -a "${snap}" "${TPU_PY_DIR}/$(basename "${snap}" .snapshot)"
  done
fi

stage_tree() {
  local slug="$1" card="$2" haidef="$3" model="$4" tier="$5" wrapper="$6" notebook="$7" copy_haidef="$8"
  local dst="${TREE_ROOT}/${slug}"
  echo "=== staging ${slug} (model=${model} tier=${tier} haidef=${haidef} copy_haidef=${copy_haidef}) ==="

  rm -rf "${dst}"
  mkdir -p "${dst}"

  # 1. Governance: LICENSE, NOTICE, CITATION.cff, GEMINI.md v2.7, README.md, HAI_DEF_TERMS.md where required.
  m5_copy_governance "${dst}" "${card}" "${haidef}"
  if [ "${copy_haidef}" = "1" ]; then
    [ -f "${HAI_DEF_SRC}" ] || { echo "[M5-FAIL] missing ${HAI_DEF_SRC}" >&2; exit 1; }
    cp -a "${HAI_DEF_SRC}" "${dst}/HAI_DEF_TERMS.md"
  fi

  # 2. Track 2 sources: shared Pallas runtime, model wrapper, front-end, notebook, C++17 gather.
  mkdir -p "${dst}/tpu" "${dst}/notebooks" "${dst}/src" "${dst}/tools"
  cp -a "${TPU_PY_DIR}/dsv41_tpu_e8_rans_box3d_pallas.py" "${dst}/tpu/"
  cp -a "${TPU_PY_DIR}/${wrapper}" "${dst}/tpu/"
  cp -a "${TPU_PY_DIR}/dsv41_tpu_fe.py" "${dst}/tpu/"
  cp -a "${NB_DIR}/${notebook}" "${dst}/notebooks/"
  cp -a "${TPU_DIR}/src/dsv41_engram_hifi8_ddr5_gather.cpp" "${dst}/src/"

  # 3. Required root tools for iso_release_gate Layer 10 (no binaries, source only).
  cp -a "${REPO_ROOT}/tools/iso_evidence_verifier.cpp" "${dst}/tools/"
  cp -a "${REPO_ROOT}/tools/kolmogorov_dumitrescu_metrology_verifier.cpp" "${dst}/tools/"
  cp -a "${REPO_ROOT}/tools/iso_conformance_pdf.cpp" "${dst}/tools/"

  # 4. Tree Makefile (tpu/ targets + host C++17 targets).
  sed -e "s|@@TREE_SLUG@@|${slug}|g" \
      -e "s|@@MODEL@@|${model}|g" \
      -e "s|@@TIER@@|${tier}|g" \
      -e "s|@@WRAPPER@@|tpu/${wrapper}|g" \
      "${TPU_DIR}/Makefile.template" > "${dst}/Makefile"

  # 5. ISO audit pack and Lean 4 + nanoda formal package.
  m5_copy_iso_pack "${dst}"
  m5_copy_formal "${dst}"

  # 6. Fail-closed pre-seal hygiene: no __pycache__, no weight binaries, no .git.
  find "${dst}" -type d -name '__pycache__' -prune -exec rm -rf {} + 2>/dev/null || true
  rm -rf "${dst}/.git"

  # 7. Seal strictly last and verify (README >= 48000 B, 10/10 gate, 29,792 B FIPS 205, UNSIGNED_COUNT=0).
  m5_seal_and_verify "${dst}" 1 "${slug}"
}

ALL_SLUGS=(
  "dsv41-flash-1214-e8-rans4-tpu"
  "dsv41-flash-1214-e8-rans3-tpu"
  "embeddinggemma-biomed-e8-rans-tpu"
  "cellgemma-e4b-e8-rans-tpu"
)

should_stage() {
  local slug="$1"
  if [ "$#" -eq 0 ] || [ "${#SELECTED[@]}" -eq 0 ]; then
    return 0
  fi
  local s
  for s in "${SELECTED[@]}"; do
    [ "${s}" = "${slug}" ] && return 0
  done
  return 1
}

SELECTED=("$@")

for slug in "${ALL_SLUGS[@]}"; do
  if ! should_stage "${slug}"; then
    continue
  fi
  case "${slug}" in
    dsv41-flash-1214-e8-rans4-tpu)
      stage_tree "${slug}" \
        "${CARD_DIR}/STAGE_I_M5_GH_DSV41_E8_RANS4_TPU_README.md" \
        0 dsv41 rans4 "dsv41_e8_rans_pallas_v6e.py" \
        "dsv41_1214_e8_rans4_tpu_colab.ipynb" 0
      ;;
    dsv41-flash-1214-e8-rans3-tpu)
      stage_tree "${slug}" \
        "${CARD_DIR}/STAGE_I_M5_GH_DSV41_E8_RANS3_TPU_README.md" \
        0 dsv41 rans3 "dsv41_e8_rans_pallas_v6e.py" \
        "dsv41_1214_e8_rans3_tpu_colab.ipynb" 0
      ;;
    embeddinggemma-biomed-e8-rans-tpu)
      stage_tree "${slug}" \
        "${CARD_DIR}/STAGE_I_M5_GH_EMBEDDINGGEMMA_BIOMED_E8_RANS_TPU_README.md" \
        1 biomed rans4 "eg_e8_rans_pallas_v6e.py" \
        "embeddinggemma_biomed_e8_rans_tpu_colab.ipynb" 0
      ;;
    cellgemma-e4b-e8-rans-tpu)
      stage_tree "${slug}" \
        "${CARD_DIR}/STAGE_I_M5_GH_CELLGEMMA_E4B_E8_RANS_TPU_README.md" \
        0 cellgemma rans4 "cellgemma_e8_rans_pallas_v6e.py" \
        "cellgemma_e4b_e8_rans_tpu_colab.ipynb" 1
      ;;
  esac
done

echo "[M5-TPU-FLEET] staging complete"
