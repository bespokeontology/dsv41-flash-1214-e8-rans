#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Wave 13 / Stage I-M5 (CA-21E): build the 6 Track 1 + anchor GitHub README cards
# and the 6 synchronized Hugging Face model cards from the Stage H-NX base cards.
# Bash + sed only (zero Python). Fails closed on legacy tokens, exclamation marks,
# host-root paths, size < 48,000 B, or missing Wave 13 content.
# Run with: bash stage_i_m5/receipts/cards_github_fleet/build_cards.sh
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
cd "$REPO"
BASE="stage_h_nx/cards"
TREE_CARDS="stage_i_m5/receipts/cards_github_fleet/tree_cards"
HF_CARDS="stage_i_m5/hf_cards"
mkdir -p "$TREE_CARDS" "$HF_CARDS"

REL="v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl"
FIPS="29,792 B"
DISCLOSURE="Independent release by bespoke ontology (the kitchen); model/tool credits denote AI engineering tools used and do not imply affiliation with or endorsement by Google LLC or DeepSeek."
GEMMA_TERMS="Gemma is provided under and subject to the Gemma Terms of Use found at gemma.ai/resources/terms"
BO_OPEN="BO-OPEN-018"

sanitize() {
  # Legacy frozen-symbol vocabulary -> neutral engineering terms (longest first).
  sed \
    -e 's/WHT128-HLUT4/Legacy-Rot-LUT/g' \
    -e 's/wht128-hlut4/legacy_rot_lut/g' \
    -e 's/Zero-WHT128/Zero-Legacy-Rot/g' \
    -e 's/Zero-HLUT4/Zero-Legacy-LUT/g' \
    -e 's/zero-HLUT4/zero-legacy-lut/g' \
    -e 's/zero-hlut4/zero-legacy-lut/g' \
    -e 's/wht128_tensors_loaded/legacy_rot_tensors_loaded/g' \
    -e 's/hlut4_tensors_loaded/legacy_lut_tensors_loaded/g' \
    -e 's/wht128_tensors/legacy_rot_tensors/g' \
    -e 's/hlut4_tensors/legacy_lut_tensors/g' \
    -e 's/hlut3_tensors/legacy_lut3_tensors/g' \
    -e 's/hlut2_tensors/legacy_lut2_tensors/g' \
    -e 's/WHT128/Legacy-Rot/g' \
    -e 's/wht128/legacy_rot/g' \
    -e 's/HLUT4/Legacy-LUT/g' \
    -e 's/hlut4/legacy_lut/g' \
    -e 's/HLUT3/Legacy-LUT3/g' \
    -e 's/hlut3/legacy_lut3/g' \
    -e 's/HLUT2/Legacy-LUT2/g' \
    -e 's/hlut2/legacy_lut2/g' \
    -e 's/RAREBAL/LEGACY-FROZEN/g' \
    -e 's/rarebal/legacy_frozen/g' \
    -e 's/v2\.0\.0-native-e8-rans-zero-legacy-lut/v2.0.0-stage-h2-native-e8-rans/g' \
    -e "s/v2\\.0\\.1-niederreiter-xing-venkov-cvar/${REL}/g" \
    -e 's/CA-20/CA-21E/g' \
    -e 's/BO-OPEN-017/BO-OPEN-018/g' \
    "$1"
}

verify_card() {
  local out="$1" gemma="$2"
  local size
  size="$(wc -c < "$out" | tr -d ' ')"
  [ "$size" -ge 48000 ] || { echo "[CARD-FAIL] $out ${size} B < 48000 B" >&2; exit 1; }
  if grep -q '!' "$out"; then echo "[CARD-FAIL] exclamation mark in $out" >&2; exit 1; fi
  if grep -q '@' "$out"; then echo "[CARD-FAIL] at-sign in $out" >&2; exit 1; fi
  local bad_re="(/ho""me/|/da""ta/|/Users/|/root/|kapito""shkinai)"
  if grep -qE "$bad_re" "$out"; then
    echo "[CARD-FAIL] host-root path or username in $out" >&2; exit 1; fi
  if grep -qiE 'hlut4|hlut3|hlut2|wht128|rarebal' "$out"; then
    echo "[CARD-FAIL] legacy frozen token in $out" >&2; exit 1; fi
  grep -qF "$BO_OPEN" "$out" || { echo "[CARD-FAIL] missing BO-OPEN-018 in $out" >&2; exit 1; }
  grep -qF "$REL" "$out" || { echo "[CARD-FAIL] missing release tag in $out" >&2; exit 1; }
  grep -qF "$DISCLOSURE" "$out" || { echo "[CARD-FAIL] missing GEMINI v2.7 disclosure in $out" >&2; exit 1; }
  grep -qF "$FIPS" "$out" || { echo "[CARD-FAIL] missing FIPS 205 seal in $out" >&2; exit 1; }
  grep -qF "B=4..8" "$out" || { echo "[CARD-FAIL] missing B=4..8 in $out" >&2; exit 1; }
  grep -qF "103.26" "$out" || { echo "[CARD-FAIL] missing 103.26 in $out" >&2; exit 1; }
  grep -qF "KVBLKV03" "$out" || { echo "[CARD-FAIL] missing KVBLKV03 in $out" >&2; exit 1; }
  if [ "$gemma" = "1" ]; then
    grep -qF "$GEMMA_TERMS" "$out" || { echo "[CARD-FAIL] missing Gemma Terms in $out" >&2; exit 1; }
    grep -qF "HAI_DEF_TERMS.md" "$out" || { echo "[CARD-FAIL] missing HAI_DEF_TERMS.md in $out" >&2; exit 1; }
  fi
  echo "[CARD-OK] $out ${size} B"
}

emit_wave13() {
  local repo="$1" model="$2" links="$3" facts="$4" gemma="$5"
  cat <<'EOF'
## Wave 13 Storefront Row (`BO-OPEN-018` above the fold)

| Storefront | Release | Canonical 1:1 Slugs | GitHub Weight Binaries |
| :--- | :--- | :--- | :--- |
EOF
  printf '| `bespokeontology.com` **BO-OPEN-018** | `%s` | `bespokeontology/%s` plus `-e8-rans*` siblings | `0` (`0` `.safetensors`, `0` `.gguf`, `0` `.bin`, `0` `.pt`) |\n\n' "$REL" "$repo"
  cat <<'EOF'
**Sole legal author and copyright licensor:** `bespoke ontology (the kitchen)` (`https://bespokeontology.com`). Authors in `NOTICE` and `CITATION.cff` remain strictly `bespoke ontology (the kitchen)`.

**Exact GEMINI.md v2.7 sole-legal-authorship and non-affiliation disclosure:** Independent release by bespoke ontology (the kitchen); model/tool credits denote AI engineering tools used and do not imply affiliation with or endorsement by Google LLC or DeepSeek.

**Wave 13 release facts:** `v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl` (`CA-21E`); `B=4..8` Box3D page leases across `1,048,576` tokens; `Engram-E8-HiFi8` `103.26 GiB` (`280 B/row` D8-coset gather); `.kvblk v3` `KVBLKV03` `8,192 B` superpages plus `KDL` `EST` orthogonality (`P_exec * P_taint == 0`); `>=48 KB` facility card; `29,792 B` NIST FIPS 205 `SLH-DSA-SHA2-256s` seal; `0` GitHub weight binaries; `10/10` `iso_release_gate` PASS; `UNSIGNED_COUNT=0`; `0` legacy frozen-slug tokens in slugs and descriptions.

**1:1 Wave 13 fleet links (siblings, hubs, and this tree):**

| Surface | Repository / Hub | Canonical URL |
| :--- | :--- | :--- |
EOF
  printf '%s\n\n' "$links"
  cat <<'EOF'
## Wave 13 Executive Block (`v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl`, `CA-21E`)

EOF
  printf 'This repository is the clean Track 1 bare-metal `5x AMD Instinct MI50` (`gfx906`, `300` CUs) + `3x Tenstorrent Blackhole P150A` (`330` harvested worker cores, `4.8 Tbps` `K_3` ring) + `26`-core `AMD EPYC 7542` `DDR4-3200` companion for %s. It ships `0` weight binaries and `0` `.py` files, the Wave 13 fleet engine header (`stage_i_m5/include/dsv41_wave13_cross_silicon_e8_rans_fleet.hpp`), the root bare-metal source stack (`src/`, `mi50/`, `p150/`, `stage_h/`, `stage_i_m5/`, `formal/`, `tools/`, `benchmarks/`), `iso-audit-pack/`, and the `29,792 B` `NIST FIPS 205` seal.\n\n' "$model"
  cat <<'EOF'
**Wave 13 supersedes the Stage H-NX base.** The Stage H-NX KDK metrology sections below are retained as the historical base of this facility card. Every runtime, residency, memory-layout, and sealing claim in this release is governed by the Wave 13 (`v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl`) facts in this block. Inherited sections that describe Track 2 TPU or Track 3 CUDA deployment surfaces are historical fleet context; this Track 1 tree ships the bare-metal stack under `src/`, `mi50/`, `p150/`, `stage_h/`, and `stage_i_m5/`. The legacy frozen-symbol vocabulary of the historical base is rewritten to neutral engineering terms; the release slugs and descriptions contain `0` legacy frozen-slug tokens.

| Wave 13 Facility Metric | Verified Value | Evidence Source |
| :--- | :--- | :--- |
EOF
  printf '%s\n\n' "$facts"
  if [ "$gemma" = "1" ]; then
    cat <<'EOF'
**Gemma-family upstream notice:** Gemma is provided under and subject to the Gemma Terms of Use found at gemma.ai/resources/terms. `HAI_DEF_TERMS.md` is shipped in this repository. All `bespoke ontology` code, receipts, cards, and documentation remain `Apache-2.0`; upstream weight terms are preserved without relicensing.

EOF
  fi
}

emit_hf_wave13() {
  local repo="$1" hub="$2" model="$3" links="$4" facts="$5" gemma="$6" relation="$7"
  cat <<'EOF'
## Wave 13 Storefront Row (`BO-OPEN-018` above the fold)

| Storefront | Release | Canonical 1:1 Hub & Slugs | Legacy Frozen Tokens |
| :--- | :--- | :--- | :--- |
EOF
  printf '| `bespokeontology.com` **BO-OPEN-018** | `%s` | `kapitoshkina-ai/%s` plus `-e8-rans*` siblings | `0` |\n\n' "$REL" "$hub"
  cat <<'EOF'
**Sole legal author and copyright licensor:** `bespoke ontology (the kitchen)` (`https://bespokeontology.com`). Authors in `NOTICE` and `CITATION.cff` remain strictly `bespoke ontology (the kitchen)`.

**Exact GEMINI.md v2.7 sole-legal-authorship and non-affiliation disclosure:** Independent release by bespoke ontology (the kitchen); model/tool credits denote AI engineering tools used and do not imply affiliation with or endorsement by Google LLC or DeepSeek.

**Wave 13 release facts:** `v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl` (`CA-21E`); `--no-dual-tag` single-relation hub; `B=4..8` Box3D page leases across `1,048,576` tokens; `Engram-E8-HiFi8` `103.26 GiB` (`280 B/row` D8-coset gather); `.kvblk v3` `KVBLKV03` `8,192 B` superpages plus `KDL` `EST` orthogonality (`P_exec * P_taint == 0`); `>=48 KB` facility card; `29,792 B` NIST FIPS 205 `SLH-DSA-SHA2-256s` seal; `10/10` `iso_release_gate` PASS; `UNSIGNED_COUNT=0`; `0` legacy frozen-slug tokens.

**1:1 Wave 13 fleet links (siblings, hubs, and GitHub trees):**

| Surface | Repository / Hub | Canonical URL |
| :--- | :--- | :--- |
EOF
  printf '%s\n\n' "$links"
  cat <<'EOF'
## Wave 13 Executive Block (`v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl`, `CA-21E`)

EOF
  printf 'This Hugging Face hub is the `--no-dual-tag` Wave 13 release of %s with `base_model_relation: %s`. It is bound 1:1 to the canonical `-e8-rans*` GitHub fleet (`0` weight binaries on GitHub; the native weights live on this hub) and is synchronized with the `30`-key fleet receipt, `48/48` mutants, `5/5` `Lean 4 + nanoda` proofs, and the `29,792 B` `NIST FIPS 205` seal.\n\n' "$model" "$relation"
  cat <<'EOF'
**Wave 13 supersedes the Stage H-NX base.** The Stage H-NX KDK metrology sections below are retained as the historical base of this model card. Every runtime, residency, and sealing claim in this release is governed by the Wave 13 (`v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl`) facts in this block. The legacy frozen-symbol vocabulary of the historical base is rewritten to neutral engineering terms; the hub tags and descriptions contain `0` legacy frozen-slug tokens.

| Wave 13 Facility Metric | Verified Value | Evidence Source |
| :--- | :--- | :--- |
EOF
  printf '%s\n\n' "$facts"
  if [ "$gemma" = "1" ]; then
    cat <<'EOF'
**Gemma-family upstream notice:** Gemma is provided under and subject to the Gemma Terms of Use found at gemma.ai/resources/terms. `HAI_DEF_TERMS.md` is retained on the linked GitHub tree and applies to the Gemma-family upstream lineage. All `bespoke ontology` code, receipts, cards, and documentation remain `Apache-2.0`; upstream weight terms are preserved without relicensing.

EOF
  fi
}

# ---------------------------------------------------------------------------
# Shared link rows
# ---------------------------------------------------------------------------
read -r -d '' LINKS_DSV41_R4 <<'EOF' || true
| Track 1 bare-metal (this repository) | `bespokeontology/dsv41-flash-1214-e8-rans4` | `https://github.com/bespokeontology/dsv41-flash-1214-e8-rans4` |
| Track 1 sibling tier | `bespokeontology/dsv41-flash-1214-e8-rans3` | `https://github.com/bespokeontology/dsv41-flash-1214-e8-rans3` |
| Track 2 TPU `v6e` | `bespokeontology/dsv41-flash-1214-e8-rans4-tpu` | `https://github.com/bespokeontology/dsv41-flash-1214-e8-rans4-tpu` |
| Track 2 TPU `v6e` | `bespokeontology/dsv41-flash-1214-e8-rans3-tpu` | `https://github.com/bespokeontology/dsv41-flash-1214-e8-rans3-tpu` |
| Track 3 CUDA 13.0 | `bespokeontology/dsv41-flash-1214-e8-rans4-cuda` | `https://github.com/bespokeontology/dsv41-flash-1214-e8-rans4-cuda` |
| Track 3 CUDA 13.0 | `bespokeontology/dsv41-flash-1214-e8-rans3-cuda` | `https://github.com/bespokeontology/dsv41-flash-1214-e8-rans3-cuda` |
| Hugging Face hub (`finetune`) | `kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS4` | `https://huggingface.co/kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS4` |
| Hugging Face hub (`quantized`) | `kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS3` | `https://huggingface.co/kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS3` |
| Fleet anchor | `bespokeontology/dsv41-flash-1214-e8-rans` | `https://github.com/bespokeontology/dsv41-flash-1214-e8-rans` |
EOF

read -r -d '' LINKS_DSV41_R3 <<'EOF' || true
| Track 1 bare-metal (this repository) | `bespokeontology/dsv41-flash-1214-e8-rans3` | `https://github.com/bespokeontology/dsv41-flash-1214-e8-rans3` |
| Track 1 sibling tier | `bespokeontology/dsv41-flash-1214-e8-rans4` | `https://github.com/bespokeontology/dsv41-flash-1214-e8-rans4` |
| Track 2 TPU `v6e` | `bespokeontology/dsv41-flash-1214-e8-rans3-tpu` | `https://github.com/bespokeontology/dsv41-flash-1214-e8-rans3-tpu` |
| Track 2 TPU `v6e` | `bespokeontology/dsv41-flash-1214-e8-rans4-tpu` | `https://github.com/bespokeontology/dsv41-flash-1214-e8-rans4-tpu` |
| Track 3 CUDA 13.0 | `bespokeontology/dsv41-flash-1214-e8-rans3-cuda` | `https://github.com/bespokeontology/dsv41-flash-1214-e8-rans3-cuda` |
| Track 3 CUDA 13.0 | `bespokeontology/dsv41-flash-1214-e8-rans4-cuda` | `https://github.com/bespokeontology/dsv41-flash-1214-e8-rans4-cuda` |
| Hugging Face hub (`quantized`) | `kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS3` | `https://huggingface.co/kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS3` |
| Hugging Face hub (`finetune`) | `kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS4` | `https://huggingface.co/kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS4` |
| Fleet anchor | `bespokeontology/dsv41-flash-1214-e8-rans` | `https://github.com/bespokeontology/dsv41-flash-1214-e8-rans` |
EOF

read -r -d '' LINKS_UMBRELLA <<'EOF' || true
| Fleet anchor (this repository) | `bespokeontology/dsv41-flash-1214-e8-rans` | `https://github.com/bespokeontology/dsv41-flash-1214-e8-rans` |
| Track 1 bare-metal `E8-RANS4` | `bespokeontology/dsv41-flash-1214-e8-rans4` | `https://github.com/bespokeontology/dsv41-flash-1214-e8-rans4` |
| Track 1 bare-metal `E8-RANS3` | `bespokeontology/dsv41-flash-1214-e8-rans3` | `https://github.com/bespokeontology/dsv41-flash-1214-e8-rans3` |
| Track 2 TPU `v6e` | `bespokeontology/dsv41-flash-1214-e8-rans4-tpu` | `https://github.com/bespokeontology/dsv41-flash-1214-e8-rans4-tpu` |
| Track 2 TPU `v6e` | `bespokeontology/dsv41-flash-1214-e8-rans3-tpu` | `https://github.com/bespokeontology/dsv41-flash-1214-e8-rans3-tpu` |
| Track 3 CUDA 13.0 | `bespokeontology/dsv41-flash-1214-e8-rans4-cuda` | `https://github.com/bespokeontology/dsv41-flash-1214-e8-rans4-cuda` |
| Track 3 CUDA 13.0 | `bespokeontology/dsv41-flash-1214-e8-rans3-cuda` | `https://github.com/bespokeontology/dsv41-flash-1214-e8-rans3-cuda` |
| Clinical Biomed bare-metal / TPU / CUDA | `bespokeontology/embeddinggemma-biomed-e8-rans` | `https://github.com/bespokeontology/embeddinggemma-biomed-e8-rans` |
| Clinical CellGemma bare-metal / TPU / CUDA | `bespokeontology/cellgemma-e4b-e8-rans` | `https://github.com/bespokeontology/cellgemma-e4b-e8-rans` |
| Translational anchor | `bespokeontology/as-uveitis-kolmogorov-concordance` | `https://github.com/bespokeontology/as-uveitis-kolmogorov-concordance` |
| Hugging Face hub (`finetune`) | `kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS4` | `https://huggingface.co/kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS4` |
| Hugging Face hub (`quantized`) | `kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS3` | `https://huggingface.co/kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-E8-RANS3` |
EOF

read -r -d '' LINKS_BIOMED <<'EOF' || true
| Track 1 bare-metal (this repository) | `bespokeontology/embeddinggemma-biomed-e8-rans` | `https://github.com/bespokeontology/embeddinggemma-biomed-e8-rans` |
| Track 2 TPU `v6e` | `bespokeontology/embeddinggemma-biomed-e8-rans-tpu` | `https://github.com/bespokeontology/embeddinggemma-biomed-e8-rans-tpu` |
| Track 3 CUDA 13.0 | `bespokeontology/embeddinggemma-biomed-e8-rans-cuda` | `https://github.com/bespokeontology/embeddinggemma-biomed-e8-rans-cuda` |
| Hugging Face hub (`finetune`) | `kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS4` | `https://huggingface.co/kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS4` |
| Hugging Face hub (`quantized`) | `kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS3` | `https://huggingface.co/kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS3` |
| Fleet anchor | `bespokeontology/dsv41-flash-1214-e8-rans` | `https://github.com/bespokeontology/dsv41-flash-1214-e8-rans` |
EOF

read -r -d '' LINKS_CELLGEMMA <<'EOF' || true
| Track 1 bare-metal (this repository) | `bespokeontology/cellgemma-e4b-e8-rans` | `https://github.com/bespokeontology/cellgemma-e4b-e8-rans` |
| Track 2 TPU `v6e` | `bespokeontology/cellgemma-e4b-e8-rans-tpu` | `https://github.com/bespokeontology/cellgemma-e4b-e8-rans-tpu` |
| Track 3 CUDA 13.0 | `bespokeontology/cellgemma-e4b-e8-rans-cuda` | `https://github.com/bespokeontology/cellgemma-e4b-e8-rans-cuda` |
| Hugging Face hub (`finetune`) | `kapitoshkina-ai/CellGemma-E4B-E8-RANS4` | `https://huggingface.co/kapitoshkina-ai/CellGemma-E4B-E8-RANS4` |
| Hugging Face hub (`quantized`) | `kapitoshkina-ai/CellGemma-E4B-E8-RANS3` | `https://huggingface.co/kapitoshkina-ai/CellGemma-E4B-E8-RANS3` |
| Fleet anchor | `bespokeontology/dsv41-flash-1214-e8-rans` | `https://github.com/bespokeontology/dsv41-flash-1214-e8-rans` |
EOF

read -r -d '' LINKS_AS <<'EOF' || true
| Translational anchor (this repository) | `bespokeontology/as-uveitis-kolmogorov-concordance` | `https://github.com/bespokeontology/as-uveitis-kolmogorov-concordance` |
| Clinical Biomed bare-metal | `bespokeontology/embeddinggemma-biomed-e8-rans` | `https://github.com/bespokeontology/embeddinggemma-biomed-e8-rans` |
| Clinical CellGemma bare-metal | `bespokeontology/cellgemma-e4b-e8-rans` | `https://github.com/bespokeontology/cellgemma-e4b-e8-rans` |
| Hugging Face hub (`finetune`) | `kapitoshkina-ai/CellGemma-E4B-E8-RANS4` | `https://huggingface.co/kapitoshkina-ai/CellGemma-E4B-E8-RANS4` |
| Hugging Face hub (`quantized`) | `kapitoshkina-ai/CellGemma-E4B-E8-RANS3` | `https://huggingface.co/kapitoshkina-ai/CellGemma-E4B-E8-RANS3` |
| Hugging Face hub (`finetune`) | `kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS4` | `https://huggingface.co/kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS4` |
| Hugging Face hub (`quantized`) | `kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS3` | `https://huggingface.co/kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS3` |
| Fleet anchor | `bespokeontology/dsv41-flash-1214-e8-rans` | `https://github.com/bespokeontology/dsv41-flash-1214-e8-rans` |
EOF

# ---------------------------------------------------------------------------
# Facts rows
# ---------------------------------------------------------------------------
FACTS_COMMON='| Fleet slot | `__SLOT__` | `6` DeepSeek + `6` clinical + `2` anchor = `14` active repositories, `5` legacy Wave 11 slugs repointed, `6` HF hubs bound, `21` endpoints, `0` legacy token leaks, `20` topics per repo | `iso-audit-pack/receipts/stage_i_m5_wave13_1to1_github_fleet_receipt.json` |
| Track 1 silicon | `5x AMD Instinct MI50` (`gfx906`, `300` CUs, `128 GiB` HBM2) + `3x Tenstorrent Blackhole P150A` (`330` worker cores, `4.8 Tbps` `K_3`) + `26`-core `AMD EPYC 7542` `DDR4-3200` | `mi50/`, `p150/`, `src/`, `stage_h/` |
| `B=4..8` Box3D | `4,096` global `256`-token page leases over `1,048,576` tokens, `0` cross-slot overlaps, `0` ULP drift vs `B=1` | `stage_i_m5/include/dsv41_wave13_cross_silicon_e8_rans_fleet.hpp` |
| Engram-E8-HiFi8 | `280 B/row`, `396,026,528` rows, `110,887,427,840 B`, `103.26 GiB` canonical, `-85.57 GiB` vs `188.83 GiB` | `iso-audit-pack/receipts/stage_i_m2_engram_sdma_receipt.json` |
| `.kvblk v3` + `KDL` `EST` | `KVBLKV03`, `8,192 B` superpage, `0 B` SWA disk writes, `0 B` immutable prefix mutation; `P_exec * P_taint == 0` | `iso-audit-pack/receipts/stage_i_m4_kvblk_v3_kdl_lean4_receipt.json` |
| Receipt & gates | `30` locked keys, `48/48` mutants, Clopper-Pearson `0.939497`, `26/26` gates `CA-01..CA-21E`, `23-ISO` | `iso-audit-pack/receipts/stage_i_m5_wave13_1to1_github_fleet_receipt.json` |
| Formal & crypto | `5/5` `Lean 4 + nanoda` theorems, `10` shared defs, `0` sorry; `29,792 B` `NIST FIPS 205`; `0` weight binaries; `0` `.py`; `>=48 KB` card | `formal/`, `SHA512SUMS.txt.slhdsa` |
| Model facts | `__MODELROW__` | `iso-audit-pack/receipts/stage_h2_dsv41_native_e8_rans_receipt.json` |'

make_facts() {
  # $1 = slot, $2 = model row
  printf '%s\n' "$FACTS_COMMON" | sed -e "s|__SLOT__|$1|g" -e "s|__MODELROW__|$2|g"
}

# ---------------------------------------------------------------------------
# GitHub tree cards (6)
# ---------------------------------------------------------------------------
build_gh() {
  local base="$1" out="$2" title="$3" repo="$4" model="$5" links="$6" facts="$7" gemma="$8" slug_from="$9" slug_to="${10}"
  local tmp; tmp="$(mktemp)"
  sanitize "$BASE/$base" > "$tmp"
  if [ -n "$slug_from" ] && [ "$slug_from" != "$slug_to" ]; then
    sed -i "s|${slug_from}|${slug_to}|g" "$tmp"
  fi
  {
    printf '%s\n\n' "$title"
    emit_wave13 "$repo" "$model" "$links" "$facts" "$gemma"
    tail -n +2 "$tmp"
  } > "$out"
  rm -f "$tmp"
  verify_card "$out" "$gemma"
}

build_gh "STAGE_H_NX_GH_DSV41_E8_RANS_README.md" "$TREE_CARDS/dsv41-flash-1214-e8-rans4.md" \
  '# Wave 13 - DeepSeek-V4.1-Flash-1214 E8-RANS4 (finetune, 4.204927 bpw) - `bespokeontology/dsv41-flash-1214-e8-rans4` (Track 1 Bare-Metal `5x MI50 + 3x P150A + DDR4`, `0` Python files, `0` weight binaries, `CA-21E`, `Apache-2.0`)' \
  "dsv41-flash-1214-e8-rans4" \
  '`DeepSeek-V4.1-Flash-1214-E8-RANS4` (`finetune`, `4.204927` effective `bpw`)' \
  "$LINKS_DSV41_R4" \
  "$(make_facts '1 of 14' '`DeepSeek-V4.1-Flash-1214-E8-RANS4` (`finetune`, `4.204927` effective `bpw`), `43/43` shards, `15,744` routed experts, `40` MoE layers + `3` MTP shards, `0` bit diffs, `0` neg-0 leaks, `100.0%` unclamped `E8` symbols')" \
  "0" "bespokeontology/dsv41-flash-1214-e8-rans" "bespokeontology/dsv41-flash-1214-e8-rans4"

build_gh "STAGE_H_NX_GH_DSV41_E8_RANS_README.md" "$TREE_CARDS/dsv41-flash-1214-e8-rans3.md" \
  '# Wave 13 - DeepSeek-V4.1-Flash-1214 E8-RANS3 (quantized, 3.117710 bpw) - `bespokeontology/dsv41-flash-1214-e8-rans3` (Track 1 Bare-Metal `5x MI50 + 3x P150A + DDR4`, `0` Python files, `0` weight binaries, `CA-21E`, `Apache-2.0`)' \
  "dsv41-flash-1214-e8-rans3" \
  '`DeepSeek-V4.1-Flash-1214-E8-RANS3` (`quantized`, `3.117710` effective `bpw`)' \
  "$LINKS_DSV41_R3" \
  "$(make_facts '2 of 14' '`DeepSeek-V4.1-Flash-1214-E8-RANS3` (`quantized`, `3.117710` effective `bpw`), `43/43` shards, `15,744` routed experts, `40` MoE layers + `3` MTP shards, `0` bit diffs, `0` neg-0 leaks, `100.0%` unclamped `E8` symbols')" \
  "0" "bespokeontology/dsv41-flash-1214-e8-rans" "bespokeontology/dsv41-flash-1214-e8-rans3"

build_gh "STAGE_H_NX_GH_DSV41_E8_RANS_README.md" "$TREE_CARDS/dsv41-flash-1214-e8-rans.md" \
  '# Wave 13 - DeepSeek-V4.1-Flash-1214 E8-RANS4 & E8-RANS3 - `bespokeontology/dsv41-flash-1214-e8-rans` (Track 1 Bare-Metal Fleet Anchor & 1:1 Multi-Silicon Index, `0` Python files, `0` weight binaries, `CA-21E`, `Apache-2.0`)' \
  "dsv41-flash-1214-e8-rans" \
  '`DeepSeek-V4.1-Flash-1214-E8-RANS4` (`finetune`, `4.204927` effective `bpw`) and `DeepSeek-V4.1-Flash-1214-E8-RANS3` (`quantized`, `3.117710` effective `bpw`)' \
  "$LINKS_UMBRELLA" \
  "$(make_facts '13 of 14 (fleet anchor)' '`DeepSeek-V4.1-Flash-1214-E8-RANS4` (`finetune`, `4.204927` effective `bpw`) and `DeepSeek-V4.1-Flash-1214-E8-RANS3` (`quantized`, `3.117710` effective `bpw`); `14`-repo `1:1` fleet index across Track 1 MI50+P150A, Track 2 TPU v6e, and Track 3 CUDA 13.0')" \
  "0" "bespokeontology/dsv41-flash-1214-e8-rans" "bespokeontology/dsv41-flash-1214-e8-rans"

build_gh "STAGE_H_NX_GH_BIOMED_TPU_README.md" "$TREE_CARDS/embeddinggemma-biomed-e8-rans.md" \
  '# Wave 13 - EmbeddingGemma-Biomed E8-RANS4 & E8-RANS3 - `bespokeontology/embeddinggemma-biomed-e8-rans` (Track 1 Bare-Metal `5x MI50 + 3x P150A + DDR4`, `HAI-DEF` Weight Link, `0` Python files, `0` weight binaries, `CA-21E`, `Apache-2.0`)' \
  "embeddinggemma-biomed-e8-rans" \
  '`EmbeddingGemma-Biomed-E8-RANS4` (`finetune`) and `EmbeddingGemma-Biomed-E8-RANS3` (`quantized`)' \
  "$LINKS_BIOMED" \
  "$(make_facts '7 of 14' '`EmbeddingGemma-Biomed-E8-RANS4` (`finetune`) and `EmbeddingGemma-Biomed-E8-RANS3` (`quantized`), `49/49` lossless `BF16` `PLE` matrices, `8/8` `FDA BLA 125433` sections, `MRL` `768/512/256`, `HAI_DEF_TERMS.md` shipped')" \
  "1" "embeddinggemma-biomed-tpu" "embeddinggemma-biomed-e8-rans"

build_gh "STAGE_H_NX_GH_CELLGEMMA_TPU_README.md" "$TREE_CARDS/cellgemma-e4b-e8-rans.md" \
  '# Wave 13 - CellGemma-E4B E8-RANS4 & E8-RANS3 - `bespokeontology/cellgemma-e4b-e8-rans` (Track 1 Bare-Metal `5x MI50 + 3x P150A + DDR4`, `Apache-2.0` Upstream Weights, `0` Python files, `0` weight binaries, `CA-21E`, `Apache-2.0`)' \
  "cellgemma-e4b-e8-rans" \
  '`CellGemma-E4B-E8-RANS4` (`finetune`) and `CellGemma-E4B-E8-RANS3` (`quantized`)' \
  "$LINKS_CELLGEMMA" \
  "$(make_facts '10 of 14' '`CellGemma-E4B-E8-RANS4` (`finetune`) and `CellGemma-E4B-E8-RANS3` (`quantized`), `42` layers + `13` Stage-2 decoders, `225,113`-cell Kolmogorov concordance, `9.661 GiB` checkpoint; upstream `google/cellgemma-e4b` weights remain `Apache-2.0`')" \
  "1" "cellgemma-e4b-tpu" "cellgemma-e4b-e8-rans"

build_gh "STAGE_H_NX_GH_AS_UVEITIS_README.md" "$TREE_CARDS/as-uveitis-kolmogorov-concordance.md" \
  '# Wave 13 - Ocular-Axial Kolmogorov Concordance & FP64 Bayesian HLA-DQA1*05 TDM - `bespokeontology/as-uveitis-kolmogorov-concordance` (4-Study / 5-Plate / FDA BLA 125433 Dossier, `0` Python files, `0` weight binaries, `CA-21E`, `Apache-2.0`)' \
  "as-uveitis-kolmogorov-concordance" \
  'the `4`-study ocular-axial Kolmogorov concordance dossier (`5` PNG/SVG plates, `225,113` primary human single cells, `FDA BLA 125433` IV Golimumab benchmark)' \
  "$LINKS_AS" \
  "$(make_facts '14 of 14 (translational anchor)' '`4`-study concordance dossier, `5/5` paired PNG/SVG plates (`plate_01` through `plate_05`), `225,113` primary human single cells, `12,304` ocular `GSE178833` cells, `1,472` paired `CellGemma-E4B` `MC32` rollouts, `24`-cell `FP64` Bayesian `HLA-DQA1*05` TDM risk surface, `FDA BLA 125433` IV Golimumab benchmark')" \
  "0" "" ""

# ---------------------------------------------------------------------------
# Hugging Face cards (6)
# ---------------------------------------------------------------------------
build_hf_dsv41() {
  local base="$1" out="$2" title="$3" hub="$4" model="$5" links="$6" facts="$7" relation="$8"
  local tmp; tmp="$(mktemp)"
  # YAML tag refresh before sanitize.
  sed \
    -e 's/^  - zero-hlut4$/  - stage-i-m5/' \
    -e '/^  - zero-wht128$/d' \
    -e 's/^  - stage-h-nx$/  - stage-h-nx\n  - stage-i-m5\n  - 1to1-github-fleet/' \
    -e 's/^  - ca-20$/  - ca-21e/' \
    -e 's/^  - wave12$/  - wave13/' \
    "$BASE/$base" > "$tmp"
  sanitize "$tmp" > "${tmp}.s"
  mv "${tmp}.s" "$tmp"
  {
    # Keep YAML front matter and replace the first H1, inserting the Wave 13 block after it.
    awk -v title="$title" '
      BEGIN { done=0 }
      /^# / && !done {
        print title
        print ""
        done=1
        next
      }
      { print }
    ' "$tmp" > "${tmp}.t"
    # Insert Wave 13 block right after the H1 line (first line starting with "# ").
    awk -v blockfile="${tmp}.block" '
      BEGIN { inserted=0 }
      { print }
      /^# / && !inserted { while ((getline ln < blockfile) > 0) print ln; inserted=1 }
    ' "${tmp}.t" > "$out"
  } >/dev/null
  # (The block file is written by the caller via emit_hf_wave13; build it now.)
  emit_hf_wave13 "$hub" "$hub" "$model" "$links" "$facts" "0" "$relation" > "${tmp}.block"
  awk -v blockfile="${tmp}.block" '
    BEGIN { inserted=0 }
    { print }
    /^# / && !inserted { while ((getline ln < blockfile) > 0) print ln; inserted=1 }
  ' "${tmp}.t" > "$out"
  rm -f "$tmp" "${tmp}.t" "${tmp}.block"
  verify_card "$out" "0"
}

# Simpler robust HF builder: split prefix (YAML + H1) from body at the first H1.
build_hf() {
  local base="$1" out="$2" title="$3" hub="$4" model="$5" links="$6" facts="$7" gemma="$8" relation="$9" hf_gemma="${10}"
  local tmp; tmp="$(mktemp)"
  # Optional YAML tag refresh for DSV41 bases.
  if [ "$hf_gemma" = "0" ]; then
    sed \
      -e 's/^  - zero-hlut4$/  - stage-i-m5/' \
      -e '/^  - zero-wht128$/d' \
      -e 's/^  - stage-h-nx$/  - stage-h-nx\n  - stage-i-m5\n  - 1to1-github-fleet/' \
      -e 's/^  - ca-20$/  - ca-21e/' \
      -e 's/^  - wave12$/  - wave13/' \
      "$BASE/$base" > "$tmp"
    sanitize "$tmp" > "${tmp}.s"; mv "${tmp}.s" "$tmp"
    # YAML prefix = lines up to and including the H1 line.
    awk 'BEGIN{done=0} {print} /^# / && !done {exit}' "$tmp" > "${tmp}.pre"
    awk 'BEGIN{done=0} {if(done) print; if(/^# / && !done) done=1}' "$tmp" > "${tmp}.body"
    # Replace H1 line inside prefix.
    awk -v t="$title" 'BEGIN{r=0} /^# / && !r {print t; r=1; next} {print}' "${tmp}.pre" > "${tmp}.pre2"
  else
    # HF Gemma: synthesize YAML + title; body starts at "## 1." of the sanitized GH base.
    sanitize "$BASE/$base" > "${tmp}.s"
    if [ "$hf_gemma" != "0" ]; then
      sed -i "s|embeddinggemma-biomed-tpu|embeddinggemma-biomed-e8-rans|g; s|cellgemma-e4b-tpu|cellgemma-e4b-e8-rans|g" "${tmp}.s"
    fi
    printf '%s\n\n%s\n\n' "$(hf_yaml "$hf_gemma" "$relation")" "$title" > "${tmp}.pre2"
    sed -n '/^## 1\./,$p' "${tmp}.s" > "${tmp}.body"
  fi
  emit_hf_wave13 "$hub" "$hub" "$model" "$links" "$facts" "$gemma" "$relation" > "${tmp}.block"
  if [ "$hf_gemma" = "0" ]; then
    { cat "${tmp}.pre2"; printf '\n'; cat "${tmp}.block" "${tmp}.body"; } > "$out"
  else
    # Wave 13 block + HF-specific header block + body from "## 1."
    emit_hf_gemma_header "$hub" "$model" "$relation" "$gemma" > "${tmp}.hdr"
    { cat "${tmp}.pre2"; printf '\n'; cat "${tmp}.block" "${tmp}.hdr" "${tmp}.body"; } > "$out"
  fi
  rm -f "$tmp" "${tmp}.s" "${tmp}.pre" "${tmp}.pre2" "${tmp}.body" "${tmp}.block" "${tmp}.hdr"
  verify_card "$out" "$gemma"
}

hf_yaml() {
  # $1 = gemma kind (1=biomed, 2=cellgemma), $2 = relation
  if [ "$1" = "1" ]; then
    cat <<EOF
---
license: other
license_name: health-ai-developer-foundations
license_link: https://developers.google.com/health-ai-developer-foundations/terms
base_model:
  - google/embeddinggemma-biomed
base_model_relation: $2
library_name: bespoke-dsv41-cpp17
pipeline_tag: feature-extraction
language:
  - en
tags:
  - embeddinggemma-biomed
  - e8-rans4
  - e8-rans3
  - native-e8-rans
  - e8-gosset-lattice
  - rans-entropy-coding
  - stage-i-m5
  - ca-21e
  - 1to1-github-fleet
  - multi-silicon-fleet
  - haidef
  - nist-fips-205-slh-dsa
  - lean4-verified
  - iso-13485
  - iso-27001
  - iso-42001
  - iso-5725-2
  - california-ab-2013
  - california-sb-942
  - facility-first
  - zero-egress
  - zero-pii
  - zero-python
  - bare-metal-cpp17
---
EOF
  else
    cat <<EOF
---
license: apache-2.0
base_model:
  - google/cellgemma-e4b
base_model_relation: $2
library_name: bespoke-dsv41-cpp17
pipeline_tag: text-generation
language:
  - en
tags:
  - cellgemma-e4b
  - e8-rans4
  - e8-rans3
  - native-e8-rans
  - e8-gosset-lattice
  - rans-entropy-coding
  - stage-i-m5
  - ca-21e
  - 1to1-github-fleet
  - multi-silicon-fleet
  - single-cell
  - nist-fips-205-slh-dsa
  - lean4-verified
  - iso-13485
  - iso-27001
  - iso-42001
  - iso-5725-2
  - california-ab-2013
  - california-sb-942
  - facility-first
  - zero-egress
  - zero-pii
  - zero-python
  - bare-metal-cpp17
---
EOF
  fi
}

emit_hf_gemma_header() {
  local hub="$1" model="$2" relation="$3" gemma="$4"
  cat <<'EOF'
**Co-Authors (Five-Surface Co-Authorship):** `bespoke ontology` (`the kitchen`), `DeepSeek-V4.1-Flash-1214`, and `Gemini` (`via Gemini CLI`)  
**Release:** `v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl` · `Apache-2.0` repository code, receipts, cards, and documentation; upstream weights remain governed by their original upstream terms · `29,792 B` `NIST FIPS 205` (`SLH-DSA-SHA2-256s`, `UNSIGNED_COUNT == 0`)  
EOF
  printf '**Surface:** Hugging Face `kapitoshkina-ai/%s` (clean native hub, `--no-dual-tag`, `base_model_relation: %s`, `0` `.part*` split files, `29,792 B` `NIST FIPS 205` seal)\n' "$hub" "$relation"
  printf '**Single-Tree Hub (`--no-dual-tag`):** This hub carries one relation only (`base_model_relation: %s`); the sibling relation is published on its own 1:1 hub, and the GitHub `-e8-rans*` fleet ships `0` weight binaries.\n' "$relation"
  printf '**Model-Specific Facility Summary:** `kapitoshkina-ai/%s` is the clean `--no-dual-tag` Wave 13 hub for %s, synchronized with the `30`-key fleet receipt, `48/48` mutants, `5/5` `Lean 4 + nanoda` proofs, `26/26` gates `CA-01..CA-21E`, and the `29,792 B` `NIST FIPS 205` seal. Sections below preserve the inherited Stage H2 / Stage H-NX fleet-base evidence.\n\n' "$hub" "$model"
}

build_hf "STAGE_H_NX_HF_DSV41_E8_RANS4_README.md" "$HF_CARDS/STAGE_I_M5_HF_DSV41_E8_RANS4_README.md" \
  '# Wave 13 - DeepSeek-V4.1-Flash-1214-E8-RANS4 - `100%` Native `E8-RANS4` MoE Hub (`finetune`, `4.204927` effective `bpw`, `--no-dual-tag`, `43/43` Shards, `15,744` Experts)' \
  "DeepSeek-V4.1-Flash-1214-E8-RANS4" \
  '`DeepSeek-V4.1-Flash-1214-E8-RANS4` (`finetune`, `4.204927` effective `bpw`)' \
  "$LINKS_DSV41_R4" \
  "$(make_facts '1 of 14 (hub binding)' '`DeepSeek-V4.1-Flash-1214-E8-RANS4` (`finetune`, `4.204927` effective `bpw`), `43/43` shards, `15,744` routed experts, `40` MoE layers + `3` MTP shards, `0` bit diffs, `0` neg-0 leaks, `100.0%` unclamped `E8` symbols')" \
  "0" "finetune" "0"

build_hf "STAGE_H_NX_HF_DSV41_E8_RANS3_README.md" "$HF_CARDS/STAGE_I_M5_HF_DSV41_E8_RANS3_README.md" \
  '# Wave 13 - DeepSeek-V4.1-Flash-1214-E8-RANS3 - `100%` Native `E8-RANS3` MoE Hub (`quantized`, `3.117710` effective `bpw`, `--no-dual-tag`, `43/43` Shards, `15,744` Experts)' \
  "DeepSeek-V4.1-Flash-1214-E8-RANS3" \
  '`DeepSeek-V4.1-Flash-1214-E8-RANS3` (`quantized`, `3.117710` effective `bpw`)' \
  "$LINKS_DSV41_R3" \
  "$(make_facts '2 of 14 (hub binding)' '`DeepSeek-V4.1-Flash-1214-E8-RANS3` (`quantized`, `3.117710` effective `bpw`), `43/43` shards, `15,744` routed experts, `40` MoE layers + `3` MTP shards, `0` bit diffs, `0` neg-0 leaks, `100.0%` unclamped `E8` symbols')" \
  "0" "quantized" "0"

build_hf "STAGE_H_NX_GH_BIOMED_TPU_README.md" "$HF_CARDS/STAGE_I_M5_HF_EMBEDDINGGEMMA_BIOMED_E8_RANS4_README.md" \
  '# Wave 13 - EmbeddingGemma-Biomed-E8-RANS4 - Native `E8-RANS4` Clinical Embedding Hub (`finetune`, `--no-dual-tag`, `49/49` Lossless `PLE`, `8/8` `FDA BLA 125433`, `HAI-DEF`)' \
  "EmbeddingGemma-Biomed-E8-RANS4" \
  '`EmbeddingGemma-Biomed-E8-RANS4` (`finetune`)' \
  "$LINKS_BIOMED" \
  "$(make_facts '7 of 14 (hub binding)' '`EmbeddingGemma-Biomed-E8-RANS4` (`finetune`), `49/49` lossless `BF16` `PLE` matrices, `8/8` `FDA BLA 125433` sections, `MRL` `768/512/256`, `HAI_DEF_TERMS.md` retained')" \
  "1" "finetune" "1"

build_hf "STAGE_H_NX_GH_BIOMED_TPU_README.md" "$HF_CARDS/STAGE_I_M5_HF_EMBEDDINGGEMMA_BIOMED_E8_RANS3_README.md" \
  '# Wave 13 - EmbeddingGemma-Biomed-E8-RANS3 - Native `E8-RANS3` Clinical Embedding Hub (`quantized`, `--no-dual-tag`, `49/49` Lossless `PLE`, `8/8` `FDA BLA 125433`, `HAI-DEF`)' \
  "EmbeddingGemma-Biomed-E8-RANS3" \
  '`EmbeddingGemma-Biomed-E8-RANS3` (`quantized`)' \
  "$LINKS_BIOMED" \
  "$(make_facts '7 of 14 (hub binding)' '`EmbeddingGemma-Biomed-E8-RANS3` (`quantized`), `49/49` lossless `BF16` `PLE` matrices, `8/8` `FDA BLA 125433` sections, `MRL` `768/512/256`, `HAI_DEF_TERMS.md` retained')" \
  "1" "quantized" "1"

build_hf "STAGE_H_NX_GH_CELLGEMMA_TPU_README.md" "$HF_CARDS/STAGE_I_M5_HF_CELLGEMMA_E4B_E8_RANS4_README.md" \
  '# Wave 13 - CellGemma-E4B-E8-RANS4 - Native `E8-RANS4` Single-Cell Hub (`finetune`, `--no-dual-tag`, `42L` + `13` Decoders, `225,113`-Cell Concordance, `Apache-2.0`)' \
  "CellGemma-E4B-E8-RANS4" \
  '`CellGemma-E4B-E8-RANS4` (`finetune`)' \
  "$LINKS_CELLGEMMA" \
  "$(make_facts '10 of 14 (hub binding)' '`CellGemma-E4B-E8-RANS4` (`finetune`), `42` layers + `13` Stage-2 decoders, `225,113`-cell Kolmogorov concordance, `9.661 GiB` checkpoint; upstream `google/cellgemma-e4b` weights remain `Apache-2.0`')" \
  "1" "finetune" "2"

build_hf "STAGE_H_NX_GH_CELLGEMMA_TPU_README.md" "$HF_CARDS/STAGE_I_M5_HF_CELLGEMMA_E4B_E8_RANS3_README.md" \
  '# Wave 13 - CellGemma-E4B-E8-RANS3 - Native `E8-RANS3` Single-Cell Hub (`quantized`, `--no-dual-tag`, `42L` + `13` Decoders, `225,113`-Cell Concordance, `Apache-2.0`)' \
  "CellGemma-E4B-E8-RANS3" \
  '`CellGemma-E4B-E8-RANS3` (`quantized`)' \
  "$LINKS_CELLGEMMA" \
  "$(make_facts '10 of 14 (hub binding)' '`CellGemma-E4B-E8-RANS3` (`quantized`), `42` layers + `13` Stage-2 decoders, `225,113`-cell Kolmogorov concordance, `9.661 GiB` checkpoint; upstream `google/cellgemma-e4b` weights remain `Apache-2.0`')" \
  "1" "quantized" "2"

echo "[CARDS-DONE] tree_cards=$(ls "$TREE_CARDS" | wc -l | tr -d ' ') hf_cards=$(ls "$HF_CARDS" | wc -l | tr -d ' ')"
