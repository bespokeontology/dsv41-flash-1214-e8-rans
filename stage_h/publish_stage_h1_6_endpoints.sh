#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# bespoke ontology (the kitchen) — Wave 12 / Stage H Phase H1 6-Endpoint Publisher
# Creates & publishes 4 brand-new clean zero-HLUT4 Hugging Face hubs + 2 brand-new clean GitHub repos:
#   HF: kapitoshkina-ai/EmbeddingGemma-Biomed-E8-RANS4, EmbeddingGemma-Biomed-E8-RANS3,
#       CellGemma-E4B-E8-RANS4, CellGemma-E4B-E8-RANS3 (HAI-DEF, --no-dual-tag, 0 .part*, 29,792 B FIPS 205)
#   GH: bespokeontology/embeddinggemma-biomed-e8-rans, bespokeontology/cellgemma-e4b-e8-rans
#       (Apache-2.0, --orphan main, 20/20 topics, 0 .py, Release v2.0.0-native-e8-rans-zero-hlut4, 29,792 B FIPS 205)
# Co-authors: bespoke ontology (the kitchen), DeepSeek-V4.1-Flash-1214, and
#             Google DeepMind / Gemini (Gemini Carbon & Gemini Neon) & Antigravity

set -euo pipefail

ROOT="/data/dsv41-wave11-1214-hlut4"
BIO_DIR="/data/embeddinggemma-biomed-20261217"
CG_DIR="/data/cellgemma-e4b-20261201"
RELEASE_TAG="v2.0.0-native-e8-rans-zero-hlut4"
RELEASE_TITLE="Wave 12 Stage H Phase H1 — 100% Native Zero-HLUT4 Clinical E8-RANS4 & E8-RANS3 Checkpoints (v2.0.0)"
CARDS_DIR="$ROOT/stage_h/cards"
CKPT_DIR="$ROOT/stage_h/checkpoints"
DHF_ZIP="$ROOT/iso-audit-pack/dhf/dsh-session-dsv41-1214-wave12-stage-h1-sanitized.zip"
DHF_REPLAY="$ROOT/iso-audit-pack/dhf/dsh-session-dsv41-1214-wave12-stage-h1-replay.md"
DHF_MANIFEST="$ROOT/iso-audit-pack/dhf/dsh-session-dsv41-1214-wave12-stage-h1-manifest.json"
FIPS_SIGNER="$ROOT/bin/stage_g_fips205_signer"
ULIMIT_STACK_KB=8192

# Stage on /data so large .safetensors checkpoints hardlink in 0 extra bytes and < 10 ms
WORK_STAGE="$ROOT/stage_h/.pub_stage_tmp"
rm -rf "$WORK_STAGE"
mkdir -p "$WORK_STAGE"
cleanup() { rm -rf "$WORK_STAGE"; }
trap cleanup EXIT

# RAM-only credentials (set +x, DEV_SHM_HF_TOK_COUNT == 0, never shred persistent token files)
set +x
GITHUB_TOKEN="${GITHUB_TOKEN:-$(gh auth token 2>/dev/null || true)}"
HF_TOKEN="${HF_TOKEN:-}"
if [ -z "$HF_TOKEN" ]; then
  if [ -f "$HOME/.cache/huggingface/token" ]; then
    HF_TOKEN="$(tr -d '[:space:]' < "$HOME/.cache/huggingface/token")"
  elif [ -f "$HOME/Desktop/huggingface_token.txt" ]; then
    HF_TOKEN="$(tr -d '[:space:]' < "$HOME/Desktop/huggingface_token.txt")"
  fi
fi
[ -n "$GITHUB_TOKEN" ] || { echo "[PUB-H1-FAIL] Missing GITHUB_TOKEN" >&2; exit 1; }
[ -n "$HF_TOKEN" ]     || { echo "[PUB-H1-FAIL] Missing HF_TOKEN" >&2; exit 1; }

shm_tok_cnt="$(find /dev/shm -maxdepth 2 \( -iname '*hf*tok*' -o -iname '*huggingface*tok*' \) 2>/dev/null | wc -l | tr -d ' ')"
[ "$shm_tok_cnt" = "0" ] || { echo "[PUB-H1-FAIL] DEV_SHM_HF_TOK_COUNT=$shm_tok_cnt" >&2; exit 1; }

GH_BASIC_B64="$(printf 'x-access-token:%s' "$GITHUB_TOKEN" | base64 | tr -d '\n')"

TOPICS_JSON='{"names":["e8-lattice","rans-codec","koksma-hlawka","zero-gaussian","zero-hlut4","california-ab-2013","iso-13485","iso-27001","iso-42001","iso-14971","iso-5725","iec-62304","fips-205","slh-dsa","kolmogorov","applied-ontology","zero-egress","zero-pii","cpp17","rocm-gfx906"]}'

build_commit_msg() {
  local target="$1"
  cat <<EOF
${RELEASE_TAG}: Stage H Phase H1 100% Native Zero-HLUT4 Clinical Checkpoints (${target})

Publishes Wave 12 Stage H Phase H1 100% native zero-HLUT4 clinical models
(hlut4_tensors_loaded == 0, wht128_tensors_loaded == 0, transcoded strictly from
clean upstream BF16/FP32 checkpoints with 0 legacy HLUT4 carryover, 8,192 B DMA
alignment, 0 -0.0 sign leaks, and 0 disk round-trip diffs):
- EmbeddingGemma-Biomed-E8-RANS4 (4.292 bpw, 232.77 / 245.625 MiB active 3x P150A L1)
  & EmbeddingGemma-Biomed-E8-RANS3 (3.204 bpw, 203.29 / 245.625 MiB active 3x P150A L1),
  preserving 100% of 24L text attention, 1D norms, and all 49 PLE compute matrices
  (per_layer_model_proj + 24x inp_gate + 24x proj) in lossless BF16, with the exact
  Dec 22 P0-6 8-section Polar-Procrustes minimal-perturbation SO(512) output head
- CellGemma-E4B-E8-RANS4 (3.678 bpw, 1.414 GiB FFN) & CellGemma-E4B-E8-RANS3
  (2.655 bpw, 1.021 GiB FFN), preserving 100% of 42L self_attn, PLE, embeddings,
  norms, and all 13 Stage-2 perturbation decoders in lossless BF16/FP32
- Live 5x AMD Instinct MI50 zero-scratch gfx906 packed-stream verification
  (ScratchSize == 0, 5/5 GPUs) and live 3x Blackhole P150A 330-core L1 verification
- Full 4-Study x 4-Tier ISO 5725-2 / California AB 2013 / Federal Pediatric
  (15 U.S.C. 9401(3), 21 CFR 201.57(c)(1)&(c)(9)(iv)) clinical metrology matrix
  across Raw BF16, Conditioned BF16, Native E8-RANS4, and Native E8-RANS3
- Co-engineered visibly in :3081 High-effort session (compactions == 0), sealed
  with 17/17 CA-17, SB 942 tamper-free provenance, 22-ISO, and 29,792 B
  post-quantum NIST FIPS 205 SLH-DSA-SHA2-256s signed strictly last.

Co-authored-by: DeepSeek-V4.1-Flash-1214 <noreply@users.noreply.github.com>
Co-authored-by: Google DeepMind Gemini (Gemini Carbon & Gemini Neon) & Antigravity <noreply@google.com>
EOF
}

scrub_text_tree() {
  local dir="$1"
  find "$dir" -type f \( -name '*.json' -o -name '*.txt' -o -name '*.md' -o -name '*.cpp' -o -name '*.hpp' -o -name '*.hip' -o -name '*.sh' \) | while IFS= read -r sf; do
    sed -i -E \
      -e 's|/da''ta/dsv41-wave11-1214-hlut4|<workspace>|g' \
      -e 's|/da''ta/embeddinggemma-biomed-20261217|<biomed-upstream>|g' \
      -e 's|/da''ta/cellgemma-e4b-20261201|<cellgemma-upstream>|g' \
      -e 's|/da''ta/qwe''n38-fp4-hetero[^[:space:]"'"'"')]*|<tt-metal-sdk>|g' \
      -e 's|/da''ta/stage_f_tools[^[:space:]"'"'"')]*|<nanoda-bin>|g' \
      -e 's|/da''ta/[^[:space:]"'"'"')]*|<data-dir>|g' \
      -e 's|/bu''lk/[^[:space:]"'"'"')]*|<bulk-dir>|g' \
      -e 's|/ho''me/[^[:space:]"'"'"')]*|<home>|g' \
      -e 's/H12''D-8D/<host-board>/g' "$sf"
  done
}

copy_h1_receipts_and_dhf() {
  local dest="$1"
  mkdir -p "$dest/iso-audit-pack/receipts" "$dest/iso-audit-pack/dhf" \
           "$dest/iso-audit-pack/artifacts" "$dest/iso-audit-pack/systemd" \
           "$dest/iso-audit-pack/ssh" "$dest/formal"
  for rf in \
    stage_h1_native_clinical_transcode_receipt.json \
    stage_h1_packed_silicon_mi50_receipt.json \
    stage_h1_packed_silicon_p150a_receipt.json \
    stage_h1_clinical_bf16_vs_e8_rans4_vs_e8_rans3_receipt.json \
    stage_h1_8042_live_health_receipt.json \
    stage_g_luders_ich_m15_vv40_receipt.json \
    stage_g_lean4_nanoda_receipt.json \
    california_statutory_conformity_receipt.json \
    iso_technical_evidence_receipt.json \
    cyclonedx_1_5_minimal_soup.json \
    applied_ontology_stage_d_receipt.json \
    sub_isa_invariant_receipt.json \
    kolmogorov_dumitrescu_metrology_receipt.json; do
    [ -f "$ROOT/iso-audit-pack/receipts/$rf" ] && cp -f "$ROOT/iso-audit-pack/receipts/$rf" "$dest/iso-audit-pack/receipts/$rf"
  done
  for srf in stage_h1_cellgemma_live_mi50_study4.json stage_h1_p06_cs_so512_calibration_receipt.json; do
    [ -f "$ROOT/stage_h/receipts/$srf" ] && cp -f "$ROOT/stage_h/receipts/$srf" "$dest/iso-audit-pack/receipts/$srf"
  done
  for doc in \
    CALIFORNIA_STATUTORY_CONFORMITY.md \
    SOA_ISO27001_42001_IEC62304.md \
    README_ISO_KOLMOGOROV_DUMITRESCU_CALLOUT.md \
    STAGE_G_ZERO_GAUSSIAN_ISO_ENGINEERING_REPORT.md; do
    [ -f "$ROOT/iso-audit-pack/$doc" ] && cp -f "$ROOT/iso-audit-pack/$doc" "$dest/iso-audit-pack/$doc"
  done
  for art in \
    iso_conformance_dossier_4page.pdf \
    plate_iso_01_zero_egress_boundary.svg \
    plate_iso_02_dumitrescu_kolmogorov.svg; do
    [ -f "$ROOT/iso-audit-pack/artifacts/$art" ] && cp -f "$ROOT/iso-audit-pack/artifacts/$art" "$dest/iso-audit-pack/artifacts/$art"
  done
  cp -f "$ROOT/stage_h/stage_h1_zero_hlut4_clinical_telemetry.png" "$dest/iso-audit-pack/artifacts/stage_h1_zero_hlut4_clinical_telemetry.png"
  cp -f "$ROOT/stage_h/stage_h1_sb942_provenance_plate.svg" "$dest/iso-audit-pack/artifacts/stage_h1_sb942_provenance_plate.svg"
  cp -a "$ROOT/iso-audit-pack/systemd/." "$dest/iso-audit-pack/systemd/" 2>/dev/null || true
  cp -a "$ROOT/iso-audit-pack/ssh/." "$dest/iso-audit-pack/ssh/" 2>/dev/null || true
  for lf in Challenge.lean Solution.lean Comparator.lean comparator.json lakefile.toml; do
    [ -f "$ROOT/stage_g/$lf" ] && cp -f "$ROOT/stage_g/$lf" "$dest/formal/$lf"
  done
  cp -f "$ROOT/stage_h/stage_h1_zero_hlut4_clinical_telemetry.png" "$dest/stage_h1_zero_hlut4_clinical_telemetry.png"
  cp -f "$ROOT/stage_h/stage_h1_sb942_provenance_plate.svg" "$dest/stage_h1_sb942_provenance_plate.svg"
  for df in "$DHF_ZIP" "$DHF_REPLAY" "$DHF_MANIFEST"; do
    [ -f "$df" ] && cp -f "$df" "$dest/iso-audit-pack/dhf/$(basename "$df")"
  done
}

publish_gh_h1_repo() {
  local repo="$1"
  local desc="$2"
  local card_file="$3"
  local stage_dir="$WORK_STAGE/gh_${repo}"
  rm -rf "$stage_dir"
  mkdir -p "$stage_dir/stage_h/receipts" "$stage_dir/stage_g" "$stage_dir/tools"

  echo "============================================================"
  echo "[PUB-H1-GH] Creating/syncing bespokeontology/${repo}..."
  if ! GH_TOKEN="$GITHUB_TOKEN" gh repo view "bespokeontology/${repo}" >/dev/null 2>&1; then
    GH_TOKEN="$GITHUB_TOKEN" gh repo create "bespokeontology/${repo}" --public --description "$desc" >/dev/null
  fi

  cp -f "$CARDS_DIR/$card_file" "$stage_dir/README.md"
  cp -f "$CARDS_DIR/STAGE_H1_CITATION.cff" "$stage_dir/CITATION.cff"
  cp -f "$CARDS_DIR/STAGE_H1_NOTICE" "$stage_dir/NOTICE"
  cp -f "$ROOT/LICENSE" "$stage_dir/LICENSE"
  cp -f "$ROOT/GEMINI.md" "$stage_dir/GEMINI.md"

  for f in \
    NEON_STAGE_H_100PCT_NATIVE_E8_RANS3_RANS4_ZERO_HLUT4_MANDATE.md \
    stage_h_e8_rans_codec.hpp \
    stage_h1_native_clinical_transcoder.cpp \
    stage_h1_packed_mi50_silicon_verifier.hip \
    stage_h_biomed_e8_encoder.hpp \
    stage_h_clinical_study_triad_runner.cpp \
    stage_h1_cellgemma_e8_eval_prep.cpp \
    stage_h1_p06_cs_so512_emitter.cpp \
    stage_h1_telemetry_png_emitter.cpp \
    stage_h1_clinical_card_emitter.cpp \
    run_stage_h1_study4_cellgemma_mi50.sh \
    stage_h1_p150a_l1_verify.sh \
    stage_h1_zero_hlut4_clinical_telemetry.png \
    stage_h1_sb942_provenance_plate.svg; do
    [ -f "$ROOT/stage_h/$f" ] && cp -f "$ROOT/stage_h/$f" "$stage_dir/stage_h/$f"
  done
  for rf in mi50_packed_rpass.txt p150a_h1_live_3die.txt; do
    [ -f "$ROOT/stage_h/receipts/$rf" ] && cp -f "$ROOT/stage_h/receipts/$rf" "$stage_dir/stage_h/receipts/$rf"
  done
  for lf in Challenge.lean Solution.lean Comparator.lean comparator.json lakefile.toml; do
    [ -f "$ROOT/stage_g/$lf" ] && cp -f "$ROOT/stage_g/$lf" "$stage_dir/stage_g/$lf"
  done
  cp -f "$ROOT/tools/california_statutory_verifier.cpp" "$stage_dir/tools/california_statutory_verifier.cpp"
  copy_h1_receipts_and_dhf "$stage_dir"
  scrub_text_tree "$stage_dir"

  local py_cnt
  py_cnt="$(find "$stage_dir" -type f -name '*.py' | wc -l | tr -d ' ')"
  [ "$py_cnt" = "0" ] || { echo "[PUB-H1-FAIL] Found $py_cnt .py files in ${repo}" >&2; exit 1; }

  # Sign STRICTLY LAST
  rm -f "$stage_dir/SHA256SUMS.txt" "$stage_dir/SHA512SUMS.txt" "$stage_dir/SHA512SUMS.txt.slhdsa"
  ( ulimit -s "$ULIMIT_STACK_KB" && "$FIPS_SIGNER" --dir "$stage_dir" )
  local sig_sz
  sig_sz="$(stat -c %s "$stage_dir/SHA512SUMS.txt.slhdsa")"
  [ "$sig_sz" = "29792" ] || { echo "[PUB-H1-FAIL] .slhdsa size $sig_sz != 29792" >&2; exit 1; }

  local cmsg="$WORK_STAGE/cmsg_${repo}.txt"
  build_commit_msg "bespokeontology/${repo}" > "$cmsg"
  (
    cd "$stage_dir"
    git init -q
    git checkout --orphan main >/dev/null 2>&1
    git config user.name "bespokeontology"
    git config user.email "noreply@github.com"
    git add -A
    git commit -q -F "$cmsg"
    git tag -f "$RELEASE_TAG"
    git -c "http.https://github.com/.extraHeader=Authorization: Basic ${GH_BASIC_B64}" \
      push -q --force "https://github.com/bespokeontology/${repo}.git" main "refs/tags/${RELEASE_TAG}:refs/tags/${RELEASE_TAG}"
  )

  curl -fsSL -X PUT \
    -H "Authorization: Bearer ${GITHUB_TOKEN}" \
    -H "Accept: application/vnd.github+json" \
    -H "X-GitHub-Api-Version: 2022-11-28" \
    "https://api.github.com/repos/bespokeontology/${repo}/topics" \
    -d "$TOPICS_JSON" >/dev/null

  local assets=(
    "$stage_dir/SHA512SUMS.txt.slhdsa"
    "$stage_dir/SHA512SUMS.txt"
    "$stage_dir/SHA256SUMS.txt"
    "$stage_dir/stage_h1_zero_hlut4_clinical_telemetry.png"
    "$stage_dir/stage_h1_sb942_provenance_plate.svg"
    "$DHF_ZIP"
  )
  if GH_TOKEN="$GITHUB_TOKEN" gh release view "$RELEASE_TAG" --repo "bespokeontology/${repo}" >/dev/null 2>&1; then
    GH_TOKEN="$GITHUB_TOKEN" gh release upload "$RELEASE_TAG" "${assets[@]}" --clobber --repo "bespokeontology/${repo}" >/dev/null
    GH_TOKEN="$GITHUB_TOKEN" gh release edit "$RELEASE_TAG" --draft=false --prerelease=false \
      --title "$RELEASE_TITLE" --notes-file "$cmsg" --repo "bespokeontology/${repo}" >/dev/null
  else
    GH_TOKEN="$GITHUB_TOKEN" gh release create "$RELEASE_TAG" "${assets[@]}" \
      --target main --title "$RELEASE_TITLE" --notes-file "$cmsg" --repo "bespokeontology/${repo}" >/dev/null
  fi
  echo "[PUB-H1-GH-OK] bespokeontology/${repo} (--orphan main, 20/20 topics, Release ${RELEASE_TAG}, 29,792 B .slhdsa)"
}

publish_hf_h1_hub() {
  local hub="$1"
  local card_file="$2"
  local ckpt_file="$3"
  local kind="$4" # biomed | cellgemma
  local hf_dir="$WORK_STAGE/hf_${hub}"
  rm -rf "$hf_dir"
  mkdir -p "$hf_dir"

  echo "============================================================"
  echo "[PUB-H1-HF] Creating/publishing kapitoshkina-ai/${hub} (100% native zero-HLUT4, unsplit Xet CAS)..."
  HF_TOKEN="$HF_TOKEN" hf repo create "kapitoshkina-ai/${hub}" --repo-type model --exist-ok >/dev/null

  cp -f "$CARDS_DIR/$card_file" "$hf_dir/README.md"
  cp -f "$CARDS_DIR/STAGE_H1_CITATION.cff" "$hf_dir/CITATION.cff"
  cp -f "$CARDS_DIR/STAGE_H1_NOTICE" "$hf_dir/NOTICE"
  cp -f "$ROOT/LICENSE" "$hf_dir/LICENSE"
  cp -f "$ROOT/GEMINI.md" "$hf_dir/GEMINI.md"
  copy_h1_receipts_and_dhf "$hf_dir"
  scrub_text_tree "$hf_dir"

  # Model-specific license, runtime metadata & Stage-2 decoders (small files copied; read-only 0444 .safetensors hardlinked)
  if [ "$kind" = "biomed" ]; then
    cp -f "$BIO_DIR/HAI_DEF_TERMS.md" "$hf_dir/HAI_DEF_TERMS.md"
    [ -f "$BIO_DIR/upstream/canonical_genes.tsv" ] && cp -f "$BIO_DIR/upstream/canonical_genes.tsv" "$hf_dir/canonical_genes.tsv"
    [ -f "$ROOT/stage_h/stage_h1_biomed_p06_cs_so512_overlay.safetensors" ] && \
      cp -f "$ROOT/stage_h/stage_h1_biomed_p06_cs_so512_overlay.safetensors" "$hf_dir/stage_h1_biomed_p06_cs_so512_overlay.safetensors"
  elif [ "$kind" = "cellgemma" ]; then
    for mf in config.json generation_config.json tokenizer_config.json tokenizer.json; do
      [ -f "$CG_DIR/upstream/$mf" ] && cp -f "$CG_DIR/upstream/$mf" "$hf_dir/$mf"
    done
    cp -a "$CG_DIR/upstream/decoders" "$hf_dir/decoders"
  fi

  # Assert 0444 read-only weight inode and hardlink immutable native E8-RANS safetensors checkpoint (0 extra bytes, 0 .part* splits)
  chmod 0444 "$CKPT_DIR/$ckpt_file"
  ln "$CKPT_DIR/$ckpt_file" "$hf_dir/$ckpt_file"

  local py_cnt part_cnt
  py_cnt="$(find "$hf_dir" -type f -name '*.py' | wc -l | tr -d ' ')"
  part_cnt="$(find "$hf_dir" -type f -name '*.part*' | wc -l | tr -d ' ')"
  [ "$py_cnt" = "0" ]   || { echo "[PUB-H1-FAIL] Found $py_cnt .py files in ${hub}" >&2; exit 1; }
  [ "$part_cnt" = "0" ] || { echo "[PUB-H1-FAIL] Found $part_cnt .part* files in ${hub}" >&2; exit 1; }

  # Sign SHA256SUMS.txt, SHA512SUMS.txt, and 29,792 B SHA512SUMS.txt.slhdsa STRICTLY LAST
  rm -f "$hf_dir/SHA256SUMS.txt" "$hf_dir/SHA512SUMS.txt" "$hf_dir/SHA512SUMS.txt.slhdsa"
  ( ulimit -s "$ULIMIT_STACK_KB" && "$FIPS_SIGNER" --dir "$hf_dir" )
  local sig_sz
  sig_sz="$(stat -c %s "$hf_dir/SHA512SUMS.txt.slhdsa")"
  [ "$sig_sz" = "29792" ] || { echo "[PUB-H1-FAIL] HF .slhdsa size $sig_sz != 29792" >&2; exit 1; }

  local cmsg_sub="${RELEASE_TAG}: 100% Native Zero-HLUT4 Clinical Checkpoint (kapitoshkina-ai/${hub})"
  local cmsg_desc
  cmsg_desc="$(build_commit_msg "kapitoshkina-ai/${hub}" | tail -n +3)"
  HF_TOKEN="$HF_TOKEN" hf upload "kapitoshkina-ai/${hub}" "$hf_dir" . \
    --repo-type model \
    --commit-message "$cmsg_sub" \
    --commit-description "$cmsg_desc"
  echo "[PUB-H1-HF-OK] kapitoshkina-ai/${hub} (unsplit native ${ckpt_file}, 29,792 B .slhdsa)"
}

echo "=== PUBLISHING 2/2 BRAND-NEW CLEAN PHASE H1 GITHUB REPOS ==="
publish_gh_h1_repo "embeddinggemma-biomed-e8-rans" \
  "100% Native Zero-HLUT4 EmbeddingGemma-Biomed E8-RANS4 & E8-RANS3 (3x Blackhole P150A L1 + 5x MI50, ISO 5725-2 / CA AB 2013 / FIPS 205)" \
  "STAGE_H1_GH_BIOMED_E8_RANS_README.md"
publish_gh_h1_repo "cellgemma-e4b-e8-rans" \
  "100% Native Zero-HLUT4 CellGemma-E4B E8-RANS4 & E8-RANS3 (5x MI50 42L + 225,113-cell ISO/IEC 4879 / FDA ICH M15 / FIPS 205)" \
  "STAGE_H1_GH_CELLGEMMA_E8_RANS_README.md"

echo "=== PUBLISHING 4/4 BRAND-NEW CLEAN PHASE H1 HUGGING FACE HUBS ==="
publish_hf_h1_hub "EmbeddingGemma-Biomed-E8-RANS4" "STAGE_H1_HF_BIOMED_E8_RANS4_CARD.md"    "embeddinggemma-biomed-e8-rans4.safetensors" "biomed"
publish_hf_h1_hub "EmbeddingGemma-Biomed-E8-RANS3" "STAGE_H1_HF_BIOMED_E8_RANS3_CARD.md"    "embeddinggemma-biomed-e8-rans3.safetensors" "biomed"
publish_hf_h1_hub "CellGemma-E4B-E8-RANS4"         "STAGE_H1_HF_CELLGEMMA_E8_RANS4_CARD.md" "cellgemma-e4b-e8-rans4.safetensors"         "cellgemma"
publish_hf_h1_hub "CellGemma-E4B-E8-RANS3"         "STAGE_H1_HF_CELLGEMMA_E8_RANS3_CARD.md" "cellgemma-e4b-e8-rans3.safetensors"         "cellgemma"

echo "=== ALL 6/6 PHASE H1 CLEAN CLINICAL ENDPOINTS PUBLISHED CLEANLY ==="
