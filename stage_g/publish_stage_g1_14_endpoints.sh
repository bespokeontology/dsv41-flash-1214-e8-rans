#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# bespoke ontology (the kitchen) — Wave 11 Stage G.1 Zero-Python 13-Endpoint GitHub & Hugging Face Fleet Publisher
# Co-authors: bespoke ontology (the kitchen), DeepSeek-V4.1-Flash-1214, and
#             Gemini (via Gemini CLI)

set -euo pipefail

ROOT="/data/dsv41-wave11-1214-hlut4"
RELEASE_TAG="v1.5.1-wave11-e8-rans4-facility-overhaul"
RELEASE_TITLE="Wave 11 Stage G.1 — Live E8-RANS4 Runtime Cutover, 5-Theorem Lean 4 + nanoda & Facility-First Computational Metrology Cards (v1.5.1)"
DHF_T1_ZIP="$ROOT/iso-audit-pack/dhf/dsh-session-dsv41-1214-wave11-stage-g1-turn1-build-sanitized.zip"
DHF_T1_REPLAY="$ROOT/iso-audit-pack/dhf/dsh-session-dsv41-1214-wave11-stage-g1-turn1-build-replay.md"
DHF_T1_MANIFEST="$ROOT/iso-audit-pack/dhf/dsh-session-dsv41-1214-wave11-stage-g1-turn1-build-manifest.json"
DHF_T2_ZIP="$ROOT/iso-audit-pack/dhf/dsh-session-dsv41-1214-wave11-stage-g1-e8-rans4-coengineered-sanitized.zip"
DHF_T2_REPLAY="$ROOT/iso-audit-pack/dhf/dsh-session-dsv41-1214-wave11-stage-g1-e8-rans4-coengineered-replay.md"
DHF_T2_MANIFEST="$ROOT/iso-audit-pack/dhf/dsh-session-dsv41-1214-wave11-stage-g1-e8-rans4-coengineered-manifest.json"
OVERLAY_DSV="$ROOT/stage_g1_dsv41_e8_rans4_overlay.safetensors"
OVERLAY_BIO="$ROOT/stage_g1_biomed_e8_rans4_overlay.safetensors"
FIPS_SIGNER="$ROOT/bin/stage_g_fips205_signer"
CARDS_DIR="$ROOT/stage_g/cards_g1"
ULIMIT_STACK_KB=8192

WORK_TMP="$(mktemp -d /tmp/stage_g1_fleet_pub.XXXXXX)"
cleanup() { rm -rf "$WORK_TMP"; }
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
[ -n "$GITHUB_TOKEN" ] || { echo "[PUB-FAIL] Missing GITHUB_TOKEN" >&2; exit 1; }
[ -n "$HF_TOKEN" ]     || { echo "[PUB-FAIL] Missing HF_TOKEN" >&2; exit 1; }

shm_tok_cnt="$(find /dev/shm -maxdepth 2 \( -iname '*hf*tok*' -o -iname '*huggingface*tok*' \) 2>/dev/null | wc -l | tr -d ' ')"
[ "$shm_tok_cnt" = "0" ] || { echo "[PUB-FAIL] DEV_SHM_HF_TOK_COUNT=$shm_tok_cnt" >&2; exit 1; }

GH_BASIC_B64="$(printf 'x-access-token:%s' "$GITHUB_TOKEN" | base64 | tr -d '\n')"

topics_json_for_repo() {
  case "$1" in
    dsv41-flash-1214-wht128-hlut4|embeddinggemma-biomed-mi50-p150a|cellgemma-e4b-mi50-p150a|as-uveitis-kolmogorov-concordance)
      printf '{"names":["e8-lattice","rans-codec","koksma-hlawka","zero-gaussian","california-ab-2013","iso-13485","iso-27001","iso-42001","iso-14971","iso-5725","iec-62304","fips-205","slh-dsa","kolmogorov","applied-ontology","zero-egress","zero-pii","cpp17","rocm-gfx906","tenstorrent-blackhole"]}'
      ;;
    dsv41-flash-1214-tpu|embeddinggemma-biomed-tpu)
      printf '{"names":["e8-lattice","rans-codec","koksma-hlawka","zero-gaussian","california-ab-2013","iso-13485","iso-27001","iso-42001","iso-14971","iso-5725","iec-62304","fips-205","slh-dsa","kolmogorov","applied-ontology","zero-egress","zero-pii","cpp17","google-cloud-tpu","trillium-v6e"]}'
      ;;
    dsv41-flash-1214-cuda-spark|embeddinggemma-biomed-cuda-spark)
      printf '{"names":["e8-lattice","rans-codec","koksma-hlawka","zero-gaussian","california-ab-2013","iso-13485","iso-27001","iso-42001","iso-14971","iso-5725","iec-62304","fips-205","slh-dsa","kolmogorov","applied-ontology","zero-egress","zero-pii","cpp17","nvidia-blackwell","sm120-sm121a"]}'
      ;;
    *)
      echo "[PUB-FAIL] Unknown repo for topics: $1" >&2; return 1 ;;
  esac
}

build_commit_msg() {
  local target="$1"
  cat <<EOF
${RELEASE_TAG}: Stage G.1 Live E8-RANS4 Cutover, 5-Theorem Lean 4 & Facility-First Cards (${target})

Seals Wave 11 Stage G.1 hands-on co-engineering across two zero-compaction :3081
sessions (68 apply_patch edits across 17 files in Turn 1 build + 26 apply_patch
edits under live DeepSeek-V4.1-Flash-1214-RAREBAL-E8-RANS4 with 32,774 live
gfx906 E8-RANS4 head kernel dispatches and DeepSeek-ViT PNG read-back):
- Live :8042 runtime integration (--e8-rans4-overlay, 10 active E8-RANS4 head
  tensors, 1,037 lossless BF16 spine tensors, 15,744 Xet-deduped base shards,
  202/202 gfx906 kernels nonzero_scratch=0, 0 PCIe RMW atomics)
- Solo uncontended 5x MI50 E8-RANS4 roofline: 102.28 us, 1,025.24 GB/s eff BF16
  (2,050.48 GB/s FP32-eq), 512.62 Gweights/s, 0/10,240 diffs, 0 -0.0 leaks
- Solo uncontended 3x Blackhole P150A Test 1C wide-shell E8-RANS4 (shell^2=162,
  330 harvested cores, 0 B BRISC stack): 3,471.73 Mweights/s (6.943 GB/s eff),
  0/591,360 diffs, 0/8 CB canary spills, HW digest 0x20ff53a236239f7b
- Real-shard 4-tier calibration (all_gates_passed 4/4, -O3 == ASan/UBSan):
  E8-RANS4 4.1187 bpw MoE / 4.0367 bpw Head (KLD 0.013394 nats, -36.9% vs HLUT4
  0.021223; 8/8 FDA BLA 125433 SEC_1_1_1_4 +0.000480; PubMed-20 0.9977) and
  E8-RANS3 3.0293 bpw MoE (300B ERNIE-5.5 108.40 GiB < 128 GiB MI50 HBM2)
- Lean 4 v4.35.0 + Comparator.lean + Rust nanoda_bin: 5/5 theorems, 10/10 AST
  identical, 0 escapes (Theorem 5 E8-RANS4 wide-shell XOR & octave contraction)
- Facility-First 4-Tier ISO 5725-2 / California AB 2013 & Federal Pediatric
  Product-Safety (15 U.S.C. 9401(3), 21 CFR 201.57(c)(1)&(c)(9)(iv)) cards,
  dual 16/16 Zero-PII DHF ZIPs, 17/17 CA-17, 22-ISO, and 29,792 B NIST FIPS 205
  SLH-DSA-SHA2-256s signed strictly last (UNSIGNED_COUNT == 0).

Co-authored-by: DeepSeek-V4.1-Flash-1214 <noreply@users.noreply.github.com>
Co-authored-by: gemini-cli <218195315+gemini-cli@users.noreply.github.com>
EOF
}

copy_stage_g1_bundle() {
  local dest="$1"
  local include_tpu_nb="$2"
  local include_track1_src="$3"

  cp -f "$CARDS_DIR/STAGE_G1_CITATION.cff" "$dest/CITATION.cff"
  cp -f "$CARDS_DIR/STAGE_G1_NOTICE" "$dest/NOTICE"
  cp -f "$ROOT/GEMINI.md" "$dest/GEMINI.md"
  cp -f "$ROOT/LICENSE" "$dest/LICENSE"
  cp -f "$ROOT/stage_g/stage_g1_zero_gaussian_telemetry.png" "$dest/stage_g1_zero_gaussian_telemetry.png"
  cp -f "$ROOT/stage_g/stage_g1_sb942_provenance_plate.svg" "$dest/stage_g1_sb942_provenance_plate.svg"
  cp -f "$ROOT/stage_g/stage_g_zero_gaussian_telemetry.png" "$dest/stage_g_zero_gaussian_telemetry.png"
  cp -f "$ROOT/stage_g/stage_g_sb942_provenance_plate.svg" "$dest/stage_g_sb942_provenance_plate.svg"

  mkdir -p "$dest/stage_g/intermediate" "$dest/iso-audit-pack/receipts" "$dest/iso-audit-pack/artifacts" "$dest/iso-audit-pack/dhf"
  for f in \
    Challenge.lean Solution.lean Comparator.lean comparator.json lakefile.toml \
    NEON_STAGE_G_ZERO_GAUSSIAN_E8_RANS_KOKSMA_MANDATE.md \
    NEON_STAGE_G1_DEEPSEEK_HANDS_ON_E8R4_AND_FACILITY_CARDS_MANDATE.md \
    FACILITY_FIRST_CARD_SPEC.md \
    stage_g_zero_gaussian_e8_rans_koksma_suite.cpp \
    stage_g_e8_rans4_hifi_sweep.cpp \
    stage_g_luders_zeta_purinergic_deconfounder.cpp \
    stage_g_gfx906_wave64_lds_rans64_e8_gemv.cpp \
    stage_g_gfx906_wave64_lds_rans64_e8_gemv.hip \
    tt_metal_p150a_stage_g_l1_gf2_qmc_and_rans_kernels.cpp \
    stage_g_cuda_blackwell_warp32_rans64_e8_verifier.cu \
    stage_g_cuda_blackwell_warp32_rans64_e8_verifier.cpp \
    stage_g_telemetry_png_and_sb942_svg_emitter.cpp \
    stage_g_card_emitter.cpp \
    stage_g1_facility_card_emitter.cpp \
    stage_g_fips205_slhdsa_manifest_verifier.cpp \
    stage_g_zero_gaussian_telemetry.png \
    stage_g_sb942_provenance_plate.svg \
    stage_g1_zero_gaussian_telemetry.png \
    stage_g1_sb942_provenance_plate.svg; do
    [ -f "$ROOT/stage_g/$f" ] && cp -f "$ROOT/stage_g/$f" "$dest/stage_g/$f"
  done
  for logf in suite_o3.txt suite_asan.txt luders_o3.txt luders_asan.txt gfx906_o3.txt gfx906_asan.txt \
              p150_host_o3.txt p150_host_asan.txt cuda_o3.txt cuda_asan.txt mi50_hip_rpass.txt \
              mi50_live_5gpu.txt p150a_live_3die.txt; do
    [ -f "$ROOT/stage_g/intermediate/$logf" ] && cp -f "$ROOT/stage_g/intermediate/$logf" "$dest/stage_g/intermediate/$logf"
  done

  for rf in stage_g_gfx906_e8_rans64_receipt.json stage_g_mi50_rans64_e8_receipt.json \
            stage_g_p150a_l1_qmc_rans_receipt.json stage_g_real_shard_calibration_receipt.json \
            stage_g1_e8_rans4_vs_rans3_calibration_receipt.json \
            stage_g1_8042_live_e8_rans4_health_receipt.json \
            stage_g1_8042_live_e8_rans4_health_final_receipt.json \
            stage_g_luders_ich_m15_vv40_receipt.json stage_g_lean4_nanoda_receipt.json \
            california_statutory_conformity_receipt.json iso_technical_evidence_receipt.json \
            cyclonedx_1_5_minimal_soup.json; do
    [ -f "$ROOT/iso-audit-pack/receipts/$rf" ] && cp -f "$ROOT/iso-audit-pack/receipts/$rf" "$dest/iso-audit-pack/receipts/$rf"
  done
  cp -f "$ROOT/iso-audit-pack/CALIFORNIA_STATUTORY_CONFORMITY.md" "$dest/iso-audit-pack/CALIFORNIA_STATUTORY_CONFORMITY.md"
  cp -f "$ROOT/iso-audit-pack/STAGE_G_ZERO_GAUSSIAN_ISO_ENGINEERING_REPORT.md" "$dest/iso-audit-pack/STAGE_G_ZERO_GAUSSIAN_ISO_ENGINEERING_REPORT.md"
  cp -f "$ROOT/stage_g/stage_g1_zero_gaussian_telemetry.png" "$dest/iso-audit-pack/artifacts/stage_g1_zero_gaussian_telemetry.png"
  cp -f "$ROOT/stage_g/stage_g1_sb942_provenance_plate.svg" "$dest/iso-audit-pack/artifacts/stage_g1_sb942_provenance_plate.svg"
  cp -f "$ROOT/stage_g/stage_g_zero_gaussian_telemetry.png" "$dest/iso-audit-pack/artifacts/stage_g_zero_gaussian_telemetry.png"
  cp -f "$ROOT/stage_g/stage_g_sb942_provenance_plate.svg" "$dest/iso-audit-pack/artifacts/stage_g_sb942_provenance_plate.svg"
  cp -f "$ROOT/iso-audit-pack/artifacts/iso_conformance_dossier_4page.pdf" "$dest/iso-audit-pack/artifacts/iso_conformance_dossier_4page.pdf"
  cp -f "$ROOT/iso-audit-pack/artifacts/plate_iso_01_zero_egress_boundary.svg" "$dest/iso-audit-pack/artifacts/plate_iso_01_zero_egress_boundary.svg"
  cp -f "$ROOT/iso-audit-pack/artifacts/plate_iso_02_dumitrescu_kolmogorov.svg" "$dest/iso-audit-pack/artifacts/plate_iso_02_dumitrescu_kolmogorov.svg"

  # Dual zero-compaction sanitized DHF ZIPs (Turn 1 build + Fresh E8-RANS4 cutover)
  for df in "$DHF_T1_ZIP" "$DHF_T1_REPLAY" "$DHF_T1_MANIFEST" "$DHF_T2_ZIP" "$DHF_T2_REPLAY" "$DHF_T2_MANIFEST"; do
    cp -f "$df" "$dest/iso-audit-pack/dhf/$(basename "$df")"
  done

  if [ "$include_tpu_nb" -eq 1 ]; then
    mkdir -p "$dest/track2_stage_g_colab"
    cp -f "$ROOT/track2_stage_g_colab/stage_g_trillium_tpu_v6e_colab.ipynb" "$dest/track2_stage_g_colab/stage_g_trillium_tpu_v6e_colab.ipynb"
  fi
  if [ "$include_track1_src" -eq 1 ]; then
    mkdir -p "$dest/mi50" "$dest/p150/kernels" "$dest/tools" "$dest/docs" "$dest/scripts"
    cp -f "$ROOT/Makefile" "$dest/Makefile"
    cp -f "$ROOT/mi50/stage_g_gfx906_wave64_lds_rans64_e8_gemv.hip" "$dest/mi50/"
    cp -f "$ROOT/mi50/stage_g_mi50_rans64_e8_runner.hip" "$dest/mi50/"
    cp -f "$ROOT/mi50/dsv41_e8_rans4_kernels.hpp" "$dest/mi50/"
    cp -f "$ROOT/mi50/dsv41_e8_rans4_kernels.hip" "$dest/mi50/"
    cp -f "$ROOT/mi50/dsv41_runtime.hpp" "$dest/mi50/"
    cp -f "$ROOT/mi50/dsv41_runtime.cpp" "$dest/mi50/"
    cp -f "$ROOT/mi50/dsv41_fe.cpp" "$dest/mi50/"
    cp -f "$ROOT/p150/stage_g_p150a_runner.cpp" "$dest/p150/"
    cp -f "$ROOT/p150/kernels/stage_g_rans64_e8_unpack_brisc.cpp" "$dest/p150/kernels/"
    cp -f "$ROOT/p150/kernels/stage_g_bb288_gf2_qmc_brisc.cpp" "$dest/p150/kernels/"
    cp -f "$ROOT/tools/stage_g_real_shard_calibrator.cpp" "$dest/tools/"
    cp -f "$ROOT/tools/stage_g_luders_ich_m15_vv40.cpp" "$dest/tools/"
    cp -f "$ROOT/scripts/start_dsv41_stage_g1_e8_rans4_fe.sh" "$dest/scripts/"
    cp -f "$ROOT/docs/bo_open_016_wave11_stage_g_broadsheet_3x4.jpg" "$dest/docs/"
  fi
}

scrub_staged_paths() {
  local dir="$1"
  for sf in "$dir"/stage_g/intermediate/*.txt \
            "$dir"/iso-audit-pack/receipts/*.json \
            "$dir"/stage_g/*.cpp "$dir"/stage_g/*.md \
            "$dir"/scripts/*.sh; do
    if [ -f "$sf" ]; then
      sed -i -E \
        -e 's|/da''ta/dsv41-wave11-1214-hlut4|<workspace>|g' \
        -e 's|/da''ta/qwe''n38-fp4-hetero[^[:space:]"'"'"')]*|<tt-metal-sdk>|g' \
        -e 's|/da''ta/stage_f_tools[^[:space:]"'"'"')]*|<nanoda-bin>|g' \
        -e 's|/da''ta/[^[:space:]"'"'"')]*|<data-dir>|g' \
        -e 's|/bu''lk/[^[:space:]"'"'"')]*|<bulk-dir>|g' \
        -e 's|/ho''me/[^[:space:]"'"'"')]*|<home>|g' \
        -e 's/H12''D-8D/<host-board>/g' "$sf"
    fi
  done
}

publish_gh_repo() {
  local repo="$1"
  local card_file="$2"
  local allow_ipynb="$3"
  local include_tpu_nb="$4"
  local include_track1_src="$5"
  local allow_py="${6:-0}"
  local stage_dir="$WORK_TMP/gh_${repo}"
  rm -rf "$stage_dir"
  mkdir -p "$stage_dir"

  echo "============================================================"
  echo "[PUB-GH] Staging bespokeontology/${repo}..."
  git -c "http.https://github.com/.extraHeader=Authorization: Basic ${GH_BASIC_B64}" \
    clone --depth 1 "https://github.com/bespokeontology/${repo}.git" "$stage_dir/snap" >/dev/null 2>&1
  rm -rf "$stage_dir/snap/.git"
  cp -a "$stage_dir/snap/." "$stage_dir/"
  rm -rf "$stage_dir/snap"

  rm -f "$stage_dir/SHA256SUMS.txt" "$stage_dir/SHA512SUMS.txt" "$stage_dir/SHA512SUMS.txt.slhdsa"
  find "$stage_dir" -maxdepth 3 \( -iname '*x_launch*' -o -iname '*open_foundry*' \) -delete 2>/dev/null || true

  cp -f "$CARDS_DIR/$card_file" "$stage_dir/README.md"
  copy_stage_g1_bundle "$stage_dir" "$include_tpu_nb" "$include_track1_src"
  scrub_staged_paths "$stage_dir"

  if [ "$allow_py" -eq 0 ]; then
    local py_cnt
    py_cnt="$(find "$stage_dir" -type f -name '*.py' | wc -l | tr -d ' ')"
    if [ "$py_cnt" != "0" ]; then
      echo "[PUB-FAIL] Found $py_cnt forbidden .py files in ${repo}" >&2
      exit 1
    fi
  else
    local stageg_py_cnt
    stageg_py_cnt="$(find "$stage_dir/stage_g" -type f -name '*.py' | wc -l | tr -d ' ')"
    if [ "$stageg_py_cnt" != "0" ]; then
      echo "[PUB-FAIL] Found $stageg_py_cnt forbidden .py files in ${repo}/stage_g" >&2
      exit 1
    fi
  fi
  if [ "$allow_ipynb" -eq 0 ]; then
    local nb_cnt
    nb_cnt="$(find "$stage_dir" -type f -name '*.ipynb' | wc -l | tr -d ' ')"
    if [ "$nb_cnt" != "0" ]; then
      echo "[PUB-FAIL] Found $nb_cnt forbidden .ipynb files in bare-metal/CUDA ${repo}" >&2
      exit 1
    fi
  fi

  # Sign SHA256SUMS.txt, SHA512SUMS.txt, and 29,792 B SHA512SUMS.txt.slhdsa STRICTLY LAST
  ( ulimit -s "$ULIMIT_STACK_KB" && "$FIPS_SIGNER" --dir "$stage_dir" )
  local sig_sz
  sig_sz="$(stat -c %s "$stage_dir/SHA512SUMS.txt.slhdsa")"
  [ "$sig_sz" = "29792" ] || { echo "[PUB-FAIL] .slhdsa size $sig_sz != 29792" >&2; exit 1; }

  local cmsg="$WORK_TMP/cmsg_${repo}.txt"
  build_commit_msg "$repo" > "$cmsg"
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

  local tjson
  tjson="$(topics_json_for_repo "$repo")"
  curl -fsSL -X PUT \
    -H "Authorization: Bearer ${GITHUB_TOKEN}" \
    -H "Accept: application/vnd.github+json" \
    -H "X-GitHub-Api-Version: 2022-11-28" \
    "https://api.github.com/repos/bespokeontology/${repo}/topics" \
    -d "$tjson" >/dev/null

  local assets=(
    "$stage_dir/SHA512SUMS.txt.slhdsa"
    "$stage_dir/SHA512SUMS.txt"
    "$stage_dir/SHA256SUMS.txt"
    "$stage_dir/stage_g1_zero_gaussian_telemetry.png"
    "$stage_dir/stage_g1_sb942_provenance_plate.svg"
    "$DHF_T1_ZIP"
    "$DHF_T2_ZIP"
  )
  if GH_TOKEN="$GITHUB_TOKEN" gh release view "$RELEASE_TAG" --repo "bespokeontology/${repo}" >/dev/null 2>&1; then
    GH_TOKEN="$GITHUB_TOKEN" gh release upload "$RELEASE_TAG" "${assets[@]}" --clobber --repo "bespokeontology/${repo}" >/dev/null
    GH_TOKEN="$GITHUB_TOKEN" gh release edit "$RELEASE_TAG" --draft=false --prerelease=false \
      --title "$RELEASE_TITLE" --notes-file "$cmsg" --repo "bespokeontology/${repo}" >/dev/null
  else
    GH_TOKEN="$GITHUB_TOKEN" gh release create "$RELEASE_TAG" "${assets[@]}" \
      --target main --title "$RELEASE_TITLE" --notes-file "$cmsg" --repo "bespokeontology/${repo}" >/dev/null
  fi
  echo "[PUB-GH-OK] bespokeontology/${repo} (--orphan main, 20/20 topics, Release ${RELEASE_TAG}, 29,792 B .slhdsa)"
}

publish_hf_hub() {
  local hub="$1"
  local card_file="$2"
  local overlay_file="$3"
  local hf_dir="$WORK_TMP/hf_${hub}"
  rm -rf "$hf_dir"
  mkdir -p "$hf_dir/iso-audit-pack/receipts" "$hf_dir/iso-audit-pack/dhf"

  echo "============================================================"
  echo "[PUB-HF] Syncing kapitoshkina-ai/${hub} (hf upload Xet CAS atomic commit, 0.00 B base weight re-upload)..."

  local part_cnt
  part_cnt="$(curl -fsSL -H "Authorization: Bearer ${HF_TOKEN}" \
    "https://huggingface.co/api/models/kapitoshkina-ai/${hub}/tree/main?recursive=true" \
    | jq '[.[] | select(.path | test("\\.part"))] | length')"
  if [ "$part_cnt" != "0" ]; then
    echo "[PUB-FAIL] kapitoshkina-ai/${hub} contains $part_cnt forbidden .part* files" >&2
    exit 1
  fi

  cp -f "$CARDS_DIR/$card_file" "$hf_dir/README.md"
  cp -f "$CARDS_DIR/STAGE_G1_CITATION.cff" "$hf_dir/CITATION.cff"
  cp -f "$CARDS_DIR/STAGE_G1_NOTICE" "$hf_dir/NOTICE"
  cp -f "$ROOT/GEMINI.md" "$hf_dir/GEMINI.md"
  cp -f "$ROOT/stage_g/stage_g1_zero_gaussian_telemetry.png" "$hf_dir/stage_g1_zero_gaussian_telemetry.png"
  cp -f "$ROOT/stage_g/stage_g1_sb942_provenance_plate.svg" "$hf_dir/stage_g1_sb942_provenance_plate.svg"
  cp -f "$ROOT/stage_g/stage_g_zero_gaussian_telemetry.png" "$hf_dir/stage_g_zero_gaussian_telemetry.png"
  cp -f "$ROOT/stage_g/stage_g_sb942_provenance_plate.svg" "$hf_dir/stage_g_sb942_provenance_plate.svg"

  for rf in stage_g_gfx906_e8_rans64_receipt.json stage_g_p150a_l1_qmc_rans_receipt.json \
            stage_g_real_shard_calibration_receipt.json \
            stage_g1_e8_rans4_vs_rans3_calibration_receipt.json \
            stage_g1_8042_live_e8_rans4_health_receipt.json \
            stage_g1_8042_live_e8_rans4_health_final_receipt.json \
            stage_g_luders_ich_m15_vv40_receipt.json \
            stage_g_lean4_nanoda_receipt.json california_statutory_conformity_receipt.json \
            iso_technical_evidence_receipt.json; do
    [ -f "$ROOT/iso-audit-pack/receipts/$rf" ] && cp -f "$ROOT/iso-audit-pack/receipts/$rf" "$hf_dir/iso-audit-pack/receipts/$rf"
  done
  scrub_staged_paths "$hf_dir"
  cp -f "$ROOT/iso-audit-pack/STAGE_G_ZERO_GAUSSIAN_ISO_ENGINEERING_REPORT.md" "$hf_dir/iso-audit-pack/STAGE_G_ZERO_GAUSSIAN_ISO_ENGINEERING_REPORT.md"
  for df in "$DHF_T1_ZIP" "$DHF_T1_REPLAY" "$DHF_T1_MANIFEST" "$DHF_T2_ZIP" "$DHF_T2_REPLAY" "$DHF_T2_MANIFEST"; do
    cp -f "$df" "$hf_dir/iso-audit-pack/dhf/$(basename "$df")"
  done

  if [ -n "$overlay_file" ] && [ -f "$overlay_file" ]; then
    cp -f "$overlay_file" "$hf_dir/$(basename "$overlay_file")"
  fi

  rm -f "$hf_dir/SHA256SUMS.txt" "$hf_dir/SHA512SUMS.txt" "$hf_dir/SHA512SUMS.txt.slhdsa"
  ( ulimit -s "$ULIMIT_STACK_KB" && "$FIPS_SIGNER" --dir "$hf_dir" )
  local sig_sz
  sig_sz="$(stat -c %s "$hf_dir/SHA512SUMS.txt.slhdsa")"
  [ "$sig_sz" = "29792" ] || { echo "[PUB-FAIL] HF .slhdsa size $sig_sz != 29792" >&2; exit 1; }

  local cmsg_sub="${RELEASE_TAG}: Stage G.1 Live E8-RANS4 Cutover & Facility-First Cards (kapitoshkina-ai/${hub})"
  local cmsg_desc
  cmsg_desc="$(build_commit_msg "kapitoshkina-ai/${hub}" | tail -n +3)"
  HF_TOKEN="$HF_TOKEN" hf upload "kapitoshkina-ai/${hub}" "$hf_dir" . \
    --repo-type model \
    --commit-message "$cmsg_sub" \
    --commit-description "$cmsg_desc"
  echo "[PUB-HF-OK] kapitoshkina-ai/${hub} (0.00 B base weight upload, 29,792 B .slhdsa)"
}

echo "=== PUBLISHING 8/8 GITHUB REPOS (--orphan main, 20/20 topics, Release ${RELEASE_TAG}) ==="
publish_gh_repo "dsv41-flash-1214-wht128-hlut4"     "STAGE_G1_GH_DSV41_TRACK1_README.md"   0 0 1 0
publish_gh_repo "dsv41-flash-1214-tpu"              "STAGE_G1_GH_DSV41_TRACK2_README.md"   1 1 0 1
publish_gh_repo "dsv41-flash-1214-cuda-spark"       "STAGE_G1_GH_DSV41_TRACK3_README.md"   0 0 0 0
publish_gh_repo "embeddinggemma-biomed-mi50-p150a"  "STAGE_G1_GH_BIOMED_TRACK1_README.md"  0 0 0 0
publish_gh_repo "embeddinggemma-biomed-tpu"         "STAGE_G1_GH_BIOMED_TRACK2_README.md"  1 1 0 1
publish_gh_repo "embeddinggemma-biomed-cuda-spark"  "STAGE_G1_GH_BIOMED_TRACK3_README.md"  0 0 0 0
publish_gh_repo "cellgemma-e4b-mi50-p150a"          "STAGE_G1_GH_CELLGEMMA_MI50_README.md" 0 0 0 0
publish_gh_repo "as-uveitis-kolmogorov-concordance" "STAGE_G1_GH_AS_UVEITIS_README.md"     1 0 0 0

echo "=== PUBLISHING 5/5 HUGGING FACE HUBS (100% Xet CAS Dedup, 0.00 B Base Weight Re-Upload) ==="
publish_hf_hub "DeepSeek-V4.1-Flash-1214-RAREBAL-HLUT4"          "STAGE_G1_HF_DSV41_RAREBAL_CARD.md"          "$OVERLAY_DSV"
publish_hf_hub "DeepSeek-V4.1-Flash-1214-Applied-Ontology-HLUT4" "STAGE_G1_HF_DSV41_APPLIED_ONTOLOGY_CARD.md" "$OVERLAY_DSV"
publish_hf_hub "DeepSeek-V4.1-Flash-1214-WHT128-HLUT4"           "STAGE_G1_HF_DSV41_WHT128_CARD.md"           "$OVERLAY_DSV"
publish_hf_hub "EmbeddingGemma-Biomed-WHT128-HLUT4"              "STAGE_G1_HF_BIOMED_CARD.md"                 "$OVERLAY_BIO"
publish_hf_hub "CellGemma-E4B-WHT128-HLUT4"                      "STAGE_G1_HF_CELLGEMMA_CARD.md"              ""

echo "=== ALL 13/13 STAGE G.1 GITHUB & HUGGING FACE ENDPOINTS PUBLISHED CLEANLY ==="
