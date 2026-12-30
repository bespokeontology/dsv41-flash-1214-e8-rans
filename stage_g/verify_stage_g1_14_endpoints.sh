#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# bespoke ontology (the kitchen) — Stage G.1 (v1.5.1) 14/14 Live HTTP/2 200 Post-Publish Verifier
set -euo pipefail
set +x

RELEASE_TAG="v1.5.1-wave11-e8-rans4-facility-overhaul"
GITHUB_TOKEN="${GITHUB_TOKEN:-$(gh auth token 2>/dev/null || true)}"
HF_TOKEN="${HF_TOKEN:-}"
if [ -z "$HF_TOKEN" ]; then
  if [ -f "$HOME/.cache/huggingface/token" ]; then
    HF_TOKEN="$(tr -d '[:space:]' < "$HOME/.cache/huggingface/token")"
  elif [ -f "$HOME/Desktop/huggingface_token.txt" ]; then
    HF_TOKEN="$(tr -d '[:space:]' < "$HOME/Desktop/huggingface_token.txt")"
  fi
fi

GH_REPOS=(
  "dsv41-flash-1214-wht128-hlut4"
  "dsv41-flash-1214-tpu"
  "dsv41-flash-1214-cuda-spark"
  "embeddinggemma-biomed-mi50-p150a"
  "embeddinggemma-biomed-tpu"
  "embeddinggemma-biomed-cuda-spark"
  "cellgemma-e4b-mi50-p150a"
  "as-uveitis-kolmogorov-concordance"
)
HF_HUBS=(
  "DeepSeek-V4.1-Flash-1214-RAREBAL-HLUT4"
  "DeepSeek-V4.1-Flash-1214-Applied-Ontology-HLUT4"
  "DeepSeek-V4.1-Flash-1214-WHT128-HLUT4"
  "EmbeddingGemma-Biomed-WHT128-HLUT4"
  "CellGemma-E4B-WHT128-HLUT4"
)

PASS=0
TOTAL=14

echo "=== Verifying 8/8 GitHub Repos & Releases (${RELEASE_TAG}) ==="
for repo in "${GH_REPOS[@]}"; do
  code=$(curl -sS -o /dev/null -w '%{http_code}' "https://github.com/bespokeontology/${repo}")
  rel_code=$(curl -sS -o /dev/null -w '%{http_code}' "https://github.com/bespokeontology/${repo}/releases/tag/${RELEASE_TAG}")
  topics=$(curl -fsSL -H "Authorization: Bearer ${GITHUB_TOKEN}" -H "Accept: application/vnd.github+json" \
    "https://api.github.com/repos/bespokeontology/${repo}/topics" | jq '.names | length')
  parents=$(curl -fsSL -H "Authorization: Bearer ${GITHUB_TOKEN}" -H "Accept: application/vnd.github+json" \
    "https://api.github.com/repos/bespokeontology/${repo}/commits/main" | jq '.parents | length')
  sig_sz=$(curl -fsSL "https://raw.githubusercontent.com/bespokeontology/${repo}/main/SHA512SUMS.txt.slhdsa" | wc -c | tr -d ' ')
  echo "  [GH] bespokeontology/${repo}: repo=${code} release=${rel_code} topics=${topics}/20 parents=${parents} slhdsa=${sig_sz}B"
  test "$code" -eq 200
  test "$rel_code" -eq 200
  test "$topics" -eq 20
  test "$parents" -eq 0
  test "$sig_sz" -eq 29792
  PASS=$((PASS + 1))
done

echo "=== Verifying 5/5 Hugging Face Hubs (--no-dual-tag, 0 .part*, 29,792 B .slhdsa) ==="
for hub in "${HF_HUBS[@]}"; do
  code=$(curl -sS -o /dev/null -w '%{http_code}' "https://huggingface.co/kapitoshkina-ai/${hub}")
  sig_sz=$(curl -fsSL "https://huggingface.co/kapitoshkina-ai/${hub}/resolve/main/SHA512SUMS.txt.slhdsa" | wc -c | tr -d ' ')
  part_cnt=$(curl -fsSL -H "Authorization: Bearer ${HF_TOKEN}" \
    "https://huggingface.co/api/models/kapitoshkina-ai/${hub}/tree/main?recursive=true" \
    | jq '[.[] | select(.path | test("\\.part"))] | length')
  readme=$(curl -fsSL "https://huggingface.co/kapitoshkina-ai/${hub}/raw/main/README.md")
  rm_len=${#readme}
  has_rel=$(printf '%s' "$readme" | grep -c 'v1.5.1-wave11-e8-rans4-facility-overhaul' || true)
  echo "  [HF] kapitoshkina-ai/${hub}: http=${code} readme=${rm_len}B v1.5.1_refs=${has_rel} part_files=${part_cnt} slhdsa=${sig_sz}B"
  test "$code" -eq 200
  test "$sig_sz" -eq 29792
  test "$part_cnt" -eq 0
  test "$rm_len" -ge 34816
  test "$has_rel" -ge 1
  PASS=$((PASS + 1))
done

echo "=== Verifying 1/1 bespokeontology.com Open Foundry Collection ==="
of_code=$(curl -sS -o /dev/null -w '%{http_code}' "https://bespokeontology.com/collections/applied-ontology-open-research")
echo "  [OF] bespokeontology.com/collections/applied-ontology-open-research: http=${of_code}"
test "$of_code" -eq 200
PASS=$((PASS + 1))

LIVE_DAEMONS=$(ps -eo pid,args | awk '$2 ~ /\/bin\/(dsv41_fe|p150_dsv41_worker)$/ {c++} END{print c+0}')
TT_OPEN_FDS=$(lsof /dev/tenstorrent/* 2>/dev/null | tail -n +2 | wc -l || true)
AER_NF=$(cat /sys/bus/pci/devices/*/aer_dev_nonfatal 2>/dev/null | awk '{s+=$NF} END{print s+0}')
AER_F=$(cat /sys/bus/pci/devices/*/aer_dev_fatal 2>/dev/null | awk '{s+=$NF} END{print s+0}')
SHM_TOK=$(find /dev/shm -maxdepth 2 \( -iname '*hf*tok*' -o -iname '*huggingface*tok*' \) 2>/dev/null | wc -l | tr -d ' ')
echo "=== HARDWARE & SECRET HYGIENE ==="
echo "  LIVE_DAEMONS=${LIVE_DAEMONS} TT_OPEN_FDS=${TT_OPEN_FDS} AER_NONFATAL=${AER_NF} AER_FATAL=${AER_F} DEV_SHM_HF_TOK_COUNT=${SHM_TOK}"
test "$LIVE_DAEMONS" -eq 0
test "$TT_OPEN_FDS" -eq 0
test "$AER_NF" -eq 0
test "$AER_F" -eq 0
test "$SHM_TOK" -eq 0

echo "=== STAGE G.1 LIVE FLEET VERIFICATION: ${PASS}/${TOTAL} HTTP/2 200 PASS ==="
