# Deterministic tampered-control receipt generator for CA-21E-STAGE-I-M5-1TO1-GITHUB-FLEET.
# Zero Python. Emits exactly 12 fail-closed negative controls under controls/.
# Run with: bash stage_i_m5/receipts/cards_github_fleet/generate_controls.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
SRC="iso-audit-pack/receipts/stage_i_m5_wave13_1to1_github_fleet_receipt.json"
OUT="stage_i_m5/receipts/cards_github_fleet/controls"
mkdir -p "$OUT"

emit() {
  # $1 = output file name, $2 = sed expression applied to the pristine receipt
  sed "$2" "$SRC" > "$OUT/$1"
}

# 01: wrong receipt_id
emit 01_wrong_receipt_id.json \
  's/"receipt_id": "stage_i_m5_wave13_1to1_github_fleet_v2_1_0"/"receipt_id": "stage_i_m5_wrong_receipt_id_v9_9_9"/'
# 02: wrong release_tag
emit 02_wrong_release_tag.json \
  's/"release_tag": "v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl"/"release_tag": "v0.0.0-wrong-release-tag"/'
# 03: wrong DeepSeek 1:1 repo count (6 -> 5)
emit 03_wrong_deepseek_count.json \
  's/"deepseek_1to1_github_repos": 6/"deepseek_1to1_github_repos": 5/'
# 04: wrong clinical E8-RANS repo count (6 -> 5)
emit 04_wrong_clinical_count.json \
  's/"clinical_e8_rans_github_repos": 6/"clinical_e8_rans_github_repos": 5/'
# 05: wrong anchor repo count (2 -> 1)
emit 05_wrong_anchor_count.json \
  's/"anchor_github_repos_synced": 2/"anchor_github_repos_synced": 1/'
# 06: wrong total active repo count (14 -> 13)
emit 06_wrong_total_active.json \
  's/"total_active_github_repos": 14/"total_active_github_repos": 13/'
# 07: wrong legacy Wave 11 repointed slug count (5 -> 4)
emit 07_wrong_legacy_repoints.json \
  's/"legacy_wave11_slugs_repointed": 5/"legacy_wave11_slugs_repointed": 4/'
# 08: wrong topics per GitHub repo (20 -> 19)
emit 08_wrong_topics.json \
  's/"topics_per_github_repo": 20/"topics_per_github_repo": 19/'
# 09: wrong README minimum byte gate (48000 -> 47999)
emit 09_wrong_readme_gate.json \
  's/"readme_min_bytes_gate": 48000/"readme_min_bytes_gate": 47999/'
# 10: wrong Warp32x2 SMEM bytes (4608 -> 4607)
emit 10_wrong_smem_bytes.json \
  's/"cuda_warp32x2_smem_bytes": 4608/"cuda_warp32x2_smem_bytes": 4607/'
# 11: short mutation kill count (48 -> 47, one escaped mutant)
emit 11_wrong_mutants_killed.json \
  's/"mutants_killed": 48/"mutants_killed": 47/'
# 12: all_pass=false
emit 12_all_pass_false.json \
  's/"all_pass": true/"all_pass": false/'
