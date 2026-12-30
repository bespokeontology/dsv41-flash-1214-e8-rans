# Deterministic tampered-control receipt generator for CA-22-STAGE-J-KDL-KOKSMA-SPECULATION.
# Zero Python. Emits exactly 12 fail-closed negative controls under ca22_controls/.
# Run with: bash stage_j/receipts/ca22_generate_controls.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
SRC="stage_j/receipts/ca22_synthetic_receipt.json"
OUT="stage_j/receipts/ca22_controls"
mkdir -p "$OUT"

emit() {
  # $1 = output file name, $2 = sed expression applied to the pristine receipt
  sed "$2" "$SRC" > "$OUT/$1"
}

# 01: wrong receipt_id
emit 01_wrong_receipt_id.json \
  's/"receipt_id": "stage_j_kdk_kdl_speed_ca22_v2_2_0"/"receipt_id": "stage_j_wrong_receipt_id_v9_9_9"/'
# 02: wrong branch
emit 02_wrong_branch.json \
  's/"branch": "stage-j-kdk-kdl-speed"/"branch": "wrong-branch"/'
# 03: wrong base_tag
emit 03_wrong_base_tag.json \
  's/"base_tag": "v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl"/"base_tag": "v0.0.0-wrong-base-tag"/'
# 04: drafter GPU VRAM not zero (0 -> 1 B)
emit 04_wrong_drafter_vram.json \
  's/"kdl_drafter_gpu_vram_bytes": 0/"kdl_drafter_gpu_vram_bytes": 1/'
# 05: taint execution leak (0 -> 1)
emit 05_wrong_taint_leaks.json \
  's/"kdl_drafter_taint_exec_leaks": 0/"kdl_drafter_taint_exec_leaks": 1/'
# 06: wrong Koksma NX net t (1 -> 2)
emit 06_wrong_koksma_nx_t.json \
  's/"kdl_drafter_koksma_nx_t": 1/"kdl_drafter_koksma_nx_t": 2/'
# 07: lookup latency over budget (15.0 -> 15.5 us)
emit 07_wrong_lookup_us_max.json \
  's/"kdl_drafter_lookup_us_max": 15.0/"kdl_drafter_lookup_us_max": 15.5/'
# 08: escaped mutant (killed 40 -> 39)
emit 08_wrong_mutants_killed.json \
  's/"kdl_drafter_mutants_killed": 40/"kdl_drafter_mutants_killed": 39/'
# 09: Clopper-Pearson LCB tampered (0.927842 -> 0.500000)
emit 09_wrong_clopper_pearson.json \
  's/"kdl_drafter_clopper_pearson_lcb95": 0.927842/"kdl_drafter_clopper_pearson_lcb95": 0.500000/'
# 10: non-zero FP8 permutation ULP (0 -> 1)
emit 10_wrong_fp8_perm_ulp.json \
  's/"fp8_e4m3_perm_ulp_max": 0/"fp8_e4m3_perm_ulp_max": 1/'
# 11: encoder wave chunk tiling tampered (2048 -> 4096)
emit 11_wrong_wave_chunk_tokens.json \
  's/"encoder_wave_chunk_tokens": 2048/"encoder_wave_chunk_tokens": 4096/'
# 12: all_pass=false
emit 12_all_pass_false.json \
  's/"all_pass": true/"all_pass": false/'
