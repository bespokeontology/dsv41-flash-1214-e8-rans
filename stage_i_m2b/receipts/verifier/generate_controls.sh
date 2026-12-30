#!/usr/bin/env bash
# Deterministic tampered-control receipt generator for CA-21S-A1-STAGE-I-M2B-D8-ARENA.
# Zero Python. Emits exactly 12 fail-closed negative controls under controls/.
set -euo pipefail
cd "$(dirname "$0")/../../.."
SRC="stage_i_m2b/receipts/stage_i_m2b_ca21s_ca21a1_receipt.json"
OUT="stage_i_m2b/receipts/verifier/controls"
mkdir -p "$OUT"

emit() {
  # $1 = output file name, $2 = sed expression applied to the pristine receipt
  sed "$2" "$SRC" > "$OUT/$1"
}

# 01: wrong receipt_id
emit 01_wrong_receipt_id.json \
  's/"receipt_id": "stage_i_m2b_ca21s_d8_coset_ca21a1_b4_arena_v2_1_0"/"receipt_id": "stage_i_m2b_wrong_receipt_id_v9_9_9"/'
# 02: wrong release_tag
emit 02_wrong_release_tag.json \
  's/"release_tag": "v2.1.0-stage-i-m2b-ca21s-d8-coset-ca21a1-b4"/"release_tag": "v0.0.0-wrong-release-tag"/'
# 03: numeric key mutated (w1/w3 steps per lane 20 -> 21)
emit 03_numeric_mutated.json \
  's/"ca21s_w1_w3_steps_per_lane": 20/"ca21s_w1_w3_steps_per_lane": 21/'
# 04: boolean flipped to false
emit 04_boolean_flipped_false.json \
  's/"ca21s_mhc_pre_moe_fused_pass": true/"ca21s_mhc_pre_moe_fused_pass": false/'
# 05: threshold key below bound (gfx906 zero-scratch kernels 224 -> 223)
emit 05_threshold_below_bound.json \
  's/"gfx906_zero_scratch_kernels_min": 224/"gfx906_zero_scratch_kernels_min": 223/'
# 06: extra unexpected key
sed '/^  "all_pass": true$/i\  "unexpected_extra_key": 1,' "$SRC" \
  > "$OUT/06_extra_unexpected_key.json"
# 07: missing required key
sed '/^  "blind_referee_leak_bits": 0,$/d' "$SRC" \
  > "$OUT/07_missing_key.json"
# 08: nested object value instead of flat scalar
emit 08_nested_object_value.json \
  's/"ca21a1_b_max_slots": 8,/"ca21a1_b_max_slots": {"nested": 8},/'
# 09: truncated / malformed JSON (final closing brace removed)
sed '$d' "$SRC" > "$OUT/09_truncated_malformed_json.json"
# 10: duplicate object key
sed '/^  "blind_referee_leak_bits": 0,$/p' "$SRC" \
  > "$OUT/10_duplicate_key.json"
# 11: non-finite number (1e999 parses to infinity and is rejected)
emit 11_non_finite_number.json \
  's/"fda_bla125433_sec_1_1_1_4_margin": 0.000480/"fda_bla125433_sec_1_1_1_4_margin": 1e999/'
# 12: all_pass=false
emit 12_all_pass_false.json \
  's/"all_pass": true/"all_pass": false/'
