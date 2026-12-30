#!/usr/bin/env bash
# Deterministic tampered-control receipt generator for CA-21B-STAGE-I-M2-ENGRAM-SDMA.
# Zero Python. Emits exactly 12 fail-closed negative controls under controls/.
set -euo pipefail
cd "$(dirname "$0")/../../.."
SRC="stage_i_m2/receipts/stage_i_m2_engram_sdma_receipt.json"
OUT="stage_i_m2/receipts/verifier/controls"
mkdir -p "$OUT"

emit() {
  # $1 = output file name, $2 = sed expression applied to the pristine receipt
  sed "$2" "$SRC" > "$OUT/$1"
}

# 01: wrong receipt_id
emit 01_wrong_receipt_id.json \
  's/"receipt_id": "stage_i_m2_engram_e8_hifi8_5gpu_sdma_v2_1_0_m2"/"receipt_id": "stage_i_m2_wrong_receipt_id_v9_9_9"/'
# 02: wrong release_tag
emit 02_wrong_release_tag.json \
  's/"release_tag": "v2.1.0-stage-i-m2-engram-e8-hifi8-5gpu-sdma"/"release_tag": "v0.0.0-wrong-release-tag"/'
# 03: numeric key mutated (row stride 280 -> 281)
emit 03_numeric_mutated.json \
  's/"engram_tier1_row_stride_bytes": 280/"engram_tier1_row_stride_bytes": 281/'
# 04: boolean flipped to false
emit 04_boolean_flipped_false.json \
  's/"iso5725_s_r_floor_pass": true/"iso5725_s_r_floor_pass": false/'
# 05: threshold key below bound (cold_prefill 984.047665 -> 919.999999 < 920.0)
emit 05_threshold_below_bound.json \
  's/"cold_prefill_5gpu_tok_per_s": 984.047665/"cold_prefill_5gpu_tok_per_s": 919.999999/'
# 06: extra unexpected key
sed '/^  "all_pass": true$/i\  "unexpected_extra_key": 1,' "$SRC" \
  > "$OUT/06_extra_unexpected_key.json"
# 07: missing required key
sed '/^  "blind_referee_leak_bits": 0,$/d' "$SRC" \
  > "$OUT/07_missing_key.json"
# 08: nested object value instead of flat scalar
emit 08_nested_object_value.json \
  's/"cold_sdma_active_gpus": 5,/"cold_sdma_active_gpus": {"nested": 5},/'
# 09: truncated / malformed JSON (final closing brace removed)
sed '$d' "$SRC" > "$OUT/09_truncated_malformed_json.json"
# 10: duplicate object key
sed '/^  "blind_referee_leak_bits": 0,$/p' "$SRC" \
  > "$OUT/10_duplicate_key.json"
# 11: non-finite number (1e999 parses to infinity and is rejected)
emit 11_non_finite_number.json \
  's/"cold_prefill_5gpu_tok_per_s": 984.047665/"cold_prefill_5gpu_tok_per_s": 1e999/'
# 12: all_pass=false
emit 12_all_pass_false.json \
  's/"all_pass": true/"all_pass": false/'
