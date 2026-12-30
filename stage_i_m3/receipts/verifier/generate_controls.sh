#!/usr/bin/env bash
# Deterministic tampered-control receipt generator for CA-21C-STAGE-I-M3-P150A-ETH-WATCHDOG.
# Zero Python. Emits exactly 12 fail-closed negative controls under controls/.
set -euo pipefail
cd "$(dirname "$0")/../../.."
SRC="stage_i_m3/receipts/stage_i_m3_p150a_eth_watchdog_receipt.json"
OUT="stage_i_m3/receipts/verifier/controls"
mkdir -p "$OUT"

emit() {
  # $1 = output file name, $2 = sed expression applied to the pristine receipt
  sed "$2" "$SRC" > "$OUT/$1"
}

# 01: wrong receipt_id
emit 01_wrong_receipt_id.json \
  's/"receipt_id": "stage_i_m3_p150a_eth_360core_watchdog_v2_1_0_m3"/"receipt_id": "stage_i_m3_wrong_receipt_id_v9_9_9"/'
# 02: wrong release_tag
emit 02_wrong_release_tag.json \
  's/"release_tag": "v2.1.0-stage-i-m3-p150a-eth-360core-watchdog"/"release_tag": "v0.0.0-wrong-release-tag"/'
# 03: numeric key mutated (watchdog timeout 2000 -> 1999 ms)
emit 03_numeric_mutated.json \
  's/"watchdog_timeout_ms": 2000/"watchdog_timeout_ms": 1999/'
# 04: boolean flipped to false
emit 04_boolean_flipped_false.json \
  's/"bar_zero_fault_detected_cleanly": true/"bar_zero_fault_detected_cleanly": false/'
# 05: threshold key below bound (Clopper-Pearson LCB 0.920153 -> 0.910000 < floor)
emit 05_threshold_below_bound.json \
  's/"clopper_pearson_95_lcb": 0.920153/"clopper_pearson_95_lcb": 0.910000/'
# 06: extra unexpected key
sed '/^  "all_pass": true$/i\  "unexpected_extra_key": 1,' "$SRC" \
  > "$OUT/06_extra_unexpected_key.json"
# 07: missing required key
sed '/^  "blind_referee_leak_bits": 0,$/d' "$SRC" \
  > "$OUT/07_missing_key.json"
# 08: nested object value instead of flat scalar
emit 08_nested_object_value.json \
  's/"p150a_cards_active": 3,/"p150a_cards_active": {"nested": 3},/'
# 09: truncated / malformed JSON (final closing brace removed)
sed '$d' "$SRC" > "$OUT/09_truncated_malformed_json.json"
# 10: duplicate object key
sed '/^  "blind_referee_leak_bits": 0,$/p' "$SRC" \
  > "$OUT/10_duplicate_key.json"
# 11: non-finite number (1e999 parses to infinity and is rejected)
emit 11_non_finite_number.json \
  's/"per_core_l1_free_margin_bytes": 87792/"per_core_l1_free_margin_bytes": 1e999/'
# 12: all_pass=false
emit 12_all_pass_false.json \
  's/"all_pass": true/"all_pass": false/'
