#!/usr/bin/env bash
# Negative-control and CLI fail-closed runner for the Stage I-M2/M2B/M3
# statutory receipt gates. Zero Python. Defaults to the tracked production
# binary; set VERIFIER_BIN to test an alternate build (for example an
# O3 or ASan/UBSan build under /dev/shm). Set RUN_SUFFIX to keep separate
# matrix/log files per build.
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
cd "$REPO"
STAGE="$(basename "$(cd "$HERE/../.." && pwd)")"

case "$STAGE" in
  stage_i_m2)
    FLAG="--stage-i-m2-receipt"
    GATE_TAG="CA-STAGE-I-M2-GATE"
    FAIL_TAG="CA-STAGE-I-M2-FAIL"
    REAL="stage_i_m2/receipts/stage_i_m2_engram_sdma_receipt.json"
    ;;
  stage_i_m2b)
    FLAG="--stage-i-m2b-receipt"
    GATE_TAG="CA-STAGE-I-M2B-GATE"
    FAIL_TAG="CA-STAGE-I-M2B-FAIL"
    REAL="stage_i_m2b/receipts/stage_i_m2b_ca21s_ca21a1_receipt.json"
    ;;
  stage_i_m3)
    FLAG="--stage-i-m3-receipt"
    GATE_TAG="CA-STAGE-I-M3-GATE"
    FAIL_TAG="CA-STAGE-I-M3-FAIL"
    REAL="stage_i_m3/receipts/stage_i_m3_p150a_eth_watchdog_receipt.json"
    ;;
  *)
    echo "unsupported stage: $STAGE" >&2
    exit 2
    ;;
esac

expected_check() {
  case "$STAGE:$1" in
    stage_i_m2:01_wrong_receipt_id) echo "receipt_id_eq_stage_i_m2_engram_e8_hifi8_5gpu_sdma_v2_1_0_m2" ;;
    stage_i_m2:02_wrong_release_tag) echo "release_tag_eq_v2_1_0_stage_i_m2_engram_e8_hifi8_5gpu_sdma" ;;
    stage_i_m2:03_numeric_mutated) echo "engram_tier1_row_stride_bytes_eq_280" ;;
    stage_i_m2:04_boolean_flipped_false) echo "iso5725_s_r_floor_pass_eq_true" ;;
    stage_i_m2:05_threshold_below_bound) echo "cold_prefill_5gpu_tok_per_s_ge_920_0" ;;
    stage_i_m2:06_extra_unexpected_key) echo "no_unexpected_keys" ;;
    stage_i_m2:07_missing_key) echo "required_keys_present" ;;
    stage_i_m2:08_nested_object_value) echo "all_values_flat_scalars" ;;
    stage_i_m2:09_truncated_malformed_json) echo "receipt_valid_json" ;;
    stage_i_m2:10_duplicate_key) echo "receipt_valid_json" ;;
    stage_i_m2:11_non_finite_number) echo "receipt_valid_json" ;;
    stage_i_m2:12_all_pass_false) echo "all_pass_eq_true" ;;
    stage_i_m2b:01_wrong_receipt_id) echo "receipt_id_eq_stage_i_m2b_ca21s_d8_coset_ca21a1_b4_arena_v2_1_0" ;;
    stage_i_m2b:02_wrong_release_tag) echo "release_tag_eq_v2_1_0_stage_i_m2b_ca21s_d8_coset_ca21a1_b4" ;;
    stage_i_m2b:03_numeric_mutated) echo "ca21s_w1_w3_steps_per_lane_eq_20" ;;
    stage_i_m2b:04_boolean_flipped_false) echo "ca21s_mhc_pre_moe_fused_pass_eq_true" ;;
    stage_i_m2b:05_threshold_below_bound) echo "gfx906_zero_scratch_kernels_min_ge_224" ;;
    stage_i_m2b:06_extra_unexpected_key) echo "no_unexpected_keys" ;;
    stage_i_m2b:07_missing_key) echo "required_keys_present" ;;
    stage_i_m2b:08_nested_object_value) echo "all_values_flat_scalars" ;;
    stage_i_m2b:09_truncated_malformed_json) echo "receipt_valid_json" ;;
    stage_i_m2b:10_duplicate_key) echo "receipt_valid_json" ;;
    stage_i_m2b:11_non_finite_number) echo "receipt_valid_json" ;;
    stage_i_m2b:12_all_pass_false) echo "all_pass_eq_true" ;;
    stage_i_m3:01_wrong_receipt_id) echo "receipt_id_eq_stage_i_m3_p150a_eth_360core_watchdog_v2_1_0_m3" ;;
    stage_i_m3:02_wrong_release_tag) echo "release_tag_eq_v2_1_0_stage_i_m3_p150a_eth_360core_watchdog" ;;
    stage_i_m3:03_numeric_mutated) echo "watchdog_timeout_ms_eq_2000" ;;
    stage_i_m3:04_boolean_flipped_false) echo "bar_zero_fault_detected_cleanly_eq_true" ;;
    stage_i_m3:05_threshold_below_bound) echo "clopper_pearson_95_lcb_valid" ;;
    stage_i_m3:06_extra_unexpected_key) echo "no_unexpected_keys" ;;
    stage_i_m3:07_missing_key) echo "required_keys_present" ;;
    stage_i_m3:08_nested_object_value) echo "all_values_flat_scalars" ;;
    stage_i_m3:09_truncated_malformed_json) echo "receipt_valid_json" ;;
    stage_i_m3:10_duplicate_key) echo "receipt_valid_json" ;;
    stage_i_m3:11_non_finite_number) echo "receipt_valid_json" ;;
    stage_i_m3:12_all_pass_false) echo "all_pass_eq_true" ;;
    *) echo "unknown_control" ;;
  esac
}

BIN="${VERIFIER_BIN:-bin/california_statutory_verifier}"
SUFFIX="${RUN_SUFFIX:-}"
DOC="iso-audit-pack/CALIFORNIA_STATUTORY_CONFORMITY.md"
ISO="iso-audit-pack/receipts/iso_technical_evidence_receipt.json"
CONTROLS="$STAGE/receipts/verifier/controls"
MATRIX="$HERE/controls_matrix${SUFFIX}.tsv"
LOG="$HERE/controls_run${SUFFIX}.log"
TMP="$(mktemp -d /dev/shm/ca_controls_XXXXXX)"
trap 'rm -rf "$TMP"' EXIT

: > "$MATRIX"
: > "$LOG"
printf 'control\tflag\texit\tgate_status\texpected_check\tobserved_expected_check\tstderr_bytes\tjson_overall_pass\tresult\n' >> "$MATRIX"

pass=0
total=0
for control in "$CONTROLS"/*.json; do
  name="$(basename "$control" .json)"
  expected="$(expected_check "$name")"
  total=$((total + 1))
  out="$TMP/$name.stdout.txt"
  err="$TMP/$name.stderr.txt"
  js="$TMP/$name.json"
  printf 'CMD: %s --doc %s --iso-receipt %s %s %s --json %s\n' "$BIN" "$DOC" "$ISO" "$FLAG" "$control" "$js" >> "$LOG"
  "$BIN" --doc "$DOC" --iso-receipt "$ISO" "$FLAG" "$control" --json "$js" > "$out" 2> "$err"
  rc=$?
  gate_line="$(grep -F "[$GATE_TAG]" "$out" | tail -1)"
  gate_status="none"
  case "$gate_line" in
    *"status=FAIL"*) gate_status="FAIL" ;;
    *"status=PASS"*) gate_status="PASS" ;;
  esac
  exp_ok="no"
  if grep -F "[$FAIL_TAG] $expected:" "$err" > /dev/null; then
    exp_ok="yes"
  fi
  err_bytes="$(wc -c < "$err")"
  json_overall="none"
  if grep -F '"overall_pass": false' "$js" > /dev/null 2>&1; then
    json_overall="false"
  elif grep -F '"overall_pass": true' "$js" > /dev/null 2>&1; then
    json_overall="true"
  fi
  result="FAIL"
  if [ "$rc" -eq 1 ] && [ "$gate_status" = "FAIL" ] && [ "$exp_ok" = "yes" ] && [ "$json_overall" = "false" ]; then
    result="PASS"
    pass=$((pass + 1))
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$FLAG" "$rc" "$gate_status" "$expected" "$exp_ok" "$err_bytes" "$json_overall" "$result" >> "$MATRIX"
  printf 'RESULT control=%s exit=%s gate=%s expected=%s observed=%s stderr_bytes=%s json_overall=%s result=%s\n' "$name" "$rc" "$gate_status" "$expected" "$exp_ok" "$err_bytes" "$json_overall" "$result" >> "$LOG"
  printf '  gate: %s\n' "$gate_line" >> "$LOG"
  sed 's/^/  stderr: /' "$err" >> "$LOG"
done

# Valid real receipt must PASS with exit 0 and overall_pass=true.
printf 'CMD: %s --doc %s --iso-receipt %s %s %s --json %s\n' "$BIN" "$DOC" "$ISO" "$FLAG" "$REAL" "$TMP/real.json" >> "$LOG"
"$BIN" --doc "$DOC" --iso-receipt "$ISO" "$FLAG" "$REAL" --json "$TMP/real.json" > "$TMP/real.stdout.txt" 2> "$TMP/real.stderr.txt"
real_rc=$?
real_gate="$(grep -F "[$GATE_TAG]" "$TMP/real.stdout.txt" | tail -1)"
real_ok="no"
if [ "$real_rc" -eq 0 ] && grep -F '"overall_pass": true' "$TMP/real.json" > /dev/null 2>&1 && grep -F '"stage_i_' "$TMP/real.json" > /dev/null 2>&1; then
  case "$real_gate" in
    *"status=PASS"*) real_ok="yes" ;;
  esac
fi
printf 'RESULT valid_real_receipt exit=%s gate=%s result=%s\n' "$real_rc" "$real_gate" "$real_ok" >> "$LOG"
printf '  real_gate: %s\n' "$real_gate" >> "$LOG"
sed 's/^/  real_stderr: /' "$TMP/real.stderr.txt" >> "$LOG"

# Missing path argument must exit 2 with a CA-STATUTORY-FAIL diagnostic.
"$BIN" --doc "$DOC" "$FLAG" > "$TMP/missing.stdout.txt" 2> "$TMP/missing.stderr.txt"
missing_rc=$?
missing_ok="no"
if [ "$missing_rc" -eq 2 ] && grep -F "[CA-STATUTORY-FAIL] $FLAG requires a receipt path argument" "$TMP/missing.stderr.txt" > /dev/null; then
  missing_ok="yes"
fi
printf 'RESULT missing_path_arg exit=%s result=%s\n' "$missing_rc" "$missing_ok" >> "$LOG"
sed 's/^/  missing_stderr: /' "$TMP/missing.stderr.txt" >> "$LOG"

# Nonexistent receipt path must fail closed with exit 1 and a receipt_readable failure.
printf 'CMD: %s --doc %s --iso-receipt %s %s %s --json %s\n' "$BIN" "$DOC" "$ISO" "$FLAG" "$TMP/does_not_exist_receipt.json" "$TMP/nonexist.json" >> "$LOG"
"$BIN" --doc "$DOC" --iso-receipt "$ISO" "$FLAG" "$TMP/does_not_exist_receipt.json" --json "$TMP/nonexist.json" > "$TMP/nonexist.stdout.txt" 2> "$TMP/nonexist.stderr.txt"
nonexist_rc=$?
nonexist_gate="$(grep -F "[$GATE_TAG]" "$TMP/nonexist.stdout.txt" | tail -1)"
nonexist_ok="no"
if [ "$nonexist_rc" -eq 1 ] && grep -F "[$FAIL_TAG] receipt_readable:" "$TMP/nonexist.stderr.txt" > /dev/null && grep -F '"overall_pass": false' "$TMP/nonexist.json" > /dev/null 2>&1; then
  nonexist_ok="yes"
fi
printf 'RESULT nonexistent_path exit=%s gate=%s result=%s\n' "$nonexist_rc" "$nonexist_gate" "$nonexist_ok" >> "$LOG"
sed 's/^/  nonexist_stderr: /' "$TMP/nonexist.stderr.txt" >> "$LOG"

printf 'SUMMARY stage=%s bin=%s controls=%d/%d valid_real_receipt=%s missing_path_arg_exit2=%s nonexistent_path_exit1=%s\n' "$STAGE" "$BIN" "$pass" "$total" "$real_ok" "$missing_ok" "$nonexist_ok" | tee -a "$LOG"
if [ "$pass" -ne "$total" ]; then
  exit 1
fi
case "$real_ok" in yes) ;; *) exit 1 ;; esac
case "$missing_ok" in yes) ;; *) exit 1 ;; esac
case "$nonexist_ok" in yes) ;; *) exit 1 ;; esac
exit 0
