# Negative-control and CLI fail-closed runner for CA-22-STAGE-J-KDL-KOKSMA-SPECULATION.
# Zero Python. Defaults to the O3 test binary; set VERIFIER_BIN to test another build.
# Set RUN_SUFFIX to keep separate matrix/log files per build.
# Run with: VERIFIER_BIN=stage_j/receipts/ca22_build/ca_verifier_ca22_o3 bash stage_j/receipts/ca22_run_controls.sh
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
cd "$REPO"
REL="stage_j/receipts"
FLAG="--stage-j-speed-receipt"
GATE_TAG="CA-STAGE-J-GATE"
FAIL_TAG="CA-STAGE-J-FAIL"
GATE_ID="CA-22-STAGE-J-KDL-KOKSMA-SPECULATION"

expected_check() {
  case "$1" in
    01_wrong_receipt_id) echo "receipt_id_eq_stage_j_kdk_kdl_speed_ca22_v2_2_0" ;;
    02_wrong_branch) echo "branch_eq_stage_j_kdk_kdl_speed" ;;
    03_wrong_base_tag) echo "base_tag_eq_v2_1_0_stage_i_passive_3d_kvblk_v3_e8_kdl" ;;
    04_wrong_drafter_vram) echo "kdl_drafter_gpu_vram_bytes_eq_0" ;;
    05_wrong_taint_leaks) echo "kdl_drafter_taint_exec_leaks_eq_0" ;;
    06_wrong_koksma_nx_t) echo "kdl_drafter_koksma_nx_t_eq_1" ;;
    07_wrong_lookup_us_max) echo "kdl_drafter_lookup_us_max_eq_15_000000" ;;
    08_wrong_mutants_killed) echo "kdl_drafter_mutants_killed_eq_40" ;;
    09_wrong_clopper_pearson) echo "kdl_drafter_clopper_pearson_lcb95_valid" ;;
    10_wrong_fp8_perm_ulp) echo "fp8_e4m3_perm_ulp_max_eq_0" ;;
    11_wrong_wave_chunk_tokens) echo "encoder_wave_chunk_tokens_eq_2048" ;;
    12_all_pass_false) echo "all_pass_eq_true" ;;
    *) echo "unknown_control" ;;
  esac
}

BIN="${VERIFIER_BIN:-bin/california_statutory_verifier}"
SUFFIX="${RUN_SUFFIX:-}"
DOC="iso-audit-pack/CALIFORNIA_STATUTORY_CONFORMITY.md"
ISO="iso-audit-pack/receipts/iso_technical_evidence_receipt.json"
CONTROLS="$REL/ca22_controls"
MATRIX="$REL/ca22_controls_matrix${SUFFIX}.tsv"
LOG="$REL/ca22_controls_run${SUFFIX}.log"
TMP="$(mktemp -d /dev/shm/ca22_controls_XXXXXX)"
trap 'rm -rf "$TMP"' EXIT

: > "$MATRIX"
: > "$LOG"
printf 'control\tflag\texit\tgate_status\tgate_id_fail\texpected_check\tobserved_expected_check\tstderr_bytes\tjson_overall_pass\tresult\n' >> "$MATRIX"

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
  gate_id_fail="no"
  if grep -F "[FAIL] $GATE_ID" "$out" > /dev/null; then
    gate_id_fail="yes"
  fi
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
  if [ "$rc" -eq 1 ] && [ "$gate_status" = "FAIL" ] && [ "$gate_id_fail" = "yes" ] && \
     [ "$exp_ok" = "yes" ] && [ "$json_overall" = "false" ]; then
    result="PASS"
    pass=$((pass + 1))
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$name" "$FLAG" "$rc" "$gate_status" "$gate_id_fail" "$expected" "$exp_ok" "$err_bytes" "$json_overall" "$result" >> "$MATRIX"
  printf 'CONTROL %s exit=%s gate=%s expected=%s observed=%s overall=%s result=%s\n' \
    "$name" "$rc" "$gate_status" "$expected" "$exp_ok" "$json_overall" "$result" >> "$LOG"
done

# CLI fail-closed probes: missing flag argument (exit 2), nonexistent receipt (exit 1).
missing_arg_out="$TMP/missing_arg.stdout.txt"
missing_arg_err="$TMP/missing_arg.stderr.txt"
"$BIN" --doc "$DOC" --iso-receipt "$ISO" "$FLAG" > "$missing_arg_out" 2> "$missing_arg_err"
missing_arg_rc=$?
nonexistent_out="$TMP/nonexistent.stdout.txt"
nonexistent_err="$TMP/nonexistent.stderr.txt"
"$BIN" --doc "$DOC" --iso-receipt "$ISO" "$FLAG" "$TMP/does_not_exist.json" --json "$TMP/nonexistent.json" > "$nonexistent_out" 2> "$nonexistent_err"
nonexistent_rc=$?
printf 'CLI missing-arg exit=%s (expected 2); nonexistent-receipt exit=%s (expected 1)\n' \
  "$missing_arg_rc" "$nonexistent_rc" >> "$LOG"
if [ "$missing_arg_rc" -eq 2 ] && [ "$nonexistent_rc" -eq 1 ]; then
  cli_result="PASS"
else
  cli_result="FAIL"
fi
printf 'CLI\t%s\t%s\t%s\n' "$missing_arg_rc" "$nonexistent_rc" "$cli_result" >> "$MATRIX"
printf 'SUMMARY controls=%s/%s cli=%s\n' "$pass" "$total" "$cli_result" >> "$LOG"
if [ "$pass" -eq "$total" ] && [ "$total" -eq 12 ] && [ "$cli_result" = "PASS" ]; then
  echo "CONTROLS_RESULT PASS $pass/$total cli=$cli_result"
  exit 0
fi
echo "CONTROLS_RESULT FAIL $pass/$total cli=$cli_result"
exit 1
