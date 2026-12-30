# Real combined 26-gate run, O3 == ASan parity, and 25-gate backward-compatibility capture
# for CA-21E-STAGE-I-M5-1TO1-GITHUB-FLEET. Zero Python.
# Run with: bash stage_i_m5/receipts/cards_github_fleet/run_real.sh
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
cd "$REPO"
REL="stage_i_m5/receipts/cards_github_fleet"
DOC="iso-audit-pack/CALIFORNIA_STATUTORY_CONFORMITY.md"
ISO="iso-audit-pack/receipts/iso_technical_evidence_receipt.json"
DHF="iso-audit-pack/dhf/dsh-session-dsv41-1214-wave13-stage-i-joint-m2-m2b-m3-sanitized.zip"
M1="iso-audit-pack/receipts/stage_i_m1_continuous_batch_receipt.json"
M2="iso-audit-pack/receipts/stage_i_m2_engram_sdma_receipt.json"
M2B="iso-audit-pack/receipts/stage_i_m2b_ca21s_ca21a1_receipt.json"
M3="iso-audit-pack/receipts/stage_i_m3_p150a_eth_watchdog_receipt.json"
M4="iso-audit-pack/receipts/stage_i_m4_kvblk_v3_kdl_lean4_receipt.json"
M5="iso-audit-pack/receipts/stage_i_m5_wave13_1to1_github_fleet_receipt.json"
H1="iso-audit-pack/receipts/stage_h1_clinical_bf16_vs_e8_rans4_vs_e8_rans3_receipt.json"
H2="iso-audit-pack/receipts/stage_h2_dsv41_native_e8_rans_receipt.json"
HNX="iso-audit-pack/receipts/stage_h_nx_venkov_cvar_metrology_receipt.json"

EXISTING=(
  --doc "$DOC" --iso-receipt "$ISO"
  --dhf-zip "$DHF" --require-dhf-zip
  --stage-h1-clinical-receipt "$H1"
  --stage-h2-receipt "$H2"
  --stage-h-nx-receipt "$HNX"
  --stage-i-m1-receipt "$M1"
  --stage-i-m2-receipt "$M2"
  --stage-i-m2b-receipt "$M2B"
  --stage-i-m3-receipt "$M3"
  --stage-i-m4-receipt "$M4"
)

run_one() {
  # $1 = binary, $2 = outdir, $3.. = extra args
  local bin="$1" dir="$2"; shift 2
  mkdir -p "$dir"
  ( ulimit -s 8192; "$bin" "${EXISTING[@]}" "$@" --json "$dir/receipt.json" > "$dir/stdout.txt" 2> "$dir/stderr.txt" )
  echo "$?" > "$dir/exit.txt"
}

run_one /dev/shm/ca_verifier_m5/ca_verifier_m5_o3 "$REL/real_o3" --stage-i-m5-receipt "$M5"
run_one /dev/shm/ca_verifier_m5/ca_verifier_m5_asan "$REL/real_asan" --stage-i-m5-receipt "$M5"

run_one /dev/shm/ca_verifier_m5/baseline_o3 "$REL/baseline_existing_set"
run_one /dev/shm/ca_verifier_m5/ca_verifier_m5_o3 "$REL/backward_compat_o3"
run_one /dev/shm/ca_verifier_m5/ca_verifier_m5_asan "$REL/backward_compat_asan"

{
  echo "=== O3 vs ASan parity (26-gate real run) ==="
  cmp -s "$REL/real_o3/stdout.txt" "$REL/real_asan/stdout.txt" && echo "stdout: IDENTICAL" || echo "stdout: DIFFER"
  cmp -s "$REL/real_o3/receipt.json" "$REL/real_asan/receipt.json" && echo "json: IDENTICAL" || echo "json: DIFFER"
  echo "O3 exit=$(cat "$REL/real_o3/exit.txt") stderr_bytes=$(wc -c < "$REL/real_o3/stderr.txt")"
  echo "ASan exit=$(cat "$REL/real_asan/exit.txt") stderr_bytes=$(wc -c < "$REL/real_asan/stderr.txt")"
  echo "O3 stdout sha256: $(sha256sum "$REL/real_o3/stdout.txt" | cut -d' ' -f1)"
  echo "O3 json   sha256: $(sha256sum "$REL/real_o3/receipt.json" | cut -d' ' -f1)"
  echo "ASan stdout sha256: $(sha256sum "$REL/real_asan/stdout.txt" | cut -d' ' -f1)"
  echo "ASan json   sha256: $(sha256sum "$REL/real_asan/receipt.json" | cut -d' ' -f1)"
  echo "sanitizer_findings=$(grep -cE 'AddressSanitizer|LeakSanitizer|runtime error:|UndefinedBehaviorSanitizer' "$REL/real_asan/stderr.txt" || true)"
  echo
  echo "=== Backward compatibility (25-gate, --stage-i-m5-receipt omitted) ==="
  cmp -s "$REL/baseline_existing_set/stdout.txt" "$REL/backward_compat_o3/stdout.txt" && echo "stdout baseline vs new O3: IDENTICAL" || echo "stdout baseline vs new O3: DIFFER"
  cmp -s "$REL/baseline_existing_set/receipt.json" "$REL/backward_compat_o3/receipt.json" && echo "json baseline vs new O3: IDENTICAL" || echo "json baseline vs new O3: DIFFER"
  cmp -s "$REL/baseline_existing_set/stdout.txt" "$REL/backward_compat_asan/stdout.txt" && echo "stdout baseline vs new ASan: IDENTICAL" || echo "stdout baseline vs new ASan: DIFFER"
  cmp -s "$REL/baseline_existing_set/receipt.json" "$REL/backward_compat_asan/receipt.json" && echo "json baseline vs new ASan: IDENTICAL" || echo "json baseline vs new ASan: DIFFER"
  echo "baseline exit=$(cat "$REL/baseline_existing_set/exit.txt") stderr_bytes=$(wc -c < "$REL/baseline_existing_set/stderr.txt")"
  echo "new O3   exit=$(cat "$REL/backward_compat_o3/exit.txt") stderr_bytes=$(wc -c < "$REL/backward_compat_o3/stderr.txt")"
  echo "new ASan exit=$(cat "$REL/backward_compat_asan/exit.txt") stderr_bytes=$(wc -c < "$REL/backward_compat_asan/stderr.txt")"
  echo "backward stdout sha256: $(sha256sum "$REL/baseline_existing_set/stdout.txt" | cut -d' ' -f1)"
  echo "backward json   sha256: $(sha256sum "$REL/baseline_existing_set/receipt.json" | cut -d' ' -f1)"
  echo "sanitizer_findings_asan=$(grep -cE 'AddressSanitizer|LeakSanitizer|runtime error:|UndefinedBehaviorSanitizer' "$REL/backward_compat_asan/stderr.txt" || true)"
} | tee "$REL/parity.txt"
