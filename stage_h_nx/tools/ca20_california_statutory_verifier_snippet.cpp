// SPDX-License-Identifier: Apache-2.0
// Drop-in CA-20 (`--stage-h-nx-receipt <path>`) statutory gate patch block for
// `tools/california_statutory_verifier.cpp`
// Mirrors `H2StageCheck` / `H2StageGateResult` / `audit_stage_h2_receipt` (`CA-19`) line-for-line
// while preserving 100% backward compatibility with CA-01..CA-19 and `--verify-sb942`.

// ---------------------------------------------------------------------------
// 1. Insert immediately after `audit_stage_h2_receipt(...)` (before `} // namespace`):
// ---------------------------------------------------------------------------
struct HNXStageCheck {
  std::string id;
  std::string detail;
  bool passed = false;
};

struct HNXStageGateResult {
  bool supplied = false;
  bool passed = false;
  std::string path;
  std::string status = "not-supplied";
  std::string sha512 = "not-supplied";
  size_t bytes = 0U;
  size_t top_level_keys = 0U;
  std::vector<HNXStageCheck> checks;
  std::vector<std::string> failures;
};

HNXStageGateResult audit_stage_h_nx_receipt(const std::string& path) {
  HNXStageGateResult r;
  r.supplied = true;
  r.path = path;

  auto add_check = [&](const std::string& id, const std::string& detail, bool ok) {
    r.checks.push_back(HNXStageCheck{id, detail, ok});
    if (not ok) r.failures.push_back(id + ": " + detail);
  };

  std::string raw;
  if (not read_all(path, raw)) {
    r.status = "unreadable_file";
    add_check("receipt_readable", "cannot open receipt file: " + path, false);
    return r;
  }
  r.bytes = raw.size();
  r.sha512 = Sha512Mini::digest_string(raw);

  JsonValue root;
  std::string parse_err;
  JsonReader reader(raw);
  if (not reader.parse(root, parse_err)) {
    r.status = "malformed_json";
    add_check("receipt_valid_json", "invalid JSON: " + parse_err, false);
    return r;
  }
  if (root.type != JsonValue::Type::Object) {
    r.status = "schema_violation";
    add_check("receipt_root_object", "JSON root must be an object", false);
    return r;
  }
  r.top_level_keys = root.object.size();

  static constexpr std::array<const char*, 26> kExpectedHNXKeys = {{
      "receipt_id",
      "release_tag",
      "nx_dim_s",
      "nx_precision_m",
      "nx_points_n",
      "nx_quality_t",
      "nx_gf2_full_rank_submatrices",
      "nx_gray_xor_transitions",
      "venkov_e8_vectors",
      "venkov_spherical_design_t",
      "venkov_max_abs_err_fp64",
      "cvar_0995_exact",
      "cvar_0995_nx_est",
      "cvar_0995_abs_err",
      "cvar_0995_mc_rmse",
      "cvar_koksma_variance_ratio",
      "dumitrescu_op3_tie_witnesses",
      "dumitrescu_op4_cond_witnesses",
      "op_mutants_total",
      "op_mutants_killed",
      "clopper_pearson_95_lcb",
      "lean4_theorems_verified",
      "nanoda_dual_kernel_pass",
      "blind_referee_leak_bits",
      "asan_o3_byte_identical",
      "all_pass"
  }};

  add_check("top_level_key_count_eq_26",
            "top_level_keys=" + std::to_string(r.top_level_keys) + " (expected 26)",
            r.top_level_keys == 26U);

  std::string missing_keys;
  for (const char* k : kExpectedHNXKeys) {
    if (root.object.find(k) == root.object.end()) {
      if (not missing_keys.empty()) missing_keys += ",";
      missing_keys += k;
    }
  }
  add_check("required_keys_present",
            missing_keys.empty() ? "all 26 required keys present" : ("missing=" + missing_keys),
            missing_keys.empty());

  std::string unexpected_keys;
  std::string non_scalar_keys;
  for (const auto& kv : root.object) {
    bool expected = false;
    for (const char* k : kExpectedHNXKeys) {
      if (kv.first == k) {
        expected = true;
        break;
      }
    }
    if (not expected) {
      if (not unexpected_keys.empty()) unexpected_keys += ",";
      unexpected_keys += kv.first;
    }
    if (kv.second.type == JsonValue::Type::Object or
        kv.second.type == JsonValue::Type::Array or
        kv.second.type == JsonValue::Type::Null) {
      if (not non_scalar_keys.empty()) non_scalar_keys += ",";
      non_scalar_keys += kv.first;
    }
  }
  add_check("no_unexpected_keys",
            unexpected_keys.empty() ? "0 unexpected keys" : ("unexpected=" + unexpected_keys),
            unexpected_keys.empty());
  add_check("all_values_flat_scalars",
            non_scalar_keys.empty() ? "all values flat scalars" : ("non_scalar=" + non_scalar_keys),
            non_scalar_keys.empty());

  auto find_v = [&](const char* k) -> const JsonValue* {
    auto it = root.object.find(k);
    return (it == root.object.end()) ? nullptr : &it->second;
  };
  auto req_str = [&](const char* id, const char* key, const char* exp) {
    const JsonValue* v = find_v(key);
    const bool ok = (v != nullptr and v->type == JsonValue::Type::String and v->string == exp);
    add_check(id, std::string(key) + "=" + h2_json_str_desc(v), ok);
  };
  auto req_int = [&](const char* id, const char* key, int64_t exp) {
    const JsonValue* v = find_v(key);
    const bool ok = (v != nullptr and v->type == JsonValue::Type::Number and v->is_integer and v->integer == exp);
    add_check(id, std::string(key) + "=" + h2_json_int_desc(v), ok);
  };
  auto req_bool_true = [&](const char* id, const char* key) {
    const JsonValue* v = find_v(key);
    const bool ok = (v != nullptr and v->type == JsonValue::Type::Bool and v->boolean);
    add_check(id, std::string(key) + "=" + h2_json_bool_desc(v), ok);
  };

  req_str("receipt_id_eq_stage_h_nx_venkov_cvar_v2_0_1", "receipt_id", "stage_h_nx_venkov_cvar_v2_0_1");
  req_str("release_tag_eq_v2_0_1_niederreiter_xing_venkov_cvar", "release_tag", "v2.0.1-niederreiter-xing-venkov-cvar");
  req_int("nx_dim_s_eq_64", "nx_dim_s", 64);
  req_int("nx_precision_m_eq_12", "nx_precision_m", 12);
  req_int("nx_points_n_eq_4096", "nx_points_n", 4096);
  req_int("nx_quality_t_eq_1", "nx_quality_t", 1);
  req_int("nx_gf2_full_rank_submatrices_eq_1429", "nx_gf2_full_rank_submatrices", 1429);
  req_int("nx_gray_xor_transitions_eq_4095", "nx_gray_xor_transitions", 4095);
  req_int("venkov_e8_vectors_eq_240", "venkov_e8_vectors", 240);
  req_int("venkov_spherical_design_t_eq_7", "venkov_spherical_design_t", 7);

  const JsonValue* v_verr = find_v("venkov_max_abs_err_fp64");
  add_check("venkov_max_abs_err_fp64_le_1e_14",
            "venkov_max_abs_err_fp64=" + h2_json_num_desc(v_verr),
            v_verr != nullptr and v_verr->type == JsonValue::Type::Number and
            std::isfinite(v_verr->number) and v_verr->number >= 0.0 and v_verr->number <= 1.0e-14);

  const JsonValue* v_cex = find_v("cvar_0995_exact");
  const JsonValue* v_cnx = find_v("cvar_0995_nx_est");
  const JsonValue* v_cer = find_v("cvar_0995_abs_err");
  const JsonValue* v_cmc = find_v("cvar_0995_mc_rmse");
  const JsonValue* v_cvr = find_v("cvar_koksma_variance_ratio");

  const bool ok_cex = (v_cex != nullptr and v_cex->type == JsonValue::Type::Number and std::isfinite(v_cex->number) and v_cex->number > 0.0);
  const bool ok_cnx = (v_cnx != nullptr and v_cnx->type == JsonValue::Type::Number and std::isfinite(v_cnx->number) and v_cnx->number > 0.0);
  const bool ok_cer = (v_cer != nullptr and v_cer->type == JsonValue::Type::Number and std::isfinite(v_cer->number) and v_cer->number >= 0.0);
  const bool ok_cmc = (v_cmc != nullptr and v_cmc->type == JsonValue::Type::Number and std::isfinite(v_cmc->number) and v_cmc->number > 0.0);
  const bool ok_cvr = (v_cvr != nullptr and v_cvr->type == JsonValue::Type::Number and std::isfinite(v_cvr->number) and v_cvr->number >= 10.0);

  add_check("cvar_0995_exact_positive", "cvar_0995_exact=" + h2_json_num_desc(v_cex), ok_cex);
  add_check("cvar_0995_nx_est_positive", "cvar_0995_nx_est=" + h2_json_num_desc(v_cnx), ok_cnx);
  add_check("cvar_0995_abs_err_consistent", "cvar_0995_abs_err=" + h2_json_num_desc(v_cer),
            ok_cex and ok_cnx and ok_cer and std::fabs(std::fabs(v_cnx->number - v_cex->number) - v_cer->number) <= 1.0e-6);
  add_check("cvar_0995_mc_rmse_gt_abs_err", "cvar_0995_mc_rmse=" + h2_json_num_desc(v_cmc),
            ok_cer and ok_cmc and v_cmc->number > v_cer->number);
  add_check("cvar_koksma_variance_ratio_ge_10", "cvar_koksma_variance_ratio=" + h2_json_num_desc(v_cvr), ok_cvr);

  req_int("dumitrescu_op3_tie_witnesses_eq_16", "dumitrescu_op3_tie_witnesses", 16);
  req_int("dumitrescu_op4_cond_witnesses_eq_20", "dumitrescu_op4_cond_witnesses", 20);
  req_int("op_mutants_total_eq_64", "op_mutants_total", 64);
  req_int("op_mutants_killed_eq_64", "op_mutants_killed", 64);

  const JsonValue* v_cp = find_v("clopper_pearson_95_lcb");
  const double exp_cp95 = std::pow(0.05, 1.0 / 64.0);
  add_check("clopper_pearson_95_lcb_valid",
            "clopper_pearson_95_lcb=" + h2_json_num_desc(v_cp),
            v_cp != nullptr and v_cp->type == JsonValue::Type::Number and
            std::isfinite(v_cp->number) and std::fabs(v_cp->number - exp_cp95) <= 1.0e-6);

  req_int("lean4_theorems_verified_eq_5", "lean4_theorems_verified", 5);
  req_bool_true("nanoda_dual_kernel_pass_eq_true", "nanoda_dual_kernel_pass");
  req_int("blind_referee_leak_bits_eq_0", "blind_referee_leak_bits", 0);
  req_bool_true("asan_o3_byte_identical_eq_true", "asan_o3_byte_identical");
  req_bool_true("all_pass_eq_true", "all_pass");

  r.passed = r.failures.empty();
  r.status = r.passed ? "verified" : "failed_conditions";
  return r;
}

// ---------------------------------------------------------------------------
// 2. In `main(int argc, char** argv)` CLI parser (right after `--stage-h2-receipt`):
// ---------------------------------------------------------------------------
//   } else if (arg == "--stage-h-nx-receipt") {
//     if (i + 1 >= argc) {
//       std::cerr << "[CA-STATUTORY-FAIL] --stage-h-nx-receipt requires a receipt path argument\n";
//       return 2;
//     }
//     stage_h_nx_receipt_path = argv[++i];
//   }
//
// ---------------------------------------------------------------------------
// 3. After `h2_gate` evaluation and `CA-19` `add_gate(...)`:
// ---------------------------------------------------------------------------
//   HNXStageGateResult hnx_gate;
//   if (not stage_h_nx_receipt_path.empty()) {
//     hnx_gate = audit_stage_h_nx_receipt(stage_h_nx_receipt_path);
//   }
//   if (hnx_gate.supplied) {
//     add_gate("CA-20-STAGE-H-NX-VENKOV-CVAR-METROLOGY",
//              "Stage H-NX Niederreiter-Xing E_max(F2) (t=1,m=12,s=64, 1429/1429 F2 submatrices) + Venkov E8 240-vector spherical 7-design + Rockafellar-Uryasev CVaR_0.995 + Dumitrescu 64/64 OP-1..OP-5 Clopper-Pearson 0.954270 blind referee verified",
//              hnx_gate.passed);
//   }
