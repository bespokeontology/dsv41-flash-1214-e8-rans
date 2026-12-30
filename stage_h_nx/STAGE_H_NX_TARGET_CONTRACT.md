# STAGE H-NX TARGET CONTRACT (0444 ANCHOR <= 2 KB)
# Wave 12 / Phase H-NX: Niederreiter-Xing E_max(F2) Nets + Venkov E8 7-Design CVaR (CA-20)

## 1. Ground Truth & Hot :8042 Continuity
- Repo: `/data/dsv41-wave11-1214-hlut4` (post-H2 seal; hot `:8042` `DeepSeek-V4.1-Flash-1214-E8-RANS4` untouched, zero daemon reload, zero `/dev/tenstorrent/*` opens).
- Pre-stage: `/tmp/stage_h_nx_prestage` -> `stage_h_nx/` via `stage_h_nx/stage_on_neon.sh`.

## 2. Literal 26-Key Flat JSON Schema (`iso-audit-pack/receipts/stage_h_nx_venkov_cvar_metrology_receipt.json`)
receipt_id("stage_h_nx_venkov_cvar_v2_0_1"), release_tag("v2.0.1-niederreiter-xing-venkov-cvar"), nx_dim_s(64), nx_precision_m(12), nx_points_n(4096), nx_quality_t(1), nx_gf2_full_rank_submatrices(1429), nx_gray_xor_transitions(4095), venkov_e8_vectors(240), venkov_spherical_design_t(7), venkov_max_abs_err_fp64(<=1e-14), cvar_0995_exact(>0), cvar_0995_nx_est(>0), cvar_0995_abs_err(>0), cvar_0995_mc_rmse(>cvar_0995_abs_err), cvar_koksma_variance_ratio(>=10.0), dumitrescu_op3_tie_witnesses(16), dumitrescu_op4_cond_witnesses(20), op_mutants_total(64), op_mutants_killed(64), clopper_pearson_95_lcb(0.954270), lean4_theorems_verified(5), nanoda_dual_kernel_pass(true), blind_referee_leak_bits(0), asan_o3_byte_identical(true), all_pass(true).

## 3. Disjoint Scopes & Rules
1. `lead`: `stage_h_nx/tools/stage_h_nx_ca20_blind_referee.cpp` (`-O3 == ASan/UBSan`, `ulimit -s 8192`) -> 26-key receipt + `make audit-gfx906`.
2. `lean`: `stage_h_nx/formal/{Challenge,Solution,Comparator}.lean` (`Challenge.lean` `0444`, `12/12` ASTs, `5/5` thms + `nanoda_bin`).
3. `cards_telemetry`: `>= 48 KB` KDK cards + 3-chunk PNG + SB 942 SVG (`--verify-sb942`).
4. `verifier`: `apply_patch` `tools/california_statutory_verifier.cpp` (`--stage-h-nx-receipt`, `CA-20`).
- `>= 8` `apply_patch`, `wait_agent(3600000)`, non-empty `bash` `"description"`, `0 todo_write`, `0 .py`, `0` bang, `0 PII`, clean `<Upstream>-E8-RANS{4,3}` slugs.
