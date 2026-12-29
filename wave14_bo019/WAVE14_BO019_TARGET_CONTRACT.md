# WAVE 14 TARGET CONTRACT (0444 ANCHOR <= 2 KB)
# BO-OPEN-019: GSE88887 Rescue, MTX Forward-NMR Falsification & Rotational KDL Suite (CA-23)

## 1. Ground Truth & Hard Locks
- Run ONLY after Wave 13 `v2.1.0` (`CA-21E`) and `Stage J` (`CA-22`) seal on `SB-M5-P3-224G`.
- Zero `.py`; `-std=c++17 -Wall -Wextra -Werror -ffp-contract=off`; `-O3 == ASan/UBSan` (`ulimit -s 8192`).
- Anchors: Lilly `GSE88884..GSE88887` (`1,760` SLE pts) + `225,113`-cell atlas + `PDB 5YOY`/`3WD5`/`3ALQ` + MIT `NMRNet` (`Uni-Mol`) `MTX`/`7-OH-MTX` shifts + `CIRT`/`MIPA`/`Cochrane` RCTs.

## 2. Literal 26-Key Schema (`iso-audit-pack/receipts/wave14_bo019_rescue_rotational_receipt.json`)
receipt_id("wave14_bo019_gse88887_rotational_kdl_v2_2_0"), release_tag("v2.2.0-wave14-failed-phase3-rescue-rotational-kdl"), gse88887_patients_verified(1760), gse_sha512_conservation_pass(true), illuminate1_pooled_p_val(double), illuminate1_mbaff_kdl_p_val(double), illuminate2_out_of_sample_replicated(true), mixture_variance_inflation_ratio(double), ly3361237_btla_hladq_strong_cores(int), golimumab_5yoy_hladq25_strong_cores(0), golimumab_5yoy_tnfr2_overlap_a3(30.0), adalimumab_3wd5_tnfr2_overlap_a3(2090.0), bechterew_icd10_m45_equivalence_locked(true), rotational_noncommutativity_delta(double), tnfr2_jak1_rotation_hysteresis_pass(true), mtx_ocular_treg_adora2a_pct(0.0), mtx_7oh_nmr_tox_to_purine_ratio(double), mtx_inferior_to_steroid_cvar99(true), nx_f2_cvar99_tail_bound(double), lean4_theorems_proved(4), lean4_sorry_count(0), nanoda_replay_pass(true), mutants_total(48), mutants_killed(48), asan_o3_byte_identical(true), all_pass(true).

## 3. Disjoint Scopes
- `lead`: contract lock, gate integration, `FIPS 205` (`29,792 B`) & `0`-compaction DHF seal.
- `gse88887-ingest`: C++17 `GEO` matrix parser + `SHA-512` conservation.
- `lilly-kdl-rescue`: `ILLUMINATE-1/2` mixture-variance & `BTLA`/`HLA-DQ` ADA C++17 verifier.
- `rotational-jak1-tnfr2`: `5YOY`+`SHR0302` rotation + `MTX` `NMRNet-E8-RANS4` C++17 verifiers + `Lean 4`.
