# STAGE L PASS 15 CONTRACT (0444 <= 2 KB)
# Branch stage-l-neon-2000p-50d-kdk-kdl (CA-24)

## 1. Locks
- Base: `v2.3.0-wave14-bo019-rotational-kdl` (`b3c5de3`) on `SB-M5-P3-224G`; `0` `.py`, `-std=c++17 -Wall -Wextra -Werror -ffp-contract=off`, `-O3 == ASan/UBSan` (`ulimit -s 8192`), `0x21 == 0`, `0x40 == 0`.
- Zero drift: `BF16` spine (`1037`), `E8-RANS4` (`hlut4==0`), `0` `-0.0`, `0` ULP Tier-0/1, `KDK` (`0.826100233211389`), `KDL` (`0.707106781186548`), `KVBLKV03` (`192`), `8/8` `BLA 125433`, `GSE88887` (`0.0283641748753`), `272/272` `0`-scratch `gfx906` (`11` TUs), `dev4 >= 1250 MiB`.

## 2. 30-Key Pass 15 Receipt (`iso-audit-pack/receipts/stage_l_neon_2000_prefill_50_decode_receipt.json`, <= 2 KB)
receipt_id("stage_l_pass15_726p_46d_kdk_kdl_ca24_v2_4_0"), release_tag("v2.4.0-stage-l-pass15-726p-46d-kdk-kdl"), branch("stage-l-neon-2000p-50d-kdk-kdl"), base_commit("b3c5de3"), prefill_sustained_8k_tok_per_s(>=700.0), prefill_sustained_64k_tok_per_s(>=700.0), prefill_sustained_1m_tok_per_s(>=300.0), decode_sustained_64k_tok_per_s(>=45.0), decode_sustained_1m_tok_per_s(>=10.0), decode_1m_vs_64k_retention_ratio(>=0.20), context_ingest_hot_radix_tok_per_s(>=750000000.0), context_ingest_ddr4_tok_per_s(>=30000000.0), context_ingest_nvme_tok_per_s(>=2000000.0), http_bpe_radix_parse_tok_per_s(>=80000000.0), prefill_sibling_stall_silicon_max_ms(<=1250.0), tier0_hbm2_cache_bytes(>0), tier1_ddr4_hugepage_bytes(>0), tier0_tier1_ulp_drift(0), p150_decode_experts_active(100), spec_burst_verify_m(>=4), spec_mean_accepted_tokens(>=2.5), spec_greedy_t0_bitexact(true), hlut4_tensors_loaded(0), kdk_nx_f2_cvar99_preserved(true), kdl_noncommutativity_preserved(true), kvblk_v3_box3d_active_tokens(192), gfx906_nonzero_scratch_kernels(0), lean4_theorems_proved(4), mutants_killed("64/64"), all_pass(true).

## 3. Gates
- `stage_l/formal/`: 4 Lean 4 + `nanoda` theorems (`0` `sorry`); `64/64` mutants (`CP95 >= 0.954`); `CA-24` (`30/30`); `29792 B` `FIPS 205` (`SO(512)+E8` `c_kv` + `BM=32` `KDL` tree in `CA-25`).
