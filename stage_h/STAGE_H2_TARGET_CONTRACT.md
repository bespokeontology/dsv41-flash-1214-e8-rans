# STAGE H2 CONTRACT (0444 <=2KB)
Repo: `/data/dsv41-wave11-1214-hlut4` (`stage-h-native-e8-rans`) | Tag: `v2.0.0-native-e8-rans-zero-hlut4`
:8042: DeepSeek-V4.1-Flash-1214-E8-RANS4 (hlut4=0,wht128=0,43/43=15744,220/220 0-scratch)
Split: TP3(101)+dev3(19,zc-SDMA)+dev4(9+384MTP,zc-SDMA)+3xP150A(100,E8-Int4+Rank24,8 L1,1.224ms,cos=0.9999889)+26c DDR4(155) + 48G /bulk/dsv41_kv_cache
Fleet(15/15): HF DeepSeek-V4.1-Flash-1214-E8-RANS{4,3}(mit,finetune/quantized,iso-iec-4879-quantum); GH T1(dsv41-flash-1214-e8-rans,as-uveitis-kolmogorov-concordance), T2(dsv41-flash-1214-tpu,embeddinggemma-biomed-tpu,cellgemma-e4b-tpu), T3(dsv41-flash-1214-cuda-spark,embeddinggemma-biomed-cuda-spark,0 .py,STACK:0 LOCAL:0).

## 25-Key Flat JSON (`iso-audit-pack/receipts/stage_h2_dsv41_native_e8_rans_receipt.json`)
EXACT keys (0 schema DMs):
receipt_id("stage_h2_dsv41_native_e8_rans_v2_0_0"), release_tag("v2.0.0-native-e8-rans-zero-hlut4"), shards_verified(43), experts_transcoded(15744), layers_moe(40), mtp_shards(3), e8_rans4_effective_bpw, e8_rans3_effective_bpw, e8_rans4_mean_sqnr_db, e8_rans3_mean_sqnr_db, e8_rans4_min_swiglu_cos, e8_rans3_min_swiglu_cos, total_bit_diffs(0), total_neg0_leaks(0), hlut4_tensors(0), wht128_tensors(0), unclamped_pct_min(100.0), mi50_zero_scratch_kernels(220), p150a_experts_per_layer(100), p150a_m1_ms(1.224), p150a_m1_cos(0.9999889), e8_rans4_live_calls(>=1), track2_tpu_all_pass(true), track3_cuda_all_pass(true), all_pass(true).

## Ownership & Rules
1. Lead: stage_h2_dsv41_stream_receipt_aggregator.cpp->receipt, audit-gfx906(220/220), dual .cu.
2. cards: cp+apply_patch stage_h2_dsv41_facility_card_emitter.cpp->9 cards >=48KB in stage_h/cards/.
3. telemetry: cp+apply_patch stage_h2_dsv41_telemetry_png_emitter.cpp->3-chunk PNG + --verify-sb942 SVG.
4. verifier: apply_patch california_statutory_verifier.cpp(--stage-h2-receipt,CA-19).
NO todo_write/schema DMs; bash needs "description"; cp+apply_patch(>=8); wait_agent(3600000); OMP<=16 nice -n 10; 0 !, 0 PII, 0 -RAREBAL-, 0 /dev/tenstorrent/*.
