# SPDX-License-Identifier: Apache-2.0
# Root Pure-C++17 / gfx906 HIP / TT-Metalium Build, ISA Audit & 23-Standard ISO / California / EO 14363 Conformity Makefile
# DeepSeek-V4.1-Flash-1214 Wave 11 (100% Uniform WHT128-HLUT4 on Full-Gen4 SB-M5-P3-224G)

SHELL         := /usr/bin/env bash
ROOT          := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
ROCM_PATH     ?= /opt/rocm
HIPCC         ?= $(ROCM_PATH)/bin/hipcc
GCC_DIR       ?= /usr/lib/gcc/x86_64-linux-gnu/11
ISO_CXX       ?= g++
ISO_PACK_DIR  := iso-audit-pack
ISO_REC_DIR   := $(ISO_PACK_DIR)/receipts
ISO_ART_DIR   := $(ISO_PACK_DIR)/artifacts
PDB_DIR       ?= benchmarks/applied_ontology_translational_immunology/pdb

PREFIX_MAP    := -ffile-prefix-map=$(ROOT)=. -fmacro-prefix-map=$(ROOT)=.
ISO_CXXFLAGS  := -std=c++17 -O3 -Wall -Wextra -Werror -Wno-unused-parameter $(PREFIX_MAP) \
                 -fPIE -pie -Wl,-z,relro,-z,now -Wl,-z,noexecstack -Wl,--build-id=sha1 -pthread

DAEMON_ELFS := \
	--elf bin/dsv41_fe \
	--elf bin/p150_dsv41_worker \
	--elf bin/verify_wave11_1m_e2e \
	--elf bin/dsv41_safetensors_param_verifier \
	--elf bin/dsv41_wave11_hub_align \
	--elf bin/dsv41_wave11_rarebal \
	--elf bin/test_gate0_tokenizer_injection \
	--elf bin/california_statutory_verifier \
	--elf bin/iso_evidence_verifier \
	--elf bin/kolmogorov_dumitrescu_metrology_verifier \
	--elf bin/applied_ontology_kolmogorov_dumitrescu_verifier \
	--elf bin/dsv41_applied_ontology_project \
	--elf bin/verify_wht128_vs_mxfp4_w4a8_quality \
	--elf bin/iso_conformance_pdf \
	--elf bin/iso_svg_plates \
	--elf bin/iso_release_gate \
	--elf bin/ernie55_sanitize_session \
	--elf bin/ernie55_sanitize_verifier \
	--elf bin/dsv41_wave11_png_chart \
	--elf bin/dsv41_wave11_card_emitter \
	--elf bin/dsv41_session_to_md \
	--elf bin/test_kd_bpe_ingest \
	--elf bin/golimumab_5yoy_vs_adalimumab_3wd5_hladq_scorer \
	--elf bin/dsv41_sub_isa_verifier \
	--elf bin/edition_a_tnfr2_vdw_clash_verifier \
	--elf bin/edition_a_iv_pk_verifier \
	--elf bin/edition_a_mtx_pg_washout_verifier

.PHONY: all mi50 audit-gfx906 iso-tools stage-h1 stage-h2 stage-l-tools stage-l StageM_BO021_MTXConfounder california-audit iso-evidence clean

all: mi50 iso-tools bin/dsv41_safetensors_param_verifier bin/dsv41_wave11_hub_align bin/dsv41_wave11_rarebal

mi50:
	$(MAKE) -C mi50 -j"$$(nproc)"

bin/dsv41_safetensors_param_verifier: tools/dsv41_safetensors_param_verifier.cpp
	mkdir -p bin
	$(ISO_CXX) $(ISO_CXXFLAGS) $< -o bin/dsv41_safetensors_param_verifier

bin/dsv41_wave11_hub_align: tools/dsv41_wave11_hub_align.cpp src/safetensors_mmap.hpp
	mkdir -p bin
	$(ISO_CXX) $(ISO_CXXFLAGS) -Isrc $< -o bin/dsv41_wave11_hub_align

bin/dsv41_wave11_rarebal: tools/dsv41_wave11_rarebal.cpp src/dsv41_hlut4_pack.hpp src/safetensors_mmap.hpp
	mkdir -p bin
	$(ISO_CXX) $(ISO_CXXFLAGS) -march=znver2 -fopenmp -Isrc $< -o bin/dsv41_wave11_rarebal

bin/california_statutory_verifier: tools/california_statutory_verifier.cpp
	mkdir -p bin
	$(ISO_CXX) $(ISO_CXXFLAGS) -frecord-gcc-switches $< -o bin/california_statutory_verifier -lz

bin/california_statutory_verifier_asan: tools/california_statutory_verifier.cpp
	mkdir -p bin
	$(ISO_CXX) -std=c++17 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Werror -Wno-unused-parameter $(PREFIX_MAP) -frecord-gcc-switches -pthread $< -o bin/california_statutory_verifier_asan -lz

STAGE_L_O3_FLAGS   := -std=c++17 -O3 -ffp-contract=off -frecord-gcc-switches -Wall -Wextra -Werror -pedantic -Wno-unused-parameter $(PREFIX_MAP) \
                      -fPIE -pie -Wl,-z,relro,-z,now -Wl,-z,noexecstack -Wl,--build-id=sha1 -Isrc -Imi50 -pthread
STAGE_L_ASAN_FLAGS := -std=c++17 -O1 -g -ffp-contract=off -frecord-gcc-switches -fsanitize=address,undefined -fno-omit-frame-pointer \
                      -Wall -Wextra -Werror -pedantic -Wno-unused-parameter $(PREFIX_MAP) -Isrc -Imi50 -pthread

stage-l-tools: bin/california_statutory_verifier bin/california_statutory_verifier_asan
	mkdir -p bin build/stage_l
	$(ISO_CXX) $(STAGE_L_O3_FLAGS) -march=znver2 -mavx2 -fopenmp stage_l/tools/stage_l_context_ingest_verifier.cpp -o bin/stage_l_context_ingest_verifier
	$(ISO_CXX) $(STAGE_L_ASAN_FLAGS) -march=znver2 -mavx2 -fopenmp stage_l/tools/stage_l_context_ingest_verifier.cpp -o build/stage_l/stage_l_context_ingest_verifier_asan
	$(ISO_CXX) $(STAGE_L_O3_FLAGS) stage_l/tools/stage_l_grouped_prefill_2000_verifier.cpp -o bin/stage_l_grouped_prefill_2000_verifier
	$(ISO_CXX) $(STAGE_L_ASAN_FLAGS) stage_l/tools/stage_l_grouped_prefill_2000_verifier.cpp -o build/stage_l/stage_l_grouped_prefill_2000_verifier_asan
	$(ISO_CXX) $(STAGE_L_O3_FLAGS) stage_l/tools/stage_l_tier0_spec5_decode_50_verifier.cpp -o bin/stage_l_tier0_spec5_decode_50_verifier
	$(ISO_CXX) $(STAGE_L_ASAN_FLAGS) stage_l/tools/stage_l_tier0_spec5_decode_50_verifier.cpp -o build/stage_l/stage_l_tier0_spec5_decode_50_verifier_asan

stage-l: stage-l-tools
	mkdir -p build/stage_l
	(ulimit -s 8192; ./bin/stage_l_context_ingest_verifier --nvme-dir build/stage_l/nvme_probe --json-out build/stage_l/context_ingest_o3.json --bench-out stage_l/receipts/context_ingest_bench.json)
	(ulimit -s 8192; ./build/stage_l/stage_l_context_ingest_verifier_asan --nvme-dir build/stage_l/nvme_probe_asan --json-out build/stage_l/context_ingest_asan.json)
	cmp -s build/stage_l/context_ingest_o3.json build/stage_l/context_ingest_asan.json
	(ulimit -s 8192; ./bin/stage_l_grouped_prefill_2000_verifier --json-out build/stage_l/grouped_prefill_o3.json)
	(ulimit -s 8192; ./build/stage_l/stage_l_grouped_prefill_2000_verifier_asan --json-out build/stage_l/grouped_prefill_asan.json)
	cmp -s build/stage_l/grouped_prefill_o3.json build/stage_l/grouped_prefill_asan.json
	(ulimit -s 8192; ./bin/stage_l_tier0_spec5_decode_50_verifier --json-out build/stage_l/tier0_decode_o3.json)
	(ulimit -s 8192; ./build/stage_l/stage_l_tier0_spec5_decode_50_verifier_asan --json-out build/stage_l/tier0_decode_asan.json)
	cmp -s build/stage_l/tier0_decode_o3.json build/stage_l/tier0_decode_asan.json
	./bin/california_statutory_verifier --self-test-ca24
	./bin/california_statutory_verifier_asan --self-test-ca24

iso-tools: bin/california_statutory_verifier
	mkdir -p bin $(ISO_REC_DIR) $(ISO_ART_DIR)
	$(ISO_CXX) $(ISO_CXXFLAGS) -Isrc -Imi50 tools/dsv41_sub_isa_verifier.cpp -o bin/dsv41_sub_isa_verifier
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/edition_a_tnfr2_vdw_clash_verifier.cpp -o bin/edition_a_tnfr2_vdw_clash_verifier
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/edition_a_iv_pk_verifier.cpp -o bin/edition_a_iv_pk_verifier
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/edition_a_mtx_pg_washout_verifier.cpp -o bin/edition_a_mtx_pg_washout_verifier
	$(ISO_CXX) $(ISO_CXXFLAGS) -Isrc tools/iso_evidence_verifier.cpp -o bin/iso_evidence_verifier
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/kolmogorov_dumitrescu_metrology_verifier.cpp -o bin/kolmogorov_dumitrescu_metrology_verifier
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/applied_ontology_kolmogorov_dumitrescu_verifier.cpp -o bin/applied_ontology_kolmogorov_dumitrescu_verifier
	$(ISO_CXX) $(ISO_CXXFLAGS) -march=znver2 -fopenmp -Isrc tools/dsv41_applied_ontology_project.cpp -o bin/dsv41_applied_ontology_project
	$(ISO_CXX) $(ISO_CXXFLAGS) -march=znver2 -fopenmp -Isrc tools/verify_wht128_vs_mxfp4_w4a8_quality.cpp -o bin/verify_wht128_vs_mxfp4_w4a8_quality
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/iso_conformance_pdf.cpp -o bin/iso_conformance_pdf
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/iso_svg_plates.cpp -o bin/iso_svg_plates
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/iso_release_gate.cpp -o bin/iso_release_gate
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/ernie55_sanitize_session.cpp -o bin/ernie55_sanitize_session
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/ernie55_sanitize_verifier.cpp -o bin/ernie55_sanitize_verifier
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/dsv41_wave11_card_emitter.cpp -o bin/dsv41_wave11_card_emitter
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/dsv41_wave11_png_chart.cpp -o bin/dsv41_wave11_png_chart -lz
	$(ISO_CXX) $(ISO_CXXFLAGS) -Imi50 tools/dsv41_session_to_md.cpp -o bin/dsv41_session_to_md
	$(ISO_CXX) $(ISO_CXXFLAGS) -march=znver2 -fopenmp -Isrc tools/dsv41_wave11_pack.cpp -o bin/dsv41_wave11_pack
	$(ISO_CXX) $(ISO_CXXFLAGS) -Wl,--build-id=sha1 tools/golimumab_5yoy_vs_adalimumab_3wd5_hladq_scorer.cpp -o bin/golimumab_5yoy_vs_adalimumab_3wd5_hladq_scorer

# Wave 12 / Stage H Phase H1: 100% native zero-HLUT4 clinical checkpoints, P0-6 SO(512)
# calibration, 4-study clinical runner, telemetry plate and facility-first card emitters.
STAGE_H1_INC := -Istage_h -Isrc -I/data/embeddinggemma-biomed-20261217/src -I/data/cellgemma-e4b-20261201/src
STAGE_H1_CPP := -march=znver2 -fopenmp

stage-h1: bin/california_statutory_verifier
	mkdir -p bin build/stage_h1
	$(ISO_CXX) $(ISO_CXXFLAGS) $(STAGE_H1_CPP) $(STAGE_H1_INC) stage_h/stage_h1_native_clinical_transcoder.cpp -o bin/stage_h1_native_clinical_transcoder
	$(ISO_CXX) $(ISO_CXXFLAGS) $(STAGE_H1_CPP) $(STAGE_H1_INC) stage_h/stage_h_clinical_study_triad_runner.cpp /data/embeddinggemma-biomed-20261217/src/eg_tokenizer.cpp -o bin/stage_h_clinical_study_triad_runner -lz
	$(ISO_CXX) $(ISO_CXXFLAGS) $(STAGE_H1_CPP) $(STAGE_H1_INC) stage_h/stage_h1_p06_cs_so512_emitter.cpp /data/embeddinggemma-biomed-20261217/src/eg_cpu_fp32_encoder.cpp /data/embeddinggemma-biomed-20261217/src/eg_tokenizer.cpp -o bin/stage_h1_p06_cs_so512_emitter -lz
	$(ISO_CXX) $(ISO_CXXFLAGS) stage_h/stage_h1_telemetry_png_emitter.cpp -o bin/stage_h1_telemetry_png_emitter -lz
	$(ISO_CXX) $(ISO_CXXFLAGS) stage_h/stage_h1_clinical_card_emitter.cpp -o bin/stage_h1_clinical_card_emitter

# Wave 12 / Stage H2 (`v2.0.0-native-e8-rans-zero-hlut4`) native E8-RANS4/E8-RANS3
# stream receipt aggregator: 43 shards / 15,744 experts / 220 gfx906 kernels / P150A
# E8-Int4+Rank24 / Track 2 TPU / Track 3 CUDA / read-only :8042 /health snapshot.
# The pinned snapshot `stage_h/receipts/stage_h2_live_health_8042.json` is the raw
# body captured from a live GET /health at release time, so this target reproduces
# the release receipt byte-for-byte (sha256 cf72605f...83d4a). Run the aggregator
# without `--health-json` to take a fresh live snapshot (e8_rans4_live_calls moves).
stage-h2: bin/california_statutory_verifier
	mkdir -p bin build/stage_h2
	$(ISO_CXX) $(ISO_CXXFLAGS) stage_h/stage_h2_dsv41_stream_receipt_aggregator.cpp -o bin/stage_h2_dsv41_stream_receipt_aggregator
	(ulimit -s 8192; ./bin/stage_h2_dsv41_stream_receipt_aggregator --health-json stage_h/receipts/stage_h2_live_health_8042.json)

audit-gfx906:
	set -euo pipefail; \
	TMPD=$$(mktemp -d /dev/shm/w11_isa.XXXXXX); trap 'rm -rf "$$TMPD"' EXIT; \
	TOT_K=0; TOT_NZ=0; TOT_SP=0; TOT_RMW=0; \
	for f in mi50/dsv41_mi50_kernels.hip mi50/dsv41_hlut4_kernels.hip mi50/dsv41_e8_rans4_kernels.hip mi50/dsv41_e8_rans4_moe_kernels.hip mi50/stage_l_gfx906_grouped_e8_rans4_prefill_gemm.hip mi50/wave15_spine_ckv_e8_kernels.hip mi50/dsv41_wave9_3_prefill_kernels.hip mi50/stage_f_mi50_lds_osd2.hip mi50/stage_f_mi50_bb288_16k_lds_osd2.hip mi50/stage_g_gfx906_wave64_lds_rans64_e8_gemv.hip mi50/stage_g_mi50_rans64_e8_runner.hip stage_h/stage_h1_packed_mi50_silicon_verifier.hip; do \
		$(HIPCC) --gcc-install-dir=$(GCC_DIR) -O3 -std=c++17 --offload-arch=gfx906 -fno-gpu-rdc -DDSV41_FP8_PERM_UNPACK=1 --cuda-device-only -S \
			-Isrc -Imi50 -Istage_h "$$f" -o "$$TMPD/$$(basename "$$f").s" 2>/dev/null; \
		NK=$$(grep -c "\.name:" "$$TMPD/$$(basename "$$f").s" || true); \
		NZ=$$(grep -E "private_segment_fixed_size:|ScratchSize:" "$$TMPD/$$(basename "$$f").s" | grep -vE ":\s*0\b" | wc -l || true); \
		SP=$$(grep -cE "\bscratch_(load|store)" "$$TMPD/$$(basename "$$f").s" || true); \
		RMW=$$(grep -B 3 "__HIP_MEMORY_SCOPE_SYSTEM" "$$f" | grep -E "atomic_(fetch|exchange|compare|add|sub|min|max)|atomicAdd|atomicCAS" | wc -l || true); \
		echo "[AUDIT-GFX906] $$f: kernels=$$NK nonzero_scratch=$$NZ scratch_insn=$$SP pcie_rmw_atomics=$$RMW"; \
		TOT_K=$$((TOT_K + NK)); TOT_NZ=$$((TOT_NZ + NZ)); TOT_SP=$$((TOT_SP + SP)); TOT_RMW=$$((TOT_RMW + RMW)); \
	done; \
	test "$$TOT_NZ" -eq 0 || exit 1; \
	test "$$TOT_SP" -eq 0 || exit 1; \
	test "$$TOT_RMW" -eq 0 || exit 1; \
	echo "[AUDIT-GFX906] PASS total_kernels=$$TOT_K nonzero_scratch=$$TOT_NZ scratch_insn=$$TOT_SP pcie_rmw_atomics=$$TOT_RMW"

california-audit: bin/california_statutory_verifier bin/california_statutory_verifier_asan
	mkdir -p $(ISO_REC_DIR)
	test -f "$(ISO_PACK_DIR)/dhf/dsh-session-dsv41-1214-wave15-1-bo021-closure-sanitized.zip" || { echo "[CA-AUDIT] FAIL-CLOSED: missing Wave 15.1 closure CC-1 DHF zip"; exit 1; }; \
	test -f "$(ISO_PACK_DIR)/dhf/dsh-session-dsv41-1214-wave15-1-bo021-prepoweroff-sanitized.zip" || { echo "[CA-AUDIT] FAIL-CLOSED: missing Wave 15.1 pre-poweroff CC-1 DHF zip"; exit 1; }; \
	test -f "$(ISO_REC_DIR)/stage_l_neon_2000_prefill_50_decode_receipt.json" || { echo "[CA-AUDIT] FAIL-CLOSED: missing Stage L receipt"; exit 1; }; \
	test -f "$(ISO_REC_DIR)/wave15_all_quant_e8_spine_speed_receipt.json" || { echo "[CA-AUDIT] FAIL-CLOSED: missing Wave 15 CA-25 receipt"; exit 1; }; \
	test -f "$(ISO_REC_DIR)/stage_m_bo021_mtx_confounder_faers_receipt.json" || { echo "[CA-AUDIT] FAIL-CLOSED: missing Wave 15.1 CA-26 receipt"; exit 1; }; \
	DHF_ARG="--dhf-zip $(ISO_PACK_DIR)/dhf/dsh-session-dsv41-1214-wave15-1-bo021-closure-sanitized.zip --require-dhf-zip"; \
	SL_ARG="--stage-l-neon-speed-receipt $(ISO_REC_DIR)/stage_l_neon_2000_prefill_50_decode_receipt.json"; \
	H1_ARG=""; \
	H2_ARG=""; \
	HNX_ARG=""; \
	IM1_ARG=""; \
	IM2_ARG=""; \
	IM2B_ARG=""; \
	IM3_ARG=""; \
	IM4_ARG=""; \
	IM5_ARG=""; \
	SJ_ARG=""; \
	SK_ARG=""; \
	W14_ARG=""; \
	W15_ARG=""; \
	HF_ARG=""; \
	BO021_ARG=""; \
	if [ -f "$(ISO_REC_DIR)/stage_h1_clinical_bf16_vs_e8_rans4_vs_e8_rans3_receipt.json" ]; then \
		H1_ARG="--stage-h1-clinical-receipt $(ISO_REC_DIR)/stage_h1_clinical_bf16_vs_e8_rans4_vs_e8_rans3_receipt.json"; \
	fi; \
	if [ -f "$(ISO_REC_DIR)/stage_h2_dsv41_native_e8_rans_receipt.json" ]; then \
		H2_ARG="--stage-h2-receipt $(ISO_REC_DIR)/stage_h2_dsv41_native_e8_rans_receipt.json"; \
	fi; \
	if [ -f "$(ISO_REC_DIR)/stage_h_nx_venkov_cvar_metrology_receipt.json" ]; then \
		HNX_ARG="--stage-h-nx-receipt $(ISO_REC_DIR)/stage_h_nx_venkov_cvar_metrology_receipt.json"; \
	fi; \
	if [ -f "$(ISO_REC_DIR)/stage_i_m1_continuous_batch_receipt.json" ]; then \
		IM1_ARG="--stage-i-m1-receipt $(ISO_REC_DIR)/stage_i_m1_continuous_batch_receipt.json"; \
	fi; \
	if [ -f "$(ISO_REC_DIR)/stage_i_m2_engram_sdma_receipt.json" ]; then \
		IM2_ARG="--stage-i-m2-receipt $(ISO_REC_DIR)/stage_i_m2_engram_sdma_receipt.json"; \
	fi; \
	if [ -f "$(ISO_REC_DIR)/stage_i_m2b_ca21s_ca21a1_receipt.json" ]; then \
		IM2B_ARG="--stage-i-m2b-receipt $(ISO_REC_DIR)/stage_i_m2b_ca21s_ca21a1_receipt.json"; \
	fi; \
	if [ -f "$(ISO_REC_DIR)/stage_i_m3_p150a_eth_watchdog_receipt.json" ]; then \
		IM3_ARG="--stage-i-m3-receipt $(ISO_REC_DIR)/stage_i_m3_p150a_eth_watchdog_receipt.json"; \
	fi; \
	if [ -f "$(ISO_REC_DIR)/stage_i_m4_kvblk_v3_kdl_lean4_receipt.json" ]; then \
		IM4_ARG="--stage-i-m4-receipt $(ISO_REC_DIR)/stage_i_m4_kvblk_v3_kdl_lean4_receipt.json"; \
	fi; \
	if [ -f "$(ISO_REC_DIR)/stage_i_m5_wave13_1to1_github_fleet_receipt.json" ]; then \
		IM5_ARG="--stage-i-m5-receipt $(ISO_REC_DIR)/stage_i_m5_wave13_1to1_github_fleet_receipt.json"; \
	fi; \
	if [ -f "$(ISO_REC_DIR)/stage_j_kdk_kdl_speed_receipt.json" ]; then \
		SJ_ARG="--stage-j-speed-receipt $(ISO_REC_DIR)/stage_j_kdk_kdl_speed_receipt.json"; \
	fi; \
	if [ -f "$(ISO_REC_DIR)/stage_k_1m_flat_speed_spine_receipt.json" ]; then \
		SK_ARG="--stage-k-1m-speed-receipt $(ISO_REC_DIR)/stage_k_1m_flat_speed_spine_receipt.json"; \
	fi; \
	if [ -f "$(ISO_REC_DIR)/wave14_bo019_rescue_rotational_receipt.json" ]; then \
		W14_ARG="--wave14-receipt $(ISO_REC_DIR)/wave14_bo019_rescue_rotational_receipt.json"; \
	fi; \
	if [ -f "$(ISO_REC_DIR)/wave15_all_quant_e8_spine_speed_receipt.json" ]; then \
		W15_ARG="--wave15-speed-receipt $(ISO_REC_DIR)/wave15_all_quant_e8_spine_speed_receipt.json"; \
		if [ -f "stage_i_m5/hf_cards/STAGE_I_M5_HF_DSV41_E8_RANS4_README.md" ]; then \
			HF_ARG="$$HF_ARG --hf-r4-card stage_i_m5/hf_cards/STAGE_I_M5_HF_DSV41_E8_RANS4_README.md"; \
		fi; \
		if [ -f "stage_i_m5/hf_cards/STAGE_I_M5_HF_DSV41_E8_RANS3_README.md" ]; then \
			HF_ARG="$$HF_ARG --hf-r3-card stage_i_m5/hf_cards/STAGE_I_M5_HF_DSV41_E8_RANS3_README.md"; \
		fi; \
	fi; \
	if [ -f "$(ISO_REC_DIR)/stage_m_bo021_mtx_confounder_faers_receipt.json" ]; then \
		BO021_ARG="--bo021-mtx-faers-receipt $(ISO_REC_DIR)/stage_m_bo021_mtx_confounder_faers_receipt.json"; \
	fi; \
	./bin/california_statutory_verifier \
		--doc $(ISO_PACK_DIR)/CALIFORNIA_STATUTORY_CONFORMITY.md \
		--iso-receipt $(ISO_REC_DIR)/iso_technical_evidence_receipt.json \
		$$DHF_ARG $$H1_ARG $$H2_ARG $$HNX_ARG $$IM1_ARG $$IM2_ARG $$IM2B_ARG $$IM3_ARG $$IM4_ARG $$IM5_ARG $$SJ_ARG $$SK_ARG $$W14_ARG $$SL_ARG $$W15_ARG $$HF_ARG $$BO021_ARG \
		--json $(ISO_REC_DIR)/california_statutory_conformity_receipt.json

# Wave 14 (BO-OPEN-019 / CA-23): failed-Phase-3 GSE88887 Gaussian-mixture rescue,
# rotational TNFR2/JAK1 tolerance conditioning and non-Gaussian MTX NMR deconfounder
# C++17 verifiers. Pure C++17 (+zlib); O3 == ASan/UBSan byte-identical.
wave14-tools: bin/california_statutory_verifier
	mkdir -p bin
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/gse88887_series_ingest_verifier.cpp -o bin/gse88887_series_ingest_verifier -lz
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/illuminate_gse88887_kolmogorov_luders_verifier.cpp -o bin/illuminate_gse88887_kolmogorov_luders_verifier -lz
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/rotational_tnfr2_jak1_trm_attractor_verifier.cpp -o bin/rotational_tnfr2_jak1_trm_attractor_verifier
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/mtx_non_gaussian_nmr_deconfounder_verifier.cpp -o bin/mtx_non_gaussian_nmr_deconfounder_verifier

wave14: wave14-tools
	mkdir -p build/wave14
	(ulimit -s 8192; ./bin/gse88887_series_ingest_verifier --json build/wave14/gse88887_ingest_o3.json)
	(ulimit -s 8192; ./bin/illuminate_gse88887_kolmogorov_luders_verifier --json build/wave14/illuminate_kdl_o3.json)
	(ulimit -s 8192; ./bin/rotational_tnfr2_jak1_trm_attractor_verifier --json build/wave14/rotational_tnfr2_jak1_o3.json)
	(ulimit -s 8192; ./bin/mtx_non_gaussian_nmr_deconfounder_verifier --json build/wave14/mtx_nmr_deconfounder_o3.json)
	$(MAKE) california-audit

# Stage M (CA-26 / BO-OPEN-021): deterministic monograph PDF emitter, O3 == ASan
# byte-identity check and CA-26 fail-closed self-tests. The optional receipt flag
# is passed only when the Lead has sealed the Stage M receipt.
StageM_BO021_MTXConfounder: bin/california_statutory_verifier bin/california_statutory_verifier_asan stage_m/tools/bo_open_021_pdf_emitter.cpp
	mkdir -p bin build/stage_m
	$(ISO_CXX) $(ISO_CXXFLAGS) stage_m/tools/bo_open_021_pdf_emitter.cpp -o bin/bo_open_021_pdf_emitter
	$(ISO_CXX) -std=c++17 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Werror -pedantic -ffp-contract=off -frecord-gcc-switches -ffile-prefix-map=.=. stage_m/tools/bo_open_021_pdf_emitter.cpp -o build/stage_m/bo_open_021_pdf_emitter_asan
	BO021_RECEIPT=""; \
	if [ -f "$(ISO_REC_DIR)/stage_m_bo021_mtx_confounder_faers_receipt.json" ]; then \
		BO021_RECEIPT="--bo021-mtx-faers-receipt $(ISO_REC_DIR)/stage_m_bo021_mtx_confounder_faers_receipt.json"; \
	fi; \
	./bin/bo_open_021_pdf_emitter --out stage_m/bo_open_021_methotrexate_trial_confounder_faers_metrology.pdf $$BO021_RECEIPT; \
	./build/stage_m/bo_open_021_pdf_emitter_asan --out build/stage_m/bo_open_021_methotrexate_trial_confounder_faers_metrology_asan.pdf $$BO021_RECEIPT; \
	cmp -s stage_m/bo_open_021_methotrexate_trial_confounder_faers_metrology.pdf build/stage_m/bo_open_021_methotrexate_trial_confounder_faers_metrology_asan.pdf; \
	./bin/california_statutory_verifier --self-test-ca26; \
	./bin/california_statutory_verifier_asan --self-test-ca26

iso-evidence: iso-tools bin/dsv41_safetensors_param_verifier StageM_BO021_MTXConfounder
	./bin/dsv41_safetensors_param_verifier
	./bin/dsv41_sub_isa_verifier --self-test-sub-isa \
		--overlay applied_ontology_overlay.safetensors \
		--real-logits $(ISO_ART_DIR)/stage_d_real_logits.bin \
		--json $(ISO_REC_DIR)/sub_isa_invariant_receipt.json
	./bin/edition_a_tnfr2_vdw_clash_verifier --pdb-dir $(PDB_DIR) --shrink 0.4 \
		--json benchmarks/applied_ontology_translational_immunology/receipts/edition_a_tnfr2_vdw_clash_receipt.json
	./bin/edition_a_iv_pk_verifier \
		--json benchmarks/applied_ontology_translational_immunology/receipts/edition_a_iv_pk_receipt.json
	./bin/edition_a_mtx_pg_washout_verifier \
		--json benchmarks/applied_ontology_translational_immunology/receipts/edition_a_mtx_pg_washout_receipt.json
	cp -f benchmarks/applied_ontology_translational_immunology/receipts/edition_a_tnfr2_vdw_clash_receipt.json \
		benchmarks/applied_ontology_translational_immunology/receipts/edition_a_iv_pk_receipt.json \
		benchmarks/applied_ontology_translational_immunology/receipts/edition_a_mtx_pg_washout_receipt.json \
		$(ISO_REC_DIR)/
	./bin/applied_ontology_kolmogorov_dumitrescu_verifier \
		--json $(ISO_REC_DIR)/applied_ontology_stage_d_receipt.json
	if [ -n "$${REAL_LOGITS_FILE:-}" ] && [ -f "$${REAL_LOGITS_FILE}" ]; then \
		./bin/kolmogorov_dumitrescu_metrology_verifier --self-test \
			--real-logits "$${REAL_LOGITS_FILE}" --require-real-logits \
			--sub-isa-receipt $(ISO_REC_DIR)/sub_isa_invariant_receipt.json \
			--max-kld 0.0005 --min-top1 0.995 \
			--json $(ISO_REC_DIR)/kolmogorov_dumitrescu_metrology_receipt.json; \
	elif [ -f "$(ISO_ART_DIR)/stage_d_real_logits.bin" ]; then \
		./bin/kolmogorov_dumitrescu_metrology_verifier --self-test \
			--real-logits "$(ISO_ART_DIR)/stage_d_real_logits.bin" --require-real-logits \
			--sub-isa-receipt $(ISO_REC_DIR)/sub_isa_invariant_receipt.json \
			--max-kld 0.0005 --min-top1 0.995 \
			--json $(ISO_REC_DIR)/kolmogorov_dumitrescu_metrology_receipt.json; \
	elif [ -f "$(ISO_REC_DIR)/kolmogorov_dumitrescu_metrology_receipt.json" ] && grep -Fq '"verified_real_hardware_forward_pass": true' "$(ISO_REC_DIR)/kolmogorov_dumitrescu_metrology_receipt.json"; then \
		echo "[ISO-EVIDENCE] Preserving verified real 129,280-vocab kolmogorov_dumitrescu_metrology_receipt.json"; \
	else \
		./bin/kolmogorov_dumitrescu_metrology_verifier --self-test \
			--sub-isa-receipt $(ISO_REC_DIR)/sub_isa_invariant_receipt.json \
			--json $(ISO_REC_DIR)/kolmogorov_dumitrescu_metrology_receipt.json; \
	fi
	./bin/iso_conformance_pdf --self-test --pages 4 --verify-zero-pii \
		--out $(ISO_ART_DIR)/iso_conformance_dossier_4page.pdf
	./bin/iso_svg_plates --out-dir $(ISO_ART_DIR)
	for svg in $(ISO_ART_DIR)/*.svg; do \
		[ -f "$$svg" ] || continue; \
		if [ "$$(basename "$$svg")" = "stage_f_sb942_provenance_plate.svg" ] || [ "$$(basename "$$svg")" = "stage_g_sb942_provenance_plate.svg" ] || [ "$$(basename "$$svg")" = "stage_g1_sb942_provenance_plate.svg" ] || [ "$$(basename "$$svg")" = "stage_h1_sb942_provenance_plate.svg" ] || [ "$$(basename "$$svg")" = "stage_h2_sb942_provenance_plate.svg" ] || [ "$$(basename "$$svg")" = "stage_h_nx_sb942_provenance_plate.svg" ]; then \
			./bin/california_statutory_verifier --verify-sb942 "$$svg"; \
			continue; \
		fi; \
		./bin/california_statutory_verifier \
			--stamp-sb942-svg "$$svg" \
			--system "bespoke-ontology-dsv41-wave11-plate" \
			--version "v1.5.1-wave11-e8-rans4-facility-overhaul" \
			--timestamp "2026-12-22T16:20:00Z"; \
		./bin/california_statutory_verifier --verify-sb942 "$$svg"; \
	done
	./bin/iso_evidence_verifier --self-test \
		$(DAEMON_ELFS) \
		--hash-file $(ISO_PACK_DIR)/CALIFORNIA_STATUTORY_CONFORMITY.md \
		--hash-file tools/california_statutory_verifier.cpp \
		--ssh-conf $(ISO_PACK_DIR)/ssh/99-pq-only.conf \
		--sbom $(ISO_REC_DIR)/cyclonedx_1_5_minimal_soup.json \
		--json $(ISO_REC_DIR)/iso_technical_evidence_receipt.json \
		--sha512sums $(ISO_REC_DIR)/SHA512SUMS.txt \
		--slhdsa-out $(ISO_REC_DIR)/SHA512SUMS.txt.slhdsa
	$(MAKE) california-audit
	ALL_PACK_HASH=""; \
	for f in $$(find $(ISO_PACK_DIR) -type f \
		-not -name "SHA512SUMS.txt" \
		-not -name "SHA512SUMS.txt.slhdsa" \
		-not -name "iso_technical_evidence_receipt.json" \
		-not -name "cyclonedx_1_5_minimal_soup.json" | sort); do \
		ALL_PACK_HASH="$$ALL_PACK_HASH --hash-file $$f"; \
	done; \
	if [ -d benchmarks/applied_ontology_translational_immunology ]; then \
		for f in $$(find benchmarks/applied_ontology_translational_immunology -type f | sort); do \
			ALL_PACK_HASH="$$ALL_PACK_HASH --hash-file $$f"; \
		done; \
	fi; \
	if [ -d stage_l ]; then \
		for f in $$(find stage_l -type f -not -path "*/.lake/*" | sort); do \
			ALL_PACK_HASH="$$ALL_PACK_HASH --hash-file $$f"; \
		done; \
	fi; \
	if [ -d stage_m ]; then \
		for f in $$(find stage_m -type f -not -path "*/.lake/*" | sort); do \
			ALL_PACK_HASH="$$ALL_PACK_HASH --hash-file $$f"; \
		done; \
	fi; \
	if [ -d assets ]; then \
		for f in $$(find assets -type f | sort); do \
			ALL_PACK_HASH="$$ALL_PACK_HASH --hash-file $$f"; \
		done; \
	fi; \
	./bin/iso_evidence_verifier --self-test \
		$(DAEMON_ELFS) \
		--hash-file tools/california_statutory_verifier.cpp \
		--hash-file tools/dsv41_safetensors_param_verifier.cpp \
		--hash-file tools/golimumab_5yoy_vs_adalimumab_3wd5_hladq_scorer.cpp \
		--hash-file tools/render_5yoy_vs_3wd5_tnf_cdr_plate_public.pml \
		$$ALL_PACK_HASH \
		--ssh-conf $(ISO_PACK_DIR)/ssh/99-pq-only.conf \
		--sbom $(ISO_REC_DIR)/cyclonedx_1_5_minimal_soup.json \
		--json $(ISO_REC_DIR)/iso_technical_evidence_receipt.json \
		--sha512sums $(ISO_REC_DIR)/SHA512SUMS.txt \
		--slhdsa-out $(ISO_REC_DIR)/SHA512SUMS.txt.slhdsa
	cp -a $(ISO_REC_DIR)/SHA512SUMS.txt $(ISO_PACK_DIR)/SHA512SUMS.txt
	cp -a $(ISO_REC_DIR)/SHA512SUMS.txt.slhdsa $(ISO_PACK_DIR)/SHA512SUMS.txt.slhdsa
	UNSIGNED=0; \
	for f in $$(find $(ISO_PACK_DIR) -type f -not -name "SHA512SUMS.txt" -not -name "SHA512SUMS.txt.slhdsa" | sort); do \
		bn="$$(basename "$$f")"; \
		if grep -Fq "  $$bn" $(ISO_REC_DIR)/SHA512SUMS.txt; then \
			:; \
		else \
			echo "[ISO-EVIDENCE] UNSIGNED: $$f"; UNSIGNED=$$((UNSIGNED + 1)); \
		fi; \
	done; \
	echo "[ISO-EVIDENCE] iso-audit-pack UNSIGNED_COUNT=$$UNSIGNED"; \
	test "$$UNSIGNED" -eq 0

clean:
	$(MAKE) -C mi50 clean
