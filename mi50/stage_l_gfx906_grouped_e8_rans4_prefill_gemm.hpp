// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 bespoke ontology (the kitchen)
// Stage L (CA-24, v2.4.0): Zero-Scratch gfx906 CSR-Grouped E8-RANS4 LDS Prefill GEMM
// & Fused Wave64 v_dot2_f32_f16 Decode MoE Fastpath Declarations.
// Zero bang (0x21), zero at (0x40), ScratchSize == 0, zero PCIe RMW atomics.

#pragma once

#include "dsv41_e8_rans4_moe_kernels.hpp"
#include "dsv41_mi50_kernels.hpp"
#include <hip/hip_runtime.h>
#include <cstdint>

namespace dsv41 {

// Device-side CSR token bucketing for [exp_begin, exp_end) (<= 384 experts) emitting
// compact active_experts, csr_offsets, sorted_pairs, d_num_active[0], and optional
// BM=64 E8GroupedTileDesc array + d_num_tiles[0] in < 35 us with 0 scratch bytes.
void launch_stage_l_moe_build_csr(
    const int32_t* d_topk_ids,
    const float* d_topk_weights,
    int32_t* d_active_experts,
    int32_t* d_csr_offsets,
    Mi50RoutedPair* d_sorted_pairs,
    int32_t* d_num_active,
    E8GroupedTileDesc* d_tiles_opt,
    int32_t* d_num_tiles_opt,
    int M,
    int top_k,
    int exp_begin,
    int exp_end,
    hipStream_t stream,
    int sec_begin = 0,
    int sec_end = 0,
    uint64_t* d_sec_hits_opt = nullptr);

// Stage L (CA-24) Pillar 2: Zero-scratch gfx906 CSR-grouped E8-RANS4 -> LDS -> Wave64
// tiled prefill GEMM supporting both Path A (universal exact v_fma_f32) and Path B
// (exact exponent-factored v_dot2_f32_f16 on [e_max - 13, e_max] sub-vectors).
void launch_stage_l_e8_rans4_lds_grouped_gemm(
    const E8Rans4LayerGpu& layer,
    const uint16_t* d_x_bf16,
    const float* d_xa1_opt,
    const float* d_xa3_opt,
    const E8GroupedTileDesc* d_tiles,
    int n_tiles,
    const Mi50RoutedPair* d_sorted_pairs,
    int n_pairs,
    int M,
    uint16_t* d_scratch_gu_f16,
    uint16_t* d_scratch_z_f16,
    float* d_scratch_zb_f32,
    float* d_pair_out_f32,
    const int32_t* d_row_pair_idx,
    const int32_t* d_row_pair_cnt,
    float* d_out_accum_f32,
    bool force_path_a_fma,
    hipStream_t stream,
    hipEvent_t* sub_ev7 = nullptr);

// Stage L (CA-24) Pillar 3: Zero-scratch fused Gate+Up+SwiGLU10 + uint4 v_dot2_f32_f16
// Down decode MoE fastpath for M <= 8 (reads expert weights ONCE across full M=5..8 burst).
void launch_stage_l_e8_decode_fused_moe(
    const E8Rans4LayerGpu& layer,
    const uint16_t* d_x_bf16,
    const int32_t* d_active_experts,
    const int32_t* d_csr_offsets,
    const Mi50RoutedPair* d_sorted_pairs,
    const int32_t* d_num_act_opt,
    int max_act,
    int M,
    uint16_t* d_inter_f16,
    float* d_out_accum_f32,
    float* d_pair_out_f32,
    int32_t* d_row_pair_idx,
    int32_t* d_row_pair_cnt,
    hipStream_t stream);

}  // namespace dsv41
