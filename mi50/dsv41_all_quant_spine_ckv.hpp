// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 bespoke ontology (the kitchen)
//
// Wave 15 (CA-25): All-Quant Matched Two-Sided Dumitrescu SO(d) + E8-RANS4
// Spine Matrix Storage & Zero-Scratch gfx906 HIP Kernels + SO(512) c_kv
// Spectral-Ordered E8 / 2E8 (1 + 120 + 135 = 256) POVM Radix Extractor.
//
// Zero-bang policy: intentionally contains zero 0x21 or 0x40 bytes.

#pragma once

#include "dsv41_engram_e8_rans4_format.hpp"
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace dsv41 {

struct E8Rans4DenseMatrixGpu {
    uint32_t* d_d8_words  = nullptr;  // [rows, cols / 8] packed D8 coset words
    uint8_t*  d_scales_u8 = nullptr;  // [rows, cols / 32] per-32-col quantized scales
    float*    d_row_max   = nullptr;  // [rows] per-row max scale
    uint16_t* d_col_rms   = nullptr;  // [cols] BF16 per-column RMS / Dumitrescu scale
    uint32_t* d_out_off   = nullptr;  // [rows + 1] sparse outlier CSR offsets (optional)
    uint16_t* d_out_items = nullptr;  // [total_outliers] packed (code<<13 | col)
    int rows = 0;
    int cols = 0;
    uint32_t total_outliers = 0u;
    size_t hbm_bytes = 0u;
    bool active = false;
};

// Load one E8-RANS4 dense matrix (prefix + ".d8_words", ".scales_u8", ".row_max", ".col_rms",
// and optional ".out_off", ".out_items") from a safetensors file onto current HIP device.
bool load_e8_dense_matrix_to_gpu(
    const std::string& st_path,
    const std::string& prefix,
    E8Rans4DenseMatrixGpu& out,
    std::vector<void*>& device_allocs,
    std::string& err);

// Zero-scratch gfx906 v_dot2_f32_f16 E8-RANS4 dense GEMV/GEMM (M = 1..64 decode & small prefill).
// Computes Y[M, rows] = X[M, cols] * W[rows, cols]^T.
// When write_f32 is true, writes into d_out_f32 (optionally accumulating if accumulate_f32 is true);
// otherwise writes BF16 into d_out_bf16.
void launch_wave15_e8_dense_gemm(
    const E8Rans4DenseMatrixGpu& mat,
    const uint16_t* d_x_bf16,
    uint16_t* d_out_bf16,
    float* d_out_f32,
    int M,
    bool write_f32,
    bool accumulate_f32,
    hipStream_t stream);

// Zero-scratch gfx906 v_dot2_f32_f16 E8-RANS4 grouped wo_a GEMV/GEMM (M = 1..64).
// mat has rows = g_cnt * 1024, cols = 4096.
// For each group g in [0..g_cnt), computes Y[m, g*1024 + r] = dot(X[m, g*4096..+4096], W[g*1024+r, :]).
void launch_wave15_e8_grouped_wo_a(
    const E8Rans4DenseMatrixGpu& mat,
    const uint16_t* d_x_bf16,
    uint16_t* d_out_bf16,
    int M,
    int g_cnt,
    hipStream_t stream);

// Unpack an E8-RANS4 dense matrix [rows, cols] into a row-major FP16 scratch matrix [rows, cols]
// so rocBLAS HHHS (26.5 TFLOP/s v_dot2_f32_f16) can execute M >= 64 prefill GEMMs directly
// without retaining 8-bit/16-bit weights persistently in HBM2.
void launch_wave15_e8_dense_unpack_f16(
    const E8Rans4DenseMatrixGpu& mat,
    uint16_t* d_w_f16_out,
    hipStream_t stream);

// Row-tiled variant unpacking rows [row_begin, row_begin + row_count) into d_w_f16_out [row_count, cols]
// so [25600, 2048] Engram wkv' unpacks in 4 x [6400, 2048] (25.0 MiB) slices with 0 B extra HBM2.
void launch_wave15_e8_dense_unpack_f16_rows(
    const E8Rans4DenseMatrixGpu& mat,
    uint16_t* d_w_f16_out,
    int row_begin,
    int row_count,
    hipStream_t stream);

// Wave 15 Pass 5: Zero-scratch gfx906 6.125 KiB-LDS 4-lane rANS4 unpack of raw DS41EGR4
// Engram packets [M, 8 * 160 B] -> rotated BF16 [M, 2048] (0 FP atomics, 0 -0.0f leaks).
void launch_wave15_engram_rans4_unpack_bf16(
    const uint8_t* d_engram_in_e8,
    const EngramRans4HeadMeta* d_head_meta_8,
    uint16_t* d_engram_out_bf16,
    int M,
    hipStream_t stream);

// Wave 15 legacy: Zero-scratch gfx906 LDS unpack of raw 160 B/row DS41EGK1 Engram packets
// [M, 8 * 160 B] -> rotated BF16 [M, 2048] (0 FP atomics, 0 -0.0f leaks, 2 KiB s_d8_lut).
void launch_wave15_engram_kdk160_unpack_bf16(
    const uint8_t* d_engram_in_e8,
    uint16_t* d_engram_out_bf16,
    int M,
    hipStream_t stream);

// Wave 15 Pass 5: Zero-scratch GPU TP3 O(1) seen_vocab_bitset + ancestor rep_pen + per-row argmax
// (eliminates 4.14-8.27 MB logit D2H for T=0 tree verify and O(N_ctx) cached_tokens scan).
void launch_wave15_tree_rep_pen_and_argmax(
    float* d_logits_part_f32,
    const uint32_t* d_seen_vocab_bits,
    const int32_t* d_anc_toks_flat,
    const uint8_t* d_anc_lens,
    int M_rows,
    int vocab_offset,
    int vocab_rows,
    float rep_pen,
    float* d_out_row_max,
    int32_t* d_out_row_argmax,
    hipStream_t stream);

// Wave 15 Pass 5: Zero-scratch, zero-atomic GPU TP3 distributed softmax sum_exp + tail compaction
// for temperature > 0 Leviathan tree verification (<= 1,024 active tail entries/shard/row).
void launch_wave15_tree_softmax_compact(
    const float* d_logits_part_f32,
    const float* d_global_row_max,
    int M_rows,
    int vocab_offset,
    int vocab_rows,
    float inv_temp,
    double* d_out_sum_exp,
    int32_t* d_out_cand_ids,
    float* d_out_cand_exp,
    uint32_t* d_out_cand_cnt,
    uint32_t* d_out_overflow,
    int max_cands_per_row,
    hipStream_t stream);

// Zero-scratch gfx906 Clamped SwiGLU10 split [M, 2*inter] BF16 -> [M, inter] BF16
// (used between E8-RANS4 shared_experts w13 and w2 without FP8 round-trip).
void launch_wave15_swiglu10_split_bf16(
    const uint16_t* d_gateup_bf16,
    uint16_t* d_out_bf16,
    int M,
    int inter_dim,
    hipStream_t stream);

// Zero-scratch gfx906 kernel applying matched block-8 orthogonal SO(512) conjugation
// and extracting the leading 4-byte E8 / 2E8 (1 + 120 + 135 = 256) POVM/PVM coset
// signature (b_0..b_3) from 512-dim MLA c_kv latent rows.
void launch_wave15_ckv_so512_e8_coset4(
    const uint16_t* d_ckv_bf16,
    uint32_t* d_coset4_out,
    int M,
    hipStream_t stream);

}  // namespace dsv41
