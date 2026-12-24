// SPDX-License-Identifier: Apache-2.0
#pragma once
// Wave 12 / Stage H2: Zero-Scratch gfx906 4-Wave (256-Thread) Native 4-Bit E8-RANS4 MoE Kernels (v2_wave64_fast).
// Consumes the Wave64 lane-block TP3-zero-split e8_rans4_layer_XX.safetensors format
// (hlut4_tensors_loaded == 0, wht128_tensors_loaded == 0, ScratchSize == 0, 0 atomicAdd, 0 loop barriers):
//   - w1/w3 [2304 x 5120]: chunk_rows = 2  (384 Wave64s = 96 4-wave WGs/MI50 on TP3; 20 8D-blocks/lane)
//   - w2    [5120 x 2304]: chunk_rows = 16, col_tiles = 3 (320 Wave64s = 80 4-wave WGs/MI50 on TP3; 24 8D-blocks/lane)
//   - Lane-local 8-symbol E8 reconstruction (0 __shfl_xor parity!), coalesced [wstep * 64 + lane] GPU refills,
//     shared 4,992 B LDS per 4-wave WG (up to 8 WGs/CU = 32 Wave64s/CU!).

#include "dsv41_mi50_kernels.hpp"
#include <hip/hip_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

namespace dsv41 {

struct E8Rans4ProjGpu {
    uint16_t* d_u_layer_bf16       = nullptr; // [5120, 24] BF16 (shared across layer)
    uint16_t* d_c_coeff_bf16       = nullptr; // [n_exp, n_inter_local, 24] BF16
    uint16_t* d_col_rms_bf16       = nullptr; // [n_exp, cols_local] BF16
    float*    d_row_max_scales     = nullptr; // [n_exp, rows_local] F32
    uint8_t*  d_scales_u8          = nullptr; // [n_exp, rows_local, cols_local/32] U8
    uint8_t*  d_slot_to_sym        = nullptr; // [4096] U8
    uint32_t* d_freq_cum_packed    = nullptr; // [32] U32
    uint32_t* d_init_states        = nullptr; // [n_exp * chunks_per_exp, 64] U32
    uint64_t* d_chunk_word_offsets = nullptr; // [n_exp * chunks_per_exp + 1] U64 (coalesced base in words)
    uint16_t* d_words              = nullptr; // [total_words_coal] U16 ([wstep * 64 + lane] interleaved!)
    int n_experts = 0;
    int rows_local = 0;
    int cols_local = 0;
    int chunk_rows = 2;
    int col_tiles_local = 1;
    int chunks_per_exp = 0;
    size_t gpu_bytes = 0;
};

struct E8Rans4LayerGpu {
    E8Rans4ProjGpu w1;
    E8Rans4ProjGpu w3;
    E8Rans4ProjGpu w2;
    float* d_xa_scratch = nullptr; // [4096, 24] F32 precomputed x_alpha scratch (384 KiB)
    float* d_zb_scratch = nullptr; // [4096, 24] F32 precomputed z_beta scratch (384 KiB)
    int n_experts = 0;
    int n_inter_local = 0;   // 768 (TP3) or 2304 (dev3/dev4)
    int tp_rank = -1;        // 0, 1, 2 for TP3; -1 for unsharded dev3/dev4
    size_t total_gpu_bytes = 0;
    bool active = false;
};

bool load_e8_rans4_layer_to_gpu(
    const std::string& safetensors_path,
    const std::vector<uint16_t>& raw_eids,
    int device_id,
    int tp_rank,
    E8Rans4LayerGpu& out_gpu,
    std::string& err);

void free_e8_rans4_layer_gpu(E8Rans4LayerGpu& gpu, int device_id);

void launch_e8_rans4_moe_grouped(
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

void launch_e8_rans4_unpack_proj_f16(
    const E8Rans4ProjGpu& proj,
    bool right_basis,
    int local_expert_id,
    uint16_t* d_out_f16,
    hipStream_t stream);

void launch_e8_rans4_precompute_x_alpha_gu_f16(
    const uint16_t* d_x_f16,
    const uint16_t* d_u1_bf16,
    const uint16_t* d_u3_bf16,
    float* d_xa1_f32,
    float* d_xa3_f32,
    int n_rows,
    hipStream_t stream);

void launch_e8_rans4_swiglu10_with_lowrank_f16(
    const uint16_t* d_gu_f16,
    const float* d_xa1_f32,
    const float* d_xa3_f32,
    const uint16_t* d_c1_bf16,
    const uint16_t* d_c3_bf16,
    const int32_t* d_eids_opt,
    int single_eid,
    int b_cur,
    int m_pad,
    int N_inter,
    uint16_t* d_z_f16,
    hipStream_t stream);

void launch_e8_rans4_precompute_z_beta_batch_f16(
    const uint16_t* d_z_f16,
    const uint16_t* d_c2_bf16,
    const int32_t* d_eids_opt,
    int single_eid,
    int b_cur,
    int m_pad,
    int N_inter,
    float* d_zb_f32,
    hipStream_t stream);

void launch_e8_rans4_scatter_add_with_lowrank_f16(
    const uint16_t* d_y_f16,
    const float* d_zb_f32,
    const uint16_t* d_u2_bf16,
    const Mi50RoutedPair* d_pairs,
    int p_start,
    int m_e,
    float* d_out_accum_f32,
    hipStream_t stream);

// Milestone 2: Device descriptor for fixed-stride SDMA-streamed E8-RANS4 cold expert projection
// (from 928de41 AnonHugePages nib4 + coset + scales_u8 + sparse uint16 outliers -> < 0.12 ms/expert FP16 unpack!)
struct E8ColdSdmaProjDevice {
    const uint8_t*  d_nib4      = nullptr;
    const uint8_t*  d_scales_u8 = nullptr;
    const uint8_t*  d_coset     = nullptr;
    const float*    d_row_max   = nullptr;
    const uint16_t* d_col_rms   = nullptr;
    const uint32_t* d_out_off   = nullptr;
    const uint16_t* d_out_items = nullptr;
    uint32_t out_base_off       = 0u;
    uint32_t out_count          = 0u;
    int rows                    = 0;
    int cols                    = 0;
    int n_halves                = 1;
    int half_cols               = 2304;
};

void launch_e8_unpacked_nib4_to_f16(
    const E8ColdSdmaProjDevice& proj,
    uint16_t* d_out_f16,
    hipStream_t stream);

} // namespace dsv41
