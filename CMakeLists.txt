cmake_minimum_required(VERSION 3.25)

project(loom
  VERSION 0.0.8
  LANGUAGES C CXX
)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(LOOM_ENABLE_HIP "Enable ROCm/HIP runtime integration" ON)
option(LOOM_ENABLE_FLYDSL_AOT "Build and link FlyDSL AOT kernels" ON)
option(LOOM_BUILD_TESTS "Build C/C++ unit tests" ON)
set(LOOM_TARGET_ARCH "gfx1201" CACHE STRING "Primary AMDGPU architecture for FlyDSL AOT kernels")

set(LOOM_HAS_HIP FALSE)
if(LOOM_ENABLE_HIP)
  if(DEFINED ENV{ROCM_PATH} AND NOT "$ENV{ROCM_PATH}" STREQUAL "")
    set(_eng_hip_hint "$ENV{ROCM_PATH}")
  elseif(DEFINED ENV{HIP_PATH} AND NOT "$ENV{HIP_PATH}" STREQUAL "")
    set(_eng_hip_hint "$ENV{HIP_PATH}")
  endif()

  if(_eng_hip_hint)
    find_package(hip QUIET CONFIG PATHS "${_eng_hip_hint}" NO_DEFAULT_PATH)
  endif()
  if(NOT hip_FOUND)
    find_package(hip QUIET CONFIG)
  endif()

  if(hip_FOUND)
    set(LOOM_HAS_HIP TRUE)
    message(STATUS "HIP enabled: ${hip_DIR}")
  else()
    message(WARNING "LOOM_ENABLE_HIP=ON, but HIP CMake package was not found. Building without HIP runtime.")
  endif()
endif()

add_library(loom_core STATIC
  src/core/types.cpp
  src/core/arena_planner.cpp
  src/opset/opset.cpp
  src/opset/core_v1.cpp
  src/opset/core_v2.cpp
  src/registry/registry.cpp
  src/exec/graph.cpp
  src/exec/executor.cpp
  src/exec/ir_dump.cpp
  src/capi/loom_capi.cpp
)

target_include_directories(loom_core
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

if(MSVC)
  target_compile_options(loom_core PRIVATE /W4 /EHsc)
else()
  target_compile_options(loom_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

target_compile_definitions(loom_core PUBLIC LOOM_VERSION_STRING="${PROJECT_VERSION}-alpha")
if(LOOM_HAS_HIP)
  target_compile_definitions(loom_core PUBLIC LOOM_HAS_HIP=1)
  target_link_libraries(loom_core PUBLIC hip::host)
else()
  target_compile_definitions(loom_core PUBLIC LOOM_HAS_HIP=0)
endif()

add_library(loom_cpu STATIC
  src/cpu/cpu_thread_pool.cpp
  src/cpu/linear_i4_w4a8_avx512.cpp
  src/cpu/linear_i8_w8a8_avx512.cpp
)
target_include_directories(loom_cpu
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(loom_cpu PUBLIC loom_core)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    set_source_files_properties(
      src/cpu/linear_i4_w4a8_avx512.cpp
      src/cpu/linear_i8_w8a8_avx512.cpp
      PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl;-mavx512vnni"
    )
  elseif(MSVC)
    set_source_files_properties(
      src/cpu/linear_i4_w4a8_avx512.cpp
      src/cpu/linear_i8_w8a8_avx512.cpp
      PROPERTIES COMPILE_OPTIONS "/arch:AVX512"
    )
  else()
    message(WARNING "loom_cpu AVX-512 VNNI kernel requires Clang or MSVC; other compilers will fail to build it.")
  endif()
endif()
if(MSVC)
  target_compile_options(loom_cpu PRIVATE /W4 /EHsc)
else()
  target_compile_options(loom_cpu PRIVATE -Wall -Wextra -Wpedantic)
endif()

set(LOOM_HAS_FLYDSL_AOT FALSE)
if(LOOM_HAS_HIP AND LOOM_ENABLE_FLYDSL_AOT)
  set(LOOM_AOT_DIR "${CMAKE_CURRENT_BINARY_DIR}/aot/${LOOM_TARGET_ARCH}")
  set(LOOM_AOT_MANIFEST "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flydsl/manifest.json")
  set(LOOM_AOT_REG_CPP "${LOOM_AOT_DIR}/register_kernels_${LOOM_TARGET_ARCH}.cpp")
  set(LOOM_AOT_REG_HPP "${LOOM_AOT_DIR}/register_kernels_${LOOM_TARGET_ARCH}.hpp")

  set(LOOM_AOT_KERNEL_IDS
    flydsl_copy_fp32
    flydsl_copy_fp16
    flydsl_copy_bf16
    flydsl_add_fp32
    flydsl_add_fp16
    flydsl_add_bf16
    flydsl_mul_fp32
    flydsl_mul_bf16
    flydsl_silu_mul_fp32
    flydsl_silu_mul_bf16
    flydsl_argmax_bf16
    flydsl_rmsnorm_fp32
    flydsl_rmsnorm_fp16
    flydsl_rmsnorm_bf16
    flydsl_linear_fp32
    flydsl_linear_fp32_tiled
    flydsl_linear_bf16
    flydsl_linear_bf16_wmma
    flydsl_linear_bf16_wmma_128
    flydsl_linear_bf16_wmma_small
    flydsl_linear_bf16_wmma_m16
    flydsl_linear_bf16_wmma_dory2_down
    flydsl_linear_bf16_wmma_dory2_up
    flydsl_dory2_adapter_down_wmma
    flydsl_dory2_adapter_up_wmma
    flydsl_rope_fp32
    flydsl_rope_bf16
    flydsl_sdpa_fp32
    flydsl_sdpa_bf16
    flydsl_sdpa_bf16_gqa128
    flydsl_loom_decode_splitk_bf16
    flydsl_loom_decode_splitk_g4_bf16
    flydsl_loom_decode_splitk_g3_bf16
    flydsl_loom_decode_combine_bf16
    flydsl_loom_prefill_kv_stats_bf16
    flydsl_loom_prefill_kv_pack_bf16
    flydsl_loom_prefill_i8_bf16
    flydsl_kv_append_fp32
    flydsl_kv_append_fp16
    flydsl_kv_append_bf16
    flydsl_embedding_fp32
    flydsl_embedding_fp16
    flydsl_embedding_bf16
    flydsl_rope_kv_append_fp32
    flydsl_rope_kv_append_bf16
    flydsl_rope_kv_append_i8_bf16
    flydsl_kv_append_i8_bf16
    flydsl_loom_decode_i8_splitk_bf16
    flydsl_loom_decode_i8_splitk_g4_bf16
    flydsl_loom_decode_i8_splitk_g3_bf16
    flydsl_loom_prefill_kv_stats_i8_bf16
    flydsl_loom_prefill_kv_pack_i8_bf16
    flydsl_act_rwht_quant_a8_g_bf16
    flydsl_act_rwht_quant_a8_pt_bf16
    flydsl_act_rwht_quant_a8_pt_nosum_bf16
    flydsl_act_rwht_quant_a8_pt_reg4_bf16
    flydsl_act_rwht_quant_a8_pt_reg16_bf16
    flydsl_act_rwht_quant_a8_pt_reg32_bf16
    flydsl_rmsnorm_rwht_quant_a8_bf16
    flydsl_rmsnorm_bf16_rwht_quant_a8_bf16
    flydsl_add_rmsnorm_rwht_quant_a8_bf16
    flydsl_add_rmsnorm_bf16_rwht_quant_a8_bf16
    flydsl_linear_i4_w4a8_gemv_bf16
    flydsl_linear_i4_w4a8_gemv_pc_pt_r2_bf16
    flydsl_linear_i4_w4a8_gemv_pc_pt_r1_bf16
    flydsl_linear_i4_w4a8_gemv_pc_a128_bf16
    flydsl_linear_i4_w4a8_gemv_g32_a128_r2_bf16
    flydsl_linear_i4_w4a8_gemv_g32_a128_bf16
    flydsl_linear_i4_w4a8_gemv_g32_a32_bf16
    flydsl_linear_i4_w4a8_qkv_bf16
    flydsl_linear_i4_w4a8_qkv_pc_pt_bf16
    flydsl_linear_i4_w4a8_qkv_pc_a128_bf16
    flydsl_linear_i4_w4a8_qkv_g32_a128_bf16
    flydsl_linear_i4_w4a8_qkv_g32_a32_bf16
    flydsl_linear_i4_w4a8_gu_silu_bf16
    flydsl_linear_i4_w4a8_gu_silu_pc_pt_bf16
    flydsl_linear_i4_w4a8_gu_silu_pc_a128_bf16
    flydsl_linear_i4_w4a8_gu_silu_g32_a128_bf16
    flydsl_linear_i4_w4a8_gu_silu_g32_a32_bf16
    flydsl_linear_i4_w4a8_gu_silu_q8_g32_a128_bf16
    flydsl_linear_i4_w4a8_gu_silu_q8_g32_a32_bf16
    flydsl_linear_i4_w4a8_gu_silu_q8_pc_a128_bf16
    flydsl_linear_i4_w4a8_wmma_bf16
    flydsl_linear_i4_w4a8_wmma_pc_pt_bf16
    flydsl_linear_i4_w4a8_wmma_pc_a128_bf16
    flydsl_linear_i4_w4a8_wmma_g32_a128_bf16
    flydsl_linear_i4_w4a8_wmma_g32_a32_bf16
    flydsl_linear_i8_w8a8_gemv_bf16
    flydsl_linear_i8_w8a8_mt8_u2_bf16
    flydsl_linear_i8_w8a8_m1_bf16
    flydsl_linear_i8_w8a8_m16_bf16
    flydsl_linear_i8_w8a8_sk8_bf16
    flydsl_linear_i8_w8a8_wmma_bf16
    flydsl_linear_i8_w8a8_wmma_m16_bf16
    flydsl_linear_i8_w8a8_wmma_s_bf16
    flydsl_linear_i8_w8a8_qkv_bf16
    flydsl_linear_i8_w8a8_qkv_m1_bf16
    flydsl_linear_i8_w8a8_qkv_m8_bf16
    flydsl_linear_i8_w8a8_qkv4_bf16
    flydsl_linear_i8_w8a8_qkv_wmma_bf16
    flydsl_linear_i8_w8a8_qkv4_wmma_bf16
    flydsl_linear_i8_w8a8_gu_silu_bf16
    flydsl_linear_i8_w8a8_gu_silu_m1_bf16
    flydsl_linear_i8_w8a8_gu_silu_m8_bf16
    flydsl_linear_i8_w8a8_gu_silu_m16_bf16
    flydsl_linear_i8_w8a8_gu_silu_wmma_m16_bf16
    flydsl_linear_i8_w8a8_coal_r2c1_bf16
    flydsl_markov_i8_w8a8_argmax_part_bf16
    flydsl_markov_i8_w8a8_argmax_final_bf16
    flydsl_split_axis_pair_bf16
    flydsl_split_axis_pair_fp32
    flydsl_split_axis_slice_bf16
    flydsl_split_axis_slice_fp32
    flydsl_sigmoid_mul_bf16
    flydsl_sigmoid_mul_fp32
    flydsl_moe_topk_route_bf16
    flydsl_moe_topk_route_fp32
    flydsl_moe_align_sort_int32
    flydsl_moe_weighted_reduce_bf16
    flydsl_moe_weighted_reduce_fp32
    flydsl_rmsnorm_quant_out_bf16
    flydsl_silu_mul_quant_out_bf16
    flydsl_moe_lin_bf16
    flydsl_moe_lin_i8_preq_bf16
    flydsl_moe_lin_i4_preq_bf16
    flydsl_moe_lin_bf16_wmma_bf16
    flydsl_moe_lin_i8_wmma_bf16
    flydsl_moe_lin_i4_wmma_pc_pt_bf16
    flydsl_moe_lin_i4_wmma_pc_a128_bf16
    flydsl_moe_lin_i4_wmma_g32_a128_bf16
    flydsl_moe_lin_i4_wmma_g32_a32_bf16
    flydsl_moe_i4_gu_q8_g32_a128_bf16
    flydsl_moe_i4_gu_q8_g32_a32_bf16
    flydsl_moe_i4_gu_q8_pc_a128_bf16
    flydsl_moe_i4_gu_q8_grp_g32_a128_bf16
    flydsl_moe_i4_gu_q8_grp_g32_a32_bf16
    flydsl_moe_i4_gu_q8_grp_pc_a128_bf16
    flydsl_moe_i4_down_g32_a128_bf16
    flydsl_moe_i4_down_g32_a32_bf16
    flydsl_moe_i4_down_pc_a128_bf16
    flydsl_moe_i4_down_pc_pt_bf16
    flydsl_moe_i4_down_grp_g32_a128_bf16
    flydsl_moe_i4_down_grp_g32_a32_bf16
    flydsl_moe_i4_down_grp_pc_a128_bf16
    flydsl_moe_i4_down_grp_pc_pt_bf16
    flydsl_moe_i4_gu_q8_wmma_g32_a128_bf16
    flydsl_moe_i4_gu_q8_wmma_pc_a128_bf16
    flydsl_moe_i4_down_wmma_g32_a128_bf16
    flydsl_moe_i4_down_wmma_g32_a32_bf16
    flydsl_moe_i4_down_wmma_pc_a128_bf16
    flydsl_moe_i4_down_wmma_pc_pt_bf16
    flydsl_moe_i4_down_reduce_bf16
    flydsl_rmsnorm_mixed_bf16
    flydsl_rmsnorm_mixed_quant_a8_bf16
    flydsl_rmsnorm_mixed_quant_a8_out_bf16
    flydsl_affine_scale_bf16
    flydsl_residual_merge_bf16
    flydsl_residual_merge_bf16out_bf16
    flydsl_residual_rmsnorm_quant_a8_bf16
    flydsl_residual_rmsnorm_quant_a8_out_bf16
    flydsl_sdpa_kv_bf16
    flydsl_sdpa_kv_tiled_bf16
    flydsl_sdpa_kv_i8_tiled_bf16
    flydsl_sdpa_kv_i8_wmma_bf16
    flydsl_sdpa_kv_splitk_g4_bf16
    flydsl_sdpa_kv_wmma_bf16
    flydsl_sdpa_kv_sf_bf16
    flydsl_sdpa_kv_sf_wmma_bf16
    flydsl_sdpa_kv_sf_wmma_i8_bf16
    flydsl_cca_bf16
    flydsl_cca_state_bf16
    flydsl_zaya_router_down_bf16
    flydsl_zaya_router_down_m4_bf16
    flydsl_zaya_router_down_m16_bf16
    flydsl_zaya_router_bf16
    flydsl_zaya_router_m_bf16
    flydsl_moe_gu_bf16
    flydsl_moe_down_bf16
    flydsl_moe_gu_i8_bf16
    flydsl_moe_down_i8_bf16
    flydsl_moe_down_i8_fused_bf16
    flydsl_moe_gu_i8_wmma_bf16
    flydsl_moe_gu_i8_wmma_small_bf16
    flydsl_moe_down_i8_wmma_bf16
    flydsl_moe_down_i8_wmma_small_bf16
    flydsl_expert_copy_batch_i32
    flydsl_expert_page_plan_i32
    flydsl_les_tap_f32
    flydsl_expert_page_plan_les_i32
    flydsl_moe_nvfp4_w13_silu_bf16
    flydsl_moe_nvfp4_w13_silu_packed_bf16
    flydsl_moe_nvfp4_w2_reduce_bf16
    flydsl_moe_nvfp4_w2_reduce_packed_bf16
    flydsl_moe_build_tiles_int32
    flydsl_moe_nvfp4_w13_silu_wmma_bf16
    flydsl_moe_nvfp4_w13_silu_wmma_packed_bf16
    flydsl_moe_nvfp4_w13_silu_wmma_small_bf16
    flydsl_moe_nvfp4_w13_silu_wmma_small_packed_bf16
    flydsl_moe_nvfp4_w2_wmma_bf16
    flydsl_moe_nvfp4_w2_wmma_packed_bf16
    flydsl_moe_nvfp4_w2_wmma_small_bf16
    flydsl_moe_nvfp4_w2_wmma_small_packed_bf16
    flydsl_moe_nvfp4_w13_silu_fp8_wmma_bf16
    flydsl_moe_nvfp4_w13_silu_fp8_wmma_packed_bf16
    flydsl_moe_nvfp4_w2_fp8_wmma_bf16
    flydsl_moe_nvfp4_w2_fp8_wmma_packed_bf16
    flydsl_inkling_attn_res_fp32
    flydsl_inkling_msg_gate_fp32
    flydsl_inkling_msg_gate_norm_cat_fp32
    flydsl_inkling_msg_gate_down_gemv_bf16
    flydsl_inkling_msg_gate_down_wmma_bf16
    flydsl_inkling_msg_gate_apply_gemv_fp32
    flydsl_inkling_msg_gate_apply_tiled_fp32
    flydsl_inkling_msg_gate_m1_norm_down_fp32
    flydsl_inkling_msg_gate_m1_apply_v4_fp32
    flydsl_inkling_shortconv_static_bf16
    flydsl_inkling_shortconv_dyn_bf16
    flydsl_inkling_norm_clip_bf16
    flydsl_inkling_kv_append_bf16
    flydsl_inkling_kv_append_i8_bf16
    flydsl_inkling_sdpa_bf16
    flydsl_inkling_sdpa_decode_splitk_bf16
    flydsl_inkling_sdpa_decode_splitk_i8_bf16
    flydsl_inkling_sdpa_wmma_bf16
    flydsl_inkling_sdpa_wmma_i8_bf16
    flydsl_inkling_sdpa_combine_bf16
    flydsl_inkling_moe_i8_w13_silu_bf16
    flydsl_inkling_moe_i8_w13_silu_wmma_bf16
    flydsl_inkling_moe_i8_w2_wmma_bf16
    flydsl_inkling_moe_i8_w2_acc_bf16
    flydsl_inkling_moe_i8_w2_reduce_bf16
    flydsl_inkling_softcap_bf16
    flydsl_inkling_cast_f32_bf16
    flydsl_inkling_cast_bf16_f32
    flydsl_inkling_rmsnorm_f32_bf16
    flydsl_inkling_rmsnorm_f32_v4_bf16
    flydsl_inkling_shortconv_m1_res_bf16
    flydsl_inkling_shortconv_m1_nc_static_bf16
    flydsl_inkling_shortconv_m1_nc_dyn_bf16
    flydsl_inkling_router_m1_bf16
    flydsl_lfm3_shortconv_bf16
    flydsl_lfm3_shortconv_tree_bf16
    flydsl_sdpa_kv_tree_bf16
    flydsl_sdpa_kv_tree_g4_bf16
    flydsl_sdpa_kv_tree_splitk_g4_bf16
    flydsl_dflash2_dconv_bf16
    flydsl_dflash2_topk_bf16
    flydsl_dflash2_top2_bf16
    flydsl_dflash2_lattice_bf16
    flydsl_dflash2_tree_bf16
    flydsl_dflash2_gather_rows_bf16
    flydsl_kv_tree_compact_bf16
    flydsl_lfm3_shortconv_commit_bf16
    flydsl_lfm3_shortconv_commit_k3_bf16
    flydsl_layernorm_bf16
    flydsl_bias_gelu_bf16
    flydsl_bias_add_bf16
    flydsl_lfm3_vision_conv2d_bf16
    flydsl_lfm3_audio_shortconv_bf16
    flydsl_dflare_fuse_norm_bf16
    flydsl_dflare_rnn_gates_bf16
    flydsl_dflare_emb_i8_bf16
    flydsl_lfm3_audio_sdpa_bf16
    flydsl_lfm3_shortconv_k3_bf16
    flydsl_sdpa_kv_d64_bf16
    flydsl_loom_decode_d64_splitk_bf16
    flydsl_loom_decode_d64_combine_bf16
    flydsl_sdpa_kv_wmma_d64_bf16
    flydsl_sdpa_kv_wmma_d64_splitk_bf16
    flydsl_dory2_gdp_decode_bf16
    flydsl_dory2_gdp_decode_snap_bf16
    flydsl_dory2_gdp_wy_s0_bf16
    flydsl_dory2_gdp_wy_s1_bf16
    flydsl_dory2_gdp_wy_s2_bf16
    flydsl_dory2_conv1d_silu_k4_dec_bf16
    flydsl_dory2_conv1d_silu_k4_pf_bf16
    flydsl_dory2_conv1d_k4_commit_bf16
    flydsl_dory2_conv1d_silu_k4_vkq_dec_bf16
    flydsl_dory2_conv1d_silu_k4_vkq_snap_bf16
    flydsl_dory2_conv1d_silu_k4_vkq_pf_bf16
    flydsl_dory2_conv1d_k4_vkq_commit_bf16
    flydsl_dory2_gated_rmsnorm_bf16
    flydsl_relu2_bf16
    flydsl_dory2_adaln_bf16
    flydsl_dory2_res_gate_bf16
    flydsl_dory2_mul_vec_bf16
    flydsl_dory2_state_exit_bf16
    flydsl_dory2_adaln_adapter_bf16
    flydsl_relu2_rwht_quant_a8_bf16
    flydsl_lloyd3nz_act_prep_r0_bf16
    flydsl_lloyd3nz_act_prep_r128_bf16
    flydsl_lloyd3nz_act_quant_r0_g32_bf16
    flydsl_lloyd3nz_act_quant_r128_g32_bf16
    flydsl_lloyd3nz_act_quant_r0_g64_bf16
    flydsl_lloyd3nz_act_quant_r128_g64_bf16
    flydsl_lloyd3nz_gemv_g32_bf16
    flydsl_lloyd3nz_gemv_g64_bf16
    flydsl_lloyd3nz_wmma_g32_bf16
    flydsl_lloyd3nz_wmma_g64_bf16
    flydsl_lloyd3nz_wmma_g32_bm128_bf16
    flydsl_lloyd3nz_wmma_g64_bm128_bf16
    flydsl_lloyd3nz_wmma_g32_bm128_bn128_bf16
    flydsl_lloyd3nz_wmma_g64_bm128_bn128_bf16
    flydsl_lloyd3nz_wmma_i8_g32_bf16
    flydsl_lloyd3nz_wmma_i8_g64_bf16
    flydsl_lloyd3nz_wmma_db_g32_bm128_bf16
    flydsl_lloyd3nz_wmma_db_g64_bm128_bf16
    flydsl_lloyd3nz_wmma_db_g32_bm128_bn128_bf16
    flydsl_lloyd3nz_wmma_db_g64_bm128_bn128_bf16
    flydsl_lloyd3nz_wmma_i8_g32_bn128_bf16
    flydsl_lloyd3nz_wmma_i8_g64_bn128_bf16
    flydsl_lloyd3nz_xs_row_max_bf16
    flydsl_lloyd3nz_act_rescale_row_g32_bf16
    flydsl_lloyd3nz_wmma_i8_row_g32_bn128_bf16
    flydsl_lloyd3nz_wmma_db_g32_bm128_bn128_r4x2_bf16
    flydsl_lloyd3nz_wmma_db_g64_bm128_bn128_r4x2_bf16
    flydsl_lloyd3nz_wmma_m16_g32_bf16
    flydsl_lloyd3nz_wmma_m32_g32_bf16
    flydsl_lloyd3nz_rmsnorm_act_prep_r0_bf16
    flydsl_lloyd3nz_rmsnorm_act_prep_r128_bf16
    flydsl_lloyd3nz_qkv_g32_bf16
    flydsl_lloyd3nz_qkv_g64_bf16
    flydsl_lloyd3nz_qkv_wmma_g32_bf16
    flydsl_lloyd3nz_qkv_wmma_g64_bf16
    flydsl_lloyd3nz_moe_act_prep_r0_bf16
    flydsl_lloyd3nz_moe_act_prep_r128_bf16
    flydsl_lloyd3nz_moe_w13_silu_g32_bf16
    flydsl_lloyd3nz_moe_w13_silu_g64_bf16
    flydsl_lloyd3nz_moe_w13_silu_prep_g32_r0_bf16
    flydsl_lloyd3nz_moe_w13_silu_prep_g32_r128_bf16
    flydsl_lloyd3nz_moe_w13_silu_prep_g64_r0_bf16
    flydsl_lloyd3nz_moe_w13_silu_prep_g64_r128_bf16
    flydsl_lloyd3nz_moe_w2_g32_bf16
    flydsl_lloyd3nz_moe_w2_g64_bf16
    flydsl_lloyd3nz_moe_w13_silu_prep_grouped_g32_r0_bf16
    flydsl_lloyd3nz_moe_w13_silu_prep_grouped_g32_r128_bf16
    flydsl_lloyd3nz_moe_w13_silu_prep_grouped_g64_r0_bf16
    flydsl_lloyd3nz_moe_w13_silu_prep_grouped_g64_r128_bf16
    flydsl_lloyd3nz_moe_w2_grouped_g32_bf16
    flydsl_lloyd3nz_moe_w2_grouped_g64_bf16
    flydsl_lloyd3nz_moe_w13_silu_prep_grouped_g32_r0_bm32_bf16
    flydsl_lloyd3nz_moe_w13_silu_prep_grouped_g32_r128_bm32_bf16
    flydsl_lloyd3nz_moe_w13_silu_prep_grouped_g64_r0_bm32_bf16
    flydsl_lloyd3nz_moe_w13_silu_prep_grouped_g64_r128_bm32_bf16
    flydsl_lloyd3nz_moe_w2_grouped_g32_bm32_bf16
    flydsl_lloyd3nz_moe_w2_grouped_g64_bm32_bf16
  )

  if(WIN32)
    set(_loom_obj_ext ".obj")
    set(_loom_venv_py "${CMAKE_CURRENT_SOURCE_DIR}/.venv/Scripts/python.exe")
  else()
    set(_loom_obj_ext ".o")
    set(_loom_venv_py "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python")
  endif()

  set(LOOM_AOT_OBJS "")
  set(LOOM_AOT_HDRS "")
  foreach(_kid IN LISTS LOOM_AOT_KERNEL_IDS)
    list(APPEND LOOM_AOT_OBJS "${LOOM_AOT_DIR}/${_kid}${_loom_obj_ext}")
    list(APPEND LOOM_AOT_HDRS "${LOOM_AOT_DIR}/${_kid}.h")
  endforeach()

  if(EXISTS "${_loom_venv_py}")
    set(LOOM_HAS_FLYDSL_AOT TRUE)
    set(LOOM_DISPATCH_V2 "${CMAKE_CURRENT_SOURCE_DIR}/tuning/${LOOM_TARGET_ARCH}/dispatch_v2.json")
    set(LOOM_DISPATCH_V1 "${CMAKE_CURRENT_SOURCE_DIR}/tuning/${LOOM_TARGET_ARCH}/dispatch_v1.json")
    if(EXISTS "${LOOM_DISPATCH_V2}")
      set(LOOM_DISPATCH_FILE "${LOOM_DISPATCH_V2}")
    else()
      set(LOOM_DISPATCH_FILE "${LOOM_DISPATCH_V1}")
    endif()
    set(_loom_dispatch_args "")
    set(_loom_dispatch_deps "")
    if(EXISTS "${LOOM_DISPATCH_FILE}")
      set(_loom_dispatch_args --dispatch "${LOOM_DISPATCH_FILE}")
      set(_loom_dispatch_deps "${LOOM_DISPATCH_FILE}")
    endif()
    add_custom_command(
      OUTPUT ${LOOM_AOT_OBJS} ${LOOM_AOT_HDRS} ${LOOM_AOT_REG_CPP} ${LOOM_AOT_REG_HPP}
      COMMAND "${_loom_venv_py}"
        "${CMAKE_CURRENT_SOURCE_DIR}/tools/compile_aot.py"
        --manifest "${LOOM_AOT_MANIFEST}"
        --out-dir "${LOOM_AOT_DIR}"
        --arch "${LOOM_TARGET_ARCH}"
        ${_loom_dispatch_args}
      DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/tools/compile_aot.py"
        "${LOOM_AOT_MANIFEST}"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flydsl/core_v1_kernels.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flydsl/loom_decode.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flydsl/loom_prefill_i8.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flydsl/kv_cache.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flydsl/embedding.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flydsl/rope_kv.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flydsl/kv_i8.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flydsl/linear_i4_w4a8.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flydsl/linear_i8_w8a8.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flydsl/moe_v2.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flydsl/moe_mix.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flydsl/zaya.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flydsl/vision_v2.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flydsl/audio_v2.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flydsl/dflare.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flydsl/expert_copy.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flydsl/expert_page.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flydsl/expert_les.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flydsl/nvfp4.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flydsl/nvfp4_wmma.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flydsl/nvfp4_fp8_wmma.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flydsl/nvfp4_scale.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flydsl/inkling.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flydsl/inkling_i8_wmma.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flydsl/inkling_msg_gate.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flydsl/inkling_sdpa.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flydsl/inkling_kv_i8.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flydsl/inkling_decode_opt.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flydsl/lfm3.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flydsl/sdpa_d64.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flydsl/dflash2.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flydsl/dory2_gdp.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flydsl/dory2_ops.py"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flydsl/lloyd3nz.py"
        ${_loom_dispatch_deps}
      COMMENT "Compiling FlyDSL AOT kernels for ${LOOM_TARGET_ARCH}"
      VERBATIM
    )
    set_source_files_properties(${LOOM_AOT_OBJS} PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
    set_source_files_properties(${LOOM_AOT_REG_CPP} PROPERTIES GENERATED TRUE)

    add_library(loom_flydsl_kernels STATIC
      ${LOOM_AOT_REG_CPP}
      ${LOOM_AOT_OBJS}
    )
    target_include_directories(loom_flydsl_kernels PUBLIC "${LOOM_AOT_DIR}")
    target_link_libraries(loom_flydsl_kernels PUBLIC loom_core hip::host)
  else()
    message(WARNING "LOOM_ENABLE_FLYDSL_AOT=ON, but ${_loom_venv_py} not found; skipping AOT target.")
  endif()
endif()

add_library(loom_io STATIC
  src/io/safetensors.cpp
  src/io/loom_container.cpp
  src/io/loom_quant.cpp
)
target_include_directories(loom_io PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(loom_io PUBLIC loom_core)
if(LOOM_HAS_HIP)
  target_link_libraries(loom_io PUBLIC hip::host)
endif()
if(MSVC)
  target_compile_options(loom_io PRIVATE /W4 /EHsc)
else()
  target_compile_options(loom_io PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_library(loom_text STATIC
  src/text/tokenizer.cpp
  src/text/sampler.cpp
  src/text/sampler_presets.cpp
  src/text/stream_parser.cpp
  src/text/chat_template.cpp
  src/text/unicode_tables.cpp
)
target_include_directories(loom_text
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(loom_text PUBLIC loom_core)
if(MSVC)
  target_compile_options(loom_text PRIVATE /W4 /EHsc)
else()
  target_compile_options(loom_text PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(loom_pack tools/loom_pack.cpp tools/loom_calibrate.cpp)
target_link_libraries(loom_pack PRIVATE loom_io loom_text loom_core)
if(LOOM_HAS_HIP AND LOOM_HAS_FLYDSL_AOT)
  target_link_libraries(loom_pack PRIVATE loom_flydsl_kernels hip::host)
  target_include_directories(loom_pack PRIVATE ${LOOM_AOT_DIR})
  target_compile_definitions(loom_pack PRIVATE LOOM_HAS_FLYDSL_AOT=1)
else()
  target_compile_definitions(loom_pack PRIVATE LOOM_HAS_FLYDSL_AOT=0)
endif()
if(MSVC)
  target_compile_options(loom_pack PRIVATE /W4 /EHsc)
else()
  target_compile_options(loom_pack PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(loom_pack_inkling tools/loom_pack_inkling.cpp)
target_link_libraries(loom_pack_inkling PRIVATE loom_io loom_core)
if(MSVC)
  target_compile_options(loom_pack_inkling PRIVATE /W4 /EHsc)
else()
  target_compile_options(loom_pack_inkling PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(loom_tokenize tools/loom_tokenize.cpp)
target_link_libraries(loom_tokenize PRIVATE loom_text loom_core)
if(MSVC)
  target_compile_options(loom_tokenize PRIVATE /W4 /EHsc)
else()
  target_compile_options(loom_tokenize PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(loom_inspect tools/loom_inspect.cpp)
target_link_libraries(loom_inspect PRIVATE loom_io loom_core)
if(MSVC)
  target_compile_options(loom_inspect PRIVATE /W4 /EHsc)
else()
  target_compile_options(loom_inspect PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(bench_cpu_w4a8 tools/bench_cpu_w4a8.cpp)
target_link_libraries(bench_cpu_w4a8 PRIVATE loom_cpu)
if(MSVC)
  target_compile_options(bench_cpu_w4a8 PRIVATE /W4 /EHsc)
else()
  target_compile_options(bench_cpu_w4a8 PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(bench_cpu_w8a8 tools/bench_cpu_w8a8.cpp)
target_link_libraries(bench_cpu_w8a8 PRIVATE loom_cpu)
if(MSVC)
  target_compile_options(bench_cpu_w8a8 PRIVATE /W4 /EHsc)
else()
  target_compile_options(bench_cpu_w8a8 PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(LOOM_HAS_HIP)
  add_library(loom_kv STATIC
    src/kv/kv_cache.cpp
  )
  target_include_directories(loom_kv PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(loom_kv PUBLIC loom_core hip::host)
  if(MSVC)
    target_compile_options(loom_kv PRIVATE /W4 /EHsc)
  else()
    target_compile_options(loom_kv PRIVATE -Wall -Wextra -Wpedantic)
  endif()

  add_executable(loom_bench tools/loom_bench.cpp)
  target_link_libraries(loom_bench PRIVATE loom_core hip::host)
endif()

if(LOOM_BUILD_TESTS)
  enable_testing()

  add_executable(test_opset tests/unit/test_opset.cpp)
  target_link_libraries(test_opset PRIVATE loom_core)
  target_include_directories(test_opset PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit)
  add_test(NAME test_opset COMMAND test_opset)

  add_executable(test_planner tests/unit/test_planner.cpp)
  target_link_libraries(test_planner PRIVATE loom_core)
  target_include_directories(test_planner PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit)
  add_test(NAME test_planner COMMAND test_planner)

  add_executable(test_graph_exec tests/unit/test_graph_exec.cpp)
  target_link_libraries(test_graph_exec PRIVATE loom_core)
  target_include_directories(test_graph_exec PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit)
  add_test(NAME test_graph_exec COMMAND test_graph_exec)

  add_executable(test_capi_c tests/unit/test_capi_c.c)
  target_link_libraries(test_capi_c PRIVATE loom_core)
  set_target_properties(test_capi_c PROPERTIES LINKER_LANGUAGE CXX)
  if(MSVC)
    target_compile_options(test_capi_c PRIVATE /W4)
  else()
    target_compile_options(test_capi_c PRIVATE -Wall -Wextra -Wpedantic)
  endif()
  add_test(NAME test_capi_c COMMAND test_capi_c)

  add_executable(test_loom_quant tests/unit/test_loom_quant.cpp)
  target_link_libraries(test_loom_quant PRIVATE loom_io loom_core)
  target_include_directories(test_loom_quant PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit)
  add_test(NAME test_loom_quant COMMAND test_loom_quant)

  add_executable(test_loom_pack_cli tests/unit/test_loom_pack_cli.cpp)
  target_link_libraries(test_loom_pack_cli PRIVATE loom_io loom_core)
  target_include_directories(test_loom_pack_cli PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit)
  add_dependencies(test_loom_pack_cli loom_pack)
  add_test(NAME test_loom_pack_cli COMMAND test_loom_pack_cli $<TARGET_FILE:loom_pack>)

  add_executable(test_tokenizer tests/unit/test_tokenizer.cpp)
  target_link_libraries(test_tokenizer PRIVATE loom_text loom_core)
  target_include_directories(test_tokenizer PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit)
  add_test(NAME test_tokenizer COMMAND test_tokenizer)

  add_executable(test_sampler tests/unit/test_sampler.cpp)
  target_link_libraries(test_sampler PRIVATE loom_text loom_core)
  target_include_directories(test_sampler PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit)
  add_test(NAME test_sampler COMMAND test_sampler)

  add_executable(test_stream_parser tests/unit/test_stream_parser.cpp)
  target_link_libraries(test_stream_parser PRIVATE loom_text loom_core)
  target_include_directories(test_stream_parser PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit)
  add_test(NAME test_stream_parser COMMAND test_stream_parser)

  add_executable(test_chat_template tests/unit/test_chat_template.cpp)
  target_link_libraries(test_chat_template PRIVATE loom_text loom_core)
  target_include_directories(test_chat_template PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit)
  add_test(NAME test_chat_template COMMAND test_chat_template)

  add_executable(test_tier_policy tests/unit/test_tier_policy.cpp)
  target_link_libraries(test_tier_policy PRIVATE loom_core)
  target_include_directories(test_tier_policy PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit)
  add_test(NAME test_tier_policy COMMAND test_tier_policy)

  add_executable(test_cpu_w4a8 tests/unit/test_cpu_w4a8.cpp)
  target_link_libraries(test_cpu_w4a8 PRIVATE loom_cpu)
  target_include_directories(test_cpu_w4a8 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit)
  add_test(NAME test_cpu_w4a8 COMMAND test_cpu_w4a8)

  add_executable(test_cpu_w8a8 tests/unit/test_cpu_w8a8.cpp)
  target_link_libraries(test_cpu_w8a8 PRIVATE loom_cpu)
  target_include_directories(test_cpu_w8a8 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit)
  add_test(NAME test_cpu_w8a8 COMMAND test_cpu_w8a8)

  add_executable(test_lloyd3nz_quant tests/unit/test_lloyd3nz_quant.cpp)
  target_link_libraries(test_lloyd3nz_quant PRIVATE loom_io loom_core)
  target_include_directories(test_lloyd3nz_quant PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit)
  add_test(NAME test_lloyd3nz_quant COMMAND test_lloyd3nz_quant)

  if(LOOM_HAS_FLYDSL_AOT)
    add_executable(test_flydsl_gpu tests/unit/test_flydsl_gpu.cpp)
    target_link_libraries(test_flydsl_gpu PRIVATE loom_flydsl_kernels loom_core hip::host)
    target_include_directories(test_flydsl_gpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit)
    add_test(NAME test_flydsl_gpu COMMAND test_flydsl_gpu)

    add_executable(test_block_gpu tests/unit/test_block_gpu.cpp)
    target_link_libraries(test_block_gpu PRIVATE loom_flydsl_kernels loom_core hip::host)
    target_include_directories(test_block_gpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit)
    add_test(NAME test_block_gpu COMMAND test_block_gpu)

    add_executable(test_loom_decode tests/unit/test_loom_decode.cpp)
    target_link_libraries(test_loom_decode PRIVATE loom_flydsl_kernels loom_core hip::host)
    target_include_directories(test_loom_decode PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit)
    add_test(NAME test_loom_decode COMMAND test_loom_decode)

    add_executable(test_loom_prefill tests/unit/test_loom_prefill.cpp)
    target_link_libraries(test_loom_prefill PRIVATE loom_flydsl_kernels loom_core hip::host)
    target_include_directories(test_loom_prefill PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit)
    add_test(NAME test_loom_prefill COMMAND test_loom_prefill)

    add_executable(test_kv_cache tests/unit/test_kv_cache.cpp)
    target_link_libraries(test_kv_cache PRIVATE loom_kv loom_flydsl_kernels loom_core hip::host)
    target_include_directories(test_kv_cache PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit)
    add_test(NAME test_kv_cache COMMAND test_kv_cache)

    add_executable(test_kv_i8 tests/unit/test_kv_i8.cpp)
    target_link_libraries(test_kv_i8 PRIVATE loom_kv loom_flydsl_kernels loom_core hip::host)
    target_include_directories(test_kv_i8 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit)
    add_test(NAME test_kv_i8 COMMAND test_kv_i8)

    add_executable(test_linear_i4_w4a8 tests/unit/test_linear_i4_w4a8.cpp)
    target_link_libraries(test_linear_i4_w4a8 PRIVATE loom_flydsl_kernels loom_core hip::host)
    target_include_directories(test_linear_i4_w4a8 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit)
    add_test(NAME test_linear_i4_w4a8 COMMAND test_linear_i4_w4a8)

    add_executable(test_linear_i8_w8a8 tests/unit/test_linear_i8_w8a8.cpp)
    target_link_libraries(test_linear_i8_w8a8 PRIVATE loom_flydsl_kernels loom_core hip::host)
    target_include_directories(test_linear_i8_w8a8 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit)
    add_test(NAME test_linear_i8_w8a8 COMMAND test_linear_i8_w8a8)

    add_executable(test_moe_v2 tests/unit/test_moe_v2.cpp)
    target_link_libraries(test_moe_v2 PRIVATE loom_flydsl_kernels loom_core hip::host)
    target_include_directories(test_moe_v2 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit)
    add_test(NAME test_moe_v2 COMMAND test_moe_v2)

    add_executable(test_dflash_gpu tests/unit/test_dflash_gpu.cpp)
    target_link_libraries(test_dflash_gpu PRIVATE loom_flydsl_kernels loom_core hip::host)
    target_include_directories(test_dflash_gpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit)
    add_test(NAME test_dflash_gpu COMMAND test_dflash_gpu)

    add_executable(test_dflash2_gpu tests/unit/test_dflash2_gpu.cpp)
    target_link_libraries(test_dflash2_gpu PRIVATE loom_flydsl_kernels loom_core hip::host)
    target_include_directories(test_dflash2_gpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit)
    add_test(NAME test_dflash2_gpu COMMAND test_dflash2_gpu)

    add_executable(test_dory2_gdp tests/unit/test_dory2_gdp.cpp)
    target_link_libraries(test_dory2_gdp PRIVATE loom_flydsl_kernels loom_core hip::host)
    target_include_directories(test_dory2_gdp PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit)
    add_test(NAME test_dory2_gdp COMMAND test_dory2_gdp)

    add_executable(test_dory2_ops tests/unit/test_dory2_ops.cpp)
    target_link_libraries(test_dory2_ops PRIVATE loom_flydsl_kernels loom_core hip::host)
    target_include_directories(test_dory2_ops PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit)
    add_test(NAME test_dory2_ops COMMAND test_dory2_ops)

    add_executable(test_dory2_sdpa_g3 tests/unit/test_dory2_sdpa_g3.cpp)
    target_link_libraries(test_dory2_sdpa_g3 PRIVATE loom_flydsl_kernels loom_core hip::host)
    target_include_directories(test_dory2_sdpa_g3 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit)
    add_test(NAME test_dory2_sdpa_g3 COMMAND test_dory2_sdpa_g3)

    add_executable(bench_attn tools/bench_attn.cpp)
    target_link_libraries(bench_attn PRIVATE loom_flydsl_kernels loom_core hip::host)

    add_executable(test_lfm3_vision tests/unit/test_lfm3_vision.cpp)
    target_link_libraries(test_lfm3_vision PRIVATE loom_engine loom_flydsl_kernels loom_core hip::host)
    target_include_directories(test_lfm3_vision PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit)
    add_test(NAME test_lfm3_vision COMMAND test_lfm3_vision)

    add_executable(test_lfm3_audio tests/unit/test_lfm3_audio.cpp)
    target_link_libraries(test_lfm3_audio PRIVATE loom_engine loom_flydsl_kernels loom_core hip::host)
    target_include_directories(test_lfm3_audio PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit)
    add_test(NAME test_lfm3_audio COMMAND test_lfm3_audio)

    add_executable(test_lfm3_audio_out tests/unit/test_lfm3_audio_out.cpp)
    target_link_libraries(test_lfm3_audio_out PRIVATE loom_engine loom_flydsl_kernels loom_core hip::host)
    target_include_directories(test_lfm3_audio_out PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit)
    add_test(NAME test_lfm3_audio_out COMMAND test_lfm3_audio_out)

    add_executable(test_nvfp4 tests/unit/test_nvfp4.cpp)
    target_link_libraries(test_nvfp4 PRIVATE loom_flydsl_kernels loom_core hip::host)
    target_include_directories(test_nvfp4 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit)
    add_test(NAME test_nvfp4 COMMAND test_nvfp4)

    add_executable(test_lloyd3nz tests/unit/test_lloyd3nz.cpp)
    target_link_libraries(test_lloyd3nz PRIVATE loom_io loom_flydsl_kernels loom_core hip::host)
    target_include_directories(test_lloyd3nz PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit)
    add_test(NAME test_lloyd3nz COMMAND test_lloyd3nz)

    add_executable(test_loom_container tests/unit/test_loom_container.cpp)
    target_link_libraries(test_loom_container PRIVATE loom_io loom_core hip::host)
    target_include_directories(test_loom_container PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit)
    add_test(NAME test_loom_container COMMAND test_loom_container)

    add_library(loom_engine STATIC
      src/runtime/engine.cpp
      src/runtime/expert_tier.cpp
      src/runtime/lfm3_vision.cpp
      src/runtime/lfm3_audio.cpp
      src/runtime/lfm3_audio_out.cpp
    )
    target_include_directories(loom_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(loom_engine PUBLIC loom_text loom_io loom_kv loom_flydsl_kernels loom_cpu loom_core hip::host)
    if(MSVC)
      target_compile_options(loom_engine PRIVATE /W4 /EHsc)
    else()
      target_compile_options(loom_engine PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    add_executable(loom_run tools/loom_run.cpp)
    target_link_libraries(loom_run PRIVATE loom_engine)
    if(MSVC)
      target_compile_options(loom_run PRIVATE /W4 /EHsc)
    else()
      target_compile_options(loom_run PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    add_executable(test_engine_session tests/unit/test_engine_session.cpp)
    target_link_libraries(test_engine_session PRIVATE loom_engine)
    target_include_directories(test_engine_session PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/unit)
    add_test(NAME test_engine_session COMMAND test_engine_session)

    add_executable(loom_serve tools/loom_serve.cpp)
    target_include_directories(loom_serve PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(loom_serve PRIVATE loom_engine)
    if(WIN32)
      target_link_libraries(loom_serve PRIVATE ws2_32)
    endif()
    if(MSVC)
      target_compile_options(loom_serve PRIVATE /W4 /EHsc)
    else()
      target_compile_options(loom_serve PRIVATE -Wall -Wextra -Wpedantic)
    endif()
  endif()
endif()
