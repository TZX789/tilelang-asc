#pragma once

#if defined(__NPU_ARCH__) && ((__NPU_ARCH__) == 9201 || (__NPU_ARCH__) == 9202)

// ---------------------------------------------------------------------------
// A6 (Ascend 960DT, dav-9201/9202) compatibility layer for the CANN 9.3-style
// Ascend C API emitted by TileLang's Ascend codegen.
//
// The A6 CANN 9.2.0 C API provides the same operations with older signatures:
// mode arguments are plain integer types instead of the 9.3 enums, register
// configuration words are passed packed into a single uint64_t, and the
// L0C->UB / L0C->GM copies take the extra post-processing operands (20/22
// arguments instead of 14/15).  The thin overloads below translate the
// 9.3-style calls into the A6 API so generated kernel source stays identical
// across A5 and A6.
// ---------------------------------------------------------------------------

// A6 pairs each AIC with a single AIV (1:1 core ratio), so the 1:2 launch
// attribute emitted by the shared TileLang codegen is remapped to the physical
// 1:1 group. Kernels for A6 must therefore request one AIV sub-core
// (T.MixedKernel(..., sids=1)) and must not use hardware dual-destination
// copies.
#undef __mix__
#define __mix__(cube, vec) __attribute__((core_ratio(1, 1)))

enum class asc_dual_dst_mode : uint8_t {
  DUAL_DST_DISABLE = 0,
  DUAL_DST_SPLIT_M = 1,
  DUAL_DST_SPLIT_N = 2,
};

enum class asc_unit_flag_mode : uint8_t {
  DISABLE = 0,
  ENABLE_KEEP = 2,
  ENABLE_UPDATE = 3,
};

enum class asc_relu_pre_mode : uint8_t {
  NONE = 0,
  NORMAL = 1,
  SCALAR = 2,
  VECTOR = 3,
};

using asc_quant_mode = QuantMode_t;

// 9.3-style: (matrix_num, dst_nz_n_stride, dst_nz_c0_stride, dst_nz_matrix_stride)
// A6: packed config word for set_mte2_nz_para.
__aicore__ inline void asc_set_gm2l1_nz_para(uint16_t matrix_num, uint16_t dst_nz_n_stride,
                                              uint16_t dst_nz_c0_stride, uint16_t dst_nz_matrix_stride) {
  uint64_t config = (static_cast<uint64_t>(dst_nz_matrix_stride) << 48) |
                    (static_cast<uint64_t>(dst_nz_c0_stride) << 32) |
                    (static_cast<uint64_t>(dst_nz_n_stride) << 16) |
                    static_cast<uint64_t>(matrix_num);
  asc_set_gm2l1_nz_para(config);
}

// 9.3-style: (matrix_num, src_nz_matrix_stride, dst_matrix_stride)
// A6 has no C API wrapper for set_loop3_para, so issue the builtin directly.
__aicore__ inline void asc_set_l0c_copy_nz_para(uint16_t matrix_num, uint16_t src_nz_matrix_stride,
                                                uint32_t dst_matrix_stride) {
  uint64_t config = (static_cast<uint64_t>(dst_matrix_stride) << 32) |
                    (static_cast<uint64_t>(src_nz_matrix_stride) << 16) |
                    static_cast<uint64_t>(matrix_num);
  set_loop3_para(config);
}

// 9.3-style nd2nz/dn2nz take asc_load_l2_cache_mode; A6 takes uint8_t.
template <typename T>
__aicore__ inline void asc_copy_gm2l1_nd2nz(__cbuf__ T* dst, __gm__ T* src, uint64_t src_d_value,
                                             asc_load_l2_cache_mode l2_cache_mode, uint16_t n_value,
                                             uint32_t d_value, uint64_t src_nd_matrix_stride,
                                             bool enable_small_c0) {
  asc_copy_gm2l1_nd2nz(dst, src, src_d_value, static_cast<uint8_t>(l2_cache_mode), n_value, d_value,
                       src_nd_matrix_stride, enable_small_c0);
}

template <typename T>
__aicore__ inline void asc_copy_gm2l1_dn2nz(__cbuf__ T* dst, __gm__ T* src, uint64_t src_d_value,
                                             asc_load_l2_cache_mode l2_cache_mode, uint16_t n_value,
                                             uint32_t d_value, uint64_t src_nd_matrix_stride,
                                             bool enable_small_c0) {
  asc_copy_gm2l1_dn2nz(dst, src, src_d_value, static_cast<uint8_t>(l2_cache_mode), n_value, d_value,
                       src_nd_matrix_stride, enable_small_c0);
}

// 9.3-style L0C->UB (15 args) -> A6 20-arg overload.
// A6 has no dual-destination split: dual_dst_mode and sub_blockid are only
// kept for source compatibility with the A5 codegen and are not forwarded.
#define TL_A6_L0C2UB_OVERLOAD(DST_T, SRC_T)                                                        \
  __aicore__ inline void asc_copy_l0c2ub(                                                          \
      __ubuf__ DST_T* dst, __cc__ SRC_T* src, uint16_t n_size, uint16_t m_size, uint32_t dst_stride, \
      uint16_t src_stride, int8_t sub_blockid, asc_dual_dst_mode dual_dst_mode,                     \
      asc_unit_flag_mode unit_flag_mode, asc_quant_mode quant_pre_mode,                             \
      asc_relu_pre_mode relu_pre_mode, bool enable_channel_split, bool enable_nz2nd,                \
      bool enable_nz2dn, bool enable_clip_relu_pre) {                                               \
    (void)sub_blockid;                                                                              \
    (void)dual_dst_mode;                                                                            \
    asc_copy_l0c2ub(dst, src, n_size, m_size, dst_stride, src_stride,                               \
                    static_cast<uint8_t>(enable_clip_relu_pre),                                     \
                    static_cast<uint8_t>(unit_flag_mode), static_cast<uint64_t>(quant_pre_mode),   \
                    static_cast<uint8_t>(relu_pre_mode), enable_channel_split, enable_nz2nd,        \
                    static_cast<uint64_t>(QuantMode_post::NoConv), 0, false, 0, false, false,       \
                    false, enable_nz2dn);                                                           \
  }

#define TL_A6_L0C2UB_DST_OVERLOADS(SRC_T)      \
  TL_A6_L0C2UB_OVERLOAD(float, SRC_T)          \
  TL_A6_L0C2UB_OVERLOAD(bfloat16_t, SRC_T)     \
  TL_A6_L0C2UB_OVERLOAD(half, SRC_T)           \
  TL_A6_L0C2UB_OVERLOAD(fp8_e4m3fn_t, SRC_T)   \
  TL_A6_L0C2UB_OVERLOAD(fp8_e5m2_t, SRC_T)     \
  TL_A6_L0C2UB_OVERLOAD(hifloat8_t, SRC_T)     \
  TL_A6_L0C2UB_OVERLOAD(int8_t, SRC_T)         \
  TL_A6_L0C2UB_OVERLOAD(uint8_t, SRC_T)        \
  TL_A6_L0C2UB_OVERLOAD(int32_t, SRC_T)        \
  TL_A6_L0C2UB_OVERLOAD(uint32_t, SRC_T)       \
  TL_A6_L0C2UB_OVERLOAD(int16_t, SRC_T)        \
  TL_A6_L0C2UB_OVERLOAD(uint16_t, SRC_T)

TL_A6_L0C2UB_DST_OVERLOADS(float)
TL_A6_L0C2UB_DST_OVERLOADS(int32_t)

#undef TL_A6_L0C2UB_DST_OVERLOADS
#undef TL_A6_L0C2UB_OVERLOAD

// 9.3-style L0C->GM (14 args) -> A6 22-arg overload.
#define TL_A6_L0C2GM_OVERLOAD(DST_T, SRC_T)                                                         \
  __aicore__ inline void asc_copy_l0c2gm(                                                           \
      __gm__ DST_T* dst, __cc__ SRC_T* src, uint16_t n_size, uint16_t m_size, uint32_t dst_stride,   \
      uint16_t src_stride, asc_store_l2_cache_mode l2_cache_mode, asc_unit_flag_mode unit_flag_mode, \
      asc_quant_mode quant_pre_mode, asc_relu_pre_mode relu_pre_mode, bool enable_channel_split,     \
      bool enable_nz2nd, bool enable_nz2dn, bool enable_clip_relu_pre) {                             \
    asc_copy_l0c2gm(dst, src, n_size, m_size, dst_stride, src_stride,                                \
                    static_cast<uint8_t>(l2_cache_mode), false,                                      \
                    static_cast<uint8_t>(enable_clip_relu_pre),                                      \
                    static_cast<uint8_t>(unit_flag_mode), static_cast<uint64_t>(quant_pre_mode),     \
                    static_cast<uint8_t>(relu_pre_mode), enable_channel_split, enable_nz2nd,         \
                    static_cast<uint64_t>(QuantMode_post::NoConv), 0, false, 0, false, false, false, \
                    enable_nz2dn);                                                                   \
  }

#define TL_A6_L0C2GM_DST_OVERLOADS(SRC_T)      \
  TL_A6_L0C2GM_OVERLOAD(float, SRC_T)          \
  TL_A6_L0C2GM_OVERLOAD(bfloat16_t, SRC_T)     \
  TL_A6_L0C2GM_OVERLOAD(half, SRC_T)           \
  TL_A6_L0C2GM_OVERLOAD(fp8_e4m3fn_t, SRC_T)   \
  TL_A6_L0C2GM_OVERLOAD(fp8_e5m2_t, SRC_T)     \
  TL_A6_L0C2GM_OVERLOAD(hifloat8_t, SRC_T)     \
  TL_A6_L0C2GM_OVERLOAD(int8_t, SRC_T)         \
  TL_A6_L0C2GM_OVERLOAD(uint8_t, SRC_T)        \
  TL_A6_L0C2GM_OVERLOAD(int32_t, SRC_T)        \
  TL_A6_L0C2GM_OVERLOAD(uint32_t, SRC_T)       \
  TL_A6_L0C2GM_OVERLOAD(int16_t, SRC_T)        \
  TL_A6_L0C2GM_OVERLOAD(uint16_t, SRC_T)

TL_A6_L0C2GM_DST_OVERLOADS(float)
TL_A6_L0C2GM_DST_OVERLOADS(int32_t)

#undef TL_A6_L0C2GM_DST_OVERLOADS
#undef TL_A6_L0C2GM_OVERLOAD

#endif // A6 (dav-9201 / dav-9202)
