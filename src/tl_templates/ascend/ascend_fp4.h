#pragma once

#include <cstdint>

// A6 (Ascend 960DT / dav-9201, dav-9202) introduces packed FP4 conversion
// intrinsics between bfloat16x2 and the two 4-bit formats (E1M2 / E2M1).
// A5 (dav-3510) has no asc_fp4.h, so the whole file is arch-gated.
#if defined(__NPU_ARCH__) &&                                            \
    ((__NPU_ARCH__) == 9201 || (__NPU_ARCH__) == 9202)

#include "simt_api/asc_bf16.h"
#include "simt_api/asc_fp4.h"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

#ifndef TL_DEVICE
#define TL_DEVICE __SIMT_DEVICE_FUNCTIONS_DECL__ inline
#endif

namespace tl {
namespace detail {

// ---------------------------------------------------------------------------
// Typed helpers (two packed 4-bit lanes per value).
// ---------------------------------------------------------------------------

TL_DEVICE bfloat16x2_t cvt_e1m2x2_to_bfloat162(e1m2float2 src) {
  return __cvt_e1m2float2_to_bfloat16x2_t(src);
}

TL_DEVICE e1m2float2 cvt_bfloat162_to_e1m2x2(bfloat16x2_t src) {
  return __cvt_bfloat16x2_t_to_e1m2float2(src);
}

TL_DEVICE bfloat16x2_t cvt_e2m1x2_to_bfloat162(e2m1float2 src) {
  return __cvt_e2m1float2_to_bfloat16x2_t(src);
}

TL_DEVICE e2m1float2 cvt_bfloat162_to_e2m1x2(bfloat16x2_t src) {
  return __cvt_bfloat16x2_t_to_e2m1float2(src);
}

// ---------------------------------------------------------------------------
// Bit-carrier helpers: bfloat16x2 is carried as uint32 (same convention as
// CodeGenTileLangAscend's `uint2` bf16 vectors), FP4x2 as uint8.
// These are the entry points used by T.simt.* so the language surface does
// not need to spell the A6 builtin types.
// ---------------------------------------------------------------------------

TL_DEVICE uint32_t cvt_e1m2x2_to_bfloat162_bits(uint8_t src) {
  e1m2float2 in = *reinterpret_cast<e1m2float2 *>(&src);
  bfloat16x2_t out = cvt_e1m2x2_to_bfloat162(in);
  return *reinterpret_cast<uint32_t *>(&out);
}

TL_DEVICE uint8_t cvt_bfloat162_bits_to_e1m2x2(uint32_t src) {
  bfloat16x2_t in = *reinterpret_cast<bfloat16x2_t *>(&src);
  e1m2float2 out = cvt_bfloat162_to_e1m2x2(in);
  return *reinterpret_cast<uint8_t *>(&out);
}

TL_DEVICE uint32_t cvt_e2m1x2_to_bfloat162_bits(uint8_t src) {
  e2m1float2 in = *reinterpret_cast<e2m1float2 *>(&src);
  bfloat16x2_t out = cvt_e2m1x2_to_bfloat162(in);
  return *reinterpret_cast<uint32_t *>(&out);
}

TL_DEVICE uint8_t cvt_bfloat162_bits_to_e2m1x2(uint32_t src) {
  bfloat16x2_t in = *reinterpret_cast<bfloat16x2_t *>(&src);
  e2m1float2 out = cvt_bfloat162_to_e2m1x2(in);
  return *reinterpret_cast<uint8_t *>(&out);
}

} // namespace detail
} // namespace tl

#pragma GCC diagnostic pop

#endif // A6 (dav-9201 / dav-9202)
