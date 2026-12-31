"""T.simt.* - Ascend SIMT per-thread intrinsics.

This module exposes the A6 (Ascend 960DT / dav-9201, dav-9202) SIMT data-type
conversion instructions. They convert a packed pair of narrow values to and
from ``bfloat16x2``:

* ``e1m2x2`` / ``e2m1x2`` (FP4, 2 lanes packed in 8 bits)
* ``e8m0x2`` / ``e6m2x2`` (FP8/FP6, 2 lanes packed in 16 bits)
* ``rcpe6m2x2`` (reciprocal of E6M2x2 -> bfloat16x2)

``bfloat16x2`` is carried as its 32-bit register value (the same convention the
Ascend codegen uses for two-lane bf16 vectors), so every helper takes and
returns plain integer carriers. Use ``T.reinterpret`` to view the result as
``bfloat16x2`` when a typed value is needed.

All helpers lower to ``tl::detail::*`` wrappers defined in
``src/tl_templates/ascend/ascend_fp4.h`` and ``ascend_fp8.h``, which in turn
call the compiler intrinsics. They are only available on dav-9201/dav-9202.
"""

from __future__ import annotations

from tvm import tirx
from tvm.tirx import PrimExpr


def _call(dtype: str, name: str, src: PrimExpr) -> PrimExpr:
    return tirx.call_extern(dtype, "tl::detail::" + name, src)


def cvt_e1m2x2_to_bfloat162(src: PrimExpr) -> PrimExpr:
    """E1M2x2 (2 packed FP4) -> bfloat16x2, returned as uint32 bits."""
    return _call("uint32", "cvt_e1m2x2_to_bfloat162_bits", src)


def cvt_bfloat162_to_e1m2x2(src: PrimExpr) -> PrimExpr:
    """bfloat16x2 (uint32 bits) -> E1M2x2, returned as uint8."""
    return _call("uint8", "cvt_bfloat162_bits_to_e1m2x2", src)


def cvt_e2m1x2_to_bfloat162(src: PrimExpr) -> PrimExpr:
    """E2M1x2 (2 packed FP4) -> bfloat16x2, returned as uint32 bits."""
    return _call("uint32", "cvt_e2m1x2_to_bfloat162_bits", src)


def cvt_bfloat162_to_e2m1x2(src: PrimExpr) -> PrimExpr:
    """bfloat16x2 (uint32 bits) -> E2M1x2, returned as uint8."""
    return _call("uint8", "cvt_bfloat162_bits_to_e2m1x2", src)


def cvt_e8m0x2_to_bfloat162(src: PrimExpr) -> PrimExpr:
    """E8M0x2 (2 packed FP8) -> bfloat16x2, returned as uint32 bits."""
    return _call("uint32", "cvt_e8m0x2_to_bfloat162_bits", src)


def cvt_bfloat162_to_e8m0x2(src: PrimExpr) -> PrimExpr:
    """bfloat16x2 (uint32 bits) -> E8M0x2, returned as uint16."""
    return _call("uint16", "cvt_bfloat162_bits_to_e8m0x2", src)


def cvt_e6m2x2_to_bfloat162(src: PrimExpr) -> PrimExpr:
    """E6M2x2 (2 packed FP6) -> bfloat16x2, returned as uint32 bits."""
    return _call("uint32", "cvt_e6m2x2_to_bfloat162_bits", src)


def cvt_bfloat162_to_e6m2x2(src: PrimExpr) -> PrimExpr:
    """bfloat16x2 (uint32 bits) -> E6M2x2, returned as uint16."""
    return _call("uint16", "cvt_bfloat162_bits_to_e6m2x2", src)


def cvt_rcpe6m2x2_to_bfloat162(src: PrimExpr) -> PrimExpr:
    """Reciprocal of E6M2x2 (2 packed FP6) -> bfloat16x2, as uint32 bits."""
    return _call("uint32", "cvt_rcpe6m2x2_to_bfloat162_bits", src)


__all__ = [
    "cvt_e1m2x2_to_bfloat162",
    "cvt_bfloat162_to_e1m2x2",
    "cvt_e2m1x2_to_bfloat162",
    "cvt_bfloat162_to_e2m1x2",
    "cvt_e8m0x2_to_bfloat162",
    "cvt_bfloat162_to_e8m0x2",
    "cvt_e6m2x2_to_bfloat162",
    "cvt_bfloat162_to_e6m2x2",
    "cvt_rcpe6m2x2_to_bfloat162",
]
