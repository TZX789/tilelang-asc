"""Stream an 8192 x 8192 BF16 matrix through both AIVs per Ascend 950PR AI core."""

import tilelang
import tilelang.ascend.language as T


def make_cast():
    cores = 28
    rows = 8192
    cols = 8192
    tile_rows = 2
    pairs = rows // (2 * tile_rows)
    lanes = 64  # One 256-byte FP32 register after widening.

    @T.prim_func
    def bf16_to_fp8(A: T.Tensor((rows, cols), T.bfloat16), B: T.Tensor((rows, cols), T.float8_e4m3fn)):
        with T.MixedKernel(cores, sids=2) as (core, sid):
            src = T.alloc_shared((tile_rows, cols), T.bfloat16)
            dst = T.alloc_shared((tile_rows, cols), T.float8_e4m3fn)
            # Each core gets 73 or 74 pairs. Both AIVs execute the same loop count.
            for step in T.Pipelined((pairs + cores - 1 - core) // cores, num_stages=3, annotations={"enable_offset": True}):
                row = ((step * cores + core) * 2 + sid) * tile_rows
                T.copy(A[row : row + tile_rows, :], src)
                with T.SimdVF():
                    lo = T.simd.vdup(-448.0, "float32")
                    hi = T.simd.vdup(448.0, "float32")
                    for r in range(tile_rows):
                        for i in range(cols // lanes):
                            # The direct BF16 -> E4M3 path faults on the 950PR_9579.
                            x = T.simd.vld(src[r, i * lanes], dist="UNPK_B16")
                            f = T.simd.vcvt(x, "float32", part=0)
                            # Explicit saturation preserves NaNs and signed zero.
                            lower = T.simd.vsel(lo, f, T.simd.vcmp(f, lo, op="lt"))
                            clipped = T.simd.vsel(hi, lower, T.simd.vcmp(f, hi, op="gt"))
                            y = T.simd.vcvt(clipped, "float8_e4m3fn", round="ROUND_R", sat=True)
                            T.simd.vsts(dst[r, i * lanes], y, dist="PK4_B32")
                T.copy(dst, B[row : row + tile_rows, :])

    return bf16_to_fp8


def build():
    """Return a callable taking contiguous BF16 A and returning a new E4M3FN B."""
    return tilelang.compile(make_cast(), target="ascend", out_idx=1)
