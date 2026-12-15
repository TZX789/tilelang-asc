"""Single-buffer baseline with one DMA load and store per row."""

import tilelang.ascend.language as T


@T.prim_func
def serial_cast(A: T.Tensor((8192, 8192), T.bfloat16), B: T.Tensor((8192, 8192), T.float8_e4m3fn)):
    with T.Kernel(56) as worker:
        src = T.alloc_shared((8192,), T.bfloat16)
        dst = T.alloc_shared((8192,), T.float8_e4m3fn)
        for step in T.serial((8192 + 55 - worker) // 56):
            row = step * 56 + worker
            T.copy(A[row, :], src)
            with T.SimdVF():
                lo = T.simd.vdup(-448.0, "float32")
                hi = T.simd.vdup(448.0, "float32")
                for i in range(128):
                    x = T.simd.vld(src[i * 64], dist="UNPK_B16")
                    f = T.simd.vcvt(x, "float32", part=0)
                    lower = T.simd.vsel(lo, f, T.simd.vcmp(f, lo, op="lt"))
                    clipped = T.simd.vsel(hi, lower, T.simd.vcmp(f, hi, op="gt"))
                    y = T.simd.vcvt(clipped, "float8_e4m3fn", round="ROUND_R", sat=True)
                    T.simd.vsts(dst[i * 64], y, dist="PK4_B32")
            T.copy(dst, B[row, :])
