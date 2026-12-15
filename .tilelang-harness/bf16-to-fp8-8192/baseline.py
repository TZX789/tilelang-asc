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
                mask = T.simd.pset(8)
                for i in range(64):
                    x = T.simd.vld(src[i * 128])
                    y = T.simd.vcvt(x, "float8_e4m3fn", mask, round="ROUND_R", sat=True)
                    T.simd.vsts(dst[i * 128], y, mask, dist="PK_B16")
            T.copy(dst, B[row, :])
