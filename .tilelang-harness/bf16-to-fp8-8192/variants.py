"""Two launch types crossed with two FP32 clamp implementations."""

import tilelang.ascend.language as T

from examples.ascend.example_bf16_to_fp8_8192 import make_cast


def make_variant(name):
    if name == "V0":
        return make_cast()  # Keep the verified control exactly as benchmarked.
    if name not in ("V1", "V2", "V3"):
        raise ValueError(name)
    mixed = name == "V1"
    minmax = name in ("V1", "V3")

    @T.macro
    def stream(A, B, worker, steps):
        src = T.alloc_shared((2, 8192), T.bfloat16)
        dst = T.alloc_shared((2, 8192), T.float8_e4m3fn)
        # 4096 two-row tiles over 56 AIVs. The first eight AIVs get one extra tile.
        for step in T.Pipelined(steps, num_stages=3, annotations={"enable_offset": True}):
            row = (step * 56 + worker) * 2
            T.copy(A[row : row + 2, :], src)
            with T.SimdVF():
                if minmax:
                    mask = T.simd.pset(32)
                else:
                    lo = T.simd.vdup(-448.0, "float32")
                    hi = T.simd.vdup(448.0, "float32")
                for r in range(2):
                    for i in range(128):
                        x = T.simd.vld(src[r, i * 64], dist="UNPK_B16")
                        f = T.simd.vcvt(x, "float32", part=0)
                        if minmax:
                            lower = T.simd.vmaxs(f, -448.0, mask)
                            clipped = T.simd.vmins(lower, 448.0, mask)
                        else:
                            lower = T.simd.vsel(lo, f, T.simd.vcmp(f, lo, op="lt"))
                            clipped = T.simd.vsel(hi, lower, T.simd.vcmp(f, hi, op="gt"))
                        y = T.simd.vcvt(clipped, "float8_e4m3fn", round="ROUND_R", sat=True)
                        T.simd.vsts(dst[r, i * 64], y, dist="PK4_B32")
            T.copy(dst, B[row : row + 2, :])

    @T.prim_func
    def cast_trial(A: T.Tensor((8192, 8192), T.bfloat16), B: T.Tensor((8192, 8192), T.float8_e4m3fn)):
        if mixed:
            with T.MixedKernel(28, sids=2) as (core, sid):
                stream(A, B, core * 2 + sid, (2048 + 27 - core) // 28)
        else:
            with T.Kernel(56) as worker:
                stream(A, B, worker, (4096 + 55 - worker) // 56)

    return cast_trial
