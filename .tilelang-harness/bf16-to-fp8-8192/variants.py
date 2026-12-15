"""BF16 cast diagnostics on 56 AIVs. V4–V10 retain V1's mixed launch and min/max clamp."""

import tilelang.ascend.language as T

from examples.ascend.example_bf16_to_fp8_8192 import make_cast


def make_variant(name):
    if name == "V0":
        return make_cast()
    if name not in ("V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9", "V10"):
        raise ValueError(name)
    mixed = name not in ("V2", "V3")
    minmax = name != "V2"
    tile_rows = 4 if name in ("V5", "V6", "V8", "V9", "V10") else 2
    load_policy = {
        "V4": "NOTALLOC_KEEP",
        "V6": "NOTALLOC_KEEP",
        "V9": "NORMAL_LV",
        "V10": "NOTALLOC_CLEAN",
    }.get(name, "NORMAL_FV")
    steps = 7168 // (56 * tile_rows)
    # V7 and V8 walk the 128 consecutive rows owned by each AIV. Other variants
    # distribute consecutive tiles to adjacent AIVs on every step.
    step_stride, worker_stride = (1, steps) if name in ("V7", "V8") else (56, 1)

    @T.macro
    def stream(A, B, worker):
        src = T.alloc_shared((tile_rows, 8192), T.bfloat16)
        dst = T.alloc_shared((tile_rows, 8192), T.float8_e4m3fn)
        for step in T.Pipelined(steps, num_stages=3, annotations={"enable_offset": True}):
            row = (step * step_stride + worker * worker_stride) * tile_rows
            T.copy(A[row : row + tile_rows, :], src, l2_cache_ctrl=load_policy)
            with T.SimdVF():
                if minmax:
                    mask = T.simd.pset(32)
                else:
                    lo = T.simd.vdup(-448.0, "float32")
                    hi = T.simd.vdup(448.0, "float32")
                for r in range(tile_rows):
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
            T.copy(dst, B[row : row + tile_rows, :])

    @T.prim_func
    def cast_trial(A: T.Tensor((7168, 8192), T.bfloat16), B: T.Tensor((7168, 8192), T.float8_e4m3fn)):
        if mixed:
            with T.MixedKernel(28, sids=2) as (core, sid):
                stream(A, B, core * 2 + sid)
        else:
            with T.Kernel(56) as worker:
                stream(A, B, worker)

    return cast_trial
