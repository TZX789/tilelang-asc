"""Check both corrected paths. Use --probe mixed-via-fp32 for the unclamped control."""

import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
CASES = ("serial-saturated", "mixed-saturated-finite", "mixed-saturated")


def via_fp32():
    """Keep the candidate's launch, DMA and pipeline. Use the SIMD cast regression's conversion path."""
    import tilelang.ascend.language as T

    @T.prim_func
    def mixed_via_fp32(A: T.Tensor((8192, 8192), T.bfloat16), B: T.Tensor((8192, 8192), T.float8_e4m3fn)):
        with T.MixedKernel(28, sids=2) as (core, sid):
            src = T.alloc_shared((2, 8192), T.bfloat16)
            dst = T.alloc_shared((2, 8192), T.float8_e4m3fn)
            for step in T.Pipelined((2075 - core) // 28, num_stages=3, annotations={"enable_offset": True}):
                row = ((step * 28 + core) * 2 + sid) * 2
                T.copy(A[row : row + 2, :], src)
                with T.SimdVF():
                    for r in range(2):
                        for i in range(128):
                            x = T.simd.vld(src[r, i * 64], dist="UNPK_B16")
                            f = T.simd.vcvt(x, "float32", part=0)
                            y = T.simd.vcvt(f, "float8_e4m3fn", round="ROUND_R", sat=True)
                            T.simd.vsts(dst[r, i * 64], y, dist="PK4_B32")
                T.copy(dst, B[row : row + 2, :])

    return mixed_via_fp32


def probe(name, lower_only):
    import hashlib
    import torch

    if not lower_only:
        import torch_npu  # noqa: F401

        torch.npu.set_device("npu:0")
        print("Device", torch.npu.get_device_name(0), "PID", os.getpid())

    import tilelang
    from baseline import serial_cast
    from bench import compare, make_input, reference
    from examples.ascend.example_bf16_to_fp8_8192 import make_cast

    if name == "serial-saturated":
        program = serial_cast
    elif name == "mixed-via-fp32":
        program = via_fp32()
    elif name in CASES:
        program = make_cast()
    else:
        raise ValueError(f"Unknown probe: {name}")
    if lower_only:
        source = tilelang.lower(program, target="ascend", enable_device_compile=False).kernel_source
    else:
        fn = tilelang.compile(program, target="ascend")
        source = fn.get_kernel_source()
    print("Source SHA256", hashlib.sha256(source.encode()).hexdigest())
    if lower_only:
        return

    host = make_input((8192, 8192))
    if name.endswith("-finite"):
        # Replace only the exhaustive BF16 prefix, leaving the rest identical.
        host.flatten()[:65536].copy_(host.flatten()[65536:131072])
        assert torch.isfinite(host).all()
    expected = reference(host)
    a = host.to("npu:0")
    b = torch.empty_like(a, dtype=torch.float8_e4m3fn)
    raw = b.view(torch.uint8)
    sentinel = expected ^ 1
    raw.copy_(sentinel)
    torch.npu.synchronize()
    print("Input and sentinel copies OK")
    assert torch.equal(raw.cpu(), sentinel), "pre-launch byte round trip failed"
    print("Pre-launch readback OK. Launching", name)
    fn(a, b)
    print("Launch returned. Synchronizing")
    torch.npu.synchronize()
    print("Kernel synchronization OK. Reading result")
    actual = raw.cpu()
    print("Output readback OK", compare(actual, expected))


if __name__ == "__main__":
    lower_only = "--lower-only" in sys.argv
    if "--probe" in sys.argv:
        sys.path[:0] = [str(ROOT / ".agents/skills/tilelang-optimize/runtime/python"), str(ROOT)]
        probe(sys.argv[sys.argv.index("--probe") + 1], lower_only)
    else:
        # A device exception can invalidate the process's NPU context.
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", ASCEND_SLOG_PRINT_TO_STDOUT="1", ASCEND_GLOBAL_LOG_LEVEL="3")
        statuses = {}
        for case in CASES:
            print(f"\n=== {case} ===", flush=True)
            cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--probe", case]
            if lower_only:
                cmd.append("--lower-only")
            statuses[case] = subprocess.run(cmd, cwd=ROOT, env=env).returncode
        print("Exit codes", statuses)
        sys.exit(int(any(statuses.values())))
