"""Balanced BF16 NT GEMM with FP16 row maxima on a 28-Cube Ascend 950PR.

    python examples/ascend/test_bf16_gemm_rowmax_7168x5120x128.py --msprof-op

The benchmark checks correctness before profiling independent, L2-flushed
kernel launches. The MFU target applies to the median device task duration.
BWU counts useful input and output bytes once per launch.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from statistics import median

import torch

ROOT = Path(__file__).resolve().parents[2]
if (ROOT / "build" / "tvm").exists():
    sys.path.insert(0, str(ROOT))

BLOCKS = 28
BLOCK_M, BLOCK_N, K = 256, 256, 128
M, N = BLOCKS * BLOCK_M, 20 * BLOCK_N
MAD_M, MAD_N = 128, 128
N_TILES = N // BLOCK_N
FLOPS = 2 * M * N * K
GM_BYTES = 2 * (M * K + N * K + M)
PEAK_TFLOPS = BLOCKS * 8192 * float(os.getenv("DEEPGEMM_AIC_CLOCK_MHZ", "1650")) / 1e6
PEAK_GBPS = float(os.getenv("DEEPGEMM_PEAK_BW_GBPS", "1600"))
TARGET_MFU = 0.90
TARGET_US = FLOPS / (TARGET_MFU * PEAK_TFLOPS * 1e6)
DEFAULT_OUT = ROOT / ".workspace/bf16-rowmax-128/runs" / f"mfu{TARGET_MFU * 100:.0f}-{M}x{N}x{K}"


def rowmax_program(*, mad_k=K, ub_slots=2, unit_flag=True, prefetch_b=False, wrap_once=False, alternate=False):
    """One block owns 256 complete rows, split evenly across its two AIVs."""
    import tilelang.ascend.language as T

    if mad_k not in (64, 128) or ub_slots not in (2, 3, 4):
        raise ValueError("Expected K64/K128 and two to four UB slots")
    if prefetch_b and mad_k != K:
        raise ValueError("The two explicit B halves each use the full K")
    parts = K // mad_k
    # Two explicit buffers for early prefetch, otherwise rotate per B load.
    b_tiles = 2 if prefetch_b else 1
    b_versions = 1 if prefetch_b else 2 * parts

    @T.macro
    def multiply(l0a, l0b, l0c, slot, part):
        for index in T.Unroll(2, explicit=True):
            group = index if alternate and slot == 1 else 1 - index
            T.gemm(
                l0a[part, group, 0:MAD_M, 0:mad_k],
                l0b[slot if prefetch_b else 0, 0:MAD_N, 0:mad_k],
                l0c[slot, group, 0:MAD_M, 0:MAD_N],
                transpose_B=True,
                clear_accum=part == 0,
                unit_flag_ctrl=T.Select(part == parts - 1, 3, 2) if unit_flag else 0,
            )

    @T.macro
    def consume(l0c, scores, maxima, slot, sid):
        T.copy(l0c[slot, sid, 0:MAD_M, 0:MAD_N], scores, unit_flag_ctrl=3 if unit_flag else 0)
        with T.SimdVF():
            full = T.simd.pset(16, "PAT_ALL")
            one = T.simd.pset(16, "PAT_VL1")
            for r in T.serial(MAD_M):
                values = T.simd.vld(scores[r, 0], "NORM")
                prev = T.simd.vld(maxima[r, 0], "BRC_B16")
                result = T.simd.vcmax(T.simd.vmax(values, prev, full), full)
                T.simd.vsts(maxima[r, 0], result, one, "ONEPT_B16")

    @T.prim_func
    def kernel(
        gm_a: T.Tensor((M, K), "bfloat16"),
        gm_b: T.Tensor((N, K), "bfloat16"),
        gm_d: T.Tensor((M, 1), "float16"),
    ):
        with T.MixedKernel(BLOCKS) as (block_idx, sid):
            l1a = T.alloc_l1((BLOCK_M, K), "bfloat16")
            l1b = T.alloc_l1((BLOCK_N, K), "bfloat16")
            l0a = T.alloc_l0a((parts, 2, MAD_M, mad_k), "bfloat16")
            l0b = T.alloc_l0b((b_tiles, MAD_N, mad_k), "bfloat16")
            # Two explicit N128 slots, each with two independent row groups.
            l0c = T.alloc_l0c((2, 2, MAD_M, MAD_N), "float32")
            scores = T.alloc_shared((MAD_M, MAD_N), "float16")
            maxima = T.alloc_shared((MAD_M, 1), "float16")
            T.annotate_buffer_versions(
                {l1a: 1, l1b: 4, l0a: 1, l0b: b_versions, l0c: 1, scores: (ub_slots, "auto"), maxima: 1}
            )
            T.set_mmad_direction("n")

            # Keep A resident for all 20 B tiles. Only the incoming scores rotate in UB.
            start = block_idx * BLOCK_M
            with T.SimdVF():
                mask = T.simd.pset(16, "PAT_ALL")
                initial = T.simd.vdup(-T.infinity("float16"), "float16", mask)
                T.simd.vsts(maxima[0, 0], initial, mask, "NORM_B16")
            with T.Task():
                T.copy(gm_a[start : start + BLOCK_M, 0:K], l1a, l2_cache_ctrl=0)
            for part in T.Unroll(parts, explicit=True):
                k = part * mad_k
                for group in T.Unroll(2, explicit=True):
                    row = group * MAD_M
                    T.copy(l1a[row : row + MAD_M, k : k + mad_k], l0a[part, group, 0:MAD_M, 0:mad_k])

            # Stagger B reads across four starting positions (0, 5, 10, 15).
            offset = (block_idx % 4) * (N_TILES // 4)
            for n_tile in T.Pipelined(N_TILES, num_stages=1, annotations={"enable_offset": True}):
                # shifted is 0..34. Bit 5 of shifted + 12 indicates a single wrap at 20.
                shifted = n_tile + offset
                tile = shifted - (((shifted + (32 - N_TILES)) >> 5) * N_TILES) if wrap_once else shifted % N_TILES
                col = tile * BLOCK_N
                with T.Task():
                    T.copy(gm_b[col : col + BLOCK_N, 0:K], l1b, l2_cache_ctrl=0)
                if prefetch_b:
                    with T.Stage(0):
                        for slot in T.Unroll(2, explicit=True):
                            half_col = slot * MAD_N
                            T.copy(l1b[half_col : half_col + MAD_N, 0:K], l0b[slot, 0:MAD_N, 0:K])
                        for slot in T.Unroll(2, explicit=True):
                            multiply(l0a, l0b, l0c, slot, 0)
                else:
                    for slot in T.Unroll(2, explicit=True):
                        # Rotate L0B independently for each N128 and K slice.
                        for part in T.serial(parts, annotations={"multi_buffer_eligible": [l0b]}):
                            with T.Stage(0):
                                half_col = slot * MAD_N
                                k = part * mad_k
                                T.copy(l1b[half_col : half_col + MAD_N, k : k + mad_k], l0b[0, 0:MAD_N, 0:mad_k])
                                multiply(l0a, l0b, l0c, slot, part)
                with T.Stage(0):
                    for slot in T.Unroll(2, explicit=True):
                        if alternate and slot == 1:
                            # Separate scheduling scopes preserve the reversed FIXP order.
                            for dest in T.Unroll(2, explicit=True):
                                for _ in T.serial(1):
                                    if sid == dest:
                                        consume(l0c, scores, maxima, slot, dest)
                        else:
                            for _ in T.serial(1):
                                consume(l0c, scores, maxima, slot, sid)

            with T.Stage(0):
                first = start + sid * MAD_M
                T.copy(maxima, gm_d[first : first + MAD_M, 0:1], l2_cache_ctrl=4)

    return kernel


def build_rowmax(*, debug=False, **schedule):
    import tilelang

    return tilelang.compile(
        rowmax_program(**schedule),
        compile_flags=["--cce-disable-vf-stack-reserved-ubuf", "--cce-disable-asc-reserved-ubuf"] + (["-g"] if debug else []),
    )


def integer_inputs():
    gen = torch.Generator().manual_seed(0)
    a = torch.randint(-2, 3, (M, K), generator=gen, dtype=torch.int32)
    b = torch.randint(-2, 3, (N, K), generator=gen, dtype=torch.int32)
    return a.bfloat16(), b.bfloat16()


def verify(kernel, device):
    """Use a CPU reference and poison the output before every independent check."""
    d = torch.empty((M, 1), device=device, dtype=torch.float16)

    def check(a, b, expected, tolerance=0):
        d.fill_(float("inf"))
        kernel(a.to(device), b.to(device), d)
        torch.testing.assert_close(d.cpu(), expected, rtol=tolerance, atol=tolerance)

    a, b = integer_inputs()
    check(a, b, (a.float() @ b.float().T).amax(dim=1, keepdim=True).half())
    gen = torch.Generator().manual_seed(1)
    a = torch.randn(M, K, generator=gen).bfloat16()
    b = torch.randn(N, K, generator=gen).bfloat16()
    check(a, b, (a.float() @ b.float().T).amax(dim=1, keepdim=True).half(), 1e-2)

    # A unique negative maximum for each row. Move the winners between
    # the first and last column of every N128 tile, including column 5119.
    rows, lanes = torch.arange(M), torch.arange(64)
    scale = 2.0 ** (rows // 1024 - 3)
    a.zero_()
    a[rows, rows % 64] = scale.bfloat16()
    a[:, 64] = (16 + (rows % 1024) // 64) * scale
    a[:, 65] = scale
    for edge in (0, MAD_N - 1):
        b.fill_(-128)
        b[(lanes % (N // MAD_N)) * MAD_N + edge, lanes] = -lanes.bfloat16()
        b[:, 64] = -64
        b[:, 65] = -0.25
        # The extra quarter step rounds away in FP16.
        expected = -((1024 + rows % 1024) * scale).half()
        check(a, b, expected[:, None])


def metrics(us):
    if not 0 < us < math.inf:
        raise ValueError(f"Invalid kernel duration {us}")
    tflops = FLOPS / (us * 1e6)
    gbps = GM_BYTES / (us * 1e3)
    return tflops, tflops / PEAK_TFLOPS, gbps, gbps / PEAK_GBPS


def report(us):
    tflops, mfu, gbps, bwu = metrics(us)
    return f"{us:.4f} us | {tflops:.2f} TFLOPS | MFU {mfu:.2%} | {gbps:.2f} GB/s | BWU {bwu:.2%}"


def target_report(us):
    goal = f"{TARGET_MFU:.0%} MFU target"
    if us <= TARGET_US:
        return f"{goal} met | {TARGET_US - us:.4f} us under budget"
    gap = us - TARGET_US
    return f"{goal} missed | reduce median latency by {gap:.4f} us ({gap / us:.2%})"


def run_worker(kernel, device, warmup):
    """Only the final matching kernel is captured by msprof."""
    a, b = (t.to(device) for t in integer_inputs())
    d = torch.empty((M, 1), dtype=torch.float16, device=device)
    cache = torch.empty((16384, 4096), dtype=torch.int32, device=device)  # 256 MiB
    cache.sum(dim=1, dtype=cache.dtype)
    for _ in range(warmup):
        kernel(a, b, d)
    torch.npu.synchronize(device)
    cache.sum(dim=1, dtype=cache.dtype)
    kernel(a, b, d)
    torch.npu.synchronize(device)


def read_csv(directory, filename):
    paths = list(directory.rglob(filename))
    if len(paths) != 1:
        raise RuntimeError(f"Expected one {filename} in {directory}, found {len(paths)}")
    with paths[0].open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def profile(args, log):
    """Use one clean device task per sample, excluding compilation, warmup and L2 flush."""
    durations = []
    with (args.out / "per_core.csv").open("x", newline="") as stream:
        writer = None
        for sample in range(args.repeat):
            folder = args.out / f"clean-{sample}"
            folder.mkdir()
            command = [
                "msprof", "op", "--aic-metrics=Default", "--kernel-name=kernel",
                "--launch-count=1", f"--launch-skip-before-match={args.warmup}",
                "--replay-mode=kernel", f"--output={folder}",
                sys.executable, str(Path(__file__).resolve()), "--worker", f"--warmup={args.warmup}",
            ]
            logfile = args.out / f"clean-{sample}.log"
            with logfile.open("x") as output:
                proc = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT)
            if proc.returncode:
                raise RuntimeError(f"msprof exited with {proc.returncode}. See {logfile}")
            (op,) = read_csv(folder, "OpBasicInfo.csv")
            if (op["Block Dim"], op["Mix Block Dim"]) != ("28", "56") or "kernel" not in op["Op Name"]:
                raise RuntimeError(f"Unexpected profiled task {op}")
            us = float(op["Task Duration(us)"])
            log(f"Sample {sample + 1} | {report(us)} | current/rated MHz {op.get('Current Freq')}/{op.get('Rated Freq')}")
            durations.append(us)

            cores = read_csv(folder, "PipeUtilization.csv")
            expected = {(i, unit) for i in range(BLOCKS) for unit in ("cube0", "vector0", "vector1")}
            if len(cores) != len(expected) or {(int(r["block_id"]), r["sub_block_id"]) for r in cores} != expected:
                raise RuntimeError(f"Missing or duplicate per-core records in {folder}")
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=["sample", "task_us", *cores[0]])
                writer.writeheader()
            for row in cores:
                writer.writerow({"sample": sample + 1, "task_us": us, **row})
            stream.flush()
    median_us = median(durations)
    log(f"Median   | {report(median_us)}")
    log(target_report(median_us))


def test_shape_and_metrics():
    """Check the balanced partition, memory budgets and useful-work denominators on CPU."""
    assert (M, N, K) == (7168, 5120, 128)
    assert M == BLOCKS * 2 * MAD_M and N == N_TILES * 2 * MAD_N
    assert BLOCK_M * K * 2 == 64 * 1024
    assert 2 * MAD_N * K * 2 == 64 * 1024
    assert 2 * BLOCK_M * MAD_N * 4 == 256 * 1024
    assert FLOPS == 9_395_240_960 and GM_BYTES == 3_160_064
    tflops, mfu, gbps, bwu = metrics(TARGET_US)
    assert math.isclose(mfu, TARGET_MFU) and math.isclose(tflops, TARGET_MFU * PEAK_TFLOPS)
    assert math.isclose(gbps, 3160.064 / TARGET_US) and math.isclose(bwu, gbps / PEAK_GBPS)
    assert "target met" in target_report(TARGET_US)
    assert "target missed" in target_report(TARGET_US * 1.01)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--msprof-op", action="store_true", help="Measure MFU and BWU after verification (default)")
    modes.add_argument("--check-only", action="store_true", help="Verify the kernel without profiling")
    modes.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--repeat", type=int, default=3, help="Independent profiled launches (default 3)")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Empty directory for reports and generated source")
    args = parser.parse_args()
    if args.repeat < 1 or args.warmup < 0:
        parser.error("--repeat must be positive and --warmup must be nonnegative")
    test_shape_and_metrics()
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        parser.error("This benchmark requires torch_npu and a 28-Cube Ascend 950PR")
    device = torch.device("npu", torch.npu.current_device())
    if torch.npu.get_device_properties(device.index).cube_core_num != BLOCKS:
        parser.error("This schedule requires 28 Cube cores")
    if args.worker:
        run_worker(build_rowmax(), device, args.warmup)
        return
    if not args.check_only and shutil.which("msprof") is None:
        parser.error("msprof is missing from PATH. Use --check-only to run correctness checks alone.")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error(f"Preserving existing results in {args.out}. Choose an empty --out directory.")
    print(f"Saving results in {args.out}", flush=True)
    with (args.out / "summary.txt").open("x") as summary:
        def log(message):
            print(message, flush=True)
            print(message, file=summary, flush=True)

        log(f"BF16 GEMM + FP16 row-max {M}x{N}x{K} | 28 Cube, 56 Vector | BLOCK 256x256x128 | MAD 128x128x128")
        log(
            f"Nominal {PEAK_TFLOPS:.4f} TFLOPS, {PEAK_GBPS:g} GB/s | {GM_BYTES} useful GM bytes | "
            f"{TARGET_MFU:.0%} MFU at {TARGET_US:.4f} us"
        )
        try:
            kernel = build_rowmax()
            (args.out / "kernel.asc").write_text(kernel.get_kernel_source())
            verify(kernel, device)
            log("Integer, Gaussian and negative FP16 tile-boundary checks passed")
            if not args.check_only:
                log(f"{args.repeat} samples, {args.warmup} warmups each, 256 MiB L2 flush")
                profile(args, log)
        except Exception as exc:
            log(f"FAILED {type(exc).__name__} {exc}")
            raise


if __name__ == "__main__":
    main()
