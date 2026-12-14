"""Test BF16 GEMM row-max scaling with the fixed E48 schedule.

    python examples/ascend/test_bf16_gemm_rowmax_s1_s2.py --msprof-op
    python examples/ascend/test_bf16_gemm_rowmax_s1_s2.py --case S4 --msprof-op
    python examples/ascend/test_bf16_gemm_rowmax_s1_s2.py --case S5 --msprof-op

The default compares S1 and S2 at equal GEMM work on 28 Cube cores.
S4 doubles S2's N to 80 B tiles per block while keeping one wave of blocks.
S5 doubles S4's M to two waves of 28 blocks with the same 80 B tiles per block.
"""

import argparse
import csv
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from statistics import median
from typing import NamedTuple

import torch

ROOT = Path(__file__).resolve().parents[2]
if (ROOT / "build" / "tvm").exists():
    sys.path.insert(0, str(ROOT))

CUBES = 28
BLOCK_M, BLOCK_N, K = 256, 256, 128
MAD_M, MAD_N = 128, 128
PEAK_TFLOPS = CUBES * 8192 * float(os.getenv("DEEPGEMM_AIC_CLOCK_MHZ", "1650")) / 1e6
PEAK_GBPS = float(os.getenv("DEEPGEMM_PEAK_BW_GBPS", "1600"))
TARGET_MFU = 0.90
RUNS = ROOT / ".workspace/bf16-rowmax-128/runs"


class Shape(NamedTuple):
    m: int
    n: int

    @property
    def flops(self):
        return 2 * self.m * self.n * K

    @property
    def gm_bytes(self):
        # Useful BWU counts A, B and the FP16 row maxima once per launch.
        return 2 * (self.m * K + self.n * K + self.m)

    @property
    def target_us(self):
        return self.flops / (TARGET_MFU * PEAK_TFLOPS * 1e6)

    def metrics(self, us):
        if not 0 < us < math.inf:
            raise ValueError(f"Invalid kernel duration {us}")
        tflops = self.flops / (us * 1e6)
        gbps = self.gm_bytes / (us * 1e3)
        return tflops, tflops / PEAK_TFLOPS, gbps, gbps / PEAK_GBPS

    def report(self, us):
        tflops, mfu, gbps, bwu = self.metrics(us)
        return f"{us:.4f} us | {tflops:.2f} TFLOPS | MFU {mfu:.2%} | {gbps:.2f} GB/s | BWU {bwu:.2%}"


CASES = {
    "S1": Shape(14336, 5120),
    "S2": Shape(7168, 10240),
    "S4": Shape(7168, 20480),
    "S5": Shape(14336, 20480),
}


def rowmax_program(shape):
    """One block owns 256 complete rows, split evenly across its two AIVs."""
    import tilelang.ascend.language as T

    M, N = shape
    BLOCKS, N_TILES = M // BLOCK_M, N // BLOCK_N

    @T.prim_func
    def kernel(
        gm_a: T.Tensor((M, K), "bfloat16"),
        gm_b: T.Tensor((N, K), "bfloat16"),
        gm_d: T.Tensor((M, 1), "float16"),
    ):
        with T.MixedKernel(BLOCKS) as (block_idx, sid):
            l1a = T.alloc_l1((BLOCK_M, K), "bfloat16")
            l1b = T.alloc_l1((BLOCK_N, K), "bfloat16")
            l0a = T.alloc_l0a((2, MAD_M, K), "bfloat16")
            l0b = T.alloc_l0b((MAD_N, K), "bfloat16")
            # Two explicit N128 slots, each with two independent row groups.
            l0c = T.alloc_l0c((2, 2, MAD_M, MAD_N), "float32")
            scores = T.alloc_shared((MAD_M, MAD_N), "float16")
            maxima = T.alloc_shared((MAD_M, 1), "float16")
            T.annotate_buffer_versions({l1a: 1, l1b: 4, l0a: 1, l0b: 2, l0c: 1, scores: (2, "auto"), maxima: 1})
            T.set_mmad_direction("n")

            # Keep A resident for all B tiles. Only the incoming scores rotate in UB.
            start = block_idx * BLOCK_M
            with T.SimdVF():
                mask = T.simd.pset(16, "PAT_ALL")
                initial = T.simd.vdup(-T.infinity("float16"), "float16", mask)
                T.simd.vsts(maxima[0, 0], initial, mask, "NORM_B16")
            with T.Task():
                T.copy(gm_a[start : start + BLOCK_M, 0:K], l1a, l2_cache_ctrl=0)
            for group in T.Unroll(2, explicit=True):
                row = group * MAD_M
                T.copy(l1a[row : row + MAD_M, 0:K], l0a[group, 0:MAD_M, 0:K])

            # Stagger B reads across four starting positions spaced a quarter of N apart.
            offset = (block_idx % 4) * (N_TILES // 4)
            for n_tile in T.Pipelined(N_TILES, num_stages=1, annotations={"enable_offset": True}):
                col = ((n_tile + offset) % N_TILES) * BLOCK_N
                with T.Task():
                    T.copy(gm_b[col : col + BLOCK_N, 0:K], l1b, l2_cache_ctrl=0)
                for slot in T.Unroll(2, explicit=True):
                    # Rotate L0B per N128 load, twice in each outer iteration.
                    for _ in T.serial(1, annotations={"multi_buffer_eligible": [l0b]}):
                        # Each MMAD covers the full K, so its result is ready for FIXP.
                        with T.Stage(0):
                            half_col = slot * MAD_N
                            T.copy(l1b[half_col : half_col + MAD_N, 0:K], l0b)
                            for index in T.Unroll(2, explicit=True):
                                group = 1 - index
                                T.gemm(
                                    l0a[group, 0:MAD_M, 0:K],
                                    l0b,
                                    l0c[slot, group, 0:MAD_M, 0:MAD_N],
                                    transpose_B=True,
                                    clear_accum=True,
                                    unit_flag_ctrl=3,
                                )
                with T.Stage(0):
                    for slot in T.Unroll(2, explicit=True):
                        # Give each transfer and reduction its own scheduling scope.
                        for _ in T.serial(1):
                            T.copy(l0c[slot, sid, 0:MAD_M, 0:MAD_N], scores, unit_flag_ctrl=3)
                            with T.SimdVF():
                                full = T.simd.pset(16, "PAT_ALL")
                                one = T.simd.pset(16, "PAT_VL1")
                                for r in T.serial(MAD_M):
                                    values = T.simd.vld(scores[r, 0], "NORM")
                                    prev = T.simd.vld(maxima[r, 0], "BRC_B16")
                                    result = T.simd.vcmax(T.simd.vmax(values, prev, full), full)
                                    T.simd.vsts(maxima[r, 0], result, one, "ONEPT_B16")

            with T.Stage(0):
                first = start + sid * MAD_M
                T.copy(maxima, gm_d[first : first + MAD_M, 0:1], l2_cache_ctrl=4)

    return kernel


def build_rowmax(shape):
    import tilelang

    return tilelang.compile(
        rowmax_program(shape),
        compile_flags=["--cce-disable-vf-stack-reserved-ubuf", "--cce-disable-asc-reserved-ubuf"],
    )


def integer_inputs(shape):
    M, N = shape
    gen = torch.Generator().manual_seed(0)
    a = torch.randint(-2, 3, (M, K), generator=gen, dtype=torch.int32)
    b = torch.randint(-2, 3, (N, K), generator=gen, dtype=torch.int32)
    return a.bfloat16(), b.bfloat16()


def verify(shape, kernel, device):
    """Check every output against a CPU reference before any profiling."""
    m, n = shape
    d = torch.empty((m, 1), device=device, dtype=torch.float16)

    def check(a, b, expected, tolerance=0):
        d.fill_(float("inf"))
        kernel(a.to(device), b.to(device), d)
        torch.testing.assert_close(d.cpu(), expected, rtol=tolerance, atol=tolerance)

    def reference(a, b):
        bt = b.float().T
        return torch.cat([(rows.float() @ bt).half().amax(dim=1, keepdim=True) for rows in a.split(512)])

    a, b = integer_inputs(shape)
    check(a, b, reference(a, b))
    gen = torch.Generator().manual_seed(1)
    a = torch.randn(m, K, generator=gen).bfloat16()
    b = torch.randn(n, K, generator=gen).bfloat16()
    check(a, b, reference(a, b), 1e-2)

    # Unique negative maxima up to the largest finite FP16 value in S1 and S5.
    # The extra quarter step in the dot product rounds away at the FIXP cast.
    rows, lanes = torch.arange(m), torch.arange(64)
    scale = 2.0 ** (rows // 1024 - 8)
    a.zero_()
    a[rows, rows % 64] = scale.bfloat16()
    a[:, 64] = (16 + (rows % 1024) // 64) * scale
    a[:, 65] = scale
    expected = -((1024 + rows % 1024) * scale).half()
    assert expected.isfinite().all() and expected.unique().numel() == m

    # Each pass selects 64 winning columns. Cover both edges of every N128
    # tile, including the final partial group of 64 tiles.
    tiles = n // MAD_N
    for start in range(0, tiles, len(lanes)):
        for edge in (0, MAD_N - 1):
            b.fill_(-128)
            b[((lanes + start) % tiles) * MAD_N + edge, lanes] = -lanes.bfloat16()
            b[:, 64] = -64
            b[:, 65] = -0.25
            check(a, b, expected[:, None])


def run_worker(shape, kernel, device, warmup):
    """Only the final matching kernel is captured by msprof."""
    a, b = (t.to(device) for t in integer_inputs(shape))
    d = torch.empty((shape.m, 1), dtype=torch.float16, device=device)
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


def capture(args, name, sample):
    folder = args.out / name / f"clean-{sample}"
    folder.mkdir()
    command = [
        "msprof", "op", "--aic-metrics=Default", "--kernel-name=kernel",
        "--launch-count=1", f"--launch-skip-before-match={args.warmup}",
        "--replay-mode=kernel", f"--output={folder}",
        sys.executable, str(Path(__file__).resolve()), "--worker", name, f"--warmup={args.warmup}",
    ]
    logfile = folder.with_suffix(".log")
    with logfile.open("x") as output:
        proc = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError(f"msprof exited with {proc.returncode}. See {logfile}")
    (op,) = read_csv(folder, "OpBasicInfo.csv")
    blocks = CASES[name].m // BLOCK_M
    dims = int(op["Block Dim"]), int(op["Mix Block Dim"])
    if "kernel" not in op["Op Name"] or dims not in {(blocks, 2 * blocks), (CUBES, 2 * CUBES)}:
        raise RuntimeError(f"Unexpected profiled task {op}")

    # Preserve per-block records even if both waves use the same core IDs.
    cores = read_csv(folder, "PipeUtilization.csv")
    units = {"cube0", "vector0", "vector1"}
    if any(sum(r["sub_block_id"] == unit for r in cores) not in {CUBES, blocks} for unit in units):
        raise RuntimeError(f"Incomplete per-core records in {folder}")
    return op, cores


def profile(args, log):
    durations = {name: [] for name in args.cases}
    with (args.out / "per_core.csv").open("x", newline="") as stream:
        writer = None
        for sample in range(1, args.repeat + 1):
            # Alternate the order to balance first-launch and clock drift effects.
            for name in (args.cases if sample % 2 else reversed(args.cases)):
                op, cores = capture(args, name, sample)
                us = float(op["Task Duration(us)"])
                log(
                    f"{name} sample {sample} | {CASES[name].report(us)} | "
                    f"block/mix {op['Block Dim']}/{op['Mix Block Dim']} | "
                    f"current/rated MHz {op.get('Current Freq')}/{op.get('Rated Freq')}"
                )
                durations[name].append(us)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=["case", "sample", "task_us", *cores[0]])
                    writer.writeheader()
                for row in cores:
                    writer.writerow({"case": name, "sample": sample, "task_us": us, **row})
                stream.flush()

    medians = {name: median(times) for name, times in durations.items()}
    for name, us in medians.items():
        shape = CASES[name]
        gap = us - shape.target_us
        status = "met" if gap <= 0 else f"missed by {gap:.4f} us"
        log(f"{name} median | {shape.report(us)} | {TARGET_MFU:.0%} MFU target {status}")
    if "S1" in medians and "S2" in medians:
        delta = CASES["S2"].metrics(medians["S2"])[1] - CASES["S1"].metrics(medians["S1"])[1]
        log(f"S2 minus S1 | {medians['S2'] - medians['S1']:+.4f} us | {100 * delta:+.2f} MFU percentage points")


def test_shape_and_metrics():
    """CPU-only checks for useful work, physical peak and tile coverage."""
    expected = {
        "S1": (56, 20, 18_790_481_920, 5_009_408),
        "S2": (28, 40, 18_790_481_920, 4_470_784),
        "S4": (28, 80, 37_580_963_840, 7_092_224),
        "S5": (56, 80, 75_161_927_680, 8_941_568),
    }
    for name, (blocks, tiles, flops, gm_bytes) in expected.items():
        shape = CASES[name]
        assert shape.m == blocks * BLOCK_M and shape.n == tiles * BLOCK_N
        assert blocks % CUBES == 0 and shape.flops == flops
        assert shape.gm_bytes == gm_bytes
        for block in range(blocks):
            offset = (block % 4) * (tiles // 4)
            assert {(i + offset) % tiles for i in range(tiles)} == set(range(tiles))
        _, mfu, gbps, bwu = shape.metrics(shape.target_us)
        assert math.isclose(mfu, TARGET_MFU)
        assert math.isclose(gbps, gm_bytes / (shape.target_us * 1e3))
        assert math.isclose(bwu, gbps / PEAK_GBPS)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--msprof-op", action="store_true", help="Measure MFU and BWU after verification (default)")
    modes.add_argument("--check-only", action="store_true", help="Verify selected kernels without profiling")
    modes.add_argument("--worker", choices=CASES, help=argparse.SUPPRESS)
    parser.add_argument("--case", choices=CASES, help="Run one shape (default compares S1 and S2)")
    parser.add_argument("--repeat", type=int, default=4, help="Independent samples per shape (default 4)")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--out", type=Path, help="Empty directory for reports and generated sources")
    args = parser.parse_args()
    if args.repeat < 1 or args.warmup < 0:
        parser.error("--repeat must be positive and --warmup must be nonnegative")
    test_shape_and_metrics()
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        parser.error("This benchmark requires torch_npu and a 28-Cube Ascend 950PR")
    device = torch.device("npu", torch.npu.current_device())
    if torch.npu.get_device_properties(device.index).cube_core_num != CUBES:
        parser.error("This benchmark requires 28 physical Cube cores")
    if args.worker:
        shape = CASES[args.worker]
        run_worker(shape, build_rowmax(shape), device, args.warmup)
        return
    if not args.check_only and shutil.which("msprof") is None:
        parser.error("msprof is missing from PATH. Use --check-only for correctness checks alone.")
    args.cases = (args.case,) if args.case else ("S1", "S2")
    args.out = (args.out or RUNS / ("mfu90-" + "-".join(args.cases).lower())).resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error(f"Preserving existing results in {args.out}. Choose an empty --out directory.")
    print(f"Saving results in {args.out}", flush=True)
    with (args.out / "summary.txt").open("x") as summary:
        def log(message):
            print(message, flush=True)
            print(message, file=summary, flush=True)

        log("E48 BF16 GEMM + FP16 row-max | 28 Cube, 56 Vector | BLOCK 256x256x128 | MAD 128x128x128")
        log(f"Nominal {PEAK_TFLOPS:.4f} TFLOPS, {PEAK_GBPS:g} GB/s | BWU counts useful GM bytes")
        try:
            for name in args.cases:
                shape = CASES[name]
                log(
                    f"{name} {shape.m}x{shape.n}x{K} | {shape.m // BLOCK_M} blocks, {shape.n // BLOCK_N} N tiles | "
                    f"{shape.gm_bytes} GM bytes | {TARGET_MFU:.0%} MFU at {shape.target_us:.4f} us"
                )
                folder = args.out / name
                folder.mkdir()
                kernel = build_rowmax(shape)
                (folder / "kernel.asc").write_text(kernel.get_kernel_source())
                verify(shape, kernel, device)
                log(f"{name} integer, Gaussian and negative FP16 tile-boundary checks passed")
            if not args.check_only:
                log(f"{args.repeat} samples per shape, {args.warmup} warmups each, 256 MiB L2 flush")
                profile(args, log)
        except Exception as exc:
            log(f"FAILED {type(exc).__name__} {exc}")
            raise


if __name__ == "__main__":
    main()
