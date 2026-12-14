"""Compare alternating A panels against E48 on a 28-Cube Ascend 950PR.

    python examples/ascend/test_bf16_gemm_rowmax_strategy_c.py --msprof-op

C256 is the original Strategy C with two 256-row panels per block.
C128 uses two 128-row panels to cover all 28 cores at M=7168.
Both keep one B256 tile in L0B across the two panel visits.
"""

import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path
from statistics import median

import torch

if __package__:
    from . import test_bf16_gemm_rowmax_s1_s2 as bench
else:
    import test_bf16_gemm_rowmax_s1_s2 as bench


M, N, K = 7168, 5120, 128
BLOCK_N, MAD_N = 256, 128
TILES = N // BLOCK_N
SHAPE = bench.Shape(M, N)
PANELS = {"C256": 256, "C128": 128}
BLOCKS = {"E48": M // 256, **{name: M // (2 * rows) for name, rows in PANELS.items()}}
DEFAULT_OUT = bench.RUNS / "mfu90-strategy-c-7168x5120x128"


def strategy_c_program(panel_rows):
    """Each block owns two adjacent A panels and a separate maximum for every row."""
    import tilelang.ascend.language as T

    if panel_rows not in PANELS.values():
        raise ValueError("Strategy C supports 128 or 256 rows per panel")
    rows = panel_rows // 2  # Each AIV reduces one half of both panels.
    block_m = 2 * panel_rows

    @T.macro
    def load_panel(l1a, l0a, panel):
        for group in T.Unroll(2, explicit=True):
            first = panel * panel_rows + group * rows
            T.copy(l1a[first : first + rows, 0:K], l0a[group, 0:rows, 0:K])

    @T.macro
    def visit(l0a, l0b, l0c, scores, maxima, panel, sid):
        for slot in T.Unroll(2, explicit=True):
            for index in T.Unroll(2, explicit=True):
                group = 1 - index
                T.gemm(
                    l0a[group, 0:rows, 0:K],
                    l0b[slot, 0:MAD_N, 0:K],
                    l0c[slot, group, 0:rows, 0:MAD_N],
                    transpose_B=True,
                    clear_accum=True,
                    unit_flag_ctrl=3,
                )
        for slot in T.Unroll(2, explicit=True):
            # Each FIXP transfer has a distinct UB buffer epoch.
            for _ in T.serial(1):
                T.copy(l0c[slot, sid, 0:rows, 0:MAD_N], scores, unit_flag_ctrl=3)
                with T.SimdVF():
                    full = T.simd.pset(16, "PAT_ALL")
                    one = T.simd.pset(16, "PAT_VL1")
                    for r in T.serial(rows):
                        values = T.simd.vld(scores[r, 0], "NORM")
                        prev = T.simd.vld(maxima[panel, r, 0], "BRC_B16")
                        result = T.simd.vcmax(T.simd.vmax(values, prev, full), full)
                        T.simd.vsts(maxima[panel, r, 0], result, one, "ONEPT_B16")

    @T.prim_func
    def kernel(
        gm_a: T.Tensor((M, K), "bfloat16"),
        gm_b: T.Tensor((N, K), "bfloat16"),
        gm_d: T.Tensor((M, 1), "float16"),
    ):
        with T.MixedKernel(M // block_m) as (block_idx, sid):
            l1a = T.alloc_l1((block_m, K), "bfloat16")
            l1b = T.alloc_l1((BLOCK_N, K), "bfloat16")
            l0a = T.alloc_l0a((2, rows, K), "bfloat16")
            l0b = T.alloc_l0b((2, MAD_N, K), "bfloat16")
            l0c = T.alloc_l0c((2, 2, rows, MAD_N), "float32")
            scores = T.alloc_shared((rows, MAD_N), "float16")
            maxima = T.alloc_shared((2, rows, 1), "float16")
            T.annotate_buffer_versions(
                {l1a: 1, l1b: 4, l0a: 1, l0b: 1, l0c: 1, scores: (2, "auto"), maxima: 1}
            )
            T.set_mmad_direction("n")
            start = block_idx * block_m
            with T.SimdVF():
                mask = T.simd.pset(16, "PAT_ALL")
                initial = T.simd.vdup(-T.infinity("float16"), "float16", mask)
                for i in T.Unroll(2 * rows // 128, explicit=True):
                    T.simd.vsts(maxima[i, 0, 0], initial, mask, "NORM_B16")
            with T.Task():
                T.copy(gm_a[start : start + block_m, 0:K], l1a, l2_cache_ctrl=0)
            load_panel(l1a, l0a, 0)

            offset = (block_idx % 4) * (TILES // 4)
            for step in T.Pipelined(TILES, num_stages=1, annotations={"enable_offset": True}):
                col = ((step + offset) % TILES) * BLOCK_N
                with T.Task():
                    T.copy(gm_b[col : col + BLOCK_N, 0:K], l1b, l2_cache_ctrl=0)
                with T.Stage(0):
                    for slot in T.Unroll(2, explicit=True):
                        lo = slot * MAD_N
                        T.copy(l1b[lo : lo + MAD_N, 0:K], l0b[slot, 0:MAD_N, 0:K])
                    # The panel left in L0A by the prior iteration goes first.
                    # Parity follows the iteration, independent of staggered B reads.
                    current = step % 2
                    visit(l0a, l0b, l0c, scores, maxima, current, sid)
                    load_panel(l1a, l0a, 1 - current)
                    visit(l0a, l0b, l0c, scores, maxima, 1 - current, sid)

            with T.Stage(0):
                for panel in T.Unroll(2, explicit=True):
                    first = start + panel * panel_rows + sid * rows
                    T.copy(maxima[panel, 0:rows, 0:1], gm_d[first : first + rows, 0:1], l2_cache_ctrl=4)

    return kernel


def build(name):
    if name == "E48":
        return bench.build_rowmax(SHAPE)
    import tilelang

    return tilelang.compile(
        strategy_c_program(PANELS[name]),
        compile_flags=["--cce-disable-vf-stack-reserved-ubuf", "--cce-disable-asc-reserved-ubuf"],
    )


def test_strategy_c_schedule():
    """CPU checks for panel reuse, complete row ownership and the full-device denominator."""
    assert SHAPE.flops == 9_395_240_960 and SHAPE.gm_bytes == 3_160_064
    assert BLOCKS == {"E48": 28, "C256": 14, "C128": 28}
    for name, panel_rows in PANELS.items():
        rows = panel_rows // 2
        assert panel_rows * K * 2 <= 64 * 1024  # L0A
        assert BLOCK_N * K * 2 <= 64 * 1024  # L0B
        assert panel_rows * BLOCK_N * 4 <= 256 * 1024  # L0C
        written = []
        for block in range(BLOCKS[name]):
            resident = 0
            seen = [[], []]
            for step in range(TILES):
                assert resident == step % 2
                tile = (step + (block % 4) * (TILES // 4)) % TILES
                seen[resident].append(tile)
                resident = 1 - resident
                seen[resident].append(tile)
            for panel in range(2):
                assert sorted(seen[panel]) == list(range(TILES))
                for sid in range(2):
                    first = (block * 2 + panel) * panel_rows + sid * rows
                    written.extend(range(first, first + rows))
        assert written == list(range(M))
        ceiling = BLOCKS[name] / bench.CUBES
        ideal_us = SHAPE.flops / (ceiling * bench.PEAK_TFLOPS * 1e6)
        assert abs(SHAPE.metrics(ideal_us)[1] - ceiling) < 1e-10


def capture(args, name, sample):
    """Profile just the post-flush kernel launch in a clean worker process."""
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
    (op,) = bench.read_csv(folder, "OpBasicInfo.csv")
    blocks = BLOCKS[name]
    dims = int(op["Block Dim"]), int(op["Mix Block Dim"])
    if "kernel" not in op["Op Name"] or dims != (blocks, 2 * blocks):
        raise RuntimeError(f"Unexpected task for {name} in {folder}: {op}")
    cores = bench.read_csv(folder, "PipeUtilization.csv")
    expected = {(i, unit) for i in range(blocks) for unit in ("cube0", "vector0", "vector1")}
    if len(cores) != len(expected) or {(int(r["block_id"]), r["sub_block_id"]) for r in cores} != expected:
        raise RuntimeError(f"Missing or duplicate per-block records in {folder}")
    return op, cores


def profile(args, cases, log):
    durations = {name: [] for name in cases}
    with (args.out / "per_core.csv").open("x", newline="") as stream:
        writer = None
        for i in range(args.repeat):
            # Rotate first position and reverse the second cycle of three samples.
            shift = i % len(cases)
            order = cases[shift:] + cases[:shift]
            if (i // len(cases)) % 2:
                order = order[::-1]
            for name in order:
                op, cores = capture(args, name, i + 1)
                us = float(op["Task Duration(us)"])
                log(
                    f"{name} sample {i + 1} | {SHAPE.report(us)} | "
                    f"block/mix {op['Block Dim']}/{op['Mix Block Dim']} | "
                    f"current/rated MHz {op.get('Current Freq')}/{op.get('Rated Freq')}"
                )
                durations[name].append(us)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=["case", "sample", "task_us", *cores[0]])
                    writer.writeheader()
                for row in cores:
                    writer.writerow({"case": name, "sample": i + 1, "task_us": us, **row})
                stream.flush()

    medians = {name: median(samples) for name, samples in durations.items()}
    for name, us in medians.items():
        mfu = SHAPE.metrics(us)[1]
        active = mfu * bench.CUBES / BLOCKS[name]
        status = "met" if us <= SHAPE.target_us else "missed"
        log(
            f"{name} median | {SHAPE.report(us)} | {bench.TARGET_MFU:.0%} MFU target {status} | "
            f"utilization relative to {BLOCKS[name]} active Cubes {active:.2%}"
        )
        if "E48" in medians and name != "E48":
            delta = mfu - SHAPE.metrics(medians["E48"])[1]
            log(f"{name} vs E48 | {medians['E48'] / us:.3f}x throughput | {delta * 100:+.2f} MFU percentage points")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--msprof-op", action="store_true", help="Verify and then profile (default)")
    modes.add_argument("--check-only", action="store_true", help="Verify on NPU without profiling")
    modes.add_argument("--worker", choices=BLOCKS, help=argparse.SUPPRESS)
    parser.add_argument("--case", choices=BLOCKS, help="Run just one variant (default runs all three)")
    parser.add_argument("--repeat", type=int, default=3, help="Independent samples per variant (default 3)")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--out", type=Path, help="Empty directory for results")
    args = parser.parse_args()
    if args.repeat < 1 or args.warmup < 0:
        parser.error("--repeat must be positive and --warmup must be nonnegative")
    test_strategy_c_schedule()
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        parser.error("This benchmark requires torch_npu and a 28-Cube Ascend 950PR")
    device = torch.device("npu", torch.npu.current_device())
    if torch.npu.get_device_properties(device.index).cube_core_num != bench.CUBES:
        parser.error("This benchmark requires 28 physical Cube cores")
    if args.worker:
        bench.run_worker(SHAPE, build(args.worker), device, args.warmup)
        return
    if not args.check_only and shutil.which("msprof") is None:
        parser.error("msprof is missing from PATH. Use --check-only for correctness checks alone.")
    cases = (args.case,) if args.case else tuple(BLOCKS)
    suffix = (f"-{args.case.lower()}" if args.case else "") + ("-check" if args.check_only else "")
    args.out = (args.out or DEFAULT_OUT.with_name(DEFAULT_OUT.name + suffix)).resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error(f"Preserving existing results in {args.out}. Choose an empty --out directory.")
    print(f"Saving results in {args.out}", flush=True)
    with (args.out / "summary.txt").open("x") as summary:
        def log(message):
            print(message, flush=True)
            print(message, file=summary, flush=True)

        log(f"BF16 NT GEMM + FP16 row-max {M}x{N}x{K} | {TILES} N tiles | unit flag 3")
        log(
            f"Full-device MFU uses 28 Cubes at {bench.PEAK_TFLOPS:.4f} TFLOPS | "
            f"{bench.TARGET_MFU:.0%} MFU at {SHAPE.target_us:.4f} us | "
            f"BWU uses {SHAPE.gm_bytes} useful GM bytes and {bench.PEAK_GBPS:g} GB/s"
        )
        try:
            for name in cases:
                blocks = BLOCKS[name]
                layout = "resident A256" if name == "E48" else f"alternating 2 x A{PANELS[name]}"
                log(f"{name} {layout} | {blocks} blocks | full-device MFU ceiling {blocks / bench.CUBES:.0%}")
                folder = args.out / name
                folder.mkdir()
                kernel = build(name)
                (folder / "kernel.asc").write_text(kernel.get_kernel_source())
                bench.verify(SHAPE, kernel, device)
                log(f"{name} passed integer, Gaussian and negative FP16 tile-boundary checks")
            if not args.check_only:
                log(f"{args.repeat} samples per variant, {args.warmup} warmups each, 256 MiB L2 flush")
                profile(args, cases, log)
        except Exception as exc:
            log(f"FAILED {type(exc).__name__} {exc}")
            raise


if __name__ == "__main__":
    main()
