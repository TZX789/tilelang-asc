"""Compare independent and persistent M tiles for BF16 NT GEMM with FP16 row maxima.

    python examples/ascend/test_bf16_gemm_rowmax_persistent_m.py --msprof-op

P0 uses the E48 schedule with 56 independent blocks. P1-P3 assign blocks b and
b+28 to the same Cube and its two AIVs. Each output row still reduces all of N.
"""

import argparse
import csv
import re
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


SHAPE = bench.Shape(14336, 10240)
M, N = SHAPE
K = bench.K
BLOCK_M, BLOCK_N = 256, 256
MAD_M, MAD_N = 128, 128
TILES = N // BLOCK_N
CUBES = bench.CUBES
STRIDE = CUBES * BLOCK_M
CASES = {
    "P0": "E48, two waves of independent blocks",
    "P1": "two sequential M tiles per block",
    "P2": f"one {2 * TILES}-step loop, prefetch A1 and replace L0A after the final A0 MMAD",
    "P3": f"one {2 * TILES}-step loop, prefetch A1 and replace each L0A half after its last use",
}
DEFAULT_OUT = bench.RUNS / f"mfu90-persistent-m-{M}x{N}x{K}"


def persistent_program(name):
    """Preserve E48's N traversal, operand sizes, unit flags and two UB score slots."""
    import tilelang.ascend.language as T

    if name not in ("P1", "P2", "P3"):
        raise ValueError(name)
    flat = name != "P1"
    incremental = name == "P3"
    passes, steps = (1, 2 * TILES) if flat else (2, TILES)
    panels = 2 if flat else 1

    @T.prim_func
    def kernel(
        gm_a: T.Tensor((M, K), "bfloat16"),
        gm_b: T.Tensor((N, K), "bfloat16"),
        gm_d: T.Tensor((M, 1), "float16"),
    ):
        with T.Kernel(CUBES) as block_idx:
            l1a = T.alloc_l1((panels, BLOCK_M, K), "bfloat16")
            l1b = T.alloc_l1((4, BLOCK_N, K), "bfloat16")
            l0a = T.alloc_l0a((2, MAD_M, K), "bfloat16")
            l0b = T.alloc_l0b((2, MAD_N, K), "bfloat16")
            l0c = T.alloc_l0c((2, 2, MAD_M, MAD_N), "float32")
            scores = T.alloc_shared((2, MAD_M, MAD_N), "float16")
            maxima = T.alloc_shared((panels, MAD_M, 1), "float16")

            with T.Cube():
                T.set_mmad_direction("n")
                offset = (block_idx % 4) * (TILES // 4)
                for sweep in T.serial(passes):
                    start = block_idx * BLOCK_M + sweep * STRIDE
                    # Four L1B and two L0B free-slot signals, as in E48.
                    for i in T.Unroll(4, explicit=True):
                        T.ascend_set_flag("MTE1_MTE2", i)
                    for i in T.Unroll(2, explicit=True):
                        T.ascend_set_flag("M_MTE1", i)
                    T.copy(gm_a[start : start + BLOCK_M, 0:K], l1a[0, 0:BLOCK_M, 0:K], l2_cache_ctrl=0)
                    T.ascend_set_flag("MTE2_MTE1", 4)
                    T.ascend_wait_flag("MTE2_MTE1", 4)
                    for group in T.Unroll(2, explicit=True):
                        row = group * MAD_M
                        T.copy(l1a[0, row : row + MAD_M, 0:K], l0a[group, 0:MAD_M, 0:K])

                    for step in T.serial(steps):
                        col = ((step + offset) % TILES) * BLOCK_N
                        ring = step % 4
                        T.ascend_wait_flag("MTE1_MTE2", ring)
                        T.copy(gm_b[col : col + BLOCK_N, 0:K], l1b[ring, 0:BLOCK_N, 0:K], l2_cache_ctrl=0)
                        T.ascend_set_flag("MTE2_MTE1", ring)
                        if flat and step == TILES - 2:
                            next_start = start + STRIDE
                            T.copy(gm_a[next_start : next_start + BLOCK_M, 0:K], l1a[1, 0:BLOCK_M, 0:K], l2_cache_ctrl=0)
                            T.ascend_set_flag("MTE2_MTE1", 5)

                        T.ascend_wait_flag("MTE2_MTE1", ring)
                        for slot in T.Unroll(2, explicit=True):
                            lo = slot * MAD_N
                            T.ascend_wait_flag("M_MTE1", slot)
                            T.copy(l1b[ring, lo : lo + MAD_N, 0:K], l0b[slot, 0:MAD_N, 0:K])
                            T.ascend_set_flag("MTE1_M", slot)
                            if slot == 1:
                                T.ascend_set_flag("MTE1_MTE2", ring)
                            T.ascend_wait_flag("MTE1_M", slot)
                            for index in T.Unroll(2, explicit=True):
                                group = 1 - index
                                T.gemm(
                                    l0a[group, 0:MAD_M, 0:K],
                                    l0b[slot, 0:MAD_N, 0:K],
                                    l0c[slot, group, 0:MAD_M, 0:MAD_N],
                                    transpose_B=True,
                                    clear_accum=True,
                                    unit_flag_ctrl=3,
                                )
                                if incremental and slot == 1 and step == TILES - 1:
                                    # P3 releases group 1 before issuing the last group 0 MMAD.
                                    T.ascend_set_flag("M_MTE1", 2 + group)
                                    if index == 0:
                                        T.ascend_wait_flag("MTE2_MTE1", 5)
                                    T.ascend_wait_flag("M_MTE1", 2 + group)
                                    row = group * MAD_M
                                    T.copy(l1a[1, row : row + MAD_M, 0:K], l0a[group, 0:MAD_M, 0:K])
                            if flat and not incremental and slot == 1 and step == TILES - 1:
                                # P2 releases the entire A tile after both MMADs.
                                T.ascend_set_flag("M_MTE1", 2)
                                T.ascend_wait_flag("MTE2_MTE1", 5)
                                T.ascend_wait_flag("M_MTE1", 2)
                                for index in T.Unroll(2, explicit=True):
                                    group = 1 - index
                                    row = group * MAD_M
                                    T.copy(l1a[1, row : row + MAD_M, 0:K], l0a[group, 0:MAD_M, 0:K])
                            # The next B load and its MTE1 -> M flag follow the A reload
                            # on the same pipe, so M cannot read a partially replaced A.
                            T.ascend_set_flag("M_MTE1", slot)
                            for index in T.Unroll(2, explicit=True):
                                group = 1 - index
                                # The Cube addresses AIV1's flag bank at offset 16.
                                flag = 16 * group + slot
                                T.ascend_cross_core_wait_flag(4, "PIPE_FIX", flag)
                                T.copy(
                                    l0c[slot, group, 0:MAD_M, 0:MAD_N],
                                    scores[slot, 0:MAD_M, 0:MAD_N],
                                    sub_blockid=group,
                                    unit_flag_ctrl=3,
                                )
                                T.ascend_cross_core_set_flag(4, "PIPE_FIX", flag + 2)

                    for i in T.Unroll(4, explicit=True):
                        T.ascend_wait_flag("MTE1_MTE2", i)
                    for slot in T.Unroll(2, explicit=True):
                        T.ascend_wait_flag("M_MTE1", slot)
                    if not flat:
                        # Drain local events before reinitializing the P1 rings.
                        T.ascend_pipe_barrier("PIPE_ALL")
                for slot in T.Unroll(2, explicit=True):
                    for group in T.Unroll(2, explicit=True):
                        T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 16 * group + slot)

            with T.Vector(vector=2) as sid:
                # Carry the free/ready handshake across both sweeps. Reissuing
                # the free signals at the boundary could signal a slot twice.
                for slot in T.Unroll(2, explicit=True):
                    T.ascend_cross_core_set_flag(4, "PIPE_V", slot)
                for sweep in T.serial(passes):
                    start = block_idx * BLOCK_M + sweep * STRIDE + sid * MAD_M
                    with T.SimdVF():
                        mask = T.simd.pset(16, "PAT_ALL")
                        initial = T.simd.vdup(-T.infinity("float16"), "float16", mask)
                        for p in T.Unroll(panels, explicit=True):
                            T.simd.vsts(maxima[p, 0, 0], initial, mask, "NORM_B16")
                    for step in T.serial(steps):
                        panel = step // TILES if flat else 0
                        for slot in T.Unroll(2, explicit=True):
                            T.ascend_cross_core_wait_flag(4, "PIPE_V", slot + 2)
                            with T.SimdVF():
                                full = T.simd.pset(16, "PAT_ALL")
                                one = T.simd.pset(16, "PAT_VL1")
                                for r in T.serial(MAD_M):
                                    values = T.simd.vld(scores[slot, r, 0], "NORM")
                                    prev = T.simd.vld(maxima[panel, r, 0], "BRC_B16")
                                    result = T.simd.vcmax(T.simd.vmax(values, prev, full), full)
                                    T.simd.vsts(maxima[panel, r, 0], result, one, "ONEPT_B16")
                            T.ascend_cross_core_set_flag(4, "PIPE_V", slot)
                        if flat and step == TILES - 1:
                            T.ascend_set_flag("V_MTE3", 0)
                            T.ascend_wait_flag("V_MTE3", 0)
                            T.copy(maxima[0, 0:MAD_M, 0:1], gm_d[start : start + MAD_M, 0:1], l2_cache_ctrl=4)

                    first = start + (panels - 1) * STRIDE
                    T.ascend_set_flag("V_MTE3", 1)
                    T.ascend_wait_flag("V_MTE3", 1)
                    T.copy(maxima[panels - 1, 0:MAD_M, 0:1], gm_d[first : first + MAD_M, 0:1], l2_cache_ctrl=4)
                    if not flat:
                        # Protect the single maximum buffer across the two P1 sweeps.
                        T.ascend_set_flag("MTE3_V", 0)
                        T.ascend_wait_flag("MTE3_V", 0)

    return kernel


def build(name):
    if name == "P0":
        return bench.build_rowmax(SHAPE)
    import tilelang

    return tilelang.compile(
        persistent_program(name),
        target="ascend",
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False},
        compile_flags=["--cce-disable-vf-stack-reserved-ubuf", "--cce-disable-asc-reserved-ubuf"],
    )


def check_source(name, source):
    """Reject accidental merging/reordering of the two transition schedules."""
    if name == "P0":
        return
    ops = re.findall(r"asc_(mmad|copy_l12l0a|copy_l12l0b)\(", source)
    order = "".join({"mmad": "M", "copy_l12l0a": "A", "copy_l12l0b": "B"}[op] for op in ops)
    expected = {"P1": "AABMMBMM", "P2": "AABMMBMMAA", "P3": "AABMMBMAMA"}
    if order != expected[name]:
        raise RuntimeError(f"{name} unexpected L0 load and MMAD order {order}, expected {expected[name]}")
    if source.count("asc_copy_l0c2ub(") != 4 or source.count("asc_quant_mode>(1)") != 4:
        raise RuntimeError(f"{name} expected four FP32-to-FP16 FIXP copies per tile")
    if name != "P1" and not all(re.search(rf"==\s*{n}\b", source) for n in (TILES - 2, TILES - 1)):
        raise RuntimeError(f"{name} missing A1 prefetch or replacement guard")


def transition_inputs():
    """A0 wins on its last N tile, A1 on its first, for all four stagger offsets."""
    row = torch.arange(M)
    block = row // BLOCK_M
    panel = block // CUBES
    group = (row % BLOCK_M) // MAD_M
    # Give the two AIVs and both M panels different winners. A stale A0 or
    # a maximum carried over from A0 must fail even when the last B tile changes.
    lane = (block % 4) * 4 + 2 * panel + group
    a = torch.zeros((M, K), dtype=torch.bfloat16)
    a[row, lane] = (1 + row % MAD_M).bfloat16()
    b = torch.zeros((N, K), dtype=torch.bfloat16)
    for stagger in range(4):
        first = stagger * (TILES // 4)
        for p in range(2):
            for g in range(2):
                tile = (first - 1 + p) % TILES
                col = tile * BLOCK_N + (BLOCK_N - 1 if p == 0 else 0)
                b[col, 4 * stagger + 2 * p + g] = 8 - 4 * p - g
    expected = ((1 + row % MAD_M) * (8 - 4 * panel - group)).half()
    return a, b, expected[:, None]


def test_persistent_schedule():
    assert (M, N, K) == (14336, 10240, 128)
    assert M == 2 * STRIDE and N == TILES * BLOCK_N and CUBES % 4 == 0
    assert SHAPE.flops == 37_580_963_840 and SHAPE.gm_bytes == 6_320_128
    assert abs(SHAPE.metrics(SHAPE.target_us)[1] - bench.TARGET_MFU) < 1e-10
    for block in range(CUBES):
        offset = block % 4 * (TILES // 4)
        for p in range(2):
            tiles = [(offset + step) % TILES for step in range(p * TILES, (p + 1) * TILES)]
            assert sorted(tiles) == list(range(TILES))
            assert tiles[0] == ((block + p * CUBES) % 4) * (TILES // 4)


def verify(name, folder, device):
    kernel = build(name)
    source = kernel.get_kernel_source()
    (folder / "kernel.asc").write_text(source)
    check_source(name, source)
    bench.verify(SHAPE, kernel, device)
    a, b, expected = transition_inputs()
    out = torch.full((M, 1), float("inf"), device=device, dtype=torch.float16)
    kernel(a.to(device), b.to(device), out)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def run_logged(command, logfile):
    with logfile.open("x") as output:
        proc = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT)
    if proc.returncode:
        tail = logfile.read_text(errors="replace").splitlines()[-12:]
        raise RuntimeError(f"Exit {proc.returncode}, see {logfile}\n" + "\n".join(tail))


def capture(args, name, sample):
    folder = args.out / name / f"clean-{sample}"
    folder.mkdir()
    command = [
        "msprof", "op", "--aic-metrics=Default", "--kernel-name=kernel",
        "--launch-count=1", f"--launch-skip-before-match={args.warmup}",
        "--replay-mode=kernel", f"--output={folder}",
        sys.executable, str(Path(__file__).resolve()), "--worker", name, f"--warmup={args.warmup}",
    ]
    run_logged(command, folder.with_suffix(".log"))
    (op,) = bench.read_csv(folder, "OpBasicInfo.csv")
    blocks = 2 * CUBES if name == "P0" else CUBES
    dims = int(op["Block Dim"]), int(op["Mix Block Dim"])
    if "kernel" not in op["Op Name"] or dims not in {(blocks, 2 * blocks), (CUBES, 2 * CUBES)}:
        raise RuntimeError(f"Unexpected task for {name} in {folder}: {op}")
    cores = bench.read_csv(folder, "PipeUtilization.csv")
    # Some profiler versions aggregate both waves on the physical IDs.
    counts = [sum(row["sub_block_id"] == unit for row in cores) for unit in ("cube0", "vector0", "vector1")]
    if len(set(counts)) != 1 or counts[0] not in {CUBES, blocks}:
        raise RuntimeError(f"Incomplete per-core counts {counts} in {folder}")
    return op, cores


def profile(args, cases, log):
    durations = {name: [] for name in cases}
    failed = set()
    with (args.out / "per_core.csv").open("x", newline="") as stream:
        writer = None
        for i in range(args.repeat):
            # Rotate starting position to balance order across four rounds.
            shift = i % len(cases)
            for name in cases[shift:] + cases[:shift]:
                if name in failed:
                    continue
                try:
                    op, cores = capture(args, name, i + 1)
                    us = float(op["Task Duration(us)"])
                    log(
                        f"{name} sample {i + 1} | {SHAPE.report(us)} | "
                        f"block/mix {op['Block Dim']}/{op['Mix Block Dim']} | "
                        f"current/rated MHz {op.get('Current Freq')}/{op.get('Rated Freq')}"
                    )
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=["case", "sample", "task_us", *cores[0]])
                        writer.writeheader()
                    for row in cores:
                        writer.writerow({"case": name, "sample": i + 1, "task_us": us, **row})
                    stream.flush()
                    durations[name].append(us)
                except (RuntimeError, ValueError, OSError, KeyError) as exc:
                    failed.add(name)
                    log(f"{name} profiling FAILED | {exc}")

    medians = {name: median(times) for name, times in durations.items() if len(times) == args.repeat}
    for name, us in medians.items():
        gap = us - SHAPE.target_us
        status = "met" if gap <= 0 else f"missed by {gap:.4f} us"
        log(f"{name} median | {SHAPE.report(us)} | {bench.TARGET_MFU:.0%} MFU target {status}")
        if "P0" in medians and name != "P0":
            delta = SHAPE.metrics(us)[1] - SHAPE.metrics(medians["P0"])[1]
            log(f"{name} vs P0 | {medians['P0'] / us:.3f}x throughput | {100 * delta:+.2f} MFU percentage points")
    if "P3" in medians and "P2" in medians:
        log(f"P3 minus P2 median latency | {medians['P3'] - medians['P2']:+.4f} us")
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--msprof-op", action="store_true", help="Verify and then profile (default)")
    modes.add_argument("--check-only", action="store_true", help="Verify on NPU without profiling")
    modes.add_argument("--worker", choices=CASES, help=argparse.SUPPRESS)
    modes.add_argument("--verify", choices=CASES, help=argparse.SUPPRESS)
    parser.add_argument("--case", choices=CASES, help="Run just one variant (default runs all four)")
    parser.add_argument("--repeat", type=int, default=4, help="Independent samples per variant (default 4)")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--out", type=Path, help="Empty directory for results")
    args = parser.parse_args()
    if args.repeat < 1 or args.warmup < 0:
        parser.error("--repeat must be positive and --warmup must be nonnegative")
    test_persistent_schedule()
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        parser.error("This benchmark requires torch_npu and a 28-Cube Ascend 950PR")
    device = torch.device("npu", torch.npu.current_device())
    if torch.npu.get_device_properties(device.index).cube_core_num != CUBES:
        parser.error("This benchmark requires 28 physical Cube cores")
    if args.worker:
        bench.run_worker(SHAPE, build(args.worker), device, args.warmup)
        return
    if args.verify:
        verify(args.verify, args.out, device)
        return
    if not args.check_only and shutil.which("msprof") is None:
        parser.error("msprof is missing from PATH. Use --check-only for correctness checks alone.")
    suffix = (f"-{args.case.lower()}" if args.case else "") + ("-check" if args.check_only else "")
    args.out = (args.out or DEFAULT_OUT.with_name(DEFAULT_OUT.name + suffix)).resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error(f"Preserving existing results in {args.out}. Choose an empty --out directory.")
    print(f"Saving results in {args.out}", flush=True)
    failed = set()
    verified = []
    with (args.out / "summary.txt").open("x") as summary:
        def log(message):
            print(message, flush=True)
            print(message, file=summary, flush=True)

        log(f"BF16 NT GEMM + FP16 row-max {M}x{N}x{K} | 28 Cubes | MAD 128x128x128 | unit flag 3")
        log(
            f"Nominal {bench.PEAK_TFLOPS:.4f} TFLOPS | {bench.TARGET_MFU:.0%} MFU at {SHAPE.target_us:.4f} us | "
            f"BWU uses {SHAPE.gm_bytes} useful GM bytes and {bench.PEAK_GBPS:g} GB/s"
        )
        for name in ([args.case] if args.case else CASES):
            log(f"{name} {CASES[name]}")
            folder = args.out / name
            folder.mkdir()
            try:
                command = [sys.executable, str(Path(__file__).resolve()), "--verify", name, "--out", str(folder)]
                run_logged(command, folder / "correctness.log")
                verified.append(name)
                log(f"{name} passed integer, Gaussian, negative FP16 and M-transition checks")
            except (RuntimeError, OSError) as exc:
                failed.add(name)
                log(f"{name} verification FAILED | {exc}")
        if verified and not args.check_only:
            log(f"{args.repeat} samples per variant, {args.warmup} warmups each, 256 MiB L2 flush")
            failed.update(profile(args, verified, log))
        if failed:
            log(f"Incomplete benchmark | failed variants {sorted(failed)}")
            raise SystemExit(1)


if __name__ == "__main__":
    main()
