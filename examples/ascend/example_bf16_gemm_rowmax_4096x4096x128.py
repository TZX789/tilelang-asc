"""Fused BF16 GEMM and FP16 row maximum for the 28-core Ascend 950PR.

This E24A variant accumulates in FP32, converts scores to FP16 in FIXP,
and reduces and stores the row maxima in FP16.
Each mixed Cube/Vector block owns complete rows and writes them once.
The full 4096 x 4096 product never leaves the chip.

Run on an NPU host with
    python examples/ascend/example_bf16_gemm_rowmax_4096x4096x128.py
    python examples/ascend/example_bf16_gemm_rowmax_4096x4096x128.py --msprof-op
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

if __package__:
    from . import example_bf16_gemm_4096x4096x128 as bench
else:
    import example_bf16_gemm_4096x4096x128 as bench

M, N, K = 4096, 4096, 128
GM_BYTES = 2 * (M * K + N * K + M)  # BF16 inputs and one FP16 output per row
BLOCKS = 28
LARGE_BLOCKS = 4
LARGE_M, SMALL_M = 160, 144
BLOCK_N, MAD_N, MAD_K = 256, 128, 64
N_TILES = N // BLOCK_N
B_GROUPS = 4
AIV_ROWS = 80  # The second Vector core gets 80 or 64 rows.


def rowmax_program(*, mad_n=MAD_N, mad_k=MAD_K, l0b_slots=4):
    """Build the fixed-shape TileLang program without compiling or launching it."""
    if mad_n not in (128, 256) or mad_k not in (64, 128) or l0b_slots not in (2, 4):
        raise ValueError("Expected N128/256, K64/128 and two or four L0B slots")
    if mad_n * mad_k * 2 * l0b_slots > 64 * 1024:
        raise ValueError("B tiles exceed 64 KiB of L0B")
    import tilelang.ascend.language as T

    @T.macro
    def load_a(l1a, l0a, rows):
        # Pack each AIV's rows separately, with all K elements resident in L0A.
        for part in T.Unroll(K // mad_k, explicit=True):
            k = part * mad_k
            T.copy(l1a[0:AIV_ROWS, k : k + mad_k], l0a[part, 0, 0:AIV_ROWS, 0:mad_k])
            T.copy(l1a[AIV_ROWS:rows, k : k + mad_k], l0a[part, 1, 0 : rows - AIV_ROWS, 0:mad_k])

    @T.macro
    def compute_tile(l1b, l0a, l0b, l0c, rows):
        # Both row groups share each B load. Each gets its own zero-origin
        # L0C tile so FIXP can convert it independently.
        for slot in T.Unroll(BLOCK_N // mad_n, explicit=True):
            col = slot * mad_n
            for part in T.serial(K // mad_k, annotations={"multi_buffer_eligible": [l0b]}):
                with T.Stage(0):
                    k = part * mad_k
                    T.copy(l1b[col : col + mad_n, k : k + mad_k], l0b)
                    for group in T.Unroll(2, explicit=True):
                        height = T.min(AIV_ROWS, rows - group * AIV_ROWS)
                        T.gemm(
                            l0a[part, group, 0:height, 0:mad_k],
                            l0b,
                            l0c[slot, group, 0:height, 0:mad_n],
                            transpose_B=True,
                            clear_accum=part == 0,
                            unit_flag_ctrl=T.Select(part + 1 == K // mad_k, 3, 2),
                        )

    @T.macro
    def update_max(l0c, epilogue_ub, max_ub, slot, sid, height):
        # dav-950 requires single-destination FIXP for FP32 -> FP16.
        # Each VF load covers 128 FP16 columns. Fold a wide tile before vcmax.
        T.copy(
            l0c[slot, sid, 0:height, 0:mad_n],
            epilogue_ub[0:height, 0:mad_n],
            unit_flag_ctrl=3,
        )
        with T.SimdVF():
            mask_full = T.simd.pset(16, "PAT_ALL")
            mask_one = T.simd.pset(16, "PAT_VL1")
            for r in T.serial(height):
                scores = T.simd.vld(epilogue_ub[r, 0], "NORM")
                if mad_n == 256:
                    other = T.simd.vld(epilogue_ub[r, 128], "NORM")
                    scores = T.simd.vmax(scores, other, mask_full)
                prev = T.simd.vld(max_ub[r, 0], "BRC_B16")
                merged = T.simd.vcmax(T.simd.vmax(scores, prev, mask_full), mask_full)
                T.simd.vsts(max_ub[r, 0], merged, mask_one, "ONEPT_B16")

    @T.prim_func
    def kernel(
        gm_a: T.Tensor((M, K), "bfloat16"),
        gm_b: T.Tensor((N, K), "bfloat16"),
        gm_d: T.Tensor((M, 1), "float16"),
    ):
        with T.MixedKernel(BLOCKS) as (block_idx, sid):
            l1a = T.alloc_l1((LARGE_M, K), "bfloat16")
            l1b = T.alloc_l1((BLOCK_N, K), "bfloat16")
            l0a = T.alloc_l0a((K // mad_k, 2, AIV_ROWS, mad_k), "bfloat16")
            l0b = T.alloc_l0b((mad_n, mad_k), "bfloat16")
            l0c = T.alloc_l0c((BLOCK_N // mad_n, 2, AIV_ROWS, mad_n), "float32")
            epilogue_ub = T.alloc_shared((AIV_ROWS, mad_n), "float16")
            # Initialize one full FP16 vector, then store only the valid rows.
            max_ub = T.alloc_shared((128, 1), "float16")

            # At most 64 KiB of B slots fit in L0B. Only the incoming results rotate
            # in UB, so the running maximum survives all 16 iterations.
            T.annotate_buffer_versions({l1a: 1, l1b: 4, l0a: 1, l0b: l0b_slots, epilogue_ub: (2, "auto"), max_ub: 1})
            T.set_mmad_direction("n")

            # 4 x 160 + 24 x 144 = 4096. Each preceding large block shifts
            # the first row of this block forward by 16. Keep each size
            # test local to its stage to preserve the Cube/FIXP ordering.
            start = block_idx * SMALL_M + T.min(block_idx, LARGE_BLOCKS) * (LARGE_M - SMALL_M)
            rows = T.Select(block_idx < LARGE_BLOCKS, LARGE_M, SMALL_M)
            with T.SimdVF():
                mask = T.simd.pset(16, "PAT_ALL")
                initial = T.simd.vdup(-T.infinity("float16"), "float16", mask)
                T.simd.vsts(max_ub[0, 0], initial, mask, "NORM_B16")
            with T.Task():
                T.copy(gm_a[start : start + rows, 0:K], l1a[0:rows, 0:K], l2_cache_ctrl=0)
            if block_idx < LARGE_BLOCKS:
                load_a(l1a, l0a, LARGE_M)
            else:
                load_a(l1a, l0a, SMALL_M)

            # Stagger B reads across four starting tiles (0, 4, 8, 12).
            # Buffer versions follow iteration order, independent of the offset.
            offset = (block_idx % B_GROUPS) * (N_TILES // B_GROUPS)
            for n_tile in T.Pipelined(
                N_TILES, num_stages=1, annotations={"enable_offset": True, "multi_buffer_eligible": [l0c]}
            ):
                col = ((n_tile + offset) % N_TILES) * BLOCK_N
                with T.Task():
                    T.copy(gm_b[col : col + BLOCK_N, 0:K], l1b, l2_cache_ctrl=0)
                if block_idx < LARGE_BLOCKS:
                    compute_tile(l1b, l0a, l0b, l0c, LARGE_M)
                else:
                    compute_tile(l1b, l0a, l0b, l0c, SMALL_M)

                with T.Stage(0):
                    for slot in T.Unroll(BLOCK_N // mad_n, explicit=True):
                        # Give each unrolled transfer its own scheduling scope.
                        for _ in T.serial(1):
                            if sid == 0 or block_idx < LARGE_BLOCKS:
                                update_max(l0c, epilogue_ub, max_ub, slot, sid, AIV_ROWS)
                            else:
                                update_max(l0c, epilogue_ub, max_ub, slot, sid, SMALL_M - AIV_ROWS)

            with T.Stage(0):
                first = start + sid * AIV_ROWS
                if sid == 0 or block_idx < LARGE_BLOCKS:
                    T.copy(max_ub[0:AIV_ROWS, 0:1], gm_d[first : first + AIV_ROWS, 0:1], l2_cache_ctrl=4)
                else:
                    T.copy(max_ub[0 : SMALL_M - AIV_ROWS, 0:1], gm_d[first : start + SMALL_M, 0:1], l2_cache_ctrl=4)

    return kernel


def build_rowmax(*, target=None, mad_n=MAD_N, mad_k=MAD_K, l0b_slots=4, debug=False):
    """Compile kernel(a, b, d) with BF16 inputs and a [4096, 1] FP16 output."""
    import tilelang

    return tilelang.compile(
        rowmax_program(mad_n=mad_n, mad_k=mad_k, l0b_slots=l0b_slots),
        target=target,
        compile_flags=["--cce-disable-vf-stack-reserved-ubuf", "--cce-disable-asc-reserved-ubuf"] + (["-g"] if debug else []),
    )


def _integer_inputs(gen):
    a = torch.randint(-2, 3, (M, K), generator=gen, dtype=torch.int32)
    b = torch.randint(-2, 3, (N, K), generator=gen, dtype=torch.int32)
    return a.bfloat16(), b.bfloat16()


def verify_fp16_rowmax(kernel, device):
    """Check integer and Gaussian inputs, then FP16 rounding and row ownership."""
    gen = torch.Generator().manual_seed(0)
    d = torch.full((M, 1), float("-inf"), dtype=torch.float16, device=device)
    a, b = _integer_inputs(gen)
    kernel(a.to(device), b.to(device), d)
    torch.testing.assert_close(d.cpu().float(), bench.ref_program(a, b), rtol=0, atol=0)

    a = torch.randn((M, K), generator=gen, dtype=torch.float32).bfloat16()
    b = torch.randn((N, K), generator=gen, dtype=torch.float32).bfloat16()
    d.fill_(float("-inf"))
    kernel(a.to(device), b.to(device), d)
    torch.testing.assert_close(d.cpu().float(), bench.ref_program(a, b), rtol=1e-2, atol=1e-2)

    # Within each group of 1024 rows, FP16 spacing equals scale. The winning
    # score is -(1024 + row % 1024 + 0.25) * scale, a quarter step below
    # a distinct representable value for every row.
    rows = torch.arange(M)
    lanes = torch.arange(64)
    scale = 2 ** (rows // 1024)
    a = torch.zeros((M, K), dtype=torch.bfloat16)
    b = torch.full((N, K), -128, dtype=torch.bfloat16)
    a[rows, rows % 64] = scale.to(a.dtype)
    a[:, 64] = (16 + (rows % 1024) // 64) * scale
    a[:, 65] = scale
    b[(lanes % 32) * MAD_N + 2 * lanes + 1, lanes] = -lanes.to(b.dtype)
    b[:, 64] = -64
    b[:, 65] = -0.25

    # Positive infinity catches missing writes and accidental atomic maxima.
    d.fill_(float("inf"))
    kernel(a.to(device), b.to(device), d)
    expected = -((1024 + rows % 1024) * scale).half()
    torch.testing.assert_close(d.cpu().flatten(), expected, rtol=0, atol=0)


def _run_worker(kernel, device, args):
    """Keep input preparation and correctness checks outside profiled launches."""
    a_cpu, b_cpu = _integer_inputs(torch.Generator().manual_seed(0))
    a, b = a_cpu.to(device), b_cpu.to(device)
    initial = torch.full((M, 1), float("-inf"), dtype=torch.float16, device=device)
    d = initial.clone()

    def launch():
        d.copy_(initial)
        kernel(a, b, d)

    cache = None
    if not args.no_flush_l2:
        cache = torch.empty((16384, 4096), dtype=torch.int32, device=device)  # 256 MiB
        cache.sum(dim=1, dtype=cache.dtype)
        torch.npu.synchronize(device)

    for i in range(args.warmup):
        launch()
        if i == 0 and os.environ.get("DEEPGEMM_VERIFY", "1") != "0":
            torch.testing.assert_close(d.cpu().float(), bench.ref_program(a_cpu, b_cpu), rtol=0, atol=0)
    torch.npu.synchronize(device)

    for _ in range(args.repeat):
        if cache is not None:
            cache.sum(dim=1, dtype=cache.dtype)
        launch()
    torch.npu.synchronize(device)


def _profile(args):
    """Profile this script's FP16 worker using the original msprof timing protocol."""
    if shutil.which("msprof") is None:
        raise RuntimeError("`msprof` CLI not found in PATH")

    with tempfile.TemporaryDirectory(prefix="msprof_fp16_rowmax_") as out_dir:
        cmd = [
            "msprof",
            "op",
            "--aic-metrics=Default",
            "--kernel-name=kernel",
            f"--launch-count={args.repeat}",
            f"--launch-skip-before-match={args.warmup}",
            "--replay-mode=kernel",
            f"--output={out_dir}",
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            f"--warmup={args.warmup}",
            f"--repeat={args.repeat}",
        ]
        if args.no_flush_l2:
            cmd.append("--no-flush-l2")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode:
            raise RuntimeError(f"msprof op failed for FP16 row-max\n{proc.stdout}\n{proc.stderr}")
        metrics = bench._parse_msprof_op_output(Path(out_dir), proc.stdout)

    us = float(metrics["duration_us"])
    flops = 2 * M * N * K
    mfu = bench._compute_mfu(flops, us, bench._peak_bf16_tflops(BLOCKS))
    gbps, bwu = bench._compute_bwu(GM_BYTES, us, bench._peak_bw_gbps())
    print(
        f"E24A FP16 row-max | {us:.3f} us | {flops / (us * 1e6):.2f} TFLOPS | "
        f"MFU {mfu:.2%} | {gbps:.2f} GB/s | BWU {bwu:.2%}"
    )

    def ratio(pipe):
        value = metrics[f"aic_{pipe}_ratio"]
        return "N/A" if value is None else f"{value:.1%}"

    print(f"MAC {ratio('mac')} | Scal {ratio('scalar')} | MTE2 {ratio('mte2')} | FIXP {ratio('fixpipe')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--msprof-op", action="store_true", help="report latency, MFU and BWU after verification")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--no-flush-l2", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.warmup < 0 or args.repeat < 1:
        parser.error("--warmup must be nonnegative and --repeat must be positive")

    device = torch.device("npu", torch.npu.current_device())
    cores = torch.npu.get_device_properties(device.index).cube_core_num
    if cores != BLOCKS:
        raise RuntimeError(f"This schedule requires {BLOCKS} Cube cores, found {cores}")

    kernel = build_rowmax()
    if args.worker:
        _run_worker(kernel, device, args)
        return

    verify_fp16_rowmax(kernel, device)
    print("BF16 GEMM and FP16 row-max checks passed", flush=True)
    if args.msprof_op:
        _profile(args)


if __name__ == "__main__":
    main()
