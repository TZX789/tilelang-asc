"""Benchmark bf16_gemm_nt with MXFP8 epilogue output (M=4096, N=4096, K=128).

Two modes in one file:
1. Driver / pytest mode (default):
   - Queries `_heuristics.pyx` for BF16->MXFP8 (`epilogue_kind="fp8"`).
   - Runs `msprof op` in a subprocess, parses device duration and AIC pipe ratios,
     and prints achieved TFLOPS, BF16 MFU%, BW(GB/s), and BWU%.
2. Worker mode (`--worker`):
   - Executed inside `msprof op` / `msprof op simulator` to warm up, verify numerical
     correctness (dequantizing FP8 + UE8M0 SFD), optionally flush L2, and launch
     `build_bf16_gemm(..., out_dtype="float8_e4m3fn", epilogue_kind="fp8")`.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path

import torch

# Allow importing `examples.ascend.deepgemm` when run directly without shadowing
# an installed `tilelang` package in site-packages if `<repo>/build` is absent.
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    if (REPO_ROOT / "build" / "lib").exists() and (REPO_ROOT / "build" / "tvm").exists():
        sys.path.insert(0, str(REPO_ROOT))
    else:
        sys.path.append(str(REPO_ROOT))

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from test_fp8_gemm_nt_msprof_op import (
    DEFAULT_AIC_CLOCK_MHZ,
    DEFAULT_NUM_CORES,
    _aic_clock_mhz,
    _ceil_div,
    parse_msprof_op_output,
    requires_ascend,
)

try:
    import pytest
except ImportError:
    pytest = None

M = 4096
N = 4096
K = 128

# Ascend 950PR BF16 peak throughput & memory bandwidth constants.
# Peak HBM bandwidth on Ascend 950PR: 1.6 TB/s = 1600 GB/s (override via DEEPGEMM_PEAK_BW_GBPS).
BF16_FLOPS_PER_CYCLE = 8192
DEFAULT_PEAK_BW_GBPS = 1600.0
DEFAULT_SIM_SOC = "Ascend950PR_9579"
DEFAULT_MSPROF_OUT_DIR = THIS_DIR / "msprof_op_bf16_4096x4096x128"
DEFAULT_SIM_OUT_DIR = THIS_DIR / "msprof_op_sim_bf16_4096x4096x128"


def _peak_bf16_tflops(num_cores: int, clock_mhz: float | None = None) -> float:
    clk = _aic_clock_mhz() if clock_mhz is None else clock_mhz
    return num_cores * BF16_FLOPS_PER_CYCLE * clk * 1e6 / 1e12


def _peak_bw_gbps() -> float:
    return float(os.environ.get("DEEPGEMM_PEAK_BW_GBPS", str(DEFAULT_PEAK_BW_GBPS)))


def _compute_mfu(flops: float, latency_us: float, peak_tflops: float) -> float:
    achieved_tflops = flops / (latency_us * 1e-6) / 1e12
    return achieved_tflops / peak_tflops


def _bf16_to_fp8_gemm_bytes(m: int, n: int, k: int) -> float:
    """Minimum algorithmic GM traffic in bytes for BF16 A[M,K], B[N,K] -> MXFP8 D[M,N] + SFD[N/64,M] int16."""
    return float(m * k * 2 + n * k * 2 + m * n * 1 + m * (n // 32))


def _compute_bwu(total_bytes: float, latency_us: float, peak_bw_gbps: float) -> tuple[float, float]:
    """Return (achieved_bw_gbps, bwu_ratio) using decimal GB/s (1 TB/s = 1000 GB/s)."""
    achieved_bw_gbps = total_bytes / (latency_us * 1e-6) / 1e9
    return achieved_bw_gbps, achieved_bw_gbps / peak_bw_gbps


def _dequantize_mxfp8(d_fp8: torch.Tensor, sfd_i16: torch.Tensor) -> torch.Tensor:
    """Dequantize FP8 E4M3 output [M, N] using packed UE8M0 scales [N//64, M] int16."""
    m, n = d_fp8.shape
    sfd_u16 = sfd_i16.view(torch.uint16).to(torch.int32)
    exp_lo = sfd_u16 & 0xFF
    exp_hi = (sfd_u16 >> 8) & 0xFF
    # Interleave per-32-element exponents along N: [N//64, 2, M] -> [N//32, M] -> [M, N//32].
    exp = torch.stack((exp_lo, exp_hi), dim=1).reshape(n // 32, m).T
    scale = torch.ldexp(torch.ones_like(exp, dtype=torch.float32), exp - 127)
    return (d_fp8.float().reshape(m, n // 32, 32) * scale.unsqueeze(-1)).reshape(m, n)


def resolve_heuristic_config(
    num_cores: int = DEFAULT_NUM_CORES,
    *,
    l2_ctrl_store_cd: int = 2,
):
    """Query `select_gemm_config` (`_heuristics.pyx`) for BF16->MXFP8 epilogue (4096x4096x128)."""
    from examples.ascend.deepgemm.config import GemmDesc, GemmType, Major, execution_config, select_gemm_config

    desc = GemmDesc(
        m=M,
        n=N,
        k=K,
        a_dtype="bfloat16",
        b_dtype="bfloat16",
        cd_dtype="float8_e4m3fn",
        major_a=Major.K,
        major_b=Major.K,
        acc=False,
        gemm_type=GemmType.Normal,
        expected_m=M,
        expected_k=K,
        num_cores=num_cores,
        epilogue_kind="fp8",
        outer_stride_a=K,
        outer_stride_b=K,
        outer_stride_d=N,
    )
    cfg = execution_config(desc, select_gemm_config(desc))
    return replace(cfg, l2_ctrl_store_cd=l2_ctrl_store_cd)


def format_strategy(cfg) -> str:
    m_tiles = _ceil_div(M, cfg.block_m)
    n_tiles = _ceil_div(N, cfg.block_n)
    total_tiles = m_tiles * n_tiles
    waves = _ceil_div(total_tiles, cfg.num_blocks)
    return "\n".join(
        [
            f"Strategy for bf16_gemm_nt -> MXFP8 (M={M}, N={N}, K={K}, in=bfloat16, out=float8_e4m3fn, cores={cfg.num_blocks}):",
            f"  Tiling         : BLOCK={cfg.block_m}x{cfg.block_n}x{cfg.block_k}, MAD={cfg.mad_m}x{cfg.mad_n}x{cfg.mad_k}",
            f"  Tile grid      : {m_tiles}x{n_tiles}={total_tiles} tiles ({waves} waves on {cfg.num_blocks} cores)",
            f"  Multibuffering : L1={cfg.num_l1_stages}, L0A/L0B={cfg.num_l0_stages}, L0C=1, UB={cfg.num_epilogue_stages}",
            f"  L2 & Epilogue  : l2_ctrl=(A:{cfg.l2_ctrl_a}, B:{cfg.l2_ctrl_b}, CD:{cfg.l2_ctrl_store_cd}), "
            f"direct_store={cfg.direct_store}, epilogue=fp8",
        ]
    )


def build_command(
    *,
    output_dir: Path,
    warmup: int = 3,
    launch_count: int = 1,
    aic_metrics: str = "Default",
    kernel_name: str = "kernel",
    replay_mode: str = "kernel",
    flush_l2: bool = True,
    python_exe: str | None = None,
) -> list[str]:
    cmd = [
        "msprof",
        "op",
        f"--aic-metrics={aic_metrics}",
        f"--kernel-name={kernel_name}",
        f"--launch-count={launch_count}",
        f"--launch-skip-before-match={warmup}",
        f"--replay-mode={replay_mode}",
        f"--output={output_dir}",
        python_exe or sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--warmup",
        str(warmup),
        "--repeat",
        str(launch_count),
    ]
    if not flush_l2:
        cmd.append("--no-flush-l2")
    return cmd


def build_simulator_command(
    *,
    output_dir: Path,
    soc_version: str | None = None,
    warmup: int = 0,
    launch_count: int = 1,
    aic_metrics: str = "PipeUtilization,ResourceConflictRatio",
    kernel_name: str | None = None,
    dump: bool = True,
    core_id: str | None = None,
    python_exe: str | None = None,
) -> list[str]:
    soc = soc_version or os.environ.get("DEEPGEMM_SIM_SOC") or os.environ.get("SIM_SOC") or DEFAULT_SIM_SOC
    cmd = [
        "msprof",
        "op",
        "simulator",
        f"--soc-version={soc}",
        f"--launch-count={launch_count}",
        f"--aic-metrics={aic_metrics}",
        f"--dump={'on' if dump else 'off'}",
        f"--output={output_dir}",
    ]
    if kernel_name:
        cmd.append(f"--kernel-name={kernel_name}")
    if warmup > 0:
        cmd.append(f"--launch-skip-before-match={warmup}")
    if core_id is not None:
        cmd.append(f"--core-id={core_id}")
    cmd.extend(
        [
            python_exe or sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--warmup",
            str(warmup),
            "--repeat",
            str(launch_count),
            "--no-flush-l2",
        ]
    )
    return cmd


def run_worker(*, warmup: int = 3, repeat: int = 1, flush_l2: bool = True) -> None:
    """Compile and execute bf16->MXFP8 GEMM (4096x4096x128) inside `msprof op` / `msprof op simulator`."""
    from examples.ascend.deepgemm.config import GemmType, Major
    from examples.ascend.deepgemm.kernels import build_bf16_gemm

    device = torch.device("npu", torch.npu.current_device())
    num_cores = int(os.environ.get("DEEPGEMM_NUM_CORES", str(torch.npu.get_device_properties(device.index).cube_core_num)))
    cfg = resolve_heuristic_config(num_cores)
    # Dynamic M, static N & K, BF16 inputs -> MXFP8 (float8_e4m3fn + int16 UE8M0 scales) via AIV epilogue.
    kernel = build_bf16_gemm(None, N, K, Major.K, Major.K, "float8_e4m3fn", False, cfg, "fp8", GemmType.Normal)

    # Prepare inputs on CPU and H2D-copy so no extra NPU init/cast kernels pollute simulator capture.
    gen = torch.Generator().manual_seed(0)
    a_cpu = torch.randint(-2, 3, (M, K), generator=gen, dtype=torch.int32).to(torch.bfloat16)
    b_cpu = torch.randint(-2, 3, (N, K), generator=gen, dtype=torch.int32).to(torch.bfloat16)
    a = a_cpu.to(device)
    b = b_cpu.to(device)
    d = torch.empty((M, N), device=device, dtype=torch.float8_e4m3fn)
    sfd = torch.empty((N // 64, M), device=device, dtype=torch.int16)

    cache_buf = None
    if flush_l2:
        cache_buf = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.int32, device=device)
        cache_buf.view(-1, 4096).sum(dim=1, dtype=cache_buf.dtype)
        torch.npu.synchronize(device)

    verify = os.environ.get("DEEPGEMM_VERIFY", "1") != "0"
    verified = False
    for idx in range(warmup):
        kernel(a, b, d, 1.0, sfd)
        if verify and idx == 0:
            torch.npu.synchronize(device)
            expected = a_cpu.float() @ b_cpu.float().T
            actual = _dequantize_mxfp8(d.cpu(), sfd.cpu())
            torch.testing.assert_close(actual, expected, rtol=0.15, atol=0.5)
            verified = True
    torch.npu.synchronize(device)

    for _ in range(repeat):
        if cache_buf is not None:
            cache_buf.view(-1, 4096).sum(dim=1, dtype=cache_buf.dtype)
        kernel(a, b, d, 1.0, sfd)
    torch.npu.synchronize(device)

    if verify and not verified:
        expected = a_cpu.float() @ b_cpu.float().T
        actual = _dequantize_mxfp8(d.cpu(), sfd.cpu())
        torch.testing.assert_close(actual, expected, rtol=0.15, atol=0.5)


def run_simulator_analysis(
    *,
    output_dir: Path | None = None,
    soc_version: str | None = None,
    warmup: int | None = None,
    launch_count: int | None = None,
    aic_metrics: str | None = None,
    kernel_name: str | None = None,
    dump: bool = True,
    core_id: str | None = None,
) -> Path:
    """Run `msprof op simulator` on bf16_gemm_nt (4096x4096x128) and report all output file paths."""
    if shutil.which("msprof") is None:
        raise RuntimeError("`msprof` CLI not found in PATH")

    out_dir = Path(output_dir or os.environ.get("DEEPGEMM_SIM_OUT_DIR", str(DEFAULT_SIM_OUT_DIR)))
    if out_dir.resolve() != THIS_DIR.resolve() and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sim_warmup = int(os.environ.get("DEEPGEMM_SIM_WARMUP", "0")) if warmup is None else warmup
    sim_launches = int(os.environ.get("DEEPGEMM_SIM_LAUNCH_COUNT", "1")) if launch_count is None else launch_count
    sim_metrics = aic_metrics or os.environ.get("DEEPGEMM_SIM_METRICS", "PipeUtilization,ResourceConflictRatio")
    sim_kernel = kernel_name if kernel_name is not None else os.environ.get("DEEPGEMM_SIM_KERNEL_NAME")
    sim_core_id = core_id if core_id is not None else os.environ.get("DEEPGEMM_SIM_CORE_ID")

    cmd = build_simulator_command(
        output_dir=out_dir,
        soc_version=soc_version,
        warmup=sim_warmup,
        launch_count=sim_launches,
        aic_metrics=sim_metrics,
        kernel_name=sim_kernel,
        dump=dump,
        core_id=sim_core_id,
    )
    print(f"\nRunning simulator command:\n  {' '.join(cmd)}")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"msprof op simulator failed (exit {proc.returncode}):\n"
            f"CMD: {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    opprof_dirs = sorted(out_dir.rglob("OPPROF_*"))
    trace_files = sorted(out_dir.rglob("trace.json"))
    viz_files = sorted(out_dir.rglob("visualize_data.bin"))
    dump_dirs = sorted(p for p in out_dir.rglob("dump") if p.is_dir())
    csv_files = sorted(out_dir.rglob("*.csv"))

    if not opprof_dirs and not trace_files and not csv_files:
        raise RuntimeError(
            f"msprof op simulator exited 0 but produced NO output files in {out_dir}.\n"
            f"CMD: {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    print(f"\n=== msprof op simulator output summary ({out_dir}) ===")
    print(f"  Output root       : {out_dir}")
    print(f"  OPPROF dir(s)     : {[str(p) for p in opprof_dirs] or 'none found'}")
    print(f"  Trace JSON        : {[str(p) for p in trace_files] or 'none found'}")
    print(f"  Insight visualize : {[str(p) for p in viz_files] or 'none found'}")
    print(f"  Dump dir(s)       : {[str(p) for p in dump_dirs] or 'none found'}")
    print(f"  CSV report(s)     : {[str(p) for p in csv_files] or 'none found'}")
    return out_dir


def test_bf16_4096x4096x128_mfu_formula_and_command():
    """Host-side check verifying BF16 peak TFLOPS, MFU math, and `msprof op` CLI."""
    flops = 2.0 * M * N * K
    assert flops == 4_294_967_296.0
    peak = _peak_bf16_tflops(DEFAULT_NUM_CORES, DEFAULT_AIC_CLOCK_MHZ)
    assert abs(peak - 378.4704) < 1e-3
    # At 100 us, achieved = 42.95 TFLOPS -> MFU = 42.95 / 378.47 ≈ 11.35%.
    mfu = _compute_mfu(flops, 100.0, peak)
    assert abs(mfu - (flops / 100e-6 / 1e12) / peak) < 1e-9

    total_bytes = _bf16_to_fp8_gemm_bytes(M, N, K)
    assert total_bytes == 19_398_656.0
    bw_gbps, bwu = _compute_bwu(total_bytes, 100.0, DEFAULT_PEAK_BW_GBPS)
    assert abs(bw_gbps - (total_bytes / 100e-6 / 1e9)) < 1e-9
    assert abs(bwu - bw_gbps / DEFAULT_PEAK_BW_GBPS) < 1e-9

    # Sanity-check MXFP8 dequantization (scale = 2^(128-127) = 2.0 on lo, 2^(127-127) = 1.0 on hi).
    d_test = torch.ones((2, 64), dtype=torch.float8_e4m3fn)
    sfd_test = torch.full((1, 2), (127 << 8) | 128, dtype=torch.int16)
    deq = _dequantize_mxfp8(d_test, sfd_test)
    assert torch.all(deq[:, :32] == 2.0) and torch.all(deq[:, 32:] == 1.0)

    cmd = build_command(output_dir=Path("/tmp/test_bf16_4096x4096x128"))
    assert cmd[:2] == ["msprof", "op"]
    assert "--worker" in cmd

    sim_cmd = build_simulator_command(output_dir=Path("/tmp/test_bf16_4096x4096x128_sim"))
    assert sim_cmd[:3] == ["msprof", "op", "simulator"]
    assert any(arg.startswith("--soc-version=") for arg in sim_cmd)
    assert not any(arg.startswith("--kernel-name=") for arg in sim_cmd)
    assert not any(arg.startswith("--launch-skip-before-match=") for arg in sim_cmd)
    assert "--dump=on" in sim_cmd
    assert "--no-flush-l2" in sim_cmd


@requires_ascend
def test_bf16_4096x4096x128_mfu():
    """Run `msprof op` on bf16_gemm_nt (M=4096, N=4096, K=128) and output its BF16 MFU."""
    if shutil.which("msprof") is None:
        msg = "`msprof` CLI not found in PATH"
        if pytest is not None:
            pytest.skip(msg)
        raise unittest.SkipTest(msg)

    warmup = int(os.environ.get("DEEPGEMM_MSPROF_WARMUP", "3"))
    launch_count = int(os.environ.get("DEEPGEMM_MSPROF_LAUNCH_COUNT", "1"))
    aic_metrics = os.environ.get("DEEPGEMM_MSPROF_METRICS", "Default")
    kernel_name = os.environ.get("DEEPGEMM_MSPROF_KERNEL_NAME", "kernel")
    flush_l2 = os.environ.get("DEEPGEMM_MSPROF_FLUSH_L2", "1") != "0"
    keep_raw = os.environ.get("DEEPGEMM_MSPROF_KEEP_RAW", "0") == "1"
    out_dir = Path(os.environ.get("DEEPGEMM_MSPROF_OUT_DIR", str(DEFAULT_MSPROF_OUT_DIR)))
    if out_dir.resolve() != THIS_DIR.resolve() and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("npu", torch.npu.current_device())
    num_cores = int(os.environ.get("DEEPGEMM_NUM_CORES", str(torch.npu.get_device_properties(device.index).cube_core_num)))
    cfg = resolve_heuristic_config(num_cores)
    clock_mhz = _aic_clock_mhz()
    peak_bf16_tflops = _peak_bf16_tflops(num_cores, clock_mhz)
    peak_bw_gbps = _peak_bw_gbps()
    flops = 2.0 * M * N * K
    total_bytes = _bf16_to_fp8_gemm_bytes(M, N, K)

    cmd = build_command(
        output_dir=out_dir,
        warmup=warmup,
        launch_count=launch_count,
        aic_metrics=aic_metrics,
        kernel_name=kernel_name,
        flush_l2=flush_l2,
    )
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"msprof op failed (exit {proc.returncode}):\n"
            f"CMD: {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    try:
        metrics = parse_msprof_op_output(out_dir, proc.stdout)
    except RuntimeError as exc:
        raise RuntimeError(
            f"{exc}\nCMD: {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        ) from exc
    tflops = flops / (metrics.duration_us * 1e-6) / 1e12
    mfu_pct = _compute_mfu(flops, metrics.duration_us, peak_bf16_tflops) * 100.0
    bw_gbps, bwu = _compute_bwu(total_bytes, metrics.duration_us, peak_bw_gbps)
    bwu_pct = bwu * 100.0
    if not keep_raw:
        shutil.rmtree(out_dir, ignore_errors=True)

    print(
        f"\n=== bf16_gemm_nt (M={M}, N={N}, K={K}) `msprof op` MFU/BWU Benchmark on {device} "
        f"(cores={num_cores}, clock={clock_mhz:.0f}MHz, peak_bf16={peak_bf16_tflops:.2f} TFLOPS, "
        f"peak_bw={peak_bw_gbps:.0f} GB/s) ==="
    )
    print(format_strategy(cfg))
    print(
        f"\n{'Shape':<14} {'BLOCK (MxNxK)':<14} {'MAD (MxNxK)':<14} {'Cores':>5} | "
        f"{'Dur (us)':>10} {'TFLOPS':>8} {'MFU%':>7} {'BW(GB/s)':>9} {'BWU%':>7} | "
        f"{'MAC%':>6} {'Scal%':>6} {'MTE2%':>6} {'FIXP%':>6}"
    )
    print("-" * 126)
    fmt_pct = lambda v: "   N/A" if v is None else f"{v * 100:>5.1f}%"
    print(
        f"{f'{M}x{N}x{K}':<14} {f'{cfg.block_m}x{cfg.block_n}x{cfg.block_k}':<14} "
        f"{f'{cfg.mad_m}x{cfg.mad_n}x{cfg.mad_k}':<14} {cfg.num_blocks:>5} | "
        f"{metrics.duration_us:>10.2f} {tflops:>8.2f} {mfu_pct:>6.2f}% {bw_gbps:>9.2f} {bwu_pct:>6.2f}% | "
        f"{fmt_pct(metrics.aic_mac_ratio)} {fmt_pct(metrics.aic_scalar_ratio)} "
        f"{fmt_pct(metrics.aic_mte2_ratio)} {fmt_pct(metrics.aic_fixpipe_ratio)}"
    )


@requires_ascend
def test_bf16_4096x4096x128_simulator():
    """Run `msprof op simulator` on bf16_gemm_nt (M=4096, N=4096, K=128) and keep output files."""
    if shutil.which("msprof") is None:
        msg = "`msprof` CLI not found in PATH"
        if pytest is not None:
            pytest.skip(msg)
        raise unittest.SkipTest(msg)

    out_dir = run_simulator_analysis()
    assert out_dir.exists()


def _parse_cli_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="bf16_gemm_nt 4096x4096x128 msprof op MFU benchmark")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--no-flush-l2", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        cli = _parse_cli_args(sys.argv[1:])
        run_worker(warmup=cli.warmup, repeat=cli.repeat, flush_l2=not cli.no_flush_l2)
    elif pytest is not None:
        raise SystemExit(pytest.main([__file__, "-s", *sys.argv[1:]]))
    else:
        class _Runner(unittest.TestCase):
            def test_formula_and_command(self):
                test_bf16_4096x4096x128_mfu_formula_and_command()

            def test_mfu(self):
                test_bf16_4096x4096x128_mfu()

            def test_simulator(self):
                test_bf16_4096x4096x128_simulator()

        unittest.main()
