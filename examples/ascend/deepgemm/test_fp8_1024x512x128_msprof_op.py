"""Measure fp8_gemm_nt (M=1024, N=512, K=128) using `msprof op` and report its heuristics strategy.

Includes two NPU benchmarks:
1. `test_fp8_1024x512x128_msprof_op`:
   Profiles the default heuristic config (`block_k=256, mad_k=128, num_l1_stages=4`).
2. `test_fp8_1024x512x128_bk128_l1x2_compare_msprof_op`:
   Profiles a modified config with `block_k=128, mad_k=128` and doubled L1
   multibuffering (`num_l1_stages=8`) side-by-side against the default heuristic.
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
    DEFAULT_NUM_CORES,
    _aic_clock_mhz,
    _ceil_div,
    _compute_mfu,
    _peak_fp8_tflops,
    parse_msprof_op_output,
    requires_ascend,
)

try:
    import pytest
except ImportError:
    pytest = None

M = 1024
N = 512
K = 128
CUSTOM_BLOCK_K = 128
CUSTOM_MAD_K = 128  # keep 1 inner K-MAD step (aligned to MX_SF_DIVISOR=64)


def make_bk128_l1x2_config(base_cfg):
    """Override block_k=128, mad_k=128, and double num_l1_stages (4 -> 8)."""
    assert CUSTOM_BLOCK_K % CUSTOM_MAD_K == 0
    assert CUSTOM_MAD_K % 64 == 0
    return replace(
        base_cfg,
        block_k=CUSTOM_BLOCK_K,
        mad_k=CUSTOM_MAD_K,
        num_l1_stages=base_cfg.num_l1_stages * 2,
        sf_k_blocks=1,
    )


def resolve_config(num_cores: int = DEFAULT_NUM_CORES, variant: str = "default"):
    """Query `select_gemm_config` (`_heuristics.pyx`) and optionally apply the bk128_l1x2 override."""
    from examples.ascend.deepgemm.config import GemmDesc, GemmType, Major, select_gemm_config

    desc = GemmDesc(
        m=M,
        n=N,
        k=K,
        a_dtype="float8_e4m3fn",
        b_dtype="float8_e4m3fn",
        cd_dtype="bfloat16",
        major_a=Major.K,
        major_b=Major.K,
        acc=False,
        gemm_type=GemmType.Normal,
        expected_m=M,
        expected_k=K,
        num_cores=num_cores,
        outer_stride_a=K,
        outer_stride_b=K,
    )
    base_cfg = select_gemm_config(desc)
    if variant == "default":
        return base_cfg
    if variant == "bk128_l1x2":
        return make_bk128_l1x2_config(base_cfg)
    raise ValueError(f"Unknown variant: {variant!r}")


def format_strategy(cfg, label: str = "default") -> str:
    """Format tiling, wave geometry, and multibuffering strategy for display."""
    m_tiles = _ceil_div(M, cfg.block_m)
    n_tiles = _ceil_div(N, cfg.block_n)
    k_blocks = _ceil_div(K, cfg.block_k)
    mad_k_steps = _ceil_div(min(K, cfg.block_k), cfg.mad_k)
    total_tiles = m_tiles * n_tiles
    waves = _ceil_div(total_tiles, cfg.num_blocks)
    lines = [
        f"Strategy [{label}] for fp8_gemm_nt (M={M}, N={N}, K={K}, cd_dtype=bfloat16, cores={cfg.num_blocks}):",
        f"  Tiling         : BLOCK={cfg.block_m}x{cfg.block_n}x{cfg.block_k}, MAD={cfg.mad_m}x{cfg.mad_n}x{cfg.mad_k}",
        f"  Tile grid      : {m_tiles}x{n_tiles}={total_tiles} tiles ({waves} wave on {cfg.num_blocks} cores), "
        f"k_blocks={k_blocks}, mad_k_steps={mad_k_steps}",
        f"  Multibuffering : L1={cfg.num_l1_stages}, L1_SF={cfg.num_l1_sf_stages} (sf_k_blocks={cfg.sf_k_blocks}), "
        f"L0A/L0B={cfg.num_l0_stages}, L0C=1, UB={cfg.num_epilogue_stages}",
        f"  L2 control     : l2_ctrl=(A:{cfg.l2_ctrl_a}, B:{cfg.l2_ctrl_b}, CD:{cfg.l2_ctrl_store_cd})",
    ]
    if hasattr(cfg, "direct_store"):
        lines.append(
            f"  Epilogue/Res   : direct_store={cfg.direct_store}, dual_aiv_dequant={cfg.dual_aiv_dequant}, "
            f"resident=(A:{cfg.resident_a}, B:{cfg.resident_b}, SF:{cfg.resident_sf})"
        )
    return "\n".join(lines)


def build_command(
    *,
    variant: str = "default",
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
        "--variant",
        variant,
        "--warmup",
        str(warmup),
        "--repeat",
        str(launch_count),
    ]
    if not flush_l2:
        cmd.append("--no-flush-l2")
    return cmd


def run_worker(variant: str = "default", *, warmup: int = 3, repeat: int = 1, flush_l2: bool = True) -> None:
    """Compile and execute fp8_gemm_nt (1024x512x128) with the requested config inside `msprof op`."""
    from examples.ascend.deepgemm.config import Major
    from examples.ascend.deepgemm.kernels import load_kernels

    device = torch.device("npu", torch.npu.current_device())
    num_cores = int(os.environ.get("DEEPGEMM_NUM_CORES", str(torch.npu.get_device_properties(device.index).cube_core_num)))
    cfg = resolve_config(num_cores, variant)
    build_fp8_gemm = load_kernels(os.environ.get("TILELANG_DEEPGEMM_LOOP_ORDER", "mnk")).build_fp8_gemm

    # Match dense fp8_gemm_nt default: dynamic M, static N=512, K=128.
    kernel = build_fp8_gemm(None, N, K, Major.K, Major.K, "bfloat16", False, cfg, with_alpha=False)

    sf_k_pairs = _ceil_div(K, 64)
    a_data = torch.randint(-2, 3, (M, K), device=device, dtype=torch.int32).float().to(torch.float8_e4m3fn)
    b_data = torch.randint(-2, 3, (N, K), device=device, dtype=torch.int32).float().to(torch.float8_e4m3fn)
    # Physical scale layout expected directly by build_fp8_gemm: [ceil(K/64), MN] int16.
    sfa = torch.full((sf_k_pairs, M), 0x7F7F, dtype=torch.int16, device=device)
    sfb = torch.full((sf_k_pairs, N), 0x7F7F, dtype=torch.int16, device=device)
    d = torch.empty((M, N), device=device, dtype=torch.bfloat16)

    cache_buf = None
    if flush_l2:
        cache_buf = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.int32, device=device)
        cache_buf.view(-1, 4096).sum(dim=1, dtype=cache_buf.dtype)
        torch.npu.synchronize(device)

    for idx in range(warmup):
        kernel(a_data, b_data, sfa, sfb, d, 1.0)
        if idx == 0:
            torch.npu.synchronize(device)
            expected = (a_data.float().cpu() @ b_data.float().cpu().T).bfloat16()
            torch.testing.assert_close(d.cpu(), expected, rtol=1e-2, atol=1e-2)
    torch.npu.synchronize(device)

    for _ in range(repeat):
        if cache_buf is not None:
            cache_buf.view(-1, 4096).sum(dim=1, dtype=cache_buf.dtype)
        kernel(a_data, b_data, sfa, sfb, d, 1.0)
    torch.npu.synchronize(device)


def _profile_variant(
    variant: str,
    *,
    case_dir: Path,
    num_cores: int,
    peak_fp8_tflops: float,
    warmup: int,
    launch_count: int,
    aic_metrics: str,
    kernel_name: str,
    flush_l2: bool,
    keep_raw: bool,
):
    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True, exist_ok=True)

    cmd = build_command(
        variant=variant,
        output_dir=case_dir,
        warmup=warmup,
        launch_count=launch_count,
        aic_metrics=aic_metrics,
        kernel_name=kernel_name,
        flush_l2=flush_l2,
    )
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"msprof op failed for variant={variant} (exit {proc.returncode}):\n"
            f"CMD: {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    metrics = parse_msprof_op_output(case_dir, proc.stdout)
    cfg = resolve_config(num_cores, variant)
    flops = 2.0 * M * N * K
    tflops = flops / (metrics.duration_us * 1e-6) / 1e12
    mfu_pct = _compute_mfu(flops, metrics.duration_us, peak_fp8_tflops) * 100.0
    if not keep_raw:
        shutil.rmtree(case_dir, ignore_errors=True)
    return variant, cfg, metrics, tflops, mfu_pct


def _print_table(rows):
    print(
        f"\n{'Variant':<12} {'BLOCK (MxNxK)':<14} {'MAD (MxNxK)':<14} {'L1':>3} {'Cores':>5} | "
        f"{'Dur (us)':>10} {'TFLOPS':>8} {'MFU%':>7} | "
        f"{'MAC%':>6} {'Scal%':>6} {'MTE2%':>6} {'FIXP%':>6}"
    )
    print("-" * 112)
    fmt_pct = lambda v: "   N/A" if v is None else f"{v * 100:>5.1f}%"
    for variant, cfg, metrics, tflops, mfu_pct in rows:
        print(
            f"{variant:<12} {f'{cfg.block_m}x{cfg.block_n}x{cfg.block_k}':<14} "
            f"{f'{cfg.mad_m}x{cfg.mad_n}x{cfg.mad_k}':<14} {cfg.num_l1_stages:>3} {cfg.num_blocks:>5} | "
            f"{metrics.duration_us:>10.2f} {tflops:>8.2f} {mfu_pct:>6.2f}% | "
            f"{fmt_pct(metrics.aic_mac_ratio)} {fmt_pct(metrics.aic_scalar_ratio)} "
            f"{fmt_pct(metrics.aic_mte2_ratio)} {fmt_pct(metrics.aic_fixpipe_ratio)}"
        )


def test_1024x512x128_strategy_and_command():
    """Host-side check verifying default & bk128_l1x2 strategies, SRAM limits, and `msprof op` CLI."""
    from test_fp8_gemm_nt_strategy import _query_fp8_nt

    base_cfg = _query_fp8_nt(M, N, K, cd_dtype="bfloat16", num_cores=DEFAULT_NUM_CORES)
    mod_cfg = make_bk128_l1x2_config(base_cfg)
    print("\n" + format_strategy(base_cfg, "default"))
    print("\n" + format_strategy(mod_cfg, "bk128_l1x2"))

    assert base_cfg.block_m == 160 and base_cfg.block_n == 128 and base_cfg.block_k == 256
    assert base_cfg.mad_m == 160 and base_cfg.mad_n == 128 and base_cfg.mad_k == 128
    assert base_cfg.num_l1_stages == 4 and base_cfg.num_l0_stages == 2 and base_cfg.num_epilogue_stages == 1
    assert base_cfg.num_blocks == DEFAULT_NUM_CORES

    assert mod_cfg.block_m == 160 and mod_cfg.block_n == 128 and mod_cfg.block_k == 128
    assert mod_cfg.mad_m == 160 and mod_cfg.mad_n == 128 and mod_cfg.mad_k == 128
    assert mod_cfg.num_l1_stages == 8 and mod_cfg.num_l0_stages == 2
    assert mod_cfg.mad_m * mod_cfg.mad_k * mod_cfg.num_l0_stages <= 64 * 1024
    assert mod_cfg.mad_n * mod_cfg.mad_k * mod_cfg.num_l0_stages <= 64 * 1024
    ab_l1 = (mod_cfg.block_m + mod_cfg.block_n) * mod_cfg.block_k * mod_cfg.num_l1_stages
    sf_l1 = (mod_cfg.block_m + mod_cfg.block_n) * (mod_cfg.block_k // 64) * 2 * mod_cfg.sf_k_blocks * mod_cfg.num_l1_sf_stages
    assert ab_l1 + sf_l1 <= 512 * 1024

    for variant in ("default", "bk128_l1x2"):
        cmd = build_command(variant=variant, output_dir=Path(f"/tmp/test_fp8_1024x512x128_{variant}"))
        assert cmd[:2] == ["msprof", "op"]
        assert "--variant" in cmd and variant in cmd


@requires_ascend
def test_fp8_1024x512x128_msprof_op():
    """Run `msprof op` on default heuristic fp8_gemm_nt (M=1024, N=512, K=128)."""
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
    out_dir = Path(os.environ.get("DEEPGEMM_MSPROF_OUT_DIR", "/tmp/msprof_op_fp8_1024x512x128"))

    device = torch.device("npu", torch.npu.current_device())
    num_cores = int(os.environ.get("DEEPGEMM_NUM_CORES", str(torch.npu.get_device_properties(device.index).cube_core_num)))
    clock_mhz = _aic_clock_mhz()
    peak_fp8_tflops = _peak_fp8_tflops(num_cores, clock_mhz)

    row = _profile_variant(
        "default",
        case_dir=out_dir / "default",
        num_cores=num_cores,
        peak_fp8_tflops=peak_fp8_tflops,
        warmup=warmup,
        launch_count=launch_count,
        aic_metrics=aic_metrics,
        kernel_name=kernel_name,
        flush_l2=flush_l2,
        keep_raw=keep_raw,
    )

    print(
        f"\n=== fp8_gemm_nt (M={M}, N={N}, K={K}) Default `msprof op` Benchmark on {device} "
        f"(cores={num_cores}, clock={clock_mhz:.0f}MHz, peak_fp8={peak_fp8_tflops:.2f} TFLOPS) ==="
    )
    print(format_strategy(row[1], "default"))
    _print_table([row])


@requires_ascend
def test_fp8_1024x512x128_bk128_l1x2_compare_msprof_op():
    """Compare block_k=128 + doubled L1 stages (L1=8) vs default heuristic (block_k=256, L1=4)."""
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
    out_root = Path(os.environ.get("DEEPGEMM_MSPROF_OUT_DIR", "/tmp/msprof_op_fp8_1024x512x128_compare"))
    out_root.mkdir(parents=True, exist_ok=True)

    device = torch.device("npu", torch.npu.current_device())
    num_cores = int(os.environ.get("DEEPGEMM_NUM_CORES", str(torch.npu.get_device_properties(device.index).cube_core_num)))
    clock_mhz = _aic_clock_mhz()
    peak_fp8_tflops = _peak_fp8_tflops(num_cores, clock_mhz)

    rows = [
        _profile_variant(
            variant,
            case_dir=out_root / variant,
            num_cores=num_cores,
            peak_fp8_tflops=peak_fp8_tflops,
            warmup=warmup,
            launch_count=launch_count,
            aic_metrics=aic_metrics,
            kernel_name=kernel_name,
            flush_l2=flush_l2,
            keep_raw=keep_raw,
        )
        for variant in ("bk128_l1x2", "default")
    ]

    print(
        f"\n=== fp8_gemm_nt (M={M}, N={N}, K={K}) `msprof op` Comparison on {device} "
        f"(cores={num_cores}, clock={clock_mhz:.0f}MHz, peak_fp8={peak_fp8_tflops:.2f} TFLOPS) ==="
    )
    for variant, cfg, *_ in rows:
        print(format_strategy(cfg, variant))
    _print_table(rows)

    mod_us = rows[0][2].duration_us
    default_us = rows[1][2].duration_us
    ratio = default_us / mod_us
    print(
        f"\nSummary: bk128_l1x2 (L1={rows[0][1].num_l1_stages}, {mod_us:.2f} us) vs "
        f"default (L1={rows[1][1].num_l1_stages}, {default_us:.2f} us) | "
        f"ratio (default/bk128_l1x2) = {ratio:.4f} ({(ratio - 1.0) * 100:+.2f}% speedup)"
    )


def _parse_cli_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="fp8_gemm_nt 1024x512x128 msprof op benchmark")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--variant", choices=("default", "bk128_l1x2"), default="default")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--no-flush-l2", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        cli = _parse_cli_args(sys.argv[1:])
        run_worker(cli.variant, warmup=cli.warmup, repeat=cli.repeat, flush_l2=not cli.no_flush_l2)
    elif pytest is not None:
        raise SystemExit(pytest.main([__file__, "-s", *sys.argv[1:]]))
    else:
        class _Runner(unittest.TestCase):
            def test_strategy_and_command(self):
                test_1024x512x128_strategy_and_command()

            def test_msprof_op(self):
                test_fp8_1024x512x128_msprof_op()

            def test_bk128_l1x2_compare(self):
                test_fp8_1024x512x128_bk128_l1x2_compare_msprof_op()

        unittest.main()
