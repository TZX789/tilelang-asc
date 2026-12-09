"""Measure fp8_gemm_nt (M=512, N=512, K=128) with block_k=128, mad_k=64 using `msprof op`.

Also profiles the default heuristic config (block_k=256, mad_k=128) for direct
side-by-side comparison on the same shape and hardware.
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
    _compute_mfu,
    _peak_fp8_tflops,
    parse_msprof_op_output,
    requires_ascend,
)

try:
    import pytest
except ImportError:
    pytest = None

M = 512
N = 512
K = 128
CUSTOM_BLOCK_K = 128
CUSTOM_MAD_K = 64  # block_k // num_l0_stages (128 // 2 = 64, aligned to MX_SF_DIVISOR=64)


def make_custom_bk128_config(base_cfg):
    """Override block_k=128 and mad_k=64 while preserving tile M/N and core geometry."""
    assert CUSTOM_BLOCK_K % CUSTOM_MAD_K == 0
    assert CUSTOM_MAD_K % 64 == 0
    return replace(
        base_cfg,
        block_k=CUSTOM_BLOCK_K,
        mad_k=CUSTOM_MAD_K,
        sf_k_blocks=1,
    )


def build_command(
    *,
    variant: str,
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


def _resolve_config(num_cores: int, variant: str):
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
    if variant == "bk128":
        return make_custom_bk128_config(base_cfg)
    if variant == "default":
        return base_cfg
    raise ValueError(f"Unknown variant: {variant!r}")


def run_worker(variant: str, *, warmup: int = 3, repeat: int = 1, flush_l2: bool = True) -> None:
    """Compile and execute fp8_gemm_nt (512x512x128) with the requested config inside `msprof op`."""
    from examples.ascend.deepgemm.config import Major
    from examples.ascend.deepgemm.kernels import load_kernels

    device = torch.device("npu", torch.npu.current_device())
    num_cores = int(os.environ.get("DEEPGEMM_NUM_CORES", str(torch.npu.get_device_properties(device.index).cube_core_num)))
    cfg = _resolve_config(num_cores, variant)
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


def test_bk128_config_and_command():
    """Host-side unit check verifying block_k=128, mad_k=64 SRAM constraints and msprof op CLI."""
    from test_fp8_gemm_nt_strategy import _query_fp8_nt

    base_cfg = _query_fp8_nt(M, N, K, cd_dtype="bfloat16", num_cores=DEFAULT_NUM_CORES)
    cfg = make_custom_bk128_config(base_cfg)
    assert cfg.block_m == base_cfg.block_m and cfg.block_n == base_cfg.block_n
    assert cfg.block_k == 128 and cfg.mad_k == 64
    assert cfg.mad_m * cfg.mad_k * cfg.num_l0_stages <= 64 * 1024
    assert cfg.mad_n * cfg.mad_k * cfg.num_l0_stages <= 64 * 1024
    ab_l1 = (cfg.block_m + cfg.block_n) * cfg.block_k * cfg.num_l1_stages
    sf_l1 = (cfg.block_m + cfg.block_n) * (cfg.block_k // 64) * 2 * cfg.sf_k_blocks * cfg.num_l1_sf_stages
    assert ab_l1 + sf_l1 <= 512 * 1024

    cmd = build_command(variant="bk128", output_dir=Path("/tmp/test_bk128"))
    assert cmd[:2] == ["msprof", "op"]
    assert "--variant" in cmd and "bk128" in cmd


@requires_ascend
def test_fp8_512x512x128_bk128_msprof_op():
    """Run `msprof op` on M=512, N=512, K=128 for block_k=128 (mad_k=64) vs default block_k=256."""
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
    out_root = Path(os.environ.get("DEEPGEMM_MSPROF_OUT_DIR", "/tmp/msprof_op_fp8_512x512x128_bk128"))
    out_root.mkdir(parents=True, exist_ok=True)

    device = torch.device("npu", torch.npu.current_device())
    num_cores = int(os.environ.get("DEEPGEMM_NUM_CORES", str(torch.npu.get_device_properties(device.index).cube_core_num)))
    clock_mhz = _aic_clock_mhz()
    peak_fp8_tflops = _peak_fp8_tflops(num_cores, clock_mhz)
    flops = 2.0 * M * N * K

    rows = []
    for variant in ("bk128", "default"):
        case_dir = out_root / variant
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
        cfg = _resolve_config(num_cores, variant)
        tflops = flops / (metrics.duration_us * 1e-6) / 1e12
        mfu_pct = _compute_mfu(flops, metrics.duration_us, peak_fp8_tflops) * 100.0
        rows.append((variant, cfg, metrics, tflops, mfu_pct))
        if not keep_raw:
            shutil.rmtree(case_dir, ignore_errors=True)

    print(
        f"\n=== fp8_gemm_nt (M={M}, N={N}, K={K}) `msprof op` Comparison on {device} "
        f"(cores={num_cores}, clock={clock_mhz:.0f}MHz, peak_fp8={peak_fp8_tflops:.2f} TFLOPS) ==="
    )
    print(
        f"{'Variant':<10} {'BLOCK (MxNxK)':<14} {'MAD (MxNxK)':<14} {'Cores':>5} | "
        f"{'Dur (us)':>10} {'TFLOPS':>8} {'MFU%':>7} | "
        f"{'MAC%':>6} {'Scal%':>6} {'MTE2%':>6} {'FIXP%':>6}"
    )
    print("-" * 104)
    fmt_pct = lambda v: "   N/A" if v is None else f"{v * 100:>5.1f}%"
    for variant, cfg, metrics, tflops, mfu_pct in rows:
        print(
            f"{variant:<10} {f'{cfg.block_m}x{cfg.block_n}x{cfg.block_k}':<14} "
            f"{f'{cfg.mad_m}x{cfg.mad_n}x{cfg.mad_k}':<14} {cfg.num_blocks:>5} | "
            f"{metrics.duration_us:>10.2f} {tflops:>8.2f} {mfu_pct:>6.2f}% | "
            f"{fmt_pct(metrics.aic_mac_ratio)} {fmt_pct(metrics.aic_scalar_ratio)} "
            f"{fmt_pct(metrics.aic_mte2_ratio)} {fmt_pct(metrics.aic_fixpipe_ratio)}"
        )

    bk128_us = rows[0][2].duration_us
    default_us = rows[1][2].duration_us
    ratio = default_us / bk128_us
    print(
        f"\nSummary: bk128 ({bk128_us:.2f} us) vs default bk256 ({default_us:.2f} us) | "
        f"ratio (default/bk128) = {ratio:.4f} ({(ratio - 1.0) * 100:+.2f}% speedup)"
    )


def _parse_cli_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="fp8_gemm_nt 512x512x128 block_k=128 msprof op benchmark")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--variant", choices=("bk128", "default"), default="bk128")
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
            def test_config_and_command(self):
                test_bk128_config_and_command()

            def test_msprof_op(self):
                test_fp8_512x512x128_bk128_msprof_op()

        unittest.main()
