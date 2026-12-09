"""Benchmark fp8_gemm_nt across M=[64..512], N=[64..512], K=[128..512] using `msprof op`.

Two modes in one file:
1. Driver / pytest mode (default):
   Invokes `msprof op` in a subprocess for each (M, N, K) shape, parses the
   generated OPPROF CSV metrics (duration, pipe ratios), computes TFLOPS and
   FP8 MFU, prints a summary table, and writes a CSV report.
2. Worker mode (`--worker --m M --n N --k K`):
   Executed inside `msprof op` to warm up, verify numerical correctness,
   optionally flush L2, and launch `api.fp8_gemm_nt`.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from dataclasses import dataclass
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

try:
    import pytest
    import tilelang.testing

    requires_ascend = tilelang.testing.requires_ascend
    ascend_backend_compiled = tilelang.testing.ascend_backend_compiled
    ascend_device_available = tilelang.testing._ascend_device_available
except Exception:
    pytest = None

    def ascend_backend_compiled() -> bool:
        try:
            import tvm
            from tilelang.transform import PassConfigKey

            with tvm.transform.PassContext(config={PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: True}):
                pass
            return True
        except Exception:
            return False

    def ascend_device_available() -> bool:
        try:
            from tilelang.ascend.target import check_ascend_availability

            return check_ascend_availability()
        except Exception:
            return False

    def requires_ascend(func):
        return unittest.skipUnless(
            ascend_backend_compiled() and ascend_device_available(),
            "Requires Ascend backend and NPU device",
        )(func)


M_VALUES = (64, 128, 256, 512)
N_VALUES = (64, 128, 256, 512)
K_VALUES = (128, 256, 512)

# Ascend 950PR defaults (28 AI Cube cores, 1650 MHz, FP8 = 16384 FLOPs/cycle/core).
FP8_FLOPS_PER_CYCLE = 16384
DEFAULT_NUM_CORES = 28
DEFAULT_AIC_CLOCK_MHZ = 1650.0


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _parse_int_list(env_name: str, default: tuple[int, ...]) -> tuple[int, ...]:
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return default
    return tuple(int(item.strip()) for item in raw.split(",") if item.strip())


def _aic_clock_mhz() -> float:
    return float(os.environ.get("DEEPGEMM_AIC_CLOCK_MHZ", str(DEFAULT_AIC_CLOCK_MHZ)))


def _peak_fp8_tflops(num_cores: int, clock_mhz: float | None = None) -> float:
    clk = _aic_clock_mhz() if clock_mhz is None else clock_mhz
    return num_cores * FP8_FLOPS_PER_CYCLE * clk * 1e6 / 1e12


def _compute_mfu(flops: float, latency_us: float, peak_tflops: float) -> float:
    achieved_tflops = flops / (latency_us * 1e-6) / 1e12
    return achieved_tflops / peak_tflops


@dataclass
class MsprofOpMetrics:
    duration_us: float
    aic_mac_ratio: float | None = None
    aic_scalar_ratio: float | None = None
    aic_mte2_ratio: float | None = None
    aic_fixpipe_ratio: float | None = None
    block_dim: str = ""
    opprof_dir: str = ""


def build_msprof_op_command(
    *,
    m: int,
    n: int,
    k: int,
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
        "--m",
        str(m),
        "--n",
        str(n),
        "--k",
        str(k),
        "--warmup",
        str(warmup),
        "--repeat",
        str(launch_count),
    ]
    if not flush_l2:
        cmd.append("--no-flush-l2")
    return cmd


def _parse_float(value: str | None) -> float | None:
    if value is None:
        return None
    text = value.strip().rstrip("%")
    if not text or text.upper() in ("N/A", "NA", "NONE", "-"):
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _pick_column(row: dict[str, str], candidates: tuple[str, ...]) -> float | None:
    lowered = {k.strip().lower(): v for k, v in row.items() if k is not None}
    for name in candidates:
        val = _parse_float(lowered.get(name.lower()))
        if val is not None:
            return val
    return None


def parse_msprof_op_output(output_dir: Path, stdout_text: str = "") -> MsprofOpMetrics:
    """Parse duration and pipe ratios from `msprof op` OPPROF CSV artifacts."""
    opprof_dirs = sorted(output_dir.glob("OPPROF_*"))
    search_root = opprof_dirs[-1] if opprof_dirs else output_dir

    duration_us: float | None = None
    block_dim = ""
    aic_mac_ratio: float | None = None
    aic_scalar_ratio: float | None = None
    aic_mte2_ratio: float | None = None
    aic_fixpipe_ratio: float | None = None

    basic_candidates = (
        "Task Duration(us)",
        "Op Duration(us)",
        "Duration(us)",
        "task_duration(us)",
        "duration(us)",
    )
    for csv_path in sorted(search_root.rglob("*.csv")):
        name_low = csv_path.name.lower()
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue

        if any(tag in name_low for tag in ("opbasicinfo", "op_basic_info", "op_summary")):
            durations = [d for row in rows if (d := _pick_column(row, basic_candidates)) is not None and d > 0]
            if durations:
                duration_us = sum(durations) / len(durations)
            for row in rows:
                lowered = {k.strip().lower(): v for k, v in row.items() if k is not None}
                for key in ("block dim", "block_dim", "mix block dim"):
                    if lowered.get(key):
                        block_dim = lowered[key].strip()
                        break
                if block_dim:
                    break

        if any(tag in name_low for tag in ("pipeutilization", "pipe_utilization", "op_summary", "arithmetic")):
            mac_vals = [v for r in rows if (v := _pick_column(r, ("aic_mac_ratio", "mac_ratio"))) is not None]
            scalar_vals = [v for r in rows if (v := _pick_column(r, ("aic_scalar_ratio", "scalar_ratio"))) is not None]
            mte2_vals = [v for r in rows if (v := _pick_column(r, ("aic_mte2_ratio", "mte2_ratio"))) is not None]
            fixp_vals = [v for r in rows if (v := _pick_column(r, ("aic_fixpipe_ratio", "fixpipe_ratio"))) is not None]
            if mac_vals:
                aic_mac_ratio = sum(mac_vals) / len(mac_vals)
            if scalar_vals:
                aic_scalar_ratio = sum(scalar_vals) / len(scalar_vals)
            if mte2_vals:
                aic_mte2_ratio = sum(mte2_vals) / len(mte2_vals)
            if fixp_vals:
                aic_fixpipe_ratio = sum(fixp_vals) / len(fixp_vals)

    if duration_us is None and stdout_text:
        match = re.search(r"(?:Task|Op)?\s*Duration\s*\(us\)\s*[:=|\t ]+([0-9]+(?:\.[0-9]+)?)", stdout_text, re.I)
        if match:
            duration_us = float(match.group(1))

    if duration_us is None or duration_us <= 0:
        raise RuntimeError(
            f"Failed to parse positive kernel duration from msprof op output under {search_root}. "
            f"Found CSVs: {[str(p.relative_to(output_dir)) for p in output_dir.rglob('*.csv')]}"
        )

    return MsprofOpMetrics(
        duration_us=duration_us,
        aic_mac_ratio=aic_mac_ratio,
        aic_scalar_ratio=aic_scalar_ratio,
        aic_mte2_ratio=aic_mte2_ratio,
        aic_fixpipe_ratio=aic_fixpipe_ratio,
        block_dim=block_dim,
        opprof_dir=str(search_root),
    )


def run_worker(m: int, n: int, k: int, *, warmup: int = 3, repeat: int = 1, flush_l2: bool = True) -> None:
    """Single-shape NPU worker executed under `msprof op`."""
    from examples.ascend.deepgemm import api

    device = torch.device("npu", torch.npu.current_device())
    sf_k_pairs = _ceil_div(k, 64)

    # Generate integers in int32 first so torch_npu produces exact integer FP8 inputs.
    a_data = torch.randint(-2, 3, (m, k), device=device, dtype=torch.int32).float().to(torch.float8_e4m3fn)
    b_data = torch.randint(-2, 3, (n, k), device=device, dtype=torch.int32).float().to(torch.float8_e4m3fn)
    # Pre-packed MN-major int16 unit scales (0x7F7F) bypass transform_sf so only the FP8 GEMM kernel runs.
    sfa = torch.full((sf_k_pairs, m), 0x7F7F, dtype=torch.int16, device=device).T
    sfb = torch.full((sf_k_pairs, n), 0x7F7F, dtype=torch.int16, device=device).T
    d = torch.empty((m, n), device=device, dtype=torch.bfloat16)

    cache_buf = None
    if flush_l2:
        # 256 MB read-only reduction to evict 128 MB L2 between launches.
        cache_buf = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.int32, device=device)
        cache_buf.view(-1, 4096).sum(dim=1, dtype=cache_buf.dtype)
        torch.npu.synchronize(device)

    for idx in range(warmup):
        api.fp8_gemm_nt((a_data, sfa), (b_data, sfb), d)
        if idx == 0:
            torch.npu.synchronize(device)
            expected = (a_data.float().cpu() @ b_data.float().cpu().T).bfloat16()
            torch.testing.assert_close(d.cpu(), expected, rtol=1e-2, atol=1e-2)
    torch.npu.synchronize(device)

    for _ in range(repeat):
        if cache_buf is not None:
            cache_buf.view(-1, 4096).sum(dim=1, dtype=cache_buf.dtype)
        api.fp8_gemm_nt((a_data, sfa), (b_data, sfb), d)
    torch.npu.synchronize(device)


def test_msprof_op_csv_parser_and_command():
    """Host-side unit check for `msprof op` command construction, CSV parsing, and FP8 MFU."""
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        cmd = build_msprof_op_command(m=256, n=256, k=512, output_dir=out_dir, warmup=3, launch_count=1)
        assert cmd[:2] == ["msprof", "op"]
        assert "--aic-metrics=Default" in cmd
        assert "--launch-skip-before-match=3" in cmd
        assert "--replay-mode=kernel" in cmd
        assert "--worker" in cmd

        dump_dir = out_dir / "OPPROF_20261209_000000" / "dump"
        dump_dir.mkdir(parents=True)
        (dump_dir / "OpBasicInfo.csv").write_text(
            "Op Name,Task Duration(us),Block Dim\nkernel_kernel,12.50,24\n",
            encoding="utf-8",
        )
        (dump_dir / "PipeUtilization.csv").write_text(
            "aic_mac_ratio,aic_scalar_ratio,aic_mte2_ratio,aic_fixpipe_ratio\n0.42,0.18,0.35,0.12\n",
            encoding="utf-8",
        )
        metrics = parse_msprof_op_output(out_dir)
        assert abs(metrics.duration_us - 12.50) < 1e-6
        assert abs((metrics.aic_mac_ratio or 0.0) - 0.42) < 1e-6
        assert abs((metrics.aic_scalar_ratio or 0.0) - 0.18) < 1e-6
        assert metrics.block_dim == "24"

        peak = _peak_fp8_tflops(DEFAULT_NUM_CORES, DEFAULT_AIC_CLOCK_MHZ)
        assert abs(peak - 756.9408) < 1e-3
        mfu = _compute_mfu(2.0 * 256 * 256 * 512, metrics.duration_us, peak)
        assert mfu > 0


@requires_ascend
def test_fp8_gemm_nt_msprof_op_sweep():
    """Profile fp8_gemm_nt across M=[64..512], N=[64..512], K=[128..512] with `msprof op`."""
    if shutil.which("msprof") is None:
        msg = "`msprof` CLI not found in PATH"
        if pytest is not None:
            pytest.skip(msg)
        raise unittest.SkipTest(msg)

    m_values = _parse_int_list("DEEPGEMM_M_LIST", M_VALUES)
    n_values = _parse_int_list("DEEPGEMM_N_LIST", N_VALUES)
    k_values = _parse_int_list("DEEPGEMM_K_LIST", K_VALUES)
    warmup = int(os.environ.get("DEEPGEMM_MSPROF_WARMUP", "3"))
    launch_count = int(os.environ.get("DEEPGEMM_MSPROF_LAUNCH_COUNT", "1"))
    aic_metrics = os.environ.get("DEEPGEMM_MSPROF_METRICS", "Default")
    kernel_name = os.environ.get("DEEPGEMM_MSPROF_KERNEL_NAME", "kernel")
    flush_l2 = os.environ.get("DEEPGEMM_MSPROF_FLUSH_L2", "1") != "0"
    keep_raw = os.environ.get("DEEPGEMM_MSPROF_KEEP_RAW", "0") == "1"
    out_root = Path(os.environ.get("DEEPGEMM_MSPROF_OUT_DIR", "/tmp/msprof_op_fp8_nt"))
    out_root.mkdir(parents=True, exist_ok=True)

    device = torch.device("npu", torch.npu.current_device())
    num_cores = int(os.environ.get("DEEPGEMM_NUM_CORES", str(torch.npu.get_device_properties(device.index).cube_core_num)))
    clock_mhz = _aic_clock_mhz()
    peak_fp8_tflops = _peak_fp8_tflops(num_cores, clock_mhz)

    from examples.ascend.deepgemm.config import GemmDesc, GemmType, Major, select_gemm_config

    results = []
    for m, n, k in itertools.product(m_values, n_values, k_values):
        case_dir = out_root / f"m{m}_n{n}_k{k}"
        if case_dir.exists():
            shutil.rmtree(case_dir)
        case_dir.mkdir(parents=True, exist_ok=True)

        cmd = build_msprof_op_command(
            m=m,
            n=n,
            k=k,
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
                f"msprof op failed for ({m}, {n}, {k}) with exit code {proc.returncode}:\n"
                f"CMD: {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )

        metrics = parse_msprof_op_output(case_dir, proc.stdout)
        flops = 2.0 * m * n * k
        tflops = flops / (metrics.duration_us * 1e-6) / 1e12
        mfu_pct = _compute_mfu(flops, metrics.duration_us, peak_fp8_tflops) * 100.0
        cfg = select_gemm_config(
            GemmDesc(
                m=m,
                n=n,
                k=k,
                a_dtype="float8_e4m3fn",
                b_dtype="float8_e4m3fn",
                cd_dtype="bfloat16",
                major_a=Major.K,
                major_b=Major.K,
                gemm_type=GemmType.Normal,
                expected_m=m,
                expected_k=k,
                num_cores=num_cores,
                outer_stride_a=k,
                outer_stride_b=k,
            )
        )
        results.append((m, n, k, cfg, metrics, tflops, mfu_pct))
        if not keep_raw:
            shutil.rmtree(case_dir, ignore_errors=True)

    summary_csv = out_root / "msprof_op_fp8_nt_summary.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "M",
                "N",
                "K",
                "block_m",
                "block_n",
                "block_k",
                "num_blocks",
                "duration_us",
                "tflops",
                "mfu_pct",
                "aic_mac_ratio",
                "aic_scalar_ratio",
                "aic_mte2_ratio",
                "aic_fixpipe_ratio",
            ]
        )
        for m, n, k, cfg, metrics, tflops, mfu_pct in results:
            writer.writerow(
                [
                    m,
                    n,
                    k,
                    cfg.block_m,
                    cfg.block_n,
                    cfg.block_k,
                    cfg.num_blocks,
                    f"{metrics.duration_us:.4f}",
                    f"{tflops:.4f}",
                    f"{mfu_pct:.4f}",
                    "" if metrics.aic_mac_ratio is None else f"{metrics.aic_mac_ratio:.4f}",
                    "" if metrics.aic_scalar_ratio is None else f"{metrics.aic_scalar_ratio:.4f}",
                    "" if metrics.aic_mte2_ratio is None else f"{metrics.aic_mte2_ratio:.4f}",
                    "" if metrics.aic_fixpipe_ratio is None else f"{metrics.aic_fixpipe_ratio:.4f}",
                ]
            )

    print(
        f"\n=== fp8_gemm_nt `msprof op` Benchmark on {device} "
        f"(cores={num_cores}, clock={clock_mhz:.0f}MHz, peak_fp8={peak_fp8_tflops:.2f} TFLOPS, "
        f"metrics={aic_metrics}, warmup={warmup}, launch_count={launch_count}) ==="
    )
    print(
        f"{'M':>4} {'N':>4} {'K':>4} | {'BLOCK (MxNxK)':<14} {'Cores':>5} | "
        f"{'Dur (us)':>10} {'TFLOPS':>9} {'MFU%':>7} | "
        f"{'MAC%':>6} {'Scal%':>6} {'MTE2%':>6} {'FIXP%':>6}"
    )
    print("-" * 96)
    for m, n, k, cfg, metrics, tflops, mfu_pct in results:
        fmt_pct = lambda v: "   N/A" if v is None else f"{v * 100:>5.1f}%"
        block_str = f"{cfg.block_m}x{cfg.block_n}x{cfg.block_k}"
        print(
            f"{m:>4} {n:>4} {k:>4} | {block_str:<14} {cfg.num_blocks:>5} | "
            f"{metrics.duration_us:>10.2f} {tflops:>9.2f} {mfu_pct:>6.2f}% | "
            f"{fmt_pct(metrics.aic_mac_ratio)} {fmt_pct(metrics.aic_scalar_ratio)} "
            f"{fmt_pct(metrics.aic_mte2_ratio)} {fmt_pct(metrics.aic_fixpipe_ratio)}"
        )
    print(f"\nSaved CSV summary to: {summary_csv}")


def _parse_cli_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="fp8_gemm_nt msprof op benchmark")
    parser.add_argument("--worker", action="store_true", help="Run single-shape NPU worker inside msprof op")
    parser.add_argument("--m", type=int, default=256)
    parser.add_argument("--n", type=int, default=256)
    parser.add_argument("--k", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--no-flush-l2", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        cli = _parse_cli_args(sys.argv[1:])
        run_worker(cli.m, cli.n, cli.k, warmup=cli.warmup, repeat=cli.repeat, flush_l2=not cli.no_flush_l2)
    elif pytest is not None:
        raise SystemExit(pytest.main([__file__, "-s", *sys.argv[1:]]))
    else:
        class _Runner(unittest.TestCase):
            def test_parser_and_command(self):
                test_msprof_op_csv_parser_and_command()

            def test_sweep(self):
                test_fp8_gemm_nt_msprof_op_sweep()

        unittest.main()
