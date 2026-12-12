"""Tests for standalone BF16 NT GEMM + dual-AIV row-max kernel (M=4096, N=4096, K=128 -> [4096, 1])."""

from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import example_bf16_gemm_rowmax_4096x4096x128 as rowmax
from example_bf16_gemm_4096x4096x128 import (
    DEFAULT_AIC_CLOCK_MHZ,
    DEFAULT_NUM_CORES,
    DEFAULT_PEAK_BW_GBPS,
    K,
    M,
    N,
    _bf16_gemm_bytes,
    _compute_bwu,
    _compute_mfu,
    _parse_msprof_op_output,
    _peak_bf16_tflops,
    build_bf16_gemm_4096x4096x128,
    format_strategy,
    ref_program,
    resolve_heuristic_config,
    verify_correctness,
)

try:
    import pytest
except ImportError:
    pytest = None

try:
    import tilelang.testing

    requires_ascend = tilelang.testing.requires_ascend
except Exception:

    def requires_ascend(func):
        return unittest.skip("Requires compiled TileLang Ascend backend and NPU device")(func)


def test_heuristics_tiling_multibuffering_and_budgets():
    """Verify _heuristics.pyx strategy and Ascend 950PR on-chip SRAM budgets (including UB)."""
    cfg = resolve_heuristic_config(DEFAULT_NUM_CORES)
    assert (M, N, K) == (4096, 4096, 128)
    assert (cfg.block_m, cfg.block_n, cfg.block_k) == (224, 256, 128)
    assert (cfg.mad_m, cfg.mad_n, cfg.mad_k) == (224, 128, 64)
    assert cfg.num_l1_stages == 4
    assert cfg.num_l0_stages == 2
    assert cfg.num_epilogue_stages == 2
    assert cfg.num_blocks == 28
    assert cfg.direct_store is False
    assert (cfg.l2_ctrl_a, cfg.l2_ctrl_b, cfg.l2_ctrl_store_cd) == (0, 0, 4)

    # On-chip SRAM capacity checks for Ascend 950PR (L1=512 KiB, L0A=64 KiB, L0B=64 KiB, L0C=256 KiB, UB=248 KiB).
    l1_bytes = (cfg.block_m + cfg.block_n) * cfg.block_k * 2 * cfg.num_l1_stages
    l0a_bytes = cfg.mad_m * cfg.mad_k * 2 * cfg.num_l0_stages
    l0b_bytes = cfg.mad_n * cfg.mad_k * 2 * cfg.num_l0_stages
    l0c_bytes = cfg.block_m * cfg.block_n * 4
    half_mad_m = cfg.mad_m // 2
    # max_ub has 32B-aligned rows (each [1] float32 row occupies 32 bytes in UB).
    ub_bytes = (half_mad_m * cfg.mad_n * 4 + half_mad_m * 32) * cfg.num_epilogue_stages
    assert l1_bytes <= 512 * 1024
    assert l0a_bytes <= 64 * 1024
    assert l0b_bytes <= 64 * 1024
    assert l0c_bytes <= 256 * 1024
    assert ub_bytes <= 253952

    summary = format_strategy(cfg)
    assert "BLOCK=224x256x128" in summary
    assert "MAD=224x128x64" in summary
    assert "L1=4, L0A/L0B=2, L0C=1, UB=2" in summary
    assert "dual_copy L0C->UB" in summary


def test_mfu_bwu_and_msprof_parser():
    """Verify MFU/BWU formulas (for [4096, 1] row-max) and msprof OPPROF CSV parsing."""
    flops = 2.0 * M * N * K
    total_bytes = _bf16_gemm_bytes(M, N, K)
    assert flops == 4_294_967_296.0
    assert total_bytes == float((M * K + N * K) * 2 + M * 4)
    assert rowmax.GM_BYTES == 2_105_344
    peak_tflops = _peak_bf16_tflops(DEFAULT_NUM_CORES, DEFAULT_AIC_CLOCK_MHZ)
    assert abs(peak_tflops - 378.4704) < 1e-3

    # Compute-bound floor at 100% BF16 Cube peak: ~11.35 us -> BWU ~ 11.6%.
    floor_us = flops / (peak_tflops * 1e12) * 1e6
    bw_gbps, bwu = _compute_bwu(total_bytes, floor_us, DEFAULT_PEAK_BW_GBPS)
    mfu = _compute_mfu(flops, floor_us, peak_tflops)
    assert abs(mfu - 1.0) < 1e-6
    assert 0.10 < bwu < 0.13
    assert bw_gbps > 0

    with tempfile.TemporaryDirectory() as tmp:
        dump_dir = Path(tmp) / "OPPROF_20261211_000000" / "dump"
        dump_dir.mkdir(parents=True)
        (dump_dir / "OpBasicInfo.csv").write_text("Op Name,Task Duration(us)\nkernel,14.50\n", encoding="utf-8")
        (dump_dir / "PipeUtilization.csv").write_text(
            "aic_mac_ratio,aic_scalar_ratio,aic_mte2_ratio,aic_fixpipe_ratio\n0.78,0.06,0.22,0.18\n",
            encoding="utf-8",
        )
        parsed = _parse_msprof_op_output(Path(tmp))
        assert abs(float(parsed["duration_us"]) - 14.50) < 1e-6
        assert abs(float(parsed["aic_mac_ratio"]) - 0.78) < 1e-6


def test_fp16_profile_worker():
    """Exercise FP16 allocation, launch counts and the msprof command on CPU."""
    args = Namespace(warmup=1, repeat=2, no_flush_l2=True)
    launches = []

    def kernel(a, b, d):
        assert d.dtype == torch.float16 and d.shape == (M, 1)
        assert torch.isneginf(d).all()
        if not launches:
            d.copy_(ref_program(a, b))
        else:
            d.zero_()
        launches.append(1)

    with patch.object(torch, "npu", create=True):
        rowmax._run_worker(kernel, torch.device("cpu"), args)
    assert len(launches) == args.warmup + args.repeat

    with patch.object(rowmax.shutil, "which", return_value="msprof"), patch.object(rowmax.subprocess, "run") as run:
        run.return_value.returncode = 0
        run.return_value.stdout = "Task Duration(us) 14.50"
        report = io.StringIO()
        with patch.dict(os.environ, DEEPGEMM_AIC_CLOCK_MHZ="1650", DEEPGEMM_PEAK_BW_GBPS="1600"), redirect_stdout(report):
            rowmax._profile(args)
        assert "MFU 78.26%" in report.getvalue()
        assert "BWU 9.07%" in report.getvalue()
        cmd = run.call_args.args[0]
        assert "--launch-count=2" in cmd and "--launch-skip-before-match=1" in cmd
        assert cmd[cmd.index(sys.executable) + 1 :] == [
            str(Path(rowmax.__file__).resolve()),
            "--worker",
            "--warmup=1",
            "--repeat=2",
            "--no-flush-l2",
        ]


@requires_ascend
def test_bf16_gemm_4096x4096x128_correctness():
    """Verify standalone row-max kernel accuracy on Ascend NPU with -inf init."""
    device = torch.device("npu", torch.npu.current_device())
    num_cores = int(torch.npu.get_device_properties(device.index).cube_core_num)
    cfg = resolve_heuristic_config(num_cores)
    kernel = build_bf16_gemm_4096x4096x128(cfg)
    verify_correctness(kernel, device)


@requires_ascend
def test_dedicated_rowmax():
    """Exercise every staggered B tile and both strip sizes with negative maxima."""
    device = torch.device("npu", torch.npu.current_device())
    if torch.npu.get_device_properties(device.index).cube_core_num != rowmax.BLOCKS:
        raise unittest.SkipTest("Requires a 28-Cube Ascend device")
    rowmax.verify_fp16_rowmax(rowmax.build_rowmax(), device)


@requires_ascend
def test_bf16_gemm_4096x4096x128_parity_with_api():
    """Verify standalone row-max kernel matches DeepGEMM api.bf16_gemm_nt + row max."""
    from examples.ascend.deepgemm import api

    device = torch.device("npu", torch.npu.current_device())
    num_cores = int(torch.npu.get_device_properties(device.index).cube_core_num)
    cfg = resolve_heuristic_config(num_cores)
    kernel = build_bf16_gemm_4096x4096x128(cfg)

    gen = torch.Generator().manual_seed(7)
    a_cpu = torch.randn((M, K), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    b_cpu = torch.randn((N, K), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    a, b = a_cpu.to(device), b_cpu.to(device)
    d_standalone = torch.full((M, 1), float("-inf"), device=device, dtype=torch.float32)
    d_api_full = torch.empty((M, N), device=device, dtype=torch.float32)

    kernel(a, b, d_standalone)
    api.bf16_gemm_nt(a, b, d_api_full)
    torch.npu.synchronize(device)

    expected_api = d_api_full.cpu().max(dim=1, keepdim=True).values
    torch.testing.assert_close(d_standalone.cpu(), ref_program(a_cpu, b_cpu), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(d_standalone.cpu(), expected_api, rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    if pytest is not None:
        raise SystemExit(pytest.main([__file__, "-v"]))

    class _Runner(unittest.TestCase):
        def test_heuristics(self):
            test_heuristics_tiling_multibuffering_and_budgets()

        def test_mfu_bwu(self):
            test_mfu_bwu_and_msprof_parser()

        def test_fp16_profile(self):
            test_fp16_profile_worker()

        @requires_ascend
        def test_correctness(self):
            test_bf16_gemm_4096x4096x128_correctness()

        @requires_ascend
        def test_dedicated(self):
            test_dedicated_rowmax()

        @requires_ascend
        def test_parity(self):
            test_bf16_gemm_4096x4096x128_parity_with_api()

    unittest.main(verbosity=2)
