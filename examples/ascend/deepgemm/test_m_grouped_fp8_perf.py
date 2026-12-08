"""Performance benchmark for m_grouped_fp8_gemm_nt_contiguous using msprof.

Sweeps M = 128 * T for T in [1, 4, 16, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
with N = 4096, K = 1036, and 1 group by default (overridable via
DEEPGEMM_NUM_GROUPS), padded to 256 rows for the M-grouped psum layout.
"""

from __future__ import annotations

import os
import statistics
import sys
import unittest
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

from tilelang.profiler import do_bench

from examples.ascend.deepgemm import api

try:
    import pytest
    import tilelang.testing

    requires_ascend = tilelang.testing.requires_ascend
    ascend_backend_compiled = tilelang.testing.ascend_backend_compiled
    ascend_device_available = tilelang.testing._ascend_device_available
except ImportError:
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


N = 4096
K = 1036
NUM_GROUPS = int(os.environ.get("DEEPGEMM_NUM_GROUPS", "1"))
T_VALUES: tuple[int, ...] = (1, 4, 16, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
MK_ALIGNMENT = 256

# Hardware FP8 peak throughput constants matching _heuristics.pyx (get_hw_desc):
# FP8 Cube throughput is 2x BF16 (16384 FLOPs/cycle per AI Cube core).
FP8_FLOPS_PER_CYCLE = 16384
DEFAULT_AIC_CLOCK_MHZ = 1650.0


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _align_up(a: int, alignment: int) -> int:
    return _ceil_div(a, alignment) * alignment


def _aic_clock_mhz() -> float:
    return float(os.environ.get("DEEPGEMM_AIC_CLOCK_MHZ", str(DEFAULT_AIC_CLOCK_MHZ)))


def _peak_fp8_tflops(num_cores: int, clock_mhz: float | None = None) -> float:
    clk = _aic_clock_mhz() if clock_mhz is None else clock_mhz
    return num_cores * FP8_FLOPS_PER_CYCLE * clk * 1e6 / 1e12


def _compute_mfu(logical_flops: float, latency_us: float, peak_tflops: float) -> float:
    achieved_tflops = logical_flops / (latency_us * 1e-6) / 1e12
    return achieved_tflops / peak_tflops


def _group_geometry(t: int, num_groups: int = NUM_GROUPS) -> tuple[int, int, list[int]]:
    """Return (logical_m, physical_m, group_ends) for M = 128 * T across `num_groups` groups."""
    logical_m = 128 * t
    base, rem = divmod(logical_m, num_groups)
    group_ends: list[int] = []
    start = 0
    for g in range(num_groups):
        rows = base + (1 if g < rem else 0)
        end = start + rows
        group_ends.append(end)
        start = _align_up(end, MK_ALIGNMENT)
    physical_m = start
    return logical_m, physical_m, group_ends


def _spot_check_correctness(
    a_data: torch.Tensor,
    b_data: torch.Tensor,
    d: torch.Tensor,
    group_ends: list[int],
) -> None:
    """Spot-check first and last groups on CPU against exact FP8-with-unit-scale reference."""
    check_groups = sorted({0, len(group_ends) - 1})
    starts: list[int] = []
    start = 0
    for end in group_ends:
        starts.append(start)
        start = _align_up(end, MK_ALIGNMENT)

    for g in check_groups:
        g_start, g_end = starts[g], group_ends[g]
        g_aligned_end = _align_up(g_end, MK_ALIGNMENT)
        if g_aligned_end == g_start:
            continue
        # Check up to 256 rows per spot-checked group so validation stays fast at large T.
        check_end = min(g_aligned_end, g_start + MK_ALIGNMENT)
        a_slice = a_data[g_start:check_end].float().cpu()
        b_slice = b_data[g].float().cpu()
        expected = (a_slice @ b_slice.T).bfloat16()
        # Allow 1 BF16 ULP (2^-7 ~= 0.0078) for FP32->BF16 rounding differences across reduction orders.
        torch.testing.assert_close(d[g_start:check_end].cpu(), expected, rtol=1e-2, atol=1e-2)


def test_m_grouped_fp8_geometry_and_mfu_formula():
    """Host-side sanity check on psum alignment, scale shapes, and FP8 MFU math."""
    peak_tflops = _peak_fp8_tflops(32, DEFAULT_AIC_CLOCK_MHZ)
    assert abs(peak_tflops - 865.0752) < 1e-4

    sf_k_pairs = _ceil_div(K, 64)
    assert sf_k_pairs == 17

    for t in T_VALUES:
        logical_m, physical_m, group_ends = _group_geometry(t)
        assert logical_m == 128 * t
        assert physical_m % MK_ALIGNMENT == 0
        assert physical_m >= logical_m
        assert len(group_ends) == NUM_GROUPS
        flops = 2.0 * logical_m * N * K
        assert _compute_mfu(flops, 1000.0, peak_tflops) > 0


@requires_ascend
def test_m_grouped_fp8_nt_perf_msprof():
    """Benchmark m_grouped_fp8_gemm_nt_contiguous across T values using msprof."""
    if os.environ.get("TILELANG_DEFAULT_TARGET") == "pto":
        if pytest is not None:
            pytest.skip("PTO L0C->UB MTE does not support quant_pre != 0 yet")
        raise unittest.SkipTest("PTO L0C->UB MTE does not support quant_pre != 0 yet")

    device = torch.device("npu", torch.npu.current_device())
    num_cores = int(torch.npu.get_device_properties(device.index).cube_core_num)
    clock_mhz = _aic_clock_mhz()
    peak_fp8_tflops = _peak_fp8_tflops(num_cores, clock_mhz)
    num_samples = int(os.environ.get("DEEPGEMM_PERF_SAMPLES", "3"))
    sf_k_pairs = _ceil_div(K, 64)

    # Pre-packed MN-major int16 unit scales (0x7F7F = two UE8M0 exponents of 127)
    # bypass transform_sf so msprof isolates the FP8 GEMM kernel latency.
    # Generate integers in int32 first (torch_npu randint with float32 dtype does
    # not produce integer values) so inputs are exact in FP8 and FP32 accumulation.
    b_data = (
        torch.randint(-2, 3, (NUM_GROUPS, N, K), device=device, dtype=torch.int32)
        .float()
        .to(torch.float8_e4m3fn)
    )
    sfb = torch.full((NUM_GROUPS, sf_k_pairs, N), 0x7F7F, dtype=torch.int16, device=device).transpose(-2, -1)

    rows = []
    for t in T_VALUES:
        logical_m, physical_m, group_ends = _group_geometry(t)
        logical_flops = 2.0 * logical_m * N * K

        a_data = torch.zeros((physical_m, K), device=device, dtype=torch.float8_e4m3fn)
        start = 0
        for end in group_ends:
            if end > start:
                a_data[start:end] = (
                    torch.randint(-2, 3, (end - start, K), device=device, dtype=torch.int32)
                    .float()
                    .to(torch.float8_e4m3fn)
                )
            start = _align_up(end, MK_ALIGNMENT)

        sfa = torch.full((sf_k_pairs, physical_m), 0x7F7F, dtype=torch.int16, device=device).T
        d = torch.empty((physical_m, N), device=device, dtype=torch.bfloat16)
        grouped_layout = torch.tensor(group_ends, device=device, dtype=torch.int32)

        def run():
            api.m_grouped_fp8_gemm_nt_contiguous(
                (a_data, sfa),
                (b_data, sfb),
                d,
                grouped_layout,
                use_psum_layout=True,
                expected_m_for_psum_layout=max(1, logical_m // NUM_GROUPS),
            )

        # Warm / compile and spot-check numerical correctness before timing.
        run()
        torch.npu.synchronize(device)
        _spot_check_correctness(a_data, b_data, d, group_ends)

        samples_us: list[float] = []
        for _ in range(num_samples):
            dur_ms = do_bench(run, backend="msprof", warmup=25, rep=100, device=device, early_stop_baseline=None)
            assert dur_ms > 0
            samples_us.append(dur_ms * 1e3)

        prof = do_bench(run, backend="msprof_detail", _n_warmup=15, _n_repeat=30, device=device, early_stop_baseline=None)
        assert prof.dur_ns > 0

        med_us = statistics.median(samples_us)
        tflops = logical_flops / (med_us * 1e-6) / 1e12
        mfu_pct = _compute_mfu(logical_flops, med_us, peak_fp8_tflops) * 100.0
        assert mfu_pct > 0
        rows.append((t, logical_m, physical_m, med_us, samples_us, tflops, mfu_pct, prof))

        del a_data, sfa, d, grouped_layout
        torch.npu.empty_cache()

    print(
        f"\n=== m_grouped_fp8_gemm_nt_contiguous msprof Benchmark on {device} "
        f"(N={N}, K={K}, G={NUM_GROUPS}, cube_cores={num_cores}, "
        f"aic_clock={clock_mhz:.0f}MHz, peak_fp8={peak_fp8_tflops:.2f} TFLOPS, samples={num_samples}) ==="
    )
    print(
        f"{'T':>6} {'Logical M':>11} {'Physical M':>11} {'PadEff%':>8} "
        f"{'Latency (us)':>13} {'TFLOPS':>10} {'MFU%':>8} "
        f"{'MAD%':>8} {'Scalar%':>9}"
    )
    for t, logical_m, physical_m, med_us, samples_us, tflops, mfu_pct, prof in rows:
        pad_eff_pct = logical_m / physical_m * 100.0
        print(
            f"{t:>6} {logical_m:>11} {physical_m:>11} {pad_eff_pct:>7.1f}% "
            f"{med_us:>13.2f} {tflops:>10.1f} {mfu_pct:>7.2f}% "
            f"{prof.aic_mad * 100:>7.1f}% {prof.aic_scalar * 100:>8.1f}%"
        )
        print(
            f"       raw samples (us)={[round(x, 2) for x in samples_us]} "
            f"[min={min(samples_us):.2f}, max={max(samples_us):.2f}]"
        )


if __name__ == "__main__":
    if pytest is not None:
        raise SystemExit(pytest.main([__file__, "-s", *sys.argv[1:]]))

    class _Runner(unittest.TestCase):
        def test_geometry_and_mfu(self):
            test_m_grouped_fp8_geometry_and_mfu_formula()

        def test_fp8_perf(self):
            test_m_grouped_fp8_nt_perf_msprof()

    unittest.main()
