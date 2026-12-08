"""Correctness and MFU benchmark for m_grouped_bf16_gemm_nt_contiguous on main."""

from __future__ import annotations

import os
import statistics
import sys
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


@dataclass(frozen=True)
class PerfCase:
    name: str
    total_m: int
    n: int
    k: int
    group_ends: tuple[int, ...]

    @property
    def num_groups(self) -> int:
        return len(self.group_ends)

    @property
    def logical_m(self) -> int:
        total = 0
        start = 0
        for end in self.group_ends:
            total += max(0, end - start)
            start = ((end + 255) // 256) * 256
        return total

    @property
    def logical_flops(self) -> float:
        return 2.0 * self.logical_m * self.n * self.k

    @property
    def physical_m(self) -> int:
        total = 0
        start = 0
        for end in self.group_ends:
            aligned_end = ((end + 255) // 256) * 256
            total += max(0, aligned_end - start)
            start = aligned_end
        return total

    @property
    def physical_flops(self) -> float:
        return 2.0 * self.physical_m * self.n * self.k


# Hardware BF16 peak throughput constants matching _heuristics.pyx (get_hw_desc).
BF16_FLOPS_PER_CYCLE = 8192
DEFAULT_AIC_CLOCK_MHZ = 1650.0


def _aic_clock_mhz() -> float:
    return float(os.environ.get("DEEPGEMM_AIC_CLOCK_MHZ", str(DEFAULT_AIC_CLOCK_MHZ)))


def _peak_bf16_tflops(num_cores: int, clock_mhz: float | None = None) -> float:
    clk = _aic_clock_mhz() if clock_mhz is None else clock_mhz
    return num_cores * BF16_FLOPS_PER_CYCLE * clk * 1e6 / 1e12


def _compute_mfu(logical_flops: float, latency_us: float, peak_tflops: float) -> float:
    """Return Model FLOPs Utilization (achieved logical TFLOPS / hardware peak BF16 TFLOPS)."""
    achieved_tflops = logical_flops / (latency_us * 1e-6) / 1e12
    return achieved_tflops / peak_tflops


PERF_CASES: tuple[PerfCase, ...] = (
    PerfCase("small_n", total_m=1024, n=64, k=256, group_ends=(180, 460, 720, 980)),
    PerfCase("medium_moe", total_m=2048, n=1024, k=1536, group_ends=(210, 490, 760, 1000, 1260, 1510, 1770, 2020)),
    PerfCase("large_moe", total_m=4096, n=4096, k=4096, group_ends=(480, 990, 1500, 2010, 2520, 3030, 3540, 4050)),
)


def _prepare_tensors(case: PerfCase, device: torch.device):
    gen = torch.Generator().manual_seed(case.total_m + case.n + case.k)
    a_cpu = torch.randint(-2, 3, (case.total_m, case.k), generator=gen).float()
    start = 0
    for end in case.group_ends:
        aligned_end = ((end + 255) // 256) * 256
        a_cpu[end:aligned_end] = 0
        start = aligned_end
    if start < case.total_m:
        a_cpu[start:] = 0

    b_cpu = torch.randint(-2, 3, (case.num_groups, case.n, case.k), generator=gen).float()
    a = a_cpu.to(device=device, dtype=torch.bfloat16)
    b = b_cpu.to(device=device, dtype=torch.bfloat16)
    d = torch.empty((case.total_m, case.n), device=device, dtype=torch.bfloat16)
    grouped_layout = torch.tensor(case.group_ends, device=device, dtype=torch.int32)
    return a, b, d, grouped_layout, a_cpu, b_cpu


def _cpu_expected(case: PerfCase, a_cpu: torch.Tensor, b_cpu: torch.Tensor) -> torch.Tensor:
    slices = []
    start = 0
    for g, end in enumerate(case.group_ends):
        aligned_end = ((end + 255) // 256) * 256
        slices.append(a_cpu[start:aligned_end] @ b_cpu[g].T)
        start = aligned_end
    return torch.cat(slices, dim=0).bfloat16()


def test_m_grouped_bf16_mfu_formula():
    """Sanity-check logical/physical row accounting and MFU math on host."""
    peak_tflops = _peak_bf16_tflops(32, DEFAULT_AIC_CLOCK_MHZ)
    assert abs(peak_tflops - 432.5376) < 1e-4

    expected_logical_m = {"small_n": 804, "medium_moe": 1852, "large_moe": 3784}
    for case in PERF_CASES:
        assert case.logical_m == expected_logical_m[case.name]
        assert case.physical_m == case.total_m
        assert 0 < _compute_mfu(case.logical_flops, 400.0, peak_tflops) < 1.0


@requires_ascend
def test_m_grouped_bf16_nt_mfu_on_npu():
    """Check correctness and measure latency, TFLOPS, and MFU for m_grouped_bf16_gemm_nt_contiguous."""
    if os.environ.get("TILELANG_DEFAULT_TARGET") == "pto":
        if pytest is not None:
            pytest.skip("PTO L0C->UB MTE does not support quant_pre != 0 yet")
        raise unittest.SkipTest("PTO L0C->UB MTE does not support quant_pre != 0 yet")

    device = torch.device("npu", torch.npu.current_device())
    num_cores = int(torch.npu.get_device_properties(device.index).cube_core_num)
    clock_mhz = _aic_clock_mhz()
    peak_bf16_tflops = _peak_bf16_tflops(num_cores, clock_mhz)
    num_samples = int(os.environ.get("DEEPGEMM_PERF_SAMPLES", "3"))

    rows = []
    for case in PERF_CASES:
        a, b, d, layout, a_cpu, b_cpu = _prepare_tensors(case, device)

        def run():
            api.m_grouped_bf16_gemm_nt_contiguous(a, b, d, layout, use_psum_layout=True)

        # Verify exact numerical correctness before benchmarking.
        run()
        torch.npu.synchronize(device)
        torch.testing.assert_close(d.cpu(), _cpu_expected(case, a_cpu, b_cpu), rtol=0, atol=0)

        samples_us = []
        for _ in range(num_samples):
            dur_ms = do_bench(run, backend="msprof", warmup=25, rep=100, device=device, early_stop_baseline=None)
            assert dur_ms > 0
            samples_us.append(dur_ms * 1e3)

        prof = do_bench(run, backend="msprof_detail", _n_warmup=15, _n_repeat=30, device=device, early_stop_baseline=None)
        assert prof.dur_ns > 0

        med_us = statistics.median(samples_us)
        tflops = case.logical_flops / (med_us * 1e-6) / 1e12
        mfu_pct = _compute_mfu(case.logical_flops, med_us, peak_bf16_tflops) * 100.0
        assert mfu_pct > 0
        rows.append((case, med_us, samples_us, tflops, mfu_pct, prof))

    print(
        f"\n=== m_grouped_bf16_gemm_nt_contiguous MFU on {device} "
        f"(cube_cores={num_cores}, aic_clock={clock_mhz:.0f}MHz, "
        f"peak_bf16={peak_bf16_tflops:.2f} TFLOPS, samples={num_samples}) ==="
    )
    print(
        f"{'Case':<12} {'Shape (M,N,K,G)':<22} "
        f"{'Latency (us)':>13} {'TFLOPS':>10} {'MFU%':>9} "
        f"{'PadEff%':>9} {'MAD%':>8} {'Scalar%':>9}"
    )
    for case, med_us, samples_us, tflops, mfu_pct, prof in rows:
        shape_str = f"({case.total_m},{case.n},{case.k},{case.num_groups})"
        pad_eff_pct = case.logical_m / case.physical_m * 100.0
        print(
            f"{case.name:<12} {shape_str:<22} "
            f"{med_us:>13.2f} {tflops:>10.1f} {mfu_pct:>8.2f}% "
            f"{pad_eff_pct:>8.1f}% {prof.aic_mad * 100:>7.1f}% {prof.aic_scalar * 100:>8.1f}%"
        )
        print(
            f"             logical_m={case.logical_m}/{case.physical_m} | "
            f"raw samples (us)={[round(x, 2) for x in samples_us]} "
            f"[min={min(samples_us):.2f}, max={max(samples_us):.2f}]"
        )


if __name__ == "__main__":
    if pytest is not None:
        raise SystemExit(pytest.main([__file__, "-s", *sys.argv[1:]]))

    class _Runner(unittest.TestCase):
        def test_mfu_formula(self):
            test_m_grouped_bf16_mfu_formula()

        def test_npu_mfu(self):
            test_m_grouped_bf16_nt_mfu_on_npu()

    unittest.main()
