"""Performance comparison for m_grouped_bf16_gemm_nt_contiguous:
all-(M, N, K) dynamic at compile time vs. only-M dynamic (static N, K).
"""

from __future__ import annotations

import os
import statistics
import sys
import time
import unittest
from dataclasses import dataclass
from pathlib import Path

import torch

# Allow running directly via `python examples/ascend/deepgemm/test_m_grouped_bf16_dynamic_perf.py`.
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import tilelang
from tilelang.profiler import do_bench
from tvm.tirx import Var

from examples.ascend.deepgemm import api
from examples.ascend.deepgemm.config import (
    GemmDesc,
    GemmType,
    Major,
    compile_time_desc,
    execution_config,
    select_gemm_config,
)
from examples.ascend.deepgemm.kernels.bf16_gemm import build_bf16_gemm

try:
    import pytest
    import tilelang.testing

    requires_ascend = tilelang.testing.requires_ascend
    ascend_backend_compiled = tilelang.testing.ascend_backend_compiled
    ascend_device_available = tilelang.testing._ascend_device_available
    without_kernel_cache = tilelang.testing.without_kernel_cache
except ImportError:
    import contextlib
    from tilelang.env import CacheState

    pytest = None

    @contextlib.contextmanager
    def without_kernel_cache():
        enabled = CacheState.is_enabled()
        CacheState.disable()
        try:
            yield
        finally:
            if enabled:
                CacheState.enable()
            else:
                CacheState.disable()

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
    # Narrow-N case: static-(N, K) shrinks block_n=64, widens block_k=256, and sets l2_ctrl_a=NOTALLOC_KEEP.
    PerfCase("small_n", total_m=1024, n=64, k=256, group_ends=(180, 460, 720, 980)),
    # Medium MoE with non-power-of-two K/N: same 256x256x128 tile config; isolates dynamic PIPE_S / tail-branch cost.
    PerfCase("medium_moe", total_m=2048, n=1024, k=1536, group_ends=(210, 490, 760, 1000, 1260, 1510, 1770, 2020)),
    # Large compute-bound MoE: same 256x256x128 tile config; measures steady-state Cube/DMA parity.
    PerfCase("large_moe", total_m=4096, n=4096, k=4096, group_ends=(480, 990, 1500, 2010, 2520, 3030, 3540, 4050)),
)


def _make_desc(case: PerfCase, num_cores: int, compiled_dims: str) -> GemmDesc:
    return GemmDesc(
        m=case.total_m,
        n=case.n,
        k=case.k,
        a_dtype="bfloat16",
        b_dtype="bfloat16",
        cd_dtype="bfloat16",
        major_a=Major.K,
        major_b=Major.K,
        acc=False,
        gemm_type=GemmType.MGroupedContiguousWithPsumLayout,
        num_groups=case.num_groups,
        expected_m=case.total_m // case.num_groups,
        expected_k=case.k,
        num_cores=num_cores,
        epilogue_kind="identity",
        outer_stride_a=case.k,
        outer_stride_b=case.k,
        outer_stride_d=case.n,
        output_alignment=0,
        compiled_dims=compiled_dims,
    )


def _build_compile_args(case: PerfCase, num_cores: int, *, all_dynamic: bool):
    compiled_dims = "" if all_dynamic else "nk"
    desc = _make_desc(case, num_cores=num_cores, compiled_dims=compiled_dims)
    cfg_desc = compile_time_desc(desc) if all_dynamic else desc
    config = execution_config(cfg_desc, select_gemm_config(cfg_desc))
    compile_shape = (None, None, None) if all_dynamic else (None, case.n, case.k)
    return (
        *compile_shape,
        Major.K,
        Major.K,
        "bfloat16",
        False,
        config,
        "identity",
        GemmType.MGroupedContiguousWithPsumLayout,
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
    d_ref = torch.empty((case.total_m, case.n), device=device, dtype=torch.bfloat16)
    d_dyn = torch.empty((case.total_m, case.n), device=device, dtype=torch.bfloat16)
    grouped_layout = torch.tensor(case.group_ends, device=device, dtype=torch.int32)
    return a, b, d_ref, d_dyn, grouped_layout, a_cpu, b_cpu


def _cpu_expected(case: PerfCase, a_cpu: torch.Tensor, b_cpu: torch.Tensor) -> torch.Tensor:
    slices = []
    start = 0
    for g, end in enumerate(case.group_ends):
        aligned_end = ((end + 255) // 256) * 256
        slices.append(a_cpu[start:aligned_end] @ b_cpu[g].T)
        start = aligned_end
    return torch.cat(slices, dim=0).bfloat16()


def _assert_param_dynamicity(params, *, all_dynamic: bool, n: int, k: int) -> None:
    a_param, b_param, d_param, _ = params
    assert isinstance(a_param.shape[0], Var) and a_param.shape[0].name == "shape_m"
    assert isinstance(d_param.shape[0], Var) and d_param.shape[0].name == "shape_m"
    if all_dynamic:
        assert isinstance(a_param.shape[1], Var) and a_param.shape[1].name == "shape_k"
        assert isinstance(b_param.shape[1], Var) and b_param.shape[1].name == "shape_n"
        assert isinstance(b_param.shape[2], Var) and b_param.shape[2].name == "shape_k"
        assert isinstance(d_param.shape[1], Var) and d_param.shape[1].name == "shape_n"
    else:
        assert a_param.shape[1] == k
        assert b_param.shape[1] == n and b_param.shape[2] == k
        assert d_param.shape[1] == n


def test_compare_compile_and_codegen_overhead():
    """Compare multi-shape lowering cost, configs, and dynamicity without requiring an NPU."""
    if not ascend_backend_compiled():
        if pytest is not None:
            pytest.skip("Ascend backend is not built into this library")
        raise unittest.SkipTest("Ascend backend is not built into this library")

    prev_arch = os.environ.get("ASCEND_NPU_ARCH")
    if not prev_arch:
        os.environ["ASCEND_NPU_ARCH"] = "dav-3510"

    try:
        m_only_lowered: dict[tuple, tuple[object, float]] = {}
        all_dyn_lowered: dict[tuple, tuple[object, float]] = {}

        m_only_total_s = 0.0
        for case in PERF_CASES:
            args = _build_compile_args(case, num_cores=32, all_dynamic=False)
            t0 = time.perf_counter()
            if args not in m_only_lowered:
                art = tilelang.lower(build_bf16_gemm.get_tir(*args), target="ascend", enable_device_compile=False)
                dt = time.perf_counter() - t0
                m_only_lowered[args] = (art, dt)
            else:
                dt = time.perf_counter() - t0
            m_only_total_s += dt
            _assert_param_dynamicity(m_only_lowered[args][0].params, all_dynamic=False, n=case.n, k=case.k)

        all_dyn_total_s = 0.0
        for case in PERF_CASES:
            args = _build_compile_args(case, num_cores=32, all_dynamic=True)
            t0 = time.perf_counter()
            if args not in all_dyn_lowered:
                art = tilelang.lower(build_bf16_gemm.get_tir(*args), target="ascend", enable_device_compile=False)
                dt = time.perf_counter() - t0
                all_dyn_lowered[args] = (art, dt)
            else:
                dt = time.perf_counter() - t0
            all_dyn_total_s += dt
            _assert_param_dynamicity(all_dyn_lowered[args][0].params, all_dynamic=True, n=case.n, k=case.k)

        assert len(m_only_lowered) == len(PERF_CASES)
        assert len(all_dyn_lowered) == 1

        print("\n=== Host Compile / Lowering Comparison across 3 Shapes (no NPU required) ===")
        print(
            f"{'Case':<12} {'Shape (M,N,K)':<18} "
            f"{'M-only Tile/Stages':<24} {'All-Dyn Tile/Stages':<24} "
            f"{'M-only Lower (s)':>16} {'All-Dyn Lower (s)':>17}"
        )
        for idx, case in enumerate(PERF_CASES):
            args_m = _build_compile_args(case, num_cores=32, all_dynamic=False)
            args_d = _build_compile_args(case, num_cores=32, all_dynamic=True)
            cfg_m, cfg_d = args_m[7], args_d[7]
            dt_m = m_only_lowered[args_m][1]
            dt_d = all_dyn_lowered[args_d][1] if idx == 0 else 0.0
            tile_m = f"{cfg_m.block_m}x{cfg_m.block_n}x{cfg_m.block_k} (L1={cfg_m.num_l1_stages})"
            tile_d = f"{cfg_d.block_m}x{cfg_d.block_n}x{cfg_d.block_k} (L1={cfg_d.num_l1_stages})"
            print(
                f"{case.name:<12} {f'({case.total_m},{case.n},{case.k})':<18} "
                f"{tile_m:<24} {tile_d:<24} {dt_m:>16.3f} {dt_d:>17.3f}"
            )
        print(
            f"Total lowering across {len(PERF_CASES)} shapes: "
            f"M-only dynamic = {m_only_total_s:.3f}s ({len(m_only_lowered)} compiles) vs "
            f"All-(M,N,K) dynamic = {all_dyn_total_s:.3f}s ({len(all_dyn_lowered)} compile, "
            f"{m_only_total_s / max(all_dyn_total_s, 1e-9):.2f}x faster)"
        )
    finally:
        if prev_arch is None:
            os.environ.pop("ASCEND_NPU_ARCH", None)


@requires_ascend
def test_compare_npu_kernel_perf():
    """Controlled A/B device benchmark comparing M-only dynamic vs all-(M, N, K) dynamic."""
    if os.environ.get("TILELANG_DEFAULT_TARGET") == "pto":
        if pytest is not None:
            pytest.skip("PTO L0C->UB MTE does not support quant_pre != 0 yet")
        raise unittest.SkipTest("PTO L0C->UB MTE does not support quant_pre != 0 yet")

    device = torch.device("npu", torch.npu.current_device())
    num_cores = int(torch.npu.get_device_properties(device.index).cube_core_num)
    clock_mhz = _aic_clock_mhz()
    peak_bf16_tflops = _peak_bf16_tflops(num_cores, clock_mhz)
    num_samples = int(os.environ.get("DEEPGEMM_PERF_SAMPLES", "3"))

    # 1. Measure cold multi-shape JIT compilation + first launch wall time.
    tensors_by_case = {case.name: _prepare_tensors(case, device) for case in PERF_CASES}
    torch.npu.synchronize(device)

    with without_kernel_cache():
        build_bf16_gemm._kernel_cache.clear()
        build_bf16_gemm._call_form_cache.clear()
        t0 = time.perf_counter()
        m_only_kernels = {}
        for case in PERF_CASES:
            a, b, d_ref, _, layout, _, _ = tensors_by_case[case.name]
            kernel_m = build_bf16_gemm(*_build_compile_args(case, num_cores=num_cores, all_dynamic=False))
            kernel_m(a, b, d_ref, layout)
            m_only_kernels[case.name] = kernel_m
        torch.npu.synchronize(device)
        m_only_cold_s = time.perf_counter() - t0
        m_only_cache_count = len(build_bf16_gemm._kernel_cache)

        build_bf16_gemm._kernel_cache.clear()
        build_bf16_gemm._call_form_cache.clear()
        t0 = time.perf_counter()
        for case in PERF_CASES:
            a, b, _, d_dyn, layout, _, _ = tensors_by_case[case.name]
            api.m_grouped_bf16_gemm_nt_contiguous(a, b, d_dyn, layout, use_psum_layout=True)
        torch.npu.synchronize(device)
        all_dyn_cold_s = time.perf_counter() - t0
        all_dyn_cache_count = len(build_bf16_gemm._kernel_cache)
        assert all_dyn_cache_count == 1
        kernel_all_dyn = next(iter(build_bf16_gemm._kernel_cache.values()))

    assert m_only_cache_count == len(PERF_CASES)

    # 2. Verify numerical correctness and post-compilation parameter dynamicity before timing.
    for case in PERF_CASES:
        a, b, d_ref, d_dyn, layout, a_cpu, b_cpu = tensors_by_case[case.name]
        expected = _cpu_expected(case, a_cpu, b_cpu)
        _assert_param_dynamicity(m_only_kernels[case.name].params, all_dynamic=False, n=case.n, k=case.k)
        _assert_param_dynamicity(kernel_all_dyn.params, all_dynamic=True, n=case.n, k=case.k)
        torch.testing.assert_close(d_ref.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(d_dyn.cpu(), expected, rtol=0, atol=0)

    # 3. Interleaved A/B + B/A steady-state device kernel timing with msprof + L2 cache flush.
    rows = []
    for case in PERF_CASES:
        a, b, d_ref, d_dyn, layout, _, _ = tensors_by_case[case.name]
        kernel_m = m_only_kernels[case.name]

        def run_m_only():
            kernel_m(a, b, d_ref, layout)

        def run_all_dyn():
            kernel_all_dyn(a, b, d_dyn, layout)

        m_samples_us: list[float] = []
        d_samples_us: list[float] = []
        for s in range(num_samples):
            if s % 2 == 0:
                m_ms = do_bench(run_m_only, backend="msprof", warmup=25, rep=100, device=device, early_stop_baseline=None)
                d_ms = do_bench(run_all_dyn, backend="msprof", warmup=25, rep=100, device=device, early_stop_baseline=None)
            else:
                d_ms = do_bench(run_all_dyn, backend="msprof", warmup=25, rep=100, device=device, early_stop_baseline=None)
                m_ms = do_bench(run_m_only, backend="msprof", warmup=25, rep=100, device=device, early_stop_baseline=None)
            assert m_ms > 0 and d_ms > 0
            m_samples_us.append(m_ms * 1e3)
            d_samples_us.append(d_ms * 1e3)

        prof_m = do_bench(run_m_only, backend="msprof_detail", _n_warmup=15, _n_repeat=30, device=device, early_stop_baseline=None)
        prof_d = do_bench(run_all_dyn, backend="msprof_detail", _n_warmup=15, _n_repeat=30, device=device, early_stop_baseline=None)
        assert prof_m.dur_ns > 0 and prof_d.dur_ns > 0

        ref_us = statistics.median(m_samples_us)
        cand_us = statistics.median(d_samples_us)
        ratio = ref_us / cand_us
        slowdown_pct = (1.0 / ratio - 1.0) * 100.0
        rows.append((case, ref_us, m_samples_us, cand_us, d_samples_us, ratio, slowdown_pct, prof_m, prof_d))

    print(
        f"\n=== NPU Performance Comparison on {device} "
        f"(cube_cores={num_cores}, aic_clock={clock_mhz:.0f}MHz, "
        f"peak_bf16={peak_bf16_tflops:.2f} TFLOPS, samples={num_samples}) ==="
    )
    print(
        f"Cold JIT compile + 1st launch across {len(PERF_CASES)} shapes: "
        f"M-only dynamic = {m_only_cold_s:.3f}s ({m_only_cache_count} kernels) | "
        f"All-(M,N,K) dynamic = {all_dyn_cold_s:.3f}s ({all_dyn_cache_count} kernel)"
    )
    print(
        f"{'Case':<12} {'Shape (M,N,K,G)':<22} "
        f"{'M-only (us)':>12} {'All-Dyn (us)':>13} {'Gap (us)':>10} "
        f"{'Ratio r':>9} {'Slowdown':>10} "
        f"{'TFLOPS (M/D)':>15} {'MFU% (M/D)':>14} "
        f"{'MAD% (M/D)':>14} {'Scalar% (M/D)':>15}"
    )
    for case, ref_us, m_s, cand_us, d_s, ratio, slowdown_pct, prof_m, prof_d in rows:
        m_tflops = case.logical_flops / (ref_us * 1e-6) / 1e12
        d_tflops = case.logical_flops / (cand_us * 1e-6) / 1e12
        m_mfu_pct = _compute_mfu(case.logical_flops, ref_us, peak_bf16_tflops) * 100.0
        d_mfu_pct = _compute_mfu(case.logical_flops, cand_us, peak_bf16_tflops) * 100.0
        assert m_mfu_pct > 0 and d_mfu_pct > 0
        tflops_str = f"{m_tflops:.1f}/{d_tflops:.1f}"
        mfu_str = f"{m_mfu_pct:.1f}/{d_mfu_pct:.1f}"
        mad_str = f"{prof_m.aic_mad * 100:.1f}/{prof_d.aic_mad * 100:.1f}"
        scalar_str = f"{prof_m.aic_scalar * 100:.1f}/{prof_d.aic_scalar * 100:.1f}"
        shape_str = f"({case.total_m},{case.n},{case.k},{case.num_groups})"
        pad_eff_pct = case.logical_m / case.physical_m * 100.0
        print(
            f"{case.name:<12} {shape_str:<22} "
            f"{ref_us:>12.2f} {cand_us:>13.2f} {cand_us - ref_us:>+10.2f} "
            f"{ratio:>9.4f} {slowdown_pct:>+9.2f}% "
            f"{tflops_str:>15} {mfu_str:>14} "
            f"{mad_str:>14} {scalar_str:>15}"
        )
        print(
            f"             pad_eff={pad_eff_pct:.1f}% (logical_m={case.logical_m}/{case.physical_m}) | "
            f"raw samples (us): M-only={[round(x, 2) for x in m_s]} "
            f"[min={min(m_s):.2f}, max={max(m_s):.2f}] | "
            f"All-Dyn={[round(x, 2) for x in d_s]} [min={min(d_s):.2f}, max={max(d_s):.2f}]"
        )


if __name__ == "__main__":
    if pytest is not None:
        raise SystemExit(pytest.main([__file__, "-s", *sys.argv[1:]]))

    class _Runner(unittest.TestCase):
        def test_compile_and_codegen_overhead(self):
            test_compare_compile_and_codegen_overhead()

        def test_npu_kernel_perf(self):
            test_compare_npu_kernel_perf()

    unittest.main()
