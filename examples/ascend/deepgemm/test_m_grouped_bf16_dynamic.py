"""Verify m_grouped_bf16_gemm_nt_contiguous compiles with dynamic M, N, and K."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch

# Allow running directly as `python examples/ascend/deepgemm/test_m_grouped_bf16_dynamic.py`.
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import tilelang
from tvm.tirx import Var

from examples.ascend.deepgemm import api
from examples.ascend.deepgemm.kernels.bf16_gemm import build_bf16_gemm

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


def _exact_input(shape, seed: int) -> torch.Tensor:
    return torch.randint(-2, 3, shape, generator=torch.Generator().manual_seed(seed)).float()


def _make_m_grouped_case(total_m: int, n: int, k: int, group_ends: list[int], device: str, *, strided: bool = False):
    a_cpu = _exact_input((total_m, k), seed=total_m + k)
    start = 0
    for end in group_ends:
        if end < ((end + 255) // 256) * 256:
            pad_end = ((end + 255) // 256) * 256
            a_cpu[end:pad_end] = 0
        start = ((end + 255) // 256) * 256
    if start < total_m:
        a_cpu[start:] = 0

    b_cpu = _exact_input((len(group_ends), n, k), seed=n + k)
    if strided:
        a_storage = torch.zeros((total_m, k + 16), dtype=torch.bfloat16, device=device)
        a_storage[:, :k] = a_cpu.to(dtype=torch.bfloat16, device=device)
        a = a_storage[:, :k]
        b_storage = torch.zeros((len(group_ends), n, k + 32), dtype=torch.bfloat16, device=device)
        b_storage[:, :, :k] = b_cpu.to(dtype=torch.bfloat16, device=device)
        b = b_storage[:, :, :k]
    else:
        a = a_cpu.to(dtype=torch.bfloat16, device=device)
        b = b_cpu.to(dtype=torch.bfloat16, device=device)
    d = torch.empty((total_m, n), dtype=torch.bfloat16, device=device)
    grouped_layout = torch.tensor(group_ends, dtype=torch.int32, device=device)
    return a, b, d, grouped_layout, a_cpu, b_cpu


def _assert_dynamic_mnk_params(params) -> None:
    # Expected runtime ABI for M-grouped BF16 NT (identity epilogue):
    #   (gm_a[shape_m, shape_k], gm_b[num_groups, shape_n, shape_k],
    #    gm_d[shape_m, shape_n], grouped_layout[num_groups])
    assert len(params) == 4, f"Expected 4 runtime tensor params, got {len(params)}"
    a_param, b_param, d_param, layout_param = params

    shape_m, shape_k = a_param.shape
    num_groups, shape_n, b_shape_k = b_param.shape
    d_shape_m, d_shape_n = d_param.shape
    (layout_groups,) = layout_param.shape

    for sym, expected_name in (
        (shape_m, "shape_m"),
        (shape_n, "shape_n"),
        (shape_k, "shape_k"),
        (num_groups, "num_groups"),
    ):
        assert isinstance(sym, Var), f"Expected {expected_name} to remain a dynamic TIR Var, got {type(sym)}: {sym!r}"
        assert sym.name == expected_name, f"Expected symbol name {expected_name!r}, got {sym.name!r}"

    # Shared symbolic axes must refer to the same TIR Var across tensors.
    assert shape_m.same_as(d_shape_m)
    assert shape_n.same_as(d_shape_n)
    assert shape_k.same_as(b_shape_k)
    assert num_groups.same_as(layout_groups)


def test_m_grouped_bf16_nt_compile_time_dynamic_mnk():
    if not ascend_backend_compiled():
        if pytest is not None:
            pytest.skip("Ascend backend is not built into this library")
        raise unittest.SkipTest("Ascend backend is not built into this library")

    compile_calls = []
    launch_calls = []

    def fake_build(*compile_args, **compile_kwargs):
        compile_calls.append((compile_args, compile_kwargs))

        def fake_kernel(*runtime_args):
            launch_calls.append(runtime_args)

        return fake_kernel

    cases = [
        ((512, 32, 64, [17, 289]), False, {}),
        ((768, 96, 160, [45, 310, 560]), True, {"expected_m_for_psum_layout": 128}),
        ((1024, 300, 256, [120, 400, 700, 900]), False, {"compiled_dims": "nk"}),
    ]

    with (
        mock.patch.object(api, "_same_device", return_value=None),
        mock.patch.object(api, "_num_cores", return_value=32),
        mock.patch.object(api, "build_bf16_gemm", side_effect=fake_build),
    ):
        for (total_m, n, k, ends), strided, extra_kwargs in cases:
            a, b, d, layout, _, _ = _make_m_grouped_case(total_m, n, k, ends, device="cpu", strided=strided)
            api.m_grouped_bf16_gemm_nt_contiguous(a, b, d, layout, **extra_kwargs)

        # Verify NN variant remains unchanged (still compiles N and K statically by default).
        a_nn, b_nn_t, d_nn, layout_nn, _, _ = _make_m_grouped_case(512, 64, 128, [20, 300], device="cpu")
        api.m_grouped_bf16_gemm_nn_contiguous(a_nn, b_nn_t.transpose(1, 2).contiguous(), d_nn, layout_nn)

    assert len(compile_calls) == 4
    nt_compile_calls = compile_calls[:3]
    nn_compile_args, _ = compile_calls[3]
    assert nn_compile_args[:3] == (None, 64, 128)

    # Every NT call must compile with (m=None, n=None, k=None) and the exact same GemmConfig.
    first_nt_args, first_nt_kwargs = nt_compile_calls[0]
    assert first_nt_args[:3] == (None, None, None)
    for nt_args, nt_kwargs in nt_compile_calls[1:]:
        assert nt_args == first_nt_args, f"Compile-time args varied with M/N/K: {nt_args} != {first_nt_args}"
        assert nt_kwargs == first_nt_kwargs

    # Concrete M, N, K only appear in the launch-time tensor arguments.
    assert len(launch_calls) == 4
    for ((total_m, n, k, ends), _, _), runtime_args in zip(cases, launch_calls[:3]):
        gm_a, gm_b, gm_d, gm_layout = runtime_args
        assert tuple(gm_a.shape) == (total_m, k)
        assert tuple(gm_b.shape) == (len(ends), n, k)
        assert tuple(gm_d.shape) == (total_m, n)
        assert tuple(gm_layout.shape) == (len(ends),)

    # Elaborate TIR and lower through the Ascend compiler pipeline to verify M, N, K stay dynamic after compilation.
    prim_func = build_bf16_gemm.get_tir(*first_nt_args, **first_nt_kwargs)
    prev_arch = os.environ.get("ASCEND_NPU_ARCH")
    if not prev_arch:
        os.environ["ASCEND_NPU_ARCH"] = "dav-3510"
    try:
        artifact = tilelang.lower(prim_func, target="ascend", enable_device_compile=False)
    finally:
        if prev_arch is None:
            os.environ.pop("ASCEND_NPU_ARCH", None)

    _assert_dynamic_mnk_params(artifact.params)

    host_ir = str(artifact.host_mod)
    for dynamic_sym in ("shape_m", "shape_n", "shape_k", "num_groups"):
        assert dynamic_sym in host_ir, f"Expected {dynamic_sym} to be resolved dynamically in host wrapper"
    assert "int32_t shape_k" in artifact.kernel_source
    assert "int32_t shape_n" in artifact.kernel_source


@requires_ascend
def test_m_grouped_bf16_nt_dynamic_npu_launch():
    if os.environ.get("TILELANG_DEFAULT_TARGET") == "pto":
        if pytest is not None:
            pytest.skip("PTO L0C->UB MTE does not support quant_pre != 0 yet")
        raise unittest.SkipTest("PTO L0C->UB MTE does not support quant_pre != 0 yet")

    build_bf16_gemm._kernel_cache.clear()
    build_bf16_gemm._call_form_cache.clear()

    cases = [
        (512, 32, 64, [17, 289], False),
        (768, 96, 160, [45, 310, 560], True),
        (1024, 300, 256, [130, 520, 810], False),
    ]

    for total_m, n, k, ends, strided in cases:
        a, b, d, layout, a_cpu, b_cpu = _make_m_grouped_case(total_m, n, k, ends, device="npu", strided=strided)
        api.m_grouped_bf16_gemm_nt_contiguous(a, b, d, layout, use_psum_layout=True)

        expected_slices = []
        start = 0
        for g, end in enumerate(ends):
            aligned_end = ((end + 255) // 256) * 256
            expected_slices.append(a_cpu[start:aligned_end] @ b_cpu[g].T)
            start = aligned_end
        expected = torch.cat(expected_slices, dim=0).bfloat16()
        torch.testing.assert_close(d.cpu(), expected, rtol=0, atol=0)

    # All three (M, N, K) launches must reuse the single compiled dynamic-(M, N, K) kernel.
    assert len(build_bf16_gemm._kernel_cache) == 1
    compiled_kernel = next(iter(build_bf16_gemm._kernel_cache.values()))
    _assert_dynamic_mnk_params(compiled_kernel.params)


if __name__ == "__main__":
    if pytest is not None:
        raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))

    class _Runner(unittest.TestCase):
        def test_compile_time_dynamic_mnk(self):
            test_m_grouped_bf16_nt_compile_time_dynamic_mnk()

        def test_dynamic_npu_launch(self):
            test_m_grouped_bf16_nt_dynamic_npu_launch()

    unittest.main()
