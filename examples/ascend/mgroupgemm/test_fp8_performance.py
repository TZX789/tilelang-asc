"""Run with pytest -sv test_fp8_performance.py on the 28-core Ascend 950PR."""

import math
import os
import statistics

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")

from deepgemm import m_grouped_fp8_gemm_nt_contiguous
from test_mgroupgemm import PERF_CASES, _build_grouped, npu_device
from test_mgroupgemm_baseline import _as_matrix, _bench_us


_CASES = {case["label"]: case for case in PERF_CASES}


@pytest.mark.parametrize("label", ["fp8-m1024-g1", "fp8-m8k-g8", "fp8-m32k-g8"])
def test_fp8_faster_than_ops_transformer(label, npu_device, monkeypatch):
    """Require a real native comparison and a strictly lower median for every shape."""
    index = torch.npu.current_device()
    name = torch.npu.get_device_name(index)
    cores = torch.npu.get_device_properties(index).cube_core_num
    if "950PR" not in name or cores != 28:
        pytest.skip(f"Requires Ascend 950PR with 28 Cube cores, got {name} with {cores}")
    rounds = int(os.environ.get("PERF_ROUNDS", "20"))
    assert rounds > 0, "PERF_ROUNDS must be positive"
    monkeypatch.setenv("MGEMM_BENCH_BACKEND", "msprof_detail")
    native = getattr(torch.ops.npu, "npu_grouped_matmul", None)
    assert native is not None, "Missing torch.ops.npu.npu_grouped_matmul on the target device"

    case = _build_grouped(_CASES[label], fp8=True)
    a, b, sfa, sfb, ends = (case[key].to(npu_device) for key in ("a", "b", "sfa", "sfb", "layout"))
    m, n = case["m_alloc"], case["N"]
    assert sum(end - start for start, end in case["bounds"]) == m
    d = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=npu_device)

    def tilelang_call():
        # Include both live FP32 scale tensors in every timed call.
        m_grouped_fp8_gemm_nt_contiguous((a, sfa), (b, sfb), d, ends)

    # Pin the successful native variant from the baseline probe. Its KN weights,
    # unit per-channel scales and int64 group ends are prepared outside timing.
    weights = b.transpose(1, 2).contiguous()
    scales = torch.ones((ends.numel(), n), dtype=torch.float32, device=npu_device)
    group_list = ends.to(torch.int64)

    def ops_call():
        return native(
            x=[a], weight=[weights], scale=[scales], bias=None, group_list=group_list,
            group_list_type=0, split_item=3, group_type=0, act_type=0, output_dtype=torch.bfloat16,
        )

    tilelang_call()
    torch.testing.assert_close(d.cpu().float(), case["expected"], rtol=0, atol=0)
    result = _as_matrix(ops_call(), m, n)
    assert result is not None, f"{label} returned an unexpected native output shape"
    actual = result.cpu().float()
    for group, (start, end) in enumerate(case["bounds"]):
        close = torch.isclose(actual[start:end], case["expected"][start:end], rtol=0.03, atol=0.03)
        assert close.float().mean().item() >= 0.995, f"{label} native accuracy failed for group {group}"

    tl_times, ops_times = [], []
    for i in range(rounds):
        if i % 2 == 0:
            tl, ops = _bench_us(tilelang_call), _bench_us(ops_call)
        else:
            ops, tl = _bench_us(ops_call), _bench_us(tilelang_call)
        assert all(math.isfinite(t) and t > 0 for t in (tl, ops)), f"Invalid timings {tl=}, {ops=}"
        tl_times.append(tl)
        ops_times.append(ops)
        print(f"  round {i + 1}/{rounds}: tilelang {tl:.3f} us | ops {ops:.3f} us")

    tl_us, ops_us = statistics.median(tl_times), statistics.median(ops_times)
    wins = sum(t < o for t, o in zip(tl_times, ops_times))
    summary = (
        f"{label}  TileLang {tl_us:.3f} us  ops-transformer {ops_us:.3f} us  "
        f"ops/tilelang={ops_us / tl_us:.5f}x  wins={wins}/{rounds}"
    )
    print(f"[perf] {summary}")
    assert tl_us < ops_us, summary
