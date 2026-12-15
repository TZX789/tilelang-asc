"""Exercise optimized and generic FP8 schedules with changing psums and scale pairs."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")
from test_mgroupgemm import PERF_CASES, _build_grouped, _group_bounds, _run_and_check, npu_device
from deepgemm import api, m_grouped_fp8_gemm_nt_contiguous


_CASES = {case["label"]: case for case in PERF_CASES}
# The generic 256x256 schedule loads two full 4096-wide scale chunks,
# then reuses the first L1 slot for the final 512 K elements.
_CASES["fp8-scale-reuse"] = dict(label="fp8-scale-reuse", ends=[256], N=256, K=8704, fp8=True)


def test_dynamic_m_and_groups_reuse_kernels(npu_device, monkeypatch):
    """Changing M or G, including across tile widths, must reuse both kernels."""
    if api._num_cores(npu_device) != 28:
        pytest.skip("The optimized schedule requires 28 Cube cores")

    def observe(name):
        build = getattr(api, name)
        kernels = []

        def tracked(*args, **kwargs):
            kernel = build(*args, **kwargs)
            kernels.append(kernel)
            return kernel

        monkeypatch.setattr(api, name, tracked)
        return kernels

    gemms = observe("build_fp8_gemm")
    packers = observe("build_grouped_sf")
    # Vary G at fixed M, then M at fixed G. Cover empty groups, padded
    # rows, partial AIV grids and both paired and unpaired Cube scheduling.
    layouts = (
        [256],
        [0] * 7 + [256],
        [256 * i for i in range(1, 9)],
        [17, 256, 509],  # One full wave, then four tiles shared by eight cores.
        [1024],
        [129, 256, 1024],
        [512, 1024],
        [1024, 1281, 1536],  # Twelve split tiles and a trailing empty group.
        [1792],  # Exactly four full waves.
        [2304],  # Small remainder after five waves stays wide.
        [3072],  # Exactly 56 scale tiles.
        [3328],  # 58 scale tiles, so two AIVs need a second iteration.
    )
    for ends in layouts:
        case = _build_grouped(dict(ends=ends, N=4096, K=1536), fp8=True)
        _run_and_check(case, npu_device)
    for kernels in (gemms, packers):
        assert len(kernels) == len(layouts)
        assert all(kernel is kernels[0] for kernel in kernels)
    print("[reuse] dynamic M and G share one GEMM and one scale kernel PASS")


def test_grouped_sf_trailing_padding(npu_device):
    """Check the packed rows directly, including a full interval after the final group."""
    if api._num_cores(npu_device) != 28:
        pytest.skip("The optimized schedule requires 28 Cube cores")
    pack = api.build_grouped_sf(4096, 48, 56)
    for ends in ([129], [0, 17, 256, 385, 512]):
        bounds, aligned = _group_bounds(ends)
        m = aligned + 256
        a = torch.full((m, 48), float("nan"))
        expected = torch.zeros((24, m), dtype=torch.int16)
        for start, end in bounds:
            a[start:end] = 1.0
            expected[:, start:end] = 0x7F7F  # Two UE8M0 unit scales.
        b = torch.ones((len(ends), 4096, 48), device=npu_device)
        sa = torch.full_like(expected, -1, device=npu_device)
        sb = torch.empty((len(ends), 24, 4096), dtype=torch.int16, device=npu_device)
        pack(a.to(npu_device), b, torch.tensor(ends, dtype=torch.int32, device=npu_device), sa, sb)
        torch.testing.assert_close(sa.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("label,ragged", [
    ("fp8-m1024-g1", [789]),
    ("fp8-m8k-g8", [17, 256, 1535, 3050, 4096, 5090, 6160, 8192]),
    ("fp8-m32k-g8", [4017, 8192, 12163, 16384, 20480, 24553, 28672, 32761]),
    ("fp8-scale-reuse", [199]),
])
def test_fp8_schedule(label, ragged, npu_device):
    """Exact CPU oracle. Change metadata and scales in place between launches."""
    case = _build_grouped(_CASES[label], fp8=True)
    a, b, sa, sb, ends = (case[k].to(npu_device) for k in ("a", "b", "sfa", "sfb", "layout"))
    d = torch.empty_like(case["expected"], device=npu_device, dtype=torch.bfloat16)

    def run():
        d.fill_(float("nan"))
        m_grouped_fp8_gemm_nt_contiguous((a, sa), (b, sb), d, ends)
        return d.cpu().float()

    torch.testing.assert_close(run(), case["expected"], rtol=0, atol=0)
    if label == "fp8-m1024-g1":
        # Keep the allocation and JIT entry fixed while changing the final
        # wave from split to wide. Only the first 768 rows are scheduled.
        ends.fill_(768)
        torch.testing.assert_close(run()[:768], case["expected"][:768], rtol=0, atol=0)
    bounds, m = _group_bounds(ragged)
    assert m == case["m_alloc"]
    rng = torch.Generator().manual_seed(23)
    # All products are multiples of 1/16. FP32 accumulates the small integers exactly.
    fa, fb = [2.0 ** torch.randint(-2, 1, s.shape, generator=rng).float() for s in (sa, sb)]
    valid = torch.zeros(m, dtype=torch.bool)
    for start, end in bounds:
        valid[start:end] = True
    fa[~valid] = float("nan")  # Padding must be ignored before UE8M0 validation.
    sa.copy_(fa)
    sb.copy_(fb)
    ends.copy_(torch.tensor(ragged, dtype=torch.int32))
    actual = run()
    for g, (start, end) in enumerate(bounds):
        if start == end:
            continue
        x = case["a"][start:end].float() * fa[start:end].repeat_interleave(32, dim=-1)
        w = case["b"][g].float() * fb[g].repeat_interleave(32, dim=-1)
        expected = (x @ w.T).bfloat16().float()
        torch.testing.assert_close(actual[start:end], expected, rtol=0, atol=0)
    print(f"[oracle] {label} exact unit + nonuniform scales and changed psums PASS")
