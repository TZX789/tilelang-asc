"""Run from the TileLang checkout or the root of the standalone archive."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
PROJECT = "mgroupgemm-fp8"
HERE = Path(".tilelang-harness") / PROJECT
OPERATOR = Path("examples/ascend/mgroupgemm") if (ROOT / "examples/ascend/mgroupgemm").is_dir() else Path(".")
sys.path[:0] = [str(ROOT / OPERATOR), str(ROOT / HERE / "runtime/python")]


def make_case(name, rule, device, native):
    import torch
    from tilelang_harness.bench import Case
    from test_mgroupgemm import _build_grouped
    from test_mgroupgemm_baseline import _make_calls, _as_matrix

    built = _build_grouped(dict(rule, label=name), fp8=True)
    a, b, sa, sb, ends = (built[k].to(device) for k in ("a", "b", "sfa", "sfb", "layout"))
    m, n = built["m_alloc"], built["N"]
    expected = built["expected"]
    bounds = built["bounds"]
    assert sum(e - s for s, e in bounds) == m
    x = built["a"].to(device)
    gl = ends.to(torch.int64)
    counts = torch.tensor([e - s for s, e in bounds], dtype=torch.int64, device=device)
    scales = torch.ones((len(bounds), n), dtype=torch.float32, device=device)
    source, fn, schema = native
    # Match the original pytest probe order. All declared groups are contiguous.
    for layout, weight in (("NK", b), ("KN", b.transpose(1, 2).contiguous())):
        calls = _make_calls(fn, x, [x[s:e] for s, e in bounds], weight, list(weight.unbind()),
                            gl, counts, schema, fp8=True, sfb_groups=list(scales.unbind()), sfb_3d=[scales])
        for call, desc in calls:
            try:
                result = call()
                torch.npu.synchronize()
            except Exception:
                continue
            if _as_matrix(result, m, n) is not None:
                break
        else:
            continue
        break
    else:
        raise RuntimeError(f"{name}: no matching FP8 native entry")
    print(f"[native] {name} {source} {layout} {desc}")

    def prepare(impl):
        if impl is native:
            return call
        d = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=device)

        def launch():
            impl((a, sa), (b, sb), d, ends)
            return d

        return launch

    def check(impl):
        actual = _as_matrix(prepare(impl)(), m, n).cpu().float()
        if impl is native:
            fractions = [torch.isclose(actual[s:e], expected[s:e], rtol=0.03, atol=0.03).float().mean().item()
                         for s, e in bounds]
            return {"ok": min(fractions) >= 0.995, "min_fulfill": min(fractions)}
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        return {"ok": True, "max_abs": 0.0}

    return Case(check, prepare)


def diagnose(name, case, candidate, native):
    """A/A noise and component ablations. No promotion."""
    from dataclasses import replace
    from deepgemm import api, config
    from tilelang.profiler import do_bench

    def measure(label, impl):
        assert case.check(impl)["ok"], f"accuracy failed: {label}"
        launch = case.prepare(impl)
        p = do_bench(launch, backend="msprof_detail", _n_warmup=10, _n_repeat=50)
        us = p.dur_ns / 1000
        assert us > 0
        fields = ("aic_mad", "aic_scalar", "aic_mte1", "aic_mte2", "aic_fixpipe", "aiv_vec", "aiv_mte2", "aiv_mte3")
        rates = " ".join(f"{k}={getattr(p, k):.1%}" for k in fields if hasattr(p, k))
        print(f"[diag] {name} {label} {us:.3f} us {rates}", flush=True)
        return us

    # The two switches isolate packing from the GEMM schedule. Both variants
    # accept the same live FP32 scales on every timed call.
    with patch.object(config, "use_grouped_fp8_schedule", lambda d: False):
        with patch.object(api, "use_grouped_fp8_schedule", lambda d: False):
            a1 = measure("original-1", candidate)
            a2 = measure("original-2", candidate)
            print(f"[noise] {name} A/A delta={abs(a1 - a2) / min(a1, a2):.2%}")
        measure("joint-pack-only", candidate)
    with patch.object(api, "use_grouped_fp8_schedule", lambda d: False):
        measure("gemm-only-change", candidate)
    if name == "fp8-m1024-g1":
        # Hold the packer and direct store fixed to separate the wave-tail effect.
        def wide(desc, original):
            return replace(config.execution_config(desc, original), adaptive_n=False)
        with patch.object(api, "execution_config", wide):
            measure("combined-wide", candidate)
    measure("combined", candidate)
    measure("ops", native)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("diagnose", "freeze", "verify"))
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--if-needed", action="store_true", help="Reuse a frozen baseline covering the same cases")
    args = parser.parse_args()
    if Path.cwd().resolve() != ROOT:
        parser.error(f"run from {ROOT}")
    spec = json.loads((HERE / "spec.json").read_text())
    if args.if_needed:
        if args.mode != "freeze":
            parser.error("--if-needed requires freeze")
        baseline = HERE / "baseline.json"
        if baseline.exists():
            from tilelang_harness.bench import verify_frozen_files
            previous = json.loads(baseline.read_text())
            if previous["timings_ms"].keys() == spec["cases"].keys() and not verify_frozen_files(previous):
                return
            print("[harness] Benchmark changed. Measuring a new native baseline for all cases.")
    from tilelang_harness.bench import freeze_baseline, resolve_runtime, run_suite
    runtime = resolve_runtime("ascend")
    env = runtime.check_environment()
    if not env["ok"]:
        raise RuntimeError(env["reason"])
    import torch
    import torch_npu
    import tilelang
    from deepgemm import m_grouped_fp8_gemm_nt_contiguous as candidate
    from test_mgroupgemm_baseline import _probe

    device = torch.device(args.device)
    torch.npu.set_device(device)
    cores = torch.npu.get_device_properties(device.index).cube_core_num
    print(f"[env] {torch.npu.get_device_name(device.index)} cores={cores} torch={torch.__version__} "
          f"torch_npu={getattr(torch_npu, '__version__', 'unknown')} tilelang={tilelang.__version__} origin={tilelang.__file__}")
    if cores != 28:
        raise RuntimeError("This comparison requires the 28-Cube-core configuration.")
    native = _probe()
    if native is None:
        raise RuntimeError("Missing native grouped_matmul baseline")
    cases = {name: make_case(name, rule, device, native) for name, rule in spec["cases"].items()}
    if args.mode == "diagnose":
        for name, case in cases.items():
            diagnose(name, case, candidate, native)
        return
    options = dict(project=PROJECT, target="ascend", runtime=runtime, baseline=native, cases=cases)
    if args.mode == "freeze":
        files = [HERE / "bench.py", OPERATOR / "test_mgroupgemm.py", OPERATOR / "test_mgroupgemm_baseline.py",
                 OPERATOR / "deepgemm/kernels/common.py"]
        files.extend((HERE / "runtime").rglob("*.py"))
        result = freeze_baseline(**options, frozen_files=files)
    else:
        sources = [p for p in (OPERATOR / "deepgemm").rglob("*.py") if p.name != "common.py"]
        result = run_suite(**options, candidate=candidate, candidate_files=sources + [OPERATOR / "deepgemm/_heuristics.pyx"])
        for name, row in result["cases"].items():
            print(f"[harness] {name} ops/tilelang={1 / row['ratio']:.5f}x accuracy={row['accuracy']} "
                  f"speed_target_met={row['constraints_met']}")
    print(json.dumps(result, indent=2))
    if args.mode == "verify" and (not result["official_comparison"] or result["missing_cases"]
                                  or not all(row["constraints_met"] for row in result["cases"].values())):
        raise SystemExit("Incomplete comparison or speed target missed")
    if args.mode == "verify":
        print(f"[harness] PASS: all {len(cases)} FP8 cases beat ops-transformer")


if __name__ == "__main__":
    main()
