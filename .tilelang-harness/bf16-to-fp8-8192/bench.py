"""Frozen harness exam for unscaled BF16 -> E4M3FN on Ascend 950PR."""

import argparse
import json
from math import prod
from pathlib import Path
from statistics import median

import torch
from tilelang_harness.bench import Case, freeze_baseline, resolve_runtime, run_suite

PROJECT = "bf16-to-fp8-8192"
ROOT = Path(".tilelang-harness") / PROJECT
SOURCE = Path("examples/ascend/example_bf16_to_fp8_8192.py")


def make_input(shape):
    # Position-dependent values catch swapped tiles, lanes and AIVs. Include all
    # BF16 encodings, including signed zeros, infinities, NaNs and halfway cases.
    x = torch.randn(shape, generator=torch.Generator().manual_seed(950), dtype=torch.bfloat16)
    x.view(torch.int16).flatten()[:65536] = torch.arange(-32768, 32768, dtype=torch.int32).short()
    return x


def reference(x):
    return x.float().clamp_(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)


def compare(actual, expected):
    # E4M3FN has two NaN encodings. Ignore only the NaN sign bit.
    mismatch = (actual != expected) & ~(((actual & 127) == 127) & ((expected & 127) == 127))
    errors = mismatch.sum().item()
    if errors:
        index = mismatch.flatten().to(torch.uint8).argmax().item()
        raise AssertionError(
            f"{errors} FP8 mismatches, first at flat index {index}: "
            f"got 0x{actual.flatten()[index].item():02x}, expected 0x{expected.flatten()[index].item():02x}"
        )
    return {"ok": True, "elements": expected.numel(), "mismatches": errors}


def make_case(shape, device):
    host = make_input(shape)
    expected = reference(host)
    a = host.to(device)
    b = torch.empty(shape, dtype=torch.float8_e4m3fn, device=device)

    def check(fn):
        # Every unwritten byte must fail, even when the expected value is NaN.
        b.view(torch.uint8).copy_(expected ^ 1)
        fn(a, b)
        return compare(b.view(torch.uint8).cpu(), expected)

    def prepare(fn):
        return lambda: fn(a, b)

    return Case(check, prepare)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", choices=[PROJECT], default=PROJECT)
    parser.add_argument("--target", choices=["ascend"], default="ascend")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--case", choices=["matrix"])
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--aa", action="store_true", help="measure paired baseline noise, never promote")
    parser.add_argument("--pairs", type=int)
    args = parser.parse_args()
    if args.freeze and (args.aa or args.profile or args.pairs is not None):
        parser.error("freeze requires the full clean protocol")
    spec = json.loads((ROOT / "spec.json").read_text())
    if args.device != spec["device"]:
        parser.error("device must match spec.json, use ASCEND_RT_VISIBLE_DEVICES to select a physical NPU")
    runtime = resolve_runtime(args.target)
    env = runtime.check_environment()
    if not env["ok"]:
        raise RuntimeError(env["reason"])
    torch.npu.set_device(args.device)

    import tilelang
    from baseline import serial_cast

    shape = spec["cases"]["matrix"]["shape"]
    baseline = tilelang.compile(serial_cast, target="ascend")
    options = dict(project=args.project, target=args.target, runtime=runtime, baseline=baseline,
                   cases={"matrix": make_case(shape, args.device)})
    if args.freeze:
        result = freeze_baseline(**options, frozen_files=[ROOT / "bench.py", ROOT / "baseline.py"])
    else:
        from candidate import build_candidate

        candidate = build_candidate(aa=args.aa)
        # A/A is a diagnostic. Its arm is the already frozen baseline.
        files = [ROOT / "candidate.py"] if args.aa else [ROOT / "candidate.py", SOURCE]
        result = run_suite(**options, candidate=candidate, candidate_files=files, profile=args.profile,
                           pairs=args.pairs, defer_promotion=args.aa or args.profile)
        row = result["cases"]["matrix"]
        ms = median(row["candidate_ms"])
        gbps = 3 * prod(shape) / (ms * 1e6)
        print(f"{'A/A' if args.aa else 'Candidate'} {ms * 1000:.3f} us, {gbps:.2f} GB/s, "
              f"{100 * gbps / spec['bandwidth_gbps']:.2f}% BWU, baseline {median(row['baseline_ms']) * 1000:.3f} us")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
