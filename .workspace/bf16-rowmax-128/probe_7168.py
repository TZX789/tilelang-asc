"""Compare balanced 7168 x 5120 x 128 BF16 GEMM + FP16 row-max schedules.

Run from the repo root with python .workspace/bf16-rowmax-128/probe_7168.py
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from statistics import median

import probe_mfu as probe

SCRIPT = Path(__file__).resolve()
sys.path.insert(0, str(probe.ROOT))
from examples.ascend import test_bf16_gemm_rowmax_7168x5120x128 as bench

BASELINE = "E48"
CASES = {
    BASELINE: {},
    "E49": {"unit_flag": False},
    "E50": {"ub_slots": 3},
    "E51": {"ub_slots": 3, "unit_flag": False},
    "E52": {"ub_slots": 4},
    "E53": {"ub_slots": 4, "unit_flag": False},
    "E54": {"mad_k": 64},
    "E55": {"mad_k": 64, "unit_flag": False},
    "E56": {"prefetch_b": True},
    "E57": {"wrap_once": True},
    "E58": {"alternate": True},
}
DEFAULT_OUT = bench.DEFAULT_OUT.with_name(bench.DEFAULT_OUT.name + "-r2")
# Compare against E48 and also against the schedule that isolates a single change.
PAIRS = {"E51": ("E49", "E50"), "E53": ("E49", "E52"), "E55": ("E49", "E54")}


def audit(name, source):
    """Check the physical schedule on the device compiler before launching."""
    case = CASES[name]
    k = case.get("mad_k", bench.K)
    flag = 3 if case.get("unit_flag", True) else 0
    slots = case.get("ub_slots", 2)
    rotation = {2: "& 1", 3: "% 3", 4: "& 3"}[slots]
    if not flag:
        for pipes in ("PIPE_FIX, PIPE_M", "PIPE_M, PIPE_FIX"):
            for action in ("wait", "notify"):
                if f"asc_sync_{action}({pipes}," not in source:
                    raise ValueError(f"{name} missing {action} for {pipes}")

    orders = {"asc_mmad(": [], "asc_copy_l0c2ub(": []}
    for line in source.splitlines():
        if "asc_copy_gm2l1" in line and "gm_b[" in line and case.get("wrap_once"):
            if "% 20" in line or " / " in line:
                raise ValueError(f"{name} still divides in the B address calculation")
        op = next((key for key in orders if key in line), None)
        if op is None:
            continue
        addr = re.search(r"\*\)l0c(?: \+ (\d+))?\)", line)
        if not addr:
            raise ValueError(f"Unexpected accumulator address in {line}")
        tile, remainder = divmod(int(addr[1] or 0), bench.MAD_M * bench.MAD_N)
        if remainder:
            raise ValueError(f"Unaligned L0C tile in {line}")
        orders[op].append(tile)
        if op == "asc_mmad(":
            mode = r".*== 1\) \? 3 : 2\)" if flag and k == 64 else str(flag)
            if not re.search(rf", 128, {k}, 128, {mode},", line):
                raise ValueError(f"Unexpected MMAD shape or flag in {line}")
        else:
            if f", 128, 128, 128, 128, {tile % 2}," not in line or "asc_quant_mode>(1)" not in line:
                raise ValueError(f"Unexpected FP16 transfer in {line}")
            if f"asc_unit_flag_mode>({flag})" not in line or rotation not in line.replace("(int64_t)", ""):
                raise ValueError(f"Unexpected FIXP flag or UB rotation in {line}")
    expected = [1, 0, 2, 3] if case.get("alternate") else [1, 0, 3, 2]
    if any(order != expected for order in orders.values()):
        raise ValueError(f"{name} expected MMAD and FIXP order {expected}, got {orders}")
    if case.get("prefetch_b") and source.partition("asc_mmad(")[0].count("asc_copy_l12l0b(") != 2:
        raise ValueError("Both B halves must be loaded before the first MMAD")


def check_k_halves(kernel, device):
    """An early K64 drain returns 128 instead of the exact, small final winner."""
    import torch

    rows = torch.arange(bench.M)
    lanes = torch.arange(64)
    a = torch.zeros((bench.M, bench.K), dtype=torch.bfloat16)
    a[rows, rows % 64] = 1
    a[rows, 64 + rows % 64] = 1
    a = a.to(device)
    d = torch.empty((bench.M, 1), dtype=torch.float16, device=device)
    for phase in (3, 1):
        b = torch.full((bench.N, bench.K), 128, dtype=torch.bfloat16)
        b[:, 64:] = -128
        col = ((lanes + phase) % (bench.N // bench.MAD_N)) * bench.MAD_N + lanes
        b[col, 64 + lanes] = (-128 + phase + lanes % 16).bfloat16()
        d.fill_(float("inf"))
        kernel(a, b.to(device), d)
        torch.testing.assert_close(d.cpu().flatten(), (phase + rows % 16).half(), rtol=0, atol=0)


def worker(name, mode, folder):
    import torch

    device = torch.device("npu", torch.npu.current_device())
    if torch.npu.get_device_properties(device.index).cube_core_num != bench.BLOCKS:
        raise RuntimeError("The balanced schedule requires 28 Cube cores")
    kernel = bench.build_rowmax(debug=mode == "trace", **CASES[name])
    source = kernel.get_kernel_source()
    if mode != "time":
        (folder / ("tl_kernel.asc" if mode == "trace" else "kernel.asc")).write_text(source)
    audit(name, source)
    if mode == "check":
        bench.verify(kernel, device)
        check_k_halves(kernel, device)
    else:
        # probe.profile skips three matching warmups and records one task.
        bench.run_worker(kernel, device, warmup=3)


def read_sample(directory, name, writer):
    (op,) = bench.read_csv(directory, "OpBasicInfo.csv")
    if (op["Block Dim"], op["Mix Block Dim"]) != ("28", "56") or "kernel" not in op["Op Name"]:
        raise ValueError(f"Unexpected device task {op}")
    us = float(op["Task Duration(us)"])
    result = bench.report(us)
    rows = bench.read_csv(directory, "PipeUtilization.csv")
    cores = {(int(row["block_id"]), row["sub_block_id"]): row for row in rows}
    expected = {(i, unit) for i in range(bench.BLOCKS) for unit in ("cube0", "vector0", "vector1")}
    if set(cores) != expected or len(rows) != len(expected):
        raise ValueError("Missing or duplicate per-core results")

    slow = max((float(cores[i, "cube0"]["aic_time(us)"]), i) for i in range(bench.BLOCKS))
    scalar = float(cores[slow[1], "cube0"]["aic_scalar_time(us)"])
    skew = median(
        float(cores[i, "vector0"]["aiv_time(us)"]) - float(cores[i, "vector1"]["aiv_time(us)"])
        for i in range(bench.BLOCKS)
    )
    for row in rows:
        writer.writerow({"variant": name, "round": directory.name, "task_us": us, **row})
    clocks = f"{op.get('Current Freq')}/{op.get('Rated Freq')}"
    return us, (
        f"{name} {directory.name} | {result} | MHz {clocks}\n"
        f"  Longest AIC {slow[1]} {slow[0]:.4f} us, scalar {scalar:.4f} us, "
        f"median AIV0 - AIV1 {skew:+.4f} us"
    )


def trace(name, folder, log):
    """Retain the exact debug source and flag instruction loss in sampled Cube timelines."""
    worker_args = [str(SCRIPT), "--trace", name, "--out", str(folder)]
    dest, profiler_log = probe.profile(folder, os.environ, "diagnostic", "InstrTimeline", worker_args)
    (raw,) = [*dest.rglob("trace.json"), *dest.rglob("trace.json.gz")]
    archive = folder / "trace.json.gz"
    if raw.suffix == ".gz":
        shutil.copyfile(raw, archive)
    else:
        with raw.open("rb") as src, gzip.open(archive, "wb") as dst:
            shutil.copyfileobj(src, dst)
    with gzip.open(archive, "rt") as f:
        data = json.load(f)
    events = data.get("traceEvents", []) if isinstance(data, dict) else data
    counts = Counter((str(e.get("pid")), e.get("name")) for e in events if e.get("ph") == "X")
    transfers = bench.N_TILES * 4
    expected = (transfers * (bench.K // CASES[name].get("mad_k", bench.K)), transfers)
    log(f"{name} diagnostic only. Expected MMAD/FIXP counts per sampled Cube {expected}")
    sampled = sorted({pid for pid, _ in counts if pid.endswith(".cubecore")})
    if not sampled:
        log("  No sampled Cube events. Use the clean counters.")
    for pid in sampled:
        seen = (counts[pid, "MMAD"], counts[pid, "FIX_L0C_TO_UB"])
        log(f"  {pid} {seen}" + (" INCOMPLETE" if seen != expected else ""))
    if not probe.PARSER.is_file():
        log("  Timeline parser unavailable. Keep trace.json.gz and tl_kernel.asc for offline processing.")
        return
    with (folder / "parser.log").open("w") as stream:
        subprocess.run([
            sys.executable, str(probe.PARSER), "--trace", str(archive), "--asc", str(folder / "tl_kernel.asc"),
            "--log", str(profiler_log), "--output-json", str(folder / "waits.json"), "--output-md", str(folder / "waits.md"),
        ], check=True, stdout=stream, stderr=subprocess.STDOUT)
    for warning in json.loads((folder / "waits.json").read_text()).get("warnings", []):
        log(f"  {warning}")


def compare(args, summary, stream):
    def log(message):
        print(message, flush=True)
        print(message, file=summary, flush=True)

    def failure(name, step, exc):
        log(f"{name} FAILED {step} | {exc}")
        probe.include_error(summary, args.out / name / f"{step}.log")
        summary.flush()

    cases = list(dict.fromkeys([BASELINE, *args.cases]))
    log("BF16 GEMM + FP16 row-max 7168x5120x128 | BLOCK 256x256x128 | 28 Cube, 56 Vector | two L0C slots")
    log(
        f"Nominal {bench.PEAK_TFLOPS:.4f} TFLOPS, {bench.PEAK_GBPS:g} GB/s | "
        f"{bench.TARGET_MFU:.0%} MFU at {bench.TARGET_US:.4f} us"
    )
    log("E48 defaults to K128, two L0B, two UB, flag 3. K64 uses four L0B and flags 2/3 when enabled.")
    log("E56 loads both B halves first. E57 wraps B indices with a shift. E58 alternates MMAD and FIXP order.")
    times = {}
    for name in cases:
        folder = args.out / name
        folder.mkdir()
        log(f"{name} {CASES[name] or 'baseline'}")
        try:
            with (folder / "correctness.log").open("w") as output:
                subprocess.run(
                    [sys.executable, str(SCRIPT), "--check", name, "--out", str(folder)],
                    stdout=output, stderr=subprocess.STDOUT, check=True,
                )
        except (subprocess.CalledProcessError, OSError) as exc:
            failure(name, "correctness", exc)
            continue
        log(f"{name} passed source, integer, Gaussian, FP16 boundary and K cancellation checks")
        times[name] = []

    if BASELINE not in times:
        raise RuntimeError("E48 failed verification. See summary.txt for the device log.")
    fields = ["aic", "aic_cube", "aic_scalar", "aic_mte1", "aic_mte2", "aic_fixpipe", "aiv", "aiv_vec", "aiv_mte3"]
    writer = csv.DictWriter(
        stream, fieldnames=["variant", "round", "task_us", "block_id", "sub_block_id", *(f + "_time(us)" for f in fields)],
        extrasaction="ignore",
    )
    writer.writeheader()

    def measure(name, label):
        try:
            folder = args.out / name
            dest, _ = probe.profile(folder, os.environ, label, "Default", [str(SCRIPT), "--time", name])
            us, result = read_sample(dest, name, writer)
            log(result)
            stream.flush()
            return us
        except (subprocess.CalledProcessError, OSError, RuntimeError, KeyError, ValueError) as exc:
            failure(name, label, exc)
            if name == BASELINE:
                raise RuntimeError("Baseline timing failed. See summary.txt.") from exc
            del times[name]
            return None

    if not args.check_only:
        log(f"{args.repeat} clean rounds, three warmups, 256 MiB L2 flush. A/A and debug runs excluded.")
        a, b = measure(BASELINE, "aa-0"), measure(BASELINE, "aa-1")
        log(f"E48 A/A spread {abs(a - b):.4f} us ({abs(a - b) / median([a, b]):.2%})")
        for i in range(args.repeat):
            order = list(times)
            if i % 2:
                order.reverse()
            for name in order:
                duration = measure(name, f"clean-{i}")
                if duration is not None:
                    times[name].append(duration)

        ranking = sorted(times, key=lambda name: median(times[name]))
        for name in ranking:
            duration = median(times[name])
            log(f"{name} median | {bench.report(duration)} | {bench.target_report(duration)}")
            for ref in (BASELINE, *PAIRS.get(name, ())):
                if ref in times and ref != name:
                    saved = [a - b for a, b in zip(times[ref], times[name])]
                    log(f"  vs {ref} | {sum(s > 0 for s in saved)}/{len(saved)} wins | paired saving {median(saved):+.4f} us")
        log(f"Fastest clean median {ranking[0]} | {bench.report(median(times[ranking[0]]))}")
        if not args.no_trace:
            best = next((name for name in ranking if name != BASELINE), BASELINE)
            for name in dict.fromkeys([BASELINE, best, "E57"]):
                if name in times:
                    try:
                        trace(name, args.out / name, log)
                    except (subprocess.CalledProcessError, OSError, RuntimeError, ValueError, KeyError, EOFError) as exc:
                        failure(name, "diagnostic", exc)
                        probe.include_error(summary, args.out / name / "parser.log")
                        log("Clean timings retained. Diagnostic captures are excluded from ranking.")
    missing = [name for name in cases if name not in times]
    if missing:
        raise RuntimeError(f"Incomplete comparison for {missing}. See {args.out / 'summary.txt'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", nargs="+", choices=tuple(CASES), default=list(CASES), help="Always includes E48")
    parser.add_argument("--repeat", type=int, default=4, help="Clean rounds in alternating order (default 4)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="New or empty results directory")
    parser.add_argument("--no-trace", action="store_true", help="Collect only clean timings and counters")
    parser.add_argument("--check-only", action="store_true", help="Run device correctness checks without msprof")
    modes = parser.add_mutually_exclusive_group()
    for mode in ("check", "time", "trace"):
        modes.add_argument("--" + mode, choices=tuple(CASES), help=argparse.SUPPRESS)
    args = parser.parse_args()
    for mode in ("check", "time", "trace"):
        if name := getattr(args, mode):
            return worker(name, mode, args.out)
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if not args.check_only and shutil.which("msprof") is None:
        parser.error("msprof not found. Use --check-only to run device verification alone.")
    bench.test_shape_and_metrics()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error(f"Preserving existing results in {args.out}. Choose an empty --out directory.")
    print(f"Saving results in {args.out}", flush=True)
    with (args.out / "summary.txt").open("x") as summary, (args.out / "per_core.csv").open("x", newline="") as stream:
        compare(args, summary, stream)


if __name__ == "__main__":
    main()
