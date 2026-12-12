"""FP16 row-max exploration on an Ascend 950PR with 28 Cube cores.

Run from the repo root with python .workspace/bf16-rowmax-128/probe_fp16.py --r12
Use --r11 for Round 11 or omit both switches for the Round 10 geometry sweep.
The committed FP16 example supplies the kernel, independent checks and L2-flushed
worker. The older probe supplies msprof invocation and CSV handling only.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import logging
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from statistics import median

import probe_mfu as probe

SCRIPT = Path(__file__).resolve()
HERE = SCRIPT.parent
DEFAULT_OUT = HERE / "runs" / "mfu80-r10"
# (MMAD N, MMAD K, L0B buffers). Compare E28 and E29 to E27 to isolate geometry.
CASES = {"control": (128, 64, 4), "E27": (128, 64, 2), "E28": (128, 128, 2), "E29": (256, 64, 2)}
R11 = {
    "control": "unchanged dedicated FP16 kernel",
    "E30": "specialize 160/144-row loops, one wait per result, AIV1 first",
    "E31": "issue first N128 FIXP before second N128 MMAD on both strip sizes",
    "E32": "two N128 transfers per reduction, AIV1 first on 160-row strips",
    "E33": "three rotating FP16 UB buffers",
}
R12 = {
    "E30": "baseline, two explicit N128 L0C slots, unit flags 2/3",
    "E34": "two explicit N128 L0C slots, unit_flag_ctrl=0, events per row group",
    "E35": "two compiler-rotated N128 L0C slots, unit_flag_ctrl=0, events per slot",
}
GM_BYTES = 2 * (4096 * 128 * 2 + 4096)


def throughput(us):
    """Same nominal peaks as the dedicated example, with FP16 GM traffic."""
    gbps = GM_BYTES / (us * 1000)
    return (
        f"{us:.4f} us  MFU {probe.IDEAL_US / us:.2%}  {probe.FLOPS / (us * 1e6):.2f} TFLOPS  "
        f"BWU {gbps / probe.PEAK_GBPS:.2%}  {gbps:.2f} GB/s"
    )


def worker(name, mode, directory, *, r11=False, r12=False):
    sys.path.insert(0, str(HERE.parents[1]))
    import torch
    from examples.ascend import example_bf16_gemm_rowmax_4096x4096x128 as example

    device = torch.device("npu", torch.npu.current_device())
    if torch.npu.get_device_properties(device.index).cube_core_num != 28:
        raise RuntimeError("Requires the 28-Cube Ascend 950PR")
    if name in CASES:
        n, k, slots = CASES[name]
        kernel = example.build_rowmax(mad_n=n, mad_k=k, l0b_slots=slots, debug=mode == "trace")
    else:
        import rowmax_r11

        kernel = rowmax_r11.build(name, debug=mode == "trace")
    if mode in ("check", "trace"):
        source = "kernel.asc" if mode == "check" else "tl_kernel.asc"
        (directory / source).write_text(kernel.get_kernel_source())
    if name not in CASES:
        rowmax_r11.check_order(name, kernel.get_kernel_source())
    if mode == "check":
        example.verify_fp16_rowmax(kernel, device)
        if r11 or r12:
            from rowmax_r11 import check_slot_winners

            check_slot_winners(kernel, device)
        return
    # probe.profile skips three matching launches and captures exactly one.
    example._run_worker(kernel, device, argparse.Namespace(warmup=3, repeat=1, no_flush_l2=False))


def record(directory, name, writer, log):
    (op,) = probe.read_csv(directory, "OpBasicInfo.csv")
    if (op["Block Dim"], op["Mix Block Dim"]) != ("28", "56") or "kernel" not in op["Op Name"]:
        raise ValueError(f"Unexpected launch {op}")
    us = float(op["Task Duration(us)"])
    if not 0 < us < float("inf"):
        raise ValueError(f"Invalid duration {us}")
    rows = probe.read_csv(directory, "PipeUtilization.csv")
    cores = {(int(r["block_id"]), r["sub_block_id"]): r for r in rows}
    expected = {(i, unit) for i in range(28) for unit in ("cube0", "vector0", "vector1")}
    if set(cores) != expected or len(rows) != len(expected):
        raise ValueError("Incomplete or duplicate core records, expected 28 Cube and 56 Vector cores")
    log(f"{name} {directory.name}  {throughput(us)}  current/rated MHz {op['Current Freq']}/{op['Rated Freq']}")
    last = max((float(row["aiv_time(us)"]), block, unit) for (block, unit), row in cores.items() if unit != "cube0")
    log(f"  longest AIV {last[0]:.4f} us on block {last[1]} {last[2]}")
    for height, blocks in ((160, range(4)), (144, range(4, 28))):
        stats = []
        for field in probe.CORE_FIELDS:
            units = ("cube0",) if field.startswith("aic") else ("vector0", "vector1")
            times = [float(cores[i, unit][field + "_time(us)"]) for i in blocks for unit in units]
            stats.append(f"{field}={median(times):.3f}/{max(times):.3f}")
        log(f"  {height} rows median/max us  " + "  ".join(stats))
    for (block, unit), row in sorted(cores.items()):
        writer.writerow([name, directory.name, us, block, block, unit, *(row[f + "_time(us)"] for f in probe.CORE_FIELDS)])
    return us


def trace(folder, name, env, log):
    """Keep debug captures out of clean medians. Check for missing instructions."""
    dest, profiler_log = probe.profile(folder, env, "diagnostic", "InstrTimeline", [str(SCRIPT), "--trace", name, "--out", str(folder)])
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
    n, k, _ = CASES.get(name, CASES["control"])
    transfers = 2 * (4096 // n)
    expected = (transfers * (128 // k), transfers)
    seen = {pid for pid, _ in counts if pid.endswith(".cubecore")}
    log(f"{name} diagnostic only, expected MMAD/FIXP per sampled Cube {expected}")
    for pid in sorted(seen):
        actual = (counts[pid, "MMAD"], counts[pid, "FIX_L0C_TO_UB"])
        log(f"  {pid} {actual}" + (" INCOMPLETE" if actual != expected else ""))
    if not seen:
        log("  No Cube events. Use the clean per-core counters.")
    if probe.PARSER.is_file():
        with (folder / "parser.log").open("w") as stream:
            subprocess.run([
                sys.executable, str(probe.PARSER), "--trace", str(archive), "--asc", str(folder / "tl_kernel.asc"),
                "--log", str(profiler_log), "--output-json", str(folder / "waits.json"), "--output-md", str(folder / "waits.md"),
            ], check=True, stdout=stream, stderr=subprocess.STDOUT)
        for warning in json.loads((folder / "waits.json").read_text()).get("warnings", []):
            log(f"  {warning}")
    else:
        log("  Parser unavailable. Keep trace.json.gz and tl_kernel.asc for offline analysis.")


def compare(out, repeats, diagnostics, summary, stream, *, r11=False, r12=False):
    def log(line):
        print(line, flush=True)
        print(line, file=summary, flush=True)

    def failure(name, step, exc):
        log(f"{name} FAILED {step}: {exc}")
        probe.include_error(summary, out / name / f"{step}.log")
        summary.flush()

    env = dict(os.environ, DEEPGEMM_VERIFY="1")
    writer = csv.writer(stream)
    writer.writerow(["variant", "round", "task_us", "block", "strip", "sub_block", *(f + "_us" for f in probe.CORE_FIELDS)])
    log(f"FP16 row-max, 28 Cube cores at nominal 1650 MHz, 1600 GB/s, {GM_BYTES} GM bytes, 80% target {probe.TARGET_US:.4f} us")
    cases = R12 if r12 else R11 if r11 else CASES
    baseline = "E30" if r12 else "control"
    if r12:
        log("Round 12 compares Cube/FIXP synchronization. All use 160 KiB of L0C, N128 K64, four L0B and two UB slots.")
    elif r11:
        log("Round 11 tests FIXP issue order, UB reuse and vector reduction. All use N128 K64 L0B x4.")
    else:
        log("Hypothesis: fewer B loads and MMADs (E28), or fewer MMADs and FIXP transfers (E29). E27 isolates L0B depth.")
    log("Warmup 3, 256 MiB flush, one matched task per sample. AA and debug runs excluded from ranking.")
    times = {}
    for name in cases:
        folder = out / name
        folder.mkdir()
        n, k, slots = CASES.get(name, CASES["control"])
        log(f"{name} {cases[name]}" if r11 or r12 else f"{name} N{n} K{k} L0B x{slots}")
        command = [sys.executable, str(SCRIPT), "--check", name, "--out", str(folder)]
        if r11 or r12:
            command.append("--r12" if r12 else "--r11")
        try:
            with (folder / "correctness.log").open("w") as f:
                subprocess.run(command, env=env, check=True, stdout=f, stderr=subprocess.STDOUT)
        except (subprocess.CalledProcessError, OSError) as exc:
            failure(name, "correctness", exc)
            continue
        extra = " and four alternating slot-winner checks" if r11 or r12 else ""
        log(f"{name} passed integer, Gaussian and exact negative FP16 rounding checks{extra}")
        times[name] = []

    def measure(name, label):
        folder = out / name
        try:
            dest, _ = probe.profile(folder, env, label, "Default", [str(SCRIPT), "--time", name])
            duration = record(dest, name, writer, log)
            stream.flush()
            return duration
        except (subprocess.CalledProcessError, OSError, KeyError, ValueError) as exc:
            failure(name, label, exc)
            del times[name]
            return None

    if baseline in times:
        a = measure(baseline, "aa-0")
        if a is not None:
            b = measure(baseline, "aa-1")
            if b is not None:
                log(f"{baseline} A/A spread {abs(a - b):.4f} us ({abs(a - b) / median([a, b]):.2%})")
    for i in range(repeats):
        order = list(times)
        if i % 2:
            order.reverse()
        for name in order:
            duration = measure(name, f"clean-{i}")
            if duration is not None:
                times[name].append(duration)

    for name, values in times.items():
        log(f"{name} median {throughput(median(values))}  {values}")
        for ref in (baseline, "E34" if r12 else "E27"):
            if ref not in times or name == ref or name == baseline:
                continue
            saved = [a - b for a, b in zip(times[ref], values)]
            log(f"  vs {ref}  {sum(x > 0 for x in saved)}/{repeats} wins, median paired saving {median(saved):+.4f} us")
    if diagnostics and times:
        # Capture the best challenger even if the control wins again.
        candidates = [name for name in times if not (r11 or r12) or name != baseline]
        fastest = min(candidates or times, key=lambda name: median(times[name]))
        for name in dict.fromkeys([baseline, fastest]):
            if name in times:
                try:
                    trace(out / name, name, env, log)
                except (subprocess.CalledProcessError, OSError, KeyError, ValueError, EOFError) as exc:
                    failure(name, "diagnostic", exc)
                    probe.include_error(summary, out / name / "parser.log")
                    log("Clean timings retained. Use per_core.csv for attribution.")
    if len(times) != len(cases):
        raise RuntimeError(f"Incomplete comparison. See {out / 'summary.txt'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    rounds = parser.add_mutually_exclusive_group()
    rounds.add_argument("--r11", action="store_true", help="Compare FP16 handoff schedules E30-E33 against the control")
    rounds.add_argument("--r12", action="store_true", help="Test two L0C slots and unit_flag_ctrl=0 against E30")
    parser.add_argument("--out", type=Path, help="Empty output directory")
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--no-trace", action="store_true", help="Only collect clean timings and per-core counters")
    modes = parser.add_mutually_exclusive_group()
    for mode in ("check", "time", "trace"):
        modes.add_argument("--" + mode, choices=tuple(dict.fromkeys((*CASES, *R11, *R12))), help=argparse.SUPPRESS)
    args = parser.parse_args()
    default = HERE / "runs" / ("mfu80-r12" if args.r12 else "mfu80-r11") if args.r11 or args.r12 else DEFAULT_OUT
    out = (args.out or default).resolve()
    for mode in ("check", "time", "trace"):
        if name := getattr(args, mode):
            return worker(name, mode, out, r11=args.r11, r12=args.r12)
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if shutil.which("msprof") is None:
        parser.error("msprof is missing from PATH. Run on the Ascend host with CANN loaded.")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error(f"Preserving existing results in {out}. Select a new directory with --out.")
    logging.basicConfig(level=logging.INFO)
    print(f"Saving results in {out}", flush=True)
    with (out / "summary.txt").open("x", buffering=1) as summary, (out / "per_core.csv").open("x", newline="") as stream:
        compare(out, args.repeats, not args.no_trace, summary, stream, r11=args.r11, r12=args.r12)


if __name__ == "__main__":
    main()
