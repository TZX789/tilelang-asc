"""FP16 row-max exploration on an Ascend 950PR with 28 Cube cores.

Run from the repo root with python .workspace/bf16-rowmax-128/probe_fp16.py --r13
Use --r11 or --r12 for earlier rounds. Omit the round for the Round 10 geometry sweep.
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
sys.path.insert(0, str(HERE.parents[1]))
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
R13 = {
    "E30": R12["E30"],
    "E35": R12["E35"],
    "E36": "three rotating N128 L0C slots (240 KiB), K64, unit_flag_ctrl=0",
    "E37": "single N128 L0C slot (80 KiB), K64, partial flag 2, final MMAD and FIXP flag 3",
    "E38": "single N128 L0C slot (80 KiB), K128, two L0B slots, flag 3 on all MMADs and FIXP",
    "E39": "single N256 L0C slot (160 KiB), K64, two L0B slots, partial flag 2, final MMAD and FIXP flag 3",
    "E40": "single N256 L0C slot (160 KiB), K128, one L0B slot, flag 3 on all MMADs and FIXP",
    "E41": "single N384 L0C slot (240 KiB), K64, one L0B slot, flags 2 then 3, ten full tiles and one N256 tail",
}
ROUNDS = {10: CASES, 11: R11, 12: R12, 13: R13}
GM_BYTES = 2 * (4096 * 128 * 2 + 4096)


def throughput(us):
    """Same nominal peaks as the dedicated example, with FP16 GM traffic."""
    gbps = GM_BYTES / (us * 1000)
    return (
        f"{us:.4f} us  MFU {probe.IDEAL_US / us:.2%}  {probe.FLOPS / (us * 1e6):.2f} TFLOPS  "
        f"BWU {gbps / probe.PEAK_GBPS:.2%}  {gbps:.2f} GB/s"
    )


def worker(name, mode, directory, *, round_id=10):
    import torch
    from examples.ascend import example_bf16_gemm_rowmax_4096x4096x128 as example
    import rowmax_r11

    device = torch.device("npu", torch.npu.current_device())
    if torch.npu.get_device_properties(device.index).cube_core_num != 28:
        raise RuntimeError("Requires the 28-Cube Ascend 950PR")
    if name in CASES:
        n, k, slots = CASES[name]
        kernel = example.build_rowmax(mad_n=n, mad_k=k, l0b_slots=slots, debug=mode == "trace")
    else:
        kernel = rowmax_r11.build(name, debug=mode == "trace")
    if mode in ("check", "trace"):
        source = "kernel.asc" if mode == "check" else "tl_kernel.asc"
        (directory / source).write_text(kernel.get_kernel_source())
    if name not in CASES:
        rowmax_r11.check_order(name, kernel.get_kernel_source())
    if mode == "check":
        example.verify_fp16_rowmax(kernel, device)
        if round_id > 10:
            rowmax_r11.check_slot_winners(kernel, device)
        if round_id == 13:
            rowmax_r11.check_slot_reuse(kernel, device)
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
    from rowmax_r11 import SINGLE_SLOT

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
    n, k = SINGLE_SLOT.get(name, CASES.get(name, CASES["control"])[:2])
    transfers = 2 * ((4096 + n - 1) // n)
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


def compare(out, repeats, diagnostics, summary, stream, *, round_id=10):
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
    cases = ROUNDS[round_id]
    baseline = next(iter(cases))
    if round_id == 13:
        log("Round 13 compares L0C depth. Compare E36 with E35 for zero flags and E37 with E30 for K64 unit flags.")
        log("Single-slot widths at K64 are E37/E39/E41, and at K128 are E38/E40. Wider tiles reduce L0B depth.")
        log("All cases retain two FP16 UB buffers. E41 reduces exactly 10 x 384 + 256 columns.")
    elif round_id == 12:
        log("Round 12 compares Cube/FIXP synchronization. All use 160 KiB of L0C, N128 K64, four L0B and two UB slots.")
    elif round_id == 11:
        log("Round 11 tests FIXP issue order, UB reuse and vector reduction. All use N128 K64 L0B x4.")
    else:
        log("Hypothesis: fewer B loads and MMADs (E28), or fewer MMADs and FIXP transfers (E29). E27 isolates L0B depth.")
    log("Warmup 3, 256 MiB flush, one matched task per sample. AA and debug runs excluded from ranking.")
    times = {}
    for name in cases:
        folder = out / name
        folder.mkdir()
        n, k, slots = CASES.get(name, CASES["control"])
        log(f"{name} {cases[name]}" if round_id > 10 else f"{name} N{n} K{k} L0B x{slots}")
        command = [sys.executable, str(SCRIPT), "--check", name, "--out", str(folder)]
        if round_id > 10:
            command.append(f"--r{round_id}")
        try:
            with (folder / "correctness.log").open("w") as f:
                subprocess.run(command, env=env, check=True, stdout=f, stderr=subprocess.STDOUT)
        except (subprocess.CalledProcessError, OSError) as exc:
            failure(name, "correctness", exc)
            continue
        extra = " and four alternating slot-winner checks" if round_id > 10 else ""
        if round_id == 13:
            extra += " plus three K cancellation and slot reuse checks at all 128-column boundaries"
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
        if round_id == 13:
            references = (baseline, *{
                "E36": ("E35",),
                "E38": ("E37",),
                "E39": ("E37",),
                "E40": ("E38", "E39"),
                "E41": ("E37", "E39"),
            }.get(name, ()))
        else:
            references = (baseline, "E34" if round_id == 12 else "E27")
        for ref in references:
            if ref not in times or name == ref or name == baseline:
                continue
            saved = [a - b for a, b in zip(times[ref], values)]
            log(f"  vs {ref}  {sum(x > 0 for x in saved)}/{repeats} wins, median paired saving {median(saved):+.4f} us")
    if diagnostics and times:
        if round_id == 13:
            targets = [name for name in cases if name != "E35"]
        else:
            candidates = [name for name in times if round_id == 10 or name != baseline]
            fastest = min(candidates or times, key=lambda name: median(times[name]))
            targets = [baseline, fastest]
        for name in dict.fromkeys(targets):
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
    parser.set_defaults(round_id=10)
    for number, description in (
        (11, "Compare FP16 handoff schedules E30-E33 against the control"),
        (12, "Test two L0C slots and unit_flag_ctrl=0 against E30"),
        (13, "Test three L0C slots with flag 0 and single-slot N128/N256/N384 with final flag 3"),
    ):
        rounds.add_argument(f"--r{number}", dest="round_id", action="store_const", const=number, help=description)
    parser.add_argument("--out", type=Path, help="Empty output directory")
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--no-trace", action="store_true", help="Only collect clean timings and per-core counters")
    modes = parser.add_mutually_exclusive_group()
    names = tuple(dict.fromkeys(name for cases in ROUNDS.values() for name in cases))
    for mode in ("check", "time", "trace"):
        modes.add_argument("--" + mode, choices=names, help=argparse.SUPPRESS)
    args = parser.parse_args()
    default = HERE / "runs" / f"mfu80-r{args.round_id}"
    out = (args.out or default).resolve()
    for mode in ("check", "time", "trace"):
        if name := getattr(args, mode):
            return worker(name, mode, out, round_id=args.round_id)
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
        compare(out, args.repeats, not args.no_trace, summary, stream, round_id=args.round_id)


if __name__ == "__main__":
    main()
