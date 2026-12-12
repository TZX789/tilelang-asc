"""Analyze the saved 148-row run or profile a 28-AIC 950PR.

Use --capture EMPTY_DIR --compare E8 E12 --instr for alternating K64/K128
runs and an E8 trace. With no names, --compare runs the original control and
E7-E11. The optional debug trace always profiles the first variant separately.
R5: --capture EMPTY_DIR --compare E8 E13 E16 E17B E17C E17D --repeats 4
E8 doubles as E17A. B/C consume only sampled columns and are diagnostic-only.
R6: --capture EMPTY_DIR --r6 --repeats 2 runs E8, E16, E18, E17D and
the E19 FIXP sweep. M computes every tile and R replays the first tile.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import csv
import logging
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXAMPLE = ROOT / "examples/ascend/example_bf16_gemm_4096x4096x128.py"
PARSER = ROOT / ".agents/skills/ascend950-device-profiling/scripts/parse_instr_timeline.py"
# Match the example's useful BF16 GEMM FLOPs and full-device denominator.
FLOPS = 2 * 4096 * 4096 * 128
GM_BYTES = 2 * 4096 * 128 * 2 + 4096 * 4  # BF16 A and B, FP32 row maxima
PEAK_GBPS = 1600
IDEAL_US = FLOPS / (28 * 8192 * 1650)
TARGET_US = IDEAL_US / 0.80


def throughput(duration_us):
    """Nominal, useful throughput. GM traffic excludes the on-chip score tiles."""
    if not 0 < duration_us < float("inf"):
        raise ValueError(f"Invalid task duration {duration_us}")
    tflops = FLOPS / (duration_us * 1e6)
    gbps = GM_BYTES / (duration_us * 1e3)
    return (
        f"MFU {100 * IDEAL_US / duration_us:.2f}%  {tflops:.2f} TFLOPS  "
        f"BWU {100 * gbps / PEAK_GBPS:.2f}%  {gbps:.2f} GB/s"
    )


def read_csv(directory, name):
    paths = list(directory.rglob(name))
    if len(paths) != 1:
        raise ValueError(f"Expected one {name} in {directory}, found {len(paths)}")
    with paths[0].open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def summarize(directory, *, variant=None, per_core=None):
    if variant is None:
        # Also label standalone reanalysis of a saved probe directory.
        variant = next((p.name for p in (directory.resolve(), *directory.resolve().parents) if p.name in EXPERIMENTS), None)
    diagnostic = variant in DIAGNOSTICS
    tail = 18 if variant == "E16" else 27
    if variant in FIXP_PROBES or variant in ("E7", "E10", "E11", "E18"):
        tail = None
    (op,) = read_csv(directory, "OpBasicInfo.csv")
    if (op["Block Dim"], op["Mix Block Dim"]) != ("28", "56") or "kernel" not in op["Op Name"]:
        raise ValueError(f"Unexpected launch: {op}")
    rows = read_csv(directory, "PipeUtilization.csv")
    cubes = [r for r in rows if r["sub_block_id"] == "cube0"]
    vectors = [r for r in rows if r["sub_block_id"].startswith("vector")]
    if sorted(int(r["block_id"]) for r in cubes) != list(range(28)) or sorted(
        (int(r["block_id"]), r["sub_block_id"]) for r in vectors
    ) != [(i, f"vector{sid}") for i in range(28) for sid in range(2)]:
        raise ValueError("Expected 28 Cube and 56 Vector records")
    full = [r for r in cubes if int(r["block_id"]) != tail]
    duration = float(op["Task Duration(us)"])
    print(f"{directory}  {op['Op Name']}  current/rated MHz {op['Current Freq']}/{op['Rated Freq']}")
    if not 0 < duration < float("inf"):
        raise ValueError(f"Invalid duration {duration}")
    if diagnostic:
        print(f"Diagnostic-only {variant}: {duration:.3f} us")
    else:
        print(f"Task {duration:.3f} us, nominal {throughput(duration)}, target {TARGET_US:.4f} us")
    if per_core is not None:
        for row in cubes + vectors:
            block = int(row["block_id"])
            strip = {18: 27, 27: 18}.get(block, block) if variant == "E16" else block
            per_core.writerow([variant, directory.name, duration, block, strip, row["sub_block_id"],
                               *(row[f"{field}_time(us)"] for field in CORE_FIELDS)])
    for field in ("aic_cube", "aic_mte1", "aic_mte2", "aic_fixpipe", "aic"):
        values = [float(r[field + "_time(us)"]) for r in full]
        budget = "" if diagnostic else f"  over budget {sum(v > TARGET_US for v in values)}/{len(values)}"
        print(f"  {field:12} full strips min/median/max us {min(values):.3f}/{median(values):.3f}/{max(values):.3f}{budget}")
    if variant == "E18":
        for label, blocks in (("main + tail", range(16)), ("main only", range(16, 28))):
            group = [r for r in cubes if int(r["block_id"]) in blocks]
            aivs = [r for r in vectors if int(r["block_id"]) in blocks]
            print(f"  {label} median us " + " ".join(
                f"{field}={median(float(r[field + '_time(us)']) for r in records):.3f}"
                for field, records in (("aic", group), ("aic_cube", group), ("aic_fixpipe", group),
                                       ("aiv", aivs), ("aiv_mte3", aivs))
            ))
    if variant in FIXP_PROBES:
        height, replay = FIXP_PROBES[variant]
        # Count logical FP32 bytes, excluding padding. Both modes retain AIV reduction.
        fix_us = median(float(r["aic_fixpipe_time(us)"]) for r in cubes)
        if fix_us <= 0:
            raise ValueError("Missing FIXP activity")
        rate = height * 4096 * 4 / fix_us
        mhz = float(op["Current Freq"])
        cycles = f", {rate / mhz:.2f} B/cycle" if mhz > 0 else ""
        print(f"  {'replay' if replay else 'mixed'} {height} rows, median per-core FIXP "
              f"{fix_us * 1000 / 32:.2f} ns/transfer, {rate / 1000:.2f} GB/s{cycles}")
    for key in ("aic_time(us)", "aic_fixpipe_time(us)"):
        r = max(cubes, key=lambda row: float(row[key]))
        print(f"  max {key} block {r['block_id']}  AIC {r['aic_time(us)']}  FIXP {r['aic_fixpipe_time(us)']}")
    v = max(vectors, key=lambda row: float(row["aiv_time(us)"]))
    print(f"  max AIV {v['aiv_time(us)']} us on block {v['block_id']} {v['sub_block_id']}")
    for field in ("aiv_vec", "aiv_mte3"):
        values = [float(r[field + "_time(us)"]) for r in vectors if int(r["block_id"]) != tail]
        print(f"  {field:12} full strips min/median/max us {min(values):.3f}/{median(values):.3f}/{max(values):.3f}")
    for block in (18, 27):
        cube = next(r for r in cubes if int(r["block_id"]) == block)
        pair = sorted((r for r in vectors if int(r["block_id"]) == block), key=lambda r: r["sub_block_id"])
        print(f"  block {block} AIC {cube['aic_time(us)']} FIXP {cube['aic_fixpipe_time(us)']} "
              f"AIV0/1 {pair[0]['aiv_time(us)']}/{pair[1]['aiv_time(us)']} us")
    return duration


FIXP_PROBES = {f"E19{mode}{rows}": (rows, mode == "R") for rows in (128, 144, 148, 160) for mode in ("M", "R")}
EXPERIMENTS = {
    "control": (),
    "E7": ("UNIFORM",),
    "E8": ("RESIDENT",),
    "E9": ("INTERLEAVE",),
    "E10": ("UNIFORM", "RESIDENT"),
    "E11": ("UNIFORM", "RESIDENT", "INTERLEAVE"),
    "E12": ("RESIDENT", "FULL_K"),
    "E13": ("RESIDENT", "RING3"),
    "E16": ("RESIDENT", "SWAP_TAIL"),
    "E17B": ("RESIDENT",),
    "E17C": ("RESIDENT",),
    "E17D": ("RESIDENT",),
    "E18": ("RESIDENT", "SPLIT_TAIL"),
    **{name: ("RESIDENT",) for name in FIXP_PROBES},
}
PARTIAL = ("E17B", "E17C")
DIAGNOSTICS = (*PARTIAL, *FIXP_PROBES)
R6 = ("E8", "E16", "E18", "E17D", *FIXP_PROBES)
CORE_FIELDS = ("aic", "aic_cube", "aic_mte1", "aic_mte2", "aic_fixpipe", "aiv", "aiv_vec", "aiv_mte3")
DEFAULT_COMPARISON = ("control", "E7", "E8", "E9", "E10", "E11")


def sampled_reference(a, b, variant):
    # ONEPT_B32 keeps only the first lane after comparing each pair of 64-wide vectors.
    maxima = (a.float() @ b[::64].float().T).amax(dim=1, keepdim=True)
    if variant == "E17C":
        return maxima
    result = maxima.new_full(maxima.shape, -3.0e38)
    for start in range(0, len(a), 148):
        half = min(148, len(a) - start) // 2
        result[start] = maxima[start]
        result[start + half] = maxima[start + half]
    return result


def partial_worker(variant, source):
    """Use the original worker's launch boundary with a diagnostic kernel and its own oracle."""
    from functools import partial

    sys.path.insert(0, str(ROOT))
    from examples.ascend import _rowmax_strip as strip
    from examples.ascend import example_bf16_gemm_4096x4096x128 as example

    # This process is dedicated to a single diagnostic. No environment switch
    # can accidentally enable partial outputs in the standalone benchmark.
    if variant in FIXP_PROBES:
        rows, replay = FIXP_PROBES[variant]
        # Keep E8's schedule even when the probe input height changes.
        cfg = example.resolve_heuristic_config(28)
        example.resolve_heuristic_config = lambda cores: cfg
        example.M = 28 * rows
        strip.build_strip = partial(strip.build_strip, fixp_rows=rows, replay=replay)
        if replay:
            reference = example.ref_program
            example.ref_program = lambda a, b: reference(a, b[:256])
    else:
        strip.build_strip = partial(strip.build_strip, diagnostic=variant)
        example.ref_program = partial(sampled_reference, variant=variant)
    if source is None:
        example.run_worker()
    else:
        check_worker(source, diagnostic=variant)


def check_worker(source, diagnostic=None):
    """Verify a clean build before timing and retain its generated device code."""
    sys.path.insert(0, str(ROOT))
    from examples.ascend import example_bf16_gemm_4096x4096x128 as example
    import torch

    device = torch.device("npu", torch.npu.current_device())
    cores = torch.npu.get_device_properties(device.index).cube_core_num
    if cores != 28:
        raise RuntimeError(f"Expected a 28-AIC 950PR, got {cores} Cube cores")
    print("Building kernel", flush=True)
    kernel = example.build_bf16_gemm_4096x4096x128(example.resolve_heuristic_config(cores))
    source.write_text(kernel.get_kernel_source(), encoding="utf-8")
    print("Checking integer and Gaussian inputs", flush=True)
    example.verify_correctness(kernel, device)
    if diagnostic:
        print(f"{diagnostic} reference checks passed")
        return
    # Only the final column wins. Encode the row ID across both K halves so
    # wrong tail offsets, missing writes and stale A slots are visible exactly.
    print("Checking row IDs", flush=True)
    rows = torch.arange(example.M)
    a = torch.zeros((example.M, example.K), dtype=torch.bfloat16)
    b = torch.zeros((example.N, example.K), dtype=torch.bfloat16)
    a[:, 0] = rows // 128 + 1
    a[:, 64] = rows % 128
    b[-1, 0], b[-1, 64] = 128, 1
    d = torch.full((example.M, 1), float("-inf"), device=device, dtype=torch.float32)
    kernel(a.to(device), b.to(device), d)
    torch.testing.assert_close(d.cpu().flatten(), rows.float() + 128, rtol=0, atol=0)
    print("Integer, Gaussian and row ID checks passed")
    if os.environ.get("ROWMAX_SPLIT_TAIL") == "1":
        # Give each of the 16 contributors a unique winner in each 64-column
        # quarter of its tile, covering both halves of the output strip.
        print("Checking all 16 tail contributors", flush=True)
        r = torch.arange(64)
        a.zero_()
        b.zero_()
        a[4032 + r, r] = 1
        b[(r % 16) * 256 + (r // 16) * 64, r] = (r + 1).to(b.dtype)
        expected = example.ref_program(a, b)
        for _ in range(3):
            d.fill_(float("-inf"))
            kernel(a.to(device), b.to(device), d)
            torch.testing.assert_close(d.cpu(), expected, rtol=0, atol=0)
        print("Tail contributor checks passed")


def debug_worker(source):
    # Only this subprocess builds with symbols. Keep the example's normal worker and inputs.
    sys.path.insert(0, str(ROOT))
    from examples.ascend import _rowmax_strip as strip
    from examples.ascend import example_bf16_gemm_4096x4096x128 as example

    strip.COMPILE_FLAGS = [*strip.COMPILE_FLAGS, "-g"]
    build = strip.build_strip

    def save_source(*args, **kwargs):
        kernel = build(*args, **kwargs)
        source.write_text(kernel.get_kernel_source(), encoding="utf-8")
        return kernel

    strip.build_strip = save_source
    example.run_worker()


def profile(out, env, name, metric, worker):
    dest = out / name
    dest.mkdir()
    command = [
        "msprof", "op", f"--aic-metrics={metric}", "--kernel-name=kernel",
        "--launch-count=1", "--launch-skip-before-match=3", "--replay-mode=kernel",
        f"--output={dest}", sys.executable, *worker,
    ]
    log = out / f"{name}.log"
    logging.info("Running %s. Profiler output in %s", metric, log)
    with log.open("w") as stream:
        subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    return dest, log


def capture(out, repeats, instr, compare=None):
    print(f"Capture directory: {out}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Preserving existing results in {out}. Choose an empty --capture directory.")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s",
        handlers=[logging.FileHandler(out / "run.log", mode="x"), logging.StreamHandler()],
    )
    try:
        logging.info("Starting capture in %s using %s", out, sys.executable)
        run_capture(out, repeats, instr, compare)
        logging.info("Capture complete in %s", out)
    except Exception:
        logging.exception("Capture failed. Check the last step's log in %s", out)
        raise


def include_error(summary, log):
    """Include enough context to diagnose failures when raw logs are ignored by Git."""
    if log.is_file():
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 8192))
            lines = stream.read().decode("utf-8", errors="replace").splitlines()
        print(f"--- {log.parent.name}/{log.name} (last 60 lines, up to 8 KiB) ---", file=summary)
        print("\n".join(lines[-60:]) or "(empty log)", file=summary)


def compare_variants(out, env, repeats, variants, instr):
    """Keep failed builds out of timing and preserve partial results for other variants."""
    baseline = variants[0]
    ready = {}
    times = {}
    with (out / "summary.txt").open("w", buffering=1) as summary, (out / "per_core.csv").open("w", newline="") as stream:
        per_core = csv.writer(stream)
        per_core.writerow(["variant", "round", "task_us", "block", "strip", "sub_block"] + [f"{f}_us" for f in CORE_FIELDS])
        for name in variants:
            flags = EXPERIMENTS[name]
            folder = out / name
            folder.mkdir()
            settings = {**env, **{f"ROWMAX_{key}": "1" for key in flags}}
            if name == "E17D":
                settings["ROWMAX_EPI_STAGES"] = "3"
            logging.info("Checking %s %s", name, flags)
            command = [sys.executable, str(Path(__file__).resolve()), "--check-worker", str(folder / "kernel.asc")]
            if name in DIAGNOSTICS:
                command.extend(["--partial-worker", name])
            with (folder / "correctness.log").open("w") as log:
                result = subprocess.run(command, env=settings, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                print(f"{name} FAILED preflight (exit {result.returncode})", file=summary)
                include_error(summary, folder / "correctness.log")
                logging.error("Preflight failed for %s", name)
                continue
            if name in DIAGNOSTICS:
                print(f"{name} diagnostic-only, reference passed", file=summary)
            else:
                print(f"{name} {flags} correctness passed", file=summary)
            ready[name] = settings
            times[name] = []

        for i in range(repeats):
            order = list(ready)
            if i % 2:
                order.reverse()
            for name in order:
                try:
                    if name in DIAGNOSTICS:
                        worker = [str(Path(__file__).resolve()), "--partial-worker", name]
                    else:
                        worker = [str(EXAMPLE), "--worker"]
                    dest, _ = profile(out / name, ready[name], f"clean-{i}", "Default", worker)
                    with redirect_stdout(summary):
                        times[name].append(summarize(dest, variant=name, per_core=per_core))
                    stream.flush()
                except (subprocess.CalledProcessError, OSError, ValueError, KeyError) as exc:
                    logging.exception("Failed %s round %d", name, i)
                    print(f"{name} FAILED round {i}: {exc}", file=summary)
                    include_error(summary, out / name / f"clean-{i}.log")
                    del ready[name]

        print(f"Target {TARGET_US:.4f} us at 80% MFU", file=summary)
        for name in ready:
            duration = median(times[name])
            if name in DIAGNOSTICS:
                print(f"{name} diagnostic-only median {duration:.3f} us  {times[name]}", file=summary)
                continue
            speedup = median(times[baseline]) / duration if baseline in ready else None
            ratio = f"  {baseline}/variant {speedup:.3f}x" if speedup is not None else ""
            print(f"{name} median {duration:.3f} us  {throughput(duration)}{ratio}  {times[name]}", file=summary)
    print((out / "summary.txt").read_text())
    if instr and baseline in ready:
        capture_trace(out / baseline, ready[baseline])
    if len(ready) != len(variants):
        raise RuntimeError("Incomplete comparison. See summary.txt and the logs for failed variants.")


def run_capture(out, repeats, instr, compare=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("ROWMAX_")}
    env.pop("DEEPGEMM_NUM_CORES", None)
    env.update(ROWMAX_STRIP="1", ROWMAX_BLOCK_M="148", DEEPGEMM_VERIFY="1")
    if compare:
        return compare_variants(out, env, repeats, compare, instr)
    check_log = out / "correctness.log"
    logging.info("Checking correctness. Output in %s", check_log)
    with check_log.open("w") as stream:
        subprocess.run([sys.executable, str(EXAMPLE), "--no-bench"], env=env, check=True,
                       stdout=stream, stderr=subprocess.STDOUT)
    with (out / "summary.txt").open("w", buffering=1) as summary:
        print("Correctness checks passed", file=summary)
        with redirect_stdout(summary):
            times = []
            for i in range(repeats):
                dest, _ = profile(out, env, f"clean-{i}", "Default", [str(EXAMPLE), "--worker"])
                times.append(summarize(dest))
            print(f"Median {median(times):.3f} us, nominal {throughput(median(times))}")
    print((out / "summary.txt").read_text())
    if instr:
        capture_trace(out, env)


def capture_trace(out, env):
    """Run the diagnostic build only after clean measurements are complete."""
    source = out / "tl_kernel.asc"
    worker = [str(Path(__file__).resolve()), "--debug-worker", str(source)]
    dest, log = profile(out, env, "diagnostic", "InstrTimeline", worker)
    if not PARSER.is_file():
        logging.warning("Missing %s. Keep diagnostic/, diagnostic.log and tl_kernel.asc for offline parsing.", PARSER)
        return
    parse_log = out / "parser.log"
    logging.info("Parsing instruction trace. Output in %s", parse_log)
    command = [
        sys.executable, str(PARSER), "--trace", str(dest), "--asc", str(source), "--log", str(log),
        "--output-md", str(out / "waits.md"), "--output-json", str(out / "waits.json"),
    ]
    with parse_log.open("w") as stream:
        subprocess.run(command, check=True, stdout=stream, stderr=subprocess.STDOUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--analyze", type=Path, default=HERE / "runs/r1-rowstrip")
    modes.add_argument("--capture", type=Path, help="New or empty directory for profiles and summary.txt")
    modes.add_argument("--check-worker", type=Path, help=argparse.SUPPRESS)
    modes.add_argument("--debug-worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--partial-worker", choices=DIAGNOSTICS, help=argparse.SUPPRESS)
    parser.add_argument("--repeats", type=int, default=3)
    comparisons = parser.add_mutually_exclusive_group()
    comparisons.add_argument("--compare", nargs="*", metavar="NAME", help="Variants in order, first is baseline. Choices: " + ", ".join(EXPERIMENTS))
    comparisons.add_argument("--r6", action="store_const", const=R6, dest="compare", help="Run E8, E16, E18, E17D and all E19 probes")
    parser.add_argument("--instr", action="store_true", help="Collect a separate -g InstrTimeline for the baseline")
    args = parser.parse_args()
    if args.compare is not None:
        args.compare = args.compare or DEFAULT_COMPARISON
        if args.compare[0] in DIAGNOSTICS:
            parser.error("Choose a full-output baseline first, for example --compare E8 E17B E17C")
        if len(set(args.compare)) != len(args.compare) or set(args.compare) - EXPERIMENTS.keys():
            parser.error("Use unique comparison names from " + ", ".join(EXPERIMENTS))
    if args.repeats < 1 or ((args.instr or args.compare) and not args.capture):
        parser.error("Use positive --repeats and specify --capture for --instr, --compare or --r6")
    if args.partial_worker:
        if args.capture or args.debug_worker:
            parser.error("A diagnostic worker cannot run a capture or debug worker")
        partial_worker(args.partial_worker, args.check_worker)
    elif args.check_worker:
        check_worker(args.check_worker)
    elif args.debug_worker:
        debug_worker(args.debug_worker)
    elif args.capture:
        capture(args.capture.resolve(), args.repeats, args.instr, args.compare)
    else:
        summarize(args.analyze)
