"""Analyze the saved 148-row run, or use --capture NEW_DIR --instr on a 28-AIC 950PR."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import csv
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
IDEAL_US = 2 * 4096 * 4096 * 128 / (28 * 8192 * 1650)
TARGET_US = IDEAL_US / 0.80


def read_csv(directory, name):
    paths = list(directory.rglob(name))
    if len(paths) != 1:
        raise ValueError(f"Expected one {name} in {directory}, found {len(paths)}")
    with paths[0].open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def summarize(directory):
    (op,) = read_csv(directory, "OpBasicInfo.csv")
    if (op["Block Dim"], op["Mix Block Dim"]) != ("28", "56") or "kernel" not in op["Op Name"]:
        raise ValueError(f"Unexpected launch: {op}")
    rows = read_csv(directory, "PipeUtilization.csv")
    cubes = [r for r in rows if r["sub_block_id"] == "cube0"]
    vectors = [r for r in rows if r["sub_block_id"].startswith("vector")]
    if sorted(int(r["block_id"]) for r in cubes) != list(range(28)) or len(vectors) != 56:
        raise ValueError("Expected 28 Cube and 56 Vector records")
    full = [r for r in cubes if int(r["block_id"]) != 27]  # final strip has only 100 rows
    duration = float(op["Task Duration(us)"])
    print(f"{directory}  {op['Op Name']}  current/rated MHz {op['Current Freq']}/{op['Rated Freq']}")
    print(f"Task {duration:.3f} us, nominal MFU {100 * IDEAL_US / duration:.2f}%, target {TARGET_US:.4f} us")
    for field in ("aic_cube", "aic_mte2", "aic_fixpipe", "aic"):
        values = [float(r[field + "_time(us)"]) for r in full]
        print(f"  {field:12} full strips min/median/max us {min(values):.3f}/{median(values):.3f}/{max(values):.3f}"
              f"  over budget {sum(v > TARGET_US for v in values)}/27")
    for key in ("aic_time(us)", "aic_fixpipe_time(us)"):
        r = max(cubes, key=lambda row: float(row[key]))
        print(f"  max {key} block {r['block_id']}  AIC {r['aic_time(us)']}  FIXP {r['aic_fixpipe_time(us)']}")
    v = max(vectors, key=lambda row: float(row["aiv_time(us)"]))
    print(f"  max AIV {v['aiv_time(us)']} us on block {v['block_id']} {v['sub_block_id']}")
    return duration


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
    command = [
        "msprof", "op", f"--aic-metrics={metric}", "--kernel-name=kernel",
        "--launch-count=1", "--launch-skip-before-match=3", "--replay-mode=kernel",
        f"--output={dest}", sys.executable, *worker,
    ]
    log = out / f"{name}.log"
    with log.open("w") as stream:
        subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    return dest, log


def capture(out, repeats, instr):
    out.mkdir(parents=True, exist_ok=False)
    env = {k: v for k, v in os.environ.items() if not k.startswith("ROWMAX_")}
    env.pop("DEEPGEMM_NUM_CORES", None)
    env.update(ROWMAX_STRIP="1", ROWMAX_BLOCK_M="148", DEEPGEMM_VERIFY="1")
    with (out / "summary.txt").open("w") as summary:
        # Only redirect Python summary output. Retain separate raw profiler logs.
        subprocess.run([sys.executable, str(EXAMPLE), "--no-bench"], env=env, check=True, stdout=summary)
        summary.flush()

        with redirect_stdout(summary):
            times = []
            for i in range(repeats):
                dest, _ = profile(out, env, f"clean-{i}", "Default", [str(EXAMPLE), "--worker"])
                times.append(summarize(dest))
            print(f"Median {median(times):.3f} us, nominal MFU {100 * IDEAL_US / median(times):.2f}%")
    print((out / "summary.txt").read_text())
    if instr:
        source = out / "tl_kernel.asc"
        worker = [str(Path(__file__).resolve()), "--debug-worker", str(source)]
        dest, log = profile(out, env, "diagnostic", "InstrTimeline", worker)
        subprocess.run([
            sys.executable, str(PARSER), "--trace", str(dest), "--asc", str(source), "--log", str(log),
            "--output-md", str(out / "waits.md"), "--output-json", str(out / "waits.json"),
        ], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--analyze", type=Path, default=HERE / "runs/r1-rowstrip")
    modes.add_argument("--capture", type=Path, help="New directory for clean single-launch profiles and summary.txt")
    modes.add_argument("--debug-worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--instr", action="store_true", help="Also capture a separate diagnostic InstrTimeline with -g")
    args = parser.parse_args()
    if args.repeats < 1 or (args.instr and not args.capture):
        parser.error("Use positive --repeats and specify --capture for --instr")
    if args.debug_worker:
        debug_worker(args.debug_worker)
    elif args.capture:
        capture(args.capture.resolve(), args.repeats, args.instr)
    else:
        summarize(args.analyze)
