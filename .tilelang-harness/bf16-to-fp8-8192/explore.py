"""Run the BF16 cast diagnostics on npu:0. Use --lower-only on a host without an NPU."""

import argparse
from contextlib import ExitStack
import csv
import hashlib
import json
from math import prod
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
import tarfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNTIME = HERE / "runtime"
if not RUNTIME.is_dir():
    RUNTIME = ROOT / ".agents/skills/tilelang-optimize/runtime"
sys.path[:0] = [str(RUNTIME / "python"), str(ROOT)]
if (RUNTIME / "targets").is_dir():
    os.environ["TILELANG_HARNESS_TARGETS_DIR"] = str(RUNTIME / "targets")
SPEC = json.loads((HERE / "spec.json").read_text())
CASE = SPEC["cases"]["matrix"]
VARIANTS = ("V0", "V1", "V2", "V3", "V4", "V5", "V6", "V7")
DMA_VARIANTS = ("V1", "V4", "V5", "V6", "V7")
METRICS = ("Memory", "L2Cache", "PipeUtilization")
EVICTION_FILL = "aclnnInplaceFillScalar_FillAiCpu_Fill"


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def package_results(source):
    """Create independently extractable archives from a run directory or an older combined archive."""
    outputs = {}
    with ExitStack() as stack:
        if source.is_dir():
            prefix = ROOT / f"{HERE.name}-{source.name}"
            original = None
            members = ((p.relative_to(source), p) for p in sorted(source.rglob("*"))
                       if p.is_file() and p.suffix in {".asc", ".csv", ".log", ".json"} and p.name != "trace.json")
        else:
            prefix = source.with_name(source.name.removesuffix(".tar.gz"))
            original = stack.enter_context(tarfile.open(source, "r:gz"))
            members = ((Path(m.name), m) for m in original if m.isfile())

        for path, member in members:
            profile = path.name == "msprof-help.log" or any(part.startswith("counters-") for part in path.parts)
            kind = "counters" if profile else "timings"
            if kind not in outputs:
                dest = prefix.with_name(f"{prefix.name}-{kind}.tar.gz")
                outputs[kind] = stack.enter_context(tarfile.open(dest, "w:gz"))
            if original is None:
                outputs[kind].add(member, arcname=path)
            else:
                with original.extractfile(member) as stream:
                    outputs[kind].addfile(member, stream)
    for archive in outputs.values():
        print("Return this archive", archive.name, flush=True)


def schedule():
    # Rotate the starting slot across rounds so every ABBA position uses every pair.
    conditions = [(buffers, order) for buffers in (1, 4) for order in ("BBBB", "ABAB", "ABBA")]
    for cycle in range(4):
        for buffers, order in (conditions if cycle % 2 == 0 else reversed(conditions)):
            # Discard the first four tasks after switching conditions, including profiler startup.
            for i, arm in enumerate(order * 4):
                yield dict(buffers=buffers, order=order, cycle=cycle, warmup=i < 4,
                           arm=arm, previous=order[i % 4 - 1] if i else None, slot=(cycle + i) % buffers)


def summarize(rows):
    groups = {}
    for row in rows:
        if row["warmup"]:
            continue
        key = f"{row['buffers']}buf/{row['order']}/{row['arm']}_after_{row['previous']}"
        groups.setdefault(key, []).append(row["us"])
    return {key: dict(n=len(us), median_us=median(us), min_us=min(us), max_us=max(us),
                      within_target=sum(t <= CASE["max_ms"] * 1000 for t in us))
            for key, us in sorted(groups.items())}


def streaming_summary(rows):
    # Pool the 96 candidate launches over all orders, retaining each cycle's median.
    samples = [r for r in rows if r["buffers"] == 4 and r["arm"] == "B" and not r["warmup"]]
    us = [r["us"] for r in samples]
    latency = median(us)
    gbps = 3 * prod(CASE["shape"]) / (1000 * latency)
    target = 1000 * CASE["max_ms"]
    return dict(n=len(us), median_us=latency, effective_gbps=gbps,
                nominal_bwu_percent=100 * gbps / SPEC["bandwidth_gbps"],
                target_us=target, within_target=sum(t <= target for t in us),
                cycle_medians_us=[median(r["us"] for r in samples if r["cycle"] == cycle)
                                  for cycle in sorted({r["cycle"] for r in samples})])


def match_tasks(result, expected, *, flush, label):
    # The runtime separates AI CPU tasks before applying any name filters. Only
    # the shared session includes the explicit cache sweep before each launch.
    tasks = result["tasks"]
    unexpected = [task["name"] for task in result["unexpected_tasks"]]
    if flush and unexpected == [EVICTION_FILL] * len(expected):
        unexpected = []
    if unexpected or [task["name"] for task in tasks] != expected:
        raise RuntimeError(f"Unexpected profiler task sequence in {label}, see raw tasks")
    return tasks


def measure(rt, kernels, pairs, names, out):
    def launch(row):
        kernels[row["arm"]](*pairs[row["slot"]])

    def capture(label, rows, flush=False):
        def run():
            for row in rows:
                if flush:
                    rt.synchronize()
                    row["flush_verified"] = rt.flush_cache()
                    rt.synchronize()
                launch(row)

        result = rt.time_callable_tasks(run)
        save(out / f"{label}-tasks.json", result)
        tasks = match_tasks(result, [names[r["arm"]] for r in rows], flush=flush, label=label)
        for row, task in zip(rows, tasks):
            row["us"] = 1000 * task["duration_ms"]
            if not 0 < row["us"] < float("inf"):
                raise ValueError(f"Invalid duration in {label}")

    for _ in range(SPEC["warmup"]):
        for fn in kernels.values():
            fn(*pairs[0])
    rt.synchronize()
    rows = list(schedule())
    capture("continuous", rows)
    save(out / "continuous.json", rows)
    summary = {"continuous": summarize(rows)}
    save(out / "timings.json", summary)

    # Compare the same cache sweep with one shared vs one fresh profiler session per task.
    for mode in ("shared", "isolated"):
        rows = [dict(buffers=1, order="ABBA", cycle=i // 4, warmup=False, arm=arm,
                     previous="ABBA"[i % 4 - 1] if i else None, slot=0)
                for i, arm in enumerate("ABBA" * 3)]
        if mode == "shared":
            capture(mode, rows, flush=True)
        else:
            for i, row in enumerate(rows):
                rt.synchronize()
                row["flush_verified"] = rt.flush_cache()
                row["clock_mhz"] = rt.read_clocks_mhz()
                rt.synchronize()
                capture(f"isolated-{i:02}", [row])
        save(out / f"{mode}.json", rows)
        summary[mode + "_flush"] = summarize(rows)
        save(out / "timings.json", summary)


def check(fn, pair, expected):
    from bench import compare

    a, b = pair
    bits = b.view(expected.dtype)
    bits.copy_(expected ^ 1)
    fn(a, b)
    actual = bits.cpu()
    try:
        return compare(actual, expected)
    except AssertionError as exc:
        nan = (expected & 127) == 127
        wrong_nan = int((nan & ((actual & 127) != 127)).sum())
        other = int((~nan & (actual != expected)).sum())
        return dict(ok=False, error=str(exc), nan_mismatches=wrong_nan, other_mismatches=other)


def worker(name, out, lower_only, counter_buffers):
    if not lower_only:
        import torch
        from tilelang_harness.bench import resolve_runtime

        rt = resolve_runtime("ascend")
        env = rt.check_environment()
        print("Environment", env)
        if not env["ok"]:
            raise RuntimeError(env["reason"])
        device = SPEC["device"]
        torch.npu.set_device(device)
        print(torch.npu.get_device_properties(0))

    import tilelang
    from variants import make_variant

    program = make_variant(name)
    if lower_only:
        source = tilelang.lower(program, target="ascend", enable_device_compile=False).kernel_source
    else:
        trial = tilelang.compile(program, target="ascend")
        source = trial.get_kernel_source()
    print("TileLang", tilelang.__version__, "source SHA256", hashlib.sha256(source.encode()).hexdigest())
    if counter_buffers:
        if source != (out / "candidate.asc").read_text():
            raise RuntimeError("Counter kernel differs from the accuracy-checked kernel")
    else:
        (out / "candidate.asc").write_text(source)
    if lower_only:
        return

    from bench import make_input, reference

    host = make_input(CASE["shape"])
    pairs = [(host.to(device), torch.empty(host.shape, dtype=torch.float8_e4m3fn, device=device))
             for _ in range(counter_buffers or 4)]
    rt.synchronize()
    if counter_buffers:
        # Give the warmups a distinct name so setup operations cannot shift the selected launch.
        prime = tilelang.compile(program.with_attr("global_symbol", "prime_buffers"), target="ascend")
        if prime.get_kernel_source().replace("prime_buffers_kernel", kernel_name(name)) != source:
            raise RuntimeError("Warmup differs from the measured kernel beyond its name")
        for i in range(3):
            prime(*pairs[i % counter_buffers])
        trial(*pairs[3 % counter_buffers])
        rt.synchronize()
        return

    from baseline import serial_cast

    kernels = {"A": tilelang.compile(serial_cast, target="ascend"), "B": trial}
    expected = reference(host)
    accuracy = {arm: check(fn, pairs[0], expected) for arm, fn in kernels.items()}
    save(out / "accuracy.json", accuracy)
    print("Accuracy", accuracy)
    if not all(item["ok"] for item in accuracy.values()):
        return
    names = {"A": "serial_cast_kernel", "B": kernel_name(name)}
    measure(rt, kernels, pairs, names, out)


def kernel_name(name):
    return "bf16_to_fp8_kernel" if name == "V0" else "cast_trial_kernel"


def execute(cmd, log):
    with log.open("w") as stream:
        print(cmd, file=stream, flush=True)
        return subprocess.run(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT).returncode


def counters(name, cmd, out, buffers):
    label = f"counters-{buffers}buf"
    dest = out / label
    dest.mkdir()
    args = ["msprof", "op", f"--aic-metrics={','.join(METRICS)}", f"--kernel-name={kernel_name(name)}",
            "--launch-count=1", "--replay-mode=kernel", f"--output={dest}"]
    status = execute(args + cmd + ["--counter-buffers", str(buffers)], out / f"{label}.log")
    populated = set()
    ops = []
    for path in dest.rglob("*.csv"):
        if path.stem not in (*METRICS, "OpBasicInfo"):
            continue
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream)
            if path.stem == "OpBasicInfo":
                ops.extend(rows)
            elif next(rows, None):
                populated.add(path.stem)
    missing = sorted(set(METRICS) - populated)
    matched = len(ops) == 1 and kernel_name(name) in ops[0].get("Op Name", "")
    return dict(ok=status == 0 and matched and not missing, exit_code=status, missing=missing, ops=ops)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-archive", type=Path, metavar="FILE.tar.gz",
                        help="Split an existing exploration archive without running the kernels")
    parser.add_argument("--lower-only", action="store_true")
    parser.add_argument("--no-counters", action="store_true")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=DMA_VARIANTS,
                        help="Defaults to V1 and its DMA variants V4 through V7")
    parser.add_argument("--worker", choices=VARIANTS, help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--counter-buffers", type=int, choices=(1, 4), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.split_archive:
        package_results(args.split_archive)
        return
    if args.worker:
        worker(args.worker, args.out, args.lower_only, args.counter_buffers)
        return

    run_id = time.strftime("explore-%Y%m%dT%H%M%SZ", time.gmtime()) + f"-{os.getpid()}"
    run = HERE / "runs" / run_id
    run.mkdir(parents=True)
    print("Diagnostic run", run, flush=True)
    results = {}
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    profile = not (args.lower_only or args.no_counters)
    try:
        save(run / "spec.json", SPEC)
        sources = [HERE / f"{module}.py" for module in ("baseline", "bench", "variants", "explore")]
        sources.append(ROOT / "examples/ascend/example_bf16_to_fp8_8192.py")
        save(run / "sources.json", {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources if p.exists()})
        print("Python", sys.version, flush=True)
        if profile and shutil.which("msprof"):
            execute(["msprof", "op", "--help"], run / "msprof-help.log")
        for name in dict.fromkeys(args.variants):
            out = run / name
            out.mkdir()
            print(name, "running", flush=True)
            cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", name, "--out", str(out)]
            if args.lower_only:
                cmd.append("--lower-only")
            status = execute(cmd, out / "worker.log")
            row = results[name] = dict(exit_code=status)
            for key in ("accuracy", "timings"):
                if (out / f"{key}.json").exists():
                    row[key] = json.loads((out / f"{key}.json").read_text())
            if status:
                row["status"] = "failed"
            elif args.lower_only:
                row["status"] = "lowered"
            elif "timings" not in row:
                row["status"] = "accuracy rejected"
            else:
                row["status"] = "measured"
            print(name, row["status"], row.get("accuracy", ""), flush=True)
            if "continuous" in row.get("timings", {}):
                stream = streaming_summary(json.loads((out / "continuous.json").read_text()))
                row["streaming"] = stream
                print(f"{name} four rotating pairs, {stream['median_us']:.3f} us, "
                      f"{stream['effective_gbps']:.2f} GB/s, {stream['nominal_bwu_percent']:.2f}% nominal BWU, "
                      f"{stream['within_target']}/{stream['n']} within target", flush=True)
            for mode, groups in row.get("timings", {}).items():
                for key, stats in groups.items():
                    if "/ABBA/B_" in key:
                        print(f"{mode} {key} median {stats['median_us']:.3f} us, "
                              f"{stats['within_target']}/{stats['n']} within target", flush=True)
            # Counter collection runs in a separate process. A failure in a
            # later flush control should not discard a verified continuous run.
            accuracy = row.get("accuracy", {})
            verified = all(accuracy.get(arm, {}).get("ok") for arm in ("A", "B"))
            if profile and verified and "continuous" in row.get("timings", {}):
                if shutil.which("msprof"):
                    for count in (1, 4):
                        print(name, "profiling with", count, "buffer pair(s)", flush=True)
                        try:
                            data = counters(name, cmd, out, count)
                        except (OSError, UnicodeError, csv.Error) as exc:
                            data = dict(ok=False, error=str(exc))
                        row[f"counters_{count}"] = data
                        if not data["ok"]:
                            print(name, "incomplete counters, see", out / f"counters-{count}buf.log")
                else:
                    row["counters"] = "msprof unavailable"
                    print(row["counters"])
    finally:
        save(run / "summary.json", results)
        package_results(run)
    if any(row["status"] == "failed" for row in results.values()) or not any(
        row["status"] in ("measured", "lowered") for row in results.values()
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
