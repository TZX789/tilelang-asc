"""Save generated sources, then check both device kernels before any profiling."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
from tilelang_harness.bench import resolve_runtime

from bench import ROOT, make_case


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lower-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    runtime = resolve_runtime("ascend")
    env = runtime.check_environment()
    print("Environment", env, "torch", torch.__version__)
    spec = json.loads((ROOT / "spec.json").read_text())
    if not args.lower_only:
        if not env["ok"]:
            raise RuntimeError(env["reason"])
        torch.npu.set_device(spec["device"])
        print("Device", torch.npu.get_device_properties(0))

    import tilelang
    from baseline import serial_cast
    from examples.ascend.example_bf16_to_fp8_8192 import make_cast

    print("TileLang", tilelang.__version__, tilelang.__file__)
    programs = {"candidate": make_cast(), "baseline": serial_cast}
    for name, program in programs.items():
        source = tilelang.lower(program, target="ascend", enable_device_compile=False).kernel_source
        (args.output / f"{name}.asc").write_text(source)
        print(name, "lowered")
    if args.lower_only:
        return

    case = make_case(spec["cases"]["matrix"]["shape"], spec["device"])
    for name, program in programs.items():
        fn = tilelang.compile(program, target="ascend")
        (args.output / f"{name}.asc").write_text(fn.get_kernel_source())
        print(name, "accuracy", case.check(fn))
        launch = case.prepare(fn)
        for _ in range(5):
            launch()
        runtime.synchronize()
        times = []
        for _ in range(7):
            runtime.flush_cache()
            times.append(1000 * runtime.time_callable(launch))
        print(name, "diagnostic event median (us)", median(times), "samples", times)


if __name__ == "__main__":
    main()
