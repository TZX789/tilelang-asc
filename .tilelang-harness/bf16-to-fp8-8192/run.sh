#!/usr/bin/env bash
# Run from an activated Ascend environment. Results are archived even on failure.
set -euo pipefail
repo=$PWD
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
project=bf16-to-fp8-8192
if [[ -d runtime/python ]]; then
    runtime=$PWD/runtime
else
    cd ../..
    runtime=$PWD/.agents/skills/tilelang-optimize/runtime
fi
p=.tilelang-harness/$project
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$runtime/python:$PWD:$repo:${PYTHONPATH:-}"
export TILELANG_HARNESS_TARGETS_DIR="$runtime/targets"
export TILELANG_HARNESS_RUN="$(date -u +%Y%m%dT%H%M%SZ)-$$"
out=$p/runs/$TILELANG_HARNESS_RUN
mkdir -p "$out"
archive="$PWD/$project-results-$TILELANG_HARNESS_RUN.tar.gz"
collect_results() {
    local status=$?
    printf '%s\n' "$status" > "$out/exit-status.txt"
    for file in spec.json baseline.json best.json group_best.json; do
        if [[ -f $p/$file ]]; then cp "$p/$file" "$out/"; fi
    done
    tar -czf "$archive" -C "$out" --exclude='trace.json' --exclude='*.db' .
    printf '\nResults archive: %s\n' "$archive"
}
trap collect_results EXIT
{
    python --version
    git -C "$repo" rev-parse HEAD 2>/dev/null || true
    if command -v bisheng >/dev/null; then bisheng --version || true; fi
    if command -v msprof >/dev/null; then msprof --version || true; fi
    sha256sum "$p"/*.py "$p/spec.json" examples/ascend/example_bf16_to_fp8_8192.py
} 2>&1 | tee "$out/environment.log"
python -u "$p/preflight.py" --output "$out" "$@" 2>&1 | tee "$out/preflight.log"
if [[ ${1:-} == --lower-only ]]; then exit 0; fi
# A shape change invalidates the previous exam. Preserve its records before
# the harness replaces the baseline and clears the old best measurements.
if [[ -f $p/baseline.json ]]; then
    frozen_spec=$(python -c 'import json, sys
from pathlib import Path
p = Path(sys.argv[1])
print(json.loads((p / "baseline.json").read_text())["frozen_files"][str(p / "spec.json")])' "$p")
    if [[ $frozen_spec != "$(sha256sum "$p/spec.json" | cut -d ' ' -f1)" ]]; then
        mkdir "$out/previous-exam"
        for file in baseline.json best.json group_best.json; do
            if [[ -f $p/$file ]]; then cp "$p/$file" "$out/previous-exam/"; fi
        done
    fi
fi
if [[ ! -f $p/baseline.json || -d $out/previous-exam ]]; then
    python -u "$p/bench.py" --freeze 2>&1 | tee "$out/freeze.log"
fi
python -u "$p/bench.py" --aa --pairs 3 2>&1 | tee "$out/aa.log"
python -u "$p/bench.py" --case matrix --profile --pairs 1 2>&1 | tee "$out/profile.log"
python -u "$p/bench.py" 2>&1 | tee "$out/bench.log"
