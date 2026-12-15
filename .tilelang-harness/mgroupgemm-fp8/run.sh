#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ -f bench.py ]]; then
    cd ../..
fi
root=$PWD
if [[ -d examples/ascend/mgroupgemm ]]; then
    cd examples/ascend/mgroupgemm
fi
export PYTHONDONTWRITEBYTECODE=1
export MGEMM_BENCH_BACKEND=msprof_detail
export MGEMM_OPS_BASELINE=1
export PERF_ROUNDS="${PERF_ROUNDS:-5}"
project="$root/.tilelang-harness/mgroupgemm-fp8"
bench="$project/bench.py"
stamp=$(date +%Y%m%d-%H%M%S)
report="$project/runs/pytest-$stamp/comparison.xml"
exec > >(tee "$root/fp8-$stamp.log") 2>&1
if ! python -c "import tilelang; import tilelang_deepgemm_heuristics"; then
    python build_heuristics.py build_ext --inplace
fi
python -m pytest --confcutdir=. -sv -rs test_fp8_schedule.py
status=0
PERF_ASSERT_FASTER=1 python -m pytest --confcutdir=. -sv -rs test_mgroupgemm_baseline.py \
    -k 'fp8-m8k-g8 or fp8-m32k-g8 or fp8-m1024-g1' --junitxml="$report" || status=$?
cd "$root"
python -u "$bench" diagnose
if (( status != 0 )); then
    echo "Pytest comparison failed. Skipping formal promotion."
    exit "$status"
fi
# pytest exits successfully when an unavailable native entry skips a case.
python - "$project/spec.json" "$report" <<'PY'
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

required = json.loads(Path(sys.argv[1]).read_text())["cases"]
passed = [case.attrib["name"] for case in ET.parse(sys.argv[2]).iter("testcase")
          if case.find("skipped") is None and case.find("failure") is None and case.find("error") is None]
missing = [key for key in required if not any(name.endswith(f"[mgbl_{key}]") for name in passed)]
if missing:
    raise SystemExit(f"Missing or skipped pytest comparisons: {missing}")
PY
python -u "$bench" freeze --if-needed
python -u "$bench" verify
