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
bench=.tilelang-harness/mgroupgemm-fp8/bench.py
exec > >(tee "$root/fp8-$(date +%Y%m%d-%H%M%S).log") 2>&1
if ! python -c "import tilelang; import tilelang_deepgemm_heuristics"; then
    python build_heuristics.py build_ext --inplace
fi
python -m pytest --confcutdir=. -sv -rs test_fp8_schedule.py
status=0
PERF_ASSERT_FASTER=1 python -m pytest --confcutdir=. -sv -rs test_mgroupgemm_baseline.py \
    -k 'fp8-m8k-g8 or fp8-m1024-g1' || status=$?
cd "$root"
python -u "$bench" diagnose
if (( status != 0 )); then
    echo "Pytest comparison failed. Skipping formal promotion."
    exit "$status"
fi
if [[ ! -f .tilelang-harness/mgroupgemm-fp8/baseline.json ]]; then
    python -u "$bench" freeze
fi
python -u "$bench" verify
