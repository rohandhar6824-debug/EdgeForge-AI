#!/usr/bin/env bash
# The workbench contains lib/v2.so, lib/v3.so, and the prepared graphs.
set -euo pipefail
kit=$(cd "$(dirname "$0")" && pwd)
work=$(realpath "${1:?workspace}")
out=$(realpath -m "${2:?new results directory}")
lib="$work/lib"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=2 MALLOC_MMAP_THRESHOLD_=1048576
unset QV_TRACE
cd "$kit"
python -B paired.py "$lib" "$work/models" "$out"
python -B profile_memory.py "$lib" "$work/models" "$out/memory.json"
for v in v2 v3; do python -B operator_cases.py "$lib/$v.so" "$out/op-0-$v.json"; done
for v in v3 v2; do python -B operator_cases.py "$lib/$v.so" "$out/op-1-$v.json" --reverse; done
python -B correctness.py "$lib" "$out/correctness.json"
python -B sanitize.py "$work/src" > "$out/sanitizers.log"
python -B verify.py "$out" --save "$out/summary.json"
