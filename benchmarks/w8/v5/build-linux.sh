#!/usr/bin/env bash
# Run on a disposable, clean, configured CPU-only Release build.
set -euo pipefail
kit=$(cd "$(dirname "$0")" && pwd)
src=$(realpath "${1:?source tree}")
build=$(realpath "${2:?configured cmake build}")
out=$(realpath -m "${3:?new library directory}")
test "$(git -C "$src" rev-parse HEAD)" = bdba4a48782f90113e9588cc4894905dac774369
git -C "$src" diff --quiet HEAD --
git -C "$src" apply --check --whitespace=error "$kit/combined.patch"
mkdir "$out"
compile() {
    cmake --build "$build" --target onnxruntime --parallel "${JOBS:-4}"
    cp -L "$build/libonnxruntime.so" "$out/$1.so"
}
compile stock
git -C "$src" apply --whitespace=error "$kit/stream-w8.patch"
git -C "$src" apply --whitespace=error "$kit/portable-w8.patch"
compile v3
git -C "$src" apply --whitespace=error "$kit/panel-w8.patch"
compile v4
git -C "$src" apply --whitespace=error "$kit/row.patch"
compile v5
cd "$kit"
g++ -std=c++17 -O2 -shared -fPIC -Iinclude runner.cc -ldl -o runner.so
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=2 MALLOC_MMAP_THRESHOLD_=1048576
unset QV_USE_DEFAULT_POOL
python -B guards.py "$out" "$out/guards.json"
python -B repeat.py "$out" "$out/repeat.json"
export QV_USE_DEFAULT_POOL=1
python -B guards.py "$out" "$out/guards-default.json"
python -B compare.py "$out" "$out/cpu.json"
python -B default_rows.py "$out" "$out/default-rows.json"
python -B interleave.py "$out" "$out/interleaved.json"
python -B audit.py "$out/cpu.json" "$out/guards.json"
