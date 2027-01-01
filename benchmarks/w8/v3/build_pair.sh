#!/usr/bin/env bash
# Start with the 2.0 MLAS patch applied in a dedicated extraction.
set -euo pipefail
kit=$(cd "$(dirname "$0")" && pwd)
src=$(realpath "${1:?source}")
build=$(realpath "${2:?configured build}")
libs=$(realpath -m "${3:?new output directory}")
op=onnxruntime/contrib_ops/cpu/quantization/matmul_nbits.cc
check_blob() { test "$(git hash-object "$src/$op")" = "$1"; }
compile() { cmake --build "$build" --target onnxruntime --parallel "${JOBS:-4}"; }
check_blob 553b625364fd715429c94c9c1aa3405c4d2e31d9
test "$(git hash-object "$src/onnxruntime/core/mlas/lib/q4_dq.cpp")" = ccefb431479aa7c8e67b6833da00605329b2e2fa
git -C "$src" apply --no-index --check --whitespace=error "$kit/fused-w8.patch"
mkdir "$libs"
compile
cp -L "$build/libonnxruntime.so" "$libs/v2.so"
git -C "$src" apply --no-index --whitespace=error "$kit/fused-w8.patch"
check_blob 0cd25a76dcb4253465c838dd8b7bc641df5c00b2
compile
cp -L "$build/libonnxruntime.so" "$libs/v3.so"
(cd "$libs" && sha256sum v2.so v3.so)
