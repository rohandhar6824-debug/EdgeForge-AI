#!/usr/bin/env bash
# Linux x86-64, CMake 3.31, Ninja. Run from a fresh output workspace.
set -eu
src="$(realpath "${1:?source directory}")"
out="${2:?build directory}"
cmake -S "$src/cmake" -B "$out" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -Donnxruntime_BUILD_UNIT_TESTS=ON \
  -Donnxruntime_BUILD_SHARED_LIB=ON -Donnxruntime_USE_MIMALLOC=OFF \
  -Donnxruntime_USE_XNNPACK=OFF -Donnxruntime_ENABLE_PYTHON=OFF \
  -Donnxruntime_ENABLE_LTO=OFF -Donnxruntime_ENABLE_CPUINFO=ON \
  -Donnxruntime_RUN_ONNX_TESTS=OFF -Donnxruntime_GENERATE_EP_OP_CONFORMANCE_TEST_CASES=OFF \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON "${@:3}"
