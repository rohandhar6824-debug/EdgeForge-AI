#!/usr/bin/env bash
set -eu
kit=$(cd "$(dirname "$0")" && pwd)
obj=$(find "$1" -name SgemmKernelFma3.S.o -print -quit)
test -f "$obj"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
python3 "$kit/extract.py" "$tmp/extracted.h"
g++ -std=c++17 -O2 -fno-omit-frame-pointer -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all -no-pie -I"$tmp" "$kit/fma_check.cc" "$obj" -o "$tmp/check"
"$tmp/check"
