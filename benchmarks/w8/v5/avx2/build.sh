#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
python3 generate.py "$tmp"
g++ -fPIC -c x86_64/SgemmKernelFma3.S -o "$tmp/fma.o"
g++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared -fvisibility=hidden -Iinclude -I"$tmp" op.cc "$tmp/fma.o" -Wl,-z,defs,-Bsymbolic -o w8.so
