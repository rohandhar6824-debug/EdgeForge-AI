"""Compile local Linux CPU operators without a runtime library dependency."""

import argparse
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent / "native"
FLAGS = [
    "-O3",
    "-std=c++17",
    "-ffp-contract=off",
    "-fno-fast-math",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-fPIC",
    "-shared",
]


def build(scalar=False):
    dst = "libparts_scalar.so" if scalar else "libparts.so"
    cmd = [
        os.getenv("CXX", "g++"),
        *FLAGS,
        *(["-DQUANTIVRAXIS_SCALAR"] if scalar else []),
        "parts.cc",
        "-o",
        dst + ".tmp",
    ]
    subprocess.run(cmd, cwd=HERE, check=True)
    (HERE / (dst + ".tmp")).replace(HERE / dst)
    print("Built", dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scalar", action="store_true")
    build(p.parse_args().scalar)
