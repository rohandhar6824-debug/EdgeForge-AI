"""Build the exact four-output kernel in isolation and compare scalar FP32 lanes."""

import argparse
import ctypes as ct
import hashlib
import json
import os
import platform
import random
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def generate(dest):
    patch = (ROOT / "portable-w8.patch").read_text()
    section = patch.split("+// BEGIN W8_GEMV_KERNEL\n")[1].split(
        "+// END W8_GEMV_KERNEL"
    )[0]
    if not all(line.startswith("+") for line in section.splitlines()):
        raise ValueError("Unexpected patch context")
    text = "\n".join(line[1:] for line in section.splitlines()) + "\n"
    (dest / "w8_generated.h").write_text(text, encoding="utf-8")


def build(dest, *, adapter=False):
    dest = dest.resolve()
    generate(dest)
    shutil.copyfile(ROOT / "probe.cc", dest / "probe.cc")
    if adapter:
        include = ROOT.parent / "v3" / "include"
        for header in (
            "onnxruntime_c_api.h",
            "onnxruntime_ep_c_api.h",
            "onnxruntime_error_code.h",
        ):
            shutil.copyfile(include / header, dest / header)
        shutil.copyfile(ROOT / "ort_ops.cc", dest / "ort_ops.cc")
    source = "ort_ops.cc" if adapter else "probe.cc"
    if os.name == "nt":
        lib = dest / "qvprobe.dll"
        args = [
            "cl.exe",
            "/nologo",
            "/EHsc",
            "/std:c++17",
            "/LD",
            "/O2",
            "/fp:strict",
            source,
            "/Fe:qvprobe.dll",
        ]
        if shutil.which("cl.exe") is None:
            vswhere = (
                Path(os.environ["ProgramFiles(x86)"])
                / "Microsoft Visual Studio/Installer/vswhere.exe"
            )
            home = subprocess.check_output(
                [
                    str(vswhere),
                    "-latest",
                    "-products",
                    "*",
                    "-requires",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                    "-property",
                    "installationPath",
                ],
                text=True,
            ).strip()
            if not home:
                raise RuntimeError("MSVC x64 build tools required")
            env = dict(
                os.environ, QV_VARS=str(Path(home) / "VC/Auxiliary/Build/vcvars64.bat")
            )
            (dest / "compile.cmd").write_text(
                '@echo off\ncall "%QV_VARS%" || exit /b 1\n' + " ".join(args) + "\n"
            )
            subprocess.run(
                ["cmd.exe", "/d", "/c", "compile.cmd"], cwd=dest, env=env, check=True
            )
        else:
            subprocess.run(args, cwd=dest, check=True)
    else:
        lib = dest / "qvprobe.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-shared",
                "-fPIC",
                "-O3",
                "-ffp-contract=off",
                source,
                "-o",
                lib,
            ],
            cwd=dest,
            check=True,
        )
    return lib


def cpu():
    if os.name == "nt":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return next(
        l.split(":", 1)[1].strip()
        for l in Path("/proc/cpuinfo").read_text().splitlines()
        if l.startswith("model name")
    )


def check(lib):
    rng = random.Random(34150)
    dll = ct.CDLL(str(lib))
    if not dll.qv_avx2():
        raise RuntimeError("AVX2 or OS vector state unavailable")
    fn = dll.qv_run
    fn.argtypes = [ct.c_void_p] * 6 + [ct.c_size_t] * 3
    fn.restype = ct.c_int
    f32 = lambda x: ct.c_float(x).value
    total = 0
    for bs in (16, 32, 64, 128, 256):
        for g in (1, 2, 3, 9, 17):
            k = g * bs
            for mask in range(16):
                pad = mask >> 2
                x = (ct.c_float * (k + pad))(
                    *(rng.uniform(-1, 1) for _ in range(k + pad))
                )
                w = (ct.c_ubyte * (4 * k + pad)).from_buffer_copy(
                    rng.randbytes(4 * k + pad)
                )
                scales = (ct.c_float * (4 * g))(
                    *(rng.uniform(-1, 1) for _ in range(4 * g))
                )
                z = (ct.c_ubyte * (4 * g)).from_buffer_copy(rng.randbytes(4 * g))
                bias = (ct.c_float * 4)(*(rng.uniform(-1, 1) for _ in range(4)))
                y = (ct.c_float * 6)(-77, 0, 0, 0, 0, 77)
                status = fn(
                    ct.byref(x, pad * 4),
                    ct.byref(w, pad),
                    scales,
                    z if mask & 1 else None,
                    bias if mask & 2 else None,
                    ct.byref(y, 4),
                    k,
                    4,
                    bs,
                )
                if status or y[0] != -77 or y[5] != 77:
                    raise ValueError("Unexpected status or output guard")
                for c in range(4):
                    lane = [0.0] * 8
                    for i in range(k):
                        j = c * g + i // bs
                        delta = w[pad + c * k + i] - (z[j] if mask & 1 else 128)
                        value = f32(delta * scales[j])
                        lane[i % 8] = f32(lane[i % 8] + f32(x[pad + i] * value))
                    left, right = [
                        f32(f32(f32(a + b) + d) + e)
                        for a, b, d, e in [lane[:4], lane[4:]]
                    ]
                    expected = f32(f32(left + right) + (bias[c] if mask & 2 else 0.0))
                    if struct.pack("f", y[c + 1]) != struct.pack("f", expected):
                        raise ValueError(
                            f"FP32 mismatch at block {bs}, groups {g}, mode {mask}, output {c}"
                        )
                total += 1
    return total


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--generate-only", action="store_true")
    a = p.parse_args()
    if a.generate_only:
        a.output.mkdir(parents=True, exist_ok=True)
        return generate(a.output)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
        lib = build(Path(temp))
        n = check(lib)
        result = {
            "os": platform.system(),
            "arch": platform.machine(),
            "processor": cpu(),
            "compiler": "MSVC" if os.name == "nt" else "GCC",
            "avx2": True,
            "test": "isolated kernel, no ORT session",
            "cases": n,
            "bitwise_outputs": 4 * n,
            "patch_sha256": digest(ROOT / "portable-w8.patch"),
            "binary_sha256": digest(lib),
        }
        print(json.dumps(result, indent=2))
        a.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
