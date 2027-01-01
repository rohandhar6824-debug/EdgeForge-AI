"""Exercise both sides of the runtime dispatch with real one-node graphs."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from binding import digest
from correctness import configs, test_one


def cases():
    for case in configs():
        yield dict(case, panel=False)
    for level in range(4):
        for k, n, threads in [
            (32, 4, 1),
            (96, 12, 2),
            (768, 3072, 6),
            (768, 3072, 1),
            (3072, 768, 6),
            (128, 68, 3),
        ]:
            yield {
                "bs": 32,
                "k": k,
                "n": n,
                "m": 1,
                "bias": False,
                "zp": False,
                "threads": threads,
                "level": level,
                "dynamic": bool(level % 2),
                "fast": True,
                "panel": False,
            }
    for m, k, n, t in [
        (16, 128, 128, 1),
        (17, 256, 256, 2),
        (197, 768, 3072, 6),
        (197, 3072, 768, 6),
        (31, 384, 384, 3),
        (127, 128, 128, 1),
        (19, 2048, 2048, 4),
    ]:
        for level in range(4):
            yield {
                "bs": 32,
                "k": k,
                "n": n,
                "m": m,
                "bias": False,
                "zp": False,
                "threads": t,
                "level": level,
                "dynamic": bool(level),
                "fast": False,
                "panel": True,
            }
    base = {
        "bs": 32,
        "k": 256,
        "n": 256,
        "m": 31,
        "bias": False,
        "zp": False,
        "threads": 2,
        "level": 0,
        "dynamic": False,
        "fast": False,
        "panel": False,
    }
    for delta in (
        {"k": 255},
        {"k": 288},
        {"n": 240},
        {"n": 260},
        {"bs": 64},
        {"bs": 16},
        {"zp": True},
        {"bias": True},
        {"m": 15},
        {"m": 256},
        {"threads": 3},
        {"level": 4},
        {"k": 2176, "n": 2048},
    ):
        yield {**base, **delta}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lib", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--worker", action="store_true")
    a = p.parse_args()
    if a.worker:
        with tempfile.TemporaryDirectory() as temp:
            print(
                json.dumps(
                    [
                        test_one(a.lib, Path(temp) / "m.onnx", i, c)
                        for i, c in enumerate(cases())
                    ]
                )
            )
        return
    results = {}
    for v in ("v3", "v5"):
        lib = a.lib / (v + (".dll" if os.name == "nt" else ".so"))
        proc = subprocess.run(
            [sys.executable, "-B", __file__, lib, a.output, "--worker"],
            capture_output=True,
            check=False,
            text=True,
            env=dict(os.environ, QV_TRACE="1"),
        )
        if proc.returncode:
            raise RuntimeError(proc.stderr[-900:])
        rows = json.loads(proc.stdout)
        for i, r in enumerate(rows):
            log = proc.stderr.split(f"QV_BEGIN {i}\n")[1].split(f"QV_END {i}\n")[0]
            config = r["config"]
            special = bool(
                config["fast"]
                and config["bs"] == 32
                and not config["bias"]
                and not config["zp"]
            )
            count = log.count("MatMulNBits: symmetric W8 block32")
            if count != (2 if v == "v5" and special else 0):
                raise ValueError((v, i, "special dispatch", count))
            r["special_calls"] = count
            caller = log.count("MatMulNBits: W8 small row on caller")
            size = config["k"] * config["n"]
            expected = (
                2
                if (
                    special
                    and v == "v5"
                    and not os.getenv("QV_USE_DEFAULT_POOL")
                    and config["threads"] > 1
                    and size <= min(4194304, 524288 * config["threads"])
                )
                else 0
            )
            if caller != expected:
                raise ValueError((v, i, "caller", caller, expected))
            r["caller_calls"] = caller
            for name, label in [
                ("panel", "W8 AVX2 panel,"),
                ("fast", "W8 FP32 AVX2 GEMV,"),
            ]:
                count = log.count("MatMulNBits: " + label)
                expected = (
                    2 if r["config"][name] and (name == "fast" or v == "v5") else 0
                )
                if count != expected:
                    raise ValueError((v, i, name, count, expected))
                r[name + "_calls"] = count
        results[v] = {"library": digest(lib), "cases": rows}
    for i, (a0, b) in enumerate(
        zip(results["v3"]["cases"], results["v5"]["cases"], strict=True)
    ):
        if any(a0[key] != b[key] for key in ["config", "model_sha256", "records"]):
            raise ValueError(f"mismatch {i}")
    print(len(rows), "cases,", sum(r["panel_calls"] for r in rows), "panel calls")
    a.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
