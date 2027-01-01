"""Measure fresh processes for one-token and long-prompt starts. Trace dispatch separately."""

import argparse
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

from binding import ROOT, Session, digest
from decode import PROMPTS, generate
from paired import ENV, KEYS, VERSIONS, memory


def single(lib, graph, mode):
    ids = PROMPTS["pilot"]["ids"]
    if mode == "short":
        ids = ids[:1]
    with Session(lib, graph, 2) as s:
        loaded = memory()
        rows = []
        for step in generate(s, ids, 4):
            rows.append({**step, **memory()})
        print(
            json.dumps(
                {
                    "library": digest(lib),
                    "graph": digest(graph),
                    "length": len(ids),
                    "loaded": loaded,
                    "steps": rows,
                }
            )
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lib", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--worker", choices=["short", "long"])
    a = p.parse_args()
    if a.worker:
        return single(a.lib, a.models, a.worker)
    result = {}
    for mode in ("short", "long"):
        observations = []
        for run in range(2):
            pair = {}
            for v in VERSIONS if run == 0 else VERSIONS[::-1]:
                env = dict(os.environ, **ENV)
                env.pop("QV_TRACE", None)
                cmd = [
                    sys.executable,
                    "-B",
                    ROOT / "profile_memory.py",
                    a.lib / f"{v}.so",
                    a.models / "level0.onnx",
                    a.output,
                    "--worker",
                    mode,
                ]
                pair[v] = json.loads(subprocess.check_output(cmd, env=env, text=True))
            for x, y in zip(pair["v2"]["steps"], pair["v3"]["steps"], strict=True):
                if any(x[k] != y[k] for k in KEYS):
                    raise ValueError("Memory test outputs differ")
            print(
                mode,
                run,
                "peak MiB",
                *[round(pair[v]["steps"][-1]["peak_kib"] / 1024, 2) for v in VERSIONS],
                flush=True,
            )
            observations.append(pair)
        result[mode] = observations

    trace = {}
    for level, mode in [(0, "long"), (0, "short"), (4, "long")]:
        cmd = [
            sys.executable,
            "-B",
            ROOT / "profile_memory.py",
            a.lib / "v3.so",
            a.models / f"level{level}.onnx",
            a.output,
            "--worker",
            mode,
        ]
        proc = subprocess.run(
            cmd, env=dict(os.environ, **ENV, QV_TRACE="1"), text=True, capture_output=True, check=True
        )
        counts = Counter(re.findall(r"MatMulNBits: W8 FP32 AVX2 GEMV, K=(\d+), N=(\d+)", proc.stderr))
        key = f"{mode}-{level}"
        trace[key] = [[int(k), int(n), c] for (k, n), c in sorted(counts.items())]
        print(key, "logged calls", sum(counts.values()), flush=True)
    result["trace"] = trace
    with a.output.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
