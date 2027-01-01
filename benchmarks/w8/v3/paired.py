"""Matched native ONNX Runtime sessions. Only one worker executes at a time."""

import argparse
import json
import multiprocessing as mp
import os
import platform
import resource
import statistics
from pathlib import Path

import numpy as np

from binding import ROOT, Session, digest
from decode import PROMPTS, generate

ENV = {
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MALLOC_ARENA_MAX": "2",
    "MALLOC_MMAP_THRESHOLD_": "1048576",
}
KEYS = ("id", "logits_sha256", "kv_sha256")
VERSIONS = ("v2", "v3")


def memory():
    values = {
        k: int(s.split()[0])
        for k, s in (
            l.split(":", 1)
            for l in Path("/proc/self/status").read_text().splitlines()
            if l.startswith(("VmHWM:", "VmRSS:"))
        )
    }
    return {
        "rss_kib": values["VmRSS"],
        "peak_kib": values["VmHWM"],
        "resource_peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


def worker(lib, graph, pipe):
    try:
        with Session(lib, graph, 2) as session:
            initial = memory()
            list(generate(session, PROMPTS["pilot"]["ids"], 2))
            pipe.send(
                {
                    "ort": session.version,
                    "library": digest(lib),
                    "graph": digest(graph),
                    "loaded": initial,
                    "warm": memory(),
                }
            )
            while True:
                name = pipe.recv()
                if name is None:
                    break
                stream = generate(session, PROMPTS[name]["ids"], 32)
                for _ in range(32):
                    if pipe.recv() != "go":
                        raise ValueError("Unexpected order")
                    pipe.send(next(stream))
                del stream
                pipe.send(memory())
    finally:
        pipe.close()


def one_level(libs, models, out, level):
    ctx = mp.get_context("spawn")
    pipes = {}
    jobs = {}
    metadata = {}
    try:
        for v in VERSIONS:
            left, right = ctx.Pipe()
            proc = ctx.Process(
                target=worker, args=(libs / f"{v}.so", models / f"level{level}.onnx", right)
            )
            proc.start()
            right.close()
            jobs[v] = proc
            pipes[v] = left
            metadata[v] = left.recv()
        for index, name in enumerate(PROMPTS):
            order = VERSIONS if (index + level // 4) % 2 == 0 else VERSIONS[::-1]
            for v in order:
                pipes[v].send(name)
            rows = {v: [] for v in VERSIONS}
            for step in range(32):
                for v in order if step % 2 == 0 else order[::-1]:
                    pipes[v].send("go")
                    rows[v].append(pipes[v].recv())
                for key in KEYS:
                    if rows["v2"][-1][key] != rows["v3"][-1][key]:
                        raise ArithmeticError(f"{level} {name} step {step + 1} mismatch in {key}")
            report = {
                "level": level,
                "threads": 2,
                "prompt": name,
                "first": order[0],
                "metadata": metadata,
                "end_memory": {v: pipes[v].recv() for v in VERSIONS},
                "records": rows,
            }
            with (out / f"{name}-{level}.json").open("x") as f:
                json.dump(report, f, indent=2)
                f.write("\n")
            med = [statistics.median(r["ns"] for r in rows[v][1:]) / 1e6 for v in VERSIONS]
            print(
                level,
                name,
                "32/32 matched",
                *[round(t, 2) for t in med],
                "ratio",
                round(med[0] / med[1], 3),
                flush=True,
            )
        for conn in pipes.values():
            conn.send(None)
        for proc in jobs.values():
            proc.join()
            if proc.exitcode != 0:
                raise RuntimeError("worker failed")
    finally:
        for conn in pipes.values():
            conn.close()
        for proc in jobs.values():
            if proc.is_alive():
                proc.terminate()
            proc.join()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lib", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    os.environ.update(ENV)
    os.environ.pop("QV_TRACE", None)
    manifest = json.loads((a.models / "model.json").read_text())
    for f, sha in manifest["files"].items():
        if digest(a.models / f) != sha:
            raise ValueError(f"Model changed: {f}")
    cpu = dict(
        line.split(":", 1)
        for line in Path("/proc/cpuinfo").read_text().split("\n\n")[0].splitlines()
        if ":" in line
    )
    cpu = {key.strip(): val.strip() for key, val in cpu.items()}
    host = {
        "cpu": cpu["model name"],
        "simd": [x for x in cpu["flags"].split() if x.startswith("avx")],
        "affinity": sorted(os.sched_getaffinity(0)),
        "platform": platform.system(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "models": manifest,
        "runner": digest(ROOT / "runner.so"),
        "env": ENV,
        "prompts": digest(ROOT / "prompts.json"),
        "libraries": {v: digest(a.lib / f"{v}.so") for v in VERSIONS},
    }
    if host["libraries"]["v2"] == host["libraries"]["v3"]:
        raise ValueError("Identical binaries")
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "host.json").write_text(json.dumps(host, indent=2) + "\n")
    for level in (0, 4):
        one_level(a.lib, a.models, a.out, level)


if __name__ == "__main__":
    main()
