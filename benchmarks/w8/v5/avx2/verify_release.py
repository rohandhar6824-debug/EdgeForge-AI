"""Compare the AVX2/FMA3 test adapter against the unmodified 1.31.1 wheel."""

import argparse
import hashlib
import json
import os
import platform
import re
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper as h

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from fixture import cpu, fixture, model


def direct(x, b, s):
    # Internal fixture generator. Never rewrite arbitrary ONNX graphs.
    graph = model(x, b, s, 0)
    graph.opset_import.append(h.make_opsetid("ai.quantivraxis", 1))
    del graph.graph.node[:]
    op = "W8Gemv" if x.shape[0] == 1 else "W8Panels"
    graph.graph.node.append(
        h.make_node(op, ["A", "B", "S"], ["Y"], domain="ai.quantivraxis")
    )
    onnx.checker.check_model(graph)
    return graph


def measure(g, x, ref, threads, dll, warm, runs):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    if dll is not None:
        opts.register_custom_ops_library(str(dll))
    raw = g.SerializeToString()
    session = ort.InferenceSession(raw, opts, providers=["CPUExecutionProvider"])
    feed = {"A": x}
    for _ in range(warm):
        first = session.run(None, feed)[0]
    times = []
    for _ in range(runs):
        t = perf_counter_ns()
        y = session.run(None, feed)[0]
        times.append(perf_counter_ns() - t)
    if (
        y.shape != ref.shape
        or not np.isfinite(y).all()
        or y.tobytes() != first.tobytes()
    ):
        raise RuntimeError("unstable result")
    return {
        "p50_ms": median(times) / 1e6,
        "p95_ms": sorted(times)[max(0, int(0.95 * runs) - 1)] / 1e6,
        "norm_max": float(np.max(np.abs(y - ref)) / np.max(np.abs(ref))),
        "output": hashlib.sha256(y.tobytes()).hexdigest(),
        "graph": hashlib.sha256(raw).hexdigest(),
        "ns": times,
    }


def main():
    ort.disable_telemetry_events()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    if ort.__version__ != "1.31.1":
        raise RuntimeError("Use the pinned wheel")
    dll = ROOT / ("w8.dll" if os.name == "nt" else "w8.so")
    processor = cpu()
    exact = bool(
        os.name == "nt"
        and platform.machine().lower() in ("amd64", "x86_64")
        and "intel" in processor.lower()
        and re.search(r"\bi5-9400f\b", processor, re.IGNORECASE)
    )
    warm, runs = (2, 3) if args.quick else (30, 200)
    result = {
        "os": platform.system(),
        "cpu": processor,
        "machine": platform.machine(),
        "logical_cpus": os.cpu_count(),
        "os_cpu_name_match": exact,
        "onnx": onnx.__version__,
        "ort": ort.__version__,
        "numpy": np.__version__,
        "adapter_sha256": hashlib.sha256(dll.read_bytes()).hexdigest(),
        "seed": 0,
        "warmup": warm,
        "runs": runs,
        "method": "stock CPU EP vs separate AVX2/FMA3 custom operator",
        "rows": [],
    }
    print(result["os"], processor, "target name match", exact, flush=True)
    rng = np.random.default_rng(0)
    for m, k, n in [(197, 768, 3072), (197, 3072, 768), (1, 768, 3072)]:
        x, b, s, w = fixture(rng, m, k, n)
        ref = x @ w
        graphs = {
            "acc0": model(x, b, s, 0),
            "acc1": model(x, b, s, 1),
            "candidate": direct(x, b, s),
            "dense": model(x, w, None, None),
        }
        for t in (1, 6):
            row = {"shape": [m, k, n], "threads": t}
            for name in list(graphs) if t == 1 else list(reversed(graphs)):
                row[name] = measure(
                    graphs[name],
                    x,
                    ref,
                    t,
                    dll if name == "candidate" else None,
                    warm,
                    runs,
                )
            row["exact"] = (
                row["acc0"]["output"]
                == row["acc1"]["output"]
                == row["candidate"]["output"]
            )
            result["rows"].append(row)
            print(
                m,
                k,
                t,
                *(round(row[key]["p50_ms"], 4) for key in graphs),
                row["exact"],
                row["candidate"]["norm_max"],
                flush=True,
            )
            args.output.write_text(json.dumps(result, allow_nan=False) + "\n")
    if any(
        not r["exact"] or max(r[k]["norm_max"] for k in graphs) > 1e-5
        for r in result["rows"]
    ):
        raise ValueError("check raw output equality and error")


if __name__ == "__main__":
    main()
