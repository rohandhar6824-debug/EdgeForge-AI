"""Reproduce issue #34150 on the CPU EP with an opt-in W8 custom operator."""

import argparse
import copy
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import probe
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh

DOMAIN = "ai.quantivraxis"
SHAPES = [(197, 768, 3072), (197, 3072, 768), (1, 768, 3072)]
MAX_DENSE_BYTES = 16 * 2**20


def fixture(rng, m, k, n):
    # Same seed, generation order and quantization as microsoft/onnxruntime#34150.
    w = rng.standard_normal((k, n)).astype(np.float32) * 0.02
    x = rng.standard_normal((m, k)).astype(np.float32)
    tiles = w.reshape(-1, 32, n)
    scale = np.maximum(np.max(np.abs(tiles), axis=1), 1e-8) / 127
    q = np.clip(np.rint(tiles / scale[:, None, :]) + 128, 0, 255).astype(np.uint8)
    dense = ((q.astype(np.float32) - 128) * scale[:, None, :]).reshape(k, n)
    return x, np.ascontiguousarray(q.transpose(2, 0, 1)), scale.T.flatten(), dense


def model(x, b, scales, level):
    m, k = x.shape
    n = b.shape[0]

    def spec(name, dims):
        return h.make_tensor_value_info(name, T.FLOAT, dims)

    if level is None:
        node = h.make_node("MatMul", ["A", "W"], ["Y"])
        inits = [nh.from_array(b, "W")]
        n = b.shape[1]
    else:
        node = h.make_node(
            "MatMulNBits",
            ["A", "B", "S"],
            ["Y"],
            domain="com.microsoft",
            K=k,
            N=n,
            bits=8,
            block_size=32,
            accuracy_level=level,
        )
        inits = [nh.from_array(b, "B"), nh.from_array(scales, "S")]
    g = h.make_graph([node], "w8", [spec("A", [m, k])], [spec("Y", [m, n])], inits)
    return h.make_model(
        g,
        ir_version=9,
        opset_imports=[h.make_opsetid("", 17), h.make_opsetid("com.microsoft", 1)],
    )


def adapt(original):
    """Convert a supported single-node fixture. Reject all other graphs unchanged."""
    g = original.graph
    if (
        len(g.node) != 1
        or len(g.input) != 1
        or len(g.output) != 1
        or len(g.initializer) != 2
        or g.sparse_initializer
        or g.value_info
        or original.functions
        or original.training_info
        or sorted((o.domain, o.version) for o in original.opset_import)
        != [("", 17), ("com.microsoft", 1)]
    ):
        raise ValueError("expected one fixed opset-17 W8 fixture")
    node = g.node[0]
    if (
        node.domain != "com.microsoft"
        or node.op_type != "MatMulNBits"
        or len(node.input) != 3
        or list(node.output) != [g.output[0].name]
        or node.input[0] != g.input[0].name
        or len({*node.input, *node.output}) != 4
    ):
        raise ValueError(
            "requires symmetric W8 with three distinct inputs and one output"
        )
    attrs = {a.name: h.get_attribute_value(a) for a in node.attribute}
    if (
        len(attrs) != len(node.attribute)
        or set(attrs) != {"bits", "block_size", "accuracy_level", "K", "N"}
        or any(type(v) is not int for v in attrs.values())
        or attrs["bits"] != 8
        or attrs["block_size"] != 32
        or attrs["accuracy_level"] not in (0, 1)
    ):
        raise ValueError("requires block 32, bits 8 and accuracy level 0 or 1")
    k, n = attrs["K"], attrs["N"]
    if not (
        0 < k <= 65536
        and 0 < n <= 65536
        and k % 32 == n % 4 == 0
        and 4 * k * n <= MAX_DENSE_BYTES
    ):
        raise ValueError("unsupported W8 geometry")

    def matrix(v, width):
        t = v.type.tensor_type
        dims = [d.dim_value for d in t.shape.dim]
        if t.elem_type != T.FLOAT or len(dims) != 2 or dims[1] != width or dims[0] <= 0:
            raise ValueError("expected static FP32 matrix")
        return dims[0]

    m = matrix(g.input[0], k)
    if m != matrix(g.output[0], n):
        raise ValueError("inconsistent output rows")
    tensors = {i.name: i for i in g.initializer}
    for name, typ, dims in [
        (node.input[1], T.UINT8, [n, k // 32, 32]),
        (node.input[2], T.FLOAT, [n * k // 32]),
    ]:
        t = tensors.get(name)
        if (
            t is None
            or t.data_type != typ
            or list(t.dims) != dims
            or t.data_location == T.EXTERNAL
            or t.external_data
        ):
            raise ValueError("expected inline packed initializer and flat scales")
        if not np.isfinite(nh.to_array(t)).all():
            raise ValueError("non-finite metadata")
    onnx.checker.check_model(original)
    result = copy.deepcopy(original)
    result.opset_import.append(h.make_opsetid(DOMAIN, 1))
    out = result.graph
    del out.node[:]
    if m == 1:
        out.node.append(h.make_node("W8Gemv", node.input, node.output, domain=DOMAIN))
    else:
        tmp = "qv_expanded"
        while tmp in [*node.input, *node.output]:
            tmp += "_"
        # The dynamic A dependency prevents offline folding of the expansion.
        out.node.append(h.make_node("W8Expand", node.input, [tmp], domain=DOMAIN))
        out.node.append(
            h.make_node("Gemm", [node.input[0], tmp], node.output, transB=1)
        )
    onnx.checker.check_model(result)
    return result


def session(graph, threads, lib=None):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    if lib is not None:
        so.register_custom_ops_library(str(lib))
    return ort.InferenceSession(
        graph.SerializeToString(), so, providers=["CPUExecutionProvider"]
    )


def sha(y):
    return hashlib.sha256(y.tobytes()).hexdigest()


def measure(graph, x, ref, threads, lib, warm, iterations):
    start = time.perf_counter_ns()
    s = session(graph, threads, lib)
    setup = (time.perf_counter_ns() - start) / 1e6
    feed = {"A": x}
    for _ in range(warm):
        first = s.run(None, feed)[0]
    times = []
    for _ in range(iterations):
        start = time.perf_counter_ns()
        y = s.run(None, feed)[0]
        times.append(time.perf_counter_ns() - start)
    if y.shape != ref.shape or not np.isfinite(y).all() or sha(y) != sha(first):
        raise AssertionError("shape, finiteness or repeatability failure")
    times.sort()
    return {
        "p50_ms": float(np.median(times)) / 1e6,
        "p95_ms": times[max(0, int(0.95 * iterations) - 1)] / 1e6,
        "setup_ms": setup,
        "normalized_max_error": float(
            np.abs(y - ref).max() / (np.abs(ref).max() + 1e-9)
        ),
        "hash": sha(y),
    }, y


def same_target(os_name, arch, cpu):
    return bool(
        os_name == "Windows"
        and arch.lower() in ("amd64", "x86_64")
        and "intel" in cpu.lower()
        and re.search(r"\bi5-9400F\b", cpu, re.IGNORECASE)
    )


def run(args):
    rng = np.random.default_rng(0)
    name = probe.cpu()
    report = {
        "os": platform.system(),
        "arch": platform.machine(),
        "processor": name,
        "logical_cpus": os.cpu_count(),
        "matches_reported_os_cpu": same_target(
            platform.system(), platform.machine(), name
        ),
        "ort": ort.__version__,
        "onnx": onnx.__version__,
        "numpy": np.__version__,
        "adapter_sha256": probe.digest(args.library),
        "patch_sha256": probe.digest(probe.ROOT / "portable-w8.patch"),
        "warmup": args.warmup,
        "iterations": args.iterations,
        "seed": 0,
        "method": "CPUExecutionProvider, custom operators alongside stock ORT, FP32 activations",
        "rows": [],
    }
    print(json.dumps(report), flush=True)
    for m, k, n in SHAPES:
        x, b, scales, dense = fixture(rng, m, k, n)
        ref = x @ dense
        stock = [model(x, b, scales, l) for l in (0, 1)]
        adapted = adapt(stock[0])
        if adapted.SerializeToString() != adapt(stock[1]).SerializeToString():
            raise AssertionError("level 0 and 1 candidate graphs must coincide")
        graphs = {
            "fp32": model(x, dense, None, None),
            "acc0": stock[0],
            "acc1": stock[1],
            "candidate": adapted,
        }
        for threads in (1, 6):
            row = {
                "mkn": [m, k, n],
                "threads": threads,
                "path": adapted.graph.node[0].op_type,
                "expanded_bytes": 0 if m == 1 else dense.nbytes,
                "packed_bytes": b.nbytes + scales.nbytes,
            }
            results = {}
            order = (
                list(graphs) if len(report["rows"]) % 2 == 0 else list(reversed(graphs))
            )
            for key in order:
                row[key], results[key] = measure(
                    graphs[key],
                    x,
                    ref,
                    threads,
                    args.library if key == "candidate" else None,
                    args.warmup,
                    args.iterations,
                )
            for key in ("acc0", "acc1"):
                row["speedup_vs_" + key] = (
                    row[key]["p50_ms"] / row["candidate"]["p50_ms"]
                )
                row["exact_vs_" + key] = row[key]["hash"] == row["candidate"]["hash"]
                row["max_abs_vs_" + key] = float(
                    np.abs(results[key] - results["candidate"]).max()
                )
            row["candidate_over_fp32"] = (
                row["candidate"]["p50_ms"] / row["fp32"]["p50_ms"]
            )
            report["rows"].append(row)
            print("W8_RESULT", json.dumps(row), flush=True)
            args.output.write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            if max(row[k]["normalized_max_error"] for k in graphs) > 1e-5 or not all(
                row["exact_vs_" + key] for key in ("acc0", "acc1")
            ):
                raise AssertionError(
                    "output differs from stock W8 or exceeds normalized error limit"
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--iterations", type=int, default=200)
    p.add_argument("--library", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    if min(args.warmup, args.iterations) < 1:
        p.error("positive warmup and iteration counts required")
    if args.library:
        run(args)
    else:
        # The worker exits before the parent removes its DLL on Windows.
        with tempfile.TemporaryDirectory() as tmp:
            lib = probe.build(Path(tmp), adapter=True)
            subprocess.run(
                [sys.executable, "-B", __file__, *sys.argv[1:], "--library", str(lib)],
                env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"),
                check=True,
            )


if __name__ == "__main__":
    main()
