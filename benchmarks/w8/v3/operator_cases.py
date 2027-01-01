"""Compare native CPU MatMulNBits and plain FP32 MatMul in separate one-node graphs."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh

from binding import Session, digest

# Exercise single-token and larger products. Include symmetric and explicit zero points.
SHAPES = [(1, 768, 3072), (197, 768, 3072), (197, 3072, 768)]


def make_graph(path, m, k, n, explicit):
    rng = np.random.default_rng(34150)
    w = rng.standard_normal((n, k // 32, 32), dtype=np.float32) * np.float32(0.02)
    a = rng.standard_normal((m, k), dtype=np.float32)
    s = np.maximum(np.abs(w).max(axis=2), np.float32(1e-8)) / np.float32(127)
    z = (
        rng.integers(115, 142, size=s.shape, dtype=np.uint8)
        if explicit
        else np.full(s.shape, 128, np.uint8)
    )
    codes = np.clip(np.rint(w / s[:, :, None]) + z[:, :, None], 0, 255).astype(np.uint8)
    reference = ((codes.astype(np.float32) - z[:, :, None]) * s[:, :, None]).reshape(n, k)
    tensors = {"B": codes, "scales": s.reshape(-1)}
    if explicit:
        tensors["zero_points"] = z.reshape(-1)
    op = h.make_node(
        "MatMulNBits",
        ["A", *tensors],
        ["Y"],
        domain="com.microsoft",
        accuracy_level=0,
        bits=8,
        block_size=32,
        K=k,
        N=n,
    )
    graph = h.make_graph(
        [op],
        "quantivraxis_one",
        [h.make_tensor_value_info("A", T.FLOAT, [m, k])],
        [h.make_tensor_value_info("Y", T.FLOAT, [m, n])],
        [nh.from_array(x, name) for name, x in tensors.items()],
    )
    model = h.make_model(
        graph, opset_imports=[h.make_opsetid("", 21), h.make_opsetid("com.microsoft", 1)], ir_version=10
    )
    path.write_bytes(model.SerializeToString())
    fp32 = path.with_name("fp32.onnx")
    plain = h.make_graph(
        [h.make_node("MatMul", ["A", "W"], ["Y"])],
        "quantivraxis_fp32",
        [h.make_tensor_value_info("A", T.FLOAT, [m, k])],
        [h.make_tensor_value_info("Y", T.FLOAT, [m, n])],
        [nh.from_array(np.ascontiguousarray(reference.T), "W")],
    )
    fp32.write_bytes(
        h.make_model(plain, opset_imports=[h.make_opsetid("", 21)], ir_version=10).SerializeToString()
    )
    return a, a @ reference.T, fp32


def trial(lib, path, threads, a, expected, iterations):
    y = np.empty_like(expected)
    samples = []
    output_hash = None
    with Session(lib, path, threads) as model:
        for i in range(8 + iterations):
            y.fill(np.nan)
            ns = model.run({"A": a}, {"Y": y})
            if not np.isfinite(y).all():
                raise ArithmeticError("Nonfinite result")
            value = hashlib.sha256(y).hexdigest()
            if output_hash is not None and output_hash != value:
                raise ValueError("Nondeterministic output")
            output_hash = value
            if i >= 8:
                samples.append(ns)
        rel = float(np.max(np.abs(y - expected)) / np.max(np.abs(expected)))
        if not rel < 1e-4:
            raise ArithmeticError(f"Mismatch with NumPy {rel}")
        return {
            "ort": model.version,
            "threads": threads,
            "graph_sha256": digest(path),
            "product_sha256": output_hash,
            "relative_max_error": rel,
            "ns": samples,
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("library", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--iterations", type=int, default=20)
    p.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    if not 1 <= args.iterations <= 200:
        p.error("Iterations must be in [1, 200]")
    rows = []
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "operator.onnx"
        cases = [(m, k, n, explicit) for m, k, n in SHAPES for explicit in (False, True)]
        for m, k, n, explicit in cases[::-1] if args.reverse else cases:
            a, expected, fp32 = make_graph(path, m, k, n, explicit)
            for t in [6, 1] if args.reverse else [1, 6]:
                jobs = [("w8", path), ("fp32", fp32)]
                pair = {
                    name: trial(args.library, file, t, a, expected, args.iterations)
                    for name, file in (jobs[::-1] if args.reverse else jobs)
                }
                row = pair["w8"]
                row["fp32"] = pair["fp32"]
                row.update(M=m, K=k, N=n, explicit=explicit)
                print(m, k, n, t, explicit, round(median(row["ns"]) / 1e6, 3), flush=True)
                rows.append(row)
    with args.out.open("x") as f:
        json.dump({"library_sha256": digest(args.library), "rows": rows}, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
