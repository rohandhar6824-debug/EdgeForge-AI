"""Inspect kernel dispatch and exact products for varied shapes, bias and changing inputs."""

import hashlib
import sys

import numpy as np
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh

from binding import Session, digest


def configs():
    for bs in [16, 32, 64, 128, 256, 512]:
        for j in range(8):
            yield {
                "bs": bs,
                "k": bs * (1 if j % 2 else 3),
                "n": [4, 8, 12, 36, 60, 100, 128, 1024][j],
                "m": 1,
                "bias": bool(j & 1),
                "zp": bool(j & 2),
                "threads": (1 if j < 4 else 3),
                "level": j % 4,
                "dynamic": bool(j & 4),
                "fast": True,
            }
    for j, (m, k, n, level) in enumerate(
        [
            (1, 96, 3, 0),
            (1, 96, 5, 0),
            (1, 96, 10, 1),
            (1, 33, 16, 0),
            (1, 95, 16, 0),
            (1, 31, 8, 1),
            (1, 1, 4, 0),
            (2, 96, 20, 0),
            (17, 96, 12, 0),
            (1, 128, 32, 4),
            (1, 512, 32, 4),
        ]
    ):
        yield {
            "bs": 32,
            "k": k,
            "n": n,
            "m": m,
            "bias": bool(j % 2),
            "zp": bool(j % 3),
            "threads": (1 if j % 2 else 2),
            "level": level,
            "dynamic": False,
            "fast": False,
        }


def test_one(lib, file, i, case):
    rng = np.random.default_rng(701 + i)
    bs, k, n, m = [case[a] for a in ("bs", "k", "n", "m")]
    blocks = (k + bs - 1) // bs
    codes = rng.integers(0, 256, size=(n, blocks, bs), dtype=np.uint8)
    codes[0, 0, :3] = [0, 128, 255]
    scales = rng.uniform(-0.022, 0.031, size=(n, blocks)).astype(np.float32)
    scales[0, 0] = 0
    z = (
        rng.integers(0, 256, size=(n, blocks), dtype=np.uint8)
        if case["zp"]
        else np.full((n, blocks), 128, dtype=np.uint8)
    )
    bias = (
        rng.standard_normal(n, dtype=np.float32)
        if case["bias"]
        else np.zeros(n, np.float32)
    )
    x = rng.standard_normal((m, k), dtype=np.float32)
    params = {"B": codes, "S": scales}
    if case["zp"]:
        params["Z"] = z
    if case["bias"]:
        params["bias"] = bias
    inputs = ["X", "B", "S", "Z" if case["zp"] else ""]
    if case["bias"]:
        inputs.extend(["", "bias"])
    op = h.make_node(
        "MatMulNBits",
        inputs,
        ["Y"],
        domain="com.microsoft",
        accuracy_level=case["level"],
        K=k,
        N=n,
        bits=8,
        block_size=bs,
    )
    graph_inputs = [h.make_tensor_value_info("X", T.FLOAT, [m, k])]
    feed = {"X": x}
    initializers = []
    for name, arr in params.items():
        if name == "B" and case["dynamic"]:
            graph_inputs.append(h.make_tensor_value_info(name, T.UINT8, arr.shape))
            feed[name] = arr
        else:
            initializers.append(nh.from_array(arr, name))
    graph = h.make_graph(
        [op],
        "dispatch",
        graph_inputs,
        [h.make_tensor_value_info("Y", T.FLOAT, [m, n])],
        initializers,
    )
    model = h.make_model(
        graph,
        opset_imports=[h.make_opsetid("", 21), h.make_opsetid("com.microsoft", 1)],
        ir_version=10,
    )
    file.write_bytes(model.SerializeToString())
    records = []
    print(f"QV_BEGIN {i}", file=sys.stderr, flush=True)
    with Session(lib, file, case["threads"]) as session:
        for turn in range(2):
            if turn:
                if case["dynamic"]:
                    np.bitwise_xor(codes, np.uint8(0xBF), out=codes)
                else:
                    x[:] = rng.standard_normal(x.shape, dtype=np.float32)
            guarded = np.full(m * n + 16, -23571.25, np.float32)
            y = guarded[8:-8].reshape(m, n)
            y.fill(np.nan)
            session.run(feed, {"Y": y})
            if (
                not np.isfinite(y).all()
                or np.any(guarded[:8] != -23571.25)
                or np.any(guarded[-8:] != -23571.25)
            ):
                raise ArithmeticError(f"Invalid output or guard in {i}")
            exact = (
                (codes.astype(np.float32) - z[:, :, None]) * scales[:, :, None]
            ).reshape(n, -1)[:, :k]
            reference = x.astype(np.float64) @ exact.astype(np.float64).T + bias
            err = float(
                np.max(np.abs(y - reference))
                / max(1.0, float(np.max(np.abs(reference))))
            )
            if case["level"] != 4 and err >= 1e-4:
                raise ArithmeticError(f"Unexpected numerical error {i} {err}")
            records.append({"hash": hashlib.sha256(y).hexdigest(), "scaled_error": err})
    print(f"QV_END {i}", file=sys.stderr, flush=True)
    return {"config": case, "model_sha256": digest(file), "records": records}
