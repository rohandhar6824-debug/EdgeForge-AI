"""Generate the issue graph with the original random seed and quantization order."""

import os
from pathlib import Path

import numpy as np
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh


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
