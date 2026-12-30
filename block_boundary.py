"""One MatMulNBits operation. The two spare coordinates have zero weight in both outputs."""

import json
import platform

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh

ort.disable_telemetry_events()


def make(bits, level):
    # Two blocks per output. Unsigned storage uses the implicit midpoint as zero.
    q = np.full((2, 2, 128), 1 << (bits - 1), np.uint8)
    q[0, 0, 0] += 1
    q[1, 0, 1] += 3
    if bits == 4:
        q = q[..., ::2] | (q[..., 1::2] << 4)
    op = h.make_node(
        "MatMulNBits",
        ["X", "Q", "S"],
        ["Y"],
        domain="com.microsoft",
        K=256,
        N=2,
        bits=bits,
        block_size=128,
        accuracy_level=level,
    )
    graph = h.make_graph(
        [op],
        "block_boundary",
        [h.make_tensor_value_info("X", T.FLOAT, [1, 1, 256])],
        [h.make_tensor_value_info("Y", T.FLOAT, [1, 1, 2])],
        [nh.from_array(q, "Q"), nh.from_array(np.ones((2, 2), np.float32), "S")],
    )
    model = h.make_model(
        graph,
        ir_version=10,
        opset_imports=[h.make_opsetid("", 21), h.make_opsetid("com.microsoft", 1)],
    )
    onnx.checker.check_model(model)
    return model.SerializeToString()


def run():
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    rows = []
    for bits in (4, 8):
        for level in (0, 4):
            s = ort.InferenceSession(
                make(bits, level), options, providers=["CPUExecutionProvider"]
            )
            if s.get_providers() != ["CPUExecutionProvider"]:
                raise RuntimeError("unexpected provider")
            for peak in (None, 127, 128):
                x = np.zeros((1, 1, 256), np.float32)
                x[0, 0, :2] = [0.75, 0.375]
                if peak is not None:
                    x[0, 0, peak] = 127
                # Exact real arithmetic yields [0.75, 1.125] regardless of peak placement.
                y = s.run(["Y"], {"X": x})[0]
                if y.shape != (1, 1, 2) or not np.isfinite(y).all():
                    raise ValueError("invalid output")
                if level == 0:
                    np.testing.assert_allclose(
                        y.ravel(), [0.75, 1.125], atol=1e-6, rtol=0
                    )
                rows.append(
                    dict(
                        bits=bits,
                        level=level,
                        peak=peak,
                        output=y.ravel().tolist(),
                        winner=int(y.argmax()),
                    )
                )
    return dict(
        runtime=ort.__version__,
        onnx=onnx.__version__,
        numpy=np.__version__,
        machine=platform.machine(),
        os=platform.system(),
        provider=s.get_providers()[0],
        rows=rows,
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
