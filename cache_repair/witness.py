"""Two-score MatMulNBits example with a closed-form baseline and a block boundary control."""

import json
import platform

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh


def make(bits, size, level):
    # The implicit zero point is 2**(bits-1). Scales are exactly one.
    q = np.full((2, 2, size), 1 << (bits - 1), np.uint8)
    q[0, 0, 0] += 1
    q[1, 0, 1] += 3
    if bits == 4:
        q = q[..., ::2] | (q[..., 1::2] << 4)
    node = h.make_node(
        "MatMulNBits",
        ["a", "w", "s"],
        ["scores"],
        domain="com.microsoft",
        K=2 * size,
        N=2,
        bits=bits,
        block_size=size,
        accuracy_level=level,
    )
    graph = h.make_graph(
        [node],
        "boundary",
        [h.make_tensor_value_info("a", T.FLOAT, [1, 2 * size])],
        [h.make_tensor_value_info("scores", T.FLOAT, [1, 2])],
        [nh.from_array(q, "w"), nh.from_array(np.ones((2, 2), np.float32), "s")],
    )
    model = h.make_model(
        graph, ir_version=10, opset_imports=[h.make_opsetid("", 21), h.make_opsetid("com.microsoft", 1)]
    )
    onnx.checker.check_model(model)
    return model.SerializeToString()


def run():
    ort.disable_telemetry_events()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    rows = []
    for bits in (4, 8):
        for size in (32, 128):
            for level in range(5):
                s = ort.InferenceSession(
                    make(bits, size, level), opts, providers=["CPUExecutionProvider"]
                )
                if s.get_providers() != ["CPUExecutionProvider"]:
                    raise ValueError("provider mismatch")
                for case, peak in (("none", None), ("inside", size - 1), ("outside", size)):
                    x = np.zeros((1, size * 2), dtype=np.float32)
                    x[0, :2] = (0.75, 0.375)
                    if peak is not None:
                        x[0, peak] = 127
                    y = s.run(None, {"a": x})[0].ravel()
                    if not np.isfinite(y).all() or y.size != 2:
                        raise ValueError("invalid scores")
                    baseline = [float(x[0, 0]), 3 * float(x[0, 1])]
                    if level == 0:
                        np.testing.assert_allclose(y, baseline, rtol=0, atol=1e-6)
                    rows.append(
                        {
                            "bits": bits,
                            "block": size,
                            "level": level,
                            "peak": case,
                            "scores": y.tolist(),
                            "winner": int(y.argmax()),
                        }
                    )
    return {"runtime": ort.__version__, "cpu": platform.machine(), "rows": rows}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
