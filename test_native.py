"""Operator parity. Run after building both default and forced-scalar libraries."""

import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h

from block_boundary import make
from extension import LIB, backend, register
from models import opt, ort
from residual import revise

SCALAR = LIB.with_name("libparts_scalar.so")


def part_session(op, rank, block=None, lib=LIB):
    attrs = {} if block is None else {"block": block}
    graph = h.make_graph(
        [h.make_node(op, ["x"], ["y"], domain="ai.quantivraxis", **attrs)],
        "parts",
        [h.make_tensor_value_info("x", T.FLOAT, [None] * rank)],
        [h.make_tensor_value_info("y", T.FLOAT, [None] * rank)],
    )
    m = h.make_model(
        graph,
        ir_version=10,
        opset_imports=[h.make_opsetid("", 21), h.make_opsetid("ai.quantivraxis", 1)],
    )
    o = register(opt(), lib)
    o.log_severity_level = 4
    return ort.InferenceSession(
        m.SerializeToString(), o, providers=["CPUExecutionProvider"]
    )


def expected(x, block):
    a = x.reshape(-1, block)
    step = np.abs(a).max(axis=1, keepdims=True) / np.float32(127)
    step[step == 0] = 1
    high = (np.rint(a / step) * step).reshape(x.shape)
    return np.concatenate([high, x - high], axis=0)


class Operators(unittest.TestCase):
    def test_backend(self):
        self.assertEqual(backend(SCALAR), "scalar")
        self.assertIn(backend(), ("scalar", "avx2"))

    def test_pack_and_sum(self):
        rnd = np.random.default_rng(154)
        for b in [32, 128]:
            for shape in [(3, b * 2), (1, 1, b), (2, 17, 3 * b)]:
                raw = rnd.normal(size=shape).astype("f")
                tied = raw.copy()
                # Half steps test ties to even and a zero block checks the safe divisor.
                tied.flat[:8] = [127, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, -0.0]
                for lib in (LIB, SCALAR):
                    pack = part_session("PackParts", len(shape), b, lib)
                    join = part_session("SumParts", len(shape), None, lib)
                    for x in [
                        np.zeros_like(raw),
                        tied,
                        raw,
                        raw * 2**-60,
                        raw * 2.0**60,
                    ]:
                        y = pack.run(None, {"x": x})[0]
                        self.assertEqual(y.tobytes(), expected(x, b).tobytes())
                        z = join.run(None, {"x": y})[0]
                        a, r = np.split(y, 2, axis=0)
                        self.assertEqual(z.tobytes(), (a + r).tobytes())

    def test_invalid_shapes(self):
        for op, b, shape in [
            ("PackParts", 32, (2, 48)),
            ("PackParts", 128, (128,)),
            ("SumParts", None, (3, 128)),
            ("PackParts", 32, (0, 32)),
        ]:
            s = part_session(op, len(shape), b)
            with self.assertRaisesRegex(
                Exception, "incomplete feature|rank 2|even packed|invalid or oversized"
            ):
                s.run(None, {"x": np.zeros(shape, "f")})

    def test_bad_block(self):
        with self.assertRaisesRegex(Exception, "32 or 128"):
            part_session("PackParts", 2, 64)

    def test_same_session_threads(self):
        s = part_session("PackParts", 3, 32)
        rng = np.random.default_rng(5)
        xs = [rng.standard_normal((1, j, 576), dtype="f") for j in range(1, 14)]
        with ThreadPoolExecutor(4) as pool:
            results = pool.map(lambda x: s.run(None, {"x": x})[0], xs)
            for x, y in zip(xs, results, strict=True):
                self.assertEqual(y.tobytes(), expected(x, 32).tobytes())

    def test_quantized_pipeline(self):
        for bits in (4, 8):
            for version in (14, 21):
                outputs = []
                for mode in ("residual", "native"):
                    m = onnx.load_from_string(make(bits, 4))
                    m.opset_import[0].version = version
                    prev = [v.SerializeToString() for v in m.graph.initializer]
                    counts = revise(m, mode)
                    self.assertEqual(
                        counts, {"level0": 0, "level4": 1, "split_inputs": 1}
                    )
                    self.assertEqual(
                        [v.SerializeToString() for v in m.graph.initializer][:2], prev
                    )
                    onnx.checker.check_model(m)
                    options = opt() if mode == "residual" else register(opt())
                    s = ort.InferenceSession(
                        m.SerializeToString(),
                        options,
                        providers=["CPUExecutionProvider"],
                    )
                    rows = []
                    for pos in (0, 127, 128, 255):
                        x = np.zeros((1, 1, 256), np.float32)
                        x[0, 0, :2] = [0.75, 0.375]
                        if pos:
                            x[0, 0, pos] = 127
                        rows.append(s.run(None, {"X": x})[0].tobytes())
                    outputs.append(rows)
                self.assertEqual(*outputs)

    def test_repeated_rewrite(self):
        m = onnx.load_from_string(make(4, 4))
        revise(m, "native")
        with self.assertRaises(ValueError):
            revise(m, "native")

    def test_missing_library(self):
        with self.assertRaises(FileNotFoundError):
            register(opt(), LIB.with_name("absent.so"))
