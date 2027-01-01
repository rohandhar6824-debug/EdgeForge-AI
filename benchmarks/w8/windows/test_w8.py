"""Guard against silently testing the wrong graph or processor."""

import copy
import unittest

import numpy as np
import onnx
from benchmark import adapt, fixture, model, same_target


class TestFixtures(unittest.TestCase):
    def setUp(self):
        x, b, s, _ = fixture(np.random.default_rng(11), 1, 64, 8)
        self.graph = model(x, b, s, 0)

    def test_routes(self):
        for m, expected in [(1, ["W8Gemv"]), (7, ["W8Expand", "Gemm"])]:
            x, b, s, _ = fixture(np.random.default_rng(11), m, 64, 8)
            for level in (0, 1):
                original = model(x, b, s, level)
                raw = original.SerializeToString()
                graph = adapt(original)
                self.assertEqual([n.op_type for n in graph.graph.node], expected)
                self.assertEqual(raw, original.SerializeToString())
                self.assertEqual(graph.graph.initializer, original.graph.initializer)

    def test_wrong_attributes(self):
        for key, val in [
            ("bits", 4),
            ("block_size", 16),
            ("accuracy_level", 4),
            ("K", 63),
            ("N", 7),
            ("N", 65536),
            ("K", 65536),
        ]:
            g = copy.deepcopy(self.graph)
            next(a for a in g.graph.node[0].attribute if a.name == key).i = val
            with self.assertRaises(ValueError):
                adapt(g)

    def test_unhandled_inputs(self):
        for mode in (
            "zeros",
            "bias",
            "override",
            "dynamic",
            "flat",
            "scale_type",
            "extra_op",
            "wrong_domain",
            "external",
            "nan",
        ):
            g = copy.deepcopy(self.graph)
            graph = g.graph
            node = graph.node[0]
            if mode == "zeros":
                node.input.append("Z")
            elif mode == "bias":
                node.input.extend(["", "", "bias"])
            elif mode == "override":
                graph.input.append(
                    onnx.helper.make_tensor_value_info(
                        "B", onnx.TensorProto.UINT8, [8, 2, 32]
                    )
                )
            elif mode == "dynamic":
                graph.input[0].type.tensor_type.shape.dim[0].dim_param = "batch"
            elif mode == "flat":
                graph.initializer[1].dims[0] = 8
            elif mode == "scale_type":
                graph.initializer[1].data_type = onnx.TensorProto.FLOAT16
            elif mode == "extra_op":
                graph.node.append(node)
            elif mode == "wrong_domain":
                node.domain = "other"
            elif mode == "external":
                graph.initializer[0].data_location = onnx.TensorProto.EXTERNAL
            else:
                graph.initializer[1].CopyFrom(
                    onnx.numpy_helper.from_array(np.full(16, np.nan, np.float32), "S")
                )
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                adapt(g)

    def test_os_cpu_name(self):
        name = "Intel(R) Core(TM) i5-9400F CPU @ 2.90GHz"
        self.assertTrue(same_target("Windows", "AMD64", name))
        for case in [
            ("Linux", "x86_64", name),
            ("Windows", "AMD64", name.replace("9400F", "9400")),
            ("Windows", "AMD64", "AMD EPYC 7763"),
            ("Windows", "AMD64", "Intel Xeon"),
            ("Windows", "arm64", name),
        ]:
            self.assertFalse(same_target(*case))
