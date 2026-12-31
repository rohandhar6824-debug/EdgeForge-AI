"""Experimental two-part activation input for the specific unbiased FP32 graphs in this study.

In place, before creating a CPU session. This is a manual experiment, not a general optimizer.
"""

import copy

import numpy as np
from onnx import helper as h
from onnx import numpy_helper as nh


def revise(m, variant):
    """Leave all quantized weight tensors in place. Return an audit of level choices."""
    if variant not in (
        "level0",
        "level4",
        "protect8",
        "protect4",
        "residual",
        "third",
        "native",
    ):
        raise ValueError(variant)
    opset = next(o.version for o in m.opset_import if o.domain == "")
    if opset not in (14, 21):
        raise ValueError("Only opsets 14 and 21 were checked")
    inputs = {}
    nodes = []
    counts = {"level0": 0, "level4": 0, "split_inputs": 0}
    reserved = (
        [i.name for i in m.graph.initializer]
        + [o for n in m.graph.node for o in n.output]
        + [i.name for i in m.graph.input]
    )
    if any(name.startswith("ef9_") for name in reserved):
        raise ValueError("namespace collision")

    def const(name, value, dtype):
        m.graph.initializer.append(nh.from_array(np.asarray(value, dtype=dtype), name))
        return name

    def add(op, args, ident, **attrs):
        nodes.append(h.make_node(op, args, [ident], name=ident, **attrs))
        return ident

    if variant in ("residual", "third"):
        if opset >= 18:
            const("ef9_axis", [-1], np.int64)
        const("ef9_range", 127, np.float32)
        const("ef9_zero", 0, np.float32)
        const("ef9_one", 1, np.float32)

    if variant == "native":
        if any(v.domain == "ai.quantivraxis" for v in m.opset_import):
            raise ValueError("domain collision")
        m.opset_import.append(h.make_opsetid("ai.quantivraxis", 1))

    def split(x, block, p):
        shape = add("Shape", [x], p + "shape")
        size = const(p + "dims", [-1, block], np.int64)
        a = add("Reshape", [x, size], p + "blocks")
        abs_a = add("Abs", [a], p + "abs")
        if opset >= 18:
            peak = add("ReduceMax", [abs_a, "ef9_axis"], p + "peak", keepdims=1)
        else:
            peak = add("ReduceMax", [abs_a], p + "peak", axes=[-1], keepdims=1)
        raw = add("Div", [peak, "ef9_range"], p + "raw")
        valid = add("Greater", [raw, "ef9_zero"], p + "valid")
        step = add("Where", [valid, raw, "ef9_one"], p + "step")
        ratios = add("Div", [a, step], p + "ratios")
        rounded = add("Round", [ratios], p + "round")
        quant = add("Mul", [rounded, step], p + "hi")
        high = add("Reshape", [quant, shape], p + "primary")
        low = add("Sub", [x, high], p + "residual")
        return high, low

    def pair(x, block):
        if (x, block) in inputs:
            return inputs[x, block]
        p = f"ef9_x{len(inputs)}_"
        if variant == "native":
            if block not in (32, 128):
                raise ValueError("unverified block size")
            packed = add(
                "PackParts", [x], p + "pair", domain="ai.quantivraxis", block=block
            )
            inputs[x, block] = packed
            return packed
        high, low = split(x, block, p)
        parts = [high, low]
        if variant == "third":
            mid, tail = split(low, block, p + "tail_")
            parts = [high, mid, tail]
        both = add("Concat", parts, p + "pair", axis=0)
        inputs[x, block] = both
        return both

    for original in m.graph.node:
        n = copy.deepcopy(original)
        if n.domain != "com.microsoft" or n.op_type != "MatMulNBits":
            nodes.append(n)
            continue
        a = {p.name: p.i for p in n.attribute}
        if (
            len(n.input) not in (3, 4)
            or len(n.output) != 1
            or a["bits"] not in (4, 8)
            or a["K"] % a["block_size"]
        ):
            raise ValueError("unsupported node, bias, or incomplete blocks")
        level = 0 if variant in ("level0", "protect" + str(a["bits"])) else 4
        counts["level" + str(level)] += 1
        attr = next((p for p in n.attribute if p.name == "accuracy_level"), None)
        if attr is None:
            n.attribute.append(h.make_attribute("accuracy_level", level))
        else:
            attr.i = level
        if variant not in ("residual", "third", "native"):
            nodes.append(n)
            continue
        n.input[0] = pair(n.input[0], a["block_size"])
        output = n.output[0]
        p = f"ef9_y{counts['level4']}_"
        n.output[0] = p + "stack"
        nodes.append(n)
        if variant == "native":
            add("SumParts", [n.output[0]], output, domain="ai.quantivraxis")
            continue
        outputs = [p + "hi", p + "lo"]
        if variant == "third":
            outputs.append(p + "tail")
        args = {"num_outputs": len(outputs)} if opset >= 18 else {}
        nodes.append(
            h.make_node(
                "Split", [n.output[0]], outputs, axis=0, name=p + "split", **args
            )
        )
        if variant == "third":
            corrected = add("Add", outputs[1:], p + "corrected")
            outputs = [outputs[0], corrected]
        nodes.append(h.make_node("Add", outputs, [output], name=p + "restore"))
    if not counts["level0"] + counts["level4"]:
        raise ValueError("no target operators")
    counts["split_inputs"] = len(inputs)
    del m.graph.node[:]
    m.graph.node.extend(nodes)
    return counts
