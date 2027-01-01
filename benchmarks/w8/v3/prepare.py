"""Pin the Qwen3 export and make two graphs sharing every weight."""

import argparse
import json
from collections import Counter
from pathlib import Path

import onnx

from binding import digest
from get_model import FILES


def check(m, level, change_to=None):
    counts = Counter()
    for n in m.graph.node:
        if n.op_type != "MatMulNBits":
            continue
        attrs = {t.name: t for t in n.attribute}
        if n.domain != "com.microsoft" or attrs["accuracy_level"].i != level:
            raise ValueError("Unexpected domain or accuracy_level")
        bits = attrs["bits"].i
        if bits == 8 and (attrs["block_size"].i != 128 or len(n.input) != 4 or attrs["K"].i % 128):
            raise ValueError("Unexpected W8 block layout")
        counts[bits] += 1
        if change_to is not None:
            attrs["accuracy_level"].i = change_to
    if counts != {4: 92, 8: 105}:
        raise ValueError(f"Unexpected MatMulNBits nodes {counts}")
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    if digest(a.model) != FILES["qwen"][1]:
        raise ValueError("Original ONNX digest mismatch")
    out = a.dest
    out.mkdir(parents=True, exist_ok=False)
    m = onnx.load(a.model)
    check(m, 4)
    onnx.save_model(
        m,
        out / "level4.onnx",
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="weights.bin",
        size_threshold=1024,
    )
    del m
    m = onnx.load(out / "level4.onnx", load_external_data=False)
    counts = check(m, 4, 0)
    onnx.save(m, out / "level0.onnx")
    copy = onnx.load(out / "level0.onnx", load_external_data=False)
    check(copy, 0, 4)
    if copy != onnx.load(out / "level4.onnx", load_external_data=False):
        raise ValueError("Graph differs beyond accuracy_level")
    info = {
        "source_sha256": FILES["qwen"][1],
        "native_nodes_by_bits": counts,
        "files": {name: digest(out / name) for name in ("level4.onnx", "level0.onnx", "weights.bin")},
    }
    (out / "model.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    main()
