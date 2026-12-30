"""Validate one local export and put tensor bytes in a single external store."""

import gc
import sys
from pathlib import Path

import onnx

from sources import SPECS, check


def stage(root, key):
    root = Path(root)
    spec = SPECS[key]
    path = root / spec["model"]
    check(path, spec["sha"])
    folder = root / ("base-" + key)
    if not folder.exists():
        folder.mkdir()
        m = onnx.load(str(path))
        onnx.save_model(
            m,
            folder / "base.onnx",
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location="weights.bin",
            size_threshold=4096,
        )
        del m
        gc.collect()
    for f, d in zip(["base.onnx", "weights.bin"], spec["staged"], strict=True):
        check(folder / f, d)
    return folder


if __name__ == "__main__":
    print(stage(*sys.argv[1:]))
