"""Six-thread recheck of the native development builds, runtime defaults, one active session."""

import argparse
import json
import os
import tempfile
from pathlib import Path
from statistics import median

import numpy as np
from binding import Session, digest
from fixture import cpu, fixture, model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lib", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not os.environ.get("QV_USE_DEFAULT_POOL"):
        parser.error("Set QV_USE_DEFAULT_POOL=1")
    libs = {
        k: args.lib / (k + (".dll" if os.name == "nt" else ".so"))
        for k in ("v3", "v4", "v5")
    }
    result = {
        "cpu": cpu(),
        "pool": "runtime default",
        "threads": 6,
        "warm": 16,
        "libraries": {k: digest(p) for k, p in libs.items()},
        "rows": [],
    }
    rng = np.random.default_rng(0)
    for shape in ((197, 768, 3072), (197, 3072, 768), (1, 768, 3072)):
        x, w, s, _ref = fixture(rng, *shape)
    y = np.empty((1, 3072), np.float32)
    orders = [
        ("v3", "v4", "v5"),
        ("v4", "v5", "v3"),
        ("v5", "v3", "v4"),
        ("v5", "v4", "v3"),
        ("v3", "v5", "v4"),
        ("v4", "v3", "v5"),
    ]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "row.onnx"
        for level in range(4):
            path.write_bytes(model(x, w, s, level).SerializeToString())
            row = {"level": level, "graph": digest(path), "blocks": []}
            output = None
            for i in range(12):
                block = {}
                for tag in orders[(i + level) % 6]:
                    with Session(libs[tag], path, 6) as ses:
                        for _ in range(16):
                            ses.run({"A": x}, {"Y": y})
                        block[tag] = [ses.run({"A": x}, {"Y": y}) for _ in range(100)]
                        if output is None:
                            output = y.copy()
                        if y.tobytes() != output.tobytes():
                            raise ArithmeticError("different output")
                row["blocks"].append(block)
            import hashlib

            row["output_sha"] = hashlib.sha256(output.tobytes()).hexdigest()
            result["rows"].append(row)
            print(
                level,
                *[
                    round(median(ns for b in row["blocks"] for ns in b[tag]) / 1e6, 4)
                    for tag in libs
                ],
                flush=True,
            )
    args.output.write_text(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
