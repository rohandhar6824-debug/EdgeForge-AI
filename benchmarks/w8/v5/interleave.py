"""Balanced native comparison for the single-row, six-thread case across all levels."""

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from statistics import median

import numpy as np
from binding import Session, digest
from fixture import cpu, fixture, model


def main():
    if not os.getenv("QV_USE_DEFAULT_POOL"):
        raise RuntimeError("Set QV_USE_DEFAULT_POOL=1")
    root = Path(sys.argv[1])
    out = Path(sys.argv[2])
    libs = {
        k: root / (k + (".dll" if os.name == "nt" else ".so"))
        for k in ("v3", "v4", "v5")
    }
    result = {
        "cpu": cpu(),
        "pool": "runtime default",
        "threads": 6,
        "warm": 30,
        "timed": 100,
        "libraries": {k: digest(p) for k, p in libs.items()},
        "trials": [],
    }
    rng = np.random.default_rng(0)
    for dims in [(197, 768, 3072), (197, 3072, 768), (1, 768, 3072)]:
        x, w, s, _d = fixture(rng, *dims)
    y = np.empty((1, 3072), np.float32)
    orders = [
        ("v3", "v4", "v5"),
        ("v4", "v5", "v3"),
        ("v5", "v3", "v4"),
        ("v5", "v4", "v3"),
        ("v3", "v5", "v4"),
        ("v4", "v3", "v5"),
    ]
    level_orders = [(0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1)]
    with tempfile.TemporaryDirectory() as temp:
        paths = []
        for level in range(4):
            path = Path(temp) / f"{level}.onnx"
            path.write_bytes(model(x, w, s, level).SerializeToString())
            paths.append(path)
        result["graphs"] = [digest(p) for p in paths]
        reference = None
        for rnd in range(24):
            for level in level_orders[rnd % 4]:
                block = {"level": level, "round": rnd, "ns": {}}
                for tag in orders[(rnd + level) % 6]:
                    with Session(libs[tag], paths[level], 6) as session:
                        for _ in range(30):
                            session.run({"A": x}, {"Y": y})
                        block["ns"][tag] = [
                            session.run({"A": x}, {"Y": y}) for _ in range(100)
                        ]
                        h = hashlib.sha256(y).hexdigest()
                        if reference is None:
                            reference = h
                        if reference != h:
                            raise ValueError("W8 output mismatch")
                result["trials"].append(block)
    result["output_sha"] = reference
    for l in range(4):
        blocks = [t["ns"] for t in result["trials"] if t["level"] == l]
        print(
            l,
            *[round(median(v for b in blocks for v in b[k]) / 1e6, 4) for k in libs],
            *[
                sum(median(b["v5"]) < median(b[k]) for b in blocks)
                for k in ("v3", "v4")
            ],
        )
    out.write_text(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
