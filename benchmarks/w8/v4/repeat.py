"""Repeat only the unchanged one-row kernel at six threads on warm persistent sessions."""

import argparse
import hashlib
import json
import os
import tempfile
from contextlib import ExitStack
from pathlib import Path
from statistics import median

import numpy as np

from binding import Session, digest
from fixture import cpu, fixture, model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("libraries", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    libs = {
        name: args.libraries / (name + (".dll" if os.name == "nt" else ".so"))
        for name in ("v3", "v4")
    }
    data = {
        "cpu": cpu(),
        "libraries": {k: digest(p) for k, p in libs.items()},
        "threads": 6,
        "warm": 30,
        "per_block": 100,
        "rows": [],
    }
    rng = np.random.default_rng(0)
    for dims in [(197, 768, 3072), (197, 3072, 768), (1, 768, 3072)]:
        x, w, s, d = fixture(rng, *dims)
    with tempfile.TemporaryDirectory() as t:
        for level in (0, 1):
            path = Path(t) / "one.onnx"
            path.write_bytes(model(x, w, s, level).SerializeToString())
            row = {"level": level, "graph": digest(path), "blocks": []}
            y = np.empty((1, 3072), np.float32)
            hashes = set()
            with ExitStack() as stack:
                handles = {
                    k: stack.enter_context(Session(p, path, 6)) for k, p in libs.items()
                }
                for v in handles.values():
                    for _ in range(30):
                        v.run({"A": x}, {"Y": y})
                for i in range(16):
                    r = {}
                    for name in (
                        list(libs) if (i + level) % 2 == 0 else list(reversed(libs))
                    ):
                        v = handles[name]
                        r[name] = [v.run({"A": x}, {"Y": y}) for _ in range(100)]
                        hashes.add(hashlib.sha256(y).hexdigest())
                    row["blocks"].append(r)
            if len(hashes) != 1 or not np.allclose(y, x @ d, atol=1e-5, rtol=1e-5):
                raise ValueError("output changed")
            row["output_sha"] = hashes.pop()
            data["rows"].append(row)
            print(
                level,
                *[
                    round(median(ns for r in row["blocks"] for ns in r[k]) / 1e6, 4)
                    for k in libs
                ],
                sum(median(r["v4"]) < median(r["v3"]) for r in row["blocks"]),
            )
    args.out.write_text(json.dumps(data) + "\n")


if __name__ == "__main__":
    main()
