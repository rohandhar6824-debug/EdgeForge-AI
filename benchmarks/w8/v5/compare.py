"""Time the real CPU operator in three builds, interleaving independent sessions."""

import argparse
import hashlib
import json
import os
import platform
import statistics
import tempfile
from pathlib import Path

import numpy as np
from binding import Session, digest
from fixture import cpu, fixture, model

ORDER = ("stock", "v3", "v5", "dense")
SHAPES = [(197, 768, 3072), (197, 3072, 768), (1, 768, 3072)]
ORDERS = [(0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1)]


def block(lib, path, x, ref, t):
    y = np.empty_like(ref)
    samples = []
    with Session(lib, path, t) as s:
        for i in range(30):
            ns = s.run({"A": x}, {"Y": y})
            if i == 4:
                check = y.tobytes()
            if i >= 5:
                samples.append(ns)
        if not np.isfinite(y).all() or y.tobytes() != check:
            raise ValueError("unstable output")
        err = float(np.max(np.abs(y - ref)) / np.max(np.abs(ref)))
        if err > 1e-5:
            raise ValueError(err)
        return {
            "version": s.version,
            "sha": hashlib.sha256(y).hexdigest(),
            "error": err,
            "ns": samples,
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("libraries", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--rounds", default=8, type=int, choices=(4, 8, 12))
    a = p.parse_args()
    if os.getenv("QV_TRACE"):
        raise ValueError("Disable tracing before measuring")
    if not os.getenv("QV_USE_DEFAULT_POOL"):
        raise RuntimeError("Run the comparison with QV_USE_DEFAULT_POOL=1")
    libs = {
        k: a.libraries / (k + (".dll" if os.name == "nt" else ".so")) for k in ORDER[:3]
    }
    report = {
        "runtime": {k: digest(v) for k, v in libs.items()},
        "patch": digest(Path(__file__).with_name("combined.patch")),
        "pool": "runtime default",
        "platform": platform.system(),
        "machine": platform.machine(),
        "cpu": cpu(),
        "logical_cpus": os.cpu_count()
        if os.name == "nt"
        else len(os.sched_getaffinity(0)),
        "seed": 0,
        "warm_per_block": 5,
        "samples_per_block": 25,
        "rounds": a.rounds,
        "rows": [],
    }
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "w8.onnx"
        dense = Path(tmp) / "dense.onnx"
        for m, k, n in SHAPES:
            x, w, scales, dq = fixture(rng, m, k, n)
            ref = x @ dq
            dense.write_bytes(model(x, dq, None, None).SerializeToString())
            for t in (6, 1):
                for level in range(4):
                    path.write_bytes(model(x, w, scales, level).SerializeToString())
                    row = {
                        "mkn": [m, k, n],
                        "threads": t,
                        "level": level,
                        "model_sha": digest(path),
                        "dense_sha": digest(dense),
                        "blocks": [],
                    }
                    hashes = set()
                    for rnd in range(a.rounds if level < 2 else 4):
                        record = {}
                        for i in ORDERS[(rnd + len(report["rows"])) % 4]:
                            tag = ORDER[i]
                            is_dense = tag == "dense"
                            v = block(
                                libs["stock" if is_dense else tag],
                                dense if is_dense else path,
                                x,
                                ref,
                                t,
                            )
                            record[tag] = v
                            if not is_dense:
                                hashes.add(v["sha"])
                        if len(hashes) != 1:
                            raise ValueError(
                                f"different W8 outputs for {m, k, n, t, level}"
                            )
                        row["blocks"].append(record)
                    report["rows"].append(row)
                    a.output.write_text(json.dumps(report, allow_nan=False) + "\n")
                    print(
                        m,
                        k,
                        t,
                        level,
                        *[
                            round(
                                statistics.median(
                                    ns for b in row["blocks"] for ns in b[name]["ns"]
                                )
                                / 1e6,
                                4,
                            )
                            for name in ORDER
                        ],
                        flush=True,
                    )


if __name__ == "__main__":
    main()
