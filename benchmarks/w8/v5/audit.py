"""Check pairings, dispatch, output hashes and raw timing samples offline."""

import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KEYS = ["stock", "v3", "v5", "dense"]
ORDERS = [(0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1)]


def require(ok, label):
    if not ok:
        raise ValueError(label)


def audit(doc, checks):
    require(
        doc["patch"]
        == hashlib.sha256((ROOT / "combined.patch").read_bytes()).hexdigest(),
        "patch",
    )
    require(len(set(doc["runtime"].values())) == 3, "distinct builds")
    for v in ("v3", "v5"):
        require(doc["runtime"][v] == checks[v]["library"], "library mismatch")
        require(len(checks[v]["cases"]) == 124, "case count")
    require(doc["pool"] == "runtime default", "pool")
    panel_count = 0
    for a, b in zip(checks["v3"]["cases"], checks["v5"]["cases"], strict=True):
        require(
            all(a[k] == b[k] for k in ("config", "records", "model_sha256")),
            "case mismatch",
        )
        require(len(b["records"]) == 2, "missing result")
        require(
            a["panel_calls"] == 0 and b["panel_calls"] == 2 * int(b["config"]["panel"]),
            "route",
        )
        require(
            a["fast_calls"] == b["fast_calls"] == 2 * int(b["config"]["fast"]),
            "single row route",
        )
        cfg = b["config"]
        special = cfg["fast"] and cfg["bs"] == 32 and not cfg["bias"] and not cfg["zp"]
        require(
            a["special_calls"] == 0 and b["special_calls"] == 2 * int(special),
            "block32 route",
        )
        panel_count += b["panel_calls"]
    require(panel_count == 56, "panel calls")
    expect = [
        ([m, k, n], t, l)
        for m, k, n in [(197, 768, 3072), (197, 3072, 768), (1, 768, 3072)]
        for t in [6, 1]
        for l in range(4)
    ]
    require(
        [(r["mkn"], r["threads"], r["level"]) for r in doc["rows"]] == expect,
        "coverage",
    )
    require(
        doc["rounds"] in (4, 8, 12)
        and doc["warm_per_block"] == 5
        and doc["samples_per_block"] == 25,
        "protocol",
    )
    out = []
    for i, row in enumerate(doc["rows"]):
        blocks = row["blocks"]
        require(
            len(blocks) == (doc["rounds"] if row["level"] < 2 else 4), "missing round"
        )
        hashes = {k: set() for k in KEYS}
        for j, b in enumerate(blocks):
            require(list(b) == [KEYS[k] for k in ORDERS[(i + j) % 4]], "order")
            for name, r in b.items():
                require(
                    len(r["ns"]) == 25
                    and all(type(x) is int and x > 0 for x in r["ns"]),
                    "bad samples",
                )
                require(0 <= r["error"] <= 1e-5 and len(r["sha"]) == 64, "accuracy")
                hashes[name].add(r["sha"])
        require(
            len(set.union(*(hashes[k] for k in KEYS[:3]))) == 1
            and len(hashes["dense"]) == 1,
            "output mismatch",
        )
        med = {}
        p95 = {}
        for key in KEYS:
            samples = sorted(x / 1e6 for b in blocks for x in b[key]["ns"])
            med[key] = statistics.median(samples)
            p95[key] = samples[math.ceil(0.95 * len(samples)) - 1]
        wins = {
            key: sum(
                statistics.median(b["v5"]["ns"]) < statistics.median(b[key]["ns"])
                for b in blocks
            )
            for key in KEYS[:2]
        }
        out.append(
            {
                "shape": row["mkn"],
                "threads": row["threads"],
                "level": row["level"],
                "ms": med,
                "p95": p95,
                "wins": wins,
            }
        )
    return out


if __name__ == "__main__":
    paths = [Path(v) for v in sys.argv[1:]] or [ROOT / "cpu.json", ROOT / "guards.json"]
    doc, checks = [json.loads(p.read_text()) for p in paths]
    rows = audit(doc, checks)
    print(
        doc["platform"],
        doc["cpu"],
        "with",
        doc["rounds"],
        "blocks for levels 0/1 and 4 for levels 2/3",
    )
    print("124 guard tests and 24 W8 comparisons passed. Times in ms.")
    print("M K N threads level stock v3 v5 dense speed-vs-stock speed-vs-v3 wins-vs-v3")
    for row in rows:
        d = row["ms"]
        print(
            *row["shape"],
            row["threads"],
            row["level"],
            *[f"{x:.4f}" for x in d.values()],
            *[f"{d[k] / d['v5']:.2f}x" for k in KEYS[:2]],
            row["wins"]["v3"],
        )
