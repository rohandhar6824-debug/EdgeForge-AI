"""Verify the archived or a fresh native comparison using only the Python standard library."""

import argparse
import hashlib
import json
import re
import statistics as stats
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NAMES = ("v2", "v3")
CHECKS = ("id", "logits_sha256", "kv_sha256")
PROMPTS = json.loads((ROOT / "prompts.json").read_text())
DIMS = [
    (1024, 1024, 49),
    (1024, 151936, 1),
    (1024, 2048, 5),
    (1024, 3072, 29),
    (2048, 1024, 9),
    (3072, 1024, 12),
]
SOURCE = "35fe34321ea9b1eaa43dfa648dd199903d01d93f97dc2b24fe1d16079ebea957"


def load(path):
    return json.loads(path.read_text())


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def valid(digest):
    return isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest)


def positive(x):
    return isinstance(x, int) and not isinstance(x, bool) and x > 0


def compare(a, b, tag):
    check(len(a) == len(b), f"{tag} lengths")
    for i, (x, y) in enumerate(zip(a, b, strict=True), 1):
        for r in (x, y):
            check(
                type(r["id"]) is int
                and 0 <= r["id"] < 151936
                and valid(r["logits_sha256"])
                and valid(r["kv_sha256"])
                and positive(r["ns"]),
                f"{tag} step {i} invalid output",
            )
        for key in CHECKS:
            check(x[key] == y[key], f"{tag} step {i} mismatch {key}")


def timings(a, b):
    check(len(a) == len(b) > 0 and all(positive(t) for t in a + b), "Invalid timings")
    m, n = stats.median(a) / 1e6, stats.median(b) / 1e6
    return {"v2_ms": m, "v3_ms": n, "ratio": m / n, "reduction_pct": 100 * (1 - n / m)}


def paired(a, b):
    return {
        **timings(a, b),
        "calls": len(a),
        "faster": sum(x > y for x, y in zip(a, b, strict=True)),
        "median_of_ratios": stats.median(x / y for x, y in zip(a, b, strict=True)),
    }


def model_tests(out, host):
    summaries = {}
    for level in (0, 4):
        times = {v: [] for v in NAMES}
        initial = {v: [] for v in NAMES}
        by_prompt = {}
        for index, name in enumerate(PROMPTS):
            r = load(out / f"{name}-{level}.json")
            tag = f"{name} level {level}"
            check(
                r["threads"] == 2
                and r["prompt"] == name
                and r["level"] == level
                and r["first"] == NAMES[(index + level // 4) % 2],
                tag + " schedule",
            )
            record = r["records"]
            for v in NAMES:
                info = r["metadata"][v]
                check(
                    info["library"] == host["libraries"][v]
                    and info["graph"] == host["models"]["files"][f"level{level}.onnx"]
                    and info["ort"].startswith("1.33"),
                    tag + " inputs",
                )
                check(len(record[v]) == 32, tag + " missing step")
            compare(record["v2"], record["v3"], tag)
            calls = {v: [x["ns"] for x in record[v][1:]] for v in NAMES}
            for v in NAMES:
                times[v].extend(calls[v])
                initial[v].append(record[v][0]["ns"])
            by_prompt[name] = paired(*calls.values())
        summaries[str(level)] = {
            "decode": paired(*times.values()),
            "prefill": timings(*initial.values()),
            "prompts": by_prompt,
            "steps": len(PROMPTS) * 32,
        }
    return summaries


def memory_tests(out, host):
    d = load(out / "memory.json")
    result = {}
    for mode, length, ncalls in [("short", 1, 4), ("long", len(PROMPTS["pilot"]["ids"]), 3)]:
        series = d[mode]
        check(len(series) == 2, "Memory repetitions")
        check(
            d["trace"][mode + "-0"] == [[k, n, hits * ncalls] for k, n, hits in DIMS],
            "Missing fast path dispatch",
        )
        peaks = {v: [] for v in NAMES}
        for pair in series:
            for v in NAMES:
                obs = pair[v]
                check(
                    obs["length"] == length
                    and len(obs["steps"]) == 4
                    and obs["library"] == host["libraries"][v]
                    and obs["graph"] == host["models"]["files"]["level0.onnx"],
                    "Memory configuration",
                )
                high = [r["peak_kib"] for r in obs["steps"]]
                check(
                    all(positive(k) for k in high) and high == sorted(high),
                    "Invalid process high-water marks",
                )
                peaks[v].append(high[-1] / 1024)
            compare(pair["v2"]["steps"], pair["v3"]["steps"], mode)
            compare(pair["v3"]["steps"], series[0]["v3"]["steps"], mode + " replay")
            if mode == "long":
                compare(
                    pair["v3"]["steps"],
                    load(out / "pilot-0.json")["records"]["v3"][:4],
                    mode + " pilot",
                )
        result[mode] = {v + "_mib": stats.median(peaks[v]) for v in NAMES}
    check(d["trace"]["long-4"] == [], "Unexpected level 4 dispatch")
    result["nodes"] = sum(c for _, _, c in DIMS)
    result["largest_avoided_mib"] = max(k * n * 4 for k, n, _ in DIMS) / 2**20
    return result


def operators(out, host):
    keys = {
        (m, k, n, t, z)
        for m, k, n in [(1, 768, 3072), (197, 768, 3072), (197, 3072, 768)]
        for z in (False, True)
        for t in (1, 6)
    }
    runs = {}
    for i in (0, 1):
        for v in NAMES:
            raw = load(out / f"op-{i}-{v}.json")
            check(raw["library_sha256"] == host["libraries"][v], "Wrong operator library")
            cases = {}
            for r in raw["rows"]:
                key = tuple(r[k] for k in ("M", "K", "N", "threads", "explicit"))
                for entry in (r, r["fp32"]):
                    check(
                        entry["ort"].startswith("1.33")
                        and entry["threads"] == r["threads"]
                        and len(entry["ns"]) == 20
                        and all(positive(x) for x in entry["ns"])
                        and valid(entry["product_sha256"])
                        and valid(entry["graph_sha256"])
                        and 0 <= entry["relative_max_error"] < 1e-4,
                        "Invalid operation",
                    )
                check(
                    key not in cases and r["graph_sha256"] != r["fp32"]["graph_sha256"],
                    "Graph controls",
                )
                cases[key] = r
            check(set(cases) == keys, "Missing case")
            runs[i, v] = cases
    rows = []
    for key in sorted(keys):
        data = {}
        for kind in ("w8", "fp32"):
            samples = {v: [] for v in NAMES}
            products = set()
            for (i, v), cases in runs.items():
                r = cases[key] if kind == "w8" else cases[key]["fp32"]
                products.add((r["graph_sha256"], r["product_sha256"]))
                samples[v].extend(r["ns"])
            check(len(products) == 1, f"{kind} product or graph differs")
            data[kind] = timings(*samples.values())
        rows.append(
            {
                "dims": list(key[:3]),
                "threads": key[3],
                "explicit": key[4],
                **data,
                "vs_plain": data["w8"]["v3_ms"] / data["fp32"]["v3_ms"],
            }
        )
    return rows


def tests(out, host):
    d = load(out / "correctness.json")
    for v in NAMES:
        check(
            d[v]["library"] == host["libraries"][v] and len(d[v]["cases"]) == 59, "Incorrect test suite"
        )
    hits = 0
    for a, b in zip(d["v2"]["cases"], d["v3"]["cases"], strict=True):
        case = b["config"]
        eligible = (
            case["m"] == 1 and case["k"] % case["bs"] == 0 and case["n"] % 4 == 0 and case["level"] < 4
        )
        check(
            a["config"] == case and a["model_sha256"] == b["model_sha256"] and valid(b["model_sha256"]),
            "Case changed",
        )
        check(
            a["dispatches"] == 0 and b["dispatches"] == 2 * eligible and eligible == case["fast"],
            "Wrong dispatch",
        )
        check(
            len(a["records"]) == 2
            and a["records"] == b["records"]
            and all(
                valid(item["hash"]) and (case["level"] == 4 or 0 <= item["scaled_error"] < 1e-4)
                for item in b["records"]
            ),
            "Regression outputs",
        )
        hits += eligible
    check(hits == 48, "Incorrect coverage")
    check(
        "PASS 400 cases, 1600 bitwise products, output guards intact."
        in (out / "sanitizers.log").read_text(),
        "Sanitizer check missing",
    )
    return {"eligible": hits, "fallback": 59 - hits, "products": 118}


def audit(out):
    host = load(out / "host.json")
    check(
        host["platform"] == "Linux" and host["arch"] == "x86_64" and "avx2" in host["simd"],
        "Unsupported host",
    )
    check(
        host["models"]["source_sha256"] == SOURCE
        and host["models"]["native_nodes_by_bits"] == {"4": 92, "8": 105},
        "Unexpected model",
    )
    check(host["prompts"] == sha(ROOT / "prompts.json") and len(PROMPTS) == 4, "Prompt set changed")
    check(
        all(valid(host["libraries"][v]) for v in NAMES) and len(set(host["libraries"].values())) == 2,
        "Identical builds",
    )
    check(
        sha(ROOT / "fused-w8.patch")
        == "8b7d1eb8df2f423bc857e298b7f4aa7e66db85ba051fc2b8324c0b9f36142c18"
        and sha(ROOT / "stream-w8.patch")
        == "1cb418608cde4f20dc69b7c772dd496d9a57ee492a4340bc389198ed5adac6fb",
        "Source patch changed",
    )
    return {
        "levels": model_tests(out, host),
        "memory": memory_tests(out, host),
        "tests": tests(out, host),
        "operators": operators(out, host),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, nargs="?", default=ROOT / "results")
    p.add_argument("--save", type=Path)
    a = p.parse_args()
    report = audit(a.out)
    for lvl, r in report["levels"].items():
        d = r["decode"]
        print(
            f"Level {lvl} | {r['steps']} matched outputs | {d['v2_ms']:.2f} -> {d['v3_ms']:.2f} ms | {d['ratio']:.2f}x"
        )
    print(report["memory"])
    print(report["tests"])
    if a.save:
        a.save.write_text(json.dumps(report, indent=2) + "\n")
    elif (a.out / "summary.json").exists():
        check(report == load(a.out / "summary.json"), "Inconsistent saved summary")
        print("Summary matches raw records.")


if __name__ == "__main__":
    main()
