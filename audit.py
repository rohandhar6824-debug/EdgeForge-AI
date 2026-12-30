"""Recompute the v1.4 results from raw records using the standard library."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

from protocol import LIMIT, MODELS, MODES, PROMPTS, fingerprint
from sources import SPECS
from upstream.verify import report, require


def load(directory, name):
    return json.loads((Path(directory) / (name + ".json")).read_text())


def score(y):
    require(
        type(y["token"]) is int
        and y["token"] >= 0
        and math.isfinite(y["gap"])
        and y["gap"] >= 0,
        "invalid decision",
    )
    for k in ("logits", "kv"):
        require(len(bytes.fromhex(y[k])) == 32, "invalid fingerprint")


def performance(d, k):
    require(
        d["model"] == k
        and d["runtime"] == "1.32.0"
        and d["threads"] == 2
        and d["steps"] == 16
        and d["backend"] == "avx2",
        "timing parameters",
    )
    methods = ["residual", "native"]
    require(len(d["rounds"]) == 4, "timing rounds")
    for i, r in enumerate(d["rounds"]):
        require(
            list(r["values"]) == methods[:: (-1 if i % 2 else 1)]
            and r["prompt"] == list(PROMPTS)[i // 2],
            "incorrect order",
        )
        for x in r["values"].values():
            require(len(x) == 17 and all(type(t) is int and t > 0 for t in x), "clock")
    prof = d["profile"]
    require(
        len(prof["runs"]) == 10 and prof["counts"]["level4"] == SPECS[k]["count"],
        "operator runs",
    )
    for r in prof["runs"]:
        c = r["counts"]
        require(
            c["MatMulNBits"] == c["SumParts"] == SPECS[k]["count"]
            and c["PackParts"] == prof["counts"]["split_inputs"],
            "coverage",
        )
        require(
            set(r["times"]) == set(c)
            and r["model_us"] > 0
            and min(r["times"].values()) >= 0
            and min(c.values()) > 0,
            "invalid operator timing",
        )
    answer = {}
    for decode, phase in enumerate(["prefill", "decode"]):
        a, b = [
            mean(
                t
                for r in d["rounds"]
                for t in (r["values"][m][1:] if decode else r["values"][m][:1])
            )
            / 1e6
            for m in methods
        ]
        traces = [r for i, r in enumerate(prof["runs"]) if bool(i % 5) == bool(decode)]
        denom = sum(sum(r["times"].values()) for r in traces)
        share = lambda op: 100 * sum(r["times"][op] for r in traces) / denom
        answer[phase] = dict(
            graph=a,
            native=b,
            saved=100 * (1 - b / a),
            matmul=share("MatMulNBits"),
            packing=share("PackParts") + share("SumParts"),
        )
    return answer


def aligned(item, free, stops):
    require(
        item["digest"] == fingerprint(item["tokens"]) == free["digest"],
        "prompt identity",
    )
    runs = item["runs"]
    ref = runs["level0"]
    tokens = [r["token"] for r in ref]
    n = len(tokens)
    require(
        set(runs) == set(MODES)
        and 1 <= n <= LIMIT
        and (n == LIMIT or tokens[-1] in stops)
        and not set(tokens[:-1]) & set(stops),
        "stop condition",
    )
    for rows in runs.values():
        require(len(rows) == n, "length mismatch")
        for r in rows:
            score(r)
    diffs = {
        k: [
            i + 1
            for i, (x, y) in enumerate(zip(rows, tokens, strict=True))
            if x["token"] != y
        ]
        for k, rows in runs.items()
    }
    match = sum(x == y for x, y in zip(runs["native"], runs["residual"], strict=True))
    chosen = [r["token"] for r in free["rows"]]
    require(
        1 <= len(chosen) <= LIMIT
        and (len(chosen) == LIMIT or chosen[-1] in stops)
        and not set(chosen[:-1]) & set(stops),
        "free stop",
    )
    events = []
    previous = 0
    same = True
    for i, row in enumerate(free["rows"]):
        first = row["first"]
        score(first)
        verify = row["check"]
        require((verify is not None) == (first["gap"] <= 0.001), "wrong trigger")
        if same:
            require(first == runs["native"][i], "live native replay")
        if verify is not None:
            y = verify["result"]
            score(y)
            require(
                verify["cold"] == (previous == 0)
                and verify["calls"] == i + 1 - previous
                and verify["elapsed_ns"] > 0,
                "verifier lifecycle",
            )
            if same:
                require(y == ref[i], "live verifier replay")
            previous = i + 1
            events.append(
                dict(
                    position=i + 1,
                    before=first["token"],
                    after=y["token"],
                    gap=first["gap"],
                    verified_gap=y["gap"],
                    calls=verify["calls"],
                    seconds=verify["elapsed_ns"] / 1e9,
                )
            )
        require(
            row["token"] == (first if verify is None else verify["result"])["token"],
            "emitted token",
        )
        same = same and i < n and row["token"] == tokens[i]
    require(chosen != tokens or free["text"] == item["reference_text"], "text mismatch")
    return dict(
        length=n,
        matched=match,
        diffs=diffs,
        checks=events,
        exact=chosen == tokens,
        stopped=tokens[-1] in stops,
        free_length=len(chosen),
    )


def build(root="records", assets=None):
    data = {"models": {}, "checks": []}
    all_items = {}
    for k, name in MODELS.items():
        d = load(root, k + "-long")
        f = load(root, k + "-free")
        p = load(root, k + "-perf")
        require(
            d["model_sha"] == SPECS[k]["sha"]
            and d["key"] == f["model"] == k
            and d["limit"] == LIMIT
            and f["threshold"] == 0.001
            and f["runtime"] == d["runtime"] == p["runtime"]
            and d["backend"] == p["backend"],
            "experiment identity",
        )
        require(
            p["cpu"] == data.setdefault("cpu", p["cpu"]) and len(set(d["stops"])) == 2,
            "environment",
        )
        if assets:
            from generate import prompts
            from prepare import stage

            stage(assets, k)
            tok, ids, stops = prompts(assets, k)
            require(stops == d["stops"], "stop ID")
        model = dict(name=name, performance=performance(p, k), cases={})
        data["models"][k] = model
        all_items[k] = d["items"]
        for task, text in PROMPTS.items():
            item = d["items"][task]
            require(text == item["prompt"], "changed prompt")
            if assets:
                require(
                    ids[task] == item["tokens"]
                    and tok.decode(
                        [r["token"] for r in item["runs"]["level0"]],
                        skip_special_tokens=True,
                    )
                    == item["reference_text"],
                    "prompt or decoding",
                )
            case = aligned(item, f["items"][task], d["stops"])
            model["cases"][task] = case
            for e in case["checks"]:
                data["checks"].append(dict(key=k, prompt=task, **e))

    bulk = load(root, "bulk")
    require(bulk["runtime"] == "1.32.0", "bulk runtime")
    for r, x in zip(bulk["events"], data["checks"], strict=True):
        require(all(r[k] == x[k] for k in ["key", "position", "prompt"]), "wrong check")
        item = all_items[r["key"]][r["prompt"]]
        history = item["tokens"] + [
            p["token"] for p in item["runs"]["level0"][: r["position"] - 1]
        ]
        require(
            len(history) == r["length"] and fingerprint(history) == r["digest"],
            "bulk input",
        )
        score(r["bulk"])
        replay = load(root, r["key"] + "-bulk-live")
        require(
            replay["threshold"] == 0.001
            and replay["runtime"] == "1.32.0"
            and replay["model"] == r["key"],
            "bulk identity",
        )
        live = replay["items"][r["prompt"]]
        require(live["digest"] == item["digest"], "bulk source")
        require(len(live["rows"]) == len(item["runs"]["level0"]), "bulk length")
        for i, row in enumerate(live["rows"]):
            require(row["first"] == item["runs"]["native"][i], "different native path")
            check = row["check"]
            require(
                (check is not None) == (row["first"]["gap"] <= 0.001),
                "missing bulk check",
            )
            if check is not None:
                require(
                    i + 1 == r["position"]
                    and check["result"] == r["bulk"]
                    and check["calls"] == 1
                    and check["cold"]
                    and check["elapsed_ns"] > 0,
                    "bulk timing",
                )
            require(
                row["token"] == (check["result"] if check else row["first"])["token"],
                "bulk token",
            )
        x.update(
            bulk=r["bulk"]["token"],
            bulk_gap=r["bulk"]["gap"],
            bulk_seconds=live["rows"][r["position"] - 1]["check"]["elapsed_ns"] / 1e9,
            bulk_exact=[v["token"] for v in live["rows"]]
            == [v["token"] for v in item["runs"]["level0"]],
        )

    # Compare the unmodified output projection in the standalone harness to the main run.
    data["cross"] = report()
    for key in ("smol", "s360", "qwen"):
        item = all_items[key]["schedule" if key == "qwen" else "library"]
        original = load("upstream", key + "-132")
        require(original["prompt_hash"] == item["digest"], "standalone prompt")
        for m, field in [("level0", "reference"), ("level4", "candidate")]:
            rows = item["runs"][m]
            require(
                original[field] == [r["token"] for r in rows[: len(original[field])]],
                "unaltered projection changed picks",
            )
            for e in original["events"]:
                code = "0/0" if m == "level0" else "4/4"
                require(
                    e["cells"][code]["sha256"] == rows[e["position"] - 1]["logits"],
                    "projection hash",
                )
    rec = load(root, "recovery")
    subject = all_items["qwen"]["schedule"]
    history = subject["tokens"] + [x["token"] for x in subject["runs"]["level0"][:27]]
    require(
        rec["position"] == 28
        and rec["history"] == history
        and rec["digest"] == fingerprint(history)
        and rec["runtime"] == "1.32.0",
        "bad recovery history",
    )
    case = next(
        e
        for e in data["cross"]
        if e["model"] == "qwen" and e["runtime"] == "1.32.0" and e["position"] == 28
    )
    require(
        (rec["reference"], rec["candidate"]) == (case["reference"], case["candidate"]),
        "different focal pair",
    )
    for cell, y in case["cells"].items():
        require(
            y == rec["cells"]["level" + cell.replace("/", "/level")],
            "cross-check failed",
        )
    for m in ("level0", "level4", "native"):
        require(
            rec["cells"][m + "/" + m]["sha256"] == subject["runs"][m][27]["logits"],
            "diagonal",
        )
    require(len(rec["cells"]) == 9 and len(rec["rebuilt"]) == 3, "missing intervention")
    for v in [*rec["cells"].values(), *rec["rebuilt"].values()]:
        require(
            v["delta"] == v["reference_score"] - v["candidate_score"]
            and v["lead"] >= 0
            and len(bytes.fromhex(v["sha256"])) == 32,
            "invalid score",
        )
    data["recovery"] = rec
    cases = [r for model in data["models"].values() for r in model["cases"].values()]
    data["total"] = dict(
        steps=sum(r["length"] for r in cases),
        matched=sum(r["matched"] for r in cases),
        fast=sum(len(r["diffs"]["level4"]) for r in cases),
        native=sum(len(r["diffs"]["native"]) for r in cases),
        sequences=len(cases),
        exact=sum(r["exact"] for r in cases),
        early_stop=sum(r["stopped"] for r in cases),
        checks=len(data["checks"]),
    )
    return data


def write(data, out):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    (out / "summary.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    with (out / "inference.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "model",
                "phase",
                "graph_ms",
                "native_ms",
                "saved_percent",
                "matmul_nbits_share_pct",
                "pack_and_sum_share_pct",
            ]
        )
        for m in data["models"].values():
            for phase, v in m["performance"].items():
                writer.writerow([m["name"], phase, *v.values()])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", default="records")
    p.add_argument("--assets")
    p.add_argument("--out")
    a = p.parse_args()
    d = build(a.records, a.assets)
    if a.out:
        write(d, a.out)
    print(json.dumps(d["total"], indent=2))
    print(d["checks"])
