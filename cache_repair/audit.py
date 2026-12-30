"""Check measured sequences against the logs, the published pilots and analytical controls."""

import csv
import json
import math
import statistics
from argparse import ArgumentParser
from itertools import product
from pathlib import Path

from verify import ROOT, configuration, ensure, validate

VERSIONS = {"127": "1.27.0", "132": "1.32.0"}
MODES = ("retry", "swap", "keys", "values", "last4", "last16", "last64", "full")
SCHEDULES = ("level0", "level4", "block4")


def check_witness(r):
    indexed = {(a["bits"], a["block"], a["level"], a["peak"]): a for a in r["rows"]}
    expect = set(product((4, 8), (32, 128), range(5), ("none", "inside", "outside")))
    ensure(len(r["rows"]) == len(expect) and set(indexed) == expect, "operator coverage")
    count = 0
    for (_, _, lv, placement), row in indexed.items():
        scores = row["scores"]
        ensure(len(scores) == 2 and all(math.isfinite(f) for f in scores), "nonfinite logits")
        ensure(row["winner"] == (0 if scores[0] >= scores[1] else 1), "wrong argmax")
        if lv == 0:
            ensure(scores == [0.75, 1.125], "analytical baseline")
        if lv == 4 and placement == "inside":
            count += int(row["winner"] == 0)
        else:
            ensure(row["winner"] == 1, "control changed")
    return count


def first_mismatch(a, b):
    return next(
        (i for i, (x, y) in enumerate(zip(a, b), 1) if x != y),
        None if len(a) == len(b) else min(len(a), len(b)) + 1,
    )


def check_case(key, name, r):
    spec = configuration[key]

    def ids(xs):
        ensure(all(type(i) is int and 0 <= i < spec["vocab"] for i in xs), "token outside vocabulary")

    for mode in ("reference", "candidate", *SCHEDULES):
        ids(r[mode])
    dif = first_mismatch(r["reference"], r["level4"])
    ensure(dif == first_mismatch(r["reference"], r["candidate"]), "first divergence mismatch")
    if dif:
        ensure(r["candidate"][dif - 1] == r["level4"][dif - 1], "unguided mismatch")
    for probe in r["events"]:
        cells = probe["cells"]
        for col in cells.values():
            ids([col["id"]])
            ensure(math.isfinite(col["delta"]) and len(bytes.fromhex(col["sha"])) == 32, "score record")
            if col["id"] == cells["reference"]["id"]:
                ensure(col["delta"] >= 0, "inverted score")
            if col["id"] == cells["candidate"]["id"]:
                ensure(col["delta"] <= 0, "inverted score")
    for block in r["blocks"]:
        ids(block["draft"] + block["verified"])
        ensure(not set(spec["stop"]).intersection(block["draft"][:-1]), "draft after EOS")
    return dif


def compare_pilot(old, new):
    ensure(old["model_sha"] == new["sha"] and old["ort"] == new["runtime"], "pilot identity")
    r = new["cases"]["pilot"]
    ensure(old["prompt_hash"] == r["prompt"], "wrong pilot prompt")
    matches = {
        "ref": old["reference"] == r["reference"],
        "candidate": old["candidate"] == r["candidate"],
        "same_logits": 0,
        "all_logits": 4 * len(old["events"]),
    }
    idx = {e["step"]: e for e in r["events"]}
    for e in old["events"]:
        if e["position"] not in idx:
            continue
        for k, v in {"0/0": "reference", "4/4": "candidate", "0/4": "swap", "4/0": "retry"}.items():
            this = idx[e["position"]]["cells"].get(v)
            if this and this["sha"] == e["cells"][k]["sha256"]:
                ensure(
                    this["id"] == e["cells"][k]["winner"] and this["delta"] == e["cells"][k]["delta"],
                    "pilot logit record",
                )
                matches["same_logits"] += 1
    return matches


def summary(items):
    events = [e for r in items for e in r["events"]]
    returns = {}
    for m in MODES:
        subset = [x["cells"] for x in events if m in x["cells"]]
        returns[m] = [sum(c[m]["id"] == c["reference"]["id"] for c in subset), len(subset)]
    return {
        "cases": len(items),
        "decisions": sum(len(r["reference"]) for r in items),
        "events": len(events),
        "recovery": returns,
        "exact": {m: sum(r["reference"] == r[m] for r in items) for m in SCHEDULES},
        "seconds": {m: round(sum(r["seconds"][m] for r in items), 4) for m in SCHEDULES},
        "block_median_ratio": round(
            statistics.median(r["seconds"]["block4"] / r["seconds"]["level0"] for r in items), 4
        ),
        "block_faster": sum(r["seconds"]["block4"] < r["seconds"]["level0"] for r in items),
        "verification_calls": sum(len(r["blocks"]) for r in items),
        "corrections": sum(
            b["draft"][b["used"] - 1] != b["verified"][b["used"] - 1] for r in items for b in r["blocks"]
        ),
    }


def read(path):
    return json.loads(path.read_text())


def run(folder):
    rows, pilots, synthetic = [], {}, {}
    for suffix, ver in VERSIONS.items():
        w = read(folder / f"witness-{suffix}.json")
        ensure(w["runtime"] == ver, "witness runtime")
        synthetic[ver] = check_witness(w)
        for key in configuration:
            file = f"{key}-{suffix}.json"
            r = read(folder / file)
            ensure(r["model"] == key and r["runtime"] == ver, "wrong run")
            validate(r)
            pilots[file] = compare_pilot(read(ROOT.parent / "upstream" / file), r)
            for name, case in r["cases"].items():
                check_case(key, name, case)
                rows.append((key, ver, name, case))
    groups = {
        "all": rows,
        "pilot": [x for x in rows if x[2] == "pilot"],
        "new": [x for x in rows if x[2] != "pilot"],
    }
    groups.update(
        {
            f"{k}-{v}": [x for x in rows if x[0] == k and x[1] == v]
            for k, v in product(configuration, VERSIONS.values())
        }
    )
    metrics = {k: summary([x[3] for x in v]) for k, v in groups.items()}
    return {"groups": metrics, "previous_pilots": pilots, "synthetic_flips": synthetic}, rows


def export(folder, stats, rows):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    with (folder / "events.csv").open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["model", "runtime", "case", "position", "reference", "candidate", *MODES])
        for model, v, name, r in rows:
            for e in r["events"]:
                out.writerow(
                    [
                        model,
                        v,
                        name,
                        e["step"],
                        *(
                            e["cells"].get(m, {}).get("id", "")
                            for m in ("reference", "candidate", *MODES)
                        ),
                    ]
                )
    with (folder / "runs.csv").open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            [
                "model",
                "runtime",
                "case",
                "decisions",
                "events",
                "first_level4_mismatch",
                "first_block4_mismatch",
                "level0_s",
                "level4_s",
                "block4_s",
                "verifier_calls",
            ]
        )
        for model, v, name, r in rows:
            out.writerow(
                [
                    model,
                    v,
                    name,
                    len(r["reference"]),
                    len(r["events"]),
                    first_mismatch(r["reference"], r["level4"]),
                    first_mismatch(r["reference"], r["block4"]),
                    *(r["seconds"][m] for m in SCHEDULES),
                    len(r["blocks"]),
                ]
            )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=ROOT / "results")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    stats, rows = run(args.results)
    if args.out:
        export(args.out, stats, rows)
    print(json.dumps(stats, indent=2))
