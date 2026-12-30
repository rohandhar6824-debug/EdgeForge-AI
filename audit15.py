"""Reconstruct the v1.5 comparisons without models or third-party libraries."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

from audit import load, score
from protocol import LIMIT, MODELS, PROMPTS, fingerprint
from scenarios import CASES, CONTROLS, GAP, HORIZON, POLICY_PAIR, schedules, splits
from sources import SPECS, check
from upstream.verify import require


def inspect_check(r, n, reused, timed=False):
    y = r["result"]
    require(
        type(y["token"]) is int
        and y["token"] >= 0
        and math.isfinite(y["gap"])
        and y["gap"] >= 0,
        "invalid score",
    )
    require(
        r["calls"] == 1
        and r["reused"] == reused
        and r["processed"] == n - reused
        and 0 <= reused < n,
        "incorrect cached length",
    )
    if timed:
        require(type(r["ns"]) is int and r["ns"] > 0, "invalid clock")


def inspect_live(case, reply, stops, cap):
    prompt = case["ids"]
    rows = reply["rows"]
    ref = case["runs"]["level0"]
    require(reply["digest"] == fingerprint(prompt), "live prompt")
    require(
        0 < len(rows) <= cap and (len(rows) == cap or rows[-1]["token"] in stops),
        "incomplete output",
    )
    events = []
    prefix = 0
    same = True
    for j, v in enumerate(rows):
        y, recheck = v["first"], v["check"]
        score(y)
        if same:
            require(
                j < len(ref) and y == case["runs"]["native"][j],
                "live native result on matched history",
            )
        require((y["gap"] <= GAP) == (recheck is not None), "trigger")
        token = y["token"]
        if recheck is not None:
            inspect_check(recheck, len(prompt) + j, prefix)
            score(recheck["result"])
            require(
                recheck["cold"] == (prefix == 0) and recheck["elapsed_ns"] > 0,
                "live session",
            )
            prefix = len(prompt) + j
            token = recheck["result"]["token"]
            events.append(
                dict(
                    step=j + 1,
                    before=y["token"],
                    after=token,
                    reused=recheck["reused"],
                    processed=recheck["processed"],
                )
            )
        require(
            v["token"] == token and (j + 1 == len(rows) or token not in stops),
            "emitted token",
        )
        same = same and j < len(ref) and token == ref[j]["token"]
    return dict(length=len(rows), exact=same and len(rows) == len(ref), events=events)


def panel(key, d, live, records, assets):
    require(
        d["model_sha"] == SPECS[key]["sha"]
        and d["backend"] == live["backend"]
        and list(d["items"]) == list(CASES)
        and live["gap"] == GAP,
        "protocol",
    )
    items = dict(d["items"])
    if key in CONTROLS:
        prior = load(records, key + "-long")["items"]["library"]
        require(prior["prompt"] == PROMPTS["library"], "control text")
        items["control"] = dict(
            ids=prior["tokens"], digest=prior["digest"], runs=prior["runs"]
        )
    require(list(items) == list(live["items"]), "missing reply")
    if assets:
        from generate import prompts

        check(assets / SPECS[key]["model"], SPECS[key]["sha"])
        _, raw, stops = prompts(
            assets, key, {n: CASES.get(n, PROMPTS["library"]) for n in items}
        )
        require(
            raw == {n: item["ids"] for n, item in items.items()}
            and stops == d["stops"],
            "asset check",
        )
    require(len(set(d["stops"])) == 2, "stop list")
    out = {}
    for name, x in items.items():
        ids = x["ids"]
        require(
            ids
            and all(type(k) is int and k >= 0 for k in ids)
            and x["digest"] == fingerprint(ids),
            "prompt identity",
        )
        cap = LIMIT if name == "control" else HORIZON
        require(name == "control" or x["text"] == CASES[name], "prompt changed")
        runs = x["runs"]
        ref = runs["level0"]
        require(
            0 < len(ref) <= cap
            and (len(ref) == cap or ref[-1]["token"] in d["stops"])
            and not any(v["token"] in d["stops"] for v in ref[:-1]),
            "reference length",
        )
        diffs = {}
        for policy in ("level0", "level4", "native"):
            require(len(runs[policy]) == len(ref), "aligned length")
            for z in runs[policy]:
                score(z)
            if policy != "level0":
                diffs[policy] = [
                    dict(
                        position=i, reference=a["token"], token=b["token"], gap=b["gap"]
                    )
                    for i, (a, b) in enumerate(zip(ref, runs[policy]), 1)
                    if a["token"] != b["token"]
                ]
        out[name] = dict(
            decisions=len(ref),
            differences=diffs,
            live=inspect_live(x, live["items"][name], d["stops"], cap),
        )
    return items, out


def replay(key, items, bench):
    pairs = []
    planned = schedules(key)
    require(len(bench["pairs"]) == sum(map(len, planned.values())), "incomplete pairs")
    for i, (name, positions) in enumerate(planned.items()):
        x = items[name]
        winners = [r["token"] for r in x["runs"]["level0"]]
        prev = 0
        for j, pos in enumerate(positions):
            row = bench["pairs"][len(pairs)]
            history = x["ids"] + winners[: pos - 1]
            require(
                (row["case"], row["position"], row["digest"])
                == (name, pos, fingerprint(history)),
                "history",
            )
            require(
                row["order"] == list(POLICY_PAIR[:: (-1 if (i + j) % 2 else 1)]),
                "pair order",
            )
            flat = dict(
                model=key,
                case=name,
                position=pos,
                reference=winners[pos - 1],
                first=row["order"][0],
                history=len(history),
            )
            for p in POLICY_PAIR:
                value = row[p]
                inspect_check(value, len(history), prev if p == "cached" else 0, True)
                for tag in ("ns", "processed", "reused"):
                    flat[p + "_" + tag] = value[tag]
                for tag in ("token", "gap"):
                    flat[p + "_" + tag] = value["result"][tag]
            if not prev:
                require(
                    row["bulk"]["result"] == row["cached"]["result"],
                    "unequal initial pass",
                )
            prev = len(history)
            pairs.append(flat)
    require(
        [r["split"] for r in bench["partitions"]] == splits(key), "missing partition"
    )
    variants = []
    for v in bench["partitions"]:
        x = items["control"]
        end = CONTROLS[key]
        winners = [r["token"] for r in x["runs"]["level0"]]
        history = x["ids"] + winners[: end - 1]
        cut = len(x["ids"]) + v["split"] - 1
        require(v["digest"] == fingerprint(history), "partition prefix")
        inspect_check(v["first"], cut, 0)
        inspect_check(v["last"], len(history), cut)
        variants.append(
            dict(
                model=key,
                split=v["split"],
                step=end,
                reference=winners[end - 1],
                **v["last"]["result"],
            )
        )
    return pairs, variants


def timings(pairs):
    stats = dict(
        pairs=len(pairs),
        cached_faster=sum(r["cached_ns"] < r["bulk_ns"] for r in pairs),
        differing_gaps=sum(r["cached_gap"] != r["bulk_gap"] for r in pairs),
    )
    for p in POLICY_PAIR:
        vals = [r[p + "_ns"] for r in pairs]
        stats[p] = dict(
            total_ns=sum(vals),
            median_ns=median(vals),
            inputs=sum(r[p + "_processed"] for r in pairs),
            differences=sum(r[p + "_token"] != r["reference"] for r in pairs),
        )
    stats["saved_pct"] = round(
        100 * (1 - stats["cached"]["total_ns"] / stats["bulk"]["total_ns"]), 2
    )
    return stats


def diagnostic(key, items, data):
    require(data["model"] == key and data["runtime"] == "1.32.0", "diagnostic runtime")
    expected = [
        (n, j)
        for n in CASES
        for j, (a, b) in enumerate(
            zip(items[n]["runs"]["level0"], items[n]["runs"]["level4"], strict=True)
        )
        if a["token"] != b["token"]
    ]
    require(len(expected) == len(data["events"]), "missing retry")
    out = []
    for (name, j), e in zip(expected, data["events"]):
        x = items[name]
        r = x["runs"]["level0"]
        y = x["runs"]["level4"][j]
        hist = x["ids"] + [z["token"] for z in r[:j]]
        require(
            (e["case"], e["position"], e["digest"]) == (name, j + 1, fingerprint(hist))
            and e["past"] == (len(hist) - 1 if j else 0)
            and e["reproduced"] == y,
            "diagnostic prefix",
        )
        score(e["retry"])
        score(e["rebuilt"])
        out.append(
            dict(
                model=key,
                case=name,
                position=j + 1,
                reference=r[j]["token"],
                level4=y["token"],
                gap=y["gap"],
                retry=e["retry"]["token"],
                rebuilt=e["rebuilt"]["token"],
                past=e["past"],
            )
        )
    return out


def build(directory=Path("observations"), records=Path("records"), assets=None):
    data, pairs, variants = {}, [], []
    cases = []
    probes = []
    for key in MODELS:
        d, live, b = (
            load(directory, key + "-" + part) for part in ("panel", "live", "bench")
        )
        require(
            all(v["model"] == key and v["runtime"] == "1.32.0" for v in (d, live, b)),
            "runtime or model",
        )
        items, stats = panel(key, d, live, records, assets)
        probes.extend(diagnostic(key, items, load(directory, key + "-retry")))
        cases.extend(stats[k] for k in CASES)
        timed, extra = replay(key, items, b)
        data[key] = dict(
            cases=stats, fresh=timings([p for p in timed if p["case"] != "control"])
        )
        pairs.extend(timed)
        variants.extend(extra)
    totals = dict(
        replies=len(cases),
        decisions=sum(c["decisions"] for c in cases),
        exact=sum(c["live"]["exact"] for c in cases),
        rechecks=sum(len(c["live"]["events"]) for c in cases),
        **{
            p: sum(len(c["differences"][p]) for c in cases)
            for p in ("level4", "native")
        },
    )
    main = [r for r in pairs if r["case"] != "control"]
    controls = [r for r in pairs if r["case"] == "control"]
    retries = {
        p: sum(e[p] != e["reference"] for e in probes) for p in ("retry", "rebuilt")
    }
    return dict(
        diagnostic=probes,
        still_different=retries,
        fresh=totals,
        forced=timings(main),
        repeat_only=timings([r for r in main if r["cached_reused"]]),
        forced_controls=timings(controls),
        models=data,
        partitions=variants,
    ), pairs


def write(dest, summary, pairs):
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "results15.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    with (dest / "latency.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(pairs[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--observations", type=Path, default=Path("observations"))
    p.add_argument("--records", type=Path, default=Path("records"))
    p.add_argument("--assets", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    summary, pairs = build(args.observations, args.records, args.assets)
    if args.out:
        write(args.out, summary, pairs)
    print("Six new prompts per model", summary["fresh"])
    print("Differences after retry or rebuild", summary["still_different"])
    print("Deliberately scheduled checks", summary["forced"])
    print("Checks on prior examples", summary["forced_controls"])
    print(
        "Split changes to final token",
        sum(v["token"] != v["reference"] for v in summary["partitions"]),
    )
