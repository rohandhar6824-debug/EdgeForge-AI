"""Separate paired latency and instrumented operator runs on fixed reference tokens."""

import argparse
import gc
import json
import platform
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from experiment import require, session
from extension import backend
from generate import initial, step
from models import ort
from prepare import stage
from protocol import MODELS, PROMPTS, save

COMPARE = ("residual", "native")
DECODE = 16


def trace_summary(events):
    runs = sorted(
        (e for e in events if e.get("cat") == "Session" and e["name"] == "model_run"),
        key=lambda e: e["ts"],
    )
    rows = [dict(model_us=e["dur"], counts=Counter(), times=Counter()) for e in runs]
    for event in events:
        if event.get("cat") != "Node" or not event["name"].endswith("_kernel_time"):
            continue
        require(event["args"]["provider"] == "CPUExecutionProvider", "provider")
        name = event["args"]["op_name"]
        match = [
            i for i, c in enumerate(runs) if c["ts"] <= event["ts"] < c["ts"] + c["dur"]
        ]
        require(len(match) == 1, "node outside its run")
        r = rows[match[0]]
        r["counts"][name] += 1
        r["times"][name] += event["dur"]
    return rows


def measurement(s, key, item, m, n):
    state = initial(key)
    context = item["tokens"].copy()
    times = []
    for i in range(n + 1):
        tic = time.perf_counter_ns()
        result, state = step(s, key, context, state, trace=False)
        dt = time.perf_counter_ns() - tic
        # Check after stopping the clock. Each session follows the same reference.
        expected = item["runs"][m][i]
        require(
            result["token"] == expected["token"] and result["gap"] == expected["gap"],
            "different timed score",
        )
        context.append(item["runs"]["level0"][i]["token"])
        times.append(dt)
    return times


def run(assets, out, key):
    folder = stage(assets, key)
    src = json.loads((out / (key + "-long.json")).read_text())
    dest = out / (key + "-perf.json")
    require(not dest.exists(), "choose another directory")
    cpu = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    data = dict(
        model=key,
        cpu=cpu,
        machine=platform.machine(),
        runtime=ort.__version__,
        threads=2,
        backend=backend(),
        steps=DECODE,
        rounds=[],
        profile={},
    )
    engines = {m: session(folder, key, m)[0] for m in COMPARE}
    for m in COMPARE:
        measurement(engines[m], key, src["items"]["library"], m, 2)
    for name in PROMPTS:
        for pair in (COMPARE, COMPARE[::-1]):
            values = {
                m: measurement(engines[m], key, src["items"][name], m, DECODE)
                for m in pair
            }
            data["rounds"].append(dict(prompt=name, values=values))
        print(key, "timed", name, flush=True)
    del engines
    gc.collect()
    # Keep large raw profiler files out of the records, retain per-run totals by operator.
    with TemporaryDirectory() as tmp:
        s, counts = session(folder, key, "native", Path(tmp) / "native")
        for name in PROMPTS:
            measurement(s, key, src["items"][name], "native", 4)
        path = Path(s.end_profiling())
        rows = trace_summary(json.loads(path.read_text()))
        require(len(rows) == 10, "missing ORT runs")
        for r in rows:
            require(
                r["counts"]["PackParts"] == counts["split_inputs"]
                and r["counts"]["SumParts"]
                == r["counts"]["MatMulNBits"]
                == counts["level4"],
                "profiling coverage",
            )
        data["profile"] = dict(counts=counts, runs=rows)
    save(dest, data)
    print(key, "complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("key", choices=list(MODELS))
    a = p.parse_args()
    run(a.assets, a.out, a.key)
