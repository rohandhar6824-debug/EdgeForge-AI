"""Compare repeated forced checks on identical histories in a warm CPU session."""

import argparse
import json
import time
from pathlib import Path

from experiment import require, session
from models import ort
from prepare import stage
from protocol import MODELS, fingerprint, save
from scenarios import CONTROLS, POLICY_PAIR, schedules, splits
from verifier import Verifier


def run(assets, out, key, records):
    dest = out / (key + "-bench.json")
    require(not dest.exists(), "choose a new output folder")
    cases = json.loads((out / (key + "-panel.json")).read_text())["items"]
    if key in CONTROLS:
        prior = json.loads((records / (key + "-long.json")).read_text())["items"][
            "library"
        ]
        cases["control"] = dict(ids=prior["tokens"], runs=prior["runs"])
    reference = session(stage(assets, key), key, "level0")[0]
    warm = cases["merge"]["ids"]
    for policy in POLICY_PAIR:
        Verifier(reference, key, warm, policy).check(warm)
    result = dict(model=key, runtime=ort.__version__, pairs=[], partitions=[])
    for i, (name, positions) in enumerate(schedules(key).items()):
        case = cases[name]
        prompt = case["ids"]
        tokens = [row["token"] for row in case["runs"]["level0"]]
        require(max(positions) <= len(tokens), "sequence ended before forced check")
        verifier = {p: Verifier(reference, key, prompt, p) for p in POLICY_PAIR}
        for j, position in enumerate(positions):
            history = prompt + tokens[: position - 1]
            order = POLICY_PAIR if (i + j) % 2 == 0 else POLICY_PAIR[::-1]
            row = dict(
                case=name, position=position, digest=fingerprint(history), order=order
            )
            for policy in order:
                method = verifier[policy].check
                start = time.perf_counter_ns()
                value = method(history)
                elapsed = time.perf_counter_ns() - start
                row[policy] = dict(**value, ns=elapsed)
            result["pairs"].append(row)
            save(dest.with_suffix(".partial"), result)
        print(key, name, "timed", flush=True)
    if key in CONTROLS:
        end = CONTROLS[key]
        for pos in splits(key):
            checkpoint = Verifier(reference, key, cases["control"]["ids"], "cached")
            full = (
                cases["control"]["ids"]
                + [r["token"] for r in cases["control"]["runs"]["level0"]][: end - 1]
            )
            cut = len(cases["control"]["ids"]) + pos - 1
            first = checkpoint.check(full[:cut])
            last = checkpoint.check(full)
            result["partitions"].append(
                dict(split=pos, first=first, last=last, digest=fingerprint(full))
            )
            print(key, "split", pos, last["result"], flush=True)
            save(dest.with_suffix(".partial"), result)
    dest.with_suffix(".partial").replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("key", choices=list(MODELS))
    p.add_argument("--records", type=Path, default=Path("records"))
    a = p.parse_args()
    run(a.assets, a.out, a.key, a.records)
