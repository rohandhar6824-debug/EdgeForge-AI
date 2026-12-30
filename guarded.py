"""Greedy generation with a lazy, history-correct level-0 replay on close calls."""

import argparse
import time
from pathlib import Path

from experiment import require, session
from generate import initial, prompts, step
from models import ort
from prepare import stage
from protocol import LIMIT, MODELS, fingerprint, save
from scenarios import GAP as THRESHOLD
from verifier import Verifier


def stream(
    folder,
    key,
    prompt,
    stops,
    limit,
    *,
    trace=False,
    bulk=False,
    cached=False,
    make=session,
    advance=step,
):
    require(
        0 < len(prompt) and 0 < limit <= 512 and len(prompt) + limit <= 2048,
        "invalid request",
    )
    state = initial(key)
    require(not (bulk and cached), "conflicting replay policies")
    main = make(folder, key, "native")[0]
    verifier = None
    policy = "bulk" if bulk else ("cached" if cached else "guarded")
    history = prompt.copy()
    for i in range(limit):
        first, state = advance(main, key, history, state, trace)
        token = first["token"]
        check = None
        if first["gap"] <= THRESHOLD:
            begin = time.perf_counter_ns()
            cold = verifier is None
            if cold:
                verifier = Verifier(
                    make(folder, key, "level0")[0], key, prompt, policy, advance=advance
                )
            check = verifier.check(history, trace)
            token = check["result"]["token"]
            check.update(cold=cold, elapsed_ns=time.perf_counter_ns() - begin)
        yield dict(first=first, token=token, check=check)
        if token in stops:
            break
        history.append(token)


def run(assets, out, key, bulk=False):
    out.mkdir(exist_ok=True, parents=True)
    dest = out / (key + ("-bulk-live.json" if bulk else "-free.json"))
    require(not dest.exists(), "choose a fresh output folder")
    folder = stage(assets, key)
    tok, ids, stops = prompts(assets, key)
    data = dict(model=key, threshold=THRESHOLD, runtime=ort.__version__, items={})
    for name in ("library",) if bulk else ("library", "schedule"):
        rows = []
        for r in stream(folder, key, ids[name], stops, LIMIT, trace=True, bulk=bulk):
            rows.append(r)
            if r["check"]:
                print(
                    key,
                    name,
                    len(rows),
                    r["first"]["token"],
                    r["token"],
                    r["check"]["elapsed_ns"] / 1e9,
                    flush=True,
                )
        data["items"][name] = dict(
            digest=fingerprint(ids[name]),
            rows=rows,
            text=tok.decode([r["token"] for r in rows], skip_special_tokens=True),
        )
        print(key, name, len(rows), "complete", flush=True)
        save(dest.with_suffix(".partial"), data)
    dest.with_suffix(".partial").replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("key", choices=list(MODELS))
    p.add_argument(
        "--bulk",
        action="store_true",
        help="run the exploratory story test with single-call verification",
    )
    args = p.parse_args()
    run(args.assets, args.out, args.key, args.bulk)
