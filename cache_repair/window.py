"""Post-hoc sweep at position 23 of the SmolLM2-135M queue example.

Use the previous release's raw session implementation instead of the new decoder.
Rebuild every suffix both incrementally and in one call. Prefix IDs come from a fresh
level-0 generation. Saved observed tokens are used only in the separate audit.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from verify import configuration, ensure, prompts

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "upstream"))
import kv_replay as old


def sweep(path):
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    ensure(digest == configuration["smol"]["sha"], "wrong model")
    n, depth, h, w = old.SPECS[digest]
    source = onnx.load(path)
    sessions = {lv: old.session(source, lv, n) for lv in (0, 4)}
    del source
    keys = [f"past_key_values.{i}.{role}" for i in range(depth) for role in ("key", "value")]
    outputs = ["logits"] + [s.replace("past_key_values.", "present.") for s in keys]

    def blank():
        return [np.empty((1, h, 0, w), np.float32) for _ in keys]

    def run(lv, values, cache):
        return old.run_step(sessions[lv], values, cache, cache[0].shape[2], keys, outputs, h, w, False)

    prompt = prompts("smol")["queue"]
    refcache, lowcache = blank(), blank()
    ids = prompt["ids"]
    emitted = []
    for pos in range(1, 24):
        y, nextref = run(0, ids, refcache)
        z, nextlow = run(4, ids, lowcache)
        a, b = int(y.argmax()), int(z.argmax())
        if pos == 23:
            break
        if a in configuration["smol"]["stop"]:
            raise ValueError("stop before selected event")
        emitted.append(a)
        ids = [a]
        refcache, lowcache = nextref, nextlow
    prefix = prompt["ids"] + emitted
    cells = []
    for width in range(1, len(emitted) + 1):
        suffix = prefix[-width:]
        start = [t[:, :, : len(prefix) - width, :].copy() for t in lowcache]
        bulk = run(0, suffix, start)[0]
        past = start
        for token in suffix:
            score, past = run(0, [token], past)
        cells.append(
            {
                "width": width,
                "batch": old.describe(bulk, a, b),
                "serial": old.describe(score, a, b),
            }
        )
    return {
        "runtime": ort.__version__,
        "sha": digest,
        "case": "queue",
        "step": 23,
        "prior": emitted,
        "prompt": prompt["digest"],
        "reference": old.describe(y, a, b),
        "candidate": old.describe(z, a, b),
        "reset": old.describe(run(0, prefix, blank())[0], a, b),
        "cells": cells,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("output", type=Path)
    a = cli.parse_args()
    result = sweep(a.model)
    with a.output.open("x") as f:
        json.dump(result, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    for mode in ("batch", "serial"):
        print(
            result["runtime"],
            mode,
            [c["width"] for c in result["cells"] if c[mode]["winner"] == result["reference"]["winner"]],
            flush=True,
        )
