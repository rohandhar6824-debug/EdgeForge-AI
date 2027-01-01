"""Greedy decoding on the unchanged native MatMulNBits nodes. One library per process."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np

from binding import ROOT, Session, digest

PROMPTS = json.loads((ROOT / "prompts.json").read_text())
KEYS = [f"past_key_values.{i}.{k}" for i in range(28) for k in ("key", "value")]
PRESENT = [k.replace("past_key_values", "present") for k in KEYS]


def generate(model, ids, steps):
    past = 0
    cache = [np.empty((1, 8, 0, 128), np.float32) for _ in KEYS]
    for _ in range(steps):
        end = past + len(ids)
        inputs = {"input_ids": np.array([ids], np.int64), "attention_mask": np.ones((1, end), np.int64)}
        inputs.update(zip(KEYS, cache, strict=True))
        logits = np.empty((1, len(ids), 151936), np.float32)
        cache = [np.empty((1, 8, end, 128), np.float32) for _ in KEYS]
        outputs = {"logits": logits}
        outputs.update(zip(PRESENT, cache, strict=True))
        ns = model.run(inputs, outputs)
        if not np.isfinite(logits).all():
            raise ArithmeticError("Nonfinite logits")
        ids = [int(logits[0, -1].argmax())]
        kv = hashlib.sha256()
        for t in cache:
            if not np.isfinite(t).all():
                raise ArithmeticError("Nonfinite KV")
            kv.update(t)
        yield {
            "id": ids[0],
            "ns": ns,
            "logits_sha256": hashlib.sha256(logits).hexdigest(),
            "kv_sha256": kv.hexdigest(),
        }
        past = end


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("library", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("level", type=int, choices=[0, 4])
    p.add_argument("prompt", choices=list(PROMPTS))
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=32, choices=range(2, 129), metavar="2-128")
    p.add_argument("--threads", type=int, default=2, choices=[1, 2])
    a = p.parse_args()
    graph = a.base / f"level{a.level}.onnx"
    with Session(a.library, graph, a.threads) as model:
        list(generate(model, PROMPTS["pilot"]["ids"], 2))
        rows = list(generate(model, PROMPTS[a.prompt]["ids"], a.steps))
        report = {
            "library_sha256": digest(a.library),
            "ort": model.version,
            "build": model.info,
            "threads": a.threads,
            "model_sha256": digest(graph),
            "level": a.level,
            "prompt": a.prompt,
            "prompt_ids": PROMPTS[a.prompt]["ids"],
            "records": rows,
        }
    print(
        a.out.name,
        report["ort"],
        a.prompt,
        "prefill ms",
        round(rows[0]["ns"] / 1e6, 2),
        "decode median ms",
        round(statistics.median(x["ns"] for x in rows[1:]) / 1e6, 2),
        "first id",
        rows[0]["id"],
        "hash",
        rows[0]["logits_sha256"][:12],
        flush=True,
    )
    with a.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
