"""Fresh greedy replies. Reads prompts and model assets only, never the answer records."""

import argparse
import gc
from pathlib import Path

from extension import backend
from generate import prompts
from guarded import stream
from models import ort
from prepare import stage
from protocol import LIMIT, MODELS, PROMPTS, fingerprint, save
from scenarios import CASES, GAP, HORIZON


def run(root, out, key):
    out.mkdir(exist_ok=True, parents=True)
    dest = out / (key + "-live.json")
    if dest.exists():
        raise FileExistsError(dest)
    folder = stage(root, key)
    questions = CASES.copy()
    if key in ("qwen", "q25"):
        questions["control"] = PROMPTS["library"]
    _, ids, stops = prompts(root, key, questions)
    data = dict(
        model=key, runtime=ort.__version__, backend=backend(), gap=GAP, items={}
    )
    for name, p in ids.items():
        values = list(
            stream(
                folder,
                key,
                p,
                stops,
                LIMIT if name == "control" else HORIZON,
                trace=True,
                cached=True,
            )
        )
        data["items"][name] = dict(digest=fingerprint(p), rows=values)
        print(
            key,
            name,
            len(values),
            [
                (i + 1, row["first"]["token"], row["token"])
                for i, row in enumerate(values)
                if row["check"]
            ],
            flush=True,
        )
        save(dest.with_suffix(".partial"), data)
        gc.collect()
    dest.with_suffix(".partial").replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("key", choices=list(MODELS))
    a = p.parse_args()
    run(a.assets, a.out, a.key)
