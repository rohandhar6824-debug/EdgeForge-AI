"""Exploratory check of bulk level-0 replay at each close native decision."""

import argparse
import gc
import json
from pathlib import Path

from experiment import require, session
from generate import initial, step
from guarded import THRESHOLD
from models import ort
from prepare import stage
from protocol import MODELS, fingerprint, save


def run(root, out):
    dest = out / "bulk.json"
    require(not dest.exists(), "use a fresh output directory")
    events = []
    for key in MODELS:
        d = json.loads((out / (key + "-long.json")).read_text())
        s = None
        for name, item in d["items"].items():
            history = item["tokens"].copy()
            for i, first in enumerate(item["runs"]["native"]):
                ref = item["runs"]["level0"][i]
                if first["gap"] <= THRESHOLD:
                    if s is None:
                        s = session(stage(root, key), key, "level0")[0]
                    y, _ = step(s, key, history, initial(key), True)
                    events.append(
                        dict(
                            key=key,
                            prompt=name,
                            position=i + 1,
                            length=len(history),
                            digest=fingerprint(history),
                            bulk=y,
                        )
                    )
                    print(
                        key,
                        name,
                        i + 1,
                        first["token"],
                        ref["token"],
                        y["token"],
                        y["gap"],
                        flush=True,
                    )
                history.append(ref["token"])
        del s
        gc.collect()
    save(dest, dict(runtime=ort.__version__, events=events))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("assets", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    run(args.assets, args.out)
