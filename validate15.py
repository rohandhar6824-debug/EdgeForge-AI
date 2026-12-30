"""Common-history next-token experiment. These runs are not used for timings."""

import argparse
import gc
from pathlib import Path

from experiment import require, session
from extension import backend
from generate import prompts, sequence
from models import ort
from prepare import stage
from protocol import MODELS, fingerprint, save
from scenarios import CASES, HORIZON
from sources import SPECS


def run(assets, out, key):
    out.mkdir(parents=True, exist_ok=True)
    dest = out / (key + "-panel.json")
    require(not dest.exists(), "choose a new output path")
    folder = stage(assets, key)
    _, prompts_by_id, stops = prompts(assets, key, CASES)
    data = dict(
        model=key,
        model_sha=SPECS[key]["sha"],
        runtime=ort.__version__,
        backend=backend(),
        stops=stops,
        items={
            name: dict(ids=ids, digest=fingerprint(ids), text=CASES[name], runs={})
            for name, ids in prompts_by_id.items()
        },
    )
    for method in ("level0", "level4", "native"):
        s, _ = session(folder, key, method)
        for name, item in data["items"].items():
            runs = item["runs"]
            ref = [r["token"] for r in runs["level0"]] if "level0" in runs else None
            rows = list(sequence(s, key, item["ids"], stops, ref, limit=HORIZON))
            runs[method] = rows
            save(dest.with_suffix(".partial"), data)
            print(key, method, name, len(rows), flush=True)
        del s
        gc.collect()
    dest.with_suffix(".partial").replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("key", choices=list(MODELS))
    a = p.parse_args()
    run(a.assets, a.out, a.key)
