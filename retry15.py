"""Post-hoc diagnostic on every level-4 disagreement in the v1.5 panel."""

import argparse
from pathlib import Path

from audit import load
from experiment import require, session
from generate import initial, step
from models import ort
from prepare import stage
from protocol import MODELS, fingerprint, save


def run(assets, out, key):
    dest = out / (key + "-retry.json")
    require(not dest.exists(), "refusing to overwrite a diagnostic")
    panel = load(out, key + "-panel")
    require(
        ort.__version__ == panel["runtime"] and panel["model"] == key, "panel mismatch"
    )
    result = dict(model=key, runtime=ort.__version__, events=[])
    stock = verify = None
    for name, x in panel["items"].items():
        ref = x["runs"]["level0"]
        cand = x["runs"]["level4"]
        changed = [
            i
            for i, (a, b) in enumerate(zip(ref, cand, strict=True))
            if a["token"] != b["token"]
        ]
        if not changed:
            continue
        if stock is None:
            folder = stage(assets, key)
            stock = session(folder, key, "level4")[0]
            verify = session(folder, key, "level0")[0]
        state = initial(key)
        h = x["ids"].copy()
        for j in range(max(changed) + 1):
            current, updated = step(stock, key, h, state)
            require(current == cand[j], "level-4 baseline changed during replay")
            if j in changed:
                # Both calls use the same level-0 session. The first starts with
                # the earlier level-4 state. The second starts with zero past.
                retry, _ = step(verify, key, h, state)
                fresh, _ = step(verify, key, h, initial(key))
                result["events"].append(
                    dict(
                        case=name,
                        position=j + 1,
                        digest=fingerprint(h),
                        past=len(state[0]),
                        reproduced=current,
                        retry=retry,
                        rebuilt=fresh,
                    )
                )
                print(
                    key,
                    name,
                    j + 1,
                    ref[j]["token"],
                    cand[j]["token"],
                    retry["token"],
                    fresh["token"],
                    flush=True,
                )
            h.append(ref[j]["token"])
            state = updated
    save(dest, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("key", choices=list(MODELS))
    a = p.parse_args()
    run(a.assets, a.out, a.key)
