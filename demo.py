"""Generate a small two-step cache counterexample from model weights alone."""

import argparse
import json
from pathlib import Path

from experiment import session
from generate import initial, prompts, step
from models import ort
from prepare import stage
from scenarios import CASES
from verifier import Verifier

KEY = "smol"


def demo(assets):
    # Selected after observing the full comparison. No recorded IDs are inputs.
    _, ids, stops = prompts(assets, KEY, {"merge": CASES["merge"]})
    history = ids["merge"].copy()
    folder = stage(assets, KEY)
    ref, fast = [session(folder, KEY, policy)[0] for policy in ("level0", "level4")]
    rstate, fstate = initial(KEY), initial(KEY)
    full = Verifier(ref, KEY, history, "bulk")
    cached = Verifier(ref, KEY, history, "cached")
    rows = []
    for pos in range(1, 17):
        a, rstate = step(ref, KEY, history, rstate, False)
        b, next_fast = step(fast, KEY, history, fstate, False)
        if pos in (15, 16):
            retry, _ = step(ref, KEY, history, fstate, False)
            rebuilt = full.check(history)
            own = cached.check(history)
            rows.append(
                dict(
                    position=pos,
                    reference=a["token"],
                    level4=b["token"],
                    retry=retry["token"],
                    rebuilt=rebuilt["result"]["token"],
                    cached=own["result"]["token"],
                    reused=own["reused"],
                    processed=own["processed"],
                )
            )
        # Aligned comparison. Keep each session's own cache, feed both the
        # same reference token even when their preferred next tokens differ.
        fstate = next_fast
        if a["token"] in stops:
            break
        history.append(a["token"])
    return dict(model=KEY, runtime=ort.__version__, prompt=CASES["merge"], rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets", type=Path)
    print(json.dumps(demo(p.parse_args().assets), indent=2))
