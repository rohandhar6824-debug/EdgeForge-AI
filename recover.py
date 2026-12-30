"""Reproduce the Qwen3 history/current interaction and check a full-prefix replay."""

import argparse
import hashlib
import json
from pathlib import Path

from core import top2
from experiment import feed, require, session
from extension import backend
from generate import initial, step
from models import ort, tokenizer
from prepare import stage
from protocol import fingerprint, save

METHODS = ("level0", "level4", "native")
POSITION = 28


def observe(s, history, cache, targets):
    scores = s.run(["logits"], feed(history, "qwen", cache))[0][0, -1]
    winner, gap = top2(scores)
    a, b = (float(scores[k]) for k in targets)
    return dict(
        winner=winner,
        lead=gap,
        reference_score=a,
        candidate_score=b,
        delta=a - b,
        sha256=hashlib.sha256(scores.tobytes()).hexdigest(),
    )


def run(assets, out):
    dest = out / "recovery.json"
    require(not dest.exists(), "choose a fresh output directory")
    folder = stage(assets, "qwen")
    prompt = json.loads(Path("upstream/qwen.json").read_text())
    baseline = json.loads(Path("upstream/qwen-132.json").read_text())
    require(
        fingerprint(prompt["ids"]) == baseline["prompt_hash"]
        and ort.__version__ == baseline["ort"],
        "wrong runtime or input",
    )
    a, b = baseline["reference"][POSITION - 1], baseline["candidate"][POSITION - 1]
    require(a != b, "case has no disagreement")
    t = tokenizer("qwen", assets)
    sessions = {m: session(folder, "qwen", m)[0] for m in METHODS}
    state = {m: initial("qwen") for m in METHODS}
    history = prompt["ids"].copy()
    for prior in baseline["reference"][: POSITION - 1]:
        for m in METHODS:
            y, state[m] = step(sessions[m], "qwen", history, state[m], False)
            require(y["token"] == prior, "different earlier path")
        history.append(prior)
    matrix = {}
    for source in METHODS:
        for current in METHODS:
            matrix[source + "/" + current] = observe(
                sessions[current], history, state[source], (a, b)
            )
    recomputed = {
        m: observe(sessions[m], history, initial("qwen"), (a, b)) for m in METHODS
    }
    data = dict(
        position=POSITION,
        runtime=ort.__version__,
        backend=backend(),
        history=history,
        digest=fingerprint(history),
        reference=a,
        candidate=b,
        reference_word=t.decode([a]),
        candidate_word=t.decode([b]),
        cells=matrix,
        rebuilt=recomputed,
    )
    out.mkdir(exist_ok=True, parents=True)
    save(dest, data)
    print(
        data["reference_word"],
        data["candidate_word"],
        "rebuilt",
        [(k, v["winner"]) for k, v in data["rebuilt"].items()],
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("assets", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    run(args.assets, args.out)
