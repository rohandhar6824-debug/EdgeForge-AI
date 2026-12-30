"""Generate one greedy answer on CPU with a separate cache for this request."""

import argparse
import json
from pathlib import Path

from experiment import session
from generate import prompts, sequence
from guarded import stream
from prepare import stage
from protocol import MODELS, MODES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets", type=Path)
    p.add_argument("prompt")
    p.add_argument("--model", choices=list(MODELS), default="smol")
    p.add_argument(
        "--mode", choices=MODES + ("guarded", "bulk", "cached"), default="native"
    )
    p.add_argument("--tokens", type=int, default=96)
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    if not a.prompt.strip() or not 1 <= a.tokens <= 512:
        p.error("provide a prompt and a token limit between 1 and 512")
    t, ids, stops = prompts(a.assets, a.model, {"user": a.prompt})
    if len(ids["user"]) + a.tokens > 2048:
        p.error("reduce the prompt or reply length")
    folder = stage(a.assets, a.model)
    if a.mode in ("guarded", "bulk", "cached"):
        result = list(
            stream(
                folder,
                a.model,
                ids["user"],
                stops,
                a.tokens,
                bulk=a.mode == "bulk",
                cached=a.mode == "cached",
            )
        )
    else:
        s, _ = session(folder, a.model, a.mode)
        result = list(
            sequence(s, a.model, ids["user"], stops, limit=a.tokens, trace=False)
        )
    tokens = [r["token"] for r in result]
    text = t.decode(tokens, skip_special_tokens=True)
    if a.json:
        print(
            json.dumps(
                dict(
                    model=a.model,
                    mode=a.mode,
                    ids=tokens,
                    rechecks=[i + 1 for i, r in enumerate(result) if r.get("check")],
                    verification=[
                        dict(
                            position=i + 1,
                            processed=r["check"]["processed"],
                            reused=r["check"]["reused"],
                            calls=r["check"]["calls"],
                        )
                        for i, r in enumerate(result)
                        if r.get("check")
                    ],
                    text=text,
                    finish="stop" if tokens[-1] in stops else "limit",
                ),
                ensure_ascii=False,
            )
        )
    else:
        print(text)


if __name__ == "__main__":
    main()
