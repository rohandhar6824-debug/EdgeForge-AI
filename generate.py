"""Cached greedy next-token predictions and aligned replay for CPU language models."""

import argparse
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
from jinja2.sandbox import ImmutableSandboxedEnvironment

from chat import TEMPLATES, encode
from core import top2
from experiment import empty, feed, require, session
from extension import backend
from models import ort, tokenizer
from prepare import stage
from protocol import LIMIT, MODELS, MODES, PROMPTS, fingerprint, save
from sources import SPECS, check


def prompts(root, key, questions=PROMPTS):
    tok = tokenizer(key, root)
    filename, _, sha = TEMPLATES[key]
    f = Path(root) / filename
    check(f, sha)
    text = f.read_text()
    if key != "qwen":
        text = json.loads(text)["chat_template"]
    template = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True
    ).from_string(text)
    stops = [tok.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")]
    require(len(set(stops)) == 2 and all(type(i) is int for i in stops), "stop tokens")
    result = {}
    for k, p in questions.items():
        s = template.render(
            messages=[{"role": "user", "content": p}],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        require(p in s and p.strip(), "empty or incomplete prompt")
        ids = encode(tok, s)
        require(0 < len(ids) <= 2048, "prompt exceeds supported length")
        result[k] = ids
    return tok, result, stops


def initial(key):
    return ((), empty(key))


def step(s, key, history, state, trace=True):
    prefix, cache = state
    x = feed(history, key, state)
    outputs = ["logits"] + [k.replace("past_key_values.", "present.") for k in cache]
    y, *updates = s.run(outputs, x)
    require(
        y.ndim == 3 and y.shape[:2] == (1, 1) and y.dtype == np.float32,
        "unexpected logits",
    )
    token, gap = top2(y[0, -1])
    result = {"token": token, "gap": gap}
    _, heads, width = SPECS[key]["layout"]
    current = dict(zip(cache, updates, strict=True))
    if trace:
        h = hashlib.sha256()
    for a in current.values():
        require(
            a.shape == (1, heads, len(history), width) and a.dtype == np.float32,
            "bad cache layout",
        )
        if trace:
            z = a[:, :, len(prefix) :]
            require(np.isfinite(z).all(), "nonfinite cache")
            h.update(z.tobytes())
        a.setflags(write=False)
    if trace:
        result.update(logits=hashlib.sha256(y.tobytes()).hexdigest(), kv=h.hexdigest())
    return result, (tuple(history), current)


def sequence(s, key, prompt, stops, reference=None, limit=LIMIT, trace=True):
    history = list(prompt)
    state = initial(key)
    n = limit if reference is None else len(reference)
    require(0 < n <= limit and len(history) + n <= 2048, "unsupported length")
    for i in range(n):
        row, state = step(s, key, history, state, trace)
        yield row
        chosen = row["token"] if reference is None else reference[i]
        if chosen in stops:
            break
        history.append(chosen)


def run(root, out, key):
    folder = stage(root, key)
    tok, ids, stops = prompts(root, key)
    place = Path(out)
    place.mkdir(exist_ok=True, parents=True)
    dest = place / (key + "-long.json")
    require(not dest.exists(), "use a fresh output folder")
    data = dict(
        key=key,
        model_sha=SPECS[key]["sha"],
        runtime=ort.__version__,
        backend=backend(),
        limit=LIMIT,
        stops=stops,
        items={
            k: dict(prompt=PROMPTS[k], tokens=val, digest=fingerprint(val), runs={})
            for k, val in ids.items()
        },
    )
    for mode in MODES:
        s, _ = session(folder, key, mode)
        for name, item in data["items"].items():
            runs = item["runs"]
            ref = None if mode == "level0" else [r["token"] for r in runs["level0"]]
            rows = []
            for row in sequence(s, key, item["tokens"], stops, ref):
                rows.append(row)
                if len(rows) % 64 == 0:
                    print(key, mode, name, len(rows), flush=True)
            runs[mode] = rows
            if ref is None:
                item["reference_text"] = tok.decode(
                    [r["token"] for r in rows], skip_special_tokens=True
                )
            else:
                diff = [
                    i + 1
                    for i, (r, t) in enumerate(zip(rows, ref, strict=True))
                    if r["token"] != t
                ]
                print(key, mode, name, "changes", len(diff), diff[:5], flush=True)
            save(dest.with_suffix(".partial"), data)
        del s
        gc.collect()
    dest.with_suffix(".partial").replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets")
    parser.add_argument("out")
    parser.add_argument("model", choices=list(MODELS))
    a = parser.parse_args()
    run(a.assets, a.out, a.model)
