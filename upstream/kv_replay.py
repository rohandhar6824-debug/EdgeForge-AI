"""Isolate cached history from the current MatMulNBits step using two CPU sessions.

Only accuracy_level is changed. Greedy level 0 supplies a common token history.
No custom operator, tokenizer, external service or training data is required.
"""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper

ort.disable_telemetry_events()
QWEN = "35fe34321ea9b1eaa43dfa648dd199903d01d93f97dc2b24fe1d16079ebea957"
QHASH = "ce3828fc5f9ac8b1b0654974953624b5d958fb786ff3c2b953fa0efc8375d8df"
SPECS = {
    QWEN: (197, 28, 8, 128),
    "eb0d67c7e3b7d40f42d681b5f2eff4cef78968afe3f76c954f987dd870327a2a": (
        210,
        30,
        3,
        64,
    ),
    "77b81bc8d2cb60c23a3399acba67dfa241d073764a4d1bdcce479747fb794aa6": (
        224,
        32,
        5,
        64,
    ),
}
PROMPT_HASH = "e29b502ecb820c937ffa2001f61ead1f7b14239e8f89e859032ef9bebe673da1"
MODES = (0, 4)


def ensure(ok, why):
    if not ok:
        raise ValueError(why)


def session(model, level, expected):
    count = 0
    for node in model.graph.node:
        if node.domain != "com.microsoft" or node.op_type != "MatMulNBits":
            continue
        count += 1
        attr = next((a for a in node.attribute if a.name == "accuracy_level"), None)
        if attr is None:
            node.attribute.append(helper.make_attribute("accuracy_level", level))
        else:
            attr.i = level
    ensure(count == expected, "model graph changed")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    s = ort.InferenceSession(
        model.SerializeToString(), opts, providers=["CPUExecutionProvider"]
    )
    ensure(s.get_providers() == ["CPUExecutionProvider"], "wrong provider")
    return s


def run_step(s, ids, cache, n, keys, names, heads, width, qwen):
    x = dict(zip(keys, cache, strict=True))
    x.update(
        input_ids=np.asarray([ids], np.int64),
        attention_mask=np.ones((1, n + len(ids)), np.int64),
        position_ids=np.arange(n, n + len(ids), dtype=np.int64)[None],
    )
    if qwen:
        del x["position_ids"]
    y, *past = s.run(names, x)
    ensure(
        all(a.shape == (1, heads, n + len(ids), width) for a in past),
        "wrong cache shape",
    )
    scores = y[0, -1].copy()
    ensure(np.isfinite(scores).all(), "nonfinite score")
    return scores, past


def describe(scores, reference, candidate):
    top = int(np.argmax(scores))
    high = float(scores[top])
    runner = float(np.partition(scores, -2)[-2])
    a, b = float(scores[reference]), float(scores[candidate])
    return dict(
        winner=top,
        lead=high - runner,
        reference_score=a,
        candidate_score=b,
        delta=a - b,
        sha256=hashlib.sha256(scores.tobytes()).hexdigest(),
    )


def compare(path):
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    ensure(sha in SPECS, "model hash mismatch")
    nodes, depth, heads, width = SPECS[sha]
    qwen = sha == QWEN
    stops = (151645, 151643) if qwen else (2, 0)
    limit = 32 if qwen else 192
    keys = [f"past_key_values.{i}.{v}" for i in range(depth) for v in ("key", "value")]
    names = ["logits"] + [x.replace("past_key_values.", "present.") for x in keys]

    def step_with(s, ids, cache, seen):
        return run_step(s, ids, cache, seen, keys, names, heads, width, qwen)

    model = onnx.load(path)
    sessions = {level: session(model, level, nodes) for level in MODES}
    del model
    prompt = json.loads(
        Path(__file__).with_name("qwen.json" if qwen else "prompt.json").read_text()
    )
    ids = prompt["ids"]
    digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    ensure(
        digest == prompt["digest"] == (QHASH if qwen else PROMPT_HASH), "wrong prompt"
    )
    history = {
        i: [np.empty((1, heads, 0, width), np.float32) for _ in keys] for i in MODES
    }
    seen = 0
    data = dict(
        model_sha=sha,
        prompt_hash=digest,
        ort=ort.__version__,
        onnx=onnx.__version__,
        numpy=np.__version__,
        arch=platform.machine(),
        system=platform.system(),
        provider="CPUExecutionProvider",
        nodes=nodes,
        threads=2,
        reference=[],
        candidate=[],
        events=[],
    )
    for step in range(1, limit + 1):
        base = {lv: step_with(sessions[lv], ids, history[lv], seen) for lv in MODES}
        a, b = (int(np.argmax(base[lv][0])) for lv in MODES)
        data["reference"].append(a)
        data["candidate"].append(b)
        if a != b:
            table = {}
            for source in MODES:
                for now in MODES:
                    y = (
                        base[now][0]
                        if now == source
                        else step_with(sessions[now], ids, history[source], seen)[0]
                    )
                    table[f"{source}/{now}"] = describe(y, a, b)
            data["events"].append(
                dict(
                    position=step,
                    prior_tokens=seen,
                    reference=a,
                    candidate=b,
                    cells=table,
                )
            )
        history = {lv: base[lv][1] for lv in MODES}
        seen += len(ids)
        ids = [a]
        if a in stops:
            break
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "model", type=Path, help="local pinned SmolLM2 or Qwen3 ONNX export"
    )
    print(json.dumps(compare(cli.parse_args().model), indent=2, allow_nan=False))
