"""Standalone width sweep. Only needs a pinned model, NumPy, ONNX and ONNX Runtime.

Download https://huggingface.co/onnx-community/SmolLM2-135M-Instruct-ONNX/resolve/b8a5c0f183b78c55955a5364f610c36668b5e681/onnx/model_q4.onnx
Run python standalone.py model_q4.onnx. No tokenization or prior result files are used.
"""

import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

PROMPT = [
    1,
    9690,
    198,
    2683,
    359,
    253,
    5356,
    5646,
    11173,
    3365,
    3511,
    308,
    34519,
    28,
    7018,
    411,
    407,
    19712,
    8182,
    2,
    198,
    1,
    4093,
    198,
    21175,
    253,
    1165,
    11324,
    13930,
    282,
    4190,
    2531,
    30,
    13436,
    738,
    1876,
    7258,
    438,
    28,
    827,
    4741,
    781,
    28,
    284,
    1296,
    540,
    7258,
    438,
    30,
    20263,
    971,
    2548,
    30,
    2,
    198,
    1,
    520,
    9531,
    198,
]
TAIL = [
    57,
    5248,
    4421,
    288,
    4549,
    738,
    1876,
    7258,
    438,
    28,
    827,
    4741,
    781,
    28,
    284,
    1296,
    540,
    7258,
    438,
    30,
    198,
    198,
]


def build(path, level):
    m = onnx.load(path)
    count = 0
    for n in m.graph.node:
        if (n.domain, n.op_type) == ("com.microsoft", "MatMulNBits"):
            count += 1
            for i in reversed(range(len(n.attribute))):
                if n.attribute[i].name == "accuracy_level":
                    del n.attribute[i]
            n.attribute.append(onnx.helper.make_attribute("accuracy_level", level))
    if count != 210:
        raise ValueError("unexpected graph")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    with tempfile.TemporaryDirectory() as folder:
        fn = Path(folder) / "model.onnx"
        onnx.save(m, fn)
        del m
        s = ort.InferenceSession(str(fn), opts, providers=["CPUExecutionProvider"])
    if s.get_providers() != ["CPUExecutionProvider"]:
        raise ValueError("wrong execution provider")
    return s


def forward(s, tokens, state=None):
    past = [t.name for t in s.get_inputs() if t.name.startswith("past_key_values.")]
    if state is None:
        state = {k: np.zeros((1, 3, 0, 64), np.float32) for k in past}
    start = state[past[0]].shape[2]
    end = start + len(tokens)
    data = dict(state)
    data["attention_mask"] = np.ones((1, end), np.int64)
    data["input_ids"] = np.array([tokens], np.int64)
    data["position_ids"] = np.arange(start, end, dtype=np.int64)[None, :]
    out = dict(zip((o.name for o in s.get_outputs()), s.run(None, data), strict=True))
    scores = out["logits"][0, -1].copy()
    if not np.isfinite(scores).all():
        raise ValueError("invalid logits")
    kv = {k: out[k.replace("past_key_values.", "present.")] for k in past}
    return int(scores.argmax()), kv


def reproduce(path):
    with path.open("rb") as f:
        if (
            hashlib.file_digest(f, "sha256").hexdigest()
            != "eb0d67c7e3b7d40f42d681b5f2eff4cef78968afe3f76c954f987dd870327a2a"
        ):
            raise ValueError("unexpected model bytes")
    ort.disable_telemetry_events()
    reference, fast = (build(path, level) for level in (0, 4))
    current, accurate = forward(reference, PROMPT)
    _, past = forward(fast, PROMPT)
    winners = {}
    for i, t in enumerate(TAIL):
        if t != current:
            raise ValueError(f"reference trajectory first changed at {i + 1}")
        # Use the untouched prefix state available at this step, without slicing a later cache.
        winner, _ = forward(reference, TAIL[i:], past)
        winners[len(TAIL) - i] = winner
        candidate, past = forward(fast, [t], past)
        current, accurate = forward(reference, [t], accurate)
    reset, _ = forward(reference, PROMPT + TAIL)
    return {
        "version": ort.__version__,
        "threads": 1,
        "reference": current,
        "candidate": candidate,
        "reset": reset,
        "winners": [winners[i] for i in range(1, 23)],
    }


if __name__ == "__main__":
    print(json.dumps(reproduce(Path(sys.argv[1]))))
