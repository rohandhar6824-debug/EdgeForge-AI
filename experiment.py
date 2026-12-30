"""CPU model comparison. The user supplies local weights and datasets."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import onnx
from onnx import helper as h
from onnx import numpy_helper as nh

from chat import TEMPLATES, encode
from core import top2
from dataset import source
from models import opt, ort, tokenizer
from residual import revise
from sources import SPECS, check
from workloads import LETTERS, prompt

MODES = ["level0", "level4", "residual", "third"]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def last(m):
    n = m.graph.node[-1]
    require(
        n.op_type in ("MatMul", "MatMulNBits") and list(n.output) == ["logits"],
        "unexpected head",
    )
    m.graph.initializer.append(nh.from_array(np.array([-1], np.int64), "ef_last_index"))
    g = h.make_node(
        "Gather",
        [n.input[0], "ef_last_index"],
        ["ef_last_hidden"],
        axis=1,
        name="ef_last",
    )
    n.input[0] = "ef_last_hidden"
    m.graph.node.insert(len(m.graph.node) - 1, g)
    next(o for o in m.graph.output if o.name == "logits").type.tensor_type.shape.dim[
        1
    ].dim_value = 1


def session(folder, key, mode, profile=None):
    graph = onnx.load(folder / "base.onnx", load_external_data=False)
    last(graph)
    counts = revise(graph, mode)
    require(
        counts["level0"] + counts["level4"] == SPECS[key]["count"],
        "unexpected coverage",
    )
    options = opt()
    if profile is not None:
        options.enable_profiling = True
        options.profile_file_prefix = str(profile)
    if mode == "native":
        from extension import register

        register(options)
    with NamedTemporaryFile(dir=folder, suffix=".onnx", delete=False) as output:
        tmp = Path(output.name)
        output.write(graph.SerializeToString())
    try:
        s = ort.InferenceSession(str(tmp), options, providers=["CPUExecutionProvider"])
    finally:
        tmp.unlink()
    require(s.get_providers() == ["CPUExecutionProvider"], "provider")
    return s, counts


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def inputs(root, key, samples=None):
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    name, _, sha = TEMPLATES[key]
    f = Path(root) / name
    check(f, sha)
    template = f.read_text(encoding="utf8")
    if key != "qwen":
        template = json.loads(template)["chat_template"]
    template = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True
    ).from_string(template)
    t = tokenizer(key, root)
    seq = [encode(t, x) for x in LETTERS]
    require(all(len(x) == 1 for x in seq), "letter tokenization")
    rows = []
    for i, (g, r) in enumerate(source(root, True) if samples is None else samples):
        text = prompt(r).removesuffix("\nAnswer:")
        txt = template.render(
            messages=[dict(role="user", content=text)],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        require(text in txt, "template lost user input")
        ids = encode(t, txt)
        require(0 < len(ids) <= 2048, "context")
        rows.append(
            (
                ids,
                dict(
                    index=i,
                    group=g,
                    source_id=r["id"],
                    gold=r["answerKey"],
                    length=len(ids),
                    digest=digest(ids),
                ),
            )
        )
    return rows, [x[0] for x in seq]


def empty(key):
    depth, heads, width = SPECS[key]["layout"]
    return {
        f"past_key_values.{l}.{n}": np.empty((1, heads, 0, width), np.float32)
        for l in range(depth)
        for n in ["key", "value"]
    }


def feed(ids, key, base=None):
    prefix, cache = base if base else ((), empty(key))
    k = len(prefix)
    require(
        k < len(ids) and tuple(ids[:k]) == tuple(prefix),
        "prefix mismatch or empty suffix",
    )
    f = dict(
        input_ids=np.asarray([ids[k:]], dtype=np.int64),
        attention_mask=np.ones((1, len(ids)), np.int64),
        **cache,
    )
    if key != "qwen":
        f["position_ids"] = np.arange(k, len(ids), dtype=np.int64)[None]
    return f


def common(rows):
    shared = []
    for values in zip(*(ids for ids, _ in rows)):
        if len(set(values)) != 1:
            break
        shared.append(values[0])
    return shared[: min(len(ids) for ids, _ in rows) - 1]


def prepare(s, key, prefix):
    require(bool(prefix), "no common prefix")
    names = [name.replace("past_key_values.", "present.") for name in empty(key)]
    cache = dict(zip(empty(key), s.run(names, feed(prefix, key)), strict=True))
    for a in cache.values():
        require(a.shape[2] == len(prefix) and np.isfinite(a).all(), "invalid cache")
        a.setflags(write=False)
    return tuple(prefix), cache


def measure(s, key, ids, letters, base=None):
    scores = s.run(["logits"], feed(ids, key, base))[0][0, -1]
    token, gap = top2(scores)
    a = scores[letters]
    choice, margin = top2(a)
    return dict(
        token=token, gap=gap, choice=LETTERS[choice], margin=margin, values=a.tolist()
    )
