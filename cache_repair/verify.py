"""Audit saved experiment records with Python 3.12 and no third-party packages."""

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
configuration = {
    "qwen": {
        "sha": "35fe34321ea9b1eaa43dfa648dd199903d01d93f97dc2b24fe1d16079ebea957",
        "count": 197,
        "layout": (28, 8, 128),
        "stop": (151645, 151643),
        "cap": 32,
        "vocab": 151936,
    },
    "smol": {
        "sha": "eb0d67c7e3b7d40f42d681b5f2eff4cef78968afe3f76c954f987dd870327a2a",
        "count": 210,
        "layout": (30, 3, 64),
        "stop": (2, 0),
        "cap": 192,
        "vocab": 49152,
    },
    "s360": {
        "sha": "77b81bc8d2cb60c23a3399acba67dfa241d073764a4d1bdcce479747fb794aa6",
        "count": 224,
        "layout": (32, 5, 64),
        "stop": (2, 0),
        "cap": 192,
        "vocab": 49152,
    },
}


def ensure(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def prompts(key):
    data = (ROOT / "prompts.json").read_bytes()
    ensure(
        hashlib.sha256(data).hexdigest()
        == "016b7b3ff8d67e0a70e2993e7e0e8adcd1100ad4c715da02b3dd4ca6726c73aa",
        "prompt inventory",
    )
    return json.loads(data)["qwen" if key == "qwen" else "smol"]


def validate(r, small=False):
    key, spec = r["model"], configuration[r["model"]]
    ensure(r["sha"] == spec["sha"] and sum(r["widths"].values()) == spec["count"], "model")
    ensure(r["provider"] == "CPUExecutionProvider" and r["threads"] == [2, 1], "settings")
    wanted = prompts(key)
    ensure(set(r["cases"]) == ({"pilot"} if small else set(wanted)), "case coverage")
    for case, row in r["cases"].items():
        ensure(row["prompt"] == digest(wanted[case]["ids"]) == wanted[case]["digest"], "prompt")
        limit = spec["cap"] if case == "pilot" else 64
        ref, alt = row["reference"], row["candidate"]
        ensure(len(alt) == len(ref) and ref == row["level0"], "reference replay")
        diffs = [i for i, (a, b) in enumerate(zip(ref, alt, strict=True), 1) if a != b]
        ensure(diffs == [event["step"] for event in row["events"]], "missing or spurious event")
        for method in ("level0", "level4", "block4"):
            ids = row[method]
            ensure(0 < len(ids) <= limit and (len(ids) == limit or ids[-1] in spec["stop"]), "length")
            ensure(not any(i in spec["stop"] for i in ids[:-1]), "after stop")
            ensure(0 < row["seconds"][method] < math.inf, "timing")
        for event in row["events"]:
            step, cells = event["step"], event["cells"]
            names = {"reference", "candidate", "full"}
            if step > 1:
                names.update(("retry", "swap", "keys", "values"))
                names.update("last" + str(w) for w in (4, 16, 64) if step >= w)
            ensure(set(cells) == names, "coverage")
            ensure(
                cells["reference"]["id"] == ref[step - 1] and cells["candidate"]["id"] == alt[step - 1],
                "reference ID",
            )
        emitted = []
        for block in row["blocks"]:
            d, v = block["draft"], block["verified"]
            ensure(len(d) == len(v) and 1 <= len(d) <= min(4, limit - len(emitted)), "block size")
            first = next(
                (i for i, (a, b) in enumerate(zip(d, v, strict=True), 1) if a != b or b in spec["stop"]),
                len(d),
            )
            ensure(first == block["used"], "invalid acceptance")
            emitted.extend(v[:first])
        ensure(emitted == row["block4"], "committed sequence")
