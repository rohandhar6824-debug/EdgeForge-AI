"""Check the saved four-way cache probes without any third-party dependencies."""

import hashlib
import json
import math
from pathlib import Path

if __package__:
    from .get_model import FILES
else:
    from get_model import FILES

ROOT = Path(__file__).resolve().parent
TABLE = ("0/0", "0/4", "4/0", "4/4")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def verify(data, key, ver, root=ROOT):
    spec = {"smol": 210, "s360": 224, "qwen": 197}
    pr = json.loads(
        (root / ("qwen.json" if key == "qwen" else "prompt.json")).read_text()
    )
    ids = pr["ids"]
    require(
        data["prompt_hash"]
        == pr["digest"]
        == hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest(),
        "prompt identity",
    )
    require(
        data["ort"] == ver
        and data["provider"] == "CPUExecutionProvider"
        and data["model_sha"] == FILES[key][1]
        and data["nodes"] == spec[key]
        and data["threads"] == 2,
        "wrong identity",
    )
    a, b = data["reference"], data["candidate"]
    require(
        len(a) == len(b) == (32 if key == "qwen" else 192)
        and all(type(x) is int and x >= 0 for x in a + b),
        "invalid tokens",
    )
    indices = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    events = data["events"]
    require(len(indices) == len(events), "missing events")
    for i, e in zip(indices, events, strict=True):
        require(
            e["position"] == i + 1
            and e["reference"] == a[i]
            and e["candidate"] == b[i]
            and e["prior_tokens"] == (0 if not i else len(ids) + i - 1),
            "event position",
        )
        cells = e["cells"]
        require(set(cells) == set(TABLE), "four cells required")
        require(
            cells["0/0"]["winner"] == a[i] and cells["4/4"]["winner"] == b[i],
            "wrong diagonal",
        )
        for v in cells.values():
            high, low = v["reference_score"], v["candidate_score"]
            require(
                all(math.isfinite(x) for x in (high, low, v["lead"]))
                and v["lead"] >= 0
                and high - low == v["delta"],
                "score mismatch",
            )
            require(len(bytes.fromhex(v["sha256"])) == 32, "score fingerprint")
            require(type(v["winner"]) is int and v["winner"] >= 0, "winner")
            if v["winner"] in (a[i], b[i]):
                sign = 1 if v["winner"] == a[i] else -1
                require(sign * v["delta"] >= v["lead"], "lead inconsistent")
    return events


def report(root=ROOT):
    output = []
    for key in FILES:
        for v, ver in [("127", "1.27.0"), ("132", "1.32.0")]:
            d = json.loads((root / (key + "-" + v + ".json")).read_text())
            verify(d, key, ver, root)
            for e in d["events"]:
                output.append(dict(model=key, runtime=ver, **e))
    return output


if __name__ == "__main__":
    events = report()
    print("model ORT position winners by history/current", *TABLE)
    for e in events:
        print(
            e["model"],
            e["runtime"],
            e["position"],
            *[e["cells"][k]["winner"] for k in TABLE],
        )
    print("Validated", len(events), "events")
