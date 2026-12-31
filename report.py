"""Build the fixed v1.4 evidence dashboard, refusing stale numerical headlines."""

import json
from pathlib import Path

from audit import build, load, require, write
from protocol import PROMPTS

d = build()
write(d, ".")
require(
    d["total"]
    == dict(
        steps=1479,
        matched=1479,
        native=1,
        fast=16,
        exact=8,
        sequences=8,
        checks=2,
        early_stop=1,
    ),
    "revise headlines",
)
require(
    len(d["cross"]) == 15 and all(x["bulk_exact"] for x in d["checks"]),
    "review case text",
)
results = checks = perf = ""
for key, m in d["models"].items():
    cases = m["cases"]
    f = load("records", key + "-free")
    for task, v in cases.items():
        v.update(prompt=PROMPTS[task], text=f["items"][task]["text"])
    numbers = [sum(r["length"] for r in cases.values())] + [
        sum(len(r["diffs"][mode]) for r in cases.values())
        for mode in ("level4", "native")
    ]
    results += (
        f"<tr><th>{m['name']}</th>"
        + "".join(f"<td>{x}</td>" for x in numbers)
        + "<td>2 / 2</td></tr>"
    )
for x in d["checks"]:
    checks += f"<tr><th>{d['models'][x['key']]['name']}</th><td>{x['before']} → {x['after']}</td><td>{x['seconds']:.2f} s</td><td>{x['bulk_seconds']:.2f} s</td></tr>"
for phase, title in [
    ("prefill", "Mean time per prompt"),
    ("decode", "Mean time per cached token"),
]:
    perf += f'<h3 class="stack">{title}</h3><table><thead><tr><th>Model</th><th>Graph<br>ms</th><th>Native<br>ms</th><th>Saved</th><th>MatMul<br>share</th></tr></thead><tbody>'
    for m in d["models"].values():
        v = m["performance"][phase]
        style = "loss" if v["saved"] < 0 else ""
        perf += f'<tr><th>{m["name"]}</th><td>{v["graph"]:.2f}</td><td>{v["native"]:.2f}</td><td class="{style}">{v["saved"]:+.1f}%</td><td>{v["matmul"]:.1f}%</td></tr>'
    perf += "</tbody></table>"
s = Path("viewer.html.in").read_text()
for k, v in dict(
    RESULTS=results,
    CHECKS=checks,
    PERF=perf,
    JSON=json.dumps(d, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c"),
).items():
    s = s.replace("@@" + k + "@@", v)
Path("Quantivraxis-v1.4-Report.html").write_text(s, encoding="utf8")
