"""Build the standalone offline v1.5 report from audited records."""

import json
from pathlib import Path

from audit15 import build, require
from protocol import MODELS
from scenarios import CASES


def generate():
    d, _ = build()
    main = d["fresh"]
    t = d["forced"]
    require(
        main
        == dict(replies=24, decisions=768, exact=24, rechecks=0, level4=15, native=0)
        and t["pairs"] == 96
        and t["bulk"]["differences"] == 0
        and t["cached"]["differences"] == 0
        and t["saved_pct"] > 0,
        "Review prose for changed results",
    )
    for key, expected in (("qwen", [(127, 323, 8266)]), ("q25", [(115, 11, 11)])):
        live = d["models"][key]["cases"]["control"]["live"]
        require(
            live["exact"]
            and [(e["step"], e["before"], e["after"]) for e in live["events"]]
            == expected,
            "changed control",
        )
    require(
        all(v["token"] == v["reference"] for v in d["partitions"])
        and any(
            len({v["gap"] for v in d["partitions"] if v["model"] == key}) > 1
            for key in ("qwen", "q25")
        ),
        "changed split comparison",
    )
    html = Path("viewer15.html.in").read_text()
    table = ""
    for k, name in MODELS.items():
        m = d["models"][k]
        s = m["fresh"]

        def diff(method):
            return sum(len(m["cases"][n]["differences"][method]) for n in CASES)

        table += f'<tr><th scope="row">{name}</th><td>{diff("level4")}</td><td>{diff("native")}</td><td>{s["saved_pct"]:.1f}%</td></tr>\n'
    data = dict(names=MODELS, prompts=CASES, results=d)
    labels = {
        "SAVED": f"{t['saved_pct']:.1f}",
        "BULK": f"{t['bulk']['total_ns'] / 1e9:.2f}",
        "CACHED": f"{t['cached']['total_ns'] / 1e9:.2f}",
        "BINPUT": f"{t['bulk']['inputs']:,}",
        "CINPUT": f"{t['cached']['inputs']:,}",
        "WIDTH": f"{100 - t['saved_pct']:.2f}",
        "WINS": str(t["cached_faster"]),
        "RETRY": str(d["still_different"]["retry"]),
        "REBUILD": str(d["still_different"]["rebuilt"]),
        "TABLE": table,
        "DATA": json.dumps(data, separators=(",", ":")).replace("<", "\\u003c"),
    }
    for label, value in labels.items():
        html = html.replace("@@" + label + "@@", value)
    require("@@" not in html, "template error")
    Path("Quantivraxis-v1.5-Report.html").write_text(html, encoding="utf8")


if __name__ == "__main__":
    generate()
