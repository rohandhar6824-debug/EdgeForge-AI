"""Recreate the archived standalone Quantivraxis AI 3.0 report offline."""

import argparse
import json
import re
from pathlib import Path

from verify import CHECKS, PROMPTS, ROOT, audit, check, load

LABELS = {
    "pilot": "Round robin",
    "ferry": "River ferry",
    "queue": "Circular buffer",
    "shade": "Sundial",
}


def render():
    out = ROOT / "results"
    report = audit(out)
    check(report == load(out / "summary.json"), "Check the saved data")
    zero = report["levels"]["0"]
    main = zero["decode"]
    alt = report["levels"]["4"]["decode"]
    memory = report["memory"]
    observed = {}
    table = ""
    for name, label in LABELS.items():
        entry = zero["prompts"][name]
        table += f"<tr><td>{label}</td><td>{entry['v2_ms']:.2f}</td><td>{entry['v3_ms']:.2f}</td><td>{entry['ratio']:.2f}×</td></tr>"
        observed[name] = {}
        for level in ("0", "4"):
            data = load(out / f"{name}-{level}.json")["records"]
            rows = [
                [x["ns"] / 1e6, y["ns"] / 1e6, *[x[k] for k in CHECKS]]
                for x, y in zip(data["v2"][1:], data["v3"][1:], strict=True)
            ]
            observed[name][level] = {"rows": rows, "prompt": PROMPTS[name]["text"]}
    chart = ""
    limit = max(memory[k][v + "_mib"] for k in ("short", "long") for v in ("v2", "v3"))
    for key, label in [("short", "1 input token"), ("long", "69 input tokens")]:
        chart += f'<div class="card"><h3>{label}</h3><div class="meters">'
        for v, version in (("v2", "2.0"), ("v3", "3.0")):
            value = memory[key][v + "_mib"]
            chart += f'<div class="bar"><div class="head"><span>Version {version}</span><b>{value:,.1f} MiB</b></div><div class="track"><div class="fill" style="width:{100 * value / limit:.3f}%"></div></div></div>'
        chart += "</div></div>"
    micro = ""
    for flag in (False, True):
        micro += "<h3>" + ("Stored offsets" if flag else "Default offset of 128") + "</h3>"
        micro += "<table><thead><tr><th>M × K × N</th><th>CPU<br>threads</th><th>2.0<br>ms</th><th>3.0<br>ms</th><th>FP32<br>ms</th></tr></thead><tbody>"
        for op in report["operators"]:
            if op["explicit"] != flag:
                continue
            dims = "×<wbr>".join(map(str, op["dims"]))
            micro += f"<tr><td>{dims}</td><td>{op['threads']}</td><td>{op['w8']['v2_ms']:.3f}</td><td>{op['w8']['v3_ms']:.3f}</td><td>{op['fp32']['v3_ms']:.3f}</td></tr>"
        micro += "</tbody></table>"
    fields = {
        "A": main["v2_ms"],
        "B": main["v3_ms"],
        "RATIO": main["ratio"],
        "PAIRED": main["median_of_ratios"],
        "L4A": alt["v2_ms"],
        "L4B": alt["v3_ms"],
        "PRA": zero["prefill"]["v2_ms"],
        "PRB": zero["prefill"]["v3_ms"],
    }
    fields = {k: f"{v:,.2f}" for k, v in fields.items()}
    fields.update(
        WINS=str(main["faster"]),
        PCT=f"{main['reduction_pct']:.1f}",
        TABLE=table,
        MEMORY=chart,
        DROP=f"{memory['short']['v2_mib'] - memory['short']['v3_mib']:.1f}",
        MICRO=micro,
        DATA=json.dumps(observed, separators=(",", ":")).replace("<", "\\u003c"),
    )
    return re.sub(r"@@([A-Z0-9]+)@@", lambda m: fields[m[1]], (ROOT / "template.html").read_text())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.parse_args().output.write_text(render())
