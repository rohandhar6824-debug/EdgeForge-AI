"""Cross-check the targeted replay sweep with the main diagnostic, if available."""

import argparse
import csv
import json
import math
from pathlib import Path

from verify import ROOT, configuration, ensure, prompts


def check_window(run, ver, case=None):
    ensure(run["runtime"] == ver and run["sha"] == configuration["smol"]["sha"], "window identity")
    ensure(
        run["prompt"] == prompts("smol")["queue"]["digest"]
        and run["step"] == 23
        and run["case"] == "queue",
        "wrong case",
    )
    ensure(
        len(run["prior"]) == 22 and [c["width"] for c in run["cells"]] == list(range(1, 23)),
        "window inventory",
    )
    a, b = run["reference"]["winner"], run["candidate"]["winner"]

    def check(y):
        f, g = y["reference_score"], y["candidate_score"]
        ensure(math.isfinite(f) and math.isfinite(g) and f - g == y["delta"], "invalid margin")
        ensure(
            math.isfinite(y["lead"]) and y["lead"] >= 0 and len(bytes.fromhex(y["sha256"])) == 32,
            "invalid logit",
        )
        if a != b and y["winner"] in (a, b):
            ensure(y["delta"] * (1 if y["winner"] == a else -1) >= y["lead"], "winner")

    for c in (run["reference"], run["candidate"], run["reset"]):
        check(c)
    for cell in run["cells"]:
        check(cell["batch"])
        check(cell["serial"])
    ensure(run["cells"][0]["serial"] == run["cells"][0]["batch"], "identical call mismatch")
    if case is not None:
        ensure(
            run["prior"] == case["reference"][:22]
            and a == case["reference"][22]
            and b == case["candidate"][22],
            "probe mismatch",
        )
        if a != b:
            event = next(e["cells"] for e in case["events"] if e["step"] == 23)
            linked = {
                "reference": run["reference"],
                "candidate": run["candidate"],
                "full": run["reset"],
                "retry": run["cells"][0]["batch"],
                "last4": run["cells"][3]["batch"],
                "last16": run["cells"][15]["batch"],
            }
            for key, c in linked.items():
                ensure(
                    event[key] == {"id": c["winner"], "delta": c["delta"], "sha": c["sha256"]},
                    "window rerun changed",
                )
    return [
        (
            ver,
            c["width"],
            a,
            b,
            c["batch"]["winner"],
            c["serial"]["winner"],
            c["batch"]["delta"],
            c["serial"]["delta"],
        )
        for c in run["cells"]
    ]


def audit(folder):
    rows = []
    for suffix, v in (("127", "1.27.0"), ("132", "1.32.0")):
        records = folder / f"smol-{suffix}.json"
        case = json.loads(records.read_text())["cases"]["queue"] if records.exists() else None
        run = json.loads((folder / f"window-{suffix}.json").read_text())
        checks = check_window(run, v, case)
        alternate = json.loads((folder / f"serialcheck-{suffix}.json").read_text())
        ensure(alternate["version"] == v and alternate["threads"] == 1, "standalone identity")
        ensure(
            all(alternate[k] == run[k]["winner"] for k in ("reference", "candidate", "reset")),
            "standalone anchors changed",
        )
        ensure([x[4] for x in checks] == alternate["winners"], "one-thread replay changed")
        rows.extend(checks)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = audit(args.results)
    if args.out:
        with args.out.open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(
                [
                    "version",
                    "width",
                    "reference",
                    "candidate",
                    "batch",
                    "serial",
                    "batch_margin",
                    "serial_margin",
                ]
            )
            w.writerows(rows)
    for version in ("1.27.0", "1.32.0"):
        for col, mode in [(4, "batch"), (5, "serial")]:
            print(
                version,
                mode,
                "widths recovering reference",
                [r[1] for r in rows if r[0] == version and r[col] == r[2]],
            )
