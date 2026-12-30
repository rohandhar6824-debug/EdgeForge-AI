"""Build the scalar control and compare ranks with ONNX Runtime dumps."""

import csv
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def main(paths):
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "scalar"
        src = Path(__file__).with_suffix(".cc")
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-O2",
                str(src),
                "-o",
                str(exe),
            ],
            check=True,
        )
        rows = list(csv.DictReader(io.StringIO(subprocess.check_output([str(exe)], text=True))))
    expected = {
        (int(x["bits"]), int(x["block"]), int(x["level"]), x["peak"]): int(x["winner"]) for x in rows
    }
    if len(expected) != 60:
        raise ValueError("incomplete oracle")
    for path in paths:
        saved = json.loads(Path(path).read_text())
        observed = {
            (x["bits"], x["block"], x["level"], x["peak"]): int(x["scores"][1] > x["scores"][0])
            for x in saved["rows"]
        }
        if set(expected) != set(observed) or len(saved["rows"]) != len(expected):
            raise ValueError("incomplete operator grid")
        matched = sum(expected[k] == observed[k] for k in expected)
        print(
            saved["runtime"],
            "scalar and runtime winners agree",
            matched,
            "of",
            len(expected),
        )
        if matched != len(expected):
            raise ValueError("platform-dependent disagreement, inspect results")


if __name__ == "__main__":
    main(sys.argv[1:] or sorted((Path(__file__).resolve().parent / "results").glob("witness-*.json")))
