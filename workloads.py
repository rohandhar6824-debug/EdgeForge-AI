"""Deterministic public validation subsets and held-out generation prompts."""

import hashlib
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

from sources import check

DATA = {
    "arc": (
        "https://huggingface.co/datasets/allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/ARC-Easy/validation-00000-of-00001.parquet",
        "ed890ff1e4cef7a7140d3a30dcea3ed2c9d467c6458f447ad9ef0176d8dcbb74",
    ),
    "ob": (
        "https://huggingface.co/datasets/allenai/openbookqa/resolve/388097ea7776314e93a529163e0fea805b8a6454/main/validation-00000-of-00001.parquet",
        "35370b9cfee8c1ff325ccc74adc434d12c47ca0ac3244aa87f3fa77069285206",
    ),
}
LETTERS = "ABCD"


def fetch(root):
    for name, (url, sha) in DATA.items():
        path = Path(root) / (name + ".parquet")
        if not path.exists():
            with urlopen(url, timeout=180) as src, path.open("xb") as dst:
                copyfileobj(src, dst)
        check(path, sha)


def subset(root, key, count=32):
    import pyarrow.parquet as pq

    path = Path(root) / (key + ".parquet")
    check(path, DATA[key][1])
    raw = pq.read_table(path).to_pylist()
    ok = [
        x
        for x in raw
        if x["choices"]["label"] == list(LETTERS) and x["answerKey"] in list(LETTERS)
    ]
    # Per-ID ranking fixed before inference. No filtering on predictions or correct option.
    return sorted(
        ok, key=lambda x: hashlib.sha256(("ef06:" + x["id"]).encode()).digest()
    )[:count]


def prompt(row):
    question = row.get("question", row.get("question_stem"))
    choices = "\n".join(
        k + ". " + s for k, s in zip(LETTERS, row["choices"]["text"], strict=True)
    )
    return (
        "Choose the correct answer. Reply with one letter.\nQuestion: "
        + question
        + "\n"
        + choices
        + "\nAnswer:"
    )


if __name__ == "__main__":
    fetch(".")
