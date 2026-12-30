"""Only download and verify fixed test files when invoked as a script."""

import hashlib
from pathlib import Path

from assets import fetch
from workloads import DATA, LETTERS, check, prompt, subset

TEST = {
    "arc": ("4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177", 640),
    "ob": ("cd5483e366daa230c1c87bbdc512d8b7229f14f6dd04d19fc8b1a3855aaaa8a3", 384),
}


def stem(r):
    return " ".join(r.get("question", r.get("question_stem")).casefold().split())


def source(root, fresh=False):
    import pyarrow.parquet as pq

    seen = set()
    ids = set()
    out = []
    for key in TEST:
        for row in subset(root, key, 9999):
            seen.add(stem(row))
            ids.add((key, row["id"]))
    skip = source(root) if fresh else []
    for key, row in skip:
        ids.add((key, row["id"]))
        seen.add(stem(row))
    for key, (sha, count) in TEST.items():
        if fresh:
            count = 32
        path = Path(root) / (key + "-test.parquet")
        check(path, sha)
        candidates = pq.read_table(path).to_pylist()
        ordered = sorted(
            candidates,
            key=lambda r: hashlib.sha256(("ef09:" + r["id"]).encode()).digest(),
        )
        for r in ordered:
            if r["choices"]["label"] != list(LETTERS) or r["answerKey"] not in list(
                LETTERS
            ):
                continue
            if stem(r) in seen or (key, r["id"]) in ids:
                continue
            seen.add(stem(r))
            ids.add((key, r["id"]))
            out.append((key, r))
            count -= 1
            if count == 0:
                break
        if count:
            raise ValueError("too few new questions")
    if len({prompt(x) for _, x in out}) != (64 if fresh else 1024):
        raise ValueError("duplicate inputs")
    return out


if __name__ == "__main__":
    for key, (sha, _) in TEST.items():
        fetch(DATA[key][0].replace("validation-", "test-"), key + "-test.parquet", sha)
