"""Fetch the pinned public models once. Use workloads.py separately to fetch the datasets."""

import sys
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from sources import SPECS, check


def fetch(url, path, digest):
    dst = Path(path)
    if not dst.exists():
        with TemporaryDirectory(dir=dst.parent) as folder:
            tmp = Path(folder) / "asset"
            with urlopen(url, timeout=240) as incoming, tmp.open("xb") as f:
                copyfileobj(incoming, f)
            check(tmp, digest)
            if not dst.exists():
                tmp.rename(dst)
    check(dst, digest)
    print("Verified", dst)


if __name__ == "__main__":
    for key in sys.argv[1:] or SPECS:
        spec = SPECS[key]
        fetch(spec["url"], spec["model"], spec["sha"])
        fetch(spec["token_url"], spec["tok"], spec["token_sha"])
