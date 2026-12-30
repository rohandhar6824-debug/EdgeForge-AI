"""Only use the Python standard library for downloads, separately from model execution."""

import argparse
from pathlib import Path

from assets import fetch
from chat import TEMPLATES
from dataset import TEST
from sources import SPECS
from workloads import DATA


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("models", nargs="*")
    ap.add_argument(
        "--model-only", action="store_true", help="Skip all benchmark datasets"
    )
    args = ap.parse_args()
    models = args.models or list(SPECS)
    if not set(models) <= set(SPECS):
        ap.error("supported models are " + ", ".join(SPECS))
    folder = args.folder
    folder.mkdir(exist_ok=True, parents=True)
    if not args.model_only:
        for key, (url, sha) in DATA.items():
            fetch(url, folder / (key + ".parquet"), sha)
            fetch(
                url.replace("validation-", "test-"),
                folder / (key + "-test.parquet"),
                TEST[key][0],
            )
    for key in models:
        meta = SPECS[key]
        name, suffix, sha = TEMPLATES[key]
        fetch(meta["token_url"].rsplit("/", 1)[0] + "/" + suffix, folder / name, sha)
        fetch(meta["token_url"], folder / meta["tok"], meta["token_sha"])
        fetch(meta["url"], folder / meta["model"], meta["sha"])


if __name__ == "__main__":
    main()
