"""Download a single pinned public ONNX file with Python's standard library."""

import argparse
import hashlib
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen

FILES = {
    "smol": (
        "https://huggingface.co/onnx-community/SmolLM2-135M-Instruct-ONNX/resolve/b8a5c0f183b78c55955a5364f610c36668b5e681/onnx/model_q4.onnx",
        "eb0d67c7e3b7d40f42d681b5f2eff4cef78968afe3f76c954f987dd870327a2a",
    ),
    "s360": (
        "https://huggingface.co/onnx-community/SmolLM2-360M-Instruct-ONNX/resolve/fe7c7db4c8921c9e3fa1c65cfd296fb3b1b1a8f9/onnx/model_q4.onnx",
        "77b81bc8d2cb60c23a3399acba67dfa241d073764a4d1bdcce479747fb794aa6",
    ),
    "qwen": (
        "https://huggingface.co/onnx-community/Qwen3-0.6B-ONNX/resolve/79346d370dfae34801d26993fda9ae2372900fd0/onnxruntime/cpu_and_mobile/cpu-int4-kld-block-128/model.onnx",
        "35fe34321ea9b1eaa43dfa648dd199903d01d93f97dc2b24fe1d16079ebea957",
    ),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=list(FILES))
    a = p.parse_args()
    url, sha = FILES[a.key]
    target = Path(a.key + ".onnx")
    if target.exists():
        raise FileExistsError(target)
    with TemporaryDirectory(dir=".") as tmp:
        raw = Path(tmp) / "model"
        with urlopen(url, timeout=240) as src, raw.open("xb") as out:
            copyfileobj(src, out)
        with raw.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError("unexpected bytes")
        raw.rename(target)
    print("Verified", target)


if __name__ == "__main__":
    main()
