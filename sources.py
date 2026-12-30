"""Pinned asset metadata. All downloads use the standard library only."""

import hashlib
from pathlib import Path

MODEL_SHA = "35fe34321ea9b1eaa43dfa648dd199903d01d93f97dc2b24fe1d16079ebea957"
TOKEN_SHA = "e7a95fce95bf5b0946d0ddb3f9d7caa030b7e850bbe92b0edb26bcf563e9f3d5"
ROOT = "https://huggingface.co/onnx-community/Qwen3-0.6B-ONNX/resolve/79346d370dfae34801d26993fda9ae2372900fd0/"
MODEL_URL = ROOT + "onnxruntime/cpu_and_mobile/cpu-int4-kld-block-128/model.onnx"


def check(path, expected):
    with Path(path).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected bytes in {path}")


SMOL = "https://huggingface.co/onnx-community/SmolLM2-135M-Instruct-ONNX/resolve/b8a5c0f183b78c55955a5364f610c36668b5e681/"
SPECS = {
    "qwen": {
        "model": "q.onnx",
        "tok": "tokenizer.json",
        "url": MODEL_URL,
        "token_url": ROOT + "tokenizer.json",
        "sha": MODEL_SHA,
        "token_sha": TOKEN_SHA,
        "layout": (28, 8, 128),
        "count": 197,
    },
    "smol": {
        "model": "smol.onnx",
        "tok": "smol.json",
        "url": SMOL + "onnx/model_q4.onnx",
        "token_url": SMOL + "tokenizer.json",
        "sha": "eb0d67c7e3b7d40f42d681b5f2eff4cef78968afe3f76c954f987dd870327a2a",
        "token_sha": "7d27c493c729a66ecefc837280b05d948b1ed50d130eebdbf911b1b36cf38ed7",
        "layout": (30, 3, 64),
        "count": 210,
    },
}

S360 = "https://huggingface.co/onnx-community/SmolLM2-360M-Instruct-ONNX/resolve/fe7c7db4c8921c9e3fa1c65cfd296fb3b1b1a8f9/"
Q25 = "https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct-ONNX/resolve/aaabb83c90b732de9a0b4408002d099d92969cd1/"
SPECS["s360"] = dict(
    model="s360.onnx",
    tok="s360.json",
    url=S360 + "onnx/model_q4.onnx",
    token_url=S360 + "tokenizer.json",
    sha="77b81bc8d2cb60c23a3399acba67dfa241d073764a4d1bdcce479747fb794aa6",
    token_sha=SPECS["smol"]["token_sha"],
    layout=(32, 5, 64),
    count=224,
)
SPECS["q25"] = dict(
    model="q25.onnx",
    tok="q25.json",
    url=Q25 + "onnx/model_q4.onnx",
    token_url=Q25 + "tokenizer.json",
    sha="02dac8a9a02d49b97c81cc12e90c27e56efae218bfa01513a21fa892a2bdefd3",
    token_sha="29503e9663ee5b7f65e04bb44f7225f2607fcd7995d7803632f42156db47ecfe",
    layout=(24, 2, 64),
    count=168,
)
SPECS["qwen"]["staged"] = (
    "07e10ac8245ce7b822c8480857543d1f1a61d2773f6deaaf3074fdad31c9afa5",
    "2f1ef5fb09570560806ca43289cda645d63d80341bf87fd80f76b65204a12c52",
)
SPECS["smol"]["staged"] = (
    "fc1d824a1e291da981a5c42f91a9b47ab0283befabf907b64a408f3c1e9ce0b8",
    "ec3d26acf5779d2bac9b147e067ee48ad72c10335fe658a7b51cca478e595d8d",
)
SPECS["s360"]["staged"] = (
    "12989e51ae2129371ca48be58f574d91a8a6c8006e75443e5eaa75366186d6a5",
    "e0b35c0e9fb4638b4c08e0e3c238bb5c5fd79760231ebfc84315e1982b20501e",
)
SPECS["q25"]["staged"] = (
    "962a564c1851043e44cfae16f31459513d751d5d9dda4c5dbc3eb789ade656ec",
    "7cd19a4bbffd0f9f8897ae9d3fe565c9256a89cc0248604d9f2b519319950ea5",
)
