"""Pinned exports and generation adapters for the two model layouts."""

from pathlib import Path

import onnxruntime as ort
from tokenizers import Tokenizer

from sources import SPECS, check

ort.disable_telemetry_events()


def tokenizer(key, root):
    spec = SPECS[key]
    path = Path(root) / spec["tok"]
    check(path, spec["token_sha"])
    return Tokenizer.from_file(str(path)).compile()


def opt():
    o = ort.SessionOptions()
    o.intra_op_num_threads = 2
    o.inter_op_num_threads = 1
    return o
