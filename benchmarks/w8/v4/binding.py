"""Pass dense CPU tensors to a real ONNX Runtime shared library."""

import ctypes as c
import hashlib
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DTYPES = {np.dtype("float32"): 1, np.dtype("uint8"): 2, np.dtype("int64"): 7}


def digest(file):
    with Path(file).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Buffer(c.Structure):
    _fields_ = [
        ("name", c.c_char_p),
        ("data", c.c_void_p),
        ("bytes", c.c_size_t),
        ("shape", c.POINTER(c.c_int64)),
        ("rank", c.c_size_t),
        ("type", c.c_int),
    ]


def pack(arrays):
    buffers = (Buffer * len(arrays))()
    for b, (name, x) in zip(buffers, arrays.items(), strict=True):
        if not x.flags.c_contiguous or not x.flags.writeable:
            raise ValueError(name)
        b.name = name.encode()
        b.data = x.ctypes.data
        b.bytes = x.nbytes
        b.shape = (c.c_int64 * x.ndim)(*x.shape)
        b.rank = x.ndim
        b.type = DTYPES[x.dtype]
    return buffers


class Session:
    def __init__(self, lib, model, threads):
        self.api = a = c.CDLL(
            str(ROOT / ("runner.dll" if os.name == "nt" else "runner.so"))
        )
        p, s, n, b = c.c_void_p, c.c_char_p, c.c_size_t, c.POINTER(Buffer)
        for name, ret, args in [
            ("ef_open", p, [s, s, c.c_int]),
            ("ef_close", None, [p]),
            ("ef_version", s, [p]),
            ("ef_info", s, [p]),
            ("ef_error", s, []),
            ("ef_run", c.c_int64, [p, b, n, b, n]),
        ]:
            fn = getattr(a, name)
            fn.restype = ret
            fn.argtypes = args
        self.handle = a.ef_open(
            str(lib.resolve()).encode("utf-8"),
            str(model.resolve()).encode("utf-8"),
            threads,
        )
        if not self.handle:
            raise RuntimeError(a.ef_error().decode())
        self.version = a.ef_version(self.handle).decode()
        self.info = a.ef_info(self.handle).decode()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.api.ef_close(self.handle)
        self.handle = None

    def run(self, inputs, outputs):
        if not self.handle:
            raise ValueError("Session is closed")
        t = self.api.ef_run(
            self.handle, pack(inputs), len(inputs), pack(outputs), len(outputs)
        )
        if t <= 0:
            raise RuntimeError(self.api.ef_error().decode())
        return t
