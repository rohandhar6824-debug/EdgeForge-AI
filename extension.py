"""Load the locally built CPU operators only for explicit native sessions."""

import ctypes
from pathlib import Path

LIB = Path(__file__).resolve().parent / "native" / "libparts.so"


def register(opts, library=LIB):
    if not library.is_file():
        raise FileNotFoundError(f"Missing {library.name}. Run python build.py first.")
    opts.register_custom_ops_library(str(library))
    return opts


def backend(library=LIB):
    lib = ctypes.CDLL(str(library))
    lib.QuantivraxisBackend.restype = ctypes.c_char_p
    return lib.QuantivraxisBackend().decode("ascii")
