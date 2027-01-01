"""Use the exact kernels added by the 1.31.1 patch instead of a copied implementation."""

import sys
from pathlib import Path

root = Path(__file__).resolve().parent
target = Path(sys.argv[1])
patch = (root.parent / "onnxruntime-1.31.1.patch").read_text()
lines = [s[1:] for s in patch.splitlines() if s.startswith("+")]
a = lines.index("// BEGIN W8_GEMV_KERNEL") + 1
b = lines.index("// END W8_GEMV_KERNEL")
(target / "row.h").write_text("\n".join(lines[a:b]) + "\n")
a = next(i for i, line in enumerate(lines) if line.startswith("// Form the native"))
b = lines.index(
    "}",
    lines.index(
        "MlasW8SgemmSlice(const float* A, const uint8_t* B, const float* Scales,"
    ),
)
(target / "extracted.h").write_text("\n".join(lines[a : b + 1]) + "\n")
