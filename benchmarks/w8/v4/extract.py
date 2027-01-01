"""Extract the exact new panel code from the patch for the isolated checks."""

import sys
from pathlib import Path

patch = Path(__file__).with_name("panel-w8.patch").read_text()
lines = [line[1:] for line in patch.splitlines() if line.startswith("+")]
i = next(i for i, line in enumerate(lines) if line.startswith("// Form the native"))
j = lines.index(
    "}",
    lines.index(
        "MlasW8SgemmSlice(const float* A, const uint8_t* B, const float* Scales,"
    ),
)
Path(sys.argv[1]).write_text("\n".join(lines[i : j + 1]) + "\n")
