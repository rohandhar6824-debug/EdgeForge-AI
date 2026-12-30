"""Fixed prompts and order for v1.4. This module uses the standard library."""

import hashlib
import json
from pathlib import Path

MODELS = {
    "qwen": "Qwen3-0.6B",
    "smol": "SmolLM2-135M",
    "s360": "SmolLM2-360M",
    "q25": "Qwen2.5-0.5B",
}
PROMPTS = {
    "schedule": "Teach a first-year student how a CPU schedules three jobs using round robin. Use a time quantum of two and jobs with lengths 5, 3 and 4, all arriving at time zero. Walk through the timeline and explain waiting time in about 220 words.",
    "library": "Write a 220-word story about a librarian who discovers an unsigned postcard inside a geography book. Include a train journey, two clues and a final conversation. Give the story a title.",
}
LIMIT = 192
MODES = ("level0", "native", "residual", "level4")


def save(path, data):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
    tmp.replace(path)


def fingerprint(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
