import numpy as np


def top2(logits):
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite logits")
    best = int(logits.argmax())
    score = logits[best].item()
    # Use the first maximum on ties, just as greedy generation does.
    runner = max(
        logits[:best].max(initial=-np.inf), logits[best + 1 :].max(initial=-np.inf)
    )
    return best, score - float(runner)
