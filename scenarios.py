"""Fixed before running v1.5 inference. No previous benchmark prompts."""

CASES = {
    "merge": "Explain how two already sorted lists of names can be merged. Include a short worked example, the running time and one common implementation mistake.",
    "garden": "Write a short dialogue between two neighbours who find a tiny wooden boat in a rooftop garden during the first rain of June.",
    "budget": "A program needs 64 bytes per record and has 256 KiB of memory for records. Show how to calculate the capacity and discuss overhead.",
    "transit": "Prepare a checklist for drawing a map of a fictional city bus network. Cover colours, station labels, transfers and accessibility.",
    "poem": "Write a twelve-line original poem about a pencil drawing a mountain on a train ticket. Use a different image in each stanza.",
    "cache": "Write Python code for a simple least recently used cache with capacity three. Include an example showing which key is evicted.",
}
HORIZON = 32
INTERVAL = 8
GAP = 0.001
CONTROLS = {"qwen": 127, "q25": 115}
POLICY_PAIR = ("bulk", "cached")


def schedules(key):
    cases = {name: list(range(INTERVAL, HORIZON + 1, INTERVAL)) for name in CASES}
    if key in CONTROLS:
        end = CONTROLS[key]
        cases["control"] = [end - 96, end - 64, end - 32, end]
    return cases


def splits(key):
    if key not in CONTROLS:
        return []
    return [8, 32, 64, 100, CONTROLS[key] - 1]
