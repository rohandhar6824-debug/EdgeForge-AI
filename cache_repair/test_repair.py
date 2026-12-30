"""Deterministic tests for invalid receipts, rollback and early stopping."""

import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from audit import check_case, check_witness, read
from experiment import checked, clip, generate
from verify import validate

HERE = Path(__file__).resolve().parent
SAMPLE = read(HERE / "results/smol-127.json")


class Toy:
    """Predict from the entire input history. Every KV element holds its input ID."""

    def __init__(self, errors=(), end=None):
        self.errors = set(errors)
        self.end = end
        self.seen = []

    def empty(self):
        return (np.zeros((1, 1, 0, 1), dtype=np.int64),)

    def __call__(self, ids, cache):
        history = cache[0].reshape(-1).tolist()
        self.seen.append((list(history), list(ids)))
        scores = np.zeros((len(ids), 16))
        for idx, token in enumerate(ids):
            history.append(token)
            choice = 1 + (sum((i + 3) * t for i, t in enumerate(history)) + len(history)) % 12
            if len(history) in self.errors:
                choice = 14
            if len(history) == self.end:
                choice = 0
            scores[idx, choice] = 1
        return scores, (np.array(history, dtype=np.int64).reshape(1, 1, -1, 1),)


class DecodeTests(unittest.TestCase):
    def check_equivalence(self, draft, verifier, limit, block, end=None):
        prefix = [1, 2, 3]
        baseline = generate(Toy(end=end), prefix, (0,), limit)
        out, log = checked(draft, verifier, prefix, (0,), limit, block)
        self.assertEqual(out, baseline)
        self.assertEqual(sum(b["used"] for b in log), len(out))
        for cached, ids in verifier.seen:
            self.assertEqual(cached, (prefix + baseline)[: len(cached)])
            if cached:
                self.assertEqual(ids[0], (prefix + baseline)[len(cached)])
        return log

    def test_all_rollback_positions(self):
        for where in range(3, 7):
            with self.subTest(where=where):
                logs = self.check_equivalence(Toy([where]), Toy(), 11, 4)
                self.assertEqual(logs[0]["used"], where - 2)

    def test_persistent_draft_errors(self):
        for cap in (1, 2, 4, 7, 17):
            for block in (1, 2, 4, 8):
                self.check_equivalence(Toy(range(3, 99)), Toy(), cap, block)

    def test_early_stop_accepted(self):
        for where in range(3, 12):
            self.check_equivalence(Toy(end=where), Toy(end=where), 12, 4, where)

    def test_early_stop_rejected(self):
        self.check_equivalence(Toy(end=4), Toy(), 10, 4)

    def test_verifier_stops_before_draft(self):
        self.check_equivalence(Toy(), Toy(end=6), 17, 8, 6)

    def test_invalid_block_and_slice(self):
        with self.assertRaises(ValueError):
            checked(Toy(), Toy(), [1], (0,), 10, 0)
        for k in (-1, 1):
            with self.assertRaises(ValueError):
                clip(Toy().empty(), k)


class ReceiptTests(unittest.TestCase):
    def test_restore(self):
        validate(SAMPLE)
        for case, row in SAMPLE["cases"].items():
            check_case("smol", case, row)

    def test_dropped_event(self):
        x = deepcopy(SAMPLE)
        x["cases"]["pilot"]["events"].pop()
        with self.assertRaises(ValueError):
            validate(x)

    def test_bad_ids(self):
        r = deepcopy(SAMPLE["cases"]["queue"])
        r["candidate"][0] = -1
        with self.assertRaises(ValueError):
            check_case("smol", "queue", r)

    def test_omitted_case(self):
        x = deepcopy(SAMPLE)
        del x["cases"]["shade"]
        with self.assertRaises(ValueError):
            validate(x)

    def test_bad_proposal_length(self):
        x = deepcopy(SAMPLE)
        x["cases"]["queue"]["blocks"][0]["used"] = 9
        with self.assertRaises(ValueError):
            validate(x)

    def test_corrupt_scores(self):
        r = deepcopy(SAMPLE["cases"]["pilot"])
        r["events"][0]["cells"]["retry"]["delta"] = float("nan")
        with self.assertRaises(ValueError):
            check_case("smol", "pilot", r)

    def test_missing_witness(self):
        w = read(HERE / "results/witness-127.json")
        w["rows"][0] = w["rows"][1]
        with self.assertRaises(ValueError):
            check_witness(w)


if __name__ == "__main__":
    unittest.main()


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        from verify import prompts

        self.inventory = prompts("smol")
        self.part = deepcopy(SAMPLE)
        self.part["cases"].pop("shade")

    def test_preserves_completed_cases(self):
        from experiment import previous_cases

        got = previous_cases(self.part, SAMPLE, self.inventory)
        self.assertEqual(got, self.part["cases"])
        self.assertEqual(list(got), ["pilot", "ferry", "queue"])

    def test_rejects_incompatible_resume(self):
        from experiment import previous_cases

        for change in ("runtime", "gap", "prompt", "complete"):
            record = deepcopy(self.part)
            if change == "runtime":
                record["runtime"] = "unknown"
            elif change == "gap":
                del record["cases"]["ferry"]
            elif change == "prompt":
                record["cases"]["queue"]["prompt"] = "wrong"
            else:
                record = SAMPLE
            with self.subTest(change=change), self.assertRaises(ValueError):
                previous_cases(record, SAMPLE, self.inventory)
