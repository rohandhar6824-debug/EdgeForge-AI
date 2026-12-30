"""Contract and negative tests for the new replay mode and evidence checks."""

import unittest

from audit import load
from audit15 import diagnostic, inspect_live, replay, timings
from guarded import stream
from verifier import Verifier


class Cache(unittest.TestCase):
    @staticmethod
    def advance(session, key, h, state, trace):
        return {"token": 4, "gap": 0.002}, (tuple(h), session)

    def verifier(self, policy="cached", advance=None):
        return Verifier(
            "level0", "smol", [8, 7], policy, advance=advance or self.advance
        )

    def test_extension_only(self):
        v = self.verifier()
        with self.assertRaises(ValueError):
            v.check([8])
        with self.assertRaises(ValueError):
            v.check([8, 9])
        v.check([8, 7, 6])
        for h in ([8, 7, 6], [8, 7, 5, 4], [8, 7], [8, 7, 6] + [1] * 2046):
            with self.assertRaises(ValueError):
                v.check(h)
        self.assertEqual(v.check([8, 7, 6, 5, 3])["reused"], 3)

    def test_atomic_after_runtime_error(self):
        def fail(session, key, h, state, trace):
            if len(h) == 5:
                raise RuntimeError("failed midway")
            return self.advance(session, key, h, state, trace)

        v = self.verifier("guarded", fail)
        v.check([8, 7, 2])
        with self.assertRaises(RuntimeError):
            v.check([8, 7, 2, 1, 1])
        self.assertEqual(v.check([8, 7, 2, 4])["reused"], 3)

    def test_bad_checkpoint(self):
        v = self.verifier(advance=lambda *a: ({}, ((5,), None)))
        with self.assertRaises(ValueError):
            v.check([8, 7])

    def test_policies(self):
        with self.assertRaises(ValueError):
            self.verifier("other")
        for p, expected in (
            ("bulk", (0, 6, 1)),
            ("cached", (3, 3, 1)),
            ("guarded", (3, 3, 3)),
        ):
            v = self.verifier(p)
            v.check([8, 7, 1])
            r = v.check([8, 7, 1, 2, 3, 4])
            self.assertEqual((r["reused"], r["processed"], r["calls"]), expected)

    def test_corrected_tokens_and_separate_caches(self):
        observations = []

        def advance(s, key, h, state, trace):
            if state[0]:
                self.assertEqual(state[1], s)
            if s == "level0":
                observations.append((tuple(h), state[0]))
                token = 5
            else:
                token = 12
            gap = 0.001 if len(h) in (2, 4) else 0.04
            return dict(token=token, gap=gap), (tuple(h), s)

        res = list(
            stream(
                None,
                "smol",
                [8, 7],
                [],
                4,
                make=lambda f, k, m: (m, {}),
                advance=advance,
                cached=True,
            )
        )
        self.assertEqual([x["token"] for x in res], [5, 12, 5, 12])
        self.assertEqual(observations, [((8, 7), ()), ((8, 7, 5, 12), (8, 7))])
        self.assertFalse(res[2]["check"]["cold"])

    def test_conflicting_policies(self):
        with self.assertRaises(ValueError):
            next(stream(None, "smol", [8, 7], [], 2, bulk=True, cached=True))


class Evidence(unittest.TestCase):
    def setUp(self):
        self.items = load("observations", "smol-panel")["items"]
        self.bench = load("observations", "smol-bench")

    def test_missing_pair(self):
        self.bench["pairs"].pop()
        with self.assertRaises(ValueError):
            replay("smol", self.items, self.bench)

    def test_invalid_timing(self):
        self.bench["pairs"][1]["bulk"]["ns"] = 0
        with self.assertRaises(ValueError):
            replay("smol", self.items, self.bench)

    def test_wrong_reused_length(self):
        self.bench["pairs"][1]["cached"]["reused"] += 1
        with self.assertRaises(ValueError):
            replay("smol", self.items, self.bench)

    def test_changed_prompt(self):
        self.items["merge"]["ids"][0] += 1
        with self.assertRaises(ValueError):
            replay("smol", self.items, self.bench)

    def test_missing_retry(self):
        d = load("observations", "smol-retry")
        d["events"].pop()
        with self.assertRaises(ValueError):
            diagnostic("smol", self.items, d)

    def test_missing_live_row(self):
        d = load("observations", "smol-live")["items"]["merge"]
        d["rows"].pop()
        with self.assertRaises(ValueError):
            inspect_live(self.items["merge"], d, [0, 2], 32)

    def test_count_disagreement(self):
        pairs, _ = replay("smol", self.items, self.bench)
        pairs[1]["cached_token"] = -1
        self.assertGreater(timings(pairs)["cached"]["differences"], 0)
