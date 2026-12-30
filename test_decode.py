"""Local behavior checks, including the cache replay contract and record integrity."""

import unittest
from unittest.mock import patch

import numpy as np

from audit import aligned, load, performance
from generate import initial, sequence, step
from guarded import stream
from performance import trace_summary
from upstream.verify import verify


class Generation(unittest.TestCase):
    def test_early_stop(self):
        with patch("generate.step", return_value=({"token": 2}, None)) as f:
            self.assertEqual(len(list(sequence(None, "smol", [8], [2]))), 1)
            self.assertEqual(f.call_count, 1)

    def test_reference_controls_path(self):
        visits = []

        def dummy(s, key, ids, state, trace):
            visits.append(ids.copy())
            return {"token": 2}, None

        with patch("generate.step", side_effect=dummy):
            out = list(sequence(None, "smol", [8], [2], [4, 7, 2]))
        self.assertEqual([r["token"] for r in out], [2, 2, 2])
        self.assertEqual(visits, [[8], [8, 4], [8, 4, 7]])

    def test_guard_reuses_own_history(self):
        seen = []
        loaded = []

        def make(folder, key, m):
            loaded.append(m)
            return m, {}

        def advance(s, key, h, state, trace):
            n = len(h)
            self.assertTrue(not state[0] or state[1] == s)
            if s == "native":
                return dict(token=7, gap=0.001 if n in (3, 5) else 0.02), (tuple(h), s)
            seen.append(h[:])
            return dict(token=2 if n == 5 else 9, gap=1.0), (tuple(h), s)

        rows = list(stream(None, "qwen", [1, 3], [2], 6, make=make, advance=advance))
        self.assertEqual(loaded, ["native", "level0"])
        self.assertEqual([r["token"] for r in rows], [7, 9, 7, 2])
        self.assertEqual(seen, [[1, 3], [1, 3, 7], [1, 3, 7, 9], [1, 3, 7, 9, 7]])
        self.assertEqual([r["check"]["calls"] for r in rows if r["check"]], [2, 2])
        self.assertFalse(rows[-1]["check"]["cold"])

    def test_never_loads_unneeded_verifier(self):
        def make(f, k, m):
            self.assertEqual(m, "native")
            return m, {}

        def advance(*args):
            return dict(token=2, gap=0.00101), None

        self.assertIsNone(
            next(stream(None, "smol", [1], [2], 3, make=make, advance=advance))["check"]
        )

    def test_failure_propagates(self):
        def make(f, k, m):
            if m == "level0":
                raise RuntimeError("missing verifier")
            return m, {}

        def advance(*args):
            return dict(token=1, gap=0), None

        with self.assertRaises(RuntimeError):
            next(stream(None, "smol", [5], [2], 3, make=make, advance=advance))

    def test_nonfinite(self):
        class Fake:
            def run(self, outputs, inputs):
                return [np.array([[[0.0, np.nan]]], np.float32)]

        with self.assertRaises(ValueError):
            step(Fake(), "smol", [5], initial("smol"))

    def test_bad_cache(self):
        class Fake:
            def run(self, outputs, inputs):
                return [np.array([[[0.0, 1.0]]], np.float32)] + [
                    np.zeros((1, 1), np.float32)
                ] * (len(outputs) - 1)

        with self.assertRaises(ValueError):
            step(Fake(), "smol", [5], initial("smol"))

    def test_limit(self):
        with self.assertRaises(ValueError):
            next(sequence(None, "smol", [1] * 2048, [2], limit=1))


class Evidence(unittest.TestCase):
    def test_bad_trigger(self):
        s = load("records", "smol-long")
        f = load("records", "smol-free")["items"]["schedule"]
        f["rows"][0]["check"] = {}
        with self.assertRaises(ValueError):
            aligned(s["items"]["schedule"], f, s["stops"])

    def test_missing_case(self):
        d = load("upstream", "qwen-132")
        d["events"] = []
        with self.assertRaises(ValueError):
            verify(d, "qwen", "1.32.0")

    def test_invalid_cell(self):
        d = load("upstream", "qwen-132")
        d["events"][0]["cells"]["4/0"]["delta"] += 1
        with self.assertRaises(ValueError):
            verify(d, "qwen", "1.32.0")

    def test_bad_clock(self):
        d = load("records", "qwen-perf")
        d["rounds"][0]["values"]["native"][1] = -1
        with self.assertRaises(ValueError):
            performance(d, "qwen")

    def test_trace_window(self):
        event = dict(
            cat="Node",
            name="x_kernel_time",
            dur=8,
            ts=104,
            args=dict(provider="CPUExecutionProvider", op_name="Add"),
        )
        run = dict(cat="Session", name="model_run", ts=100, dur=15)
        self.assertEqual(trace_summary([event, run])[0]["times"]["Add"], 8)
        with self.assertRaises(ValueError):
            trace_summary([event, dict(run, ts=120)])
