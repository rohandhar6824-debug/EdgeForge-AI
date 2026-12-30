"""Prefix reuse and sample construction tests with no weights or data downloads."""

import unittest

import numpy as np

from experiment import common, digest, empty, feed, prepare
from sources import SPECS


class Cache(unittest.TestCase):
    def test_prefix(self):
        self.assertEqual(common([([1, 2, 3], {}), ([1, 2, 4], {})]), [1, 2])
        self.assertEqual(common([([1, 2], {}), ([1, 2, 3], {})]), [1])
        self.assertEqual(common([([1], {}), ([2], {})]), [])

    def test_empty(self):
        for k, spec in SPECS.items():
            depth, heads, width = spec["layout"]
            state = empty(k)
            self.assertEqual(len(state), 2 * depth)
            self.assertEqual(next(iter(state.values())).shape, (1, heads, 0, width))

    def test_offsets(self):
        for k in SPECS:
            data = feed([1, 2, 3, 4], k, ((1, 2), {}))
            np.testing.assert_equal(data["input_ids"], [[3, 4]])
            self.assertEqual(data["attention_mask"].shape, (1, 4))
            if k != "qwen":
                np.testing.assert_equal(data["position_ids"], [[2, 3]])
            else:
                self.assertNotIn("position_ids", data)

    def test_unrelated(self):
        with self.assertRaises(ValueError):
            feed([1, 2, 3], "smol", ((1, 4), {}))
        with self.assertRaises(ValueError):
            feed([1, 2], "smol", ((1, 2), {}))
        with self.assertRaises(ValueError):
            prepare(None, "qwen", [])

    def test_readonly(self):
        class Mock:
            def run(self, names, f):
                return [np.zeros((1, 3, 2, 64), np.float32) for _ in names]

        prefix, cache = prepare(Mock(), "smol", [1, 2])
        self.assertEqual(prefix, (1, 2))
        self.assertTrue(all(not a.flags.writeable for a in cache.values()))

    def test_negative_control(self):
        self.assertNotEqual(digest([1, 23]), digest([12, 3]))
        self.assertEqual(digest([1, 2]), digest((1, 2)))
