"""Negative tests for false passes in the results checker."""

import json
import unittest
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

from verify import ROOT, audit, load


class TestRecords(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = copytree(ROOT / "results", Path(temp.name) / "results")

    def change(self, file, mutate):
        path = self.path / file
        obj = load(path)
        mutate(obj)
        path.write_text(json.dumps(obj))
        with self.assertRaises(ValueError):
            audit(self.path)

    def test_saved(self):
        self.assertEqual(audit(self.path), load(self.path / "summary.json"))

    def test_different_token(self):
        self.change("queue-0.json", lambda d: d["records"]["v3"][0].update(id=42))

    def test_scores_mismatch(self):
        self.change("shade-0.json", lambda d: d["records"]["v2"][17].update(logits_sha256="0" * 64))

    def test_cache_mismatch(self):
        self.change("pilot-4.json", lambda d: d["records"]["v3"][20].update(kv_sha256="0" * 64))

    def test_length(self):
        self.change("ferry-4.json", lambda d: d["records"]["v2"].pop())

    def test_wrong_library(self):
        self.change(
            "ferry-0.json", lambda d: d["metadata"]["v2"].update(library=d["metadata"]["v3"]["library"])
        )

    def test_timing(self):
        self.change("shade-4.json", lambda d: d["records"]["v3"][11].update(ns=-1))

    def test_skipped_kernel(self):
        self.change("memory.json", lambda d: d["trace"]["short-0"].pop())

    def test_incorrect_dispatch(self):
        self.change("correctness.json", lambda d: d["v3"]["cases"][0].update(dispatches=0))

    def test_bad_product(self):
        self.change("op-0-v3.json", lambda d: d["rows"][0].update(product_sha256="1" * 64))

    def test_bad_reference(self):
        self.change("op-1-v2.json", lambda d: d["rows"][1]["fp32"].update(relative_max_error=1.0))


if __name__ == "__main__":
    unittest.main()
