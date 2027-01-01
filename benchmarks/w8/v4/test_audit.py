import copy
import json
import unittest

from audit import ROOT, audit


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = json.loads((ROOT / "cpu.json").read_text())
        cls.g = json.loads((ROOT / "guards.json").read_text())

    def test_audit(self):
        self.assertEqual(len(audit(self.d, self.g)), 12)

    def test_broken_inputs(self):
        for mutate in ("missing", "mismatch", "dispatch", "timing", "version", "patch"):
            doc, guards = copy.deepcopy((self.d, self.g))
            b = doc["rows"][0]["blocks"][0]["v4"]
            if mutate == "missing":
                doc["rows"].pop()
            elif mutate == "mismatch":
                b["sha"] = "a" * 64
            elif mutate == "dispatch":
                guards["v4"]["cases"][59]["panel_calls"] = 0
            elif mutate == "timing":
                b["ns"][0] = -1
            elif mutate == "version":
                doc["runtime"]["v4"] = "0" * 64
            else:
                doc["patch"] = "b" * 64
            with self.subTest(mutate), self.assertRaises(ValueError):
                audit(doc, guards)

    def test_extra_evidence(self):
        r = json.loads((ROOT / "repeat.json").read_text())
        self.assertEqual(r["threads"], 6)
        self.assertEqual([v["level"] for v in r["rows"]], [0, 1])
        for lib, h in r["libraries"].items():
            self.assertEqual(h, self.d["runtime"][lib])
        for extra, row in zip(r["rows"], self.d["rows"][8:10], strict=True):
            self.assertEqual(row["model_sha"], extra["graph"])
            self.assertEqual(row["blocks"][0]["stock"]["sha"], extra["output_sha"])
            self.assertEqual(len(extra["blocks"]), 16)
            for block in extra["blocks"]:
                self.assertEqual(set(block), {"v3", "v4"})
                for values in block.values():
                    self.assertEqual(len(values), 100)
                    self.assertTrue(all(v > 0 for v in values))
        f = json.loads((ROOT / "fma.json").read_text())
        self.assertEqual(
            [f[k] for k in ("cases", "panels", "output_values")], [30, 216, 288640]
        )
