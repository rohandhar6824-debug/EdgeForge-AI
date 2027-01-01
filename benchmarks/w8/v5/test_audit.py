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
        self.assertEqual(len(audit(self.d, self.g)), 24)

    def test_broken_inputs(self):
        for mutate in ("missing", "mismatch", "dispatch", "timing", "version", "patch"):
            doc, guards = copy.deepcopy((self.d, self.g))
            b = doc["rows"][0]["blocks"][0]["v5"]
            if mutate == "missing":
                doc["rows"].pop()
            elif mutate == "mismatch":
                b["sha"] = "a" * 64
            elif mutate == "dispatch":
                guards["v5"]["cases"][83]["panel_calls"] = 0
            elif mutate == "timing":
                b["ns"][0] = -1
            elif mutate == "version":
                doc["runtime"]["v5"] = "0" * 64
            else:
                doc["patch"] = "b" * 64
            with self.subTest(mutate), self.assertRaises(ValueError):
                audit(doc, guards)

    def test_routes(self):
        second = json.loads((ROOT / "guards-default.json").read_text())
        self.assertEqual(len(audit(self.d, second)), 24)
        for a, b in zip(self.g["v5"]["cases"], second["v5"]["cases"], strict=True):
            self.assertEqual(a["records"], b["records"])
            cfg = a["config"]
            size = cfg["k"] * cfg["n"]
            expected = (
                a["special_calls"]
                if cfg["threads"] > 1 and size <= min(4194304, 524288 * cfg["threads"])
                else 0
            )
            self.assertEqual(a["caller_calls"], expected)
            self.assertEqual(b["caller_calls"], 0)

    def test_extra_evidence(self):
        for name, n, levels in [("repeat", 16, 2), ("default-rows", 12, 4)]:
            r = json.loads((ROOT / (name + ".json")).read_text())
            self.assertEqual(r["threads"], 6)
            self.assertEqual([v["level"] for v in r["rows"]], list(range(levels)))
            for lib, h in r["libraries"].items():
                if lib != "v4":
                    self.assertEqual(h, self.d["runtime"][lib])
            for extra, row in zip(
                r["rows"], self.d["rows"][16 : 16 + levels], strict=True
            ):
                self.assertEqual(row["model_sha"], extra["graph"])
                self.assertEqual(row["blocks"][0]["stock"]["sha"], extra["output_sha"])
                self.assertEqual(len(extra["blocks"]), n)
                for block in extra["blocks"]:
                    self.assertEqual(set(block), set(r["libraries"]))
                    for values in block.values():
                        self.assertEqual(len(values), 100)
                        self.assertTrue(all(v > 0 for v in values))
        f = json.loads((ROOT / "fma.json").read_text())
        self.assertEqual(
            [f[k] for k in ("cases", "panels", "output_values")], [30, 216, 288640]
        )

    def test_interleaving(self):
        d = json.loads((ROOT / "interleaved.json").read_text())
        self.assertEqual(len(d["trials"]), 96)
        self.assertEqual(
            d["graphs"], [row["model_sha"] for row in self.d["rows"][16:20]]
        )
        self.assertEqual(
            d["output_sha"], self.d["rows"][16]["blocks"][0]["stock"]["sha"]
        )
        self.assertEqual(
            d["libraries"],
            json.loads((ROOT / "default-rows.json").read_text())["libraries"],
        )
        for r in range(24):
            blocks = d["trials"][4 * r : 4 * r + 4]
            self.assertEqual(sorted(b["level"] for b in blocks), [0, 1, 2, 3])
            for b in blocks:
                self.assertEqual(b["round"], r)
                self.assertEqual(set(b["ns"]), {"v3", "v4", "v5"})
                for values in b["ns"].values():
                    self.assertEqual(len(values), 100)
                    self.assertGreater(min(values), 0)

    def test_release(self):
        import hashlib

        d = json.loads((ROOT / "compile-1.31.1.json").read_text())
        self.assertEqual(
            hashlib.sha256(
                (ROOT / "onnxruntime-1.31.1.patch").read_bytes()
            ).hexdigest(),
            d["patch_sha256"],
        )
        self.assertEqual(len(d["objects"]), 5)
        quick = json.loads((ROOT / "avx2/linux-smoke.json").read_text())
        self.assertEqual(quick["ort"], "1.31.1")
        self.assertEqual(len(quick["rows"]), 6)
        for row in quick["rows"]:
            self.assertTrue(row["exact"])
            self.assertEqual(row["acc0"]["output"], row["candidate"]["output"])
            self.assertEqual(row["acc1"]["output"], row["candidate"]["output"])
            self.assertLess(row["candidate"]["norm_max"], 1e-5)
