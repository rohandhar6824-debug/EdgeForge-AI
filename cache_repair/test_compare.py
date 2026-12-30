"""Check the replication report and make sure adverse results remain visible."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from compare import compare
from verify import ROOT


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        for kind in ("serialcheck", "witness", "window"):
            for p in (ROOT / "results").glob(f"{kind}-*.json"):
                shutil.copyfile(p, self.folder / p.name)

    def test_good_result(self):
        r = compare("focus", self.folder)
        self.assertTrue(r["selected_token_ids_match"])
        self.assertEqual(r["focus"]["checks"]["1.27.0"]["identical_score_vectors_of_44"], 44)

    def test_changed_operator_rank(self):
        p = self.folder / "witness-127.json"
        data = json.loads(p.read_text())
        row = next(x for x in data["rows"] if x["level"] == 4 and x["peak"] == "inside")
        row.update(scores=[0.75, 1.125], winner=1)
        p.write_text(json.dumps(data))
        self.assertFalse(compare("quick", self.folder)["selected_token_ids_match"])

    def test_changed_prefix(self):
        p = self.folder / "window-132.json"
        data = json.loads(p.read_text())
        data["prior"][0] += 1
        p.write_text(json.dumps(data))
        r = compare("focus", self.folder)
        self.assertFalse(r["selected_token_ids_match"])
        self.assertFalse(r["focus"]["checks"]["1.32.0"]["same_input_history"])

    def test_missing_file(self):
        (self.folder / "window-132.json").unlink()
        with self.assertRaises(FileNotFoundError):
            compare("focus", self.folder)
