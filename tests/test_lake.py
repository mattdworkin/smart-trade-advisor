"""lake.query must refuse a corrupt/incomplete export with ValueError
instead of silently dropping/duplicating rows or leaking KeyError,
IndexError or FileNotFoundError."""
import gzip
import json
from pathlib import Path
import tempfile
import unittest

from app import lake

DAY = "2026-12-01"


class LakeQueryTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def write(self, manifest, columns=None):
        (self.root / "manifest.json").write_text(json.dumps(manifest))
        for (day, col), values in (columns or {}).items():
            folder = self.root / "screen_runs" / day
            folder.mkdir(parents=True, exist_ok=True)
            with gzip.open(folder / (col + ".jsonl.gz"), "wt") as stream:
                for value in values:
                    stream.write(json.dumps(value) + "\n")

    def good(self):
        self.write({"screen_runs": [DAY], "daily_evaluations": []},
                   {(DAY, "run_id"): ["r1", "r2"],
                    (DAY, "status"): ["success", "failed"]})

    def test_valid_query_unchanged(self):
        self.good()
        result = lake.query("screen_runs", ["run_id", "status"],
                            {"status": "success"}, root=self.root)
        self.assertEqual(result["rows"],
                         [{"run_id": "r1", "status": "success"}])

    def test_corrupt_manifests_raise_value_error(self):
        columns = {(DAY, "run_id"): ["r1"]}
        for manifest in ({"daily_evaluations": []}, [DAY],
                         {"screen_runs": DAY}, {"screen_runs": ["../etc"]},
                         {"screen_runs": [DAY, DAY]}):
            with self.subTest(manifest=manifest):
                self.write(manifest, columns)
                with self.assertRaises(ValueError):
                    lake.query("screen_runs", ["run_id"], root=self.root)

    def test_truncated_column_is_not_silently_dropped(self):
        self.write({"screen_runs": [DAY]},
                   {(DAY, "run_id"): ["r1"],
                    (DAY, "status"): ["success", "failed"]})
        with self.assertRaises(ValueError):
            lake.query("screen_runs", ["run_id", "status"], root=self.root)

    def test_missing_or_corrupt_column_raises_value_error(self):
        self.write({"screen_runs": [DAY]}, {(DAY, "run_id"): ["r1"]})
        with self.assertRaises(ValueError):
            lake.query("screen_runs", ["run_id", "status"], root=self.root)
        folder = self.root / "screen_runs" / DAY
        (folder / "status.jsonl.gz").write_bytes(b"not gzip")
        with self.assertRaises(ValueError):
            lake.query("screen_runs", ["run_id", "status"], root=self.root)


if __name__ == "__main__":
    unittest.main()
