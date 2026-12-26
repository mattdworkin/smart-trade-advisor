"""lake.query must refuse a corrupt/incomplete export with ValueError
instead of silently dropping/duplicating rows or leaking KeyError,
IndexError or FileNotFoundError."""
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from sqlalchemy import Column, MetaData, String, Table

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


    def test_failed_export_leaves_previous_export_untouched(self):
        # A corrupt row (NaN) fails serialization partway through a
        # partition; the previous export must survive intact instead
        # of new columns sitting beside old ones under the old manifest.
        metadata = MetaData()
        tables = {
            "screen_runs": Table(
                "screen_runs", metadata, Column("run_id", String),
                Column("run_date", String), Column("status", String)),
            "daily_evaluations": Table(
                "daily_evaluations", metadata, Column("run_id", String),
                Column("ticker", String)),
        }

        class Result:
            def __init__(self, rows):
                self.rows = rows

            def mappings(self):
                return self.rows

        class Conn:
            def __init__(self, rows):
                self.rows = rows

            def execute(self, statement):
                return Result(self.rows[statement.get_final_froms()[0].name])

        good = {"screen_runs": [{"run_id": "r1", "run_date": DAY,
                                 "status": "success"}],
                "daily_evaluations": [{"run_id": "r1", "ticker": "AAA"}]}
        bad = {"screen_runs": [{"run_id": "r9", "run_date": DAY,
                                "status": float("nan")}],
               "daily_evaluations": []}
        with mock.patch.object(lake, "TABLES", tables):
            lake.export(Conn(good), root=self.root)
            manifest = (self.root / "manifest.json").read_bytes()
            with self.assertRaises(ValueError):
                lake.export(Conn(bad), root=self.root)
            self.assertEqual((self.root / "manifest.json").read_bytes(),
                             manifest)
            result = lake.query("screen_runs", ["run_id", "status"],
                                root=self.root)
            self.assertEqual(result["rows"],
                             [{"run_id": "r1", "status": "success"}])


if __name__ == "__main__":
    unittest.main()
