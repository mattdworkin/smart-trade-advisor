"""Non-finite metrics (NaN/inf) are data gaps, never stored values.

The ledger already nulled NaN, but inf was stored raw and the
watchlist/pad paths stored both raw: templates render "$inf", Postgres
keeps NaN that SQLite would null, and an inf price made the
paper-portfolio replay record a zero-share buy and crash dividing by
it for avg_cost. finite_float() is now the one sanitizer every
ingestion path (ledger, watchlist, pad) runs metrics through. Finite
values pass through unchanged; pass/fail is decided by the frozen
screen upstream and is not exercised here.

Run: python -m unittest discover -s tests
"""

import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select  # noqa: E402

from app import config, db, ledger, portfolio, watchlist  # noqa: E402
from app.ledger import finite_float  # noqa: E402

NAN = float("nan")
INF = float("inf")


class FiniteFloatTest(unittest.TestCase):
    def test_finite_values_pass_through(self):
        self.assertEqual(finite_float(3), 3.0)
        self.assertEqual(finite_float(-2.5), -2.5)
        self.assertEqual(finite_float(0), 0.0)

    def test_non_finite_and_unparseable_become_none(self):
        for v in (None, NAN, INF, -INF, "not-a-number", object()):
            self.assertIsNone(finite_float(v), repr(v))


class IngestionTest(unittest.TestCase):
    """Fresh migrated SQLite file per test (as in test_routes.py)."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(setattr, config, "DATABASE_URL",
                        config.DATABASE_URL)
        config.DATABASE_URL = f"sqlite:///{Path(tmp.name) / 'test.db'}"
        self.reset_engine()
        self.addCleanup(self.reset_engine)
        db.run_migrations()

    @staticmethod
    def reset_engine():
        if db._engine is not None:
            db._engine.dispose()
        db._engine = db._Session = None

    def test_ledger_inf_price_is_a_gap_and_replay_survives(self):
        with db.get_engine().begin() as conn:
            conn.execute(db.screen_runs.insert().values(
                run_id="run-1", run_date="2026-12-16", status="success",
                criteria_version="v1"))
            outcome = ledger.apply_evaluation(conn, "run-1", "2026-12-16", {
                "ticker": "ACME", "name": "Acme Corp", "pass": True,
                "fail_reasons": [], "price": INF, "ps_ttm": INF,
                "net_cash": NAN, "rev_growth": 0.1, "ret_6m": 0.0,
                "ret_3m": 0.0, "max_abs_monthly": 0.05, "mcap": 1e9,
            })
            self.assertEqual(outcome, "flagged")
            entry = ledger.get_entry(conn, "ACME")
            self.assertIsNone(entry["current_price"])
            self.assertIsNone(entry["cur_ps"])
            self.assertIsNone(entry["cur_net_cash"])
            self.assertEqual(entry["cur_rev_growth"], 0.1)
            # No recorded price: the buy is skipped, cash intact, and
            # the replay does not divide by a zero-share position.
            summary = portfolio.rebuild_portfolio(conn)
            self.assertEqual(summary["positions"], 0)
            self.assertEqual(summary["cash"], config.PAPER_STARTING_CASH)
            self.assertTrue(math.isfinite(summary["total_value"]))

    def test_watchlist_and_pad_store_gaps_not_nan_or_inf(self):
        row = {
            "ticker": "GE", "name": "GE", "pass": False,
            "fail_reasons": ["P/S unavailable"], "price": NAN,
            "mcap": INF, "ps_ttm": INF, "net_cash": NAN,
            "rev_growth": 0.1, "ret_6m": -0.2, "ret_3m": 0.0,
            "max_abs_monthly": 0.05,
        }
        with db.get_engine().begin() as conn:
            watchlist.rebuild_watchlist(conn, "2026-12-16", {"GE": row})
            ge = next(r for r in watchlist.load_watchlist(conn)
                      if r["ticker"] == "GE")
            for key in ("price", "mcap", "ps_ttm", "net_cash"):
                self.assertIsNone(ge[key], key)
            self.assertEqual(ge["rev_growth"], 0.1)
            self.assertEqual(ge["outcome"], "gap")
            pad_row = conn.execute(
                select(db.pad_qualifications)
                .where(db.pad_qualifications.c.ticker == "GE")
            ).mappings().one()
            self.assertIsNone(pad_row["price"])
            self.assertEqual(pad_row["outcome"], "gap")


if __name__ == "__main__":
    unittest.main()
