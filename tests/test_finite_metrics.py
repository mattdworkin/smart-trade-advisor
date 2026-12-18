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


class SimulateNonFinitePriceTest(unittest.TestCase):
    """simulate() itself must survive a non-finite recorded price.

    Ingestion sanitizes new rows, but the replay also runs over legacy
    or hand-edited evaluations: an inf entry price used to record a
    zero-share buy (crashing avg_cost), and a NaN price passed every
    ``price <= 0`` guard and poisoned cash with NaN.
    """

    def simulate(self, evals_by_date):
        return portfolio.simulate(
            evals_by_date, lambda ev: ev["outcome"], "entered_list",
            "exited_list", 10000.0, 1000.0, 100.0, 2)

    def test_non_finite_entry_price_is_skipped_not_traded(self):
        for bad in (INF, NAN, -INF):
            trades, positions, snapshots, cash, _ = self.simulate({
                "2026-12-07": {"ACME": {"price": bad, "outcome": "pass"}},
            })
            self.assertEqual(positions, {}, bad)
            self.assertEqual(cash, 10000.0, bad)
            self.assertEqual(trades[0]["shares"], 0.0, bad)
            self.assertTrue(math.isfinite(snapshots[0]["total_value"]), bad)

    def test_non_finite_price_falls_back_to_last_known(self):
        # Buy at 10, then two failing days priced inf/NaN: the exit
        # confirms on day 3 and sells at the last usable price (10),
        # so cash is whole again and no NaN reaches the snapshots.
        trades, positions, snapshots, cash, realized = self.simulate({
            "2026-12-07": {"ACME": {"price": 10.0, "outcome": "pass"}},
            "2026-12-08": {"ACME": {"price": INF, "outcome": "fail"}},
            "2026-12-09": {"ACME": {"price": NAN, "outcome": "fail"}},
        })
        self.assertEqual(positions, {})
        self.assertEqual(cash, 10000.0)
        self.assertEqual(realized, 0.0)
        sell = trades[-1]
        self.assertEqual((sell["action"], sell["price"]), ("sell", 10.0))
        self.assertTrue(all(math.isfinite(s["total_value"])
                            for s in snapshots))


if __name__ == "__main__":
    unittest.main()
