"""Beaten-down pad experiment: qualification, replay, pages, and a
regression check on the main paper portfolio that shares the replay.

Run: python -m unittest discover -s tests
"""

import asyncio
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select  # noqa: E402

from app import config, db, pad, portfolio, watchlist  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "pad_2026-12-08.csv"
T = "MOS"  # a pad name


def row(**kw):
    """A result row that qualifies unless overridden."""
    r = {"ticker": T, "name": "Test Co", "price": 10.0, "mcap": 1e9,
         "ps_ttm": 1.0, "net_cash": 1e6, "rev_growth": 0.05,
         "ret_6m": -0.25, "ret_3m": -0.05, "max_abs_monthly": 0.2,
         "pass": False, "fail_reasons": ["6M return -25.0% outside"]}
    r.update(kw)
    return r


class QualifyTest(unittest.TestCase):
    def check(self, outcome, why=None, **kw):
        q = pad.qualify(row(**kw))
        self.assertEqual(q.outcome, outcome, q)
        self.assertEqual(q.qualified, outcome == "qualified")
        self.assertEqual(q.why_not, why or [])

    def test_ps_boundary(self):
        self.check("failed", ["P/S 2.00x not under 2x"], ps_ttm=2.0)
        self.check("qualified", ps_ttm=1.999)

    def test_growth_boundary(self):
        self.check("failed", ["revenue growth +0.0% not positive"],
                   rev_growth=0.0)
        self.check("failed", ["revenue growth -3.1% not positive"],
                   rev_growth=-0.031)

    def test_beaten_down_boundary(self):
        self.check("qualified", ret_6m=-0.10, ret_3m=0.0)
        self.check("qualified", ret_6m=-0.05, ret_3m=-0.10)
        self.check("failed", ["not beaten down (6M -4.0%, 3M +1.2%)"],
                   ret_6m=-0.04, ret_3m=0.012)

    def test_crash_floor_boundary(self):
        self.check("qualified", ret_6m=-0.60)
        self.check("failed", ["crashed: 6M -60.1% below -60% floor"],
                   ret_6m=-0.601)

    def test_every_failed_rule_is_listed(self):
        self.assertEqual(
            len(pad.qualify(row(ps_ttm=3, rev_growth=-1, ret_6m=-0.71))
                .why_not), 3)

    def test_missing_metric_is_a_gap_never_a_failure(self):
        for key in ("ps_ttm", "rev_growth", "ret_6m", "ret_3m"):
            for v in (None, float("nan")):
                q = pad.qualify(row(**{key: v}))
                self.assertEqual(q.outcome, "gap", key)
                self.assertIn("data gap", q.why_not[0])
        self.assertEqual(
            pad.qualify(row(ps_ttm=9.0, ret_3m=None)).outcome, "gap")

    def test_outside_universe_is_a_gap(self):
        q = pad.qualify(None)
        self.assertEqual((q.outcome, q.qualified), ("gap", False))
        self.assertIn("outside", q.why_not[0])

    def test_net_cash_is_not_required(self):
        self.check("qualified", net_cash=-5e9)
        self.check("qualified", net_cash=None)

    def test_dec_8_qualifiers(self):
        if not FIXTURE.exists():
            self.fail("fixture missing; run: python -m tests.make_fixture")
        got = set()
        with open(FIXTURE, newline="") as f:
            for r in csv.DictReader(f):
                metrics = {k: float(v) if v else None
                           for k, v in r.items() if k != "ticker"}
                if pad.qualify(metrics).qualified:
                    got.add(r["ticker"])
        self.assertEqual(got, set(
            "ASTE COUR CTVA INVX MMI MOS MUR OMCL OSCR PLAB PXED THRM"
            .split()))


class DbTest(unittest.TestCase):
    """Fresh migrated SQLite file per test, default sim parameters."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for name, value in {
            "DATABASE_URL": f"sqlite:///{tmp.name}/test.db",
            "PAPER_STARTING_CASH": 100000.0,
            "PAPER_INITIAL_BUY": 5000.0,
            "PAPER_WEEKLY_DCA": 1000.0,
            "PAPER_EXIT_CONFIRM_DAYS": 2,
        }.items():
            self.addCleanup(setattr, config, name, getattr(config, name))
            setattr(config, name, value)
        self.reset_engine()
        self.addCleanup(self.reset_engine)
        db.run_migrations()

    @staticmethod
    def reset_engine():
        if db._engine is not None:
            db._engine.dispose()
        db._engine = db._Session = None

    def feed(self, run_date, **results):
        with db.get_engine().begin() as conn:
            return watchlist.rebuild_watchlist(conn, run_date, results)

    def rows(self, table):
        with db.get_engine().connect() as conn:
            return [dict(r) for r in conn.execute(
                select(table).order_by(*table.primary_key)).mappings()]

    def load(self):
        with db.get_engine().connect() as conn:
            return pad.load_experiment(conn)

    def trades(self, table=db.pad_paper_trades):
        return [(t["trade_date"], t["action"], round(t["amount"], 2))
                for t in self.rows(table)]

    def drop_0004(self):
        with db.get_engine().begin() as conn:
            for t in (db.pad_qualifications, db.pad_paper_trades,
                      db.pad_paper_positions, db.pad_paper_snapshots):
                t.drop(conn)


class ExperimentTest(DbTest):
    def test_lifecycle(self):
        # Mon Dec 7: entry. Tue: same week, no add. Next Mon: DCA.
        self.feed("2026-12-07", MOS=row(price=10.0))
        self.feed("2026-12-08", MOS=row(price=11.0))
        self.feed("2026-12-14", MOS=row(price=20.0))
        expected = [("2026-12-07", "buy", 5000.0),
                    ("2026-12-14", "add", 1000.0)]
        self.assertEqual(self.trades(), expected)

        # One failure: pending exit, held. A gap (outside universe, or a
        # missing metric) neither counts toward the streak nor resets it.
        self.feed("2026-12-15", MOS=row(price=20.0, ps_ttm=2.5))
        for d, results in (("2026-12-16", {}),
                           ("2026-12-17", {T: row(ret_3m=None, price=20.0)})):
            self.feed(d, **results)
            self.assertEqual(self.trades(), expected)
            pf = self.load()
            self.assertTrue(pf["positions"][0]["pending_exit"])
            self.assertEqual(pf["positions"][0]["company_name"], "Test Co")

        # Second failure, across the gaps: sells all 550 shares.
        self.feed("2026-12-18", MOS=row(price=30.0, ps_ttm=2.5))
        expected.append(("2026-12-18", "sell", 16500.0))
        self.assertEqual(self.trades(), expected)
        pf = self.load()
        self.assertEqual(pf["positions"], [])
        self.assertAlmostEqual(pf["realized_pnl"], 10500.0)
        self.assertAlmostEqual(pf["total_value"], 110500.0)
        self.assertEqual(pf["inception_date"], "2026-12-07")
        self.assertEqual(pf["trades"][0]["reason_label"],
                         "No longer qualifies (2 consecutive failures)")
        self.assertEqual(pf["trades"][-1]["reason_label"],
                         "Qualified (beaten-down)")

        # Qualifies again: re-entry.
        self.feed("2026-12-21", MOS=row(price=25.0))
        expected.append(("2026-12-21", "buy", 5000.0))
        self.assertEqual(self.trades(), expected)
        # The main portfolio's tables were never written.
        self.assertEqual(self.rows(db.paper_trades), [])
        self.assertEqual(self.rows(db.paper_snapshots), [])

    def test_qualifying_resets_streak(self):
        self.feed("2026-12-07", MOS=row())
        self.feed("2026-12-08", MOS=row(rev_growth=-0.1))
        self.feed("2026-12-09", MOS=row())
        self.feed("2026-12-10", MOS=row(rev_growth=-0.1))
        self.assertEqual(len(self.trades()), 1)
        self.assertTrue(self.load()["positions"][0]["pending_exit"])

    def test_cash_floor(self):
        config.PAPER_STARTING_CASH = 7000.0
        self.feed("2026-12-07", MOS=row(), MUR=row(), OSCR=row())
        self.assertEqual([t[2] for t in self.trades()], [5000.0, 2000.0, 0.0])
        notes = [t["note"] for t in self.rows(db.pad_paper_trades)]
        self.assertIn("scaled", notes[1])
        self.assertIn("no cash", notes[2])

    def test_refeeding_a_date_is_idempotent(self):
        tables = (db.pad_qualifications, db.pad_paper_trades,
                  db.pad_paper_positions, db.pad_paper_snapshots,
                  db.watchlist_evaluations)
        self.feed("2026-12-07", MOS=row())
        self.feed("2026-12-08", MOS=row(price=12.0))
        before = [self.rows(t) for t in tables]
        self.feed("2026-12-08", MOS=row(price=12.0))
        self.assertEqual(before, [self.rows(t) for t in tables])
        n = len(config.NAMES_TO_REVIEW)
        self.assertEqual(len(before[0]), 2 * n)
        # A corrected re-feed replaces that date's rows.
        self.feed("2026-12-08", MOS=row(price=12.0, ps_ttm=3.0))
        hist = {(r["run_date"], r["ticker"]): r
                for r in self.rows(db.pad_qualifications)}
        self.assertEqual(len(hist), 2 * n)
        fixed = hist[("2026-12-08", T)]
        self.assertEqual((fixed["qualified"], fixed["outcome"]),
                         (0, "failed"))
        self.assertEqual(json.loads(fixed["why_not"]),
                         ["P/S 3.00x not under 2x"])

    def test_watchlist_rows_and_order(self):
        # ANDE passes the frozen screen but is not beaten down; the
        # qualifier still sorts ahead of it.
        self.feed("2026-12-07", MOS=row(), ANDE=row(
            **{"pass": True, "fail_reasons": [], "ret_6m": 0.0}))
        with db.get_engine().connect() as conn:
            names = watchlist.load_watchlist(conn)
        self.assertEqual([d["ticker"] for d in names[:2]], [T, "ANDE"])
        self.assertTrue(names[0]["qualified"])
        self.assertEqual(names[1]["outcome"], "failed")
        self.assertEqual(names[-1]["outcome"], "gap")

    def test_missing_current_price_falls_back_to_cost_basis(self):
        self.feed("2026-12-07", MOS=row(price=10.0))
        self.feed("2026-12-08")
        p = self.load()["positions"][0]
        self.assertIsNone(p["current_price"])
        self.assertEqual(p["market_value"], 5000.0)

    def test_empty_and_pre_migration(self):
        self.assertIsNone(self.load())
        self.drop_0004()
        self.assertEqual(self.feed("2026-12-07", MOS=row()),
                         len(config.NAMES_TO_REVIEW))
        self.assertIsNone(self.load())
        with db.get_engine().connect() as conn:
            self.assertTrue(watchlist.load_watchlist(conn)[0]["qualified"])


class MainPortfolioRegressionTest(DbTest):
    def test_replay_over_ledger_history(self):
        days = [  # date, price, pass, fail reasons (None = absent)
            ("2026-12-07", 10.0, 1, []),
            ("2026-12-08", 11.0, 1, []),
            ("2026-12-14", 20.0, 1, []),
            ("2026-12-15", 20.0, 0, ["P/S 2.50x >= 2.0x"]),
            ("2026-12-16", 20.0, 0, ["P/S unavailable"]),
            ("2026-12-17", None, 0, None),
            ("2026-12-18", 30.0, 0, ["P/S 2.50x >= 2.0x"]),
            ("2026-12-21", 25.0, 1, []),
            ("2026-12-22", 25.0, 0, ["P/S 2.50x >= 2.0x"]),
        ]
        with db.get_engine().begin() as conn:
            for d, price, passed, reasons in days:
                conn.execute(db.screen_runs.insert().values(
                    run_id=f"r-{d}", run_date=d, status="success",
                    criteria_version="v1"))
                if reasons is None:
                    continue
                conn.execute(db.daily_evaluations.insert().values(**{
                    "run_id": f"r-{d}", "ticker": "LYFT", "price": price,
                    "pass": passed, "fail_reasons": json.dumps(reasons),
                    "criteria_version": "v1"}))
            summary = portfolio.rebuild_portfolio(conn)
            again = portfolio.rebuild_portfolio(conn)
            pf = portfolio.load_portfolio(conn)
        self.assertEqual(summary, again)
        self.assertEqual(self.trades(db.paper_trades), [
            ("2026-12-07", "buy", 5000.0),
            ("2026-12-14", "add", 1000.0),
            ("2026-12-18", "sell", 16500.0),
            ("2026-12-21", "buy", 5000.0),
        ])
        self.assertEqual([t["reason_label"] for t in pf["trades"]], [
            "Entered list", "Exited list (2 consecutive failures)",
            "Weekly DCA", "Entered list"])
        self.assertEqual(len(pf["snapshots"]), len(days))
        self.assertAlmostEqual(pf["realized_pnl"], 10500.0)
        self.assertTrue(pf["positions"][0]["pending_exit"])
        self.assertEqual(self.rows(db.pad_paper_snapshots), [])


class PagesTest(DbTest):
    @staticmethod
    def get(path):
        """GET through the ASGI app directly (no httpx dependency)."""
        from app.main import app
        sent = []

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            sent.append(message)

        asyncio.run(app({
            "type": "http", "asgi": {"version": "3.0"}, "method": "GET",
            "http_version": "1.1", "scheme": "http", "path": path,
            "raw_path": path.encode(), "root_path": "",
            "query_string": b"", "headers": [(b"host", b"test")],
            "client": ("test", 1), "server": ("test", 80),
        }, receive, send))
        body = b"".join(m.get("body", b"") for m in sent).decode()
        return sent[0]["status"], body

    def test_names_page_and_homepage(self):
        self.feed("2026-12-07", MOS=row())
        self.feed("2026-12-08", MOS=row(), MUR=row(ps_ttm=2.12),
                  OSCR=row(ret_3m=None))
        status, body = self.get("/names-to-review")
        self.assertEqual(status, 200)
        for text in ("no net-cash", "pill-qualified", "1\nqualified",
                     "P/S 2.12x not under 2x", "3M return unavailable",
                     "Outside universe", "Near miss",
                     "Beaten-Down Pad Experiment", "Dec 07, 2026",
                     "Experiment Trade History", "Qualified (beaten-down)"):
            self.assertIn(text, body)
        status, body = self.get("/")
        self.assertEqual(status, 200)
        self.assertNotIn("Beaten-Down", body)

    def test_names_page_before_history_and_migration(self):
        status, body = self.get("/names-to-review")
        self.assertEqual(status, 200)
        self.assertIn("has not started yet", body)
        self.drop_0004()
        self.feed("2026-12-07", MOS=row())
        status, body = self.get("/names-to-review")
        self.assertEqual(status, 200)
        self.assertIn("pill-qualified", body)
        self.assertIn("has not started yet", body)


if __name__ == "__main__":
    unittest.main()
