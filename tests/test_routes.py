"""Route-level tests for the views test_pad.py does not cover:
 /health, /ledger, and /stock/{ticker} (known, unknown, and with the
database unreachable). Screen criteria are not exercised here; the
ledger row below is inserted directly, exactly as a refresh would
have stored it.

Run: python -m unittest discover -s tests
"""

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import config, db  # noqa: E402


def get(path):
    """GET through the ASGI app directly (no httpx dependency),
    mirroring PagesTest.get in test_pad.py."""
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


class RouteTest(unittest.TestCase):
    """Fresh migrated SQLite file per test."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.addCleanup(setattr, config, "DATABASE_URL",
                        config.DATABASE_URL)
        config.DATABASE_URL = f"sqlite:///{self.tmp / 'test.db'}"
        self.reset_engine()
        self.addCleanup(self.reset_engine)
        db.run_migrations()

    @staticmethod
    def reset_engine():
        if db._engine is not None:
            db._engine.dispose()
        db._engine = db._Session = None

    def add_entry(self, ticker="ACME", **kw):
        row = {
            "ticker": ticker,
            "company_name": "Acme Corp",
            "first_flagged_date": "2026-12-07",
            "first_flagged_price": 10.0,
            "flag_ps": 1.0,
            "flag_net_cash": 1e6,
            "flag_rev_growth": 0.05,
            "flag_ret_6m": 0.0,
            "flag_ret_3m": 0.0,
            "flag_max_monthly": 0.05,
            "flag_mcap": 1e9,
            "flag_criteria_version": "v1",
            "status": "passing",
            "current_price": 11.0,
            "pct_since_flag": 0.1,
            "cur_ps": 1.1,
            "cur_net_cash": 1.1e6,
            "cur_rev_growth": 0.06,
            "cur_ret_6m": 0.1,
            "cur_ret_3m": 0.05,
            "cur_max_monthly": 0.05,
        }
        row.update(kw)
        with db.get_engine().begin() as conn:
            conn.execute(db.ledger_entries.insert().values(**row))

    def test_health_needs_no_database(self):
        status, body = get("/health")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body),
                         {"status": "ok", "product": config.PRODUCT_NAME})

    def test_ledger_empty_then_lists_entries_oldest_first(self):
        status, body = get("/ledger")
        self.assertEqual(status, 200)
        self.assertIn("The ledger is empty", body)

        self.add_entry("ZZZZ", first_flagged_date="2026-12-08")
        self.add_entry("ACME", first_flagged_date="2026-12-07")
        status, body = get("/ledger")
        self.assertEqual(status, 200)
        self.assertIn("2 names", body)
        self.assertLess(body.index("/stock/ACME"),
                        body.index("/stock/ZZZZ"))

    def test_stock_page_for_known_ticker_any_case(self):
        self.add_entry()
        for path in ("/stock/ACME", "/stock/acme"):
            status, body = get(path)
            self.assertEqual(status, 200, path)
            self.assertIn("Acme Corp", body)
            self.assertIn("Still passing", body)
            self.assertIn("Flag time vs now", body)

    def test_stock_page_unknown_ticker_is_404_and_escaped(self):
        status, body = get("/stock/NOPE")
        self.assertEqual(status, 404)
        self.assertIn("NOPE is not in the ledger", body)

        status, body = get("/stock/<script>alert(1)")
        self.assertEqual(status, 404)
        self.assertNotIn("<SCRIPT>", body)
        self.assertIn("&lt;SCRIPT&gt;", body)

    def test_pages_render_empty_state_when_store_unreachable(self):
        # Point at a directory that does not exist: every query fails,
        # and the boot contract (SPEC section 9) is empty states,
        # never a 500. /stock is the one deliberate 503.
        config.DATABASE_URL = f"sqlite:///{self.tmp / 'gone' / 'x.db'}"
        self.reset_engine()
        for path in ("/", "/ledger"):
            status, _ = get(path)
            self.assertEqual(status, 200, path)
        status, body = get("/stock/ACME")
        self.assertEqual(status, 503)
        self.assertIn("Ledger unavailable", body)
        status, _ = get("/health")
        self.assertEqual(status, 200)


if __name__ == "__main__":
    unittest.main()
