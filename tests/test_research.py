import asyncio
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from sqlalchemy import create_engine

from app import db, lake, mcp_server, operations, research
from app.main import app
from app.research import PaperStrategySpec as Spec


def sample():
    runs, rows = [], []
    for day, price, outcome in [(1, 10, "pass"), (8, 10, "pass"), (9, 11, "fail"),
                                (10, None, "gap"), (11, None, "fail"), (12, 5, "fail")]:
        runs.append(dict(run_id=str(day), run_date=f"2026-06-{day:02}", status="success",
                         criteria_version="v1"))
        row = dict(run_id=str(day), ticker="A", price=price, criteria_version="v1",
                   fail_reasons=json.dumps(["P/S unavailable" if outcome == "gap" else "P/S high"]))
        row["pass"] = int(outcome == "pass")
        rows.append(row)
    return runs, rows


class Replay(unittest.TestCase):
    def test_spec(self):
        for kwargs in [dict(initial_buy=0), dict(starting_cash=float("nan")),
                       dict(weekly_dca=-1), dict(exit_confirm_days=True),
                       dict(exit_confirm_days=1.5), dict(starting_cash="100")]:
            with self.assertRaises(ValueError):
                Spec(**kwargs)
        self.assertEqual(Spec(initial_buy=2).spec_hash, Spec(initial_buy=2.).spec_hash)
        self.assertNotEqual(Spec(initial_buy=2).spec_hash, Spec(initial_buy=3).spec_hash)

    def test_gap_scaling_and_exit(self):
        result = research.backtest(*sample(), Spec(65, 52, 20, 2))
        buy, add, sell = result["fills"]
        self.assertEqual(buy["shares"], 5.2)
        self.assertEqual(add["amount"], 13)
        self.assertEqual(add["cash_after"], 0)
        self.assertEqual(sell["trade_date"], "2026-06-11")
        self.assertEqual(sell["price"], 11)
        self.assertEqual(result["statistics"]["win_rate"], 1)
        self.assertAlmostEqual(result["statistics"]["percent_change"], 10)
        self.assertAlmostEqual(result["benchmark"]["percent_change"], -50)

    def test_nonfinite_benchmark_prices(self):
        # A later inf/NaN recorded price is missing data, not a benchmark
        # move: the benchmark keeps the last usable price (11 vs base 10).
        for bad in (float("inf"), float("nan")):
            runs, rows = sample()
            rows[-1]["price"] = bad
            result = research.backtest(runs, rows, Spec(65, 52, 20, 2))
            self.assertAlmostEqual(result["benchmark"]["percent_change"], 10)
            json.dumps(result, allow_nan=False)  # strict-JSON safe
        # An inf first-day price cannot anchor the benchmark at all.
        runs, rows = sample()
        rows[0]["price"] = float("inf")
        result = research.backtest(runs, rows, Spec(65, 52, 20, 2))
        self.assertEqual(result["benchmark"]["label"], "Cash")
        self.assertEqual(result["benchmark"]["tickers"], [])
        self.assertEqual(result["benchmark"]["percent_change"], 0)
        json.dumps(result, allow_nan=False)

    def test_absent_and_reset(self):
        runs, rows = sample()
        rows.pop(3)
        self.assertEqual(research.backtest(runs, rows)["fills"][-1]["action"], "sell")
        rows[3]["pass"] = 1
        self.assertEqual(len(research.backtest(runs, rows)["fills"]), 2)

    def test_sweep_and_folds(self):
        ranked = research.sweep(*sample(), {"initial_buy": [1, 1000]})["ranked"]
        self.assertEqual(ranked[0]["spec"]["initial_buy"], 1000)
        self.assertTrue(any(c["name"] == "overfit" and c["verdict"] == "warning"
                            for c in ranked[0]["checks"]))
        result = research.walk_forward(*sample(), folds=2)
        a, b = result["folds"]
        self.assertLess(a["end"], b["start"])
        self.assertEqual(b["benchmark"]["label"], "Cash")
        with self.assertRaises(ValueError):
            research.sweep(*sample(), {"weekly_dca": list(range(65))})

    def test_claim_and_future_evaluation(self):
        runs, rows = sample()
        rows[0]["evaluation_date"] = "2026-06-02"
        result = research.backtest(runs, rows, Spec(65, 52, 20, 2))
        self.assertEqual(result["checks"][2]["verdict"], "refuted")
        result = research.backtest(*sample(), Spec(65, 52, 20, 2))
        for n, verdict in [(60, "supported"), (6, "refuted")]:
            check = research.skeptic(result, f"strategy beat benchmark by {n}%")[-1]
            self.assertEqual(check["verdict"], verdict)


async def request(path, body=None):
    events = []

    async def receive():
        return {"type": "http.request", "body": json.dumps(body).encode()}

    async def send(event):
        events.append(event)

    task = asyncio.create_task(app(dict(type="http", path=path, method="POST" if body else "GET",
                   headers=[(b"content-type", b"application/json"), (b"x-prerun-token", b"test-token")], query_string=b""),
              receive, send))
    # Keep the selector awake on sandboxes that block socketpair wakeups.
    async with asyncio.timeout(5):
        while not task.done():
            await asyncio.sleep(0.01)
        await task
    return events[0]["status"], json.loads(events[-1]["body"])


class Integration(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.engine = create_engine("sqlite:///" + str(self.root / "test.db"))
        self.addCleanup(self.engine.dispose)
        self.enterContext(patch.object(db, "get_engine", return_value=self.engine))
        db.run_migrations()
        self.assertEqual(db.run_migrations(), [])
        with self.engine.begin() as conn:
            for table, rows in zip((db.screen_runs, db.daily_evaluations), sample()):
                conn.execute(table.insert(), rows)

    def test_operations(self):
        job = operations.submit("backtest", {}, "one")
        result = operations.run_operation(job["id"])
        self.assertEqual([s["status"] for s in result["trace"]], ["queued", "running", "succeeded"])
        self.assertEqual(operations.submit("backtest", {}, "one"), result)
        self.assertEqual(operations.run_operation(job["id"]), result)
        self.assertEqual(len(operations.list_operations()), 1)
        failed = operations.submit("walk_forward", {"folds": 7}, "two")
        self.assertEqual(operations.run_operation(failed["id"])["status"], "failed")
        for kind, spec in [("sweep", {"grid": {"weekly_dca": [0, 5]}}),
                           ("walk_forward", {}), ("skeptic", {"claim": "unverified"})]:
            job = operations.submit(kind, spec, kind)
            self.assertEqual(operations.run_operation(job["id"])["status"], "succeeded")

    def test_lake(self):
        def export():
            with self.engine.connect() as conn:
                lake.export(conn, self.root)
            return {p: p.read_bytes() for p in self.root.rglob("*.gz")}

        self.assertEqual(export(), export())
        result = lake.query("daily_evaluations", ["price"], {"run_id": "1"}, root=self.root)
        self.assertEqual(result["rows"], [{"price": 10}])
        for args in [("../",), ("screen_runs", ["*"]), ("screen_runs", None, {"bad": 2})]:
            with self.assertRaises(ValueError):
                lake.query(*args, root=self.root)

    def test_rpc(self):
        def rpc(method, **params):
            return mcp_server.handle(dict(jsonrpc="2.0", id=1, method=method, params=params))

        self.assertIn("capabilities", rpc("initialize")["result"])
        self.assertEqual(len(rpc("tools/list")["result"]["tools"]), 7)
        data = rpc("tools/call", name="prerun_backtest")["result"]["content"]
        self.assertEqual(json.loads(data[0]["text"])["status"], "succeeded")
        self.assertIn("error", rpc("tools/call", name="prerun_lake_query",
                                   arguments=dict(table="screen_runs", root="/tmp")))

    def test_api(self):
        os.environ["PRERUN_OPERATIONS_TOKEN"] = "test-token"
        for path in ("/health", "/api/research/spec", "/api/lake/schema"):
            self.assertEqual(asyncio.run(request(path))[0], 200)
        body = dict(kind="backtest", spec={}, idempotency_key="abc")
        path = "/api/operations"
        status, job = asyncio.run(request(path, body))
        self.assertEqual(status, 200)
        self.assertEqual(asyncio.run(request(path + "/" + job["id"]))[1], job)
        self.assertEqual(asyncio.run(request(path))[1], [job])
        body["spec"] = {"initial_buy": 10}
        self.assertEqual(asyncio.run(request(path, body))[0], 409)
