import json
import unittest

from app import lessons, observations


class Lessons(unittest.TestCase):
    def test_boundaries_and_peer_context(self):
        a = dict(ticker="A", status="passing", cur_ps=1, cur_rev_growth=.1,
                 cur_ret_3m=-.05, cur_net_cash=100, cur_max_monthly=.15)
        b = dict(a, ticker="B", cur_ps=1.5, cur_rev_growth=.15)
        lessons.explain([a, b], None, {})
        self.assertTrue(a["margins"]["Monthly"]["ok"])
        self.assertEqual(a["margins"]["P/S"]["rank"], 1)
        self.assertEqual(a["margins"]["Growth"]["rank"], 2)
        self.assertEqual(a["margins"]["3M"]["side"], "floor")
        self.assertEqual(a["nearest"], "3M")
        for m in lessons.margins(dict(cur_ps=2, cur_net_cash=0, cur_rev_growth=0)).values():
            self.assertFalse(m["ok"])
        self.assertTrue(lessons.margins(dict(cur_volume=100000))["Volume"]["ok"])

    def test_gaps_and_reentry(self):
        def row(price, passed=True, reasons=None):
            return dict(price=price, fail_reasons=json.dumps(reasons or []), **{"pass": passed})
        rows = {"1": row(20), "2": row(25), "3": row(15, False, ["P/S high"]),
                "4": row(18), "5": row(None, False, ["no price data"]), "6": row(21)}
        result = lessons.outcomes(rows, ("3", 15))
        self.assertEqual(result["passed"], 4)
        self.assertEqual(result["streak"], 2)
        self.assertAlmostEqual(result["drawdown"], -.4)
        self.assertAlmostEqual(result["since_exit"], .4)
        self.assertIsNone(lessons.outcomes(rows, ("6", 21))["since_exit"])

    def test_capture_and_basket(self):
        miss = dict(ticker="X", price="10", ps_ttm=3, net_cash=5, rev_growth=.01,
                    ret_6m=.1, ret_3m=.02, max_abs_monthly=.13, fail_reasons="['P/S high']")
        obs = observations.capture([miss, dict(miss, ticker="Y", net_cash=None),
                                    dict(miss, ticker="Z", fail_reasons=["A", "B"])])
        self.assertEqual(obs["misses"], {"X": "P/S high"})
        runs = {str(i): dict(universe_count=5, summary_json=json.dumps({
            "fail_reason_counts": {"P/S >= 2x": 1},
            "observations": obs if i<3 else {"prices":{"X":12}}})) for i in range(1,4)}
        rows = {"A":{"1":{"pass":True,"price":10},"2":{"pass":False,"price":12},
                     "3":{"pass":False,"price":9}},
                "B":{"2":{"pass":True,"price":10},"3":{"pass":True,"price":11}}}
        result = lessons.report(runs, rows)
        self.assertAlmostEqual(result["basket"], .32)
        self.assertAlmostEqual(result["benchmark"], -.1)
        self.assertEqual(result["counts"]["P/S"], 3)
        self.assertEqual(len(result["samples"]), 1)
        self.assertAlmostEqual(result["samples"][0]["change"], .2)

    def test_legacy_ledger_missing_prices_and_no_future_data(self):
        run = dict(universe_count=1, summary_json="{}")
        record = {"pass": 0, "fail_reasons": '["P/S high"]', "price": 20,
                  "ps_ttm": 3, "net_cash": 1, "rev_growth": .1, "ret_6m": .1,
                  "ret_3m": .05, "max_abs_monthly": .1}
        result = lessons.report({"1":run, "2":run}, {"A":{"1":record}})
        self.assertIsNone(result["basket"])
        self.assertIsNone(result["samples"][0]["change"])
        self.assertEqual(result["summaries"], 0)
        self.assertEqual(lessons.report({}, {})["samples"], [])

    def test_unsigned_posts_rejected(self):
        from app.main import create_operation
        from fastapi import HTTPException, Request
        request = Request({"type":"http", "headers":[]})
        with self.assertRaises(HTTPException) as error:
            create_operation({}, request)
        self.assertEqual(error.exception.status_code, 403)
