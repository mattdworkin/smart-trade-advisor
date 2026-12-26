import json
import os
import unittest
from unittest.mock import patch

from app import ask, lessons, main


def fixtures():
    latest = dict(run_date="2026-12-07")
    entries = [dict(ticker="FIX", status="passing", company_name="DO NOT SEND",
                    cur_ps=1.25, cur_rev_growth=.04)]
    lessons.explain(entries, latest, {})
    report = dict(samples=[dict(ticker="OLD", rule="Net cash", start="2026-12-01")],
                  basket=.01, benchmark=.02, skipped=3, summaries=1, counts={"Growth": 4})
    for q in ["Why is FIX passing?", "What almost passed?", "Explain lessons",
              "Closest-limit risks", "Why is FAKE passing?"]:
        yield ask.snapshot(*ask.intent(q), latest, entries, report, main.distance, main.fmt_pct)
    yield ask.snapshot("why", "FIX", None, [], None, main.distance, main.fmt_pct)


class AskTests(unittest.TestCase):
    def test_bindings(self):
        why, miss, lesson, risk, unknown, empty = fixtures()
        self.assertEqual(why["blocks"]["MarginTable"], [
            ["FIX", "P/S", "ceiling 2.000×", "0.750×"],
            ["FIX", "Growth", "floor 0.00%", "4.00 pp"]])
        self.assertEqual(risk["blocks"]["MarginTable"], why["blocks"]["MarginTable"][1:])
        self.assertEqual(miss["blocks"]["NearMissList"], [["OLD", "Net cash", "2026-12-01"]])
        self.assertEqual(lesson["blocks"]["CohortChart"], [("Growth", 4)])
        self.assertEqual(lesson["blocks"]["LessonsSummary"][0][1], "+1.0%")
        self.assertNotIn("FAKE", json.dumps(unknown))
        self.assertNotIn("DO NOT SEND", json.dumps(why))
        self.assertFalse(empty["blocks"])
        with self.assertRaises(ValueError):
            ask.intent("rank by news and hype")

    @patch.dict(os.environ, OPENAI_API_KEY="")
    @patch("app.ask.requests.post")
    def test_local(self, post):
        for data in fixtures():
            frames = list(map(json.loads, ask.stream("why", data)))
            self.assertIn("Local", frames[0]["mode"])
            self.assertEqual([f["lang"].strip() for f in frames[1:]], next(ask.programs(data)))
        post.assert_not_called()

    @patch.dict(os.environ, OPENAI_API_KEY="test")
    def test_reject_injection_after_valid_prefix(self):
        data = next(fixtures())
        lines = next(ask.programs(data))
        with patch.object(ask, "model_lines", return_value=[lines[0], 'part0 = WarningNote("FAKE $99")']):
            output = "".join(ask.stream("why", data))
        self.assertNotIn("FAKE", output)
        self.assertIn('"reset": true', output)
        self.assertIn("Local", output)

    @patch.dict(os.environ, OPENAI_API_KEY="test")
    @patch("app.ask.requests.post")
    def test_provider(self, post):
        data = next(fixtures())
        lines = list(ask.programs(data))[-1]
        events = [b"data: " + json.dumps({"choices":[{"delta":{"content":chunk}}]}).encode()
                  for chunk in ["root", "\n".join(lines)[4:]]]
        post.return_value.__enter__.return_value.iter_lines.return_value = events + [b"data: [DONE]"]
        frames = list(map(json.loads, ask.stream("why", data)))
        self.assertEqual([f["lang"].strip() for f in frames[1:]], lines)
        self.assertNotIn("FIX", json.dumps(post.call_args.kwargs["json"]))


if __name__ == "__main__":
    with patch.dict(os.environ, OPENAI_API_KEY=""):
        for data in fixtures():
            frames = list(map(json.loads, ask.stream("why", data)))
            print(json.dumps(dict(data=data, lang="".join(f["lang"] for f in frames[1:]))))
