"""MLflow tracking: payload math, graceful no-op, and (when mlflow is
installed locally) a real round-trip through a temp SQLite store.

The no-op tests must pass with mlflow absent — that is the Render
free-tier configuration, where mlflow is deliberately not installed.
"""
import os
import tempfile
import unittest
from unittest import mock

from app import criteria, mlflow_tracking as mt

SUMMARY = {
    "as_of": "2026-12-07", "universe_name": "discovery",
    "universe": 200, "passed": 4, "failed": 196,
    "fail_reason_counts": {"P/S >= 2x": 50, "net debt (cash <= debt)": 10},
    "info_fetch_attempted": 20, "info_fetch_failures": 1,
    "tickers_no_price_data": 0, "tickers_rev_proxy": 3,
    "tickers_rev_unavailable": 40, "tickers_ps_edgar": 120,
    "tickers_ps_yahoo": 5,
    "prefilter": {"screener_total": 7000, "name_excluded": 400,
                  "candidates": 200},
    "observations": {"prices": {"AAA": 10.0}, "misses": {"BBB": "P/S high"}},
}


class Payloads(unittest.TestCase):
    def test_screen_run_payload(self):
        params, metrics, tags, artifact = mt.screen_run_payload(
            SUMMARY, run_id="run-1", run_date="2026-12-07")
        self.assertEqual(params["criteria_version"], criteria.CRITERIA_VERSION)
        self.assertEqual(params["ps_max"], str(criteria.PS_MAX))
        self.assertEqual(metrics["universe"], 200)
        self.assertAlmostEqual(metrics["pass_rate"], 0.02)
        self.assertEqual(metrics["fail__p_s_2x"], 50)
        self.assertEqual(metrics["fail__net_debt_cash_debt"], 10)
        self.assertEqual(metrics["prefilter__candidates"], 200)
        self.assertEqual(tags["prerun.run_id"], "run-1")
        # Per-ticker observations are counted, not duplicated.
        self.assertNotIn("observations", artifact)
        self.assertEqual(artifact["observations_counts"],
                         {"prices": 1, "misses": 1})

    def test_screen_run_payload_empty_summary_no_fake_metrics(self):
        _, metrics, tags, _ = mt.screen_run_payload(
            None, run_id="run-x", run_date="2026-12-08", status="failed")
        self.assertEqual(metrics, {})
        self.assertEqual(tags["prerun.status"], "failed")

    def test_pass_cohort_payload(self):
        cohort = [
            {"ticker": "AAA", "price": 10, "ps_ttm": 1.0, "net_cash": 5e8,
             "rev_growth": 0.10, "ret_6m": 0.0, "ret_3m": 0.0,
             "max_abs_monthly": 0.05, "mcap": 1e9},
            {"ticker": "BBB", "price": 20, "ps_ttm": 1.5, "net_cash": None,
             "rev_growth": 0.20, "ret_6m": 0.10, "ret_3m": -0.02,
             "max_abs_monthly": 0.07, "mcap": 3e9},
        ]
        _, metrics, _, artifact = mt.pass_cohort_payload(
            cohort, run_id="run-1", run_date="2026-12-07", passed_count=2)
        self.assertEqual(metrics["cohort_size"], 2)
        self.assertAlmostEqual(metrics["ps_ttm_median"], 1.25)
        self.assertEqual(metrics["net_cash_n"], 1)  # None omitted, not 0
        self.assertEqual(metrics["net_cash_mean"], 5e8)
        self.assertEqual(artifact["tickers"], ["AAA", "BBB"])

    def test_empty_cohort_logs_size_only(self):
        _, metrics, _, artifact = mt.pass_cohort_payload(
            [], run_id="run-2", run_date="2026-12-08", passed_count=0)
        self.assertEqual(metrics, {"cohort_size": 0.0,
                                   "passed_count_reported": 0.0})
        self.assertEqual(artifact["tickers"], [])

    def test_criteria_effectiveness_payload(self):
        report = {
            "counts": {"P/S": 50, "Growth": 10},
            "averages": {"P/S": (3, 0.04), "Growth": (0, None)},
            "samples": [{"ticker": "BBB", "rule": "P/S", "change": 0.04}],
            "basket": 0.12, "benchmark": 0.05, "coverage": 9,
            "complete": 9, "summaries": 10, "skipped": 2, "base_size": 4,
            "curve": [{"price": 1.0}, {"price": 1.05}, {"price": None},
                      {"price": 1.12}],
        }
        _, metrics, tags, _, series = mt.criteria_effectiveness_payload(
            report, window_start="2026-11-17", window_end="2026-12-07",
            n_screen_days=10)
        self.assertAlmostEqual(metrics["basket_minus_benchmark"], 0.07)
        self.assertEqual(metrics["fail_total__p_s"], 50)
        self.assertAlmostEqual(metrics["near_miss_avg_change__p_s"], 0.04)
        self.assertNotIn("near_miss_avg_change__growth", metrics)
        self.assertEqual(tags["prerun.window"], "2026-11-17..2026-12-07")
        self.assertEqual([s for s, _ in series], [0, 1, 3])
        self.assertAlmostEqual(series[-1][1], 0.12)


class GracefulNoOp(unittest.TestCase):
    def test_disabled_is_noop(self):
        with mock.patch.dict(os.environ, {"PRERUN_MLFLOW_ENABLED": "0"}):
            self.assertFalse(mt.is_available())
            self.assertIsNone(mt.log_screen_run(
                SUMMARY, run_id="r", run_date="2026-12-07"))
            self.assertIsNone(mt.log_pass_cohort(
                [], run_id="r", run_date="2026-12-07"))
            self.assertEqual(mt.backfill()["available"], False)

    def test_missing_mlflow_is_noop(self):
        # Simulate the Render config: mlflow not importable.
        with mock.patch.object(mt, "_load_mlflow", return_value=None):
            self.assertIsNone(mt.log_screen_run(
                SUMMARY, run_id="r", run_date="2026-12-07", strict=True))

    def test_default_store_is_under_repo_data_dir(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PRERUN_MLFLOW_DIR", None)
            os.environ.pop("MLFLOW_TRACKING_URI", None)
            self.assertTrue(str(mt.store_dir()).endswith(
                os.path.join("data", "mlflow")))
            self.assertTrue(mt.tracking_uri().startswith("sqlite:///"))


@unittest.skipUnless(mt.is_available(), "mlflow not installed (optional)")
class RealStoreRoundTrip(unittest.TestCase):
    def test_log_and_read_back_and_dedupe(self):
        import mlflow

        with tempfile.TemporaryDirectory() as tmp:
            env = {"PRERUN_MLFLOW_DIR": tmp}
            os.environ.pop("MLFLOW_TRACKING_URI", None)
            with mock.patch.dict(os.environ, env):
                run_id = mt.log_screen_run(
                    SUMMARY, run_id="run-1", run_date="2026-12-07",
                    strict=True)
                self.assertIsNotNone(run_id)
                # Idempotent: same prerun.run_id is skipped, --force re-logs.
                self.assertIsNone(mt.log_screen_run(
                    SUMMARY, run_id="run-1", run_date="2026-12-07",
                    strict=True))
                self.assertIsNotNone(mt.log_screen_run(
                    SUMMARY, run_id="run-1", run_date="2026-12-07",
                    force=True, strict=True))
                cohort_id = mt.log_pass_cohort(
                    [{"ticker": "AAA", "price": 10, "ps_ttm": 1.0}],
                    run_id="run-1", run_date="2026-12-07", passed_count=1,
                    strict=True)
                self.assertIsNotNone(cohort_id)

                client = mlflow.tracking.MlflowClient(mt.tracking_uri())
                run = client.get_run(run_id)
                self.assertEqual(run.data.params["criteria_version"],
                                 criteria.CRITERIA_VERSION)
                self.assertEqual(run.data.metrics["passed"], 4)
                self.assertAlmostEqual(run.data.metrics["pass_rate"], 0.02)
                self.assertEqual(run.data.tags["prerun.run_id"], "run-1")
                artifacts = [a.path for a in
                             client.list_artifacts(run_id)]
                self.assertIn("screen_run.json", artifacts)
                # Artifacts must stay inside the configured store, not
                # mlflow's ./mlruns fallback (fluent-API quirk, 3.x).
                exp = client.get_experiment_by_name(
                    mt.EXPERIMENTS["screen_run"])
                self.assertIn(tmp, exp.artifact_location)
                self.assertIn(tmp, client.get_run(run_id).info.artifact_uri)
                counts = mt.status()["run_counts"]
                self.assertEqual(counts["screen_run"], 2)
                self.assertEqual(counts["pass_cohort"], 1)
                self.assertEqual(counts["criteria_effectiveness"], 0)


if __name__ == "__main__":
    unittest.main()
