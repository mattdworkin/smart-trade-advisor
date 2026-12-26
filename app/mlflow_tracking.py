"""Optional MLflow experiment tracking for PreRun screen history.

What this is
------------
A local, metrics-only mirror of data PreRun already records, so screen
runs can be compared over time in the MLflow UI:

- ``prerun-screen-runs`` — one MLflow run per recorded screen run:
  frozen criteria as params, universe/pass/fail counts and fail-reason
  tallies as metrics, the (observation-stripped) summary as an artifact.
- ``prerun-pass-cohorts`` — one run per screen date describing that
  day's passing cohort (size plus mean/median of the recorded
  evaluation metrics), with the cohort itself as a JSON artifact.
- ``prerun-criteria-effectiveness`` — one run per evaluation window,
  built from the existing ``app.lessons.report`` output: per-rule fail
  totals, near-miss (failed exactly one rule, fully measured) average
  subsequent change, and the pass-basket vs first-day benchmark return.

What this is not
----------------
- Criteria stay FROZEN (app/criteria.py, v1). They are logged as params
  for provenance only; nothing here tunes, ranks, or recommends changing
  them, and no model is trained.
- Names to Review is never read. It stays a separate view/experiment.
- No fake data: every number comes from the caller's summary dict or
  from rows already in the PreRun database. Missing values are omitted,
  never zero-filled or interpolated.
- The web process never imports this module. It is a CLI / job-side
  tool, like app/refresh.py.

Graceful no-op
--------------
MLflow is an optional, local-only dependency (see
requirements-mlflow.txt and docs/mlflow.md). It is deliberately NOT in
requirements.txt, so the Render free-tier deploy neither installs it
nor can be broken by it. If mlflow is not installed, or
PRERUN_MLFLOW_ENABLED is set to 0/false/no/off, every log_* function
returns None and does nothing. By default log_* also swallows MLflow
errors (returns None) so a future refresh-job hook can never fail a
screen run; pass strict=True (the CLI does) to surface errors.

Store
-----
Local SQLite + file artifacts under ``data/mlflow/`` in the repo
(gitignored), overridable with PRERUN_MLFLOW_DIR or a full
MLFLOW_TRACKING_URI. View with:

    .venv/bin/mlflow ui --backend-store-uri sqlite:///data/mlflow/mlflow.db

Usage
-----
    python -m app.mlflow_tracking status     # installed? where? counts
    python -m app.mlflow_tracking backfill   # log all recorded history
    python -m app.mlflow_tracking backfill --force   # re-log duplicates
    python -m app.mlflow_tracking latest     # newest screen run + window

Backfill is idempotent: a screen run / cohort / effectiveness window
already present (matched by its prerun.* tags) is skipped unless
--force is given.
"""

import argparse
import json
import logging
import math
import os
import re
import sys
from pathlib import Path
from statistics import mean, median

from . import config, criteria

log = logging.getLogger("prerun.mlflow")

EXPERIMENTS = {
    "screen_run": "prerun-screen-runs",
    "pass_cohort": "prerun-pass-cohorts",
    "criteria_effectiveness": "prerun-criteria-effectiveness",
}

# Recorded daily_evaluations fields summarized for a pass cohort.
COHORT_FIELDS = ("price", "ps_ttm", "net_cash", "rev_growth",
                 "ret_6m", "ret_3m", "max_abs_monthly", "mcap")


# ------------------------------------------------------------ config --

def enabled():
    """True unless explicitly disabled. Installation is checked separately."""
    return os.environ.get("PRERUN_MLFLOW_ENABLED", "1").strip().lower() \
        not in ("0", "false", "no", "off", "")


def store_dir():
    """Directory holding the local SQLite store and artifacts."""
    override = os.environ.get("PRERUN_MLFLOW_DIR")
    return Path(override) if override else config.BASE_DIR / "data" / "mlflow"


def tracking_uri():
    override = os.environ.get("MLFLOW_TRACKING_URI")
    if override:
        return override
    return f"sqlite:///{store_dir() / 'mlflow.db'}"


def artifact_root():
    return (store_dir() / "artifacts").as_uri()


def _load_mlflow():
    """Import mlflow, or return None if unavailable/disabled. Never raises."""
    if not enabled():
        return None
    try:
        import mlflow
    except Exception:  # noqa: BLE001 — absence must be a clean no-op
        return None
    return mlflow


def is_available():
    return _load_mlflow() is not None


def status():
    """Plain-dict status for the CLI and tests. Makes no network calls."""
    mlflow = _load_mlflow()
    info = {
        "enabled": enabled(),
        "installed": mlflow is not None,
        "mlflow_version": getattr(mlflow, "__version__", None),
        "tracking_uri": tracking_uri(),
        "store_dir": str(store_dir()),
        "experiments": dict(EXPERIMENTS),
    }
    if mlflow is not None and (store_dir() / "mlflow.db").exists():
        try:
            client = mlflow.tracking.MlflowClient(tracking_uri())
            info["run_counts"] = {}
            for kind, name in EXPERIMENTS.items():
                exp = client.get_experiment_by_name(name)
                info["run_counts"][kind] = (
                    len(client.search_runs([exp.experiment_id],
                                           max_results=10000))
                    if exp else 0)
        except Exception as exc:  # noqa: BLE001 — status must not crash
            info["run_counts_error"] = str(exc)
    return info


# ------------------------------------------------- payload building --
# Pure functions: summary/report dicts in, (params, metrics, tags,
# artifact) out. Kept separate from MLflow so they are testable with
# mlflow absent, and so the exact numbers logged are auditable.

def _slug(text):
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_") or "other"


def _num(value):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _metrics(pairs):
    """{name: value} keeping only finite numbers; bools become 0/1."""
    out = {}
    for name, value in pairs.items():
        if isinstance(value, bool):
            out[name] = float(value)
            continue
        v = _num(value)
        if v is not None:
            out[name] = v
    return out


def criteria_params():
    """Frozen criteria as MLflow params — provenance, never tuning input."""
    return {
        "criteria_version": criteria.CRITERIA_VERSION,
        "ps_max": str(criteria.PS_MAX),
        "ret_6m_min": str(criteria.RET_6M_MIN),
        "ret_6m_max": str(criteria.RET_6M_MAX),
        "ret_3m_min": str(criteria.RET_3M_MIN),
        "ret_3m_max": str(criteria.RET_3M_MAX),
        "max_abs_monthly": str(criteria.MAX_ABS_MONTHLY),
        "lookback_6m_days": str(criteria.LOOKBACK_6M_DAYS),
        "lookback_3m_days": str(criteria.LOOKBACK_3M_DAYS),
        "disc_mcap_min": str(criteria.DISC_MCAP_MIN),
        "disc_mcap_max": str(criteria.DISC_MCAP_MAX),
        "disc_min_avgvol": str(criteria.DISC_MIN_AVGVOL),
        "disc_exchanges": ",".join(criteria.DISC_EXCHANGES),
    }


def screen_run_payload(summary, *, run_id, run_date, status="success",
                       criteria_version=None, source="db"):
    """Payload for one recorded screen run. ``summary`` is the dict the
    screener produced (screen_runs.summary_json); may be empty/None for
    failed runs, in which case only identity tags are logged."""
    summary = summary or {}
    metrics = _metrics({
        "universe": summary.get("universe"),
        "passed": summary.get("passed"),
        "failed": summary.get("failed"),
        "info_fetch_attempted": summary.get("info_fetch_attempted"),
        "info_fetch_failures": summary.get("info_fetch_failures"),
        "tickers_no_price_data": summary.get("tickers_no_price_data"),
        "tickers_rev_proxy": summary.get("tickers_rev_proxy"),
        "tickers_rev_unavailable": summary.get("tickers_rev_unavailable"),
        "tickers_ps_edgar": summary.get("tickers_ps_edgar"),
        "tickers_ps_yahoo": summary.get("tickers_ps_yahoo"),
    })
    if metrics.get("universe"):
        metrics["pass_rate"] = metrics.get("passed", 0.0) / metrics["universe"]
    for reason, count in (summary.get("fail_reason_counts") or {}).items():
        v = _num(count)
        if v is not None:
            metrics[f"fail__{_slug(reason)}"] = v
    prefilter = summary.get("prefilter") or {}
    for key in ("screener_total", "name_excluded", "candidates"):
        v = _num(prefilter.get(key))
        if v is not None:
            metrics[f"prefilter__{key}"] = v

    params = criteria_params()
    params["universe_name"] = str(summary.get("universe_name", "discovery"))
    tags = {
        "prerun.run_type": "screen_run",
        "prerun.run_id": str(run_id),
        "prerun.run_date": str(run_date),
        "prerun.status": str(status),
        "prerun.source": source,
        "criteria_version": criteria_version or criteria.CRITERIA_VERSION,
    }
    # Observations (per-ticker prices/misses) stay in the PreRun DB; the
    # artifact keeps the auditable summary without duplicating them.
    artifact = {k: v for k, v in summary.items() if k != "observations"}
    obs = summary.get("observations") or {}
    if obs:
        artifact["observations_counts"] = {
            k: len(v) for k, v in obs.items() if isinstance(v, dict)}
    return params, metrics, tags, artifact


def pass_cohort_payload(cohort, *, run_id, run_date, passed_count=None,
                        criteria_version=None, source="db"):
    """Payload for one day's passing cohort.

    ``cohort`` is a list of recorded evaluation dicts (ticker + the
    COHORT_FIELDS metrics). Only tickers actually recorded as passing
    belong here — the caller selects them; nothing is inferred. Fields
    with no recorded values get no metric (never zero-filled).
    """
    cohort = list(cohort or [])
    metrics = {"cohort_size": float(len(cohort))}
    if passed_count is not None:
        metrics["passed_count_reported"] = float(passed_count)
    for field in COHORT_FIELDS:
        values = [v for v in (_num(row.get(field)) for row in cohort)
                  if v is not None]
        if values:
            metrics[f"{field}_mean"] = mean(values)
            metrics[f"{field}_median"] = median(values)
            metrics[f"{field}_n"] = float(len(values))
    params = criteria_params()
    tags = {
        "prerun.run_type": "pass_cohort",
        "prerun.run_id": str(run_id),
        "prerun.run_date": str(run_date),
        "prerun.source": source,
        "prerun.cohort_source": "daily_evaluations pass=1",
        "criteria_version": criteria_version or criteria.CRITERIA_VERSION,
    }
    artifact = {
        "run_id": run_id, "run_date": run_date,
        "tickers": sorted(str(row.get("ticker")) for row in cohort),
        "cohort": [{k: row.get(k) for k in ("ticker",) + COHORT_FIELDS}
                   for row in cohort],
    }
    return params, metrics, tags, artifact


def criteria_effectiveness_payload(report, *, window_start, window_end,
                                   n_screen_days, source="db"):
    """Payload from an app.lessons.report() dict over a date window.

    Near-miss averages are the mean subsequent price change of tickers
    that failed exactly one fully-measured rule (lessons/observations
    semantics) — descriptive history, not evidence a rule should move.
    """
    report = report or {}
    metrics = _metrics({
        "basket_return": report.get("basket"),
        "benchmark_return": report.get("benchmark"),
        "coverage_days": report.get("coverage"),
        "complete_days": report.get("complete"),
        "summary_days": report.get("summaries"),
        "skipped_prices": report.get("skipped"),
        "base_cohort_size": report.get("base_size"),
        "near_miss_samples": len(report.get("samples") or []),
        "screen_days": n_screen_days,
    })
    if "basket_return" in metrics and "benchmark_return" in metrics:
        metrics["basket_minus_benchmark"] = (
            metrics["basket_return"] - metrics["benchmark_return"])
    for rule, count in (report.get("counts") or {}).items():
        v = _num(count)
        if v is not None:
            metrics[f"fail_total__{_slug(rule)}"] = v
    for rule, pair in (report.get("averages") or {}).items():
        try:
            n, avg = pair
        except (TypeError, ValueError):
            continue
        if _num(n) is not None:
            metrics[f"near_miss_n__{_slug(rule)}"] = float(n)
        if _num(avg) is not None:
            metrics[f"near_miss_avg_change__{_slug(rule)}"] = float(avg)
    # Basket curve as a stepped metric series (return since window start).
    curve = [p.get("price") for p in (report.get("curve") or [])
             if isinstance(p, dict)]
    series = [(i, float(p) - 1.0) for i, p in enumerate(curve)
              if _num(p) is not None]

    params = criteria_params()
    tags = {
        "prerun.run_type": "criteria_effectiveness",
        "prerun.window": f"{window_start}..{window_end}",
        "prerun.window_start": str(window_start),
        "prerun.window_end": str(window_end),
        "prerun.source": source,
        "criteria_version": criteria.CRITERIA_VERSION,
    }
    artifact = {
        "window_start": window_start, "window_end": window_end,
        "counts": report.get("counts"), "averages": {
            k: list(v) for k, v in (report.get("averages") or {}).items()},
        "samples": report.get("samples"),
        "basket": report.get("basket"), "benchmark": report.get("benchmark"),
        "coverage": report.get("coverage"), "complete": report.get("complete"),
        "summaries": report.get("summaries"), "skipped": report.get("skipped"),
        "base_size": report.get("base_size"),
    }
    return params, metrics, tags, artifact, series


# ---------------------------------------------------------- logging --

def _experiment_id(mlflow, kind):
    name = EXPERIMENTS[kind]
    client = mlflow.tracking.MlflowClient(tracking_uri())
    exp = client.get_experiment_by_name(name)
    if exp is None:
        # Only pass an artifact location for the default local store;
        # a user-supplied MLFLOW_TRACKING_URI keeps its own defaults.
        kwargs = {} if os.environ.get("MLFLOW_TRACKING_URI") else {
            "artifact_location": artifact_root()}
        return client.create_experiment(name, **kwargs)
    return exp.experiment_id


def _already_logged(mlflow, kind, dedupe_tag, dedupe_value):
    client = mlflow.tracking.MlflowClient(tracking_uri())
    exp = client.get_experiment_by_name(EXPERIMENTS[kind])
    if exp is None:
        return False
    for run in client.search_runs([exp.experiment_id], max_results=10000):
        if run.data.tags.get(dedupe_tag) == dedupe_value:
            return True
    return False


def _log(kind, run_name, payload, *, dedupe=None, force=False,
         strict=False, series=None):
    """Log one payload; return the MLflow run id, None for no-op/skip.

    dedupe is a (tag, value) pair: if a run with that tag already
    exists in the experiment and force is False, nothing is logged.
    """
    mlflow = _load_mlflow()
    if mlflow is None:
        return None
    params, metrics, tags, artifact = payload
    try:
        if not os.environ.get("MLFLOW_TRACKING_URI"):
            store_dir().mkdir(parents=True, exist_ok=True)
            (store_dir() / "artifacts").mkdir(parents=True, exist_ok=True)
        if dedupe and not force and _already_logged(mlflow, kind, *dedupe):
            log.info("mlflow: %s %s=%s already logged, skipping",
                     kind, dedupe[0], dedupe[1])
            return None
        # Client API only, never the fluent API: mlflow 3.x ignores
        # create_experiment's artifact_location once set_tracking_uri
        # has been called, silently falling back to ./mlruns — which
        # would scatter artifacts outside the gitignored store.
        import tempfile
        import time

        from mlflow.entities import Metric, Param

        client = mlflow.tracking.MlflowClient(tracking_uri())
        run = client.create_run(
            _experiment_id(mlflow, kind), run_name=run_name, tags=tags)
        run_id = run.info.run_id
        try:
            now_ms = int(time.time() * 1000)
            client.log_batch(
                run_id,
                params=[Param(k, v) for k, v in params.items()],
                metrics=[Metric(k, v, now_ms, 0)
                         for k, v in metrics.items()] + [
                    Metric("basket_curve_return", value, now_ms, step)
                    for step, value in series or []])
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / f"{kind}.json"
                path.write_text(json.dumps(artifact, indent=2,
                                           default=str))
                client.log_artifact(run_id, str(path))
        except Exception:
            client.set_terminated(run_id, status="FAILED")
            raise
        client.set_terminated(run_id, status="FINISHED")
        return run_id
    except Exception:  # noqa: BLE001 — tracking must never break a screen
        if strict:
            raise
        log.exception("mlflow logging failed for %s (continuing)", kind)
        return None


def log_screen_run(summary, *, run_id, run_date, status="success",
                   criteria_version=None, source="db", force=False,
                   strict=False):
    """Log one screen run. Safe to call from the refresh job: no-op
    (returns None) when mlflow is absent/disabled or already logged."""
    payload = screen_run_payload(
        summary, run_id=run_id, run_date=run_date, status=status,
        criteria_version=criteria_version, source=source)
    return _log("screen_run", f"screen {run_date}", payload,
                dedupe=("prerun.run_id", str(run_id)), force=force,
                strict=strict)


def log_pass_cohort(cohort, *, run_id, run_date, passed_count=None,
                    criteria_version=None, source="db", force=False,
                    strict=False):
    payload = pass_cohort_payload(
        cohort, run_id=run_id, run_date=run_date,
        passed_count=passed_count, criteria_version=criteria_version,
        source=source)
    return _log("pass_cohort", f"cohort {run_date}", payload,
                dedupe=("prerun.run_id", str(run_id)), force=force,
                strict=strict)


def log_criteria_effectiveness(report, *, window_start, window_end,
                               n_screen_days, source="db", force=False,
                               strict=False):
    params, metrics, tags, artifact, series = \
        criteria_effectiveness_payload(
            report, window_start=window_start, window_end=window_end,
            n_screen_days=n_screen_days, source=source)
    return _log("criteria_effectiveness",
                f"effectiveness {window_start}..{window_end}",
                (params, metrics, tags, artifact),
                dedupe=("prerun.window", f"{window_start}..{window_end}"),
                force=force, strict=strict, series=series)


# ------------------------------------------------------- DB backfill --

def backfill(*, force=False, latest_only=False, strict=True):
    """Log recorded history from the PreRun database.

    Reads screen_runs + daily_evaluations (via app.lessons.history, the
    same final-run-per-day view the insights page uses) and the
    lessons.report criteria-effectiveness window. Read-only against
    PreRun tables; writes only to the MLflow store. Names to Review
    tables are never touched.
    """
    if _load_mlflow() is None:
        return {"available": False, "logged": {}, "skipped": {}}
    from sqlalchemy import select

    from . import db, lessons

    logged = {"screen_run": 0, "pass_cohort": 0, "criteria_effectiveness": 0}
    skipped = dict(logged)
    with db.session() as s:
        runs, rows = lessons.history(s, [], include_summaries=True)
        dates = sorted(runs)
        if latest_only and dates:
            dates = dates[-1:]
        for day in dates:
            run = runs[day]
            summary = json.loads(run["summary_json"] or "{}")
            # summary counts are authoritative; fall back to the row's
            # recorded counts only if the summary lacks them.
            summary.setdefault("universe", run["universe_count"])
            cohort = [dict(by_day[day], ticker=t)
                      for t, by_day in rows.items()
                      if day in by_day and by_day[day]["pass"]]
            passed = summary.get("passed")
            if passed is None:
                passed = len(cohort)
                summary["passed"] = passed
            rid = log_screen_run(
                summary, run_id=run["run_id"], run_date=day,
                source="db-backfill", force=force, strict=strict)
            logged["screen_run"] += rid is not None
            skipped["screen_run"] += rid is None
            cid = log_pass_cohort(
                cohort, run_id=run["run_id"], run_date=day,
                passed_count=passed, source="db-backfill",
                force=force, strict=strict)
            logged["pass_cohort"] += cid is not None
            skipped["pass_cohort"] += cid is None
        if runs:
            report = lessons.report(runs, rows)
            eid = log_criteria_effectiveness(
                report, window_start=min(runs), window_end=max(runs),
                n_screen_days=len(runs), source="db-backfill",
                force=force, strict=strict)
            logged["criteria_effectiveness"] += eid is not None
            skipped["criteria_effectiveness"] += eid is None
    return {"available": True, "logged": logged, "skipped": skipped,
            "screen_days": len(runs)}


# ---------------------------------------------------------------- CLI --

def main(argv=None):
    ap = argparse.ArgumentParser(
        description="PreRun MLflow tracking (optional, local-only)")
    ap.add_argument("command", choices=("status", "backfill", "latest"))
    ap.add_argument("--force", action="store_true",
                    help="re-log runs that are already in the store")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    if args.command == "status":
        print(json.dumps(status(), indent=2, default=str))
        if not is_available():
            print("mlflow not installed or disabled — tracking is a no-op. "
                  "Install locally: .venv/bin/pip install "
                  "-r requirements-mlflow.txt")
        return 0
    result = backfill(force=args.force, latest_only=args.command == "latest")
    if not result["available"]:
        print("mlflow not installed or disabled — nothing logged (no-op). "
              "Install locally: .venv/bin/pip install "
              "-r requirements-mlflow.txt")
        return 0
    print(f"MLflow backfill: logged {result['logged']}, "
          f"skipped already-logged {result['skipped']} "
          f"({result['screen_days']} screen days in DB)")
    print(f"Store: {tracking_uri()}")
    print("View:  .venv/bin/mlflow ui "
          f"--backend-store-uri {tracking_uri()} --port 5000")
    return 0


if __name__ == "__main__":
    sys.exit(main())
