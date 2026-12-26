# MLflow experiment tracking (optional, local-only)

PreRun mirrors its recorded screen history into [MLflow](https://mlflow.org)
so screen runs, pass cohorts, and criteria-effectiveness can be compared
over time in a UI. This is descriptive bookkeeping over data PreRun already
records — no model is trained, criteria stay **frozen at v1**
(`app/criteria.py`, logged as params for provenance only), Names to Review
is never read, and missing values are omitted rather than filled in.

## Why it is not in production

MLflow is heavy (~40 transitive packages: Flask, scikit-learn, pyarrow, …).
It is deliberately **not** in `requirements.txt`, so the Render free-tier
deploy neither installs it nor can be broken by it. `app/mlflow_tracking.py`
imports mlflow lazily and is a graceful no-op when it is absent or when
`PRERUN_MLFLOW_ENABLED=0`. The web process never imports the module at all;
tracking runs from the CLI (or a future refresh-job hook — `log_screen_run`
never raises unless `strict=True`).

## Install (local only)

```bash
.venv/bin/pip install -r requirements-mlflow.txt
```

## Log history

```bash
.venv/bin/python -m app.mlflow_tracking status    # installed? store? counts
.venv/bin/python -m app.mlflow_tracking backfill  # all recorded history
.venv/bin/python -m app.mlflow_tracking latest    # newest run + window
```

Backfill reads `screen_runs` + `daily_evaluations` through the same
final-run-per-day view as the insights page (`app.lessons.history` /
`app.lessons.report`) and is read-only against PreRun tables. It is
idempotent — runs already in the store (matched by `prerun.run_id` /
`prerun.window` tags) are skipped; `--force` re-logs them.

Three experiments are created:

| Experiment | One MLflow run per | Params | Metrics |
|---|---|---|---|
| `prerun-screen-runs` | recorded screen run | frozen criteria + universe | universe/passed/failed, pass rate, `fail__<reason>` tallies, data-quality counts, prefilter counts |
| `prerun-pass-cohorts` | screen date | frozen criteria | cohort size, mean/median/n of recorded price, P/S, net cash, growth, 6M/3M, max monthly, mcap |
| `prerun-criteria-effectiveness` | evaluation window | frozen criteria | basket vs first-day benchmark return, `fail_total__<rule>`, `near_miss_avg_change__<rule>` + n, coverage; basket curve as stepped metric |

Each run also carries `prerun.*` tags (run id/date, window, source) and a
JSON artifact (summary / cohort tickers+metrics / effectiveness samples).
Per-ticker observations stay in the PreRun DB; only their counts are copied.

Near-miss = failed exactly one fully-measured rule (existing
`app/observations.py` semantics); its average is the mean subsequent price
change of those tickers. It describes what happened after a rule excluded
a name — it is not evidence the frozen rule should move.

## View

Store defaults to `data/mlflow/` in the repo (SQLite `mlflow.db` +
`artifacts/`, gitignored). Override with `PRERUN_MLFLOW_DIR`, or point
`MLFLOW_TRACKING_URI` at another store entirely.

```bash
.venv/bin/mlflow ui --backend-store-uri sqlite:///data/mlflow/mlflow.db --port 5000
# then open http://127.0.0.1:5000
```

## Tests

```bash
.venv/bin/python -m unittest tests.test_mlflow_tracking
```

Payload/no-op tests pass with mlflow absent (the production configuration);
the round-trip test runs only when mlflow is installed and uses a temp store.
