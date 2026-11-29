-- 0001_initial.sql — PreRun ledger schema (SPEC §5).
-- Portable SQL only: TEXT / REAL / INTEGER, no vendor types, no
-- AUTOINCREMENT/SERIAL (ids are app-assigned), JSON stored as TEXT,
-- dates stored as ISO-8601 TEXT. Runs unchanged on SQLite and Postgres.

CREATE TABLE schema_migrations (
    version TEXT PRIMARY KEY,
    applied_at TEXT NOT NULL
);

CREATE TABLE ledger_entries (
    ticker TEXT PRIMARY KEY,
    company_name TEXT,
    first_flagged_date TEXT NOT NULL,
    first_flagged_price REAL,
    flag_ps REAL,
    flag_net_cash REAL,
    flag_rev_growth REAL,
    flag_ret_6m REAL,
    flag_ret_3m REAL,
    flag_max_monthly REAL,
    flag_mcap REAL,
    flag_rev_method TEXT,
    flag_criteria_version TEXT NOT NULL,
    status TEXT NOT NULL,
    status_note TEXT,
    last_pass_date TEXT,
    last_evaluated_date TEXT,
    exit_date TEXT,
    exit_reason TEXT,
    exit_reasons_raw TEXT,
    current_price REAL,
    pct_since_flag REAL,
    cur_ps REAL,
    cur_net_cash REAL,
    cur_rev_growth REAL,
    cur_ret_6m REAL,
    cur_ret_3m REAL,
    cur_max_monthly REAL,
    updated_at TEXT
);

CREATE TABLE screen_runs (
    run_id TEXT PRIMARY KEY,
    run_date TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    status TEXT NOT NULL,
    criteria_version TEXT NOT NULL,
    universe_count INTEGER,
    passed_count INTEGER,
    summary_json TEXT,
    error TEXT
);

CREATE TABLE daily_evaluations (
    run_id TEXT NOT NULL,
    ticker TEXT NOT NULL,
    price REAL,
    ps_ttm REAL,
    net_cash REAL,
    rev_growth REAL,
    ret_6m REAL,
    ret_3m REAL,
    max_abs_monthly REAL,
    mcap REAL,
    pass INTEGER NOT NULL,
    fail_reasons TEXT,
    criteria_version TEXT NOT NULL,
    PRIMARY KEY (run_id, ticker)
);

CREATE TABLE status_events (
    id INTEGER PRIMARY KEY,
    ticker TEXT NOT NULL,
    event_date TEXT NOT NULL,
    event_type TEXT NOT NULL,
    price_at_event REAL,
    reason TEXT,
    criteria_version TEXT NOT NULL
);

CREATE INDEX idx_status_events_ticker ON status_events (ticker, event_date);
CREATE INDEX idx_daily_eval_ticker ON daily_evaluations (ticker, run_id);
