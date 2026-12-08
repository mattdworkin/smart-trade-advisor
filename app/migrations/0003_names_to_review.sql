-- 0003_names_to_review.sql — "Names to Review" watchlist evaluations.
-- One row per watchlist ticker, replaced wholesale on every screen feed
-- from that run's full-universe results (app/watchlist.py). Names absent
-- from the evaluated universe keep a row with in_universe = 0 and null
-- metrics, so the view shows "Outside universe" instead of stale or
-- invented numbers. This table is monitoring only: it never feeds the
-- pass list, ledger, or paper portfolio. Same portability rules as
-- 0001: TEXT / REAL / INTEGER only, ISO dates as TEXT.

CREATE TABLE watchlist_evaluations (
    ticker TEXT PRIMARY KEY,
    run_date TEXT NOT NULL,
    company_name TEXT,
    in_universe INTEGER NOT NULL,
    price REAL,
    mcap REAL,
    ps_ttm REAL,
    net_cash REAL,
    rev_growth REAL,
    ret_6m REAL,
    ret_3m REAL,
    max_abs_monthly REAL,
    pass INTEGER NOT NULL,
    fail_reasons TEXT
);
