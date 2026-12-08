-- 0004_pad_experiment.sql — the beaten-down pad experiment: the pad names'
-- own qualification history plus a separate simulated paper portfolio.
-- pad_qualifications holds one row per pad ticker per screen day, and is
-- the only source the experiment replays from. Unlike
-- watchlist_evaluations it accumulates: history starts at the first
-- recorded evaluation and is never backfilled, and re-feeding a day
-- replaces that day's rows. A ledger reseed does not touch it.
-- The pad_paper_* tables mirror 0002's paper_* tables and are wiped and
-- rebuilt from pad_qualifications on every feed (app/pad.py). None of
-- these tables affect the pass list, ledger, or main paper portfolio.
-- Same portability rules as 0001: TEXT / REAL / INTEGER only, ISO dates
-- as TEXT.

CREATE TABLE pad_qualifications (
    run_date TEXT NOT NULL,
    ticker TEXT NOT NULL,
    company_name TEXT,
    qualified INTEGER NOT NULL,
    outcome TEXT NOT NULL,
    price REAL,
    why_not TEXT,
    PRIMARY KEY (run_date, ticker)
);

CREATE TABLE pad_paper_trades (
    id INTEGER PRIMARY KEY,
    trade_date TEXT NOT NULL,
    ticker TEXT NOT NULL,
    action TEXT NOT NULL,
    reason TEXT NOT NULL,
    price REAL,
    shares REAL NOT NULL,
    amount REAL NOT NULL,
    realized_pnl REAL,
    cash_after REAL NOT NULL,
    note TEXT
);

CREATE TABLE pad_paper_positions (
    ticker TEXT PRIMARY KEY,
    shares REAL NOT NULL,
    cost_basis REAL NOT NULL,
    avg_cost REAL NOT NULL,
    first_bought_date TEXT NOT NULL,
    last_dca_week TEXT
);

CREATE TABLE pad_paper_snapshots (
    snapshot_date TEXT PRIMARY KEY,
    cash REAL NOT NULL,
    positions_value REAL NOT NULL,
    total_value REAL NOT NULL,
    realized_pnl REAL NOT NULL
);

CREATE INDEX idx_pad_paper_trades_date ON pad_paper_trades (trade_date, id);
