-- 0002_paper_portfolio.sql — simulated paper portfolio (buy on entry to
-- the pass list, weekly DCA while passing, sell on confirmed exit).
-- Same portability rules as 0001: TEXT / REAL / INTEGER only, app-assigned
-- ids, ISO dates as TEXT. The portfolio is a deterministic replay of the
-- ledger history (app/portfolio.py rebuilds these tables from
-- screen_runs + daily_evaluations + status_events), so it backfills from
-- the first screen day and re-feeding a day never double-trades.

CREATE TABLE paper_trades (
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

CREATE TABLE paper_positions (
    ticker TEXT PRIMARY KEY,
    shares REAL NOT NULL,
    cost_basis REAL NOT NULL,
    avg_cost REAL NOT NULL,
    first_bought_date TEXT NOT NULL,
    last_dca_week TEXT
);

CREATE TABLE paper_snapshots (
    snapshot_date TEXT PRIMARY KEY,
    cash REAL NOT NULL,
    positions_value REAL NOT NULL,
    total_value REAL NOT NULL,
    realized_pnl REAL NOT NULL
);

CREATE INDEX idx_paper_trades_date ON paper_trades (trade_date, id);
