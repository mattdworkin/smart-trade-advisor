# PreRun (working name)

A metrics-only stock screener with a memory. Every weekday it runs one
frozen screen — cheap on sales, net cash on the balance sheet, revenue
still growing, and a calm chart (not crashing, not mooning) — over the
broad US small/mid-cap universe. Whatever passes goes on the **pass
list**. Whatever has *ever* passed goes into a permanent **history
ledger**: the price and metrics on the day it was first flagged, where
it is now, whether it still qualifies, and — if it left — exactly which
criterion knocked it out.

No news. No hype. No name recognition. Metrics only.

## The screen (criteria v1 — frozen)

A stock passes only if **all** of these hold:

- **P/S (TTM) < 2.0x** — market cap over trailing-twelve-month revenue
  (SEC EDGAR filings; Yahoo as a flagged fallback)
- **Net cash** — cash & equivalents greater than total debt
- **Revenue growth > 0** — TTM vs prior TTM
- **6-month return between −10% and +30%** — not crashing, not already run
- **3-month return between −5% and +20%**
- **No single month moved more than 15%** in the last ~6 months

Universe: US-listed (NASDAQ/NYSE/AMEX) and US-domiciled, market cap
$300M–$10B, 3-month average daily volume ≥ 100K shares. S&P 500 names
are deliberately excluded — the point is finding names early, before
they run.

The criteria live in exactly one place (`app/criteria.py`) and are
versioned: every ledger record carries the `criteria_version` that
produced it, so historical exit reasons stay interpretable forever.

## The ledger rules

- A stock enters the ledger the first time it passes, with an immutable
  flag snapshot (date, price, all metrics) and a `flagged` event.
- Later runs append a daily evaluation per tracked stock, plus
  `re-entered` / `dropped out` events on real status changes.
- An exit reason names the **first failing criterion** in a fixed
  priority order (P/S → net cash → revenue growth → 6M band → 3M band →
  monthly cap), with the actual value vs the threshold.
- **A data gap never counts as a dropout.** If a run can't evaluate a
  stock (missing filings, missing prices), its status doesn't change;
  if it stays unevaluated through the latest run it's marked
  *unevaluated* — visibly different from *dropped out*.

## Paper portfolio (simulation)

Below the pass list, the home page shows a simulated portfolio that
mechanically follows the list: $100,000 starting cash (first screen
day), buy $5,000 when a stock enters the pass list, add $1,000 once a
week while it keeps passing, sell the whole position only after it
fails on 2 consecutive evaluated screen days (whipsaw smoothing: one
failure is a pending exit, cancelled if it passes again; data gaps
neither count toward the streak nor reset it, and never force a sale).
Trades use recorded screen-day prices; fractional shares, no
commissions. Parameters live in `app/config.py`
(`PAPER_STARTING_CASH` / `PAPER_INITIAL_BUY` / `PAPER_WEEKLY_DCA` /
`PAPER_EXIT_CONFIRM_DAYS`).
The portfolio is a deterministic replay of ledger history
(`app/portfolio.py`), rebuilt on every seed/feed and refresh, so it is
backfilled from Nov 17, 2026 and re-feeding a day never double-trades.
Simulated money only — not a recommendation.

## Beaten-down pad experiment (simulation)

`/names-to-review` tests the legal-pad names under their own rules
(`app/pad.py`): in the evaluated universe, P/S < 2x, revenue growing,
down at least 10% over 6 or 3 months, and down no more than 60% over 6
months. There is deliberately no net-cash requirement. Qualifiers drive
a second paper portfolio with the same mechanics and parameters as the
one above, replayed from daily history that starts at the first recorded
evaluation. It never affects the pass list, ledger, or main portfolio.

Tests: `python -m unittest discover -s tests`

## Running locally

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

.venv/bin/python -m app.initdb        # migrations + seed Nov 17–27, 2026 history
.venv/bin/uvicorn app.main:app --port 8000
# → http://localhost:8000          Today's Pass List
# → http://localhost:8000/ledger   History Ledger
# → http://localhost:8000/stock/LYFT
```

Pages serve from a local SQLite file (`prerun.db`) by default; set
`DATABASE_URL` for Postgres (Neon in production). The schema is created
by versioned SQL migrations in `app/migrations/` and is
Postgres-portable.

## Refreshing

```bash
.venv/bin/python -m app.refresh              # full screen (~25 min) + ledger update
.venv/bin/python -m app.refresh --price-only # prices only; never changes a status
.venv/bin/python -m app.refresh --dry-run    # wiring check, no network, no writes
```

The web process makes **zero external calls at startup** and serves an
empty state if the database is unreachable. All fetching happens in the
refresh job, and a failed run changes no stock's status. (The previous
incarnation of this project died repeatedly on Render with exit status
3 because it made unguarded live calls during boot; this architecture
is the fix.)

## Layout

```
app/
  config.py     product name (the ONLY place it's defined), DB URL
  criteria.py   the frozen criteria constants, version "v1"
  screener.py   the screening pipeline (vendored from the daily screen)
  ledger.py     status transitions, exit reasons, data-gap rules
  seed.py       one-time import of the Nov 17–27, 2026 run history
  refresh.py    the refresh job (full screen / price-only)
  db.py         lazy engine + versioned migration runner
  migrations/   numbered SQL migrations
  main.py       FastAPI app: /, /ledger, /stock/{ticker}, /health
  templates/    server-rendered pages
  static/       stylesheet + table sorting
render.yaml     Render blueprint for the production deploy
```

Renaming the product is a one-line change: `PRODUCT_NAME` in
`app/config.py` (or the `PRODUCT_NAME` env var).
