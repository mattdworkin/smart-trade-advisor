"""Beaten-down pad experiment: do the legal-pad names make money under
their own rules?

PreRun's frozen screen looks for calm before the move. The pad names get
a deliberately different test, and QUALIFY on a screen day when ALL hold:
- in the evaluated universe that day
- P/S (TTM) under PS_MAX
- revenue growth positive
- beaten down: 6M return or 3M return at or below BEATEN_DOWN
- not crashed: 6M return at or above CRASH_FLOOR
There is NO net-cash requirement, on purpose: that contrast with PreRun
is the point of the experiment.

Outcomes follow the main portfolio's philosophy: "qualified", "failed"
(a rule was judged and failed), or "gap" (outside the universe, or a
metric needed to judge is missing). A gap is never a failure, even when
another rule clearly fails.

record_and_rebuild() stores each screen day's outcomes in
pad_qualifications and replays a separate paper portfolio from that
history, using the main portfolio's mechanics and parameters
(app/portfolio.py). History starts at the first recorded evaluation;
earlier days are never backfilled. Nothing here touches the pass list,
ledger, or main paper portfolio.
"""

import json
import math
from collections import namedtuple

from sqlalchemy import delete, inspect, select

from . import config, db, portfolio
from .ledger import finite_float

# The experiment's own thresholds, deliberately not shared with the
# frozen criteria in app/criteria.py: the two must be able to differ.
PS_MAX = 2.0
BEATEN_DOWN = -0.10
CRASH_FLOOR = -0.60

# (key, name used in why-not text) for every metric needed to judge.
_REQUIRED = [
    ("ps_ttm", "P/S"),
    ("rev_growth", "revenue growth"),
    ("ret_6m", "6M return"),
    ("ret_3m", "3M return"),
]

Qualification = namedtuple("Qualification", "outcome qualified why_not")


def _missing(v):
    return v is None or not math.isfinite(v)


def qualify(row):
    """Judge one result row (or None when outside the universe).

    Pure: no database access. Returns a Qualification whose outcome is
    'qualified', 'failed', or 'gap', with human-readable why_not reasons.
    """
    if row is None:
        return Qualification("gap", False,
                             ["outside the evaluated universe"])
    missing = [name for key, name in _REQUIRED if _missing(row.get(key))]
    if missing:
        return Qualification(
            "gap", False, [f"data gap: {', '.join(missing)} unavailable"])

    ps, growth = row["ps_ttm"], row["rev_growth"]
    r6, r3 = row["ret_6m"], row["ret_3m"]
    why_not = []
    if not ps < PS_MAX:
        why_not.append(f"P/S {ps:.2f}x not under {PS_MAX:g}x")
    if not growth > 0:
        why_not.append(f"revenue growth {growth:+.1%} not positive")
    if not (r6 <= BEATEN_DOWN or r3 <= BEATEN_DOWN):
        why_not.append(f"not beaten down (6M {r6:+.1%}, 3M {r3:+.1%})")
    if not r6 >= CRASH_FLOOR:
        why_not.append(f"crashed: 6M {r6:+.1%} below {CRASH_FLOOR:.0%} floor")
    if why_not:
        return Qualification("failed", False, why_not)
    return Qualification("qualified", True, [])


# How recorded outcomes read to the shared portfolio replay.
_REPLAY_OUTCOME = {"qualified": "pass", "failed": "fail", "gap": "gap"}

PAD_BOOK = portfolio.Book(
    trades=db.pad_paper_trades,
    positions=db.pad_paper_positions,
    snapshots=db.pad_paper_snapshots,
    entry_reason="qualified",
    exit_reason="disqualified",
    outcome_of=lambda ev: _REPLAY_OUTCOME[ev["outcome"]],
)


def tables_exist(conn):
    return (inspect(conn).has_table(db.pad_qualifications.name)
            and portfolio.tables_exist(conn, PAD_BOOK))


def _history_by_date(conn):
    out = {}
    for r in conn.execute(select(db.pad_qualifications)).mappings():
        out.setdefault(r["run_date"], {})[r["ticker"]] = dict(r)
    return out


def record_and_rebuild(conn, run_date, by_ticker):
    """Record one screen day's qualifications, then replay the experiment.

    Re-feeding a run_date replaces that date's rows, so it can never
    duplicate history or double-trade. Returns the replay summary, or
    None if migration 0004 has not been applied yet. Caller owns the
    transaction.
    """
    # Checked up front rather than caught: on Postgres a failed statement
    # would abort the whole feed transaction.
    if not tables_exist(conn):
        return None
    conn.execute(
        delete(db.pad_qualifications)
        .where(db.pad_qualifications.c.run_date == run_date)
    )
    for ticker in config.NAMES_TO_REVIEW:
        row = by_ticker.get(ticker)
        q = qualify(row)
        conn.execute(db.pad_qualifications.insert().values(
            run_date=run_date,
            ticker=ticker,
            company_name=row.get("name") if row else None,
            qualified=1 if q.qualified else 0,
            outcome=q.outcome,
            price=finite_float(row.get("price")) if row else None,
            why_not=json.dumps(q.why_not),
        ))
    return portfolio.replay(conn, PAD_BOOK, _history_by_date(conn))


def load_experiment(conn):
    """Experiment portfolio for display, in portfolio.load_portfolio's
    shape, or None if not installed/empty.

    Current prices come from the latest watchlist rows; a position whose
    price is missing there is carried at cost basis.
    """
    if not tables_exist(conn):
        return None
    history = _history_by_date(conn)
    # A name on a gap day has no company name; use its last recorded one.
    entries = {}
    for run_date in sorted(history):
        for ticker, h in history[run_date].items():
            e = entries.setdefault(ticker, {"company_name": None})
            e["company_name"] = h["company_name"] or e["company_name"]
            e["status"] = h["outcome"]
    for r in conn.execute(select(db.watchlist_evaluations)).mappings():
        entries.setdefault(r["ticker"], {})["current_price"] = r["price"]
    return portfolio.load_book(
        conn, PAD_BOOK, entries,
        lambda _conn, tickers: portfolio.fail_streaks(
            PAD_BOOK, history, tickers),
    )
