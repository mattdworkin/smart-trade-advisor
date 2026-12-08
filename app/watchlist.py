"""Names to Review watchlist — monitoring only, never part of the screen.

The tickers live in config.NAMES_TO_REVIEW (the legal-pad list). On every
screen feed/refresh, rebuild_watchlist() replaces the watchlist_evaluations
table with that run's evaluation of each name, taken from the same
full-universe results the ledger uses. Names absent from the evaluated
universe (too big, funds, foreign-domiciled, illiquid) get in_universe=0
and null metrics — the view says "Outside universe" rather than showing
stale or invented numbers.

This module never touches the pass list, ledger, or paper portfolio, and
the frozen criteria are only read (via the screener's own pass/fail
reasons), never changed.
"""

import json

from sqlalchemy import delete, select

from . import config, db


def rebuild_watchlist(conn, run_date, by_ticker):
    """Replace watchlist rows from one run's results. Returns row count,
    or None if migration 0003 has not been applied yet."""
    try:
        conn.execute(delete(db.watchlist_evaluations))
    except Exception:  # noqa: BLE001 — pre-migration database
        return None
    n = 0
    for ticker in config.NAMES_TO_REVIEW:
        r = by_ticker.get(ticker)
        if r is None:
            values = dict(
                ticker=ticker, run_date=run_date, company_name=None,
                in_universe=0, price=None, mcap=None, ps_ttm=None,
                net_cash=None, rev_growth=None, ret_6m=None, ret_3m=None,
                max_abs_monthly=None, pass_=0, fail_reasons="[]",
            )
        else:
            values = dict(
                ticker=ticker, run_date=run_date,
                company_name=r.get("name"),
                in_universe=1, price=r.get("price"), mcap=r.get("mcap"),
                ps_ttm=r.get("ps_ttm"), net_cash=r.get("net_cash"),
                rev_growth=r.get("rev_growth"), ret_6m=r.get("ret_6m"),
                ret_3m=r.get("ret_3m"),
                max_abs_monthly=r.get("max_abs_monthly"),
                pass_=1 if r.get("pass") else 0,
                fail_reasons=json.dumps(r.get("fail_reasons") or []),
            )
        # "pass" is a Python keyword; the column name is still "pass".
        values["pass"] = values.pop("pass_")
        conn.execute(db.watchlist_evaluations.insert().values(**values))
        n += 1
    return n


def _status(row):
    if not row["in_universe"]:
        return "outside"
    if row["pass"]:
        return "passing"
    if len(row["reasons"]) == 1:
        return "near"
    return "failing"


def load_watchlist(conn):
    """Watchlist rows sorted passing, near misses, then fewest failures;
    outside-universe names last. None if the table does not exist yet."""
    try:
        rows = conn.execute(select(db.watchlist_evaluations)).mappings().all()
    except Exception:  # noqa: BLE001 — pre-migration database
        return None
    out = []
    for r in rows:
        d = dict(r)
        try:
            d["reasons"] = json.loads(d.get("fail_reasons") or "[]")
        except (ValueError, TypeError):
            d["reasons"] = []
        d["status"] = _status(d)
        out.append(d)
    order = {"passing": 0, "near": 1, "failing": 2, "outside": 3}
    out.sort(key=lambda d: (order[d["status"]], len(d["reasons"]),
                            d["ticker"]))
    return out
