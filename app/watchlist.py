"""Names to Review watchlist — the legal pad, never part of the screen.

The tickers live in config.NAMES_TO_REVIEW (the legal-pad list). On every
screen feed/refresh, rebuild_watchlist() replaces the watchlist_evaluations
table with that run's evaluation of each name, taken from the same
full-universe results the ledger uses. Names absent from the evaluated
universe (too big, funds, foreign-domiciled, illiquid) get in_universe=0
and null metrics — the view says "Outside universe" rather than showing
stale or invented numbers.

Each name is shown against two sets of rules: the frozen criteria (read
via the screener's own pass/fail reasons, never changed) and the
beaten-down pad rules, which drive a separate paper-portfolio experiment
(app/pad.py). Neither ever touches the pass list, ledger, or main paper
portfolio.
"""

import json

from sqlalchemy import delete, select

from . import config, db, pad
from .ledger import finite_float, normalize_reasons


def rebuild_watchlist(conn, run_date, by_ticker):
    """Replace watchlist rows from one run's results, record that day's
    pad qualifications, and replay the pad experiment. Returns row count,
    or None if migration 0003 has not been applied yet (the experiment is
    skipped quietly if 0004 has not)."""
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
                in_universe=1,
                # Same finite-or-None sanitizing the ledger applies, so
                # a NaN/inf metric reads as a data gap here too instead
                # of being stored raw.
                price=finite_float(r.get("price")),
                mcap=finite_float(r.get("mcap")),
                ps_ttm=finite_float(r.get("ps_ttm")),
                net_cash=finite_float(r.get("net_cash")),
                rev_growth=finite_float(r.get("rev_growth")),
                ret_6m=finite_float(r.get("ret_6m")),
                ret_3m=finite_float(r.get("ret_3m")),
                max_abs_monthly=finite_float(r.get("max_abs_monthly")),
                pass_=1 if r.get("pass") else 0,
                fail_reasons=json.dumps(
                    normalize_reasons(r.get("fail_reasons"))),
            )
        # "pass" is a Python keyword; the column name is still "pass".
        values["pass"] = values.pop("pass_")
        conn.execute(db.watchlist_evaluations.insert().values(**values))
        n += 1
    pad.record_and_rebuild(conn, run_date, by_ticker)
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
    """Watchlist rows: pad qualifiers first, then passing, near misses,
    and fewest failures; outside-universe names last. Qualification is
    judged from the stored metrics, so it needs no recorded history.
    None if the table does not exist yet."""
    try:
        rows = conn.execute(select(db.watchlist_evaluations)).mappings().all()
    except Exception:  # noqa: BLE001 — pre-migration database
        return None
    out = []
    for r in rows:
        d = dict(r)
        try:
            # A legacy row holding a bare string/number instead of a JSON
            # list must not be read character-by-character (or crash
            # len() in _status); normalize to a list of strings.
            d["reasons"] = normalize_reasons(
                json.loads(d.get("fail_reasons") or "[]"))
        except (ValueError, TypeError):
            d["reasons"] = []
        d["status"] = _status(d)
        q = pad.qualify(d if d["in_universe"] else None)
        d["qualified"] = q.qualified
        d["outcome"] = q.outcome
        d["why_not"] = q.why_not
        out.append(d)
    order = {"passing": 0, "near": 1, "failing": 2, "outside": 3}
    out.sort(key=lambda d: (not d["qualified"], order[d["status"]],
                            len(d["reasons"]), d["ticker"]))
    return out
