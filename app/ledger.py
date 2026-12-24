"""Ledger logic: how a screen run's evaluations move tickers through the
ledger (SPEC §5). Shared by the seed import (app/seed.py) and the live
refresh (app/refresh.py) so history is computed one way, forever.

Core rules implemented here:
- A ticker enters the ledger the first time it PASSES, with an immutable
  flag snapshot and a `flagged` event.
- Pass after dropout -> `reentered` event, exit fields cleared.
- Fail with at least one REAL criterion failure -> dropout (`exited`
  event). The exit reason is the first real failure in the fixed priority
  order P/S -> net cash -> revenue growth -> 6M band -> 3M band ->
  monthly cap -> domicile/universe, rendered with value vs threshold.
- Fail with ONLY data-unavailable reasons ("P/S unavailable", "no price
  data", ...) is NOT a dropout: status does not change, current metrics
  are not overwritten, last_evaluated_date does not advance. A data gap
  must never read as "thesis changed" (SPEC §5 rule 5).
- Absent from a run's output entirely: also not a dropout. If a passing
  ticker stays unevaluated through the latest run, finalize_statuses()
  marks it `unevaluated` (stale) — visibly different from `dropped_out`.
- exit_reason / exit_date record the exit EVENT (what knocked it out when
  it left); later drift is visible in cur_* metrics and daily_evaluations.
"""

import json
import math
import re
from datetime import datetime, timezone

from sqlalchemy import func, select

from . import db
from .criteria import (
    CRITERIA_VERSION,
    MAX_ABS_MONTHLY,
    PS_MAX,
    RET_3M_MAX,
    RET_3M_MIN,
    RET_6M_MAX,
    RET_6M_MIN,
)

# ---------------------------------------------------------------- reasons --

_DATA_MARKERS = ("unavailable", "insufficient")


def is_data_reason(reason: str) -> bool:
    """True when a fail reason means 'could not evaluate', not 'failed'.

    Mirrors the bucketing in screen.py's summary: reasons containing
    'unavailable', starting a 'no ...' phrase ('no price data',
    'no Yahoo info'), or 'insufficient price history' are data failures.
    """
    r = reason.strip().lower()
    return (
        any(m in r for m in _DATA_MARKERS)
        or r.startswith("no ")
        or " no " in r
    )


def normalize_reasons(reasons):
    """Coerce a stored/produced fail_reasons value to a list of strings.

    Well-formed input (a list of strings) passes through unchanged. A
    bare string is one reason, not an iterable of characters -- iterating
    it turned "P/S unavailable" into single-character "real" failures and
    a data gap into a dropout. Anything else malformed (a number, a dict,
    non-string items in a legacy/hand-edited row) is dropped, so it reads
    as no recorded reason -- a data gap, never a thesis change.
    """
    if isinstance(reasons, str):
        reasons = [reasons] if reasons else []
    if not isinstance(reasons, (list, tuple)):
        return []
    return [r for r in reasons if isinstance(r, str)]


def classify(reasons):
    """Split raw fail reasons into (real_failures, data_failures)."""
    real, data = [], []
    for r in normalize_reasons(reasons):
        (data if is_data_reason(r) else real).append(r)
    return real, data


_PRIORITY = [
    ("ps", lambda r: r.startswith("P/S")),
    ("net_cash", lambda r: r.startswith("net debt")),
    ("rev_growth", lambda r: r.startswith("revenue growth")),
    ("ret_6m", lambda r: "6M return" in r),
    ("ret_3m", lambda r: "3M return" in r),
    ("monthly", lambda r: "monthly" in r),
    ("universe", lambda r: r.startswith("foreign")),
]


def primary_reason(real_reasons):
    """First real failure in the SPEC §5 priority order (or None)."""
    for _, match in _PRIORITY:
        for r in real_reasons:
            if match(r):
                return r
    return real_reasons[0] if real_reasons else None


_PCT = re.compile(r"([+-]?\d+(?:\.\d+)?)%")


def display_reason(raw: str) -> str:
    """Render a raw screener fail reason as a plain value-vs-threshold line.

    Thresholds come from app/criteria.py (the single source of truth), so
    the copy here can never drift from the screen's actual cutoffs.
    """
    if raw is None:
        return ""
    m = _PCT.search(raw)
    pct = m.group(0) if m else None
    if "6M return" in raw and pct:
        val = float(pct.rstrip("%"))
        if val > 0:
            return f"6M return {pct}: ran past the {RET_6M_MAX:+.0%} cap"
        return f"6M return {pct}: fell through the {RET_6M_MIN:+.0%} floor"
    if "3M return" in raw and pct:
        val = float(pct.rstrip("%"))
        if val > 0:
            return f"3M return {pct}: ran past the {RET_3M_MAX:+.0%} cap"
        return f"3M return {pct}: fell through the {RET_3M_MIN:+.0%} floor"
    if raw.startswith("P/S"):
        m2 = re.search(r"P/S\s+(\d+(?:\.\d+)?)x", raw)
        if m2:
            return f"P/S rose to {m2.group(1)}x (cap {PS_MAX:.1f}x)"
        return raw
    if raw.startswith("revenue growth") and pct:
        return f"Revenue growth turned negative ({pct})"
    if "monthly" in raw and pct:
        return f"Monthly move {pct}: over the {MAX_ABS_MONTHLY:.0%} cap"
    # net debt and anything else: the raw string already names values.
    return raw


# ---------------------------------------------------------------- helpers --

def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def finite_float(v):
    """Coerce numpy/None numerics to plain finite float-or-None.

    NaN and +/-inf become None (a data gap), never a stored metric:
    SQLite silently nulls NaN but Postgres stores it, templates would
    render "$nan"/"$inf", and an inf price reaches the paper-portfolio
    replay as a zero-share buy that crashes on avg_cost. This only
    sanitizes storage/display values; pass/fail is decided upstream
    by the frozen screen and is not touched here.
    """
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _metrics(res):
    return {
        "price": finite_float(res.get("price")),
        "ps_ttm": finite_float(res.get("ps_ttm")),
        "net_cash": finite_float(res.get("net_cash")),
        "rev_growth": finite_float(res.get("rev_growth")),
        "ret_6m": finite_float(res.get("ret_6m")),
        "ret_3m": finite_float(res.get("ret_3m")),
        "max_abs_monthly": finite_float(res.get("max_abs_monthly")),
        "mcap": finite_float(res.get("mcap")),
    }


def _add_event(conn, ticker, event_date, event_type, price, reason):
    next_id = conn.execute(
        select(func.coalesce(func.max(db.status_events.c.id), 0))
    ).scalar_one()
    conn.execute(
        db.status_events.insert().values(
            id=next_id + 1,
            ticker=ticker,
            event_date=event_date,
            event_type=event_type,
            price_at_event=price,
            reason=reason,
            criteria_version=CRITERIA_VERSION,
        )
    )


def get_entry(conn, ticker):
    row = conn.execute(
        select(db.ledger_entries).where(db.ledger_entries.c.ticker == ticker)
    ).mappings().first()
    return dict(row) if row else None


# -------------------------------------------------------------- main logic --

def apply_evaluation(conn, run_id, run_date, res):
    """Apply one ticker's evaluation from one run to the ledger.

    `res` is a screen.py-style result dict, or None when the ticker was
    absent from the run output entirely. Returns an outcome string.
    Callers own the transaction.
    """
    ticker = res["ticker"] if res else None
    if res is None:
        return "absent"  # no evaluation, no state change (data-gap rule)

    entry = get_entry(conn, ticker)
    mets = _metrics(res)
    reasons = normalize_reasons(res.get("fail_reasons"))
    passed = bool(res.get("pass"))
    real_reasons, _data_reasons = classify(reasons)

    # The evaluation itself is always recorded (auditable history).
    # ('pass' is a Python keyword, so it goes in via a dict.)
    eval_values = {
        "run_id": run_id,
        "ticker": ticker,
        "price": mets["price"],
        "ps_ttm": mets["ps_ttm"],
        "net_cash": mets["net_cash"],
        "rev_growth": mets["rev_growth"],
        "ret_6m": mets["ret_6m"],
        "ret_3m": mets["ret_3m"],
        "max_abs_monthly": mets["max_abs_monthly"],
        "mcap": mets["mcap"],
        "pass": 1 if passed else 0,
        "fail_reasons": json.dumps(reasons),
        "criteria_version": CRITERIA_VERSION,
    }
    conn.execute(db.daily_evaluations.insert().values(**eval_values))

    if entry is None:
        if not passed:
            return "not_ledger"  # never passed -> not tracked (yet)
        conn.execute(
            db.ledger_entries.insert().values(
                ticker=ticker,
                company_name=res.get("name"),
                first_flagged_date=run_date,
                first_flagged_price=mets["price"],
                flag_ps=mets["ps_ttm"],
                flag_net_cash=mets["net_cash"],
                flag_rev_growth=mets["rev_growth"],
                flag_ret_6m=mets["ret_6m"],
                flag_ret_3m=mets["ret_3m"],
                flag_max_monthly=mets["max_abs_monthly"],
                flag_mcap=mets["mcap"],
                flag_rev_method=res.get("rev_method"),
                flag_criteria_version=CRITERIA_VERSION,
                status="passing",
                status_note=None,
                last_pass_date=run_date,
                last_evaluated_date=run_date,
                exit_date=None,
                exit_reason=None,
                exit_reasons_raw=None,
                current_price=mets["price"],
                pct_since_flag=0.0 if mets["price"] else None,
                cur_ps=mets["ps_ttm"],
                cur_net_cash=mets["net_cash"],
                cur_rev_growth=mets["rev_growth"],
                cur_ret_6m=mets["ret_6m"],
                cur_ret_3m=mets["ret_3m"],
                cur_max_monthly=mets["max_abs_monthly"],
                updated_at=_now(),
            )
        )
        _add_event(conn, ticker, run_date, "flagged", mets["price"], None)
        return "flagged"

    updates = {"updated_at": _now()}

    # Price freshness: a known price always refreshes % since flag.
    if mets["price"] is not None and entry["first_flagged_price"]:
        updates["current_price"] = mets["price"]
        updates["pct_since_flag"] = (
            mets["price"] / entry["first_flagged_price"] - 1
        )

    if passed:
        updates.update(
            cur_ps=mets["ps_ttm"],
            cur_net_cash=mets["net_cash"],
            cur_rev_growth=mets["rev_growth"],
            cur_ret_6m=mets["ret_6m"],
            cur_ret_3m=mets["ret_3m"],
            cur_max_monthly=mets["max_abs_monthly"],
            last_pass_date=run_date,
            last_evaluated_date=run_date,
        )
        if entry["status"] == "dropped_out":
            updates.update(status="passing", status_note=None,
                           exit_date=None, exit_reason=None,
                           exit_reasons_raw=None)
            _add_event(conn, ticker, run_date, "reentered",
                       mets["price"], None)
            outcome = "reentered"
        elif entry["status"] == "unevaluated":
            updates.update(status="passing", status_note=None)
            outcome = "reevaluated_passing"
        else:
            outcome = "still_passing"
    elif real_reasons:
        # A genuine criterion failure — the only path that moves status out.
        updates.update(
            cur_ps=mets["ps_ttm"],
            cur_net_cash=mets["net_cash"],
            cur_rev_growth=mets["rev_growth"],
            cur_ret_6m=mets["ret_6m"],
            cur_ret_3m=mets["ret_3m"],
            cur_max_monthly=mets["max_abs_monthly"],
            last_evaluated_date=run_date,
        )
        if entry["status"] in ("passing", "unevaluated"):
            reason = display_reason(primary_reason(real_reasons))
            updates.update(
                status="dropped_out",
                status_note=None,
                exit_date=run_date,
                exit_reason=reason,
                exit_reasons_raw=json.dumps(reasons),
            )
            _add_event(conn, ticker, run_date, "exited",
                       mets["price"], reason)
            outcome = "exited"
        else:
            outcome = "still_out"
    else:
        # Data-only failure: NOT a dropout. Status, current metrics and
        # last_evaluated_date are all left untouched (SPEC §5 rule 5).
        outcome = "data_gap"

    conn.execute(
        db.ledger_entries.update()
        .where(db.ledger_entries.c.ticker == ticker)
        .values(**updates)
    )
    return outcome


def finalize_statuses(conn, latest_run_date, latest_run_id=None):
    """Mark passing tickers the latest run never evaluated as `unevaluated`.

    A ticker that was passing but is missing from the newest run's output
    is stale, not dropped out (SPEC §5/§8 — the WMK case). Returns the
    number of entries changed.
    """
    changed = 0
    rows = conn.execute(
        select(db.ledger_entries).where(
            db.ledger_entries.c.status == "passing",
            db.ledger_entries.c.last_evaluated_date < latest_run_date,
        )
    ).mappings().all()
    for row in rows:
        note = (
            f"Not evaluated in the latest run ({latest_run_date}). "
            "missing from run output. Data gap, not a criterion failure; "
            f"last passed {row['last_pass_date']}."
        )
        conn.execute(
            db.ledger_entries.update()
            .where(db.ledger_entries.c.ticker == row["ticker"])
            .values(status="unevaluated", status_note=note,
                    updated_at=_now())
        )
        changed += 1
    return changed
