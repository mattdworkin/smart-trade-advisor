"""Paper portfolio simulation over the pass list.

Strategy (parameters in app/config.py, env-overridable):
- Start with PAPER_STARTING_CASH of simulated cash on the first screen day.
- A stock on the pass list that isn't held is bought for
  PAPER_INITIAL_BUY at that screen day's recorded price ("entered list").
- While it keeps passing, PAPER_WEEKLY_DCA is added once per ISO week,
  on the first screen day that week it is passing ("weekly DCA"). The
  entry week itself gets no add (the initial buy is that week's buy).
- Exit is smoothed (hysteresis): a held position is sold only after
  PAPER_EXIT_CONFIRM_DAYS consecutive evaluated screen days with a
  real criterion failure (default 2). The first failing day is a
  pending exit — held, no DCA add, no sale. Passing again before the
  streak completes cancels the pending exit. Unevaluated / data-gap
  days (absent from the run, or failing only on data-unavailable
  reasons) neither count toward the streak nor reset it, so a data
  gap still never forces a sale. The sale happens at the recorded
  price on the day the exit confirms; if that price is missing, the
  last known screen-day price is used and the trade note says so.
- Cash never goes negative: a buy/add larger than available cash is
  scaled down to the cash on hand; with no cash (or no price) the order
  is skipped and the skip is recorded in the trade log.
- Fractional shares; no commissions, slippage, or dividends. This is a
  simulation over recorded screen-day prices only — no live quotes, no
  news, no name recognition, same as the screen itself.

The portfolio is a deterministic replay of ledger history
(screen_runs + daily_evaluations). rebuild_portfolio()
wipes and replays the paper_* tables from the first screen day, which
is what makes it backfilled, idempotent (re-feeding a day cannot
double-trade), and automatically current: the seed import
(app/seed.py, run by feed_local.py after every daily screen) and the
live refresh (app/refresh.py) both call it after updating the ledger.
"""

import json
from datetime import date

from sqlalchemy import delete, inspect, select

from . import config, db
from .ledger import classify

REASON_LABELS = {
    "entered_list": "Entered list",
    "weekly_dca": "Weekly DCA",
    "exited_list": "Exited list",
}


def _iso_week(iso_date):
    y, w, _ = date.fromisoformat(iso_date[:10]).isocalendar()
    return f"{y}-W{w:02d}"


def _exit_confirm_days():
    return max(1, int(config.PAPER_EXIT_CONFIRM_DAYS))


def _eval_outcome(ev):
    """Classify one daily_evaluations row: 'pass', 'fail', or 'gap'.

    'fail' means a real criterion failure. Failing only on
    data-unavailable reasons (or with no reasons recorded) is a data
    gap, same as the ledger's dropout rule (app/ledger.py).
    """
    if ev["pass"]:
        return "pass"
    try:
        reasons = json.loads(ev["fail_reasons"] or "[]")
    except (TypeError, ValueError):
        reasons = []
    real, _data = classify(reasons)
    return "fail" if real else "gap"


def _reason_label(reason):
    if reason == "exited_list" and _exit_confirm_days() > 1:
        return (f"Exited list ({_exit_confirm_days()} consecutive "
                f"failures)")
    return REASON_LABELS.get(reason, reason)


def tables_exist(conn):
    insp = inspect(conn)
    return all(
        insp.has_table(t)
        for t in ("paper_trades", "paper_positions", "paper_snapshots")
    )


def rebuild_portfolio(conn):
    """Replay the strategy over all recorded screen days.

    Returns a summary dict, or None if migration 0002 has not run yet
    (callers treat that as "feature not installed", never an error).
    Caller owns the transaction.
    """
    if not tables_exist(conn):
        return None

    # One run per date: if a day was screened twice, the later run wins.
    runs_by_date = {}
    for r in conn.execute(
        select(db.screen_runs)
        .where(db.screen_runs.c.status.in_(("success", "partial")))
        .order_by(db.screen_runs.c.run_date,
                  db.screen_runs.c.started_at,
                  db.screen_runs.c.run_id)
    ).mappings():
        runs_by_date[r["run_date"]] = r["run_id"]
    run_dates = sorted(runs_by_date)

    evals_by_run = {}
    for r in conn.execute(select(db.daily_evaluations)).mappings():
        evals_by_run.setdefault(r["run_id"], {})[r["ticker"]] = dict(r)

    for table in (db.paper_trades, db.paper_positions, db.paper_snapshots):
        conn.execute(delete(table))

    cash = float(config.PAPER_STARTING_CASH)
    realized = 0.0
    positions = {}   # ticker -> {shares, cost_basis, first_bought_date,
                     #            last_dca_week, fail_streak}
    confirm_days = _exit_confirm_days()
    last_price = {}  # ticker -> last recorded screen-day price
    trades = []
    snapshots = []

    def record(trade_date, ticker, action, reason, price, shares, amount,
               realized_pnl=None, note=None):
        trades.append({
            "id": len(trades) + 1,
            "trade_date": trade_date,
            "ticker": ticker,
            "action": action,
            "reason": reason,
            "price": price,
            "shares": shares,
            "amount": amount,
            "realized_pnl": realized_pnl,
            "cash_after": cash,
            "note": note,
        })

    def buy(trade_date, ticker, target, action, reason, price):
        nonlocal cash
        if price is None or price <= 0:
            record(trade_date, ticker, action, reason, None, 0.0, 0.0,
                   note="skipped: no recorded price that day")
            return False
        amount = min(target, cash)
        if amount <= 0.01:
            record(trade_date, ticker, action, reason, price, 0.0, 0.0,
                   note="skipped: no cash available")
            return False
        note = None
        if amount < target:
            note = (f"scaled to available cash "
                    f"(target ${target:,.0f})")
        shares = amount / price
        cash -= amount
        pos = positions.get(ticker)
        if pos is None:
            positions[ticker] = {
                "shares": shares,
                "cost_basis": amount,
                "first_bought_date": trade_date,
                "last_dca_week": _iso_week(trade_date),
                "fail_streak": 0,
            }
        else:
            pos["shares"] += shares
            pos["cost_basis"] += amount
            pos["last_dca_week"] = _iso_week(trade_date)
        record(trade_date, ticker, action, reason, price, shares, amount,
               note=note)
        return True

    for run_date in run_dates:
        evals = evals_by_run.get(runs_by_date[run_date], {})
        for ticker, ev in evals.items():
            if ev["price"] is not None:
                last_price[ticker] = ev["price"]
        passing = {t for t, ev in evals.items() if ev["pass"]}
        held_at_open = set(positions)

        # 1) Update failure streaks for held positions. A pass resets
        #    the streak (cancelling any pending exit); a real failure
        #    extends it; a data gap (absent, or data-only reasons)
        #    leaves it untouched.
        for ticker, pos in positions.items():
            ev = evals.get(ticker)
            if ev is None:
                continue
            outcome = _eval_outcome(ev)
            if outcome == "pass":
                pos["fail_streak"] = 0
            elif outcome == "fail":
                pos["fail_streak"] += 1

        # 2) Sells first, so exit proceeds can fund same-day entries.
        #    Only a completed streak (confirm_days consecutive real
        #    failures) sells; a shorter streak is a pending exit.
        for ticker in sorted(positions):
            pos = positions[ticker]
            if pos["fail_streak"] < confirm_days:
                continue
            price = (evals.get(ticker) or {}).get("price")
            note = None
            if price is None or price <= 0:
                price = last_price.get(ticker)
                note = "exit-day price unavailable; sold at last known price"
            if price is None or price <= 0:
                record(run_date, ticker, "sell", "exited_list", None,
                       0.0, 0.0,
                       note="exit confirmed but no price on record; "
                            "position held")
                continue
            amount = pos["shares"] * price
            pnl = amount - pos["cost_basis"]
            cash += amount
            realized += pnl
            record(run_date, ticker, "sell", "exited_list", price,
                   pos["shares"], amount, realized_pnl=pnl, note=note)
            del positions[ticker]

        # 3) Entries: passing today and not held (covers first flags,
        #    re-entries, and retries after a skipped buy).
        for ticker in sorted(passing - set(positions)):
            price = (evals.get(ticker) or {}).get("price")
            if price is None:
                price = last_price.get(ticker)
            buy(run_date, ticker, float(config.PAPER_INITIAL_BUY),
                "buy", "entered_list", price)

        # 4) Weekly DCA adds for positions held since before today that
        #    are still passing and haven't had this week's add. A
        #    pending-exit position isn't passing, so it gets no add;
        #    if it passes again, adds resume from that week (no
        #    retroactive catch-up for a missed week).
        week = _iso_week(run_date)
        for ticker in sorted(passing & held_at_open & set(positions)):
            if positions[ticker]["last_dca_week"] == week:
                continue
            price = (evals.get(ticker) or {}).get("price")
            if price is None:
                price = last_price.get(ticker)
            buy(run_date, ticker, float(config.PAPER_WEEKLY_DCA),
                "add", "weekly_dca", price)

        positions_value = sum(
            pos["shares"] * last_price.get(ticker, 0.0)
            for ticker, pos in positions.items()
        )
        snapshots.append({
            "snapshot_date": run_date,
            "cash": cash,
            "positions_value": positions_value,
            "total_value": cash + positions_value,
            "realized_pnl": realized,
        })

    for t in trades:
        conn.execute(db.paper_trades.insert().values(**t))
    for ticker in sorted(positions):
        pos = positions[ticker]
        conn.execute(db.paper_positions.insert().values(
            ticker=ticker,
            shares=pos["shares"],
            cost_basis=pos["cost_basis"],
            avg_cost=pos["cost_basis"] / pos["shares"],
            first_bought_date=pos["first_bought_date"],
            last_dca_week=pos["last_dca_week"],
        ))
    for s in snapshots:
        conn.execute(db.paper_snapshots.insert().values(**s))

    return {
        "inception_date": run_dates[0] if run_dates else None,
        "as_of": run_dates[-1] if run_dates else None,
        "cash": cash,
        "positions": len(positions),
        "trades": len(trades),
        "total_value": snapshots[-1]["total_value"] if snapshots else cash,
        "realized_pnl": realized,
    }


def _current_fail_streaks(conn, tickers):
    """Failure streak per ticker as of the latest screen day.

    Derived from daily_evaluations with the same rules as the replay
    (pass resets, real failure extends, data gap leaves untouched), so
    the display can mark pending-exit positions without a schema
    change. Entry only happens on a pass day, which resets the streak,
    so this matches the replay's per-position streak for held names.
    """
    streaks = {t: 0 for t in tickers}
    if not streaks:
        return streaks
    runs_by_date = {}
    for r in conn.execute(
        select(db.screen_runs)
        .where(db.screen_runs.c.status.in_(("success", "partial")))
        .order_by(db.screen_runs.c.run_date,
                  db.screen_runs.c.started_at,
                  db.screen_runs.c.run_id)
    ).mappings():
        runs_by_date[r["run_date"]] = r["run_id"]
    evals_by_run = {}
    for r in conn.execute(
        select(db.daily_evaluations)
        .where(db.daily_evaluations.c.ticker.in_(sorted(streaks)))
    ).mappings():
        evals_by_run.setdefault(r["run_id"], {})[r["ticker"]] = dict(r)
    for run_date in sorted(runs_by_date):
        evals = evals_by_run.get(runs_by_date[run_date], {})
        for ticker in streaks:
            ev = evals.get(ticker)
            if ev is None:
                continue
            outcome = _eval_outcome(ev)
            if outcome == "pass":
                streaks[ticker] = 0
            elif outcome == "fail":
                streaks[ticker] += 1
    return streaks


def load_portfolio(conn):
    """Current portfolio for display, or None if not installed/empty.

    Current prices come from the ledger (latest screen-day price, or the
    after-close price-only refresh when that has run); cash and history
    come from the replay tables.
    """
    if not tables_exist(conn):
        return None
    snapshots = [dict(r) for r in conn.execute(
        select(db.paper_snapshots)
        .order_by(db.paper_snapshots.c.snapshot_date)
    ).mappings()]
    if not snapshots:
        return None
    ledger = {
        r["ticker"]: dict(r)
        for r in conn.execute(select(db.ledger_entries)).mappings()
    }
    positions = []
    for r in conn.execute(
        select(db.paper_positions).order_by(db.paper_positions.c.ticker)
    ).mappings():
        p = dict(r)
        entry = ledger.get(p["ticker"]) or {}
        price = entry.get("current_price")
        p["company_name"] = entry.get("company_name")
        p["status"] = entry.get("status")
        p["current_price"] = price
        p["market_value"] = (
            p["shares"] * price if price is not None else p["cost_basis"]
        )
        p["unrealized_pnl"] = p["market_value"] - p["cost_basis"]
        p["unrealized_pct"] = (
            p["unrealized_pnl"] / p["cost_basis"] if p["cost_basis"] else None
        )
        positions.append(p)
    streaks = _current_fail_streaks(conn, [p["ticker"] for p in positions])
    for p in positions:
        p["fail_streak"] = streaks.get(p["ticker"], 0)
        p["pending_exit"] = 0 < p["fail_streak"] < _exit_confirm_days()
    trades = [dict(r) for r in conn.execute(
        select(db.paper_trades)
        .order_by(db.paper_trades.c.trade_date.desc(),
                  db.paper_trades.c.id.desc())
    ).mappings()]
    for t in trades:
        t["reason_label"] = _reason_label(t["reason"])
    cash = snapshots[-1]["cash"]
    positions_value = sum(p["market_value"] for p in positions)
    total = cash + positions_value
    start = float(config.PAPER_STARTING_CASH)
    return {
        "inception_date": snapshots[0]["snapshot_date"],
        "as_of": snapshots[-1]["snapshot_date"],
        "starting_cash": start,
        "cash": cash,
        "positions": positions,
        "positions_value": positions_value,
        "total_value": total,
        "total_return": (total / start - 1) if start else None,
        "realized_pnl": snapshots[-1]["realized_pnl"],
        "unrealized_pnl": sum(p["unrealized_pnl"] for p in positions),
        "trades": trades,
        "snapshots": snapshots,
        "params": {
            "initial_buy": float(config.PAPER_INITIAL_BUY),
            "weekly_dca": float(config.PAPER_WEEKLY_DCA),
            "exit_confirm_days": _exit_confirm_days(),
        },
    }
