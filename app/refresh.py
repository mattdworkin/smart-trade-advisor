"""Refresh job — the ONLY entry point that touches the network or moves
ledger statuses. Run by cron in production (SPEC §7), by hand locally:

    python -m app.refresh              # full screen (weekday cadence)
    python -m app.refresh --price-only # after-close price refresh
    python -m app.refresh --dry-run    # wiring check: no network, no writes

Diagnosis rules honored here: everything external happens inside this
job, wrapped end-to-end in exception handling; a failed run is recorded
in screen_runs and changes NO ticker's status; the web process never
imports this module.
"""

import argparse
import json
import math
import logging
import sys
from datetime import date, datetime, timezone

from sqlalchemy import select

from . import db, ledger, portfolio, watchlist
from .criteria import CRITERIA_VERSION

log = logging.getLogger("prerun.refresh")


def _run_id(prefix, run_date):
    stamp = datetime.now(timezone.utc).strftime("%H%M%S")
    return f"{prefix}-{run_date}-{stamp}"


def _record_run(conn, run_id, run_date, status, summary=None, error=None):
    conn.execute(
        db.screen_runs.insert().values(
            run_id=run_id,
            run_date=run_date,
            started_at=datetime.now(timezone.utc).isoformat(),
            finished_at=datetime.now(timezone.utc).isoformat(),
            status=status,
            criteria_version=CRITERIA_VERSION,
            universe_count=(summary or {}).get("universe"),
            passed_count=(summary or {}).get("passed"),
            summary_json=json.dumps(summary) if summary else None,
            error=error,
        )
    )


def full_refresh(as_of=None):
    """Run the vendored screen and fold the results into the ledger."""
    from .screener import run_screen  # heavy import, job-side only

    run_date = (as_of or date.today()).isoformat()
    run_id = _run_id("run", run_date)
    eng = db.get_engine()
    try:
        results, summary = run_screen(as_of=as_of)
    except Exception as exc:  # noqa: BLE001 — a failed run must not kill us
        log.exception("full screen failed")
        with eng.begin() as conn:
            _record_run(conn, run_id, run_date, "failed", error=str(exc))
        return 1

    by_ticker = {r["ticker"]: r for r in results}
    with eng.begin() as conn:
        _record_run(conn, run_id, run_date, "success", summary=summary)
        tracked = {
            r[0] for r in conn.execute(select(db.ledger_entries.c.ticker))
        } | {r["ticker"] for r in results if r["pass"]}
        outcomes = {}
        for ticker in sorted(tracked):
            outcome = ledger.apply_evaluation(
                conn, run_id, run_date, by_ticker.get(ticker)
            )
            outcomes[outcome] = outcomes.get(outcome, 0) + 1
        changed = ledger.finalize_statuses(conn, run_date, run_id)
        # Paper portfolio replays from ledger history (idempotent).
        portfolio.rebuild_portfolio(conn)
        # Names to Review watchlist from this run's full-universe results.
        watchlist.rebuild_watchlist(conn, run_date, by_ticker)
    log.info("refresh %s done: %s; %d marked unevaluated",
             run_id, outcomes, changed)
    print(f"Refresh {run_id}: {summary['passed']} passed of "
          f"{summary['universe']} screened; outcomes {outcomes}; "
          f"{changed} unevaluated")
    return 0


def _price_update(price, flag_price):
    """(price, pct_since_flag) for a usable quote, else None.

    dropna() removes NaN closes but not inf, and a stored flag price can
    be inf/NaN/negative: writing those through would poison
    current_price/pct_since_flag with inf/NaN instead of leaving the
    last good values in place. Non-positive prices are not quotes.
    """
    try:
        price, flag_price = float(price), float(flag_price)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(price) and math.isfinite(flag_price)):
        return None
    if price <= 0 or flag_price <= 0:
        return None
    return price, price / flag_price - 1


def price_only_refresh():
    """Update current_price / pct_since_flag for ledger tickers only.

    Statuses and metrics never change here (SPEC §7).
    """
    import yfinance as yf

    eng = db.get_engine()
    with eng.begin() as conn:
        rows = conn.execute(
            select(db.ledger_entries.c.ticker,
                   db.ledger_entries.c.first_flagged_price)
        ).all()
        if not rows:
            print("Price refresh: ledger is empty, nothing to do.")
            return 0
        tickers = [r[0] for r in rows]
        data = yf.download(tickers, period="5d", auto_adjust=True,
                           progress=False, threads=True)
        closes = data["Close"]
        if hasattr(closes, "to_frame") and not hasattr(closes, "columns"):
            closes = closes.to_frame()
        updated = 0
        for ticker, flag_price in rows:
            try:
                series = closes[ticker].dropna()
            except Exception:  # noqa: BLE001
                continue
            if series.empty:
                continue
            update = _price_update(series.iloc[-1], flag_price)
            if update is None:
                continue
            price, pct_since_flag = update
            conn.execute(
                db.ledger_entries.update()
                .where(db.ledger_entries.c.ticker == ticker)
                .values(
                    current_price=price,
                    pct_since_flag=pct_since_flag,
                    updated_at=datetime.now(timezone.utc).isoformat(),
                )
            )
            updated += 1
    print(f"Price refresh: updated {updated}/{len(rows)} ledger tickers")
    return 0


def main():
    ap = argparse.ArgumentParser(description="PreRun refresh job")
    ap.add_argument("--price-only", action="store_true",
                    help="only refresh ledger prices (no status changes)")
    ap.add_argument("--as-of", default=None,
                    help="run date YYYY-MM-DD (default: today)")
    ap.add_argument("--dry-run", action="store_true",
                    help="check wiring (imports, config) without network "
                         "calls or database writes")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    if args.dry_run:
        from . import config, criteria  # noqa: F401
        from .screener import run_screen  # noqa: F401 — import check only

        print("Dry run OK: refresh wiring imports cleanly.")
        print(f"  product: {config.PRODUCT_NAME}")
        print(f"  criteria version: {criteria.CRITERIA_VERSION} "
              f"(P/S < {criteria.PS_MAX}x, net cash, rev growth > 0, "
              f"6M [{criteria.RET_6M_MIN:+.0%}, {criteria.RET_6M_MAX:+.0%}], "
              f"3M [{criteria.RET_3M_MIN:+.0%}, {criteria.RET_3M_MAX:+.0%}], "
              f"max |monthly| <= {criteria.MAX_ABS_MONTHLY:.0%}, "
              f"mcap ${criteria.DISC_MCAP_MIN / 1e9:.1f}B-"
              f"${criteria.DISC_MCAP_MAX / 1e9:.0f}B, "
              f"avg vol >= {criteria.DISC_MIN_AVGVOL:,})")
        print("  No network calls made, no database writes performed.")
        return 0
    if args.price_only:
        return price_only_refresh()
    as_of = date.fromisoformat(args.as_of) if args.as_of else None
    return full_refresh(as_of=as_of)


if __name__ == "__main__":
    sys.exit(main())
