"""Seed the ledger from the historical screen outputs (SPEC §8).

Replays the real runs in ~/workspace/stock-screener/results/ (Nov 17–27,
2026) chronologically through the same ledger logic the live refresh uses
(app/ledger.py), so the seeded history is exactly what the app would have
recorded had it existed: flag snapshots from each ticker's first-flag run,
daily evaluations for tracked tickers, exit reasons from the first failing
run, and LYFT's exit/re-entry timeline.

A ticker starts being tracked at its first PASS (earlier failing rows in
the full CSVs are pre-flag noise and are not recorded). Tickers absent
from a run's output get no evaluation that day — a data gap, never a
dropout (the WMK rule).

Usage:
    python -m app.seed [--results-dir DIR] [--force]
"""

import argparse
import ast
import json
import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import delete, func, select

from . import config, db, ledger, portfolio, watchlist
from .criteria import CRITERIA_VERSION


def _clean(v):
    """pandas/CSV value -> plain Python float/str/None."""
    if v is None:
        return None
    if isinstance(v, float) and v != v:  # NaN
        return None
    return v


def _row_to_result(row):
    reasons_raw = row.get("fail_reasons")
    if isinstance(reasons_raw, str) and reasons_raw.strip():
        try:
            reasons = ast.literal_eval(reasons_raw)
        except (ValueError, SyntaxError):
            reasons = [reasons_raw]
    elif isinstance(reasons_raw, list):
        reasons = reasons_raw
    else:
        reasons = []
    return {
        "ticker": row["ticker"],
        "name": _clean(row.get("name")),
        "price": _clean(row.get("price")),
        "mcap": _clean(row.get("mcap")),
        "ps_ttm": _clean(row.get("ps_ttm")),
        "net_cash": _clean(row.get("net_cash")),
        "rev_growth": _clean(row.get("rev_growth")),
        "rev_method": _clean(row.get("rev_method")),
        "ret_6m": _clean(row.get("ret_6m")),
        "ret_3m": _clean(row.get("ret_3m")),
        "max_abs_monthly": _clean(row.get("max_abs_monthly")),
        "pass": str(row.get("pass")).lower() == "true",
        "fail_reasons": reasons,
    }


def seed(results_dir: Path, force: bool = False):
    summaries = sorted(results_dir.glob("screen_*_summary.json"))
    if not summaries:
        raise SystemExit(f"No screen_*_summary.json files in {results_dir}")

    eng = db.get_engine()
    with eng.begin() as conn:
        n_existing = conn.execute(
            select(func.count()).select_from(db.ledger_entries)
        ).scalar_one()
        if n_existing and not force:
            raise SystemExit(
                f"Ledger already holds {n_existing} entries; "
                "re-run with --force to wipe and reseed."
            )
        if force:
            for table in (db.status_events, db.daily_evaluations,
                          db.ledger_entries, db.screen_runs):
                conn.execute(delete(table))

        run_dates = []
        latest_by_ticker = {}
        for sfile in summaries:
            summary = json.loads(sfile.read_text())
            run_date = summary["as_of"]
            run_dates.append(run_date)
            run_id = f"seed-{run_date}"
            conn.execute(
                db.screen_runs.insert().values(
                    run_id=run_id,
                    run_date=run_date,
                    started_at=summary.get("run_at_local"),
                    finished_at=summary.get("run_at_local"),
                    status="success",
                    criteria_version=CRITERIA_VERSION,
                    universe_count=summary.get("universe"),
                    passed_count=summary.get("passed"),
                    summary_json=json.dumps(summary),
                    error=None,
                )
            )

            full = pd.read_csv(
                results_dir / f"screen_{run_date}.csv", low_memory=False
            )
            by_ticker = {
                r["ticker"]: _row_to_result(r)
                for r in full.to_dict("records")
            }
            if "observations" not in summary:
                from .observations import capture
                records = full.astype(object).where(full.notna(), None).to_dict("records")
                summary["observations"] = capture(records)
                conn.execute(db.screen_runs.update().where(
                    db.screen_runs.c.run_id == run_id).values(summary_json=json.dumps(summary)))
            latest_by_ticker = by_ticker
            pass_df = pd.read_csv(results_dir / f"screen_{run_date}_pass.csv")
            todays_passers = set(pass_df["ticker"])

            # Tracked = already in the ledger, plus today's new passers.
            tracked = {
                r[0]
                for r in conn.execute(select(db.ledger_entries.c.ticker))
            } | todays_passers

            for ticker in sorted(tracked):
                ledger.apply_evaluation(
                    conn, run_id, run_date, by_ticker.get(ticker)
                )
            print(f"seeded run {run_date}: universe "
                  f"{summary.get('universe')}, passed "
                  f"{summary.get('passed')}")

        changed = ledger.finalize_statuses(conn, run_dates[-1])
        print(f"finalize: {changed} entr(y/ies) marked unevaluated "
              f"(data gap, not dropout)")

        # Paper portfolio: deterministic replay over the seeded history
        # (backfill + idempotent re-feed; see app/portfolio.py).
        pf = portfolio.rebuild_portfolio(conn)
        if pf:
            print(f"paper portfolio: since {pf['inception_date']}, "
                  f"value ${pf['total_value']:,.2f}, "
                  f"cash ${pf['cash']:,.2f}, "
                  f"{pf['positions']} open position(s), "
                  f"{pf['trades']} trade(s)")
        else:
            print("paper portfolio: migration 0002 not applied, skipped")

        # Names to Review: latest run's evaluation of the watchlist.
        n_watch = watchlist.rebuild_watchlist(
            conn, run_dates[-1], latest_by_ticker
        )
        if n_watch is None:
            print("names to review: migration 0003 not applied, skipped")
        else:
            print(f"names to review: {n_watch} watchlist rows "
                  f"as of {run_dates[-1]}")

        counts = {
            s: conn.execute(
                select(func.count()).select_from(db.ledger_entries).where(
                    db.ledger_entries.c.status == s
                )
            ).scalar_one()
            for s in ("passing", "dropped_out", "unevaluated")
        }
        n_events = conn.execute(
            select(func.count()).select_from(db.status_events)
        ).scalar_one()
        n_evals = conn.execute(
            select(func.count()).select_from(db.daily_evaluations)
        ).scalar_one()
        print(f"ledger: {sum(counts.values())} tickers {counts}; "
              f"{n_events} status events; {n_evals} daily evaluations")
    return 0


def main():
    ap = argparse.ArgumentParser(description="Seed the PreRun ledger")
    ap.add_argument("--results-dir", default=config.SEED_RESULTS_DIR)
    ap.add_argument("--force", action="store_true",
                    help="wipe the four ledger tables and reseed")
    args = ap.parse_args()
    return seed(Path(args.results_dir), force=args.force)


if __name__ == "__main__":
    sys.exit(main())
