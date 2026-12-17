"""Database access — lazy, portable, migration-driven.

Rules this module enforces (SPEC §9, from the crash diagnosis):
- Importing this module and creating the engine makes ZERO network calls.
  The engine is created lazily on first use, and SQLite is the local
  default; the production DATABASE_URL (Neon Postgres) is only touched by
  the first job/request that actually needs data — never at app startup.
- Schema is created and evolved ONLY through the numbered SQL migrations
  in app/migrations/ (run via `python -m app.migrate`). No create_all, no
  hand-applied DDL.
- The Core table definitions below mirror the migrations exactly and are
  used for queries only.
"""

import re
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import (
    Column,
    Float,
    Integer,
    MetaData,
    Table,
    Text,
    create_engine,
    text,
)
from sqlalchemy.orm import sessionmaker

from . import config

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"

metadata = MetaData()

ledger_entries = Table(
    "ledger_entries", metadata,
    Column("ticker", Text, primary_key=True),
    Column("company_name", Text),
    Column("first_flagged_date", Text, nullable=False),
    Column("first_flagged_price", Float),
    Column("flag_ps", Float),
    Column("flag_net_cash", Float),
    Column("flag_rev_growth", Float),
    Column("flag_ret_6m", Float),
    Column("flag_ret_3m", Float),
    Column("flag_max_monthly", Float),
    Column("flag_mcap", Float),
    Column("flag_rev_method", Text),
    Column("flag_criteria_version", Text, nullable=False),
    Column("status", Text, nullable=False),
    Column("status_note", Text),
    Column("last_pass_date", Text),
    Column("last_evaluated_date", Text),
    Column("exit_date", Text),
    Column("exit_reason", Text),
    Column("exit_reasons_raw", Text),
    Column("current_price", Float),
    Column("pct_since_flag", Float),
    Column("cur_ps", Float),
    Column("cur_net_cash", Float),
    Column("cur_rev_growth", Float),
    Column("cur_ret_6m", Float),
    Column("cur_ret_3m", Float),
    Column("cur_max_monthly", Float),
    Column("updated_at", Text),
)

screen_runs = Table(
    "screen_runs", metadata,
    Column("run_id", Text, primary_key=True),
    Column("run_date", Text, nullable=False),
    Column("started_at", Text),
    Column("finished_at", Text),
    Column("status", Text, nullable=False),
    Column("criteria_version", Text, nullable=False),
    Column("universe_count", Integer),
    Column("passed_count", Integer),
    Column("summary_json", Text),
    Column("error", Text),
)

daily_evaluations = Table(
    "daily_evaluations", metadata,
    Column("run_id", Text, primary_key=True),
    Column("ticker", Text, primary_key=True),
    Column("price", Float),
    Column("ps_ttm", Float),
    Column("net_cash", Float),
    Column("rev_growth", Float),
    Column("ret_6m", Float),
    Column("ret_3m", Float),
    Column("max_abs_monthly", Float),
    Column("mcap", Float),
    Column("pass", Integer, nullable=False),
    Column("fail_reasons", Text),
    Column("criteria_version", Text, nullable=False),
)

status_events = Table(
    "status_events", metadata,
    Column("id", Integer, primary_key=True),
    Column("ticker", Text, nullable=False),
    Column("event_date", Text, nullable=False),
    Column("event_type", Text, nullable=False),
    Column("price_at_event", Float),
    Column("reason", Text),
    Column("criteria_version", Text, nullable=False),
)

paper_trades = Table(
    "paper_trades", metadata,
    Column("id", Integer, primary_key=True),
    Column("trade_date", Text, nullable=False),
    Column("ticker", Text, nullable=False),
    Column("action", Text, nullable=False),
    Column("reason", Text, nullable=False),
    Column("price", Float),
    Column("shares", Float, nullable=False),
    Column("amount", Float, nullable=False),
    Column("realized_pnl", Float),
    Column("cash_after", Float, nullable=False),
    Column("note", Text),
)

paper_positions = Table(
    "paper_positions", metadata,
    Column("ticker", Text, primary_key=True),
    Column("shares", Float, nullable=False),
    Column("cost_basis", Float, nullable=False),
    Column("avg_cost", Float, nullable=False),
    Column("first_bought_date", Text, nullable=False),
    Column("last_dca_week", Text),
)

paper_snapshots = Table(
    "paper_snapshots", metadata,
    Column("snapshot_date", Text, primary_key=True),
    Column("cash", Float, nullable=False),
    Column("positions_value", Float, nullable=False),
    Column("total_value", Float, nullable=False),
    Column("realized_pnl", Float, nullable=False),
)

watchlist_evaluations = Table(
    "watchlist_evaluations", metadata,
    Column("ticker", Text, primary_key=True),
    Column("run_date", Text, nullable=False),
    Column("company_name", Text),
    Column("in_universe", Integer, nullable=False),
    Column("price", Float),
    Column("mcap", Float),
    Column("ps_ttm", Float),
    Column("net_cash", Float),
    Column("rev_growth", Float),
    Column("ret_6m", Float),
    Column("ret_3m", Float),
    Column("max_abs_monthly", Float),
    Column("pass", Integer, nullable=False),
    Column("fail_reasons", Text),
)

pad_qualifications = Table(
    "pad_qualifications", metadata,
    Column("run_date", Text, primary_key=True),
    Column("ticker", Text, primary_key=True),
    Column("company_name", Text),
    Column("qualified", Integer, nullable=False),
    Column("outcome", Text, nullable=False),
    Column("price", Float),
    Column("why_not", Text),
)

# The experiment's portfolio tables have the same columns as paper_*.
pad_paper_trades = paper_trades.to_metadata(
    metadata, name="pad_paper_trades")
pad_paper_positions = paper_positions.to_metadata(
    metadata, name="pad_paper_positions")
pad_paper_snapshots = paper_snapshots.to_metadata(
    metadata, name="pad_paper_snapshots")

_engine = None
_Session = None


def get_engine():
    """Create the engine on first use. Creating an engine does not connect."""
    global _engine, _Session
    if _engine is None:
        _engine = create_engine(config.DATABASE_URL, pool_pre_ping=True)
        _Session = sessionmaker(bind=_engine)
    return _engine


def session():
    """A new SQLAlchemy session (connects lazily on first query)."""
    get_engine()
    return _Session()


def _split_statements(sql: str):
    """Split a migration file into individual statements.

    Migration files contain only simple DDL (no semicolons inside string
    literals), so splitting on ';' at end-of-statement is safe and keeps
    execution identical on SQLite and Postgres drivers.
    """
    sql = re.sub(r"--[^\n]*", "", sql)  # strip line comments
    return [s.strip() for s in sql.split(";") if s.strip()]


def run_migrations():
    """Apply pending numbered migrations in order. Returns applied names."""
    eng = get_engine()
    applied = []
    with eng.begin() as conn:
        conn.exec_driver_sql(
            "CREATE TABLE IF NOT EXISTS schema_migrations "
            "(version TEXT PRIMARY KEY, applied_at TEXT NOT NULL)"
        )
        done = {
            r[0]
            for r in conn.exec_driver_sql(
                "SELECT version FROM schema_migrations"
            )
        }
        for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
            if path.name in done:
                continue
            for stmt in _split_statements(path.read_text()):
                if stmt.upper().startswith("CREATE TABLE SCHEMA_MIGRATIONS"):
                    continue  # created above, driver-portably
                conn.exec_driver_sql(stmt)
            conn.execute(
                text(
                    "INSERT INTO schema_migrations (version, applied_at) "
                    "VALUES (:version, :applied_at)"
                ),
                {
                    "version": path.name,
                    "applied_at": datetime.now(timezone.utc).isoformat(),
                },
            )
            applied.append(path.name)
    return applied


operations = Table(
    "operations", metadata,
    Column("id", Text, primary_key=True),
    Column("kind", Text, nullable=False),
    Column("status", Text, nullable=False),
    Column("idempotency_key", Text, nullable=False, unique=True),
    Column("spec_json", Text, nullable=False),
    Column("spec_hash", Text, nullable=False),
    Column("result_json", Text),
    Column("error", Text),
    Column("warnings", Text, nullable=False),
    Column("trace_json", Text, nullable=False),
    Column("created_at", Text, nullable=False),
    Column("updated_at", Text, nullable=False),
)
