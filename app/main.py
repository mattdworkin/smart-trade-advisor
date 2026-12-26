"""PreRun web app — three server-rendered views over the ledger.

Boot contract (SPEC §9, written after the old app's exit-3 deaths):
this module makes ZERO external calls at import or startup — no database
connection, no migrations, no fetches. The database is touched lazily,
per request, and if the store is missing or empty the pages render an
empty state instead of crashing. All external work lives in the refresh
job (app/refresh.py), which this process never imports.
"""

import json
import hmac
import os
from datetime import date, datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy import select

from . import config, criteria, db, lake, ledger, lessons, operations, pad, portfolio, research, watchlist

BASE = Path(__file__).resolve().parent

app = FastAPI(title=config.PRODUCT_NAME)
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")
templates = Jinja2Templates(directory=BASE / "templates")


# ------------------------------------------------------------ formatting --

def fmt_price(v):
    return "-" if v is None else f"${v:,.2f}"


def fmt_pct(v):
    return "-" if v is None else f"{v * 100:+.1f}%"


def fmt_x(v):
    return "-" if v is None else f"{v:.2f}x"


def fmt_money(v):
    """Dollars -> $1.23B / $617.0M / $47.2M."""
    if v is None:
        return "-"
    a = abs(v)
    if a >= 1e9:
        return f"${v / 1e9:,.2f}B"
    if a >= 1e6:
        return f"${v / 1e6:,.1f}M"
    return f"${v:,.0f}"


def fmt_money2(v):
    """Exact dollars-and-cents for the paper portfolio."""
    if v is None:
        return "-"
    sign = "-" if v < 0 else ""
    return f"{sign}${abs(v):,.2f}"


def fmt_shares(v):
    return "-" if v is None else f"{v:,.4f}"


def fmt_date(iso):
    if not iso:
        return "-"
    try:
        return datetime.strptime(iso[:10], "%Y-%m-%d").strftime("%b %d, %Y")
    except ValueError:
        return iso


def days_between(a, b):
    try:
        d1 = date.fromisoformat(a[:10])
        d2 = date.fromisoformat(b[:10])
        return (d2 - d1).days
    except (ValueError, TypeError):
        return None


for _name, _fn in {
    "price": fmt_price,
    "pct": fmt_pct,
    "x": fmt_x,
    "money": fmt_money,
    "money2": fmt_money2,
    "shares": fmt_shares,
    "datefmt": fmt_date,
}.items():
    templates.env.filters[_name] = _fn


# ------------------------------------------------------------------ data --

def _latest_run(s):
    row = s.execute(
        select(db.screen_runs)
        .where(db.screen_runs.c.status.in_(("success", "partial")))
        .order_by(db.screen_runs.c.run_date.desc(),
                  db.screen_runs.c.started_at.desc(), db.screen_runs.c.run_id.desc())
        .limit(1)
    ).mappings().first()
    return dict(row) if row else None


def _clean(text):
    # Rows stored before Nov 29, 2026 used an em dash in reason text.
    # Render those with a colon instead.
    if isinstance(text, str):
        return text.replace(" — ", ": ")
    return text


def _entries(s, status=None):
    q = select(db.ledger_entries)
    if status:
        q = q.where(db.ledger_entries.c.status == status)
    q = q.order_by(db.ledger_entries.c.ticker)
    out = []
    for r in s.execute(q).mappings().all():
        d = dict(r)
        for k in ("exit_reason", "status_note"):
            if k in d:
                d[k] = _clean(d[k])
        out.append(d)
    return out


def _base_context(request, latest_run, n_ever):
    is_seed = bool(latest_run and latest_run["run_id"].startswith("seed-"))
    return {
        "request": request,
        "product_name": config.PRODUCT_NAME,
        "tagline": config.PRODUCT_TAGLINE,
        "criteria_version": criteria.CRITERIA_VERSION,
        "latest_run": latest_run,
        "is_seed": is_seed,
        "n_ever": n_ever,
    }


def _criterion_checks(e):
    """(label, flag value, current value, current ok?) per criterion."""
    def band(v, lo, hi):
        return None if v is None else (lo <= v <= hi)

    rows = [
        ("Price", fmt_price(e["first_flagged_price"]),
         fmt_price(e["current_price"]), None),
        ("P/S (TTM)", fmt_x(e["flag_ps"]), fmt_x(e["cur_ps"]),
         None if e["cur_ps"] is None else e["cur_ps"] < criteria.PS_MAX),
        ("Net cash", fmt_money(e["flag_net_cash"]),
         fmt_money(e["cur_net_cash"]),
         None if e["cur_net_cash"] is None else e["cur_net_cash"] > 0),
        ("Revenue growth", fmt_pct(e["flag_rev_growth"]),
         fmt_pct(e["cur_rev_growth"]),
         None if e["cur_rev_growth"] is None else e["cur_rev_growth"] > 0),
        ("6M return", fmt_pct(e["flag_ret_6m"]), fmt_pct(e["cur_ret_6m"]),
         band(e["cur_ret_6m"], criteria.RET_6M_MIN, criteria.RET_6M_MAX)),
        ("3M return", fmt_pct(e["flag_ret_3m"]), fmt_pct(e["cur_ret_3m"]),
         band(e["cur_ret_3m"], criteria.RET_3M_MIN, criteria.RET_3M_MAX)),
        ("Max |monthly|", fmt_pct(e["flag_max_monthly"]),
         fmt_pct(e["cur_max_monthly"]),
         None if e["cur_max_monthly"] is None
         else e["cur_max_monthly"] <= criteria.MAX_ABS_MONTHLY),
        ("Market cap", fmt_money(e["flag_mcap"]), "-", None),
    ]
    return rows


def _sparkline(evals, width=280, height=72, pad=6):
    """Tiny inline-SVG price line from daily evaluations. None if <2 pts."""
    pts = [(e["price"]) for e in evals if e["price"] is not None]
    if len(pts) < 2:
        return None
    lo, hi = min(pts), max(pts)
    span = (hi - lo) or 1.0
    step = (width - 2 * pad) / (len(pts) - 1)
    coords = []
    for i, p in enumerate(pts):
        x = pad + i * step
        y = height - pad - (p - lo) / span * (height - 2 * pad)
        coords.append(f"{x:.1f},{y:.1f}")
    return {
        "points": " ".join(coords),
        "width": width,
        "height": height,
        "min": fmt_price(lo),
        "max": fmt_price(hi),
        "last_x": coords[-1].split(",")[0],
        "last_y": coords[-1].split(",")[1],
    }


# ---------------------------------------------------------------- routes --

def _caps(s, latest):
    if not latest:
        return {}
    table = db.daily_evaluations
    return dict(s.execute(select(table.c.ticker, table.c.mcap).where(
        table.c.run_id == latest["run_id"])).all())


def distance(m, edge=False):
    value = m["edge" if edge else "gap"]
    unit = m["unit"]
    if unit == "$":
        return fmt_money(value)
    if unit == "sh":
        return f"{value:,.0f} sh"
    if unit == "pp":
        return f"{value*100:.2f}" + ("%" if edge else " pp")
    return f"{value:.3f}×"


templates.env.filters["distance"] = distance


@app.get("/lessons", response_class=HTMLResponse)
@app.get("/research", response_class=HTMLResponse)
def insights(request: Request):
    data = {}
    latest = None
    try:
        with db.session() as s:
            latest = _latest_run(s)
            if request.url.path == "/research":
                data["jobs"] = operations.list_operations()
            else:
                entries = _entries(s)
                runs, rows = lessons.history(s, entries, include_summaries=True)
                data = lessons.report(runs, rows)
                data["spark"] = _sparkline(data["curve"])
    except Exception:
        request.state.failed = True
    ctx = _base_context(request, latest, 0)
    ctx.update(data)
    return templates.TemplateResponse(request, request.url.path[1:] + ".html", ctx)


@app.get("/health")
def health():
    # 200 whenever the process is up; data freshness lives in the UI (§9).
    return JSONResponse({"status": "ok", "product": config.PRODUCT_NAME})


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    try:
        with db.session() as s:
            latest = _latest_run(s)
            passing = _entries(s, status="passing")
            n_ever = len(_entries(s))
            trend = list(reversed(s.execute(select(
                db.screen_runs.c.run_date, db.screen_runs.c.passed_count
            ).where(db.screen_runs.c.status.in_(("partial", "success")))
                .order_by(db.screen_runs.c.run_date.desc()).limit(30)).all()))
            lessons.explain(passing, latest, _caps(s, latest))
    except Exception:  # store missing/unreachable -> empty state, not 500
        latest, passing, n_ever, trend = None, [], 0, []
        request.state.failed = True
    for e in passing:
        e["days_flagged"] = (
            days_between(e["first_flagged_date"], latest["run_date"])
            if latest else None
        )
    # Paper portfolio is optional decoration: if its tables are missing
    # (pre-migration database) the pass list still renders.
    pf = None
    try:
        with db.session() as s:
            pf = portfolio.load_portfolio(s.connection())
    except Exception:  # noqa: BLE001
        pf = None
    if pf:
        pf["spark"] = _sparkline(
            [{"price": s["total_value"]} for s in pf["snapshots"]]
        )
    ctx = _base_context(request, latest, n_ever)
    ctx.update(passing=passing, portfolio=pf, trend=trend)
    return templates.TemplateResponse(request, "index.html", ctx)


@app.get("/ledger", response_class=HTMLResponse)
def ledger_page(request: Request):
    try:
        with db.session() as s:
            latest = _latest_run(s)
            entries = _entries(s)
            lessons.history(s, entries)
    except Exception:
        request.state.failed = True
        latest, entries = None, []
    entries.sort(key=lambda e: (e["first_flagged_date"], e["ticker"]))
    ctx = _base_context(request, latest, len(entries))
    ctx.update(entries=entries)
    return templates.TemplateResponse(request, "ledger.html", ctx)


@app.get("/names-to-review", response_class=HTMLResponse)
def names_to_review_page(request: Request):
    try:
        with db.session() as s:
            latest = _latest_run(s)
            n_ever = len(_entries(s))
            names = watchlist.load_watchlist(s.connection())
    except Exception:  # store missing/unreachable -> empty state, not 500
        request.state.failed = True
        latest, n_ever, names = None, 0, None
    counts = {"passing": 0, "near": 0, "failing": 0, "outside": 0}
    for d in names or []:
        counts[d["status"]] += 1
    pad_counts = {"qualified": 0, "failed": 0, "gap": 0}
    for d in names or []:
        pad_counts[d["outcome"]] += 1
    # Like the homepage portfolio, the experiment is optional decoration:
    # the names still render if its tables are missing.
    pf = None
    try:
        with db.session() as s:
            pf = pad.load_experiment(s.connection())
    except Exception:  # noqa: BLE001
        pf = None
    if pf:
        pf["spark"] = _sparkline(
            [{"price": s["total_value"]} for s in pf["snapshots"]]
        )
    ctx = _base_context(request, latest, n_ever)
    ctx.update(names=names, counts=counts, pad_counts=pad_counts,
               portfolio=pf)
    return templates.TemplateResponse(request, "names.html", ctx)


@app.get("/stock/{ticker}", response_class=HTMLResponse)
def stock_page(request: Request, ticker: str):
    ticker = ticker.upper()
    try:
        with db.session() as s:
            latest = _latest_run(s)
            row = s.execute(
                select(db.ledger_entries).where(
                    db.ledger_entries.c.ticker == ticker
                )
            ).mappings().first()
            if row is None:
                return templates.TemplateResponse(
                    request, "error.html", dict(_base_context(request, latest, 0),
                    message=f"{ticker} has no recorded pass."), status_code=404)
            entries = _entries(s)
            lessons.explain(entries, latest, _caps(s, latest))
            entry = next(e for e in entries if e["ticker"] == ticker)
            lessons.history(s, [entry], ticker=ticker)
            for k in ("exit_reason", "status_note"):
                if k in entry:
                    entry[k] = _clean(entry[k])
            run_dates = {
                r.run_id: r.run_date
                for r in s.execute(
                    select(db.screen_runs.c.run_id, db.screen_runs.c.run_date)
                ).all()
            }
            evals = []
            for r in s.execute(
                select(db.daily_evaluations).where(
                    db.daily_evaluations.c.ticker == ticker
                )
            ).mappings().all():
                d = dict(r)
                d["run_date"] = run_dates.get(d["run_id"])
                d["gap"] = not d["pass"] and not ledger.classify(json.loads(d["fail_reasons"] or "[]"))[0]
                evals.append(d)
            evals.sort(key=lambda d: d["run_date"] or "")
            events = []
            for r in s.execute(
                select(db.status_events)
                .where(db.status_events.c.ticker == ticker)
                .order_by(db.status_events.c.event_date,
                          db.status_events.c.id)
            ).mappings().all():
                ev = dict(r)
                ev["reason"] = _clean(ev.get("reason"))
                events.append(ev)
    except Exception:
        request.state.failed = True
        return templates.TemplateResponse(
            request, "error.html", dict(_base_context(request, None, 0),
            message="Ledger unavailable"), status_code=503)
    ctx = _base_context(request, latest, 0)
    checks = _criterion_checks(entry)
    checks[-1] = ("Market cap", fmt_money(entry["flag_mcap"]), fmt_money(entry["cur_mcap"]), None)
    volume = entry["cur_volume"]
    checks.append(("Avg volume", "-", f"{volume:,.0f}" if volume else "-", None))
    checks = list(zip(checks, [None] + [r[0] for r in lessons.RULES]))
    ctx.update(
        entry=entry,
        checks=checks,
        evals=evals,
        events=events,
        spark=_sparkline(evals),
        days_flagged=(
            days_between(entry["first_flagged_date"], latest["run_date"])
            if latest else None
        ),
    )
    return templates.TemplateResponse(request, "stock.html", ctx)


@app.get("/api/research/spec")
def research_spec():
    return research.PaperStrategySpec().describe()


@app.post("/api/operations")
def create_operation(body: dict, request: Request):
    token = os.environ.get("PRERUN_OPERATIONS_TOKEN", "")
    if not token or not hmac.compare_digest(request.headers.get("x-prerun-token", ""), token):
        raise HTTPException(403, "Operation submission disabled or unauthorized")
    if set(body) != {"kind", "spec", "idempotency_key"}:
        raise HTTPException(422, "Expected kind, spec and idempotency_key")
    try:
        job = operations.submit(**body)
    except operations.Conflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return operations.run_operation(job["id"])


@app.get("/api/operations/{operation_id}")
def operation(operation_id: str):
    job = operations.get(operation_id)
    if job is None:
        raise HTTPException(404, "Unknown operation")
    return job


@app.get("/api/operations")
def operation_list(limit: int = 20):
    return operations.list_operations(limit)


@app.get("/api/lake/schema")
def lake_schema():
    return lake.schema()


@app.post("/api/ask")
def ask_panel(body: dict):
    from fastapi.responses import StreamingResponse
    from . import ask

    question = body.get("question")
    if not isinstance(question, str) or len(question) > 180:
        raise HTTPException(422, "Expected a short question.")
    try:
        kind, ticker = ask.intent(question)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    with db.session() as s:
        latest = _latest_run(s)
        entries, report = [], None
        if kind in ("why", "risk"):
            entries = _entries(s, status="passing")
            lessons.explain(entries, latest, _caps(s, latest))
        elif latest:
            report = lessons.report(*lessons.history(s, [], include_summaries=True))
        data = ask.snapshot(kind, ticker, latest, entries, report, distance, fmt_pct)
    return StreamingResponse(ask.stream(kind, data), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
