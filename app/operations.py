"""Synchronous, durable paper jobs. No background worker or startup I/O."""
from dataclasses import asdict
from datetime import datetime, timezone
import json
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from . import db, research

table = db.operations
OPTIONS = {"backtest": set(), "sweep": {"grid"}, "walk_forward": {"folds"},
           "skeptic": {"claim"}}


class Conflict(ValueError):
    pass


def normalize(kind, spec):
    if not isinstance(kind, str) or kind not in OPTIONS or not isinstance(spec, dict):
        raise ValueError("Invalid kind or spec")
    fields = asdict(research.PaperStrategySpec())
    if spec.keys() - fields.keys() - OPTIONS[kind]:
        raise ValueError("Unknown spec fields")
    strategy = research.PaperStrategySpec(**{k: spec[k] for k in fields if k in spec})
    if kind == "sweep":
        research.combinations(strategy, spec.get("grid"))
    if kind == "walk_forward":
        folds = spec.get("folds", 3)
        if type(folds) is not int or not 2 <= folds <= 32:
            raise ValueError("Expected 2–32 folds")
        spec = dict(spec, folds=folds)
    if "claim" in spec and (not isinstance(spec["claim"], str) or len(spec["claim"]) > 500):
        raise ValueError("Expected a short claim")
    return dict(spec, **asdict(strategy))


def _step(status):
    return dict(version=1, status=status, at=datetime.now(timezone.utc).isoformat())


def _decode(row):
    if row is None:
        return None
    result = dict(row)
    for key in ("spec", "result", "trace"):
        result[key] = json.loads(result.pop(key + "_json") or "null")
    result["warnings"] = json.loads(result["warnings"])
    del result["idempotency_key"]
    return result


def get(operation_id):
    with db.get_engine().connect() as conn:
        return _decode(conn.execute(select(table).where(
            table.c.id == operation_id)).mappings().first())


def list_operations(limit=20):
    stmt = select(table).order_by(table.c.created_at.desc(), table.c.id).limit(min(100, max(1, limit)))
    with db.get_engine().connect() as conn:
        return [_decode(r) for r in conn.execute(stmt).mappings()]


def submit(kind, spec, idempotency_key):
    if not isinstance(idempotency_key, str) or not idempotency_key.strip() or len(idempotency_key) > 128:
        raise ValueError("Expected a key of 1–128 characters")
    spec = normalize(kind, spec)
    fingerprint = research.digest([research.PaperStrategySpec.version, spec])
    step = _step("queued")
    identifier = uuid4().hex
    engine = db.get_engine()
    try:
        with engine.begin() as conn:
            conn.execute(table.insert().values(
                id=identifier, kind=kind, status="queued", idempotency_key=idempotency_key,
                spec_json=json.dumps(spec), spec_hash=fingerprint, warnings="[]",
                trace_json=json.dumps([step]), created_at=step["at"], updated_at=step["at"]))
    except IntegrityError:
        with engine.connect() as conn:
            row = conn.execute(select(table).where(
                table.c.idempotency_key == idempotency_key)).mappings().first()
        if row is None:
            raise
        if row["kind"] != kind or row["spec_hash"] != fingerprint:
            raise Conflict("Key already used for different inputs")
        return _decode(row)
    return get(identifier)


def _execute(kind, spec):
    options = {k: spec.pop(k) for k in OPTIONS[kind] if k in spec}
    strategy = research.PaperStrategySpec(**spec)
    with db.get_engine().connect() as conn:
        runs = conn.execute(select(db.screen_runs)).mappings().all()
        evaluations = conn.execute(select(db.daily_evaluations)).mappings().all()
    fn = {"sweep": research.sweep, "walk_forward": research.walk_forward,
          "backtest": research.backtest, "skeptic": research.backtest}[kind]
    return fn(runs, evaluations, spec=strategy, **options)


def run_operation(operation_id):
    job = get(operation_id)
    if not job or job["status"] != "queued":
        return job
    trace = job["trace"]

    def transition(old, new, **values):
        step = _step(new)
        trace.append(step)
        with db.get_engine().begin() as conn:
            return conn.execute(table.update().where(
                table.c.id == operation_id, table.c.status == old).values(
                status=new, updated_at=step["at"], trace_json=json.dumps(trace),
                **values)).rowcount

    if transition("queued", "running"):
        try:
            result = _execute(job["kind"], job["spec"])
            encoded = json.dumps(result, allow_nan=False)
        except Exception as exc:
            error = str(exc) if isinstance(exc, ValueError) else "Research execution failed"
            transition("running", "failed", error=error)
        else:
            transition("running", "succeeded", result_json=encoded,
                       warnings=json.dumps(result["warnings"]))
    return get(operation_id)
