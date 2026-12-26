"""Deterministic date partitions with one compressed JSONL stream per column."""
from collections import defaultdict
from datetime import date
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import zlib

from sqlalchemy import select

from . import db

ROOT = Path("data-lake")
TABLES = {t.name: t for t in (db.screen_runs, db.daily_evaluations)}


def schema():
    return {name: {c.name: str(c.type) for c in table.c}
            for name, table in TABLES.items()}


def export(conn, root=ROOT):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    partitions = defaultdict(list)
    dates = {}
    for name, table in TABLES.items():
        for row in conn.execute(select(table).order_by(*table.primary_key)).mappings():
            if name == "screen_runs":
                dates[row["run_id"]] = date.fromisoformat(row["run_date"]).isoformat()
            partitions[name, dates[row["run_id"]]].append(row)
    manifest = {name: [] for name in TABLES}
    with TemporaryDirectory(dir=root) as tmp:
        # Serialize every partition inside tmp first. Replacing columns
        # into the live tree as they were written meant a corrupt row
        # (e.g. a NaN, which allow_nan=False rejects) failed halfway
        # through a partition, leaving new columns beside old ones
        # under the old manifest. Now a failed export leaves the
        # previous export untouched; only a fully serialized one is
        # moved into place, manifest last as before.
        staged = []
        for (name, day), rows in sorted(partitions.items()):
            manifest[name].append(day)
            for col in schema()[name]:
                path = Path(tmp) / name / day / (col + ".jsonl.gz")
                path.parent.mkdir(parents=True, exist_ok=True)
                with gzip.GzipFile(str(path), "wb", mtime=0) as stream:
                    for row in rows:
                        stream.write((json.dumps(row[col], allow_nan=False) + "\n").encode())
                staged.append((path, root / name / day / path.name))
        index = Path(tmp) / "manifest.json"
        index.write_text(json.dumps(manifest, sort_keys=True))
        for path, destination in staged:
            destination.parent.mkdir(parents=True, exist_ok=True)
            path.replace(destination)
        index.replace(root / index.name)
    return manifest


def _manifest_days(index, table):
    """Partition days for one table, or ValueError if the manifest is
    not the shape export() writes (a corrupt manifest must not leak
    KeyError/TypeError or yield duplicate partitions)."""
    try:
        manifest = json.loads(index.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError("Lake manifest is corrupt; re-export the lake") from exc
    days = manifest.get(table) if isinstance(manifest, dict) else None
    if not isinstance(days, list) or any(not isinstance(d, str) for d in days):
        raise ValueError("Lake manifest is corrupt; re-export the lake")
    try:
        parsed = [date.fromisoformat(d).isoformat() for d in days]
    except ValueError as exc:
        raise ValueError("Lake manifest is corrupt; re-export the lake") from exc
    if len(set(parsed)) != len(parsed):
        raise ValueError("Lake manifest lists a partition twice; "
                         "re-export the lake")
    return parsed


def _read_column(path):
    try:
        with gzip.open(path, "rt") as stream:
            return [json.loads(line) for line in stream]
    except (OSError, EOFError, ValueError, zlib.error) as exc:
        raise ValueError(
            f"Lake column {path.parent.parent.name}/{path.parent.name}/"
            f"{path.name} is missing or corrupt; re-export the lake") from exc


def query(table, columns=None, filters=None, limit=100, *, root=ROOT):
    allowed = schema().get(table) if isinstance(table, str) else None
    if not allowed:
        raise ValueError("Unknown table")
    columns = list(allowed) if columns is None else columns
    filters = {} if filters is None else filters
    if (not isinstance(columns, list) or not columns or not isinstance(filters, dict)
            or any(not isinstance(c, str) or c not in allowed for c in [*columns, *filters])
            or any(isinstance(v, (dict, list)) for v in filters.values())
            or type(limit) is not int or not 1 <= limit <= 1000):
        raise ValueError("Invalid projection, equality filters or limit")
    root = Path(root)
    result = dict(schema={c: allowed[c] for c in columns}, rows=[])
    index = root / "manifest.json"
    if not index.exists():
        raise ValueError("Export the lake first")
    for day in _manifest_days(index, table):
        folder = root / table / day
        values = {}
        for col in set(columns) | filters.keys():
            values[col] = _read_column(folder / (col + ".jsonl.gz"))
        # Columns of one partition are written row-aligned; unequal
        # lengths mean a truncated/corrupt export. Refuse rather than
        # silently dropping (or crashing on) the tail rows.
        if len({len(v) for v in values.values()}) > 1:
            raise ValueError(
                f"Lake partition {table}/{day} has mismatched column "
                "lengths; re-export the lake")
        for i in range(len(values[columns[0]])):
            if all(values[c][i] == v for c, v in filters.items()):
                result["rows"].append({c: values[c][i] for c in columns})
                if len(result["rows"]) == limit:
                    return result
    return result


if __name__ == "__main__":
    with db.get_engine().connect() as connection:
        export(connection)
