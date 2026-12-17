"""Deterministic date partitions with one compressed JSONL stream per column."""
from collections import defaultdict
from datetime import date
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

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
        for (name, day), rows in sorted(partitions.items()):
            folder = root / name / day
            folder.mkdir(parents=True, exist_ok=True)
            manifest[name].append(day)
            for col in schema()[name]:
                path = Path(tmp) / (col + ".jsonl.gz")
                with gzip.GzipFile(str(path), "wb", mtime=0) as stream:
                    for row in rows:
                        stream.write((json.dumps(row[col], allow_nan=False) + "\n").encode())
                path.replace(folder / path.name)
        index = Path(tmp) / "manifest.json"
        index.write_text(json.dumps(manifest, sort_keys=True))
        index.replace(root / index.name)
    return manifest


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
    for day in json.loads(index.read_text())[table]:
        folder = root / table / date.fromisoformat(day).isoformat()
        values = {}
        for col in set(columns) | filters.keys():
            with gzip.open(folder / (col + ".jsonl.gz"), "rt") as stream:
                values[col] = [json.loads(line) for line in stream]
        for i in range(len(values[columns[0]])):
            if all(values[c][i] == v for c, v in filters.items()):
                result["rows"].append({c: values[c][i] for c in columns})
                if len(result["rows"]) == limit:
                    return result
    return result


if __name__ == "__main__":
    with db.get_engine().connect() as connection:
        export(connection)
