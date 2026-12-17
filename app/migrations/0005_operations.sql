CREATE TABLE operations (
    id TEXT PRIMARY KEY NOT NULL,
    kind TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('queued','running','succeeded','failed')),
    idempotency_key TEXT NOT NULL UNIQUE,
    spec_json TEXT NOT NULL,
    spec_hash TEXT NOT NULL,
    result_json TEXT,
    error TEXT,
    warnings TEXT NOT NULL,
    trace_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
