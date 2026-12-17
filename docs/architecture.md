# Paper research architecture

PreRun keeps criteria v1 frozen. Research reads recorded pass flags and failure reasons from the main screen. Only paper allocation and exit confirmation are parameters. Neither the research engine nor its tools read pad qualifications or write to portfolio, ledger or screen tables. The existing portfolio and pad writers still select their own histories, classifiers and destinations. They share the pure calculation in `portfolio.simulate` with research.

## Clean-room design

Public references for the patterns include the [developer overview](https://nexustrade.io/developers), [engineering blog](https://nexustrade.io/blog), [Python README](https://github.com/austin-starks/nexustrade-py#readme) and [TypeScript README](https://github.com/austin-starks/nexustrade-ts#readme). The implementation uses PreRun's existing ledger semantics and original interfaces.

| NexusTrade pattern | PreRun adoption |
| --- | --- |
| Typed strategy authoring | A frozen Python dataclass supplies defaults, types, version and SHA-256 identity. Its validated values drive replay. |
| Durable operations | A unique key, conditional state transitions, stored results, warnings and timestamped v1 traces support submission and polling. |
| Backtests, optimization and validation | Single replays, exhaustive bounded grids and chronological fixed-spec folds run against the same history. Curves and fills are distinct result fields. |
| Automated review and claim checking | Deterministic sample, timing, universe, overfit and numerical checks run before results return. No model, prompts or external evaluator is required. |
| Columnar lake and constrained reads | Local date partitions contain gzip JSONL columns. Queries select known fields and exact matches. No SQL or caller-selected paths in agent tools. |
| Agent and application interfaces | Stdio and REST share Python jobs. The Python modules serve local callers without a separate SDK. |
| Autonomy controls | The allowlist permits reads and paper experiments only. No brokerage credentials, execution, live switches or autonomous agents. |

Daily volume gives no reason for a Rust hot path. FastAPI and SQLAlchemy already support local SQLite and Neon Postgres, so a MongoDB, Redis or TypeScript rewrite adds operational cost. For this small ledger on Render's free tier, stdlib compression avoids native analytics dependencies. If scans grow, replace the partition writer with Parquet and compile the same approved projections and filters to read-only DuckDB queries.

## Running locally

Run `python -m app.migrate` against the intended database before submitting jobs. Web startup never runs migrations, exports, connects to the database or fetches data. Run `python -m unittest discover -v` to test with temporary SQLite.

Read defaults at `GET /api/research/spec`. Send JSON to `POST /api/operations`, for example

```json
{"kind":"sweep","spec":{"initial_buy":5000,"grid":{"weekly_dca":[0,500,1000],"exit_confirm_days":[2,3]}},"idempotency_key":"local-grid-001"}
```

All kinds accept optional starting_cash and initial_buy (positive), weekly_dca (nonnegative), and exit_confirm_days (positive integer). Money values must be finite and at most 10¹⁵. Extra fields are rejected.

| Kind | Additional fields |
| --- | --- |
| backtest | None |
| sweep | Required grid of nonempty arrays, up to 64 combinations, ranked by descending percent change |
| walk_forward | folds defaults to 3, between 2 and 32 with at least one date per fold |
| skeptic | Optional claim such as “strategy beat benchmark by 2.5 percentage points” |

Poll `GET /api/operations/{id}` or read `GET /api/operations?limit=20` (maximum 100). Submission runs inline after committing the queued record. Repeating a key returns the stored job. Changed inputs conflict with HTTP 409. Use a fresh key to evaluate new ledger data. The job hash includes experiment options. It does not snapshot the ledger. A crash can leave a running record requiring operator review. There is no background retry worker. Submission requires header `x-prerun-token` matching env `PRERUN_OPERATIONS_TOKEN`; unset token disables POST. Reads are public; rate-limit at the edge if abuse appears. Keep keys and claims free of secrets.

Run `python -m app.lake` to export both tables beneath `data-lake/` from the working directory. Export between refreshes and outside active reads. Files are replaced individually and the manifest controls visible partitions. Rebuild from the database on ephemeral hosts. Inspect `GET /api/lake/schema` for names and types. Start `python -m app.mcp_server` in the same directory. Each line is one JSON-RPC message, for example

```json
{"jsonrpc":"2.0","id":1,"method":"tools/list"}
{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"prerun_lake_query","arguments":{"table":"daily_evaluations","columns":["ticker","price"],"filters":{"pass":1},"limit":10}}}
```

Research tools take a spec and optional idempotency_key. Omitting the key creates a fresh job.

## Reading results

The latest successful or partial run per date wins by start time and run ID. Sales precede entries and weekly adds. Passes reset failure streaks. Missing rows and data-only failures preserve streaks. Executions use screen prices with the existing last-price fallback, fractional shares, cash scaling and no fees, slippage or dividends. Same-day availability within a session cannot be established from dates. A date check cannot exclude revised inputs or survivorship bias.

The benchmark invests equally in priced passes on the first selected day, carries last available prices and otherwise holds cash if no names qualify. Percent change and peak-to-trough drawdown magnitude use percent units. Win rate is a fraction of profitable closed positions. Trade count includes executed buys, adds and sells. Skips are separate. Approximate Sharpe uses successive screen returns, zero risk-free rate and √252 scaling. Irregular gaps can distort it. Undefined ratios are null.

Each fold restarts in cash without fitting parameters. The aggregate is the arithmetic mean of fold returns. A sign reversal or spread of at least ten percentage points flags instability. Fewer than 30 dates or ten closes triggers a sample warning. Multiple variants exceeding one per five dates trigger an overfit warning. Claim checks interpret a stated margin (including %) as percentage points with 0.005 point tolerance. Unsupported wording or empty history cannot establish a claim. Numerical agreement supplies no evidence of future performance.
