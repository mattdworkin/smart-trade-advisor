"""Offline paper experiments on recorded evaluations only."""
from dataclasses import asdict, dataclass, fields, replace
from hashlib import sha256
from itertools import product
import json
import math
import re
from statistics import mean, stdev

from . import config, portfolio


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class PaperStrategySpec:
    starting_cash: float = config.PAPER_STARTING_CASH
    initial_buy: float = config.PAPER_INITIAL_BUY
    weekly_dca: float = config.PAPER_WEEKLY_DCA
    exit_confirm_days: int = max(1, config.PAPER_EXIT_CONFIRM_DAYS)
    version = "paper-v1"

    def __post_init__(self):
        for name in ("starting_cash", "initial_buy", "weekly_dca"):
            value = getattr(self, name)
            if (type(value) not in (int, float) or not 0 <= value <= 1e15 or
                    (name != "weekly_dca" and value == 0)):
                raise ValueError(f"Invalid {name}")
            object.__setattr__(self, name, float(value))
        if type(self.exit_confirm_days) is not int or self.exit_confirm_days < 1:
            raise ValueError("exit_confirm_days must be a positive integer")

    @property
    def spec_hash(self):
        return digest([self.version, asdict(self)])

    def describe(self):
        return dict(version=self.version, spec=asdict(self), spec_hash=self.spec_hash,
                    types={f.name: f.type.__name__ for f in fields(self)}, mode="paper")


def history(runs, evaluations):
    eligible = [r for r in runs if r["status"] in ("success", "partial")]
    latest = {r["run_date"]: r["run_id"] for r in sorted(
        eligible, key=lambda r: (r["run_date"], r.get("started_at") or "", r["run_id"]))}
    run_dates = {key: day for day, key in latest.items()}
    by_id = {key: {} for key in latest.values()}
    for row in evaluations:
        if row["run_id"] in by_id:
            ev = dict(row)
            ev.setdefault("evaluation_date", run_dates[row["run_id"]])
            by_id[row["run_id"]][row["ticker"]] = ev
    return {day: by_id[key] for day, key in latest.items()}


def skeptic(result, claim=None, sweep_size=1):
    stats = result["statistics"]
    days = len(result["equity_curve"])
    closed = stats["closed_trades"]
    checks = []

    def check(name, verdict, evidence):
        checks.append(dict(name=name, verdict=verdict, evidence=evidence))

    check("sample", "warning" if days < 30 or closed < 10 else "pass",
          f"{days} selected runs on {days} days, {closed} closed trades")
    check("universe", "warning", "Recorded universe only. Survivorship bias is possible.")
    invalid = [t["id"] for t in result["fills"]
               if not t.get("evaluation_date") or t["trade_date"] < t["evaluation_date"]]
    check("lookahead", "refuted" if invalid else "pass",
          f"Missing or future evaluation dates for fills {invalid}. Intraday timing unverified.")
    if sweep_size > 1:
        check("overfit", "warning" if sweep_size * 5 > days else "pass",
              f"{sweep_size} combinations across {days} dates")
    if claim is not None:
        match = re.fullmatch(
            r"(?:the )?strategy beat (?:the )?benchmark by (\d+(?:\.\d+)?)"
            r"(?: ?%| pp| percentage points)?\.?", claim.strip(), re.I)
        edge = stats["percent_change"] - result["benchmark"]["percent_change"]
        verdict = "unsupported"
        if match and days:
            amount = float(match[1])
            verdict = ("supported" if edge > 0 and amount > 0 and
                       abs(edge - amount) <= .005 else "refuted")
        check("claim", verdict, f"Observed excess return {edge:.6f} percentage points")
    return checks


def backtest(runs, evaluations, spec=PaperStrategySpec(), claim=None):
    return _evaluate(history(runs, evaluations), spec, claim)


def _evaluate(data, spec, claim=None, size=1):
    book = portfolio.MAIN_BOOK
    trades, _, curve, _, _ = portfolio.simulate(
        data, book.outcome_of, book.entry_reason, book.exit_reason,
        spec.starting_cash, spec.initial_buy, spec.weekly_dca, spec.exit_confirm_days)
    fills = [t for t in trades if t["shares"] > 0]
    for fill in fills:
        row = data[fill["trade_date"]].get(fill["ticker"])
        fill["evaluation_date"] = row["evaluation_date"] if row else None
    closed = [t["realized_pnl"] for t in fills if t["action"] == "sell"]
    first = next(iter(data.values()), {})
    # Same usable-price rule as the simulation: a legacy inf first-day
    # price passes a bare > 0 check and would make every benchmark
    # ratio 0/NaN; a later inf would make the benchmark itself inf and
    # break strict-JSON encoding of the result. Treat both as missing.
    base = {t: e["price"] for t, e in first.items()
            if e["pass"] and portfolio._usable_price(e["price"])}
    prices = base.copy()
    peak = previous = spec.starting_cash
    drawdown = benchmark_return = 0
    returns = []
    for point in curve:
        rows = data[point["snapshot_date"]]
        for ticker in base:
            price = rows.get(ticker, {}).get("price")
            if portfolio._usable_price(price):
                prices[ticker] = price
        if base:
            benchmark_return = mean(prices[t] / base[t] for t in base) - 1
        point["benchmark_value"] = spec.starting_cash * (1 + benchmark_return)
        value = point["total_value"]
        peak = max(peak, value)
        drawdown = max(drawdown, 1 - value / peak)
        if previous and point is not curve[0]:
            returns.append(value / previous - 1)
        previous = value
    vol = stdev(returns) if len(returns) > 1 else 0
    stats = dict(percent_change=100 * (previous / spec.starting_cash - 1),
                 max_drawdown=100 * drawdown,
                 sharpe=mean(returns) * math.sqrt(252) / vol if vol else None,
                 win_rate=mean(p > 0 for p in closed) if closed else None,
                 trade_count=len(fills), closed_trades=len(closed))
    result = dict(spec.describe(), statistics=stats, equity_curve=curve, fills=fills,
                  skipped=[t for t in trades if not t["shares"]],
                  benchmark=dict(label="Equal-weight first-day passes" if base else "Cash",
                                 tickers=sorted(base), percent_change=100 * benchmark_return))
    checks = skeptic(result, claim, size)
    warnings = [c["evidence"] for c in checks if c["verdict"] != "pass"]
    warnings.append("Same-day screen prices, fractional shares, no fees, slippage or dividends.")
    if not base:
        warnings.append("No priced first-day passes. Using cash.")
    if any(t["note"] for t in trades) or any(
            data[t["trade_date"]][t["ticker"]]["price"] is None for t in fills):
        warnings.append("Skipped or scaled orders or last-known execution prices. Inspect trades.")
    return dict(result, checks=checks, warnings=warnings)


def combinations(spec, grid):
    if not isinstance(grid, dict) or not grid or grid.keys() - asdict(spec).keys():
        raise ValueError("Expected a nonempty grid of paper fields")
    if any(not isinstance(v, list) or not v for v in grid.values()) or math.prod(
            map(len, grid.values())) > 64:
        raise ValueError("Expected nonempty arrays with at most 64 combinations")
    keys = sorted(grid)
    return [replace(spec, **dict(zip(keys, values)))
            for values in product(*(grid[k] for k in keys))]


def _summary(result):
    return {k: v for k, v in result.items() if k not in ("fills", "skipped", "equity_curve")}


def sweep(runs, evaluations, grid, spec=PaperStrategySpec()):
    data = history(runs, evaluations)
    specs = combinations(spec, grid)
    ranked = [_summary(_evaluate(data, s, size=len(specs))) for s in specs]
    ranked.sort(key=lambda r: -r["statistics"]["percent_change"])
    return dict(ranked=ranked, warnings=sorted({w for r in ranked for w in r["warnings"]}))


def walk_forward(runs, evaluations, folds=3, spec=PaperStrategySpec()):
    data = history(runs, evaluations)
    days = list(data)
    if type(folds) is not int or not 2 <= folds <= min(32, len(days)):
        raise ValueError("Need 2–32 folds with at least one date each")
    results = []
    for i in range(folds):
        dates = days[i * len(days) // folds:(i + 1) * len(days) // folds]
        result = _evaluate({d: data[d] for d in dates}, spec)
        results.append(dict(_summary(result), start=dates[0], end=dates[-1]))
    changes = [r["statistics"]["percent_change"] for r in results]
    unstable = min(changes) < 0 < max(changes) or max(changes) - min(changes) >= 10
    warnings = sorted({w for r in results for w in r["warnings"]})
    if unstable:
        warnings.append("Unstable returns across folds")
    return dict(folds=results, aggregate=dict(mean_percent_change=mean(changes),
                unstable=unstable), warnings=warnings)
