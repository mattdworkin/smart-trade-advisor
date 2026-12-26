"""Read-only screen-day analytics. All dates use the final run of the day."""
import json
from collections import defaultdict
from statistics import mean

from sqlalchemy import select

from . import criteria as c, db, ledger, observations

RULES = [
    ("P/S", "ps", None, c.PS_MAX, "×", "P/S >= 2x"),
    ("Net cash", "net_cash", 0, None, "$", "net debt (cash <= debt)"),
    ("Growth", "rev_growth", 0, None, "pp", "revenue growth <= 0"),
    ("6M", "ret_6m", c.RET_6M_MIN, c.RET_6M_MAX, "pp", "6M return out of band"),
    ("3M", "ret_3m", c.RET_3M_MIN, c.RET_3M_MAX, "pp", "3M return out of band"),
    ("Monthly", "max_monthly", None, c.MAX_ABS_MONTHLY, "pp", "monthly move too large"),
    ("Cap", "mcap", c.DISC_MCAP_MIN, c.DISC_MCAP_MAX, "$", None),
    ("Volume", "volume", c.DISC_MIN_AVGVOL, None, "sh", None),
]


def margins(entry):
    result = {}
    for label, key, lo, hi, unit, _ in RULES:
        v = entry.get("cur_" + key)
        if v is None:
            continue
        bounds = []
        if lo is not None:
            bounds.append((v - lo, "floor", lo))
        if hi is not None:
            bounds.append((hi - v, "ceiling", hi))
        gap, side, edge = min(bounds)
        # Scale open-ended balance sheet & growth by economic exposure.
        scale = (hi - lo if hi is not None and lo is not None else
                 hi or lo or (entry.get("cur_mcap") if unit == "$" else 1))
        strict = key in ("ps", "net_cash", "rev_growth")
        result[label] = dict(gap=gap, side=side, edge=edge, unit=unit,
                             ok=gap > 0 if strict else gap >= 0,
                             score=gap / scale if scale else None)
    return result


def explain(entries, latest, caps):
    context = json.loads((latest or {}).get("summary_json") or "{}").get(
        "observations", {}).get("context", {})
    peers = defaultdict(list)
    for e in entries:
        e["cur_mcap"] = caps.get(e["ticker"])
        e["cur_volume"], e["sector"] = context.get(e["ticker"], (None, None))
        e["margins"] = margins(e)
        if e["status"] == "passing":
            for label, m in e["margins"].items():
                peers[label].append(m["gap"])
    for e in entries:
        ranks, scores = {}, {}
        for label, m in e["margins"].items():
            sample = peers[label]
            if m["score"] is not None:
                scores[label] = m["score"]
            if len(sample) >= 2 and e["status"] == "passing":
                rank = 1 + sum(x > m["gap"] for x in sample)
                m.update(rank=rank, size=len(sample))
                if label not in ("Cap", "Volume"):
                    ranks[label] = rank
        e["nearest"] = min(scores, key=scores.get, default=None)
        if ranks:
            e["best"] = ", ".join(k for k in ranks if ranks[k] == min(ranks.values()))
            e["worst"] = ", ".join(k for k in ranks if ranks[k] == max(ranks.values()))


def outcomes(rows, exits):
    peak = drawdown = passed = streak = 0
    prices = {}
    for day, r in sorted(rows.items()):
        p = r["price"]
        if p and p > 0:
            prices[day] = p
            peak = max(peak, p)
            drawdown = min(drawdown, p / peak - 1)
        if r["pass"]:
            passed += 1
            streak += 1
        elif ledger.classify(json.loads(r["fail_reasons"] or "[]"))[0]:
            streak = 0
    since = None
    if exits and prices:
        day, price = exits
        if price and price > 0 and max(prices) > day:
            since = prices[max(prices)] / price - 1
    return dict(passed=passed, streak=streak, drawdown=drawdown if len(prices) > 1 else None,
                since_exit=since, exited=exits[0] if exits else None,
                priced=max(prices, default=None))


def history(s, entries, *, include_summaries=False, ticker=None):
    runs = {}
    run = db.screen_runs.c
    query = select(run.run_id, run.run_date)
    if include_summaries:
        query = query.add_columns(run.summary_json, run.universe_count)
    for r in s.execute(query.where(
            db.screen_runs.c.status.in_(("success", "partial"))).order_by(
                db.screen_runs.c.run_date, db.screen_runs.c.started_at, db.screen_runs.c.run_id)).mappings():
        runs[r["run_date"]] = r
    dates = {r["run_id"]: d for d, r in runs.items()}
    rows, exits = defaultdict(dict), {}
    evaluations = select(db.daily_evaluations)
    if ticker:
        evaluations = evaluations.where(db.daily_evaluations.c.ticker == ticker)
    for r in s.execute(evaluations).mappings():
        if r["run_id"] in dates:
            rows[r["ticker"]][dates[r["run_id"]]] = r
    for r in s.execute(select(db.status_events).where(db.status_events.c.event_type == "exited")
                       .order_by(db.status_events.c.event_date, db.status_events.c.id)).mappings():
        exits[r["ticker"]] = (r["event_date"], r["price_at_event"])
    for e in entries:
        t = e["ticker"]
        e.update(outcomes(rows[t], exits.get(t)))
    return runs, rows


def report(runs, rows):
    counts = {r[0]: 0 for r in RULES[:6]}
    labels = {r[1]: r[0] for r in RULES[:6]}
    labels["monthly"] = labels.pop("max_monthly")
    coverage = complete = summaries = 0
    misses, last, base, previous = {}, {}, {}, {}
    basket = 1
    intervals = 0
    curve = []
    skipped = 0
    for i, (day, run) in enumerate(runs.items()):
        summary = json.loads(run["summary_json"] or "{}")
        failures = summary.get("fail_reason_counts")
        if failures is not None:
            summaries += 1
            for label, *_, key in RULES[:6]:
                counts[label] += failures.get(key, 0)
        today = {t: data[day] for t, data in rows.items() if day in data}
        obs = summary.get("observations")
        if obs is None and today:
            # Databases populated before observation capture retain ledger rows only.
            obs = observations.capture(
                dict(r, ticker=t, fail_reasons=json.loads(r.get("fail_reasons") or "[]"))
                for t, r in today.items()
            )
        obs = obs or {}
        prices = obs.get("prices", {}).copy()
        if obs:
            coverage += 1
            complete += len(prices) == run["universe_count"]
        prices.update({t: r["price"] for t, r in today.items() if (r["price"] or 0) > 0})
        for t, reason in obs.get("misses", {}).items():
            if t in prices and not ledger.is_data_reason(reason):
                for key, matches in ledger._PRIORITY:
                    if key in labels and matches(reason):
                        misses.setdefault((t, labels[key]), (day, prices[t]))
                        break
        for t, p in prices.items():
            last[t] = day, p
        if i:
            changes = [prices[t]/p - 1 for t, p in previous.items() if t in prices]
            skipped += len(previous) - len(changes)
            if changes:
                intervals += 1
                basket *= 1 + mean(changes)
        previous = {t: prices[t] for t, r in today.items() if r["pass"] and t in prices}
        if not i:
            base = previous.copy()
        curve.append(dict(price=basket))
    benchmark = mean(last[t][1]/p - 1 for t, p in base.items()) if base else None
    samples = []
    for (ticker, rule), (start, price) in misses.items():
        end, now = last[ticker]
        samples.append(dict(ticker=ticker, rule=rule, start=start, end=end,
                            change=now/price-1 if end > start else None))
    by_rule = defaultdict(list)
    for sample in samples:
        if sample["change"] is not None:
            by_rule[sample["rule"]].append(sample["change"])
    averages = {k: (len(values), mean(values)) for k, values in by_rule.items()}
    return dict(counts=counts, averages=averages, summaries=summaries, coverage=coverage, complete=complete,
                samples=samples, basket=basket-1 if intervals else None,
                benchmark=benchmark if len(curve) > 1 else None, skipped=skipped,
                curve=curve, start=next(iter(runs), None), base_size=len(base))
