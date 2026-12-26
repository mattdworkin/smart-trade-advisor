"""Compact research records taken before CSV trimming. No screening decisions."""
import ast
import math


def number(value):
    try:
        v = float(value)
        return v if math.isfinite(v) else None
    except (ValueError, TypeError):
        return None


def capture(rows):
    prices, misses, context = {}, {}, {}
    for row in rows:
        ticker = row["ticker"]
        price = number(row.get("price"))
        if price and price > 0:
            prices[ticker] = price
        if str(row.get("pass")).lower() in ("true", "1"):
            context[ticker] = [number(row.get("avgvol")), row.get("sector") or None]
            continue
        reasons = row.get("fail_reasons")
        if isinstance(reasons, str):
            try:
                reasons = ast.literal_eval(reasons)
            except (ValueError, SyntaxError):
                continue
        if not isinstance(reasons, list) or len(reasons) != 1:
            continue
        # Early elimination can leave e.g. cash untested.
        if all(number(row.get(k)) is not None for k in (
                "ps_ttm", "net_cash", "rev_growth", "ret_6m", "ret_3m", "max_abs_monthly")):
            misses[ticker] = reasons[0]
    return dict(prices=prices, misses=misses, context=context)
