#!/usr/bin/env python3
"""
Daily stock screener — metrics-only screen over a small/mid-cap discovery
universe (default), with the S&P 500 available as an option.

Every criterion is a number. No news, no hype, no name recognition.

Criteria (ALL must pass):
  1. Valuation: price-to-sales (trailing 12 months) < 2.0x.
     Computed as market cap / TTM revenue from SEC filings (EDGAR), with
     Yahoo's price-to-sales as fallback when filings can't supply revenue.
  2. Balance sheet: net cash — total cash & equivalents > total debt.
  3. Revenue growth: TTM revenue > prior TTM revenue (growth > 0%).
  4. Chart — sideways or slowly rising, not crashing, not shooting up/down:
       - 6-month total return between -10% and +30%
       - 3-month total return between -5% and +20%
       - max absolute monthly return over the last 6 completed months plus
         the current partial month <= 15%
     (Returns use adjusted closes, so dividends/splits are accounted for.
     The 6M band allows mild drift down and steady appreciation while
     excluding crashes and parabolic moves. The tighter 3M band catches
     recent sharp moves the 6M window might smooth over. The monthly cap
     excludes names with single-month spikes/crashes, e.g. earnings shocks.)

Universe (default: discovery):
  US-listed equities on NASDAQ / NYSE / NYSE American, filtered to
  market cap $300M-$10B and 3-month average daily volume >= 100K shares.
  Warrants, rights, units, preferreds and debt securities are excluded by
  name. Foreign-domiciled tickers are excluded (standing rule): Yahoo must
  report the company's country as United States.
  The discovery universe is built with a fast pre-filter (Yahoo Finance
  screener API: one call per 250 quotes, ~10 seconds for the whole US
  market), then detailed checks (EDGAR filings, prices, Yahoo info) run
  only on the ~2,300 survivors. This is the "Nebius when it was $11"
  universe: cheap, cash-rich, growing companies BEFORE they run up.

Universe (option: sp500):
  S&P 500 constituents (Wikipedia), US-listed. Same criteria. Use with
  --universe sp500.

Data sources:
  - Discovery universe + market cap + volume: Yahoo Finance screener API
    (query1.finance.yahoo.com/v1/finance/screener; needs a cookie+crumb,
    obtained the same way yfinance does). Market-cap and volume filters
    are applied client-side from the screener response, because the API
    silently ignores market-cap filter operands.
  - S&P 500 list + HQ + CIK: Wikipedia "List of S&P 500 companies".
  - Ticker -> CIK map (discovery): SEC company_tickers.json.
  - Prices / returns: Yahoo Finance via yfinance (bulk download, chunked).
  - Revenue growth + TTM revenue (primary): SEC EDGAR XBRL companyconcept
    API — the last 8 consecutive quarters of revenue, TTM (last 4) vs
    prior TTM (prior 4). Q4 is derived as fiscal-year revenue minus Q1-Q3
    (10-K/10-Q filings). Tags tried in order: Revenues,
    RevenueFromContractWithCustomerExcludingAssessedTax, SalesRevenueNet,
    SalesRevenueGoodsNet, SalesRevenueServicesNet,
    RevenueFromContractWithCustomerIncludingAssessedTax. The most recent
    quarter must end within 200 days of the run date. EDGAR calls are
    rate-limited to ~8/sec (SEC fair access guideline is 10/sec) and threaded.
  - Revenue growth (fallback): if EDGAR cannot supply 8 recent consecutive
    quarters, Yahoo's quarterly year-over-year revenue growth
    (`revenueGrowth`) is used instead and flagged as method=yfinance_proxy
    in the output. Names where neither source works fail the screen with
    reason "revenue growth unavailable".
  - P/S, cash, debt, country: Yahoo Finance via yfinance `info`. For the
    discovery universe, info is fetched ONLY for tickers that pass the
    filings-based P/S + growth checks and the trend check (plus tickers
    whose EDGAR data failed but passed the trend check, for the Yahoo
    fallback) — this keeps the run to ~10-15 minutes instead of an hour.

VENDORED COPY — PreRun app/screener.py, Nov 29, 2026.
This is the screening pipeline from ~/workspace/stock-screener/screen.py,
ported verbatim (same functions, same logic, same thresholds). Two
structural changes only:
  1. The criteria/universe constants live in app/criteria.py (single
     source, frozen at criteria version "v1") and are imported below.
  2. main() is replaced by run_screen(), which runs the discovery
     universe in memory and returns (results, summary) instead of
     writing CSV files. The S&P 500 mode is not used by the app
     (fetch_sp500 is kept for parity with the original script).
Nothing in the screening logic itself has been altered.
"""

import argparse
import json
import logging
import math
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from io import StringIO

import pandas as pd
import requests
import yfinance as yf

# ---------------------------------------------------------------- config ---
# Criteria constants are single-sourced in app/criteria.py (frozen, v1).
from .criteria import (
    DISC_EXCHANGES,
    DISC_MCAP_MAX,
    DISC_MCAP_MIN,
    DISC_MIN_AVGVOL,
    LOOKBACK_3M_DAYS,
    LOOKBACK_6M_DAYS,
    MAX_ABS_MONTHLY,
    PS_MAX,
    RET_3M_MAX,
    RET_3M_MIN,
    RET_6M_MAX,
    RET_6M_MIN,
)

PRICE_HISTORY_PERIOD = "9mo"
PRICE_CHUNK = 500           # tickers per bulk price-download chunk
EDGAR_RECENCY_DAYS = 200    # most recent quarter must end within this many days
EDGAR_TAGS = [
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "SalesRevenueNet",
    "SalesRevenueGoodsNet",
    "SalesRevenueServicesNet",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
]
EDGAR_MAX_RPS = 8           # SEC fair-access guideline is 10 req/sec
EDGAR_WORKERS = 8

# Discovery universe bounds (DISC_MCAP_MIN/MAX, DISC_MIN_AVGVOL,
# DISC_EXCHANGES) are imported from app/criteria.py above.
DISC_NAME_EXCLUDE = re.compile(
    r"\b(warrants?|rights?|units?|preferred|depositary|debentures?|"
    r"baby bonds?)\b|%|\bnotes due\b|\bsenior notes?\b",
    re.IGNORECASE,
)

SEC_HEADERS = {
    "User-Agent": "Kit Stock Screener research contact kit-screener@example.com",
    "Accept-Encoding": "gzip, deflate",
    "Host": "data.sec.gov",
}
SEC_WWW_HEADERS = {
    "User-Agent": "Kit Stock Screener research contact kit-screener@example.com",
    "Accept-Encoding": "gzip, deflate",
}
WIKI_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
}
WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
BROWSER_UA = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
}

US_STATES = {
    "Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado",
    "Connecticut", "Delaware", "Florida", "Georgia", "Hawaii", "Idaho",
    "Illinois", "Indiana", "Iowa", "Kansas", "Kentucky", "Louisiana",
    "Maine", "Maryland", "Massachusetts", "Michigan", "Minnesota",
    "Mississippi", "Missouri", "Montana", "Nebraska", "Nevada",
    "New Hampshire", "New Jersey", "New Mexico", "New York",
    "North Carolina", "North Dakota", "Ohio", "Oklahoma", "Oregon",
    "Pennsylvania", "Rhode Island", "South Carolina", "South Dakota",
    "Tennessee", "Texas", "Utah", "Vermont", "Virginia", "Washington",
    "West Virginia", "Wisconsin", "Wyoming", "D.C.", "District of Columbia",
}

log = logging.getLogger("screener")


# ------------------------------------------------------------- helpers ---

class RateLimiter:
    """Cap request starts at `rps` per second across threads."""
    def __init__(self, rps):
        self.interval = 1.0 / rps
        self.lock = threading.Lock()
        self.next_allowed = 0.0

    def wait(self):
        with self.lock:
            now = time.monotonic()
            if now < self.next_allowed:
                time.sleep(self.next_allowed - now)
                now = time.monotonic()
            self.next_allowed = now + self.interval


EDGAR_LIMITER = RateLimiter(EDGAR_MAX_RPS)


def retry(fn, tries=3, base_delay=1.0, what="call"):
    """Run fn() with exponential backoff; return None after `tries` failures."""
    for i in range(tries):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - network code is noisy
            log.debug("%s attempt %d/%d failed: %s", what, i + 1, tries, exc)
            if i < tries - 1:
                time.sleep(base_delay * (2 ** i))
    log.warning("%s failed after %d attempts", what, tries)
    return None


def to_yf_symbol(sym: str) -> str:
    """Wikipedia uses BRK.B; Yahoo wants BRK-B."""
    return sym.replace(".", "-")


def norm_sym(sym: str) -> str:
    """Symbol with all non-alphanumerics stripped (for CIK-map lookup)."""
    return re.sub(r"[^A-Z0-9]", "", sym.upper())


# ------------------------------------------------------------ universe ---

def fetch_sp500():
    """Return list of dicts: symbol, yf_symbol, name, sector, hq, cik, is_us."""
    log.info("Fetching S&P 500 list from Wikipedia")
    resp = retry(
        lambda: requests.get(WIKI_URL, headers=WIKI_HEADERS, timeout=60),
        what="wikipedia fetch",
    )
    if resp is None or resp.status_code != 200:
        raise RuntimeError(f"Wikipedia fetch failed: {resp}")
    tables = pd.read_html(StringIO(resp.text))
    df = tables[0]
    out = []
    for _, row in df.iterrows():
        sym = str(row["Symbol"]).strip()
        hq = str(row["Headquarters Location"]).strip()
        # strip footnote markers like "Virginia[2]"
        hq_clean = hq.split("[")[0].strip()
        last_part = hq_clean.split(",")[-1].strip()
        is_us = last_part in US_STATES
        try:
            cik = int(row["CIK"])
        except (ValueError, TypeError):
            cik = None
        out.append({
            "symbol": sym,
            "yf_symbol": to_yf_symbol(sym),
            "name": str(row["Security"]).strip(),
            "sector": str(row["GICS Sector"]).strip(),
            "hq": hq_clean,
            "cik": cik,
            "is_us_hq": is_us,
            "mcap": None,
            "avgvol": None,
            "exchange": "",
        })
    log.info("Universe: %d S&P 500 rows", len(out))
    return out


def yahoo_screener_session():
    """requests session with Yahoo cookie + crumb (same flow yfinance uses)."""
    s = requests.Session()
    s.headers.update(BROWSER_UA)
    s.get("https://fc.yahoo.com", timeout=30)
    crumb = None
    for _ in range(3):
        try:
            crumb = s.get(
                "https://query1.finance.yahoo.com/v1/test/getcrumb",
                timeout=30).text.strip()
        except Exception as exc:  # noqa: BLE001
            log.debug("crumb fetch failed: %s", exc)
        if crumb:
            return s, crumb
        time.sleep(2)
    raise RuntimeError("Could not obtain Yahoo crumb for screener API")


def fetch_discovery_universe():
    """Two-stage pre-filter via the Yahoo Finance screener API.

    Returns (rows, prefilter_stats). Rows carry symbol, name, mcap, avgvol,
    price, exchange. CIKs are attached later by the caller (fetch_cik_map).
    """
    log.info("Fetching US-listed equities via Yahoo screener API")
    session, crumb = yahoo_screener_session()
    query = {"operator": "OR", "operands": [
        {"operator": "eq", "operands": ["exchange", e]}
        for e in DISC_EXCHANGES
    ]}
    url = ("https://query1.finance.yahoo.com/v1/finance/screener"
           f"?lang=en-US&region=US&formatted=false&crumb={crumb}")
    quotes, total, offset = [], None, 0
    while True:
        body = {
            "size": 250, "offset": offset, "sortField": "ticker",
            "sortType": "ASC", "quoteType": "EQUITY", "query": query,
            "userId": "", "userIdType": "guid",
        }
        resp = retry(
            lambda: session.post(url, json=body, timeout=60),
            tries=3, base_delay=2.0, what=f"screener page offset {offset}",
        )
        if resp is None or resp.status_code != 200:
            raise RuntimeError(f"Yahoo screener fetch failed at offset "
                               f"{offset}: {resp}")
        res = resp.json().get("finance", {}).get("result", [{}])[0]
        total = res.get("total", total)
        page = res.get("quotes", [])
        if not page:
            break
        quotes.extend(page)
        offset += len(page)
        if total is not None and offset >= total:
            break
    log.info("Screener returned %d US-listed equities", len(quotes))

    # client-side filters (the API ignores market-cap filter operands, so
    # size/volume are filtered here from the response fields)
    seen = set()
    rows = []
    n_name_excl = 0
    for q in quotes:
        sym = q.get("symbol")
        if not sym or sym in seen:
            continue
        seen.add(sym)
        name = q.get("shortName") or q.get("longName") or ""
        if name and DISC_NAME_EXCLUDE.search(name):
            n_name_excl += 1
            continue
        mcap = q.get("marketCap")
        if mcap is None or not (DISC_MCAP_MIN <= mcap <= DISC_MCAP_MAX):
            continue
        avgvol = q.get("averageDailyVolume3Month")
        if avgvol is None or avgvol < DISC_MIN_AVGVOL:
            continue
        rows.append({
            "symbol": sym,
            "yf_symbol": sym,  # screener symbols are already Yahoo-format
            "name": name,
            "sector": "",
            "hq": "",
            "cik": None,
            "is_us_hq": True,  # domicile verified via Yahoo country later
            "mcap": float(mcap),
            "avgvol": float(avgvol),
            "exchange": q.get("exchange") or "",
        })
    stats = {
        "screener_total": len(quotes),
        "name_excluded": n_name_excl,
        "candidates": len(rows),
        "mcap_min": DISC_MCAP_MIN,
        "mcap_max": DISC_MCAP_MAX,
        "min_avgvol": DISC_MIN_AVGVOL,
        "exchanges": DISC_EXCHANGES,
    }
    log.info("Discovery pre-filter: %d screener quotes -> %d candidates "
             "(mcap $%.0fM-$%.0fB, avg vol >= %d)",
             len(quotes), len(rows), DISC_MCAP_MIN / 1e6,
             DISC_MCAP_MAX / 1e9, DISC_MIN_AVGVOL)
    return rows, stats


def fetch_cik_map():
    """Ticker -> CIK from SEC company_tickers.json (one fetch)."""
    log.info("Fetching SEC ticker->CIK map")
    resp = retry(
        lambda: requests.get("https://www.sec.gov/files/company_tickers.json",
                             headers=SEC_WWW_HEADERS, timeout=60),
        what="SEC ticker map",
    )
    if resp is None or resp.status_code != 200:
        raise RuntimeError(f"SEC ticker map fetch failed: {resp}")
    mapping = {}
    for v in resp.json().values():
        t = (v.get("ticker") or "").upper()
        cik = v.get("cik_str")
        if t and cik:
            mapping[t] = int(cik)
            mapping[norm_sym(t)] = int(cik)
    log.info("SEC ticker map: %d entries", len(mapping))
    return mapping


# -------------------------------------------------------------- prices ---

def fetch_prices(yf_symbols):
    """Bulk download adjusted closes, chunked. Returns DataFrame dates x tickers."""
    log.info("Downloading price history for %d tickers", len(yf_symbols))
    frames = []
    chunks = [yf_symbols[i:i + PRICE_CHUNK]
              for i in range(0, len(yf_symbols), PRICE_CHUNK)]
    for i, chunk in enumerate(chunks, 1):
        data = retry(
            lambda c=chunk: yf.download(
                c, period=PRICE_HISTORY_PERIOD, auto_adjust=True,
                progress=False, threads=True,
            ),
            tries=3, base_delay=5.0, what=f"yfinance bulk download chunk {i}",
        )
        if data is None or data.empty:
            log.warning("Price chunk %d/%d failed; those tickers get "
                        "'no price data'", i, len(chunks))
            continue
        closes = data["Close"]
        if isinstance(closes, pd.Series):  # single ticker
            closes = closes.to_frame()
        frames.append(closes)
        log.info("Price chunk %d/%d done", i, len(chunks))
    if not frames:
        raise RuntimeError("Price download failed for every chunk")
    closes = pd.concat(frames, axis=1)
    closes = closes.dropna(how="all")
    log.info("Price history: %d trading days, %d tickers with data",
             len(closes), int(closes.notna().any().sum()))
    return closes


def compute_returns(series: pd.Series):
    """6M / 3M / monthly returns from a series of adjusted closes.

    Returns dict with ret_6m, ret_3m, max_abs_monthly, n_months, or None
    values when there is not enough history.
    """
    s = series.dropna()
    result = {"ret_6m": None, "ret_3m": None,
              "max_abs_monthly": None, "n_months": 0}
    if len(s) >= LOOKBACK_6M_DAYS + 1:
        result["ret_6m"] = float(s.iloc[-1] / s.iloc[-1 - LOOKBACK_6M_DAYS] - 1)
    if len(s) >= LOOKBACK_3M_DAYS + 1:
        result["ret_3m"] = float(s.iloc[-1] / s.iloc[-1 - LOOKBACK_3M_DAYS] - 1)
    # monthly: last 6 completed months + current partial month (7 windows).
    # resample('ME') labels the current partial month with the month-end date,
    # so its pct_change value IS the partial-month return.
    monthly = s.resample("ME").last().dropna()
    month_rets = []
    if len(monthly) >= 2:
        month_rets = list(monthly.pct_change().dropna().iloc[-7:])
    if len(monthly) >= 1:
        # safety net: if the latest close is past the last month-end bin
        # (e.g. NaN handling), add the partial-month return explicitly
        last_me = monthly.index[-1]
        if s.index[-1] > last_me:
            month_rets.append(float(s.iloc[-1] / monthly.iloc[-1] - 1))
    month_rets = [float(x) for x in month_rets if x == x]  # drop NaN
    if month_rets:
        result["max_abs_monthly"] = max(abs(x) for x in month_rets)
        result["n_months"] = len(month_rets)
    return result


def trend_passes(series: pd.Series) -> bool:
    """Cheap trend pre-check (prices only) used to decide info fetching."""
    if series is None or not series.notna().any():
        return False
    r = compute_returns(series)
    if r["ret_6m"] is None or r["ret_3m"] is None:
        return False
    if not (RET_6M_MIN <= r["ret_6m"] <= RET_6M_MAX):
        return False
    if not (RET_3M_MIN <= r["ret_3m"] <= RET_3M_MAX):
        return False
    if r["max_abs_monthly"] is not None and \
            r["max_abs_monthly"] > MAX_ABS_MONTHLY:
        return False
    return True


# --------------------------------------------------------- yahoo info ---

def fetch_info(yf_symbol):
    """Fetch yfinance info dict with retries. Returns dict or None."""
    def _get():
        return yf.Ticker(yf_symbol).info
    info = retry(_get, tries=3, base_delay=1.0, what=f"info {yf_symbol}")
    if not info or not isinstance(info, dict):
        return None
    return info


def fetch_balance_sheet_fallback(yf_symbol):
    """Latest quarterly cash & debt from the balance sheet (fallback only).

    Returns (cash, debt) in dollars, either possibly None.
    Cash = cash & equivalents + other short-term investments.
    """
    def _get():
        bs = yf.Ticker(yf_symbol).quarterly_balance_sheet
        if bs is None or bs.empty:
            return (None, None)
        latest = bs.iloc[:, 0]
        def _row(*names):
            for n in names:
                if n in latest.index:
                    v = latest[n]
                    if v == v:  # not NaN
                        return float(v)
            return None
        cash = _row("Cash And Cash Equivalents")
        sti = _row("Other Short Term Investments")
        if cash is None and sti is None:
            cash_total = _row("Cash Cash Equivalents And Short Term Investments")
        else:
            cash_total = (cash or 0.0) + (sti or 0.0)
        debt = _row("Total Debt")
        return (cash_total, debt)
    out = retry(_get, tries=2, base_delay=1.0, what=f"balance sheet {yf_symbol}")
    return out if out else (None, None)


# ------------------------------------------------------- EDGAR revenue ---

def _dur_days(fact):
    try:
        return (datetime.fromisoformat(fact["end"])
                - datetime.fromisoformat(fact["start"])).days
    except Exception:
        return None


def _fetch_edgar_tag(cik, tag):
    url = ("https://data.sec.gov/api/xbrl/companyconcept/"
           f"CIK{cik:010d}/us-gaap/{tag}.json")
    def _get():
        EDGAR_LIMITER.wait()
        r = requests.get(url, headers=SEC_HEADERS, timeout=30)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.json()
    return retry(_get, tries=3, base_delay=1.0, what=f"EDGAR {cik} {tag}")


def edgar_revenue_growth(cik, as_of: date):
    """TTM revenue growth from SEC filings.

    Returns (growth, ttm, prior_ttm, last_quarter_end, tag) or None.
    Builds the last 8 consecutive quarters of revenue; Q4 is derived as
    fiscal-year revenue minus Q1-Q3. Requires the most recent quarter to
    end within EDGAR_RECENCY_DAYS of `as_of`.
    """
    if not cik:
        return None
    for tag in EDGAR_TAGS:
        data = _fetch_edgar_tag(cik, tag)
        if not data:
            continue
        facts = data.get("units", {}).get("USD", [])
        # dedupe by END DATE: comparative prior-year figures share end dates
        # with the original filing but carry a different fiscal-year label.
        q_by_end = {}   # end -> (value, filed)
        fy_by_end = {}  # end -> (value, filed)
        for f in facts:
            dur = _dur_days(f)
            if dur is None:
                continue
            end = f["end"]
            filed = f.get("filed", "")
            if f.get("form") == "10-Q" and 75 <= dur <= 110:
                if end not in q_by_end or filed > q_by_end[end][1]:
                    q_by_end[end] = (f["val"], filed)
            elif f.get("form") == "10-K" and 340 <= dur <= 380:
                if end not in fy_by_end or filed > fy_by_end[end][1]:
                    fy_by_end[end] = (f["val"], filed)
        q_ends = sorted(q_by_end.keys())
        quarters = {e: v for e, (v, _) in q_by_end.items()}
        for fy_end, (fy_val, _) in sorted(fy_by_end.items()):
            prior = [e for e in q_ends if e < fy_end][-3:]
            if len(prior) != 3:
                continue
            dates = [datetime.fromisoformat(e) for e in prior]
            dates.append(datetime.fromisoformat(fy_end))
            gaps = [(dates[i + 1] - dates[i]).days for i in range(3)]
            if not all(60 <= g <= 120 for g in gaps):
                continue
            q4 = fy_val - sum(q_by_end[e][0] for e in prior)
            if q4 > 0:
                quarters[fy_end] = q4
        ordered = sorted(quarters.items())
        # trailing consecutive run (each prior quarter 60-120 days before next)
        run = []
        for end, val in reversed(ordered):
            if not run:
                run.append((end, val))
                continue
            gap = (datetime.fromisoformat(run[-1][0])
                   - datetime.fromisoformat(end)).days
            if 60 <= gap <= 120:
                run.append((end, val))
            else:
                break
        run.reverse()
        if len(run) < 8:
            continue
        last_end = datetime.fromisoformat(run[-1][0]).date()
        if (as_of - last_end).days > EDGAR_RECENCY_DAYS:
            continue
        ttm = sum(v for _, v in run[-4:])
        prior_ttm = sum(v for _, v in run[-8:-4])
        if prior_ttm <= 0:
            continue
        return (ttm / prior_ttm - 1, ttm, prior_ttm, run[-1][0], tag)
    return None


def precompute_edgar(rows, as_of: date, workers=EDGAR_WORKERS):
    """EDGAR revenue growth for every distinct CIK, threaded + rate-limited.

    Returns {cik: (growth, ttm, prior_ttm, last_q, tag) or None}.
    """
    ciks = sorted({r["cik"] for r in rows if r.get("cik")})
    log.info("EDGAR revenue lookup for %d distinct CIKs (%d rows)",
             len(ciks), len(rows))
    results = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(edgar_revenue_growth, cik, as_of): cik
                for cik in ciks}
        for i, fut in enumerate(as_completed(futs), 1):
            cik = futs[fut]
            try:
                results[cik] = fut.result()
            except Exception as exc:  # noqa: BLE001
                log.warning("EDGAR CIK %s raised %s", cik, exc)
                results[cik] = None
            if i % 250 == 0:
                log.info("EDGAR progress: %d/%d", i, len(ciks))
    n_ok = sum(1 for v in results.values() if v)
    log.info("EDGAR revenue OK for %d/%d CIKs", n_ok, len(ciks))
    return results


# -------------------------------------------------------------- screen ---

def screen_one(row, closes, info, info_attempted, edgar_result, as_of: date):
    """Apply all criteria to one ticker. Returns a result dict.

    `info` is the Yahoo info dict (None if not fetched or fetch failed);
    `info_attempted` says whether an info fetch was tried — cash/debt and
    domicile are only judged when info was attempted, so tickers eliminated
    earlier on filings/trend don't pick up spurious "data unavailable"
    reasons. `edgar_result` is the precomputed EDGAR tuple or None.
    """
    sym = row["symbol"]
    yf_sym = row["yf_symbol"]
    res = {
        "ticker": sym, "name": row["name"], "sector": row["sector"],
        "hq": row["hq"], "cik": row["cik"], "exchange": row.get("exchange", ""),
        "price": None, "mcap": row.get("mcap"), "avgvol": row.get("avgvol"),
        "ps_ttm": None, "ps_method": None, "ps_yahoo": None,
        "cash": None, "debt": None, "net_cash": None,
        "rev_growth": None, "rev_method": None, "rev_ttm": None,
        "rev_prior_ttm": None, "rev_last_q": None,
        "ret_6m": None, "ret_3m": None, "max_abs_monthly": None,
        "pass": False, "fail_reasons": [], "data_notes": [],
    }
    if not info_attempted:
        res["data_notes"].append(
            "Yahoo info not fetched (eliminated on filings/trend)")

    # --- domicile: Wikipedia HQ (sp500) and Yahoo country must say US -----
    if not row["is_us_hq"]:
        res["fail_reasons"].append(f"foreign HQ ({row['hq']})")
    country = (info or {}).get("country") if info else None
    if country and country != "United States":
        res["fail_reasons"].append(f"foreign domicile per Yahoo ({country})")

    # --- prices / returns --------------------------------------------------
    if yf_sym in closes.columns:
        series = closes[yf_sym]
        if series.notna().any():
            res["price"] = float(series.dropna().iloc[-1])
            rets = compute_returns(series)
            res.update({k: rets[k] for k in
                        ("ret_6m", "ret_3m", "max_abs_monthly")})
            if rets["ret_6m"] is None or rets["ret_3m"] is None:
                res["fail_reasons"].append("insufficient price history")
            else:
                if not (RET_6M_MIN <= rets["ret_6m"] <= RET_6M_MAX):
                    res["fail_reasons"].append(
                        f"6M return {rets['ret_6m']:+.1%} outside "
                        f"[{RET_6M_MIN:+.0%}, {RET_6M_MAX:+.0%}]")
                if not (RET_3M_MIN <= rets["ret_3m"] <= RET_3M_MAX):
                    res["fail_reasons"].append(
                        f"3M return {rets['ret_3m']:+.1%} outside "
                        f"[{RET_3M_MIN:+.0%}, {RET_3M_MAX:+.0%}]")
                if rets["max_abs_monthly"] is not None and \
                        rets["max_abs_monthly"] > MAX_ABS_MONTHLY:
                    res["fail_reasons"].append(
                        f"max |monthly| return {rets['max_abs_monthly']:.1%} "
                        f"> {MAX_ABS_MONTHLY:.0%}")
        else:
            res["fail_reasons"].append("no price data")
    else:
        res["fail_reasons"].append("no price data")

    # --- revenue growth: EDGAR first, Yahoo quarterly YoY as fallback ------
    if edgar_result is not None:
        g, ttm, prior, last_q, tag = edgar_result
        res.update({"rev_growth": g, "rev_method": f"edgar:{tag}",
                    "rev_ttm": ttm, "rev_prior_ttm": prior,
                    "rev_last_q": last_q})
    elif info and info.get("revenueGrowth") is not None:
        res.update({"rev_growth": float(info["revenueGrowth"]),
                    "rev_method": "yfinance_proxy:quarterly YoY"})
        res["data_notes"].append(
            "EDGAR TTM unavailable; used Yahoo quarterly YoY growth")
    if res["rev_growth"] is None:
        res["fail_reasons"].append("revenue growth unavailable")
    elif res["rev_growth"] <= 0:
        res["fail_reasons"].append(
            f"revenue growth {res['rev_growth']:+.1%} <= 0%")

    # --- P/S: market cap / EDGAR TTM revenue (primary); Yahoo fallback -----
    mcap = row.get("mcap")
    if mcap is None and info:
        mcap = info.get("marketCap")
    if mcap is not None:
        res["mcap"] = float(mcap)
    ps, ps_method = None, None
    if res["rev_ttm"] and res["rev_ttm"] > 0 and mcap:
        ps = mcap / res["rev_ttm"]
        ps_method = "edgar:mcap/TTM revenue"
    if ps is None and info:
        ps_y = info.get("priceToSalesTrailing12Months")
        if ps_y is not None:
            ps = float(ps_y)
            ps_method = "yahoo:priceToSalesTrailing12Months"
        else:
            mc, rev = info.get("marketCap"), info.get("totalRevenue")
            if mc and rev:
                ps = mc / rev
                ps_method = "yahoo:mcap/TTM revenue"
    if ps is not None:
        res["ps_ttm"] = float(ps)
        res["ps_method"] = ps_method
    if res["ps_ttm"] is None:
        res["fail_reasons"].append("P/S unavailable")
    elif res["ps_ttm"] >= PS_MAX:
        res["fail_reasons"].append(f"P/S {res['ps_ttm']:.2f}x >= {PS_MAX}x")
    # cross-check: Yahoo's P/S, when info is available
    if info and info.get("priceToSalesTrailing12Months") is not None:
        try:
            res["ps_yahoo"] = float(info["priceToSalesTrailing12Months"])
        except (TypeError, ValueError):
            res["ps_yahoo"] = None
        if (ps_method == "edgar:mcap/TTM revenue"
                and res["ps_yahoo"] is not None
                and (ps < PS_MAX) != (res["ps_yahoo"] < PS_MAX)):
            res["data_notes"].append(
                f"P/S source disagreement: EDGAR {ps:.2f}x vs "
                f"Yahoo {res['ps_yahoo']:.2f}x (screen uses EDGAR)")

    # --- cash / debt (only judged when Yahoo info was attempted) -----------
    if info_attempted:
        if not info:
            res["fail_reasons"].append("no Yahoo info (cash, debt unknown)")
            res["data_notes"].append("info fetch failed")
        else:
            cash, debt = info.get("totalCash"), info.get("totalDebt")
            if cash is None or debt is None:
                bs_cash, bs_debt = fetch_balance_sheet_fallback(yf_sym)
                cash = cash if cash is not None else bs_cash
                debt = debt if debt is not None else bs_debt
                if cash is not None or debt is not None:
                    res["data_notes"].append(
                        "cash/debt from balance sheet fallback")
            if cash is not None:
                res["cash"] = float(cash)
            if debt is not None:
                res["debt"] = float(debt)
            if res["cash"] is None or res["debt"] is None:
                res["fail_reasons"].append("cash/debt unavailable")
            else:
                res["net_cash"] = res["cash"] - res["debt"]
                if res["net_cash"] <= 0:
                    res["fail_reasons"].append(
                        f"net debt (cash ${res['cash']/1e9:.1f}B vs "
                        f"debt ${res['debt']/1e9:.1f}B)")

    res["pass"] = not res["fail_reasons"]
    return res


# ---------------------------------------------------------------- main ---

def run_screen(as_of=None, tickers=None, workers=16):
    """Run the full discovery screen in memory.

    Returns (results, summary): results is the list of screen_one() dicts
    for every candidate (the in-memory equivalent of the old script's full
    CSV); summary mirrors the old *_summary.json structure. No files are
    written. This is called ONLY by the refresh job (app/refresh.py) —
    never at web-app startup (SPEC §9 rule 1).
    """
    as_of = as_of or date.today()
    stamp = as_of.isoformat()

    universe, prefilter = fetch_discovery_universe()
    cik_map = fetch_cik_map()
    n_cik = 0
    for r in universe:
        cik = cik_map.get(r["symbol"]) or cik_map.get(norm_sym(r["symbol"]))
        r["cik"] = cik
        n_cik += bool(cik)
    log.info("CIK mapped for %d/%d candidates", n_cik, len(universe))

    if tickers:
        wanted = {s.strip().upper() for s in tickers}
        universe = [r for r in universe if r["symbol"].upper() in wanted]
        missing = wanted - {r["symbol"].upper() for r in universe}
        if missing:
            log.warning("Requested tickers not in discovery universe: %s",
                        sorted(missing))
        log.info("Subset mode: %d tickers", len(universe))

    yf_symbols = [r["yf_symbol"] for r in universe]
    closes = fetch_prices(yf_symbols)

    # EDGAR revenue for every candidate (threaded, rate-limited)
    edgar_results = precompute_edgar(universe, as_of)

    # Decide which tickers need Yahoo info: only tickers that pass the
    # filings-based P/S + growth checks and the trend check (they need
    # net-cash + domicile verification), plus tickers whose EDGAR data
    # failed but passed the trend check (Yahoo fallback for P/S + growth).
    need_info = []
    for r in universe:
        series = closes[r["yf_symbol"]] \
            if r["yf_symbol"] in closes.columns else None
        if not trend_passes(series):
            continue
        ed = edgar_results.get(r["cik"]) if r.get("cik") else None
        if ed is not None:
            g, ttm, prior, last_q, tag = ed
            mcap = r.get("mcap")
            ps = (mcap / ttm) if (mcap and ttm and ttm > 0) else None
            if ps is not None and ps < PS_MAX and g > 0:
                need_info.append(r)
        else:
            need_info.append(r)  # EDGAR fail + trend pass -> Yahoo fallback
    log.info("Fetching Yahoo info for %d/%d tickers",
             len(need_info), len(universe))
    infos = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fetch_info, r["yf_symbol"]): r for r in need_info}
        for i, fut in enumerate(as_completed(futs), 1):
            row = futs[fut]
            try:
                infos[row["yf_symbol"]] = fut.result()
            except Exception as exc:  # noqa: BLE001
                log.warning("info %s raised %s", row["yf_symbol"], exc)
                infos[row["yf_symbol"]] = None
            if i % 100 == 0:
                log.info("info progress: %d/%d", i, len(need_info))
    n_info_ok = sum(1 for v in infos.values() if v)
    log.info("Yahoo info OK for %d/%d attempted", n_info_ok, len(need_info))

    # Screen every ticker (info only where attempted)
    log.info("Screening %d tickers", len(universe))
    results = []
    for row in universe:
        ed = edgar_results.get(row["cik"]) if row.get("cik") else None
        results.append(screen_one(row, closes, infos.get(row["yf_symbol"]),
                                  row["yf_symbol"] in infos, ed, as_of))

    df = pd.DataFrame(results)
    passed = df[df["pass"]].copy()
    failed = df[~df["pass"]].copy()

    # failure reason tally (a ticker can have several reasons)
    from collections import Counter
    def _reason_bucket(reason: str) -> str:
        if "unavailable" in reason or "no " in reason or "insufficient" in reason:
            return "data unavailable"
        if reason.startswith("P/S"):
            return "P/S >= 2x"
        if reason.startswith("net debt"):
            return "net debt (cash <= debt)"
        if reason.startswith("revenue growth"):
            return "revenue growth <= 0"
        if "6M return" in reason:
            return "6M return out of band"
        if "3M return" in reason:
            return "3M return out of band"
        if "monthly" in reason:
            return "monthly move too large"
        if reason.startswith("foreign"):
            return "foreign-domiciled"
        return "other"

    all_reasons = Counter()
    for reasons in df["fail_reasons"]:
        for r in reasons:
            all_reasons[_reason_bucket(r)] += 1

    summary = {
        "as_of": stamp,
        "run_at_local": datetime.now().isoformat(timespec="seconds"),
        "universe_name": "discovery",
        "universe": len(universe),
        "passed": int(len(passed)),
        "failed": int(len(failed)),
        "fail_reason_counts": dict(all_reasons),
        "info_fetch_attempted": int(len(need_info)),
        "info_fetch_failures": int(len(need_info) - n_info_ok),
        "tickers_no_price_data": int(
            df["fail_reasons"].apply(lambda rs: "no price data" in rs).sum()),
        "tickers_rev_proxy": int(
            (df["rev_method"] == "yfinance_proxy:quarterly YoY").sum()),
        "tickers_rev_unavailable": int(
            df["fail_reasons"].apply(
                lambda rs: "revenue growth unavailable" in rs).sum()),
        "tickers_ps_edgar": int(
            (df["ps_method"] == "edgar:mcap/TTM revenue").sum()),
        "tickers_ps_yahoo": int(
            df["ps_method"].str.startswith("yahoo").fillna(False).sum()),
        "criteria": {
            "ps_max": PS_MAX,
            "ps_method": "marketCap / EDGAR TTM revenue (primary); "
                         "Yahoo priceToSalesTrailing12Months fallback",
            "net_cash": "totalCash > totalDebt",
            "revenue_growth": "TTM vs prior TTM > 0 (EDGAR; Yahoo quarterly "
                              "YoY fallback, flagged)",
            "ret_6m": [RET_6M_MIN, RET_6M_MAX],
            "ret_3m": [RET_3M_MIN, RET_3M_MAX],
            "max_abs_monthly": MAX_ABS_MONTHLY,
            "universe": ("discovery: US-listed (NASDAQ/NYSE/AMEX), "
                         "mcap $300M-$10B, 3M avg volume >= 100K shares, "
                         "US-domiciled only"),
        },
        "prefilter": prefilter,
    }
    return results, summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    _results, _summary = run_screen()
    _passed = [r for r in _results if r["pass"]]
    print(f"\nScreen as of {_summary['as_of']}: {len(_passed)} PASS / "
          f"{len(_results)} screened")
    for _r in _passed:
        print(f"  {_r['ticker']:6s} {_r['name']}")
