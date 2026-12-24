"""App configuration.

The product name lives HERE and nowhere else — renaming the product is a
one-line change (or set the PRODUCT_NAME env var). Everything user-visible
(templates, page titles, health endpoint) reads it from this module.

No secrets are required to boot or serve pages. DATABASE_URL is only read
when the first database touch happens (lazily, per request/job — never at
import or startup; see SPEC §9 rule 1).
"""

import math
import os
from pathlib import Path

# The one and only place the product name is defined.
PRODUCT_NAME = os.environ.get("PRODUCT_NAME", "PreRun")

PRODUCT_TAGLINE = (
    "Screens stocks on valuation, balance sheet, growth, and price "
    "history. Nothing else."
)

BASE_DIR = Path(__file__).resolve().parent.parent

# Local dev default: a SQLite file next to the project. Production sets
# DATABASE_URL to the Neon Postgres connection string (SPEC §9).
DATABASE_URL = os.environ.get(
    "DATABASE_URL", f"sqlite:///{BASE_DIR / 'prerun.db'}"
)

# Paper portfolio simulation parameters (app/portfolio.py). Simulated
# money only; changing these replays history under the new parameters on
# the next feed/refresh, since the portfolio is a deterministic replay.
def _env_float(name, default, *, minimum, exclusive=False):
    """A PAPER_* amount from the environment, validated at import.

    float() alone accepts "nan"/"inf" and negatives, which would poison
    every replayed balance instead of failing where the typo was made.
    """
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}") from None
    if not math.isfinite(value) or value < minimum \
            or (exclusive and value == minimum):
        bound = f"> {minimum:g}" if exclusive else f">= {minimum:g}"
        raise ValueError(f"{name} must be finite and {bound}, got {raw!r}")
    return value


def _env_int(name, default, *, minimum):
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from None
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {raw!r}")
    return value


PAPER_STARTING_CASH = _env_float("PAPER_STARTING_CASH", 100000.0,
                                 minimum=0.0, exclusive=True)
# Zero is legitimate for these two: it turns that leg of the simulation off.
PAPER_INITIAL_BUY = _env_float("PAPER_INITIAL_BUY", 5000.0, minimum=0.0)
PAPER_WEEKLY_DCA = _env_float("PAPER_WEEKLY_DCA", 1000.0, minimum=0.0)
# Whipsaw smoothing: a held position is sold only after this many
# consecutive evaluated screen days with a real criterion failure.
# Data-gap days neither count toward nor reset the streak.
PAPER_EXIT_CONFIRM_DAYS = _env_int("PAPER_EXIT_CONFIRM_DAYS", 2, minimum=1)

# "Names to Review" watchlist: the legal-pad list from the stock-picker
# who inspired PreRun (transcribed Dec 8, 2026; a few handwriting reads
# are uncertain). Shown against the frozen criteria in a separate view,
# and judged by its own beaten-down rules, which drive a separate paper
# portfolio experiment (app/pad.py). It never affects the pass list,
# ledger, or main paper portfolio. To update the pad, edit this one list.
# A removed name stops being evaluated, so if the experiment holds it,
# that reads as a data gap and the position stays open.
NAMES_TO_REVIEW = [
    "STGW", "PDT", "FT", "PSUS", "PS", "POF", "KIO", "EUV", "MMD",
    "LUXE", "GE", "JPM", "AAPL", "CRWD", "PANW", "NET", "ANET",
    "GRMN", "BOX", "PBH", "QUIK", "GEHC", "ISTR", "MTRX", "LTRX",
    "AMPY", "PXED", "PYPL", "NOV", "CNA", "QXO", "OSCR", "SFD",
    "LNC", "OMCL", "ASTE", "TCBX", "IPI", "INMD", "MOS", "CTVA",
    "LYFT", "MMED", "MUR", "WKC", "SPB", "INVX", "THRM", "MMI",
    "NTGR", "TXO", "ICHR", "PLAB", "ANDE", "ETOR", "HOPE", "XPRO",
    "SMPL", "FOR", "BFST", "COUR", "CLB",
]

# Where the historical screen outputs live (used only by the seed import).
SEED_RESULTS_DIR = os.environ.get(
    "SEED_RESULTS_DIR",
    str(Path.home() / "workspace" / "stock-screener" / "results"),
)
