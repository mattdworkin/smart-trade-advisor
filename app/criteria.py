"""Screen criteria — FROZEN at version "v1" (frozen Nov 29, 2026).

These constants are the single source of truth for the screen's criteria.
They are copied verbatim from ~/workspace/stock-screener/screen.py (the
working daily screen) and must not be tuned, loosened, or "improved"
without Matthew's explicit approval. If he ever approves a change, bump
CRITERIA_VERSION and record the change here — historical ledger rows keep
the version that produced them and are never rewritten (SPEC §5.7).
"""

CRITERIA_VERSION = "v1"

# --- Pass criteria (ALL must hold) — verbatim from screen.py ---------------
PS_MAX = 2.0                # price-to-sales (TTM) must be under this
RET_6M_MIN, RET_6M_MAX = -0.10, 0.30
RET_3M_MIN, RET_3M_MAX = -0.05, 0.20
MAX_ABS_MONTHLY = 0.15      # max |monthly return| over last 6 months + partial
LOOKBACK_6M_DAYS = 126      # trading days (~6 months)
LOOKBACK_3M_DAYS = 63       # trading days (~3 months)

# --- Discovery universe — verbatim from screen.py ---------------------------
DISC_MCAP_MIN = 300_000_000       # $300M — small enough to be early,
DISC_MCAP_MAX = 10_000_000_000    # $10B — large enough to be real; NBIS at
                                  # $11 was ~$2.6B, inside this band
DISC_MIN_AVGVOL = 100_000         # 3-month avg daily volume, shares
DISC_EXCHANGES = ["NMS", "NYQ", "ASE", "NGM", "NCM"]  # NASDAQ/NYSE/AMEX
