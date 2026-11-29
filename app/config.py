"""App configuration.

The product name lives HERE and nowhere else — renaming the product is a
one-line change (or set the PRODUCT_NAME env var). Everything user-visible
(templates, page titles, health endpoint) reads it from this module.

No secrets are required to boot or serve pages. DATABASE_URL is only read
when the first database touch happens (lazily, per request/job — never at
import or startup; see SPEC §9 rule 1).
"""

import os
from pathlib import Path

# The one and only place the product name is defined.
PRODUCT_NAME = os.environ.get("PRODUCT_NAME", "PreRun")

PRODUCT_TAGLINE = (
    "Metrics-only stock screen — cheap on sales, net cash, growing revenue, "
    "calm chart. Found before they run."
)

BASE_DIR = Path(__file__).resolve().parent.parent

# Local dev default: a SQLite file next to the project. Production sets
# DATABASE_URL to the Neon Postgres connection string (SPEC §9).
DATABASE_URL = os.environ.get(
    "DATABASE_URL", f"sqlite:///{BASE_DIR / 'prerun.db'}"
)

# Where the historical screen outputs live (used only by the seed import).
SEED_RESULTS_DIR = os.environ.get(
    "SEED_RESULTS_DIR",
    str(Path.home() / "workspace" / "stock-screener" / "results"),
)
