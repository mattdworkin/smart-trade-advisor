"""Extract the Dec 8, 2026 pad fixture from the real screen output.

Usage (from the repo root): python -m tests.make_fixture [SCREEN_CSV]

Copies values verbatim; pad names absent from that day's universe are
absent from the fixture too.
"""

import csv
import sys
from pathlib import Path

from app import config

COLUMNS = ["ticker", "price", "ps_ttm", "rev_growth", "ret_6m", "ret_3m"]
OUT = Path(__file__).parent / "fixtures" / "pad_2026-12-08.csv"


def main():
    src = (sys.argv[1] if len(sys.argv) > 1 else
           Path(config.SEED_RESULTS_DIR) / "screen_2026-12-08.csv")
    with open(src, newline="") as f:
        rows = [r for r in csv.DictReader(f)
                if r["ticker"] in config.NAMES_TO_REVIEW]
    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, COLUMNS, extrasaction="ignore",
                           lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["ticker"]))
    print(f"wrote {len(rows)} rows to {OUT}")


if __name__ == "__main__":
    main()
