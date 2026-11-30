"""One-shot local setup: migrations + seed import.

Usage: python -m app.initdb [--force]
"""

import sys

from . import db
from .seed import main as seed_main


def main():
    db.run_migrations()
    print("Migrations applied.")
    if "--force" not in sys.argv:
        sys.argv.append("--force")
    return seed_main()


if __name__ == "__main__":
    sys.exit(main())
