"""Apply pending schema migrations. Usage: python -m app.migrate"""

import sys

from . import db


def main():
    applied = db.run_migrations()
    if applied:
        print("Applied migrations:", ", ".join(applied))
    else:
        print("Schema already up to date.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
