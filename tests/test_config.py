"""PAPER_* env vars are validated at import (app/config.py).

float()/int() alone accepted "nan"/"inf"/negatives for the paper amounts
(poisoning every replayed balance) and 0/negative exit-confirm days
(silently floored to 1 downstream). Defaults and valid overrides must
behave exactly as before; screen criteria are not involved.
"""
import importlib
import os
import unittest
from unittest import mock

from app import config

PAPER_VARS = ("PAPER_STARTING_CASH", "PAPER_INITIAL_BUY",
              "PAPER_WEEKLY_DCA", "PAPER_EXIT_CONFIRM_DAYS")


class PaperEnv(unittest.TestCase):
    def reload_with(self, **env):
        clean = {k: v for k, v in os.environ.items() if k not in PAPER_VARS}
        with mock.patch.dict(os.environ, {**clean, **env}, clear=True):
            return importlib.reload(config)

    def tearDown(self):
        importlib.reload(config)  # restore the ambient environment's values

    def test_defaults_unchanged(self):
        cfg = self.reload_with()
        self.assertEqual(cfg.PAPER_STARTING_CASH, 100000.0)
        self.assertEqual(cfg.PAPER_INITIAL_BUY, 5000.0)
        self.assertEqual(cfg.PAPER_WEEKLY_DCA, 1000.0)
        self.assertEqual(cfg.PAPER_EXIT_CONFIRM_DAYS, 2)

    def test_valid_overrides_including_zero_legs(self):
        cfg = self.reload_with(PAPER_STARTING_CASH="2500.5",
                               PAPER_INITIAL_BUY="0", PAPER_WEEKLY_DCA="0",
                               PAPER_EXIT_CONFIRM_DAYS="1")
        self.assertEqual(cfg.PAPER_STARTING_CASH, 2500.5)
        self.assertEqual(cfg.PAPER_INITIAL_BUY, 0.0)
        self.assertEqual(cfg.PAPER_WEEKLY_DCA, 0.0)
        self.assertEqual(cfg.PAPER_EXIT_CONFIRM_DAYS, 1)

    def test_bad_amounts_raise_naming_the_variable(self):
        for var, bad in [("PAPER_STARTING_CASH", "nan"),
                         ("PAPER_STARTING_CASH", "inf"),
                         ("PAPER_STARTING_CASH", "0"),
                         ("PAPER_STARTING_CASH", "-100"),
                         ("PAPER_INITIAL_BUY", "-1"),
                         ("PAPER_WEEKLY_DCA", "1e999"),
                         ("PAPER_WEEKLY_DCA", ""),
                         ("PAPER_WEEKLY_DCA", "lots")]:
            with self.assertRaisesRegex(ValueError, var):
                self.reload_with(**{var: bad})

    def test_bad_exit_confirm_days_raise(self):
        for bad in ("0", "-1", "1.5", "two", ""):
            with self.assertRaisesRegex(ValueError, "PAPER_EXIT_CONFIRM_DAYS"):
                self.reload_with(PAPER_EXIT_CONFIRM_DAYS=bad)


if __name__ == "__main__":
    unittest.main()
