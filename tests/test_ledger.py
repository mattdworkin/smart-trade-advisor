"""display_reason: exit-reason copy renders threshold values from criteria.

The raw inputs below use the exact formats app/screener.py produces, so
these tests pin the user-visible exit reasons byte-for-byte.

Run: python -m unittest discover -s tests
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ledger import classify, display_reason, normalize_reasons  # noqa: E402


class DisplayReasonTest(unittest.TestCase):
    def test_return_bands(self):
        self.assertEqual(
            display_reason("6M return +45.2% outside [-10%, +30%]"),
            "6M return +45.2%: ran past the +30% cap")
        self.assertEqual(
            display_reason("6M return -12.0% outside [-10%, +30%]"),
            "6M return -12.0%: fell through the -10% floor")
        self.assertEqual(
            display_reason("3M return +25.0% outside [-5%, +20%]"),
            "3M return +25.0%: ran past the +20% cap")
        self.assertEqual(
            display_reason("3M return -6.0% outside [-5%, +20%]"),
            "3M return -6.0%: fell through the -5% floor")

    def test_ps_and_monthly(self):
        self.assertEqual(
            display_reason("P/S 2.50x >= 2.0x"),
            "P/S rose to 2.50x (cap 2.0x)")
        self.assertEqual(
            display_reason("max |monthly| return 18.0% > 15%"),
            "Monthly move 18.0%: over the 15% cap")

    def test_revenue_growth_and_passthrough(self):
        self.assertEqual(
            display_reason("revenue growth -3.1% <= 0%"),
            "Revenue growth turned negative (-3.1%)")
        self.assertEqual(
            display_reason("net debt (cash $0.1B vs debt $0.5B)"),
            "net debt (cash $0.1B vs debt $0.5B)")
        self.assertEqual(display_reason(None), "")


class NormalizeReasonsTest(unittest.TestCase):
    """Malformed fail_reasons must read as a data gap, never a dropout."""

    def test_well_formed_passes_through(self):
        reasons = ["P/S 2.50x >= 2.0x", "P/S unavailable"]
        self.assertEqual(normalize_reasons(reasons), reasons)
        self.assertEqual(classify(reasons),
                         (["P/S 2.50x >= 2.0x"], ["P/S unavailable"]))

    def test_bare_string_is_one_reason_not_characters(self):
        # Iterating the string used to yield single-character "real"
        # failures, turning a data gap into a dropout.
        self.assertEqual(normalize_reasons("P/S unavailable"),
                         ["P/S unavailable"])
        self.assertEqual(classify("P/S unavailable"),
                         ([], ["P/S unavailable"]))
        self.assertEqual(normalize_reasons(""), [])

    def test_malformed_shapes_are_no_recorded_reason(self):
        for bad in (None, 123, 4.5, {"P/S high": True}):
            self.assertEqual(normalize_reasons(bad), [], repr(bad))
            self.assertEqual(classify(bad), ([], []), repr(bad))
        self.assertEqual(
            normalize_reasons([123, None, "P/S high"]), ["P/S high"])


if __name__ == "__main__":
    unittest.main()
