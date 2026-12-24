"""Price-only refresh must not write non-finite prices into the ledger.

dropna() removes NaN closes but not inf, and a stored flag price can be
inf/NaN: either would poison current_price/pct_since_flag. _price_update
is the gate; unusable quotes leave the last good values in place.
"""
import math
import unittest

from app.refresh import _price_update


class PriceUpdate(unittest.TestCase):
    def test_valid_quote(self):
        price, pct = _price_update(110.0, 100.0)
        self.assertEqual(price, 110.0)
        self.assertAlmostEqual(pct, 0.1)
        price, pct = _price_update("90", 100)
        self.assertEqual(price, 90.0)
        self.assertAlmostEqual(pct, -0.1)

    def test_non_finite_rejected(self):
        for bad in (math.inf, -math.inf, math.nan):
            self.assertIsNone(_price_update(bad, 100.0))
            self.assertIsNone(_price_update(100.0, bad))

    def test_non_positive_and_garbage_rejected(self):
        for price, flag in [(0.0, 100.0), (-5.0, 100.0), (100.0, 0.0),
                            (100.0, -1.0), (None, 100.0), (100.0, None),
                            ("n/a", 100.0)]:
            self.assertIsNone(_price_update(price, flag))


if __name__ == "__main__":
    unittest.main()
