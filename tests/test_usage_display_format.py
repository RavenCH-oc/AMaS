"""Regression tests for human-facing usage-cost display text."""

from decimal import Decimal
import unittest

from main import _format_usage_cost


class UsageDisplayFormatTests(unittest.TestCase):
    def test_unpriced_usage_is_not_presented_as_zero_cost(self) -> None:
        self.assertEqual(
            _format_usage_cost(Decimal("0"), unknown_count=1, currency="USD"),
            "成本：尚未設定",
        )

    def test_priced_usage_keeps_a_currency_amount(self) -> None:
        self.assertEqual(
            _format_usage_cost(Decimal("0.125"), unknown_count=0, currency="USD"),
            "成本：0.125000 USD",
        )


if __name__ == "__main__":
    unittest.main()
