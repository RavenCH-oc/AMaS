"""Tests for Decimal-only provider usage cost estimates."""

from decimal import Decimal
import unittest

from services.usage.cost_calculator import CostCalculator, ProviderPricing
from services.usage.models import ProviderUsage


def usage(
    *, input_tokens: int | None = 1_000_000, output_tokens: int | None = 1_000_000,
    cached_input_tokens: int | None = None, available: bool = True
) -> ProviderUsage:
    return ProviderUsage(
        provider_name="deepseek",
        model_name="deepseek-v4-pro",
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=None,
        cached_input_tokens=cached_input_tokens,
        image_count=0,
        usage_available=available,
    )


class CostCalculatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.calculator = CostCalculator()
        self.pricing = ProviderPricing(Decimal("1.25"), Decimal("2.50"), Decimal("0.10"))

    def test_calculates_input_and_output_with_decimal_precision(self) -> None:
        self.assertEqual(
            self.calculator.calculate(usage(), self.pricing), Decimal("3.75")
        )
        self.assertEqual(
            self.calculator.calculate(
                usage(input_tokens=1, output_tokens=1), self.pricing
            ),
            Decimal("0.00000375"),
        )

    def test_missing_or_unavailable_usage_has_no_estimate(self) -> None:
        self.assertIsNone(
            self.calculator.calculate(usage(input_tokens=None, output_tokens=1), self.pricing)
        )
        self.assertIsNone(
            self.calculator.calculate(
                usage(input_tokens=None, output_tokens=None, available=False), self.pricing
            )
        )

    def test_zero_pricing_keeps_usage_but_marks_cost_unavailable(self) -> None:
        zero_pricing = ProviderPricing(Decimal("0"), Decimal("0"), None)
        self.assertIsNone(self.calculator.calculate(usage(), zero_pricing))

    def test_cached_tokens_are_not_double_charged(self) -> None:
        # input_tokens is charged normally until provider semantics prove it excludes cache.
        self.assertEqual(
            self.calculator.calculate(
                usage(input_tokens=1_000_000, output_tokens=0, cached_input_tokens=500_000),
                self.pricing,
            ),
            Decimal("1.25"),
        )


if __name__ == "__main__":
    unittest.main()
