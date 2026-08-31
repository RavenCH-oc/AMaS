"""Deterministic Decimal-based estimated-cost calculations."""

from dataclasses import dataclass
from decimal import Decimal

from .models import ProviderUsage


MILLION = Decimal("1000000")


@dataclass(frozen=True, slots=True)
class ProviderPricing:
    """Manual per-million-token prices; zero means pricing is not configured."""

    input_per_million_tokens: Decimal
    output_per_million_tokens: Decimal
    cached_input_per_million_tokens: Decimal | None

    def __post_init__(self) -> None:
        for field_name in (
            "input_per_million_tokens",
            "output_per_million_tokens",
            "cached_input_per_million_tokens",
        ):
            value = getattr(self, field_name)
            if value is not None and (
                not isinstance(value, Decimal) or value < Decimal("0")
            ):
                raise ValueError(f"{field_name} must be a non-negative Decimal or None.")

    @property
    def configured(self) -> bool:
        """Whether a non-zero manual price has been supplied."""
        return any(
            value is not None and value > Decimal("0")
            for value in (
                self.input_per_million_tokens,
                self.output_per_million_tokens,
                self.cached_input_per_million_tokens,
            )
        )


class CostCalculator:
    """Calculate estimates strictly from provider-returned token counters.

    Cached-input counters are persisted independently.  Until a provider explicitly
    documents whether ``input_tokens`` excludes cached tokens, this first version
    charges all input tokens at the normal input price and does *not* add a cached
    line item.  This avoids both inventing image tokens and double billing cached
    input tokens.
    """

    def calculate(
        self, usage: ProviderUsage, pricing: ProviderPricing
    ) -> Decimal | None:
        # A zero-valued pricing table means an estimate is unavailable, not that
        # the provider was free.  Reporting "$0" would be materially misleading.
        if not pricing.configured:
            return None
        if not usage.usage_available:
            return None
        if usage.input_tokens is None or usage.output_tokens is None:
            return None
        input_cost = (
            Decimal(usage.input_tokens)
            * pricing.input_per_million_tokens
            / MILLION
        )
        output_cost = (
            Decimal(usage.output_tokens)
            * pricing.output_per_million_tokens
            / MILLION
        )
        return input_cost + output_cost
