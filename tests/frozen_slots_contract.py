"""Compatibility assertions for frozen slotted dataclass test contracts."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, fields
import unittest


_UNKNOWN_ATTRIBUTE_NAME = "unknown_field_for_contract_test"
_CPYTHON_FROZEN_SLOTS_TYPE_ERROR = (
    "super(type, obj): obj must be an instance or subtype of type"
)


def assert_unknown_attribute_rejected(
    test_case: unittest.TestCase,
    value: object,
) -> None:
    """Assert the frozen-slots boundary without over-specifying CPython's error type."""
    before_values = tuple((field.name, getattr(value, field.name)) for field in fields(value))
    before_hash = hash(value)

    with test_case.assertRaises((FrozenInstanceError, TypeError)) as raised:
        setattr(value, _UNKNOWN_ATTRIBUTE_NAME, "changed")

    if isinstance(raised.exception, TypeError):
        test_case.assertEqual(str(raised.exception), _CPYTHON_FROZEN_SLOTS_TYPE_ERROR)

    first_field = fields(value)[0]
    with test_case.assertRaises(FrozenInstanceError):
        setattr(value, first_field.name, object())

    test_case.assertFalse(hasattr(value, _UNKNOWN_ATTRIBUTE_NAME))
    test_case.assertEqual(
        tuple((field.name, getattr(value, field.name)) for field in fields(value)),
        before_values,
    )
    test_case.assertEqual(hash(value), before_hash)
    test_case.assertTrue(value.__dataclass_params__.frozen)  # type: ignore[attr-defined]
    test_case.assertTrue(hasattr(type(value), "__slots__"))
    test_case.assertFalse(hasattr(value, "__dict__"))
