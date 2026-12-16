import math

import pytest

from mcp_server.tools.calculator import calculate


@pytest.mark.parametrize(
    ("a", "b", "operation", "expected"),
    [
        (12, 5, "add", 17),
        (12, 5, "subtract", 7),
        (12, 5, "multiply", 60),
        (12, 5, "divide", 2.4),
    ],
)
def test_calculate_supports_arithmetic_operations(a, b, operation, expected):
    assert calculate(a, b, operation) == pytest.approx(expected)


def test_calculate_rejects_division_by_zero():
    with pytest.raises(ZeroDivisionError, match="zéro"):
        calculate(10, 0, "divide")


def test_calculate_rejects_unknown_operation():
    with pytest.raises(ValueError, match="pas prise en charge"):
        calculate(10, 2, "power")


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, True, "10"])
def test_calculate_rejects_invalid_numbers(value):
    with pytest.raises((TypeError, ValueError)):
        calculate(value, 2, "add")


def test_calculate_rejects_non_finite_result():
    with pytest.raises(ValueError, match="limites autorisées"):
        calculate(1e308, 1e308, "multiply")
