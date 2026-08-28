"""Unit tests for the deterministic (non-LLM) calculation logic.

These are pure functions/simple wrappers - no LLM involved, no reason for
them to only be exercised indirectly through a live agent run.
"""

from unittest.mock import Mock, patch

import pytest

from utils.expense_calculator import Calculator
from utils.currency_conversion import CurrencyConverter


def test_calculator_multiply():
    assert Calculator.multiply(150.0, 5) == 750.0


def test_calculator_calculate_total():
    assert Calculator.calculate_total(100, 50.5, 25) == 175.5


def test_calculator_daily_budget():
    assert Calculator.calculate_daily_budget(500, 5) == 100
    assert Calculator.calculate_daily_budget(500, 0) == 0  # guarded division by zero


def test_currency_converter_success():
    converter = CurrencyConverter(api_key="fake-key")
    mock_response = Mock(status_code=200)
    mock_response.json.return_value = {"conversion_rates": {"INR": 83.0, "EUR": 0.92}}
    with patch("utils.currency_conversion.requests.get", return_value=mock_response) as mock_get:
        result = converter.convert(100, "USD", "INR")
    assert result == 8300.0
    # Confirms the timeout fix (found during V1 hardening - a stalled call
    # here used to hang the whole request forever) is actually in place.
    _, kwargs = mock_get.call_args
    assert kwargs.get("timeout") == 10


def test_currency_converter_unknown_target_currency():
    converter = CurrencyConverter(api_key="fake-key")
    mock_response = Mock(status_code=200)
    mock_response.json.return_value = {"conversion_rates": {"INR": 83.0}}
    with patch("utils.currency_conversion.requests.get", return_value=mock_response):
        with pytest.raises(ValueError, match="XYZ"):
            converter.convert(100, "USD", "XYZ")


def test_currency_converter_api_failure():
    converter = CurrencyConverter(api_key="fake-key")
    mock_response = Mock(status_code=500)
    mock_response.json.return_value = {"error": "server error"}
    with patch("utils.currency_conversion.requests.get", return_value=mock_response):
        with pytest.raises(Exception):
            converter.convert(100, "USD", "INR")
