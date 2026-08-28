"""Tests for utils/weather_info.py's date-validated forecast grouping (P1).

Root cause of a live-confirmed bug: get_forecast_weather() used to hardcode
cnt=10 (10 x 3-hour steps = ~30 hours) and callers took the first 5 of those
entries as if they were "5 days of weather" - depending on time of day, all
10 entries can fall within 1-2 calendar dates, so the final answer showed
the same date repeated five times. These tests cover group_forecast_by_date()
(the fix: one representative entry per calendar date, with explicit
missing_dates reporting) and get_forecast_weather()'s dynamic `cnt` sizing.
"""

from datetime import date
from unittest.mock import Mock, patch

import pytest

from utils.weather_info import (
    FORECAST_MAX_DAYS,
    FORECAST_MAX_ENTRIES,
    FORECAST_STEP_HOURS,
    WeatherForecastTool,
    describe_current_weather,
    group_forecast_by_date,
    normalize_temperature_celsius,
)


def _entry(dt_txt, temp, description="clear sky"):
    return {"dt_txt": dt_txt, "main": {"temp": temp}, "weather": [{"description": description}]}


# ---------------------------------------------------------------------------
# group_forecast_by_date
# ---------------------------------------------------------------------------

def test_groups_multiple_three_hour_steps_into_one_entry_per_date():
    forecast = {"list": [
        _entry("2026-08-26 00:00:00", 24),
        _entry("2026-08-26 03:00:00", 23),
        _entry("2026-08-26 12:00:00", 30),
        _entry("2026-08-26 21:00:00", 26),
        _entry("2026-08-27 12:00:00", 31),
    ]}
    grouped = group_forecast_by_date(forecast)
    dates = [d["date"] for d in grouped["daily"]]
    assert dates == [date(2026, 8, 26), date(2026, 8, 27)]  # never a duplicated date


def test_prefers_the_entry_closest_to_noon_as_representative():
    forecast = {"list": [
        _entry("2026-08-26 00:00:00", 20, "cold"),
        _entry("2026-08-26 12:00:00", 30, "hot noon"),
        _entry("2026-08-26 15:00:00", 28, "afternoon"),
    ]}
    grouped = group_forecast_by_date(forecast)
    assert len(grouped["daily"]) == 1
    assert grouped["daily"][0]["description"] == "hot noon"
    assert grouped["daily"][0]["temp"] == 30


def test_never_duplicates_a_single_date_to_fill_missing_days():
    # Only one real calendar date of data - must NOT be stretched/repeated
    # to pretend there are 5 days of forecast.
    forecast = {"list": [_entry("2026-08-26 12:00:00", 28)]}
    expected = [date(2026, 8, 26), date(2026, 8, 27), date(2026, 8, 28)]
    grouped = group_forecast_by_date(forecast, expected_dates=expected)
    assert len(grouped["daily"]) == 1
    assert grouped["daily"][0]["date"] == date(2026, 8, 26)


def test_reports_missing_dates_explicitly_rather_than_hiding_the_gap():
    forecast = {"list": [_entry("2026-08-26 12:00:00", 28)]}
    expected = [date(2026, 8, 26), date(2026, 8, 27), date(2026, 8, 28)]
    grouped = group_forecast_by_date(forecast, expected_dates=expected)
    assert grouped["missing_dates"] == [date(2026, 8, 27), date(2026, 8, 28)]


def test_no_missing_dates_when_forecast_fully_covers_the_expected_range():
    forecast = {"list": [_entry("2026-08-26 12:00:00", 28), _entry("2026-08-27 12:00:00", 29)]}
    expected = [date(2026, 8, 26), date(2026, 8, 27)]
    grouped = group_forecast_by_date(forecast, expected_dates=expected)
    assert grouped["missing_dates"] == []


def test_missing_dates_empty_when_expected_dates_not_given():
    forecast = {"list": [_entry("2026-08-26 12:00:00", 28)]}
    grouped = group_forecast_by_date(forecast)
    assert grouped["missing_dates"] == []


def test_handles_empty_or_none_forecast_json_without_crashing():
    assert group_forecast_by_date(None) == {"daily": [], "missing_dates": []}
    assert group_forecast_by_date({}) == {"daily": [], "missing_dates": []}
    assert group_forecast_by_date({"list": []}) == {"daily": [], "missing_dates": []}


def test_skips_entries_with_missing_or_malformed_dt_txt():
    forecast = {"list": [
        {"main": {"temp": 20}, "weather": [{"description": "no dt_txt"}]},
        {"dt_txt": "not-a-date", "main": {"temp": 20}, "weather": [{"description": "bad format"}]},
        _entry("2026-08-26 12:00:00", 28),
    ]}
    grouped = group_forecast_by_date(forecast)
    assert len(grouped["daily"]) == 1
    assert grouped["daily"][0]["date"] == date(2026, 8, 26)


def test_daily_entries_sorted_by_date():
    forecast = {"list": [
        _entry("2026-08-28 12:00:00", 30),
        _entry("2026-08-26 12:00:00", 28),
        _entry("2026-08-27 12:00:00", 29),
    ]}
    grouped = group_forecast_by_date(forecast)
    dates = [d["date"] for d in grouped["daily"]]
    assert dates == sorted(dates)


# ---------------------------------------------------------------------------
# WeatherForecastTool.get_forecast_weather - dynamic `cnt` sizing
# ---------------------------------------------------------------------------

def _mock_response(json_body, status_code=200):
    resp = Mock(status_code=status_code)
    resp.json.return_value = json_body
    return resp


def test_get_forecast_weather_sizes_cnt_to_the_requested_days():
    tool = WeatherForecastTool(api_key="fake-key")
    with patch("utils.weather_info.requests.get", return_value=_mock_response({"list": []})) as mock_get:
        tool.get_forecast_weather("Goa", days=5)
    _, kwargs = mock_get.call_args
    assert kwargs["params"]["cnt"] == 5 * (24 // FORECAST_STEP_HOURS)


def test_get_forecast_weather_caps_cnt_at_the_free_tier_horizon():
    # Requesting more days than OpenWeather's free tier can forecast must
    # not ask for more entries than actually exist (40 max) - the excess
    # days simply show up as missing_dates downstream, never fabricated.
    tool = WeatherForecastTool(api_key="fake-key")
    with patch("utils.weather_info.requests.get", return_value=_mock_response({"list": []})) as mock_get:
        tool.get_forecast_weather("Goa", days=10)
    _, kwargs = mock_get.call_args
    assert kwargs["params"]["cnt"] == FORECAST_MAX_ENTRIES


def test_get_forecast_weather_floors_days_at_one():
    tool = WeatherForecastTool(api_key="fake-key")
    with patch("utils.weather_info.requests.get", return_value=_mock_response({"list": []})) as mock_get:
        tool.get_forecast_weather("Goa", days=0)
    _, kwargs = mock_get.call_args
    assert kwargs["params"]["cnt"] == 1 * (24 // FORECAST_STEP_HOURS)


def test_get_forecast_weather_defaults_to_the_max_forecast_days():
    tool = WeatherForecastTool(api_key="fake-key")
    with patch("utils.weather_info.requests.get", return_value=_mock_response({"list": []})) as mock_get:
        tool.get_forecast_weather("Goa")
    _, kwargs = mock_get.call_args
    assert kwargs["params"]["cnt"] == FORECAST_MAX_DAYS * (24 // FORECAST_STEP_HOURS)


def test_get_forecast_weather_returns_empty_dict_on_non_200():
    tool = WeatherForecastTool(api_key="fake-key")
    with patch("utils.weather_info.requests.get", return_value=_mock_response({}, status_code=404)):
        result = tool.get_forecast_weather("Nowhere", days=3)
    assert result == {}


# ---------------------------------------------------------------------------
# WeatherForecastTool.get_current_weather - units=metric (root cause fix)
# ---------------------------------------------------------------------------

def test_get_current_weather_requests_metric_units():
    # Root-cause fix for a live-confirmed bug: this call used to omit
    # `units` entirely, so OpenWeather returned Kelvin, and the ReAct tool
    # displayed that raw number labeled as Celsius (a real ~26 C day in Goa
    # showed up as "299.36°C"). This is the fix at the source.
    tool = WeatherForecastTool(api_key="fake-key")
    with patch("utils.weather_info.requests.get", return_value=_mock_response({"main": {"temp": 26.2}})) as mock_get:
        tool.get_current_weather("Goa")
    _, kwargs = mock_get.call_args
    assert kwargs["params"]["units"] == "metric"


def test_get_current_weather_returns_empty_dict_on_non_200():
    tool = WeatherForecastTool(api_key="fake-key")
    with patch("utils.weather_info.requests.get", return_value=_mock_response({}, status_code=500)):
        result = tool.get_current_weather("Nowhere")
    assert result == {}


# ---------------------------------------------------------------------------
# normalize_temperature_celsius - unit normalization + plausibility validation
# ---------------------------------------------------------------------------

def test_passes_through_a_plausible_celsius_value_unchanged():
    assert normalize_temperature_celsius(26.2) == 26.2
    assert normalize_temperature_celsius(-15.0) == -15.0
    assert normalize_temperature_celsius(0) == 0.0


def test_corrects_an_unconverted_kelvin_reading():
    # The exact live-confirmed bug value: 299.36 "labeled as Celsius" is
    # actually a real ~26.2 C reading left in Kelvin.
    assert normalize_temperature_celsius(299.36) == pytest.approx(26.21, abs=0.01)


def test_corrects_a_cold_kelvin_reading_too():
    # 253.15 K = -20 C - make sure the correction isn't only tuned for the
    # one reported value.
    assert normalize_temperature_celsius(253.15) == pytest.approx(-20.0, abs=0.01)


def test_returns_none_for_a_value_implausible_in_either_unit():
    assert normalize_temperature_celsius(99999) is None
    assert normalize_temperature_celsius(-500) is None


def test_returns_none_for_missing_or_non_numeric_input():
    assert normalize_temperature_celsius(None) is None
    assert normalize_temperature_celsius("28") is None  # never silently parse a string
    assert normalize_temperature_celsius(True) is None  # bool is technically an int subclass - must not slip through
    assert normalize_temperature_celsius([28]) is None


def test_boundary_values_are_accepted():
    assert normalize_temperature_celsius(60.0) == 60.0
    assert normalize_temperature_celsius(-90.0) == -90.0


# ---------------------------------------------------------------------------
# describe_current_weather - shared, unit-safe formatting
# ---------------------------------------------------------------------------

def test_describe_current_weather_formats_a_normal_reading():
    service = Mock(get_current_weather=Mock(return_value={
        "main": {"temp": 26.2}, "weather": [{"description": "clear sky"}],
    }))
    result = describe_current_weather(service, "Goa")
    assert result == "Current weather in Goa: 26.2°C, clear sky"


def test_describe_current_weather_corrects_an_unconverted_kelvin_value():
    # Defensive backstop: even if a raw Kelvin value somehow still reaches
    # this function (e.g. an old cached response, a future units
    # regression), the LLM must never see "299.36°C" - it's corrected here,
    # in plain code, never left for an LLM to "infer" or "fix".
    service = Mock(get_current_weather=Mock(return_value={
        "main": {"temp": 299.36}, "weather": [{"description": "clear sky"}],
    }))
    result = describe_current_weather(service, "Goa")
    assert "299.36" not in result
    assert "26.21°C" in result


def test_describe_current_weather_reports_unavailable_for_an_implausible_value_rather_than_a_nonsense_number():
    service = Mock(get_current_weather=Mock(return_value={
        "main": {"temp": 999999}, "weather": [{"description": "clear sky"}],
    }))
    result = describe_current_weather(service, "Nowhere")
    assert "999999" not in result
    assert "unavailable" in result.lower()


def test_describe_current_weather_handles_no_data_at_all():
    service = Mock(get_current_weather=Mock(return_value={}))
    result = describe_current_weather(service, "Nowhere")
    assert "Could not fetch weather" in result
