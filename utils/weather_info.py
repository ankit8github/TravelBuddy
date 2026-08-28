from datetime import date, datetime, timedelta
from typing import Optional

import requests

# OpenWeather's free-tier /forecast endpoint returns 3-hour steps, up to a
# 5-day horizon (40 entries). This project only ever plans trips within
# that horizon for weather purposes - a longer trip simply has no forecast
# for the extra days (see group_forecast_by_date's `missing_dates`).
FORECAST_STEP_HOURS = 3
FORECAST_MAX_DAYS = 5
FORECAST_MAX_ENTRIES = FORECAST_MAX_DAYS * (24 // FORECAST_STEP_HOURS)  # 40

# --- Temperature unit normalization / validation (P1 fix) ------------------
#
# Root cause of a live-confirmed bug: get_current_weather() below built its
# request WITHOUT `units=metric` (unlike get_forecast_weather(), which
# already set it) - OpenWeather defaults to Kelvin when `units` is omitted.
# The ReAct tool wrapper (Tools/weather_info_Tool.py) then labeled that raw
# Kelvin number as Celsius verbatim, so a real ~26 C day in Goa showed up as
# "299.36°C". Two independent fixes: (1) always request units=metric at the
# source (below), and (2) normalize_temperature_celsius() as a defensive
# backstop that recognizes an unconverted Kelvin reading regardless of WHY
# it happened (a future units regression, an unexpected response shape) and
# corrects it - or, if a value isn't plausible in EITHER unit, returns None
# rather than ever passing a nonsense number downstream. This is plain code,
# not something the final LLM is ever asked to infer or fix.
KELVIN_OFFSET = 273.15
# Lowest/highest surface air temperatures ever reliably recorded on Earth,
# with a little headroom - anything outside this band in EITHER Celsius or
# corrected-from-Kelvin form is treated as not trustworthy, not silently
# clamped or guessed at.
MIN_PLAUSIBLE_CELSIUS = -90.0
MAX_PLAUSIBLE_CELSIUS = 60.0


def normalize_temperature_celsius(raw_temp) -> Optional[float]:
    """Return `raw_temp` as a physically plausible Celsius reading, or None
    if it can't be trusted in either Celsius or Kelvin form. Never guesses
    beyond that one Kelvin-offset correction - a value implausible in both
    units is genuinely bad data, not something to fabricate a fix for."""
    if raw_temp is None or isinstance(raw_temp, bool) or not isinstance(raw_temp, (int, float)):
        return None
    temp = float(raw_temp)
    if MIN_PLAUSIBLE_CELSIUS <= temp <= MAX_PLAUSIBLE_CELSIUS:
        return temp
    kelvin_corrected = temp - KELVIN_OFFSET
    if MIN_PLAUSIBLE_CELSIUS <= kelvin_corrected <= MAX_PLAUSIBLE_CELSIUS:
        return round(kelvin_corrected, 2)
    return None


class WeatherForecastTool:
    def __init__(self, api_key:str):
        self.api_key = api_key
        self.base_url = "https://api.openweathermap.org/data/2.5"

    def get_current_weather(self, place:str):
        """Get current weather of a place.

        Root-cause fix for a live-confirmed bug: this call used to omit
        `units`, so OpenWeather returned Kelvin - and the caller displayed
        that raw number labeled as Celsius (e.g. "299.36°C" for a real
        ~26 C day). `units=metric` here is the fix at the source;
        normalize_temperature_celsius() (used by callers - see
        describe_current_weather() below) is kept as a defensive backstop
        regardless.
        """
        try:
            url = f"{self.base_url}/weather"
            params = {
                "q": place,
                "appid": self.api_key,
                "units": "metric",
            }
            response = requests.get(url, params=params, timeout=10)
            return response.json() if response.status_code == 200 else {}
        except Exception as e:
            raise e

    def get_forecast_weather(self, place: str, days: int = FORECAST_MAX_DAYS):
        """Get weather forecast of a place, covering up to `days` days
        (capped at the free tier's 5-day/40-entry horizon).

        Root-cause fix for a live-confirmed bug: this used to hardcode
        `cnt=10` (10 x 3-hour entries = ~30 hours), and callers took the
        first 5 of those - which, depending on time of day, can ALL fall on
        the same one or two calendar dates. That's not "5 days of weather",
        it's a few hours of the near future, repeated. Now `cnt` is sized to
        actually cover the requested number of days; group_forecast_by_date()
        below is what turns 3-hour steps into one clean entry per calendar
        day.
        """
        try:
            url = f"{self.base_url}/forecast"
            days = max(1, min(days, FORECAST_MAX_DAYS))
            cnt = min(FORECAST_MAX_ENTRIES, days * (24 // FORECAST_STEP_HOURS))
            params = {
                "q": place,
                "appid": self.api_key,
                "cnt": cnt,
                "units": "metric"
            }
            response = requests.get(url, params=params, timeout=10)
            return response.json() if response.status_code == 200 else {}
        except Exception as e:
            raise e


def group_forecast_by_date(forecast_json: dict, expected_dates: list = None) -> dict:
    """Turn OpenWeather's 3-hour-step forecast list into ONE representative
    entry per calendar date - never duplicating a single date to fill gaps.

    Returns {"daily": [{"date": date, "temp": float|None, "description": str}, ...],
             "missing_dates": [date, ...]} - `missing_dates` is only
    populated when `expected_dates` is given, and lists every date in that
    range with NO forecast entry available (e.g. because it's beyond the
    5-day horizon, or the API call failed). Callers must surface
    `missing_dates` explicitly rather than silently presenting a shorter
    forecast as if it were complete.
    """
    entries = (forecast_json or {}).get("list") or []
    by_date: dict = {}
    for item in entries:
        dt_txt = item.get("dt_txt")
        if not dt_txt:
            continue
        try:
            dt = datetime.strptime(dt_txt, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue
        day = dt.date()
        # Prefer the entry closest to local noon as the "representative"
        # reading for that day (more informative than whatever the first
        # 3-hour slot happens to be, e.g. 3am).
        existing = by_date.get(day)
        if existing is None or abs(dt.hour - 12) < abs(existing["_hour"] - 12):
            by_date[day] = {
                "date": day,
                # Every call into this project requests units=metric, so
                # this is normally a no-op pass-through - but never trust
                # that blindly: normalize_temperature_celsius() corrects an
                # unconverted Kelvin reading and nulls out anything
                # implausible in either unit, so a bad raw value can never
                # reach the plan/synthesis payload as a fabricated-looking
                # temperature.
                "temp": normalize_temperature_celsius((item.get("main") or {}).get("temp")),
                "description": ((item.get("weather") or [{}])[0]).get("description", ""),
                "_hour": dt.hour,
            }

    daily = sorted(
        [{"date": v["date"], "temp": v["temp"], "description": v["description"]} for v in by_date.values()],
        key=lambda d: d["date"],
    )

    missing_dates: list[date] = []
    if expected_dates:
        available = {d["date"] for d in daily}
        missing_dates = [d for d in expected_dates if d not in available]

    return {"daily": daily, "missing_dates": missing_dates}


def describe_current_weather(weather_service, place: str) -> str:
    """Plain-code (no LLM) formatting of a current-weather reading, shared
    by BOTH the ReAct tool wrapper (Tools/weather_info_Tool.py) and the
    lightweight direct-weather router (utils/intent_router.py + main.py) -
    one place decides how a reading is presented, so every path gives an
    identical, unit-validated answer. The LLM is never shown the raw
    temperature and never asked to infer or correct its units: by the time
    any caller has a string to work with, normalize_temperature_celsius()
    has already either corrected it or ruled it out.
    """
    weather_data = weather_service.get_current_weather(place)
    if not weather_data:
        return f"Could not fetch weather for {place}"
    raw_temp = (weather_data.get("main") or {}).get("temp")
    temp = normalize_temperature_celsius(raw_temp)
    desc = ((weather_data.get("weather") or [{}])[0]).get("description", "N/A")
    if temp is None:
        return f"Current weather in {place}: temperature reading unavailable (received an implausible value), {desc}"
    return f"Current weather in {place}: {temp}°C, {desc}"