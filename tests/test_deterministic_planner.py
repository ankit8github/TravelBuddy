"""Tests for Agent/deterministic_planner.py - the pipeline that replaces
several sequential ReAct tool-calling round trips with one upfront,
concurrent data-gathering pass for a fresh multi-day trip request.

All tests are offline: LLM calls are mocked (Mock objects standing in for
the LangChain runnables extract_trip_request()/synthesize_markdown() call
`.invoke()` on), and tool/service calls use fakes with configurable
behavior rather than real HTTP.

This file covers both the original round-trip-reduction behavior and the
second round of P0/P1 data-quality fixes: destination resolution, weather
date validation, global (whole-itinerary) place-uniqueness, and a
synthesis step that only presents already-correct data.
"""

from datetime import date
from unittest.mock import Mock

import pytest

from Agent.deterministic_planner import (
    MAX_REPLAN_ATTEMPTS,
    build_deterministic_plan,
    build_weather_forecast,
    extract_trip_request,
    gather_trip_data,
    needs_currency_conversion,
    needs_full_planning,
    replan_if_needed,
    resolve_trip_destination,
    synthesize_markdown,
    validate_trip_plan,
)
from schemas.trip import Budget, BudgetStyle, TripDay, TripPlan, TripRequest, TripRequestExtraction
from utils.geocoding import ResolvedDestination

TODAY = date.today()


def make_trip_request(**overrides) -> TripRequest:
    defaults = dict(destination="Goa", duration_days=3, raw_question="Plan a trip to Goa for 3 days")
    defaults.update(overrides)
    return TripRequest(**defaults)


def _gathered(n_attractions=3, n_restaurants=3, n_activities=3, weather_date=None):
    d = weather_date or TODAY
    return {
        "weather": {"list": [{"dt_txt": f"{d.isoformat()} 12:00:00", "main": {"temp": 28}, "weather": [{"description": "clear"}]}]},
        "attractions": [{"name": f"Attraction {i}", "lat": 15.0 + i, "lon": 73.0 + i} for i in range(n_attractions)],
        "restaurants": [{"name": f"Restaurant {i}", "lat": None, "lon": None} for i in range(n_restaurants)],
        "activities": [{"name": f"Activity {i}", "lat": None, "lon": None} for i in range(n_activities)],
        "transportation": [],
        "currency": None,
    }


# ---------------------------------------------------------------------------
# extract_trip_request / needs_full_planning (the router)
# ---------------------------------------------------------------------------

def test_extract_trip_request_returns_the_structured_result():
    llm = Mock()
    llm.invoke.return_value = TripRequestExtraction(destination="Goa", duration_days=5)
    result = extract_trip_request(llm, "Plan a trip to Goa for 5 days")
    assert result.destination == "Goa"
    assert result.duration_days == 5


def test_extract_trip_request_never_raises_on_llm_failure():
    llm = Mock()
    llm.invoke.side_effect = RuntimeError("all providers exhausted")
    result = extract_trip_request(llm, "Plan a trip to Goa for 5 days")
    assert result is None  # caller treats this exactly like "not a fresh trip request"


def test_needs_full_planning_requires_both_destination_and_duration():
    assert needs_full_planning(TripRequestExtraction(destination="Goa", duration_days=5)) is True
    assert needs_full_planning(TripRequestExtraction(destination="Goa", duration_days=None)) is False  # "weather in Goa"
    assert needs_full_planning(TripRequestExtraction(destination=None, duration_days=None)) is False  # follow-up
    assert needs_full_planning(TripRequestExtraction(destination="  ", duration_days=5)) is False
    assert needs_full_planning(None) is False  # extraction call itself failed


# ---------------------------------------------------------------------------
# resolve_trip_destination (P0 fix - see utils/geocoding.py)
# ---------------------------------------------------------------------------

def test_resolve_trip_destination_replaces_raw_text_with_canonical_name():
    geocoder = Mock(search=Mock(return_value=[
        {"formatted": "Goa, India", "country": "India", "lat": 15.3, "lon": 74.1,
         "rank": {"confidence": 0.95}, "place_id": "pid"},
    ]))
    req = make_trip_request(destination="goa")
    resolved_request, resolved, clarification = resolve_trip_destination(geocoder, req)
    assert clarification is None
    assert resolved_request.destination == "Goa, India"
    assert isinstance(resolved, ResolvedDestination)
    assert resolved.country == "India"


def test_resolve_trip_destination_does_not_special_case_gao_or_goa():
    # "Gao" confidently resolves to a real, different place (Mali) - the
    # resolver accepts it as-is rather than "correcting" it to Goa. What
    # matters for this fix is that whatever gets resolved is used
    # consistently downstream, not that typos get silently guessed.
    geocoder = Mock(search=Mock(return_value=[
        {"formatted": "Gao, Mali", "country": "Mali", "lat": 16.27, "lon": -0.04,
         "rank": {"confidence": 0.93}, "place_id": "pid"},
    ]))
    req = make_trip_request(destination="Gao")
    resolved_request, resolved, clarification = resolve_trip_destination(geocoder, req)
    assert clarification is None
    assert resolved_request.destination == "Gao, Mali"


def test_resolve_trip_destination_returns_clarification_text_for_ambiguous_input():
    geocoder = Mock(search=Mock(return_value=[
        {"formatted": "Georgia (country)", "country": "Georgia", "lat": 42.0, "lon": 43.0,
         "rank": {"confidence": 0.9}, "place_id": "a"},
        {"formatted": "Georgia, USA", "country": "United States", "lat": 33.0, "lon": -83.0,
         "rank": {"confidence": 0.88}, "place_id": "b"},
    ]))
    req = make_trip_request(destination="Georgia")
    resolved_request, resolved, clarification = resolve_trip_destination(geocoder, req)
    assert clarification is not None
    assert "Georgia" in clarification


def test_resolve_trip_destination_returns_clarification_for_unresolvable_input():
    geocoder = Mock(search=Mock(return_value=[]))
    req = make_trip_request(destination="Xyzzyplacenotreal")
    resolved_request, resolved, clarification = resolve_trip_destination(geocoder, req)
    assert clarification is not None
    assert "Xyzzyplacenotreal" in clarification


def test_resolve_trip_destination_fails_open_on_geocoder_outage():
    # A geocoding-service failure must not block the request - it degrades
    # to the raw, unresolved text rather than asking the user to clarify
    # something that's actually a different system's outage.
    geocoder = Mock(search=Mock(side_effect=RuntimeError("network error")))
    req = make_trip_request(destination="Goa")
    resolved_request, resolved, clarification = resolve_trip_destination(geocoder, req)
    assert clarification is None
    assert resolved is None
    assert resolved_request.destination == "Goa"


def test_resolve_trip_destination_skips_resolution_when_no_geocoder_available():
    req = make_trip_request(destination="Goa")
    resolved_request, resolved, clarification = resolve_trip_destination(None, req)
    assert clarification is None
    assert resolved is None
    assert resolved_request.destination == "Goa"


# ---------------------------------------------------------------------------
# needs_currency_conversion
# ---------------------------------------------------------------------------

def test_needs_currency_conversion_uses_explicit_target_field():
    req = make_trip_request(target_currency="eur")
    assert needs_currency_conversion(req) == "EUR"


def test_needs_currency_conversion_detects_currency_words_in_question():
    req = make_trip_request(raw_question="Plan a trip to Paris, budget in euros please")
    assert needs_currency_conversion(req) == "EUR"


def test_needs_currency_conversion_detects_iso_codes():
    req = make_trip_request(raw_question="Plan a trip to Tokyo, show costs in JPY")
    assert needs_currency_conversion(req) == "JPY"


def test_needs_currency_conversion_none_when_no_evidence():
    # No currency signal at all - must NOT guess a "local currency" from the
    # destination's country (see the function's own docstring for why).
    req = make_trip_request(destination="Tokyo", raw_question="Plan a trip to Tokyo for 3 days")
    assert needs_currency_conversion(req) is None


# ---------------------------------------------------------------------------
# gather_trip_data - concurrency + per-source failure isolation
# ---------------------------------------------------------------------------

def test_gather_trip_data_runs_all_sources_and_shapes_results():
    weather_service = Mock(get_forecast_weather=Mock(return_value={"list": []}))
    geoapify = Mock(
        search_attractions=Mock(return_value=[{"name": "Fort Aguada", "lat": 15.5, "lon": 73.7}]),
        search_restaurants=Mock(return_value=[{"name": "Mum's Kitchen", "lat": None, "lon": None}]),
        search_activities=Mock(return_value=[]),
        search_transportation=Mock(return_value=[{"name": "Goa Airport Taxi", "lat": None, "lon": None}]),
    )
    tavily = Mock()
    currency = Mock()

    req = make_trip_request()
    result = gather_trip_data(weather_service, geoapify, tavily, currency, req)

    assert result["weather"] == {"list": []}
    assert result["attractions"][0]["name"] == "Fort Aguada"
    assert result["restaurants"][0]["name"] == "Mum's Kitchen"
    # activities came back empty from Geoapify -> Tavily fallback should have been tried
    tavily.tavily_search_activity.assert_called_once_with("Goa")
    currency.convert.assert_not_called()  # no currency signal in the question


def test_gather_trip_data_passes_resolved_coordinates_to_every_geoapify_category():
    # Root-cause fix regression guard: the deterministic pipeline already
    # resolved the destination to coordinates (see resolve_trip_destination)
    # BEFORE gather_trip_data runs - those coordinates must be threaded
    # through to every Geoapify category call so none of them fall back to
    # a redundant (and, for the ReAct-loop-only wrapper, geocode-dependent)
    # per-call resolution. See utils/place_info_search.py's _search().
    weather_service = Mock(get_forecast_weather=Mock(return_value={"list": []}))
    geoapify = Mock(
        search_attractions=Mock(return_value=[]), search_restaurants=Mock(return_value=[]),
        search_activities=Mock(return_value=[]), search_transportation=Mock(return_value=[]),
    )
    tavily = Mock(
        tavily_search_attractions=Mock(return_value=""), tavily_search_restaurants=Mock(return_value=""),
        tavily_search_activity=Mock(return_value=""), tavily_search_transportation=Mock(return_value=""),
    )
    currency = Mock()
    resolved = ResolvedDestination(query="Goa", name="Goa, India", country="India", latitude=15.2993, longitude=74.1240, confidence=0.95)

    gather_trip_data(weather_service, geoapify, tavily, currency, make_trip_request(), resolved_destination=resolved)

    for mock_fn in (geoapify.search_attractions, geoapify.search_restaurants, geoapify.search_activities, geoapify.search_transportation):
        mock_fn.assert_called_once_with("Goa", 15.2993, 74.1240)


def test_gather_trip_data_passes_no_coordinates_when_destination_was_not_resolved():
    # No resolved_destination (e.g. geocoder unavailable/failed) - the
    # search tool itself falls back to resolving coordinates internally
    # (see GeoapifyPlaceSearchTool._resolve_coordinates), so this call site
    # must not fabricate coordinates of its own.
    weather_service = Mock(get_forecast_weather=Mock(return_value={"list": []}))
    geoapify = Mock(
        search_attractions=Mock(return_value=[]), search_restaurants=Mock(return_value=[]),
        search_activities=Mock(return_value=[]), search_transportation=Mock(return_value=[]),
    )
    tavily = Mock(
        tavily_search_attractions=Mock(return_value=""), tavily_search_restaurants=Mock(return_value=""),
        tavily_search_activity=Mock(return_value=""), tavily_search_transportation=Mock(return_value=""),
    )
    currency = Mock()

    gather_trip_data(weather_service, geoapify, tavily, currency, make_trip_request())

    geoapify.search_attractions.assert_called_once_with("Goa", None, None)


def test_gather_trip_data_passes_duration_capped_days_to_weather_service():
    # forecast_days = min(5, max(1, duration_days)) - a longer trip still
    # only asks for the free tier's 5-day horizon, never fabricating past it.
    weather_service = Mock(get_forecast_weather=Mock(return_value={"list": []}))
    geoapify = Mock(
        search_attractions=Mock(return_value=[]), search_restaurants=Mock(return_value=[]),
        search_activities=Mock(return_value=[]), search_transportation=Mock(return_value=[]),
    )
    tavily = Mock(
        tavily_search_attractions=Mock(return_value=""), tavily_search_restaurants=Mock(return_value=""),
        tavily_search_activity=Mock(return_value=""), tavily_search_transportation=Mock(return_value=""),
    )
    currency = Mock()

    gather_trip_data(weather_service, geoapify, tavily, currency, make_trip_request(duration_days=10))
    weather_service.get_forecast_weather.assert_called_once_with("Goa", 5)


def test_gather_trip_data_isolates_a_single_source_failure():
    weather_service = Mock(get_forecast_weather=Mock(side_effect=RuntimeError("openweather down")))
    geoapify = Mock(
        search_attractions=Mock(return_value=[{"name": "Fort Aguada", "lat": 15.5, "lon": 73.7}]),
        search_restaurants=Mock(return_value=[{"name": "Place", "lat": None, "lon": None}]),
        search_activities=Mock(return_value=[{"name": "Activity", "lat": None, "lon": None}]),
        search_transportation=Mock(return_value=[{"name": "Transport", "lat": None, "lon": None}]),
    )
    tavily = Mock()
    currency = Mock()

    result = gather_trip_data(weather_service, geoapify, tavily, currency, make_trip_request())

    assert result["weather"] is None  # failed source degrades to None, doesn't raise
    assert result["attractions"][0]["name"] == "Fort Aguada"  # other sources unaffected


def test_gather_trip_data_fetches_currency_only_when_requested():
    weather_service = Mock(get_forecast_weather=Mock(return_value={}))
    geoapify = Mock(
        search_attractions=Mock(return_value=[]),
        search_restaurants=Mock(return_value=[]),
        search_activities=Mock(return_value=[]),
        search_transportation=Mock(return_value=[]),
    )
    tavily = Mock(
        tavily_search_attractions=Mock(return_value=""),
        tavily_search_restaurants=Mock(return_value=""),
        tavily_search_activity=Mock(return_value=""),
        tavily_search_transportation=Mock(return_value=""),
    )
    currency = Mock(convert=Mock(return_value=91.5))

    req = make_trip_request(target_currency="INR")
    result = gather_trip_data(weather_service, geoapify, tavily, currency, req)

    currency.convert.assert_called_once_with(1.0, "USD", "INR")
    assert result["currency"] == {"target": "INR", "usd_to_target_rate": 91.5}


def test_gather_trip_data_currency_failure_does_not_propagate():
    weather_service = Mock(get_forecast_weather=Mock(return_value={}))
    geoapify = Mock(
        search_attractions=Mock(return_value=[]), search_restaurants=Mock(return_value=[]),
        search_activities=Mock(return_value=[]), search_transportation=Mock(return_value=[]),
    )
    tavily = Mock(
        tavily_search_attractions=Mock(return_value=""), tavily_search_restaurants=Mock(return_value=""),
        tavily_search_activity=Mock(return_value=""), tavily_search_transportation=Mock(return_value=""),
    )
    currency = Mock(convert=Mock(side_effect=ValueError("bad currency")))

    result = gather_trip_data(weather_service, geoapify, tavily, currency, make_trip_request(target_currency="XYZ"))
    assert result["currency"] is None  # failure degrades gracefully, doesn't raise


# ---------------------------------------------------------------------------
# build_weather_forecast (P1 fix - date validation against the trip range)
# ---------------------------------------------------------------------------

def test_build_weather_forecast_keeps_only_dates_within_the_trip_range():
    req = make_trip_request(duration_days=2, start_date=TODAY)
    weather_json = {"list": [
        {"dt_txt": f"{TODAY.isoformat()} 12:00:00", "main": {"temp": 28}, "weather": [{"description": "clear"}]},
        {"dt_txt": "2099-01-01 12:00:00", "main": {"temp": 10}, "weather": [{"description": "far future"}]},
    ]}
    info = build_weather_forecast(weather_json, req)
    dates = [d["date"] for d in info.daily]
    assert dates == [TODAY]  # the far-future entry is outside the requested range, excluded


def test_build_weather_forecast_reports_missing_dates_not_a_duplicate():
    req = make_trip_request(duration_days=3, start_date=TODAY)
    weather_json = {"list": [
        {"dt_txt": f"{TODAY.isoformat()} 12:00:00", "main": {"temp": 28}, "weather": [{"description": "clear"}]},
    ]}
    info = build_weather_forecast(weather_json, req)
    assert len(info.daily) == 1
    assert len(info.missing_dates) == 2  # two of the three requested days have no forecast
    assert len(set(d["date"] for d in info.daily)) == len(info.daily)  # never a duplicated date


def test_build_weather_forecast_handles_no_weather_data_at_all():
    req = make_trip_request(duration_days=2, start_date=TODAY)
    info = build_weather_forecast(None, req)
    assert info.daily == []
    assert len(info.missing_dates) == 2


# ---------------------------------------------------------------------------
# build_deterministic_plan
# ---------------------------------------------------------------------------

def test_build_deterministic_plan_produces_one_day_per_requested_day():
    req = make_trip_request(duration_days=4)
    result = build_deterministic_plan(req, _gathered())
    assert len(result.plan.days) == 4
    assert [d.day_number for d in result.plan.days] == [1, 2, 3, 4]


def test_build_deterministic_plan_never_duplicates_within_a_single_day():
    req = make_trip_request(duration_days=1)
    result = build_deterministic_plan(req, _gathered())
    titles = [a.title.strip().lower() for a in result.plan.days[0].activities]
    assert len(titles) == len(set(titles))


def test_build_deterministic_plan_skips_intraday_duplicate_across_categories():
    # Same place name surfaced by two different Geoapify categories for the
    # same day - must not appear twice within that one day (TripDay's own
    # validator would reject that), so the second occurrence is skipped
    # rather than crashing the whole plan.
    gathered = {
        "weather": None,
        "attractions": [{"name": "Beach Fort", "lat": None, "lon": None}],
        "restaurants": [{"name": "Cafe X", "lat": None, "lon": None}],
        "activities": [{"name": "Beach Fort", "lat": None, "lon": None}],
        "transportation": [],
        "currency": None,
    }
    req = make_trip_request(duration_days=1)
    result = build_deterministic_plan(req, gathered)
    titles = [a.title.strip().lower() for a in result.plan.days[0].activities]
    assert titles.count("beach fort") == 1


def test_build_deterministic_plan_never_reuses_a_place_across_different_days():
    # P1 fix: with only ONE unique live place per category, the OLD behavior
    # wrapped around and repeated it on every day, presenting it as a "new"
    # recommendation each time. The new behavior: use it once, then leave
    # later days without that category rather than disguising a repeat.
    req = make_trip_request(duration_days=5)
    result = build_deterministic_plan(req, _gathered(n_attractions=1, n_restaurants=1, n_activities=1))
    all_titles = [a.title.strip().lower() for d in result.plan.days for a in d.activities]
    assert len(all_titles) == len(set(all_titles))  # every place used at most once in the whole trip


def test_build_deterministic_plan_reports_exhausted_pool_as_a_coverage_note_not_silently():
    req = make_trip_request(duration_days=5)
    result = build_deterministic_plan(req, _gathered(n_attractions=1, n_restaurants=1, n_activities=1))
    assert any("unique live attraction" in note for note in result.coverage_notes)
    # And later days genuinely have fewer activities rather than a repeat.
    activity_counts = [len(d.activities) for d in result.plan.days]
    assert activity_counts[0] == 3  # day 1 gets all three categories
    assert sum(activity_counts) < 3 * 5  # not every day gets all three - pools ran out


def test_build_deterministic_plan_with_zero_live_places_returns_a_plan_with_no_activities_and_says_so():
    # Insufficient-live-data behavior: no live results at all for any
    # category. Must still return a useful (if sparse) plan - never fabricate
    # placeholder places to fill the gap - and must explicitly say why.
    gathered = {
        "weather": {"list": []}, "attractions": [], "restaurants": [], "activities": [],
        "transportation": [], "currency": None,
    }
    req = make_trip_request(duration_days=3)
    result = build_deterministic_plan(req, gathered)
    assert len(result.plan.days) == 3
    assert all(len(d.activities) == 0 for d in result.plan.days)
    assert len(result.coverage_notes) == 3  # one note per empty category
    assert all("No live" in note for note in result.coverage_notes)


def test_build_deterministic_plan_distinguishes_live_from_heuristic_places():
    gathered = _gathered(n_attractions=1, n_restaurants=0, n_activities=0)
    gathered["restaurants"] = [{"name": "Tavily Suggestion", "lat": None, "lon": None, "source": "tavily"}]
    req = make_trip_request(duration_days=1)
    result = build_deterministic_plan(req, gathered)
    notes = {a.place.category: a.notes for a in result.plan.days[0].activities}
    assert "verified via live search" in notes["attraction"]  # from geoapify
    assert "verified via live search" in notes["restaurant"]  # tavily is also a live source


def test_build_deterministic_plan_carries_coordinates_when_available():
    req = make_trip_request(duration_days=1)
    result = build_deterministic_plan(req, _gathered())
    attraction_activities = [a for a in result.plan.days[0].activities if a.place and a.place.category == "attraction"]
    assert attraction_activities
    assert attraction_activities[0].place.has_coordinates is True


def test_build_deterministic_plan_carries_address_through_to_place():
    # New in the Geoapify fix: raw place dicts now carry "address" (see
    # utils/place_info_search.py's GeoapifyPlaceSearchTool._search) - it
    # must survive into the structured Place, since it's the only
    # descriptive field the itinerary-UX template is allowed to show per
    # activity (see prompt_library.SYNTHESIS_SYSTEM_PROMPT).
    gathered = _gathered(n_attractions=1, n_restaurants=0, n_activities=0)
    gathered["attractions"] = [{"name": "Fort Aguada", "lat": 15.5, "lon": 73.7, "address": "Fort Aguada Rd, Goa, India"}]
    req = make_trip_request(duration_days=1)
    result = build_deterministic_plan(req, gathered)
    attraction = next(a for a in result.plan.days[0].activities if a.place and a.place.category == "attraction")
    assert attraction.place.address == "Fort Aguada Rd, Goa, India"


def test_build_deterministic_plan_skips_unnamed_raw_places_rather_than_fabricating_unknown():
    gathered = _gathered(n_attractions=0, n_restaurants=0, n_activities=0)
    gathered["attractions"] = [{"name": "", "lat": 15.5, "lon": 73.7}, {"name": "Fort Aguada", "lat": 15.5, "lon": 73.7}]
    req = make_trip_request(duration_days=1)
    result = build_deterministic_plan(req, gathered)
    titles = [a.title for a in result.plan.days[0].activities]
    assert titles == ["Fort Aguada"]
    assert "Unknown" not in titles


def test_build_deterministic_plan_costs_scale_with_budget_style():
    req_budget = make_trip_request(duration_days=2, budget_style=BudgetStyle.BUDGET)
    req_luxury = make_trip_request(duration_days=2, budget_style=BudgetStyle.LUXURY)
    cheap = build_deterministic_plan(req_budget, _gathered())
    pricey = build_deterministic_plan(req_luxury, _gathered())
    assert pricey.plan.budget.total_estimated > cheap.plan.budget.total_estimated


def test_build_deterministic_plan_marks_costs_as_heuristic_not_live():
    req = make_trip_request(duration_days=1)
    result = build_deterministic_plan(req, _gathered())
    for activity in result.plan.days[0].activities:
        assert activity.source.tool == "heuristic_estimate"
        assert "estimate" in activity.notes


def test_build_deterministic_plan_captures_validated_weather():
    req = make_trip_request(duration_days=1, start_date=TODAY)
    result = build_deterministic_plan(req, _gathered())
    assert result.weather.daily
    assert result.weather.daily[0]["date"] == TODAY
    assert result.weather.missing_dates == []


def test_build_deterministic_plan_carries_resolved_destination_through():
    req = make_trip_request(duration_days=1)
    resolved = ResolvedDestination(query="Goa", name="Goa, India", country="India", latitude=15.3, longitude=74.1, confidence=0.95)
    result = build_deterministic_plan(req, _gathered(), resolved_destination=resolved)
    assert result.resolved_destination is resolved


# ---------------------------------------------------------------------------
# validate_trip_plan
# ---------------------------------------------------------------------------

def test_validate_trip_plan_clean_plan_has_no_issues():
    # duration=1 so the single weather entry in _gathered() (dated TODAY)
    # fully covers the requested range - a longer duration would correctly
    # trigger the missing-weather-dates check exercised separately below.
    req = make_trip_request(duration_days=1, start_date=TODAY)
    result = build_deterministic_plan(req, _gathered())
    issues = validate_trip_plan(req, result)
    assert issues == []


def test_validate_trip_plan_flags_day_count_mismatch():
    req = make_trip_request(duration_days=5)
    result = build_deterministic_plan(req, _gathered())
    # Simulate a mismatch by validating against a request asking for more days than the plan has.
    bad_req = make_trip_request(duration_days=7)
    issues = validate_trip_plan(bad_req, result)
    assert any("day(s)" in i for i in issues)


def test_validate_trip_plan_flags_budget_overage():
    req = make_trip_request(duration_days=3, budget_style=BudgetStyle.LUXURY, budget_limit=10.0)
    result = build_deterministic_plan(req, _gathered())
    issues = validate_trip_plan(req, result)
    assert any("exceeds budget limit" in i for i in issues)


def test_validate_trip_plan_surfaces_coverage_notes_from_the_planning_result():
    req = make_trip_request(duration_days=5)
    result = build_deterministic_plan(req, _gathered(n_attractions=1, n_restaurants=1, n_activities=1))
    issues = validate_trip_plan(req, result)
    assert any("unique live attraction" in i for i in issues)


def test_validate_trip_plan_flags_missing_weather_dates():
    req = make_trip_request(duration_days=3, start_date=TODAY)
    result = build_deterministic_plan(req, _gathered())  # only 1 of 3 requested days has a weather entry
    issues = validate_trip_plan(req, result)
    assert any("weather forecast" in i for i in issues)


def test_validate_trip_plan_never_raises_on_a_hand_built_plan():
    from Agent.deterministic_planner import PlanningResult, WeatherForecastInfo
    req = make_trip_request(duration_days=1)
    plan = TripPlan(request=req, days=[TripDay(day_number=1)], budget=Budget())
    planning_result = PlanningResult(
        plan=plan, weather=WeatherForecastInfo(daily=[], missing_dates=[]),
        currency_info=None, resolved_destination=None, coverage_notes=[],
    )
    issues = validate_trip_plan(req, planning_result)
    assert isinstance(issues, list)


# ---------------------------------------------------------------------------
# replan_if_needed - bounded loop
# ---------------------------------------------------------------------------

def test_replan_if_needed_downgrades_budget_tier_to_fix_overage():
    req = make_trip_request(duration_days=3, budget_style=BudgetStyle.LUXURY, budget_limit=50.0)
    gathered = _gathered()
    result = build_deterministic_plan(req, gathered)
    issues = validate_trip_plan(req, result)
    assert any("exceeds budget limit" in i for i in issues)

    final_result, final_issues = replan_if_needed(req, gathered, result, issues)
    # Should have tried downgrading at least once (luxury -> mid_range -> budget)
    assert final_result.plan.budget.total_estimated <= result.plan.budget.total_estimated


def test_replan_if_needed_is_bounded_and_terminates():
    # An impossibly low budget limit can never be satisfied even at the
    # cheapest tier - this must still terminate, not loop forever.
    req = make_trip_request(duration_days=10, budget_style=BudgetStyle.LUXURY, budget_limit=0.01)
    gathered = _gathered()
    result = build_deterministic_plan(req, gathered)
    issues = validate_trip_plan(req, result)

    call_count = {"n": 0}
    import Agent.deterministic_planner as dp
    original = dp.build_deterministic_plan

    def counting_build(*args, **kwargs):
        call_count["n"] += 1
        return original(*args, **kwargs)

    dp.build_deterministic_plan = counting_build
    try:
        final_result, final_issues = replan_if_needed(req, gathered, result, issues)
    finally:
        dp.build_deterministic_plan = original

    assert call_count["n"] <= MAX_REPLAN_ATTEMPTS
    assert any("exceeds budget limit" in i for i in final_issues)  # never silently "fixed" - still reported


def test_replan_if_needed_does_nothing_when_no_budget_issue():
    req = make_trip_request(duration_days=2, budget_style=BudgetStyle.BUDGET)
    gathered = _gathered()
    result = build_deterministic_plan(req, gathered)
    issues = validate_trip_plan(req, result)
    assert not any("exceeds budget limit" in i for i in issues)

    final_result, final_issues = replan_if_needed(req, gathered, result, issues)
    assert final_result.plan.budget.total_estimated == result.plan.budget.total_estimated
    assert final_issues == issues


def test_replan_if_needed_preserves_resolved_destination_across_attempts():
    req = make_trip_request(duration_days=3, budget_style=BudgetStyle.LUXURY, budget_limit=50.0)
    gathered = _gathered()
    resolved = ResolvedDestination(query="Goa", name="Goa, India", country="India", latitude=15.3, longitude=74.1, confidence=0.95)
    result = build_deterministic_plan(req, gathered, resolved_destination=resolved)
    issues = validate_trip_plan(req, result)
    final_result, _ = replan_if_needed(req, gathered, result, issues)
    assert final_result.resolved_destination is resolved


# ---------------------------------------------------------------------------
# synthesize_markdown - presentation-only final LLM call
# ---------------------------------------------------------------------------

def test_synthesize_markdown_returns_llm_text_on_success():
    req = make_trip_request(duration_days=1)
    result = build_deterministic_plan(req, _gathered())
    llm = Mock()
    llm.invoke.return_value = Mock(content="# Your Goa Trip\n\nEnjoy!")
    answer = synthesize_markdown(llm, req, result, [])
    assert answer == "# Your Goa Trip\n\nEnjoy!"


def test_synthesize_markdown_strips_reasoning_blocks_from_the_llm_response():
    # Final-synthesis output validation: even if a fallback provider without
    # this project's reasoning_format/reasoning settings serves this call and
    # embeds a <think> block, it must never reach the returned answer.
    req = make_trip_request(duration_days=1)
    result = build_deterministic_plan(req, _gathered())
    llm = Mock()
    llm.invoke.return_value = Mock(content="<think>let me think about hotels</think># Your Goa Trip\n\nEnjoy!")
    answer = synthesize_markdown(llm, req, result, [])
    assert "<think>" not in answer
    assert "let me think" not in answer
    assert "# Your Goa Trip" in answer


def test_synthesize_markdown_falls_back_when_response_is_reasoning_only():
    # An entire response that was nothing but reasoning (e.g. truncated by a
    # token limit) must fall back to the plain-code renderer, not return an
    # empty string to the user.
    req = make_trip_request(duration_days=1)
    result = build_deterministic_plan(req, _gathered())
    llm = Mock()
    llm.invoke.return_value = Mock(content="<think>still reasoning about restaurants and never finished")
    answer = synthesize_markdown(llm, req, result, [])
    assert answer.strip()
    assert req.destination in answer


def test_synthesize_markdown_falls_back_to_plain_rendering_on_llm_failure():
    req = make_trip_request(duration_days=1)
    result = build_deterministic_plan(req, _gathered())
    llm = Mock()
    llm.invoke.side_effect = RuntimeError("all providers exhausted")
    answer = synthesize_markdown(llm, req, result, ["some issue"])
    # Falls back to the plain-code renderer - never raises, never returns empty.
    assert answer.strip()
    assert req.destination in answer


def test_synthesize_markdown_falls_back_when_llm_returns_empty_content():
    req = make_trip_request(duration_days=1)
    result = build_deterministic_plan(req, _gathered())
    llm = Mock()
    llm.invoke.return_value = Mock(content="")
    answer = synthesize_markdown(llm, req, result, [])
    assert answer.strip()
    assert req.destination in answer


def test_synthesize_markdown_never_asks_the_llm_to_fix_data_only_present_it():
    # The payload sent to the LLM must already be fully correct/labeled -
    # this test locks in that the JSON handed over carries the validated
    # fields (live-vs-estimate flags, missing weather dates) rather than
    # raw/malformed data for the model to "fix".
    req = make_trip_request(duration_days=3, start_date=TODAY)
    result = build_deterministic_plan(req, _gathered())
    llm = Mock()
    llm.invoke.return_value = Mock(content="# Trip")
    synthesize_markdown(llm, req, result, ["some limitation"])

    sent_message = llm.invoke.call_args[0][0][1]
    payload_text = sent_message.content
    assert "place_verified_via_live_search" in payload_text
    assert "cost_is_estimate" in payload_text
    assert "missing_dates" in payload_text
    assert "known_limitations" in payload_text


def test_synthesis_payload_includes_address_so_the_llm_has_real_content_to_show():
    # Itinerary-UX fix: the strict per-activity template
    # (SYNTHESIS_SYSTEM_PROMPT) is only allowed to show a place's real
    # `address` field under its title - never invented descriptive prose.
    # That means the payload must actually carry it.
    gathered = _gathered(n_attractions=1, n_restaurants=0, n_activities=0)
    gathered["attractions"] = [{"name": "Fort Aguada", "lat": 15.5, "lon": 73.7, "address": "Fort Aguada Rd, Goa, India"}]
    req = make_trip_request(duration_days=1)
    result = build_deterministic_plan(req, gathered)
    llm = Mock()
    llm.invoke.return_value = Mock(content="# Trip")
    synthesize_markdown(llm, req, result, [])

    sent_message = llm.invoke.call_args[0][0][1]
    assert "Fort Aguada Rd, Goa, India" in sent_message.content
    assert '"address"' in sent_message.content


# ---------------------------------------------------------------------------
# _plan_to_markdown - the plain-code fallback renderer, used when every LLM
# provider fails - itinerary-UX fix requires this to match the SAME concise,
# per-category template as the LLM path (not the old giant-paragraph/
# unstructured shape), so a fallback never LOOKS like a degraded response.
# ---------------------------------------------------------------------------

def test_plan_to_markdown_fallback_uses_the_concise_per_category_template():
    req = make_trip_request(duration_days=1)
    result = build_deterministic_plan(req, _gathered(n_attractions=1, n_restaurants=1, n_activities=1))
    llm = Mock()
    llm.invoke.side_effect = RuntimeError("all providers exhausted")
    answer = synthesize_markdown(llm, req, result, [])

    assert "### 📍 Attraction" in answer
    assert "### 🍽️ Food" in answer
    assert "### 🎯 Activity" in answer
    assert "**Estimated day cost:**" in answer
    assert "**Estimated total cost:**" in answer


def test_plan_to_markdown_fallback_never_leaks_raw_json_or_think_tags():
    req = make_trip_request(duration_days=2)
    result = build_deterministic_plan(req, _gathered())
    llm = Mock()
    llm.invoke.side_effect = RuntimeError("all providers exhausted")
    answer = synthesize_markdown(llm, req, result, ["some limitation"])

    assert "<think>" not in answer
    assert '{"' not in answer  # no raw JSON payload leaking into user-facing text
    assert "place_verified_via_live_search" not in answer  # internal field name, not user-facing prose
    assert "**Notes:**" in answer  # limitations surfaced concisely, not as a raw list dump


def test_plan_to_markdown_fallback_says_no_recommendation_for_an_empty_day_without_inventing_one():
    gathered = {
        "weather": {"list": []}, "attractions": [], "restaurants": [], "activities": [],
        "transportation": [], "currency": None,
    }
    req = make_trip_request(duration_days=1)
    result = build_deterministic_plan(req, gathered)
    llm = Mock()
    llm.invoke.side_effect = RuntimeError("all providers exhausted")
    answer = synthesize_markdown(llm, req, result, [])
    assert "No live recommendation available for this day." in answer
