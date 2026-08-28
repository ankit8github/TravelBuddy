"""Deterministic pre-fetch + planning pipeline for fresh, multi-day trip
requests - the fix for a live-confirmed bug, not a speculative rewrite.

Background: a real 5-day Goa itinerary request on Groq's free tier took 5
sequential ReAct tool-calling round trips and hit 429 (TPM rate limit) on 4
of them, recovering only via the Groq client's own retry/backoff and taking
~57 seconds end to end. An earlier fix (context trimming, see
Agent/Agentic_Workflow.py) reduced the SIZE of each round trip but not the
NUMBER of them - and round-trip count times a fixed per-call overhead is
what was actually exhausting the TPM budget. This module removes the
unnecessary round trips instead of shrinking them, for the one request
shape that has them: a fresh, self-contained "plan me a multi-day trip"
message.

A second round of fixes (data-quality bugs found once the above was live)
added:
  - destination resolution (utils/geocoding.py) - one canonical place per
    request instead of raw, unvalidated text reaching every tool call
    independently;
  - real weather date coverage (utils/weather_info.group_forecast_by_date) -
    one entry per calendar day, never a duplicated date;
  - global place-uniqueness in the planner - a place is never assigned
    twice across the whole itinerary; when a category runs out of live
    results, that day just has fewer activities, with the gap reported
    explicitly, rather than a disguised repeat.

Pipeline (see main.py._try_deterministic_pipeline for how these compose):
  1. extract_trip_request()      - ONE LLM call, structured output only
  2. needs_full_planning()       - plain code, routing (see
                                    TripRequestExtraction's docstring)
  3. resolve_trip_destination()  - plain code + one geocoding HTTP call,
                                    may short-circuit with a clarification
  4. gather_trip_data()          - concurrent, tool-only, no LLM
  5. build_deterministic_plan()  - plain code, no LLM
  6. validate_trip_plan()        - plain code, no LLM
  7. replan_if_needed()          - plain code, bounded loop, no LLM
  8. synthesize_markdown()       - ONE LLM call, presentation only, no
                                    tools bound - never asked to fix data

A message that doesn't qualify at step 2, or that hits any unhandled error
at any later step, falls back to the existing ReAct agent unchanged - this
pipeline is additive, never a replacement for the working path it sits in
front of.
"""

from __future__ import annotations

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Optional

from langchain_core.messages import HumanMessage

from prompt_library.prompt import EXTRACTION_SYSTEM_PROMPT, SYNTHESIS_SYSTEM_PROMPT
from schemas.trip import (
    Activity,
    Budget,
    BudgetStyle,
    CurrencyConversion,
    DailyWeather,
    Place,
    Source,
    TripDay,
    TripPlan,
    TripRequest,
    TripRequestExtraction,
    TripWeather,
)
from utils.expense_calculator import Calculator
from utils.geocoding import DestinationClarificationNeeded, ResolvedDestination, clarification_message, resolve_destination
from utils.instrumentation import current_metrics
from utils.redaction import redact_secrets
from utils.text import extract_text, strip_reasoning_blocks
from utils.weather_info import group_forecast_by_date

logger = logging.getLogger("travelbuddy")

# Bounded on purpose - see replan_if_needed(). This pipeline must never loop
# unboundedly, per this project's own engineering rules.
MAX_REPLAN_ATTEMPTS = 2

# Heuristic, clearly-labeled cost bands by budget style (USD). These are NOT
# live prices - Geoapify's free Places API returns names/coordinates, not
# pricing - and inventing per-place prices would be exactly the kind of
# fabricated number this project explicitly refuses to produce. Every
# Activity built from these carries Source(tool="heuristic_estimate", ...)
# for its COST specifically (the place name/coordinates carry their own,
# separate Source - see Place.source - so a live place with an estimated
# cost is never conflated with a fully-invented one).
HOTEL_RATE_PER_NIGHT_USD = {BudgetStyle.BUDGET: 30.0, BudgetStyle.MID_RANGE: 80.0, BudgetStyle.LUXURY: 200.0}
ACTIVITY_COST_ESTIMATE_USD = {BudgetStyle.BUDGET: 8.0, BudgetStyle.MID_RANGE: 20.0, BudgetStyle.LUXURY: 50.0}
MEAL_COST_ESTIMATE_USD = {BudgetStyle.BUDGET: 6.0, BudgetStyle.MID_RANGE: 15.0, BudgetStyle.LUXURY: 40.0}
DEFAULT_BUDGET_STYLE = BudgetStyle.MID_RANGE

_DOWNGRADE_TIER = {BudgetStyle.LUXURY: BudgetStyle.MID_RANGE, BudgetStyle.MID_RANGE: BudgetStyle.BUDGET}

# A place's Source.tool value when it came from a real API call, as opposed
# to "heuristic_estimate" (a cost guess) or anything else. Used to label
# each activity as verified-live vs not in the final answer, rather than
# presenting every recommendation with the same confidence.
_LIVE_PLACE_SOURCES = {"geoapify", "tavily"}


@dataclass
class WeatherForecastInfo:
    """Real, date-validated forecast coverage for a trip - never a
    duplicated date standing in for a missing one. `daily` holds only
    dates that both (a) OpenWeather actually returned and (b) fall within
    the trip's requested date range; `missing_dates` lists every requested
    date with NO forecast available (commonly because OpenWeather's free
    tier only forecasts 5 days out), for explicit reporting rather than
    silent gaps."""

    daily: list  # [{"date": date, "temp": float | None, "description": str}]
    missing_dates: list  # [date, ...]


@dataclass
class PlanningResult:
    """A TripPlan plus the extra context synthesize_markdown() needs that
    doesn't belong as a permanent TripPlan schema field."""

    plan: TripPlan
    weather: WeatherForecastInfo
    currency_info: Optional[dict]
    resolved_destination: Optional[ResolvedDestination]
    coverage_notes: list  # human-readable gaps in live data - see build_deterministic_plan


# ---------------------------------------------------------------------------
# Step 1-2: structured extraction + routing
# ---------------------------------------------------------------------------

def extract_trip_request(extraction_llm, question: str) -> Optional[TripRequestExtraction]:
    """One LLM call: does this single message (no conversation history)
    describe a fresh trip request? Never raises - any failure here (a
    provider error surviving the whole fallback chain, a malformed
    response) is treated exactly like "not a fresh trip request", so a
    flaky extraction call can only ever cost one wasted LLM call, never
    block a real request.
    """
    m = current_metrics()
    try:
        if m is not None:
            m.llm_calls += 1
        result = extraction_llm.invoke([EXTRACTION_SYSTEM_PROMPT, HumanMessage(content=question)])
        if isinstance(result, TripRequestExtraction):
            return result
        # with_structured_output(method="function_calling", include_raw=False)
        # - the defaults used when this runnable was built - should always
        # return the Pydantic instance directly. This branch is defensive,
        # not the expected path.
        return TripRequestExtraction.model_validate(result)
    except Exception as e:
        logger.warning("Structured trip-request extraction failed, falling back to ReAct agent: %s", redact_secrets(str(e)))
        return None


def needs_full_planning(extraction: Optional[TripRequestExtraction]) -> bool:
    """A message only qualifies for the deterministic pipeline when BOTH
    destination and duration_days came back populated. See
    TripRequestExtraction's docstring (schemas/trip.py) for why that bar
    correctly excludes both follow-ups ("make day 3 cheaper" - neither
    field present) and simple single-fact questions ("weather in Goa" -
    destination only)."""
    if extraction is None:
        return False
    return bool(extraction.destination and extraction.destination.strip()) and extraction.duration_days is not None


# ---------------------------------------------------------------------------
# Step 3: destination resolution (P0 fix - see utils/geocoding.py)
# ---------------------------------------------------------------------------

def resolve_trip_destination(geocoder, trip_request: TripRequest):
    """Resolve the raw destination text to ONE canonical place before any
    downstream tool call touches it, so weather/places calls and the final
    answer are all guaranteed to describe the exact same location - not
    independently-interpreted text that could silently drift apart.

    Returns a 3-tuple (trip_request, resolved, clarification):
      - clarification is not None: the destination needs disambiguation
        or couldn't be found - the caller should return this text directly
        as the final answer WITHOUT proceeding to data-gathering/planning.
      - Otherwise: `trip_request` (destination replaced with the canonical
        resolved name when resolution succeeded) and `resolved` (the full
        ResolvedDestination, or None if geocoding is unavailable/skipped -
        in which case the ORIGINAL raw destination text is used unchanged,
        same as before this fix existed) are what every downstream step
        should use.

    Never raises. A geocoding-service failure (network error, timeout) is
    NOT treated as "ask the user" - it degrades to using the raw text, on
    the reasoning that failing open (plan with unverified text, like this
    project always did before) is better than blocking an unrelated
    request on an unrelated outage.
    """
    if geocoder is None:
        return trip_request, None, None

    result = resolve_destination(geocoder, trip_request.destination)

    if isinstance(result, DestinationClarificationNeeded):
        if result.reason == "lookup_failed":
            logger.warning(
                "Destination geocoding unavailable, proceeding with raw text %r", trip_request.destination,
            )
            return trip_request, None, None
        return trip_request, None, clarification_message(result)

    resolved_request = trip_request.model_copy(update={"destination": result.name})
    return resolved_request, result, None


# ---------------------------------------------------------------------------
# Currency: only fetched on real evidence of need, never guessed from geography
# ---------------------------------------------------------------------------

_CURRENCY_WORDS = {
    "dollars": "USD", "dollar": "USD",
    "euros": "EUR", "euro": "EUR",
    "rupees": "INR", "rupee": "INR",
    "pounds": "GBP", "pound": "GBP",
    "yen": "JPY",
}
_ISO_CODE_RE = re.compile(r"\b(EUR|INR|GBP|JPY|AUD|CAD|CHF|CNY|SGD|AED)\b", re.IGNORECASE)


def needs_currency_conversion(trip_request: TripRequest) -> Optional[str]:
    """Only ask for a currency conversion when there's real evidence the
    user wants one: an explicit target_currency from extraction, or an
    explicit currency word/ISO code in their own question. Deliberately
    does NOT infer a "local currency" from the destination's country - that
    would need a destination -> currency lookup table this project doesn't
    have and shouldn't fabricate, and this whole restructuring exists to
    remove unnecessary calls, not add a new one back by default."""
    if trip_request.target_currency:
        return trip_request.target_currency.upper()
    text = trip_request.raw_question.lower()
    for word, code in _CURRENCY_WORDS.items():
        if re.search(rf"\b{re.escape(word)}\b", text):
            return code
    match = _ISO_CODE_RE.search(trip_request.raw_question)
    if match:
        return match.group(1).upper()
    return None


# ---------------------------------------------------------------------------
# Step 4: concurrent, independent tool execution outside the ReAct loop
# ---------------------------------------------------------------------------

def gather_trip_data(
    weather_service, geoapify_search, tavily_search, currency_service, trip_request: TripRequest,
    resolved_destination: Optional[ResolvedDestination] = None,
) -> dict:
    """Run every independent data source a fresh plan needs, concurrently
    where safe. Each source is isolated so one failure degrades only that
    piece of data (logged, empty result) rather than failing the whole
    request - the same spirit as the existing per-tool try/except in
    Tools/place_search_Tool.py, just running outside the LLM's decision loop
    instead of inside it.

    `trip_request.destination` is used as-is for every call - by the time
    this runs, resolve_trip_destination() has already replaced it with the
    canonical resolved name, so every call below queries the exact same
    place, not independently-typed text.

    `resolved_destination`, when given, supplies real coordinates to every
    Geoapify Places call (see utils.place_info_search.GeoapifyPlaceSearchTool
    - the Places API has no free-text location parameter, it needs a
    coordinate-based spatial filter). Passing coordinates here means all
    four categories search from the exact same point AND skips a redundant
    geocoding call the search tool would otherwise make internally for each
    one; when omitted (geocoder unavailable - see resolve_trip_destination),
    the search tool falls back to resolving coordinates itself per call.

    Returns a dict: {"weather": <raw OpenWeather forecast JSON or None>,
    "attractions"/"restaurants"/"activities"/"transportation": <list of
    {"name","lat","lon","address","category","source"} dicts>,
    "currency": {"target","usd_to_target_rate"} or None}.
    """
    m = current_metrics()
    place = trip_request.destination
    lat = resolved_destination.latitude if resolved_destination else None
    lon = resolved_destination.longitude if resolved_destination else None
    forecast_days = min(5, max(1, trip_request.duration_days or 1))
    results: dict = {
        "weather": None, "attractions": [], "restaurants": [], "activities": [], "transportation": [],
        "currency": None,
    }

    geoapify_categories = {
        "attractions": geoapify_search.search_attractions,
        "restaurants": geoapify_search.search_restaurants,
        "activities": geoapify_search.search_activities,
        "transportation": geoapify_search.search_transportation,
    }

    def _call(fn, *args):
        if m is not None:
            m.tool_calls += 1
        return fn(*args)

    with ThreadPoolExecutor(max_workers=1 + len(geoapify_categories)) as executor:
        future_map = {
            executor.submit(_call, weather_service.get_forecast_weather, place, forecast_days): ("weather", None),
        }
        for key, fn in geoapify_categories.items():
            future_map[executor.submit(_call, fn, place, lat, lon)] = ("geoapify", key)

        for future in as_completed(future_map):
            kind, key = future_map[future]
            try:
                value = future.result()
            except Exception as e:
                logger.warning("Pre-fetch failed for %s: %s", key or "weather", redact_secrets(str(e)))
                continue
            if kind == "weather":
                results["weather"] = value
            else:
                results[key] = value or []

    # Tavily fallback only for whichever categories came back empty - run
    # sequentially rather than concurrently: Geoapify succeeding is the
    # common case, so this path is rarely taken and doesn't need a second
    # concurrent batch's extra complexity.
    tavily_fallback_fns = {
        "attractions": tavily_search.tavily_search_attractions,
        "restaurants": tavily_search.tavily_search_restaurants,
        "activities": tavily_search.tavily_search_activity,
        "transportation": tavily_search.tavily_search_transportation,
    }
    for key, fn in tavily_fallback_fns.items():
        if results[key]:
            continue
        try:
            fallback = _call(fn, place)
            if fallback:
                results[key] = [{"name": str(fallback), "lat": None, "lon": None, "source": "tavily"}]
        except Exception as e:
            logger.warning("Tavily fallback also failed for %s: %s", key, redact_secrets(str(e)))

    currency_code = needs_currency_conversion(trip_request)
    if currency_code and currency_code != "USD":
        try:
            rate = _call(currency_service.convert, 1.0, "USD", currency_code)
            results["currency"] = {"target": currency_code, "usd_to_target_rate": rate}
        except Exception as e:
            logger.warning("Currency conversion pre-fetch failed for %s: %s", currency_code, redact_secrets(str(e)))

    return results


# ---------------------------------------------------------------------------
# Step 5: deterministic planning (no LLM)
# ---------------------------------------------------------------------------

def _expected_trip_dates(trip_request: TripRequest) -> list:
    """The calendar dates this trip covers, for weather-validation purposes.
    When the user didn't give an explicit start_date (the common case -
    "5 days" with no calendar date), the trip is assumed to start today,
    which is the only assumption that makes "is this forecast actually for
    my trip" a checkable question at all."""
    start = trip_request.start_date or date.today()
    duration = trip_request.duration_days or 1
    return [start + timedelta(days=i) for i in range(duration)]


def build_weather_forecast(weather_json: Optional[dict], trip_request: TripRequest) -> WeatherForecastInfo:
    """Validate the raw forecast against the trip's actual requested date
    range - P1 fix for a live-confirmed bug where the same one or two
    calendar dates were shown five times over, mislabeled as five distinct
    forecast days. Only dates that are BOTH present in the forecast AND
    within the requested range are kept; everything else is reported as
    missing, never silently duplicated to fill the gap."""
    expected = _expected_trip_dates(trip_request)
    grouped = group_forecast_by_date(weather_json, expected_dates=expected)
    expected_set = set(expected)
    daily_in_range = [d for d in grouped["daily"] if d["date"] in expected_set]
    return WeatherForecastInfo(daily=daily_in_range, missing_dates=grouped["missing_dates"])


def _places_from_raw(raw_places: list, category: str) -> list[Place]:
    """`category` here is this project's own coarse bucket
    ("attraction"/"restaurant"/"activity" - see build_deterministic_plan's
    `pools`), used for cost-table selection and meal filtering
    (TripPlan.all_meals) - NOT the raw, granular Geoapify category string
    (e.g. "tourism.sights"), which isn't otherwise used downstream and
    isn't stored separately to avoid two competing notions of "category"
    on the same object.

    A raw item with no name is skipped rather than shown as a fabricated
    "Unknown" place - this can only happen for a hand-built/malformed
    input in practice, since utils.place_info_search.GeoapifyPlaceSearchTool
    already filters out unnamed Geoapify features at the source and the
    Tavily fallback always supplies a real string.
    """
    places = []
    for item in raw_places:
        if isinstance(item, dict):
            name = item.get("name")
            if not name:
                continue
            lat, lon = item.get("lat"), item.get("lon")
            address = item.get("address")
            source_tool = item.get("source", "geoapify")
        else:
            name, lat, lon, address, source_tool = str(item), None, None, None, "geoapify"
            if not name:
                continue
        places.append(Place(
            name=name, category=category, latitude=lat, longitude=lon, address=address,
            source=Source(tool=source_tool, query=category),
        ))
    return places


def build_deterministic_plan(
    trip_request: TripRequest, gathered: dict, budget_style: Optional[BudgetStyle] = None,
    resolved_destination: Optional[ResolvedDestination] = None, session_id: Optional[str] = None,
) -> PlanningResult:
    """Assign gathered places across the requested number of days with no
    LLM involvement, using clearly-labeled heuristic cost bands.

    Uniqueness is tracked GLOBALLY across the whole itinerary, not per day:
    once a real place has been used anywhere in the trip, it is never
    assigned again. P1 fix for a live-confirmed bug where a short live
    result list wrapped around across days, presenting the SAME place on
    day 4 as if it were a new recommendation. When a category's live
    results run out, later days simply get no activity for that category -
    the gap is recorded in the returned PlanningResult.coverage_notes for
    honest reporting, never papered over with a repeat.
    """
    style = budget_style or trip_request.budget_style or DEFAULT_BUDGET_STYLE
    duration = trip_request.duration_days or 1

    pools = {
        "attraction": (_places_from_raw(gathered.get("attractions") or [], "attraction"), ACTIVITY_COST_ESTIMATE_USD),
        "meal": (_places_from_raw(gathered.get("restaurants") or [], "restaurant"), MEAL_COST_ESTIMATE_USD),
        "activity": (_places_from_raw(gathered.get("activities") or [], "activity"), ACTIVITY_COST_ESTIMATE_USD),
    }

    used_names: set[str] = set()
    exhausted_categories: set[str] = set()
    empty_categories = {label for label, (pool, _cost) in pools.items() if not pool}

    days = []
    sources: list[Source] = []
    for day_number in range(1, duration + 1):
        day_activities = []
        for label, (pool, cost_table) in pools.items():
            candidate = next((p for p in pool if p.name.strip().lower() not in used_names), None)
            if candidate is None:
                if pool:  # the pool had entries, but every one is already used elsewhere in the trip
                    exhausted_categories.add(label)
                continue  # no NEW live place available - skip rather than repeat one
            used_names.add(candidate.name.strip().lower())
            is_live = bool(candidate.source and candidate.source.tool in _LIVE_PLACE_SOURCES)
            cost = cost_table.get(style, cost_table[DEFAULT_BUDGET_STYLE])
            provenance = "verified via live search" if is_live else "suggested pick"
            day_activities.append(Activity(
                title=candidate.name,
                place=candidate,
                estimated_cost=cost,
                currency="USD",
                notes=f"{label.capitalize()} pick ({provenance}; cost is an estimate, not a live price)",
                source=Source(tool="heuristic_estimate", query=f"{label} cost for {style.value}"),
            ))
            if candidate.source:
                sources.append(candidate.source)
        days.append(TripDay(day_number=day_number, activities=day_activities))

    coverage_notes: list[str] = []
    for label in ("attraction", "meal", "activity"):
        if label in empty_categories:
            coverage_notes.append(
                f"No live {label} data was found for {trip_request.destination} - none included in this plan."
            )
        elif label in exhausted_categories:
            unique_count = len(pools[label][0])
            coverage_notes.append(
                f"Only {unique_count} unique live {label} result(s) were found for {trip_request.destination} - "
                f"some day(s) have no {label} recommendation rather than repeating one that's already in the plan."
            )

    hotel_cost = Calculator.multiply(HOTEL_RATE_PER_NIGHT_USD.get(style, HOTEL_RATE_PER_NIGHT_USD[DEFAULT_BUDGET_STYLE]), duration)
    activity_costs = [a.estimated_cost or 0 for d in days for a in d.activities]
    activity_total = Calculator.calculate_total(*activity_costs) if activity_costs else 0.0
    total_cost = Calculator.calculate_total(hotel_cost, activity_total)
    daily_average = Calculator.calculate_daily_budget(total_cost, duration)

    budget = Budget(
        currency="USD",
        total_estimated=total_cost,
        daily_average=daily_average,
        breakdown={"accommodation": hotel_cost, "activities_and_food": activity_total},
        user_budget_limit=trip_request.budget_limit,
    )

    weather = build_weather_forecast(gathered.get("weather"), trip_request)
    if weather.daily:
        sources.append(Source(tool="openweather", query=trip_request.destination))

    currency_info = gathered.get("currency")

    # Everything below is the canonical-TripPlan milestone's fix: fold the
    # data that used to live ONLY in this function's ephemeral
    # PlanningResult wrapper (weather, resolved destination, currency)
    # directly onto the TripPlan itself, so a plan that gets persisted (see
    # repositories/trip_plan_repository.py) and loaded back later is fully
    # self-contained - a caller reading a TripPlan out of storage should
    # never need a PlanningResult it no longer has. PlanningResult keeps
    # existing here, unchanged in shape, purely so the rest of this
    # module's already-tested validate/replan/synthesize functions (and
    # every test that calls them) keep working exactly as before.
    plan = TripPlan(
        request=trip_request,
        days=days,
        budget=budget,
        sources=sources,
        session_id=session_id,
        destination_country=resolved_destination.country if resolved_destination else None,
        destination_latitude=resolved_destination.latitude if resolved_destination else None,
        destination_longitude=resolved_destination.longitude if resolved_destination else None,
        currency_conversion=(
            CurrencyConversion(target=currency_info["target"], usd_to_target_rate=currency_info["usd_to_target_rate"])
            if currency_info else None
        ),
        weather=TripWeather(
            daily=[DailyWeather(date=d["date"], temp_celsius=d["temp"], description=d["description"]) for d in weather.daily],
            missing_dates=list(weather.missing_dates),
        ),
        validation_warnings=list(coverage_notes),  # provisional - main.py stamps the FINAL issues list after replan_if_needed
    )
    return PlanningResult(
        plan=plan, weather=weather, currency_info=currency_info,
        resolved_destination=resolved_destination, coverage_notes=coverage_notes,
    )


def planning_result_from_trip_plan(plan: TripPlan) -> PlanningResult:
    """The reverse of build_deterministic_plan()'s TripPlan-construction
    step: reconstruct the ephemeral PlanningResult wrapper that this
    module's own validate_trip_plan()/replan_if_needed()/
    synthesize_markdown() all expect, from a TripPlan that was loaded back
    from persistence (or just produced by a conversational modification -
    see utils/trip_modification.py).

    This is what lets a saved/modified plan be re-validated and
    re-rendered through the EXACT SAME, already-tested code a freshly
    built plan uses, instead of a second, parallel implementation that
    could drift out of sync with it.
    """
    weather = WeatherForecastInfo(
        daily=[
            {"date": d.date, "temp": d.temp_celsius, "description": d.description}
            for d in (plan.weather.daily if plan.weather else [])
        ],
        missing_dates=list(plan.weather.missing_dates) if plan.weather else [],
    )
    resolved_destination = None
    if plan.destination_country is not None or plan.destination_latitude is not None:
        resolved_destination = ResolvedDestination(
            query=plan.request.destination,
            name=plan.request.destination,
            country=plan.destination_country,
            latitude=plan.destination_latitude,
            longitude=plan.destination_longitude,
            confidence=None,
        )
    currency_info = (
        {"target": plan.currency_conversion.target, "usd_to_target_rate": plan.currency_conversion.usd_to_target_rate}
        if plan.currency_conversion else None
    )
    return PlanningResult(
        plan=plan, weather=weather, currency_info=currency_info,
        resolved_destination=resolved_destination, coverage_notes=[],
    )


# ---------------------------------------------------------------------------
# Step 6: validation
# ---------------------------------------------------------------------------

def validate_trip_plan(trip_request: TripRequest, planning_result: PlanningResult) -> list[str]:
    """Returns a list of human-readable validation/limitation issues; an
    empty list means the plan is clean. Never raises - a validator that can
    crash the request it's meant to protect defeats its own purpose."""
    plan = planning_result.plan
    issues: list[str] = list(planning_result.coverage_notes)  # data-quality gaps found while building the plan

    if plan.request.destination.strip().lower() != trip_request.destination.strip().lower():
        issues.append(
            f"Plan destination {plan.request.destination!r} does not match requested {trip_request.destination!r}"
        )

    expected_days = trip_request.duration_days or 1
    if len(plan.days) != expected_days:
        issues.append(f"Plan has {len(plan.days)} day(s), requested {expected_days}")

    day_numbers = [d.day_number for d in plan.days]
    if day_numbers != sorted(day_numbers) or len(set(day_numbers)) != len(day_numbers):
        # TripPlan's own model_validator (schemas/trip.py) already rejects
        # this at construction time for plans built via this module - this
        # check exists so validate_trip_plan() is also meaningful when
        # exercised directly against a hand-built TripPlan in tests.
        issues.append("Plan days are out of order or contain duplicate day numbers")

    if plan.budget.over_budget:
        issues.append(
            f"Estimated cost ${plan.budget.total_estimated:.2f} exceeds budget limit "
            f"${plan.budget.user_budget_limit:.2f} by ${plan.budget.overage_amount:.2f}"
        )

    # Defensive invariant check, not expected to ever fire: build_deterministic_plan
    # tracks used place names globally and should make a cross-itinerary
    # duplicate impossible by construction. Kept as a regression guard.
    all_titles = [a.title.strip().lower() for d in plan.days for a in d.activities]
    reused = {t for t in all_titles if all_titles.count(t) > 1}
    if reused:
        issues.append(f"{len(reused)} place(s) appear more than once in the itinerary - this should not happen")

    if plan.all_places and all(not p.has_coordinates for p in plan.all_places):
        issues.append("No activities have coordinates - map view will be unavailable for this plan")

    missing = planning_result.weather.missing_dates
    if missing:
        expected_days_total = len(_expected_trip_dates(trip_request))
        dates_str = ", ".join(d.isoformat() for d in missing)
        issues.append(
            f"No weather forecast available for {len(missing)} of {expected_days_total} requested day(s) "
            f"({dates_str}) - beyond the 5-day forecast horizon"
        )

    # Stamp the FINAL issues list onto the plan's own canonical field, so a
    # plan that gets persisted right after this (see main.py) carries its
    # own validation history rather than only being knowable at the moment
    # this function happened to run. Harmless for callers that only use the
    # returned list (every existing caller/test) - this is additive.
    plan.validation_warnings = issues
    return issues


# ---------------------------------------------------------------------------
# Step 7: bounded replanning
# ---------------------------------------------------------------------------

def replan_if_needed(
    trip_request: TripRequest, gathered: dict, planning_result: PlanningResult, issues: list[str],
    max_attempts: int = MAX_REPLAN_ATTEMPTS,
) -> tuple[PlanningResult, list[str]]:
    """Bounded repair loop. The only issue this currently knows how to fix
    is a budget overage, by downgrading budget_style one tier
    (luxury -> mid_range -> budget) and rebuilding. Hard-capped at
    max_attempts and by running out of tiers to downgrade to - this never
    loops unboundedly, per this project's explicit engineering rule against
    infinite agent/replanning loops. Data-quality issues (missing weather
    days, exhausted place pools) are NOT "fixed" by replanning - there's no
    live data to conjure, so they're reported as limitations instead (see
    validate_trip_plan), which is exactly the honest behavior this fix is
    for."""
    m = current_metrics()
    style = trip_request.budget_style or DEFAULT_BUDGET_STYLE
    attempts = 0
    while any("exceeds budget limit" in issue for issue in issues) and attempts < max_attempts:
        next_style = _DOWNGRADE_TIER.get(style)
        if next_style is None:
            break  # already at the cheapest tier - nothing left to try
        style = next_style
        attempts += 1
        if m is not None:
            m.replan_attempts += 1
        logger.info("Replan attempt %d: downgrading budget style to %s", attempts, style.value)
        planning_result = build_deterministic_plan(
            trip_request, gathered, budget_style=style, resolved_destination=planning_result.resolved_destination,
            session_id=planning_result.plan.session_id,
        )
        issues = validate_trip_plan(trip_request, planning_result)
    return planning_result, issues


# ---------------------------------------------------------------------------
# Step 8: final natural-language synthesis (ONE LLM call, presentation only)
# ---------------------------------------------------------------------------

# Maps Place.category (see Agent/deterministic_planner.build_deterministic_plan,
# which stamps "attraction"/"restaurant"/"activity" - NOT the raw Geoapify
# category string) to the section heading used by both this plain-code
# renderer and SYNTHESIS_SYSTEM_PROMPT's template, so a request that falls
# back from the LLM to this function produces the same concise, per-category
# shape rather than a visibly different "degraded" format.
_CATEGORY_SECTION_HEADINGS = {
    "attraction": "### 📍 Attraction",
    "restaurant": "### 🍽️ Food",
    "activity": "### 🎯 Activity",
}


def _plan_to_markdown(trip_request: TripRequest, planning_result: PlanningResult, issues: list[str]) -> str:
    """A plain-code (no LLM) Markdown rendering of the plan, used if the
    final synthesis LLM call fails on every provider, or returns nothing
    usable after reasoning-block stripping - the structured data is already
    correct at that point, so a request shouldn't have to fail outright
    just because the very last, purely cosmetic step couldn't run.

    Deliberately mirrors SYNTHESIS_SYSTEM_PROMPT's own template (concise,
    one heading per attraction/food/activity, address as the only optional
    line, no invented descriptions) so this fallback path and the LLM path
    produce the same shape of output rather than one looking like a
    "degraded mode."
    """
    plan = planning_result.plan
    title_place = planning_result.resolved_destination.name if planning_result.resolved_destination else trip_request.destination
    lines = [f"# {trip_request.duration_days}-Day Trip to {title_place}"]

    for day in plan.days:
        lines += ["", f"## Day {day.day_number}"]
        if not day.activities:
            lines.append("No live recommendation available for this day.")
            continue
        for activity in day.activities:
            category = activity.place.category if activity.place else None
            heading = _CATEGORY_SECTION_HEADINGS.get(category, "### Activity")
            lines += [heading, f"**{activity.title}**"]
            address = activity.place.address if activity.place else None
            if address:
                lines.append(address)
        lines.append(f"**Estimated day cost:** ${day.total_cost:.0f}")

    lines += ["", f"**Estimated total cost:** ${plan.budget.total_estimated:.2f} (~${plan.budget.daily_average:.2f}/day)"]
    if planning_result.currency_info:
        c = planning_result.currency_info
        lines.append(f"**Currency:** 1 USD ≈ {c['usd_to_target_rate']:.2f} {c['target']}")
    if issues:
        lines += ["", "**Notes:** " + "; ".join(issues)]
    return "\n".join(lines)


def render_trip_plan_markdown(trip_request: TripRequest, planning_result: PlanningResult, issues: list[str]) -> str:
    """Public, LLM-free alias for `_plan_to_markdown()` - the same concise,
    per-category renderer used as `synthesize_markdown()`'s fallback when
    every LLM provider fails. Exposed under its own name so callers that
    need a genuinely LLM-free render on purpose - main.py's deterministic
    "show my itinerary" retrieval path - don't need to reach into a
    leading-underscore internal to get it, and so it's clear from the name
    alone that this path makes no LLM call at all (retrieval must report
    llm_calls == 0)."""
    return _plan_to_markdown(trip_request, planning_result, issues)


def _synthesis_payload(trip_request: TripRequest, planning_result: PlanningResult, issues: list[str]) -> dict:
    """Build the JSON handed to the synthesis LLM. Every number/name in
    here already came from live data or a clearly-labeled heuristic -
    nothing here is a placeholder for the model to invent around. The model
    is a presentation layer over this, not a repair mechanism: it is never
    asked to fill in a missing weather day, deduplicate a place, or invent
    a coordinate - all of that already happened (or explicitly didn't, with
    the gap recorded in `known_limitations`) before this payload is built.
    """
    plan = planning_result.plan
    resolved = planning_result.resolved_destination
    return {
        "destination": {
            "name": resolved.name if resolved else trip_request.destination,
            "country": resolved.country if resolved else None,
            "latitude": resolved.latitude if resolved else None,
            "longitude": resolved.longitude if resolved else None,
        },
        "duration_days": trip_request.duration_days,
        "budget_style": (trip_request.budget_style or DEFAULT_BUDGET_STYLE).value,
        "weather": {
            "daily": [
                {"date": d["date"].isoformat(), "temp_celsius": d["temp"], "description": d["description"]}
                for d in planning_result.weather.daily
            ],
            "missing_dates": [d.isoformat() for d in planning_result.weather.missing_dates],
        },
        "currency": planning_result.currency_info,
        "days": [
            {
                "day_number": day.day_number,
                "activities": [
                    {
                        "title": activity.title,
                        "category": activity.place.category if activity.place else None,
                        "address": activity.place.address if activity.place else None,
                        "estimated_cost_usd": activity.estimated_cost,
                        "cost_is_estimate": True,
                        "place_verified_via_live_search": bool(
                            activity.place and activity.place.source and activity.place.source.tool in _LIVE_PLACE_SOURCES
                        ),
                        "coordinates_available": bool(activity.place and activity.place.has_coordinates),
                    }
                    for activity in day.activities
                ],
                "day_total_estimated_usd": day.total_cost,
            }
            for day in plan.days
        ],
        "budget": {
            "total_estimated_usd": plan.budget.total_estimated,
            "daily_average_usd": plan.budget.daily_average,
            "breakdown": plan.budget.breakdown,
            "user_budget_limit_usd": plan.budget.user_budget_limit,
            "over_budget": plan.budget.over_budget,
        },
        "known_limitations": issues,
    }


def synthesize_markdown(
    synthesis_llm, trip_request: TripRequest, planning_result: PlanningResult, issues: list[str],
) -> str:
    """The ONE final LLM call in this pipeline: turn the already-built,
    already-validated TripPlan into natural-language Markdown. This model
    has no tools bound and is instructed (SYNTHESIS_SYSTEM_PROMPT) to
    present the given data only - not invent, not repair. Its output is
    still passed through strip_reasoning_blocks() as a backstop in case a
    fallback provider without this project's reasoning_format/reasoning
    settings ends up serving the call.
    """
    m = current_metrics()
    payload = _synthesis_payload(trip_request, planning_result, issues)
    try:
        if m is not None:
            m.llm_calls += 1
        response = synthesis_llm.invoke([
            SYNTHESIS_SYSTEM_PROMPT,
            HumanMessage(content=f"Structured trip plan JSON:\n{json.dumps(payload, indent=2, default=str)}"),
        ])
        text = strip_reasoning_blocks(extract_text(response.content))
        return text if text.strip() else _plan_to_markdown(trip_request, planning_result, issues)
    except Exception as e:
        logger.error("Final synthesis LLM call failed on every provider, using plain-code rendering: %s", redact_secrets(str(e)))
        return _plan_to_markdown(trip_request, planning_result, issues)
