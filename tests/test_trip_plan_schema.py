"""Tests for the canonical TripPlan schema extension (PERSISTENT
STRUCTURED TRIP STATE milestone): id/session_id/version/timestamps,
canonical destination fields, currency, weather, validation_warnings, and
the `all_meals` view - plus backward compatibility with every pre-existing
way TripPlan gets constructed (schemas/trip.py's own TripPlan(...) calls
and Agent/deterministic_planner.py's).
"""

import uuid
from datetime import date, datetime

from schemas.trip import (
    Activity,
    CurrencyConversion,
    DailyWeather,
    Place,
    TripDay,
    TripPlan,
    TripRequest,
    TripWeather,
)


def make_request(**overrides) -> TripRequest:
    defaults = dict(destination="Goa", duration_days=5, raw_question="Plan a trip to Goa for 5 days")
    defaults.update(overrides)
    return TripRequest(**defaults)


# ---------------------------------------------------------------------------
# Backward compatibility - every field added by this milestone must default,
# so a bare TripPlan(request=..., days=...) construction (exactly what
# every pre-existing test/call site does) still works unchanged.
# ---------------------------------------------------------------------------

def test_trip_plan_still_constructs_with_only_the_original_fields():
    plan = TripPlan(request=make_request(), days=[TripDay(day_number=1)])
    assert plan.days[0].day_number == 1
    assert plan.destination_country is None
    assert plan.weather is None
    assert plan.currency_conversion is None
    assert plan.validation_warnings == []


def test_trip_plan_gets_a_default_id_session_version_and_timestamps():
    plan = TripPlan(request=make_request())
    assert isinstance(plan.id, uuid.UUID)
    assert plan.session_id is None
    assert plan.version == 1
    assert isinstance(plan.created_at, datetime)
    assert isinstance(plan.updated_at, datetime)


def test_two_trip_plans_get_different_ids_by_default():
    a = TripPlan(request=make_request())
    b = TripPlan(request=make_request())
    assert a.id != b.id


# ---------------------------------------------------------------------------
# Canonical destination fields
# ---------------------------------------------------------------------------

def test_trip_plan_accepts_canonical_destination_fields():
    plan = TripPlan(
        request=make_request(), destination_country="India", destination_latitude=15.2993, destination_longitude=74.1240,
    )
    assert plan.destination_country == "India"
    assert plan.destination_latitude == 15.2993


def test_trip_plan_rejects_out_of_range_destination_coordinates():
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        TripPlan(request=make_request(), destination_latitude=999.0)


# ---------------------------------------------------------------------------
# currency (top-level convenience accessor over Budget.currency)
# ---------------------------------------------------------------------------

def test_trip_plan_currency_mirrors_budget_currency():
    from schemas.trip import Budget

    plan = TripPlan(request=make_request(), budget=Budget(currency="INR"))
    assert plan.currency == "INR"


def test_trip_plan_currency_defaults_to_usd():
    plan = TripPlan(request=make_request())
    assert plan.currency == "USD"


def test_currency_conversion_field_round_trips():
    plan = TripPlan(request=make_request(), currency_conversion=CurrencyConversion(target="INR", usd_to_target_rate=83.1))
    assert plan.currency_conversion.target == "INR"
    dumped = plan.model_dump(mode="json")
    restored = TripPlan.model_validate(dumped)
    assert restored.currency_conversion.usd_to_target_rate == 83.1


# ---------------------------------------------------------------------------
# weather
# ---------------------------------------------------------------------------

def test_trip_plan_weather_round_trips_through_json():
    plan = TripPlan(
        request=make_request(),
        weather=TripWeather(
            daily=[DailyWeather(date=date(2026, 8, 26), temp_celsius=26.2, description="clear sky")],
            missing_dates=[date(2026, 8, 27)],
        ),
    )
    dumped = plan.model_dump(mode="json")
    restored = TripPlan.model_validate(dumped)
    assert restored.weather.daily[0].temp_celsius == 26.2
    assert restored.weather.missing_dates == [date(2026, 8, 27)]


# ---------------------------------------------------------------------------
# validation_warnings
# ---------------------------------------------------------------------------

def test_trip_plan_validation_warnings_default_empty_and_are_settable():
    plan = TripPlan(request=make_request())
    assert plan.validation_warnings == []
    plan.validation_warnings.append("No live restaurant data was found")
    assert plan.validation_warnings == ["No live restaurant data was found"]


# ---------------------------------------------------------------------------
# all_meals - meals as a distinguishable concept from other activities
# ---------------------------------------------------------------------------

def test_all_meals_collects_only_restaurant_category_activities():
    plan = TripPlan(
        request=make_request(),
        days=[
            TripDay(day_number=1, activities=[
                Activity(title="Fort Visit", place=Place(name="Fort", category="attraction")),
                Activity(title="Dinner", place=Place(name="Cafe X", category="restaurant")),
            ]),
            TripDay(day_number=2, activities=[
                Activity(title="Lunch", place=Place(name="Cafe Y", category="restaurant")),
            ]),
        ],
    )
    meal_names = [a.title for a in plan.all_meals]
    assert meal_names == ["Dinner", "Lunch"]


def test_all_meals_empty_when_no_restaurants_in_plan():
    plan = TripPlan(
        request=make_request(),
        days=[TripDay(day_number=1, activities=[Activity(title="Fort Visit", place=Place(name="Fort", category="attraction"))])],
    )
    assert plan.all_meals == []


# ---------------------------------------------------------------------------
# version bumping / optimistic-concurrency-relevant invariants at the
# schema level (the actual compare-and-swap lives in the repository - see
# tests/test_trip_plan_repository.py)
# ---------------------------------------------------------------------------

def test_version_defaults_to_one_and_is_settable():
    plan = TripPlan(request=make_request())
    assert plan.version == 1
    bumped = plan.model_copy(update={"version": plan.version + 1})
    assert bumped.version == 2
    assert plan.version == 1  # model_copy never mutates the original


def test_version_must_be_at_least_one():
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        TripPlan(request=make_request(), version=0)
