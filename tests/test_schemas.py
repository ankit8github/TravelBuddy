import pytest
from pydantic import ValidationError

from schemas.trip import Activity, Budget, BudgetStyle, Place, TripDay, TripPlan, TripRequest, TripRequestExtraction


def make_request(**overrides) -> TripRequest:
    defaults = dict(destination="Goa", duration_days=5, raw_question="Plan a trip to Goa for 5 days")
    defaults.update(overrides)
    return TripRequest(**defaults)


def test_trip_request_minimal():
    req = TripRequest(destination="Goa", raw_question="Plan a trip to Goa")
    assert req.destination == "Goa"
    assert req.duration_days is None


def test_trip_request_rejects_empty_destination():
    with pytest.raises(ValidationError):
        TripRequest(destination="", raw_question="x")


def test_trip_request_duration_bounds():
    with pytest.raises(ValidationError):
        make_request(duration_days=0)
    with pytest.raises(ValidationError):
        make_request(duration_days=61)
    assert make_request(duration_days=60).duration_days == 60


def test_place_coordinate_bounds():
    with pytest.raises(ValidationError):
        Place(name="Somewhere", latitude=999, longitude=0)
    p = Place(name="Baga Beach", latitude=15.5553, longitude=73.7517)
    assert p.has_coordinates is True


def test_place_without_coordinates():
    p = Place(name="Some Restaurant")
    assert p.has_coordinates is False


def test_activity_start_time_validation():
    Activity(title="Breakfast", start_time="08:30")  # should not raise
    with pytest.raises(ValidationError):
        Activity(title="Breakfast", start_time="25:00")
    with pytest.raises(ValidationError):
        Activity(title="Breakfast", start_time="not-a-time")


def test_trip_day_rejects_duplicate_activities():
    with pytest.raises(ValidationError):
        TripDay(
            day_number=1,
            activities=[
                Activity(title="Baga Beach"),
                Activity(title="baga beach"),  # case-insensitive duplicate
            ],
        )


def test_trip_day_total_cost():
    day = TripDay(
        day_number=1,
        activities=[
            Activity(title="Lunch", estimated_cost=15),
            Activity(title="Museum", estimated_cost=10),
            Activity(title="Walk"),  # no cost -> counts as 0
        ],
    )
    assert day.total_cost == 25


def test_budget_over_budget_logic():
    b = Budget(total_estimated=1200, user_budget_limit=1000)
    assert b.over_budget is True
    assert b.overage_amount == 200

    b2 = Budget(total_estimated=800, user_budget_limit=1000)
    assert b2.over_budget is False
    assert b2.overage_amount == 0.0

    b3 = Budget(total_estimated=800)  # no limit set -> never "over budget"
    assert b3.over_budget is False


def test_trip_plan_rejects_out_of_order_days():
    with pytest.raises(ValidationError):
        TripPlan(
            request=make_request(),
            days=[TripDay(day_number=2), TripDay(day_number=1)],
        )


def test_trip_plan_rejects_duplicate_day_numbers():
    with pytest.raises(ValidationError):
        TripPlan(
            request=make_request(),
            days=[TripDay(day_number=1), TripDay(day_number=1)],
        )


def test_trip_plan_accepts_valid_sequential_days():
    plan = TripPlan(
        request=make_request(),
        days=[TripDay(day_number=1), TripDay(day_number=2), TripDay(day_number=3)],
    )
    assert len(plan.days) == 3


def test_trip_plan_all_places_collects_across_days():
    plan = TripPlan(
        request=make_request(),
        days=[
            TripDay(day_number=1, activities=[
                Activity(title="A", place=Place(name="Fort")),
                Activity(title="B"),  # no place
            ]),
            TripDay(day_number=2, activities=[
                Activity(title="C", place=Place(name="Beach")),
            ]),
        ],
    )
    names = [p.name for p in plan.all_places]
    assert names == ["Fort", "Beach"]


def test_budget_style_enum_values():
    assert BudgetStyle.MID_RANGE.value == "mid_range"
    req = make_request(budget_style=BudgetStyle.LUXURY)
    assert req.budget_style == BudgetStyle.LUXURY


# ---------------------------------------------------------------------------
# TripRequestExtraction - null-like string normalization (P1 fix)
#
# Root cause: Groq's structured-output tool-calling sometimes emits the
# STRING "None" (or "null"/an empty string) for a field it considers
# inapplicable, instead of an actual JSON null. Before this fix, ONE such
# value failed pydantic validation for the ENTIRE model - silently
# discarding a perfectly good destination + duration_days and falling the
# whole request back to the slow ReAct path.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("null_like", ["None", "none", "NULL", "null", "N/A", "n/a", "nil", "", "   "])
def test_normalizes_null_like_strings_on_every_optional_field(null_like):
    extraction = TripRequestExtraction(
        destination="Goa",
        duration_days=null_like,
        start_date=null_like,
        budget_style=null_like,
        budget_limit=null_like,
        party_size=null_like,
        target_currency=null_like,
        travel_style=null_like,
    )
    assert extraction.duration_days is None
    assert extraction.start_date is None
    assert extraction.budget_style is None
    assert extraction.budget_limit is None
    assert extraction.party_size is None
    assert extraction.target_currency is None
    assert extraction.travel_style is None


def test_normalizes_a_null_like_destination_too():
    # A literal "None" destination must become a real None, not be read as
    # a request to plan a trip to a place called "None" - see the
    # destination validator's own comment in schemas/trip.py for why this
    # is handled separately from destination RESOLUTION (confidence,
    # ambiguity - utils/geocoding.py).
    extraction = TripRequestExtraction(destination="None", duration_days=5)
    assert extraction.destination is None


def test_a_real_destination_value_is_never_touched_by_null_normalization():
    extraction = TripRequestExtraction(destination="Goa", duration_days=5)
    assert extraction.destination == "Goa"


def test_a_genuinely_invalid_value_still_raises_not_silently_coerced():
    # The fix must never silently coerce a REAL mistake into a guess -
    # only the specific, unambiguous null-representations above are
    # normalized.
    with pytest.raises(ValidationError):
        TripRequestExtraction(destination="Goa", duration_days="five")
    with pytest.raises(ValidationError):
        TripRequestExtraction(destination="Goa", start_date="not-a-date")
    with pytest.raises(ValidationError):
        TripRequestExtraction(destination="Goa", budget_style="ultra-luxury")


def test_normal_string_numeral_still_coerces_as_before():
    # Existing pydantic int coercion behavior for a normal numeral string
    # must be unaffected by the new null-string handling.
    extraction = TripRequestExtraction(destination="Goa", duration_days="5")
    assert extraction.duration_days == 5


def test_to_trip_request_still_requires_a_real_destination():
    extraction = TripRequestExtraction(destination="None", duration_days=5)
    with pytest.raises(ValueError, match="destination"):
        extraction.to_trip_request(raw_question="Plan a trip to None for 5 days")
