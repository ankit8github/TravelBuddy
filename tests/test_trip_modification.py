"""Tests for utils/trip_modification.py - the deterministic, LLM-free
matcher + plain-code mutator for conversational edits to an EXISTING
TripPlan (see the module's own docstring for the design rationale: this is
Agent/deterministic_planner's sibling for "modify" rather than "create").

UX fix (real-machine feedback): apply_trip_modification() now returns the
COMPLETE, concise, final user-facing message itself (exact before/after
numbers, no re-rendered itinerary underneath) - main.py no longer calls the
synthesis LLM for a modification at all. These tests lock in the new
multi-line concise-report shape and the exact required wording for the
"already at the cheapest tier" edge cases.
"""

import pytest

from schemas.trip import Activity, Budget, Place, Source, TripDay, TripPlan, TripRequest
from utils.trip_modification import (
    DayNotFoundError,
    TripModificationIntent,
    apply_trip_modification,
    match_itinerary_retrieval,
    match_trip_modification,
)


# ---------------------------------------------------------------------------
# match_trip_modification
# ---------------------------------------------------------------------------

def test_matches_make_day_cheaper():
    intent = match_trip_modification("Make Day 3 cheaper")
    assert intent.kind == "day_cheaper"
    assert intent.day_number == 3


def test_matches_remove_restaurant_from_day():
    intent = match_trip_modification("Remove the restaurant from Day 2")
    assert intent.kind == "remove_restaurant_from_day"
    assert intent.day_number == 2


def test_matches_add_more_activities_to_day():
    intent = match_trip_modification("Add more activities to Day 4")
    assert intent.kind == "add_activities_to_day"
    assert intent.day_number == 4


def test_matches_add_activity_singular_phrasing_too():
    intent = match_trip_modification("add activity to day 1")
    assert intent.kind == "add_activities_to_day"
    assert intent.day_number == 1


def test_matches_make_the_whole_trip_cheaper():
    intent = match_trip_modification("Make the whole trip cheaper")
    assert intent.kind == "trip_cheaper"
    assert intent.day_number is None


def test_matches_make_trip_cheaper_without_whole_or_entire():
    intent = match_trip_modification("please make trip cheaper")
    assert intent.kind == "trip_cheaper"


def test_is_case_insensitive():
    assert match_trip_modification("MAKE DAY 2 CHEAPER").kind == "day_cheaper"


def test_does_not_match_unrelated_requests():
    assert match_trip_modification("Plan a trip to Goa for 5 days") is None
    assert match_trip_modification("What's the weather in Goa?") is None
    assert match_trip_modification("hii") is None
    assert match_trip_modification("") is None
    assert match_trip_modification("   ") is None
    assert match_trip_modification(None) is None


def test_day_specific_cheaper_request_does_not_also_match_whole_trip_cheaper():
    # "make day 3 cheaper" must resolve to the DAY-specific intent, not the
    # whole-trip one - these two patterns must never both fire for the
    # same message.
    intent = match_trip_modification("make day 3 cheaper")
    assert intent.kind == "day_cheaper"


# ---------------------------------------------------------------------------
# apply_trip_modification
# ---------------------------------------------------------------------------

def _plan_with_two_days() -> TripPlan:
    req = TripRequest(destination="Goa", duration_days=2, raw_question="Plan a trip to Goa for 2 days")
    day1 = TripDay(day_number=1, activities=[
        Activity(
            title="Fort Aguada", place=Place(name="Fort Aguada", category="attraction"),
            estimated_cost=20.0, source=Source(tool="heuristic_estimate"),
        ),
        Activity(
            title="Cafe X", place=Place(name="Cafe X", category="restaurant"),
            estimated_cost=15.0, source=Source(tool="heuristic_estimate"),
        ),
    ])
    day2 = TripDay(day_number=2, activities=[
        Activity(
            title="Beach Walk", place=Place(name="Beach Walk", category="activity"),
            estimated_cost=20.0, source=Source(tool="heuristic_estimate"),
        ),
    ])
    # accommodation=160.0 matches the MID_RANGE hotel tier (80.0/night x 2
    # nights) exactly, so _downgrade_hotel's reverse-tier-lookup has a real
    # tier to downgrade FROM, the same way a plan build_deterministic_plan
    # actually produces always does - unlike an arbitrary/zero value, which
    # would only ever look like "already at the cheapest tier".
    return TripPlan(
        request=req, days=[day1, day2],
        budget=Budget(currency="USD", total_estimated=215.0, daily_average=107.5, breakdown={"accommodation": 160.0, "activities_and_food": 55.0}),
    )


def test_day_cheaper_only_changes_the_named_day_and_preserves_others():
    plan = _plan_with_two_days()
    updated, summary = apply_trip_modification(plan, TripModificationIntent(kind="day_cheaper", day_number=1))

    assert "Day 1" in summary
    # Day 1's activity costs went down.
    assert updated.days[0].activities[0].estimated_cost < 20.0
    assert updated.days[0].activities[1].estimated_cost < 15.0
    # Day 2 is untouched.
    assert updated.days[1] == plan.days[1]
    # Original plan is never mutated.
    assert plan.days[0].activities[0].estimated_cost == 20.0


def test_day_cheaper_recomputes_total_budget():
    plan = _plan_with_two_days()
    updated, _ = apply_trip_modification(plan, TripModificationIntent(kind="day_cheaper", day_number=1))
    assert updated.budget.total_estimated < plan.budget.total_estimated


def test_day_cheaper_on_a_nonexistent_day_raises_day_not_found():
    plan = _plan_with_two_days()
    try:
        apply_trip_modification(plan, TripModificationIntent(kind="day_cheaper", day_number=99))
        assert False, "expected DayNotFoundError"
    except DayNotFoundError as e:
        assert e.day_number == 99
        assert e.plan_day_count == 2


def test_day_cheaper_summary_is_concise_with_exact_before_after_numbers():
    # Locks in the new required shape: a short "### Day N updated" report
    # with exact per-activity, per-day, and trip-total before/after numbers -
    # NOT a one-liner followed by a full itinerary re-render.
    plan = _plan_with_two_days()
    updated, summary = apply_trip_modification(plan, TripModificationIntent(kind="day_cheaper", day_number=1))

    assert summary.startswith("### Day 1 updated")
    assert "Reduced estimated costs for 2 activities." in summary
    assert "Attraction: $20 → " in summary
    assert "Restaurant: $15 → " in summary
    assert f"Day 1: $35 → ${int(updated.days[0].total_cost)}" in summary
    assert f"Trip total: $215 → ${int(updated.budget.total_estimated)}" in summary
    assert summary.endswith("Your updated itinerary is saved.")
    # No full itinerary dump: none of the OTHER day's activity titles appear.
    assert "Beach Walk" not in summary


def test_day_cheaper_at_already_cheapest_tier_uses_the_exact_required_wording():
    plan = _plan_with_two_days()
    # Push Day 1 to the cheapest (BUDGET) tier first.
    once, _ = apply_trip_modification(plan, TripModificationIntent(kind="day_cheaper", day_number=1))
    twice, summary = apply_trip_modification(once, TripModificationIntent(kind="day_cheaper", day_number=1))
    assert summary == (
        "Day 1 is already at the lowest available cost tier. "
        "No further reduction was possible without removing activities."
    )
    # A true no-op: the plan returned is unchanged (aside from the deep copy).
    assert twice.budget.total_estimated == once.budget.total_estimated


def test_remove_restaurant_from_day_removes_only_restaurant_activities():
    plan = _plan_with_two_days()
    updated, summary = apply_trip_modification(plan, TripModificationIntent(kind="remove_restaurant_from_day", day_number=1))

    titles = [a.title for a in updated.days[0].activities]
    assert "Cafe X" not in titles
    assert "Fort Aguada" in titles  # non-restaurant activity untouched
    assert summary.startswith("### Day 1 updated")
    assert "Removed 1 restaurant (Cafe X)." in summary
    assert "Trip total:" in summary
    assert updated.days[1] == plan.days[1]  # day 2 untouched


def test_remove_restaurant_from_a_day_with_no_restaurant_is_a_clear_no_op():
    plan = _plan_with_two_days()
    updated, summary = apply_trip_modification(plan, TripModificationIntent(kind="remove_restaurant_from_day", day_number=2))
    assert len(updated.days[1].activities) == 1  # nothing removed
    assert summary == "Day 2 didn't have a restaurant to remove."


def test_add_activities_to_day_adds_new_unused_places():
    plan = _plan_with_two_days()
    candidates = [{"name": "Water Sports", "lat": 15.1, "lon": 73.9}, {"name": "Spice Market", "lat": None, "lon": None}]
    updated, summary = apply_trip_modification(
        plan, TripModificationIntent(kind="add_activities_to_day", day_number=2), new_activity_candidates=candidates,
    )
    titles = [a.title for a in updated.days[1].activities]
    assert "Water Sports" in titles
    assert "Spice Market" in titles
    assert summary.startswith("### Day 2 updated")
    assert "Added 2 new activities (Water Sports, Spice Market)." in summary
    assert updated.days[0] == plan.days[0]  # day 1 untouched


def test_add_activities_to_day_never_re_adds_a_place_used_elsewhere_in_the_trip():
    plan = _plan_with_two_days()
    # "Fort Aguada" is already used on day 1 - must not be added again to day 2.
    candidates = [{"name": "Fort Aguada", "lat": None, "lon": None}, {"name": "New Spot", "lat": None, "lon": None}]
    updated, summary = apply_trip_modification(
        plan, TripModificationIntent(kind="add_activities_to_day", day_number=2), new_activity_candidates=candidates,
    )
    titles = [a.title for a in updated.days[1].activities]
    assert titles.count("Fort Aguada") == 0
    assert "New Spot" in titles


def test_add_activities_to_day_with_no_candidates_is_a_clear_no_op():
    plan = _plan_with_two_days()
    updated, summary = apply_trip_modification(plan, TripModificationIntent(kind="add_activities_to_day", day_number=1))
    assert len(updated.days[0].activities) == 2  # unchanged
    assert summary == "No new, not-already-used activities were available to add to Day 1."


def test_trip_cheaper_changes_every_day():
    plan = _plan_with_two_days()
    updated, summary = apply_trip_modification(plan, TripModificationIntent(kind="trip_cheaper"))
    assert updated.days[0].activities[0].estimated_cost < plan.days[0].activities[0].estimated_cost
    assert updated.days[1].activities[0].estimated_cost < plan.days[1].activities[0].estimated_cost
    assert updated.budget.total_estimated < plan.budget.total_estimated
    assert summary.startswith("### Trip updated")
    assert f"Trip total: $215 → ${int(updated.budget.total_estimated)}" in summary


def test_trip_cheaper_at_already_cheapest_tier_uses_the_required_wording_pattern():
    plan = _plan_with_two_days()
    # Push everything to the cheapest (BUDGET) tier first.
    once, _ = apply_trip_modification(plan, TripModificationIntent(kind="trip_cheaper"))
    twice, summary = apply_trip_modification(once, TripModificationIntent(kind="trip_cheaper"))
    assert summary == (
        "This trip is already at the lowest available cost tier. "
        "No further reduction was possible without removing activities."
    )


def test_no_modification_summary_ever_contains_a_raw_itinerary_dump():
    # Regression guard for the original UX bug: every summary must be short
    # (a handful of lines), never the old "one-liner + full re-rendered
    # itinerary" shape.
    plan = _plan_with_two_days()
    updated, summary = apply_trip_modification(plan, TripModificationIntent(kind="day_cheaper", day_number=1))
    assert summary.count("\n") <= 6
    assert not summary.startswith("# ")  # no "# N-Day Trip to ..." H1 title line (that's a fresh-plan render)


# ---------------------------------------------------------------------------
# match_itinerary_retrieval - the read-only sibling of match_trip_modification
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("question", [
    "show my itinerary",
    "show the current itinerary",
    "give me the updated itinerary",
    "show my updated trip",
    "show my current trip",
    "what's my itinerary?",
    "what is my itinerary",
    "show the trip plan",
    "Can you show me my itinerary please?",
])
def test_matches_recognized_itinerary_retrieval_phrasings(question):
    assert match_itinerary_retrieval(question) is True


@pytest.mark.parametrize("question", [
    "Plan a trip to Goa for 4 days",
    "Make the whole trip cheaper",
    "Make Day 1 cheaper",
    "Remove the restaurant from Day 2",
    "Add more activities to Day 3",
    "What's the weather in Goa?",
    "Convert 500 USD to INR",
    "hii",
    "",
    "   ",
    None,
    "show me some good restaurants",  # verb + noun, but not itinerary/trip
    "what is the capital of Goa",  # "what is" but no itinerary/trip noun
])
def test_does_not_match_unrelated_or_modification_requests(question):
    assert match_itinerary_retrieval(question) is False


def test_itinerary_retrieval_is_case_insensitive():
    assert match_itinerary_retrieval("SHOW MY ITINERARY") is True


def test_itinerary_retrieval_never_also_matches_as_a_modification():
    # These two matchers must be mutually exclusive on the phrasings each
    # is meant to own - main.py checks modification first, so an overlap
    # would silently swallow a retrieval request as a (wrong) modification.
    for question in ["show my itinerary", "give me the updated itinerary", "show my current trip"]:
        assert match_trip_modification(question) is None
def test_matches_day_focus_request():
    intent = match_trip_modification(
        "Change Day 1 to focus on historical places"
    )

    assert intent is not None
    assert intent.kind == "day_focus"
    assert intent.day_number == 1
    assert intent.focus == "historical places"


def test_day_focus_replaces_activities_but_preserves_restaurant_and_other_days():
    plan = _plan_with_two_days()

    candidates = [
        {
            "name": "Old Goa Heritage Church",
            "lat": 15.5,
            "lon": 73.9,
            "address": "Old Goa, Goa, India",
            "category": "tourism.sights",
            "source": "geoapify",
        },
        {
            "name": "Goa History Museum",
            "lat": 15.49,
            "lon": 73.91,
            "address": "Goa, India",
            "category": "tourism.museum",
            "source": "geoapify",
        },
        {
            "name": "Beach Walk",
            "lat": 15.4,
            "lon": 73.8,
            "address": "Goa, India",
            "category": "tourism.sights",
            "source": "geoapify",
        },
    ]

    intent = TripModificationIntent(
        kind="day_focus",
        day_number=1,
        focus="historical places",
    )

    updated, summary = apply_trip_modification(
        plan,
        intent,
        new_activity_candidates=candidates,
    )

    day1_names = [activity.title for activity in updated.days[0].activities]
    day2_names = [activity.title for activity in updated.days[1].activities]

    # Historical candidates replace the old sightseeing activity.
    assert "Old Goa Heritage Church" in day1_names
    assert "Goa History Museum" in day1_names
    assert "Fort Aguada" not in day1_names

    # Existing restaurant remains intact.
    assert "Cafe X" in day1_names

    # Day 2 remains completely untouched.
    assert day2_names == ["Beach Walk"]

    # The original plan is never mutated.
    assert [a.title for a in plan.days[0].activities] == [
        "Fort Aguada",
        "Cafe X",
    ]

    assert "Day 1 updated" in summary
    assert "historical" in summary
    assert "Your updated itinerary is saved." in summary


def test_day_focus_never_readds_place_already_used_elsewhere_in_trip():
    plan = _plan_with_two_days()

    candidates = [
        {
            "name": "Beach Walk",
            "lat": 15.4,
            "lon": 73.8,
            "address": "Goa, India",
            "category": "tourism.sights",
            "source": "geoapify",
        },
        {
            "name": "Heritage Museum",
            "lat": 15.5,
            "lon": 73.9,
            "address": "Goa, India",
            "category": "tourism.museum",
            "source": "geoapify",
        },
    ]

    intent = TripModificationIntent(
        kind="day_focus",
        day_number=1,
        focus="historical places",
    )

    updated, _ = apply_trip_modification(
        plan,
        intent,
        new_activity_candidates=candidates,
    )

    day1_names = [activity.title for activity in updated.days[0].activities]

    assert "Beach Walk" not in day1_names
    assert "Heritage Museum" in day1_names


def test_day_focus_with_no_matching_candidates_is_a_clear_no_op():
    plan = _plan_with_two_days()

    candidates = [
        {
            "name": "Beach Walk",
            "lat": 15.4,
            "lon": 73.8,
            "address": "Goa, India",
            "category": "tourism.sights",
            "source": "geoapify",
        },
    ]

    intent = TripModificationIntent(
        kind="day_focus",
        day_number=1,
        focus="historical places",
    )

    updated, summary = apply_trip_modification(
        plan,
        intent,
        new_activity_candidates=candidates,
    )

    assert [a.title for a in updated.days[0].activities] == [
        "Fort Aguada",
        "Cafe X",
    ]

    assert updated.budget.total_estimated == plan.budget.total_estimated
    assert "No changes were made." in summary


def test_day_focus_with_unsupported_focus_is_a_clear_no_op():
    plan = _plan_with_two_days()

    intent = TripModificationIntent(
        kind="day_focus",
        day_number=1,
        focus="underwater basket weaving",
    )

    updated, summary = apply_trip_modification(
        plan,
        intent,
        new_activity_candidates=[],
    )

    assert [a.title for a in updated.days[0].activities] == [
        "Fort Aguada",
        "Cafe X",
    ]

    assert updated.budget.total_estimated == plan.budget.total_estimated
    assert "supported travel focus" in summary


def test_day_focus_recomputes_budget():
    plan = _plan_with_two_days()

    candidates = [
        {
            "name": "Heritage Museum",
            "lat": 15.5,
            "lon": 73.9,
            "address": "Goa, India",
            "category": "tourism.museum",
            "source": "geoapify",
        },
    ]

    intent = TripModificationIntent(
        kind="day_focus",
        day_number=1,
        focus="historical places",
    )

    updated, _ = apply_trip_modification(
        plan,
        intent,
        new_activity_candidates=candidates,
    )

    assert updated.budget.breakdown["activities_and_food"] == sum(
        activity.estimated_cost or 0
        for day in updated.days
        for activity in day.activities
    )

    assert updated.budget.total_estimated == (
        updated.budget.breakdown["accommodation"]
        + updated.budget.breakdown["activities_and_food"]
    )