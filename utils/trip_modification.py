"""Conversational modification of an EXISTING, persisted TripPlan.

Milestone: PERSISTENT STRUCTURED TRIP STATE. Before this module, a message
like "make day 3 cheaper" had no structured trip state to act on at all -
it fell through to the ReAct agent, which (correctly, per the live
verification that motivated this milestone) could only say it had no
itinerary to modify, since nothing about a previous plan was ever kept
around.

This module is the deterministic, LLM-free counterpart to
Agent.deterministic_planner for the "modify an existing plan" half of the
product, matching the same engineering principle: recognize the small,
well-defined set of supported requests with plain-code pattern matching
(match_trip_modification), then apply the change as a plain-code mutation
of the structured TripPlan (apply_trip_modification) - never by asking an
LLM to regenerate or repair the itinerary.

UX fix (real-machine feedback): a modification used to be followed by
re-running the full synthesis LLM call and appending the ENTIRE re-rendered
itinerary underneath a one-line summary - technically correct, but a
"Day 3 is already at the lowest cost tier" reply followed by a full
multi-day itinerary dump reads as a bug, not a feature, and burns a second
LLM call this project's own engineering rules say to avoid ("keep LLM
calls out of loops", "don't solve API problems with more LLM calls").
apply_trip_modification() now returns the complete, concise, USER-FACING
response directly - exact before/after numbers it already computed while
mutating the plan, never invented ones - and main.py's modification
handler no longer calls the synthesis LLM at all. The full itinerary is
still available on request (planning a fresh trip, or a future "show me
the itinerary" style request) - a modification's job is to report the
CHANGE, not repeat everything that didn't change.

Every cost change here reuses the exact same heuristic cost bands
(HOTEL_RATE_PER_NIGHT_USD / ACTIVITY_COST_ESTIMATE_USD /
MEAL_COST_ESTIMATE_USD) and downgrade ladder (_DOWNGRADE_TIER) that
Agent.deterministic_planner already uses for a fresh plan's budget-overage
replanning - "make it cheaper" here means exactly what it means there: one
tier down on the same clearly-labeled estimate bands, never an invented
one-off discount.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import re

from Agent.deterministic_planner import (
    ACTIVITY_COST_ESTIMATE_USD,
    DEFAULT_BUDGET_STYLE,
    HOTEL_RATE_PER_NIGHT_USD,
    MEAL_COST_ESTIMATE_USD,
    _DOWNGRADE_TIER,
)
from schemas.trip import Activity, Place, Source, TripDay, TripPlan

# Matched with re.search (not match/fullmatch) against the raw question, so
# these work whether the modification request is the whole message or just
# part of a longer sentence. Each is intentionally narrow and specific -
# this is a router for a small, known set of supported edits, not a
# general natural-language understanding layer; anything that doesn't
# match one of these falls through to the existing ReAct agent unchanged.
_DAY_CHEAPER_RE = re.compile(r"\bmake\s+day\s+(\d+)\s+cheaper\b", re.IGNORECASE)
_DAY_FOCUS_RE = re.compile(
    r"\bchange\s+day\s+(\d+)\s+to\s+focus\s+on\s+(.+?)(?:\s+and\s+keep\s+the\s+total\s+budget\s+(.+?))?[.!?]?$",
    re.IGNORECASE,
)
_REMOVE_RESTAURANT_RE = re.compile(r"\bremove\s+(?:the\s+)?restaurant\s+(?:from\s+)?day\s+(\d+)\b", re.IGNORECASE)
_ADD_ACTIVITIES_RE = re.compile(r"\badd\s+(?:more\s+)?activit(?:y|ies)\s+(?:to\s+)?day\s+(\d+)\b", re.IGNORECASE)
_TRIP_CHEAPER_RE = re.compile(r"\bmake\s+(?:the\s+)?(?:whole|entire)?\s*trip\s+cheaper\b", re.IGNORECASE)

# Bounded, same spirit as MAX_REPLAN_ATTEMPTS in Agent.deterministic_planner -
# never fetch/add an unbounded number of new activities from one request.
MAX_ACTIVITIES_ADDED_PER_REQUEST = 2


@dataclass
class TripModificationIntent:
    kind: str
    day_number: Optional[int] = None
    focus: Optional[str] = None
    budget_style: Optional[str] = None

class DayNotFoundError(ValueError):
    """Raised when the requested day number doesn't exist in the plan -
    callers (see main.py) turn this into a clear, specific user-facing
    message rather than a generic error."""

    def __init__(self, day_number: int, plan_day_count: int):
        self.day_number = day_number
        self.plan_day_count = plan_day_count
        super().__init__(f"Day {day_number} does not exist in this {plan_day_count}-day trip")


def match_trip_modification(text: str) -> Optional[TripModificationIntent]:
    """Returns a TripModificationIntent for one of the supported
    conversational edits, or None if this message doesn't look like a
    modification request at all (the caller should try other routes -
    fresh-trip pipeline, then ReAct - exactly as before this module
    existed)."""
    if not text or not text.strip():
        return None
    m = _DAY_FOCUS_RE.search(text)
    if m:
        return TripModificationIntent(
            kind="day_focus",
            day_number=int(m.group(1)),
            focus=m.group(2).strip(),
            budget_style=m.group(3).strip() if m.group(3) else None,
        )

    m = _DAY_CHEAPER_RE.search(text)
    if m:
        return TripModificationIntent(kind="day_cheaper", day_number=int(m.group(1)))

    m = _REMOVE_RESTAURANT_RE.search(text)
    if m:
        return TripModificationIntent(kind="remove_restaurant_from_day", day_number=int(m.group(1)))

    m = _ADD_ACTIVITIES_RE.search(text)
    if m:
        return TripModificationIntent(kind="add_activities_to_day", day_number=int(m.group(1)))

    if _TRIP_CHEAPER_RE.search(text):
        return TripModificationIntent(kind="trip_cheaper")

    return None


# ---------------------------------------------------------------------------
# Read-only itinerary retrieval ("show my itinerary") - a SIBLING of trip
# modification above, not a modification itself: no mutation, no version
# bump, just rendering whatever TripPlan is already persisted for this
# session. Kept in this module because it recognizes text about the same
# "existing persisted trip" concept modification does, and main.py checks
# both BEFORE structured extraction for the same reason: neither one needs
# an LLM to decide what to do, so neither should ever pay for one.
#
# Deliberately narrow (real requirement: "must be interpreted as itinerary
# retrieval only when it clearly refers to the current persisted trip") -
# this is a verb ("show"/"give me"/"display"/"what's") followed by an
# optional determiner/modifier and a required noun ("itinerary"/"trip
# plan"/"trip"). A plain "trip" mention with no such verb (e.g. "plan a
# trip to Goa for 4 days", "make the whole trip cheaper") never matches -
# only a request that's clearly ASKING TO SEE the existing trip does.
_ITINERARY_RETRIEVAL_RE = re.compile(
    r"\b(?:show|give me|display)\b(?:\s+(?:me|us))?\s+(?:my|the|our)?\s*"
    r"(?:current|updated|latest|full)?\s*(?:itinerary|trip\s*plan|trip)\b"
    r"|\bwhat(?:'s| is)\s+(?:my|the|our)?\s*(?:current|updated|latest)?\s*(?:itinerary|trip\s*plan)\b",
    re.IGNORECASE,
)


def match_itinerary_retrieval(text: str) -> bool:
    """True if `text` is clearly asking to see the current persisted trip
    ("show my itinerary", "give me the updated itinerary", "show my
    current trip", "what's my itinerary?", "show the trip plan", ...).
    Callers (main.py) check this - like match_trip_modification() above -
    BEFORE structured extraction/the deterministic fresh-trip pipeline, so
    a retrieval request never pays for an LLM call it doesn't need."""
    if not text or not text.strip():
        return False
    return _ITINERARY_RETRIEVAL_RE.search(text) is not None


# ---------------------------------------------------------------------------
# Destination-scoped itinerary retrieval ("show my Goa itinerary") -
# AUTHENTICATION, USER OWNERSHIP & SECURE TRIP ACCESS milestone, section 7
# (MULTIPLE TRIPS). A user can have more than one trip at once (one per
# conversation session - see services/session_service.py); a request that
# names a specific destination is asking to disambiguate AMONG those trips,
# not just "show whatever's active in the current conversation" (that's
# still match_itinerary_retrieval() above, unchanged). This is checked
# FIRST by main.py - a match here means "retrieve, but scoped to this
# destination text"; no match falls through to the generic, current-session
# matcher exactly as before this milestone.
#
# Deliberately reuses the same show/give me/display verb + optional
# determiner prefix as _ITINERARY_RETRIEVAL_RE so the two never disagree
# about what counts as "asking to see a trip" - the only difference is
# whether there's a destination word between the determiner and the noun.
# A bare modifier word (current/updated/latest/full/new/old) alone is NOT a
# destination - "show my updated itinerary" must still fall through to the
# generic, current-session matcher, not be treated as a (nonexistent)
# request for a trip to a place called "updated".
_ITINERARY_RETRIEVAL_WITH_DEST_RE = re.compile(
    r"\b(?:show|give me|display)\b(?:\s+(?:me|us))?\s+(?:my|the|our)?\s*"
    r"(?P<dest>[a-z][a-z\s]{1,40}?)\s+(?:itinerary|trip\s*plan|trip)\b",
    re.IGNORECASE,
)
# Words that can legitimately precede the noun ("itinerary"/"trip") without
# THEMSELVES being a destination - both determiners (which the regex's own
# `(?:my|the|our)?` group is meant to consume, but CAN backtrack out of and
# leave for the `dest` group instead, e.g. "show my itinerary" with no real
# destination present at all) and modifiers (current/updated/...). Stripped
# from the FRONT of a captured `dest` - possibly more than one, e.g. a
# hypothetical "show my updated itinerary" - before deciding whether
# anything destination-shaped actually remains.
_ITINERARY_DEST_STOPWORDS = {"my", "the", "our", "current", "updated", "latest", "full", "new", "old"}


def match_itinerary_retrieval_destination(text: str) -> Optional[str]:
    """Returns the destination text the caller wants an itinerary for
    (e.g. "Goa" from "show my Goa itinerary"), or None if `text` doesn't
    name a specific destination this way - callers (main.py) should then
    fall through to the plain match_itinerary_retrieval() above (current-
    session retrieval) or, if that also doesn't match, to whatever routing
    already happens next. Never matches a bare determiner/modifier word
    ("my"/"the"/"current"/"updated"/...) as if it were a destination - see
    _ITINERARY_DEST_STOPWORDS.
    """
    if not text or not text.strip():
        return None
    m = _ITINERARY_RETRIEVAL_WITH_DEST_RE.search(text)
    if not m:
        return None
    words = (m.group("dest") or "").split()
    while words and words[0].lower() in _ITINERARY_DEST_STOPWORDS:
        words = words[1:]
    dest = " ".join(words).strip()
    return dest or None


def _find_day(plan: TripPlan, day_number: int) -> TripDay:
    for day in plan.days:
        if day.day_number == day_number:
            return day
    raise DayNotFoundError(day_number, len(plan.days))


def _fmt_money(value: Optional[float]) -> str:
    """$20 for a whole-dollar amount, $19.50 otherwise - matches how this
    project's own heuristic cost bands are defined (whole numbers) without
    showing a misleadingly-precise "$20.00" for what is, by construction,
    an estimate, not a live price."""
    if value is None:
        return "$0"
    return f"${int(value)}" if float(value).is_integer() else f"${value:.2f}"


def _category_label(activity: Activity) -> str:
    if activity.place is not None and activity.place.category:
        return activity.place.category.capitalize()
    return "Activity"


def _cost_table_for(activity: Activity) -> dict:
    if activity.place is not None and activity.place.category == "restaurant":
        return MEAL_COST_ESTIMATE_USD
    return ACTIVITY_COST_ESTIMATE_USD


def _current_tier(cost: Optional[float], table: dict, fallback):
    """Best-effort reverse lookup: which budget tier does this activity's
    current cost match in the given table? Falls back to the plan's own
    nominal budget_style when the cost doesn't exactly match any tier
    (e.g. this activity was already downgraded once before) - a cheaper
    default to downgrade FROM is always safer than refusing to act."""
    for style, value in table.items():
        if cost is not None and cost == value:
            return style
    return fallback


def _downgrade_activity(activity: Activity, plan_style) -> Optional[tuple[float, float]]:
    """Recompute one activity's estimated cost at the next cheaper budget
    tier. Returns (before, after) or None when the activity is already at
    the cheapest tier - never fabricates a discount past what the existing
    cost bands define."""
    table = _cost_table_for(activity)
    before = activity.estimated_cost
    current_style = _current_tier(before, table, plan_style)
    next_style = _DOWNGRADE_TIER.get(current_style)
    if next_style is None:
        return None
    after = table[next_style]
    activity.estimated_cost = after
    tier_note = f"cost reduced to {next_style.value} tier"
    activity.notes = f"{activity.notes}; {tier_note}" if activity.notes else tier_note.capitalize()
    return (before or 0.0, after)


def _downgrade_hotel(plan: TripPlan) -> Optional[tuple[float, float]]:
    duration = plan.request.duration_days or len(plan.days) or 1
    before_total = plan.budget.breakdown.get("accommodation")
    current_per_night = (before_total / duration) if before_total is not None else None
    current_style = _current_tier(current_per_night, HOTEL_RATE_PER_NIGHT_USD, plan.request.budget_style or DEFAULT_BUDGET_STYLE)
    next_style = _DOWNGRADE_TIER.get(current_style)
    if next_style is None:
        return None
    after_total = HOTEL_RATE_PER_NIGHT_USD[next_style] * duration
    plan.budget.breakdown["accommodation"] = after_total
    return (before_total or 0.0, after_total)


def _remove_restaurants_from_day(day: TripDay) -> list[Activity]:
    removed = [a for a in day.activities if a.place is not None and a.place.category == "restaurant"]
    if removed:
        day.activities = [a for a in day.activities if a not in removed]
    return removed


def _add_activities_to_day(plan: TripPlan, day: TripDay, raw_candidates: list[dict]) -> list[Activity]:
    """Add up to MAX_ACTIVITIES_ADDED_PER_REQUEST NEW activities to `day`
    from `raw_candidates` (the same {"name","lat","lon",...} shape
    utils.place_info_search.GeoapifyPlaceSearchTool returns - see
    main.py's caller, which fetches these live rather than this module
    reaching out to a tool itself). Never re-adds a place already used
    anywhere else in the trip - same global-uniqueness rule
    Agent.deterministic_planner.build_deterministic_plan already enforces
    for a fresh plan. Returns the Activity objects actually added (empty
    if none were new/available) - never invents a placeholder activity
    when live data has nothing usable."""
    used_names = {p.name.strip().lower() for p in plan.all_places}
    style = plan.request.budget_style or DEFAULT_BUDGET_STYLE
    added: list[Activity] = []
    for item in raw_candidates:
        if len(added) >= MAX_ACTIVITIES_ADDED_PER_REQUEST:
            break
        name = item.get("name") if isinstance(item, dict) else str(item)
        if not name or name.strip().lower() in used_names:
            continue
        lat = item.get("lat") if isinstance(item, dict) else None
        lon = item.get("lon") if isinstance(item, dict) else None
        address = item.get("address") if isinstance(item, dict) else None
        source_tool = (item.get("source") if isinstance(item, dict) else None) or "geoapify"
        place = Place(name=name, category="activity", latitude=lat, longitude=lon, address=address, source=Source(tool=source_tool, query="activity"))
        activity = Activity(
            title=name, place=place, estimated_cost=ACTIVITY_COST_ESTIMATE_USD.get(style, ACTIVITY_COST_ESTIMATE_USD[DEFAULT_BUDGET_STYLE]),
            currency="USD", notes="Activity pick (added by request; cost is an estimate, not a live price)",
            source=Source(tool="heuristic_estimate", query=f"activity cost for {style.value}"),
        )
        day.activities.append(activity)
        used_names.add(name.strip().lower())
        added.append(activity)
    return added


def _recompute_budget(plan: TripPlan) -> None:
    """Recompute total_estimated/daily_average from the plan's current
    activities + accommodation breakdown - the same arithmetic
    build_deterministic_plan uses, just re-run after a structural edit
    instead of at initial construction."""
    duration = plan.request.duration_days or len(plan.days) or 1
    hotel_cost = plan.budget.breakdown.get("accommodation", 0.0)
    activity_total = sum(a.estimated_cost or 0 for d in plan.days for a in d.activities)
    plan.budget.breakdown["activities_and_food"] = activity_total
    plan.budget.total_estimated = hotel_cost + activity_total
    plan.budget.daily_average = plan.budget.total_estimated / duration if duration else plan.budget.total_estimated

FOCUS_KEYWORDS = {
    "historical": (
        "historic", "historical", "heritage", "monument", "museum",
        "fort", "palace", "memorial", "temple", "mosque", "tomb",
        "observatory", "architecture",
    ),
    "nature": (
        "nature", "park", "garden", "lake", "forest", "wildlife",
        "botanical", "outdoor", "waterfall",
    ),
    "food": (
        "food", "culinary", "restaurant", "market", "cafe",
        "street food", "cuisine",
    ),
    "culture": (
        "culture", "cultural", "art", "gallery", "theatre",
        "theater", "craft", "heritage",
    ),
    "shopping": (
        "shopping", "market", "bazaar", "mall", "souvenir",
    ),
    "relaxation": (
        "relax", "relaxation", "spa", "wellness", "beach",
        "leisure", "calm",
    ),
}


def _normalize_focus(focus: Optional[str]) -> Optional[str]:
    """Map natural-language focus text to a small deterministic taxonomy."""
    if not focus:
        return None

    text = focus.strip().lower()

    # Check longer/more specific concepts first.
    for canonical, keywords in FOCUS_KEYWORDS.items():
        if any(keyword in text for keyword in keywords):
            return canonical

    return None


def _focus_score(candidate: dict, focus: str) -> int:
    """Score a live place candidate against a normalized focus.

    This is intentionally deterministic. No LLM is used to decide whether
    a returned place belongs to the requested focus.
    """
    keywords = FOCUS_KEYWORDS.get(focus, ())
    if not keywords:
        return 0

    searchable = " ".join(
        str(candidate.get(field) or "")
        for field in ("name", "category", "address")
    ).lower()

    return sum(1 for keyword in keywords if keyword in searchable)


def _select_focus_candidates(
    plan: TripPlan,
    day: TripDay,
    focus: Optional[str],
    raw_candidates: list[dict],
) -> list[dict]:
    """Return live candidates that best match the requested focus.

    Candidates already used elsewhere in the trip are excluded. Candidates
    without a usable name are ignored. No fabricated place is ever created.
    """
    normalized_focus = _normalize_focus(focus)
    if not normalized_focus:
        return []

    used_names = {
        place.name.strip().lower()
        for place in plan.all_places
    }

    scored: list[tuple[int, int, dict]] = []

    for index, candidate in enumerate(raw_candidates):
        if not isinstance(candidate, dict):
            continue

        name = str(candidate.get("name") or "").strip()
        if not name or name.lower() in used_names:
            continue

        score = _focus_score(candidate, normalized_focus)
        if score <= 0:
            continue

        # Preserve API ordering as the deterministic tie-breaker.
        scored.append((score, -index, candidate))

    scored.sort(key=lambda item: (-item[0], -item[1]))

    return [candidate for _, _, candidate in scored]
def apply_trip_modification(
    plan: TripPlan, intent: TripModificationIntent, *, new_activity_candidates: Optional[list[dict]] = None,
) -> tuple[TripPlan, str]:
    """Apply ONE recognized modification to a deep copy of `plan` (the
    original is never mutated - callers decide what to persist) and
    return (updated_plan, concise_user_facing_message).

    `concise_user_facing_message` is the COMPLETE response for this turn -
    a short, scannable summary of exactly what changed, built entirely from
    numbers this function itself just computed while mutating the plan
    (never invented, never re-derived by an LLM). Callers (main.py) return
    it directly; they do NOT append a re-rendered full itinerary.

    Every branch below touches ONLY the day(s) the request named - every
    other TripDay is untouched by construction (we mutate the copied
    day objects directly rather than rebuilding the `days` list), which is
    what satisfies this milestone's "preserve unchanged days" requirement
    without needing a separate diff/merge step.

    Raises DayNotFoundError if the named day doesn't exist in this plan -
    callers turn that into a clear message rather than silently no-op'ing
    or guessing which day was meant.
    """
    trip_before = plan.budget.total_estimated or 0.0
    plan = plan.model_copy(deep=True)
    style = plan.request.budget_style or DEFAULT_BUDGET_STYLE
    if intent.kind == "day_focus":
        day = _find_day(plan, intent.day_number)

        normalized_focus = _normalize_focus(intent.focus)
        if normalized_focus is None:
            return plan, (
                f"I couldn't map '{intent.focus}' to a supported travel focus. "
                "Try historical, nature, food, culture, shopping, or relaxation."
            )

        candidates = _select_focus_candidates(
            plan,
            day,
            intent.focus,
            new_activity_candidates or [],
        )

        if not candidates:
            return plan, (
                f"I couldn't find suitable live {normalized_focus} places "
                f"for Day {intent.day_number}. No changes were made."
            )

        day_before = day.total_cost

        # Preserve the day's non-activity structure while replacing its
        # sightseeing/activity picks with source-backed candidates.
        existing_activities = list(day.activities)

        # Keep restaurant/food entries intact. The current schema marks
        # restaurants through the activity's place/category information.
        preserved: list[Activity] = []
        for activity in existing_activities:
            category = (activity.place.category or "").lower()
            title = activity.title.lower()

            is_restaurant = (
                "restaurant" in category
                or "catering" in category
                or "restaurant" in title
                or "cafe" in title
            )

            if is_restaurant:
                preserved.append(activity)

        style = plan.request.budget_style or DEFAULT_BUDGET_STYLE
        focus_activities: list[Activity] = []

        for candidate in candidates[:MAX_ACTIVITIES_ADDED_PER_REQUEST]:
            name = str(candidate.get("name") or "").strip()
            if not name:
                continue

            lat = candidate.get("lat")
            lon = candidate.get("lon")
            address = candidate.get("address")
            source_tool = candidate.get("source") or "geoapify"

            place = Place(
                name=name,
                category="activity",
                latitude=lat,
                longitude=lon,
                address=address,
                source=Source(
                    tool=source_tool,
                    query=f"{normalized_focus} places",
                ),
            )

            focus_activities.append(
                Activity(
                    title=name,
                    place=place,
                    estimated_cost=ACTIVITY_COST_ESTIMATE_USD.get(
                        style,
                        ACTIVITY_COST_ESTIMATE_USD[DEFAULT_BUDGET_STYLE],
                    ),
                    currency="USD",
                    notes=(
                        f"{normalized_focus.title()} activity pick "
                        "(source-backed; cost is an estimate, not a live price)"
                    ),
                    source=Source(
                        tool="heuristic_estimate",
                        query=f"activity cost for {style.value}",
                    ),
                )
            )

        if not focus_activities:
            return plan, (
                f"I couldn't create suitable {normalized_focus} activities "
                f"for Day {intent.day_number}. No changes were made."
            )

        day.activities = preserved + focus_activities

        _recompute_budget(plan)

        lines = [
            f"### Day {intent.day_number} updated",
            f"Refocused the day around **{normalized_focus}**.",
            (
                f"- Activities: {len(focus_activities)} "
                f"source-backed place{'s' if len(focus_activities) != 1 else ''}"
            ),
            (
                f"- Day {intent.day_number}: "
                f"{_fmt_money(day_before)} → {_fmt_money(day.total_cost)}"
            ),
            (
                f"- Trip total: "
                f"{_fmt_money(trip_before)} → "
                f"{_fmt_money(plan.budget.total_estimated)}"
            ),
            "Your updated itinerary is saved.",
        ]

        return plan, "\n".join(lines)
    if intent.kind == "day_cheaper":
        day = _find_day(plan, intent.day_number)
        day_before = day.total_cost
        changes = [(a, _downgrade_activity(a, style)) for a in day.activities]
        changes = [(a, delta) for a, delta in changes if delta is not None]
        if not changes:
            return plan, (
                f"Day {intent.day_number} is already at the lowest available cost tier. "
                "No further reduction was possible without removing activities."
            )
        _recompute_budget(plan)
        lines = [f"### Day {intent.day_number} updated", f"Reduced estimated costs for {len(changes)} activit{'y' if len(changes) == 1 else 'ies'}."]
        lines += [f"- {_category_label(a)}: {_fmt_money(before)} → {_fmt_money(after)}" for a, (before, after) in changes]
        lines.append(f"- Day {intent.day_number}: {_fmt_money(day_before)} → {_fmt_money(day.total_cost)}")
        lines.append(f"- Trip total: {_fmt_money(trip_before)} → {_fmt_money(plan.budget.total_estimated)}")
        lines.append("Your updated itinerary is saved.")
        return plan, "\n".join(lines)

    if intent.kind == "trip_cheaper":
        changed = [_downgrade_activity(a, style) for d in plan.days for a in d.activities]
        changed = [delta for delta in changed if delta is not None]
        hotel_change = _downgrade_hotel(plan)
        if not changed and hotel_change is None:
            return plan, (
                "This trip is already at the lowest available cost tier. "
                "No further reduction was possible without removing activities."
            )
        _recompute_budget(plan)
        parts = []
        if changed:
            parts.append(f"{len(changed)} activit{'y' if len(changed) == 1 else 'ies'}")
        if hotel_change is not None:
            parts.append("accommodation")
        lines = ["### Trip updated", f"Reduced estimated costs for {' and '.join(parts)}."]
        lines.append(f"- Trip total: {_fmt_money(trip_before)} → {_fmt_money(plan.budget.total_estimated)}")
        lines.append("Your updated itinerary is saved.")
        return plan, "\n".join(lines)

    if intent.kind == "remove_restaurant_from_day":
        day = _find_day(plan, intent.day_number)
        day_before = day.total_cost
        removed = _remove_restaurants_from_day(day)
        if not removed:
            return plan, f"Day {intent.day_number} didn't have a restaurant to remove."
        _recompute_budget(plan)
        names = ", ".join(a.title for a in removed)
        lines = [
            f"### Day {intent.day_number} updated",
            f"Removed {len(removed)} restaurant{'s' if len(removed) != 1 else ''} ({names}).",
            f"- Day {intent.day_number}: {_fmt_money(day_before)} → {_fmt_money(day.total_cost)}",
            f"- Trip total: {_fmt_money(trip_before)} → {_fmt_money(plan.budget.total_estimated)}",
            "Your updated itinerary is saved.",
        ]
        return plan, "\n".join(lines)

    if intent.kind == "add_activities_to_day":
        day = _find_day(plan, intent.day_number)
        day_before = day.total_cost
        added = _add_activities_to_day(plan, day, new_activity_candidates or [])
        if not added:
            return plan, f"No new, not-already-used activities were available to add to Day {intent.day_number}."
        _recompute_budget(plan)
        names = ", ".join(a.title for a in added)
        lines = [
            f"### Day {intent.day_number} updated",
            f"Added {len(added)} new activit{'y' if len(added) == 1 else 'ies'} ({names}).",
            f"- Day {intent.day_number}: {_fmt_money(day_before)} → {_fmt_money(day.total_cost)}",
            f"- Trip total: {_fmt_money(trip_before)} → {_fmt_money(plan.budget.total_estimated)}",
            "Your updated itinerary is saved.",
        ]
        return plan, "\n".join(lines)

    raise ValueError(f"Unknown trip modification kind: {intent.kind!r}")
