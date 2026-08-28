"""Structured trip-planning schemas.

TravelBuddy 1.0 only ever produced a Markdown blob (the LLM's own text
response). These models give the backend a typed, validated shape for trip
data - they're the foundation Phase 6 (deterministic planner + validator)
and Phase 12 (structured frontend rendering) build on.

Nothing in the live /query pipeline populates these yet - that wiring is
Phase 6 work (turning agent tool results into a TripPlan). This module is
the schema layer itself: defined, validated, and unit tested in isolation.
The existing conversational Markdown response stays exactly as-is
(TripPlan.summary_markdown is where it lives once wiring lands), so nothing
about the current /query behavior changes because this module exists.
"""

from __future__ import annotations

import uuid
from datetime import date, datetime, timezone
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator, model_validator


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)

# Live-confirmed bug: Groq's structured-output tool-calling sometimes emits
# the STRING "None" (or "null"/an empty string) for a field it considers
# inapplicable, instead of an actual JSON null. For every non-string
# optional field (duration_days, start_date, budget_limit, budget_style,
# party_size) that fails type validation outright - and pydantic raises for
# the WHOLE model, not just that field, so a single such value used to
# silently discard a perfectly good destination + duration and fall the
# entire request back to the slow ReAct path. Only these specific,
# unambiguous null-representations are normalized here; any other string
# (e.g. "five" for duration_days) is left untouched and still validated -
# and still raises - normally. Never silently coerce a genuine mistake into
# a guess.
_NULL_LIKE_STRINGS = {"none", "null", "n/a", "na", "nil", ""}


def _normalize_null_like_string(value):
    if isinstance(value, str) and value.strip().lower() in _NULL_LIKE_STRINGS:
        return None
    return value


class BudgetStyle(str, Enum):
    BUDGET = "budget"
    MID_RANGE = "mid_range"
    LUXURY = "luxury"


class Source(BaseModel):
    """Where one piece of plan data came from.

    Lets a validator or the UI distinguish a live API result (trustworthy,
    can be cited) from an LLM estimate (should be flagged as approximate).
    """

    tool: str  # e.g. "geoapify", "openweather", "tavily", "exchangerate", "llm_estimate"
    query: Optional[str] = None
    retrieved_at: Optional[str] = None  # ISO-8601 timestamp string; caller stamps this, not this class


class Place(BaseModel):
    name: str
    category: Optional[str] = None  # e.g. "attraction", "restaurant", "hotel", "transport"
    latitude: Optional[float] = Field(default=None, ge=-90, le=90)
    longitude: Optional[float] = Field(default=None, ge=-180, le=180)
    address: Optional[str] = None
    source: Optional[Source] = None

    @property
    def has_coordinates(self) -> bool:
        return self.latitude is not None and self.longitude is not None


class Activity(BaseModel):
    title: str = Field(..., min_length=1)
    place: Optional[Place] = None
    start_time: Optional[str] = None  # "HH:MM" - kept as a plain string since not every activity is time-fixed
    duration_minutes: Optional[int] = Field(default=None, ge=0, le=1440)
    estimated_cost: Optional[float] = Field(default=None, ge=0)
    currency: str = "USD"
    notes: Optional[str] = None
    source: Optional[Source] = None

    @field_validator("start_time")
    @classmethod
    def valid_time_format(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        parts = v.split(":")
        if len(parts) != 2 or not all(p.isdigit() for p in parts):
            raise ValueError(f"start_time must be 'HH:MM', got {v!r}")
        hour, minute = int(parts[0]), int(parts[1])
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            raise ValueError(f"start_time out of range: {v!r}")
        return v


class TripDay(BaseModel):
    day_number: int = Field(..., ge=1)
    date: Optional[date] = None
    activities: list[Activity] = Field(default_factory=list)

    @field_validator("activities")
    @classmethod
    def no_duplicate_activities(cls, activities: list[Activity]) -> list[Activity]:
        seen = set()
        for a in activities:
            key = a.title.strip().lower()
            if key in seen:
                raise ValueError(f"Duplicate activity within a single day: {a.title!r}")
            seen.add(key)
        return activities

    @property
    def total_cost(self) -> float:
        return sum(a.estimated_cost or 0 for a in self.activities)


class Budget(BaseModel):
    currency: str = "USD"
    total_estimated: Optional[float] = Field(default=None, ge=0)
    daily_average: Optional[float] = Field(default=None, ge=0)
    breakdown: dict[str, float] = Field(default_factory=dict)  # e.g. {"accommodation": 400, "food": 150}
    user_budget_limit: Optional[float] = Field(default=None, ge=0)

    @property
    def over_budget(self) -> bool:
        if self.user_budget_limit is None or self.total_estimated is None:
            return False
        return self.total_estimated > self.user_budget_limit

    @property
    def overage_amount(self) -> float:
        if not self.over_budget:
            return 0.0
        return round(self.total_estimated - self.user_budget_limit, 2)  # type: ignore[operator]


class TripRequest(BaseModel):
    """The structured form of what the user asked for in a /query question."""

    destination: str = Field(..., min_length=1)
    duration_days: Optional[int] = Field(default=None, ge=1, le=60)
    start_date: Optional[date] = None
    budget_style: Optional[BudgetStyle] = None
    budget_limit: Optional[float] = Field(default=None, ge=0)
    travel_style: Optional[str] = None  # free text (solo/couple/family/adventure/...) - not worth an enum yet
    party_size: Optional[int] = Field(default=None, ge=1)
    target_currency: Optional[str] = None  # ISO 4217 code - only set if the user explicitly asked for one
    raw_question: str = Field(..., min_length=1)


class TripRequestExtraction(BaseModel):
    """LLM-facing extraction target for a single user message, evaluated with
    NO conversation history attached.

    This is deliberately looser than TripRequest (every field, including
    destination, is Optional) because it doubles as the router signal for
    Agent/deterministic_planner.py: a message only qualifies for the
    deterministic pre-fetch pipeline (see main.py) when BOTH destination and
    duration_days come back populated. Leaving them None is the CORRECT
    extraction result - not a failure - for:
      - a follow-up/edit to a plan already in conversation memory
        ("make day 3 cheaper") - there's no destination/duration in that
        sentence alone, and this extraction call is never shown prior
        conversation turns, so it can't and shouldn't guess one;
      - a simple single-fact question ("weather in Goa") - destination
        comes back set, duration_days correctly stays None, which routes it
        to the lightweight existing agent path rather than a full
        multi-day-itinerary pre-fetch it doesn't need.
    Both cases fall through to the existing ReAct-loop path unchanged, which
    already has (via the LangGraph MemorySaver checkpointer) the full
    conversation history a follow-up actually needs.
    """

    destination: Optional[str] = None
    duration_days: Optional[int] = Field(default=None, ge=1, le=60)
    start_date: Optional[date] = None
    budget_style: Optional[BudgetStyle] = None
    budget_limit: Optional[float] = Field(default=None, ge=0)
    travel_style: Optional[str] = None
    party_size: Optional[int] = Field(default=None, ge=1)
    target_currency: Optional[str] = Field(
        default=None,
        description="ISO 4217 currency code (e.g. 'EUR', 'INR') - set ONLY if the user "
        "explicitly asked for costs in, or a conversion to, a specific currency. Leave "
        "None otherwise; never guess a currency from the destination's country.",
    )

    # destination gets its own validator (rather than joining the group
    # below) because it plays a different role: a literal "None" string
    # here isn't just an optional-field hygiene issue, it would otherwise
    # be read as a real (nonsense) place name by
    # Agent.deterministic_planner.needs_full_planning() / resolve_destination
    # - triggering a pointless geocoding lookup and clarification question
    # for a place called "None" instead of correctly falling through to the
    # ReAct agent as a destination-less follow-up. Destination RESOLUTION
    # itself (confidence scoring, ambiguity, real clarification) is a
    # separate concern handled entirely by utils/geocoding.py.
    @field_validator("destination", mode="before")
    @classmethod
    def _normalize_destination_null_string(cls, v):
        return _normalize_null_like_string(v)

    @field_validator(
        "duration_days", "start_date", "budget_limit", "budget_style",
        "party_size", "target_currency", "travel_style",
        mode="before",
    )
    @classmethod
    def _normalize_optional_field_null_strings(cls, v):
        return _normalize_null_like_string(v)

    def to_trip_request(self, raw_question: str) -> "TripRequest":
        """Build a full TripRequest once destination is confirmed present.

        Callers are expected to have already checked `self.destination` is
        non-empty (that check IS the routing decision - see
        Agent/deterministic_planner.needs_full_planning) before calling this.
        """
        if not self.destination or not self.destination.strip():
            raise ValueError("Cannot build a TripRequest with no destination")
        return TripRequest(
            destination=self.destination,
            duration_days=self.duration_days,
            start_date=self.start_date,
            budget_style=self.budget_style,
            budget_limit=self.budget_limit,
            travel_style=self.travel_style,
            party_size=self.party_size,
            target_currency=self.target_currency,
            raw_question=raw_question,
        )


class DailyWeather(BaseModel):
    """One calendar day's validated weather reading - the persistable
    mirror of Agent.deterministic_planner.WeatherForecastInfo's per-day
    dict entries. temp_celsius has already been through
    utils.weather_info.normalize_temperature_celsius() by the time it
    reaches here - never a raw, possibly-Kelvin value."""

    date: date
    temp_celsius: Optional[float] = None
    description: Optional[str] = None


class TripWeather(BaseModel):
    """Real, date-validated forecast coverage for the trip - see
    Agent.deterministic_planner.WeatherForecastInfo for why `daily` only
    ever holds dates OpenWeather actually returned within the trip's date
    range, and `missing_dates` reports every requested day with no
    forecast available, rather than a gap being silently hidden."""

    daily: list[DailyWeather] = Field(default_factory=list)
    missing_dates: list[date] = Field(default_factory=list)


class CurrencyConversion(BaseModel):
    """Only present when the user gave real evidence they wanted a
    conversion (see Agent.deterministic_planner.needs_currency_conversion)
    - never a guessed "local currency" for the destination."""

    target: str
    usd_to_target_rate: float


class TripPlan(BaseModel):
    """The full structured output of a planning run - the canonical,
    persistable source of truth for one trip.

    summary_markdown preserves exactly what /query has always returned as
    `answer` - this is what keeps the existing frontend/API contract working
    unchanged even after structured planning lands.

    id/session_id/version/created_at/updated_at exist so this model can be
    persisted (see repositories/trip_plan_repository.py) and safely updated
    under optimistic concurrency control: a caller must always pass back the
    `version` it loaded, and a save only succeeds if that version still
    matches what's stored - see services/trip_plan_service.py and
    repositories/trip_plan_repository.StaleTripPlanError. All of these
    fields default so every pre-existing TripPlan(...) construction (tests,
    the deterministic planner's own internal building) keeps working
    unchanged - they only become meaningful once a caller actually persists
    the plan.

    destination_country/destination_latitude/destination_longitude mirror
    utils.geocoding.ResolvedDestination - the canonical geocoded place this
    plan is FOR, kept on the plan itself (rather than only in the
    ephemeral Agent.deterministic_planner.PlanningResult wrapper used
    while a request is being built) so a plan loaded back from storage
    still carries it. Same reasoning for `weather` (mirrors
    WeatherForecastInfo) and `validation_warnings` (mirrors what
    validate_trip_plan() computes) - both are recomputed at build/modify
    time and stamped here purely for persistence/round-tripping, not
    computed by this class itself.
    """

    id: uuid.UUID = Field(default_factory=uuid.uuid4)
    session_id: Optional[str] = None
    # AUTHENTICATION, USER OWNERSHIP & SECURE TRIP ACCESS milestone: the
    # owning user, stamped by TripPlanService.create_trip() from the
    # SERVER-established authenticated identity (main.py's current_user
    # dependency) - never from a client-supplied field. None only for a
    # TripPlan built purely in-memory/in a test that never went through the
    # service layer, or for a pre-authentication legacy row loaded back from
    # a database that predates this milestone (see the
    # 2026082700xx_add_user_ownership migration's docstring for why those
    # rows are preserved with a NULL owner rather than assigned one).
    user_id: Optional[uuid.UUID] = None
    version: int = Field(default=1, ge=1)
    created_at: datetime = Field(default_factory=_utcnow)
    updated_at: datetime = Field(default_factory=_utcnow)

    request: TripRequest
    destination_country: Optional[str] = None
    destination_latitude: Optional[float] = Field(default=None, ge=-90, le=90)
    destination_longitude: Optional[float] = Field(default=None, ge=-180, le=180)

    days: list[TripDay] = Field(default_factory=list)
    budget: Budget = Field(default_factory=Budget)
    currency_conversion: Optional[CurrencyConversion] = None
    weather: Optional[TripWeather] = None
    validation_warnings: list[str] = Field(default_factory=list)

    summary_markdown: Optional[str] = None
    sources: list[Source] = Field(default_factory=list)

    @model_validator(mode="after")
    def days_are_sequential_and_unique(self) -> "TripPlan":
        numbers = [d.day_number for d in self.days]
        if numbers != sorted(numbers):
            raise ValueError("TripDay entries must be ordered by day_number")
        if len(set(numbers)) != len(numbers):
            raise ValueError("Duplicate day_number values in plan")
        return self

    @property
    def all_places(self) -> list[Place]:
        return [a.place for d in self.days for a in d.activities if a.place is not None]

    @property
    def all_meals(self) -> list[Activity]:
        """Activities that are meals, as a distinguishable concept from
        attractions/other activities - see Place.category ("restaurant"
        is the meal category assigned by
        Agent.deterministic_planner._places_from_raw). Meals are NOT
        stored in a separate list from `days[].activities` - they're
        already there, just tagged - so this is a read-only view, not a
        second copy of the data that could drift out of sync."""
        return [a for d in self.days for a in d.activities if a.place is not None and a.place.category == "restaurant"]

    @property
    def currency(self) -> str:
        """The plan's costing currency - mirrors budget.currency. A
        top-level convenience accessor (per this milestone's canonical
        TripPlan field list) rather than a second stored value that could
        disagree with the budget it describes."""
        return self.budget.currency
