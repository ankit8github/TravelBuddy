"""Deterministic, LLM-free intent routing for simple single-purpose
requests.

A bare "what's the weather in Goa?" or "convert 500 USD to INR" doesn't
need an LLM call at all - not for extraction, not for the ReAct loop - to
be answered correctly. Before this fix, EVERY non-greeting message went
through at least the structured-extraction LLM call (see
Agent/deterministic_planner.extract_trip_request), and anything that didn't
qualify as a fresh multi-day trip fell through to the full ReAct agent (a
second LLM call, plus tool round trips) even for a single-fact question
with an obvious, unambiguous answer.

This module matches ONLY the narrow, unambiguous cases below; a message
that also carries trip-planning intent (mentions "plan", "itinerary", "N
days", ...) is deliberately left unmatched, even if it happens to also
mention weather or currency, so a real planning request is never
short-circuited into a bare single-fact answer. Anything unmatched falls
through unchanged to the existing routing in main.py (deterministic trip
pipeline, then ReAct).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

_TRIP_PLANNING_HINT_RE = re.compile(
    r"\bplan\b|\bitinerary\b|\btrip\b|\bvacation\b|\bholiday\b|\b\d+\s*-?\s*days?\b",
    re.IGNORECASE,
)

_DIRECT_WEATHER_RE = re.compile(
    r"^(?:hi+[,!]?\s*)?(?:what'?s|whats|what\s+is|show\s+me|tell\s+me|check|give\s+me)?\s*"
    r"(?:the\s+)?(?:current\s+)?weather\s*(?:like)?\s*(?:in|for|at)\s+(?P<place>[^?.!]+)[?.!\s]*$",
    re.IGNORECASE,
)

_DIRECT_CURRENCY_RE = re.compile(
    r"^(?:convert|change)\s+(?P<amount>[\d,]+(?:\.\d+)?)\s*(?P<from_cur>[A-Za-z]{3})\s+"
    r"(?:to|into|for)\s+(?P<to_cur>[A-Za-z]{3})[?.!\s]*$",
    re.IGNORECASE,
)


@dataclass
class DirectCurrencyRequest:
    amount: float
    from_currency: str
    to_currency: str


def match_direct_weather(question: str) -> Optional[str]:
    """Return the raw place text if `question` is a bare current-weather
    lookup, or None otherwise (including when it also carries trip-planning
    intent - see _TRIP_PLANNING_HINT_RE above, which takes priority so a
    real planning request always reaches the full pipeline instead)."""
    q = (question or "").strip()
    if not q or _TRIP_PLANNING_HINT_RE.search(q):
        return None
    m = _DIRECT_WEATHER_RE.match(q)
    if not m:
        return None
    place = m.group("place").strip(" ?.!,")
    return place or None


def match_direct_currency(question: str) -> Optional[DirectCurrencyRequest]:
    """Return the parsed (amount, from_currency, to_currency) if `question`
    is a bare currency conversion request, or None otherwise."""
    q = (question or "").strip()
    if not q:
        return None
    m = _DIRECT_CURRENCY_RE.match(q)
    if not m:
        return None
    try:
        amount = float(m.group("amount").replace(",", ""))
    except ValueError:
        return None
    return DirectCurrencyRequest(
        amount=amount,
        from_currency=m.group("from_cur").upper(),
        to_currency=m.group("to_cur").upper(),
    )
