"""Destination resolution via Geoapify's Geocoding API.

This module resolves free-text destination input to one canonical,
geocoded place before the rest of the deterministic planning pipeline
uses it.

The important invariant is:

    raw destination
        -> one geocoding resolution
        -> canonical name + country + coordinates
        -> all downstream calls use that resolved destination

For city-style destinations, city-level Geoapify results are preferred
over unrelated amenities whose names happen to contain the city name.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import requests

from utils.redaction import redact_secrets

logger = logging.getLogger("travelbuddy")

GEOCODE_URL = "https://api.geoapify.com/v1/geocode/search"

# Geoapify confidence is on a 0-1 scale.
MIN_CONFIDENCE = 0.5

# If two genuinely different candidates are very close in confidence,
# do not silently guess between them.
AMBIGUITY_MARGIN = 0.15


@dataclass
class ResolvedDestination:
    """A single canonical, geocoded destination."""

    query: str
    name: str
    country: Optional[str]
    latitude: Optional[float]
    longitude: Optional[float]
    confidence: Optional[float]
    place_id: Optional[str] = None


@dataclass
class DestinationClarificationNeeded:
    """Returned when the destination cannot safely be resolved."""

    query: str
    reason: str
    candidates: list[str]


class GeoapifyGeocodingTool:
    """Small wrapper around Geoapify's geocoding endpoint."""

    def __init__(self, api_key: str):
        self.api_key = api_key

    def search(
        self,
        query: str,
        limit: int = 3,
        *,
        city_only: bool = False,
    ) -> list[dict]:
        """Search Geoapify for a destination.

        When city_only=True, request city-level results. This is useful
        for destination queries such as "Delhi", where an unrestricted
        search can otherwise return an amenity such as "Delhi Eye
        Hospital" before the actual city result.
        """
        params = {
            "text": query,
            "apiKey": self.api_key,
            "limit": limit,
            "format": "json",
        }

        if city_only:
            params["type"] = "city"

        try:
            response = requests.get(
                GEOCODE_URL,
                params=params,
                timeout=10,
            )
            response.raise_for_status()

            data = response.json()

            return data.get("results", [])

        except Exception:
            # Preserve the original exception behavior for callers/tests.
            raise


def _candidate_label(result: dict) -> str:
    """Create a human-readable candidate description."""

    name = (
        result.get("formatted")
        or result.get("city")
        or result.get("name")
        or "Unknown place"
    )

    country = result.get("country")

    if not country or country in name:
        return str(name)

    return f"{name}, {country}"


def _confidence(result: dict) -> Optional[float]:
    """Read Geoapify's general confidence score."""

    rank = result.get("rank") or {}
    confidence = rank.get("confidence")

    if isinstance(confidence, (int, float)):
        return float(confidence)

    return None


def _city_confidence(result: dict) -> Optional[float]:
    """Read Geoapify's city-level confidence score."""

    rank = result.get("rank") or {}
    confidence = rank.get("confidence_city_level")

    if isinstance(confidence, (int, float)):
        return float(confidence)

    return None


def _looks_like_city_destination(query: str) -> bool:
    """Return True for simple destination/city-style queries.

    We deliberately keep this conservative. Queries containing obvious
    address/location detail should continue through the normal geocoder.
    """

    normalized = " ".join((query or "").strip().split())

    if not normalized:
        return False

    # A simple destination such as "Delhi", "Goa", "Mumbai", etc.
    # is city-like. A longer address/query is left unrestricted.
    return (
        len(normalized.split()) <= 3
        and not any(
            marker in normalized.lower()
            for marker in (
                ",",
                " road",
                " street",
                " st ",
                " avenue",
                " ave ",
                " highway",
                " hospital",
                " hotel",
                " restaurant",
                " airport",
            )
        )
    )


def _select_city_result(
    results: list[dict],
) -> Optional[dict]:
    """Prefer a genuine city-level result when Geoapify provides one."""

    city_results = [
        result
        for result in results
        if str(result.get("result_type", "")).lower() == "city"
    ]

    if not city_results:
        return None

    # Prefer the candidate with the strongest city-level confidence.
    city_results.sort(
        key=lambda result: (
            _city_confidence(result)
            if _city_confidence(result) is not None
            else -1.0,
            _confidence(result)
            if _confidence(result) is not None
            else -1.0,
        ),
        reverse=True,
    )

    return city_results[0]


def resolve_destination(
    geocoder: GeoapifyGeocodingTool,
    query: str,
):
    """Resolve free-text destination to a canonical place.

    Returns either ResolvedDestination or DestinationClarificationNeeded.
    It never lets a geocoding failure crash the planning pipeline.
    """

    query = (query or "").strip()

    if not query:
        return DestinationClarificationNeeded(
            query=query,
            reason="not_found",
            candidates=[],
        )

    city_like = _looks_like_city_destination(query)

    try:
        # For a simple city-style destination, ask Geoapify specifically
        # for city-level results. This prevents "Delhi" from becoming
        # "Delhi Eye Hospital" simply because the amenity has a high
        # general confidence score.
        results = geocoder.search(
            query,
            limit=3,
            city_only=city_like,
        )

    except TypeError:
        # Some test/mocked geocoders expose the older two-argument
        # signature. Fall back to that without changing production
        # behavior.
        try:
            results = geocoder.search(query, limit=3)
        except Exception as e:
            logger.warning(
                "Destination geocoding failed for %r: %s",
                query,
                redact_secrets(str(e)),
            )
            return DestinationClarificationNeeded(
                query=query,
                reason="lookup_failed",
                candidates=[],
            )

    except Exception as e:
        # Geoapify's request URL contains the API key, so always redact
        # exception text before logging it.
        logger.warning(
            "Destination geocoding failed for %r: %s",
            query,
            redact_secrets(str(e)),
        )

        return DestinationClarificationNeeded(
            query=query,
            reason="lookup_failed",
            candidates=[],
        )

    if not results:
        return DestinationClarificationNeeded(
            query=query,
            reason="not_found",
            candidates=[],
        )

    # For city-like destinations, prefer an actual city result when one
    # is available. This is the important fix for cases such as:
    #
    #   Delhi Eye Hospital, Moga
    #   Delhi, India
    #
    # where the first result may have a higher general confidence but is
    # obviously not the requested city.
    if city_like:
        city_result = _select_city_result(results)

        if city_result is not None:
            city_confidence = _city_confidence(city_result)
            general_confidence = _confidence(city_result)

            effective_confidence = (
                city_confidence
                if city_confidence is not None
                else general_confidence
            )

            if (
                effective_confidence is not None
                and effective_confidence < MIN_CONFIDENCE
            ):
                return DestinationClarificationNeeded(
                    query=query,
                    reason="not_found",
                    candidates=[
                        _candidate_label(result)
                        for result in results[:3]
                    ],
                )

            return ResolvedDestination(
                query=query,
                name=_candidate_label(city_result),
                country=city_result.get("country"),
                latitude=city_result.get("lat"),
                longitude=city_result.get("lon"),
                confidence=effective_confidence,
                place_id=city_result.get("place_id"),
            )

    # Normal unrestricted destination resolution.
    top = results[0]
    top_confidence = _confidence(top)

    if (
        top_confidence is not None
        and top_confidence < MIN_CONFIDENCE
    ):
        return DestinationClarificationNeeded(
            query=query,
            reason="not_found",
            candidates=[
                _candidate_label(result)
                for result in results[:3]
            ],
        )

    if len(results) > 1 and top_confidence is not None:
        runner_up_confidence = _confidence(results[1])

        top_label = _candidate_label(top)
        runner_up_label = _candidate_label(results[1])

        if (
            runner_up_confidence is not None
            and (top_confidence - runner_up_confidence)
            < AMBIGUITY_MARGIN
            and top_label != runner_up_label
        ):
            return DestinationClarificationNeeded(
                query=query,
                reason="ambiguous",
                candidates=[
                    _candidate_label(result)
                    for result in results[:3]
                ],
            )

    return ResolvedDestination(
        query=query,
        name=_candidate_label(top),
        country=top.get("country"),
        latitude=top.get("lat"),
        longitude=top.get("lon"),
        confidence=top_confidence,
        place_id=top.get("place_id"),
    )


def clarification_message(
    clarification: DestinationClarificationNeeded,
) -> str:
    """Turn a clarification result into the user-facing message."""

    if clarification.reason == "lookup_failed":
        return (
            f'I couldn\'t verify the destination "{clarification.query}" '
            "right now (location lookup is temporarily unavailable) - "
            "could you try again in a moment?"
        )

    if (
        clarification.reason == "ambiguous"
        and clarification.candidates
    ):
        options = "; ".join(clarification.candidates)

        return (
            f'There\'s more than one place matching '
            f'"{clarification.query}" - did you mean one of these: '
            f"{options}? Let me know which one and I'll plan the trip."
        )

    return (
        f'I couldn\'t find a place called "{clarification.query}" - '
        "could you double-check the spelling, or add a bit more detail "
        "(like a country or region)?"
    )