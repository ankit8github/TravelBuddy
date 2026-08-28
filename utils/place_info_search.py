"""Geoapify Places API (v2) integration - see the GeoapifyPlaceSearchTool
docstring below for the root-cause fix to a live-confirmed bug: every
attractions/restaurants/activities/transportation pre-fetch call was
returning HTTP 400.

Root cause (confirmed against Geoapify's current API docs, not guessed):
`/v2/places` has NO free-text location parameter. The old code sent
`text=<place name>` - a parameter that endpoint doesn't accept at all (that
`text` param belongs to the separate Geocoding API, `/v1/geocode/search`,
already used elsewhere in this project - see utils/geocoding.py). Geoapify
requires a spatial control, `filter` and/or `bias`, expressed in
COORDINATES: e.g. `filter=circle:<lon>,<lat>,<radius_meters>`. Sending
neither is a 400, and there is no way to make the Places endpoint resolve
a place name itself - the caller has to geocode first. A second, separate
bug: `search_transportation()` used the category string `"public_transport"`,
which does not exist in Geoapify's category tree at all (also a guaranteed
400) - see `search_transportation()`'s own docstring for the category
actually used instead.
"""

import logging
from typing import Optional

import requests
from langchain_tavily import TavilySearch

from utils.redaction import redact_secrets

logger = logging.getLogger("travelbuddy")

GEOAPIFY_GEOCODE_URL = "https://api.geoapify.com/v1/geocode/search"

# City-scale, not country-scale: a resolved destination like "Goa, India"
# geocodes to ONE point (roughly the state's centroid), and a fixed radius
# from that point can never cover every attraction in a large region -
# that's an inherent limitation of "one destination -> one coordinate",
# not something this radius value can fully solve. 30km is a deliberate
# middle ground: wide enough to cover a city and its immediate surroundings,
# narrow enough that a "Goa" search doesn't start returning results from
# unrelated parts of India.
DEFAULT_SEARCH_RADIUS_METERS = 30_000


def _dedupe_places(places: list[dict]) -> list[dict]:
    """Remove same-name duplicates WITHIN one Geoapify response (distinct
    from Agent.deterministic_planner.build_deterministic_plan's GLOBAL,
    cross-day uniqueness rule - that one prevents the same place being
    assigned to two different days; this one prevents Geoapify itself
    (or a combined geoapify+tavily result set) from handing the planner
    the same place twice for the SAME category)."""
    seen = set()
    deduped = []
    for place in places:
        key = place["name"].strip().lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(place)
    return deduped


# =========================
# GEOAPIFY SEARCH TOOL
# =========================

class GeoapifyPlaceSearchTool:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://api.geoapify.com/v2/places"

    def _resolve_coordinates(self, place: str) -> Optional[tuple[float, float]]:
        """Best-effort (lat, lon) lookup via Geoapify's Geocoding API, used
        ONLY when a caller doesn't already have coordinates for `place` -
        see `_search()`. Callers that already resolved a canonical
        destination (Agent.deterministic_planner.gather_trip_data, which
        has utils.geocoding.ResolvedDestination from the destination-
        resolution step) should pass lat/lon directly instead of paying for
        a second geocoding call here; this fallback exists for callers that
        only ever get a bare place name - the ReAct-loop tool wrappers in
        Tools/place_search_Tool.py, where the LLM supplies just a string.

        Never raises: a lookup failure here means "cannot search Geoapify
        Places for this request" (see `_search()`'s handling), not "crash
        the whole tool call" - the caller's own try/except + Tavily
        fallback (already in place in both call sites) takes over from
        there, same as any other Geoapify failure.
        """
        try:
            response = requests.get(
                GEOAPIFY_GEOCODE_URL,
                params={"text": place, "apiKey": self.api_key, "limit": 1, "format": "json"},
                timeout=10,
            )
            response.raise_for_status()
            results = response.json().get("results", [])
            if not results:
                return None
            lat, lon = results[0].get("lat"), results[0].get("lon")
            if lat is None or lon is None:
                return None
            return float(lat), float(lon)
        except Exception as e:
            logger.warning("Geoapify coordinate lookup failed for %r: %s", place, redact_secrets(str(e)))
            return None

    def _search(
        self, place: str, categories: str, lat: Optional[float] = None, lon: Optional[float] = None,
    ) -> list[dict]:
        """Query Geoapify's Places API for `categories` near `place`.

        Returns a list of dicts: {"name", "lat", "lon", "address",
        "category", "source": "geoapify"} - structured (not just names) so
        the deterministic planner (Agent/deterministic_planner.py) can
        build Place objects with real coordinates/addresses/category
        instead of leaving them None. Callers that only need display text
        (the ReAct-loop tool wrappers in Tools/place_search_Tool.py)
        extract just the name, preserving their exact prior string output.

        A feature with no name is skipped rather than shown as a
        placeholder like "Unknown" - this project never invents place data,
        and a name-less "Unknown" recommendation is exactly that.

        `lat`/`lon`: pass the ALREADY-resolved destination coordinates when
        you have them (the deterministic pipeline does, via
        utils.geocoding.resolve_destination) to skip a redundant geocoding
        call and guarantee every category searches the exact same point.
        When omitted, this resolves them itself via `_resolve_coordinates()`
        - if that fails (place not found, geocoding unavailable), this
        returns an empty list rather than attempting a request Geoapify is
        guaranteed to reject with no spatial filter at all.
        """
        if lat is None or lon is None:
            resolved = self._resolve_coordinates(place)
            if resolved is None:
                logger.warning(
                    "Could not resolve coordinates for %r - skipping Geoapify places search (categories=%s)",
                    place, categories,
                )
                return []
            lat, lon = resolved

        params = {
            "categories": categories,
            "filter": f"circle:{lon},{lat},{DEFAULT_SEARCH_RADIUS_METERS}",
            "bias": f"proximity:{lon},{lat}",
            "limit": 10,
            "apiKey": self.api_key,
        }

        # Without a timeout, requests.get() blocks forever if Geoapify accepts
        # the connection but never responds - that silently hangs the entire
        # agent loop with no error, no log line, nothing.
        response = requests.get(self.base_url, params=params, timeout=10)
        response.raise_for_status()

        data = response.json()
        features = data.get("features", [])

        results = []
        for feature in features:
            props = feature.get("properties", {}) or {}
            name = props.get("name")
            if not name:
                continue
            categories_list = props.get("categories") or []
            results.append({
                "name": name,
                "lat": props.get("lat"),
                "lon": props.get("lon"),
                "address": props.get("address_line2") or props.get("formatted"),
                "category": categories_list[0] if categories_list else None,
                "source": "geoapify",
            })

        return _dedupe_places(results)

    def search_attractions(self, place: str, lat: Optional[float] = None, lon: Optional[float] = None):
        return self._search(place, "tourism.sights", lat, lon)

    def search_restaurants(self, place: str, lat: Optional[float] = None, lon: Optional[float] = None):
        return self._search(place, "catering.restaurant", lat, lon)

    def search_activities(self, place: str, lat: Optional[float] = None, lon: Optional[float] = None):
        return self._search(place, "entertainment", lat, lon)

    def search_activities_by_focus(
        self,
        place: str,
        focus: str,
        lat: Optional[float] = None,
        lon: Optional[float] = None,
    ):
        """Search Geoapify using a deterministic travel-focus taxonomy.

        The caller is responsible for normalizing the user's natural-language
        focus before calling this method. Unknown focuses intentionally return
        an empty list rather than falling back to a generic category.
        """
        focus_categories = {
            "historical": "tourism.sights",
            "nature": "natural,leisure.park,leisure.park.nature_reserve",
            "food": "catering.restaurant,catering.cafe",
            "culture": "tourism.sights",
            "shopping": "commercial.shopping_mall,commercial.marketplace",
            "relaxation": "leisure.park,leisure.spa,beach",
        }

        categories = focus_categories.get(focus)
        if not categories:
            return []

        return self._search(place, categories, lat, lon)

    def search_transportation(self, place: str, lat: Optional[float] = None, lon: Optional[float] = None):
        # "public_transport" is NOT a valid Geoapify category (confirmed
        # against current docs) - that was the second guaranteed-400 bug
        # for this category specifically. Geoapify's Places API has no
        # generic "bus stop"/"transit stop" category at all; "railway"
        # (train/metro/tram stations) is the closest real category to
        # "transportation" it actually offers. Broader transportation
        # guidance (taxis, buses, ride-hailing) is already covered by the
        # existing Tavily fallback text (see gather_trip_data/
        # tavily_search_transportation) - this category was always the
        # weakest of the four, and stays that way for a real reason, not
        # an oversight.
        return self._search(place, "railway", lat, lon)


# =========================
# TAVILY FALLBACK TOOL
# =========================

class TavilyPlaceSearchTool:
    def __init__(self):
        pass

    def _tavily_query(self, query: str):
        tavily_tool = TavilySearch(topic="general", include_answer="advanced")
        result = tavily_tool.invoke({"query": query})

        if isinstance(result, dict) and result.get("answer"):
            return result["answer"]

        return result


    def tavily_search_attractions(self, place: str):
        return self._tavily_query(
            f"Top tourist attractions in and around {place}"
        )


    def tavily_search_restaurants(self, place: str):
        return self._tavily_query(
            f"Top restaurants and eateries in and around {place}"
        )


    def tavily_search_activity(self, place: str):
        return self._tavily_query(
            f"Popular activities in and around {place}"
        )


    def tavily_search_transportation(self, place: str):
        return self._tavily_query(
            f"Transportation options available in {place}"
        )
