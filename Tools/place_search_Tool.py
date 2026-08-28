import os
from typing import List
from dotenv import load_dotenv
from langchain.tools import tool

from utils.geocoding import GeoapifyGeocodingTool
from utils.place_info_search import GeoapifyPlaceSearchTool, TavilyPlaceSearchTool
from utils.redaction import redact_secrets


class PlaceSearchTool:
    def __init__(self):
        load_dotenv()

        self.geoapify_api_key = os.getenv("GEOAPIFY_API_KEY")
        if not self.geoapify_api_key:
            raise ValueError("GEOAPIFY_API_KEY not found in environment variables")

        self.geoapify_search = GeoapifyPlaceSearchTool(self.geoapify_api_key)
        self.tavily_search = TavilyPlaceSearchTool()
        # Same Geoapify account/key as self.geoapify_search - Geocoding is a
        # separate endpoint of the same API, not new infrastructure. Used by
        # Agent/deterministic_planner.resolve_trip_destination() to turn raw
        # destination text into one canonical, confidence-checked place
        # before any other tool call touches it.
        self.geocoder = GeoapifyGeocodingTool(self.geoapify_api_key)

        self.place_search_tool_list = self._setup_tools()

    def _safe_tavily_fallback(self, tavily_fn, place: str) -> str:
        """Run a Tavily fallback search without ever letting it crash the tool call.

        If Tavily itself fails (bad/missing API key, network error, etc.) this
        returns a plain-text notice instead of raising, so a broken fallback
        can never take down the whole /query request.
        """
        try:
            return tavily_fn(place)
        except Exception as e:
            # Never echo a raw exception string into a tool result: several
            # of this project's HTTP calls embed their API key directly in
            # the request URL (see utils/redaction.py), and a tool result
            # is fed straight back into the next LLM call's prompt - a
            # genuine exfiltration path, not just a logging concern.
            return f"(fallback search also unavailable: {redact_secrets(str(e))})"

    @staticmethod
    def _names(structured_results) -> list:
        """Geoapify._search() now returns structured dicts (name/lat/lon) -
        see utils/place_info_search.py - so the ReAct-loop tools, which only
        ever displayed names to the LLM, extract just the name here. This
        keeps this file's own output text byte-for-byte identical to before
        that change."""
        return [r["name"] if isinstance(r, dict) else r for r in structured_results]

    def _setup_tools(self) -> List:
        """Setup all tools for the place search tool"""

        @tool
        def search_attractions(place: str) -> str:
            """Search attractions of a place"""
            try:
                result = self._names(self.geoapify_search.search_attractions(place))
                if result:
                    return f"Top attractions in {place}: {result}"
                fallback = self._safe_tavily_fallback(self.tavily_search.tavily_search_attractions, place)
                return f"Geoapify returned no results. Fallback results: {fallback}"
            except Exception as e:
                fallback = self._safe_tavily_fallback(self.tavily_search.tavily_search_attractions, place)
                return f"Geoapify failed ({redact_secrets(str(e))}). Fallback results: {fallback}"

        @tool
        def search_restaurants(place: str) -> str:
            """Search restaurants of a place"""
            try:
                result = self._names(self.geoapify_search.search_restaurants(place))
                if result:
                    return f"Top restaurants in {place}: {result}"
                fallback = self._safe_tavily_fallback(self.tavily_search.tavily_search_restaurants, place)
                return f"Geoapify returned no results. Fallback results: {fallback}"
            except Exception as e:
                fallback = self._safe_tavily_fallback(self.tavily_search.tavily_search_restaurants, place)
                return f"Geoapify failed ({redact_secrets(str(e))}). Fallback results: {fallback}"

        @tool
        def search_activities(place: str) -> str:
            """Search activities of a place"""
            try:
                result = self._names(self.geoapify_search.search_activities(place))
                if result:
                    return f"Top activities in {place}: {result}"
                fallback = self._safe_tavily_fallback(self.tavily_search.tavily_search_activity, place)
                return f"Geoapify returned no results. Fallback results: {fallback}"
            except Exception as e:
                fallback = self._safe_tavily_fallback(self.tavily_search.tavily_search_activity, place)
                return f"Geoapify failed ({redact_secrets(str(e))}). Fallback results: {fallback}"

        @tool
        def search_transportation(place: str) -> str:
            """Search transportation options of a place"""
            try:
                result = self._names(self.geoapify_search.search_transportation(place))
                if result:
                    return f"Transportation options in {place}: {result}"
                fallback = self._safe_tavily_fallback(self.tavily_search.tavily_search_transportation, place)
                return f"Geoapify returned no results. Fallback results: {fallback}"
            except Exception as e:
                fallback = self._safe_tavily_fallback(self.tavily_search.tavily_search_transportation, place)
                return f"Geoapify failed ({redact_secrets(str(e))}). Fallback results: {fallback}"

        return [
            search_attractions,
            search_restaurants,
            search_activities,
            search_transportation,
        ]
