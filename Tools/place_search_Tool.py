import os
from typing import List
from dotenv import load_dotenv
from langchain.tools import tool

from utils.place_info_search import GeoapifyPlaceSearchTool, TavilyPlaceSearchTool


class PlaceSearchTool:
    def __init__(self):
        load_dotenv()

        self.geoapify_api_key = os.getenv("GEOAPIFY_API_KEY")
        if not self.geoapify_api_key:
            raise ValueError("GEOAPIFY_API_KEY not found in environment variables")

        self.geoapify_search = GeoapifyPlaceSearchTool(self.geoapify_api_key)
        self.tavily_search = TavilyPlaceSearchTool()

        self.place_search_tool_list = self._setup_tools()

    def _setup_tools(self) -> List:
        """Setup all tools for the place search tool"""

        @tool
        def search_attractions(place: str) -> str:
            """Search attractions of a place"""
            try:
                result = self.geoapify_search.search_attractions(place)
                if result:
                    return f"Top attractions in {place}: {result}"
            except Exception as e:
                tavily_result = self.tavily_search.tavily_search_attractions(place)
                return f"Geoapify failed ({e}). Fallback results: {tavily_result}"

        @tool
        def search_restaurants(place: str) -> str:
            """Search restaurants of a place"""
            try:
                result = self.geoapify_search.search_restaurants(place)
                if result:
                    return f"Top restaurants in {place}: {result}"
            except Exception as e:
                tavily_result = self.tavily_search.tavily_search_restaurants(place)
                return f"Geoapify failed ({e}). Fallback results: {tavily_result}"

        @tool
        def search_activities(place: str) -> str:
            """Search activities of a place"""
            try:
                result = self.geoapify_search.search_activities(place)
                if result:
                    return f"Top activities in {place}: {result}"
            except Exception as e:
                tavily_result = self.tavily_search.tavily_search_activity(place)
                return f"Geoapify failed ({e}). Fallback results: {tavily_result}"

        @tool
        def search_transportation(place: str) -> str:
            """Search transportation options of a place"""
            try:
                result = self.geoapify_search.search_transportation(place)
                if result:
                    return f"Transportation options in {place}: {result}"
            except Exception as e:
                tavily_result = self.tavily_search.tavily_search_transportation(place)
                return f"Geoapify failed ({e}). Fallback results: {tavily_result}"

        return [
            search_attractions,
            search_restaurants,
            search_activities,
            search_transportation,
        ]