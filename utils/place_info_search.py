import requests
from langchain_tavily import TavilySearch


# =========================
# GEOAPIFY SEARCH TOOL
# =========================

class GeoapifyPlaceSearchTool:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://api.geoapify.com/v2/places"

    def _search(self, place: str, categories: str):
        """
        Generic Geoapify search method
        """
        params = {
            "categories": categories,
            "text": place,
            "limit": 10,
            "apiKey": self.api_key
        }

        response = requests.get(self.base_url, params=params)
        response.raise_for_status()

        data = response.json()
        features = data.get("features", [])

        results = [
            feature["properties"].get("name", "Unknown")
            for feature in features
        ]

        return results


    def search_attractions(self, place: str):
        return self._search(place, "tourism.sights")


    def search_restaurants(self, place: str):
        return self._search(place, "catering.restaurant")


    def search_activities(self, place: str):
        return self._search(place, "entertainment")


    def search_transportation(self, place: str):
        return self._search(place, "public_transport")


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