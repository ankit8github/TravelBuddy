"""Tests for utils/place_info_search.py's GeoapifyPlaceSearchTool.

Root-cause fix (P0, live-confirmed): every Geoapify Places call
(attractions/restaurants/activities/transportation) was returning HTTP 400
because `/v2/places` has no free-text location parameter at all - it needs
a coordinate-based spatial `filter`/`bias`. These tests lock in the fix:
coordinates are either passed in directly (the deterministic pipeline,
which already resolved them - see Agent/deterministic_planner.py) or
resolved internally via the Geocoding API (the ReAct-loop tool wrappers,
which only ever get a bare place name from the LLM) before the Places
request is made at all.

Also covers: the fact that `search_transportation()` used the
NON-EXISTENT category `"public_transport"` (a second guaranteed-400 bug)
and now uses the real category `"railway"`; within-response
deduplication; skipping unnamed features rather than fabricating a
placeholder; and Tools/place_search_Tool.py's ReAct-loop wrappers still
producing the exact same display-text output as before (regression test
for backward compatibility).
"""

from unittest.mock import Mock, patch

import pytest
import requests

from Tools.place_search_Tool import PlaceSearchTool
from utils.place_info_search import DEFAULT_SEARCH_RADIUS_METERS, GeoapifyPlaceSearchTool


def _places_response(features, status_code=200):
    resp = Mock(status_code=status_code)
    if status_code >= 400:
        resp.raise_for_status = Mock(side_effect=requests.exceptions.HTTPError(f"{status_code} Client Error"))
    else:
        resp.raise_for_status = Mock()
    resp.json.return_value = {"features": features}
    return resp


def _geocode_response(lat, lon, status_code=200):
    resp = Mock(status_code=status_code)
    resp.raise_for_status = Mock()
    resp.json.return_value = {"results": [{"lat": lat, "lon": lon}]} if lat is not None else {"results": []}
    return resp


# ---------------------------------------------------------------------------
# Coordinates ARE the fix: every real request must carry a spatial filter,
# never the old (invalid) free-text `text` param.
# ---------------------------------------------------------------------------

def test_search_with_explicit_coordinates_sends_a_valid_spatial_filter_no_geocode_call():
    tool = GeoapifyPlaceSearchTool(api_key="fake-key")
    features = [{"properties": {"name": "Fort Aguada", "lat": 15.4925, "lon": 73.7738, "categories": ["tourism.sights"]}}]
    with patch("utils.place_info_search.requests.get", return_value=_places_response(features)) as mock_get:
        result = tool.search_attractions("Goa, India", lat=15.2993, lon=74.1240)

    mock_get.assert_called_once()  # coordinates were given - no separate geocode round trip
    _, kwargs = mock_get.call_args
    assert "text" not in kwargs["params"]  # the old, invalid parameter must never be sent again
    assert kwargs["params"]["filter"] == f"circle:74.124,15.2993,{DEFAULT_SEARCH_RADIUS_METERS}"
    assert kwargs["params"]["bias"] == "proximity:74.124,15.2993"
    assert result[0]["name"] == "Fort Aguada"


def test_search_without_coordinates_resolves_them_via_geocoding_first():
    tool = GeoapifyPlaceSearchTool(api_key="fake-key")
    features = [{"properties": {"name": "Fort Aguada", "lat": 15.4925, "lon": 73.7738}}]
    responses = [_geocode_response(15.2993, 74.1240), _places_response(features)]
    with patch("utils.place_info_search.requests.get", side_effect=responses) as mock_get:
        result = tool.search_attractions("Goa")

    assert mock_get.call_count == 2
    geocode_call, places_call = mock_get.call_args_list
    assert geocode_call.kwargs["params"]["text"] == "Goa"  # the geocode endpoint DOES take free text
    assert "circle:74.124,15.2993" in places_call.kwargs["params"]["filter"]
    assert result[0]["name"] == "Fort Aguada"


def test_search_skips_the_places_request_entirely_when_coordinates_cannot_be_resolved():
    tool = GeoapifyPlaceSearchTool(api_key="fake-key")
    with patch("utils.place_info_search.requests.get", return_value=_geocode_response(None, None)) as mock_get:
        result = tool.search_attractions("Nowhereville")

    assert result == []
    mock_get.assert_called_once()  # only the (failed) geocode attempt - never a doomed places request


def test_geocode_lookup_failure_degrades_to_empty_list_not_a_raised_exception():
    tool = GeoapifyPlaceSearchTool(api_key="fake-key")
    with patch("utils.place_info_search.requests.get", side_effect=RuntimeError("network error")):
        result = tool.search_restaurants("Goa")
    assert result == []


# ---------------------------------------------------------------------------
# HTTP 400 (the exact live-confirmed symptom) - once coordinates ARE valid,
# a genuine 400 from Geoapify still propagates so callers' own
# try/except + Tavily fallback (already in place) can handle it.
# ---------------------------------------------------------------------------

def test_http_400_from_the_places_endpoint_raises_for_the_caller_to_handle():
    tool = GeoapifyPlaceSearchTool(api_key="fake-key")
    with patch("utils.place_info_search.requests.get", return_value=_places_response([], status_code=400)):
        with pytest.raises(requests.exceptions.HTTPError):
            tool.search_attractions("Goa", lat=15.3, lon=74.1)


# ---------------------------------------------------------------------------
# Response parsing: structured dicts, coordinate/address/category/source
# preservation, skipping unnamed features, deduplication.
# ---------------------------------------------------------------------------

def test_search_returns_structured_dicts_with_coordinates_address_category_source():
    tool = GeoapifyPlaceSearchTool(api_key="fake-key")
    features = [{"properties": {
        "name": "Fort Aguada", "lat": 15.4925, "lon": 73.7738,
        "address_line2": "Fort Aguada Rd, Goa, India", "categories": ["tourism.sights", "tourism"],
    }}]
    with patch("utils.place_info_search.requests.get", return_value=_places_response(features)):
        result = tool.search_attractions("Goa", lat=15.3, lon=74.1)

    assert result == [{
        "name": "Fort Aguada", "lat": 15.4925, "lon": 73.7738,
        "address": "Fort Aguada Rd, Goa, India", "category": "tourism.sights", "source": "geoapify",
    }]


def test_search_skips_features_with_no_name_rather_than_inventing_unknown():
    tool = GeoapifyPlaceSearchTool(api_key="fake-key")
    features = [{"properties": {}}, {"properties": {"name": "Baga Beach", "lat": 15.5, "lon": 73.7}}]
    with patch("utils.place_info_search.requests.get", return_value=_places_response(features)):
        result = tool.search_restaurants("Goa", lat=15.3, lon=74.1)

    assert len(result) == 1
    assert result[0]["name"] == "Baga Beach"


def test_search_handles_malformed_response_missing_features_key():
    tool = GeoapifyPlaceSearchTool(api_key="fake-key")
    resp = Mock(status_code=200)
    resp.raise_for_status = Mock()
    resp.json.return_value = {}  # no "features" at all
    with patch("utils.place_info_search.requests.get", return_value=resp):
        result = tool.search_activities("Goa", lat=15.3, lon=74.1)
    assert result == []


def test_search_deduplicates_same_named_places_within_one_response():
    tool = GeoapifyPlaceSearchTool(api_key="fake-key")
    features = [
        {"properties": {"name": "Fort Aguada", "lat": 15.4925, "lon": 73.7738}},
        {"properties": {"name": "fort aguada", "lat": 15.4925, "lon": 73.7738}},  # case-insensitive duplicate
        {"properties": {"name": "Baga Beach", "lat": 15.5553, "lon": 73.7517}},
    ]
    with patch("utils.place_info_search.requests.get", return_value=_places_response(features)):
        result = tool.search_attractions("Goa", lat=15.3, lon=74.1)

    assert [r["name"] for r in result] == ["Fort Aguada", "Baga Beach"]


def test_search_returns_empty_list_for_genuinely_empty_geoapify_results():
    tool = GeoapifyPlaceSearchTool(api_key="fake-key")
    with patch("utils.place_info_search.requests.get", return_value=_places_response([])):
        result = tool.search_activities("Goa", lat=15.3, lon=74.1)
    assert result == []


# ---------------------------------------------------------------------------
# search_transportation - the second guaranteed-400 bug: "public_transport"
# is not a real Geoapify category.
# ---------------------------------------------------------------------------

def test_search_transportation_uses_the_real_railway_category_not_public_transport():
    tool = GeoapifyPlaceSearchTool(api_key="fake-key")
    with patch("utils.place_info_search.requests.get", return_value=_places_response([])) as mock_get:
        tool.search_transportation("Goa", lat=15.3, lon=74.1)
    _, kwargs = mock_get.call_args
    assert kwargs["params"]["categories"] == "railway"
    assert kwargs["params"]["categories"] != "public_transport"


# ---------------------------------------------------------------------------
# ReAct-loop tool wrappers (Tools/place_search_Tool.py) - unchanged
# user-visible output, now backed by the fixed search.
# ---------------------------------------------------------------------------

def test_react_loop_tool_wrapper_output_unchanged_by_the_geoapify_fix():
    with patch.dict("os.environ", {"GEOAPIFY_API_KEY": "fake-key"}):
        place_tool = PlaceSearchTool()

    place_tool.geoapify_search.search_attractions = Mock(
        return_value=[{"name": "Fort Aguada", "lat": 15.4925, "lon": 73.7738, "address": None, "category": "tourism.sights", "source": "geoapify"}]
    )
    search_attractions = next(t for t in place_tool.place_search_tool_list if t.name == "search_attractions")
    result = search_attractions.invoke({"place": "Goa"})

    assert result == "Top attractions in Goa: ['Fort Aguada']"


def test_react_loop_tool_falls_back_to_tavily_on_empty_geoapify_result():
    with patch.dict("os.environ", {"GEOAPIFY_API_KEY": "fake-key"}):
        place_tool = PlaceSearchTool()

    place_tool.geoapify_search.search_restaurants = Mock(return_value=[])
    place_tool.tavily_search.tavily_search_restaurants = Mock(return_value="Some fallback text")
    search_restaurants = next(t for t in place_tool.place_search_tool_list if t.name == "search_restaurants")
    result = search_restaurants.invoke({"place": "Goa"})

    assert "Geoapify returned no results" in result
    assert "Some fallback text" in result


def test_react_loop_tool_falls_back_to_tavily_on_a_real_400_error():
    # End-to-end regression for the exact live-confirmed failure: even
    # before the fix is in place elsewhere, this tool wrapper's own
    # try/except must still degrade to the Tavily fallback rather than
    # raising a 500 out of the ReAct loop.
    with patch.dict("os.environ", {"GEOAPIFY_API_KEY": "fake-key"}):
        place_tool = PlaceSearchTool()

    place_tool.geoapify_search.search_attractions = Mock(side_effect=requests.exceptions.HTTPError("400 Client Error"))
    place_tool.tavily_search.tavily_search_attractions = Mock(return_value="Fallback attractions text")
    search_attractions = next(t for t in place_tool.place_search_tool_list if t.name == "search_attractions")
    result = search_attractions.invoke({"place": "Goa"})

    assert "Geoapify failed" in result
    assert "Fallback attractions text" in result
