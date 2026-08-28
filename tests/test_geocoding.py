"""Tests for utils/geocoding.py - destination resolution (P0).

Root cause of the "Gao"/"Goa" bug: raw, unvalidated destination text was
passed independently to every downstream tool call, with nothing ever
confirming it referred to one real, specific place. These tests cover
resolve_destination()'s confidence-based decision making - deliberately
NOT hardcoded to any specific place name (per the requirement not to
special-case "Goa"/"Gao"), using synthetic geocoding responses shaped like
Geoapify's real ones.
"""

from unittest.mock import Mock, patch

from utils.geocoding import (
    DestinationClarificationNeeded,
    GeoapifyGeocodingTool,
    ResolvedDestination,
    clarification_message,
    resolve_destination,
)


def _result(name, country, lat, lon, confidence, place_id="pid"):
    return {
        "formatted": name,
        "country": country,
        "lat": lat,
        "lon": lon,
        "rank": {"confidence": confidence},
        "place_id": place_id,
    }


def test_resolves_a_single_high_confidence_result():
    geocoder = Mock(search=Mock(return_value=[_result("Goa, India", "India", 15.2993, 74.1240, 0.95)]))
    result = resolve_destination(geocoder, "Goa")
    assert isinstance(result, ResolvedDestination)
    assert result.name == "Goa, India"
    assert result.country == "India"
    assert result.latitude == 15.2993
    assert result.longitude == 74.1240
    assert result.confidence == 0.95


def test_resolves_confidently_even_when_input_is_a_typo_of_a_different_real_place():
    # "Gao" is a real city in Mali - if geocoding confidently resolves the
    # LITERAL text to that real place, the pipeline accepts it. This is
    # deliberate: nothing here is hardcoded to "Gao"/"Goa" specifically, and
    # a general resolver can't read minds about typos. What matters is that
    # whatever gets resolved is used CONSISTENTLY downstream (see
    # Agent/deterministic_planner.resolve_trip_destination).
    geocoder = Mock(search=Mock(return_value=[_result("Gao, Mali", "Mali", 16.2708, -0.0413, 0.93)]))
    result = resolve_destination(geocoder, "Gao")
    assert isinstance(result, ResolvedDestination)
    assert result.name == "Gao, Mali"
    assert result.country == "Mali"


def test_no_results_asks_for_clarification_not_a_guess():
    geocoder = Mock(search=Mock(return_value=[]))
    result = resolve_destination(geocoder, "Xyzzyplacenotreal")
    assert isinstance(result, DestinationClarificationNeeded)
    assert result.reason == "not_found"


def test_low_confidence_top_result_asks_for_clarification():
    geocoder = Mock(search=Mock(return_value=[_result("Somewhere", "Nowhereland", 0, 0, 0.2)]))
    result = resolve_destination(geocoder, "somewhr")
    assert isinstance(result, DestinationClarificationNeeded)
    assert result.reason == "not_found"


def test_ambiguous_close_confidence_between_different_places_asks_for_clarification():
    geocoder = Mock(search=Mock(return_value=[
        _result("Georgia", "Georgia (country)", 42.0, 43.0, 0.9),
        _result("Georgia, USA", "United States", 33.0, -83.0, 0.88),
    ]))
    result = resolve_destination(geocoder, "Georgia")
    assert isinstance(result, DestinationClarificationNeeded)
    assert result.reason == "ambiguous"
    assert len(result.candidates) == 2


def test_clear_confidence_gap_between_candidates_is_not_treated_as_ambiguous():
    geocoder = Mock(search=Mock(return_value=[
        _result("Goa, India", "India", 15.3, 74.1, 0.95),
        _result("Some Obscure Place", "Elsewhere", 1.0, 2.0, 0.3),
    ]))
    result = resolve_destination(geocoder, "Goa")
    assert isinstance(result, ResolvedDestination)
    assert result.name == "Goa, India"


def test_duplicate_top_two_results_for_the_same_place_are_not_ambiguous():
    # Two results that both describe the exact same place (same label)
    # shouldn't trigger a clarification just because there are 2 results.
    geocoder = Mock(search=Mock(return_value=[
        _result("Goa, India", "India", 15.3, 74.1, 0.9),
        _result("Goa, India", "India", 15.31, 74.11, 0.85),
    ]))
    result = resolve_destination(geocoder, "Goa")
    assert isinstance(result, ResolvedDestination)


def test_geocoding_service_failure_degrades_to_lookup_failed_not_a_crash():
    geocoder = Mock(search=Mock(side_effect=RuntimeError("network error")))
    result = resolve_destination(geocoder, "Goa")
    assert isinstance(result, DestinationClarificationNeeded)
    assert result.reason == "lookup_failed"


def test_empty_query_asks_for_clarification():
    geocoder = Mock(search=Mock(return_value=[]))
    result = resolve_destination(geocoder, "   ")
    assert isinstance(result, DestinationClarificationNeeded)
    assert result.reason == "not_found"


def test_clarification_message_for_ambiguous_lists_candidates():
    clarification = DestinationClarificationNeeded(query="Georgia", reason="ambiguous", candidates=["Georgia (country)", "Georgia, USA"])
    msg = clarification_message(clarification)
    assert "Georgia (country)" in msg
    assert "Georgia, USA" in msg


def test_clarification_message_for_not_found_mentions_the_query():
    clarification = DestinationClarificationNeeded(query="Xyzzyplacenotreal", reason="not_found", candidates=[])
    msg = clarification_message(clarification)
    assert "Xyzzyplacenotreal" in msg


def test_clarification_message_for_lookup_failed_is_a_retry_prompt():
    clarification = DestinationClarificationNeeded(query="Goa", reason="lookup_failed", candidates=[])
    msg = clarification_message(clarification)
    assert "try again" in msg.lower() or "unavailable" in msg.lower()


def test_geoapify_geocoding_tool_calls_the_geocode_endpoint():
    tool = GeoapifyGeocodingTool(api_key="fake-key")
    mock_response = Mock(status_code=200)
    mock_response.raise_for_status = Mock()
    mock_response.json.return_value = {"results": [_result("Goa, India", "India", 15.3, 74.1, 0.9)]}
    with patch("utils.geocoding.requests.get", return_value=mock_response) as mock_get:
        results = tool.search("Goa")
    assert results[0]["formatted"] == "Goa, India"
    _, kwargs = mock_get.call_args
    assert kwargs.get("timeout") == 10
    assert kwargs["params"]["text"] == "Goa"
def test_city_destination_prefers_city_result_over_amenity():
    geocoder = Mock()

    geocoder.search.return_value = [
        {
            "formatted": "Delhi Eye Hospital, Disposal Road, Moga, India",
            "name": "Delhi Eye Hospital",
            "country": "India",
            "result_type": "amenity",
            "lat": 30.81,
            "lon": 75.17,
            "rank": {
                "confidence": 0.98,
                "confidence_city_level": 0.25,
            },
            "place_id": "amenity-delhi-eye",
        },
        {
            "formatted": "Delhi, India",
            "name": "Delhi",
            "city": "Delhi",
            "country": "India",
            "result_type": "city",
            "lat": 28.61,
            "lon": 77.21,
            "rank": {
                "confidence": 0.95,
                "confidence_city_level": 0.95,
            },
            "place_id": "city-delhi",
        },
    ]

    result = resolve_destination(geocoder, "Delhi")

    assert isinstance(result, ResolvedDestination)
    assert result.name == "Delhi, India"
    assert result.place_id == "city-delhi"

def test_city_destination_uses_city_level_geocoding():
    geocoder = Mock()

    geocoder.search.return_value = [
        {
            "formatted": "Delhi, India",
            "name": "Delhi",
            "city": "Delhi",
            "country": "India",
            "result_type": "city",
            "lat": 28.6139,
            "lon": 77.2090,
            "rank": {
                "confidence": 0.95,
                "confidence_city_level": 0.95,
            },
            "place_id": "city-delhi",
        }
    ]

    result = resolve_destination(geocoder, "Delhi")

    assert isinstance(result, ResolvedDestination)
    assert result.name == "Delhi, India"
    assert result.country == "India"