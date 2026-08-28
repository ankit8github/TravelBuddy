"""Tests for main.py's small-talk fast path.

Critical property: it must match ONLY pure small talk, never a real request
that happens to start with a greeting - a false positive here would silently
drop a real trip-planning request into a canned reply.
"""

from main import _fast_path_reply


def test_greetings_match():
    for msg in ["hi", "Hii", "hello", "Hello!", "hey", "yo", "good morning", "namaste"]:
        assert _fast_path_reply(msg) is not None, f"expected fast-path match for {msg!r}"


def test_thanks_and_bye_match():
    for msg in ["thanks", "thank you", "thx", "cheers", "bye", "goodbye", "see you"]:
        assert _fast_path_reply(msg) is not None, f"expected fast-path match for {msg!r}"


def test_capability_questions_match():
    for msg in ["what can you do?", "who are you", "help"]:
        assert _fast_path_reply(msg) is not None, f"expected fast-path match for {msg!r}"


def test_real_requests_never_match_even_if_they_start_with_a_greeting():
    real_requests = [
        "hi, plan a trip to Paris",
        "hello, I want to visit Goa for 5 days",
        "hey can you help me plan a trip to Bali",
        "Plan a trip to Goa for 5 days",
        "make day 3 cheaper",
        "what's the weather in Tokyo",
    ]
    for msg in real_requests:
        assert _fast_path_reply(msg) is None, f"fast-path incorrectly matched a real request: {msg!r}"


def test_empty_and_whitespace_only_do_not_match():
    assert _fast_path_reply("") is None
    assert _fast_path_reply("   ") is None
