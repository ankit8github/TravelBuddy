"""Tests for utils/text.py's reasoning-leak sanitization (P0).

Root cause: Groq's ChatGroq defaults `reasoning_format` to "raw" when
unset, which means a reasoning-capable model (this project's qwen model)
embeds its chain-of-thought directly in the response as
`<think>...</think>`, ahead of the actual answer - and that WAS reaching
the user verbatim in a live run. The real fix is at the source
(utils/model_loader.py - see tests/test_model_loader.py for that), but
these tests cover the backstop: strip_reasoning_blocks()/sanitize_answer()
must remove reasoning content regardless of which provider or code path
produced it, and must never let a reasoning leak reach an empty-string
dead end either.
"""

from utils.text import sanitize_answer, strip_reasoning_blocks


def test_strips_a_closed_think_block():
    raw = "<think>the user wants a 5-day Goa trip, let me plan hotels first</think>Here is your itinerary."
    assert strip_reasoning_blocks(raw) == "Here is your itinerary."


def test_strips_think_block_in_the_middle_of_text():
    raw = "Sure!\n<think>reasoning here</think>\nHere is your itinerary for Goa."
    cleaned = strip_reasoning_blocks(raw)
    assert "<think>" not in cleaned
    assert "reasoning here" not in cleaned
    assert "Sure!" in cleaned
    assert "Here is your itinerary for Goa." in cleaned


def test_strips_unclosed_think_tag_through_end_of_string():
    # A response cut off mid-reasoning by a token limit has no closing tag -
    # everything from the opening tag onward must still be removed, not
    # left dangling in the output.
    raw = "<think>the user wants a 5-day trip and I should check weather first and also"
    assert strip_reasoning_blocks(raw) == ""


def test_strips_unclosed_think_tag_with_leading_text_preserved():
    raw = "Let me help with that.\n<think>still reasoning, never closed"
    cleaned = strip_reasoning_blocks(raw)
    assert cleaned == "Let me help with that."


def test_strips_multiple_reasoning_tag_variants():
    for tag in ("think", "thinking", "analysis", "reasoning"):
        raw = f"<{tag}>internal notes</{tag}>Final answer."
        assert strip_reasoning_blocks(raw) == "Final answer.", f"failed for tag <{tag}>"


def test_is_case_insensitive():
    raw = "<THINK>reasoning</THINK>Final answer."
    assert strip_reasoning_blocks(raw) == "Final answer."


def test_handles_multiple_think_blocks_in_one_response():
    raw = "<think>first thought</think>Part one.<think>second thought</think>Part two."
    cleaned = strip_reasoning_blocks(raw)
    assert "first thought" not in cleaned
    assert "second thought" not in cleaned
    assert "Part one." in cleaned
    assert "Part two." in cleaned


def test_leaves_normal_text_with_no_reasoning_tags_untouched():
    raw = "Here is your 5-day Goa itinerary with hotels and restaurants."
    assert strip_reasoning_blocks(raw) == raw


def test_leaves_markdown_formatting_intact():
    raw = "<think>plan hotels</think># Goa Trip\n\n- Day 1: Beach\n- Day 2: Fort"
    cleaned = strip_reasoning_blocks(raw)
    assert cleaned == "# Goa Trip\n\n- Day 1: Beach\n- Day 2: Fort"


def test_non_string_input_returns_empty_string_not_a_crash():
    assert strip_reasoning_blocks(None) == ""
    assert strip_reasoning_blocks(123) == ""
    assert strip_reasoning_blocks(["a", "list"]) == ""


def test_sanitize_answer_returns_cleaned_text_when_something_remains():
    raw = "<think>reasoning</think>Here is your plan."
    assert sanitize_answer(raw) == "Here is your plan."


def test_sanitize_answer_falls_back_when_entire_response_was_reasoning():
    raw = "<think>the entire response got cut off while still reasoning"
    result = sanitize_answer(raw)
    assert result == "I couldn't generate a response for that — could you rephrase or try again?"


def test_sanitize_answer_falls_back_on_empty_string():
    assert sanitize_answer("") == "I couldn't generate a response for that — could you rephrase or try again?"


def test_sanitize_answer_accepts_a_custom_fallback():
    assert sanitize_answer("<think>only reasoning", fallback="custom fallback") == "custom fallback"
