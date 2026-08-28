"""Tests for the Groq TPM-exhaustion fix in Agent/Agentic_Workflow.py.

Background: a real trip-planning request on Groq's free tier was observed
failing with a 429 "Rate limit reached ... TPM: Limit 8000" error partway
through a single request - not across separate requests. Root cause: the
ReAct loop resends the full accumulated message history, including every
prior tool result, on each of the 5-7 sequential tool-calling round trips a
single itinerary request can take.

These tests exercise the two defenses added for that (_shrink_older_tool_results
and the guarded trim_messages call) directly against synthetic message
histories, without needing a live LLM call.
"""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from Agent.Agentic_Workflow import (
    TOOL_RESULT_KEEP_RECENT,
    TOOL_RESULT_MAX_CHARS,
    CONVERSATION_TOKEN_BUDGET,
    _shrink_older_tool_results,
)
from langchain_core.messages import trim_messages
from langchain_core.messages.utils import count_tokens_approximately


def _make_single_turn_with_n_tool_calls(n, result_chars=2000):
    """One HumanMessage followed by n (AIMessage-with-tool_calls, ToolMessage)
    pairs - i.e. what state["messages"] looks like mid-way through a single
    multi-round-trip agent turn, before the user has sent a second message.
    """
    messages = [HumanMessage(content="Plan a trip to Goa for 5 days")]
    for i in range(n):
        messages.append(AIMessage(content="", tool_calls=[
            {"name": f"tool_{i}", "args": {}, "id": f"call_{i}"}
        ]))
        messages.append(ToolMessage(content="x" * result_chars, tool_call_id=f"call_{i}"))
    return messages


def test_shrink_leaves_short_histories_untouched():
    messages = _make_single_turn_with_n_tool_calls(TOOL_RESULT_KEEP_RECENT, result_chars=2000)
    shrunk = _shrink_older_tool_results(messages)
    assert shrunk == messages


def test_shrink_truncates_only_older_tool_results():
    n = 6
    assert n > TOOL_RESULT_KEEP_RECENT
    messages = _make_single_turn_with_n_tool_calls(n, result_chars=2000)
    shrunk = _shrink_older_tool_results(messages)

    tool_msgs = [m for m in shrunk if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == n  # never removed, only shrunk

    older, recent = tool_msgs[:-TOOL_RESULT_KEEP_RECENT], tool_msgs[-TOOL_RESULT_KEEP_RECENT:]
    for m in older:
        assert len(m.content) <= TOOL_RESULT_MAX_CHARS + len(" …[older tool result trimmed to save tokens]")
        assert "trimmed to save tokens" in m.content
    for m in recent:
        assert len(m.content) == 2000  # untouched


def test_shrink_never_orphans_a_tool_call():
    # Every AIMessage.tool_calls id must still have a matching ToolMessage
    # with the same tool_call_id after shrinking - Groq's OpenAI-compatible
    # API rejects a request where that pairing is broken.
    messages = _make_single_turn_with_n_tool_calls(8, result_chars=3000)
    shrunk = _shrink_older_tool_results(messages)

    call_ids = {
        tc["id"]
        for m in shrunk if isinstance(m, AIMessage)
        for tc in (m.tool_calls or [])
    }
    tool_msg_ids = {m.tool_call_id for m in shrunk if isinstance(m, ToolMessage)}
    assert call_ids == tool_msg_ids


def test_shrink_preserves_message_order_and_count():
    messages = _make_single_turn_with_n_tool_calls(6, result_chars=1000)
    shrunk = _shrink_older_tool_results(messages)
    assert len(shrunk) == len(messages)
    assert [type(m) for m in shrunk] == [type(m) for m in messages]


def test_guarded_trim_falls_back_when_single_turn_exceeds_budget():
    # Regression test for a real failure mode found while building this fix:
    # trim_messages(strategy="last", start_on="human") returns an EMPTY list
    # (not a partially-trimmed one) when the only turn present already
    # exceeds max_tokens, because it can't drop part of a turn without
    # violating start_on="human". Blindly using that result would wipe out
    # the user's actual question. The agent_function guard
    # (`if trimmed: history = trimmed`) must keep the original history in
    # that case instead.
    messages = _make_single_turn_with_n_tool_calls(6, result_chars=2000)
    trimmed = trim_messages(
        messages,
        max_tokens=50,  # deliberately far too small for this turn alone
        token_counter=count_tokens_approximately,
        strategy="last",
        start_on="human",
        include_system=False,
    )
    assert trimmed == []  # documents the actual (surprising) library behavior

    # What agent_function actually does with that result:
    history = messages
    if trimmed:
        history = trimmed
    assert history == messages
    assert any(isinstance(m, HumanMessage) for m in history)


def test_guarded_trim_drops_older_turns_when_a_newer_one_fits():
    older_turn = _make_single_turn_with_n_tool_calls(4, result_chars=500)
    newer_turn = [HumanMessage(content="make day 3 cheaper"), AIMessage(content="Sure, updated day 3.")]
    messages = older_turn + newer_turn

    trimmed = trim_messages(
        messages,
        max_tokens=100,
        token_counter=count_tokens_approximately,
        strategy="last",
        start_on="human",
        include_system=False,
    )
    assert trimmed  # non-empty: the newer, smaller turn fits on its own
    assert trimmed[0] == newer_turn[0]
    assert trimmed[-1] == newer_turn[-1]
    assert count_tokens_approximately(trimmed) <= CONVERSATION_TOKEN_BUDGET
