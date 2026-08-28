"""Shared text-normalization helpers.

Split out of main.py so Agent/deterministic_planner.py can reuse
extract_text() too (its synthesis LLM call goes through the exact same
provider fallback chain as the ReAct agent, so it can hit the exact same
Gemini-list-content shape) without main.py importing deterministic_planner
and deterministic_planner importing main - that would be a circular import.
"""

import re

# Root cause of the reasoning-leak bug (P0): Groq's qwen model is a
# reasoning model, and ChatGroq's `reasoning_format` defaults to "raw" if
# never set - which means Groq's API itself puts the model's chain-of-thought
# directly in the response content as `<think>...</think>`, before the
# actual answer. The real fix is at the source (see
# utils/model_loader.py - reasoning_format="hidden" for Groq, reasoning=False
# for Ollama's own equivalent setting), but this sanitizer is the backstop:
# it runs at the single point every code path (ReAct agent, deterministic
# pipeline, any future path) funnels its final answer through before it
# reaches the API response, so a reasoning leak can never reach the user
# even if a provider-level setting is missed, misconfigured, or a future
# model/provider swap reintroduces the behavior.
#
# Matches <think>, <thinking>, <analysis>, <reasoning> (case-insensitive,
# multi-line). Also strips an UNCLOSED tag through to the end of the string -
# a response cut off by max_tokens mid-reasoning would otherwise leak the
# opening tag and everything after it.
_REASONING_TAG_NAMES = ("think", "thinking", "analysis", "reasoning")
_CLOSED_REASONING_BLOCK_RE = re.compile(
    r"<\s*(" + "|".join(_REASONING_TAG_NAMES) + r")\b[^>]*>.*?<\s*/\s*\1\s*>",
    re.IGNORECASE | re.DOTALL,
)
_UNCLOSED_REASONING_TAG_RE = re.compile(
    r"<\s*(" + "|".join(_REASONING_TAG_NAMES) + r")\b[^>]*>.*\Z",
    re.IGNORECASE | re.DOTALL,
)


def strip_reasoning_blocks(text: str) -> str:
    """Remove any <think>/<thinking>/<analysis>/<reasoning> block from
    model output text, closed or not. Never raises - given non-string
    input it returns an empty string rather than letting a formatting bug
    here become the thing that breaks every response.
    """
    if not isinstance(text, str):
        return ""
    cleaned = _CLOSED_REASONING_BLOCK_RE.sub("", text)
    cleaned = _UNCLOSED_REASONING_TAG_RE.sub("", cleaned)
    return cleaned.strip()


def sanitize_answer(text: str, fallback: str = "I couldn't generate a response for that — could you rephrase or try again?") -> str:
    """The single choke point every /query answer should pass through
    right before it's returned to the client, regardless of which code
    path produced it (fast-path, ReAct agent, deterministic pipeline).
    Strips any reasoning leakage and guarantees a non-empty result - if
    stripping reasoning leaves nothing behind (the entire response WAS
    reasoning, e.g. truncated mid-think by a token limit), returns
    `fallback` instead of an empty string.
    """
    cleaned = strip_reasoning_blocks(text)
    return cleaned if cleaned else fallback


def extract_text(content) -> str:
    """Normalize a LangChain message's .content into a plain string.

    Different providers shape .content differently. Groq/Ollama (OpenAI-style)
    models usually return a plain string. Gemini (via langchain-google-genai)
    can return a list of content blocks instead, e.g.
    [{"type": "text", "text": "..."}], especially after tool-calling turns.
    If that list ever reaches the frontend as-is, react-markdown throws
    (it requires a string child), which crashes the whole React tree with
    no error boundary -> blank white page after submitting a query.
    """
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text") or item.get("content") or ""
                if text:
                    parts.append(str(text))
        if parts:
            return "\n".join(parts)
        return "" if content == [] else str(content)

    if content is None:
        return ""

    return str(content)
