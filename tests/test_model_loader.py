import pytest

from utils.model_loader import ModelLoader, SUPPORTED_PROVIDERS


def test_supported_providers_are_exactly_three():
    assert set(SUPPORTED_PROVIDERS) == {"groq", "gemini", "ollama"}


@pytest.mark.parametrize("provider", ["groq", "gemini", "ollama"])
def test_each_provider_constructs_with_valid_config(provider):
    llm = ModelLoader(model_provider=provider).load_llm()
    assert llm is not None


def test_groq_requires_api_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        ModelLoader(model_provider="groq").load_llm()


def test_gemini_requires_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        ModelLoader(model_provider="gemini").load_llm()


def test_ollama_does_not_require_an_api_key(monkeypatch):
    # Ollama is local - no key needed, construction should succeed even with
    # no cloud provider keys set at all.
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    llm = ModelLoader(model_provider="ollama").load_llm()
    assert llm is not None


def test_ollama_model_env_override(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:7b")
    llm = ModelLoader(model_provider="ollama").load_llm()
    assert llm.model == "qwen2.5:7b"


# ---------------------------------------------------------------------------
# Reasoning-leak root-cause fix (P0) - see tests/test_text.py for the
# defensive sanitizer backstop that catches anything these settings miss.
# ---------------------------------------------------------------------------

def test_groq_disables_raw_reasoning_content_in_the_response():
    # Root cause of a live-confirmed bug: ChatGroq defaults reasoning_format
    # to "raw" when unset, which embeds a reasoning-capable model's
    # chain-of-thought directly in .content as <think>...</think>. "hidden"
    # suppresses it at the source instead of relying only on text-stripping
    # after the fact.
    llm = ModelLoader(model_provider="groq").load_llm()
    assert llm.reasoning_format == "hidden"


def test_ollama_disables_reasoning_generation():
    # Same class of bug, Ollama's own mechanism: False disables reasoning
    # generation outright for locally-pulled reasoning models, rather than
    # "parsed" (which would just relocate it to
    # additional_kwargs.reasoning_content - still generated, still a future
    # logging-leak risk).
    llm = ModelLoader(model_provider="ollama").load_llm()
    assert llm.reasoning is False
