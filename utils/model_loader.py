import os
from dotenv import load_dotenv
from typing import Literal, Optional, Any
from pydantic import BaseModel, ConfigDict, Field
from utils.config_loader import load_config
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama


# Load environment variables
load_dotenv()

# All providers this app knows how to build, in the order they're tried as
# an automatic fallback chain (skipping whichever one is primary, and
# skipping any that fail to construct - e.g. missing API key, or Ollama not
# installed). Keeping this as a simple ordered tuple - not a plugin registry
# - is deliberate: three providers with near-identical construction logic
# don't need more architecture than a small if/elif dispatch and a shared
# timeout convention.
SUPPORTED_PROVIDERS = ("groq", "gemini", "ollama")

# LLM calls get a hard timeout so a stalled provider raises instead of
# hanging forever. A hang produces no exception, which means with_fallbacks()
# (see Agent/Agentic_Workflow.py) never gets a chance to switch providers -
# this was a real bug found and fixed during V1 hardening (a stalled Gemini
# call with no timeout froze the whole backend with nothing even printed to
# the terminal). max_retries is kept low so one bad call fails fast rather
# than retrying for a long time before the timeout even kicks in.
LLM_TIMEOUT_SECONDS = 25
LLM_MAX_RETRIES = 1


class ConfigLoader:
    def __init__(self):
        print("Loaded config.....")
        self.config = load_config()

    def __getitem__(self, key):
        return self.config[key]


class ModelLoader(BaseModel):
    model_provider: Literal["groq", "gemini", "ollama"] = "groq"
    config: Optional[ConfigLoader] = Field(default=None, exclude=True)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def model_post_init(self, __context: Any) -> None:
        self.config = ConfigLoader()

    def load_llm(self):
        print("LLM loading...")
        print(f"Loading model from provider: {self.model_provider}")

        builders = {
            "groq": self._load_groq,
            "gemini": self._load_gemini,
            "ollama": self._load_ollama,
        }
        builder = builders.get(self.model_provider)
        if builder is None:
            raise ValueError(f"Unsupported model provider: {self.model_provider}")

        llm = builder()
        print("LLM Loaded Successfully ✅")
        return llm

    def _load_groq(self):
        print("Loading LLM from Groq..............")

        groq_api_key = os.getenv("GROQ_API_KEY")
        if not groq_api_key:
            raise ValueError("GROQ_API_KEY not found in environment variables")

        groq_config = self.config["llm"]["groq"]

        return ChatGroq(
            model=groq_config["model"],
            api_key=groq_api_key,
            temperature=groq_config.get("temperature", 0.7),
            max_tokens=groq_config.get("max_tokens", 1500),
            timeout=LLM_TIMEOUT_SECONDS,
            max_retries=LLM_MAX_RETRIES,
            # Root cause of a live-confirmed bug: Groq defaults
            # reasoning_format to "raw" when left unset, which means a
            # reasoning-capable model (e.g. the qwen model this project
            # uses) embeds its chain-of-thought directly in the response as
            # <think>...</think>, ahead of the actual answer - and that was
            # reaching the user verbatim. "hidden" suppresses reasoning
            # content from the response entirely (the model still reasons
            # internally - per ChatGroq's own docs this doesn't reduce
            # answer quality, it just stops exposing the reasoning).
            # utils/text.strip_reasoning_blocks() is kept as a backstop in
            # case this is ever missed for a future provider/model swap.
            reasoning_format="hidden",
        )

    def _load_gemini(self):
        print("Loading LLM from Gemini..............")

        gemini_api_key = os.getenv("GEMINI_API_KEY")
        if not gemini_api_key:
            raise ValueError("GEMINI_API_KEY not found in environment variables")

        gemini_config = self.config["llm"]["gemini"]

        return ChatGoogleGenerativeAI(
            model=gemini_config["model"],
            google_api_key=gemini_api_key,
            temperature=gemini_config.get("temperature", 0.7),
            max_output_tokens=gemini_config.get("max_tokens", 1500),
            timeout=LLM_TIMEOUT_SECONDS,
            max_retries=LLM_MAX_RETRIES,
        )

    def _load_ollama(self):
        print("Loading LLM from Ollama (local)..............")

        ollama_config = self.config["llm"].get("ollama", {})
        model_name = os.getenv("OLLAMA_MODEL") or ollama_config.get("model", "llama3.1:8b")
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

        # No API key needed - this hits a local Ollama server. Construction
        # here does NOT verify Ollama is actually running (the client is
        # lazy); a real connectivity/model-availability failure surfaces on
        # first invoke, which with_fallbacks() catches and reacts to just
        # like any other provider error.
        return ChatOllama(
            model=model_name,
            base_url=base_url,
            temperature=ollama_config.get("temperature", 0.7),
            num_predict=ollama_config.get("max_tokens", 1500),
            client_kwargs={"timeout": LLM_TIMEOUT_SECONDS},
            # See the matching comment on ChatGroq's reasoning_format above -
            # same class of bug, Ollama's own mechanism. `False` disables
            # reasoning outright for locally-pulled reasoning models (rather
            # than "parsed", which would just relocate it to
            # additional_kwargs.reasoning_content - still generated, still
            # something a future logging change could leak, and slower on
            # the resource-constrained machine this runs on locally).
            reasoning=False,
        )
