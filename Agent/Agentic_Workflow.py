import logging

from langchain_core.messages import ToolMessage, trim_messages
from langchain_core.messages.utils import count_tokens_approximately

from utils.model_loader import ModelLoader, SUPPORTED_PROVIDERS
from utils.llm_fallback import FallbackLLM, resolve_fallback_order
from utils.redaction import redact_secrets
from prompt_library.prompt import SYSTEM_PROMPT
from schemas.trip import TripRequestExtraction
from langgraph.graph import StateGraph, MessagesState, END, START
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver
from Tools.weather_info_Tool import WeatherInfoTool
from Tools.place_search_Tool import PlaceSearchTool
from Tools.expense_calculator_Tool import CalculatorTool
from Tools.currency_conversion_Tool import CurrencyConverterTool

logger = logging.getLogger("travelbuddy")

# --- Groq TPM (tokens-per-minute) exhaustion fix -----------------------
#
# Live-confirmed bug: a single trip-planning request can take 5-7
# sequential tool-calling round trips before the agent has enough data to
# answer. LangGraph's default behaviour resends the ENTIRE accumulated
# message history - including every prior tool result - on every one of
# those steps, so the tokens billed against Groq's free-tier TPM cap (not a
# request-count cap) compound fast within a single request and can exceed
# it before the request even finishes.
#
# Two independent, deliberately separate defenses:
#
# 1. _shrink_older_tool_results() - shrinks the CONTENT of older tool
#    results within the current, possibly still-growing turn. It never
#    removes a message, so an AIMessage's tool_calls always keeps its
#    matching ToolMessage(s) - dropping either side of that pair would
#    leave an orphaned tool call, which Groq's OpenAI-compatible API
#    rejects outright. By the time a newer tool call has run, the model
#    has already used the older result, so resending it in full on every
#    subsequent step adds tokens without adding information.
#
# 2. trim_messages() (LangChain's own utility) - caps total history across
#    a long-running, many-turn conversation (kept alive via the
#    MemorySaver checkpointer below). Verified in isolation before wiring
#    this in: with strategy="last" + start_on="human", trim_messages can
#    only drop whole turns starting at a HumanMessage boundary, and if the
#    single most recent turn already exceeds the budget on its own (e.g.
#    mid-request, before _shrink_older_tool_results has enough tool calls
#    to work with yet) it returns an EMPTY list rather than partially
#    trimming - which would wipe out the user's actual question. That
#    result is guarded against below: an empty trim result is treated as
#    "can't safely trim" and the untrimmed (but already-shrunk) history is
#    used instead.
TOOL_RESULT_KEEP_RECENT = 2
TOOL_RESULT_MAX_CHARS = 500
CONVERSATION_TOKEN_BUDGET = 6000


def _shrink_older_tool_results(messages):
    """Return a copy of `messages` where all but the most recent
    TOOL_RESULT_KEEP_RECENT ToolMessages have their content truncated to
    TOOL_RESULT_MAX_CHARS. No message is ever removed or reordered, so
    tool_call/ToolMessage pairing (required by Groq's OpenAI-compatible
    API) stays intact regardless of how the trimming lands.
    """
    tool_indices = [i for i, m in enumerate(messages) if isinstance(m, ToolMessage)]
    if len(tool_indices) <= TOOL_RESULT_KEEP_RECENT:
        return messages

    keep_recent = set(tool_indices[-TOOL_RESULT_KEEP_RECENT:])
    shrunk = list(messages)
    for i in tool_indices:
        if i in keep_recent:
            continue
        m = shrunk[i]
        content = m.content if isinstance(m.content, str) else str(m.content)
        if len(content) > TOOL_RESULT_MAX_CHARS:
            shrunk[i] = m.model_copy(update={
                "content": content[:TOOL_RESULT_MAX_CHARS] + " …[older tool result trimmed to save tokens]"
            })
    return shrunk


class GraphBuilder():
    def __init__(self, model_provider: str = "groq"):
        self.model_provider = model_provider

        self.model_loader = ModelLoader(model_provider=model_provider)
        self.llm = self.model_loader.load_llm()

        self.tools = []

        self.weather_tools = WeatherInfoTool()
        self.place_search_tools = PlaceSearchTool()
        self.calculator_tools = CalculatorTool()
        self.currency_converter_tools = CurrencyConverterTool()

        self.tools.extend([* self.weather_tools.weather_tool_list,
                           * self.place_search_tools.place_search_tool_list,
                           * self.calculator_tools.calculator_tool_list,
                           * self.currency_converter_tools.currency_converter_tool_list])

        # Three separate LLM "shapes" are needed across the app, all built
        # from the same set of providers and all wanting the same N-way
        # automatic fallback behaviour - see _build_fallback_chain():
        #   1. llm_with_tools     - tool-bound, drives the ReAct loop below.
        #   2. extraction_llm     - structured-output-bound to
        #      TripRequestExtraction, used once per fresh message by
        #      Agent/deterministic_planner.extract_trip_request() to decide
        #      whether this is a full multi-day planning request.
        #   3. synthesis_llm      - no tools/structured-output bound at all,
        #      used once at the end of the deterministic planning pipeline
        #      (Agent/deterministic_planner.synthesize_markdown()) to turn
        #      an already-built TripPlan into the final Markdown answer.
        self.llm_with_tools = self._build_fallback_chain(
            model_provider, self.llm, lambda llm: llm.bind_tools(tools=self.tools), label="tool-calling",
        )
        self.extraction_llm = self._build_fallback_chain(
            model_provider, self.llm,
            lambda llm: llm.with_structured_output(TripRequestExtraction),
            label="structured-extraction",
        )
        self.synthesis_llm = self._build_fallback_chain(
            model_provider, self.llm, lambda llm: llm, label="synthesis",
        )

        self.graph = None

        self.system_prompt = SYSTEM_PROMPT

        # In-memory checkpointer: keyed by a "thread_id" passed in at invoke
        # time (see main.py), this makes the graph remember every prior
        # message in a conversation automatically. Callers only ever send the
        # newest user message; LangGraph appends it onto the stored history
        # for that thread_id before running the agent. This is what lets a
        # user say "make day 3 cheaper" and have the agent actually know what
        # "day 3" refers to. Resets on backend restart (in-memory only) - see
        # Phase 8 (PostgreSQL persistence) for a durable version of this.
        self.checkpointer = MemorySaver()

    def _build_fallback_chain(self, model_provider: str, primary_llm, transform, label: str):
        """Build one runnable of the given "shape" (tool-bound,
        structured-output-bound, or plain) for the primary provider, with an
        automatic, EXPLICIT-ORDER fallback to the other configured
        providers - see utils/llm_fallback.py.

        `transform` turns a raw ModelLoader-built LLM into the shape this
        caller needs (e.g. `lambda llm: llm.bind_tools(tools=self.tools)`).
        Applying the SAME transform to every provider is what makes it valid
        to fall back mid-chain: whichever provider actually ends up serving
        the call, the caller gets back the same kind of Runnable it asked
        for. A provider missing its required config (e.g. no GROQ_API_KEY)
        is skipped with a warning rather than blowing up graph construction.

        This used to return a LangChain `primary_runnable.with_fallbacks(...)`
        object, which gives no way to find out which provider actually
        served a call and retries an unhealthy provider (live-observed:
        Gemini repeatedly returning 504) on every single request as if
        nothing were wrong. FallbackLLM (utils/llm_fallback.py) replaces
        that: an explicit, configurable fallback ORDER (LLM_FALLBACK_ORDER
        env var, defaulting to preferring local Ollama over Gemini), a
        per-provider circuit breaker that stops retrying a provider after
        repeated consecutive failures until a cooldown elapses, and it
        records which provider actually served each call into the active
        request's metrics (see utils/instrumentation.py) - real
        observability instead of a documented "known limitation".
        """
        providers = [(model_provider, transform(primary_llm))]

        for provider in resolve_fallback_order(model_provider, SUPPORTED_PROVIDERS):
            try:
                fb_loader = ModelLoader(model_provider=provider)
                providers.append((provider, transform(fb_loader.load_llm())))
                logger.info("Fallback provider ready for %s chain: %s", label, provider)
            except Exception as e:
                logger.warning("Skipping fallback provider '%s' for %s chain (%s)", provider, label, redact_secrets(str(e)))

        if len(providers) > 1:
            logger.info(
                "%s LLM fallback chain ready: %s", label, " -> ".join(p for p, _ in providers),
            )
        else:
            logger.warning("No fallback providers available for %s chain - running on '%s' only", label, model_provider)

        return FallbackLLM(providers, label=label)

    def agent_function(self, state: MessagesState):
        """Main agent function"""
        user_question = state["messages"]

        # See the module-level comment above for why this is two separate
        # steps rather than one call to trim_messages().
        history = _shrink_older_tool_results(user_question)
        trimmed = trim_messages(
            history,
            max_tokens=CONVERSATION_TOKEN_BUDGET,
            token_counter=count_tokens_approximately,
            strategy="last",
            start_on="human",
            include_system=False,
        )
        if trimmed:
            history = trimmed

        input_question = [self.system_prompt] + history
        response = self.llm_with_tools.invoke(input_question)
        return {"messages": [response]}

    def build_graph(self):
        graph_builder = StateGraph(MessagesState)
        graph_builder.add_node("agent", self.agent_function)
        graph_builder.add_node("tools", ToolNode(tools=self.tools))
        graph_builder.add_edge(START, "agent")
        # tools_condition alone fully decides "agent"'s outgoing edge: it
        # routes to "tools" if the last AIMessage has tool_calls, otherwise
        # to END. A previous version of this graph ALSO had a static
        # add_edge("agent", END) alongside this conditional edge - redundant
        # (every agent turn fired an unconditional path to END alongside
        # whatever tools_condition decided) and confusing to read. Removed;
        # tools_condition's own END branch is the only path out once the
        # model stops calling tools.
        graph_builder.add_conditional_edges("agent", tools_condition)
        graph_builder.add_edge("tools", "agent")
        self.graph = graph_builder.compile(checkpointer=self.checkpointer)
        return self.graph

    def __call__(self):
        return self.build_graph()
