from Agent.Agentic_Workflow import GraphBuilder
from Tools.expense_calculator_Tool import CalculatorTool


def test_graph_builds_with_expected_nodes():
    gb = GraphBuilder(model_provider="groq")
    app = gb()
    nodes = set(app.get_graph().nodes.keys())
    assert nodes == {"__start__", "agent", "tools", "__end__"}


def test_graph_has_no_redundant_static_end_edge():
    # V1 had both a conditional agent->{tools,END} edge AND a separate static
    # agent->END edge from the same node (Engineering Audit Finding A3) -
    # redundant and confusing. There should be exactly one edge FROM "agent"
    # TO "__end__" now, not duplicated.
    gb = GraphBuilder(model_provider="groq")
    app = gb()
    edges = app.get_graph().edges
    agent_to_end = [e for e in edges if e.source == "agent" and e.target == "__end__"]
    assert len(agent_to_end) == 1


def test_tool_set_has_all_ten_expected_tools():
    gb = GraphBuilder(model_provider="groq")
    names = {t.name for t in gb.tools}
    assert names == {
        "get_current_weather",
        "get_weather_forecast",
        "search_attractions",
        "search_restaurants",
        "search_activities",
        "search_transportation",
        "estimate_total_hotel_cost",
        "calculate_total_expense",
        "calculate_daily_expense_budget",
        "convert_currency",
    }


def test_fallback_chain_covers_all_other_providers():
    # GraphBuilder now wires each LLM "shape" through utils.llm_fallback
    # .FallbackLLM instead of LangChain's with_fallbacks() (see
    # utils/test_llm_fallback.py for that module's own unit tests) - this
    # is the integration-level check that GraphBuilder actually builds one
    # covering every OTHER supported provider, with the primary listed
    # first.
    for primary in ["groq", "gemini", "ollama"]:
        gb = GraphBuilder(model_provider=primary)
        provider_names = [name for name, _ in gb.llm_with_tools.providers]
        assert provider_names[0] == primary, f"expected {primary} to be tried first"
        assert set(provider_names) == {"groq", "gemini", "ollama"}, f"expected all 3 providers for primary={primary}"
        assert len(provider_names) == 3, f"expected 3 total providers for primary={primary}"


def test_calculate_total_expense_accepts_a_list_not_varargs():
    # Regression test: the original signature was *costs (varargs), which
    # LangChain's @tool decorator can't actually invoke via its generated
    # JSON schema (the model calls it with a keyword `costs=[...]`, which
    # can't bind to a bare *costs parameter) - this crashed every real
    # multi-cost request until fixed. Verify the tool is callable the way
    # the LLM's structured tool-calling actually calls it.
    tool = CalculatorTool()
    calc_tool = next(t for t in tool.calculator_tool_list if t.name == "calculate_total_expense")
    result = calc_tool.invoke({"costs": [100, 50.5, 25]})
    assert result == 175.5
