"""Unit 5 lecture demo — tools + manual ReAct + (optional) LangChain agent."""
import pytest
from conftest import needs_openai


def test_calculator_tool():
    def calculator(expr):
        return str(eval(expr))
    assert abs(float(calculator("17/100 * 43.50")) - 7.395) < 0.001


def test_mock_search_tool():
    def mock_search(q):
        facts = {"australia": "Canberra"}
        for k, v in facts.items():
            if k in q.lower(): return v
        return "No result."
    assert "Canberra" in mock_search("capital of Australia")


def test_manual_react_trace():
    def calc(e): return str(eval(e))
    def search(q):
        return "Canberra" if "australia" in q.lower() else "?"
    tools = {"calc": calc, "search": search}
    observations = [tools[name](arg) for name, arg in [
        ("calc", "17/100 * 43.50"),
        ("search", "capital of Australia"),
    ]]
    assert any("Canberra" in o for o in observations)
    assert any(o.replace(".", "").isdigit() and float(o) > 7.0 for o in observations)


def test_langchain_imports():
    from langchain_core.tools import tool  # noqa
    from langchain_openai import ChatOpenAI  # noqa
    from langchain.agents import AgentExecutor, create_react_agent  # noqa


@needs_openai
@pytest.mark.slow
def test_langchain_react_agent():
    from langchain_core.tools import tool
    from langchain_openai import ChatOpenAI
    from langchain.agents import AgentExecutor, create_react_agent
    from langchain import hub

    @tool
    def calc(expression: str) -> str:
        "Evaluate arithmetic."
        try: return str(eval(expression))
        except Exception as e: return f"error: {e}"

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    prompt = hub.pull("hwchase17/react")
    agent = create_react_agent(llm, [calc], prompt)
    exe = AgentExecutor(agent=agent, tools=[calc], verbose=False,
                        handle_parsing_errors=True, max_iterations=4)
    r = exe.invoke({"input": "What is 2 + 2?"})
    assert "4" in r["output"]
