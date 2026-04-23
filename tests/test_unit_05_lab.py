"""Unit 5 lab — full agent, skipped without OPENAI_API_KEY."""
import pytest
from conftest import needs_openai


def test_langchain_imports():
    from langchain_core.tools import tool  # noqa
    from langchain_openai import ChatOpenAI  # noqa
    from langchain.agents import AgentExecutor, create_react_agent  # noqa


def test_calculator_rejects_non_arithmetic():
    def calculator(expression):
        allowed = set("0123456789+-*/.()%  ")
        if not set(expression) <= allowed:
            return f"Invalid characters in: {expression}"
        expr = expression.replace("%", "/100")
        try: return str(eval(expr))
        except Exception as e: return f"Error: {e}"

    assert float(calculator("17/100 * 43.50")) > 7.0
    assert "Invalid" in calculator("import os")


def test_mock_search_known_fact():
    def mock_search(query):
        db = {"australia": "The capital of Australia is Canberra."}
        q = query.lower()
        for k, v in db.items():
            if k in q: return v
        return "No result found."
    assert "Canberra" in mock_search("australia")


@needs_openai
@pytest.mark.slow
def test_full_react_agent():
    from langchain_core.tools import tool
    from langchain_openai import ChatOpenAI
    from langchain.agents import AgentExecutor, create_react_agent
    from langchain import hub

    @tool
    def calculator(expression: str) -> str:
        "Evaluate a math expression."
        expr = expression.replace("%", "/100")
        try: return str(eval(expr))
        except Exception as e: return f"Error: {e}"

    @tool
    def mock_search(query: str) -> str:
        "Look up a canned fact."
        db = {"australia": "The capital of Australia is Canberra."}
        for k, v in db.items():
            if k in query.lower(): return v
        return "No result found."

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    prompt = hub.pull("hwchase17/react")
    agent = create_react_agent(llm, [calculator, mock_search], prompt)
    exe = AgentExecutor(agent=agent, tools=[calculator, mock_search],
                        verbose=False, handle_parsing_errors=True, max_iterations=6)
    r = exe.invoke({"input":
        "What's 17% tip on $43.50, and what's the capital of Australia?"})
    assert "Canberra" in r["output"]
