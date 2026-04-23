"""Generate Unit 5 (Bonus) agent lab notebook."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from build_nb import build_notebook

cells = [
    ("md", """# Unit 5 (Bonus): Build a ReAct Agent

**Goal:** Give an LLM access to tools (Python functions) and watch it chain them together to solve a task.

**Steps:**
1. Define two tools: a calculator and a mock web-search.
2. Give them to an LLM via LangChain's agent API.
3. Ask a multi-step question and observe the reasoning trace.

**Requires:** An OpenAI API key. The instructor will provide a shared key for the workshop — paste it into the cell below."""),

    ("code", """# 1. Install dependencies
!pip install -q langchain==0.3.0 langchain-openai==0.2.0 langchain-community==0.3.0"""),

    ("code", """# 2. Set the API key (instructor provides)
import os, getpass
os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API key: ")"""),

    ("code", """# 3. Define the tools
from langchain_core.tools import tool

@tool
def calculator(expression: str) -> str:
    \"\"\"Evaluate a math expression, e.g. '17% of 43.50' or '(1+2)*3'.\"\"\"
    # Safe-ish eval — only arithmetic characters
    allowed = set("0123456789+-*/.()%  ")
    if not set(expression) <= allowed:
        return f"Invalid characters in: {expression}"
    expr = expression.replace("%", "/100")
    try:
        return str(eval(expr))
    except Exception as e:
        return f"Error: {e}"

@tool
def mock_search(query: str) -> str:
    \"\"\"Pretend to search the web. Returns a canned fact.\"\"\"
    db = {
        "australia": "The capital of Australia is Canberra.",
        "france": "The capital of France is Paris.",
        "india": "The capital of India is New Delhi.",
    }
    q = query.lower()
    for key, val in db.items():
        if key in q:
            return val
    return "No result found."

print("Tools ready:", [calculator.name, mock_search.name])"""),

    ("code", """# 4. Build the agent
from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_react_agent
from langchain import hub

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
prompt = hub.pull("hwchase17/react")
agent = create_react_agent(llm, [calculator, mock_search], prompt)
executor = AgentExecutor(
    agent=agent, tools=[calculator, mock_search],
    verbose=True, handle_parsing_errors=True, max_iterations=6,
)"""),

    ("code", """# 5. Ask a multi-step question
task = "What's 17% tip on $43.50, and what's the capital of Australia?"
result = executor.invoke({"input": task})
print("\\nFINAL ANSWER:", result["output"])"""),

    ("md", """## Discussion

- Read the verbose trace. How many tool calls did it make? In what order?
- What would happen if we removed the calculator tool?
- Where's the loop? (Hint: Thought → Action → Observation → Thought → ...)

## Exercise (stretch)

Add a third tool that does **currency conversion** (mock rates are fine). Ask: *"Convert 100 USD to JPY, and tell me the capital of Japan."*

## Takeaways

- An agent = LLM + tools + a reasoning loop.
- Tools are just Python functions — the power is in the LLM deciding which to call.
- This pattern (ReAct) is the foundation of more sophisticated agent frameworks."""),
]

out = pathlib.Path(__file__).parent.parent / "05-agents-bonus" / "lab.ipynb"
build_notebook(out, cells)
print("Wrote", out)
