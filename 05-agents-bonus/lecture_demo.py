# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Unit 5 — Lecture Code-along: Agentic LLM Systems
#
# We'll build up from *the agent loop in pure Python* to *a real LangChain agent* — no magic.
#
# **Setup:** Runtime → T4 GPU. OpenAI API key for the last cell (instructor provides).

# %%
# !pip install -q langchain==0.3.0 langchain-openai==0.2.0 langchain-community==0.3.0

# %% [markdown]
# ## Slide: An agent has *tools* — Python functions it can call
#
# Let's define two trivial tools.

# %%
def calculator(expression: str) -> str:
    return str(eval(expression))

def mock_search(query: str) -> str:
    facts = {
        "australia": "The capital of Australia is Canberra.",
        "python":    "Python was created by Guido van Rossum in 1991.",
    }
    for key, val in facts.items():
        if key in query.lower():
            return val
    return "No result found."

print(calculator("17/100 * 43.50"))
print(mock_search("What is the capital of Australia?"))

# %% [markdown]
# ## Slide: The ReAct loop — Thought → Action → Observation
#
# Here's the loop in pure Python. This is what frameworks do under the hood.

# %%
# Simulate what an agent's reasoning looks like — normally the LLM produces this
trace = [
    {"thought": "I need the tip amount. Use the calculator.",
     "action":  ("calculator", "17/100 * 43.50")},
    {"thought": "Now I need the capital. Use search.",
     "action":  ("mock_search", "capital of Australia")},
    {"thought": "I have both answers. Compose the reply.",
     "action":  None},
]

tools = {"calculator": calculator, "mock_search": mock_search}
observations = []

for i, step in enumerate(trace, 1):
    print(f"\n— Step {i} —")
    print("Thought :", step["thought"])
    if step["action"] is None:
        print("Action  : (finalize)")
        continue
    name, arg = step["action"]
    obs = tools[name](arg)
    print(f"Action  : {name}({arg!r})")
    print("Observation:", obs)
    observations.append(obs)

print("\nFinal answer: The tip is $", observations[0], "and ", observations[1], sep="")

# %% [markdown]
# ## Slide: A real LLM doing the same thing — LangChain
#
# The LLM now *generates* the thought and action itself. We just provide the tools.

# %%
import os, getpass
os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API key: ")

# %%
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_react_agent
from langchain import hub

@tool
def calc(expression: str) -> str:
    "Evaluate a simple math expression."
    try: return str(eval(expression))
    except Exception as e: return f"error: {e}"

@tool
def search(query: str) -> str:
    "Look up a canned fact."
    facts = {"australia": "Canberra", "python": "Guido van Rossum, 1991"}
    for k, v in facts.items():
        if k in query.lower(): return v
    return "not found"

llm    = ChatOpenAI(model="gpt-4o-mini", temperature=0)
prompt = hub.pull("hwchase17/react")
agent  = create_react_agent(llm, [calc, search], prompt)
executor = AgentExecutor(agent=agent, tools=[calc, search],
                         verbose=True, handle_parsing_errors=True, max_iterations=5)

result = executor.invoke({"input": "What's 17% tip on $43.50, and what's the capital of Australia?"})
print("\n==> FINAL:", result["output"])

# %% [markdown]
# ## Slide: Chatbot vs Agent (recap)
#
# | Chatbot | Agent |
# |---|---|
# | Answers from training data | Calls external tools |
# | Single turn | Multi-step reasoning loop |
# | "What is..." | "Do X then Y and report..." |
#
# **In the lab** you'll add a third tool and see how the agent composes them.
