---
marp: true
theme: default
class: lead
pagination: true
---

# **Lecture 11: Agentic LLM Systems**
## From Reactive Chatbots to Autonomous AI Agents

---

## The Journey So Far: What You've Built

You've mastered the complete LLM toolkit. Now we add the final, most powerful capability.

*   **Lectures 1-4**: Understood LLMs and how to command them.
*   **Lecture 5**: Built applications with Gradio, FastAPI, and LangChain.
*   **Lecture 6**: Gave LLMs knowledge with **RAG**.
*   **Lectures 7-10**: Customized behavior with **Fine-tuning** and built a capstone project.

**Today**: We give LLMs the ability to **take action** in the real world.

---

## What is an LLM Agent?

An **agent** is an LLM that can:
1. **Reason** about a problem
2. **Decide** what action to take
3. **Use tools** to interact with the world
4. **Observe** the results and iterate

| Chatbot | Agent |
|---------|-------|
| Answers questions | Completes tasks |
| Single response | Multi-step reasoning |
| Uses only training data | Uses external tools |
| Reactive | Proactive |

---

## The Agent Loop: How Agents Think

```mermaid
graph TD
    A[User Task] --> B[Agent Reasoning]
    B --> C{Need a Tool?}
    C -->|Yes| D[Select & Execute Tool]
    D --> E[Observe Result]
    E --> B
    C -->|No| F[Generate Final Answer]
    F --> G[Return to User]

    style B fill:#ffcc99
    style D fill:#99ccff
    style F fill:#99ff99
```

This is the **ReAct Pattern**: Reasoning + Acting in a loop until the task is complete.

---

## The ReAct Framework: Reasoning + Acting

The most successful agent pattern. The LLM explicitly shows its reasoning.

```
User: What's the weather in Tokyo and convert 100 USD to JPY?

Agent Thinking:
- Thought: I need to find the weather in Tokyo first.
- Action: Use weather_tool("Tokyo")
- Observation: Tokyo is 22°C, partly cloudy

- Thought: Now I need to convert currency.
- Action: Use currency_tool("USD", "JPY", 100)
- Observation: 100 USD = 15,234 JPY

- Thought: I have both pieces of information. I can answer now.
- Final Answer: Tokyo is 22°C and partly cloudy. 100 USD equals 15,234 JPY.
```

---

## When to Use Agents vs. Simpler Approaches

| Use Case | Best Approach |
|----------|---------------|
| Answer questions from documents | RAG |
| Consistent tone/style | Fine-tuning |
| Multi-step tasks with external actions | **Agent** |
| Dynamic information (weather, stocks) | **Agent** |
| Complex reasoning with tool use | **Agent** |

**Rule of thumb**: If the task requires *doing* something (not just *knowing* something), consider an agent.

---

## Building Blocks: What Are Tools?

**Tools** are functions that agents can call to interact with the world.

```python
from langchain.tools import BaseTool

class WeatherTool(BaseTool):
    name = "weather"
    description = "Get current weather for a city. Input: city name."

    def _run(self, city: str) -> str:
        # In production: call a real weather API
        return f"Weather in {city}: 22°C, Sunny"
```

The `description` is critical - the LLM uses it to decide when to use the tool.

---

## Built-in Tools: Quick Start

LangChain provides many ready-to-use tools:

```python
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.tools import WikipediaQueryRun

# Web search
search = DuckDuckGoSearchRun()
result = search.run("latest AI news 2024")

# Wikipedia lookup
wikipedia = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())
result = wikipedia.run("Large Language Models")
```

**Common built-in tools**: Search, Wikipedia, Calculator, Python REPL, File operations

---

## Creating Custom Tools

Three ways to create tools, from simple to complex:

### Method 1: The `@tool` Decorator (Simplest)

```python
from langchain.tools import tool

@tool
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression. Input: math expression like '2 + 2'."""
    try:
        return str(eval(expression))
    except Exception as e:
        return f"Error: {e}"
```

The docstring becomes the tool description automatically.

---

### Method 2: Tool Class (More Control)

```python
from langchain.tools import BaseTool
from pydantic import BaseModel, Field

class StockInput(BaseModel):
    symbol: str = Field(description="Stock ticker symbol, e.g., AAPL")

class StockPriceTool(BaseTool):
    name = "stock_price"
    description = "Get the current stock price. Input: stock ticker symbol."
    args_schema = StockInput

    def _run(self, symbol: str) -> str:
        # In production: call a real stock API
        prices = {"AAPL": 178.50, "GOOGL": 141.80, "MSFT": 378.90}
        price = prices.get(symbol.upper(), "Unknown")
        return f"{symbol.upper()}: ${price}"
```

---

## Your First Agent: Putting It Together

```python
from langchain_openai import ChatOpenAI
from langchain.agents import initialize_agent, AgentType

# 1. Set up the LLM
llm = ChatOpenAI(model="gpt-4", temperature=0)

# 2. Define your tools
tools = [calculator, weather_tool, stock_price_tool]

# 3. Create the agent
agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True  # See the agent's reasoning
)

# 4. Run it!
response = agent.run("What's 15% of the AAPL stock price?")
```

---

## Agent Types: Choosing the Right One

| Agent Type | Best For |
|------------|----------|
| `ZERO_SHOT_REACT_DESCRIPTION` | General tasks, no conversation history |
| `CONVERSATIONAL_REACT_DESCRIPTION` | Chat applications with memory |
| `STRUCTURED_CHAT_ZERO_SHOT_REACT_DESCRIPTION` | Complex tool inputs (multiple parameters) |
| `OPENAI_FUNCTIONS` | OpenAI models with native function calling |

Start with `ZERO_SHOT_REACT_DESCRIPTION` for learning, then upgrade as needed.

---

## Adding Memory: Conversational Agents

Agents can remember previous interactions:

```python
from langchain.memory import ConversationBufferMemory

# Create memory
memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True
)

# Create conversational agent
agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.CONVERSATIONAL_REACT_DESCRIPTION,
    memory=memory,
    verbose=True
)

# Now the agent remembers context
agent.run("What's the weather in Paris?")
agent.run("And what about Tokyo?")  # Understands "And" refers to weather
```

---

## Practical Example: Research Assistant Agent

```python
from langchain_community.tools import DuckDuckGoSearchRun
from langchain.tools import tool

search = DuckDuckGoSearchRun()

@tool
def summarize(text: str) -> str:
    """Summarize a long piece of text into key bullet points."""
    # In production: use an LLM for summarization
    return f"Summary: {text[:200]}..."

@tool
def save_note(content: str) -> str:
    """Save a research note to file. Input: the note content."""
    with open("research_notes.txt", "a") as f:
        f.write(content + "\n\n")
    return "Note saved successfully!"

tools = [search, summarize, save_note]
```

---

## The Research Assistant in Action

```python
agent = initialize_agent(tools, llm, agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION)

response = agent.run("""
Research the latest developments in quantum computing.
Summarize the key findings and save a note about it.
""")
```

**Agent's reasoning:**
1. *Thought*: I need to search for quantum computing news
2. *Action*: DuckDuckGoSearch("quantum computing 2024 developments")
3. *Observation*: [search results...]
4. *Thought*: Let me summarize these findings
5. *Action*: summarize([results])
6. *Thought*: Now save this as a note
7. *Action*: save_note([summary])
8. *Final Answer*: I've researched quantum computing...

---

## Connecting Agents to Your Fine-Tuned Models

Combine your Lecture 7-10 skills with agents:

```python
from transformers import pipeline
from langchain.llms import HuggingFacePipeline

# Load your fine-tuned model from Lecture 10
fine_tuned_pipeline = pipeline(
    "text-generation",
    model="./my_finetuned_model",
    tokenizer="./my_finetuned_model"
)

# Wrap it for LangChain
llm = HuggingFacePipeline(pipeline=fine_tuned_pipeline)

# Create an agent with YOUR specialized model
agent = initialize_agent(tools, llm, agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION)
```

Your domain-specialized model now has the power to use tools!

---

## Connecting Agents to RAG Systems

Give your agent access to your knowledge base:

```python
from langchain.tools import Tool

# Your RAG retriever from Lecture 6
retriever = vector_store.as_retriever()

def search_knowledge_base(query: str) -> str:
    """Search the company knowledge base for relevant information."""
    docs = retriever.get_relevant_documents(query)
    return "\n".join([doc.page_content for doc in docs[:3]])

# Create a tool from your RAG system
rag_tool = Tool(
    name="knowledge_base",
    description="Search internal documents for company policies and procedures.",
    func=search_knowledge_base
)

tools = [rag_tool, search, calculator]
```

---

## Error Handling in Agents

Agents can fail. Handle errors gracefully:

```python
class RobustTool(BaseTool):
    name = "api_call"
    description = "Call an external API"

    def _run(self, query: str) -> str:
        try:
            result = call_external_api(query)
            return result
        except TimeoutError:
            return "Error: API timed out. Please try again."
        except Exception as e:
            return f"Error: {str(e)}. The tool could not complete the request."
```

**Key principle**: Return error messages as strings, not exceptions. Let the agent reason about the error and try alternatives.

---

## Production Considerations

### 1. Cost Control
```python
# Limit iterations to prevent runaway costs
agent = initialize_agent(
    tools, llm,
    max_iterations=5,  # Stop after 5 tool calls
    early_stopping_method="generate"
)
```

### 2. Monitoring
```python
from langchain.callbacks import StdOutCallbackHandler

# Log all agent actions
agent.run("task", callbacks=[StdOutCallbackHandler()])
```

### 3. Security
- Validate tool inputs
- Limit file system access
- Use sandboxed execution for code tools

---

## Advanced Pattern: Multi-Agent Systems

Multiple specialized agents working together:

```mermaid
graph TD
    A[User Query] --> B[Coordinator Agent]
    B --> C[Research Agent]
    B --> D[Analysis Agent]
    B --> E[Writing Agent]
    C --> F[Compile Results]
    D --> F
    E --> F
    F --> G[Final Response]

    style B fill:#ffcc99
    style C fill:#99ccff
    style D fill:#99ccff
    style E fill:#99ccff
```

Each agent has specialized tools and expertise.

---

## The Complete Picture: Agent + RAG + Fine-Tuning

```mermaid
graph TD
    A[User Task] --> B[Agentic Controller]
    B --> C{What's needed?}
    C -->|Facts| D[RAG System]
    C -->|Actions| E[External Tools]
    C -->|Generation| F[Fine-Tuned LLM]
    D --> G[Combined Response]
    E --> G
    F --> G
    G --> H[User]

    style B fill:#ffcc99
    style D fill:#99ccff
    style E fill:#99ff99
    style F fill:#ff99cc
```

**The Ultimate Pattern**: A fine-tuned model with RAG knowledge, exposed through an agentic interface.

---

## Hands-On Demo: Building a Financial Analyst Agent

Let's build an agent that can:
1. Look up stock prices
2. Calculate financial metrics
3. Search for company news
4. Save analysis reports

```python
# See lab.ipynb for the full multi-tool ReAct agent implementation
# (calculator + mock_search + OpenAI via LangChain)
```

---

## Key Takeaways

1. **Agents extend LLMs** from answering questions to completing tasks
2. **The ReAct pattern** (Reasoning + Acting) is the foundation
3. **Tools are the key** - well-designed tools make capable agents
4. **Combine with RAG and Fine-tuning** for maximum power
5. **Start simple** - one tool, one agent, then scale up

---

## What You Can Build Now

With all 11 lectures combined, you can create:

- **Customer Support Agent**: Fine-tuned for your brand voice, RAG for product knowledge, tools for ticket creation and order lookup
- **Research Assistant**: Search tools, document summarization, note-taking capabilities
- **Code Assistant**: Code execution, file operations, documentation lookup
- **Data Analyst**: SQL tools, calculation, visualization generation

**You are now a complete AI Solution Builder.**

---

## Workshop Complete!

You've mastered the full stack of modern LLM development:

| Phase | Skills |
|-------|--------|
| Foundation | LLM concepts, HuggingFace, PyTorch basics |
| Practical | Applications, deployment, RAG |
| Customization | Fine-tuning, dataset creation |
| **Agentic** | **Tool use, ReAct agents, orchestration** |

**Thank you, and happy building!**
