---
marp: true
theme: default
class: lead
pagination: true
---

# Slide 1: **Lecture 5: From Model to Market: Building End-to-End LLM Applications**

---

## Slide 2: Recap: What We Learned in Lecture 4

*   **The Power of Prompts**: We learned that prompt engineering is the new "source code" for controlling pre-trained models.
*   **Zero-Shot & Few-Shot**: We used the `pipeline` for instant results and few-shot prompting to teach models new tasks on the fly.
*   **The "Brain" is Ready**: We now have the skills to build the core intelligence of an application.

**Today, we build the body.** We'll create user interfaces and production-ready services for our models.

---

## Slide 3: The Goal: Three Paths to a Full Application

We have a powerful LLM "brain." How do we let users interact with it? We'll explore three common patterns for building end-to-end applications.

1.  **The Quick Demo**: Rapidly create an interactive web UI with **Gradio**.
2.  **The Local Powerhouse**: Build a professional frontend with **Next.js** that talks to a model running locally on **LM Studio**.

And we'll answer the key question: **Where does LangChain fit into all of this?**

---

## Slide 4: Path 1: The Quick Demo with Gradio

**What is Gradio?**
A Python library that makes it incredibly simple to create a web-based user interface for any machine learning model.

**Why use it?**
*   **Speed**: Go from a Python function to a shareable web demo in minutes.
*   **Simplicity**: No web development knowledge (HTML, CSS, JavaScript) required.
*   **Perfect for**: Prototyping, internal demos, and sharing your work with non-technical stakeholders.

---

---

## Gradio in Action: Medical Q&A System

Let's build a domain-specific medical question-answering application:

```python
from transformers import pipeline
import gradio as gr

# Load medical Q&A model
qa_pipeline = pipeline(
    'question-answering', 
    model='deepset/roberta-base-squad2'
)

def medical_qa(medical_text, question):
    """Answer medical questions based on provided context."""
    result = qa_pipeline(question=question, context=medical_text)
    confidence = result['score']
    
    if confidence > 0.5:
        return f"Answer: {result['answer']}\nConfidence: {confidence:.2%}"
    else:
        return "I'm not confident about this answer. Please consult a medical professional."

# Create medical Q&A interface
demo = gr.Interface(
    fn=medical_qa,
    inputs=[
        gr.Textbox(lines=6, label="Medical Context", 
                  placeholder="Paste medical text, symptoms, or case study..."),
        gr.Textbox(label="Medical Question", 
                  placeholder="Ask about symptoms, treatments, etc...")
    ],
    outputs=gr.Textbox(label="Medical Answer"),
    title="🏥 Medical Q&A Assistant",
    description="Ask questions about medical conditions based on provided context",
    examples=[
        [
            "Diabetes mellitus is a chronic condition characterized by high blood glucose levels. Type 1 diabetes is caused by autoimmune destruction of pancreatic beta cells, while Type 2 diabetes involves insulin resistance and relative insulin deficiency.",
            "What causes Type 1 diabetes?"
        ],
        [
            "Hypertension, or high blood pressure, is defined as blood pressure consistently above 140/90 mmHg. It can be managed through lifestyle changes, medications like ACE inhibitors, and regular monitoring.",
            "How is hypertension treated?"
        ]
    ]
)

demo.launch()
```

**Key Benefits:**
- **Domain-specific**: Focused on medical use cases
- **Confidence scoring**: Shows reliability of answers
- **Professional disclaimer**: Encourages medical consultation
- **Easy sharing**: `share=True` creates instant public links

---

## Slide 6: Path 2: The Local Powerhouse (Next.js + LM Studio)

This is a more professional setup. We separate the frontend (what the user sees) from the model itself.

*   **LM Studio**: An application that lets you download and run open-source LLMs on your own computer. It can also start a local server that acts like the OpenAI API.
*   **Next.js**: A powerful and popular React-based framework for building modern, fast, and professional web applications.

**The Architecture**:
`User -> Next.js Frontend (in browser) -> API call -> LM Studio Server (running locally)`

### Conceptual Code Snippet (Next.js Frontend)

```javascript
// pages/api/chat.js (Next.js API Route)
import OpenAI from 'openai';

const openai = new OpenAI({
  baseURL: 'http://localhost:1234/v1', // LM Studio local server
  apiKey: 'lm-studio', // Required, but can be any string
});

export default async function handler(req, res) {
  if (req.method === 'POST') {
    const { prompt } = req.body;
    try {
      const completion = await openai.chat.completions.create({
        model: "local-model", // The model you loaded in LM Studio
        messages: [{ role: "user", content: prompt }],
        temperature: 0.7,
      });
      res.status(200).json({ response: completion.choices[0].message.content });
    } catch (error) {
      console.error("Error calling LM Studio:", error);
      res.status(500).json({ error: "Failed to get response from LM Studio" });
    }
  } else {
    res.setHeader('Allow', ['POST']);
    res.status(405).end(`Method ${req.method} Not Allowed`);
  }
}
```
This conceptual snippet shows how a Next.js backend (acting as a proxy) would communicate with LM Studio.

---

### Slide 7: Why This Architecture?

*   **Privacy & Control**: The model and your data never leave your machine.
*   **Cost-Effective**: Uses your local hardware for inference, no API costs.
*   **Professional UI**: Next.js allows for building complex, beautiful, and responsive user interfaces.
*   **The "OpenAI-Compatible" Endpoint**: LM Studio's local server mimics the OpenAI API structure, making it easy to switch between local and cloud models.

This is a fantastic setup for developing powerful, private AI applications.


---

## Slide 11: The Glue: Where Does LangChain Fit?

So far, we've talked about the "body" (Gradio, Next.js, FastAPI) and the "brain" (the LLM).

**LangChain is the "nervous system."**

It's not a web framework. It's an **orchestration framework** that lives *inside* your application's backend logic (whether it's a Gradio app, a FastAPI server, or a Next.js backend function).

LangChain connects the brain to the body and gives it complex abilities.

### Slide 12: LangChain in Action: A Simple Chain

```python
# Example of a simple LangChain chain
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.chains import LLMChain

# 1. Define the LLM (e.g., OpenAI, or a local Ollama model)
llm = ChatOpenAI(model="gpt-4", temperature=0.7) # Or ChatOllama(model="llama3.1")

# 2. Create a prompt template
template = ChatPromptTemplate.from_template(
    "You are a helpful AI assistant. Answer the following question: {question}"
)

# 3. Create a simple chain
chain = LLMChain(llm=llm, prompt=template)

# 4. Run the chain
response = chain.run(question="What is the capital of France?")
print(response)
```
This example shows how LangChain orchestrates a simple interaction with an LLM using a prompt template and a chain.

---

### Slide 13: LangChain's Role: Managing Complexity

You don't *need* LangChain for a simple `prompt -> LLM -> output` task. You need it when things get complex.

**Use LangChain for:**
1.  **Prompt Management**: Create sophisticated, reusable prompt templates.
2.  **Chains**: Sequence multiple LLM calls or steps together. (e.g., "First, summarize this document. Second, extract key entities from the summary. Third, generate a JSON output.")
3.  **Tool Use (Agents)**: Allow the LLM to interact with external tools (like a calculator, a search engine, or your own APIs).
4.  **Memory**: Give your application a memory of past conversations.
5.  **RAG (Retrieval Augmented Generation)**: Connect your LLM to your own private data sources.

---

## Three Core Architecture Patterns

### Pattern 1: Rapid Prototyping - Gradio

```mermaid
graph TD
    A[User Browser] -->|HTTP Request| B[Gradio Server]
    B --> C[Python Function]
    C --> D[Hugging Face Pipeline]
    C -->|Response| B
    B -->|HTML/JS| A
    
    style B fill:#ff9999
    style C fill:#ffcc99
    style D fill:#99ccff
```

**Use Case**: Quick demos, prototyping, internal tools

---

### Pattern 2: Local Development - LM Studio + Frontend

```mermaid
graph TD
    A[User Browser] -->|HTTP Request| B[Next.js Frontend]
    B -->|API Call| C[LM Studio Server<br/>Port 1234]
    C --> D[Local LLM Model]
    
    subgraph "Local Machine"
        B
        C
        D
    end
    
    style B fill:#99ccff
    style C fill:#99ff99
    style D fill:#cccccc
```

**Use Case**: Privacy-focused, cost control, offline development

---

## Slide 15: Key Takeaways & What's Next

*   **Gradio** is for rapid, simple demos.
*   **Next.js + LM Studio** is a powerful combination for local, private, and professional-looking applications.
*   **FastAPI** is the standard for building scalable, production-ready Python ML APIs.
*   **LangChain** is the essential orchestration layer that manages complexity *within* your application backend, connecting your UI to your LLM's "brain" in a structured way.

**Next up in Lecture 6**: We'll dive deep into one of the most powerful applications of LangChain: building a **RAG (Retrieval Augmented Generation)** system to let an LLM answer questions about your own private documents.

---



## Key Takeaways

### Three Essential Deployment Patterns

1. **Gradio**: Quick prototyping and domain-specific demos
   - Perfect for: Medical Q&A, specialized models, internal showcases

2. **Local LM Studio**: Privacy-focused, offline AI applications
   - Perfect for: Sensitive data, cost control, development testing

### When to Use Each Pattern

| Pattern | Best For | Complexity | Setup Time |
|---------|----------|------------|------------|
| Gradio | Quick demos, prototypes | Low | 5 minutes |
| FastAPI | Production APIs | Medium | 15 minutes |
| Local LM Studio | Private, offline apps | Medium | 30 minutes |

### LangChain's Role
**The orchestration layer that connects everything:**
- Manages complex prompt workflows
- Integrates multiple AI services
- Handles memory and conversation state

**Next up in Lecture 6**: **RAG (Retrieval Augmented Generation)** - connecting LLMs to your private documents and knowledge bases.

---

## Going deeper (optional stretch)

Gradio is great for demos — but real production apps look like **client ↔ API** over HTTP.

**See `advanced/fastapi_backend.ipynb`** — define a proper REST API with FastAPI, run it inside Colab via a background thread, and call it like any web service. ~20 minutes.

*Recommended if you want to build something teammates can actually integrate with.*