"""Generate Unit 2 lecture code-along notebook."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from build_nb import build_notebook

cells = [
    ("md", """# Unit 2 — Lecture Code-along: LLM Apps End-to-End

We'll go from *a function* to *a shareable web app* in about 20 lines of code.

**Setup:** Runtime → T4 GPU."""),

    ("code", """!pip install -q transformers==4.44.2 gradio==4.44.0"""),

    ("md", """## Slide: Gradio hello-world

The smallest possible app — a Python function exposed as a web UI."""),

    ("code", """import gradio as gr

def greet(name):
    return f"Hello, {name}! Welcome to the workshop."

demo = gr.Interface(fn=greet, inputs="text", outputs="text")
demo.launch(inline=True, share=False)"""),

    ("md", """## Slide: Adding richer input types

Gradio has built-in widgets for most data types."""),

    ("code", """def describe(name, age, mood):
    return f"{name} is {age} years old and feeling {mood}."

gr.Interface(
    fn=describe,
    inputs=[
        gr.Textbox(label="Name"),
        gr.Slider(1, 100, value=25, label="Age"),
        gr.Dropdown(["happy", "curious", "sleepy"], label="Mood"),
    ],
    outputs="text",
).launch(inline=True, share=False)"""),

    ("md", """## Slide: Connect a real LLM

Any `pipeline()` can be wrapped in a Gradio UI. Same pattern."""),

    ("code", """from transformers import pipeline
sentiment = pipeline("sentiment-analysis")

def analyze(text):
    r = sentiment(text)[0]
    return f"{r['label']} ({r['score']:.2%})"

gr.Interface(fn=analyze, inputs="text", outputs="text",
             title="Sentiment analyzer",
             examples=["I love this!", "This is terrible."]
            ).launch(inline=True, share=False)"""),

    ("md", """## Slide: Prompt engineering — same model, different persona

The *system prompt* steers the model's behavior without changing its weights."""),

    ("code", """# Load a small instruct model (same one we'll fine-tune in Unit 4)
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

MODEL = "Qwen/Qwen2-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model     = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, device_map="auto")

def ask_with_persona(question, persona):
    msgs = [
        {"role": "system", "content": persona},
        {"role": "user",   "content": question},
    ]
    inputs = tokenizer.apply_chat_template(
        msgs, return_tensors="pt", add_generation_prompt=True
    ).to(model.device)
    with torch.no_grad():
        out = model.generate(inputs, max_new_tokens=80, do_sample=False,
                             pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0][inputs.shape[-1]:], skip_special_tokens=True)

q = "What is HuggingFace?"
print("PIRATE :", ask_with_persona(q, "You are a pirate. Answer in pirate slang."))
print()
print("FORMAL :", ask_with_persona(q, "You are a formal academic. Use precise language."))"""),

    ("md", """## Slide: Where does LangChain fit?

LangChain lets you compose prompts + models + parsers into pipelines.
You'll encounter it — know that it's a *glue layer*, not a new model.

```python
# conceptual — not run here
from langchain_core.prompts import ChatPromptTemplate
prompt = ChatPromptTemplate.from_template("Summarize: {text}")
chain = prompt | llm | StrOutputParser()
chain.invoke({"text": "..."})
```

**In the lab** you'll wrap the Unit 1 summarizer in a Gradio UI with a style dropdown."""),
]

out = pathlib.Path(__file__).parent.parent / "02-gradio-apps" / "lecture_demo.ipynb"
build_notebook(out, cells)
print("Wrote", out)
