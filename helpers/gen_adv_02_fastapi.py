"""Generate Unit 2 advanced: FastAPI backend + HTTP client inside one Colab notebook."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from build_nb import build_notebook

cells = [
    ("md", """# Unit 2 — Advanced: FastAPI Backend + HTTP Client

**Goal:** Ship a proper web service, not just a Gradio demo. Define a REST API with FastAPI, run it locally, then call it from the same notebook — the way any real app would.

**Why:** Gradio is great for demos, but production apps look like **client ↔ API** over HTTP. Once you separate the model (server) from the UI (any language/framework), the LLM becomes a service any team can consume.

**Runtime:** T4 GPU. We run FastAPI inside the notebook via a background thread."""),

    ("code", """!pip install -q fastapi==0.115.0 uvicorn==0.30.6 nest_asyncio==1.6.0 requests transformers==4.44.2"""),

    ("md", """## Step 1 — define the API

FastAPI decorators turn Python functions into HTTP endpoints. Pydantic models describe the request/response JSON shape."""),

    ("code", """import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM

app = FastAPI(title="Qwen Chat API", version="1.0.0")

# ---- load the model once, at startup ----
MODEL = "Qwen/Qwen2-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model     = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, device_map="auto")

# ---- request / response shapes ----
class ChatRequest(BaseModel):
    message: str
    max_new_tokens: int = 80

class ChatResponse(BaseModel):
    reply: str
    tokens_generated: int

# ---- endpoints ----
@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL}

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    msgs = [{"role": "user", "content": req.message}]
    inputs = tokenizer.apply_chat_template(
        msgs, return_tensors="pt", add_generation_prompt=True
    ).to(model.device)
    with torch.no_grad():
        out = model.generate(
            inputs, max_new_tokens=req.max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    reply = tokenizer.decode(out[0][inputs.shape[-1]:], skip_special_tokens=True)
    return ChatResponse(reply=reply, tokens_generated=out.shape[-1] - inputs.shape[-1])

print("API defined. Routes:", [r.path for r in app.routes])"""),

    ("md", """## Step 2 — run the server inside the notebook

Colab doesn't have a terminal, so we run `uvicorn` in a background thread. `nest_asyncio` lets it coexist with the notebook's event loop."""),

    ("code", """import nest_asyncio, uvicorn, threading, time
nest_asyncio.apply()

def _run():
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")

server_thread = threading.Thread(target=_run, daemon=True)
server_thread.start()

# Wait a beat for the server to bind
time.sleep(3)
print("server thread alive:", server_thread.is_alive())"""),

    ("md", """## Step 3 — call it like any other web service

From *anywhere* — Python, curl, a mobile app — you POST JSON and get JSON back."""),

    ("code", """import requests

r = requests.get("http://localhost:8000/health")
print("HEALTH:", r.status_code, r.json())

r = requests.post(
    "http://localhost:8000/chat",
    json={"message": "In one sentence: what is a transformer?", "max_new_tokens": 60},
)
data = r.json()
print("\\nREPLY :", data["reply"])
print("TOKENS:", data["tokens_generated"])"""),

    ("md", """## Step 4 — FastAPI gives you docs for free

`@app.post` + `BaseModel` → automatic OpenAPI schema at `/docs` and `/openapi.json`. Let's fetch the schema programmatically."""),

    ("code", """schema = requests.get("http://localhost:8000/openapi.json").json()
print("paths:", list(schema["paths"].keys()))
print()
print("POST /chat body schema:",
      schema["components"]["schemas"]["ChatRequest"])"""),

    ("md", """## Step 5 — exposing the API publicly

Inside Colab, `localhost:8000` is only visible to *this* notebook. To let a real client (your phone, a teammate) hit it:

```python
# Requires a free ngrok account → put your token in NGROK_AUTHTOKEN
from pyngrok import ngrok
public_url = ngrok.connect(8000).public_url
print(public_url)   # e.g. https://abc-123.ngrok-free.app
```

Then anyone can `curl` that URL. *(Not run by default — needs a token.)*

## Why this matters

| Pattern | Gradio | FastAPI |
|---|---|---|
| Demo to one person | ✅ 10 lines | over-engineered |
| Backend for a React/Swift/Next.js app | ❌ | ✅ |
| Multiple clients / scaling | ❌ | ✅ |
| Versioning + documented API | ❌ | ✅ (OpenAPI) |

**Rule of thumb:** Gradio when *you* are the product. FastAPI when there's a product using your model.

## Stretch

1. Add a `/chat/stream` endpoint that streams tokens via Server-Sent Events (`StreamingResponse`).
2. Add authentication — an `Authorization: Bearer ...` header checked in a `Depends(...)`.
3. Deploy this to a real server (HuggingFace Spaces supports FastAPI, so does Vercel, Railway, fly.io)."""),
]

out = pathlib.Path(__file__).parent.parent / "02-gradio-apps" / "advanced" / "fastapi_backend.ipynb"
out.parent.mkdir(parents=True, exist_ok=True)
build_notebook(out, cells)
print("Wrote", out)
