"""Generate Unit 1 advanced: DIY pipeline from scratch."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from build_nb import build_notebook

cells = [
    ("md", """# Unit 1 — Advanced: Build `pipeline()` from Scratch

**Goal:** Open up `pipeline()` and show what it actually does under the hood. By the end you'll have reimplemented sentiment analysis and text generation without using `pipeline()` at all.

**Why:** When something breaks (wrong shape, OOM, weird output), you need to know which layer is responsible. `pipeline()` hides all of it.

**Runtime:** T4 GPU or CPU."""),

    ("code", """!pip install -q transformers==4.44.2"""),

    ("md", """## Step 1 — the tokenizer

`pipeline()` quietly converts your string to token IDs. Let's do it ourselves."""),

    ("code", """from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased-finetuned-sst-2-english")

text = "I love HuggingFace!"
print("Text       :", text)
print("Tokens     :", tokenizer.tokenize(text))
print("IDs        :", tokenizer.encode(text))
print("Reversible :", tokenizer.decode(tokenizer.encode(text)))"""),

    ("md", """## Step 2 — the model

`AutoModelForSequenceClassification` gives us a PyTorch module. We feed it tensors, it returns logits."""),

    ("code", """import torch
from transformers import AutoModelForSequenceClassification

model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased-finetuned-sst-2-english"
)
model.eval()
print(model.config.id2label)  # what the logits mean"""),

    ("md", """## Step 3 — forward pass

Encode with padding, feed tensors, get logits."""),

    ("code", """inputs = tokenizer(text, return_tensors="pt")
print("Input tensor shape:", inputs["input_ids"].shape)

with torch.no_grad():
    outputs = model(**inputs)

print("Logits shape:", outputs.logits.shape)   # (1, 2) — POSITIVE/NEGATIVE
print("Logits      :", outputs.logits)"""),

    ("md", """## Step 4 — decoding into a human-readable answer

Softmax for probabilities, argmax for the predicted label."""),

    ("code", """probs = torch.softmax(outputs.logits, dim=-1)
pred_id = probs.argmax(dim=-1).item()
label   = model.config.id2label[pred_id]
score   = probs[0, pred_id].item()

print(f"Label: {label}  ({score:.2%})")"""),

    ("md", """## Compare with `pipeline()` — same result, one line

Everything above is what `pipeline()` did for you. Same math, same model, same answer."""),

    ("code", """from transformers import pipeline
p = pipeline("sentiment-analysis",
             model="distilbert-base-uncased-finetuned-sst-2-english")
print(p(text))"""),

    ("md", """## Harder case — a text-generation *loop*

Sentiment needed one forward pass. Generation needs a loop: predict next token, append, repeat."""),

    ("code", """from transformers import AutoTokenizer, AutoModelForCausalLM

gen_tok   = AutoTokenizer.from_pretrained("gpt2")
gen_model = AutoModelForCausalLM.from_pretrained("gpt2")
gen_model.eval()

prompt = "The future of AI is"
ids = gen_tok.encode(prompt, return_tensors="pt")
print("Starting with", ids.shape[-1], "tokens")

# Generate 15 tokens by hand — the core of what `model.generate()` does
with torch.no_grad():
    for step in range(15):
        logits = gen_model(ids).logits[:, -1, :]   # last-token logits only
        next_id = logits.argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, next_id], dim=-1)

print("\\nGenerated:", gen_tok.decode(ids[0]))"""),

    ("md", """## Why this matters

- **`model.generate()`** is a wrapper around the loop above — plus beam search, top-k, temperature, etc.
- **`pipeline()`** is a wrapper around *that*, plus tokenizer + model loading + post-processing.
- Knowing the three layers lets you debug: *"Is my input tokenizing correctly? Are the logits sane? Is my sampling strategy the problem?"*

## Stretch

1. Swap `argmax` for temperature sampling: `torch.multinomial(torch.softmax(logits / T, dim=-1), 1)`.
2. Stop when `next_id == gen_tok.eos_token_id`.
3. Add top-k filtering: keep only the top-k logits, set the rest to `-inf` before softmax.

You've just rebuilt 80% of `transformers.GenerationMixin`."""),
]

out = pathlib.Path(__file__).parent.parent / "01-huggingface-pipelines" / "advanced" / "diy_pipeline.ipynb"
out.parent.mkdir(parents=True, exist_ok=True)
build_notebook(out, cells)
print("Wrote", out)
