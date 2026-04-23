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
# # Unit 1 — Advanced: Build `pipeline()` from Scratch
#
# **Goal:** Open up `pipeline()` and show what it actually does under the hood. By the end you'll have reimplemented sentiment analysis and text generation without using `pipeline()` at all.
#
# **Why:** When something breaks (wrong shape, OOM, weird output), you need to know which layer is responsible. `pipeline()` hides all of it.
#
# **Runtime:** T4 GPU or CPU.

# %%
# !pip install -q transformers==4.44.2

# %% [markdown]
# ## Step 1 — the tokenizer
#
# `pipeline()` quietly converts your string to token IDs. Let's do it ourselves.

# %%
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased-finetuned-sst-2-english")

text = "I love HuggingFace!"
print("Text       :", text)
print("Tokens     :", tokenizer.tokenize(text))
print("IDs        :", tokenizer.encode(text))
print("Reversible :", tokenizer.decode(tokenizer.encode(text)))

# %% [markdown]
# ## Step 2 — the model
#
# `AutoModelForSequenceClassification` gives us a PyTorch module. We feed it tensors, it returns logits.

# %%
import torch
from transformers import AutoModelForSequenceClassification

model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased-finetuned-sst-2-english"
)
model.eval()
print(model.config.id2label)  # what the logits mean

# %% [markdown]
# ## Step 3 — forward pass
#
# Encode with padding, feed tensors, get logits.

# %%
inputs = tokenizer(text, return_tensors="pt")
print("Input tensor shape:", inputs["input_ids"].shape)

with torch.no_grad():
    outputs = model(**inputs)

print("Logits shape:", outputs.logits.shape)   # (1, 2) — POSITIVE/NEGATIVE
print("Logits      :", outputs.logits)

# %% [markdown]
# ## Step 4 — decoding into a human-readable answer
#
# Softmax for probabilities, argmax for the predicted label.

# %%
probs = torch.softmax(outputs.logits, dim=-1)
pred_id = probs.argmax(dim=-1).item()
label   = model.config.id2label[pred_id]
score   = probs[0, pred_id].item()

print(f"Label: {label}  ({score:.2%})")

# %% [markdown]
# ## Compare with `pipeline()` — same result, one line
#
# Everything above is what `pipeline()` did for you. Same math, same model, same answer.

# %%
from transformers import pipeline
p = pipeline("sentiment-analysis",
             model="distilbert-base-uncased-finetuned-sst-2-english")
print(p(text))

# %% [markdown]
# ## Harder case — a text-generation *loop*
#
# Sentiment needed one forward pass. Generation needs a loop: predict next token, append, repeat.

# %%
from transformers import AutoTokenizer, AutoModelForCausalLM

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

print("\nGenerated:", gen_tok.decode(ids[0]))

# %% [markdown]
# ## Why this matters
#
# - **`model.generate()`** is a wrapper around the loop above — plus beam search, top-k, temperature, etc.
# - **`pipeline()`** is a wrapper around *that*, plus tokenizer + model loading + post-processing.
# - Knowing the three layers lets you debug: *"Is my input tokenizing correctly? Are the logits sane? Is my sampling strategy the problem?"*
#
# ## Stretch
#
# 1. Swap `argmax` for temperature sampling: `torch.multinomial(torch.softmax(logits / T, dim=-1), 1)`.
# 2. Stop when `next_id == gen_tok.eos_token_id`.
# 3. Add top-k filtering: keep only the top-k logits, set the rest to `-inf` before softmax.
#
# You've just rebuilt 80% of `transformers.GenerationMixin`.
