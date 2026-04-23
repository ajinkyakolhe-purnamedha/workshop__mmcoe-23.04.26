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
# # Unit 1 — Lecture Code-along: Open-source LLMs & HuggingFace
#
# Run these cells live as we go through the slides. Each snippet illustrates one concept.
#
# **Setup:** Runtime → T4 GPU.

# %%
# Setup (run once at the start — downloads take ~30 seconds)
# !pip install -q transformers==4.44.2

# %% [markdown]
# ## Slide: Tokens vs Words
#
# An LLM sees **tokens**, not words. Tokens are sub-word pieces.

# %%
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("gpt2")

sentence = "HuggingFace is revolutionizing AI applications!"
tokens = tok.tokenize(sentence)
ids = tok.encode(sentence)

print("Sentence :", sentence)
print("Words    :", len(sentence.split()))
print("Tokens   :", len(tokens), "→", tokens)
print("Token IDs:", ids)

# %% [markdown]
# ## Slide: The `pipeline` API — one interface, many tasks
#
# HuggingFace's `pipeline()` abstracts model loading, tokenizing, and postprocessing.

# %%
from transformers import pipeline

# Task 1: sentiment
sentiment = pipeline("sentiment-analysis")
print(sentiment("I love this workshop!"))
print(sentiment("The WiFi is terrible."))

# %%
# Task 2: text generation
gen = pipeline("text-generation", model="gpt2", max_new_tokens=30, pad_token_id=50256)
print(gen("The future of AI applications is")[0]["generated_text"])

# %%
# Task 3: summarization
summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")
text = (
    "HuggingFace is a company that provides open-source tools for machine learning. "
    "It hosts thousands of pre-trained models that anyone can download and use. "
    "The transformers library has become the standard way to use LLMs in Python. "
    "Both academia and industry rely on HuggingFace for rapid experimentation."
)
print(summarizer(text, max_length=30, min_length=10)[0]["summary_text"])

# %% [markdown]
# ## Slide: Model size — bigger ≠ always better
#
# Compare parameter counts. We target **2B–20B** models for local work.

# %%
import torch
from transformers import AutoModel

small = AutoModel.from_pretrained("distilbert-base-uncased")
small_params = sum(p.numel() for p in small.parameters()) / 1e6

medium = AutoModel.from_pretrained("bert-base-uncased")
medium_params = sum(p.numel() for p in medium.parameters()) / 1e6

print(f"distilbert-base: {small_params:.0f}M params")
print(f"bert-base      : {medium_params:.0f}M params")
print(f"Ratio          : {medium_params/small_params:.2f}x")
# Note: a 70B-param model would be ~1000x bigger — far beyond a T4

# %% [markdown]
# ## Slide: Chaining pipelines → our lab
#
# In the lab you'll chain **ASR (audio → text)** with **summarization (text → summary)**
# to build a meeting summarizer. The pattern:
#
# ```
# audio → pipeline("automatic-speech-recognition") → transcript
# transcript → pipeline("summarization") → summary
# ```
#
# That's the entire "architecture." Open-source LLMs + `pipeline()` = production-ready.
