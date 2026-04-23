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
# # Unit 1: Meeting Summarizer with HuggingFace Pipelines
#
# **Goal:** Build a pipeline that takes a meeting audio clip and returns a short summary — using only open-source models, no API keys.
#
# **Steps:**
# 1. Use Whisper to transcribe the audio.
# 2. Use BART to summarize the transcript.
# 3. Swap in a different summarizer and compare.
#
# **Runtime:** T4 GPU recommended but not required.

# %%
# 1. Install dependencies
# !pip install -q transformers==4.44.2 torch librosa

# %%
# 2. Upload the sample audio
# In the left sidebar, upload: sample_meeting.wav
# (Or use any short .wav / .mp3 clip you have.)

import os
AUDIO = "sample_meeting.wav"
assert os.path.exists(AUDIO), f"Upload {AUDIO} to the Colab working directory."
print("Audio file found:", os.path.getsize(AUDIO), "bytes")

# %%
# 3. Transcribe the audio with Whisper
from transformers import pipeline

asr = pipeline("automatic-speech-recognition", model="openai/whisper-small")
transcript = asr(AUDIO)["text"]
print("TRANSCRIPT:")
print(transcript)

# %%
# 4. Summarize the transcript with BART
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
summary = summarizer(transcript, max_length=80, min_length=20, do_sample=False)
print("SUMMARY:")
print(summary[0]["summary_text"])

# %% [markdown]
# ## Exercise — swap the summarizer
#
# Replace `facebook/bart-large-cnn` below with one of:
# - `sshleifer/distilbart-cnn-12-6` (smaller, faster)
# - `google/pegasus-xsum` (different style)
#
# How does the summary change?

# %%
# 5. Try a different summarizer
alt_summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")
alt_summary = alt_summarizer(transcript, max_length=80, min_length=20, do_sample=False)
print("ALT SUMMARY (distilbart):")
print(alt_summary[0]["summary_text"])

# %% [markdown]
# ## Discussion
#
# - Which summary is more faithful? Which is more readable?
# - How much did model size affect quality? Latency?
# - What would break if the audio were 1 hour long? (Hint: context window.)
#
# ## Takeaways
#
# - `pipeline()` is the fastest way to use any HF model.
# - You can chain pipelines: ASR → summarization → QA → …
# - Choosing between models is a recurring design decision — try several.
