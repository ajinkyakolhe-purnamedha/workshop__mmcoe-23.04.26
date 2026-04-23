---
marp: true
theme: default
class: lead
---

# **Lecture 2: The Open-Source Revolution**
## Your Path to Building Custom AI

---

## 1. LLM Landscape - Overview of Essential Lingo Learned

Recap of essential lingo from Lecture 1:

*   **Tokens vs Words**: LLMs process tokens (word pieces), not complete words
*   **Prompt vs Paragraph**: A prompt to an LLM is like a paragraph of instructions to a human
*   **Context Window**: LLM's short-term memory capacity
*   **Parameters**: LLM's brain size (connections) - 2B to 8B+ parameters
*   **Training Dataset**: LLM's long-term memory from massive text data
*   **Pre-trained, Generalist, Customizable**: Core LLM characteristics

---
## LLM Landscape

Models at a Glance: A 2025 Snapshot

| Model Family      | Type          | Est. Parameters | Training Data (Tokens) | Est. Training Cost | Context Window (Tokens) |
| :---------------- | :------------ | :-------------- | :--------------------- | :----------------- | :---------------------- |
| **Gemini 2.5 Pro**  | Closed-Source | ~1-2 Trillion   | >10 Trillion           | $100M - $200M+     | **1,000,000**           |
| **GPT-4 Turbo**     | Closed-Source | ~1.8 Trillion   | ~13 Trillion           | $70M - $150M+      | 128,000                 |
| **Claude 3 Opus**   | Closed-Source | ~1 Trillion+    | ~10 Trillion           | $60M - $120M+      | 200,000                 |
| **Llama 3**         | Open-Source   | 8B, 70B, 400B+  | 15 Trillion            | $20M - $50M+       | 8,192                   |
| **Mistral Large**   | Open-Source   | ~100B+          | Not Disclosed          | $10M - $25M+       | 32,768                  |
| **Qwen 2**          | Open-Source   | 0.5B - 57B      | 3 Trillion             | $1M - $15M+        | 32,768 - 128,000        |
---

## 2. Building LLM API Apps - Summarize Meeting + Audio Transcribe + Summary

```python
import openai

# Set your API key
openai.api_key = "YOUR_API_KEY"

def summarize_meeting(audio_file_path):
    # 1. Transcribe the audio using the Whisper API
    with open(audio_file_path, "rb") as audio_file:
        transcription = openai.Audio.transcribe("whisper-1", audio_file)

    # 2. Summarize the transcription using the GPT-3.5 API
    response = openai.Completion.create(
        engine="text-davinci-003",
        prompt=f"Summarize the following meeting transcription:\n\n{transcription.text}",
        max_tokens=200
    )

    return response.choices[0].text

# Get user input
audio_file = "path/to/your/meeting.mp3"

# Generate and print the summary
summary = summarize_meeting(audio_file)
print(summary)
```

**Architecture:**
```
User Interface -> Backend Server -> Whisper API (Audio-to-Text)
                                 -> GPT-3.5 API (Summarization)
```

---

## 3. Building Same App with Open Source LLM - HuggingFace Demo

**Meeting Summarizer using HuggingFace Pipeline & Tasks:**

```python
from transformers import pipeline
import librosa  # for audio processing

def summarize_meeting_huggingface(audio_file_path):
    # 1. Transcribe audio using HuggingFace automatic speech recognition
    transcriber = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-small"
    )
    
    # Load and transcribe audio
    transcription = transcriber(audio_file_path)
    transcript_text = transcription['text']
    
    # 2. Summarize the transcription using HuggingFace summarization
    summarizer = pipeline(
        "summarization", 
        model="facebook/bart-large-cnn"
    )
    
    summary = summarizer(
        transcript_text, 
        max_length=130, 
        min_length=30, 
        do_sample=False
    )
    
    return summary[0]['summary_text']

# Get user input
audio_file = "path/to/your/meeting.wav"

# Generate and print the summary
summary = summarize_meeting_huggingface(audio_file)
print("Meeting Summary:", summary)
```

**Architecture:**
```
User Interface -> Backend Server -> HuggingFace Whisper (Audio-to-Text)
                                 -> HuggingFace BART (Summarization)
```

**Key Advantages:**
*   **No API Keys**: Everything runs locally
*   **Data Privacy**: Audio never leaves your server
*   **Cost Effective**: No per-token charges
*   **Customizable**: Can fine-tune models for your domain

---

## 4. Introduction to LLM - Hands-on Code

**AutoModel + AutoTokenizer & Pipeline all in one:**

```python
# Method 1: Using Pipeline (Simple)
from transformers import pipeline

summarizer = pipeline('summarization', model='facebook/bart-large-cnn')
text = "Your long meeting transcript here..."
summary = summarizer(text, max_length=130, min_length=30)

# Method 2: Using AutoModel & AutoTokenizer (Advanced)
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

tokenizer = AutoTokenizer.from_pretrained('facebook/bart-large-cnn')
model = AutoModelForSeq2SeqLM.from_pretrained('facebook/bart-large-cnn')

inputs = tokenizer(text, return_tensors='pt', truncation=True)
outputs = model.generate(**inputs, max_length=130, min_length=30)
summary = tokenizer.decode(outputs[0], skip_special_tokens=True)
```

---

## 5. How LLM Learns - Pre-training, Instruction Following, and Human Alignment

**Three Key Learning Phases:**

1.  **Pre-training**: LLM reads massive internet text to learn language patterns and world knowledge
    *   Input: Raw text from internet, books, articles
    *   Output: Base model with general knowledge
    
2.  **Instruction Following**: Model learns to follow specific instructions and prompts
    *   Input: Instruction-response pairs
    *   Output: Model that can follow commands
    
3.  **Human Alignment**: Model learns human preferences and safety
    *   Input: Human feedback on model outputs
    *   Output: Helpful, harmless, honest model

---

## 6. Essential Lingo - Training & Fine-tuning

**Key Training Concepts:**

*   **Training**: Building the model from scratch (expensive, $100M+)
*   **Fine-tuning**: Adapting pre-trained model to specific task (affordable, $1K-10K)
*   **Dataset**: Collection of text used for training/fine-tuning
*   **Epochs**: Number of times model sees the entire dataset
*   **Learning Rate**: How fast the model learns (too fast = unstable, too slow = inefficient)
*   **Parameters**: Model weights that get updated during training

---

## 7. Analogy of Learning - Pre-training, Fine-tuning, and Instruction Fine-tuning

**Think of an LLM as a Brilliant Student:**

*   **Pre-training**: Student reads entire internet, books, and articles → builds foundational knowledge
*   **Fine-tuning**: Student gets internship at law firm → learns to apply general knowledge to legal documents, becomes specialist
*   **Instruction Fine-tuning**: Student learns to follow specific instructions and formats → becomes helpful assistant

**OR Think of LLM as a Grand Library:**

*   **Pre-training**: Librarian reads every book, creates internal knowledge map
*   **Fine-tuning**: Specialist donates rare medical texts → librarian integrates new domain expertise
*   **Instruction Fine-tuning**: Librarian learns to answer questions in specific formats

---

## 8. Because of HuggingFace, Start with Pre-trained Models and Fine-tuning

**The 90/10 Rule of LLM Development:**

*   **90% of solutions**: Built by fine-tuning existing pre-trained models
*   **10% of cases**: Require training from scratch (fundamentally new architectures)
*   **HuggingFace Makes This Easy**: 
    *   Thousands of pre-trained models
    *   Simple fine-tuning APIs
    *   Standardized interfaces
    *   Community contributions

**Why Start with Pre-trained Models:**
*   Saves massive compute costs ($100M+ → $1K-10K)
*   Proven base knowledge and capabilities
*   Faster time to deployment
*   Battle-tested architectures

---

## 9. Model Size - Increasing Size = Increasing Capability

**Target for Local Application Development: 2B to 20B Models**

| Model Size | Capabilities | Hardware Requirements | Use Case |
|------------|-------------|---------------------|----------|
| **0.5B-2B** | Basic tasks | CPU/Small GPU | Edge devices, mobile |
| **2B-8B** | Good performance | High-end consumer GPU | Local development |
| **8B-20B** | Strong capabilities | Professional GPU | Production apps |
| **20B+** | SOTA performance | Multiple enterprise GPUs | Research/cloud |

**Key Insight:** We require more GPUs to train, but once trained, we can run them locally. **This is our target for application development.**

**Local Development Benefits:**
*   Data privacy (data never leaves your servers)
*   No API costs for high-volume usage
*   Full customization and control
*   No network dependency

---

## Key Takeaways & What's Next

*   LLM landscape spans from 0.5B to 20B+ parameters for different use cases
*   HuggingFace provides the essential toolkit for open-source LLM development  
*   Fine-tuning pre-trained models is the practical path for 90% of applications
*   Local development with 2B-20B models offers privacy, control, and cost benefits
*   Three learning phases: pre-training → instruction following → human alignment

**Next up in Lecture 3**: We'll take a step back and build a solid foundation in the core concepts of neural networks and deep learning using PyTorch. This will give us the understanding we need to truly master the art of fine-tuning.

---

## Going deeper (optional stretch)

If you want to understand what `pipeline()` actually does under the hood:

**See `advanced/diy_pipeline.ipynb`** — rebuild `pipeline()` from scratch using `AutoTokenizer` + `AutoModel` + a manual generation loop. ~15 minutes.

*Recommended if you're comfortable with the lab and want to reach under the abstraction.*
