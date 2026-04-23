"""Generate Unit 2 Gradio lab notebook."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from build_nb import build_notebook

cells = [
    ("md", """# Unit 2: Wrap Your Summarizer in a Gradio App

**Goal:** Take the Unit 1 summarizer and give it a browser UI that anyone can use.

**Steps:**
1. Load the same ASR + summarization pipelines.
2. Build a Gradio UI with audio upload + style dropdown.
3. Share the app via a public Gradio link.

**Runtime:** T4 GPU recommended."""),

    ("code", """# 1. Install dependencies
!pip install -q transformers==4.44.2 gradio==4.44.0 librosa"""),

    ("code", """# 2. Load the pipelines once (reused across UI requests)
from transformers import pipeline

print("Loading ASR...")
asr = pipeline("automatic-speech-recognition", model="openai/whisper-small")
print("Loading summarizer...")
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
print("Ready!")"""),

    ("code", """# 3. Define the summarization function with style control
STYLE_PROMPTS = {
    "Bullet points": lambda t: f"Summarize in 3-5 bullet points:\\n{t}",
    "Executive":     lambda t: f"Write a one-paragraph executive summary:\\n{t}",
    "Casual":        lambda t: f"Summarize this casually, like you're texting a friend:\\n{t}",
}

def summarize_audio(audio_path, style):
    if audio_path is None:
        return "(please upload an audio file)", ""
    transcript = asr(audio_path)["text"]
    # Note: BART-CNN doesn't actually follow prompt-style instructions,
    # but we can simulate by varying length/params per style.
    if style == "Bullet points":
        out = summarizer(transcript, max_length=120, min_length=30, do_sample=False)
        summary = "• " + out[0]["summary_text"].replace(". ", ".\\n• ")
    elif style == "Executive":
        out = summarizer(transcript, max_length=100, min_length=50, do_sample=False)
        summary = out[0]["summary_text"]
    else:  # Casual
        out = summarizer(transcript, max_length=60, min_length=15, do_sample=True, top_p=0.9)
        summary = "So basically — " + out[0]["summary_text"]
    return transcript, summary"""),

    ("code", """# 4. Build and launch the Gradio UI
import gradio as gr

with gr.Blocks(title="Meeting Summarizer") as demo:
    gr.Markdown("# 🎙️ Meeting Summarizer\\nUpload audio, pick a style, get a summary.")
    with gr.Row():
        with gr.Column():
            audio_in = gr.Audio(sources=["upload"], type="filepath", label="Upload meeting audio")
            style = gr.Dropdown(
                list(STYLE_PROMPTS.keys()),
                value="Bullet points", label="Summary style"
            )
            btn = gr.Button("Summarize", variant="primary")
        with gr.Column():
            transcript_out = gr.Textbox(label="Transcript", lines=6)
            summary_out = gr.Textbox(label="Summary", lines=6)
    btn.click(summarize_audio, inputs=[audio_in, style], outputs=[transcript_out, summary_out])

demo.launch(share=True, debug=False)"""),

    ("md", """## Exercise

1. Try the same audio with each of the 3 styles. How different are the outputs?
2. Add a **4th style** of your own. What's your prompt idea?
3. Add a **character-count** output next to the summary.

## Discussion

- Who is the user of this app? What would they ask for next?
- What breaks if we deploy this to 100 users? (Hint: we load the models once, but generation is CPU/GPU-bound per request.)

## Takeaways

- Gradio turned a Python function into a web app in ~20 lines.
- The same pipeline works — the UI is just a wrapper.
- Prompt / parameter variation is the simplest form of "prompt engineering.\""""),
]

out = pathlib.Path(__file__).parent.parent / "02-gradio-apps" / "lab.ipynb"
build_notebook(out, cells)
print("Wrote", out)
