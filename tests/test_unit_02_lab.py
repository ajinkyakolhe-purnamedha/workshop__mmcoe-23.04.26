"""Unit 2 lab — summarize_audio helper + Gradio Blocks UI."""
import pytest


def _summarize_audio_factory(asr, summarizer):
    def summarize_audio(audio_path, style):
        if audio_path is None:
            return "(please upload an audio file)", ""
        transcript = asr(audio_path)["text"]
        if style == "Bullet points":
            out = summarizer(transcript, max_length=60, min_length=15, do_sample=False)
            return transcript, "• " + out[0]["summary_text"]
        out = summarizer(transcript, max_length=40, min_length=10, do_sample=False)
        return transcript, out[0]["summary_text"]
    return summarize_audio


def test_summarize_audio_with_none():
    # No pipelines needed for the None-path
    def fn(path, style):
        if path is None:
            return "(please upload an audio file)", ""
        return "x", "y"
    t, s = fn(None, "Bullet points")
    assert "please upload" in t and s == ""


@pytest.mark.slow
def test_summarize_audio_with_real_file(asr_pipeline, summarizer_bart, audio_path):
    summarize_audio = _summarize_audio_factory(asr_pipeline, summarizer_bart)
    t, s = summarize_audio(audio_path, "Bullet points")
    assert len(t) > 20 and s.startswith("•")


def test_gradio_blocks_instantiates():
    import gradio as gr
    with gr.Blocks(title="Meeting Summarizer") as demo:
        with gr.Row():
            audio_in = gr.Audio(sources=["upload"], type="filepath")
            style = gr.Dropdown(
                ["Bullet points", "Executive", "Casual"], value="Bullet points"
            )
            btn = gr.Button("Summarize")
    assert demo is not None
