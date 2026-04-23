"""Unit 1 lab — ASR + summarization chain on sample audio."""
import pytest


def test_audio_asset_exists(audio_path):
    import pathlib
    assert pathlib.Path(audio_path).stat().st_size > 10_000


@pytest.mark.slow
def test_whisper_transcribes(asr_pipeline, audio_path):
    out = asr_pipeline(audio_path)
    assert "text" in out and len(out["text"]) > 20


@pytest.mark.slow
def test_bart_summarizes(summarizer_bart):
    text = "The Q4 planning meeting covered mobile optimization and user retention. " * 4
    out = summarizer_bart(text, max_length=40, min_length=10, do_sample=False)
    assert out[0]["summary_text"]


@pytest.mark.slow
def test_distilbart_alt_summarizes(summarizer_distilbart):
    out = summarizer_distilbart(
        "The team reviewed the project and made decisions. " * 5,
        max_length=30, min_length=8, do_sample=False,
    )
    assert out[0]["summary_text"]
