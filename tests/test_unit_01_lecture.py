"""Unit 1 lecture demo — tokenizer, pipelines, param counts."""
import pytest


@pytest.mark.slow
def test_tokenizer_tokenizes_subwords():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2")
    tokens = tok.tokenize("HuggingFace is revolutionizing AI applications!")
    assert len(tokens) > 4


@pytest.mark.slow
def test_sentiment_pipeline():
    from transformers import pipeline
    p = pipeline("sentiment-analysis")
    out = p("I love this workshop!")
    assert out[0]["label"] in {"POSITIVE", "NEGATIVE", "LABEL_0", "LABEL_1"}


@pytest.mark.slow
def test_text_generation_gpt2():
    from transformers import pipeline
    gen = pipeline("text-generation", model="gpt2", max_new_tokens=5, pad_token_id=50256)
    out = gen("The future of AI is")[0]["generated_text"]
    assert isinstance(out, str) and len(out) > 20


@pytest.mark.slow
def test_summarization_distilbart(summarizer_distilbart):
    text = "HuggingFace provides open-source ML tools. It hosts thousands of models. " * 3
    out = summarizer_distilbart(text, max_length=30, min_length=10)
    assert "summary_text" in out[0]


@pytest.mark.slow
def test_distilbert_param_count():
    from transformers import AutoModel
    m = AutoModel.from_pretrained("distilbert-base-uncased")
    n = sum(p.numel() for p in m.parameters()) / 1e6
    assert 50 < n < 100, f"distilbert params unexpected: {n}M"
