"""Advanced: DIY pipeline — tokenizer + model + forward + generation loop."""
import pytest


@pytest.mark.slow
def test_manual_sentiment_forward():
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    name = "distilbert-base-uncased-finetuned-sst-2-english"
    tok = AutoTokenizer.from_pretrained(name)
    m   = AutoModelForSequenceClassification.from_pretrained(name)
    m.eval()

    inputs = tok("I love HuggingFace!", return_tensors="pt")
    with torch.no_grad():
        out = m(**inputs)
    assert out.logits.shape == (1, 2)
    label = m.config.id2label[out.logits.argmax(dim=-1).item()]
    assert label in {"POSITIVE", "NEGATIVE"}


@pytest.mark.slow
def test_manual_generation_loop():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained("gpt2")
    m   = AutoModelForCausalLM.from_pretrained("gpt2")
    m.eval()

    ids = tok.encode("The future of AI is", return_tensors="pt")
    initial_len = ids.shape[-1]
    with torch.no_grad():
        for _ in range(5):
            logits = m(ids).logits[:, -1, :]
            next_id = logits.argmax(dim=-1, keepdim=True)
            ids = torch.cat([ids, next_id], dim=-1)
    assert ids.shape[-1] == initial_len + 5
