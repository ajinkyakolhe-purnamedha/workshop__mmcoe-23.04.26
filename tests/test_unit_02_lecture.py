"""Unit 2 lecture demo — Gradio instantiation + Qwen persona chat."""
import pytest


def test_gradio_imports():
    import gradio as gr
    assert hasattr(gr, "Interface") and hasattr(gr, "Blocks")


def test_hello_world_interface():
    import gradio as gr
    demo = gr.Interface(fn=lambda n: f"Hi {n}", inputs="text", outputs="text")
    assert demo is not None


def test_typed_interface():
    import gradio as gr
    demo = gr.Interface(
        fn=lambda n, a, m: f"{n}/{a}/{m}",
        inputs=[gr.Textbox(), gr.Slider(1, 100, value=25),
                gr.Dropdown(["happy", "curious", "sleepy"])],
        outputs="text",
    )
    assert demo is not None


@pytest.mark.slow
def test_interface_wraps_sentiment_pipeline():
    import gradio as gr
    from transformers import pipeline
    p = pipeline("sentiment-analysis")
    def fn(t):
        r = p(t)[0]; return f"{r['label']} ({r['score']:.2%})"
    demo = gr.Interface(fn=fn, inputs="text", outputs="text")
    assert demo is not None
    assert "POSITIVE" in fn("I love this!") or "NEGATIVE" in fn("I love this!")


@pytest.mark.slow
def test_qwen_persona_chat(qwen_tokenizer, qwen_model):
    import torch
    msgs = [{"role": "system", "content": "You are a pirate."},
            {"role": "user",   "content": "Say hello."}]
    inputs = qwen_tokenizer.apply_chat_template(
        msgs, return_tensors="pt", add_generation_prompt=True
    )
    with torch.no_grad():
        out = qwen_model.generate(
            inputs, max_new_tokens=10, do_sample=False,
            pad_token_id=qwen_tokenizer.eos_token_id,
        )
    text = qwen_tokenizer.decode(out[0][inputs.shape[-1]:], skip_special_tokens=True)
    assert len(text) > 0
