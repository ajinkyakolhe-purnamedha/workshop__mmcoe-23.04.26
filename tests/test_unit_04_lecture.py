"""Unit 4 lecture demo — Qwen2-0.5B + LoRA param arithmetic."""
import pytest


@pytest.mark.slow
def test_qwen_loads_with_expected_params(qwen_model):
    n = sum(p.numel() for p in qwen_model.parameters())
    assert 400e6 < n < 700e6, f"Qwen2-0.5B param count unexpected: {n/1e6:.0f}M"


def test_lora_math_reduction():
    d, r = 896, 16
    full = d * d
    lora = 2 * d * r
    assert full / lora > 20, f"expected >20x reduction, got {full/lora:.1f}x"


@pytest.mark.slow
def test_peft_wraps_low_trainable_pct(fresh_qwen):
    from peft import LoraConfig, get_peft_model, TaskType
    _, model = fresh_qwen
    cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=16, lora_alpha=32,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    )
    pm = get_peft_model(model, cfg)
    trainable = sum(p.numel() for p in pm.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in pm.parameters())
    pct = 100 * trainable / total
    assert pct < 2.0, f"LoRA trainable pct too high: {pct:.2f}%"
