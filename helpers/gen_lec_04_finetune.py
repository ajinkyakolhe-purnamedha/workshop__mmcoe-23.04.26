"""Generate Unit 4 lecture code-along notebook."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from build_nb import build_notebook

cells = [
    ("md", """# Unit 4 — Lecture Code-along: Fine-tuning & LoRA

We'll build intuition for **why LoRA works** before the lab does it for real.

**Setup:** Runtime → T4 GPU."""),

    ("code", """!pip install -q transformers==4.44.2 peft==0.13.0"""),

    ("md", """## Slide: Full fine-tuning updates ALL parameters

Expensive. Let's see how many params a small LLM has."""),

    ("code", """from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2-0.5B-Instruct")
total = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total:,}  (≈ {total/1e6:.0f}M)")
print("Full fine-tuning = update all of these.")"""),

    ("md", """## Slide: LoRA decomposes the *update* matrix into two smaller matrices

For a weight matrix W of shape (d × d), we don't train `ΔW` directly.
We train `A` (d × r) and `B` (r × d) where **r is tiny** (e.g., 16).

$$\\Delta W = A \\cdot B$$

So we need `2*d*r` parameters instead of `d*d`."""),

    ("code", """# Concrete numbers: a single attention projection in Qwen2-0.5B
import numpy as np

d = 896      # hidden size of Qwen2-0.5B
r = 16       # LoRA rank

full_params   = d * d
lora_params   = 2 * d * r
print(f"Full fine-tune of ONE weight matrix: {full_params:>10,} params")
print(f"LoRA of the SAME matrix (r={r}):     {lora_params:>10,} params")
print(f"Reduction: {full_params/lora_params:.0f}x smaller")"""),

    ("md", """## Slide: Let's actually apply LoRA to the model

`peft` handles all the math. Watch the trainable-params count drop."""),

    ("code", """from peft import LoraConfig, get_peft_model, TaskType

config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16, lora_alpha=32,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
)
peft_model = get_peft_model(model, config)
peft_model.print_trainable_parameters()"""),

    ("md", """## Slide: The *data* matters more than the scale

A few hundred high-quality **instruction-response pairs** beats millions of noisy ones.

Here's one example from the Pride & Prejudice dataset we'll use in the lab:"""),

    ("code", """import json
example = {
    "instruction": "Describe Mr. Darcy's character in two sentences.",
    "output": "Mr. Darcy is a gentleman of large fortune and larger reserve, "
              "whose proud manner at first conceals a heart capable of the deepest constancy. "
              "Though he is too apt to esteem his own consequence, beneath that cold exterior "
              "beats a generous and honourable spirit."
}
print(json.dumps(example, indent=2))
print()
print("Pattern: every training example teaches the model to respond *in this voice* "
      "to *this kind of prompt*.")"""),

    ("md", """## Slide: Before/after — the "wow" moment you'll see in the lab

```
BEFORE fine-tune → "Mr. Darcy is a character from Pride and Prejudice..."
AFTER  fine-tune → "Mr. Darcy is a gentleman of large fortune and larger reserve,
                    whose proud manner at first conceals a heart..."
```

Same model, same question, different *voice*.
Fine-tuning changed **behavior**, not **knowledge** — a lesson we'll repeat."""),
]

out = pathlib.Path(__file__).parent.parent / "04-finetuning-lora" / "lecture_demo.ipynb"
build_notebook(out, cells)
print("Wrote", out)
