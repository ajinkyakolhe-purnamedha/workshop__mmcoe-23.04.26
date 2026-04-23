"""Generate Unit 4 fine-tuning lab notebook."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from build_nb import build_notebook

cells = [
    ("md", """# Unit 4: Fine-tuning an LLM with LoRA

**Goal:** Teach a small LLM to speak in the voice of Jane Austen's *Pride and Prejudice* by fine-tuning it on ~40 instruction-response pairs drawn from the novel.

**What you'll do:**
1. Load a small base LLM (`Qwen2-0.5B-Instruct`) and ask it a question.
2. Load a Pride & Prejudice instruction dataset.
3. Fine-tune the model with LoRA (only ~0.5% of parameters trained).
4. Ask the **same** question again. Compare the answers.

**Runtime:** Use a T4 GPU (Runtime → Change runtime type → T4 GPU)."""),

    ("code", """# 1. Install dependencies (≈30 seconds on Colab)
!pip install -q transformers==4.44.2 peft==0.13.0 accelerate==0.34.2 datasets==3.0.1 trl==0.11.0"""),

    ("code", """# 2. Upload the dataset file to Colab
# In the left sidebar (folder icon), upload: pride_prejudice_ift.json
# OR: use the wget command below if you host the file somewhere.

import os, json
assert os.path.exists("pride_prejudice_ift.json"), (
    "Upload pride_prejudice_ift.json to the Colab working directory before running."
)
data = json.load(open("pride_prejudice_ift.json"))
print(f"Loaded {len(data)} instruction-response pairs")
print("Example:", json.dumps(data[0], indent=2)[:400])"""),

    ("code", """# 3. Load the base model and tokenizer
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=torch.float16, device_map="auto"
)
print("Base model loaded. Params:", sum(p.numel() for p in model.parameters()) / 1e6, "M")"""),

    ("code", """# 4. Helper: ask the model a question
def ask(model, question, max_new_tokens=120):
    msgs = [{"role": "user", "content": question}]
    inputs = tokenizer.apply_chat_template(
        msgs, return_tensors="pt", add_generation_prompt=True
    ).to(model.device)
    with torch.no_grad():
        out = model.generate(
            inputs, max_new_tokens=max_new_tokens,
            do_sample=False, pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0][inputs.shape[-1]:], skip_special_tokens=True)

QUESTION = "Describe Mr. Darcy's character in two sentences."
print("BEFORE fine-tuning:")
print(ask(model, QUESTION))"""),

    ("code", """# 5. Format the dataset for supervised fine-tuning
from datasets import Dataset

def fmt(example):
    msgs = [
        {"role": "user", "content": example["instruction"]},
        {"role": "assistant", "content": example["output"]},
    ]
    return {"text": tokenizer.apply_chat_template(msgs, tokenize=False)}

ds = Dataset.from_list(data).map(fmt)
print(ds[0]["text"][:300])"""),

    ("code", """# 6. Attach LoRA adapters — only ~0.5% of params become trainable
from peft import LoraConfig, get_peft_model, TaskType

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()"""),

    ("code", """# 7. Tokenize the dataset
def tok(example):
    out = tokenizer(example["text"], truncation=True, max_length=512, padding="max_length")
    out["labels"] = out["input_ids"].copy()
    return out

tokenized = ds.map(tok, remove_columns=ds.column_names)
print("Tokenized dataset size:", len(tokenized))"""),

    ("code", """# 8. Train with the Trainer API (≈3-5 min on T4 for ~40 examples × 3 epochs)
from transformers import TrainingArguments, Trainer, DataCollatorForLanguageModeling

args = TrainingArguments(
    output_dir="/content/out",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=2,
    num_train_epochs=3,
    learning_rate=2e-4,
    logging_steps=5,
    save_strategy="no",
    fp16=True,
    report_to=[],
)
trainer = Trainer(
    model=model, args=args,
    train_dataset=tokenized,
    data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
)
trainer.train()"""),

    ("code", """# 9. Ask the SAME question after fine-tuning
print("AFTER fine-tuning:")
print(ask(model, QUESTION))"""),

    ("md", """## Discussion

- How did the tone change? Is it more Austen-like?
- What's the risk of fine-tuning on only 40 examples? (Hint: overfitting, loss of general knowledge.)
- **Stretch:** try a different question — does the style transfer, or only the facts?

## Takeaways

- Fine-tuning changes **behavior**, not knowledge.
- LoRA made it feasible on a T4 — we trained ~0.5% of params.
- Dataset quality matters more than quantity."""),
]

out = pathlib.Path(__file__).parent.parent / "04-finetuning-lora" / "lab.ipynb"
build_notebook(out, cells)
print("Wrote", out)
