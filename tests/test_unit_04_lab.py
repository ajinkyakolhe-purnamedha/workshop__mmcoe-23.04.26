"""Unit 4 lab — full pipeline with 2 training steps instead of 3 epochs."""
import json, pytest


def test_dataset_parses(dataset_path):
    data = json.load(open(dataset_path))
    assert len(data) >= 10
    assert "instruction" in data[0] and "output" in data[0]


@pytest.mark.slow
def test_ask_helper_generates(qwen_tokenizer, qwen_model):
    import torch
    msgs = [{"role": "user", "content": "Say hi."}]
    inputs = qwen_tokenizer.apply_chat_template(
        msgs, return_tensors="pt", add_generation_prompt=True
    )
    with torch.no_grad():
        out = qwen_model.generate(
            inputs, max_new_tokens=5, do_sample=False,
            pad_token_id=qwen_tokenizer.eos_token_id,
        )
    text = qwen_tokenizer.decode(out[0][inputs.shape[-1]:], skip_special_tokens=True)
    assert isinstance(text, str)


@pytest.mark.slow
def test_format_and_tokenize_pipeline(qwen_tokenizer, dataset_path):
    from datasets import Dataset
    data = json.load(open(dataset_path))[:3]

    def fmt(e):
        msgs = [{"role": "user", "content": e["instruction"]},
                {"role": "assistant", "content": e["output"]}]
        return {"text": qwen_tokenizer.apply_chat_template(msgs, tokenize=False)}

    ds = Dataset.from_list(data).map(fmt)
    assert len(ds) == 3
    assert ds[0]["text"].startswith(("<|im_start|>", "<s>", "["))  # some chat tag

    def tok(e):
        o = qwen_tokenizer(e["text"], truncation=True, max_length=256, padding="max_length")
        o["labels"] = o["input_ids"].copy()
        return o

    tokenized = ds.map(tok, remove_columns=ds.column_names)
    assert "input_ids" in tokenized.features


@pytest.mark.slow
def test_lora_trainer_runs_two_steps(fresh_qwen, dataset_path):
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, TaskType
    from transformers import Trainer, TrainingArguments, DataCollatorForLanguageModeling

    tok, model = fresh_qwen
    cfg = LoraConfig(task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16,
                     target_modules=["q_proj", "v_proj"])
    model = get_peft_model(model, cfg)

    data = json.load(open(dataset_path))[:4]
    def fmt(e):
        m = [{"role": "user", "content": e["instruction"]},
             {"role": "assistant", "content": e["output"]}]
        return {"text": tok.apply_chat_template(m, tokenize=False)}
    def tokfn(e):
        o = tok(e["text"], truncation=True, max_length=128, padding="max_length")
        o["labels"] = o["input_ids"].copy()
        return o

    ds = (Dataset.from_list(data)
          .map(fmt)
          .map(tokfn, remove_columns=["text", "instruction", "output"]))

    args = TrainingArguments(
        output_dir="/tmp/wk_pytest_out",
        per_device_train_batch_size=1, gradient_accumulation_steps=1,
        max_steps=2, learning_rate=1e-4, logging_steps=1,
        save_strategy="no", report_to=[],
    )
    trainer = Trainer(model=model, args=args, train_dataset=ds,
                      data_collator=DataCollatorForLanguageModeling(tok, mlm=False))
    trainer.train()  # no exception = pass
