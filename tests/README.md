# Workshop Smoke Tests (pytest)

Smoke tests for every lecture demo and lab notebook. Each test mirrors its notebook's
code but with reduced loop counts (e.g., 2 training steps instead of 3 epochs) —
the goal is to catch crashes and import errors, **not** to verify pedagogical quality.

## Layout

```
tests/
├── conftest.py                # shared fixtures (qwen, asr, bart, audio, dataset)
├── pytest.ini                 # pytest config (markers, filters)
├── test_unit_01_lecture.py    # one file per notebook
├── test_unit_01_lab.py
├── ...
└── test_unit_05_lab.py
```

## Running

```bash
# Activate the venv the workshop tests were authored against
source .venv_smoke/bin/activate     # or: .venv_smoke/bin/pytest ...

# All tests
pytest

# Just one unit
pytest test_unit_04_lecture.py test_unit_04_lab.py

# Skip slow tests (no model downloads, ~5 seconds)
pytest -m "not slow"

# Include OpenAI-requiring tests
OPENAI_API_KEY=sk-... pytest

# Show only test names (quieter)
pytest -q
```

## Marker reference

- `@pytest.mark.slow` — takes >30s (model downloads, actual training)
- `@pytest.mark.skipif(not OPENAI_API_KEY)` — agent tests needing an OpenAI key
  (driven by `conftest.needs_openai`)

## First-run vs repeat

The first `pytest` run downloads ~5 GB of HuggingFace models into
`~/.cache/huggingface/`. Subsequent runs reuse the cache and complete in ~45 seconds.

## What's tested vs. what's not

- ✅ Imports succeed
- ✅ Models download from HF without 404s
- ✅ Code runs end-to-end without exceptions
- ✅ Tensor shapes flow correctly
- ✅ LoRA training runs 2 steps (loss is finite)
- ❌ Output **quality** (summary usefulness, fine-tune voice-transfer)
- ❌ Gradio UI actually renders in a browser (only instantiation)
- ❌ Unit 5 agent's tool-picking behavior (needs OpenAI key)

For pedagogical quality, do the full Colab rehearsal.

## Running on Colab

Upload the `tests/` folder to your Colab working directory and:

```python
!pip install -q pytest
!cd tests && pytest -v
```

No venv needed on Colab — it has transformers/torch pre-installed.
