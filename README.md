# AI Application Building Workshop

A 1-day hands-on workshop covering LLM applications, neural network foundations, fine-tuning, and agents — all on Google Colab free tier.

## Who this is for

Undergraduate / engineering students with Python basics. No prior ML experience required.

## What you'll leave with

- A meeting summarizer you built (HuggingFace pipelines)
- A shareable Gradio web app (UI wrapper)
- A neural network trained from scratch on MNIST (PyTorch)
- A small LLM you fine-tuned on a custom dataset (LoRA)
- **(Bonus)** A multi-tool ReAct agent

## Schedule

| Time | Unit |
|------|------|
| 09:00–10:30 | **Unit 1** — Open-source LLMs & HuggingFace pipelines |
| 10:30–10:45 | Break |
| 10:45–12:15 | **Unit 2** — LLM apps end-to-end with Gradio |
| 12:15–13:15 | Lunch |
| 13:15–14:45 | **Unit 3** — Neural networks with PyTorch |
| 14:45–15:00 | Break |
| 15:00–16:30 | **Unit 4** — Fine-tuning LLMs with LoRA |
| 16:30–16:40 | Break |
| 16:40–17:55 | **Unit 5 (Bonus)** — Agentic LLM systems |
| 17:55–18:00 | Wrap-up & Q&A |

## Setup (before you arrive)

1. A Google account (for Colab).
2. Open each notebook below and click "Open in Colab" / copy to your Drive.
3. For each notebook: Runtime → Change runtime type → **T4 GPU** → Save.

## Notebooks

Each unit ships **three** artifacts:
- `slides.md` — Marp slide deck for the lecture
- `lecture_demo.ipynb` — code-along notebook the instructor runs live during the lecture (students can open the same file and follow)
- `lab.ipynb` — hands-on notebook students work on during the lab block

| Unit | Slides | Lecture demo | Lab | Assets |
|------|--------|---------------|-----|--------|
| 1 | `01-huggingface-pipelines/slides.md` | `01-huggingface-pipelines/lecture_demo.ipynb` | `01-huggingface-pipelines/lab.ipynb` | `assets/sample_meeting.wav` |
| 2 | `02-gradio-apps/slides.md` | `02-gradio-apps/lecture_demo.ipynb` | `02-gradio-apps/lab.ipynb` | — |
| 3 | `03-neural-networks/slides.md` | `03-neural-networks/lecture_demo.ipynb` | `03-neural-networks/lab.ipynb` | — |
| 4 | `04-finetuning-lora/slides.md` | `04-finetuning-lora/lecture_demo.ipynb` | `04-finetuning-lora/lab.ipynb` | `assets/pride_prejudice_ift.json` |
| 5 (bonus) | `05-agents-bonus/slides.md` | `05-agents-bonus/lecture_demo.ipynb` | `05-agents-bonus/lab.ipynb` | OpenAI API key (instructor provides) |

## Editing the notebooks as Python files

Every `*.ipynb` is paired with a matching `*.py` (jupytext, percent format).
Edit whichever is easier — scripts for refactoring and diffing, notebooks for running.

```bash
# Install once
pip install jupytext

# After editing any .py or .ipynb, sync the pair
./sync.sh             # sync all
./sync.sh 01          # sync only Unit 1
```

Jupytext picks the newer file as the source of truth for each pair.
`# %%` marks a code cell; `# %% [markdown]` marks a markdown cell.

## Advanced / stretch notebooks

Three optional deep-dive notebooks for students who finish the lab early and want to go further. Each one takes the abstraction used in the main lab and peels back one layer.

| Unit | Notebook | What it teaches |
|---|---|---|
| 1 | `01-huggingface-pipelines/advanced/diy_pipeline.ipynb` | Rebuild `pipeline()` from scratch — tokenizer + model + forward + manual generation loop |
| 2 | `02-gradio-apps/advanced/fastapi_backend.ipynb` | Production-grade REST API with FastAPI, running inside Colab, called like a real web service |
| 3 | `03-neural-networks/advanced/self_attention.ipynb` | Self-attention, causal (masked) attention, and multi-head attention from scratch — the bridge from NN to LLM |

Each notebook is self-contained and takes 15–25 minutes.

## Smoke tests

Verify every notebook's code runs without crashes (pytest + shared fixtures):

```bash
cd tests
pytest                       # runs everything (~45 sec on warm HF cache)
pytest -m "not slow"         # skip model downloads (~5 sec)
pytest test_unit_04_lab.py   # one notebook
OPENAI_API_KEY=... pytest    # include agent tests
```

See `tests/README.md` for the full workflow.

## Rendering the slide decks

Slides are Marp-flavored markdown. To render:
- VS Code + Marp extension (live preview), or
- `npx @marp-team/marp-cli --html <slides.md>` to produce HTML
- `npx @marp-team/marp-cli --pdf <slides.md>` to produce PDF

## Credits

Assembled from two source workshops: Workshop A (`02-…`, `05-…`, `06-…`, `08-…`, `11-…` directories) and Workshop B (`workshop__coep/`).
