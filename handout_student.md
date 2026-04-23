# Student Handout — AI Application Building Workshop

## Today's schedule

| Time | What |
|------|------|
| 09:00 | Unit 1: HuggingFace pipelines → meeting summarizer |
| 10:45 | Unit 2: Gradio → turn it into a web app |
| 13:15 | Unit 3: PyTorch → train a neural net on MNIST |
| 15:00 | Unit 4: LoRA → fine-tune a small LLM |
| 16:40 | Unit 5 (bonus): ReAct agents with tools |

## Before we start — checklist

- [ ] Signed into a **Google account** in your browser
- [ ] Bookmarked this handout
- [ ] Ready to upload a file to Colab (use the folder icon in the left sidebar)

## For each lab

1. Open the lab notebook (instructor will share a link).
2. File → Save a copy in Drive (so your edits persist).
3. Runtime → Change runtime type → **T4 GPU** → Save.
4. Work through the cells top-to-bottom. Ask questions in chat / raise hand.

## Common pitfalls

- **"No GPU allocated"** — sometimes Colab free tier denies GPU. Switch to a different Google account, or run on CPU (slower but works for Units 1–3).
- **Models download slowly the first time** — usually fine by the second cell. Don't re-run install cells unless needed.
- **Gradio public link doesn't load** — use the inline iframe instead: add `inline=True` to `demo.launch()`.

## Key ideas to leave with

- An LLM is **one tool** in a toolkit; Gradio, PyTorch, LoRA, agents are all ways of wielding it.
- **Fine-tuning changes behavior; RAG/search tools add knowledge.** Know which you need.
- The same 4-step training loop powers MNIST and GPT.
- Agents = LLM + tools + a reasoning loop.

## After the workshop

Each notebook has a "Stretch" section. Try them. The full materials are in the `workshop__final/` directory.

Questions during or after? Reach out to the instructor.
