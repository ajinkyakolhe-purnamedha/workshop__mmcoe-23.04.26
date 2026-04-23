# Instructor Run-sheet

## 30 minutes before workshop starts

- [ ] Open all **10 notebooks** (5 `lecture_demo.ipynb` + 5 `lab.ipynb`) in browser, each with GPU runtime selected.
- [ ] Pre-run the `!pip install` cells in each `lecture_demo.ipynb` and the `lab.ipynb` for Units 1, 2, 4 (saves ~2 min per lab).
- [ ] Have the shared OpenAI API key ready (for Unit 5 lecture-demo and lab).
- [ ] Have `sample_meeting.wav` and `pride_prejudice_ift.json` ready to share (Drive link or email attachment).
- [ ] Test projector / screen share.
- [ ] Open slides in Marp preview / browser — one window per unit.

## How to use lecture_demo.ipynb

- Open the notebook **alongside** the slides (split screen works well).
- Run one cell per slide section — each cell maps to a specific slide concept.
- The code is short on purpose: short enough to read aloud while it runs.
- If a cell is slow on the first run (model download), talk through the slide while it loads.

## Timing cues (when to move on)

### Unit 1 (09:00–10:30)
- 09:00–09:35 — Lecture (slides)
- 09:35–09:40 — Everyone logged into Colab, file uploaded
- 09:40–10:25 — Lab
- 10:25–10:30 — Discussion + announce break

**If running long:** skip the "swap summarizer" exercise.

### Unit 2 (10:45–12:15)
- Lecture 35 min; Lab 50 min
- **Gradio public link fails on campus WiFi?** Have students add `inline=True, share=False` to `demo.launch()`.

### Unit 3 (13:15–14:45)
- Lecture 35 min; Lab 50 min
- **If students' training runs slow on CPU:** reduce epochs from 10 → 3.

### Unit 4 (15:00–16:30) — highest timing risk
- Lecture 30 min (keep tight)
- Lab 55 min
- Training takes ~3-5 min — use that time to discuss LoRA math on the whiteboard.
- **If `Trainer` fails with OOM:** reduce `per_device_train_batch_size` to 1 and `max_length` in tokenizer to 256.

### Unit 5 (16:40–17:55) — BONUS, can collapse
- If any earlier unit overran: shrink this to a 45-min instructor-led demo (walk through the notebook on screen, no student lab).
- If on track: 30 min lecture + 40 min lab.

## Common failures & fixes

| Symptom | Fix |
|---------|-----|
| Student's Colab says "no GPU available" | Switch Google account, or run on CPU (Units 1–3 only) |
| `pip install` fails on version | Remove version pins; latest versions usually work |
| `apply_chat_template` missing method | Upgrade `transformers` to 4.44+ |
| LoRA training hangs at step 0 | Usually tokenizer.pad_token not set — add `tokenizer.pad_token = tokenizer.eos_token` before `Trainer` |
| Gradio `share=True` URL doesn't load | Add `inline=True`, or use `share=False` and embed in Colab cell |
| OpenAI key rejected | Check key validity; fallback to demoing with your own key on projector |

## After each unit

- [ ] 5-min break
- [ ] Ask: "What surprised you in the last unit?" (1 student, quick)
- [ ] Tease next unit

## End of day (17:55–18:00)

- [ ] Show the handout — "everything we did is in this directory"
- [ ] Q&A
- [ ] Thank you & what to try next

---

## Rehearsal notes (fill in the night before)

Run through each notebook on Colab with a T4 runtime. Document any findings below:

- Unit 1: _________
- Unit 2: _________
- Unit 3: _________
- Unit 4: _________
- Unit 5: _________
