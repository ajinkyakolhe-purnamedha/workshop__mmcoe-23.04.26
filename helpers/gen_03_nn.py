"""Port Workshop B's Digit Recognition notebook into Unit 3 lab.ipynb."""
import sys, pathlib, shutil
import nbformat as nbf

REPO_ROOT = pathlib.Path(__file__).parent.parent.parent
SRC = REPO_ROOT / "workshop__coep" / "4_Introduction_to_NN" / "3_Digit Recognition Educational.ipynb"
DST = REPO_ROOT / "workshop__final" / "03-neural-networks" / "lab.ipynb"

nb = nbf.read(str(SRC), as_version=4)

# Drop the Kaggle Competition Submission section (source cells 9, 10, 11).
# Cell 9 is the "# 4. Kaggle Competition Submission" markdown header;
# cells 10-11 reference /kaggle/input which doesn't exist on Colab.
# The MNIST lab proper ends at source cell 8 (final TRAIN_MODEL call).
nb.cells = [c for i, c in enumerate(nb.cells) if i < 9]

# Prepend an intro cell
intro = nbf.v4.new_markdown_cell("""# Unit 3: Neural Networks with PyTorch — Digit Recognition

**Goal:** Open the black box. Build a neural network from scratch and watch it learn to recognize handwritten digits (MNIST).

**What you'll do:**
1. Load the MNIST dataset.
2. Define a simple feed-forward network in PyTorch.
3. Write a training loop and watch loss drop.
4. Evaluate on test digits.

**Runtime:** T4 GPU recommended (trains in seconds). CPU is fine but slower.

---
""")

# Append a discussion cell
outro = nbf.v4.new_markdown_cell("""---

## Discussion

- What happens to loss vs. accuracy as we train? Why the gap?
- What if we doubled the hidden layer size? Halved it?
- Why does a GPU speed this up so much? (Hint: matrix multiplies in parallel.)

## Takeaways

- Every "LLM" is ultimately many of these building blocks stacked and specialized.
- The training loop — forward / loss / backward / step — is the same for MNIST and GPT.
- Understanding what's inside the box makes fine-tuning (Unit 4) far less mysterious.
""")

nb.cells = [intro] + list(nb.cells) + [outro]
# Ensure GPU metadata
nb.metadata.setdefault("colab", {})["provenance"] = []
nb.metadata["accelerator"] = "GPU"

DST.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, str(DST))
print(f"Wrote {DST} with {len(nb.cells)} cells")
