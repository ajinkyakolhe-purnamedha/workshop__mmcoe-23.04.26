"""Generate Unit 3 lecture code-along notebook."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from build_nb import build_notebook

cells = [
    ("md", """# Unit 3 — Lecture Code-along: Neural Networks with PyTorch

We'll build up from one neuron → one layer → a trained network — all on screen.

**Setup:** Runtime → T4 GPU (or CPU — this demo is tiny)."""),

    ("code", """# No pip install needed — torch is pre-installed on Colab
import torch
import torch.nn as nn
print("torch version:", torch.__version__)"""),

    ("md", """## Slide: A neuron is a tiny calculator

$$y = \\text{activation}(w \\cdot x + b)$$

Weight, bias, activation. Three knobs."""),

    ("code", """# A single neuron, by hand (no PyTorch)
w, b = 2.0, -1.0   # weight, bias
def relu(z):  return max(0, z)

for x in [-2, -1, 0, 1, 2]:
    y = relu(w * x + b)
    print(f"x = {x:+d}  →  w*x + b = {w*x+b:+.1f}  →  relu = {y:.1f}")"""),

    ("md", """## Slide: The same neuron in PyTorch

`nn.Linear(1, 1)` *is* a neuron. The weight and bias are *learnable parameters*."""),

    ("code", """neuron = nn.Linear(in_features=1, out_features=1)
print("weight :", neuron.weight.item())
print("bias   :", neuron.bias.item())
print()
x = torch.tensor([[2.0]])
print("neuron(2.0) =", neuron(x).item())"""),

    ("md", """## Slide: Stack neurons → a network

Many neurons in parallel = a *layer*. Stacked layers = a *network*."""),

    ("code", """net = nn.Sequential(
    nn.Linear(1, 16),   # 16 neurons, each sees the same input
    nn.ReLU(),
    nn.Linear(16, 1),   # 1 output neuron
)
total = sum(p.numel() for p in net.parameters())
print(net)
print(f"total params = {total}")"""),

    ("md", """## Slide: Training — teach the network with data

We want the net to learn **y = 3x + 2**. We'll show it examples and let it self-correct."""),

    ("code", """# Generate toy data
torch.manual_seed(0)
X = torch.randn(200, 1) * 3
Y = 3 * X + 2 + 0.1 * torch.randn(200, 1)

# Fresh network, optimizer, loss
model = nn.Sequential(nn.Linear(1, 16), nn.ReLU(), nn.Linear(16, 1))
opt   = torch.optim.Adam(model.parameters(), lr=0.05)
loss_fn = nn.MSELoss()

# The 4-step loop
losses = []
for step in range(300):
    pred = model(X)                # 1. forward
    loss = loss_fn(pred, Y)        # 2. loss
    opt.zero_grad(); loss.backward() # 3. backward
    opt.step()                     # 4. step
    losses.append(loss.item())
    if step % 50 == 0:
        print(f"step {step:3d}  loss = {loss.item():.4f}")
print("final loss:", losses[-1])"""),

    ("md", """## Slide: Watch the loss drop

The network learned by itself. This is the same process that trains GPT — just bigger."""),

    ("code", """import matplotlib.pyplot as plt
plt.plot(losses)
plt.xlabel("step"); plt.ylabel("loss")
plt.title("Loss over training")
plt.yscale("log")
plt.show()"""),

    ("code", """# Predictions after training
print("x=5  → predicted:", model(torch.tensor([[5.0]])).item(), " (true: 17)")
print("x=-3 → predicted:", model(torch.tensor([[-3.0]])).item(), " (true: -7)")"""),

    ("md", """## Slide: Lab preview

In the lab you'll apply the same 4-step loop to MNIST — handwritten digits.
The only thing that changes is the input shape (28×28 image instead of 1 number) and the output (10 classes instead of 1 value). The *training loop* is identical."""),
]

out = pathlib.Path(__file__).parent.parent / "03-neural-networks" / "lecture_demo.ipynb"
build_notebook(out, cells)
print("Wrote", out)
