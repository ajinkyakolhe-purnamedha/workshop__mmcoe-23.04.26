marp: true
theme: default
class: lead
pagination: true
---

# **Lecture 3: Under the Hood: Neural Networks with PyTorch**

---

## From Black Box to Building Block of Neural Network

In previous lectures, we used powerful models with simple APIs. It's like magic!

```python
from transformers import pipeline

# Audio to Text
summarizer = pipeline("summarization")
audio_to_text = pipeline("automatic-speech-recognition")
text = audio_to_text("meeting_audio.flac")

# Summarization
summary = summarizer(text)

neural_network = summarizer.model
print(summary)
```

This is incredibly powerful, but it's a "black box." To truly innovate, we need to understand what's *inside* the box. Today, we open it up and learn to build the engine ourselves.

At its core, the engine is a **Neural Network**.

---
## The Neuron: A Simple Calculator

Before we build a whole engine, let's look at a single part. A neuron is like a simple calculator.

*   It takes one or more numbers as **inputs**.
*   It multiplies each input by an **importance value** (a "weight").
*   It sums these weighted inputs and adds a **correction value** (a "bias").
*   It passes the result through an **activation function** to decide the final output.

It's a simple, predictable unit.

---

## The Network: A Colony of Calculators

A single neuron is simple. But what happens when you connect thousands, or even billions, of them together?

You get a **Neural Network**.

This is the **"ant colony" effect**:
*   A single ant is a simple creature with basic rules.
*   A colony of ants is a "superorganism" that can build complex nests, find food efficiently, and defend territory.

The intelligence of the colony **emerges** from the interactions of many simple units. A neural network is the same: the power isn't in one neuron, it's in the immense, interconnected network.

---

## The Brain Analogy: The Importance of Connections

The complexity of a brain is related to its number of neurons and connections. We try to replicate this in AI.

*   **Ant**: ~250,000 neurons
*   **Mouse**: ~71,000,000 neurons
*   **Human**: ~86,000,000,000 neurons
*   **Modern LLM (e.g., GPT-3)**: ~175,000,000,000 **parameters** (connections)

A trained neural network is just a file of numbers representing the *strength* of these connections. These numbers are called **parameters** or **weights**.

---

## The Building Blocks: Parameters

*   **The Core Idea**: A trained neural network is a file of numbers called **parameters**. These numbers represent the network's "knowledge."
*   **Connection Strength**: The value of a parameter determines how important a connection is. A large positive value is a strong, excitatory connection; a negative value is an inhibitory one.
*   **Key Questions**:
    *   What does it mean if a parameter's value is zero?
    *   How are the initial parameters of a network determined before it learns anything?

---

## Building a Simple Neural Network with PyTorch

Let's build a small network. It's like a team of 40 ants—it can perform a simple task.

*   **Code-Along:** `lecture_demo.ipynb` — section *"A neuron is a tiny calculator"* through *"Stack neurons → a network"*
    ```python
    import torch
    import torch.nn as nn

    # A simple network with one hidden layer
    simple_neural_network = nn.Sequential(
        nn.Linear(in_features=3, out_features=8), # Layer 1: 3 inputs, 8 outputs
        nn.ReLU(),                               # Activation: Introduce non-linearity
        nn.Linear(in_features=8, out_features=1)  # Layer 2: 8 inputs, 1 output
    )

    # Total Parameters: (3*8 + 8) + (8*1 + 1) = 41
    print(simple_neural_network)
    ```
This network has only **41** parameters. It can learn simple patterns, but it won't write a poem. For that, we need scale.

---

## The Cost of Intelligence in Biological Animals: An Energy Trade-Off

Why don't animals have infinitely many neurons? Because brains are incredibly energy-intensive.

*   **The "Selfish Brain"**: The human brain is only **2%** of our body weight but consumes **20%** of our total energy. It's a very expensive organ to run!
*   **The AI Parallel**: More parameters in a neural network mean more calculations. This requires more powerful GPUs and consumes more electricity.

There's a direct trade-off between model size (intelligence) and its operational cost.

---

## The Cost of Building Artificial Intelligence: Hardware

Training large models is expensive, not just in energy, but in hardware.

*   **Expensive VRAM:** Training large models requires GPUs with massive amounts of VRAM (Video RAM) to hold all the parameters at once.
*   **Training Time:** More parameters mean longer training times, leading to higher costs for renting cloud GPUs.
*   **The Goal:** Achieve the best performance with the most efficient model possible. This is a major field of AI research.

---

## How a Neural Network Learns (The Intuitive Idea)

How do we find the right values for our trillions of parameters? We use an iterative process.

1.  **Make a Guess**: Pass some data through the network and see what it predicts.
2.  **Measure the Error**: Compare the network's guess to the correct answer. The difference is the "error" or **"loss"**.
3.  **Nudge the Parameters**: Make tiny adjustments to all the network's parameters in a direction that reduces the error. This is the magic step, called **backpropagation**.
4.  **Repeat**: Do this millions of times with lots of data.

This entire process is called **Gradient Descent**.

---

## The Learning Blueprint: The 4-Step Pipeline

This intuitive process is formalized into a standard 4-step pipeline in PyTorch.

1.  **Dataset**: The source of truth. A collection of inputs and their correct corresponding outputs.
2.  **Model**: The neural network we defined, with all its layers and (initially random) parameters.
3.  **Loss Function**: The function that precisely measures the error between the model's prediction and the correct output.
4.  **Optimizer**: The algorithm that adjusts the model's parameters based on the error. It's the engine that drives Gradient Descent.

---

## The 4-Step Pipeline in Code

*   **Code-Along:** `lecture_demo.ipynb` — section *"Training — teach the network with data"* (the 4-step loop learning y = 3x + 2)
    ```python
    # 1. Dataset (Example)
    X = torch.randn(100, 10) # 100 samples, 10 features each
    y = torch.randn(100, 1)  # 100 corresponding labels
    # DataLoader provides data in manageable batches
    dataset = TensorDataset(X, y) 
    train_loader = DataLoader(dataset, batch_size=10)

    # 2. Model (Defined earlier)
    model = SimpleModel()

    # 3. Error Reduction via learning
    # Loss Function (How we measure error)
    # Mean Squared Error is common for regression tasks
    loss_fn = torch.nn.MSELoss()

    # Adjust model.parameters() so that loss_fn reduces... 
    # Finding relationship between model.parameters() & loss_fn is Automatically Calculated by Autograd 

    

    ```
*   **Key Question**: Why do we use a `DataLoader` to process data in batches instead of all at once?

---

## Simplifying the Loop with PyTorch Lightning

Writing the training loop (the "repeat" step) by hand can be tedious. **PyTorch Lightning** is a library that abstracts away the boilerplate code, letting you focus on the science.

*   **Code-Along:** `lecture_demo.ipynb` — the loss-plot + predictions cells at the end (same loop, now visualized). *Note: we use plain PyTorch rather than Lightning to keep concepts explicit.*
    ```python
    import pytorch_lightning as pl

    class SimpleModel(pl.LightningModule):
        # All the science happens in here
        def __init__(self, model):
            super().__init__()
            self.model = model

        def training_step(self, batch, batch_idx):
            x, y = batch
            y_hat = self.model(x)
            loss = F.mse_loss(y_hat, y)
            return loss
        
        def configure_optimizers(self):
            return torch.optim.Adam(self.parameters(), lr=0.02)

    # Lightning handles all the engineering!
    trainer = pl.Trainer(max_epochs=10)
    trainer.fit(model, train_loader)
    ```

---

## Watching the Learning Happen

How do we know if the model is actually learning? We plot the **loss curve**.

![Image of a downward-sloping loss curve](https://i.imgur.com/UDAc2de.png)

*   **The Ideal Curve**: We want to see the training loss go down steadily over time.
*   **Overfitting**: A key problem to watch for is when the training loss goes down, but a separate *validation* loss starts to go up. This means the model is memorizing the training data instead of learning to generalize.
*   **Monitoring Tools**: Services like **Weights & Biases (WandB)** are essential for tracking experiments and visualizing these curves.

---

## Key Takeaways & What's Next

*   Neural networks get their power from the **emergent intelligence** of many simple, interconnected units (neurons).
*   A model's "knowledge" is stored in its **parameters** (weights).
*   Training is the process of adjusting parameters to minimize error, using a standard **4-step pipeline** (Dataset, Model, Loss, Optimizer).
*   There is a direct trade-off between a model's size/intelligence and its computational **cost**.
*   Tools like **PyTorch Lightning** separate the science (model design) from the engineering (training loop).

**Next up in Lecture 4**: We'll apply these concepts to a real-world task: building a sentiment analysis model.

---

## Going deeper (optional stretch)

After MNIST, the natural question is *"but how does GPT work?"* — **attention** is the bridge.

**See `advanced/self_attention.ipynb`** — implement self-attention, causal (masked) self-attention, and multi-head attention from scratch in ~60 lines of PyTorch. ~20 minutes.

*Recommended if you want to connect today's neural networks to tomorrow's fine-tuning of LLMs.*