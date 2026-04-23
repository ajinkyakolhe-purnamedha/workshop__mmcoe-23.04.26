"""Generate Unit 3 advanced: self-attention from scratch."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from build_nb import build_notebook

cells = [
    ("md", """# Unit 3 — Advanced: Self-Attention from Scratch

**Goal:** Implement the attention mechanism — the single idea that turned neural networks into LLMs. After Unit 3's MNIST net, the natural question is *"but how does GPT work?"* Here's the answer in ~60 lines of PyTorch.

**What you'll build:**
1. **Self-attention** — each token decides which other tokens matter.
2. **Masked (causal) self-attention** — the variant that makes language modeling possible.
3. **Multi-head attention** — several attention streams in parallel.

**Runtime:** CPU is fine — everything is tiny."""),

    ("code", """import torch
import torch.nn as nn
print("torch:", torch.__version__)"""),

    ("md", """## Step 1 — self-attention

A token is a vector. Self-attention asks: *"for each token, which other tokens should I pay attention to, and by how much?"*

The three projections:
- **Q** (query): what am I looking for?
- **K** (key): what do I contain?
- **V** (value): what should I pass forward if picked?

**Attention(Q, K, V) = softmax(Q · Kᵀ / √d) · V**"""),

    ("code", """class SelfAttention(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        # Three learned linear projections. No bias — same as the original paper.
        self.W_query = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.W_key   = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.W_value = nn.Linear(embedding_dim, embedding_dim, bias=False)

    def forward(self, x):
        # x: (num_tokens, embedding_dim)
        Q = self.W_query(x)
        K = self.W_key(x)
        V = self.W_value(x)

        # Similarity: (num_tokens, num_tokens) — row i col j = how much token i attends to token j
        scores = Q @ K.T
        d_k = K.size(-1)
        scaled = scores / (d_k ** 0.5)          # prevent huge dot-products → saturated softmax

        weights = torch.softmax(scaled, dim=-1)  # each row sums to 1
        return weights @ V, weights              # return both so we can visualize"""),

    ("md", """## Test it — 7 random tokens, 5-dim embeddings"""),

    ("code", """torch.manual_seed(0)
num_tokens, embedding_dim = 7, 5
tokens = torch.randn(num_tokens, embedding_dim)

sa = SelfAttention(embedding_dim)
out, weights = sa(tokens)

print("input  shape :", tokens.shape)
print("output shape :", out.shape)          # same shape — that's the point
print()
print("attention weights (each row sums to ~1):")
print(weights.detach().round(decimals=2))"""),

    ("md", """## Step 2 — masked (causal) self-attention

For language modeling you predict the next token from previous ones — you **must not** attend to future positions (that would be cheating). We zero out the upper-triangular part by setting those scores to `-∞` before softmax."""),

    ("code", """class MaskedSelfAttention(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.W_query = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.W_key   = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.W_value = nn.Linear(embedding_dim, embedding_dim, bias=False)

    def forward(self, x):
        Q = self.W_query(x); K = self.W_key(x); V = self.W_value(x)
        n = x.size(0)

        scores = (Q @ K.T) / (K.size(-1) ** 0.5)
        # Upper triangle (above the diagonal) = future positions → mask them out
        causal_mask = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal_mask, float("-inf"))

        weights = torch.softmax(scores, dim=-1)
        return weights @ V, weights"""),

    ("code", """msa = MaskedSelfAttention(embedding_dim)
_, causal_weights = msa(tokens)
print("Each token can only attend to itself + earlier tokens:")
print(causal_weights.detach().round(decimals=2))"""),

    ("md", """## Step 3 — multi-head attention

One attention layer sees the tokens one way. **Multi-head** attention runs several attention layers in parallel, each with its own Q/K/V — they can specialize (e.g., one head tracks syntax, another tracks long-range reference).

We concatenate their outputs and project back."""),

    ("code", """class MultiHeadAttention(nn.Module):
    def __init__(self, embedding_dim, num_heads):
        super().__init__()
        assert embedding_dim % num_heads == 0, "embedding_dim must divide evenly across heads"
        self.head_dim   = embedding_dim // num_heads
        self.num_heads  = num_heads

        # one Linear creates all heads at once — cheaper than a ModuleList
        self.W_query = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.W_key   = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.W_value = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.W_out   = nn.Linear(embedding_dim, embedding_dim, bias=False)

    def forward(self, x):
        n = x.size(0)
        # Split embedding into (num_heads, head_dim) — each head sees a slice
        Q = self.W_query(x).view(n, self.num_heads, self.head_dim).transpose(0, 1)
        K = self.W_key(x).view(n, self.num_heads, self.head_dim).transpose(0, 1)
        V = self.W_value(x).view(n, self.num_heads, self.head_dim).transpose(0, 1)
        # shapes now: (num_heads, num_tokens, head_dim)

        scores  = (Q @ K.transpose(-1, -2)) / (self.head_dim ** 0.5)
        weights = torch.softmax(scores, dim=-1)
        attn    = weights @ V                      # (heads, tokens, head_dim)

        # Concat heads back: (tokens, heads * head_dim) == (tokens, embedding_dim)
        concatenated = attn.transpose(0, 1).contiguous().view(n, -1)
        return self.W_out(concatenated)"""),

    ("code", """# Must have embedding_dim divisible by num_heads
tokens8 = torch.randn(7, 8)       # 8-dim embeddings
mha = MultiHeadAttention(embedding_dim=8, num_heads=2)
print("output shape:", mha(tokens8).shape)    # (7, 8) — same as input"""),

    ("md", """## What we just did

Stack a few `MaskedSelfAttention` + feed-forward blocks with residual connections, add positional embeddings, and you have a **decoder-only transformer** — the architecture of GPT-2, GPT-3, Llama, Qwen, and friends.

Everything you just saw runs inside every LLM call in Units 1, 2, 4.

## Stretch

1. Add **positional encoding** to `tokens` before attention — attention on its own is permutation-invariant (can't tell "cat sat" from "sat cat").
2. Build a full transformer block: `LayerNorm → MHA → + residual → LayerNorm → FFN → + residual`.
3. Count the parameters in your 6-head, 64-dim transformer block and compare against Qwen2-0.5B's per-layer size."""),
]

out = pathlib.Path(__file__).parent.parent / "03-neural-networks" / "advanced" / "self_attention.ipynb"
out.parent.mkdir(parents=True, exist_ok=True)
build_notebook(out, cells)
print("Wrote", out)
