"""Advanced: self-attention from scratch — verify shapes and causal structure."""
import torch
import torch.nn as nn


def _self_attention(embedding_dim):
    class SelfAttention(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.Wq = nn.Linear(d, d, bias=False)
            self.Wk = nn.Linear(d, d, bias=False)
            self.Wv = nn.Linear(d, d, bias=False)
        def forward(self, x):
            Q, K, V = self.Wq(x), self.Wk(x), self.Wv(x)
            scores = (Q @ K.T) / (K.size(-1) ** 0.5)
            w = torch.softmax(scores, dim=-1)
            return w @ V, w
    return SelfAttention(embedding_dim)


def test_self_attention_preserves_shape():
    torch.manual_seed(0)
    x = torch.randn(7, 5)
    sa = _self_attention(5)
    out, w = sa(x)
    assert out.shape == (7, 5)
    assert w.shape == (7, 7)
    # Each row of weights should sum to ~1 (softmax)
    assert torch.allclose(w.sum(dim=-1), torch.ones(7), atol=1e-5)


def test_masked_attention_is_causal():
    """Masked attention should have zero weight above the diagonal."""
    torch.manual_seed(0)
    x = torch.randn(5, 4)

    class MaskedSA(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.Wq = nn.Linear(d, d, bias=False)
            self.Wk = nn.Linear(d, d, bias=False)
            self.Wv = nn.Linear(d, d, bias=False)
        def forward(self, x):
            Q, K, V = self.Wq(x), self.Wk(x), self.Wv(x)
            scores = (Q @ K.T) / (K.size(-1) ** 0.5)
            n = x.size(0)
            mask = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask, float("-inf"))
            w = torch.softmax(scores, dim=-1)
            return w @ V, w

    _, w = MaskedSA(4)(x)
    # Upper triangle (strictly above diagonal) must be ~0
    n = w.size(0)
    upper = torch.triu(w, diagonal=1)
    assert upper.abs().max().item() < 1e-6, "causal mask leaked future info"


def test_multi_head_preserves_shape():
    torch.manual_seed(0)
    num_heads = 2
    embedding_dim = 8
    head_dim = embedding_dim // num_heads
    n = 7
    x = torch.randn(n, embedding_dim)

    class MHA(nn.Module):
        def __init__(self):
            super().__init__()
            self.Wq = nn.Linear(embedding_dim, embedding_dim, bias=False)
            self.Wk = nn.Linear(embedding_dim, embedding_dim, bias=False)
            self.Wv = nn.Linear(embedding_dim, embedding_dim, bias=False)
            self.Wo = nn.Linear(embedding_dim, embedding_dim, bias=False)
        def forward(self, x):
            Q = self.Wq(x).view(n, num_heads, head_dim).transpose(0, 1)
            K = self.Wk(x).view(n, num_heads, head_dim).transpose(0, 1)
            V = self.Wv(x).view(n, num_heads, head_dim).transpose(0, 1)
            scores = (Q @ K.transpose(-1, -2)) / (head_dim ** 0.5)
            w = torch.softmax(scores, dim=-1)
            a = w @ V
            return self.Wo(a.transpose(0, 1).contiguous().view(n, -1))

    out = MHA()(x)
    assert out.shape == (n, embedding_dim)
