"""Unit 3 lecture demo — torch building blocks + toy training loop."""
import pytest


def test_torch_imports():
    import torch
    assert torch.__version__


def test_single_neuron_forward():
    import torch, torch.nn as nn
    neuron = nn.Linear(1, 1)
    y = neuron(torch.tensor([[2.0]]))
    assert y.shape == (1, 1)


def test_sequential_net_builds():
    import torch.nn as nn
    net = nn.Sequential(nn.Linear(1, 16), nn.ReLU(), nn.Linear(16, 1))
    n = sum(p.numel() for p in net.parameters())
    assert n > 30  # ~49


def test_toy_training_loss_decreases():
    import torch, torch.nn as nn
    torch.manual_seed(0)
    X = torch.randn(200, 1) * 3
    Y = 3 * X + 2 + 0.1 * torch.randn(200, 1)
    model = nn.Sequential(nn.Linear(1, 16), nn.ReLU(), nn.Linear(16, 1))
    opt   = torch.optim.Adam(model.parameters(), lr=0.05)
    loss_fn = nn.MSELoss()

    loss_start = None
    for _ in range(10):
        pred = model(X)
        loss = loss_fn(pred, Y)
        opt.zero_grad(); loss.backward(); opt.step()
        if loss_start is None:
            loss_start = loss.item()
    assert loss.item() < loss_start, f"no learning: {loss_start:.3f} → {loss.item():.3f}"


def test_scalar_prediction():
    import torch, torch.nn as nn
    model = nn.Sequential(nn.Linear(1, 16), nn.ReLU(), nn.Linear(16, 1))
    out = model(torch.tensor([[5.0]]))
    assert isinstance(out.item(), float)
