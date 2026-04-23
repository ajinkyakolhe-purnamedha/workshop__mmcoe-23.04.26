"""Unit 3 lab — MNIST load, model build, 1 batch forward+backward."""
import pytest


def test_imports():
    import torch, torch.nn as nn  # noqa
    import torchvision, torchinfo, torchmetrics  # noqa
    import datasets  # noqa


@pytest.mark.slow
def test_mnist_dataset_loads():
    from datasets import load_dataset
    ds = load_dataset("mnist", split="test[:50]")
    assert len(ds) == 50
    assert "image" in ds.features and "label" in ds.features


def test_model_builds_with_enough_params():
    import torch
    model = torch.nn.Sequential(
        torch.nn.Flatten(start_dim=1),
        torch.nn.Linear(28*28, 40), torch.nn.ReLU(),
        torch.nn.Linear(40, 30),    torch.nn.ReLU(),
        torch.nn.Linear(30, 10),
    )
    n = sum(p.numel() for p in model.parameters())
    assert n > 10_000, f"too few params: {n}"


@pytest.mark.slow
def test_one_batch_forward_backward():
    import torch, torch.nn as nn, torchvision
    from datasets import load_dataset
    ds = load_dataset("mnist", split="train[:20]")
    tx = torchvision.transforms.Compose([torchvision.transforms.ToTensor()])

    xs = torch.stack([tx(img) for img in ds["image"]]).float()
    ys = torch.tensor(ds["label"]).long()

    model = nn.Sequential(
        nn.Flatten(start_dim=1),
        nn.Linear(28*28, 40), nn.ReLU(),
        nn.Linear(40, 30),    nn.ReLU(),
        nn.Linear(30, 10),
    )
    opt = torch.optim.SGD(model.parameters(), lr=0.001)
    logits = model(xs)
    loss = nn.functional.cross_entropy(logits, ys)
    assert torch.isfinite(loss)
    opt.zero_grad(); loss.backward(); opt.step()
    assert logits.shape == (20, 10)
