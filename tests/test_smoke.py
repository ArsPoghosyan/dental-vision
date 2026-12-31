import torch

import dental_vision


def test_package_imports():
    assert dental_vision.__version__ == "0.1.0"


def test_autograd_runs():
    x = torch.ones(3, requires_grad=True)
    (x**2).sum().backward()
    assert torch.equal(x.grad, torch.full((3,), 2.0))