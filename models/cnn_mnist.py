"""
models/cnn_mnist.py
===================
Infrastructure module: CNN model for MNIST classification.

Architecture
------------
A lightweight 2-conv + 2-fc CNN designed for MNIST (28×28 grayscale, 10 classes).

    Input: (B, 1, 28, 28)
    Conv1: 1→32 channels, 3×3 kernel, ReLU, MaxPool 2×2
    Conv2: 32→64 channels, 3×3 kernel, ReLU, MaxPool 2×2
    Flatten → FC(1024, 128) → ReLU → Dropout(0.25) → FC(128, 10)

    ~93K trainable parameters

Why this size?
--------------
Small enough to run on CPU in seconds per round, but large enough that
the parameter space (d ≈ 93K) makes the SVD-based detector meaningful
(SVD of a 10×93K matrix is computationally non-trivial for the ZKP cost model).

In experiments we flatten state_dict values into a single vector of length d.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict


class MnistCNN(nn.Module):
    """
    Lightweight CNN for MNIST.

    Parameters
    ----------
    num_classes : int
        Number of output classes (default 10 for MNIST).
    dropout : float
        Dropout probability in the fully-connected layer.
    """

    def __init__(self, num_classes: int = 10, dropout: float = 0.25) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(dropout)
        # After two 2×2 pools on 28×28: 28 → 14 → 7; channels: 64
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Parameters
        ----------
        x : torch.Tensor, shape (B, 1, 28, 28) or (B, 784)

        Returns
        -------
        torch.Tensor, shape (B, num_classes)  — raw logits
        """
        if len(x.shape) == 2 and x.size(1) == 784:
            x = x.view(-1, 1, 28, 28)
        x = self.pool(F.relu(self.conv1(x)))  # (B, 32, 14, 14)
        x = self.pool(F.relu(self.conv2(x)))  # (B, 64, 7, 7)
        x = x.view(x.size(0), -1)             # (B, 64*7*7 = 3136)
        x = F.relu(self.fc1(x))               # (B, 128)
        x = self.dropout(x)
        x = self.fc2(x)                        # (B, num_classes)
        return x


def get_mnist_model(num_classes: int = 10, dropout: float = 0.25) -> MnistCNN:
    """
    Factory function for the MNIST CNN.

    Parameters
    ----------
    num_classes : int
    dropout : float

    Returns
    -------
    MnistCNN (on CPU by default; caller moves to device if needed)
    """
    return MnistCNN(num_classes=num_classes, dropout=dropout)


def count_parameters(model: nn.Module) -> int:
    """Return total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def flatten_state_dict(state_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
    """
    Flatten a model state dict into a single 1-D parameter vector.

    Used by the detector (which operates on vectors of model updates Δw_i)
    and by the ZKP cost model (which estimates cost from parameter count d).

    Parameters
    ----------
    state_dict : dict
        Model.state_dict() or a delta (Δw = w_new - w_old).

    Returns
    -------
    torch.Tensor, shape (d,)  — 1-D float32 vector
    """
    return torch.cat([v.detach().cpu().float().flatten() for v in state_dict.values()])


def unflatten_state_dict(
    flat_tensor: torch.Tensor,
    reference_state_dict: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """
    Reconstruct a state dict from a flat parameter vector.

    Parameters
    ----------
    flat_tensor : torch.Tensor, shape (d,)
    reference_state_dict : dict
        Used to recover the shapes of each parameter tensor.

    Returns
    -------
    Dict[str, torch.Tensor]
    """
    result = {}
    ptr = 0
    for key, val in reference_state_dict.items():
        n = val.numel()
        result[key] = flat_tensor[ptr: ptr + n].view(val.shape).to(val.dtype)
        ptr += n
    return result
