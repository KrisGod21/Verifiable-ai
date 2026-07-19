"""
models/cnn_cifar.py
===================
Infrastructure module: Small ResNet-style CNN for CIFAR-10.

Architecture
------------
A simplified ResNet with basic residual blocks, suitable for CIFAR-10
(32×32×3, 10 classes). Balances expressiveness with CPU training speed.

    Input: (B, 3, 32, 32)
    Initial conv: 3→64 channels, 3×3
    ResBlock1: 64→64
    ResBlock2: 64→128, stride 2
    ResBlock3: 128→256, stride 2
    GlobalAvgPool → FC(256, 10)

    ~1.2M trainable parameters

Why this size?
--------------
CIFAR-10 needs more capacity than MNIST (RGB, more complex patterns).
ResNet-style blocks enable meaningful gradient flow even in FL settings
where local training is shallow (few local epochs).

Switching from MNIST to CIFAR-10 is a one-line config change.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """
    Basic residual block: Conv → BN → ReLU → Conv → BN + skip connection.

    Parameters
    ----------
    in_channels : int
    out_channels : int
    stride : int
        Stride for the first convolution. If > 1, uses a projection shortcut.
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3,
                                stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3,
                                stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # Projection shortcut when spatial dimensions or channels change
        self.shortcut: nn.Module
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out)


class CifarCNN(nn.Module):
    """
    Small ResNet-style CNN for CIFAR-10.

    Parameters
    ----------
    num_classes : int
        Number of output classes (default 10).
    """

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.init_conv = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.layer1 = ResidualBlock(64, 64, stride=1)
        self.layer2 = ResidualBlock(64, 128, stride=2)
        self.layer3 = ResidualBlock(128, 256, stride=2)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Parameters
        ----------
        x : torch.Tensor, shape (B, 3, 32, 32)

        Returns
        -------
        torch.Tensor, shape (B, num_classes) — raw logits
        """
        x = self.init_conv(x)          # (B, 64, 32, 32)
        x = self.layer1(x)             # (B, 64, 32, 32)
        x = self.layer2(x)             # (B, 128, 16, 16)
        x = self.layer3(x)             # (B, 256, 8, 8)
        x = self.global_pool(x)        # (B, 256, 1, 1)
        x = x.view(x.size(0), -1)      # (B, 256)
        return self.fc(x)              # (B, num_classes)


def get_cifar_model(num_classes: int = 10) -> CifarCNN:
    """Factory function for CIFAR-10 model."""
    return CifarCNN(num_classes=num_classes)
