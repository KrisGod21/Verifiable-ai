"""
datasets/synthetic.py
=====================
Infrastructure module: Synthetic dataset generator (no internet required).

Purpose
-------
Provides a fully self-contained dataset when MNIST/CIFAR-10 are unavailable
(no internet, no torchvision cache). The synthetic dataset is designed to be
"FL-realistic": multi-class classification with configurable noise.

The synthetic data is not intended to be a research contribution — it is
purely an infrastructure fallback so the pipeline always runs.
"""

from typing import Tuple
import numpy as np
import torch
from torch.utils.data import TensorDataset


def make_synthetic_dataset(
    n_samples: int = 5000,
    n_classes: int = 10,
    n_features: int = 784,  # Same as MNIST flattened
    noise_std: float = 0.1,
    seed: int = 42,
) -> Tuple[TensorDataset, TensorDataset]:
    """
    Generate a synthetic multi-class classification dataset.

    Data generation process:
        1. Sample n_classes cluster centres from N(0, 1)^n_features
        2. Assign each sample to a class (roughly equal distribution)
        3. Sample each data point from N(centre_c, noise_std²·I)

    This creates a linearly separable dataset by default (noise_std < 1).

    Parameters
    ----------
    n_samples : int
        Total number of samples (split 80/20 train/test).
    n_classes : int
        Number of classes.
    n_features : int
        Input dimensionality.
    noise_std : float
        Standard deviation of Gaussian noise around class centres.
        Lower → easier (more separable); Higher → harder.
    seed : int
        Random seed.

    Returns
    -------
    train_dataset, test_dataset : TensorDataset
        Each has tensors (X: float32, y: int64).
        X is normalised to [0, 1] range.
    """
    rng = np.random.default_rng(seed)

    # Class centres: shape (n_classes, n_features)
    centres = rng.standard_normal((n_classes, n_features))

    # Assign labels
    labels = rng.integers(0, n_classes, size=n_samples)

    # Sample data
    X = np.zeros((n_samples, n_features), dtype=np.float32)
    for i in range(n_samples):
        c = labels[i]
        X[i] = centres[c] + rng.standard_normal(n_features) * noise_std

    # Normalise to [0, 1]
    X_min, X_max = X.min(), X.max()
    if X_max > X_min:
        X = (X - X_min) / (X_max - X_min)

    # Train / test split (80/20)
    split = int(0.8 * n_samples)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = labels[:split], labels[split:]

    train_ds = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(y_train.astype(np.int64)),
    )
    test_ds = TensorDataset(
        torch.from_numpy(X_test),
        torch.from_numpy(y_test.astype(np.int64)),
    )
    return train_ds, test_ds
