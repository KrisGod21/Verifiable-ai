"""
datasets/loaders.py
===================
Infrastructure module: Dataset loading with automatic fallback.

Purpose
-------
Provides a unified interface for loading MNIST, CIFAR-10, or synthetic data.
Automatically falls back to synthetic data if torchvision download fails,
ensuring the pipeline runs even without internet access.

Switching datasets is a one-line config change:
    dataset: mnist    → 10-class, 28×28, fast training
    dataset: cifar10  → 10-class, 32×32×3, slower training
    dataset: synthetic → no internet needed, always works
"""

import os
import logging
from pathlib import Path
from typing import Tuple, Optional

import torch
from torch.utils.data import Dataset, DataLoader, Subset
import numpy as np

logger = logging.getLogger(__name__)

# ─── Default data root ───────────────────────────────────────────────────────
DEFAULT_DATA_ROOT = Path(__file__).parent.parent / "data"


def get_dataset(
    name: str,
    data_root: Optional[Path] = None,
    download: bool = True,
) -> Tuple[Dataset, Dataset]:
    """
    Load a dataset by name. Falls back to synthetic on failure.

    Parameters
    ----------
    name : str
        One of: "mnist", "cifar10", "synthetic"
    data_root : Path, optional
        Root directory for dataset storage. Defaults to ./data/
    download : bool
        Whether to attempt downloading if not cached.

    Returns
    -------
    train_dataset, test_dataset : Dataset
    """
    data_root = Path(data_root or DEFAULT_DATA_ROOT)
    data_root.mkdir(parents=True, exist_ok=True)

    name = name.lower().strip()

    if name == "mnist":
        return _load_mnist(data_root, download)
    elif name == "cifar10":
        return _load_cifar10(data_root, download)
    elif name == "synthetic":
        return _load_synthetic()
    else:
        raise ValueError(f"Unknown dataset: {name!r}. Choose from: mnist, cifar10, synthetic")


def _load_mnist(data_root: Path, download: bool) -> Tuple[Dataset, Dataset]:
    """Load MNIST with torchvision, fall back to synthetic on error."""
    try:
        import torchvision
        import torchvision.transforms as T

        transform = T.Compose([
            T.ToTensor(),
            T.Normalize((0.1307,), (0.3081,)),  # MNIST mean/std
        ])
        train_ds = torchvision.datasets.MNIST(
            root=str(data_root), train=True, download=download, transform=transform
        )
        test_ds = torchvision.datasets.MNIST(
            root=str(data_root), train=False, download=download, transform=transform
        )
        logger.info(f"MNIST loaded: {len(train_ds)} train, {len(test_ds)} test samples.")
        return train_ds, test_ds
    except Exception as e:
        logger.warning(f"Failed to load MNIST ({e}). Falling back to synthetic data.")
        return _load_synthetic()


def _load_cifar10(data_root: Path, download: bool) -> Tuple[Dataset, Dataset]:
    """Load CIFAR-10 with torchvision, fall back to synthetic on error."""
    try:
        import torchvision
        import torchvision.transforms as T

        # Standard CIFAR-10 normalisation (per-channel mean/std)
        transform_train = T.Compose([
            T.RandomHorizontalFlip(),
            T.RandomCrop(32, padding=4),
            T.ToTensor(),
            T.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        transform_test = T.Compose([
            T.ToTensor(),
            T.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        train_ds = torchvision.datasets.CIFAR10(
            root=str(data_root), train=True, download=download, transform=transform_train
        )
        test_ds = torchvision.datasets.CIFAR10(
            root=str(data_root), train=False, download=download, transform=transform_test
        )
        logger.info(f"CIFAR-10 loaded: {len(train_ds)} train, {len(test_ds)} test samples.")
        return train_ds, test_ds
    except Exception as e:
        logger.warning(f"Failed to load CIFAR-10 ({e}). Falling back to synthetic data.")
        return _load_synthetic()


def _load_synthetic() -> Tuple[Dataset, Dataset]:
    """Load synthetic fallback dataset."""
    from datasets.synthetic import make_synthetic_dataset
    train_ds, test_ds = make_synthetic_dataset()
    logger.info(f"Synthetic dataset loaded: {len(train_ds)} train, {len(test_ds)} test samples.")
    return train_ds, test_ds


def get_labels(dataset: Dataset) -> np.ndarray:
    """
    Extract all labels from a dataset as a numpy array.

    Works for torchvision datasets (which store .targets) and
    TensorDataset (which stores tensors[1]).

    Parameters
    ----------
    dataset : Dataset

    Returns
    -------
    np.ndarray of int labels, shape (N,)
    """
    if hasattr(dataset, "targets"):
        # torchvision MNIST, CIFAR-10
        targets = dataset.targets
        if isinstance(targets, torch.Tensor):
            return targets.numpy().astype(int)
        return np.array(targets, dtype=int)
    elif hasattr(dataset, "tensors"):
        # TensorDataset (synthetic)
        return dataset.tensors[1].numpy().astype(int)
    else:
        # Fallback: iterate (slow)
        logger.warning("Extracting labels by iteration — this may be slow for large datasets.")
        return np.array([int(dataset[i][1]) for i in range(len(dataset))], dtype=int)


def make_client_dataloader(
    dataset: Dataset,
    indices: np.ndarray,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    """
    Create a DataLoader for a single client's subset of the data.

    Parameters
    ----------
    dataset : Dataset
        Full training dataset.
    indices : np.ndarray
        Indices assigned to this client (from partition_dirichlet).
    batch_size : int
    shuffle : bool
    num_workers : int
        Keep at 0 for reproducibility on Windows (multiprocessing issues).

    Returns
    -------
    DataLoader
    """
    subset = Subset(dataset, indices.tolist())
    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def make_test_dataloader(
    dataset: Dataset,
    batch_size: int = 256,
    num_workers: int = 0,
) -> DataLoader:
    """
    Create a DataLoader for the full test set.

    Parameters
    ----------
    dataset : Dataset
    batch_size : int
    num_workers : int

    Returns
    -------
    DataLoader
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
