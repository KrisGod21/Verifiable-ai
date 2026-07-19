"""models/__init__.py

Model factory for easy switching between MNIST and CIFAR-10 architectures.
"""
from typing import Dict, Any
import torch.nn as nn


def get_model(dataset_name: str, **kwargs: Any) -> nn.Module:
    """
    Return the appropriate model for the given dataset.

    Parameters
    ----------
    dataset_name : str
        "mnist", "cifar10", or "synthetic"
    **kwargs
        Passed to the model constructor (e.g., num_classes, dropout).

    Returns
    -------
    nn.Module
    """
    name = dataset_name.lower().strip()
    if name in ("mnist", "synthetic"):
        from models.cnn_mnist import get_mnist_model
        return get_mnist_model(**kwargs)
    elif name == "cifar10":
        from models.cnn_cifar import get_cifar_model
        return get_cifar_model(**kwargs)
    else:
        raise ValueError(f"No model defined for dataset: {name!r}")
