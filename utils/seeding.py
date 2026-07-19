"""
utils/seeding.py
================
Infrastructure module: Reproducibility utility.

Purpose
-------
Ensures that every experiment is fully reproducible by seeding all
random number generators used in the pipeline:
  - Python's built-in random
  - NumPy
  - PyTorch (CPU and CUDA)

This is critical for a publishable benchmark: any reviewer should be
able to run the code with the same seed and get identical results.

Usage
-----
    from utils.seeding import seed_everything
    seed_everything(42)
"""

import random
import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """
    Set all random seeds to guarantee reproducibility.

    Parameters
    ----------
    seed : int
        The master seed for the experiment. Store in config and log it.

    Notes
    -----
    torch.backends.cudnn.deterministic = True can slow down training on
    GPU but is necessary for strict reproducibility on CUDA.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
