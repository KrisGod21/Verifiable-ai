"""
datasets/partition.py
=====================
Infrastructure module: Non-IID data partitioning via Dirichlet distribution.

Purpose
-------
Non-IID data is the fundamental challenge of federated learning. This module
implements the standard Dirichlet-based partitioning used in the FL literature
to simulate realistic heterogeneous client data.

Mathematical Formulation
------------------------
For N clients and C classes, we want to assign data indices to clients such
that client i's class distribution is heterogeneous.

Dirichlet partitioning (Hsieh et al. 2020; Yurochkin et al. 2019):

    For each class c ∈ {0, ..., C-1}:
        Draw proportion vector p_c ~ Dir(α · 1_N)     [α is the concentration]
        Assign floor(p_{c,i} · |class_c|) indices to client i

    where:
        α = 0.1  → strongly heterogeneous (clients mostly see 1-2 classes)
        α = 0.5  → moderately heterogeneous (main benchmark)
        α = 1.0  → mildly heterogeneous
        α → ∞   → IID

Research Role
------------
The paper's core finding: under α = 0.1, HONEST client updates look anomalous
because they have extreme class imbalance. This causes elevated FPR in any
SVD/spectral detector. Measuring this FPR under different α is a key result.

Based on
--------
- Hsieh et al. "Quagmire: Non-IID Data Makes Federated Learning Harder." 2020.
- Yurochkin et al. "Bayesian Nonparametric Federated Learning." ICML 2019.
- Lin et al. "Ensemble Distillation for Robust Model Fusion." NeurIPS 2020.
"""

from typing import List, Tuple, Optional
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


def partition_dirichlet(
    labels: np.ndarray,
    num_clients: int,
    alpha: float,
    seed: int = 42,
    min_samples_per_client: int = 1,
) -> List[np.ndarray]:
    """
    Partition dataset indices across clients using Dirichlet distribution.

    For each class c, sample a probability vector from Dir(α) and assign
    indices from that class proportionally to each client.

    Parameters
    ----------
    labels : np.ndarray, shape (N,)
        Integer class labels for the entire dataset.
    num_clients : int
        Number of FL clients to partition data across.
    alpha : float
        Dirichlet concentration parameter.
        Small alpha → more heterogeneous; Large alpha → more uniform.
    seed : int
        Random seed for reproducibility.
    min_samples_per_client : int
        Minimum samples guaranteed per client (avoids empty clients).

    Returns
    -------
    client_indices : List[np.ndarray]
        List of length num_clients. client_indices[i] contains the
        dataset indices assigned to client i.

    Notes
    -----
    The minimum samples guarantee is achieved by first distributing
    one sample per client before Dirichlet partitioning.
    """
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    num_classes = int(labels.max()) + 1
    n_total = len(labels)

    # Group indices by class
    class_indices: List[np.ndarray] = [
        np.where(labels == c)[0] for c in range(num_classes)
    ]
    # Shuffle each class's indices
    for c in range(num_classes):
        rng.shuffle(class_indices[c])

    client_indices: List[List[int]] = [[] for _ in range(num_clients)]

    for c in range(num_classes):
        idx_c = class_indices[c]
        if len(idx_c) == 0:
            continue

        # Sample proportions from Dir(alpha * 1_N)
        proportions = rng.dirichlet(alpha=np.full(num_clients, alpha))

        # Convert proportions to integer counts (floor, redistribute remainder)
        counts = np.floor(proportions * len(idx_c)).astype(int)
        remainder = len(idx_c) - counts.sum()
        # Assign remaining samples to clients with highest fractional part
        frac_parts = proportions * len(idx_c) - counts
        top_clients = np.argsort(-frac_parts)[:remainder]
        counts[top_clients] += 1

        # Distribute indices
        ptr = 0
        for i, count in enumerate(counts):
            client_indices[i].extend(idx_c[ptr: ptr + count].tolist())
            ptr += count

    # Convert to numpy arrays and apply minimum samples guarantee
    result = []
    for i in range(num_clients):
        arr = np.array(client_indices[i], dtype=np.int64)
        if len(arr) < min_samples_per_client:
            # Fallback: sample globally to ensure minimum
            extra = rng.choice(n_total, size=min_samples_per_client - len(arr), replace=False)
            arr = np.concatenate([arr, extra])
        result.append(arr)

    return result


def partition_iid(
    labels: np.ndarray,
    num_clients: int,
    seed: int = 42,
) -> List[np.ndarray]:
    """
    IID partition: shuffle all indices and split evenly.

    Used as a baseline to compare against Dirichlet partitioning.
    Under IID, the FPR of any detector on honest clients should be low.

    Parameters
    ----------
    labels : np.ndarray
        Class labels (used only for length, not content).
    num_clients : int
        Number of clients.
    seed : int
        Random seed.

    Returns
    -------
    List[np.ndarray] of approximately equal-sized index arrays.
    """
    rng = np.random.default_rng(seed)
    n_total = len(labels)
    indices = np.arange(n_total)
    rng.shuffle(indices)
    return [arr for arr in np.array_split(indices, num_clients)]


def compute_client_class_counts(
    client_indices: List[np.ndarray],
    labels: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """
    Compute a (num_clients × num_classes) matrix of sample counts.

    Parameters
    ----------
    client_indices : List[np.ndarray]
        Partition from partition_dirichlet or partition_iid.
    labels : np.ndarray
        Full dataset labels.
    num_classes : int
        Total number of classes.

    Returns
    -------
    np.ndarray, shape (num_clients, num_classes)
        counts[i, c] = number of class-c samples assigned to client i.
    """
    n_clients = len(client_indices)
    counts = np.zeros((n_clients, num_classes), dtype=int)
    for i, idxs in enumerate(client_indices):
        for c in range(num_classes):
            counts[i, c] = int(np.sum(labels[idxs] == c))
    return counts


def visualize_partition(
    client_indices: List[np.ndarray],
    labels: np.ndarray,
    num_classes: int,
    save_path: Path,
    alpha: Optional[float] = None,
) -> np.ndarray:
    """
    Generate and save a heatmap of the client class distribution.

    Also returns the (num_clients × num_classes) count matrix for further analysis.

    Parameters
    ----------
    client_indices : List[np.ndarray]
    labels : np.ndarray
    num_classes : int
    save_path : Path
        Output PNG path.
    alpha : float, optional
        If provided, included in the plot title.

    Returns
    -------
    np.ndarray : class count matrix.
    """
    from utils.plotting import plot_noniid_heatmap

    counts = compute_client_class_counts(client_indices, labels, num_classes)
    title = "Non-IID Client Data Distribution"
    if alpha is not None:
        title += f" (Dirichlet α = {alpha})"
    plot_noniid_heatmap(counts, save_path=save_path, title=title)
    return counts
