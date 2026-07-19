"""
detectors/trimmed_mean.py
==========================
Baseline: Coordinate-wise Trimmed Mean Aggregation.

Purpose
-------
Trimmed mean is a classical robust aggregation method. It is included as a
BASELINE COMPARISON ONLY — not part of our proposed pipeline.

Mathematical Formulation
------------------------
For each parameter dimension j ∈ {1, ..., d}:
    1. Collect the j-th coordinate values from all n clients: {g_{1,j}, ..., g_{n,j}}
    2. Sort the values
    3. Remove the top β and bottom β fractions (trim fraction β)
    4. Average the remaining values

    trimmed_mean_j = mean of {g_{i,j} : i not in top/bottom β fraction}

This is applied independently to every parameter dimension.

Limitation
----------
Trimmed mean makes no use of inter-parameter correlation or update direction.
It is effective against simple norm-based attacks but not against attacks that
carefully control the magnitude while poisoning in specific directions.

Also, β must be chosen conservatively (≤ f/n) to preserve model utility.

Role: Baseline
Based on: Yin et al. "Byzantine-Robust Distributed Learning: Towards
          Optimal Statistical Rates." ICML 2018.
"""

from typing import List, Optional, Dict
import numpy as np
import torch

from detectors.base import BaseDetector, DetectionResult
from utils.metrics import compute_detection_metrics


class TrimmedMeanDetector(BaseDetector):
    """
    Trimmed mean detector.

    Clients whose updates deviate most from the trimmed mean in L2 norm
    are flagged as anomalous.

    Parameters
    ----------
    trim_fraction : float
        Fraction of extreme values removed from each end.
        E.g., 0.1 removes the top 10% and bottom 10% per coordinate.
    threshold_k : float
        Threshold = trimmed_mean_score + k · std(scores).
    """

    def __init__(self, trim_fraction: float = 0.1, threshold_k: float = 2.0) -> None:
        self.trim_fraction = trim_fraction
        self.threshold_k = threshold_k

    def detect(
        self,
        updates_matrix: np.ndarray,
        client_ids: List[int],
        true_labels: Optional[List[int]] = None,
    ) -> DetectionResult:
        n = len(client_ids)
        if n < 2:
            return DetectionResult(client_ids=client_ids)

        # Compute trimmed mean aggregate
        aggregate = trimmed_mean_aggregate(updates_matrix, self.trim_fraction)

        # Score each client by L2 distance from trimmed mean
        scores = np.linalg.norm(updates_matrix - aggregate, axis=1)  # (n,)

        # Threshold: mean + k · std
        threshold = scores.mean() + self.threshold_k * scores.std()

        flagged_mask = scores > threshold
        flagged_ids = [client_ids[i] for i in range(n) if flagged_mask[i]]

        # Normalise scores
        normalised = (scores - scores.min()) / (scores.max() - scores.min() + 1e-10)

        tpr = fpr = precision = recall = f1 = roc_auc = 0.0
        if true_labels is not None:
            y_true = np.array(true_labels, dtype=int)
            y_pred = flagged_mask.astype(int)
            det_m = compute_detection_metrics(y_true, y_pred, scores=normalised)
            tpr = det_m["tpr"]
            fpr = det_m["fpr"]
            precision = det_m["precision"]
            recall = det_m["recall"]
            f1 = det_m["f1"]
            roc_auc = det_m["roc_auc"]

        return DetectionResult(
            client_ids=client_ids,
            spectral_scores=[0.0] * n,
            mahal_scores=[0.0] * n,
            cosine_scores=[0.0] * n,
            trust_scores=[1.0] * n,
            hybrid_scores=normalised.tolist(),
            threshold=float(threshold),
            flagged_ids=flagged_ids,
            tpr=tpr,
            fpr=fpr,
            precision=precision,
            recall=recall,
            f1=f1,
            roc_auc=roc_auc,
        )


def trimmed_mean_aggregate(
    updates_matrix: np.ndarray,
    trim_fraction: float = 0.1,
) -> np.ndarray:
    """
    Compute the coordinate-wise trimmed mean of client updates.

    Parameters
    ----------
    updates_matrix : np.ndarray, shape (n, d)
    trim_fraction : float
        Fraction to trim from each end (e.g., 0.1 removes 10% from top and bottom).

    Returns
    -------
    np.ndarray, shape (d,) — trimmed mean aggregate.
    """
    from scipy.stats import trim_mean
    n, d = updates_matrix.shape
    k = int(n * trim_fraction)
    if 2 * k >= n:
        # Too aggressive: no trimming possible
        return updates_matrix.mean(axis=0)
    # Sort along client axis, trim top and bottom k clients per dimension
    sorted_updates = np.sort(updates_matrix, axis=0)  # (n, d) — sorted per column
    trimmed = sorted_updates[k: n - k, :]              # (n - 2k, d)
    return trimmed.mean(axis=0)                         # (d,)
