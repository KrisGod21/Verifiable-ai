"""
detectors/krum.py
=================
Baseline: Krum and Multi-Krum Aggregation Rule.

Purpose
-------
Krum is a classical Byzantine-tolerant aggregation algorithm.
It is included as a BASELINE COMPARISON ONLY — it is NOT part of our
proposed pipeline.

Krum selects the single client update that is closest (in L2 distance)
to its f+1 nearest neighbours, where f is the estimated number of
malicious clients. Multi-Krum selects k such updates.

Mathematical formulation
------------------------
For n clients with updates {g_1, ..., g_n}, and at most f malicious:

    Score_Krum(i) = Σ_{j ∈ N(i)} ||g_i - g_j||²

where N(i) = n - f - 2 nearest neighbours of client i.

The update with the LOWEST Krum score is selected (most "surrounded" by peers).

Multi-Krum: Repeat the selection k times (removing selected updates).

Why it is a baseline
--------------------
Krum assumes the attacker fraction f is KNOWN a priori. This is
unrealistic in practice. Also, Krum discards (n - k) updates entirely,
which is wasteful when most clients are honest.

More importantly, Krum uses only pairwise L2 distances. It does not
incorporate covariance structure, direction information, or historical
trust. Our hybrid detector uses richer information.

Role: Baseline (not part of our pipeline)
Based on: Blanchard et al. "Machine Learning with Adversaries:
          Byzantine Tolerant Gradient Descent." NeurIPS 2017.
"""

from typing import List, Optional
import numpy as np

from detectors.base import BaseDetector, DetectionResult
from utils.metrics import compute_detection_metrics


class KrumDetector(BaseDetector):
    """
    Multi-Krum detector.

    Uses Krum scores to identify outlier updates. The top-k updates
    (lowest Krum scores) are considered honest; the rest are flagged.

    Parameters
    ----------
    num_malicious : int
        Estimated number of malicious clients f.
    k_select : int or None
        Number of updates to select as honest (Multi-Krum k).
        If None, selects n - num_malicious updates.
    """

    def __init__(self, num_malicious: int = 1, k_select: Optional[int] = None) -> None:
        self.num_malicious = num_malicious
        self.k_select = k_select

    def detect(
        self,
        updates_matrix: np.ndarray,
        client_ids: List[int],
        true_labels: Optional[List[int]] = None,
    ) -> DetectionResult:
        n = len(client_ids)
        if n < 3:
            return DetectionResult(client_ids=client_ids)

        f = min(self.num_malicious, n - 2)
        k = self.k_select if self.k_select is not None else max(1, n - f)
        k = min(k, n)

        # Compute Krum scores: for each client i, sum of squared L2 distances
        # to its (n - f - 2) nearest neighbours
        n_neighbours = max(1, n - f - 2)
        krum_scores = np.zeros(n)

        for i in range(n):
            dists = np.array([
                np.sum((updates_matrix[i] - updates_matrix[j]) ** 2)
                for j in range(n) if j != i
            ])
            dists_sorted = np.sort(dists)
            # Sum of n_neighbours smallest distances
            krum_scores[i] = dists_sorted[:n_neighbours].sum()

        # Lower score = more honest (closer to cluster)
        # Select the k clients with the LOWEST Krum scores as "trusted"
        trusted_indices = np.argsort(krum_scores)[:k]
        flagged_indices = [i for i in range(n) if i not in set(trusted_indices)]
        flagged_ids = [client_ids[i] for i in flagged_indices]

        # Normalise scores for DetectionResult (invert: high = anomalous)
        normalised = krum_scores / (krum_scores.max() + 1e-10)

        tpr = fpr = precision = recall = f1 = roc_auc = 0.0
        if true_labels is not None:
            y_true = np.array(true_labels, dtype=int)
            y_pred = np.array([1 if i in set(flagged_indices) else 0 for i in range(n)])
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
            threshold=0.5,
            flagged_ids=flagged_ids,
            tpr=tpr,
            fpr=fpr,
            precision=precision,
            recall=recall,
            f1=f1,
            roc_auc=roc_auc,
        )


def krum_aggregate(
    updates_matrix: np.ndarray,
    updates: List,
    num_malicious: int,
) -> dict:
    """
    Krum aggregation: returns the single update with the lowest Krum score.

    This is the aggregation form of Krum (not just detection).
    Used for comparison experiments.

    Parameters
    ----------
    updates_matrix : np.ndarray, shape (n, d)
    updates : list of state dicts
    num_malicious : int

    Returns
    -------
    Selected update (state dict)
    """
    n = len(updates)
    if n == 0:
        return {}

    f = min(num_malicious, n - 2)
    n_neighbours = max(1, n - f - 2)
    krum_scores = np.zeros(n)

    for i in range(n):
        dists = np.array([
            np.sum((updates_matrix[i] - updates_matrix[j]) ** 2)
            for j in range(n) if j != i
        ])
        krum_scores[i] = np.sort(dists)[:n_neighbours].sum()

    best_idx = int(np.argmin(krum_scores))
    return updates[best_idx]
