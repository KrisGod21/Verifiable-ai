"""
detectors/base.py
=================
Infrastructure module: DetectionResult dataclass and BaseDetector ABC.

Purpose
-------
Defines the standard output format for all detectors. Using a dataclass
ensures every detector produces the same set of fields, making ablation
studies and comparisons straightforward.

The DetectionResult structure directly supports the paper's per-round
metric logging: all required fields are present as named attributes.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np


@dataclass
class DetectionResult:
    """
    Standard output of every detector. Produced each FL round.

    Fields
    ------
    client_ids : List[int]
        IDs of all clients evaluated.
    spectral_scores : List[float]
        Spectral (reconstruction error) anomaly score per client.
    mahal_scores : List[float]
        Mahalanobis distance score per client.
    cosine_scores : List[float]
        Cosine deviation from honest mean per client.
    trust_scores : List[float]
        Historical trust score per client (1 = high trust, 0 = low trust).
    hybrid_scores : List[float]
        Final hybrid risk score per client (weighted combination of above).
    threshold : float
        Decision threshold (hybrid_score > threshold → flagged).
    flagged_ids : List[int]
        Client IDs flagged as potentially malicious.
    tpr : float
        True Positive Rate (fraction of malicious clients correctly flagged).
    fpr : float
        False Positive Rate (fraction of honest clients incorrectly flagged).
        This is the critical metric for the non-IID paper claim.
    precision : float
    recall : float
    f1 : float
    roc_auc : float
    """
    client_ids: List[int] = field(default_factory=list)
    spectral_scores: List[float] = field(default_factory=list)
    mahal_scores: List[float] = field(default_factory=list)
    cosine_scores: List[float] = field(default_factory=list)
    trust_scores: List[float] = field(default_factory=list)
    hybrid_scores: List[float] = field(default_factory=list)
    threshold: float = 0.0
    flagged_ids: List[int] = field(default_factory=list)
    # Detection quality metrics (set by detector after comparing to ground truth)
    tpr: float = 0.0
    fpr: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    roc_auc: float = 0.5


class BaseDetector(ABC):
    """
    Abstract base class for all anomaly detectors.

    Every detector must implement detect() which takes a matrix of
    client updates and returns a DetectionResult.
    """

    @abstractmethod
    def detect(
        self,
        updates_matrix: np.ndarray,
        client_ids: List[int],
        true_labels: Optional[List[int]] = None,
    ) -> DetectionResult:
        """
        Analyse client updates and identify potential poisoning.

        Parameters
        ----------
        updates_matrix : np.ndarray, shape (n_clients, d)
            Flattened client update vectors (Δw_i).
        client_ids : List[int]
            Client identifiers (aligned with rows of updates_matrix).
        true_labels : List[int], optional
            Ground truth: 1 = malicious, 0 = honest.
            If provided, computes TPR/FPR/F1. If not, these are 0.

        Returns
        -------
        DetectionResult
        """
        ...

    @property
    def name(self) -> str:
        return type(self).__name__
