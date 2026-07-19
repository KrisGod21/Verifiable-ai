"""
detectors/hybrid.py
===================
OUR CONTRIBUTION (Core): Hybrid Risk Detector.

Purpose
-------
This is the first component of our proposed defense pipeline. It combines
four anomaly signals into a single hybrid risk score per client:

    RiskScore_i = a · SpectralScore_i
                + b · MahalanobisScore_i
                + c · CosineDeviation_i
                + d · (1 - TrustScore_i)

Each score is independently normalised to [0, 1] before combining.
The coefficients (a, b, c, d) are configurable, enabling ablation studies
to quantify the marginal contribution of each component.

Why this design?
----------------
No single anomaly signal is sufficient under non-IID FL:
  - Spectral alone: high FPR under low-α Dirichlet data
  - Mahalanobis alone: requires many clients to estimate covariance
  - Cosine alone: the adaptive stealth attack explicitly evades this
  - Trust alone: requires multiple rounds to converge

The combination is more robust because:
  - It is harder for an attacker to simultaneously match all four signals
  - Different signals complement each other in different regimes
  - The coefficients can be tuned for specific threat models

Thresholding
------------
Two thresholding strategies:
  1. MAD (Median Absolute Deviation): threshold = median + k · MAD
     Literature: Rousseeuw & Croux 1993. Robust to outliers (attackers).
  2. Percentile: threshold = p-th percentile of scores.
     Simpler but assumes known fraction of attackers.
  3. Auto: uses MAD by default.

All three strategies are configurable.

Role: OUR CONTRIBUTION (core component of proposed pipeline)
Based on:
  - Blanchard et al. 2017 (spectral signal)
  - Chen et al. "Detecting Backdoor Attacks on Deep Neural Networks."
    AAAI 2019 (motivation for hybrid scoring)
  - Our original contribution: the specific combination formula and
    the incorporation of trust scores from historical rounds.
"""

from typing import Dict, List, Optional
import numpy as np

from detectors.base import BaseDetector, DetectionResult
from detectors.spectral import (
    compute_spectral_scores,
    compute_mahalanobis_scores,
    compute_cosine_deviation_scores,
    normalise_scores,
)
from utils.metrics import compute_detection_metrics


class HybridDetector(BaseDetector):
    """
    Hybrid risk detector combining spectral, Mahalanobis, cosine, and trust signals.

    Parameters
    ----------
    coeff_spectral : float
        Coefficient 'a' for spectral score. Default 0.3.
    coeff_mahal : float
        Coefficient 'b' for Mahalanobis score. Default 0.3.
    coeff_cosine : float
        Coefficient 'c' for cosine deviation score. Default 0.2.
    coeff_trust : float
        Coefficient 'd' for (1 - trust) component. Default 0.2.
    n_components : int
        Number of SVD components for spectral and Mahalanobis computation.
    threshold_strategy : str
        "mad" (Median Absolute Deviation) | "percentile" | "fixed"
    threshold_k : float
        For "mad": threshold = median + k · MAD. Default 2.5.
    threshold_percentile : float
        For "percentile": top-p% flagged. Default 90.0 (top 10% flagged).
    threshold_fixed : float
        For "fixed": use this value directly.
    trust_tracker : TrustScoreTracker or None
        Optional external trust score tracker (from sampling/trust_scores.py).
    """

    def __init__(
        self,
        coeff_spectral: float = 0.30,
        coeff_mahal: float = 0.30,
        coeff_cosine: float = 0.20,
        coeff_trust: float = 0.20,
        n_components: int = 5,
        threshold_strategy: str = "mad",
        threshold_k: float = 2.5,
        threshold_percentile: float = 90.0,
        threshold_fixed: float = 0.5,
        trust_tracker=None,
    ) -> None:
        # Validate coefficients sum to ~1 (warn but don't error)
        coeff_sum = coeff_spectral + coeff_mahal + coeff_cosine + coeff_trust
        if abs(coeff_sum - 1.0) > 0.01:
            import warnings
            warnings.warn(
                f"HybridDetector coefficients sum to {coeff_sum:.3f} (expected ~1.0). "
                "Scores will still be normalised but interpretation may differ.",
                UserWarning,
                stacklevel=2,
            )

        self.coeff_spectral = coeff_spectral
        self.coeff_mahal = coeff_mahal
        self.coeff_cosine = coeff_cosine
        self.coeff_trust = coeff_trust
        self.n_components = n_components
        self.threshold_strategy = threshold_strategy
        self.threshold_k = threshold_k
        self.threshold_percentile = threshold_percentile
        self.threshold_fixed = threshold_fixed
        self.trust_tracker = trust_tracker

    def detect(
        self,
        updates_matrix: np.ndarray,
        client_ids: List[int],
        true_labels: Optional[List[int]] = None,
    ) -> DetectionResult:
        """
        Run full hybrid detection on this round's client updates.

        Parameters
        ----------
        updates_matrix : np.ndarray, shape (n_clients, d)
        client_ids : List[int]
        true_labels : List[int], optional
            1 = malicious, 0 = honest. If given, computes TPR/FPR/F1.

        Returns
        -------
        DetectionResult (all fields populated)
        """
        n = len(client_ids)
        if n == 0:
            return DetectionResult()
        if updates_matrix.shape[0] != n:
            raise ValueError(
                f"updates_matrix has {updates_matrix.shape[0]} rows but "
                f"{n} client_ids provided."
            )

        # ── 1. Compute individual anomaly scores ─────────────────────────────
        spectral_raw = compute_spectral_scores(updates_matrix, self.n_components)
        mahal_raw = compute_mahalanobis_scores(updates_matrix, self.n_components)
        cosine_raw = compute_cosine_deviation_scores(updates_matrix)

        # Normalise each score to [0, 1] independently
        spectral_norm = normalise_scores(spectral_raw)
        mahal_norm = normalise_scores(mahal_raw)
        cosine_norm = normalise_scores(cosine_raw)

        # ── 2. Trust score component ─────────────────────────────────────────
        trust_scores = np.ones(n)  # Default: full trust (1.0)
        if self.trust_tracker is not None:
            trust_scores = np.array([
                self.trust_tracker.get_trust(cid) for cid in client_ids
            ])
        # (1 - trust): low trust → high anomaly signal
        inv_trust_norm = normalise_scores(1.0 - trust_scores)

        # ── 3. Hybrid risk score ──────────────────────────────────────────────
        # RiskScore_i = a · spectral_i + b · mahal_i + c · cosine_i + d · (1-trust_i)
        hybrid_scores = (
            self.coeff_spectral * spectral_norm
            + self.coeff_mahal   * mahal_norm
            + self.coeff_cosine  * cosine_norm
            + self.coeff_trust   * inv_trust_norm
        )

        # ── 4. Determine threshold ────────────────────────────────────────────
        threshold = self._compute_threshold(hybrid_scores)

        # ── 5. Flag clients above threshold ──────────────────────────────────
        flagged_mask = hybrid_scores > threshold
        flagged_ids = [client_ids[i] for i in range(n) if flagged_mask[i]]

        # ── 6. Update trust scores ────────────────────────────────────────────
        if self.trust_tracker is not None:
            for i, cid in enumerate(client_ids):
                self.trust_tracker.update(
                    cid,
                    flagged=flagged_mask[i],
                    anomaly_score=float(hybrid_scores[i]),
                )

        # ── 7. Compute detection quality metrics (if ground truth available) ──
        tpr = fpr = precision = recall = f1 = roc_auc = 0.0
        if true_labels is not None:
            y_true = np.array(true_labels, dtype=int)
            y_pred = flagged_mask.astype(int)
            det_m = compute_detection_metrics(y_true, y_pred, scores=hybrid_scores)
            tpr = det_m["tpr"]
            fpr = det_m["fpr"]
            precision = det_m["precision"]
            recall = det_m["recall"]
            f1 = det_m["f1"]
            roc_auc = det_m["roc_auc"]

        return DetectionResult(
            client_ids=client_ids,
            spectral_scores=spectral_norm.tolist(),
            mahal_scores=mahal_norm.tolist(),
            cosine_scores=cosine_norm.tolist(),
            trust_scores=trust_scores.tolist(),
            hybrid_scores=hybrid_scores.tolist(),
            threshold=float(threshold),
            flagged_ids=flagged_ids,
            tpr=tpr,
            fpr=fpr,
            precision=precision,
            recall=recall,
            f1=f1,
            roc_auc=roc_auc,
        )

    def _compute_threshold(self, scores: np.ndarray) -> float:
        """
        Compute the decision threshold from the hybrid score distribution.

        Three strategies:
        1. MAD (default): threshold = median(scores) + k · MAD(scores)
           Robust statistical threshold. From Rousseeuw & Croux 1993.
           MAD = median(|x_i - median(x)|)

        2. Percentile: flag the top (100 - threshold_percentile)% of clients.
           E.g., threshold_percentile=90 → flag top 10% by score.

        3. Fixed: use a pre-specified constant threshold.
        """
        if self.threshold_strategy == "mad":
            median = np.median(scores)
            mad = np.median(np.abs(scores - median))
            # Standard scale factor 1.4826 makes MAD consistent with std for Gaussian
            threshold = median + self.threshold_k * 1.4826 * mad
        elif self.threshold_strategy == "percentile":
            threshold = np.percentile(scores, self.threshold_percentile)
        elif self.threshold_strategy == "fixed":
            threshold = self.threshold_fixed
        else:
            raise ValueError(f"Unknown threshold strategy: {self.threshold_strategy!r}")
        return float(threshold)
