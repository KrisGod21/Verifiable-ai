"""
utils/metrics.py
================
Infrastructure module: Security and detection metrics.

Purpose
-------
Centralises all metric computation for the benchmark. The paper's primary
metrics are security-cost tradeoffs, NOT just accuracy. This module provides:
  - Detection metrics: TPR, FPR, precision, recall, F1, ROC-AUC
  - Round-level aggregation into a flat dict suitable for CSV/JSON output

Design
------
All functions are pure (stateless). They take numpy arrays and return
plain Python dicts or scalars. No side effects.

Paper Context
-------------
The key insight (and paper contribution) is that under non-IID data,
even well-designed detectors produce elevated FPR on HONEST clients,
because honest non-IID updates look anomalous. This module quantifies that.
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)


def compute_detection_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Compute full detection metrics from ground-truth labels and predictions.

    Parameters
    ----------
    y_true : np.ndarray, shape (n_clients,)
        Ground truth: 1 = malicious, 0 = honest.
    y_pred : np.ndarray, shape (n_clients,)
        Predicted labels: 1 = flagged, 0 = not flagged.
    scores : np.ndarray, shape (n_clients,), optional
        Continuous anomaly scores (higher = more suspicious).
        Required for ROC-AUC and ROC curve data.

    Returns
    -------
    dict with keys: tpr, fpr, tnr, fnr, precision, recall, f1, roc_auc
        All values are floats in [0, 1].

    Notes
    -----
    FPR (False Positive Rate) = FP / (FP + TN)
        = fraction of HONEST clients incorrectly flagged as malicious
        This is the critical metric under non-IID data (honest outliers).

    TPR (True Positive Rate) = TP / (TP + FN)
        = fraction of MALICIOUS clients correctly detected
        This is the security guarantee.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    # Confusion matrix components
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))

    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # Sensitivity / Recall
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0  # False alarm rate
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0  # Specificity
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0  # Miss rate

    # sklearn metrics handle edge cases (zero division) gracefully
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    roc_auc = 0.5  # default when only one class present
    if scores is not None and len(np.unique(y_true)) == 2:
        roc_auc = float(roc_auc_score(y_true, scores))

    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "tpr": tpr,
        "fpr": fpr,
        "tnr": tnr,
        "fnr": fnr,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
    }


def compute_roc_data(
    y_true: np.ndarray,
    scores: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute ROC curve data for plotting.

    Parameters
    ----------
    y_true : np.ndarray
        Ground truth labels (1 = malicious).
    scores : np.ndarray
        Continuous anomaly scores.

    Returns
    -------
    fpr_arr, tpr_arr, thresholds : np.ndarray
        Arrays suitable for plt.plot(fpr_arr, tpr_arr).
    """
    if len(np.unique(y_true)) < 2:
        # Edge case: only one class — return trivial ROC
        return np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([1.0, 0.0])
    fpr_arr, tpr_arr, thresholds = roc_curve(y_true, scores)
    return fpr_arr, tpr_arr, thresholds


def compute_round_metrics(
    round_num: int,
    global_accuracy: float,
    clean_accuracy: float,
    attack_success_rate: float,
    detection_metrics: Dict[str, float],
    sampling_rate: float,
    detection_prob_estimate: float,
    avg_anomaly_score: float,
    avg_proof_gen_time: float,
    avg_verify_time: float,
    total_round_latency: float,
    num_flagged: int,
    num_sampled_for_zkp: int,
    communication_cost_bytes: float,
) -> Dict[str, float]:
    """
    Aggregate all per-round metrics into a single flat dict for logging/CSV.

    This is the canonical record format. Every row in results/summary.csv
    corresponds to one call of this function.

    Parameters
    ----------
    round_num : int
        Current FL round.
    global_accuracy : float
        Accuracy of the global model on the test set.
    clean_accuracy : float
        Accuracy on clean (non-backdoor) test samples.
    attack_success_rate : float
        Fraction of backdoor/poisoned test samples classified as attacker's target.
    detection_metrics : dict
        Output of compute_detection_metrics().
    sampling_rate : float
        k / N — fraction of clients selected for ZK verification.
    detection_prob_estimate : float
        Hypergeometric P_detect estimate.
    avg_anomaly_score : float
        Mean hybrid risk score across all clients this round.
    avg_proof_gen_time : float
        Average simulated proof generation time (seconds).
    avg_verify_time : float
        Average simulated verification time (seconds).
    total_round_latency : float
        Total wall time for this round (seconds).
    num_flagged : int
        Number of clients flagged by the detector.
    num_sampled_for_zkp : int
        Number of clients sent to ZK verification this round.
    communication_cost_bytes : float
        Proxy for communication overhead (sum of update sizes in bytes).

    Returns
    -------
    dict : Flat metrics dict, ready for CSV/JSON serialisation.
    """
    record: Dict[str, float] = {
        "round": round_num,
        "global_accuracy": global_accuracy,
        "clean_accuracy": clean_accuracy,
        "attack_success_rate": attack_success_rate,
        "sampling_rate": sampling_rate,
        "detection_prob_estimate": detection_prob_estimate,
        "avg_anomaly_score": avg_anomaly_score,
        "avg_proof_gen_time_s": avg_proof_gen_time,
        "avg_verify_time_s": avg_verify_time,
        "total_round_latency_s": total_round_latency,
        "num_flagged": num_flagged,
        "num_sampled_for_zkp": num_sampled_for_zkp,
        "communication_cost_bytes": communication_cost_bytes,
        **{f"det_{k}": v for k, v in detection_metrics.items()},
    }
    return record


def aggregate_experiment_metrics(round_records: List[Dict]) -> Dict[str, float]:
    """
    Aggregate a list of per-round metric dicts into experiment-level summary.

    Computes mean of each numeric field across all rounds.

    Parameters
    ----------
    round_records : list of dict
        List of per-round metric dicts (output of compute_round_metrics).

    Returns
    -------
    dict with mean values for each metric.
    """
    if not round_records:
        return {}

    summary: Dict[str, float] = {}
    numeric_keys = [k for k, v in round_records[0].items() if isinstance(v, (int, float))]
    for key in numeric_keys:
        values = [r[key] for r in round_records if key in r]
        summary[f"mean_{key}"] = float(np.mean(values))
        summary[f"last_{key}"] = float(values[-1]) if values else 0.0

    return summary
