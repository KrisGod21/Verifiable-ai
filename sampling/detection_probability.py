"""
sampling/detection_probability.py
==================================
Infrastructure: Hypergeometric detection probability formula.

Purpose
-------
Computes the theoretical probability that at least one malicious client
is selected for ZK verification, given the sampling parameters.

This formula is used to:
  1. Evaluate the security guarantee of any PoS policy
  2. Compare uniform PoS vs risk-based PoS in terms of detection probability
  3. Report per-round P_detect estimates in the results CSV

Mathematical Formulation
------------------------
Model: N total clients, F malicious, k sampled uniformly at random.
We want P(at least one malicious client is selected).

This is a hypergeometric probability:
    P(none malicious selected) = C(N-F, k) / C(N, k)

    P_detect = 1 - C(N-F, k) / C(N, k)

where C(n, k) = n! / (k! (n-k)!) is the binomial coefficient.

For non-uniform (risk-based) PoS, P_detect is approximated as:
    P_detect ≈ 1 - Π_{i ∉ S, i is malicious} (1 - p_i)

where p_i = P(client i is selected) under the risk-based policy.
This is an upper-bound approximation for dependent sampling.

Based on: Standard combinatorics. Used in verifiable computation and
          secure aggregation literature.
"""

import math
from typing import List
import numpy as np
from scipy.special import comb


def hypergeometric_detection_prob(
    num_clients: int,
    num_malicious: int,
    num_sampled: int,
) -> float:
    """
    Compute the exact hypergeometric detection probability.

    P_detect = 1 - C(N - F, k) / C(N, k)

    Parameters
    ----------
    num_clients : int
        Total number of FL clients (N).
    num_malicious : int
        Number of malicious clients (F).
    num_sampled : int
        Number of clients sampled for verification (k).

    Returns
    -------
    float in [0, 1]
        Probability that at least one malicious client is selected.

    Notes
    -----
    - P_detect = 0 when F = 0 (no malicious clients)
    - P_detect = 1 when k >= N - F + 1 (impossible to avoid selecting one)
    - Uses scipy.special.comb with exact=False for large N
      (uses log-space computation to avoid overflow).
    """
    N = num_clients
    F = num_malicious
    k = num_sampled

    # Validate inputs
    if N <= 0 or k <= 0 or F <= 0:
        return 0.0
    if k >= N:
        return 1.0
    if F >= N:
        return 1.0
    if N - F < k:
        # Impossible to sample k without getting a malicious client
        return 1.0

    # Use log-space computation to avoid factorial overflow
    # log P(none selected) = log C(N-F, k) - log C(N, k)
    #                       = log_comb(N-F, k) - log_comb(N, k)
    try:
        log_prob_none = (
            _log_comb(N - F, k) - _log_comb(N, k)
        )
        prob_none = math.exp(log_prob_none)
    except (OverflowError, ValueError):
        prob_none = 0.0

    return float(np.clip(1.0 - prob_none, 0.0, 1.0))


def _log_comb(n: int, k: int) -> float:
    """
    Compute log(C(n, k)) using the log-gamma function for numerical stability.

    log C(n, k) = log(n!) - log(k!) - log((n-k)!)
                = lgamma(n+1) - lgamma(k+1) - lgamma(n-k+1)
    """
    if k < 0 or k > n:
        return -math.inf
    if k == 0 or k == n:
        return 0.0
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def risk_based_detection_prob_approx(
    sampling_probs: np.ndarray,
    malicious_indices: List[int],
) -> float:
    """
    Approximate detection probability for risk-based (non-uniform) PoS.

    For non-uniform sampling with marginal probabilities {p_i},
    the detection probability (P that at least one malicious client
    is sampled) is approximately:

        P_detect ≈ 1 - Π_{i ∈ malicious} (1 - p_i)

    This is exact when sampling events are independent. For sampling
    without replacement, this slightly overestimates P_detect.

    Parameters
    ----------
    sampling_probs : np.ndarray, shape (n_clients,)
        Marginal probability of each client being selected.
    malicious_indices : List[int]
        Indices (into sampling_probs) of malicious clients.

    Returns
    -------
    float in [0, 1]
    """
    if not malicious_indices:
        return 0.0

    prob_none_detected = 1.0
    for idx in malicious_indices:
        prob_none_detected *= (1.0 - float(sampling_probs[idx]))

    return float(np.clip(1.0 - prob_none_detected, 0.0, 1.0))
