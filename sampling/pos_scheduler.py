"""
sampling/pos_scheduler.py
==========================
OUR CONTRIBUTION (Core Novelty): Adaptive Risk-Based Proof-of-Sampling.

Purpose
-------
This is the second and most novel component of our proposed defense pipeline.

The scheduler answers the key research question:
    "When should expensive ZK verification be performed?"

Naive answer: verify every client every round (Full ZKP) → too expensive.
Our answer:   verify clients with probability proportional to their RISK SCORE
              (Adaptive Risk-Based PoS) → same detection guarantee, lower cost.

Two policies are implemented:

1. Uniform PoS (BASELINE):
   Select k clients uniformly at random.
   P(i is selected) = k / N for all i.

2. Adaptive Risk-Based PoS (OUR METHOD):
   Sample k clients WITHOUT replacement, with probability proportional to
   their risk score via softmax weighting:

       P(i) = exp(risk_i / temperature) / Σⱼ exp(risk_j / temperature)

   where risk_i = hybrid anomaly score from HybridDetector.

   Clients with high risk (potentially malicious) are sampled more frequently.
   Clients with low risk (likely honest) are rarely selected.

   This reduces the number of ZK verifications needed to achieve the same
   detection probability as uniform PoS, at the cost of slightly higher
   overhead per round for computing risk scores.

Why softmax (and not just proportional sampling)?
-------------------------------------------------
1. Softmax is differentiable → connects to future work on learned policies
2. Temperature τ controls sharpness:
   - τ → 0: deterministic (always pick highest-risk clients)
   - τ → ∞: degrades to uniform PoS (baseline)
3. Softmax ensures all clients have non-zero selection probability
   (avoids degenerate cases where some clients are NEVER verified)

Mathematical security guarantee
--------------------------------
The adaptive policy provides a higher detection probability than uniform PoS
for the same k, when risk scores correlate with true maliciousness.

This is the central empirical claim of the paper:
    P_detect(Adaptive PoS, k) ≥ P_detect(Uniform PoS, k)

We validate this via the hypergeometric formula and empirical detection rates.

Round cost model
----------------
T_round = k · T_verify + N · T_light

where:
    T_verify = time for ZK proof generation and verification (expensive)
    T_light  = time for hybrid risk score computation (cheap)
    k        = number of clients selected for ZK verification

Full ZKP every round: k = N → T_round = N · T_verify
Risk-based PoS:       k << N → T_round ≈ k · T_verify + N · T_light

Cost reduction = (N - k) · T_verify - N · T_light
               ≈ (N - k) · T_verify  [when T_light << T_verify]

Role: OUR CONTRIBUTION (core novelty of the paper)
"""

from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np

from sampling.detection_probability import (
    hypergeometric_detection_prob,
    risk_based_detection_prob_approx,
)


@dataclass
class SamplingResult:
    """
    Output of a PoS scheduler for one FL round.

    Fields
    ------
    selected_ids : List[int]
        Client IDs selected for ZK verification.
    sampling_probs : List[float]
        Selection probability for each client (aligned with input client_ids).
    detection_prob_estimate : float
        Estimated P(at least one malicious client is selected).
    expected_zkp_cost : float
        Expected verification cost (k × T_verify + N × T_light).
    actual_zkp_cost : float
        Actual cost (same as expected when using stub).
    """
    selected_ids: List[int] = field(default_factory=list)
    sampling_probs: List[float] = field(default_factory=list)
    detection_prob_estimate: float = 0.0
    expected_zkp_cost: float = 0.0
    actual_zkp_cost: float = 0.0


class UniformPoS:
    """
    Uniform Proof-of-Sampling: Select k clients uniformly at random.

    This is the BASELINE. No risk information is used.
    Detection probability follows the hypergeometric distribution.

    Parameters
    ----------
    k : int
        Number of clients to select per round.
    seed : int
        Random seed for reproducibility.
    t_verify : float
        Simulated ZK verification time (seconds). Default 1.0.
    t_light : float
        Simulated cheap detector time (seconds). Default 0.01.
    """

    def __init__(
        self,
        k: int,
        seed: int = 42,
        t_verify: float = 1.0,
        t_light: float = 0.01,
    ) -> None:
        self.k = k
        self.t_verify = t_verify
        self.t_light = t_light
        self._rng = np.random.default_rng(seed)

    def sample(
        self,
        client_ids: List[int],
        risk_scores: Optional[List[float]] = None,  # Ignored in uniform PoS
        num_malicious_estimate: int = 0,
    ) -> SamplingResult:
        """
        Select k clients uniformly at random.

        Parameters
        ----------
        client_ids : List[int]
        risk_scores : ignored (uniform PoS does not use risk)
        num_malicious_estimate : int
            Used only for P_detect computation.

        Returns
        -------
        SamplingResult
        """
        N = len(client_ids)
        k = min(self.k, N)

        # Uniform random selection (without replacement)
        selected_indices = self._rng.choice(N, size=k, replace=False)
        selected_ids = [client_ids[i] for i in selected_indices]

        # Uniform marginal probability
        p = k / N if N > 0 else 0.0
        sampling_probs = [p] * N

        # Hypergeometric detection probability
        p_detect = hypergeometric_detection_prob(
            num_clients=N,
            num_malicious=num_malicious_estimate,
            num_sampled=k,
        )

        # Round cost
        cost = k * self.t_verify + N * self.t_light

        return SamplingResult(
            selected_ids=selected_ids,
            sampling_probs=sampling_probs,
            detection_prob_estimate=p_detect,
            expected_zkp_cost=cost,
            actual_zkp_cost=cost,
        )


class AdaptiveRiskBasedPoS:
    """
    Adaptive Risk-Based Proof-of-Sampling: Sample k clients with probability
    proportional to their hybrid risk score (softmax weighting).

    THIS IS THE CORE NOVELTY OF THE PAPER.

    Parameters
    ----------
    k : int
        Number of clients to select per round.
    temperature : float
        Softmax temperature τ. Controls sharpness of sampling distribution.
        τ → 0: deterministic (highest risk always selected)
        τ → ∞: approaches uniform PoS
        Default: 1.0 (standard softmax)
    seed : int
    t_verify : float
        Simulated ZK verification time (seconds).
    t_light : float
        Simulated cheap detector time (seconds).
    min_prob : float
        Minimum selection probability for any client (ensures no client
        is permanently excluded). Default: 1e-3.
    """

    def __init__(
        self,
        k: int,
        temperature: float = 1.0,
        seed: int = 42,
        t_verify: float = 1.0,
        t_light: float = 0.01,
        min_prob: float = 1e-3,
    ) -> None:
        self.k = k
        self.temperature = temperature
        self.t_verify = t_verify
        self.t_light = t_light
        self.min_prob = min_prob
        self._rng = np.random.default_rng(seed)

    def sample(
        self,
        client_ids: List[int],
        risk_scores: Optional[List[float]] = None,
        num_malicious_estimate: int = 0,
    ) -> SamplingResult:
        """
        Sample k clients with probability proportional to risk score.

        Parameters
        ----------
        client_ids : List[int]
        risk_scores : List[float]
            Hybrid anomaly scores from HybridDetector. Higher = more suspicious.
            If None, falls back to uniform PoS.
        num_malicious_estimate : int

        Returns
        -------
        SamplingResult
        """
        N = len(client_ids)
        k = min(self.k, N)

        if risk_scores is None or len(risk_scores) != N:
            # Fallback to uniform if risk scores unavailable
            risk_array = np.ones(N)
        else:
            risk_array = np.array(risk_scores, dtype=np.float64)

        # ── Softmax sampling probabilities ────────────────────────────────────
        # P(i) = exp(risk_i / τ) / Σⱼ exp(risk_j / τ)
        #
        # Numerically stable softmax: subtract max before exp
        τ = max(self.temperature, 1e-10)
        shifted = risk_array / τ
        shifted -= shifted.max()  # Numerical stability
        exp_scores = np.exp(shifted)
        probs = exp_scores / (exp_scores.sum() + 1e-10)

        # Apply minimum probability floor
        probs = np.maximum(probs, self.min_prob)
        probs /= probs.sum()  # Re-normalise after flooring

        # Sample k clients without replacement using softmax probabilities
        # np.random.choice handles without-replacement via partial reservoir
        selected_indices = self._rng.choice(
            N, size=k, replace=False, p=probs
        )
        selected_ids = [client_ids[i] for i in selected_indices]

        # ── Detection probability estimate ────────────────────────────────────
        if num_malicious_estimate > 0:
            # Find which indices correspond to malicious clients
            # (In real deployment, we don't know this — but for simulation we do)
            # Approximate: use the top num_malicious_estimate indices by risk score
            malicious_indices_approx = np.argsort(risk_array)[-num_malicious_estimate:]
            p_detect = risk_based_detection_prob_approx(probs, malicious_indices_approx.tolist())
        else:
            p_detect = 0.0

        # ── Round cost ─────────────────────────────────────────────────────────
        cost = k * self.t_verify + N * self.t_light

        return SamplingResult(
            selected_ids=selected_ids,
            sampling_probs=probs.tolist(),
            detection_prob_estimate=p_detect,
            expected_zkp_cost=cost,
            actual_zkp_cost=cost,
        )


class FullZKPPolicy:
    """
    Full ZKP every round: verify ALL clients every round.

    This is the MOST EXPENSIVE baseline — used to quantify the cost
    reduction achieved by PoS.

    Cost per round: T_round = N · T_verify

    Parameters
    ----------
    t_verify : float
        Simulated ZK verification time per client.
    """

    def __init__(self, t_verify: float = 1.0) -> None:
        self.t_verify = t_verify

    def sample(
        self,
        client_ids: List[int],
        risk_scores: Optional[List[float]] = None,
        num_malicious_estimate: int = 0,
    ) -> SamplingResult:
        N = len(client_ids)
        p_detect = 1.0 if num_malicious_estimate > 0 else 0.0

        return SamplingResult(
            selected_ids=client_ids,
            sampling_probs=[1.0] * N,
            detection_prob_estimate=p_detect,
            expected_zkp_cost=N * self.t_verify,
            actual_zkp_cost=N * self.t_verify,
        )
