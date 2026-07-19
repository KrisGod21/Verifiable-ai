"""
attacks/adaptive_stealth.py
============================
Strong Adversary: Adaptive Stealth Attack.

Purpose
-------
The strongest attack in our benchmark. Designed to EVADE our hybrid detector
by simultaneously:
  1. Matching cosine similarity to the honest mean direction
  2. Keeping the update norm within the honest norm distribution
  3. Introducing a small backdoor signal in the component orthogonal to μ_h

This attack is critical for evaluating the limits of our detector.
A good paper result shows that our adaptive PoS + detector still catches
a fraction of these even under non-IID data.

Mathematical formulation
------------------------
Given:
    Δw_m   = raw malicious update (from local backdoor training)
    μ_h    = mean of honest updates
    σ_h    = standard deviation of honest update norms
    τ_cos  = cosine similarity target (configurable, e.g., 0.9)

Step 1: Decompose Δw_m into components parallel and perpendicular to μ_h:
    μ_hat = μ_h / ||μ_h||                  (unit vector)
    Δw_parallel = (Δw_m · μ_hat) · μ_hat   (component along honest direction)
    Δw_perp = Δw_m - Δw_parallel            (backdoor residual)

Step 2: Blend to achieve target cosine similarity τ:
    The attacker wants:  cos(Δw_out, μ_h) ≥ τ_cos
    This means the parallel component must dominate.

    Set:
    Δw_out = τ_cos · ||Δw_m|| · μ_hat + √(1-τ²) · ||Δw_m|| · (Δw_perp / ||Δw_perp||)
           = (signed-cosine decomposition preserving norm)

Step 3: Match honest norm distribution:
    target_norm = μ_||h|| + ε · σ_||h||    (ε is a small perturbation factor)
    Δw_out = Δw_out · (target_norm / ||Δw_out||)

Result:
    - cosine(Δw_out, μ_h) ≈ τ_cos   → evades cosine deviation detector
    - ||Δw_out|| ≈ honest norm mean  → evades norm-based detector
    - Δw_perp ≠ 0                   → backdoor signal survives in perp. direction

Remaining signal for our detector
----------------------------------
The Mahalanobis distance in the full covariance space may still flag this,
because the covariance structure captures correlations between parameters
that the attacker cannot fully mimic with just mean/norm matching.
This is the key research finding: spectral + Mahalanobis (hybrid) outperforms
cosine-only detection against this attack.

Role: Strong Adversary (tests limits of our detector — this is not a baseline)
Based on: Fang et al. "Local Model Poisoning Attacks to {Byzantine-Robust} FL." USENIX 2020.
          Bhagoji et al. "Analyzing Federated Learning through an Adversarial Lens." ICML 2019.
"""

import copy
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from attacks.base import BaseAttack
from models.cnn_mnist import flatten_state_dict, unflatten_state_dict


class AdaptiveStealthAttack(BaseAttack):
    """
    Adaptive stealth attack: matches cosine similarity and norm distribution
    of honest updates to evade spectral/cosine-based detectors.

    Parameters
    ----------
    cosine_target : float
        Target cosine similarity with the honest mean direction.
        Higher → more similar to honest updates (less detectable, less effective).
        Range: (0, 1). Recommended: 0.85–0.95.
    norm_epsilon : float
        Small shift in the norm relative to the honest norm mean.
        Controls the backdoor signal strength.
        0.0 = exactly matches honest norm mean.
        Recommended: 0.05–0.15.
    """

    def __init__(
        self,
        cosine_target: float = 0.90,
        norm_epsilon: float = 0.10,
    ) -> None:
        assert 0.0 < cosine_target < 1.0, "cosine_target must be in (0, 1)"
        self.cosine_target = cosine_target
        self.norm_epsilon = norm_epsilon

    def apply(
        self,
        delta_w: Dict[str, torch.Tensor],
        global_model: nn.Module,
        context: Dict[str, Any],
    ) -> Dict[str, torch.Tensor]:
        """
        Apply the adaptive stealth attack.

        Parameters
        ----------
        delta_w : dict
            Raw malicious local update.
        global_model : nn.Module
        context : dict
            Must contain "honest_mean" for the attack to be effective.
            If missing, falls back to label-flip-equivalent (no modification).

        Returns
        -------
        dict : Stealthy poisoned update.
        """
        flat_delta = flatten_state_dict(delta_w).float()
        d = flat_delta.shape[0]

        honest_mean: Optional[torch.Tensor] = context.get("honest_mean", None)
        if honest_mean is None or honest_mean.shape[0] != d:
            # Cannot compute projection without honest mean → return unchanged
            return delta_w

        honest_mean = honest_mean.float()
        honest_norm = honest_mean.norm(p=2).item()

        if honest_norm < 1e-10:
            return delta_w  # Degenerate case: honest updates are near zero

        # ── Step 1: Decompose Δw_m along honest direction ────────────────────
        mu_hat = honest_mean / honest_norm  # Unit vector along honest mean

        # Parallel component: projection of Δw_m onto μ_hat
        dot_product = torch.dot(flat_delta, mu_hat)
        delta_parallel = dot_product * mu_hat           # shape: (d,)

        # Perpendicular component: residual (backdoor direction)
        delta_perp = flat_delta - delta_parallel        # shape: (d,)
        perp_norm = delta_perp.norm(p=2).item()

        # ── Step 2: Blend to achieve target cosine similarity ─────────────────
        # We want: cos(Δw_out, μ_h) = τ
        # Using the cosine decomposition:
        #   Δw_out = τ · ||Δw_out|| · μ_hat + √(1 - τ²) · ||Δw_out|| · perp_hat
        # where perp_hat = Δw_perp / ||Δw_perp||

        τ = self.cosine_target

        if perp_norm < 1e-10:
            # Δw_m is already parallel to μ_h — just scale
            delta_out = τ * flat_delta
        else:
            perp_hat = delta_perp / perp_norm
            # Target norm: match honest mean norm + small epsilon perturbation
            target_norm = honest_norm * (1.0 + self.norm_epsilon)
            # Decompose into target vector
            delta_out = τ * target_norm * mu_hat + \
                        (1.0 - τ**2) ** 0.5 * target_norm * perp_hat

        # ── Step 3: Enforce exact target norm ─────────────────────────────────
        target_norm = honest_norm * (1.0 + self.norm_epsilon)
        current_norm = delta_out.norm(p=2).item()
        if current_norm > 1e-10:
            delta_out = delta_out * (target_norm / current_norm)

        # ── Reconstruct state dict ────────────────────────────────────────────
        ref_state = global_model.state_dict()
        poisoned_delta = unflatten_state_dict(delta_out, ref_state)
        return poisoned_delta
