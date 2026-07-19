"""
attacks/constrain_scale.py
==========================
Comparison Attack: Constrain-and-Scale Stealth Attack.

Purpose
-------
A more sophisticated attack that attempts to stay close to the distribution
of honest updates while still maximising backdoor effectiveness.
Unlike model replacement, it tries to evade norm-based and Mahalanobis-based
detectors by constraining the update magnitude.

Mathematical formulation
------------------------
Given:
    Δw_m   = malicious update (from local backdoor training)
    μ_h    = mean of honest updates (estimated from previous rounds or context)
    S_clip = norm constraint (clippling threshold)

Objective:
    Minimise:  ||Δw_m - μ_h||²  +  λ · L_backdoor(Δw_m)
    Subject to: ||Δw_m|| ≤ S_clip

In practice, we implement this via:
    Step 1: Compute raw malicious update Δw_raw (from local backdoor training)
    Step 2: Project toward honest mean:
            Δw_proj = Δw_raw + α_proj · (μ_h - Δw_raw)
            (α_proj ∈ [0,1] controls how much we move toward honest mean)
    Step 3: Clip to norm constraint:
            if ||Δw_proj|| > S_clip:
                Δw_proj = S_clip · Δw_proj / ||Δw_proj||

The projection-then-clip is a first-order approximation of the full
projected-gradient-descent objective. Full PGD would be too slow for a
round-based simulation but can be enabled via pgd_steps > 0.

Why it is harder to detect
---------------------------
After projection + clipping:
    - ||Δw_proj|| ≈ honest norm range
    - cosine(Δw_proj, μ_h) is higher than raw malicious update

Remaining signal for our detector: Mahalanobis distance (depends on
covariance structure, not just mean direction).

Role: Comparison (harder-than-baseline adversary)
Based on: Sun et al. "Can You Really Backdoor Federated Learning?" 2019.
          Bagdasaryan et al. AISTATS 2020 (scale factor adaptation).
"""

import copy
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from attacks.base import BaseAttack
from models.cnn_mnist import flatten_state_dict, unflatten_state_dict


class ConstrainAndScaleAttack(BaseAttack):
    """
    Constrain-and-scale stealth attack.

    Parameters
    ----------
    projection_alpha : float
        How strongly to project toward honest mean.
        0.0 = no projection (pure malicious), 1.0 = fully collapses to μ_h.
        Recommended: 0.3–0.7.
    norm_clip : float or None
        Maximum allowed L2 norm for the poisoned update.
        If None, uses the estimated honest norm mean + 1 std.
    lambda_backdoor : float
        Weight on the backdoor loss term in the objective.
        Currently used as scale multiplier before projection.
    pgd_steps : int
        Number of projected gradient descent steps (0 = projection-only).
    """

    def __init__(
        self,
        projection_alpha: float = 0.5,
        norm_clip: Optional[float] = None,
        lambda_backdoor: float = 1.0,
        pgd_steps: int = 0,
    ) -> None:
        self.projection_alpha = projection_alpha
        self.norm_clip = norm_clip
        self.lambda_backdoor = lambda_backdoor
        self.pgd_steps = pgd_steps

    def apply(
        self,
        delta_w: Dict[str, torch.Tensor],
        global_model: nn.Module,
        context: Dict[str, Any],
    ) -> Dict[str, torch.Tensor]:
        """
        Apply constrain-and-scale to the malicious update.

        Parameters
        ----------
        delta_w : dict
            Raw malicious local update Δw_m.
        global_model : nn.Module
            Reference for unflatten (not modified).
        context : dict
            Should contain "honest_mean" (torch.Tensor, flat) if available.

        Returns
        -------
        dict : Constrained and scaled update.
        """
        # Flatten Δw_m for vector operations
        flat_delta = flatten_state_dict(delta_w)  # shape: (d,)
        d = flat_delta.shape[0]

        # Step 1: Scale by lambda_backdoor (magnify backdoor signal before clamping)
        flat_delta = flat_delta * self.lambda_backdoor

        # Step 2: Project toward honest mean (if available)
        honest_mean: Optional[torch.Tensor] = context.get("honest_mean", None)
        if honest_mean is not None and honest_mean.shape[0] == d:
            # Linear interpolation toward honest mean
            # α=0: stay at Δw_m; α=1: become μ_h (fully hidden, no attack)
            flat_delta = (1.0 - self.projection_alpha) * flat_delta + \
                         self.projection_alpha * honest_mean

        # Step 3: Norm clipping
        current_norm = flat_delta.norm(p=2).item()
        clip_threshold = self.norm_clip

        if clip_threshold is None and honest_mean is not None:
            # Estimate clip threshold as 1.5× the honest mean norm
            # (heuristic: stay within "honest range" + small margin)
            clip_threshold = 1.5 * honest_mean.norm(p=2).item()

        if clip_threshold is not None and current_norm > clip_threshold > 0:
            flat_delta = flat_delta * (clip_threshold / current_norm)

        # Reconstruct state dict from flat vector
        ref_state_dict = global_model.state_dict()
        poisoned_delta = unflatten_state_dict(flat_delta, ref_state_dict)

        return poisoned_delta
