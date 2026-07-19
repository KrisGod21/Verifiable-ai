"""
attacks/model_replacement.py
=============================
Baseline Attack: Model Replacement / Scaled Update.

Purpose
-------
Demonstrates how a malicious client can scale its update to dominate FedAvg
aggregation. Used as a BASELINE — it is intentionally easy to detect.

Mathematical formulation
------------------------
In standard FedAvg with N total clients and f malicious clients,
the server computes:

    w_new = w_old + Σᵢ (nᵢ/N_total) · Δwᵢ

A malicious client wants its poisoned model w_poison to become the new
global model. To achieve this:

    w_poison = w_backdoor  (trained on poisoned data)

    The malicious update is:
    Δw_m = w_poison - w_old                    (the desired change)

    But with honest FedAvg:
    contribution = (nᵢ/N_total) · Δw_m         (fractional weight)

    To make the poisoned model dominate, scale by γ = N_total / (f · nᵢ/N_total):
    Δw_scaled = γ · Δw_m    where γ = N / f

    After aggregation: approximately Δw_m gets applied directly.

Why it is detectable
--------------------
||Δw_scaled|| = γ · ||Δw_m|| >> ||Δw_honest||

Any norm-based filter or Mahalanobis distance test will flag this immediately.
This is why it is a WEAK BASELINE, not part of our proposed pipeline.

Role: Baseline (not part of our pipeline)
Based on: Bagdasaryan et al. "How to Backdoor Federated Learning." AISTATS 2020.
"""

import copy
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from attacks.base import BaseAttack


class ModelReplacementAttack(BaseAttack):
    """
    Model replacement attack via scaled update.

    Parameters
    ----------
    scale_factor : float
        Scaling factor γ. Set to None for auto-compute from N, f.
    num_clients : int, optional
        Total number of clients N (used for auto-scaling).
    num_malicious : int, optional
        Number of malicious clients f (used for auto-scaling).
    """

    def __init__(
        self,
        scale_factor: Optional[float] = None,
        num_clients: Optional[int] = None,
        num_malicious: Optional[int] = None,
    ) -> None:
        self.scale_factor = scale_factor
        self.num_clients = num_clients
        self.num_malicious = num_malicious

    def apply(
        self,
        delta_w: Dict[str, torch.Tensor],
        global_model: nn.Module,
        context: Dict[str, Any],
    ) -> Dict[str, torch.Tensor]:
        """
        Scale the malicious update by γ so it dominates FedAvg.

        Parameters
        ----------
        delta_w : dict
            Local update Δw_m = w_local - w_global.
        global_model : nn.Module
            Not used here (kept for interface compatibility).
        context : dict
            May contain "num_clients" and "num_malicious" for auto-scaling.

        Returns
        -------
        dict : Scaled update γ · Δw_m.
        """
        # Determine γ
        gamma = self.scale_factor
        if gamma is None:
            n = context.get("num_clients", self.num_clients or 10)
            f = context.get("num_malicious", self.num_malicious or 1)
            if f > 0:
                # γ = N / f: each malicious client needs to scale by this
                # to counteract the N honest clients' average contribution
                gamma = float(n) / float(f)
            else:
                gamma = 1.0

        scaled: Dict[str, torch.Tensor] = {}
        for key, val in delta_w.items():
            scaled[key] = val * gamma

        return scaled
