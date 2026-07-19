"""
attacks/base.py
===============
Infrastructure module: Abstract base class for all attack implementations.

Purpose
-------
Defines the interface that every attack must implement. This enforces a
consistent API so the server can call any attack without knowing its type.

Role: Infrastructure
"""

from abc import ABC, abstractmethod
from typing import Any, Dict
import torch
import torch.nn as nn


class BaseAttack(ABC):
    """
    Abstract base for all model poisoning attacks.

    Every attack subclass must implement .apply() which takes an honest
    local update and returns a poisoned update.

    The server (via MaliciousClient) calls:
        poisoned_delta = attack.apply(delta_w, global_model, context)
    """

    @abstractmethod
    def apply(
        self,
        delta_w: Dict[str, torch.Tensor],
        global_model: nn.Module,
        context: Dict[str, Any],
    ) -> Dict[str, torch.Tensor]:
        """
        Compute a poisoned version of the client update.

        Parameters
        ----------
        delta_w : dict
            Honest local update Δw = w_local - w_global.
        global_model : nn.Module
            Current global model (read-only reference).
        context : dict
            Round-level context. May include:
              - "round_num": int
              - "honest_mean": torch.Tensor  (mean of honest updates)
              - "device": torch.device

        Returns
        -------
        dict : Poisoned update (same keys as delta_w).
        """
        ...

    @property
    def name(self) -> str:
        """Human-readable attack name."""
        return type(self).__name__
