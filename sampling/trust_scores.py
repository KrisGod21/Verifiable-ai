"""
sampling/trust_scores.py
========================
OUR CONTRIBUTION (component): Per-Client Trust Score Tracker.

Purpose
-------
Maintains a historical trust score for each client across FL rounds.
The trust score reflects the client's cumulative suspicious behaviour:
  - Clients consistently flagged by the detector → low trust
  - Clients consistently clean → high trust

The trust score is incorporated as the 4th component of the hybrid risk score:
    RiskScore_i += d · (1 - TrustScore_i)

This creates a feedback loop: clients that were suspicious in previous rounds
have higher risk scores in the current round, making them more likely to be
sampled for ZK verification.

Mathematical Formulation
------------------------
We use an Exponential Moving Average (EMA) of the "non-suspicion" signal:

    trust_i(t) = β · trust_i(t-1) + (1 - β) · (1 - normalised_anomaly_score_i(t))

where:
    β ∈ (0, 1) is the decay factor (configurable)
    normalised_anomaly_score_i ∈ [0, 1] is the current round's hybrid score
    (1 - score) = "cleanliness signal" for this round

Interpretation:
    - trust_i = 1.0: fully trusted (consistent clean history)
    - trust_i = 0.0: maximally suspicious (consistently flagged)
    - Initial value: trust_i(0) = init_trust (default 0.9 — assume honest by default)

Why EMA?
--------
EMA is simple, interpretable, and well-suited for non-stationary FL:
  - Recent rounds matter more (controlled by β)
  - Gradual recovery is possible (trust can increase over time if client is clean)
  - Memory-efficient: O(n) storage

Role: OUR CONTRIBUTION (component of hybrid risk score)
"""

from typing import Dict, List, Optional
import numpy as np


class TrustScoreTracker:
    """
    Maintains EMA trust scores for all clients across FL rounds.

    Parameters
    ----------
    decay : float
        β in the EMA formula. Higher = slower update (more historical weight).
        Range: (0, 1). Recommended: 0.9 (trust changes slowly).
    init_trust : float
        Initial trust value for new clients. Default 0.9 (assume honest).
        Setting to 0.5 is more neutral.
    """

    def __init__(self, decay: float = 0.9, init_trust: float = 0.9) -> None:
        assert 0 < decay < 1, "decay must be in (0, 1)"
        assert 0 <= init_trust <= 1, "init_trust must be in [0, 1]"
        self.decay = decay
        self.init_trust = init_trust
        self._trust: Dict[int, float] = {}   # client_id → trust score
        self._history: Dict[int, List[float]] = {}  # client_id → per-round history

    def get_trust(self, client_id: int) -> float:
        """
        Get current trust score for a client.

        Parameters
        ----------
        client_id : int

        Returns
        -------
        float in [0, 1]
        """
        return self._trust.get(client_id, self.init_trust)

    def update(
        self,
        client_id: int,
        flagged: bool,
        anomaly_score: float,
    ) -> None:
        """
        Update the trust score for a client after a round.

        Uses the normalised anomaly score as the suspicion signal.
        (The anomaly_score passed here should already be normalised to [0, 1].)

        EMA update:
            trust_i(t) = β · trust_i(t-1) + (1-β) · (1 - anomaly_score_i)

        Parameters
        ----------
        client_id : int
        flagged : bool
            Whether this client was flagged this round (used for logging).
        anomaly_score : float
            Normalised hybrid risk score ∈ [0, 1] for this client this round.
        """
        current_trust = self.get_trust(client_id)
        # "Cleanliness signal" for this round
        cleanliness = float(np.clip(1.0 - anomaly_score, 0.0, 1.0))
        # EMA update
        new_trust = self.decay * current_trust + (1.0 - self.decay) * cleanliness
        self._trust[client_id] = float(new_trust)

        if client_id not in self._history:
            self._history[client_id] = []
        self._history[client_id].append(new_trust)

    def update_batch(
        self,
        client_ids: List[int],
        flagged_ids: List[int],
        anomaly_scores: List[float],
    ) -> None:
        """
        Update trust scores for all clients in a round.

        Parameters
        ----------
        client_ids : List[int]
        flagged_ids : List[int]
        anomaly_scores : List[float]
            Must be aligned with client_ids.
        """
        flagged_set = set(flagged_ids)
        for cid, score in zip(client_ids, anomaly_scores):
            self.update(cid, flagged=(cid in flagged_set), anomaly_score=score)

    def get_all_trusts(self, client_ids: List[int]) -> np.ndarray:
        """
        Get trust scores for a list of clients as a numpy array.

        Parameters
        ----------
        client_ids : List[int]

        Returns
        -------
        np.ndarray, shape (n,), values in [0, 1]
        """
        return np.array([self.get_trust(cid) for cid in client_ids])

    def get_history(self) -> Dict[int, List[float]]:
        """
        Return full per-round trust history for all clients.

        Returns
        -------
        dict: client_id → list of trust scores per round.
        """
        return dict(self._history)

    def reset(self) -> None:
        """Reset all trust scores to init_trust."""
        self._trust = {}
        self._history = {}
