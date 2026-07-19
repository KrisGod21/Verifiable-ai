"""Risk-Aware Verification Scheduler (RAVS)."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from sampling.pos_scheduler import AdaptiveRiskBasedPoS, SamplingResult


class RiskAwareVerificationScheduler(AdaptiveRiskBasedPoS):
    """Trust- and outcome-aware extension of risk-based PoS.

    q_i = RiskScore_i + lambda_h * failure_rate_i;
    P(i) = exp(q_i / tau) / sum_j exp(q_j / tau).
    """

    def __init__(self, *args, outcome_weight: float = 0.25, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.outcome_weight = float(outcome_weight)
        self._failures: Dict[int, int] = {}
        self._verified: Dict[int, int] = {}

    def sample(self, client_ids: List[int], risk_scores: Optional[List[float]] = None, num_malicious_estimate: int = 0) -> SamplingResult:
        risk = np.asarray(risk_scores if risk_scores is not None else np.zeros(len(client_ids)), dtype=float)
        history = np.asarray([self._failures.get(cid, 0) / max(self._verified.get(cid, 0), 1) for cid in client_ids])
        return super().sample(client_ids, risk_scores=(risk + self.outcome_weight * history).tolist(), num_malicious_estimate=num_malicious_estimate)

    def record_outcomes(self, proof_results: Dict[int, bool]) -> None:
        """Update verification-failure history after a round."""
        for client_id, accepted in proof_results.items():
            self._verified[client_id] = self._verified.get(client_id, 0) + 1
            if not accepted:
                self._failures[client_id] = self._failures.get(client_id, 0) + 1
