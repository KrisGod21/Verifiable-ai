"""
fl/server.py
============
Infrastructure module: FL server — round orchestration and aggregation.

Purpose
-------
The server orchestrates all FL rounds. In each round it:
  1. Selects a subset of clients (fraction_participate)
  2. Broadcasts the global model
  3. Collects local updates Δw_i from all selected clients
  4. Runs the hybrid detector (if configured)
  5. Runs the PoS scheduler (if configured)
  6. Runs ZK verification stubs for sampled clients
  7. Aggregates remaining updates via FedAvg
  8. Updates the global model
  9. Evaluates on the validation/test set
  10. Logs all metrics

Mathematical Formulation: FedAvg
---------------------------------
McMahan et al. 2017 — weighted average of client updates:

    w_global ← w_global + Σᵢ∈S (nᵢ / Σⱼ∈S nⱼ) · Δw_i

where S is the set of selected (and not-excluded) clients and nᵢ is
the number of local samples at client i.

Role: Infrastructure + Experiment Orchestration
"""

import copy
import time
import hashlib
import json
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn

from models.cnn_mnist import flatten_state_dict
from integrity.merkle import merkle_root, update_hash


class FederatedServer:
    """
    FL server that orchestrates training rounds with configurable defense pipeline.

    Parameters
    ----------
    global_model : nn.Module
        Initial global model (copied for each round).
    clients : list
        All FL clients (HonestClient and MaliciousClient instances).
    test_dataloader : DataLoader
        For global model evaluation.
    config : dict
        Full experiment configuration dict.
    detector : BaseDetector or None
        Hybrid anomaly detector.
    sampler : BasePoSSampler or None
        Proof-of-Sampling scheduler.
    zk_stub : ZKVerifierInterface or None
        ZK verification stub.
    device : torch.device, optional
    """

    def __init__(
        self,
        global_model: nn.Module,
        clients: List,
        test_dataloader,
        config: Dict[str, Any],
        detector=None,
        sampler=None,
        zk_stub=None,
        audit_ledger=None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.global_model = copy.deepcopy(global_model)
        self.clients = clients
        self.test_dataloader = test_dataloader
        self.config = config
        self.detector = detector
        self.sampler = sampler
        self.zk_stub = zk_stub
        self.audit_ledger = audit_ledger
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.global_model.to(self.device)

        # Round history
        self.round_records: List[Dict] = []
        self._rng = __import__("numpy").random.default_rng(config.get("seed", 42))

    # ─── Main training loop ───────────────────────────────────────────────────

    def run_rounds(
        self,
        num_rounds: int,
        round_callback=None,
    ) -> List[Dict]:
        """
        Execute num_rounds of federated training.

        Parameters
        ----------
        num_rounds : int
        round_callback : callable, optional
            Called after each round with (round_num, round_metrics).

        Returns
        -------
        list of per-round metric dicts.
        """
        for r in range(num_rounds):
            metrics = self._run_one_round(r)
            self.round_records.append(metrics)
            if round_callback is not None:
                round_callback(r, metrics)
        return self.round_records

    def _run_one_round(self, round_num: int) -> Dict:
        """Execute a single FL round and return all metrics."""
        t_round_start = time.perf_counter()

        # ── 1. Client selection ───────────────────────────────────────────────
        selected_clients = self._select_clients()

        # ── 2. Collect updates ────────────────────────────────────────────────
        updates, client_metadata = self._collect_updates(selected_clients, round_num)

        # ── 3. Flatten updates for detector ──────────────────────────────────
        client_ids = [m["client_id"] for m in client_metadata]
        true_labels = [1 if m["is_malicious"] else 0 for m in client_metadata]
        n_samples_list = [m["n_samples"] for m in client_metadata]

        flat_updates = self._flatten_updates(updates)  # shape: (n_clients, d)
        update_hashes = [update_hash(flat_updates[i]) for i in range(len(client_ids))]
        round_merkle_root = merkle_root(update_hashes)

        # ── 4. Detector pass ─────────────────────────────────────────────────
        detection_result = None
        flagged_ids: Set[int] = set()
        detection_metrics: Dict = {}
        avg_anomaly_score = 0.0

        if self.detector is not None:
            detection_result = self.detector.detect(flat_updates, client_ids, true_labels=true_labels)
            flagged_ids = set(detection_result.flagged_ids)
            detection_metrics = {
                "tpr": detection_result.tpr,
                "fpr": detection_result.fpr,
                "precision": detection_result.precision,
                "recall": detection_result.recall,
                "f1": detection_result.f1,
                "roc_auc": detection_result.roc_auc,
                "threshold": detection_result.threshold,
            }
            avg_anomaly_score = float(
                sum(detection_result.hybrid_scores) / len(detection_result.hybrid_scores)
            ) if detection_result.hybrid_scores else 0.0

        # ── 5. PoS scheduling ─────────────────────────────────────────────────
        sampling_result = None
        sampled_for_zkp: List[int] = []
        proof_gen_times: List[float] = []
        verify_times: List[float] = []
        proof_sizes: List[int] = []
        proof_rejected_ids: Set[int] = set()
        proof_results: Dict[int, Dict[str, Any]] = {}

        if self.sampler is not None:
            risk_scores = (
                detection_result.hybrid_scores if detection_result else
                [0.0] * len(client_ids)
            )
            num_malicious = sum(true_labels)
            sampling_result = self.sampler.sample(
                client_ids=client_ids,
                risk_scores=risk_scores,
                num_malicious_estimate=max(num_malicious, 0),
            )
            sampled_for_zkp = sampling_result.selected_ids

            # ── 6. ZK verification for sampled clients ────────────────────────
            if self.zk_stub is not None:
                # Proof policy: only sampled updates incur verification cost.
                # An invalid sampled proof makes that update ineligible for
                # FedAvg.  Unsampled updates remain eligible unless detection
                # flags them; this is the explicit PoS cost-security tradeoff.
                global_params = flatten_state_dict(self.global_model.state_dict()).numpy()
                global_hash = hashlib.sha256(global_params.tobytes()).hexdigest()
                policy = {
                    "optimizer": self.config.get("optimizer", "sgd"),
                    "lr": self.config.get("lr", 0.01),
                    "local_epochs": self.config.get("local_epochs", 1),
                }
                hyperparams_hash = hashlib.sha256(
                    json.dumps(policy, sort_keys=True).encode("utf-8")
                ).hexdigest()
                honest_norms = [
                    float(__import__("numpy").linalg.norm(flat_updates[i]))
                    for i, label in enumerate(true_labels) if label == 0
                ]
                norm_bound = self.config.get(
                    "proof_norm_bound",
                    (float(__import__("numpy").median(honest_norms)) * self.config.get("proof_norm_factor", 2.0))
                    if honest_norms else float("inf"),
                )
                for cid in sampled_for_zkp:
                    if cid in [m["client_id"] for m in client_metadata]:
                        idx = client_ids.index(cid)
                        proof_result = self.zk_stub.generate_and_verify(
                            flat_updates[idx],
                            model_params=global_params,
                            global_model_hash=global_hash,
                            hyperparams_hash=hyperparams_hash,
                            norm_bound=norm_bound,
                            # Ground-truth attestation is a benchmark-only
                            # proxy until replaced by a real ZK prover.
                            procedure_attested=not bool(true_labels[idx]),
                        )
                        proof_results[cid] = proof_result
                        if not proof_result["verified"]:
                            proof_rejected_ids.add(cid)
                        proof_gen_times.append(proof_result["gen_time"])
                        verify_times.append(proof_result["verify_time"])
                        proof_sizes.append(proof_result["proof_size_bytes"])

                if hasattr(self.sampler, "record_outcomes"):
                    self.sampler.record_outcomes({cid: result["verified"] for cid, result in proof_results.items()})

        # ── 7. FedAvg aggregation (exclude flagged clients) ──────────────────
        exclude_ids = flagged_ids | proof_rejected_ids
        aggregated_delta = self._fedavg(
            updates, client_ids, n_samples_list, exclude_ids
        )

        # Apply aggregated delta to global model
        self._apply_delta(aggregated_delta)

        # ── 8. Evaluation ─────────────────────────────────────────────────────
        from train import evaluate
        global_accuracy, global_loss = evaluate(
            self.global_model, self.test_dataloader, device=self.device
        )

        t_round = time.perf_counter() - t_round_start

        # ── 9. Communication cost proxy ──────────────────────────────────────
        # Each update is a flat float32 vector of length d
        d = flat_updates.shape[1] if len(flat_updates) > 0 else 0
        comm_cost_bytes = len(selected_clients) * d * 4  # 4 bytes per float32

        # ── 10. Compute detection ground truth ───────────────────────────────
        from utils.metrics import compute_detection_metrics
        if detection_result is not None and len(true_labels) > 0:
            import numpy as np
            y_true = np.array(true_labels)
            y_pred = np.array([1 if cid in flagged_ids else 0 for cid in client_ids])
            det_m = compute_detection_metrics(
                y_true, y_pred, scores=np.array(detection_result.hybrid_scores or [0.0] * len(client_ids))
            )
            detection_metrics.update(det_m)

        # Append a hash-chained audit record for every update decision.  This
        # is local-ledger traceability, not a deployed blockchain network.
        if self.audit_ledger is not None:
            for idx, cid in enumerate(client_ids):
                proof_result = proof_results.get(cid)
                decision = "rejected" if cid in exclude_ids else "accepted"
                self.audit_ledger.append({
                    "round": round_num,
                    "client_id": cid,
                    "update_hash": update_hashes[idx],
                    "merkle_root": round_merkle_root,
                    "anomaly_score": float(detection_result.hybrid_scores[idx]) if detection_result else 0.0,
                    "trust_score": float(detection_result.trust_scores[idx]) if detection_result else 1.0,
                    "sampled_for_verification": cid in sampled_for_zkp,
                    "proof_result": proof_result["verified"] if proof_result else None,
                    "decision": decision,
                })

        round_metrics = {
            "round": round_num,
            "global_accuracy": global_accuracy,
            "global_loss": global_loss,
            "attack_success_rate": 0.0,  # Filled by runner if trigger_fn provided
            "clean_accuracy": global_accuracy,  # Same unless backdoor test set available
            "num_selected_clients": len(selected_clients),
            "num_flagged": len(flagged_ids),
            "num_sampled_for_zkp": len(sampled_for_zkp),
            "num_proof_rejected": len(proof_rejected_ids),
            "num_accepted_updates": len(client_ids) - len(exclude_ids),
            "num_rejected_updates": len(exclude_ids),
            "round_merkle_root": round_merkle_root,
            "empirical_sampled_malicious": sum(
                1 for cid, label in zip(client_ids, true_labels)
                if label and cid in sampled_for_zkp
            ),
            "empirical_proof_rejected_malicious": sum(
                1 for cid, label in zip(client_ids, true_labels)
                if label and cid in proof_rejected_ids
            ),
            "empirical_detection_event": float(any(
                label and cid in sampled_for_zkp for cid, label in zip(client_ids, true_labels)
            )),
            "avg_anomaly_score": avg_anomaly_score,
            "sampling_rate": len(sampled_for_zkp) / max(len(client_ids), 1),
            "detection_prob_estimate": (
                sampling_result.detection_prob_estimate if sampling_result else 0.0
            ),
            "avg_proof_gen_time_s": (
                sum(proof_gen_times) / len(proof_gen_times) if proof_gen_times else 0.0
            ),
            "avg_verify_time_s": (
                sum(verify_times) / len(verify_times) if verify_times else 0.0
            ),
            "total_round_latency_s": t_round,
            "communication_cost_bytes": float(comm_cost_bytes),
            **{f"det_{k}": v for k, v in detection_metrics.items()},
        }
        return round_metrics

    # ─── Internal helpers ────────────────────────────────────────────────────

    def _select_clients(self) -> List:
        """Select a fraction of clients for this round."""
        fraction = self.config.get("fraction_participate", 1.0)
        n_select = max(1, int(len(self.clients) * fraction))
        selected_indices = self._rng.choice(len(self.clients), size=n_select, replace=False)
        return [self.clients[i] for i in selected_indices]

    def _collect_updates(
        self, selected_clients: List, round_num: int
    ) -> Tuple[List[Dict[str, torch.Tensor]], List[Dict]]:
        """Collect updates from all selected clients."""
        updates: List[Dict[str, torch.Tensor]] = []
        metadata_list: List[Dict] = []

        # Adaptive attacks require the honest mean for the *current* round.
        # Train honest clients first, then pass their mean into malicious clients.
        honest_results = {}
        malicious_clients = []
        for client in selected_clients:
            if hasattr(client, "attack"):
                malicious_clients.append(client)
            else:
                honest_results[client.client_id] = client.compute_update(self.global_model)

        honest_deltas = [
            flatten_state_dict(result[0]) for result in honest_results.values()
        ]
        context = {"round_num": round_num}
        if honest_deltas:
            import torch as _torch
            context["honest_mean"] = _torch.stack(honest_deltas).mean(dim=0)

        malicious_results = {
            client.client_id: client.compute_update(self.global_model, context=context)
            for client in malicious_clients
        }

        # Restore the original client-selection order for deterministic metrics.
        for client in selected_clients:
            delta_w, meta = (malicious_results if hasattr(client, "attack") else honest_results)[client.client_id]
            updates.append(delta_w)
            metadata_list.append(meta)

        return updates, metadata_list

    def _flatten_updates(self, updates: List[Dict[str, torch.Tensor]]):
        """Stack all client updates into a matrix of shape (n_clients, d)."""
        import numpy as np
        flat_list = [flatten_state_dict(u).numpy() for u in updates]
        if not flat_list:
            return np.zeros((0, 0))
        return np.stack(flat_list, axis=0)  # (n_clients, d)

    def _fedavg(
        self,
        updates: List[Dict[str, torch.Tensor]],
        client_ids: List[int],
        n_samples: List[int],
        exclude_ids: Set[int],
    ) -> Dict[str, torch.Tensor]:
        """
        FedAvg aggregation, excluding flagged clients.

        w_global ← Σᵢ (nᵢ / Σⱼ nⱼ) · Δw_i
        where the sum is over non-excluded clients.

        Returns
        -------
        Aggregated delta (same structure as a state dict).
        """
        # Filter out excluded clients
        valid_pairs = [
            (updates[i], n_samples[i])
            for i, cid in enumerate(client_ids)
            if cid not in exclude_ids
        ]

        if not valid_pairs:
            # No valid updates — return zero delta (global model unchanged)
            return {k: torch.zeros_like(v) for k, v in updates[0].items()}

        total_samples = sum(n for _, n in valid_pairs)

        # Weighted average
        aggregated: Dict[str, torch.Tensor] = {}
        for key in valid_pairs[0][0]:
            weighted_sum = sum(
                delta[key] * (n / total_samples)
                for delta, n in valid_pairs
            )
            aggregated[key] = weighted_sum

        return aggregated

    def _apply_delta(self, delta_w: Dict[str, torch.Tensor]) -> None:
        """Apply the aggregated delta to the global model in-place."""
        with torch.no_grad():
            global_state = self.global_model.state_dict()
            for key in delta_w:
                global_state[key] += delta_w[key].to(self.device)
            self.global_model.load_state_dict(global_state)

    def get_global_model(self) -> nn.Module:
        """Return the current global model."""
        return self.global_model
