"""
experiments/runner.py
=====================
Infrastructure module: Federated Learning Experiment Runner.

Purpose
-------
Orchestrates a single Federated Learning simulation run based on a YAML config.
Initializes datasets, applies Dirichlet partitioning, instantiates clients
(honest and malicious), constructs the defense pipeline (detector, trust tracker,
PoS scheduler, ZK stub), runs the FL rounds, compiles all metrics, and saves
plots and tabular data.
"""

import os
import yaml
import time
import math
import pandas as pd
import json
import numpy as np
import torch
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional
from torch.utils.data import Dataset, Subset

# Core imports
from utils.seeding import seed_everything
from utils.logging_utils import get_logger, RoundLogger
from utils.metrics import compute_round_metrics, aggregate_experiment_metrics
from datasets.loaders import get_dataset, get_labels, make_client_dataloader, make_test_dataloader
from datasets.partition import partition_dirichlet, partition_iid, visualize_partition
from models import get_model
from fl.client import HonestClient, MaliciousClient
from fl.server import FederatedServer
from attacks import get_attack
from detectors import get_detector
from sampling.trust_scores import TrustScoreTracker
from sampling.pos_scheduler import UniformPoS, AdaptiveRiskBasedPoS, FullZKPPolicy
from sampling.ravs import RiskAwareVerificationScheduler
from zkp.benchmark_stub import BenchmarkZKStub
from audit.ledger import AuditLedger

logger = get_logger("ExperimentRunner")

# ─── Triggers for Backdoor Attacks ──────────────────────────────────────────

def get_trigger_fn(dataset_name: str):
    """
    Returns the trigger function and target class for backdoor attacks.
    """
    name = dataset_name.lower().strip()
    if name in ("mnist", "synthetic"):
        # For MNIST (1, 28, 28): bottom right 3x3 pixels set to high value
        # Normalization mean 0.1307, std 0.3081. A value of 1.0 (white) becomes:
        val = (1.0 - 0.1307) / 0.3081
        def mnist_trigger(x: torch.Tensor) -> torch.Tensor:
            x_triggered = x.clone()
            if len(x_triggered.shape) == 3:  # single item (C, H, W)
                x_triggered[0, 25:28, 25:28] = val
            elif len(x_triggered.shape) == 4:  # batch (B, C, H, W)
                x_triggered[:, 0, 25:28, 25:28] = val
            elif len(x_triggered.shape) == 2:  # flat synthetic (B, D)
                x_triggered[:, -9:] = 1.0
            elif len(x_triggered.shape) == 1:  # one flat synthetic example
                x_triggered[-9:] = 1.0
            return x_triggered
        return mnist_trigger

    elif name == "cifar10":
        # For CIFAR-10 (3, 32, 32): bottom right 3x3 set to white
        val_r = (1.0 - 0.4914) / 0.2023
        val_g = (1.0 - 0.4822) / 0.1994
        val_b = (1.0 - 0.4465) / 0.2010
        def cifar_trigger(x: torch.Tensor) -> torch.Tensor:
            x_triggered = x.clone()
            if len(x_triggered.shape) == 3:
                x_triggered[0, 29:32, 29:32] = val_r
                x_triggered[1, 29:32, 29:32] = val_g
                x_triggered[2, 29:32, 29:32] = val_b
            elif len(x_triggered.shape) == 4:
                x_triggered[:, 0, 29:32, 29:32] = val_r
                x_triggered[:, 1, 29:32, 29:32] = val_g
                x_triggered[:, 2, 29:32, 29:32] = val_b
            return x_triggered
        return cifar_trigger

    else:
        # Fallback trigger for flat synthetic vectors
        def flat_trigger(x: torch.Tensor) -> torch.Tensor:
            x_triggered = x.clone()
            if len(x_triggered.shape) == 1:
                x_triggered[-9:] = 1.0
            else:
                x_triggered[:, -9:] = 1.0
            return x_triggered
        return flat_trigger


class PoisonedDataset(Dataset):
    """
    Wraps a dataset and applies backdoor triggers with a certain probability.
    """
    def __init__(
        self,
        base_dataset: Dataset,
        trigger_fn,
        target_class: int,
        poison_fraction: float = 0.5,
        seed: int = 42,
    ) -> None:
        self.base_dataset = base_dataset
        self.trigger_fn = trigger_fn
        self.target_class = target_class
        self.poison_fraction = poison_fraction
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.base_dataset)  # type: ignore[arg-type]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x, y = self.base_dataset[idx]
        # Ensure x is a tensor
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x, dtype=torch.float32)
        if self._rng.random() < self.poison_fraction:
            x_triggered = self.trigger_fn(x)
            return x_triggered, torch.tensor(self.target_class, dtype=torch.long)
        return x, torch.as_tensor(y, dtype=torch.long)


# ─── Experiment Runner ──────────────────────────────────────────────────────

class ExperimentRunner:
    """
    Executes a Federated Learning training simulation.
    """
    def __init__(self, config_dict: Dict[str, Any], experiment_name: str = "exp") -> None:
        self.config = config_dict
        self.experiment_name = experiment_name
        # Keep generated artifacts inside the repository root.  The previous
        # hard-coded "Verifiable-AI/..." paths created a second nested project
        # directory when the CLI was run from this repository.
        self.results_dir = Path(self.config.get("results_dir", "results"))
        self.plots_dir = Path(self.config.get("plots_dir", "plots"))
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.plots_dir.mkdir(parents=True, exist_ok=True)
        
        # Apply seeding
        seed_everything(self.config.get("seed", 42))

    def run(self) -> Dict[str, Any]:
        logger.info(f"Starting experiment: {self.experiment_name}")
        
        # ── 1. Load Datasets ──────────────────────────────────────────────────
        train_ds, test_ds = get_dataset(self.config.get("dataset", "mnist"))
        # Deterministic dataset caps are useful for reproducible pilot runs.
        # Omit these fields for full benchmark datasets.
        train_limit = self.config.get("train_subset_size")
        test_limit = self.config.get("test_subset_size")
        subset_rng = np.random.default_rng(self.config.get("seed", 42))
        if train_limit is not None and int(train_limit) < len(train_ds):
            indices = subset_rng.choice(len(train_ds), size=int(train_limit), replace=False)
            train_ds = Subset(train_ds, indices.tolist())
        if test_limit is not None and int(test_limit) < len(test_ds):
            indices = subset_rng.choice(len(test_ds), size=int(test_limit), replace=False)
            test_ds = Subset(test_ds, indices.tolist())
        train_labels = get_labels(train_ds)
        num_classes = int(train_labels.max()) + 1

        # ── 2. Client Partitioning ───────────────────────────────────────────
        num_clients = self.config.get("num_clients", 10)
        alpha = self.config.get("alpha", 0.5)
        seed = self.config.get("seed", 42)

        if alpha <= 0.0:
            client_indices = partition_iid(train_labels, num_clients, seed=seed)
        else:
            client_indices = partition_dirichlet(train_labels, num_clients, alpha=alpha, seed=seed)

        # Plot non-IID class distribution
        visualize_partition(
            client_indices,
            train_labels,
            num_classes,
            self.plots_dir / f"{self.experiment_name}_noniid_distribution.png",
            alpha=alpha if alpha > 0.0 else None
        )

        # ── 3. Build Model ────────────────────────────────────────────────────
        global_model = get_model(self.config.get("dataset", "mnist"), num_classes=num_classes)

        # ── 4. Set Up Clients ─────────────────────────────────────────────────
        fraction_malicious = self.config.get("fraction_malicious", 0.1)
        # Preserve the requested adversarial condition in small smoke tests:
        # truncation previously turned positive fractions (for example 5% of
        # five clients) into a zero-attacker experiment.
        num_malicious = math.ceil(num_clients * fraction_malicious) if fraction_malicious > 0 else 0
        malicious_ids = set(range(num_malicious)) # Pick first F clients as malicious

        logger.info(f"Configured {num_clients} clients total ({num_malicious} malicious)")

        trigger_fn = get_trigger_fn(self.config.get("dataset", "mnist"))
        target_class = self.config.get("target_class", 1)
        src_class = self.config.get("src_class", 7)

        # Attacks
        attack_type = self.config.get("attack_type", "none")
        attack_args = {}
        if attack_type == "label_flip":
            attack_args = {
                "src_class": src_class,
                "target_class": target_class,
            }
        elif attack_type == "model_replacement":
            attack_args = {
                "num_clients": num_clients,
                "num_malicious": num_malicious,
            }
        elif attack_type == "constrain_scale":
            attack_args = {
                "norm_clip": None, # Will auto-estimate
                "projection_alpha": 0.5
            }
        elif attack_type == "adaptive_stealth":
            attack_args = {
                "cosine_target": 0.90,
                "norm_epsilon": 0.10
            }

        attack_module = get_attack(attack_type, **attack_args)

        clients = []
        for i in range(num_clients):
            is_malicious = i in malicious_ids
            # Client subset dataset
            client_subset = Subset(train_ds, client_indices[i].tolist())
            
            if is_malicious:
                if attack_type == "label_flip":
                    # Label flip is applied at data level
                    from attacks.label_flip import LabelFlipAttack
                    lf_attack = LabelFlipAttack(src_class=src_class, target_class=target_class)
                    poisoned_train_ds = lf_attack.create_flipped_dataset(client_subset)
                    dataloader = make_client_dataloader(
                        poisoned_train_ds,
                        np.arange(len(poisoned_train_ds)),
                        batch_size=self.config.get("batch_size", 32)
                    )
                else:
                    # Other attacks (e.g. model replacement, stealth, constrain-scale)
                    # Train on backdoored trigger data first to find a target update,
                    # then apply attack constraints to that update.
                    poisoned_train_ds = PoisonedDataset(
                        client_subset,
                        trigger_fn,
                        target_class,
                        poison_fraction=0.5,
                        seed=seed + i
                    )
                    dataloader = make_client_dataloader(
                        poisoned_train_ds,
                        np.arange(len(poisoned_train_ds)),
                        batch_size=self.config.get("batch_size", 32)
                    )
                
                clients.append(
                    MaliciousClient(
                        client_id=i,
                        dataloader=dataloader,
                        attack=attack_module,
                        config=self.config
                    )
                )
            else:
                dataloader = make_client_dataloader(
                    train_ds,
                    client_indices[i],
                    batch_size=self.config.get("batch_size", 32)
                )
                clients.append(
                    HonestClient(
                        client_id=i,
                        dataloader=dataloader,
                        config=self.config
                    )
                )

        # Test dataloaders
        clean_test_loader = make_test_dataloader(test_ds, batch_size=256)

        # ── 5. Set Up Defense Components ──────────────────────────────────────
        # Trust Score Tracker
        trust_tracker = None
        detector = None
        if self.config.get("detector_type", "none") == "hybrid":
            trust_tracker = TrustScoreTracker(
                decay=self.config.get("trust_decay", 0.9),
                init_trust=self.config.get("init_trust", 0.9)
            )

        # Anomaly Detector
        detector_type = self.config.get("detector_type", "none")
        detector_args = {}
        if detector_type == "hybrid":
            detector_args = {
                "coeff_spectral": self.config.get("coeff_spectral", 0.3),
                "coeff_mahal": self.config.get("coeff_mahal", 0.3),
                "coeff_cosine": self.config.get("coeff_cosine", 0.2),
                "coeff_trust": self.config.get("coeff_trust", 0.2),
                "n_components": self.config.get("n_components", 5),
                "threshold_strategy": self.config.get("threshold_strategy", "mad"),
                "threshold_k": self.config.get("threshold_k", 2.5),
            }
        elif detector_type == "krum":
            detector_args = {"num_malicious": num_malicious}
        elif detector_type == "trimmed_mean":
            detector_args = {"trim_fraction": min(0.4, fraction_malicious)}

        detector = get_detector(detector_type, trust_tracker=trust_tracker, **detector_args)

        # Proof-of-Sampling Policy
        sampling_policy = self.config.get("sampling_policy", "none")
        sampler = None
        pos_k = self.config.get("pos_k", 2)
        temp = self.config.get("temperature", 1.0)
        min_p = self.config.get("min_prob", 0.001)

        t_verify_stub = 1.0  # Simulated ZK verify cost (s)
        t_light_stub = 0.01  # Simulated hybrid detector cost (s)

        if sampling_policy == "uniform":
            sampler = UniformPoS(k=pos_k, seed=seed, t_verify=t_verify_stub, t_light=t_light_stub)
        elif sampling_policy == "risk_based":
            sampler = RiskAwareVerificationScheduler(
                k=pos_k,
                temperature=temp,
                seed=seed,
                t_verify=t_verify_stub,
                t_light=t_light_stub,
                min_prob=min_p
            )
        elif sampling_policy == "full_zkp":
            sampler = FullZKPPolicy(t_verify=t_verify_stub)

        # ZK Verification Stub
        zk_stub = BenchmarkZKStub(
            c1=self.config.get("zk_c1", 2.5e-6),
            c2=self.config.get("zk_c2", 1.0e-3),
            c3=self.config.get("zk_c3", 10.0)
        )
        audit_ledger = AuditLedger(self.results_dir / f"{self.experiment_name}_audit_ledger.jsonl")

        # ── 6. Federated Server Orchestration ─────────────────────────────────
        server = FederatedServer(
            global_model=global_model,
            clients=clients,
            test_dataloader=clean_test_loader,
            config=self.config,
            detector=detector,
            sampler=sampler,
            zk_stub=zk_stub,
            audit_ledger=audit_ledger,
        )

        # Logger for json lines output
        jsonl_path = self.results_dir / f"{self.experiment_name}_rounds.jsonl"
        if jsonl_path.exists():
            jsonl_path.unlink()

        # Run FL loop
        num_rounds = self.config.get("num_rounds", 10)
        
        with RoundLogger(jsonl_path, self.experiment_name) as round_logger:
            for r in range(num_rounds):
                # Run one round
                metrics = server._run_one_round(r)
                
                # Evaluate Backdoor success rate (ASR)
                from train import evaluate_backdoor
                asr = evaluate_backdoor(
                    server.global_model,
                    clean_test_loader,
                    trigger_fn,
                    target_class
                )
                metrics["attack_success_rate"] = asr

                # Evaluate Clean accuracy on clean test set
                from train import evaluate
                clean_acc, _ = evaluate(server.global_model, clean_test_loader)
                metrics["clean_accuracy"] = clean_acc

                # ``_run_one_round`` returns a record but deliberately does
                # not mutate server history (``run_rounds`` owns that
                # behaviour).  The runner invokes the private helper to add
                # backdoor metrics, so it must retain the returned record
                # explicitly before summarising it.
                server.round_records.append(metrics)
                
                # Write to round logs
                round_logger.log_round(r, metrics)
                logger.info(
                    f"Round {r+1:02d}/{num_rounds:02d} | "
                    f"Clean Acc: {clean_acc:.4f} | ASR: {asr:.4f} | "
                    f"FP: {metrics.get('det_fp', 0)} | TP: {metrics.get('det_tp', 0)}"
                )

        # ── 7. Generate Experiment Summary ────────────────────────────────────
        records = server.round_records
        summary = aggregate_experiment_metrics(records)

        # Write round records to CSV
        df = pd.DataFrame(records)
        df.to_csv(self.results_dir / f"{self.experiment_name}_rounds.csv", index=False)

        # Write summary to JSON
        with open(self.results_dir / f"{self.experiment_name}_summary.json", "w") as f:
            json.dump(summary, f, indent=4)

        # Save plot metrics for this runner
        # Return all results for visualization/aggregation
        return {
            "name": self.experiment_name,
            "config": self.config,
            "round_metrics": records,
            "summary": summary,
            "trust_history": trust_tracker.get_history() if trust_tracker else {}
        }
