"""
experiments/ablations.py
========================
Infrastructure module: Ablation Study Suite.

Purpose
-------
Conducts systematic parameter sweeps to explore the sensitivity of the
proposed pipeline to environmental and architectural parameters:
  1. Dirichlet class distribution heterogeneity (alpha ∈ [0.1, 0.5, 1.0])
  2. Malicious client fraction (fraction_malicious ∈ [0.05, 0.1, 0.2])
  3. Sampling rate size (pos_k ∈ [2, 5, 8])

Saves aggregated results in tabular form to results/ablations_summary.csv.
"""

import copy
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List

from utils.logging_utils import get_logger
from experiments.runner import ExperimentRunner

logger = get_logger("Ablations")


def run_ablation_suite(base_config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Run an ablation suite swept over Dirichlet alpha, malicious fraction, and k.
    """
    ablation_results = []
    
    # 1. Sweep Dirichlet alpha (strength of non-IID)
    alphas = [0.1, 0.5, 1.0]
    for a in alphas:
        name = f"ablation_alpha_{a}"
        logger.info(f"\n========================================\nRunning Ablation: {name}\n========================================")
        config = copy.deepcopy(base_config)
        config.update({
            "alpha": a,
            "detector_type": "hybrid",
            "sampling_policy": "risk_based",
        })
        runner = ExperimentRunner(config, experiment_name=name)
        res = runner.run()
        ablation_results.append({
            "ablation_param": "alpha",
            "value": a,
            "results": res
        })

    # 2. Sweep fraction_malicious (attacker power)
    fractions = [0.05, 0.1, 0.2]
    for fm in fractions:
        name = f"ablation_malicious_{fm}"
        logger.info(f"\n========================================\nRunning Ablation: {name}\n========================================")
        config = copy.deepcopy(base_config)
        config.update({
            "fraction_malicious": fm,
            "detector_type": "hybrid",
            "sampling_policy": "risk_based",
        })
        runner = ExperimentRunner(config, experiment_name=name)
        res = runner.run()
        ablation_results.append({
            "ablation_param": "fraction_malicious",
            "value": fm,
            "results": res
        })

    # 3. Sweep pos_k (number of sampled verifications)
    ks = [2, 5, 8]
    for k in ks:
        name = f"ablation_posk_{k}"
        logger.info(f"\n========================================\nRunning Ablation: {name}\n========================================")
        config = copy.deepcopy(base_config)
        config.update({
            "pos_k": k,
            "detector_type": "hybrid",
            "sampling_policy": "risk_based",
        })
        runner = ExperimentRunner(config, experiment_name=name)
        res = runner.run()
        ablation_results.append({
            "ablation_param": "pos_k",
            "value": k,
            "results": res
        })

    # Compile and save
    rows = []
    for item in ablation_results:
        param = item["ablation_param"]
        val = item["value"]
        summary = item["results"]["summary"]
        
        row = {
            "parameter": param,
            "value": val,
            "mean_accuracy": summary.get("mean_global_accuracy", 0.0),
            "mean_attack_success_rate": summary.get("mean_attack_success_rate", 0.0),
            "mean_fpr": summary.get("mean_det_fpr", 0.0),
            "mean_tpr": summary.get("mean_det_tpr", 0.0),
            "mean_sampling_rate": summary.get("mean_sampling_rate", 0.0),
            "mean_detection_prob": summary.get("mean_detection_prob_estimate", 0.0),
            "mean_round_latency_s": summary.get("mean_total_round_latency_s", 0.0),
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    Path("results").mkdir(parents=True, exist_ok=True)
    df.to_csv("results/ablations_summary.csv", index=False)
    logger.info("Saved ablation summaries to results/ablations_summary.csv")
    
    return ablation_results
