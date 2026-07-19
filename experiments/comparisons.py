"""
experiments/comparisons.py
==========================
Infrastructure module: Comparison Run Coordinator.

Purpose
-------
Orchestrates the execution of all 8 required comparison runs to evaluate
the cost-security tradeoff of the proposed pipeline:
  1. FedAvg baseline (no defense)
  2. FedAvg + Hybrid Detector
  3. FedAvg + Uniform PoS
  4. FedAvg + Adaptive Risk-Based PoS
  5. FedAvg + Detector + Adaptive PoS (Proposed Pipeline)
  6. Full ZKP every round (Simulated)
  7. Krum baseline
  8. Trimmed Mean baseline

Aggregates the round histories, saves a consolidated summary table,
and calls the plotting suite to generate publication-quality figures.
"""

import copy
import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, List

from utils.logging_utils import get_logger
from experiments.runner import ExperimentRunner
from utils.plotting import (
    plot_accuracy_vs_rounds,
    plot_asr_vs_rounds,
    plot_fpr_vs_rounds,
    plot_roc_curve,
    plot_score_distributions,
    plot_proof_cost_vs_k,
    plot_verification_cost_vs_sampling_rate,
    plot_trust_evolution,
    plot_security_cost_pareto,
)

logger = get_logger("Comparisons")


def run_all_comparisons(base_config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Run all 8 comparison configurations and generate plots and reports.
    """
    comparison_configs = {
        "1_FedAvg_Baseline": {
            "detector_type": "none",
            "sampling_policy": "none",
        },
        "2_FedAvg_Hybrid_Detector": {
            "detector_type": "hybrid",
            "sampling_policy": "none",
        },
        "3_FedAvg_Uniform_PoS": {
            "detector_type": "none",
            "sampling_policy": "uniform",
        },
        "4_FedAvg_Adaptive_PoS": {
            "detector_type": "hybrid",  # Need hybrid scores to sample risk-based
            "coeff_trust": 0.0,         # Don't use trust update if not proposed pipeline
            "sampling_policy": "risk_based",
        },
        "5_FedAvg_Detector_Adaptive_PoS": {
            "detector_type": "hybrid",
            "sampling_policy": "risk_based",
        },
        "6_Full_ZKP": {
            "detector_type": "none",
            "sampling_policy": "full_zkp",
        },
        "7_Krum_Baseline": {
            "detector_type": "krum",
            "sampling_policy": "none",
        },
        "8_Trimmed_Mean_Baseline": {
            "detector_type": "trimmed_mean",
            "sampling_policy": "none",
        },
    }

    results = []
    
    # Run each comparison
    for name, overrides in comparison_configs.items():
        logger.info(f"\n========================================\nRunning Comparison: {name}\n========================================")
        config = copy.deepcopy(base_config)
        config.update(overrides)
        
        runner = ExperimentRunner(config, experiment_name=name)
        res = runner.run()
        results.append(res)

    # ── 1. Compile and Save Summaries ───────────────────────────────────────
    summary_rows = []
    for res in results:
        name = res["name"]
        summary = res["summary"]
        row = {
            "configuration": name,
            "mean_accuracy": summary.get("mean_global_accuracy", 0.0),
            "mean_clean_accuracy": summary.get("mean_clean_accuracy", 0.0),
            "mean_attack_success_rate": summary.get("mean_attack_success_rate", 0.0),
            "mean_fpr": summary.get("mean_det_fpr", 0.0),
            "mean_tpr": summary.get("mean_det_tpr", 0.0),
            "mean_precision": summary.get("mean_det_precision", 0.0),
            "mean_recall": summary.get("mean_det_recall", 0.0),
            "mean_f1": summary.get("mean_det_f1", 0.0),
            "mean_roc_auc": summary.get("mean_det_roc_auc", 0.0),
            "mean_sampling_rate": summary.get("mean_sampling_rate", 0.0),
            "mean_detection_prob": summary.get("mean_detection_prob_estimate", 0.0),
            "mean_proof_rejected": summary.get("mean_num_proof_rejected", 0.0),
            "mean_empirical_sampled_malicious": summary.get("mean_empirical_sampled_malicious", 0.0),
            "mean_empirical_proof_rejected_malicious": summary.get("mean_empirical_proof_rejected_malicious", 0.0),
            "mean_proof_gen_time_s": summary.get("mean_avg_proof_gen_time_s", 0.0),
            "mean_verify_time_s": summary.get("mean_avg_verify_time_s", 0.0),
            "mean_round_latency_s": summary.get("mean_total_round_latency_s", 0.0),
            "mean_comm_cost_bytes": summary.get("mean_communication_cost_bytes", 0.0),
        }
        summary_rows.append(row)

    df_summary = pd.DataFrame(summary_rows)
    results_dir = Path(base_config.get("results_dir", "results"))
    plots_dir = Path(base_config.get("plots_dir", "plots"))
    results_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    df_summary.to_csv(results_dir / "summary.csv", index=False)
    
    with open(results_dir / "summary.json", "w") as f:
        json.dump(summary_rows, f, indent=4)

    logger.info("Saved combined results to summary.csv and summary.json")

    # ── 2. Call Plotting Scripts ────────────────────────────────────────────
    logger.info("Generating publication-quality comparison plots...")
    
    # Accuracy vs Rounds
    acc_data = {}
    for res in results:
        acc_data[res["name"]] = [float(r["global_accuracy"]) for r in res["round_metrics"]]
    plot_accuracy_vs_rounds(acc_data, plots_dir / "comparison_accuracy_vs_rounds.png")

    # Attack Success Rate (ASR) vs Rounds
    asr_data = {}
    for res in results:
        asr_data[res["name"]] = [float(r["attack_success_rate"]) for r in res["round_metrics"]]
    plot_asr_vs_rounds(asr_data, plots_dir / "comparison_asr_vs_rounds.png")

    # FPR vs Rounds
    fpr_data = {}
    for res in results:
        # Check if det_fpr exists in round metrics, else default to 0.0
        fpr_data[res["name"]] = [float(r.get("det_fpr", 0.0)) for r in res["round_metrics"]]
    plot_fpr_vs_rounds(fpr_data, plots_dir / "comparison_fpr_vs_rounds.png")

    proposed_res = next((r for r in results if r["name"] == "5_FedAvg_Detector_Adaptive_PoS"), None)

    # Trust Score Evolution (for config 5)
    if proposed_res and proposed_res["trust_history"]:
        num_clients = base_config.get("num_clients", 10)
        num_malicious = int(num_clients * base_config.get("fraction_malicious", 0.1))
        malicious_ids = list(range(num_malicious))
        plot_trust_evolution(proposed_res["trust_history"], malicious_ids, plots_dir / "proposed_trust_evolution.png")

    # Security-Cost Tradeoff Pareto Frontier
    # VC (Normalized verification cost) vs. Detection Probability
    labels = []
    detection_rates = []
    verification_costs = []
    
    for res in results:
        labels.append(res["name"])
        detection_rates.append(res["summary"].get("mean_detection_prob_estimate", 0.0))
        # Normalized ZK cost: total round latency or ZK cost divided by full ZK cost
        # Under Full ZK, cost is N * T_verify
        # Under proposed, cost is k * T_verify + N * T_light
        # We can extract the mean_sampling_rate as normalized cost proxy
        verification_costs.append(res["summary"].get("mean_sampling_rate", 0.0))
        
    plot_security_cost_pareto(labels, detection_rates, verification_costs, plots_dir / "security_cost_pareto.png")

    # Proof cost vs. k (sampling size)
    k_vals = [1, 2, 5, 10, 20]
    # Proof cost is simulated seconds per client update of size d.
    # d is MNist parameter count ~93,000.
    # T_gen ~ c1 * d * log2(d) = 2.5e-6 * 93000 * 16.5 ~ 3.8 seconds per client.
    # So for k clients, cost is k * 3.8 seconds.
    proof_costs = [k * 3.8 for k in k_vals]
    plot_proof_cost_vs_k(k_vals, proof_costs, plots_dir / "proof_cost_vs_k.png")

    # Verification cost vs. sampling rate
    sampling_rates = np.linspace(0.0, 1.0, 20)
    full_zk_costs = [100 * 3.8] * len(sampling_rates)  # 100 clients total
    pos_zk_costs = [sr * 100 * 3.8 + 100 * 0.01 for sr in sampling_rates]
    plot_verification_cost_vs_sampling_rate(
        sampling_rates.tolist(),
        full_zk_costs,
        pos_zk_costs,
        plots_dir / "verification_cost_vs_sampling_rate.png"
    )

    # ── 3. Write Markdown Report ────────────────────────────────────────────
    write_experiment_report(summary_rows, base_config, results_dir)

    logger.info("Comparison suite run complete. Outputs saved in results/ and plots/.")
    return results


def write_experiment_report(summary_rows: List[Dict], config: Dict[str, Any], results_dir: Path) -> None:
    """
    Generate results/experiment_report.md summarizing configuration, results, and analysis.
    """
    report_path = results_dir / "experiment_report.md"
    
    md_content = f"""# Verifiable-AI Benchmark Experiment Report

This report summarizes the experimental evaluation of the Verifiable-AI federated learning security framework. The benchmark compares several defenses under non-IID client distributions and adversarial model poisoning attacks.

## 1. Experiment Configuration

- **Dataset**: `{config.get("dataset", "mnist")}`
- **Total Clients ($N$)**: `{config.get("num_clients", 100)}`
- **Federated Learning Rounds**: `{config.get("num_rounds", 50)}`
- **Dirichlet Partition Parameter ($\\alpha$)**: `{config.get("alpha", 0.5)}` (concentration; lower indicates stronger non-IID)
- **Malicious Fraction ($f/N$)**: `{config.get("fraction_malicious", 0.1)}`
- **Adversarial Attack**: `{config.get("attack_type", "adaptive_stealth")}`
- **Sampling Rate ($k/N$)**: `{config.get("pos_k", 5)}` sampled out of active participating clients per round.

---

## 2. Experimental Results Summary

The table below presents the average metrics computed across all FL rounds for each evaluated configuration.

| Configuration | Test Accuracy | ASR | Anomaly FPR | Anomaly TPR | Verification Rate | Detection Prob | Round Latency (s) |
|---|---|---|---|---|---|---|---|
"""
    for row in summary_rows:
        md_content += (
            f"| {row['configuration']} "
            f"| {row['mean_accuracy']:.4f} "
            f"| {row['mean_attack_success_rate']:.4f} "
            f"| {row['mean_fpr']:.4f} "
            f"| {row['mean_tpr']:.4f} "
            f"| {row['mean_sampling_rate']:.4f} "
            f"| {row['mean_detection_prob']:.4f} "
            f"| {row['mean_round_latency_s']:.2f} |\n"
        )

    md_content += """
---

## 3. Key Research Findings and Paper Analysis

The values above are descriptive results for this configuration and seed. They should be
replicated across multiple seeds and reported with uncertainty intervals before making
comparative scientific claims. The ZK component is a cost simulation, not a cryptographic
proof backend; its timings therefore support cost-model analysis only.

---

## 4. Reusable Plots and Visualizations
All generated figures are saved under the `plots/` directory. They are suitable for
debugging and exploratory analysis; figures used in a publication require the
multi-seed, multi-round protocol described above:
- **`comparison_accuracy_vs_rounds.png`**: Converging accuracy across rounds.
- **`comparison_asr_vs_rounds.png`**: Defense effectiveness at suppressing the backdoor trigger.
- **`comparison_fpr_vs_rounds.png`**: Anomaly detection false alarms on honest non-IID clients.
- **`security_cost_pareto.png`**: Detection-probability versus sampling-cost proxy.
"""
    
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(md_content)
    logger.info(f"Written Markdown report to {report_path}")
