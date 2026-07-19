# Verifiable-AI Benchmark Experiment Report

This report summarizes the experimental evaluation of the Verifiable-AI federated learning security framework. The benchmark compares several defenses under non-IID client distributions and adversarial model poisoning attacks.

## 1. Experiment Configuration

- **Dataset**: `mnist`
- **Total Clients ($N$)**: `5`
- **Federated Learning Rounds**: `1`
- **Dirichlet Partition Parameter ($\alpha$)**: `0.5` (concentration; lower indicates stronger non-IID)
- **Malicious Fraction ($f/N$)**: `0.2`
- **Adversarial Attack**: `model_replacement`
- **Sampling Rate ($k/N$)**: `3` sampled out of active participating clients per round.

---

## 2. Experimental Results Summary

The table below presents the average metrics computed across all FL rounds for each evaluated configuration.

| Configuration | Test Accuracy | ASR | Anomaly FPR | Anomaly TPR | Verification Rate | Detection Prob | Round Latency (s) |
|---|---|---|---|---|---|---|---|
| 1_FedAvg_Baseline | 0.1060 | 0.2197 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.57 |
| 2_FedAvg_Hybrid_Detector | 0.1060 | 0.2197 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 2.12 |
| 3_FedAvg_Uniform_PoS | 0.2740 | 0.0000 | 0.0000 | 0.0000 | 0.6000 | 0.6000 | 1.23 |
| 4_FedAvg_Adaptive_PoS | 0.1060 | 0.2197 | 0.0000 | 0.0000 | 0.6000 | 0.2161 | 2.29 |
| 5_FedAvg_Detector_Adaptive_PoS | 0.1060 | 0.2197 | 0.0000 | 0.0000 | 0.6000 | 0.2161 | 1.54 |
| 6_Full_ZKP | 0.2740 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 1.50 |
| 7_Krum_Baseline | 0.2740 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 1.32 |
| 8_Trimmed_Mean_Baseline | 0.1060 | 0.2197 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.83 |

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
